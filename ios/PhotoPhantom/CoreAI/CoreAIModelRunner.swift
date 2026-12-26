// Core AI model runner for exported LingBot-Map 2.0 Core AI assets.
//
// Wraps `AIModel(contentsOf:)` / `loadFunction(named:)`, validates the asset's
// function descriptor against the manifest (`ModelFunctionSpec`), allocates
// inputs and persistent states from descriptors (resolving dynamic `n` dims per
// call), binds mutable state views with `InferenceFunction.MutableViews`, and
// reads named outputs back as NDArrays.
//
// NOTE: Core AI is only available in the iOS 27 SDK / Xcode 27 toolchain. This
// file is written against the public Core AI Swift API shown in Apple's
// `coreai-models` reference code (`AIModel`, `InferenceFunction`, `NDArray`,
// `NDArrayDescriptor`, `FunctionDescriptor`). See CoreAIRuntimeNotes.md for the
// API assumptions to verify on the first macOS 27 build.
import Foundation
import CoreAI
import PhotoPhantomKit

// MARK: - State containers

/// One persistent state tensor (e.g. `k_l0`) bound to an inference function.
///
/// A reference type keeps the NDArray at refcount 1 while `MutableViews` holds
/// an exclusive mutable borrow (`insert(&slot.array, for:)`), matching Apple's
/// `SyncStateHandler` pattern (no copy-on-write copies per step).
final class CoreAIStateSlot: @unchecked Sendable {
    let name: String
    var array: NDArray

    init(name: String, array: NDArray) {
        self.name = name
        self.array = array
    }
}

/// Persistent state tensors owned across all calls of a scan (one set per
/// stream chunk, shared by its `prefill` and `step` functions).
final class CoreAIStateSet: @unchecked Sendable {
    let functionName: String
    let names: [String]
    private let slots: [CoreAIStateSlot]
    private let slotsByName: [String: CoreAIStateSlot]

    init(functionName: String, slots: [CoreAIStateSlot]) {
        self.functionName = functionName
        self.slots = slots
        self.names = slots.map { $0.name }
        var map: [String: CoreAIStateSlot] = [:]
        map.reserveCapacity(slots.count)
        for slot in slots { map[slot.name] = slot }
        self.slotsByName = map
    }

    func slot(named name: String) -> CoreAIStateSlot? {
        slotsByName[name]
    }

    /// Total logical element count across all state tensors (diagnostics).
    var totalElementCount: Int {
        slots.reduce(0) { $0 + elementCount(of: $1.array) }
    }
}

// MARK: - Runner

actor CoreAIModelRunner {
    private struct LoadedFunction {
        let name: String
        let spec: ModelFunctionSpec
        let assetURL: URL
        let assetKey: String
        let model: AIModel
        let function: InferenceFunction
        let inputOrder: [String]
        let stateOrder: [String]
        let outputOrder: [String]
        let inputDescriptors: [String: NDArrayDescriptor]
        let stateDescriptors: [String: NDArrayDescriptor]
        let outputDescriptors: [String: NDArrayDescriptor]
        /// Manifest dynamic shape symbols (e.g. "n") used by this function.
        let dynamicSymbols: Set<String>
        let hasDynamicDimensions: Bool
    }

    private let bundle: ModelBundle
    private var loaded: [String: LoadedFunction] = [:]
    private var modelsByAssetPath: [String: AIModel] = [:]

    init(bundle: ModelBundle) {
        self.bundle = bundle
    }

    var manifest: ModelManifest { bundle.manifest }

    /// Releases every loaded `AIModel` / `InferenceFunction` (and their compiled
    /// weights) before memory-heavy host stages such as TSDF fusion. A later
    /// call transparently reloads from the bundle.
    func unloadAll() {
        loaded.removeAll()
        modelsByAssetPath.removeAll()
    }

    /// Releases the compiled asset for one function as soon as a scan phase no
    /// longer needs it (e.g. `frame_encoder` after encoding, each prefill chunk
    /// after its single prefill call). Persistent state NDArrays are unaffected.
    func unload(functionName: String) {
        guard let entry = loaded.removeValue(forKey: functionName) else { return }
        let key = entry.assetKey
        let stillUsed = loaded.values.contains { $0.assetKey == key }
        if !stillUsed {
            modelsByAssetPath.removeValue(forKey: key)
        }
    }

    /// Whether a function asset is currently loaded.
    func isLoaded(functionName: String) -> Bool {
        loaded[functionName] != nil
    }

    // MARK: - Loading + descriptor validation

    private func loadFunction(named name: String) async throws -> LoadedFunction {
        if let cached = loaded[name] { return cached }

        let spec: ModelFunctionSpec
        do {
            spec = try bundle.function(named: name)
        } catch {
            throw ReconstructionError.invalidManifest(
                "Function '\(name)' is not declared in manifest.json: \(error.localizedDescription)")
        }

        let assetURL: URL
        do {
            assetURL = try bundle.assetURL(for: name)
        } catch {
            throw ReconstructionError.modelBundleMissing(
                "Asset for function '\(name)' (\(spec.asset)): \(error.localizedDescription)")
        }

        let model: AIModel
        let assetKey = assetURL.standardizedFileURL.path
        if let cachedModel = modelsByAssetPath[assetKey] {
            model = cachedModel
        } else {
            do {
                model = try await AIModel(contentsOf: assetURL)
            } catch is CancellationError {
                throw ReconstructionError.cancelled
            } catch {
                throw ReconstructionError.modelBundleMissing(
                    "Could not open Core AI asset '\(assetURL.lastPathComponent)' for function '\(name)': \(error.localizedDescription)")
            }
            modelsByAssetPath[assetKey] = model
        }

        let function: InferenceFunction
        do {
            guard let loadedFunction = try model.loadFunction(named: spec.entrypoint) else {
                throw ReconstructionError.invalidManifest(
                    "Asset '\(assetURL.lastPathComponent)' for function '\(name)' has no entrypoint '\(spec.entrypoint)'")
            }
            function = loadedFunction
        } catch let error as ReconstructionError {
            throw error
        } catch is CancellationError {
            throw ReconstructionError.cancelled
        } catch {
            throw ReconstructionError.inferenceFailed(
                "Could not load function '\(spec.entrypoint)' from '\(assetURL.lastPathComponent)' for '\(name)': \(error.localizedDescription)")
        }

        guard let descriptor = model.functionDescriptor(for: spec.entrypoint) else {
            throw ReconstructionError.invalidManifest(
                "Asset '\(assetURL.lastPathComponent)' has no function descriptor for entrypoint '\(spec.entrypoint)'")
        }

        // --- Validate names against the manifest -----------------------------
        try Self.validateNames(
            manifestNames: spec.inputs.map { $0.name },
            descriptorNames: Array(descriptor.inputNames),
            function: name, kind: "input")
        try Self.validateNames(
            manifestNames: spec.states.map { $0.name },
            descriptorNames: Array(descriptor.stateNames),
            function: name, kind: "state")
        try Self.validateNames(
            manifestNames: spec.outputs.map { $0.name },
            descriptorNames: Array(descriptor.outputNames),
            function: name, kind: "output")

        // --- Extract NDArray descriptors and validate shape/dtype ------------
        var inputDescriptors: [String: NDArrayDescriptor] = [:]
        var stateDescriptors: [String: NDArrayDescriptor] = [:]
        var outputDescriptors: [String: NDArrayDescriptor] = [:]
        var dynamicSymbols = Set<String>()

        for tensor in spec.inputs {
            guard case .ndArray(let ndDesc) = descriptor.inputDescriptor(of: tensor.name) else {
                throw ReconstructionError.invalidManifest(
                    "Descriptor mismatch for function '\(name)': input '\(tensor.name)' is missing or not an NDArray in the asset")
            }
            try Self.validateTensorSpec(
                tensor, descriptor: ndDesc, function: name, kind: "input",
                dynamicSymbols: &dynamicSymbols)
            inputDescriptors[tensor.name] = ndDesc
        }
        for tensor in spec.states {
            guard case .ndArray(let ndDesc) = descriptor.stateDescriptor(of: tensor.name) else {
                throw ReconstructionError.invalidManifest(
                    "Descriptor mismatch for function '\(name)': state '\(tensor.name)' is missing or not an NDArray in the asset")
            }
            try Self.validateTensorSpec(
                tensor, descriptor: ndDesc, function: name, kind: "state",
                dynamicSymbols: &dynamicSymbols)
            stateDescriptors[tensor.name] = ndDesc
        }
        for tensor in spec.outputs {
            guard case .ndArray(let ndDesc) = descriptor.outputDescriptor(of: tensor.name) else {
                throw ReconstructionError.invalidManifest(
                    "Descriptor mismatch for function '\(name)': output '\(tensor.name)' is missing or not an NDArray in the asset")
            }
            try Self.validateTensorSpec(
                tensor, descriptor: ndDesc, function: name, kind: "output",
                dynamicSymbols: &dynamicSymbols)
            outputDescriptors[tensor.name] = ndDesc
        }

        let hasDynamic = inputDescriptors.values.contains { desc in
            desc.shape.contains { $0 <= 0 }
        } || stateDescriptors.values.contains { desc in
            desc.shape.contains { $0 <= 0 }
        } || outputDescriptors.values.contains { desc in
            desc.shape.contains { $0 <= 0 }
        }

        let result = LoadedFunction(
            name: name,
            spec: spec,
            assetURL: assetURL,
            assetKey: assetKey,
            model: model,
            function: function,
            inputOrder: spec.inputs.map { $0.name },
            stateOrder: spec.states.map { $0.name },
            outputOrder: spec.outputs.map { $0.name },
            inputDescriptors: inputDescriptors,
            stateDescriptors: stateDescriptors,
            outputDescriptors: outputDescriptors,
            dynamicSymbols: dynamicSymbols,
            hasDynamicDimensions: hasDynamic
        )
        loaded[name] = result
        return result
    }

    private static func validateNames(
        manifestNames: [String], descriptorNames: [String], function: String, kind: String
    ) throws {
        let manifestSet = Set(manifestNames)
        let descriptorSet = Set(descriptorNames)
        guard manifestSet.count == manifestNames.count else {
            throw ReconstructionError.invalidManifest(
                "Manifest function '\(function)' declares duplicate \(kind) names: \(manifestNames)")
        }
        guard descriptorSet.count == descriptorNames.count else {
            throw ReconstructionError.invalidManifest(
                "Asset function '\(function)' declares duplicate \(kind) names: \(descriptorNames)")
        }
        if manifestSet != descriptorSet {
            let missing = descriptorSet.subtracting(manifestSet).sorted()
            let extra = manifestSet.subtracting(descriptorSet).sorted()
            throw ReconstructionError.invalidManifest(
                "Descriptor mismatch for function '\(function)' \(kind)s: asset has \(descriptorNames), manifest has \(manifestNames)"
                    + (missing.isEmpty ? "" : " (not in manifest: \(missing))")
                    + (extra.isEmpty ? "" : " (not in asset: \(extra))"))
        }
    }

    /// Manifest dtype strings map to Core AI scalar types.
    private static func expectedScalarTypeName(_ dtype: String) -> String? {
        switch dtype.lowercased() {
        case "float16", "fp16", "f16": return "float16"
        case "float32", "fp32", "f32": return "float32"
        default: return nil
        }
    }

    private static func validateTensorSpec(
        _ spec: TensorSpec,
        descriptor: NDArrayDescriptor,
        function: String,
        kind: String,
        dynamicSymbols: inout Set<String>
    ) throws {
        let descriptorShape = Array(descriptor.shape)
        guard descriptorShape.count == spec.shape.count else {
            throw ReconstructionError.invalidManifest(
                "Descriptor mismatch for function '\(function)' \(kind) '\(spec.name)': "
                    + "manifest rank \(spec.shape.count), asset rank \(descriptorShape.count)")
        }
        for (axis, dim) in spec.shape.enumerated() {
            let assetDim = descriptorShape[axis]
            switch dim {
            case .int(let value):
                if assetDim > 0 && assetDim != value {
                    throw ReconstructionError.invalidManifest(
                        "Descriptor mismatch for function '\(function)' \(kind) '\(spec.name)' axis \(axis): "
                            + "manifest \(value), asset \(assetDim)")
                }
                if assetDim <= 0 {
                    throw ReconstructionError.invalidManifest(
                        "Descriptor mismatch for function '\(function)' \(kind) '\(spec.name)' axis \(axis): "
                            + "manifest static \(value), asset dynamic")
                }
            case .symbol(let name):
                if assetDim > 0 {
                    throw ReconstructionError.invalidManifest(
                        "Descriptor mismatch for function '\(function)' \(kind) '\(spec.name)' axis \(axis): "
                            + "manifest dynamic '\(name)', asset static \(assetDim)")
                }
                dynamicSymbols.insert(name)
            }
        }

        guard let expected = expectedScalarTypeName(spec.dtype) else {
            throw ReconstructionError.invalidManifest(
                "Unsupported dtype '\(spec.dtype)' for function '\(function)' \(kind) '\(spec.name)' "
                    + "(expected float16 or float32)")
        }
        let actual: String
        switch descriptor.scalarType {
        case .float16: actual = "float16"
        case .float32: actual = "float32"
        default: actual = "\(descriptor.scalarType)"
        }
        guard actual == expected else {
            throw ReconstructionError.invalidManifest(
                "Descriptor dtype mismatch for function '\(function)' \(kind) '\(spec.name)': "
                    + "manifest '\(spec.dtype)', asset '\(actual)'")
        }
    }

    // MARK: - Allocation

    /// Resolves a descriptor's dynamic dims (negative or zero in the asset) to
    /// `dynamicValue` (batch size `n`), then returns the concrete descriptor.
    private func resolve(
        _ descriptor: NDArrayDescriptor, dynamicValue: Int?, function: String, kind: String, name: String
    ) throws -> NDArrayDescriptor {
        let shape = Array(descriptor.shape)
        let hasDynamic = shape.contains { $0 <= 0 }
        guard hasDynamic else { return descriptor }
        guard let n = dynamicValue else {
            throw ReconstructionError.inferenceFailed(
                "Function '\(function)' \(kind) '\(name)' has dynamic shape \(shape) but no dynamic batch size was supplied")
        }
        guard n > 0 else {
            throw ReconstructionError.inferenceFailed(
                "Function '\(function)' \(kind) '\(name)' requires a positive dynamic batch size, got \(n)")
        }
        let concrete = shape.map { $0 > 0 ? $0 : n }
        return descriptor.resolvingDynamicDimensions(concrete)
    }

    /// Allocates every input NDArray for `functionName`, using the manifest's
    /// tensor specs / descriptor dtypes and resolving dynamic dims to
    /// `dynamicBatch` (the per-call batch size `n`). Inputs are returned in
    /// manifest order and still need to be filled by the caller.
    func makeInputs(functionName: String, dynamicBatch: Int? = nil) async throws -> [String: NDArray] {
        let loadedFunction = try await loadFunction(named: functionName)
        var inputs: [String: NDArray] = [:]
        inputs.reserveCapacity(loadedFunction.inputOrder.count)
        for name in loadedFunction.inputOrder {
            guard let desc = loadedFunction.inputDescriptors[name] else {
                throw ReconstructionError.invalidManifest(
                    "Missing input descriptor '\(name)' for function '\(functionName)'")
            }
            let resolved = try resolve(
                desc, dynamicValue: dynamicBatch, function: functionName, kind: "input", name: name)
            let array = NDArray(descriptor: resolved)
            let count = elementCount(of: array)
            guard count > 0 else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' input '\(name)' resolved to an empty tensor (shape \(resolved.shape))")
            }
            inputs[name] = array
        }
        return inputs
    }

    /// Allocates the persistent state NDArrays for `functionName` from its
    /// state descriptors. Call once per scan per chunk (zeroed at scan start)
    /// and reuse the returned set for the chunk's prefill + every step call.
    func makeStateSet(functionName: String, dynamicBatch: Int? = nil, zeroed: Bool = true) async throws -> CoreAIStateSet {
        let loadedFunction = try await loadFunction(named: functionName)
        var slots: [CoreAIStateSlot] = []
        slots.reserveCapacity(loadedFunction.stateOrder.count)
        for name in loadedFunction.stateOrder {
            guard let desc = loadedFunction.stateDescriptors[name] else {
                throw ReconstructionError.invalidManifest(
                    "Missing state descriptor '\(name)' for function '\(functionName)'")
            }
            let resolved = try resolve(
                desc, dynamicValue: dynamicBatch, function: functionName, kind: "state", name: name)
            var array = NDArray(descriptor: resolved)
            if zeroed {
                do {
                    try zeroNDArray(&array)
                } catch let error as ReconstructionError {
                    throw ReconstructionError.inferenceFailed(
                        "Could not zero state '\(name)' of function '\(functionName)': \(error.localizedDescription)")
                }
            }
            slots.append(CoreAIStateSlot(name: name, array: array))
        }
        return CoreAIStateSet(functionName: functionName, slots: slots)
    }

    // MARK: - Execution

    /// Runs `functionName` with named input NDArrays and optional persistent
    /// states, returning outputs keyed by manifest output name.
    func run(
        functionName: String,
        inputs: [String: NDArray],
        states: CoreAIStateSet? = nil
    ) async throws -> [String: NDArray] {
        if Task.isCancelled { throw ReconstructionError.cancelled }
        let loadedFunction = try await loadFunction(named: functionName)

        // Input name + shape checks.
        let expectedInputs = Set(loadedFunction.inputOrder)
        let providedInputs = Set(inputs.keys)
        if expectedInputs != providedInputs {
            let missing = expectedInputs.subtracting(providedInputs).sorted()
            let extra = providedInputs.subtracting(expectedInputs).sorted()
            throw ReconstructionError.inferenceFailed(
                "Function '\(functionName)' input mismatch: missing \(missing), unexpected \(extra)")
        }
        for name in loadedFunction.inputOrder {
            guard let array = inputs[name], let desc = loadedFunction.inputDescriptors[name] else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' is missing input NDArray '\(name)'")
            }
            try Self.checkArrayShape(array, expected: desc, function: functionName, kind: "input", name: name)
        }

        // State binding (mutable, in-place updates).
        var stateViews = InferenceFunction.MutableViews()
        let expectedStates = Set(loadedFunction.stateOrder)
        if expectedStates.isEmpty {
            if let states, !states.names.isEmpty {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' declares no states but \(states.names) were supplied")
            }
        } else {
            guard let states else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' requires states \(loadedFunction.stateOrder) but none were supplied")
            }
            let providedStates = Set(states.names)
            if expectedStates != providedStates {
                let missing = expectedStates.subtracting(providedStates).sorted()
                let extra = providedStates.subtracting(expectedStates).sorted()
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' state mismatch: missing \(missing), unexpected \(extra)")
            }
            for name in loadedFunction.stateOrder {
                guard let slot = states.slot(named: name) else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(functionName)' is missing state NDArray '\(name)'")
                }
                guard let desc = loadedFunction.stateDescriptors[name] else {
                    throw ReconstructionError.invalidManifest(
                        "Missing state descriptor '\(name)' for function '\(functionName)'")
                }
                try Self.checkArrayShape(slot.array, expected: desc, function: functionName, kind: "state", name: name)
                stateViews.insert(&slot.array, for: name)
            }
        }

        // Run. Outputs are returned by name (no host-side outputViews binding).
        do {
            var rawOutputs = try await loadedFunction.function.run(
                inputs: inputs,
                states: consume stateViews,
                outputViews: InferenceFunction.MutableViews())

            // Read every manifest output by name and validate its shape.
            var outputs: [String: NDArray] = [:]
            outputs.reserveCapacity(loadedFunction.outputOrder.count)
            for name in loadedFunction.outputOrder {
                guard let output = rawOutputs.remove(name)?.ndArray else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(functionName)' did not return expected output '\(name)' "
                            + "(expected \(loadedFunction.outputOrder))")
                }
                if let desc = loadedFunction.outputDescriptors[name] {
                    try Self.checkArrayShape(output, expected: desc, function: functionName, kind: "output", name: name)
                }
                outputs[name] = output
            }
            return outputs
        } catch is CancellationError {
            throw ReconstructionError.cancelled
        } catch let error as ReconstructionError {
            throw error
        } catch {
            if Task.isCancelled { throw ReconstructionError.cancelled }
            throw ReconstructionError.inferenceFailed(
                "Function '\(functionName)' failed to run: \(error.localizedDescription)")
        }
    }

    /// Rank / static-dim validation of an NDArray against its descriptor.
    /// Dynamic descriptor dims (<= 0) accept any positive runtime dim.
    private static func checkArrayShape(
        _ array: NDArray, expected descriptor: NDArrayDescriptor,
        function: String, kind: String, name: String
    ) throws {
        let expectedShape = Array(descriptor.shape)
        let actualShape = array.shape
        guard actualShape.count == expectedShape.count else {
            throw ReconstructionError.inferenceFailed(
                "Function '\(function)' \(kind) '\(name)' rank mismatch: expected \(expectedShape.count), got \(actualShape.count)")
        }
        for axis in 0..<expectedShape.count {
            let exp = expectedShape[axis]
            let got = actualShape[axis]
            if exp > 0 {
                guard got == exp else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(function)' \(kind) '\(name)' shape mismatch at axis \(axis): expected \(expectedShape), got \(actualShape)")
                }
            } else {
                guard got > 0 else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(function)' \(kind) '\(name)' has non-positive runtime dim \(got) at axis \(axis)")
                }
            }
        }
    }
}
