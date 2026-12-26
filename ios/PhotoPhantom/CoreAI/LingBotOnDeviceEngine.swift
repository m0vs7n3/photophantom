// On-device reconstruction engine for PhotoPhantom (iPhone 17 / iOS 27).
//
// Orchestrates the exported LingBot-Map 2.0 Core AI assets end to end,
// mirroring `tools/lingbot_iphone/export_coreai.py::_run_exported_scan_async`
// and `mac_engine/lingbot_mps.py` alignment / fusion:
//
//   1. load .formline session + ModelBundle + specials.bin + LingBotGeometry
//   2. preprocess selected JPEG frames (cover-resize, centre-crop, RGB [0,1])
//   3. frame_encoder in batches <= 4 -> patches -> specials.frameTokens
//   4. stream_chunk_0..5_prefill over the 8-frame prefix (KV states zero-init)
//   5. stream_chunk_0..5_step for online frames i = 8..N-1 with step masks
//   6. camera_head -> host ReLU + quaternion/intrinsics decode (OpenCV c2w)
//   7. depth_head -> host FP32 depth = exp(raw), conf = 1 + exp(raw)
//   8. Sim(3) alignment (global + windowed scales) against ARKit VIO poses
//   9. confidence/depth filtering -> TSDFFusion -> VertexColorBaker
//  10. GLBWriter -> MeshExportService.exportUSDZ -> report.json
//
// Camera conventions: the model predicts OpenCV camera-to-world poses
// (x-right, y-down, z-forward) and z-depth. `Sim3Alignment` flips the OpenGL
// `.formline` VIO poses with diag(1,-1,-1,1) internally; fusion uses the
// aligned model poses (OpenCV) with depth + intrinsics consistently.
import Foundation
import CoreAI
import PhotoPhantomKit

public actor OnDeviceReconstructionService: ReconstructionService {
    /// Minimum capture length for a reconstruction (the plan selects 12-24
    /// frames; the model needs at least the 8-frame prefix plus online steps).
    static let minimumCaptureFrames = 12
    static let encoderBatchSize = 4
    static let depthBatchSize = 2
    static let tokenDim = 1024
    static let featureDim = 2048
    static let ropeDim = 64
    static let confidenceKeepFraction = 0.85

    public init() {}

    public func reconstruct(
        store: SessionStore,
        modelDirectory: URL,
        progress: @escaping @Sendable (ReconstructionProgress) -> Void
    ) async throws -> ReconstructionResult {
        do {
            return try await runReconstruction(store: store, modelDirectory: modelDirectory, progress: progress)
        } catch let error as ReconstructionError {
            throw error
        } catch is CancellationError {
            throw ReconstructionError.cancelled
        } catch {
            if Task.isCancelled { throw ReconstructionError.cancelled }
            throw ReconstructionError.inferenceFailed(error.localizedDescription)
        }
    }

    // MARK: - Main pipeline

    private func runReconstruction(
        store: SessionStore,
        modelDirectory: URL,
        progress: @escaping @Sendable (ReconstructionProgress) -> Void
    ) async throws -> ReconstructionResult {
        let startDate = Date()
        var stageTimes: [String: Double] = [:]
        var functionTimes: [String: [Double]] = [:]
        var warnings: [String] = []
        var peakMemoryMB: Double? = RuntimeTelemetry.currentFootprintMB()
        let thermalAtStartName = RuntimeTelemetry.currentThermalStateName()

        func elapsed() -> Double { Date().timeIntervalSince(startDate) }
        func report(_ stage: String, _ fraction: Double, _ detail: String = "") {
            let clamped = min(max(fraction, 0.0), 1.0)
            progress(ReconstructionProgress(stage: stage, fraction: clamped, detail: detail))
        }
        func sampleMemory() {
            if let current = RuntimeTelemetry.currentFootprintMB() {
                peakMemoryMB = max(peakMemoryMB ?? 0, current)
            }
        }
        func checkCancellation() throws {
            if Task.isCancelled { throw ReconstructionError.cancelled }
            try Task.checkCancellation()
        }

        // Thermal guard before starting heavy inference.
        if RuntimeTelemetry.isThermalStateCritical() {
            throw ReconstructionError.inferenceFailed(
                "Device thermal state is critical. Let the iPhone cool down before reconstructing.")
        }
        if thermalAtStartName == "serious" {
            warnings.append("Device thermal state was serious at start; inference may be throttled.")
        }

        // ------------------------------------------------------------------
        // 1. Session + model bundle
        // ------------------------------------------------------------------
        report("prepare", 0.01, "Loading capture session")
        try checkCancellation()

        let sessionManifest: SessionManifest
        let loadedFrames: [FrameRecord]
        do {
            sessionManifest = try store.loadManifest()
            loadedFrames = try store.loadFrames()
        } catch let error as ReconstructionError {
            throw error
        } catch {
            throw ReconstructionError.invalidSession("Could not read capture session: \(error.localizedDescription)")
        }
        let sortedFrames = loadedFrames.sorted { $0.index < $1.index }
        guard !sortedFrames.isEmpty else {
            throw ReconstructionError.invalidSession("Capture session has no readable frames")
        }

        report("prepare", 0.02, "Loading model bundle")
        let bundle: ModelBundle
        do {
            bundle = try ModelBundle(directory: modelDirectory)
        } catch {
            throw ReconstructionError.modelBundleMissing("\(modelDirectory.path): \(error.localizedDescription)")
        }
        let modelManifest = bundle.manifest

        let geometry: LingBotGeometry
        do {
            geometry = try LingBotGeometry(
                width: modelManifest.geometry.width,
                height: modelManifest.geometry.height,
                window: modelManifest.sequence.window,
                maxFrames: modelManifest.sequence.maxFrames,
                prefixFrames: modelManifest.sequence.prefixFrames
            )
        } catch {
            throw ReconstructionError.invalidManifest("Invalid geometry/sequence in manifest.json: \(error.localizedDescription)")
        }
        guard geometry.patches == modelManifest.geometry.patchesPerFrame,
              geometry.tokensPerFrame == modelManifest.geometry.tokensPerFrame else {
            throw ReconstructionError.invalidManifest(
                "Manifest geometry is inconsistent: \(geometry.gridW)x\(geometry.gridH) grid gives "
                    + "\(geometry.patches) patches / \(geometry.tokensPerFrame) tokens, manifest says "
                    + "\(modelManifest.geometry.patchesPerFrame) / \(modelManifest.geometry.tokensPerFrame)")
        }
        guard geometry.prefixFrames > 0, geometry.prefixFrames <= geometry.maxFrames else {
            throw ReconstructionError.invalidManifest(
                "Invalid prefix frame count \(geometry.prefixFrames) for maxFrames \(geometry.maxFrames)")
        }
        let specials: LingBotSpecials
        do {
            specials = try LingBotSpecials(bundle: bundle)
        } catch {
            throw ReconstructionError.modelBundleMissing(
                "specials.bin in \(modelDirectory.path): \(error.localizedDescription)")
        }

        // Frame selection: keep the 8-frame prefix intact, stride post-prefix frames.
        let requiredFrames = min(Self.minimumCaptureFrames, geometry.maxFrames)
        guard sortedFrames.count >= requiredFrames else {
            throw ReconstructionError.notEnoughFrames(sortedFrames.count, required: requiredFrames)
        }
        let selectedFrames = FrameSelector.select(
            frames: sortedFrames, maxFrames: geometry.maxFrames, prefixFrames: geometry.prefixFrames)
        let frameCount = selectedFrames.count
        let prefix = geometry.prefixFrames
        guard frameCount >= prefix, frameCount <= geometry.maxFrames else {
            throw ReconstructionError.invalidSession(
                "Selected \(frameCount) frames, outside the model range [\(prefix), \(geometry.maxFrames)]")
        }

        let width = geometry.width
        let height = geometry.height
        let tokenCount = geometry.tokensPerFrame
        let patchCount = geometry.patches
        let capacity = geometry.paddedCapacity
        let patchDim = patchCount * Self.tokenDim
        let tokenStride = tokenCount * Self.tokenDim
        let featureStride = tokenCount * Self.featureDim
        let imagePixelStride = 3 * width * height
        let hw = width * height
        let numChunks = modelManifest.partition.numChunks
        let featureLayers = modelManifest.partition.featureLayers
        let runner = CoreAIModelRunner(bundle: bundle)

        // ------------------------------------------------------------------
        // 2. Preprocess frames
        // ------------------------------------------------------------------
        let preprocessStart = Date()
        report("preprocess", 0.03, "Preprocessing \(frameCount) frames at \(width)x\(height)")
        var chwImages: [[Float]] = []
        var rgbImages: [[UInt8]] = []
        chwImages.reserveCapacity(frameCount)
        rgbImages.reserveCapacity(frameCount)
        for (i, frame) in selectedFrames.enumerated() {
            try checkCancellation()
            let url = store.frameURL(for: frame)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ReconstructionError.invalidSession("Frame \(frame.index) is missing its JPEG at \(url.path)")
            }
            let processed: (chw: [Float], rgbUInt8: [UInt8])
            do {
                processed = try autoreleasepool {
                    try ImagePreprocessor.processedRGB(jpegURL: url, width: width, height: height)
                }
            } catch let error as ReconstructionError {
                throw error
            } catch {
                throw ReconstructionError.invalidSession(
                    "Frame \(frame.index) JPEG could not be decoded: \(error.localizedDescription)")
            }
            guard processed.chw.count == imagePixelStride, processed.rgbUInt8.count == imagePixelStride else {
                throw ReconstructionError.inferenceFailed(
                    "Preprocessor returned unexpected buffer size for frame \(frame.index)")
            }
            chwImages.append(processed.chw)
            rgbImages.append(processed.rgbUInt8)
            report("preprocess", 0.03 + 0.07 * Double(i + 1) / Double(frameCount), "Frame \(i + 1)/\(frameCount)")
        }
        stageTimes["preprocess"] = Date().timeIntervalSince(preprocessStart)
        sampleMemory()

        // ------------------------------------------------------------------
        // 3. Frame encoder + token assembly (5 specials + patches per frame)
        // ------------------------------------------------------------------
        report("frame_encoder", 0.10, "Encoding \(frameCount) frames (batches of \(Self.encoderBatchSize))")
        let encoderStart = Date()
        var tokensAll: [[Float]] = Array(repeating: [], count: frameCount)
        var cameraTokens: [[Float]] = Array(repeating: [], count: frameCount)
        var featuresAll: [Int: [[Float]]] = [:]
        for layer in featureLayers {
            featuresAll[layer] = Array(repeating: [], count: frameCount)
        }

        let encoderBatch = max(1, min(Self.encoderBatchSize, frameCount))
        let encoderBatchTotal = (frameCount + encoderBatch - 1) / encoderBatch
        var encodedBatches = 0
        var encoderStartIndex = 0
        while encoderStartIndex < frameCount {
            try checkCancellation()
            let batchN = min(encoderBatch, frameCount - encoderStartIndex)
            var inputs = try await runner.makeInputs(functionName: "frame_encoder", dynamicBatch: batchN)
            let expectedInputCount = batchN * imagePixelStride
            try Self.fillInput(&inputs, name: "images", function: "frame_encoder", count: expectedInputCount) { idx in
                let b = idx / imagePixelStride
                let rem = idx - b * imagePixelStride
                return chwImages[encoderStartIndex + b][rem]
            }
            let callStart = Date()
            let outputs = try await runner.run(functionName: "frame_encoder", inputs: inputs)
            functionTimes["frame_encoder", default: []].append(Date().timeIntervalSince(callStart))

            guard let tokensND = outputs["tokens"] else {
                throw ReconstructionError.inferenceFailed("frame_encoder returned no 'tokens' output")
            }
            let outShape = tokensND.shape
            guard outShape.count == 3,
                  outShape[0] == batchN,
                  outShape[1] == patchCount,
                  outShape[2] == Self.tokenDim else {
                throw ReconstructionError.inferenceFailed(
                    "frame_encoder returned unexpected tokens shape (expected [\(batchN), \(patchCount), \(Self.tokenDim)])")
            }
            let patchFlat = try readFloatNDArray(tokensND)
            guard patchFlat.count == batchN * patchDim else {
                throw ReconstructionError.inferenceFailed(
                    "frame_encoder returned \(patchFlat.count) patch values; expected \(batchN * patchDim)")
            }
            for b in 0..<batchN {
                let fi = encoderStartIndex + b
                let patchSlice = Array(patchFlat[(b * patchDim)..<((b + 1) * patchDim)])
                // Python: start=(0 if i == 0 else 1) per frame.
                let frameTokens = specials.frameTokens(patches: patchSlice, n: 1, start: fi == 0 ? 0 : 1)
                guard frameTokens.count == tokenStride else {
                    throw ReconstructionError.inferenceFailed(
                        "special token assembly returned \(frameTokens.count) values for frame \(fi); expected \(tokenStride)")
                }
                tokensAll[fi] = frameTokens
            }
            encodedBatches += 1
            encoderStartIndex += batchN
            report(
                "frame_encoder",
                0.10 + 0.08 * Double(encodedBatches) / Double(encoderBatchTotal),
                "Encoded \(min(encoderStartIndex, frameCount))/\(frameCount) frames")
        }
        stageTimes["frame_encoder"] = Date().timeIntervalSince(encoderStart)
        // State tensors are independent of the encoder asset: drop the ~0.6 GB
        // FP16 encoder weights before loading chunk assets.
        await runner.unload(functionName: "frame_encoder")
        sampleMemory()

        // ------------------------------------------------------------------
        // 4. Prefix prefill: chunks 0..5 over frames 0..<8, zeroed states
        // ------------------------------------------------------------------
        report("streaming", 0.18, "Prefill prefix (\(prefix) frames) through \(numChunks) chunks")
        let prefillStart = Date()
        let frameRoPE = geometry.frameRoPECosSin(frames: frameCount)
        let prefillRopeCount = prefix * tokenCount * Self.ropeDim
        let prefillGlobal = geometry.globalRoPECosSin(frameStart: 0, frames: prefix)
        guard frameRoPE.cos.count >= prefillRopeCount, frameRoPE.sin.count >= prefillRopeCount,
              prefillGlobal.cos.count == prefillRopeCount, prefillGlobal.sin.count == prefillRopeCount else {
            throw ReconstructionError.inferenceFailed("RoPE table sizes are inconsistent with geometry")
        }

        var chunkStates: [Int: CoreAIStateSet] = [:]
        var prefillTokens = Array(tokensAll[0..<prefix])
        for chunk in 0..<numChunks {
            try checkCancellation()
            let functionName = "stream_chunk_\(chunk)_prefill"
            if chunkStates[chunk] == nil {
                chunkStates[chunk] = try await runner.makeStateSet(functionName: functionName, zeroed: true)
            }
            guard let stateSet = chunkStates[chunk] else {
                throw ReconstructionError.inferenceFailed("Could not allocate states for \(functionName)")
            }
            var inputs = try await runner.makeInputs(functionName: functionName)
            let expectedTokensCount = prefix * tokenStride
            try Self.fillInput(&inputs, name: "tokens", function: functionName, count: expectedTokensCount) { idx in
                let f = idx / tokenStride
                let rem = idx - f * tokenStride
                return prefillTokens[f][rem]
            }
            try Self.fillInput(&inputs, name: "frame_rope_cos", function: functionName, count: prefillRopeCount) {
                frameRoPE.cos[$0]
            }
            try Self.fillInput(&inputs, name: "frame_rope_sin", function: functionName, count: prefillRopeCount) {
                frameRoPE.sin[$0]
            }
            try Self.fillInput(&inputs, name: "global_rope_cos", function: functionName, count: prefillRopeCount) {
                prefillGlobal.cos[$0]
            }
            try Self.fillInput(&inputs, name: "global_rope_sin", function: functionName, count: prefillRopeCount) {
                prefillGlobal.sin[$0]
            }
            let callStart = Date()
            var outputs = try await runner.run(functionName: functionName, inputs: inputs, states: stateSet)
            functionTimes[functionName, default: []].append(Date().timeIntervalSince(callStart))
            prefillTokens = try Self.consumeChunkOutputs(
                functionName: functionName,
                outputs: &outputs,
                frameIndices: Array(0..<prefix),
                tokensAll: &tokensAll,
                featuresAll: &featuresAll,
                cameraTokens: &cameraTokens,
                geometry: geometry,
                featureLayers: featureLayers)
            report(
                "streaming",
                0.18 + 0.20 * Double(chunk + 1) / Double(max(numChunks, 1)),
                "Prefill chunk \(chunk + 1)/\(numChunks)")
            // The prefill asset is used exactly once per scan; the chunk's KV
            // states live in independent NDArrays kept in `chunkStates`.
            await runner.unload(functionName: functionName)
        }
        stageTimes["prefill"] = Date().timeIntervalSince(prefillStart)
        sampleMemory()

        // ------------------------------------------------------------------
        // 5. Online streaming steps for frames i = prefix..<frameCount
        // ------------------------------------------------------------------
        let onlineStart = Date()
        let onlineCount = max(0, frameCount - prefix)
        var stepInputCache: [Int: [String: NDArray]] = [:]
        if onlineCount > 0 {
            for fi in prefix..<frameCount {
                try checkCancellation()
                if RuntimeTelemetry.isThermalStateCritical() {
                    throw ReconstructionError.inferenceFailed(
                        "Device thermal state became critical during streaming; reconstruction stopped.")
                }
                let committedAfter = fi + 1
                let maskFlat = geometry.stepAttnMask(committedAfter: committedAfter)
                guard maskFlat.count == tokenCount * capacity else {
                    throw ReconstructionError.inferenceFailed(
                        "stepAttnMask returned \(maskFlat.count) values for frame \(fi); expected \(tokenCount * capacity)")
                }
                let globalRoPE = geometry.globalRoPECosSin(frameStart: fi, frames: 1)
                let frameRopeOffset = fi * tokenCount * Self.ropeDim
                guard frameRopeOffset + tokenCount * Self.ropeDim <= frameRoPE.cos.count,
                      globalRoPE.cos.count == tokenCount * Self.ropeDim,
                      globalRoPE.sin.count == tokenCount * Self.ropeDim else {
                    throw ReconstructionError.inferenceFailed("RoPE table size mismatch for online frame \(fi)")
                }
                var chunkTokens = tokensAll[fi]
                guard chunkTokens.count == tokenStride else {
                    throw ReconstructionError.inferenceFailed(
                        "Frame \(fi) tokens are missing (have \(chunkTokens.count) values; expected \(tokenStride))")
                }

                for chunk in 0..<numChunks {
                    try checkCancellation()
                    let functionName = "stream_chunk_\(chunk)_step"
                    guard let stateSet = chunkStates[chunk] else {
                        throw ReconstructionError.inferenceFailed(
                            "Missing state set for chunk \(chunk) before online step \(fi)")
                    }
                    if stepInputCache[chunk] == nil {
                        stepInputCache[chunk] = try await runner.makeInputs(functionName: functionName, dynamicBatch: 1)
                    }
                    // Move the cached inputs out so each NDArray has a single owner
                    // and is refilled in place (no per-step COW reallocation).
                    guard var inputs = stepInputCache.removeValue(forKey: chunk) else {
                        throw ReconstructionError.inferenceFailed("Could not allocate inputs for \(functionName)")
                    }
                    let ropeCount = tokenCount * Self.ropeDim
                    let localTokens = chunkTokens
                    try Self.fillInput(&inputs, name: "tokens", function: functionName, count: tokenStride) {
                        localTokens[$0]
                    }
                    try Self.fillInput(&inputs, name: "frame_rope_cos", function: functionName, count: ropeCount) {
                        frameRoPE.cos[frameRopeOffset + $0]
                    }
                    try Self.fillInput(&inputs, name: "frame_rope_sin", function: functionName, count: ropeCount) {
                        frameRoPE.sin[frameRopeOffset + $0]
                    }
                    try Self.fillInput(&inputs, name: "global_rope_cos", function: functionName, count: ropeCount) {
                        globalRoPE.cos[$0]
                    }
                    try Self.fillInput(&inputs, name: "global_rope_sin", function: functionName, count: ropeCount) {
                        globalRoPE.sin[$0]
                    }
                    try Self.fillInput(&inputs, name: "attn_mask", function: functionName, count: tokenCount * capacity) {
                        maskFlat[$0]
                    }
                    stepInputCache[chunk] = inputs

                    let callStart = Date()
                    var outputs = try await runner.run(functionName: functionName, inputs: inputs, states: stateSet)
                    functionTimes[functionName, default: []].append(Date().timeIntervalSince(callStart))
                    let nextTokens = try Self.consumeChunkOutputs(
                        functionName: functionName,
                        outputs: &outputs,
                        frameIndices: [fi],
                        tokensAll: &tokensAll,
                        featuresAll: &featuresAll,
                        cameraTokens: &cameraTokens,
                        geometry: geometry,
                        featureLayers: featureLayers)
                    guard let next = nextTokens.first else {
                        throw ReconstructionError.inferenceFailed(
                            "\(functionName) returned no tokens for frame \(fi)")
                    }
                    chunkTokens = next
                }
                tokensAll[fi] = chunkTokens
                let done = fi - prefix + 1
                report(
                    "streaming",
                    0.38 + 0.30 * Double(done) / Double(onlineCount),
                    "Streaming frame \(fi + 1)/\(frameCount)")
            }
        }
        stageTimes["online_steps"] = Date().timeIntervalSince(onlineStart)
        // Streaming is done: release KV-cache states (~168-550 MB) and all step
        // assets (~1.2 GB FP16 for 6 chunks) before loading camera/depth heads.
        stepInputCache.removeAll()
        chunkStates.removeAll()
        tokensAll.removeAll()
        if onlineCount > 0 {
            for chunk in 0..<numChunks {
                await runner.unload(functionName: "stream_chunk_\(chunk)_step")
            }
        }
        sampleMemory()

        // ------------------------------------------------------------------
        // 6. Camera head -> host decode (ReLU fov, quaternion, intrinsics)
        // ------------------------------------------------------------------
        let cameraStart = Date()
        report("camera_head", 0.69, "Decoding \(frameCount) camera poses")
        try checkCancellation()
        var cameras: [DecodedCamera] = []
        var poseEncFlat: [Float] = []
        do {
            var inputs = try await runner.makeInputs(functionName: "camera_head", dynamicBatch: frameCount)
            for fi in 0..<frameCount where cameraTokens[fi].count != Self.featureDim {
                throw ReconstructionError.inferenceFailed(
                    "Missing camera token for frame \(fi) (have \(cameraTokens[fi].count) values; expected \(Self.featureDim))")
            }
            try Self.fillInput(
                &inputs, name: "camera_tokens", function: "camera_head", count: frameCount * Self.featureDim
            ) { idx in
                let fi = idx / Self.featureDim
                return cameraTokens[fi][idx - fi * Self.featureDim]
            }
            let cameraMask = geometry.cameraAttnMask(numFrames: frameCount)
            guard cameraMask.count == frameCount * frameCount else {
                throw ReconstructionError.inferenceFailed(
                    "cameraAttnMask returned \(cameraMask.count) values; expected \(frameCount * frameCount)")
            }
            try Self.fillInput(
                &inputs, name: "attn_mask", function: "camera_head", count: frameCount * frameCount
            ) { cameraMask[$0] }

            let callStart = Date()
            let outputs = try await runner.run(functionName: "camera_head", inputs: inputs)
            functionTimes["camera_head", default: []].append(Date().timeIntervalSince(callStart))
            guard let poseND = outputs["pose_enc"] else {
                throw ReconstructionError.inferenceFailed("camera_head returned no 'pose_enc' output")
            }
            poseEncFlat = try readFloatNDArray(poseND)
            guard poseEncFlat.count == frameCount * 9 else {
                throw ReconstructionError.inferenceFailed(
                    "camera_head pose_enc has \(poseEncFlat.count) values; expected \(frameCount * 9)")
            }
            cameras = try HostDecode.decodePoseEncodings(
                poseEncFlat, count: frameCount, width: width, height: height)
        } catch let error as ReconstructionError {
            throw error
        } catch is CancellationError {
            throw ReconstructionError.cancelled
        } catch {
            if Task.isCancelled { throw ReconstructionError.cancelled }
            throw ReconstructionError.inferenceFailed("camera_head failed: \(error.localizedDescription)")
        }
        stageTimes["camera_head"] = Date().timeIntervalSince(cameraStart)
        await runner.unload(functionName: "camera_head")
        sampleMemory()

        // ------------------------------------------------------------------
        // 7. Depth head -> host FP32 decode (depth = exp, conf = 1 + exp)
        // ------------------------------------------------------------------
        let depthStart = Date()
        report("depth_head", 0.73, "Decoding depth and confidence for \(frameCount) frames")
        try checkCancellation()
        var rawDepthMaps: [[Float]] = Array(repeating: [], count: frameCount)
        var rawConfMaps: [[Float]] = Array(repeating: [], count: frameCount)
        let depthBatch = max(1, min(Self.depthBatchSize, frameCount))
        let depthBatchTotal = (frameCount + depthBatch - 1) / depthBatch
        var depthBatchesDone = 0
        var depthStartIndex = 0
        while depthStartIndex < frameCount {
            try checkCancellation()
            let batchN = min(depthBatch, frameCount - depthStartIndex)
            var inputs = try await runner.makeInputs(functionName: "depth_head", dynamicBatch: batchN)
            for layer in featureLayers {
                let name = "feature_\(layer)"
                guard let layerFrames = featuresAll[layer] else {
                    throw ReconstructionError.inferenceFailed("Missing feature layer \(layer) for depth_head")
                }
                for b in 0..<batchN where layerFrames[depthStartIndex + b].count != featureStride {
                    throw ReconstructionError.inferenceFailed(
                        "Feature \(name) for frame \(depthStartIndex + b) has \(layerFrames[depthStartIndex + b].count) values; "
                            + "expected \(featureStride)")
                }
                let start = depthStartIndex
                try Self.fillInput(
                    &inputs, name: name, function: "depth_head", count: batchN * featureStride
                ) { idx in
                    let b = idx / featureStride
                    let rem = idx - b * featureStride
                    return layerFrames[start + b][rem]
                }
            }
            let imageStart = depthStartIndex
            try Self.fillInput(
                &inputs, name: "images", function: "depth_head", count: batchN * imagePixelStride
            ) { idx in
                let b = idx / imagePixelStride
                let rem = idx - b * imagePixelStride
                return chwImages[imageStart + b][rem]
            }

            let callStart = Date()
            let outputs = try await runner.run(functionName: "depth_head", inputs: inputs)
            functionTimes["depth_head", default: []].append(Date().timeIntervalSince(callStart))
            guard let depthND = outputs["depth_raw"], let confND = outputs["conf_raw"] else {
                throw ReconstructionError.inferenceFailed("depth_head did not return depth_raw/conf_raw")
            }
            guard elementCount(of: depthND) == batchN * hw, elementCount(of: confND) == batchN * hw else {
                throw ReconstructionError.inferenceFailed(
                    "depth_head output size mismatch: expected \(batchN * hw) values per map, "
                        + "got \(elementCount(of: depthND)) / \(elementCount(of: confND))")
            }
            let depthRaw = try readFloatNDArray(depthND)
            let confRaw = try readFloatNDArray(confND)
            for b in 0..<batchN {
                let range = (b * hw)..<((b + 1) * hw)
                rawDepthMaps[depthStartIndex + b] = Array(depthRaw[range])
                rawConfMaps[depthStartIndex + b] = Array(confRaw[range])
            }
            depthStartIndex += batchN
            depthBatchesDone += 1
            report(
                "depth_head",
                0.73 + 0.05 * Double(depthBatchesDone) / Double(depthBatchTotal),
                "Decoded \(min(depthStartIndex, frameCount))/\(frameCount) frames")
        }

        var depthMaps: [[Float]] = []
        var confMaps: [[Float]] = []
        depthMaps.reserveCapacity(frameCount)
        confMaps.reserveCapacity(frameCount)
        for fi in 0..<frameCount {
            let decoded = try HostDecode.decodeDepthConf(depthRaw: rawDepthMaps[fi], confRaw: rawConfMaps[fi])
            guard decoded.depth.count == hw, decoded.conf.count == hw else {
                throw ReconstructionError.inferenceFailed(
                    "Decoded depth map for frame \(fi) has \(decoded.depth.count) values; expected \(hw)")
            }
            depthMaps.append(decoded.depth)
            confMaps.append(decoded.conf)
        }
        stageTimes["depth_head"] = Date().timeIntervalSince(depthStart)
        sampleMemory()

        // Release inference assets, KV states and large host buffers before fusion.
        rawDepthMaps.removeAll()
        rawConfMaps.removeAll()
        featuresAll.removeAll()
        tokensAll.removeAll()
        cameraTokens.removeAll()
        chwImages.removeAll()
        stepInputCache.removeAll()
        chunkStates.removeAll()
        await runner.unloadAll()
        sampleMemory()

        // ------------------------------------------------------------------
        // 8. Sim(3) alignment to .formline VIO poses
        // ------------------------------------------------------------------
        report("alignment", 0.80, "Aligning predicted trajectory to ARKit VIO poses")
        let alignmentStart = Date()
        try checkCancellation()
        let predC2WCV = cameras.map { $0.c2wCV }
        let gtC2WGL = selectedFrames.map { $0.c2wMatrix }
        guard predC2WCV.count == gtC2WGL.count, predC2WCV.count == frameCount else {
            throw ReconstructionError.inferenceFailed("Pose / frame count mismatch before Sim(3) alignment")
        }
        let globalAlign = Sim3Alignment.alignGlobal(predC2WCV: predC2WCV, gtC2WGL: gtC2WGL)
        let windowAlign = Sim3Alignment.alignWindowed(predC2WCV: predC2WCV, gtC2WGL: gtC2WGL, halfWindow: 4)
        let alignedPoses = globalAlign.alignedC2WCV
        guard alignedPoses.count == frameCount else {
            throw ReconstructionError.inferenceFailed(
                "Sim(3) alignment returned \(alignedPoses.count) poses for \(frameCount) frames")
        }
        // Windowed local scales are positive metric scales; fall back to |global|.
        var fallbackScale: Float = 1.0
        if globalAlign.scale.isFinite && abs(globalAlign.scale) > 1e-6 {
            fallbackScale = abs(globalAlign.scale)
        }
        var depthScales: [Float] = Array(repeating: fallbackScale, count: frameCount)
        for i in 0..<frameCount where i < windowAlign.scales.count {
            let s = windowAlign.scales[i]
            if s.isFinite && s > 0 {
                depthScales[i] = s
            } else {
                warnings.append("Non-finite windowed scale for frame \(i); using global scale \(fallbackScale)")
            }
        }
        stageTimes["alignment"] = Date().timeIntervalSince(alignmentStart)

        // ------------------------------------------------------------------
        // 9. Scale depths, filter, build FusionFrames, TSDF + vertex colors
        // ------------------------------------------------------------------
        for fi in 0..<frameCount {
            let s = depthScales[fi]
            var depths = depthMaps[fi]
            for i in 0..<depths.count { depths[i] *= s }
            depthMaps[fi] = depths
        }

        // Median valid depth (sampled) drives adaptive voxel size / depth cap.
        var medianSamples: [Float] = []
        medianSamples.reserveCapacity(frameCount * 1024)
        for fi in 0..<frameCount {
            let depths = depthMaps[fi]
            var idx = 0
            while idx < depths.count {
                let v = depths[idx]
                if v.isFinite && v > 0.05 { medianSamples.append(v) }
                idx += 29
            }
        }
        let medianDepth = HostDecode.medianPositive(medianSamples) ?? 1.5

        // Confidence threshold: keep the top 85% globally (suppresses sky/flying edges).
        var allConfs: [Float] = []
        allConfs.reserveCapacity(frameCount * hw)
        for fi in 0..<frameCount {
            let confs = confMaps[fi]
            for v in confs where v.isFinite { allConfs.append(v) }
        }
        let confThreshold = HostDecode.confidenceThreshold(
            values: allConfs, keepFraction: Self.confidenceKeepFraction)
        allConfs.removeAll()

        let isObject = sessionManifest.mode == .object
        let minDepth: Float = 0.05
        let depthCap: Float = isObject
            ? min(max(medianDepth * 2.5, 0.5), 6.0)
            : min(max(medianDepth * 4.0, 4.0), 15.0)
        let voxelSize: Float = isObject
            ? min(max(medianDepth * 1.8 / 220.0, 0.0035), 0.010)
            : min(max(medianDepth * 2.6 / 220.0, 0.015), 0.045)
        let fusionOptions = FusionOptions(
            voxelSize: voxelSize, minConfidence: 0.0, maxDepth: depthCap, minDepth: minDepth)

        var fusionFrames: [FusionFrame] = []
        fusionFrames.reserveCapacity(frameCount)
        var keptPixels = 0
        var totalPixels = 0
        for fi in 0..<frameCount {
            let cam = cameras[fi]
            guard depthMaps[fi].count == hw, confMaps[fi].count == hw, rgbImages[fi].count == hw * 3 else {
                throw ReconstructionError.fusionFailed("Frame \(fi) buffers do not match \(width)x\(height)")
            }
            var depth = depthMaps[fi]
            var conf = confMaps[fi]
            for i in 0..<hw {
                totalPixels += 1
                let d = depth[i]
                let c = conf[i]
                if d.isFinite, c.isFinite, d >= minDepth, d <= depthCap, c >= confThreshold {
                    keptPixels += 1
                } else {
                    depth[i] = 0
                    conf[i] = 0
                }
            }
            fusionFrames.append(FusionFrame(
                cameraToWorld: alignedPoses[fi],
                fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy,
                width: width, height: height,
                depth: depth,
                confidence: conf,
                rgb: rgbImages[fi]))
        }
        depthMaps.removeAll()
        confMaps.removeAll()
        guard keptPixels > 0 else {
            throw ReconstructionError.fusionFailed(
                "No valid depth pixels remained after confidence/depth filtering "
                    + "(threshold \(confThreshold), depth range \(minDepth)...\(depthCap) m)")
        }

        report(
            "fusion", 0.83,
            "Fusing \(frameCount) frames (voxel \(String(format: "%.1f", voxelSize * 1000)) mm, "
                + "keeping \(Int(100.0 * Double(keptPixels) / Double(max(totalPixels, 1))))% of depth pixels)")
        let fusionStart = Date()
        try checkCancellation()
        if RuntimeTelemetry.isThermalStateCritical() {
            warnings.append("Device thermal state became critical before fusion; result may be throttled.")
        }
        var mesh: TriMesh
        do {
            let fusion = TSDFFusion(options: fusionOptions)
            var fused = try fusion.fuse(frames: fusionFrames)
            guard fused.vertexCount > 0, fused.triangleCount > 0 else {
                throw ReconstructionError.fusionFailed(
                    "TSDF fusion produced an empty mesh (\(fused.vertexCount) vertices, \(fused.triangleCount) triangles)")
            }
            report("fusion", 0.91, "Baking vertex colors from \(frameCount) frames")
            try checkCancellation()
            fused = VertexColorBaker.bake(mesh: fused, frames: fusionFrames)
            mesh = fused
        } catch let error as ReconstructionError {
            throw error
        } catch is CancellationError {
            throw ReconstructionError.cancelled
        } catch {
            if Task.isCancelled { throw ReconstructionError.cancelled }
            throw ReconstructionError.fusionFailed(error.localizedDescription)
        }
        stageTimes["fusion"] = Date().timeIntervalSince(fusionStart)
        fusionFrames.removeAll()
        rgbImages.removeAll()
        sampleMemory()

        // ------------------------------------------------------------------
        // 10. Export mesh.glb, mesh.usdz, report.json
        // ------------------------------------------------------------------
        report("export", 0.93, "Exporting mesh.glb, mesh.usdz and report.json")
        let exportStart = Date()
        try checkCancellation()
        let outputDir: URL
        do {
            outputDir = try store.outputDirectory(name: "iphone")
        } catch {
            throw ReconstructionError.inferenceFailed(
                "Could not create reconstructions/iphone: \(error.localizedDescription)")
        }
        let glbURL = outputDir.appendingPathComponent("mesh.glb")
        let usdzURL = outputDir.appendingPathComponent("mesh.usdz")
        let reportURL = outputDir.appendingPathComponent("report.json")

        do {
            try GLBWriter.write(mesh, to: glbURL)
        } catch let error as ReconstructionError {
            throw error
        } catch {
            throw ReconstructionError.fusionFailed("GLB export failed: \(error.localizedDescription)")
        }

        var usdzFinalURL: URL? = nil
        var usdzError: String? = nil
        if FileManager.default.fileExists(atPath: usdzURL.path) {
            try? FileManager.default.removeItem(at: usdzURL)
        }
        do {
            try MeshExportService.exportUSDZ(mesh: mesh, to: usdzURL)
            if FileManager.default.fileExists(atPath: usdzURL.path) {
                usdzFinalURL = usdzURL
            } else {
                usdzError = "MeshExportService.exportUSDZ returned without writing mesh.usdz"
            }
        } catch {
            usdzError = error.localizedDescription
            if FileManager.default.fileExists(atPath: usdzURL.path) {
                try? FileManager.default.removeItem(at: usdzURL)
            }
        }
        if let usdzError {
            warnings.append("USDZ export failed (mesh.glb is still available): \(usdzError)")
        }
        stageTimes["export_mesh"] = Date().timeIntervalSince(exportStart)
        sampleMemory()

        // Report JSON.
        var functionSummary: [String: Any] = [:]
        for (name, times) in functionTimes {
            let total = times.reduce(0, +)
            functionSummary[name] = [
                "calls": times.count,
                "totalSeconds": total,
                "averageSeconds": times.isEmpty ? 0 : total / Double(times.count),
            ]
        }
        let peakMemoryValue: Any = peakMemoryMB.map { $0 as Any } ?? NSNull()
        let windowATEValue: Any = windowAlign.windowATEScaled.map { Double($0) as Any } ?? NSNull()
        let usdzName: Any = usdzFinalURL != nil ? "mesh.usdz" as Any : NSNull()
        let usdzErrorValue: Any = usdzError.map { $0 as Any } ?? NSNull()
        let generatedAt = ISO8601DateFormatter().string(from: Date())
        let firstFrame = selectedFrames.first
        let totalElapsed = elapsed()

        let reportObject: [String: Any] = [
            "schemaVersion": 1,
            "generatedAt": generatedAt,
            // Top-level scalar summary (also shown by ResultView's report card).
            "frameCount": frameCount,
            "vertexCount": mesh.vertexCount,
            "triangleCount": mesh.triangleCount,
            "peakMemoryMB": peakMemoryValue,
            "usdzExported": usdzFinalURL != nil,
            "session": [
                "id": sessionManifest.id,
                "title": sessionManifest.title,
                "mode": sessionManifest.mode.rawValue,
                "capturePattern": sessionManifest.capturePattern.rawValue,
            ],
            "model": [
                "name": modelManifest.model.name,
                "precision": modelManifest.precision,
                "directory": modelDirectory.lastPathComponent,
                "geometry": [
                    "width": width,
                    "height": height,
                    "patches": patchCount,
                    "tokensPerFrame": tokenCount,
                    "prefixFrames": prefix,
                    "window": geometry.window,
                    "maxFrames": geometry.maxFrames,
                    "paddedCapacity": capacity,
                ],
            ],
            "frames": [
                "captured": sortedFrames.count,
                "selected": frameCount,
                "skipped": sortedFrames.count - frameCount,
                "selectedIndices": selectedFrames.map { $0.index },
                "sourceWidth": firstFrame?.width ?? 0,
                "sourceHeight": firstFrame?.height ?? 0,
            ],
            "elapsedSeconds": totalElapsed,
            "timingsSeconds": stageTimes,
            "functionCalls": functionSummary,
            "memory": [
                "peakFootprintMB": peakMemoryValue,
                "method": "max of phys_footprint samples at stage boundaries",
            ],
            "thermal": [
                "start": thermalAtStartName,
                "end": RuntimeTelemetry.currentThermalStateName(),
            ],
            "alignment": [
                "globalScale": Double(globalAlign.scale),
                "globalScaleAbs": Double(fallbackScale),
                "ateRMSE": Double(globalAlign.ateRMSE),
                "windowATEScaled": windowATEValue,
                "depthScales": depthScales.map { Double($0) },
                "cameraConvention": "OpenCV c2w (x-right, y-down, z-forward); .formline VIO poses flipped with diag(1,-1,-1,1) internally",
            ],
            "depthFilter": [
                "confidenceKeepFraction": Self.confidenceKeepFraction,
                "confidenceThreshold": Double(confThreshold),
                "minDepthMeters": Double(minDepth),
                "maxDepthMeters": Double(depthCap),
                "medianDepthMeters": Double(medianDepth),
                "keptPixelFraction": totalPixels > 0 ? Double(keptPixels) / Double(totalPixels) : 0.0,
            ],
            "fusion": [
                "voxelSizeMeters": Double(voxelSize),
                "truncationVoxels": Double(fusionOptions.truncationVoxels),
                "taubinIterations": fusionOptions.taubinIterations,
                "frameCount": frameCount,
                "vertices": mesh.vertexCount,
                "triangles": mesh.triangleCount,
                "hasVertexColors": mesh.colors != nil,
                "hasNormals": mesh.normals != nil,
            ],
            "outputs": [
                "glb": "mesh.glb",
                "usdz": usdzName,
                "usdzError": usdzErrorValue,
            ],
            "warnings": warnings,
        ]

        var finalReportURL: URL? = nil
        do {
            let data = try JSONSerialization.data(
                withJSONObject: reportObject,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            try SessionStore.atomicWrite(data, to: reportURL)
            finalReportURL = reportURL
        } catch {
            warnings.append("Failed to write report.json: \(error.localizedDescription)")
        }

        let finalElapsed = elapsed()
        report(
            "done", 1.0,
            "Reconstruction complete: \(mesh.vertexCount) vertices, \(mesh.triangleCount) triangles")
        return ReconstructionResult(
            outputDirectory: outputDir,
            glbURL: glbURL,
            usdzURL: usdzFinalURL,
            reportURL: finalReportURL,
            frameCount: frameCount,
            vertexCount: mesh.vertexCount,
            triangleCount: mesh.triangleCount,
            elapsedSeconds: finalElapsed,
            peakMemoryMB: peakMemoryMB)
    }

    // MARK: - Tensor helpers

    /// Fills one named input NDArray from a logical-element generator, validating
    /// that the manifest/descriptor element count matches the expected count.
    private static func fillInput(
        _ inputs: inout [String: NDArray],
        name: String,
        function: String,
        count: Int,
        generator: (Int) -> Float
    ) throws {
        guard let capacity = inputs[name].map({ elementCount(of: $0) }) else {
            throw ReconstructionError.invalidManifest(
                "Function '\(function)' manifest declares no input named '\(name)'")
        }
        guard capacity == count else {
            throw ReconstructionError.invalidManifest(
                "Function '\(function)' input '\(name)' resolves to \(capacity) elements; expected \(count)")
        }
        // Move the array out (sole owner) and fill in place, then put it back.
        guard var array = inputs.removeValue(forKey: name) else {
            throw ReconstructionError.invalidManifest(
                "Function '\(function)' manifest declares no input named '\(name)'")
        }
        try fillFloatNDArray(&array, count: count, using: generator)
        inputs[name] = array
    }

    /// Reads a chunk function's outputs into per-frame host tensors:
    /// `tokens` `[n,T,1024]`, optional `feature_{layer}` `[n,T,2048]` for the
    /// manifest feature layers, and optional `camera_token` `[n,2048]`.
    /// Returns the output tokens split per frame (input for the next chunk).
    private static func consumeChunkOutputs(
        functionName: String,
        outputs: inout [String: NDArray],
        frameIndices: [Int],
        tokensAll: inout [[Float]],
        featuresAll: inout [Int: [[Float]]],
        cameraTokens: inout [[Float]],
        geometry: LingBotGeometry,
        featureLayers: [Int]
    ) throws -> [[Float]] {
        let n = frameIndices.count
        let tokenPerFrame = geometry.tokensPerFrame * tokenDim
        let featurePerFrame = geometry.tokensPerFrame * featureDim

        guard let tokensND = outputs.removeValue(forKey: "tokens") else {
            throw ReconstructionError.inferenceFailed("Function '\(functionName)' returned no 'tokens' output")
        }
        let tokenElements = elementCount(of: tokensND)
        guard tokenElements == n * tokenPerFrame else {
            throw ReconstructionError.inferenceFailed(
                "Function '\(functionName)' tokens output has \(tokenElements) values; expected \(n * tokenPerFrame)")
        }
        let tokenFlat = try readFloatNDArray(tokensND)
        var frameTokens: [[Float]] = []
        frameTokens.reserveCapacity(n)
        for k in 0..<n {
            let fi = frameIndices[k]
            guard fi >= 0, fi < tokensAll.count else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' frame index \(fi) out of range 0..<\(tokensAll.count)")
            }
            let slice = Array(tokenFlat[(k * tokenPerFrame)..<((k + 1) * tokenPerFrame)])
            tokensAll[fi] = slice
            frameTokens.append(slice)
        }

        for layer in featureLayers {
            let key = "feature_\(layer)"
            guard let featureND = outputs.removeValue(forKey: key) else { continue }
            let featureElements = elementCount(of: featureND)
            guard featureElements == n * featurePerFrame else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' output '\(key)' has \(featureElements) values; expected \(n * featurePerFrame)")
            }
            let flat = try readFloatNDArray(featureND)
            if featuresAll[layer] == nil {
                featuresAll[layer] = Array(repeating: [], count: tokensAll.count)
            }
            for k in 0..<n {
                let fi = frameIndices[k]
                guard fi >= 0, fi < tokensAll.count else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(functionName)' frame index \(fi) out of range for '\(key)'")
                }
                featuresAll[layer]![fi] = Array(flat[(k * featurePerFrame)..<((k + 1) * featurePerFrame)])
            }
        }

        if let cameraND = outputs.removeValue(forKey: "camera_token") {
            let cameraElements = elementCount(of: cameraND)
            guard cameraElements == n * featureDim else {
                throw ReconstructionError.inferenceFailed(
                    "Function '\(functionName)' camera_token has \(cameraElements) values; expected \(n * featureDim)")
            }
            let flat = try readFloatNDArray(cameraND)
            for k in 0..<n {
                let fi = frameIndices[k]
                guard fi >= 0, fi < cameraTokens.count else {
                    throw ReconstructionError.inferenceFailed(
                        "Function '\(functionName)' frame index \(fi) out of range for camera_token")
                }
                cameraTokens[fi] = Array(flat[(k * featureDim)..<((k + 1) * featureDim)])
            }
        }
        return frameTokens
    }
}
