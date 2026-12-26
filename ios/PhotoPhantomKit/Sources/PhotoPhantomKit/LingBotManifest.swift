// Core AI export manifest (schema v1), model bundle discovery/validation,
// and LingBot special-token binary reader (Phase 2 contract).
// Pure Swift + Foundation only.
import Foundation

// MARK: - JSON value / shape dims

/// Minimal arbitrary JSON value (used for the manifest `extra` object).
public enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported JSON value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .string(let value): try container.encode(value)
        case .array(let value): try container.encode(value)
        case .object(let value): try container.encode(value)
        }
    }
}

/// Manifest tensor dimension: an integer or a symbolic name such as `"n"`.
public enum ShapeDim: Equatable, Sendable, CustomStringConvertible {
    case int(Int)
    case symbol(String)

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(String.self) {
            self = .symbol(value)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "ShapeDim must be int or string")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .int(let value): try container.encode(value)
        case .symbol(let value): try container.encode(value)
        }
    }

    public var intValue: Int? {
        if case .int(let value) = self { return value }
        return nil
    }

    public var symbolValue: String? {
        if case .symbol(let value) = self { return value }
        return nil
    }

    public var description: String {
        switch self {
        case .int(let value): return String(value)
        case .symbol(let value): return value
        }
    }
}

extension ShapeDim: Codable {}

// MARK: - Manifest sections

public struct TensorSpec: Codable, Equatable, Sendable {
    public var name: String
    public var shape: [ShapeDim]
    public var dtype: String

    public init(name: String, shape: [ShapeDim], dtype: String) {
        self.name = name
        self.shape = shape
        self.dtype = dtype
    }
}

public struct ModelFunctionSpec: Codable, Equatable, Sendable {
    public var name: String
    public var entrypoint: String
    public var asset: String
    public var inputs: [TensorSpec]
    public var states: [TensorSpec]
    public var outputs: [TensorSpec]
    public var notes: String?

    public init(name: String, entrypoint: String = "main", asset: String,
                inputs: [TensorSpec], states: [TensorSpec], outputs: [TensorSpec], notes: String? = nil) {
        self.name = name
        self.entrypoint = entrypoint
        self.asset = asset
        self.inputs = inputs
        self.states = states
        self.outputs = outputs
        self.notes = notes
    }
}

public struct AssetSpec: Codable, Equatable, Sendable {
    public var path: String
    public var bytes: Int?
    public var sha256: String?
    public var function: String?

    public init(path: String, bytes: Int? = nil, sha256: String? = nil, function: String? = nil) {
        self.path = path
        self.bytes = bytes
        self.sha256 = sha256
        self.function = function
    }
}

public struct ModelInfo: Codable, Equatable, Sendable {
    public var name: String
    public var sourceRepo: String?
    public var sourceSha256: String?
    public var upstreamCommit: String?

    private enum CodingKeys: String, CodingKey {
        case name
        case sourceRepo = "source_repo"
        case sourceSha256 = "source_sha256"
        case upstreamCommit = "upstream_commit"
    }

    public init(name: String, sourceRepo: String? = nil, sourceSha256: String? = nil, upstreamCommit: String? = nil) {
        self.name = name
        self.sourceRepo = sourceRepo
        self.sourceSha256 = sourceSha256
        self.upstreamCommit = upstreamCommit
    }
}

public struct ModelGeometry: Codable, Equatable, Sendable {
    public var width: Int
    public var height: Int
    public var patchesPerFrame: Int
    public var tokensPerFrame: Int

    private enum CodingKeys: String, CodingKey {
        case width, height
        case patchesPerFrame = "patches_per_frame"
        case tokensPerFrame = "tokens_per_frame"
    }

    public init(width: Int, height: Int, patchesPerFrame: Int, tokensPerFrame: Int) {
        self.width = width
        self.height = height
        self.patchesPerFrame = patchesPerFrame
        self.tokensPerFrame = tokensPerFrame
    }
}

public struct CacheCounts: Codable, Equatable, Sendable {
    public var patchesPerFrame: Int
    public var tokensPerFrame: Int
    public var prefixPatchSlots: Int
    public var windowPatchSlots: Int
    public var specialSlots: Int
    public var activeTotalCapacity: Int
    public var paddedTotalCapacity: Int

    private enum CodingKeys: String, CodingKey {
        case patchesPerFrame = "patches_per_frame"
        case tokensPerFrame = "tokens_per_frame"
        case prefixPatchSlots = "prefix_patch_slots"
        case windowPatchSlots = "window_patch_slots"
        case specialSlots = "special_slots"
        case activeTotalCapacity = "active_total_capacity"
        case paddedTotalCapacity = "padded_total_capacity"
    }

    public init(patchesPerFrame: Int, tokensPerFrame: Int, prefixPatchSlots: Int,
                windowPatchSlots: Int, specialSlots: Int, activeTotalCapacity: Int, paddedTotalCapacity: Int) {
        self.patchesPerFrame = patchesPerFrame
        self.tokensPerFrame = tokensPerFrame
        self.prefixPatchSlots = prefixPatchSlots
        self.windowPatchSlots = windowPatchSlots
        self.specialSlots = specialSlots
        self.activeTotalCapacity = activeTotalCapacity
        self.paddedTotalCapacity = paddedTotalCapacity
    }
}

public struct ModelSequence: Codable, Equatable, Sendable {
    public var prefixFrames: Int
    public var window: Int
    public var maxFrames: Int
    public var capacity: CacheCounts

    private enum CodingKeys: String, CodingKey {
        case prefixFrames = "prefix_frames"
        case window
        case maxFrames = "max_frames"
        case capacity
    }

    public init(prefixFrames: Int, window: Int, maxFrames: Int, capacity: CacheCounts) {
        self.prefixFrames = prefixFrames
        self.window = window
        self.maxFrames = maxFrames
        self.capacity = capacity
    }
}

public struct ModelPartition: Codable, Equatable, Sendable {
    public var numChunks: Int
    public var chunkLayers: Int
    public var featureLayers: [Int]
    public var stateLayout: String

    private enum CodingKeys: String, CodingKey {
        case numChunks = "num_chunks"
        case chunkLayers = "chunk_layers"
        case featureLayers = "feature_layers"
        case stateLayout = "state_layout"
    }

    public init(numChunks: Int, chunkLayers: Int, featureLayers: [Int], stateLayout: String) {
        self.numChunks = numChunks
        self.chunkLayers = chunkLayers
        self.featureLayers = featureLayers
        self.stateLayout = stateLayout
    }
}

public struct ModelManifest: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var model: ModelInfo
    public var precision: String
    public var geometry: ModelGeometry
    public var sequence: ModelSequence
    public var partition: ModelPartition
    public var functions: [ModelFunctionSpec]
    public var assets: [AssetSpec]
    public var extra: JSONValue?

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case model, precision, geometry, sequence, partition, functions, assets, extra
    }

    public init(schemaVersion: Int = 1, model: ModelInfo, precision: String, geometry: ModelGeometry,
                sequence: ModelSequence, partition: ModelPartition, functions: [ModelFunctionSpec],
                assets: [AssetSpec], extra: JSONValue? = nil) {
        self.schemaVersion = schemaVersion
        self.model = model
        self.precision = precision
        self.geometry = geometry
        self.sequence = sequence
        self.partition = partition
        self.functions = functions
        self.assets = assets
        self.extra = extra
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        model = try c.decode(ModelInfo.self, forKey: .model)
        precision = try c.decode(String.self, forKey: .precision)
        geometry = try c.decode(ModelGeometry.self, forKey: .geometry)
        sequence = try c.decode(ModelSequence.self, forKey: .sequence)
        partition = try c.decode(ModelPartition.self, forKey: .partition)
        functions = try c.decode([ModelFunctionSpec].self, forKey: .functions)
        assets = try c.decodeIfPresent([AssetSpec].self, forKey: .assets) ?? []
        extra = try c.decodeIfPresent(JSONValue.self, forKey: .extra)
    }
}

// MARK: - Validation report / bundle

public struct ModelValidationReport: Equatable, Sendable {
    public var ok: Bool
    public var missingAssets: [String]
    public var totalBytes: Int
    public var warnings: [String]

    public init(ok: Bool, missingAssets: [String], totalBytes: Int, warnings: [String]) {
        self.ok = ok
        self.missingAssets = missingAssets
        self.totalBytes = totalBytes
        self.warnings = warnings
    }
}

public enum ModelBundleError: Error, LocalizedError, Sendable {
    case manifestNotFound(URL)
    case invalidManifest(String)
    case unsupportedSchemaVersion(Int)
    case missingAssets([String])
    case unknownFunction(String)
    case missingAsset(String)
    case invalidAssetPath(String)

    public var errorDescription: String? {
        switch self {
        case .manifestNotFound(let url):
            return "No manifest.json found at \(url.path)"
        case .invalidManifest(let detail):
            return "Invalid manifest.json: \(detail)"
        case .unsupportedSchemaVersion(let version):
            return "Unsupported manifest schema_version \(version) (expected 1)"
        case .missingAssets(let paths):
            return "Missing model assets: \(paths.joined(separator: ", "))"
        case .unknownFunction(let name):
            return "Manifest has no function named \(name)"
        case .missingAsset(let path):
            return "Asset missing on disk: \(path)"
        case .invalidAssetPath(let path):
            return "Asset path escapes bundle directory: \(path)"
        }
    }
}

/// A validated Core AI model directory (`manifest.json` + assets).
public struct ModelBundle: Sendable {
    public let directory: URL
    public let manifest: ModelManifest

    public var precision: String { manifest.precision }

    public init(directory: URL) throws {
        self.directory = directory
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let fm = FileManager.default
        guard fm.fileExists(atPath: manifestURL.path) else {
            throw ModelBundleError.manifestNotFound(manifestURL)
        }
        let decoded: ModelManifest
        do {
            let data = try Data(contentsOf: manifestURL)
            decoded = try JSONDecoder().decode(ModelManifest.self, from: data)
        } catch {
            throw ModelBundleError.invalidManifest(String(describing: error))
        }
        guard decoded.schemaVersion == 1 else {
            throw ModelBundleError.unsupportedSchemaVersion(decoded.schemaVersion)
        }
        self.manifest = decoded
        let report = try validate()
        if !report.missingAssets.isEmpty {
            throw ModelBundleError.missingAssets(report.missingAssets)
        }
    }

    public func function(named name: String) throws -> ModelFunctionSpec {
        guard let fn = manifest.functions.first(where: { $0.name == name }) else {
            throw ModelBundleError.unknownFunction(name)
        }
        return fn
    }

    /// Resolves the function's asset path relative to `directory` (file or `.aimodel` dir).
    public func assetURL(for functionName: String) throws -> URL {
        let fn = try function(named: functionName)
        let url = try resolvedAssetURL(relativePath: fn.asset)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ModelBundleError.missingAsset(fn.asset)
        }
        return url
    }

    /// Re-checks assets on disk and reports missing paths, sizes and warnings.
    public func validate() throws -> ModelValidationReport {
        let fm = FileManager.default
        var missing: [String] = []
        var warnings: [String] = []
        var totalBytes = 0
        if manifest.assets.isEmpty {
            warnings.append("manifest declares no assets (pending export or dry-run manifest)")
        }
        for asset in manifest.assets {
            let url: URL
            do {
                url = try resolvedAssetURL(relativePath: asset.path)
            } catch {
                missing.append(asset.path)
                continue
            }
            guard fm.fileExists(atPath: url.path) else {
                missing.append(asset.path)
                continue
            }
            let actual = ModelBundle.pathBytes(url)
            totalBytes += actual
            if let expected = asset.bytes, expected != actual {
                warnings.append("size mismatch for \(asset.path): manifest \(expected), disk \(actual)")
            }
        }
        return ModelValidationReport(
            ok: missing.isEmpty,
            missingAssets: missing,
            totalBytes: totalBytes,
            warnings: warnings
        )
    }

    /// Finds directories containing `manifest.json` under `documents` (e.g. `Documents/LingBotModels/fp16`).
    public static func discover(in documents: URL) -> [URL] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: documents.path) else { return [] }
        guard let enumerator = fm.enumerator(
            at: documents,
            includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return [] }

        let rootPath = documents.standardizedFileURL.path
        var found: [URL] = []
        for case let url as URL in enumerator {
            let ext = url.pathExtension.lowercased()
            if ext == "formline" || ext == "aimodel" {
                enumerator.skipDescendants()
                continue
            }
            guard url.lastPathComponent == "manifest.json" else { continue }
            let parent = url.deletingLastPathComponent()
            let parentPath = parent.standardizedFileURL.path
            let relative: String
            if parentPath == rootPath {
                relative = ""
            } else if parentPath.hasPrefix(rootPath.hasSuffix("/") ? rootPath : rootPath + "/") {
                relative = String(parentPath.dropFirst(rootPath.count))
            } else {
                continue
            }
            let depth = relative.split(separator: "/").count
            if depth > 4 { continue }
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), !isDir.boolValue {
                found.append(parent)
            }
        }
        return found.sorted { $0.path < $1.path }
    }

    // MARK: Helpers

    private func resolvedAssetURL(relativePath: String) throws -> URL {
        let root = directory.standardizedFileURL
        let candidate = URL(fileURLWithPath: relativePath, relativeTo: root).standardizedFileURL
        let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
        if candidate.path != root.path && !candidate.path.hasPrefix(rootPath) {
            throw ModelBundleError.invalidAssetPath(relativePath)
        }
        return candidate
    }

    static func pathBytes(_ url: URL) -> Int {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue {
            let attrs = try? fm.attributesOfItem(atPath: url.path)
            return (attrs?[.size] as? NSNumber)?.intValue ?? 0
        }
        var total = 0
        if let enumerator = fm.enumerator(at: url, includingPropertiesForKeys: [.isRegularFileKey], options: []) {
            for case let file as URL in enumerator {
                let values = try? file.resourceValues(forKeys: [.isRegularFileKey])
                if values?.isRegularFile == true {
                    let attrs = try? fm.attributesOfItem(atPath: file.path)
                    total += (attrs?[.size] as? NSNumber)?.intValue ?? 0
                }
            }
        }
        return total
    }
}

// MARK: - LingBot special tokens (specials.bin)

public enum LingBotSpecialsError: Error, LocalizedError, Sendable {
    case invalidSize(Int)
    case invalidPatches(String)

    public var errorDescription: String? {
        switch self {
        case .invalidSize(let count):
            return "specials.bin must be 40960 bytes (10 x 1024 float32), got \(count)"
        case .invalidPatches(let detail):
            return "Invalid patches for frameTokens: \(detail)"
        }
    }
}

/// Loads `specials.bin` (10 rows x 1024 float32 LE: camera[0], camera[1],
/// register[0,0..3], register[1,0..3]) and assembles natural-order frame tokens.
public struct LingBotSpecials: Sendable, Equatable {
    /// 2 rows of 1024: row 0 = prefix-first-frame variant, row 1 = all later frames.
    public var camera: [Float]
    /// 2 variants x 4 register tokens x 1024.
    public var register: [Float]

    public static let specialCount = 5
    public static let dim = 1024
    public static let cameraCount = 2 * 1024
    public static let registerCount = 2 * 4 * 1024
    public static let byteCount = (2 + 2 * 4) * 1024 * 4  // 40_960

    public init(camera: [Float], register: [Float]) {
        precondition(camera.count == Self.cameraCount, "camera must have 2*1024 floats")
        precondition(register.count == Self.registerCount, "register must have 2*4*1024 floats")
        self.camera = camera
        self.register = register
    }

    public init(data: Data) throws {
        guard data.count == Self.byteCount else {
            throw LingBotSpecialsError.invalidSize(data.count)
        }
        var rows = [Float](repeating: 0, count: 10 * Self.dim)
        data.withUnsafeBytes { raw in
            for i in 0..<(10 * Self.dim) {
                let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                rows[i] = Float(bitPattern: bits)
            }
        }
        self.camera = Array(rows[0..<2048])
        self.register = Array(rows[2048..<10240])
    }

    public init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    /// Loads `specials.bin` next to `manifest.json` in a bundle directory.
    public init(bundleDirectory: URL) throws {
        try self.init(contentsOf: bundleDirectory.appendingPathComponent("specials.bin"))
    }

    /// Convenience alias for `init(bundleDirectory:)`.
    public init(directory: URL) throws {
        try self.init(bundleDirectory: directory)
    }

    public init(bundle: ModelBundle) throws {
        try self.init(bundleDirectory: bundle.directory)
    }

    public static func load(from url: URL) throws -> LingBotSpecials {
        try LingBotSpecials(contentsOf: url)
    }

    public static func load(fromDirectory directory: URL) throws -> LingBotSpecials {
        try LingBotSpecials(bundleDirectory: directory)
    }

    /// Natural-order tokens `[n, T, 1024]` flattened: per frame 5 specials
    /// (camera, reg0..3) then P patches. Mirrors Python `build_frame_tokens`.
    public func frameTokens(patches: [Float], n: Int, start: Int) -> [Float] {
        precondition(n > 0, "n must be positive")
        precondition(start >= 0, "start must be non-negative")
        let block = n * Self.dim
        precondition(patches.count % block == 0, "patches count must be n * P * 1024")
        let p = patches.count / block
        let tokensPerFrame = Self.specialCount + p
        var out = [Float](repeating: 0, count: n * tokensPerFrame * Self.dim)

        for f in 0..<n {
            let variant = (start == 0 && f == 0) ? 0 : 1
            let dstBase = f * tokensPerFrame * Self.dim
            let camSrc = variant * Self.dim
            out.replaceSubrange((dstBase)..<(dstBase + Self.dim),
                                with: camera[camSrc..<(camSrc + Self.dim)])
            let regVariantBase = variant * 4 * Self.dim
            for r in 0..<4 {
                let dst = dstBase + (1 + r) * Self.dim
                let src = regVariantBase + r * Self.dim
                out.replaceSubrange(dst..<(dst + Self.dim), with: register[src..<(src + Self.dim)])
            }
            let patchDst = dstBase + Self.specialCount * Self.dim
            let patchSrc = f * p * Self.dim
            out.replaceSubrange(patchDst..<(patchDst + p * Self.dim),
                                with: patches[patchSrc..<(patchSrc + p * Self.dim)])
        }
        return out
    }
}
