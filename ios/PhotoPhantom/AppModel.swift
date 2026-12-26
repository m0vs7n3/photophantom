// App-wide state: scan library, active LingBot model bundle and reconstruction service.
// @MainActor so every SwiftUI view can read/mutate it directly.
import Foundation
import Combine
import PhotoPhantomKit

// MARK: - Model status

enum ModelStatus: Equatable {
    case missing(directory: String)
    case invalid(directory: String, message: String)
    case incomplete(directory: String, missing: [String], totalBytes: Int)
    case validated(directory: String, precision: String, totalBytes: Int, warnings: [String])

    var isValid: Bool {
        if case .validated = self { return true }
        return false
    }

    var badgeText: String {
        switch self {
        case .missing: return "Model missing"
        case .invalid: return "Model invalid"
        case .incomplete: return "Model incomplete"
        case .validated: return "Model ready"
        }
    }
}

/// Display-ready summary of a model bundle directory found under Documents.
struct ModelBundleSummary: Identifiable {
    let directory: URL
    let relativePath: String
    let precision: String
    let geometryText: String?
    let limitsText: String?
    let functionCount: Int?
    let isValid: Bool
    let missingAssets: [String]
    let totalBytes: Int
    let warnings: [String]
    let errorMessage: String?

    var id: String { directory.standardizedFileURL.path }
    var displayName: String { directory.lastPathComponent }
}

// MARK: - Reconstruction artifacts

/// Mesh/report files produced by on-device (or Mac) reconstruction inside a `.formline` bundle.
struct ReconstructionArtifacts: Equatable {
    let bundleURL: URL
    let tier: String
    let usdzURL: URL?
    let glbURL: URL?
    let reportURL: URL?

    var hasMesh: Bool { usdzURL != nil || glbURL != nil }
    var primaryMeshURL: URL? { usdzURL ?? glbURL }
}

extension ReconstructionArtifacts {
    /// Locates `reconstructions/<tier>/mesh.usdz|mesh.glb|report.json`, preferring `iphone`.
    static func locate(in bundleURL: URL) -> ReconstructionArtifacts {
        let fm = FileManager.default
        let reconRoot = bundleURL.appendingPathComponent("reconstructions", isDirectory: true)
        var tiers: [String] = ["iphone"]
        if let children = try? fm.contentsOfDirectory(
            at: reconRoot,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for name in children.map({ $0.lastPathComponent }).sorted() where !tiers.contains(name) {
                tiers.append(name)
            }
        }
        for tier in tiers {
            let dir = reconRoot.appendingPathComponent(tier, isDirectory: true)
            let usdz = dir.appendingPathComponent("mesh.usdz")
            let glb = dir.appendingPathComponent("mesh.glb")
            let report = dir.appendingPathComponent("report.json")
            let hasUSDZ = fm.fileExists(atPath: usdz.path)
            let hasGLB = fm.fileExists(atPath: glb.path)
            if hasUSDZ || hasGLB {
                return ReconstructionArtifacts(
                    bundleURL: bundleURL,
                    tier: tier,
                    usdzURL: hasUSDZ ? usdz : nil,
                    glbURL: hasGLB ? glb : nil,
                    reportURL: fm.fileExists(atPath: report.path) ? report : nil
                )
            }
        }
        return ReconstructionArtifacts(bundleURL: bundleURL, tier: "iphone", usdzURL: nil, glbURL: nil, reportURL: nil)
    }
}

// MARK: - Formatting helpers

enum PhotoPhantomFormat {
    static func bytes(_ bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    static func duration(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "—" }
        if seconds < 1 { return "\(Int((seconds * 1000).rounded())) ms" }
        if seconds < 60 { return String(format: "%.1f s", seconds) }
        let total = Int(seconds.rounded())
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

// MARK: - AppModel

@MainActor
final class AppModel: ObservableObject {
    /// On-device reconstruction backend (`OnDeviceReconstructionService` in CoreAI/).
    let service: any ReconstructionService
    /// App Documents directory (scan library root and model bundle location).
    let documentsURL: URL
    /// `.formline` scan library rooted at Documents.
    let library: ScanLibrary
    /// Default model bundle: Documents/LingBotModels/fp16.
    let defaultModelDirectory: URL
    /// Parent folder for exported bundles: Documents/LingBotModels.
    let modelBundlesRootURL: URL

    @Published private(set) var scans: [ScanItem] = []
    @Published private(set) var modelStatus: ModelStatus
    @Published private(set) var discoveredBundles: [ModelBundleSummary] = []
    @Published private(set) var selectedModelRelativePath: String?
    @Published private(set) var activeModelDirectory: URL
    @Published private(set) var availableDiskMB: Double = 0
    @Published var lastError: String?

    static let selectedModelDefaultsKey = "PhotoPhantom.selectedModelRelativePath"

    init(service: any ReconstructionService = OnDeviceReconstructionService()) {
        self.service = service

        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        self.documentsURL = docs
        self.library = ScanLibrary(rootURL: docs)

        let modelsRoot = docs.appendingPathComponent("LingBotModels", isDirectory: true)
        self.modelBundlesRootURL = modelsRoot
        let defaultDir = modelsRoot.appendingPathComponent("fp16", isDirectory: true)
        self.defaultModelDirectory = defaultDir

        // Restore the previously selected bundle (stored relative to Documents when possible).
        let saved = UserDefaults.standard.string(forKey: Self.selectedModelDefaultsKey)
        var resolvedDir = defaultDir
        var resolvedSaved: String?
        if let saved, !saved.isEmpty {
            let candidate: URL
            if saved.hasPrefix("/") {
                candidate = URL(fileURLWithPath: saved, isDirectory: true)
            } else {
                candidate = docs.appendingPathComponent(saved, isDirectory: true)
            }
            if fm.fileExists(atPath: candidate.appendingPathComponent("manifest.json").path) {
                resolvedDir = candidate
                resolvedSaved = saved
            }
        }
        self.activeModelDirectory = resolvedDir
        self.selectedModelRelativePath = resolvedSaved
        self.modelStatus = .missing(directory: resolvedDir.path)

        refreshAll()
    }

    /// Directory passed to `ReconstructionService.reconstruct(store:modelDirectory:progress:)`.
    var modelDirectory: URL { activeModelDirectory }

    // MARK: Refresh

    func refreshAll() {
        refreshScans()
        refreshAvailableDisk()
        discoverModelBundles()
        refreshModelStatus()
    }

    func refreshScans() {
        do {
            scans = try library.list()
        } catch {
            lastError = "Could not load scans: \(error.localizedDescription)"
        }
    }

    func refreshAvailableDisk() {
        availableDiskMB = ScanLibrary.availableDiskMB()
    }

    /// Re-discovers model bundles under Documents (e.g. Documents/LingBotModels/fp16).
    func discoverModelBundles() {
        let fm = FileManager.default
        var directories: [URL] = []
        var seen = Set<String>()

        func add(_ url: URL) {
            let dir = url.lastPathComponent == "manifest.json" ? url.deletingLastPathComponent() : url
            let standardized = dir.standardizedFileURL
            guard !seen.contains(standardized.path) else { return }
            guard fm.fileExists(atPath: standardized.appendingPathComponent("manifest.json").path) else { return }
            seen.insert(standardized.path)
            directories.append(standardized)
        }

        // Contract discovery (recursive under Documents, e.g. Documents/LingBotModels/fp16).
        for url in ModelBundle.discover(in: documentsURL) {
            add(url)
        }
        // Defensive fallbacks in case a bundle sits directly under Documents or LingBotModels root.
        add(defaultModelDirectory)
        add(modelBundlesRootURL)
        if let children = try? fm.contentsOfDirectory(
            at: modelBundlesRootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for child in children {
                add(child)
            }
        }
        // Include the currently selected bundle even if it lives outside Documents.
        add(activeModelDirectory)

        discoveredBundles = directories
            .map { summarize(directory: $0) }
            .sorted { lhs, rhs in
                if lhs.displayName != rhs.displayName {
                    return lhs.displayName.localizedCaseInsensitiveCompare(rhs.displayName) == .orderedAscending
                }
                return lhs.relativePath < rhs.relativePath
            }
    }

    /// Validates the active model directory and publishes a `ModelStatus`.
    func refreshModelStatus() {
        let dir = activeModelDirectory
        let manifestURL = dir.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            modelStatus = .missing(directory: dir.path)
            return
        }
        do {
            let bundle = try ModelBundle(directory: dir)
            let report = try bundle.validate()
            if report.ok {
                modelStatus = .validated(
                    directory: dir.path,
                    precision: bundle.precision,
                    totalBytes: report.totalBytes,
                    warnings: report.warnings
                )
            } else {
                modelStatus = .incomplete(directory: dir.path, missing: report.missingAssets, totalBytes: report.totalBytes)
            }
        } catch let error as ModelBundleError {
            if case .missingAssets(let paths) = error {
                modelStatus = .incomplete(directory: dir.path, missing: paths, totalBytes: 0)
            } else {
                modelStatus = .invalid(directory: dir.path, message: error.localizedDescription)
            }
        } catch {
            modelStatus = .invalid(directory: dir.path, message: error.localizedDescription)
        }
    }

    // MARK: Model selection

    /// Makes `directory` the active model bundle and persists the choice in UserDefaults.
    func selectModelBundle(at directory: URL) {
        let standardized = directory.standardizedFileURL
        let relative = Self.relativePath(of: standardized, under: documentsURL)
        selectedModelRelativePath = relative
        UserDefaults.standard.set(relative, forKey: Self.selectedModelDefaultsKey)
        activeModelDirectory = standardized
        refreshModelStatus()
    }

    func resetModelSelectionToDefault() {
        selectedModelRelativePath = nil
        UserDefaults.standard.removeObject(forKey: Self.selectedModelDefaultsKey)
        activeModelDirectory = defaultModelDirectory
        refreshModelStatus()
    }

    // MARK: Scan library operations

    /// Creates a new `.formline` bundle (and initial manifest) for capture.
    func createSession(mode: ScanMode) throws -> SessionStore {
        let store = try library.createSession(mode: mode, title: nil)
        refreshScans()
        return store
    }

    func delete(_ item: ScanItem) {
        do {
            try library.delete(item)
            refreshScans()
        } catch {
            lastError = "Could not delete “\(item.title)”: \(error.localizedDescription)"
        }
    }

    func rename(_ item: ScanItem, to newTitle: String) {
        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            lastError = "Scan title must not be empty."
            return
        }
        do {
            try library.rename(item, to: trimmed)
            refreshScans()
        } catch {
            lastError = "Could not rename “\(item.title)”: \(error.localizedDescription)"
        }
    }

    /// Returns the mesh/report artifacts (reconstructions/iphone/...) of a scan.
    func artifacts(for item: ScanItem) -> ReconstructionArtifacts {
        ReconstructionArtifacts.locate(in: item.bundleURL)
    }

    func artifacts(forBundleURL bundleURL: URL) -> ReconstructionArtifacts {
        ReconstructionArtifacts.locate(in: bundleURL)
    }

    // MARK: Reconstruction

    /// Runs on-device reconstruction through the injected service, then refreshes the library.
    func reconstruct(
        store: SessionStore,
        progress: @escaping @Sendable (ReconstructionProgress) -> Void
    ) async throws -> ReconstructionResult {
        if var manifest = try? store.loadManifest() {
            manifest.state = .processing
            try? store.saveManifest(manifest)
        }
        do {
            let result = try await service.reconstruct(
                store: store,
                modelDirectory: modelDirectory,
                progress: progress
            )
            if var manifest = try? store.loadManifest() {
                manifest.state = .ready
                try? store.saveManifest(manifest)
            }
            refreshScans()
            return result
        } catch {
            if var manifest = try? store.loadManifest() {
                let cancelled = (error is CancellationError) || {
                    if case ReconstructionError.cancelled = error { return true }
                    return false
                }()
                manifest.state = cancelled ? .captured : .failed
                try? store.saveManifest(manifest)
            }
            refreshScans()
            throw error
        }
    }

    // MARK: Helpers

    private func summarize(directory: URL) -> ModelBundleSummary {
        let relative = Self.relativePath(of: directory, under: documentsURL)
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let decoded: ModelManifest? = {
            guard let data = try? Data(contentsOf: manifestURL) else { return nil }
            return try? JSONDecoder().decode(ModelManifest.self, from: data)
        }()
        let geometryText = decoded.map { "\($0.geometry.width)×\($0.geometry.height)" }
        let limitsText = decoded.map {
            "prefix \($0.sequence.prefixFrames) · window \($0.sequence.window) · max \($0.sequence.maxFrames) frames"
        }
        let functionCount = decoded?.functions.count
        let precision = decoded?.precision ?? "?"

        do {
            let bundle = try ModelBundle(directory: directory)
            let report = try bundle.validate()
            return ModelBundleSummary(
                directory: directory,
                relativePath: relative,
                precision: bundle.precision,
                geometryText: geometryText,
                limitsText: limitsText,
                functionCount: functionCount,
                isValid: report.ok,
                missingAssets: report.missingAssets,
                totalBytes: report.totalBytes,
                warnings: report.warnings,
                errorMessage: report.ok ? nil : "Validation failed"
            )
        } catch let error as ModelBundleError {
            var missing: [String] = []
            if case .missingAssets(let paths) = error {
                missing = paths
            }
            return ModelBundleSummary(
                directory: directory,
                relativePath: relative,
                precision: precision,
                geometryText: geometryText,
                limitsText: limitsText,
                functionCount: functionCount,
                isValid: false,
                missingAssets: missing,
                totalBytes: 0,
                warnings: [],
                errorMessage: missing.isEmpty ? error.localizedDescription : nil
            )
        } catch {
            return ModelBundleSummary(
                directory: directory,
                relativePath: relative,
                precision: precision,
                geometryText: geometryText,
                limitsText: limitsText,
                functionCount: functionCount,
                isValid: false,
                missingAssets: [],
                totalBytes: 0,
                warnings: [],
                errorMessage: error.localizedDescription
            )
        }
    }

    /// Returns a path relative to `root` when `url` lives under it, otherwise the absolute path.
    static func relativePath(of url: URL, under root: URL) -> String {
        let rootPath = root.standardizedFileURL.path
        let path = url.standardizedFileURL.path
        let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
        if path.hasPrefix(prefix) {
            return String(path.dropFirst(prefix.count))
        }
        return path
    }
}
