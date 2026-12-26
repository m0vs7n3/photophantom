// Scan library discovery and management for `.formline` bundles (Phase 2 contract).
// Pure Swift + Foundation only.
import Foundation

public enum ScanLibraryError: Error, LocalizedError, Sendable {
    case invalidTitle
    case deleteFailed(String)
    case renameFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidTitle:
            return "Scan title must not be empty"
        case .deleteFailed(let detail):
            return "Could not delete scan: \(detail)"
        case .renameFailed(let detail):
            return "Could not rename scan: \(detail)"
        }
    }
}

public struct ScanItem: Identifiable, Sendable, Equatable {
    public let id: String
    public let title: String
    public let bundleURL: URL
    public let manifest: SessionManifest
    public let frameCount: Int
    public let countSummary: String?

    public init(
        id: String? = nil,
        title: String? = nil,
        bundleURL: URL,
        manifest: SessionManifest,
        frameCount: Int? = nil,
        countSummary: String? = nil
    ) {
        self.id = id ?? manifest.id
        self.title = title ?? manifest.title
        self.bundleURL = bundleURL
        self.manifest = manifest
        self.frameCount = frameCount ?? manifest.frameCount
        self.countSummary = countSummary
    }
}

/// Lists and mutates `<root>/*.formline` bundles.
public final class ScanLibrary: @unchecked Sendable {
    public let rootURL: URL

    private let fm = FileManager.default

    public init(rootURL: URL? = nil) {
        if let rootURL {
            self.rootURL = rootURL
        } else {
            let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            self.rootURL = documents
        }
    }

    // MARK: Listing

    /// Lists `.formline` bundles sorted by `updatedAt` descending.
    public func list() throws -> [ScanItem] {
        guard fm.fileExists(atPath: rootURL.path) else { return [] }
        let contents = try fm.contentsOfDirectory(
            at: rootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )
        var items: [ScanItem] = []
        for url in contents where url.pathExtension.lowercased() == "formline" {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else { continue }
            let store = SessionStore(bundleURL: url)
            guard let manifest = try? store.loadManifest() else { continue }
            let frameCount = manifest.frameCount
            let summary = Self.summary(frameCount: frameCount, trajectory: manifest.trajectoryLengthMeters)
            items.append(ScanItem(
                id: manifest.id,
                title: manifest.title,
                bundleURL: url,
                manifest: manifest,
                frameCount: frameCount,
                countSummary: summary
            ))
        }
        items.sort { lhs, rhs in
            if lhs.manifest.updatedAt != rhs.manifest.updatedAt {
                return lhs.manifest.updatedAt > rhs.manifest.updatedAt
            }
            return lhs.title.localizedCaseInsensitiveCompare(rhs.title) == .orderedAscending
        }
        return items
    }

    private static func summary(frameCount: Int, trajectory: Double) -> String {
        let frames = frameCount == 1 ? "1 frame" : "\(frameCount) frames"
        if trajectory > 0.005 {
            return String(format: "%@ · %.1f m", frames, trajectory)
        }
        return frames
    }

    // MARK: Creation

    /// Creates a new `.formline` bundle under `rootURL` and returns its store.
    public func createSession(mode: ScanMode, title: String? = nil) throws -> SessionStore {
        try fm.createDirectory(at: rootURL, withIntermediateDirectories: true)
        let trimmed = title?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let displayTitle = trimmed.isEmpty ? (mode == .room ? "Room Scan" : "Object Scan") : trimmed
        let baseName = Self.sanitizedFilename(displayTitle, fallback: mode == .room ? "Room Scan" : "Object Scan")
        let bundleURL = uniqueBundleURL(baseName: baseName)
        let manifest = SessionManifest(
            title: displayTitle,
            mode: mode,
            capturePattern: mode == .room ? .walkthrough : .orbit,
            source: "iphone",
            sourceDetail: "iPhone camera-only",
            createdAt: Date(),
            updatedAt: Date(),
            frameCount: 0,
            trajectoryLengthMeters: 0,
            state: .capturing
        )
        return try SessionStore.create(at: bundleURL, manifest: manifest)
    }

    private func uniqueBundleURL(baseName: String) -> URL {
        var candidate = rootURL.appendingPathComponent("\(baseName).formline", isDirectory: true)
        var suffix = 2
        while fm.fileExists(atPath: candidate.path) {
            candidate = rootURL.appendingPathComponent("\(baseName) \(suffix).formline", isDirectory: true)
            suffix += 1
        }
        return candidate
    }

    private static func sanitizedFilename(_ title: String, fallback: String) -> String {
        let forbidden = CharacterSet(charactersIn: "/\\:*?\"<>|").union(.newlines)
        let parts = title.components(separatedBy: forbidden).filter { !$0.isEmpty }
        let joined = parts.joined(separator: "-").trimmingCharacters(in: .whitespaces)
        let collapsed = joined.replacingOccurrences(of: "  ", with: " ")
        if collapsed.isEmpty || collapsed == "." || collapsed == ".." { return fallback }
        return String(collapsed.prefix(80))
    }

    // MARK: Mutation

    public func delete(_ item: ScanItem) throws {
        do {
            if fm.fileExists(atPath: item.bundleURL.path) {
                try fm.removeItem(at: item.bundleURL)
            }
        } catch {
            throw ScanLibraryError.deleteFailed(String(describing: error))
        }
    }

    public func rename(_ item: ScanItem, to title: String) throws {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw ScanLibraryError.invalidTitle }
        let store = SessionStore(bundleURL: item.bundleURL)
        do {
            var manifest = try store.loadManifest()
            manifest.title = trimmed
            manifest.updatedAt = Date()
            try store.saveManifest(manifest)
        } catch {
            throw ScanLibraryError.renameFailed(String(describing: error))
        }
    }

    // MARK: Disk

    /// Free disk space in MiB for the user's home volume (Documents lives here).
    public static func availableDiskMB() -> Double {
        do {
            let attrs = try FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory())
            if let free = attrs[.systemFreeSize] as? NSNumber {
                return Double(truncating: free) / (1024.0 * 1024.0)
            }
        } catch {
            return 0
        }
        return 0
    }
}
