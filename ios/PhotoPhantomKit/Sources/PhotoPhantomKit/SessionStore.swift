// Crash-safe `.formline` session bundle I/O (Phase 2 contract).
// Pure Swift + Foundation only.
import Foundation

public enum SessionStoreError: Error, LocalizedError, Sendable {
    case missingManifest(URL)
    case corruptManifest(String)
    case invalidFrameRecord(String)

    public var errorDescription: String? {
        switch self {
        case .missingManifest(let url):
            return "Missing manifest.json at \(url.path)"
        case .corruptManifest(let detail):
            return "Corrupt manifest.json: \(detail)"
        case .invalidFrameRecord(let detail):
            return "Invalid frame record: \(detail)"
        }
    }
}

/// Reads and writes a single `<title>.formline` bundle directory.
public final class SessionStore: @unchecked Sendable {
    public let bundleURL: URL

    private let fm = FileManager.default

    public init(bundleURL: URL) {
        self.bundleURL = bundleURL
    }

    public var framesDirURL: URL {
        bundleURL.appendingPathComponent("frames", isDirectory: true)
    }

    public var framesLogURL: URL {
        bundleURL.appendingPathComponent("frames.jsonl")
    }

    public var manifestURL: URL {
        bundleURL.appendingPathComponent("manifest.json")
    }

    public var reconstructionsDirURL: URL {
        bundleURL.appendingPathComponent("reconstructions", isDirectory: true)
    }

    // MARK: Creation / lifecycle

    /// Creates the bundle directory tree and writes the initial manifest.
    @discardableResult
    public static func create(at bundleURL: URL, manifest: SessionManifest) throws -> SessionStore {
        let fm = FileManager.default
        try fm.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        let store = SessionStore(bundleURL: bundleURL)
        try fm.createDirectory(at: store.framesDirURL, withIntermediateDirectories: true)
        try fm.createDirectory(at: store.reconstructionsDirURL, withIntermediateDirectories: true)
        if !fm.fileExists(atPath: store.framesLogURL.path) {
            try Self.atomicWrite(Data(), to: store.framesLogURL)
        }
        try store.saveManifest(manifest)
        return store
    }

    // MARK: Manifest

    public func loadManifest() throws -> SessionManifest {
        guard fm.fileExists(atPath: manifestURL.path) else {
            throw SessionStoreError.missingManifest(manifestURL)
        }
        let data = try Data(contentsOf: manifestURL)
        do {
            return try JSONDecoder().decode(SessionManifest.self, from: data)
        } catch {
            throw SessionStoreError.corruptManifest(String(describing: error))
        }
    }

    public func saveManifest(_ manifest: SessionManifest) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var data = try encoder.encode(manifest)
        data.append(0x0A)
        try Self.atomicWrite(data, to: manifestURL)
    }

    // MARK: Frames

    /// Returns readable frame records in file order, dropping records whose JPEG is missing.
    public func loadFrames() throws -> [FrameRecord] {
        try readLogRecords().filter { record in
            fm.fileExists(atPath: frameURL(for: record).path)
        }
    }

    /// Writes the JPEG (atomically) and appends one JSONL record with fsync.
    public func appendFrame(jpegData: Data, record: FrameRecord) throws {
        guard !record.filename.isEmpty else {
            throw SessionStoreError.invalidFrameRecord("empty filename")
        }
        try fm.createDirectory(at: framesDirURL, withIntermediateDirectories: true)
        try Self.atomicWrite(jpegData, to: frameURL(for: record))

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var line = try encoder.encode(record)
        line.append(0x0A)

        if !fm.fileExists(atPath: framesLogURL.path) {
            _ = fm.createFile(atPath: framesLogURL.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: framesLogURL)
        defer { try? handle.close() }
        _ = try handle.seekToEnd()
        try handle.write(contentsOf: line)
        try handle.synchronize()
    }

    public func frameURL(for record: FrameRecord) -> URL {
        bundleURL.appendingPathComponent(record.filename)
    }

    /// Atomically writes `data` to `url`, creating parent directories as needed.
    public static func atomicWrite(_ data: Data, to url: URL) throws {
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    /// Creates (if needed) and returns `<bundle>/reconstructions/<name>/`.
    public func outputDirectory(name: String) throws -> URL {
        let url = reconstructionsDirURL.appendingPathComponent(name, isDirectory: true)
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    // MARK: Crash recovery

    /// Repairs a bundle after an interrupted capture:
    /// drops corrupt JSONL tails and records with missing JPEGs, rewrites the log,
    /// removes leftover `.tmp.` / Foundation atomic temp files, and reconciles
    /// `frameCount` / `trajectoryLengthMeters` in `manifest.json`.
    public func recover() throws -> SessionManifest {
        try fm.createDirectory(at: bundleURL, withIntermediateDirectories: true)
        try fm.createDirectory(at: framesDirURL, withIntermediateDirectories: true)
        try fm.createDirectory(at: reconstructionsDirURL, withIntermediateDirectories: true)
        removeTempFiles(in: bundleURL)

        var manifest = try loadManifest()

        let decoded = try readLogRecords()
        let kept = decoded.filter { fm.fileExists(atPath: frameURL(for: $0).path) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var rebuilt = Data()
        for record in kept {
            rebuilt.append(try encoder.encode(record))
            rebuilt.append(0x0A)
        }
        try Self.atomicWrite(rebuilt, to: framesLogURL)

        manifest.frameCount = kept.count
        manifest.trajectoryLengthMeters = Self.reconciledTrajectory(kept)
        try saveManifest(manifest)
        return manifest
    }

    // MARK: Internal helpers

    /// Decodes every valid JSONL line, silently skipping blank/corrupt lines.
    private func readLogRecords() throws -> [FrameRecord] {
        guard fm.fileExists(atPath: framesLogURL.path) else { return [] }
        let data = try Data(contentsOf: framesLogURL)
        let text = String(decoding: data, as: UTF8.self)
        let decoder = JSONDecoder()
        var records: [FrameRecord] = []
        for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line.isEmpty { continue }
            guard let lineData = line.data(using: .utf8),
                  let record = try? decoder.decode(FrameRecord.self, from: lineData) else {
                continue
            }
            records.append(record)
        }
        return records
    }

    private func removeTempFiles(in root: URL) {
        guard let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: []
        ) else { return }
        var toRemove: [URL] = []
        for case let url as URL in enumerator {
            let name = url.lastPathComponent
            if name.hasPrefix(".tmp.") || name.contains(".tmp.") || name.hasPrefix(".dat.nosync") {
                toRemove.append(url)
            }
        }
        for url in toRemove {
            try? fm.removeItem(at: url)
        }
    }

    static func reconciledTrajectory(_ records: [FrameRecord]) -> Double {
        var poseTravel = 0.0
        var previous: [Double]?
        for record in records {
            let t = record.cameraToWorld
            guard t.count == 4, t.allSatisfy({ $0.count == 4 }) else { continue }
            let current = [t[0][3], t[1][3], t[2][3]]
            if let prev = previous {
                let dx = current[0] - prev[0]
                let dy = current[1] - prev[1]
                let dz = current[2] - prev[2]
                poseTravel += (dx * dx + dy * dy + dz * dz).squareRoot()
            }
            previous = current
        }
        if poseTravel > 0 { return poseTravel }
        let deltaSum = records.reduce(0.0) { $0 + max(0.0, $1.motionDeltaMeters) }
        return deltaSum
    }
}
