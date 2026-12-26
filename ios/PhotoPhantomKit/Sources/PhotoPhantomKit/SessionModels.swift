// Session data models for `.formline` capture bundles (Phase 2 contract).
// Pure Swift + Foundation only. JSON keys match docs/FORMLINE_SESSION.md.
import Foundation

public enum ScanMode: String, Codable, CaseIterable, Sendable {
    case object
    case room
}

public enum CapturePattern: String, Codable, CaseIterable, Sendable {
    case orbit
    case walkthrough
    case rotation
}

/// Capture-stage state. Unknown values decode as `.failed` (forward compatible).
public enum SessionState: String, Codable, CaseIterable, Sendable {
    case capturing
    case paused
    case captured
    case processing
    case ready
    case failed

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = SessionState(rawValue: raw) ?? .failed
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

public enum TrackingQuality: String, Codable, CaseIterable, Sendable {
    case normal
    case limited
    case notAvailable

    /// Tolerant decode: unknown tracking labels fall back to `.limited`.
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = TrackingQuality(rawValue: raw) ?? .limited
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

/// ISO-8601 date string helpers shared by the session models.
enum FormlineDate {
    static func string(from date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        return formatter.string(from: date)
    }

    static func date(from string: String) -> Date? {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = formatter.date(from: string) { return date }
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.date(from: string)
    }
}

/// `manifest.json` for a `.formline` bundle (schemaVersion 1).
public struct SessionManifest: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var id: String
    public var title: String
    public var mode: ScanMode
    public var capturePattern: CapturePattern
    public var source: String
    public var sourceDetail: String
    public var createdAt: Date
    public var updatedAt: Date
    public var frameCount: Int
    public var trajectoryLengthMeters: Double
    public var state: SessionState

    public init(
        schemaVersion: Int = 1,
        id: String = UUID().uuidString,
        title: String,
        mode: ScanMode,
        capturePattern: CapturePattern = .orbit,
        source: String = "iphone",
        sourceDetail: String = "iPhone camera-only",
        createdAt: Date = Date(),
        updatedAt: Date = Date(),
        frameCount: Int = 0,
        trajectoryLengthMeters: Double = 0,
        state: SessionState = .capturing
    ) {
        self.schemaVersion = schemaVersion
        self.id = id
        self.title = title
        self.mode = mode
        self.capturePattern = capturePattern
        self.source = source
        self.sourceDetail = sourceDetail
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.frameCount = frameCount
        self.trajectoryLengthMeters = trajectoryLengthMeters
        self.state = state
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion, id, title, mode, capturePattern, source, sourceDetail
        case createdAt, updatedAt, frameCount, trajectoryLengthMeters, state
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        id = try c.decodeIfPresent(String.self, forKey: .id) ?? UUID().uuidString
        title = try c.decodeIfPresent(String.self, forKey: .title) ?? "Untitled Scan"
        mode = try c.decodeIfPresent(ScanMode.self, forKey: .mode) ?? .object
        capturePattern = try c.decodeIfPresent(CapturePattern.self, forKey: .capturePattern) ?? .orbit
        source = try c.decodeIfPresent(String.self, forKey: .source) ?? "iphone"
        sourceDetail = try c.decodeIfPresent(String.self, forKey: .sourceDetail) ?? "iPhone camera-only"
        if let raw = try c.decodeIfPresent(String.self, forKey: .createdAt), let d = FormlineDate.date(from: raw) {
            createdAt = d
        } else if let d = try? c.decode(Date.self, forKey: .createdAt) {
            createdAt = d
        } else {
            createdAt = Date()
        }
        if let raw = try c.decodeIfPresent(String.self, forKey: .updatedAt), let d = FormlineDate.date(from: raw) {
            updatedAt = d
        } else if let d = try? c.decode(Date.self, forKey: .updatedAt) {
            updatedAt = d
        } else {
            updatedAt = createdAt
        }
        frameCount = try c.decodeIfPresent(Int.self, forKey: .frameCount) ?? 0
        trajectoryLengthMeters = try c.decodeIfPresent(Double.self, forKey: .trajectoryLengthMeters) ?? 0
        state = try c.decodeIfPresent(SessionState.self, forKey: .state) ?? .capturing
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(schemaVersion, forKey: .schemaVersion)
        try c.encode(id, forKey: .id)
        try c.encode(title, forKey: .title)
        try c.encode(mode, forKey: .mode)
        try c.encode(capturePattern, forKey: .capturePattern)
        try c.encode(source, forKey: .source)
        try c.encode(sourceDetail, forKey: .sourceDetail)
        try c.encode(FormlineDate.string(from: createdAt), forKey: .createdAt)
        try c.encode(FormlineDate.string(from: updatedAt), forKey: .updatedAt)
        try c.encode(frameCount, forKey: .frameCount)
        try c.encode(trajectoryLengthMeters, forKey: .trajectoryLengthMeters)
        try c.encode(state, forKey: .state)
    }
}

/// One `frames.jsonl` record. All poses follow `.formline` conventions:
/// row-major 4x4 camera-to-world, Y-up OpenGL camera (looks down -Z).
public struct FrameRecord: Codable, Equatable, Sendable {
    public var index: Int
    public var filename: String
    public var timestamp: Double
    public var width: Int
    public var height: Int
    /// 3x3 row-major `[[fx,0,cx],[0,fy,cy],[0,0,1]]`.
    public var intrinsics: [[Double]]
    /// 4x4 row-major camera-to-world (OpenGL, Y-up).
    public var cameraToWorld: [[Double]]
    public var gravity: [Double]
    public var exposureDuration: Double?
    public var iso: Double?
    public var ev: Double?
    public var trackingState: TrackingQuality
    public var sharpness: Double
    public var motionDeltaMeters: Double
    public var rotationDeltaDegrees: Double
    public var coverageBin: Int?

    public init(
        index: Int,
        filename: String,
        timestamp: Double,
        width: Int,
        height: Int,
        intrinsics: [[Double]],
        cameraToWorld: [[Double]],
        gravity: [Double] = [0, -1, 0],
        exposureDuration: Double? = nil,
        iso: Double? = nil,
        ev: Double? = nil,
        trackingState: TrackingQuality = .normal,
        sharpness: Double = 0,
        motionDeltaMeters: Double = 0,
        rotationDeltaDegrees: Double = 0,
        coverageBin: Int? = nil
    ) {
        self.index = index
        self.filename = filename
        self.timestamp = timestamp
        self.width = width
        self.height = height
        self.intrinsics = intrinsics
        self.cameraToWorld = cameraToWorld
        self.gravity = gravity
        self.exposureDuration = exposureDuration
        self.iso = iso
        self.ev = ev
        self.trackingState = trackingState
        self.sharpness = sharpness
        self.motionDeltaMeters = motionDeltaMeters
        self.rotationDeltaDegrees = rotationDeltaDegrees
        self.coverageBin = coverageBin
    }

    private enum CodingKeys: String, CodingKey {
        case index, filename, timestamp, width, height, intrinsics, cameraToWorld, gravity
        case exposureDuration, iso, ev, trackingState, sharpness, motionDeltaMeters
        case rotationDeltaDegrees, coverageBin
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decode(Int.self, forKey: .index)
        filename = try c.decode(String.self, forKey: .filename)
        timestamp = try c.decode(Double.self, forKey: .timestamp)
        width = try c.decode(Int.self, forKey: .width)
        height = try c.decode(Int.self, forKey: .height)
        intrinsics = try c.decode([[Double]].self, forKey: .intrinsics)
        cameraToWorld = try c.decode([[Double]].self, forKey: .cameraToWorld)
        gravity = try c.decodeIfPresent([Double].self, forKey: .gravity) ?? [0, -1, 0]
        exposureDuration = try c.decodeIfPresent(Double.self, forKey: .exposureDuration)
        iso = try c.decodeIfPresent(Double.self, forKey: .iso)
        ev = try c.decodeIfPresent(Double.self, forKey: .ev)
        trackingState = try c.decodeIfPresent(TrackingQuality.self, forKey: .trackingState) ?? .normal
        sharpness = try c.decodeIfPresent(Double.self, forKey: .sharpness) ?? 0
        motionDeltaMeters = try c.decodeIfPresent(Double.self, forKey: .motionDeltaMeters) ?? 0
        rotationDeltaDegrees = try c.decodeIfPresent(Double.self, forKey: .rotationDeltaDegrees) ?? 0
        coverageBin = try c.decodeIfPresent(Int.self, forKey: .coverageBin)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(index, forKey: .index)
        try c.encode(filename, forKey: .filename)
        try c.encode(timestamp, forKey: .timestamp)
        try c.encode(width, forKey: .width)
        try c.encode(height, forKey: .height)
        try c.encode(intrinsics, forKey: .intrinsics)
        try c.encode(cameraToWorld, forKey: .cameraToWorld)
        try c.encode(gravity, forKey: .gravity)
        try c.encodeIfPresent(exposureDuration, forKey: .exposureDuration)
        try c.encodeIfPresent(iso, forKey: .iso)
        try c.encodeIfPresent(ev, forKey: .ev)
        try c.encode(trackingState, forKey: .trackingState)
        try c.encode(sharpness, forKey: .sharpness)
        try c.encode(motionDeltaMeters, forKey: .motionDeltaMeters)
        try c.encode(rotationDeltaDegrees, forKey: .rotationDeltaDegrees)
        try c.encodeIfPresent(coverageBin, forKey: .coverageBin)
    }

    // MARK: Computed camera helpers

    public var fx: Double { value(atRow: 0, col: 0) }
    public var fy: Double { value(atRow: 1, col: 1) }
    public var cx: Double { value(atRow: 0, col: 2) }
    public var cy: Double { value(atRow: 1, col: 2) }

    /// Row-major 4x4 camera-to-world matrix.
    public var c2wMatrix: Mat4 {
        Mat4(rowMajorDoubles: cameraToWorld) ?? .identity
    }

    private func value(atRow row: Int, col: Int) -> Double {
        guard row < intrinsics.count, col < intrinsics[row].count else { return 0 }
        return intrinsics[row][col]
    }
}
