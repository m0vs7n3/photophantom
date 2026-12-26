// Lead-owned shared pipeline progress/result types (Phase 2 contract).
import Foundation

public struct ReconstructionProgress: Sendable {
    public var stage: String
    public var fraction: Double
    public var detail: String

    public init(stage: String, fraction: Double, detail: String = "") {
        self.stage = stage
        self.fraction = fraction
        self.detail = detail
    }
}

public struct ReconstructionResult: Sendable {
    public var outputDirectory: URL
    public var glbURL: URL
    public var usdzURL: URL?
    public var reportURL: URL?
    public var frameCount: Int
    public var vertexCount: Int
    public var triangleCount: Int
    public var elapsedSeconds: Double
    public var peakMemoryMB: Double?

    public init(outputDirectory: URL, glbURL: URL, usdzURL: URL? = nil, reportURL: URL? = nil,
                frameCount: Int, vertexCount: Int, triangleCount: Int, elapsedSeconds: Double, peakMemoryMB: Double? = nil) {
        self.outputDirectory = outputDirectory
        self.glbURL = glbURL
        self.usdzURL = usdzURL
        self.reportURL = reportURL
        self.frameCount = frameCount
        self.vertexCount = vertexCount
        self.triangleCount = triangleCount
        self.elapsedSeconds = elapsedSeconds
        self.peakMemoryMB = peakMemoryMB
    }
}

public enum ReconstructionError: LocalizedError, Sendable {
    case notEnoughFrames(Int, required: Int)
    case invalidSession(String)
    case modelBundleMissing(String)
    case invalidManifest(String)
    case inferenceFailed(String)
    case cancelled
    case fusionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .notEnoughFrames(let n, let required): return "Capture has \(n) frames; at least \(required) are required."
        case .invalidSession(let m): return "Invalid capture session: \(m)"
        case .modelBundleMissing(let m): return "LingBot model bundle missing: \(m)"
        case .invalidManifest(let m): return "Invalid model manifest: \(m)"
        case .inferenceFailed(let m): return "On-device inference failed: \(m)"
        case .cancelled: return "Reconstruction was cancelled."
        case .fusionFailed(let m): return "Mesh fusion failed: \(m)"
        }
    }
}
