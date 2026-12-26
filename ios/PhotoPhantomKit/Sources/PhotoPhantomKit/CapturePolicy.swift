// Keyframe acceptance thresholds for object vs room capture (Phase 2 contract).
// Pure Swift + Foundation only.
import Foundation

public struct CapturePolicy: Equatable, Sendable {
    /// Minimum normalised Laplacian-variance sharpness.
    public var minSharpness: Double
    /// Maximum allowed absolute EV jump from the previous candidate frame.
    public var evJumpLimit: Double
    /// Minimum camera translation (metres) since the last accepted frame.
    public var minTranslation: Double
    /// Minimum camera rotation (degrees) since the last accepted frame.
    public var minRotation: Double
    /// Upper bound on keyframes selected for processing.
    public var maxCandidateFrames: Int

    public init(
        minSharpness: Double,
        evJumpLimit: Double,
        minTranslation: Double,
        minRotation: Double,
        maxCandidateFrames: Int
    ) {
        self.minSharpness = minSharpness
        self.evJumpLimit = evJumpLimit
        self.minTranslation = minTranslation
        self.minRotation = minRotation
        self.maxCandidateFrames = maxCandidateFrames
    }

    /// Object/orbit capture: closer, denser keyframes; short baseline.
    public static let object = CapturePolicy(
        minSharpness: 0.22,
        evJumpLimit: 1.5,
        minTranslation: 0.04,
        minRotation: 8.0,
        maxCandidateFrames: 24
    )

    /// Room/walkthrough capture: longer baseline, slightly lower sharpness bar.
    public static let room = CapturePolicy(
        minSharpness: 0.18,
        evJumpLimit: 1.8,
        minTranslation: 0.12,
        minRotation: 12.0,
        maxCandidateFrames: 32
    )

    public static func policy(for mode: ScanMode) -> CapturePolicy {
        mode == .room ? .room : .object
    }

    /// Accepts a candidate keyframe when tracking is normal, the image is sharp
    /// enough, exposure did not jump too far, and camera motion exceeds either
    /// the translation or rotation threshold.
    public func shouldAccept(
        tracking: TrackingQuality,
        sharpness: Double,
        evDelta: Double,
        translationMeters: Double,
        rotationDegrees: Double
    ) -> Bool {
        guard tracking == .normal else { return false }
        guard sharpness.isFinite, sharpness >= minSharpness else { return false }
        guard evDelta.isFinite, abs(evDelta) <= evJumpLimit else { return false }
        let moved = translationMeters.isFinite && translationMeters >= minTranslation
        let turned = rotationDegrees.isFinite && rotationDegrees >= minRotation
        return moved || turned
    }
}
