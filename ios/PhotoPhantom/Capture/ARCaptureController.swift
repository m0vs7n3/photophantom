// ARKit camera-only capture controller for `.formline` sessions.
//
// Contract highlights (ios/INTERFACES.md):
//  - ARWorldTrackingConfiguration, worldAlignment = .gravity, isAutoFocusEnabled = true.
//  - NEVER enables sceneDepth / smoothedSceneDepth (RGB + VIO + intrinsics + gravity only).
//  - On accepted keyframes: rotate `frame.capturedImage` upright, JPEG q=0.92, write via
//    `SessionStore.appendFrame(jpegData:record:)` with upright intrinsics and row-major
//    camera-to-world (OpenGL Y-up, camera looks down -Z — same convention as ARKit).
//  - Acceptance is delegated to `CapturePolicy` from PhotoPhantomKit, combined with a
//    yaw-bin coverage heuristic (8 bins around the subject).
import Foundation
import UIKit
import Combine
import AVFoundation
import ARKit
import CoreImage
import ImageIO
import simd
import PhotoPhantomKit

/// Lets ARKit delegate callbacks (possibly off the main actor) hand an `ARFrame` to the
/// MainActor controller without tripping Sendable diagnostics.
private final class ARFrameBox: @unchecked Sendable {
    let frame: ARFrame
    init(_ frame: ARFrame) { self.frame = frame }
}

@MainActor
final class ARCaptureController: NSObject, ObservableObject {

    // MARK: Published HUD state

    @Published private(set) var acceptedCount = 0
    @Published private(set) var targetFrames = CapturePolicy.object.maxCandidateFrames
    /// Normalised Laplacian variance in [0, 1].
    @Published private(set) var sharpness: Double = 0
    @Published private(set) var trackingQuality: TrackingQuality = .notAvailable
    @Published private(set) var trackingReason = "Starting camera…"
    @Published private(set) var thermalState: ProcessInfo.ThermalState = .nominal
    @Published private(set) var isPaused = false
    @Published private(set) var lowStorage = false
    @Published private(set) var availableDiskMB: Double = 0
    /// Per-yaw-bin accepted frame counts (8 bins of 45° around the subject).
    @Published private(set) var coverageBins: [Int] = Array(repeating: 0, count: ARCaptureController.yawBinCount)
    @Published private(set) var coveredBinCount = 0
    @Published private(set) var guidance = "Starting camera…"
    @Published private(set) var lastRejectReason = ""
    @Published private(set) var isRunning = false
    @Published private(set) var isFinished = false
    @Published var errorMessage: String?

    // MARK: Session / view

    let session = ARSession()
    weak var arView: ARSCNView?

    // MARK: Tuning constants

    /// Analysis throttle AND minimum spacing between accepted keyframes (seconds).
    let minFrameInterval: TimeInterval = 0.3
    nonisolated static let yawBinCount = 8
    nonisolated static let requiredPrefixFrames = 8
    /// Matches `OnDeviceReconstructionService.minimumCaptureFrames` (12): the guidance keeps
    /// asking for frames until this many candidates are saved.
    nonisolated static let minimumRecommendedFrames = 12
    nonisolated static let lowStorageWarningMB: Double = 600
    nonisolated static let lowStoragePauseMB: Double = 200

    // MARK: Private state

    private var store: SessionStore?
    private var mode: ScanMode = .object
    private var policy: CapturePolicy = .object
    private var configuration: ARWorldTrackingConfiguration?
    private var started = false
    private var sessionPaused = false
    private var acceptingFrames = false

    private var lastProcessedTimestamp: TimeInterval = 0
    private var lastAcceptedTimestamp: TimeInterval = 0
    private var lastDiskCheckTimestamp: TimeInterval = 0
    private var startTimestamp: TimeInterval?
    private var previousAcceptedTransform: simd_float4x4?
    private var previousAcceptedEV: Double?

    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private let grayColorSpace = CGColorSpaceCreateDeviceGray()
    private var notificationObservers: [NSObjectProtocol] = []

    // MARK: Lifecycle

    override init() {
        super.init()
        thermalState = ProcessInfo.processInfo.thermalState
    }

    func attach(_ view: ARSCNView) {
        arView = view
        if view.session !== session {
            view.session = session
        }
    }

    /// Starts a fresh ARKit session bound to `store`. Safe to call once per capture.
    func startSession(store: SessionStore) {
        guard !started else { return }
        started = true
        isFinished = false
        session.delegate = self

        let manifest: SessionManifest
        do {
            manifest = try store.loadManifest()
        } catch {
            errorMessage = "Could not read the scan manifest: \(error.localizedDescription)"
            isRunning = false
            isFinished = true
            return
        }

        self.store = store
        self.mode = manifest.mode

        let policy = CapturePolicy.policy(for: manifest.mode)
        self.policy = policy
        targetFrames = policy.maxCandidateFrames

        acceptedCount = 0
        coverageBins = Array(repeating: 0, count: Self.yawBinCount)
        coveredBinCount = 0
        sharpness = 0
        lastRejectReason = ""
        errorMessage = nil
        previousAcceptedTransform = nil
        previousAcceptedEV = nil
        accumulatedTrajectoryMeters = 0
        startTimestamp = nil
        lastProcessedTimestamp = 0
        lastAcceptedTimestamp = 0
        lastDiskCheckTimestamp = 0
        isPaused = false
        sessionPaused = false
        acceptingFrames = true
        thermalState = ProcessInfo.processInfo.thermalState

        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        config.isAutoFocusEnabled = true
        config.planeDetection = []
        config.environmentTexturing = .none
        // Camera RGB + VIO only. Depth semantics are never requested (camera-only contract).
        config.frameSemantics = []
        // Prefer the 1280x960 (4:3) 30 fps format when offered to keep thermal/memory headroom.
        if let preferred = ARWorldTrackingConfiguration.supportedVideoFormats.first(where: {
            $0.imageResolution == CGSize(width: 1280, height: 960)
        }) {
            config.videoFormat = preferred
        }
        configuration = config

        installNotificationObservers()
        refreshDiskState()

        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        isRunning = true
        updateGuidance()
    }

    /// Pauses tracking (user action, thermal shutdown, audio interruption, backgrounding).
    func pause(reason: String? = nil) {
        guard isRunning, !sessionPaused, !isFinished else { return }
        sessionPaused = true
        isPaused = true
        session.pause()
        if let reason {
            guidance = reason
        } else {
            guidance = "Paused. Tap Resume to continue capturing."
        }
    }

    /// Resumes a paused session. Refuses to resume while the device is critically hot.
    func resume() {
        guard isRunning, sessionPaused, !isFinished else { return }
        if ProcessInfo.processInfo.thermalState == .critical {
            guidance = "Device is too hot. Let it cool down before resuming."
            return
        }
        refreshDiskState()
        if availableDiskMB < Self.lowStoragePauseMB {
            guidance = "Storage is almost full. Free up space before resuming."
            return
        }
        guard let configuration else { return }
        sessionPaused = false
        isPaused = false
        session.run(configuration, options: [])
        updateGuidance()
    }

    func togglePause() {
        if isPaused {
            resume()
        } else {
            pause()
        }
    }

    /// Stops capturing and marks the manifest `.captured`. Idempotent; returns the bundle URL
    /// (nil if the session never started or failed to load).
    @discardableResult
    func finishCapture() -> URL? {
        if !isFinished {
            isFinished = true
            acceptingFrames = false
            isRunning = false
            session.pause()
            removeNotificationObservers()
            if let store {
                do {
                    var manifest = try store.loadManifest()
                    manifest.state = .captured
                    manifest.frameCount = acceptedCount
                    // `SessionStore.recover()` recomputes exact pose travel from frames.jsonl;
                    // the sum of accepted motion deltas is a good immediate estimate.
                    manifest.trajectoryLengthMeters = max(manifest.trajectoryLengthMeters, accumulatedTrajectoryMeters)
                    manifest.updatedAt = Date()
                    try store.saveManifest(manifest)
                } catch {
                    // Non-fatal: SessionStore.recover() reconciles frameCount/trajectory later.
                }
            }
        }
        return store?.bundleURL
    }

    private var accumulatedTrajectoryMeters: Double = 0

    // MARK: Observation

    private func installNotificationObservers() {
        guard notificationObservers.isEmpty else { return }
        let token = NotificationCenter.default.addObserver(
            forName: AVAudioSession.interruptionNotification,
            object: nil,
            queue: .main
        ) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            let type = raw.flatMap { AVAudioSession.InterruptionType(rawValue: $0) }
            guard type == .began else { return }
            Task { @MainActor [weak self] in
                self?.pause(reason: "Capture paused — audio interruption.")
            }
        }
        notificationObservers = [token]
    }

    private func removeNotificationObservers() {
        for token in notificationObservers {
            NotificationCenter.default.removeObserver(token)
        }
        notificationObservers.removeAll()
    }

    // MARK: Frame processing (MainActor)

    private func process(_ box: ARFrameBox) {
        guard isRunning, !isFinished, acceptingFrames, !sessionPaused, let store else { return }
        let frame = box.frame
        let policy = self.policy

        // Thermal: pause immediately on critical; surface warm/hot in the HUD.
        let thermal = ProcessInfo.processInfo.thermalState
        if thermal != thermalState {
            thermalState = thermal
        }
        if thermal == .critical {
            pause(reason: "Device is too hot — capture paused. Let it cool, then tap Resume.")
            return
        }

        // Throttle analysis to minFrameInterval.
        let now = frame.timestamp
        if lastProcessedTimestamp > 0 && (now - lastProcessedTimestamp) < minFrameInterval {
            return
        }
        lastProcessedTimestamp = now
        if startTimestamp == nil { startTimestamp = now }

        // Tracking must be fully normal to consider a keyframe.
        let camera = frame.camera
        let quality = Self.quality(from: camera.trackingState)
        trackingQuality = quality
        trackingReason = Self.trackingText(for: camera.trackingState, reason: camera.trackingStateReason)
        guard camera.trackingState == .normal else {
            lastRejectReason = "Waiting for normal tracking"
            return
        }

        // Free-space check every ~2 s.
        if lastDiskCheckTimestamp == 0 || (now - lastDiskCheckTimestamp) >= 2.0 {
            lastDiskCheckTimestamp = now
            refreshDiskState()
            if availableDiskMB < Self.lowStoragePauseMB {
                pause(reason: "Storage is almost full — free up space, then tap Resume.")
                return
            }
        }

        guard acceptedCount < targetFrames else {
            acceptingFrames = false
            guidance = "Target reached. Tap Finish to build your 3D model."
            return
        }

        // Sharpness: normalised Laplacian variance on downscaled 8-bit luma.
        let sharp = Self.sharpness(of: frame.capturedImage, context: ciContext, colorSpace: grayColorSpace)
        sharpness = sharp

        // Motion deltas vs the previous accepted keyframe (translation in metres, rotation in degrees).
        let transform = camera.transform
        let translationDelta: Double
        let rotationDelta: Double
        if let previous = previousAcceptedTransform {
            translationDelta = Self.translationDelta(from: previous, to: transform)
            rotationDelta = Self.rotationDeltaDegrees(from: previous, to: transform)
        } else {
            translationDelta = 0
            rotationDelta = 0
        }

        // Exposure: ARKit exposes exposureDuration (seconds) but not ISO. `ev` is a relative
        // exposure value (-log2(duration)); jumps still indicate lighting changes.
        let exposure = camera.exposureDuration
        let exposureValue: Double? = exposure > 0 ? exposure : nil
        let ev: Double? = exposure > 0 ? -log2(max(exposure, 1e-6)) : nil
        let evDelta: Double
        if let ev, let previousEV = previousAcceptedEV {
            evDelta = abs(ev - previousEV)
        } else {
            evDelta = 0
        }

        // Yaw coverage bin (forward direction in world XZ plane, 8 bins).
        let yawBin = Self.yawBin(for: transform)
        let isNewBin = coverageBins[yawBin] == 0

        // The first keyframe has no previous pose: give the policy a nominal motion so only
        // its sharpness / exposure / tracking gates decide.
        let policyTranslation = previousAcceptedTransform == nil ? max(policy.minTranslation, 1.0) : translationDelta
        let policyRotation = previousAcceptedTransform == nil ? max(policy.minRotation, 10.0) : rotationDelta

        let policyOK = policy.shouldAccept(
            tracking: quality,
            sharpness: sharp,
            evDelta: evDelta,
            translationMeters: policyTranslation,
            rotationDegrees: policyRotation
        )
        guard policyOK else {
            lastRejectReason = Self.rejectionHint(
                quality: quality,
                sharpness: sharp,
                evDelta: evDelta,
                policy: policy
            )
            return
        }

        // Coverage heuristic: the first 12 frames (prefix + online steps, matching the engine
        // minimum) are accepted whenever the policy approves; afterwards prefer uncovered yaw
        // bins until all 8 angles are covered, then accept any policy-approved frame.
        let coverageOK = acceptedCount < Self.minimumRecommendedFrames || isNewBin || coveredBinCount >= Self.yawBinCount
        guard coverageOK else {
            lastRejectReason = "Rotate further around to a new angle"
            return
        }

        // Spacing since the last accepted frame.
        if lastAcceptedTimestamp > 0 && (now - lastAcceptedTimestamp) < minFrameInterval - 0.01 {
            return
        }

        // Rotate the camera image upright for the current interface orientation and encode JPEG.
        let upright = UprightCameraMapping(uiOrientation: Self.interfaceOrientation())
        let pixelBuffer = frame.capturedImage
        let rawWidth = CVPixelBufferGetWidth(pixelBuffer)
        let rawHeight = CVPixelBufferGetHeight(pixelBuffer)
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let oriented = ciImage.oriented(upright.orientation)
        guard let cgImage = ciContext.createCGImage(oriented, from: oriented.extent) else {
            lastRejectReason = "Could not render the camera frame"
            return
        }
        let pixelWidth = cgImage.width
        let pixelHeight = cgImage.height
        guard let jpeg = UIImage(cgImage: cgImage, scale: 1, orientation: .up).jpegData(compressionQuality: 0.92) else {
            lastRejectReason = "JPEG encoding failed"
            return
        }

        // Intrinsics in upright pixel coordinates (must match the JPEG handed to the runtime).
        let intrinsicsRaw = camera.intrinsics
        let rawFx = Double(intrinsicsRaw.columns.0.x)
        let rawFy = Double(intrinsicsRaw.columns.1.y)
        let rawCx = Double(intrinsicsRaw.columns.2.x)
        let rawCy = Double(intrinsicsRaw.columns.2.y)
        let k = upright.intrinsics(
            fx: rawFx,
            fy: rawFy,
            cx: rawCx,
            cy: rawCy,
            rawWidth: rawWidth,
            rawHeight: rawHeight
        )
        // Guard against any discrepancy between the oriented CIImage extent and raw buffer dims.
        guard k.width == pixelWidth, k.height == pixelHeight else {
            lastRejectReason = "Orientation mismatch while preparing the frame"
            return
        }

        let index = acceptedCount
        let filename = String(format: "frames/frame_%06d.jpg", index)
        let timestamp = now - (startTimestamp ?? now)
        let record = FrameRecord(
            index: index,
            filename: filename,
            timestamp: timestamp,
            width: k.width,
            height: k.height,
            intrinsics: [
                [k.fx, 0, k.cx],
                [0, k.fy, k.cy],
                [0, 0, 1],
            ],
            cameraToWorld: Self.rowMajorDoubles(from: transform),
            gravity: [0, -1, 0],
            exposureDuration: exposureValue,
            iso: nil,
            ev: ev,
            trackingState: .normal,
            sharpness: sharp,
            motionDeltaMeters: translationDelta,
            rotationDeltaDegrees: rotationDelta,
            coverageBin: yawBin
        )

        do {
            try store.appendFrame(jpegData: jpeg, record: record)
        } catch {
            errorMessage = "Could not save frame \(index): \(error.localizedDescription)"
            lastRejectReason = "Frame save failed"
            return
        }

        // Commit accepted keyframe.
        acceptedCount += 1
        coverageBins[yawBin] += 1
        if isNewBin {
            coveredBinCount = coverageBins.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
        }
        accumulatedTrajectoryMeters += translationDelta
        previousAcceptedTransform = transform
        previousAcceptedEV = ev
        lastAcceptedTimestamp = now
        lastRejectReason = ""

        if acceptedCount >= targetFrames {
            acceptingFrames = false
            guidance = "Target reached. Tap Finish to build your 3D model."
        } else {
            updateGuidance()
        }
    }

    // MARK: HUD helpers

    private func refreshDiskState() {
        let mb = ScanLibrary.availableDiskMB()
        availableDiskMB = mb
        let low = mb < Self.lowStorageWarningMB
        if lowStorage != low { lowStorage = low }
    }

    private func updateGuidance() {
        guard !isPaused, isRunning, !isFinished else { return }
        if acceptedCount >= targetFrames {
            guidance = "Target reached. Tap Finish to build your 3D model."
            return
        }
        let subject = mode == .room ? "room" : "object"
        let action = mode == .room ? "walk slowly around the" : "orbit slowly around the"
        if acceptedCount < Self.requiredPrefixFrames {
            let remaining = Self.requiredPrefixFrames - acceptedCount
            guidance = "Sweep 8+ prefix frames first: \(action) \(subject) — \(remaining) more setup frame\(remaining == 1 ? "" : "s")."
        } else if acceptedCount < Self.minimumRecommendedFrames {
            let remaining = Self.minimumRecommendedFrames - acceptedCount
            guidance = "Keep going — \(remaining) more frame\(remaining == 1 ? "" : "s") needed (12 minimum) before the model can reconstruct."
        } else if coveredBinCount < Self.yawBinCount {
            let remaining = Self.yawBinCount - coveredBinCount
            guidance = "Continue around the \(subject) — \(remaining) new angle\(remaining == 1 ? "" : "s") to cover."
        } else {
            guidance = "Coverage complete. Add closer detail frames, or tap Finish when ready."
        }
        if lowStorage {
            guidance += " Storage is low."
        }
    }

    // MARK: ARSessionDelegate

    // Delegate callbacks are nonisolated; each hops to the MainActor to touch controller state.

    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let box = ARFrameBox(frame)
        Task { @MainActor [weak self] in
            self?.process(box)
        }
    }

    nonisolated func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        let quality = Self.quality(from: camera.trackingState)
        let text = Self.trackingText(for: camera.trackingState, reason: camera.trackingStateReason)
        Task { @MainActor [weak self] in
            guard let self else { return }
            self.trackingQuality = quality
            self.trackingReason = text
        }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        let message = error.localizedDescription
        Task { @MainActor [weak self] in
            self?.errorMessage = "AR session error: \(message)"
        }
    }

    nonisolated func sessionWasInterrupted(_ session: ARSession) {
        Task { @MainActor [weak self] in
            guard let self, !self.isFinished else { return }
            self.guidance = "AR session interrupted. Move to a well-lit, textured area."
        }
    }

    nonisolated func sessionInterruptionEnded(_ session: ARSession) {
        Task { @MainActor [weak self] in
            guard let self, !self.isFinished, !self.isPaused else { return }
            self.updateGuidance()
        }
    }

    // MARK: Pure helpers

    nonisolated static func quality(from state: ARCamera.TrackingState) -> TrackingQuality {
        switch state {
        case .normal: return .normal
        case .limited: return .limited
        case .notAvailable: return .notAvailable
        @unknown default: return .notAvailable
        }
    }

    nonisolated static func trackingText(for state: ARCamera.TrackingState, reason: ARCamera.TrackingStateReason) -> String {
        switch state {
        case .normal:
            return "Tracking normal"
        case .notAvailable:
            return "Tracking unavailable — move device slowly"
        case .limited:
            switch reason {
            case .none:
                return "Initializing tracking — move device slowly"
            case .initializing:
                return "Initializing tracking — move device slowly"
            case .excessiveMotion:
                return "Moving too fast — slow down"
            case .insufficientFeatures:
                return "Not enough detail — add light or texture"
            case .relocalizing:
                return "Relocalizing — return to a previous position"
            @unknown default:
                return "Tracking limited — move slowly"
            }
        @unknown default:
            return "Tracking unavailable"
        }
    }

    nonisolated static func rejectionHint(quality: TrackingQuality, sharpness: Double, evDelta: Double, policy: CapturePolicy) -> String {
        if quality != .normal { return "Waiting for normal tracking" }
        if sharpness < policy.minSharpness { return "Too blurry — hold steadier" }
        if evDelta > policy.evJumpLimit { return "Lighting changed — hold steady for a moment" }
        return "Move a little further around for the next keyframe"
    }

    /// Camera-to-world as row-major `[[Double]]` (simd matrices are column-major).
    nonisolated static func rowMajorDoubles(from m: simd_float4x4) -> [[Double]] {
        (0..<4).map { r in
            (0..<4).map { c in Double(m[c][r]) }
        }
    }

    nonisolated static func translationDelta(from a: simd_float4x4, to b: simd_float4x4) -> Double {
        let dx = Double(b.columns.3.x - a.columns.3.x)
        let dy = Double(b.columns.3.y - a.columns.3.y)
        let dz = Double(b.columns.3.z - a.columns.3.z)
        return (dx * dx + dy * dy + dz * dz).squareRoot()
    }

    /// Geodesic rotation angle between two camera orientations, in degrees.
    nonisolated static func rotationDeltaDegrees(from a: simd_float4x4, to b: simd_float4x4) -> Double {
        // trace(R_a^T R_b) = sum_i dot(col_i(a), col_i(b))
        var trace = 0.0
        for c in 0..<3 {
            let av = a[c]
            let bv = b[c]
            trace += Double(av.x * bv.x + av.y * bv.y + av.z * bv.z)
        }
        let cosTheta = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
        return acos(cosTheta) * 180.0 / Double.pi
    }

    /// Yaw bin (0..<yawBinCount) of the camera's viewing direction around the vertical axis.
    nonisolated static func yawBin(for transform: simd_float4x4) -> Int {
        // Camera looks down local -Z; world forward = -(third column).
        let fx = -transform.columns.2.x
        let fz = -transform.columns.2.z
        let yaw = atan2(Double(fx), Double(fz)) // -π...π
        let normalized = (yaw + Double.pi) / (2.0 * Double.pi) // 0...1
        let bin = Int(floor(normalized * Double(yawBinCount)))
        return max(0, min(yawBinCount - 1, bin))
    }

    /// Normalised Laplacian variance of a downscaled 8-bit luma image.
    /// Returns min(1, variance / 600): crisp frames with normal texture land around 0.5–1.0,
    /// defocused frames stay below the `CapturePolicy.minSharpness` bar (0.18–0.22).
    nonisolated static func sharpness(of pixelBuffer: CVPixelBuffer, context: CIContext, colorSpace: CGColorSpace) -> Double {
        let ci = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = ci.extent
        guard extent.width > 1, extent.height > 1, extent.width.isFinite, extent.height.isFinite else { return 0 }

        let targetWidth: CGFloat = 128
        let scale = targetWidth / extent.width
        let w = max(8, Int((extent.width * scale).rounded()))
        let h = max(8, Int((extent.height * scale).rounded()))
        let scaled = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))

        var luma = [UInt8](repeating: 0, count: w * h)
        luma.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            context.render(
                scaled,
                toBitmap: base,
                rowBytes: w,
                bounds: CGRect(x: 0, y: 0, width: w, height: h),
                format: .L8,
                colorSpace: colorSpace
            )
        }

        var sum = 0.0
        var sumSq = 0.0
        var count = 0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let center = Double(luma[row + x])
                let lap = Double(luma[row + x - 1]) + Double(luma[row + x + 1])
                    + Double(luma[row - w + x]) + Double(luma[row + w + x]) - 4.0 * center
                sum += lap
                sumSq += lap * lap
                count += 1
            }
        }
        guard count > 0 else { return 0 }
        let mean = sum / Double(count)
        let variance = max(0, sumSq / Double(count) - mean * mean)
        return min(1.0, variance / 600.0)
    }

    /// Current interface orientation (used to bake portrait/upright rotation into frames).
    static func interfaceOrientation() -> UIInterfaceOrientation {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        if let scene = scenes.first(where: { $0.activationState == .foregroundActive }) ?? scenes.first {
            return scene.interfaceOrientation
        }
        return .portrait
    }
}

// MARK: - ARSessionDelegate conformance

extension ARCaptureController: ARSessionDelegate {}

// MARK: - Upright mapping

/// Maps ARKit's landscape sensor buffer + raw intrinsics into an upright JPEG for the given
/// interface orientation. ARKit's `capturedImage` is always delivered in the camera's native
/// landscape orientation; the pixel buffer needs a 90° rotation (`.right`) in portrait.
struct UprightCameraMapping {
    let orientation: CGImagePropertyOrientation

    init(uiOrientation: UIInterfaceOrientation) {
        switch uiOrientation {
        case .portrait:
            // Rotate raw image 90° clockwise for upright portrait.
            orientation = .right
        case .portraitUpsideDown:
            orientation = .left
        case .landscapeLeft:
            // Home button on the right: raw buffer is already upright.
            orientation = .up
        case .landscapeRight:
            orientation = .down
        default:
            orientation = .right
        }
    }

    /// Upright pixel intrinsics `(fx, fy, cx, cy)` and upright pixel size for a raw buffer
    /// of `rawWidth x rawHeight` with raw intrinsics `(fx, fy, cx, cy)`.
    func intrinsics(
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        rawWidth: Int,
        rawHeight: Int
    ) -> (fx: Double, fy: Double, cx: Double, cy: Double, width: Int, height: Int) {
        let w = Double(rawWidth)
        let h = Double(rawHeight)
        switch orientation {
        case .right:
            // 90° CW: raw (x, y) -> upright (H - y, x)
            return (fy, fx, h - cy, cx, rawHeight, rawWidth)
        case .left:
            // 90° CCW: raw (x, y) -> upright (y, W - x)
            return (fy, fx, cy, w - cx, rawHeight, rawWidth)
        case .down:
            // 180°: raw (x, y) -> upright (W - x, H - y)
            return (fx, fy, w - cx, h - cy, rawWidth, rawHeight)
        default:
            // .up: no rotation
            return (fx, fy, cx, cy, rawWidth, rawHeight)
        }
    }
}
