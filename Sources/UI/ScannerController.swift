import Foundation
import ARKit
import SceneKit
import SwiftUI
import UIKit
import CoreImage

enum MeshOverlayMode: String, CaseIterable {
    case mesh = "mesh"
    case solid = "solid"
    case off = "off"

    var next: MeshOverlayMode {
        switch self {
        case .mesh: return .solid
        case .solid: return .off
        case .off: return .mesh
        }
    }
}

/// Data handed off from live scanning into post-processing.
struct PendingScanPayload: Identifiable {
    let id: String
    let name: String
    let mode: ScanMode
    let pipelineProfile: PipelineProfile
    let aiTuning: AITuningProfile
    let createdAt: Date
    let durationSeconds: TimeInterval
    let volume: TSDFVolume
    let keyframes: [CapturedKeyframe]
    let mvsKeyframes: [MVSKeyframeInput]
    let focusCenter: SIMD3<Float>?
    let trajectoryWorld: [SIMD3<Float>]
    let previewMinimap: UIImage?
    let outputDirectory: URL
}

/// Real-time ARKit + CoreML DepthAnythingV2 + Per-Frame MetricScaleCalibrator + StereoDepthRefiner + TSDFVolume controller.
final class ScannerController: NSObject, ObservableObject, ARSessionDelegate {
    @Published var isRecording = false
    @Published var elapsedSeconds: TimeInterval = 0
    @Published var trackingLabel = "Initializing"
    @Published var trackingHealthy = false
    @Published var isScaleLocked = false
    @Published var estimatedAreaSqM: Float = 0
    @Published var estimatedTriCount: Int = 0
    @Published var stereoMatchCount: Int = 0
    @Published var photoCount: Int = 0
    @Published var overlayMode: MeshOverlayMode = .mesh
    @Published var minimapImage: UIImage?
    @Published var cameraYawRadians: Float = 0
    @Published var orbitSectors: [Bool] = Array(repeating: false, count: 12)
    @Published var statusMessage = "Move camera slowly to lock metric scale"
    @Published var aiTuning: AITuningProfile

    let floorName: String
    let mode: ScanMode
    let pipelineProfile: PipelineProfile

    private weak var scnView: ARSCNView?
    private let meshRootNode = SCNNode()
    private var focusRingNode: SCNNode?
    private var blockNodes: [BlockKey: SCNNode] = [:]
    private var planeAnchors: [UUID: ARPlaneAnchor] = [:]

    private let processingQueue = DispatchQueue(label: "com.wescan.tsdf.queue", qos: .userInitiated)
    private let stateLock = NSLock()
    private var isProcessingFrame = false

    private var depthEngine: DepthEngine?
    private let calibrator = MetricScaleCalibrator()
    private let stereoRefiner = StereoDepthRefiner()
    private var volume: TSDFVolume
    private var ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private var scanID = UUID().uuidString
    private var scanDirectory: URL
    private var scanStartTime: Date?
    private var timer: Timer?

    private var persistentFeaturePoints: [SIMD3<Float>] = []
    private var pendingDirtyBlocks = Set<BlockKey>()
    private var latestCenterDepthEstimate: Float?
    private var objectFocusCenter: SIMD3<Float>?
    private var nextKeyframeIndex = 0
    private var currentAngularSpeed: Float = 0

    private var lastIntegrateTime: TimeInterval = 0
    private var lastIntegrateTransform: simd_float4x4?
    private var hasIntegratedOnce = false
    private var lastMinimapTime: TimeInterval = 0
    private var lastFrameTransform: simd_float4x4?
    private var lastFrameTimestamp: TimeInterval = 0

    private var trajectoryWorld: [SIMD3<Float>] = []
    private var keyframes: [CapturedKeyframe] = []
    private var mvsKeyframes: [MVSKeyframeInput] = []
    private var latestMVSDepth: (timestamp: TimeInterval, depth: [Float])?
    private var lastKeyframePos: SIMD3<Float>?
    private var lastKeyframeFwd: SIMD3<Float>?

    init(floorName: String = "Ground floor", mode: ScanMode = .room, pipelineProfile: PipelineProfile = .normal, store: ScanStore) {
        self.floorName = floorName
        self.mode = mode
        self.pipelineProfile = pipelineProfile
        self.aiTuning = AITuningProfile.defaultProfile(for: mode)
        self.volume = TSDFVolume(mode: mode)
        self.calibrator.configure(for: mode)
        self.scanDirectory = store.scanDirectory(for: scanID)
        super.init()
        if pipelineProfile == .aiAssisted {
            LiquidAITunerEngine.shared.reset(for: mode)
        }
        if mode == .object {
            self.statusMessage = "Point center at object (30-70cm), move slowly to lock scale"
        }
        do {
            self.depthEngine = try DepthEngine(profile: pipelineProfile)
        } catch {
            self.statusMessage = "Depth model load error: \(error.localizedDescription)"
        }
    }

    func attach(to view: ARSCNView) {
        self.scnView = view
        view.session.delegate = self
        view.automaticallyUpdatesLighting = true
        if meshRootNode.parent == nil {
            view.scene.rootNode.addChildNode(meshRootNode)
        }
        startARSession()
    }

    func startARSession() {
        guard let view = scnView else { return }
        let config = ARWorldTrackingConfiguration()
        config.planeDetection = [.horizontal, .vertical]
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        view.session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    func pauseARSession() {
        scnView?.session.pause()
        timer?.invalidate()
        timer = nil
    }

    func toggleOverlayMode() {
        overlayMode = overlayMode.next
        let currentMode = overlayMode
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.meshRootNode.isHidden = (currentMode == .off)
            for (_, node) in self.blockNodes {
                guard let mat = node.geometry?.firstMaterial else { continue }
                if currentMode == .mesh {
                    mat.lightingModel = .constant
                    mat.diffuse.contents = UIColor(red: 0.42, green: 0.72, blue: 0.98, alpha: 0.78)
                    mat.fillMode = .lines
                    mat.transparency = 0.78
                } else if currentMode == .solid {
                    mat.lightingModel = .lambert
                    mat.diffuse.contents = UIColor.white
                    mat.emission.contents = UIColor.black
                    mat.fillMode = .fill
                    mat.transparency = 0.88
                }
            }
        }
    }

    func toggleRecording() -> PendingScanPayload? {
        if !isRecording {
            beginRecording()
            return nil
        } else {
            return stopAndBuildPayload()
        }
    }

    func resetScan(store: ScanStore) {
        timer?.invalidate()
        timer = nil
        isRecording = false
        elapsedSeconds = 0
        isScaleLocked = false
        estimatedAreaSqM = 0
        estimatedTriCount = 0
        stereoMatchCount = 0
        photoCount = 0
        minimapImage = nil
        orbitSectors = Array(repeating: false, count: 12)
        statusMessage = mode == .object
            ? "Point center at object (30-70cm), move slowly to lock scale"
            : "Move camera slowly to lock metric scale"

        processingQueue.async { [weak self] in
            guard let self = self else { return }
            self.volume.reset()
            self.calibrator.reset()
            self.stereoRefiner.reset()
            self.stateLock.lock()
            self.persistentFeaturePoints.removeAll()
            self.pendingDirtyBlocks.removeAll()
            self.objectFocusCenter = nil
            self.latestCenterDepthEstimate = nil
            self.trajectoryWorld.removeAll()
            self.keyframes.removeAll()
            self.mvsKeyframes.removeAll()
            self.latestMVSDepth = nil
            self.lastKeyframePos = nil
            self.lastKeyframeFwd = nil
            self.nextKeyframeIndex = 0
            self.currentAngularSpeed = 0
            self.hasIntegratedOnce = false
            self.lastIntegrateTransform = nil
            self.lastIntegrateTime = 0
            self.scanID = UUID().uuidString
            self.scanDirectory = store.scanDirectory(for: self.scanID)
            self.stateLock.unlock()
        }

        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.meshRootNode.childNodes.forEach { $0.removeFromParentNode() }
            self.focusRingNode?.removeFromParentNode()
            self.focusRingNode = nil
            self.blockNodes.removeAll()
            self.planeAnchors.removeAll()
            self.startARSession()
        }
    }

    private func beginRecording() {
        try? FileManager.default.createDirectory(at: scanDirectory, withIntermediateDirectories: true)

        // Lock object focus sphere around center reticle hit if scanning in Object Mode
        if mode == .object, let view = scnView {
            var lockedCenter: SIMD3<Float>?
            let centerPt = CGPoint(x: view.bounds.midX, y: view.bounds.midY)
            if let q = view.raycastQuery(from: centerPt, allowing: .estimatedPlane, alignment: .any),
               let hit = view.session.raycast(q).first {
                let c = hit.worldTransform.columns.3
                lockedCenter = SIMD3<Float>(c.x, c.y, c.z)
            } else if let camT = lastFrameTransform {
                let d = min(0.85, max(0.30, latestCenterDepthEstimate ?? 0.50))
                let camPos = SIMD3<Float>(camT.columns.3.x, camT.columns.3.y, camT.columns.3.z)
                let fwd = -SIMD3<Float>(camT.columns.2.x, camT.columns.2.y, camT.columns.2.z)
                lockedCenter = camPos + simd_normalize(fwd) * d
            }

            if let fc = lockedCenter {
                stateLock.lock(); objectFocusCenter = fc; stateLock.unlock()
                addFocusRingVisual(at: fc)
            }
        }

        scanStartTime = Date()
        elapsedSeconds = 0
        isRecording = true
        statusMessage = mode == .object
            ? "Orbit slowly 360° around object"
            : "Sweep walls, floor & corners steadily"

        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            guard let self = self, let start = self.scanStartTime, self.isRecording else { return }
            self.elapsedSeconds = Date().timeIntervalSince(start)
        }
    }

    private func addFocusRingVisual(at center: SIMD3<Float>) {
        focusRingNode?.removeFromParentNode()
        let torus = SCNTorus(ringRadius: CGFloat(mode.objectFocusRadius ?? 0.42), pipeRadius: 0.005)
        let mat = SCNMaterial()
        mat.lightingModel = .constant
        mat.diffuse.contents = UIColor(red: 88 / 255, green: 166 / 255, blue: 255 / 255, alpha: 0.65)
        torus.materials = [mat]
        let node = SCNNode(geometry: torus)
        node.position = SCNVector3(center.x, center.y, center.z)
        scnView?.scene.rootNode.addChildNode(node)
        focusRingNode = node
    }

    private func stopAndBuildPayload() -> PendingScanPayload {
        isRecording = false
        timer?.invalidate()
        timer = nil
        scnView?.session.pause()

        let duration = scanStartTime.map { Date().timeIntervalSince($0) } ?? elapsedSeconds
        stateLock.lock()
        let snapshotKeyframes = keyframes
        let snapshotMVS = mvsKeyframes
        let snapshotFocus = objectFocusCenter
        let snapshotTraj = trajectoryWorld
        let sid = scanID
        let sdir = scanDirectory
        stateLock.unlock()

        // Persist keyframes.json with ARKit 6-DoF VIO poses & intrinsics for Studio M5 & A/B re-reconstruction
        let poseEntries: [KeyframePoseEntry] = snapshotKeyframes.map { kf in
            let m = kf.cameraTransform
            let k = kf.intrinsics
            return KeyframePoseEntry(
                filename: kf.imageFilename,
                rawPhotoFilename: kf.rawPhotoFilename,
                rawWidth: kf.rawWidth,
                rawHeight: kf.rawHeight,
                cameraTransform: [
                    m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.0.w,
                    m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.1.w,
                    m.columns.2.x, m.columns.2.y, m.columns.2.z, m.columns.2.w,
                    m.columns.3.x, m.columns.3.y, m.columns.3.z, m.columns.3.w
                ],
                intrinsics: [
                    k.columns.0.x, k.columns.0.y, k.columns.0.z,
                    k.columns.1.x, k.columns.1.y, k.columns.1.z,
                    k.columns.2.x, k.columns.2.y, k.columns.2.z
                ]
            )
        }
        if let kfData = try? JSONEncoder().encode(poseEntries) {
            try? kfData.write(to: sdir.appendingPathComponent("keyframes.json"))
        }

        let finalTuning = (pipelineProfile == .aiAssisted) ? LiquidAITunerEngine.shared.currentProfile : aiTuning
        return PendingScanPayload(
            id: sid,
            name: floorName,
            mode: mode,
            pipelineProfile: pipelineProfile,
            aiTuning: finalTuning,
            createdAt: Date(),
            durationSeconds: max(1.0, duration),
            volume: volume,
            keyframes: snapshotKeyframes,
            mvsKeyframes: snapshotMVS,
            focusCenter: snapshotFocus,
            trajectoryWorld: snapshotTraj,
            previewMinimap: minimapImage,
            outputDirectory: sdir
        )
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) {
        for a in anchors {
            if let plane = a as? ARPlaneAnchor {
                stateLock.lock(); planeAnchors[plane.identifier] = plane; stateLock.unlock()
            }
        }
    }

    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) {
        for a in anchors {
            if let plane = a as? ARPlaneAnchor {
                stateLock.lock(); planeAnchors[plane.identifier] = plane; stateLock.unlock()
            }
        }
    }

    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
        for a in anchors {
            stateLock.lock(); planeAnchors.removeValue(forKey: a.identifier); stateLock.unlock()
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        updateTrackingStatus(frame.camera.trackingState)

        let camTransform = frame.camera.transform
        let camPos = SIMD3<Float>(camTransform.columns.3.x, camTransform.columns.3.y, camTransform.columns.3.z)
        let fwd = -SIMD3<Float>(camTransform.columns.2.x, camTransform.columns.2.y, camTransform.columns.2.z)
        let yaw = atan2(fwd.z, fwd.x)

        DispatchQueue.main.async { [weak self] in
            self?.cameraYawRadians = yaw
        }

        guard case .normal = frame.camera.trackingState else { return }

        let ts = frame.timestamp
        var frameTransStep: Float = 0
        if let prevT = lastFrameTransform, ts - lastFrameTimestamp > 0.005 {
            let dt = Float(ts - lastFrameTimestamp)
            let prevPos = SIMD3<Float>(prevT.columns.3.x, prevT.columns.3.y, prevT.columns.3.z)
            frameTransStep = simd_length(camPos - prevPos)
            let prevFwd = -SIMD3<Float>(prevT.columns.2.x, prevT.columns.2.y, prevT.columns.2.z)
            let cosAng = max(-1.0, min(1.0, simd_dot(simd_normalize(fwd), simd_normalize(prevFwd))))
            let angSpeed = acos(cosAng) / dt
            currentAngularSpeed = angSpeed
            if angSpeed > 1.9 && isRecording {
                DispatchQueue.main.async { [weak self] in
                    self?.statusMessage = "Slow down slightly for crisp stereo depth"
                }
            }
        }
        lastFrameTransform = camTransform
        lastFrameTimestamp = ts

        // Accumulate rolling ARKit VIO feature history (up to 2,000 points) for dense scale anchoring
        if let rawPts = frame.rawFeaturePoints?.points, !rawPts.isEmpty {
            stateLock.lock()
            for pt in rawPts {
                persistentFeaturePoints.append(pt)
            }
            if persistentFeaturePoints.count > 2000 {
                persistentFeaturePoints.removeFirst(persistentFeaturePoints.count - 2000)
            }
            stateLock.unlock()
        }

        if isRecording {
            recordTrajectoryAndKeyframeIfNeeded(frame: frame)
            if mode == .object, let fc = objectFocusCenter {
                let dVec = camPos - fc
                var ang = atan2(dVec.z, dVec.x)
                if ang < 0 { ang += 2.0 * Float.pi }
                let sector = min(11, max(0, Int(ang / (2.0 * Float.pi) * 12.0)))
                DispatchQueue.main.async { [weak self] in
                    if self?.orbitSectors[sector] == false {
                        self?.orbitSectors[sector] = true
                    }
                }
            }
        }

        stateLock.lock()
        let busy = isProcessingFrame
        if !busy { isProcessingFrame = true }
        let anchorsSnapshot = Array(planeAnchors.values)
        let featuresSnapshot = persistentFeaturePoints
        let focusCenter = objectFocusCenter
        stateLock.unlock()

        if busy { return }

        let pixelBuffer = frame.capturedImage
        let intrinsics = frame.camera.intrinsics
        let uiOrient = currentInterfaceOrientation()
        let recordingNow = isRecording
        let angSpeedSnap = currentAngularSpeed
        let transStepSnap = frameTransStep

        processingQueue.async { [weak self] in
            defer {
                self?.stateLock.lock()
                self?.isProcessingFrame = false
                self?.stateLock.unlock()
            }
            guard let self = self, let engine = self.depthEngine else { return }

            if self.pipelineProfile == .aiAssisted {
                LiquidAITunerEngine.shared.analyzeLiveFrame(
                    capturedImage: pixelBuffer,
                    timestamp: ts,
                    mode: self.mode,
                    planeCount: anchorsSnapshot.count,
                    translationStep: transStepSnap,
                    angularSpeed: angSpeedSnap
                )
                let updatedTuning = LiquidAITunerEngine.shared.currentProfile
                DispatchQueue.main.async {
                    self.aiTuning = updatedTuning
                }
            }

            let minDist: Float = (self.mode == .object) ? 0.025 : 0.055
            let minDeg: Float = (self.mode == .object) ? 4.0 : 6.0
            if recordingNow && self.hasIntegratedOnce, let lastPose = self.lastIntegrateTransform {
                let p0 = SIMD3<Float>(lastPose.columns.3.x, lastPose.columns.3.y, lastPose.columns.3.z)
                let dist = simd_length(camPos - p0)
                let f0 = -SIMD3<Float>(lastPose.columns.2.x, lastPose.columns.2.y, lastPose.columns.2.z)
                let cosA = max(-1.0, min(1.0, simd_dot(simd_normalize(f0), simd_normalize(fwd))))
                let deg = acos(cosA) * 180.0 / Float.pi
                if dist < minDist && deg < minDeg && (ts - self.lastIntegrateTime) < 0.35 && self.pendingDirtyBlocks.isEmpty {
                    return
                }
            }

            guard let neural = try? engine.estimateDisparity(
                capturedImage: pixelBuffer,
                interfaceOrientation: uiOrient
            ) else { return }

            // Build combined metric anchor set: Persistent ARKit VIO features + Plane Grids + Model-to-Frame TSDF Surface
            var worldAnchors = featuresSnapshot
            worldAnchors.reserveCapacity(featuresSnapshot.count + anchorsSnapshot.count * 16 + 350)

            for plane in anchorsSnapshot {
                let ext = plane.planeExtent
                let halfW = min(2.0, ext.width * 0.45)
                let halfH = min(2.0, ext.height * 0.45)
                for gz in 0..<4 {
                    let lz = -halfH + Float(gz) / 3.0 * (2.0 * halfH)
                    for gx in 0..<4 {
                        let lx = -halfW + Float(gx) / 3.0 * (2.0 * halfW)
                        let wp = plane.transform * SIMD4<Float>(lx, 0, lz, 1.0)
                        worldAnchors.append(SIMD3<Float>(wp.x, wp.y, wp.z))
                    }
                }
            }

            if self.hasIntegratedOnce {
                let modelAnchors = self.volume.sampleVisibleSurfacePoints(
                    cameraTransform: camTransform,
                    intrinsics: intrinsics,
                    rawWidth: neural.rawWidth,
                    rawHeight: neural.rawHeight,
                    maxPoints: 350
                )
                worldAnchors.append(contentsOf: modelAnchors)
            }

            let calibrated = self.calibrator.calibrate(
                disparity: neural.disparity,
                rgb: neural.rgb,
                width: neural.width,
                height: neural.height,
                rawWidth: neural.rawWidth,
                rawHeight: neural.rawHeight,
                intrinsics: intrinsics,
                cameraTransform: camTransform,
                worldAnchors: worldAnchors,
                hasExistingTSDF: self.hasIntegratedOnce
            )

            self.stateLock.lock()
            self.latestMVSDepth = (ts, neural.mvsDepthMeters)
            if calibrated.isCalibrated {
                let cVal = calibrated.depthMeters[(neural.height / 2) * neural.width + (neural.width / 2)]
                if cVal > 0 {
                    self.latestCenterDepthEstimate = cVal
                }
            }
            self.stateLock.unlock()

            DispatchQueue.main.async {
                self.isScaleLocked = calibrated.isCalibrated
                if calibrated.isCalibrated && !self.isRecording {
                    self.statusMessage = self.mode == .object
                        ? "Scale locked (±\(Int(calibrated.medianErrorMeters * 100))cm) · Aim center & Record"
                        : "Metric scale locked · Tap Record to scan"
                } else if !calibrated.isCalibrated && !self.isRecording {
                    self.statusMessage = "Move phone smoothly over textured surfaces (\(calibrated.inlierCount) pts)"
                }
            }

            guard calibrated.isCalibrated && self.isRecording else { return }

            // Multi-view ZNCC stereo refinement
            let refined = self.stereoRefiner.refine(
                depthMeters: calibrated.depthMeters,
                gray: neural.gray,
                width: neural.width,
                height: neural.height,
                rawWidth: neural.rawWidth,
                rawHeight: neural.rawHeight,
                intrinsics: intrinsics,
                cameraTransform: camTransform,
                minDepth: self.mode.minDepthMeters,
                maxDepth: self.mode.maxDepthMeters,
                minBaseline: self.mode.minStereoBaselineMeters
            )

            let dirtyBlocks = self.volume.integrate(
                depthMeters: refined.depthMeters,
                confidenceWeights: refined.confidenceWeights,
                rgb: calibrated.rgb,
                width: calibrated.width,
                height: calibrated.height,
                rawWidth: neural.rawWidth,
                rawHeight: neural.rawHeight,
                intrinsics: intrinsics,
                cameraTransform: camTransform,
                focusCenter: focusCenter,
                focusRadius: self.mode.objectFocusRadius ?? 0.42
            )

            self.hasIntegratedOnce = true
            self.lastIntegrateTransform = camTransform
            self.lastIntegrateTime = ts

            // Queue dirty blocks and flush up to 48 bricks per step so none are permanently dropped
            self.pendingDirtyBlocks.formUnion(dirtyBlocks)
            let batch = Array(self.pendingDirtyBlocks.prefix(48))
            for b in batch { self.pendingDirtyBlocks.remove(b) }

            let modeNow = self.overlayMode
            let wireframe = (modeNow != .solid)
            var updatedGeoms: [(BlockKey, SCNGeometry?)] = []
            for bk in batch {
                let m = MarchingCubes.extractBlockMesh(blockKey: bk, volume: self.volume, minWeight: 0.55)
                let geom = m.isEmpty ? nil : MarchingCubes.buildLiveWireframeGeometry(from: m, wireframe: wireframe)
                updatedGeoms.append((bk, geom))
            }

            var freshMinimap: UIImage? = nil
            if self.mode == .room && ts - self.lastMinimapTime >= 0.35 {
                self.lastMinimapTime = ts
                if let cg = self.volume.renderTopDownMinimap(cameraPos: camPos) {
                    freshMinimap = UIImage(cgImage: cg)
                }
            }

            let approxArea = Float(self.volume.blocks.count) * (self.volume.blockWorldSpan * self.volume.blockWorldSpan) * 0.22

            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                for (bk, geom) in updatedGeoms {
                    if let node = self.blockNodes[bk] {
                        node.geometry = geom
                    } else if let g = geom {
                        let node = SCNNode(geometry: g)
                        self.meshRootNode.addChildNode(node)
                        self.blockNodes[bk] = node
                    }
                }
                if let mini = freshMinimap {
                    self.minimapImage = mini
                }
                self.stereoMatchCount = refined.matchedPixelCount
                self.estimatedAreaSqM = max(self.estimatedAreaSqM, approxArea)
                self.estimatedTriCount = self.blockNodes.values.reduce(0) { acc, n in
                    acc + (n.geometry?.elements.first?.primitiveCount ?? 0)
                }
                if self.mode == .object {
                    let covered = self.orbitSectors.filter { $0 }.count
                    self.statusMessage = String(format: "Orbit %d/12 · %dk tris · %d MVS pts",
                                                covered, max(1, self.estimatedTriCount / 1000), refined.matchedPixelCount)
                } else {
                    self.statusMessage = String(format: "Metric %.1f m² · %dk tris · %d MVS",
                                                self.estimatedAreaSqM, max(1, self.estimatedTriCount / 1000), refined.matchedPixelCount)
                }
            }
        }
    }

    private func recordTrajectoryAndKeyframeIfNeeded(frame: ARFrame) {
        let t = frame.camera.transform
        let pos = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        let fwd = -SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z)

        stateLock.lock()
        let trajStep: Float = (mode == .object) ? 0.05 : 0.14
        let shouldAddTraj = trajectoryWorld.last.map { simd_length($0 - pos) >= trajStep } ?? true
        if shouldAddTraj {
            trajectoryWorld.append(pos)
        }

        let baseDist: Float = (pipelineProfile == .aiAssisted)
            ? LiquidAITunerEngine.shared.currentProfile.keyframeBaselineMeters
            : ((mode == .object) ? 0.10 : 0.24)
        let minKfDist = max(0.08, baseDist)
        let minKfDeg: Float = (mode == .object) ? 14.0 : 20.0
        var needKF = false
        var idx = 0
        if keyframes.count < mode.maxKeyframes && currentAngularSpeed < 1.15 {
            if let kp = lastKeyframePos, let kf = lastKeyframeFwd {
                let dist = simd_length(pos - kp)
                let cosA = max(-1.0, min(1.0, simd_dot(simd_normalize(fwd), simd_normalize(kf))))
                let deg = acos(cosA) * 180.0 / Float.pi
                // Require genuine translation for MVS baseline so spinning in place doesn't waste keyframe slots
                let transEnough = dist >= minKfDist
                let rotWithBaseline = (dist >= 0.10 && deg >= minKfDeg) || deg >= 38.0
                needKF = transEnough || rotWithBaseline
            } else {
                needKF = true
            }
        }
        if needKF {
            lastKeyframePos = pos
            lastKeyframeFwd = fwd
            nextKeyframeIndex += 1
            idx = nextKeyframeIndex
        }
        stateLock.unlock()

        guard needKF else { return }

        let uprightFilename = String(format: "photo_%02d.jpg", idx)
        let rawFilename = String(format: "raw_%02d.jpg", idx)
        let uprightURL = scanDirectory.appendingPathComponent(uprightFilename)
        let rawURL = scanDirectory.appendingPathComponent(rawFilename)

        let rawW = CVPixelBufferGetWidth(frame.capturedImage)
        let rawH = CVPixelBufferGetHeight(frame.capturedImage)
        let intrinsics = frame.camera.intrinsics
        let uiOrient = currentInterfaceOrientation()
        let capturedPB = frame.capturedImage
        let frameTs = frame.timestamp

        processingQueue.async { [weak self] in
            guard let self = self else { return }
            let ciImg = CIImage(cvPixelBuffer: capturedPB)

            // 0. Capture aligned 384x288 metric depth & RGBA8 for post-scan Metal GPU MVS
            self.stateLock.lock()
            let cached = (self.latestMVSDepth.map { abs($0.timestamp - frameTs) < 0.12 ? $0.depth : nil }) ?? nil
            self.stateLock.unlock()
            let mvsPair = try? self.depthEngine?.captureMVSMetricAndRGBA(
                capturedImage: capturedPB,
                interfaceOrientation: uiOrient,
                cachedMVSDepth: cached
            )

            // 1. Save tack-sharp 1440x1080 upright photo for Apple Photogrammetry / VGGT-1B & CAD UI
            let orientedCI: CIImage
            switch uiOrient {
            case .portrait: orientedCI = ciImg.oriented(.right)
            case .portraitUpsideDown: orientedCI = ciImg.oriented(.left)
            case .landscapeLeft: orientedCI = ciImg.oriented(.down)
            default: orientedCI = ciImg
            }
            let normExt = orientedCI.extent
            let oScale = min(1.0, 1440.0 / max(normExt.width, normExt.height))
            let resizedOriented = orientedCI.transformed(by: CGAffineTransform(scaleX: oScale, y: oScale))
            if let cgImg = self.ciContext.createCGImage(resizedOriented, from: resizedOriented.extent),
               let jpgData = UIImage(cgImage: cgImg).jpegData(compressionQuality: 0.90) {
                try? jpgData.write(to: uprightURL)
            }

            // 2. Save 960x720 JPEG in EXACT raw camera coordinates (matching intrinsics + cameraTransform for HD texture UV projection)
            let scaledRawCI = ciImg.transformed(by: CGAffineTransform(scaleX: 960.0 / CGFloat(rawW),
                                                                      y: 720.0 / CGFloat(rawH)))
            if let rawCG = self.ciContext.createCGImage(scaledRawCI, from: CGRect(x: 0, y: 0, width: 960, height: 720)),
               let rawJPG = UIImage(cgImage: rawCG).jpegData(compressionQuality: 0.88) {
                try? rawJPG.write(to: rawURL)
            }

            // 3. Low-res raw RGB buffer for vertex-color fallback
            let pw = 259, ph = 196
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
            CVPixelBufferCreate(kCFAllocatorDefault, pw, ph, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
            var rgb = [UInt8](repeating: 0, count: pw * ph * 3)
            if let outPB = pb {
                let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: CGFloat(pw) / CGFloat(rawW),
                                                                     y: CGFloat(ph) / CGFloat(rawH)))
                self.ciContext.render(scaled, to: outPB, bounds: CGRect(x: 0, y: 0, width: pw, height: ph),
                                      colorSpace: CGColorSpaceCreateDeviceRGB())
                CVPixelBufferLockBaseAddress(outPB, .readOnly)
                if let base = CVPixelBufferGetBaseAddress(outPB) {
                    let src = base.assumingMemoryBound(to: UInt8.self)
                    let bpr = CVPixelBufferGetBytesPerRow(outPB)
                    for y in 0..<ph {
                        for x in 0..<pw {
                            let s = src + y * bpr + x * 4
                            let d = (y * pw + x) * 3
                            rgb[d] = s[2]; rgb[d + 1] = s[1]; rgb[d + 2] = s[0]
                        }
                    }
                }
                CVPixelBufferUnlockBaseAddress(outPB, .readOnly)
            }

            let kf = CapturedKeyframe(
                id: UUID().uuidString,
                label: "Waypoint \(idx)",
                imageFilename: uprightFilename,
                rawPhotoFilename: rawFilename,
                timestamp: frame.timestamp,
                cameraTransform: t,
                intrinsics: intrinsics,
                rawWidth: rawW,
                rawHeight: rawH,
                previewWidth: pw,
                previewHeight: ph,
                previewRGB: rgb
            )
            self.stateLock.lock()
            self.keyframes.append(kf)
            if let mp = mvsPair {
                self.mvsKeyframes.append(MVSKeyframeInput(
                    rgba: mp.rgba,
                    neuralMetricDepth: mp.depthMeters,
                    cameraTransform: t,
                    intrinsics: intrinsics,
                    rawWidth: rawW,
                    rawHeight: rawH
                ))
            }
            let count = self.keyframes.count
            self.stateLock.unlock()

            DispatchQueue.main.async {
                self.photoCount = count
            }
        }
    }

    private func updateTrackingStatus(_ state: ARCamera.TrackingState) {
        let label: String
        let ok: Bool
        switch state {
        case .normal:
            label = "Tracking"
            ok = true
        case .limited(let reason):
            ok = false
            switch reason {
            case .excessiveMotion: label = "Too fast"
            case .insufficientFeatures: label = "Low texture"
            case .initializing: label = "Initializing"
            case .relocalizing: label = "Relocalizing"
            @unknown default: label = "Limited"
            }
        case .notAvailable:
            label = "Unavailable"
            ok = false
        }
        DispatchQueue.main.async { [weak self] in
            self?.trackingLabel = label
            self?.trackingHealthy = ok
        }
    }

    private func currentInterfaceOrientation() -> UIInterfaceOrientation {
        var orient: UIInterfaceOrientation = .portrait
        if Thread.isMainThread {
            orient = (UIApplication.shared.connectedScenes.first as? UIWindowScene)?.interfaceOrientation ?? .portrait
        } else {
            DispatchQueue.main.sync {
                orient = (UIApplication.shared.connectedScenes.first as? UIWindowScene)?.interfaceOrientation ?? .portrait
            }
        }
        return orient
    }
}
