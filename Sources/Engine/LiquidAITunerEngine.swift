import Foundation
import CoreGraphics
import CoreImage
import UIKit
import ARKit
#if canImport(LeapSDK)
import LeapSDK
#endif

/// Real-time local vision AI scene tuner combining:
/// 1) Ultra-fast Vision/ARKit telemetry analyzer (~3 ms, zero latency, always ready)
/// 2) Optional on-device Liquid AI LFM2.5-VL-450M (Q4_0 via LeapSDK) multimodal scene classifier
/// dynamically tuning keyframe baseline, MVS matching thresholds, MoGe-2 prior weighting, and wall snap strength.
final class LiquidAITunerEngine: ObservableObject {
    static let shared = LiquidAITunerEngine()

    enum LiquidModelState: Equatable {
        case notLoaded
        case downloading(progress: Double, status: String)
        case ready(name: String)
        case unavailable(reason: String)

        var isReady: Bool {
            if case .ready = self { return true }
            return false
        }

        var statusText: String {
            switch self {
            case .notLoaded:
                return "LFM2.5-VL-450M ready to download (~300 MB)"
            case .downloading(let p, let msg):
                return p > 0 ? "\(msg) (\(Int(p * 100))%)" : msg
            case .ready(let name):
                return "\(name) Active On-Device"
            case .unavailable(let reason):
                return reason
            }
        }
    }

    @Published private(set) var liquidState: LiquidModelState = .notLoaded
    @Published private(set) var currentProfile: AITuningProfile = .defaultProfile(for: .room)

    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let vlmQueue = DispatchQueue(label: "wescan.liquid.tuner", qos: .utility)
    private var lastTelemetryAnalyze: TimeInterval = 0
    private var lastVLMAnalyze: TimeInterval = 0
    private var isRunningVLM = false
    private var latestVLMSource: String?
    private var latestVLMHint: String?
    private var latestVLMScene: String?
    private var latestVLMWallSnap: Float?
    private var latestVLMBaseline: Float?

    #if canImport(LeapSDK)
    private var modelRunner: (any ModelRunner)?
    #endif

    private init() {
        #if !canImport(LeapSDK)
        liquidState = .unavailable(reason: "Vision + ARKit Neural Tuner (LeapSDK not linked)")
        #endif
    }

    func reset(for mode: ScanMode) {
        let def = AITuningProfile.defaultProfile(for: mode)
        lastTelemetryAnalyze = 0
        lastVLMAnalyze = 0
        latestVLMScene = nil
        latestVLMHint = nil
        latestVLMWallSnap = nil
        latestVLMBaseline = nil
        DispatchQueue.main.async {
            self.currentProfile = def
        }
    }

    @MainActor
    func loadLiquidModel() async {
        #if canImport(LeapSDK)
        guard modelRunner == nil else { return }
        liquidState = .downloading(progress: 0.01, status: "Fetching LFM2.5-VL-450M (Q4_0)")
        do {
            let runner = try await Leap.shared.load(
                model: "LFM2.5-VL-450M",
                quantization: "Q4_0",
                progress: { [weak self] progress, _ in
                    Task { @MainActor in
                        if progress < 0.99 {
                            self?.liquidState = .downloading(progress: progress, status: "Downloading LFM2.5-VL-450M")
                        } else {
                            self?.liquidState = .downloading(progress: 1.0, status: "Loading weights into unified RAM")
                        }
                    }
                }
            )
            self.modelRunner = runner
            self.liquidState = .ready(name: "Liquid AI LFM2.5-VL-450M")
        } catch {
            self.liquidState = .unavailable(reason: "LFM load failed: \(error.localizedDescription)")
        }
        #else
        liquidState = .unavailable(reason: "Vision + ARKit Neural Tuner active")
        #endif
    }

    /// Evaluates live image gradients, glare, ARPlane anchors, and camera translation vs rotation
    /// at ~1.5 Hz (< 4 ms) and asynchronously triggers LFM2.5-VL-450M every ~3.5 s when loaded.
    func analyzeLiveFrame(
        capturedImage: CVPixelBuffer,
        timestamp: TimeInterval,
        mode: ScanMode,
        planeCount: Int,
        translationStep: Float,
        angularSpeed: Float
    ) {
        guard timestamp - lastTelemetryAnalyze >= 0.65 else { return }
        lastTelemetryAnalyze = timestamp

        // Fast luminance gradient, texture variance, and specular glare analysis on luma Y plane
        CVPixelBufferLockBaseAddress(capturedImage, .readOnly)
        var texScore: Float = 0.5
        var glareFrac: Float = 0.0
        var hvRatio: Float = 1.0
        if let base = CVPixelBufferGetBaseAddressOfPlane(capturedImage, 0) {
            let w = CVPixelBufferGetWidthOfPlane(capturedImage, 0)
            let h = CVPixelBufferGetHeightOfPlane(capturedImage, 0)
            let bpr = CVPixelBufferGetBytesPerRowOfPlane(capturedImage, 0)
            let ptr = base.assumingMemoryBound(to: UInt8.self)
            var sumDiffX: Double = 0
            var sumDiffY: Double = 0
            var glare = 0
            var samples = 0
            let step = max(8, w / 48)
            for y in stride(from: step, to: h - step, by: step) {
                let row = ptr + y * bpr
                let rowUp = ptr + (y - step) * bpr
                for x in stride(from: step, to: w - step, by: step) {
                    let v = Int(row[x])
                    let vx = Int(row[x - step])
                    let vy = Int(rowUp[x])
                    sumDiffX += Double(abs(v - vx))
                    sumDiffY += Double(abs(v - vy))
                    if v > 242 { glare += 1 }
                    samples += 1
                }
            }
            if samples > 0 {
                texScore = Float((sumDiffX + sumDiffY) / (2.0 * Double(samples) * 28.0))
                glareFrac = Float(glare) / Float(samples)
                hvRatio = Float((sumDiffX + 1.0) / (sumDiffY + 1.0))
            }
        }
        CVPixelBufferUnlockBaseAddress(capturedImage, .readOnly)

        // Compute adaptive tuning profile from real-time geometric + texture signals
        var prof = AITuningProfile.defaultProfile(for: mode)
        if mode == .room {
            if angularSpeed > 0.95 && translationStep < 0.04 {
                prof.sceneClass = "Low Parallax Motion"
                prof.liveGuidance = "Translate phone sideways — avoid spinning in place"
                prof.keyframeBaselineMeters = 0.22
                prof.priorTrustWeight = 1.45
            } else if texScore < 0.22 {
                prof.sceneClass = "Blank Wall / Low Texture"
                prof.liveGuidance = "Low texture: sweep corners & floor edges for scale"
                prof.keyframeBaselineMeters = 0.28
                prof.planarSnapStrength = 0.88
                prof.mvsZnccThreshold = 0.62
                prof.priorTrustWeight = 1.65
            } else if glareFrac > 0.14 {
                prof.sceneClass = "Reflective / Bright Glare"
                prof.liveGuidance = "Glare detected: tilt slightly away from light"
                prof.keyframeBaselineMeters = 0.20
                prof.planarSnapStrength = 0.80
                prof.mvsZnccThreshold = 0.72
                prof.priorTrustWeight = 1.45
            } else if hvRatio > 1.45 && planeCount >= 2 {
                prof.sceneClass = "Corner / Wall Junction"
                prof.liveGuidance = "Great wall corner — hold steady as you pass"
                prof.keyframeBaselineMeters = 0.20
                prof.planarSnapStrength = 0.84
                prof.mvsZnccThreshold = 0.66
                prof.priorTrustWeight = 1.30
            } else if planeCount >= 3 {
                prof.sceneClass = "Furnished Indoor Room"
                prof.liveGuidance = "Steady capture — MoGe-2 + MVS locking walls"
                prof.keyframeBaselineMeters = 0.24
                prof.planarSnapStrength = 0.76
                prof.mvsZnccThreshold = 0.68
                prof.priorTrustWeight = 1.35
            } else {
                prof.sceneClass = "Indoor Space Scan"
                prof.liveGuidance = "Aim diagonally across wall + floor boundary"
                prof.keyframeBaselineMeters = 0.22
                prof.planarSnapStrength = 0.80
                prof.priorTrustWeight = 1.40
            }
        } else {
            if glareFrac > 0.14 {
                prof.sceneClass = "Glossy / Specular Object"
                prof.liveGuidance = "Keep tighter orbit steps for specular highlights"
                prof.keyframeBaselineMeters = 0.08
                prof.mvsZnccThreshold = 0.72
            } else {
                prof.sceneClass = texScore > 0.40 ? "Textured Object" : "Smooth Object"
                prof.liveGuidance = "Orbit evenly around all sides (28 views max)"
                prof.keyframeBaselineMeters = 0.10
                prof.mvsZnccThreshold = texScore > 0.40 ? 0.68 : 0.64
            }
        }

        // Merge recent Liquid AI VLM judgment when available
        if let vScene = latestVLMScene { prof.sceneClass = vScene }
        if let vHint = latestVLMHint { prof.liveGuidance = vHint }
        if let vSnap = latestVLMWallSnap, mode == .room { prof.planarSnapStrength = vSnap }
        if let vBase = latestVLMBaseline { prof.keyframeBaselineMeters = vBase }
        if let vSrc = latestVLMSource { prof.tunerSource = vSrc }

        DispatchQueue.main.async {
            self.currentProfile = prof
        }

        #if canImport(LeapSDK)
        if let runner = modelRunner, !isRunningVLM, (timestamp - lastVLMAnalyze) >= 3.5 {
            lastVLMAnalyze = timestamp
            isRunningVLM = true
            let ciImg = CIImage(cvPixelBuffer: capturedImage)
            let w = ciImg.extent.width
            let scale = min(1.0, 320.0 / max(w, 1))
            let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            if let cg = ciContext.createCGImage(scaled, from: scaled.extent),
               let jpg = UIImage(cgImage: cg).jpegData(compressionQuality: 0.70) {
                vlmQueue.async { [weak self] in
                    guard let self = self else { return }
                    Task {
                        await self.runLiquidVLMInference(runner: runner, jpegData: jpg, mode: mode)
                        self.isRunningVLM = false
                    }
                }
            } else {
                isRunningVLM = false
            }
        }
        #endif
    }

    #if canImport(LeapSDK)
    private func runLiquidVLMInference(runner: any ModelRunner, jpegData: Data, mode: ScanMode) async {
        let prompt = mode == .room
            ? "Analyze this indoor room scan camera frame. Reply ONLY compact JSON: {\"scene\":\"<2-3 words>\",\"hint\":\"<max 6 word camera tip>\",\"wall_snap\":0.82,\"baseline_m\":0.24}"
            : "Analyze this 3D object scan frame. Reply ONLY compact JSON: {\"scene\":\"<2-3 words>\",\"hint\":\"<max 6 word camera tip>\",\"wall_snap\":0.25,\"baseline_m\":0.10}"

        do {
            let imgContent = try ChatMessageContent.Image.fromJPEGData(jpegData)
            let msg = ChatMessage(
                role: .user,
                content: [imgContent as ChatMessageContent, ChatMessageContent.text(prompt)],
                reasoningContent: nil,
                functionCalls: nil
            )
            let conv = runner.createConversation(systemPrompt: nil)
            var full = ""
            for try await resp in conv.generateResponse(message: msg) {
                switch onEnum(of: resp) {
                case .chunk(let c):
                    full.append(c.text)
                default:
                    break
                }
            }
            if let start = full.firstIndex(of: "{"),
               let end = full.lastIndex(of: "}"),
               let data = String(full[start...end]).data(using: .utf8),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                latestVLMSource = "Liquid AI LFM2.5-VL-450M"
                if let s = json["scene"] as? String, !s.isEmpty {
                    latestVLMScene = String(s.prefix(28))
                }
                if let h = json["hint"] as? String, !h.isEmpty {
                    latestVLMHint = String(h.prefix(48))
                }
                if let ws = json["wall_snap"] as? Double {
                    latestVLMWallSnap = Float(min(0.92, max(0.20, ws)))
                }
                if let bm = json["baseline_m"] as? Double {
                    latestVLMBaseline = Float(min(0.45, max(0.08, bm)))
                }
            }
        } catch {
            // Keep Vision telemetry fallback active if a VLM turn fails
        }
    }
    #endif
}
