// Live ARKit capture screen: ARSCNView preview, keyframe/count/sharpness/tracking/thermal HUD,
// pause/resume, finish. Also hosts the capture → processing flow in one full-screen cover.
import SwiftUI
import UIKit
import ARKit
import SceneKit
import PhotoPhantomKit

// MARK: - ARSCNView preview

/// Live camera preview. No depth, plane or anchor visualisation — RGB + VIO tracking only.
struct ARPreviewContainer: UIViewRepresentable {
    @ObservedObject var controller: ARCaptureController

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = controller.session
        view.automaticallyUpdatesLighting = true
        view.antialiasingMode = .multisampling2X
        view.showsStatistics = false
        view.isUserInteractionEnabled = false
        view.backgroundColor = .black
        controller.attach(view)
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        if uiView.session !== controller.session {
            uiView.session = controller.session
        }
        if controller.arView !== uiView {
            controller.attach(uiView)
        }
    }
}

// MARK: - Capture screen

struct CaptureView: View {
    @ObservedObject var controller: ARCaptureController
    let store: SessionStore
    let mode: ScanMode
    let title: String
    /// Called once when the user finishes (or closes after an error). URL is nil if nothing
    /// was captured / the session failed to start.
    var onFinish: (URL?) -> Void

    @Environment(\.scenePhase) private var scenePhase
    @State private var didRequestFinish = false

    private var isObjectMode: Bool { mode == .object }

    var body: some View {
        ZStack {
            ARPreviewContainer(controller: controller)
                .ignoresSafeArea()

            LinearGradient(
                colors: [Color.black.opacity(0.55), Color.clear, Color.black.opacity(0.62)],
                startPoint: .top,
                endPoint: .bottom
            )
            .ignoresSafeArea()
            .allowsHitTesting(false)

            VStack(spacing: 14) {
                topHUD
                Spacer(minLength: 8)
                if controller.isPaused {
                    pausedOverlay
                }
                guidancePanel
                bottomControls
            }
            .padding(.horizontal, 18)
            .padding(.top, 10)
            .padding(.bottom, 14)
        }
        .preferredColorScheme(.dark)
        .statusBarHidden(true)
        .onAppear {
            controller.startSession(store: store)
        }
        .onDisappear {
            // Idempotent: marks the manifest `.captured` if the cover was dismissed without Finish.
            _ = controller.finishCapture()
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .background {
                controller.pause(reason: "Capture paused — app moved to the background.")
            }
        }
        .alert("Capture Error", isPresented: errorAlertPresented) {
            Button("OK") {
                let shouldClose = !controller.isRunning && controller.acceptedCount == 0
                controller.errorMessage = nil
                if shouldClose {
                    finish()
                }
            }
        } message: {
            Text(controller.errorMessage ?? "Unknown capture error")
        }
    }

    private var errorAlertPresented: Binding<Bool> {
        Binding(
            get: { controller.errorMessage != nil },
            set: { newValue in
                if !newValue { controller.errorMessage = nil }
            }
        )
    }

    // MARK: Top HUD

    private var topHUD: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(isObjectMode ? "Object Scan" : "Room Scan")
                    .font(.headline.weight(.semibold))
                    .foregroundStyle(.white)
                Text(title)
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.7))
                    .lineLimit(1)
                Label(
                    controller.trackingReason,
                    systemImage: controller.trackingQuality == .normal ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(controller.trackingQuality == .normal ? Color.green : Color.orange)
                .lineLimit(2)
            }
            .padding(10)
            .background(Color.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))

            Spacer(minLength: 4)

            VStack(alignment: .trailing, spacing: 8) {
                thermalBadge
                frameCounterPill
            }
        }
    }

    private var thermalBadge: some View {
        let style = thermalStyle
        return Label(style.label, systemImage: style.icon)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(style.color.opacity(0.25), in: Capsule())
            .foregroundStyle(style.color)
    }

    private var thermalStyle: (label: String, color: Color, icon: String) {
        switch controller.thermalState {
        case .nominal:
            return ("Cool", .green, "thermometer.low")
        case .fair:
            return ("Warm", .yellow, "thermometer.medium")
        case .serious:
            return ("Hot", .orange, "thermometer.high")
        case .critical:
            return ("Too hot", .red, "thermometer.sun.fill")
        @unknown default:
            return ("Thermal", .gray, "thermometer.medium")
        }
    }

    private var frameCounterPill: some View {
        VStack(alignment: .trailing, spacing: 1) {
            Text("\(controller.acceptedCount) / \(controller.targetFrames)")
                .font(.system(.title3, design: .rounded).weight(.bold))
                .monospacedDigit()
                .foregroundStyle(.white)
            Text("frames")
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.65))
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black.opacity(0.35), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(controller.acceptedCount) of \(controller.targetFrames) frames captured")
    }

    // MARK: Paused overlay

    private var pausedOverlay: some View {
        VStack(spacing: 8) {
            Image(systemName: "pause.circle.fill")
                .font(.system(size: 40))
                .foregroundStyle(.white)
            Text("Paused")
                .font(.title3.weight(.semibold))
                .foregroundStyle(.white)
            Text(controller.guidance)
                .font(.footnote)
                .foregroundStyle(.white.opacity(0.75))
                .multilineTextAlignment(.center)
        }
        .padding(18)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
    }

    // MARK: Guidance / telemetry panel

    private var guidancePanel: some View {
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "camera.aperture")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.8))
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.white.opacity(0.16))
                        Capsule()
                            .fill(sharpnessColor)
                            .frame(width: max(4, geo.size.width * CGFloat(clampedSharpness)))
                    }
                }
                .frame(height: 6)
                Text("Sharp \(Int((clampedSharpness * 100).rounded()))%")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.white.opacity(0.75))
                    .frame(width: 74, alignment: .trailing)
            }

            HStack(spacing: 4) {
                ForEach(0..<ARCaptureController.yawBinCount, id: \.self) { bin in
                    Capsule()
                        .fill(binColor(bin))
                        .frame(height: 5)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Yaw coverage \(controller.coveredBinCount) of \(ARCaptureController.yawBinCount) angles")

            if !controller.isPaused {
                Text(controller.guidance)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.white)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if controller.lowStorage {
                Label("Storage low (\(Int(controller.availableDiskMB)) MB free)", systemImage: "externaldrive.badge.exclamationmark")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.orange)
            }

            if !controller.isPaused && !controller.lastRejectReason.isEmpty {
                Text(controller.lastRejectReason)
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.65))
                    .multilineTextAlignment(.center)
            }
        }
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var clampedSharpness: Double {
        min(max(controller.sharpness, 0), 1)
    }

    private var sharpnessColor: Color {
        if clampedSharpness >= 0.45 { return .green }
        if clampedSharpness >= 0.22 { return .yellow }
        return .red
    }

    private func binColor(_ bin: Int) -> Color {
        let count = bin < controller.coverageBins.count ? controller.coverageBins[bin] : 0
        if count == 0 { return Color.white.opacity(0.16) }
        if count == 1 { return Color.accentColor }
        return Color.green
    }

    // MARK: Controls

    private var bottomControls: some View {
        HStack(spacing: 12) {
            Button {
                controller.togglePause()
            } label: {
                Label(controller.isPaused ? "Resume" : "Pause", systemImage: controller.isPaused ? "play.fill" : "pause.fill")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .buttonStyle(.plain)
            .disabled(!controller.isRunning)
            .opacity(controller.isRunning ? 1 : 0.5)

            Button {
                finish()
            } label: {
                Label("Finish", systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                    .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .buttonStyle(.plain)
            .disabled(didRequestFinish)
        }
    }

    private func finish() {
        guard !didRequestFinish else { return }
        didRequestFinish = true
        let url = controller.finishCapture()
        onFinish(url)
    }
}

// MARK: - Capture → processing container (single full-screen cover)

/// Hosts CaptureView and then ProcessingView in the same full-screen cover so finishing a
/// capture transitions without dismissing/re-presenting two covers in one update.
struct CaptureContainerView: View {
    let store: SessionStore
    let mode: ScanMode
    let title: String
    /// Called once when the flow ends. `result` is nil if the user cancelled or nothing was captured.
    var onComplete: (ReconstructionResult?) -> Void

    @StateObject private var controller = ARCaptureController()
    @State private var phase: Phase = .capture

    private enum Phase: Equatable {
        case capture
        case processing
        case finished
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            switch phase {
            case .capture:
                CaptureView(controller: controller, store: store, mode: mode, title: title) { url in
                    if url != nil {
                        phase = .processing
                    } else {
                        phase = .finished
                        onComplete(nil)
                    }
                }
            case .processing:
                ProcessingView(store: store, title: title) { result in
                    phase = .finished
                    onComplete(result)
                }
            case .finished:
                Color.black.ignoresSafeArea()
            }
        }
        .animation(.easeInOut(duration: 0.25), value: phase)
    }
}
