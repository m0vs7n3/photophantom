import SwiftUI
import ARKit
import SceneKit

struct ARScannerRepresentable: UIViewRepresentable {
    let controller: ScannerController

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.rendersContinuously = true
        view.contentScaleFactor = UIScreen.main.scale
        controller.attach(to: view)
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

/// Real-time non-LiDAR scanner HUD supporting Room Mode (2.5 cm + Minimap) and Object Mode (6 mm + 360° Orbit Ring).
struct ScannerView: View {
    @StateObject private var controller: ScannerController
    @Environment(\.dismiss) private var dismiss

    let store: ScanStore
    let onFinish: (PendingScanPayload) -> Void

    init(floorName: String, mode: ScanMode, pipelineProfile: PipelineProfile = .normal, store: ScanStore, onFinish: @escaping (PendingScanPayload) -> Void) {
        self.store = store
        self.onFinish = onFinish
        _controller = StateObject(wrappedValue: ScannerController(floorName: floorName, mode: mode, pipelineProfile: pipelineProfile, store: store))
    }

    var body: some View {
        ZStack {
            ARScannerRepresentable(controller: controller)
                .ignoresSafeArea()

            // Object-mode center aiming reticle before locking focus sphere
            if controller.mode == .object && !controller.isRecording {
                ZStack {
                    Circle()
                        .stroke(controller.isScaleLocked ? WeScanTheme.meshCyan : Color.yellow,
                                style: StrokeStyle(lineWidth: 2, dash: [6, 5]))
                        .frame(width: 92, height: 92)
                    Circle()
                        .fill(controller.isScaleLocked ? WeScanTheme.meshCyan : Color.yellow)
                        .frame(width: 6, height: 6)
                }
                .allowsHitTesting(false)
            }

            VStack {
                // Top HUD bar
                HStack(alignment: .top) {
                    Button {
                        controller.pauseARSession()
                        dismiss()
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 16, weight: .bold))
                            .foregroundColor(.white)
                            .frame(width: 44, height: 44)
                            .background(Color.black.opacity(0.68), in: Circle())
                            .overlay(Circle().stroke(Color.white.opacity(0.22), lineWidth: 0.75))
                    }
                    .accessibilityLabel("Close scanner")

                    Spacer()

                    VStack(spacing: 8) {
                        HStack(spacing: 10) {
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(controller.isRecording ? WeScanTheme.crimson : Color.gray)
                                    .frame(width: 8, height: 8)
                                Text(formatTime(controller.elapsedSeconds))
                                    .font(.system(size: 13, weight: .bold, design: .monospaced))
                                    .foregroundColor(.white)
                            }
                            Text(controller.floorName)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(.white.opacity(0.9))

                            Rectangle()
                                .fill(Color.white.opacity(0.22))
                                .frame(width: 1, height: 14)

                            HStack(spacing: 5) {
                                Circle()
                                    .fill(controller.trackingHealthy ? WeScanTheme.trackingGreen : Color.orange)
                                    .frame(width: 8, height: 8)
                                Text(controller.trackingLabel)
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundColor(.white)
                            }
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(Color.black.opacity(0.72), in: Capsule())
                        .overlay(Capsule().stroke(Color.white.opacity(0.14), lineWidth: 1))

                        HStack(spacing: 8) {
                            Button {
                                controller.toggleOverlayMode()
                            } label: {
                                HStack(spacing: 6) {
                                    Circle()
                                        .fill(WeScanTheme.meshCyan)
                                        .frame(width: 7, height: 7)
                                    Text("Overlay: \(controller.overlayMode.rawValue)")
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundColor(.white)
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 6)
                                .background(Color.black.opacity(0.68), in: Capsule())
                                .overlay(Capsule().stroke(Color.white.opacity(0.12), lineWidth: 1))
                            }

                            Text(controller.mode.badgeText)
                                .font(.system(size: 11, weight: .bold))
                                .foregroundColor(.white)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(WeScanTheme.crimson.opacity(0.85), in: Capsule())

                            if controller.pipelineProfile == .aiAssisted {
                                Text("MoGe-3 HQ")
                                    .font(WeScanTheme.plateCode(10))
                                    .foregroundColor(.white)
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6)
                                    .background(WeScanTheme.signalRed.opacity(0.92), in: Capsule())
                            }
                        }

                        if controller.pipelineProfile == .aiAssisted {
                            HStack(spacing: 6) {
                                Text(controller.aiTuning.sceneClass.uppercased())
                                    .font(WeScanTheme.plateCode(10))
                                    .foregroundColor(.white.opacity(0.82))
                                Text("·")
                                    .foregroundColor(.white.opacity(0.4))
                                Text(controller.aiTuning.liveGuidance)
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundColor(.white)
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 11)
                            .padding(.vertical, 5)
                            .background(Color.black.opacity(0.72), in: Capsule())
                            .overlay(Capsule().stroke(Color.white.opacity(0.18), lineWidth: 0.75))
                        }
                    }

                    Spacer()

                    Button {
                        controller.resetScan(store: store)
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                            .font(.system(size: 15, weight: .bold))
                            .foregroundColor(.white)
                            .frame(width: 44, height: 44)
                            .background(Color.black.opacity(0.68), in: Circle())
                            .overlay(Circle().stroke(Color.white.opacity(0.22), lineWidth: 0.75))
                    }
                    .accessibilityLabel("Reset scan")
                }
                .padding(.horizontal, 16)
                .padding(.top, 12)

                Spacer()

                // Bottom-left Coverage Indicator (Minimap for Room, 12-Sector Orbit Ring for Object) + Shutter
                HStack(alignment: .bottom) {
                    if controller.mode == .object {
                        OrbitCoverageCard(sectors: controller.orbitSectors, photoCount: controller.photoCount)
                    } else {
                        LiveMinimapCard(
                            image: controller.minimapImage,
                            yawRadians: controller.cameraYawRadians
                        )
                    }

                    Spacer()

                    VStack(spacing: 6) {
                        if controller.photoCount > 0 {
                            Label("\(controller.photoCount) HD photos", systemImage: "camera.fill")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(.white.opacity(0.9))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 4)
                                .background(Color.black.opacity(0.55), in: Capsule())
                        }
                        Text(controller.statusMessage)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundColor(controller.isScaleLocked ? .white : .yellow)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.black.opacity(0.72), in: Capsule())
                            .overlay(Capsule().stroke(Color.white.opacity(0.12), lineWidth: 1))
                    }

                    Spacer()

                    Button {
                        if let payload = controller.toggleRecording() {
                            onFinish(payload)
                        }
                    } label: {
                        ZStack {
                            Circle()
                                .strokeBorder(Color.white, lineWidth: 4)
                                .frame(width: 72, height: 72)
                                .shadow(color: .black.opacity(0.45), radius: 8)
                            if controller.isRecording {
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .fill(WeScanTheme.crimson)
                                    .frame(width: 28, height: 28)
                            } else {
                                Circle()
                                    .fill(WeScanTheme.crimson)
                                    .frame(width: 56, height: 56)
                            }
                        }
                    }
                    .accessibilityLabel(controller.isRecording ? "Stop Scan" : "Start Scan")
                }
                .padding(.horizontal, 18)
                .padding(.bottom, 20)
            }
        }
        .statusBarHidden(true)
        .onDisappear {
            controller.pauseARSession()
        }
    }

    private func formatTime(_ t: TimeInterval) -> String {
        let sec = Int(t)
        return String(format: "%02d:%02d", sec / 60, sec % 60)
    }
}

/// 12-sector 360° orbit guidance ring for close-range Object Mode.
struct OrbitCoverageCard: View {
    let sectors: [Bool]
    let photoCount: Int

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(red: 24 / 255, green: 28 / 255, blue: 34 / 255).opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.16), lineWidth: 1)
                )

            Canvas { ctx, size in
                let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                let radius: CGFloat = 42
                let segSpan = (2.0 * CGFloat.pi) / 12.0
                let gap: CGFloat = 0.08

                for i in 0..<12 {
                    let a0 = CGFloat(i) * segSpan + gap * 0.5 - CGFloat.pi * 0.5
                    let a1 = CGFloat(i + 1) * segSpan - gap * 0.5 - CGFloat.pi * 0.5
                    var arc = Path()
                    arc.addArc(center: center, radius: radius, startAngle: .radians(a0), endAngle: .radians(a1), clockwise: false)
                    let active = (i < sectors.count) && sectors[i]
                    ctx.stroke(arc,
                               with: .color(active ? WeScanTheme.trackingGreen : Color.white.opacity(0.20)),
                               style: StrokeStyle(lineWidth: 7, lineCap: .round))
                }
            }

            VStack(spacing: 2) {
                Text("\(sectors.filter { $0 }.count)/12")
                    .font(.system(size: 16, weight: .heavy, design: .rounded))
                    .foregroundColor(.white)
                Text("360° Orbit")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundColor(WeScanTheme.textSecondary)
            }
        }
        .frame(width: 116, height: 116)
        .shadow(color: .black.opacity(0.5), radius: 12)
    }
}

/// Live bottom-left orthographic coverage preview with blue dot & translucent white FOV wedge.
struct LiveMinimapCard: View {
    let image: UIImage?
    let yawRadians: Float

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(red: 24 / 255, green: 28 / 255, blue: 34 / 255).opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(Color.white.opacity(0.16), lineWidth: 1)
                )

            if let uiImg = image {
                Image(uiImage: uiImg)
                    .resizable()
                    .interpolation(.none)
                    .aspectRatio(contentMode: .fill)
                    .clipShape(RoundedRectangle(cornerRadius: 15, style: .continuous))
            }

            Canvas { ctx, size in
                let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
                let fov: CGFloat = 0.95
                let r: CGFloat = 34
                let a0 = CGFloat(yawRadians) - fov * 0.5
                let a1 = CGFloat(yawRadians) + fov * 0.5

                var wedge = Path()
                wedge.move(to: center)
                wedge.addArc(center: center, radius: r, startAngle: .radians(a0), endAngle: .radians(a1), clockwise: false)
                wedge.closeSubpath()

                ctx.fill(wedge, with: .color(Color.white.opacity(0.26)))
                ctx.stroke(wedge, with: .color(Color.white.opacity(0.75)), lineWidth: 1.5)

                let dotRect = CGRect(x: center.x - 5.5, y: center.y - 5.5, width: 11, height: 11)
                ctx.fill(Path(ellipseIn: dotRect), with: .color(WeScanTheme.meshCyan))
                ctx.stroke(Path(ellipseIn: dotRect), with: .color(.white), lineWidth: 2)
            }
        }
        .frame(width: 126, height: 126)
        .shadow(color: .black.opacity(0.5), radius: 12)
    }
}
