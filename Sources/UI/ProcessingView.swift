import SwiftUI

/// Hybrid on-device + automatic Tier-2 PhotoPhantom Studio M5 processing screen.
struct ProcessingView: View {
    let payload: PendingScanPayload
    let store: ScanStore
    var autoBuildComparison: Bool = false
    let onCompleted: (ScanRecord) -> Void

    @State private var stageIndex = 0
    @State private var statusText = "Extracting volumetric surface mesh..."
    @State private var progress: Double = 0.12
    @State private var sweepPhase: CGFloat = 0.0

    private var steps: [String] {
        if payload.pipelineProfile == .aiAssisted {
            return [
                "MoGe-2 depth prior (ViT-L HQ Room · ViT-S Object)",
                "Metal GPU Multi-View Stereo & planar TSDF",
                "MRF textures, CAD plan & A/B baseline"
            ]
        } else {
            return [
                "DepthAnythingV2 metric capture",
                "Metal GPU Multi-View Stereo & planar TSDF",
                "MRF multi-view USDZ & 2D CAD floor plan"
            ]
        }
    }

    var body: some View {
        ZStack {
            DarkGridBackground()

            VStack(spacing: 18) {
                HStack {
                    WeScanLogoPill()
                    Spacer()
                    Text(payload.mode.badgeText)
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(WeScanTheme.crimson, in: Capsule())
                }
                .padding(.horizontal, 20)
                .padding(.top, 12)

                VStack(alignment: .leading, spacing: 6) {
                    Text(payload.name)
                        .font(.system(size: 22, weight: .bold))
                        .foregroundColor(.white)
                    Text(payload.mode == .object
                         ? "Reconstructing 3D model on Metal GPU..."
                         : "Reconstructing metric 3D model & CAD floor plan...")
                        .font(.system(size: 14, weight: .medium))
                        .foregroundColor(WeScanTheme.textSecondary)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 20)

                ZStack {
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .fill(WeScanTheme.cardDark)
                        .overlay(
                            RoundedRectangle(cornerRadius: 20, style: .continuous)
                                .stroke(WeScanTheme.borderDark, lineWidth: 1)
                        )

                    if let preview = payload.previewMinimap {
                        Image(uiImage: preview)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .padding(16)
                    } else {
                        Image(systemName: "cube.transparent.fill")
                            .font(.system(size: 64))
                            .foregroundColor(WeScanTheme.meshCyan.opacity(0.6))
                    }

                    GeometryReader { geo in
                        let yPos = 14 + (geo.size.height - 28) * sweepPhase
                        Rectangle()
                            .fill(
                                LinearGradient(
                                    colors: [.clear, WeScanTheme.crimson, .clear],
                                    startPoint: .leading,
                                    endPoint: .trailing
                                )
                            )
                            .frame(height: 3)
                            .shadow(color: WeScanTheme.crimson, radius: 10)
                            .offset(y: yPos)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
                }
                .frame(maxHeight: 250)
                .padding(.horizontal, 20)

                VStack(alignment: .leading, spacing: 8) {
                    ProgressView(value: progress)
                        .tint(WeScanTheme.meshCyan)
                    Text(statusText)
                        .font(.system(size: 13, weight: .medium))
                        .foregroundColor(WeScanTheme.textSecondary)
                }
                .padding(.horizontal, 20)

                VStack(spacing: 10) {
                    ForEach(0..<steps.count, id: \.self) { idx in
                        HStack(spacing: 12) {
                            ZStack {
                                Circle()
                                    .fill(idx < stageIndex ? WeScanTheme.trackingGreen.opacity(0.2) :
                                          idx == stageIndex ? WeScanTheme.meshCyan.opacity(0.2) :
                                          Color.white.opacity(0.06))
                                    .frame(width: 26, height: 26)
                                if idx < stageIndex {
                                    Image(systemName: "checkmark")
                                        .font(.system(size: 12, weight: .bold))
                                        .foregroundColor(WeScanTheme.trackingGreen)
                                } else if idx == stageIndex {
                                    ProgressView()
                                        .tint(WeScanTheme.meshCyan)
                                        .scaleEffect(0.75)
                                } else {
                                    Circle()
                                        .stroke(Color.white.opacity(0.25), lineWidth: 1.5)
                                        .frame(width: 10, height: 10)
                                }
                            }
                            Text(steps[idx])
                                .font(.system(size: 14, weight: idx == stageIndex ? .semibold : .medium))
                                .foregroundColor(idx <= stageIndex ? .white : WeScanTheme.textSecondary)
                            Spacer()
                        }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 12)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(WeScanTheme.cardDark.opacity(idx == stageIndex ? 1.0 : 0.7))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .stroke(idx == stageIndex ? WeScanTheme.meshCyan.opacity(0.55) : WeScanTheme.borderDark, lineWidth: 1)
                                )
                        )
                    }
                }
                .padding(.horizontal, 20)

                Spacer()
            }
        }
        .onAppear {
            withAnimation(.easeInOut(duration: 1.6).repeatForever(autoreverses: true)) {
                sweepPhase = 1.0
            }
            runHybridPipeline()
        }
    }

    private func runHybridPipeline() {
        stageIndex = 1
        DispatchQueue.global(qos: .userInitiated).async {
            let tStart = CFAbsoluteTimeGetCurrent()
            var activeVolume = payload.volume
            var mvsCoveragePct: Float = 0

            // On-device Metal GPU MVS + locally-anchored metric neural TSDF fusion
            if payload.mvsKeyframes.count >= 2, let mvsEngine = try? MVSMetalEngine() {
                var mvsInputs = payload.mvsKeyframes
                // HQ Room prior: MoGe-2 ViT-L Normal (331M, mixed fp16 CoreML, portrait/landscape full-res)
                // replaces the fast ViT-S depth maps before MVS/TSDF. Runs on saved upright keyframe photos.
                if payload.pipelineProfile == .aiAssisted, payload.mode == .room,
                   mvsInputs.count == payload.keyframes.count {
                    DispatchQueue.main.async {
                        statusText = "MoGe-2 ViT-L HQ depth pass (0/\(mvsInputs.count))..."
                        progress = 0.10
                    }
                    if let refiner = try? LargePriorRefiner() {
                        refiner.refine(inputs: &mvsInputs, keyframes: payload.keyframes, outputDirectory: payload.outputDirectory) { done, total in
                            DispatchQueue.main.async {
                                statusText = "MoGe-2 ViT-L HQ depth pass (\(done)/\(total))..."
                                progress = 0.10 + 0.12 * Double(done) / Double(max(total, 1))
                            }
                        }
                    }
                }
                DispatchQueue.main.async {
                    statusText = "Running Metal GPU MVS (\(mvsInputs.count) views · \(payload.pipelineProfile.displayName))..."
                    progress = 0.22
                }
                let tuningOpt: AITuningProfile? = (payload.pipelineProfile == .aiAssisted) ? payload.aiTuning : nil
                let fusedFrames = mvsEngine.computeFusedDepths(
                    keyframes: mvsInputs,
                    mode: payload.mode,
                    focusCenter: payload.focusCenter,
                    tuning: tuningOpt
                )
                let totalMVS = fusedFrames.reduce(0) { $0 + $1.mvsVerifiedCount }
                let totalPix = max(1, fusedFrames.count * MVSMetalEngine.mvsWidth * MVSMetalEngine.mvsHeight)
                mvsCoveragePct = Float(totalMVS) / Float(totalPix) * 100.0

                let hdVolume = TSDFVolume(mode: payload.mode)
                let radius = payload.mode.objectFocusRadius ?? 0.55
                for k in 0..<fusedFrames.count {
                    let f = fusedFrames[k]
                    let inp = payload.mvsKeyframes[k]
                    _ = hdVolume.integrate(
                        depthMeters: f.depthMeters,
                        confidenceWeights: f.confidenceWeights,
                        isMVSMask: f.isMVSVerified,
                        rgb: f.rgb,
                        width: f.width,
                        height: f.height,
                        rawWidth: inp.rawWidth,
                        rawHeight: inp.rawHeight,
                        intrinsics: inp.intrinsics,
                        cameraTransform: inp.cameraTransform,
                        focusCenter: payload.focusCenter,
                        focusRadius: radius
                    )
                    let pct = 0.24 + 0.24 * Double(k + 1) / Double(max(1, fusedFrames.count))
                    DispatchQueue.main.async { progress = pct }
                }
                if !hdVolume.blocks.isEmpty {
                    activeVolume = hdVolume
                }
            }

            DispatchQueue.main.async {
                stageIndex = 2
                statusText = "Snapping planes, baking MRF textures & CAD..."
                progress = 0.52
            }

            let snapStrength: Float = (payload.mode == .object)
                ? 0.0
                : (payload.pipelineProfile == .aiAssisted ? payload.aiTuning.planarSnapStrength : 0.72)

            let meshOut = MeshPostProcessor.processAndExport(
                volume: activeVolume,
                keyframes: payload.keyframes,
                mode: payload.mode,
                planarSnapStrength: snapStrength,
                outputDirectory: payload.outputDirectory
            ) { msg, pct in
                DispatchQueue.main.async {
                    statusText = msg
                    progress = 0.52 + 0.30 * pct
                }
            }

            let cadOut = CADFloorPlanGenerator.generate(
                mesh: meshOut.mesh,
                keyframes: payload.keyframes,
                trajectoryWorld: payload.trajectoryWorld,
                mode: payload.mode,
                outputDirectory: payload.outputDirectory
            )

            let elapsed = CFAbsoluteTimeGetCurrent() - tStart
            let engineLabel = (payload.pipelineProfile == .aiAssisted)
                ? "MoGe-2 + Metal MVS"
                : "Normal · DA2 + MVS"
            let tunerSummary: String? = (payload.mode == .room && payload.pipelineProfile == .aiAssisted)
                ? "Snap \(Int(payload.aiTuning.planarSnapStrength * 100))%"
                : nil

            var record = ScanRecord(
                id: payload.id,
                name: payload.name,
                mode: payload.mode,
                createdAt: payload.createdAt,
                durationSeconds: payload.durationSeconds,
                widthMeters: cadOut.floorPlan.widthMeters,
                depthMeters: cadOut.floorPlan.depthMeters,
                heightMeters: cadOut.heightMeters,
                areaSqMeters: cadOut.floorPlan.areaSqMeters,
                triangleCount: meshOut.mesh.triangleCount,
                photoCount: payload.keyframes.count,
                isStudioHD: false,
                engineLabel: engineLabel,
                plyFilename: meshOut.plyFilename,
                objFilename: meshOut.objFilename,
                usdzFilename: meshOut.usdzFilename,
                floorPlanJSONFilename: cadOut.floorPlanJSONFilename,
                svgFilename: cadOut.svgFilename,
                dxfFilename: cadOut.dxfFilename,
                thumbnailFilename: cadOut.thumbnailFilename,
                pipelineProfile: payload.pipelineProfile,
                depthModelName: payload.pipelineProfile.depthModelDisplayName,
                aiTunerSummary: tunerSummary,
                processingSeconds: elapsed,
                mvsCoveragePercent: mvsCoveragePct,
                wallCount: cadOut.floorPlan.walls.count,
                pairedComparisonID: nil
            )

            store.save(record)

            if autoBuildComparison && payload.pipelineProfile == .aiAssisted && payload.keyframes.count >= 2 {
                DispatchQueue.main.async {
                    statusText = "Building Normal baseline for Compare tab..."
                    progress = 0.85
                }
                if let baselineRec = try? DualComparisonRunner.reconstructCounterpart(
                    from: record,
                    targetProfile: .normal,
                    store: store,
                    progressHandler: { msg, p in
                        DispatchQueue.main.async {
                            statusText = "Baseline: \(msg)"
                            progress = 0.85 + 0.14 * p
                        }
                    }
                ) {
                    record.pairedComparisonID = baselineRec.id
                }
            }

            DispatchQueue.main.async {
                stageIndex = 3
                progress = 1.0
                statusText = record.pairedComparisonID != nil ? "AI + Normal A/B pair ready!" : "3D model ready!"
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                    onCompleted(record)
                }
            }
        }
    }
}
