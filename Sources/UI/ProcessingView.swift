import SwiftUI

/// On-device reconstruction progress view styled as a Swiss architectural processing plate.
struct ProcessingView: View {
    let payload: PendingScanPayload
    let store: ScanStore
    var autoBuildComparison: Bool = false
    let onCompleted: (ScanRecord) -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var stageIndex = 0
    @State private var statusText = "Preparing keyframes..."
    @State private var progress: Double = 0.08
    @State private var sweepPhase: CGFloat = 0.0

    private var steps: [(code: String, title: String)] {
        if payload.pipelineProfile == .aiAssisted {
            return [
                ("01", "MoGe-3 ViT-L depth pass"),
                ("02", "Metal plane-sweep MVS and TSDF fusion"),
                ("03", "UV texture atlas, USDZ and CAD floorplan")
            ]
        } else {
            return [
                ("01", "Depth Anything V2 metric prior"),
                ("02", "Metal plane-sweep MVS and TSDF fusion"),
                ("03", "UV texture atlas, USDZ and CAD floorplan")
            ]
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            CatalogMasthead(
                title: payload.name,
                catalogMeta: payload.mode.badgeText
            )

            VStack(alignment: .leading, spacing: 18) {
                Text(payload.mode == .object
                     ? "Reconstructing metric object geometry on device."
                     : "Reconstructing metric room geometry and vector floorplan.")
                    .font(.subheadline)
                    .foregroundColor(WeScanTheme.inkSecondary)

                // Hairline-framed minimap plate
                ZStack {
                    Rectangle()
                        .fill(WeScanTheme.paperElevated)
                        .overlay(Rectangle().stroke(WeScanTheme.hairline, lineWidth: 0.75))

                    if let preview = payload.previewMinimap {
                        Image(uiImage: preview)
                            .resizable()
                            .aspectRatio(contentMode: .fit)
                            .padding(18)
                    } else {
                        Image(systemName: "cube")
                            .font(.system(size: 52, weight: .light))
                            .foregroundColor(WeScanTheme.inkSecondary)
                    }

                    if !reduceMotion {
                        GeometryReader { geo in
                            let yPos = 10 + (geo.size.height - 20) * sweepPhase
                            Rectangle()
                                .fill(WeScanTheme.signalRed.opacity(0.85))
                                .frame(height: 1.5)
                                .offset(y: yPos)
                        }
                        .clipped()
                    }
                }
                .frame(maxHeight: 260)

                // Progress bar + tabular percentage
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(statusText)
                            .font(.caption.weight(.medium))
                            .foregroundColor(WeScanTheme.ink)
                            .lineLimit(1)
                        Spacer()
                        Text("\(Int(progress * 100))%")
                            .font(WeScanTheme.metricText(12).weight(.semibold))
                            .foregroundColor(WeScanTheme.signalRed)
                    }

                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle()
                                .fill(WeScanTheme.hairline)
                                .frame(height: 2)
                            Rectangle()
                                .fill(WeScanTheme.signalRed)
                                .frame(width: max(2, geo.size.width * min(1, max(0, progress))), height: 2)
                        }
                    }
                    .frame(height: 2)
                }

                CatalogRule()

                // Numbered stage checklist
                VStack(spacing: 0) {
                    ForEach(0..<steps.count, id: \.self) { idx in
                        HStack(spacing: 12) {
                            Text(steps[idx].code)
                                .font(WeScanTheme.plateCode(12))
                                .foregroundColor(idx <= stageIndex ? WeScanTheme.signalRed : WeScanTheme.inkSecondary)
                                .frame(width: 24, alignment: .leading)
                            Text(steps[idx].title)
                                .font(.subheadline.weight(idx == stageIndex ? .semibold : .regular))
                                .foregroundColor(idx <= stageIndex ? WeScanTheme.ink : WeScanTheme.inkSecondary)
                            Spacer()
                            if idx < stageIndex {
                                Image(systemName: "checkmark")
                                    .font(.caption.weight(.bold))
                                    .foregroundColor(WeScanTheme.ink)
                            } else if idx == stageIndex {
                                ProgressView()
                                    .tint(WeScanTheme.signalRed)
                                    .scaleEffect(0.75)
                            }
                        }
                        .padding(.vertical, 12)

                        if idx < steps.count - 1 {
                            CatalogRule()
                        }
                    }
                }

                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.top, 12)
        }
        .background(WeScanTheme.paper.ignoresSafeArea())
        .onAppear {
            if !reduceMotion {
                withAnimation(.easeInOut(duration: 1.8).repeatForever(autoreverses: true)) {
                    sweepPhase = 1.0
                }
            }
            runHybridPipeline()
        }
    }

    private func runHybridPipeline() {
        stageIndex = 0
        DispatchQueue.global(qos: .userInitiated).async {
            let tStart = CFAbsoluteTimeGetCurrent()
            var activeVolume = payload.volume
            var mvsCoveragePct: Float = 0
            var usedMoGe3 = false

            if payload.mvsKeyframes.count >= 2, let mvsEngine = try? MVSMetalEngine() {
                var mvsInputs = payload.mvsKeyframes
                if payload.pipelineProfile == .aiAssisted,
                   mvsInputs.count == payload.keyframes.count {
                    DispatchQueue.main.async {
                        stageIndex = 0
                        statusText = "MoGe-3 ViT-L depth pass (0/\(mvsInputs.count))"
                        progress = 0.10
                    }
                    if let refiner = try? MoGe3PriorPass() {
                        refiner.refine(inputs: &mvsInputs, keyframes: payload.keyframes, outputDirectory: payload.outputDirectory) { done, total in
                            DispatchQueue.main.async {
                                statusText = "MoGe-3 ViT-L depth pass (\(done)/\(total))"
                                progress = 0.10 + 0.14 * Double(done) / Double(max(total, 1))
                            }
                        }
                        usedMoGe3 = true
                    }
                }
                DispatchQueue.main.async {
                    stageIndex = 1
                    statusText = "Metal plane-sweep MVS (\(mvsInputs.count) views)"
                    progress = 0.25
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
                    let pct = 0.28 + 0.22 * Double(k + 1) / Double(max(1, fusedFrames.count))
                    DispatchQueue.main.async { progress = pct }
                }
                if !hdVolume.blocks.isEmpty {
                    activeVolume = hdVolume
                }
            }

            DispatchQueue.main.async {
                stageIndex = 2
                statusText = "Generating texture atlas and CAD floorplan..."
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
                ? (usedMoGe3 ? "MoGe-3 + Metal MVS" : "MoGe-2 + Metal MVS")
                : "Baseline · DA2 + MVS"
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
                    statusText = "Building Baseline counterpart..."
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
                statusText = record.pairedComparisonID != nil ? "Pair ready" : "Plate complete"
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                    onCompleted(record)
                }
            }
        }
    }
}
