import SwiftUI

enum CompareDisplayMode: String, CaseIterable {
    case split3D = "Split 3D"
    case normal3D = "Normal"
    case ai3D = "AI 3D"
    case cadDiff = "CAD Diff"
}

/// Interactive A/B Comparison workspace contrasting Normal (DA2 Metric + MVS) vs
/// AI-Assisted (MoGe-2 ViT-S Normal + Liquid AI Realtime Tuner + MVS) 3D models, CAD plans, and metrics.
struct CompareView: View {
    @ObservedObject var store: ScanStore
    @State private var selectedNormalID: String = ""
    @State private var selectedAIID: String = ""
    @State private var displayMode: CompareDisplayMode = .split3D
    @State private var isGeneratingCounterpart = false
    @State private var genStatus = ""
    @State private var genProgress: Double = 0
    @State private var errorMessage: String?

    var initialSeedID: String? = nil

    private var normalScans: [ScanRecord] {
        store.scans.filter { $0.pipelineProfile == .normal }
    }

    private var aiScans: [ScanRecord] {
        store.scans.filter { $0.pipelineProfile == .aiAssisted }
    }

    private var allRawEligibleScans: [ScanRecord] {
        store.scans.filter { $0.photoCount >= 2 }
    }

    private var scanA: ScanRecord? {
        normalScans.first(where: { $0.id == selectedNormalID }) ?? normalScans.first
    }

    private var scanB: ScanRecord? {
        aiScans.first(where: { $0.id == selectedAIID }) ?? aiScans.first
    }

    var body: some View {
        ZStack {
            DarkGridBackground()

            VStack(spacing: 10) {
                // Header + A/B Reconstruct trigger
                HStack(spacing: 10) {
                    WeScanLogoPill()
                    Spacer()
                    if !allRawEligibleScans.isEmpty {
                        Menu {
                            ForEach(allRawEligibleScans) { rec in
                                let target: PipelineProfile = (rec.pipelineProfile == .aiAssisted) ? .normal : .aiAssisted
                                Button {
                                    generateCounterpart(from: rec, targetProfile: target)
                                } label: {
                                    Label("\(rec.name) -> Run \(target.displayName)", systemImage: "arrow.triangle.2.circlepath")
                                }
                            }
                        } label: {
                            HStack(spacing: 5) {
                                Image(systemName: "arrow.triangle.2.circlepath")
                                Text("Run A/B on Scan")
                            }
                            .font(.system(size: 11, weight: .bold))
                            .foregroundColor(.white)
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .background(WeScanTheme.crimson, in: Capsule())
                        }
                        .disabled(isGeneratingCounterpart)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 10)

                if isGeneratingCounterpart {
                    HStack(spacing: 10) {
                        ProgressView(value: genProgress)
                            .tint(WeScanTheme.meshCyan)
                        Text(genStatus)
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundColor(.white)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                    .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 12))
                    .padding(.horizontal, 16)
                }

                // A & B Selectors
                HStack(spacing: 10) {
                    CompareSelectorPill(
                        title: "NORMAL (BASELINE)",
                        accent: Color.blue,
                        selectedName: scanA?.name ?? "None yet",
                        scans: normalScans,
                        onSelect: { selectedNormalID = $0.id }
                    )
                    CompareSelectorPill(
                        title: "AI-ASSISTED (MoGe-2+LFM)",
                        accent: WeScanTheme.crimson,
                        selectedName: scanB?.name ?? "None yet",
                        scans: aiScans,
                        onSelect: { selectedAIID = $0.id }
                    )
                }
                .padding(.horizontal, 16)

                Picker("View", selection: $displayMode) {
                    ForEach(CompareDisplayMode.allCases, id: \.self) { m in
                        Text(m.rawValue).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 16)

                // Interactive 3D / CAD viewport region
                Group {
                    if scanA == nil && scanB == nil {
                        emptyCompareCard
                    } else {
                        switch displayMode {
                        case .split3D:
                            HStack(spacing: 8) {
                                viewportBox(record: scanA, label: "NORMAL", accent: Color.blue)
                                viewportBox(record: scanB, label: "AI-ASSISTED", accent: WeScanTheme.crimson)
                            }
                            .padding(.horizontal, 14)
                        case .normal3D:
                            viewportBox(record: scanA, label: "NORMAL · DA2 METRIC", accent: Color.blue)
                                .padding(.horizontal, 14)
                        case .ai3D:
                            viewportBox(record: scanB, label: "AI · MoGe-2 + LFM", accent: WeScanTheme.crimson)
                                .padding(.horizontal, 14)
                        case .cadDiff:
                            HStack(spacing: 8) {
                                cadBox(record: scanA, label: "NORMAL CAD")
                                cadBox(record: scanB, label: "AI-ASSISTED CAD")
                            }
                            .padding(.horizontal, 14)
                        }
                    }
                }
                .frame(maxHeight: .infinity)

                // Scorecard comparing Normal vs AI-Assisted metrics
                if let a = scanA, let b = scanB {
                    ComparisonScorecard(normal: a, ai: b)
                        .padding(.horizontal, 16)
                        .padding(.bottom, 8)
                } else if let only = scanB ?? scanA {
                    singleSideCallout(record: only)
                        .padding(.horizontal, 16)
                        .padding(.bottom, 8)
                }
            }
        }
        .onAppear { syncDefaultPair() }
        .onChange(of: store.scans.count) { _ in syncDefaultPair() }
        .alert("Comparison Error", isPresented: Binding(
            get: { errorMessage != nil },
            set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    private func syncDefaultPair() {
        if let seed = initialSeedID, let rec = store.scans.first(where: { $0.id == seed }) {
            if rec.pipelineProfile == .aiAssisted {
                selectedAIID = rec.id
                if let paired = rec.pairedComparisonID { selectedNormalID = paired }
            } else {
                selectedNormalID = rec.id
                if let paired = rec.pairedComparisonID { selectedAIID = paired }
            }
            return
        }
        if selectedNormalID.isEmpty || !normalScans.contains(where: { $0.id == selectedNormalID }) {
            if let pairedAI = aiScans.first(where: { $0.pairedComparisonID != nil }),
               let partner = normalScans.first(where: { $0.id == pairedAI.pairedComparisonID }) {
                selectedNormalID = partner.id
                selectedAIID = pairedAI.id
            } else {
                selectedNormalID = normalScans.first?.id ?? ""
                selectedAIID = aiScans.first?.id ?? ""
            }
        }
    }

    @ViewBuilder
    private func viewportBox(record: ScanRecord?, label: String, accent: Color) -> some View {
        ZStack(alignment: .topLeading) {
            if let rec = record {
                Model3DViewport(
                    record: rec,
                    store: store,
                    floorPlan: store.loadFloorPlan(for: rec),
                    darkTheme: true
                )
                .id("cmp3d_\(rec.id)_\(rec.triangleCount)")
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            } else {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(WeScanTheme.cardDark)
                    .overlay(
                        Text("No scan selected")
                            .font(.system(size: 12, weight: .medium))
                            .foregroundColor(WeScanTheme.textSecondary)
                    )
            }

            Text(label)
                .font(.system(size: 9, weight: .heavy))
                .foregroundColor(.white)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(accent.opacity(0.88), in: Capsule())
                .padding(8)
        }
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(accent.opacity(0.45), lineWidth: 1)
        )
    }

    @ViewBuilder
    private func cadBox(record: ScanRecord?, label: String) -> some View {
        ZStack(alignment: .topLeading) {
            if let rec = record, let plan = store.loadFloorPlan(for: rec) {
                CADFloorPlanView(record: rec, plan: plan, store: store)
                    .id("cmpcad_\(rec.id)")
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            } else {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(WeScanTheme.cardDark)
                    .overlay(
                        Text("CAD plan unavailable")
                            .font(.system(size: 12))
                            .foregroundColor(WeScanTheme.textSecondary)
                    )
            }

            Text(label)
                .font(.system(size: 9, weight: .heavy))
                .foregroundColor(.white)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color.black.opacity(0.75), in: Capsule())
                .padding(8)
        }
    }

    private var emptyCompareCard: some View {
        VStack(spacing: 12) {
            Image(systemName: "square.split.2x1.fill")
                .font(.system(size: 40))
                .foregroundColor(WeScanTheme.meshCyan)
            Text("No Scans to Compare Yet")
                .font(.system(size: 17, weight: .bold))
                .foregroundColor(.white)
            Text("Scan a room in Normal or AI-Assisted mode, then tap \"Run A/B on Scan\" to compare DepthAnythingV2 vs MoGe-2 + Liquid AI on the exact same frames.")
                .font(.system(size: 12))
                .foregroundColor(WeScanTheme.textSecondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 28)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func singleSideCallout(record: ScanRecord) -> some View {
        let target: PipelineProfile = (record.pipelineProfile == .aiAssisted) ? .normal : .aiAssisted
        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Missing \(target.displayName) Counterpart")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(.white)
                Text("Build \(target.displayName) on \"\(record.name)\" keyframes to compare side-by-side.")
                    .font(.system(size: 11))
                    .foregroundColor(WeScanTheme.textSecondary)
            }
            Spacer()
            Button {
                generateCounterpart(from: record, targetProfile: target)
            } label: {
                Text("Build \(target.displayName)")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(WeScanTheme.crimson, in: Capsule())
            }
            .disabled(isGeneratingCounterpart)
        }
        .padding(12)
        .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(WeScanTheme.borderDark, lineWidth: 1))
    }

    private func generateCounterpart(from source: ScanRecord, targetProfile: PipelineProfile) {
        guard !isGeneratingCounterpart else { return }
        isGeneratingCounterpart = true
        genProgress = 0.05
        genStatus = "Preparing \(targetProfile.displayName) reconstruction..."

        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let paired = try DualComparisonRunner.reconstructCounterpart(
                    from: source,
                    targetProfile: targetProfile,
                    store: store
                ) { msg, pct in
                    DispatchQueue.main.async {
                        self.genStatus = msg
                        self.genProgress = pct
                    }
                }
                DispatchQueue.main.async {
                    if targetProfile == .normal {
                        selectedNormalID = paired.id
                        selectedAIID = source.id
                    } else {
                        selectedAIID = paired.id
                        selectedNormalID = source.id
                    }
                    isGeneratingCounterpart = false
                }
            } catch {
                DispatchQueue.main.async {
                    isGeneratingCounterpart = false
                    errorMessage = error.localizedDescription
                }
            }
        }
    }
}

private struct CompareSelectorPill: View {
    let title: String
    let accent: Color
    let selectedName: String
    let scans: [ScanRecord]
    let onSelect: (ScanRecord) -> Void

    var body: some View {
        Menu {
            if scans.isEmpty {
                Text("No scans recorded")
            } else {
                ForEach(scans) { rec in
                    Button {
                        onSelect(rec)
                    } label: {
                        Text("\(rec.name) · \(rec.triangleCount / 1000)k tris")
                    }
                }
            }
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 4) {
                    Circle().fill(accent).frame(width: 6, height: 6)
                    Text(title)
                        .font(.system(size: 9, weight: .heavy))
                        .foregroundColor(WeScanTheme.textSecondary)
                }
                HStack {
                    Text(selectedName)
                        .font(.system(size: 12, weight: .bold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                    Spacer()
                    Image(systemName: "chevron.down")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundColor(WeScanTheme.textSecondary)
                }
            }
            .padding(10)
            .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(accent.opacity(0.45), lineWidth: 1))
        }
    }
}

private struct ComparisonScorecard: View {
    let normal: ScanRecord
    let ai: ScanRecord

    var body: some View {
        VStack(spacing: 6) {
            HStack {
                Text("NORMAL VS AI-ASSISTED SCORECARD")
                    .font(.system(size: 10, weight: .heavy))
                    .foregroundColor(WeScanTheme.meshCyan)
                Spacer()
                if let summary = ai.aiTunerSummary {
                    Text(summary)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundColor(WeScanTheme.trackingGreen)
                        .lineLimit(1)
                }
            }

            Divider().overlay(Color.white.opacity(0.12))

            scoreRow(label: "Depth Model", a: normal.depthModelName, b: ai.depthModelName)
            scoreRow(
                label: "Mesh Density",
                a: "\(max(1, normal.triangleCount / 1000))k tris",
                b: "\(max(1, ai.triangleCount / 1000))k tris"
            )
            scoreRow(
                label: "Dimensions",
                a: String(format: "%.2f×%.2f m (%.1fm²)", normal.widthMeters, normal.depthMeters, normal.areaSqMeters),
                b: String(format: "%.2f×%.2f m (%.1fm²)", ai.widthMeters, ai.depthMeters, ai.areaSqMeters)
            )
            scoreRow(
                label: "Walls & MVS",
                a: "\(normal.wallCount)w · \(Int(normal.mvsCoveragePercent))% MVS",
                b: "\(ai.wallCount)w · \(Int(ai.mvsCoveragePercent))% MVS"
            )
            if normal.processingSeconds > 0 || ai.processingSeconds > 0 {
                scoreRow(
                    label: "Recon Time",
                    a: normal.processingSeconds > 0 ? String(format: "%.1fs", normal.processingSeconds) : "—",
                    b: ai.processingSeconds > 0 ? String(format: "%.1fs", ai.processingSeconds) : "—"
                )
            }
        }
        .padding(11)
        .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(WeScanTheme.borderDark, lineWidth: 1))
    }

    private func scoreRow(label: String, a: String, b: String) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.system(size: 10, weight: .semibold))
                .foregroundColor(WeScanTheme.textSecondary)
                .frame(width: 78, alignment: .leading)
            Text(a)
                .font(.system(size: 10, weight: .bold))
                .foregroundColor(.white.opacity(0.9))
                .frame(maxWidth: .infinity, alignment: .leading)
                .lineLimit(1)
            Text(b)
                .font(.system(size: 10, weight: .bold))
                .foregroundColor(WeScanTheme.trackingGreen)
                .frame(maxWidth: .infinity, alignment: .leading)
                .lineLimit(1)
        }
    }
}
