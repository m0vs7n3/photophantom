import SwiftUI

enum CompareDisplayMode: String, CaseIterable {
    case split3D = "Split"
    case normal3D = "Baseline"
    case ai3D = "MoGe-3"
    case cadDiff = "CAD"
}

/// Swiss catalog side-by-side A/B comparison contrasting Baseline (DA2 + MVS)
/// against MoGe-3 HQ (MoGe-3 ViT-L + MVS) on identical saved keyframes.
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
        VStack(spacing: 0) {
            CatalogMasthead(
                title: "Comparison",
                catalogMeta: "A/B · SAME FRAMES"
            )

            // Action & selector bar
            VStack(spacing: 10) {
                HStack(spacing: 10) {
                    CompareSelectorColumn(
                        code: "PLATE A · BASELINE",
                        accent: WeScanTheme.ink,
                        selectedName: scanA?.name ?? "None",
                        scans: normalScans,
                        onSelect: { selectedNormalID = $0.id }
                    )

                    Rectangle()
                        .fill(WeScanTheme.hairline)
                        .frame(width: 0.5, height: 38)

                    CompareSelectorColumn(
                        code: "PLATE B · MOGE-3 HQ",
                        accent: WeScanTheme.signalRed,
                        selectedName: scanB?.name ?? "None",
                        scans: aiScans,
                        onSelect: { selectedAIID = $0.id }
                    )
                }

                HStack(spacing: 10) {
                    Picker("View", selection: $displayMode) {
                        ForEach(CompareDisplayMode.allCases, id: \.self) { m in
                            Text(m.rawValue).tag(m)
                        }
                    }
                    .pickerStyle(.segmented)

                    if !allRawEligibleScans.isEmpty {
                        Menu {
                            ForEach(allRawEligibleScans) { rec in
                                let target: PipelineProfile = (rec.pipelineProfile == .aiAssisted) ? .normal : .aiAssisted
                                Button {
                                    generateCounterpart(from: rec, targetProfile: target)
                                } label: {
                                    Label("\(rec.name) -> \(target.displayName)", systemImage: "arrow.triangle.2.circlepath")
                                }
                            }
                        } label: {
                            Image(systemName: "arrow.triangle.2.circlepath")
                                .font(.subheadline.weight(.semibold))
                                .foregroundColor(WeScanTheme.ink)
                                .frame(width: 44, height: 34)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 6)
                                        .stroke(WeScanTheme.hairline, lineWidth: 1)
                                )
                        }
                        .disabled(isGeneratingCounterpart)
                        .accessibilityLabel("Run counterpart reconstruction")
                    }
                }

                if isGeneratingCounterpart {
                    HStack(spacing: 10) {
                        ProgressView(value: genProgress)
                            .tint(WeScanTheme.signalRed)
                        Text(genStatus)
                            .font(.caption.weight(.medium))
                            .foregroundColor(WeScanTheme.inkSecondary)
                            .lineLimit(1)
                    }
                }
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 10)

            CatalogRule()

            // Viewport region
            Group {
                if scanA == nil && scanB == nil {
                    emptyCompareView
                } else {
                    switch displayMode {
                    case .split3D:
                        HStack(spacing: 0) {
                            viewportPane(record: scanA, code: "A · BASELINE", highlight: false)
                            Rectangle().fill(WeScanTheme.ruleStrong).frame(width: 0.75)
                            viewportPane(record: scanB, code: "B · MOGE-3 HQ", highlight: true)
                        }
                    case .normal3D:
                        viewportPane(record: scanA, code: "A · DA2 METRIC + MVS", highlight: false)
                    case .ai3D:
                        viewportPane(record: scanB, code: "B · MOGE-3 VI-L + MVS", highlight: true)
                    case .cadDiff:
                        HStack(spacing: 0) {
                            cadPane(record: scanA, code: "A · CAD")
                            Rectangle().fill(WeScanTheme.ruleStrong).frame(width: 0.75)
                            cadPane(record: scanB, code: "B · CAD")
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let a = scanA, let b = scanB {
                CatalogRule(strong: true)
                ComparisonScorecard(normal: a, ai: b)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
                    .background(WeScanTheme.paper)
            } else if let only = scanB ?? scanA {
                CatalogRule(strong: true)
                singleSideCallout(record: only)
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
                    .background(WeScanTheme.paper)
            }
        }
        .background(WeScanTheme.paper.ignoresSafeArea())
        .onAppear { syncDefaultPair() }
        .onChange(of: store.scans.count) { _, _ in syncDefaultPair() }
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
    private func viewportPane(record: ScanRecord?, code: String, highlight: Bool) -> some View {
        ZStack(alignment: .topLeading) {
            if let rec = record {
                Model3DViewport(
                    record: rec,
                    store: store,
                    floorPlan: store.loadFloorPlan(for: rec),
                    darkTheme: false
                )
                .id("cmp3d_\(rec.id)_\(rec.triangleCount)")
            } else {
                WeScanTheme.paperSecondary
                    .overlay(
                        Text("No plate selected")
                            .font(.caption)
                            .foregroundColor(WeScanTheme.inkSecondary)
                    )
            }

            Text(code)
                .font(WeScanTheme.plateCode(10))
                .foregroundColor(highlight ? .white : WeScanTheme.ink)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(highlight ? WeScanTheme.signalRed : WeScanTheme.paperElevated.opacity(0.92))
                .overlay(Rectangle().stroke(WeScanTheme.hairline, lineWidth: 0.5))
                .padding(8)
        }
    }

    @ViewBuilder
    private func cadPane(record: ScanRecord?, code: String) -> some View {
        ZStack(alignment: .topLeading) {
            if let rec = record, let plan = store.loadFloorPlan(for: rec) {
                CADFloorPlanView(record: rec, plan: plan, store: store)
                    .id("cmpcad_\(rec.id)")
            } else {
                WeScanTheme.paperSecondary
                    .overlay(
                        Text("CAD unavailable")
                            .font(.caption)
                            .foregroundColor(WeScanTheme.inkSecondary)
                    )
            }

            Text(code)
                .font(WeScanTheme.plateCode(10))
                .foregroundColor(WeScanTheme.ink)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(WeScanTheme.paperElevated.opacity(0.92))
                .overlay(Rectangle().stroke(WeScanTheme.hairline, lineWidth: 0.5))
                .padding(8)
        }
    }

    private var emptyCompareView: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("NO PAIRED PLATES")
                .font(WeScanTheme.plateCode(11))
                .tracking(1.0)
                .foregroundColor(WeScanTheme.signalRed)
            Text("Record a scan in MoGe-3 HQ or Baseline, then replay the identical saved frames through the other depth model.")
                .font(WeScanTheme.displayHeading(19))
                .foregroundColor(WeScanTheme.ink)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        .background(WeScanTheme.paper)
    }

    private func singleSideCallout(record: ScanRecord) -> some View {
        let target: PipelineProfile = (record.pipelineProfile == .aiAssisted) ? .normal : .aiAssisted
        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("MISSING \(target.displayName.uppercased())")
                    .font(WeScanTheme.plateCode(10))
                    .foregroundColor(WeScanTheme.signalRed)
                Text("Replay \"\(record.name)\" keyframes to complete the pair.")
                    .font(.caption)
                    .foregroundColor(WeScanTheme.inkSecondary)
            }
            Spacer()
            Button {
                generateCounterpart(from: record, targetProfile: target)
            } label: {
                Text("Run \(target.displayName)")
                    .font(.subheadline.weight(.semibold))
                    .foregroundColor(.white)
                    .padding(.horizontal, 14)
                    .frame(minHeight: 44)
                    .background(WeScanTheme.signalRed, in: RoundedRectangle(cornerRadius: 4))
            }
            .buttonStyle(.plain)
            .disabled(isGeneratingCounterpart)
        }
    }

    private func generateCounterpart(from source: ScanRecord, targetProfile: PipelineProfile) {
        guard !isGeneratingCounterpart else { return }
        isGeneratingCounterpart = true
        genProgress = 0.05
        genStatus = "Loading \(targetProfile.displayName)..."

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

private struct CompareSelectorColumn: View {
    let code: String
    let accent: Color
    let selectedName: String
    let scans: [ScanRecord]
    let onSelect: (ScanRecord) -> Void

    var body: some View {
        Menu {
            if scans.isEmpty {
                Text("No plates recorded")
            } else {
                ForEach(scans) { rec in
                    Button {
                        onSelect(rec)
                    } label: {
                        Text("\(rec.name) · \(max(1, rec.triangleCount / 1000))k tris")
                    }
                }
            }
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                Text(code)
                    .font(WeScanTheme.plateCode(10))
                    .foregroundColor(accent)
                HStack(spacing: 4) {
                    Text(selectedName)
                        .font(.subheadline.weight(.semibold))
                        .foregroundColor(WeScanTheme.ink)
                        .lineLimit(1)
                    Spacer()
                    Image(systemName: "chevron.down")
                        .font(.caption2.weight(.bold))
                        .foregroundColor(WeScanTheme.inkSecondary)
                }
            }
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
        }
    }
}

private struct ComparisonScorecard: View {
    let normal: ScanRecord
    let ai: ScanRecord

    var body: some View {
        VStack(spacing: 6) {
            HStack {
                Text("METRIC")
                    .frame(width: 82, alignment: .leading)
                Text("A · BASELINE")
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text("B · MOGE-3 HQ")
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(WeScanTheme.plateCode(10))
            .foregroundColor(WeScanTheme.inkSecondary)

            CatalogRule()

            scoreRow(label: "Prior", a: normal.depthModelName, b: ai.depthModelName)
            scoreRow(
                label: "Triangles",
                a: "\(max(1, normal.triangleCount / 1000))k",
                b: "\(max(1, ai.triangleCount / 1000))k"
            )
            scoreRow(
                label: "Footprint",
                a: String(format: "%.2f×%.2f m (%.1f m²)", normal.widthMeters, normal.depthMeters, normal.areaSqMeters),
                b: String(format: "%.2f×%.2f m (%.1f m²)", ai.widthMeters, ai.depthMeters, ai.areaSqMeters)
            )
            scoreRow(
                label: "MVS / Walls",
                a: "\(Int(normal.mvsCoveragePercent))% · \(normal.wallCount)w",
                b: "\(Int(ai.mvsCoveragePercent))% · \(ai.wallCount)w"
            )
            if normal.processingSeconds > 0 || ai.processingSeconds > 0 {
                scoreRow(
                    label: "Elapsed",
                    a: normal.processingSeconds > 0 ? String(format: "%.1f s", normal.processingSeconds) : "—",
                    b: ai.processingSeconds > 0 ? String(format: "%.1f s", ai.processingSeconds) : "—"
                )
            }
        }
    }

    private func scoreRow(label: String, a: String, b: String) -> some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundColor(WeScanTheme.inkSecondary)
                .frame(width: 82, alignment: .leading)
            Text(a)
                .font(WeScanTheme.metricText(12))
                .foregroundColor(WeScanTheme.ink)
                .frame(maxWidth: .infinity, alignment: .leading)
                .lineLimit(1)
            Text(b)
                .font(WeScanTheme.metricText(12).weight(.semibold))
                .foregroundColor(WeScanTheme.signalRed)
                .frame(maxWidth: .infinity, alignment: .leading)
                .lineLimit(1)
        }
        .padding(.vertical, 1)
    }
}
