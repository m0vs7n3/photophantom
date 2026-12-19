import SwiftUI

enum HomeRootTab: Int, Hashable {
    case normal = 0
    case aiAssisted = 1
    case compare = 2
}

/// Three-tab Swiss architecture catalog workspace:
/// Baseline (DA2 + MVS), HQ (MoGe-3 ViT-L + MVS), and Compare (same-frames A/B).
struct HomeView: View {
    @StateObject private var store = ScanStore()

    @State private var activeTab: HomeRootTab = .aiAssisted
    @State private var showNamePrompt = false
    @State private var selectedMode: ScanMode = .room
    @State private var pendingProfile: PipelineProfile = .aiAssisted
    @State private var autoBuildComparison = true
    @State private var newFloorName = "Room 01"
    @State private var showScanner = false
    @State private var pendingPayload: PendingScanPayload?
    @State private var openedRecord: ScanRecord?
    @State private var compareSeedID: String?

    var body: some View {
        NavigationStack {
            TabView(selection: $activeTab) {
                profileWorkspace(for: .normal)
                    .tabItem {
                        Label("Baseline", systemImage: "cube")
                    }
                    .tag(HomeRootTab.normal)

                profileWorkspace(for: .aiAssisted)
                    .tabItem {
                        Label("MoGe-3 HQ", systemImage: "square.3.layers.3d")
                    }
                    .tag(HomeRootTab.aiAssisted)

                CompareView(store: store, initialSeedID: compareSeedID)
                    .tabItem {
                        Label("Compare", systemImage: "square.split.2x1")
                    }
                    .tag(HomeRootTab.compare)
            }
            .tint(WeScanTheme.signalRed)
            .navigationDestination(item: $openedRecord) { record in
                ScanDetailView(record: record, store: store)
            }
            .alert(selectedMode == .object ? "New Object Plate" : "New Space Plate", isPresented: $showNamePrompt) {
                TextField(selectedMode == .object ? "e.g. Ceramic cup" : "e.g. Studio north", text: $newFloorName)
                Button("Start Capture") { showScanner = true }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text(pendingProfile == .aiAssisted
                     ? "Captures ARKit keyframes, runs MoGe-3 ViT-L prior refinement, Metal plane-sweep MVS, and TSDF fusion on device."
                     : "Runs Depth Anything V2 Metric Indoor Small with Metal plane-sweep MVS and TSDF fusion for comparison.")
            }
            .fullScreenCover(isPresented: $showScanner) {
                ScannerView(
                    floorName: newFloorName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? (selectedMode == .object ? "Object" : "Room")
                        : newFloorName,
                    mode: selectedMode,
                    pipelineProfile: pendingProfile,
                    store: store
                ) { payload in
                    showScanner = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                        pendingPayload = payload
                    }
                }
            }
            .fullScreenCover(item: $pendingPayload) { payload in
                ProcessingView(
                    payload: payload,
                    store: store,
                    autoBuildComparison: (payload.pipelineProfile == .aiAssisted && autoBuildComparison)
                ) { completed in
                    pendingPayload = nil
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                        if let pairedID = completed.pairedComparisonID, !pairedID.isEmpty {
                            compareSeedID = completed.id
                            activeTab = .compare
                        } else {
                            openedRecord = completed
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func profileWorkspace(for profile: PipelineProfile) -> some View {
        let filteredScans = store.scans.filter { $0.pipelineProfile == profile }

        VStack(spacing: 0) {
            CatalogMasthead(
                title: profile == .aiAssisted ? "Scan Archive" : "Baseline Archive",
                catalogMeta: "\(profile.badgeText) · \(filteredScans.count) PLATES"
            )

            // Concise pipeline spec row
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(profile == .aiAssisted ? "PRIOR" : "BASE")
                    .font(WeScanTheme.plateCode(11))
                    .foregroundColor(WeScanTheme.signalRed)
                Text(profile == .aiAssisted
                     ? "MoGe-3 ViT-L · Metal MVS · 1.8 cm / 8 mm"
                     : "DA2 Metric · Metal MVS · 1.8 cm / 8 mm")
                    .font(.caption)
                    .foregroundColor(WeScanTheme.inkSecondary)
                    .lineLimit(1)
                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 6)

            if profile == .aiAssisted {
                CatalogRule()
                    .padding(.horizontal, 20)
                Toggle(isOn: $autoBuildComparison) {
                    Text("Build paired baseline after scan")
                        .font(.subheadline)
                        .foregroundColor(WeScanTheme.ink)
                }
                .tint(WeScanTheme.signalRed)
                .padding(.horizontal, 20)
                .padding(.vertical, 9)
                .frame(minHeight: 44)
            }

            CatalogRule()

            if filteredScans.isEmpty {
                emptyArchiveView(for: profile)
            } else {
                List {
                    ForEach(Array(filteredScans.enumerated()), id: \.element.id) { index, scan in
                        Button {
                            openedRecord = scan
                        } label: {
                            CatalogPlateRow(
                                plateNumber: index + 1,
                                scan: scan,
                                store: store
                            )
                        }
                        .buttonStyle(.plain)
                        .listRowBackground(WeScanTheme.paper)
                        .listRowInsets(EdgeInsets(top: 0, leading: 20, bottom: 0, trailing: 20))
                        .listRowSeparatorTint(WeScanTheme.hairline)
                    }
                    .onDelete { offsets in
                        for idx in offsets {
                            store.delete(filteredScans[idx])
                        }
                    }
                }
                .listStyle(.plain)
                .scrollContentBackground(.hidden)
                .background(WeScanTheme.paper)
            }

            CatalogRule(strong: true)

            // Primary capture action bar (48pt minimum height)
            HStack(spacing: 12) {
                Button {
                    pendingProfile = profile
                    selectedMode = .room
                    let count = filteredScans.filter { $0.mode == .room }.count + 1
                    newFloorName = String(format: "Room %02d", count)
                    showNamePrompt = true
                } label: {
                    VStack(spacing: 2) {
                        HStack(spacing: 6) {
                            Image(systemName: "viewfinder")
                                .font(.subheadline.weight(.semibold))
                            Text("Scan Room")
                                .font(WeScanTheme.displayHeading(16))
                        }
                        Text(profile == .aiAssisted ? "1.8 cm voxel · CAD plan" : "DA2 baseline · CAD plan")
                            .font(.caption2)
                            .opacity(0.86)
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .background(WeScanTheme.signalRed, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                }
                .buttonStyle(.plain)

                Button {
                    pendingProfile = profile
                    selectedMode = .object
                    let count = filteredScans.filter { $0.mode == .object }.count + 1
                    newFloorName = String(format: "Object %02d", count)
                    showNamePrompt = true
                } label: {
                    VStack(spacing: 2) {
                        HStack(spacing: 6) {
                            Image(systemName: "cube")
                                .font(.subheadline.weight(.semibold))
                            Text("Scan Object")
                                .font(WeScanTheme.displayHeading(16))
                        }
                        Text("8 mm voxel · 360° orbit")
                            .font(.caption2)
                            .foregroundColor(WeScanTheme.inkSecondary)
                    }
                    .foregroundColor(WeScanTheme.ink)
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(WeScanTheme.paperElevated)
                            .overlay(
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .stroke(WeScanTheme.ink.opacity(0.35), lineWidth: 1)
                            )
                    )
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .background(WeScanTheme.paper)
        }
        .background(WeScanTheme.paper.ignoresSafeArea())
    }

    private func emptyArchiveView(for profile: PipelineProfile) -> some View {
        VStack(alignment: .leading, spacing: 20) {
            Spacer()

            Text("NO PLATES RECORDED")
                .font(WeScanTheme.plateCode(11))
                .tracking(1.0)
                .foregroundColor(WeScanTheme.signalRed)

            Text(profile == .aiAssisted
                 ? "Capture a room or object to generate a metric USDZ mesh and CAD floorplan."
                 : "Baseline scans use Depth Anything V2 Metric Small for same-frame comparison.")
                .font(WeScanTheme.displayHeading(21))
                .foregroundColor(WeScanTheme.ink)
                .fixedSize(horizontal: false, vertical: true)

            CatalogRule()

            VStack(spacing: 12) {
                specLine(index: "01", label: "Pose", value: "ARKit 6-DoF visual-inertial odometry")
                specLine(index: "02", label: "Prior", value: profile == .aiAssisted ? "MoGe-3 ViT-L Normal (CoreML)" : "Depth Anything V2 Metric Small")
                specLine(index: "03", label: "Stereo", value: "Metal plane-sweep ZNCC, 5-8 views")
                specLine(index: "04", label: "Export", value: "Textured USDZ, OBJ, PLY, DXF, SVG")
            }

            Spacer()
        }
        .padding(.horizontal, 20)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .background(WeScanTheme.paper)
    }

    private func specLine(index: String, label: String, value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(index)
                .font(WeScanTheme.plateCode(11))
                .foregroundColor(WeScanTheme.inkSecondary)
                .frame(width: 22, alignment: .leading)
            Text(label)
                .font(.caption.weight(.semibold))
                .foregroundColor(WeScanTheme.ink)
                .frame(width: 48, alignment: .leading)
            Text(value)
                .font(.caption)
                .foregroundColor(WeScanTheme.inkSecondary)
            Spacer()
        }
    }
}

private struct CatalogPlateRow: View {
    let plateNumber: Int
    let scan: ScanRecord
    let store: ScanStore

    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            // Archival thumbnail with sharp 2pt corners and hairline border
            let thumbURL = store.fileURL(scanID: scan.id, filename: scan.thumbnailFilename)
            Group {
                if let img = UIImage(contentsOfFile: thumbURL.path) {
                    Image(uiImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                } else {
                    Rectangle()
                        .fill(WeScanTheme.paperSecondary)
                        .overlay(
                            Image(systemName: scan.mode == .object ? "cube" : "square.split.bottomrightquarter")
                                .font(.title3)
                                .foregroundColor(WeScanTheme.inkSecondary)
                        )
                }
            }
            .frame(width: 68, height: 68)
            .clipped()
            .cornerRadius(2)
            .overlay(
                RoundedRectangle(cornerRadius: 2)
                    .stroke(WeScanTheme.hairline, lineWidth: 0.75)
            )

            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(String(format: "NO. %02d", plateNumber))
                        .font(WeScanTheme.plateCode(11))
                        .foregroundColor(WeScanTheme.signalRed)
                    Text(scan.mode == .object ? "OBJECT" : "ROOM")
                        .font(WeScanTheme.plateCode(10))
                        .foregroundColor(WeScanTheme.inkSecondary)
                    if scan.pairedComparisonID != nil {
                        Text("A/B")
                            .font(WeScanTheme.plateCode(10))
                            .foregroundColor(WeScanTheme.ink)
                    }
                    Spacer()
                }

                Text(scan.name)
                    .font(WeScanTheme.displayHeading(17))
                    .foregroundColor(WeScanTheme.ink)
                    .lineLimit(1)

                HStack(spacing: 10) {
                    if scan.mode == .object {
                        Text(String(format: "%.0f×%.0f×%.0f cm", scan.widthMeters * 100, scan.depthMeters * 100, scan.heightMeters * 100))
                    } else {
                        Text(String(format: "%.2f×%.2f m · %.1f m²", scan.widthMeters, scan.depthMeters, scan.areaSqMeters))
                    }
                    Text("·")
                    Text("\(max(1, scan.triangleCount / 1000))k tris")
                }
                .font(WeScanTheme.metricText(12))
                .foregroundColor(WeScanTheme.inkSecondary)
                .lineLimit(1)
            }

            Image(systemName: "chevron.right")
                .font(.caption.weight(.semibold))
                .foregroundColor(WeScanTheme.inkSecondary)
        }
        .padding(.vertical, 12)
        .frame(minHeight: 88)
        .contentShape(Rectangle())
    }
}
