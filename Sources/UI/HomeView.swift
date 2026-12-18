import SwiftUI

enum HomeRootTab: Int, Hashable {
    case normal = 0
    case aiAssisted = 1
    case compare = 2
}

/// 3-Tab workspace: Normal (DepthAnythingV2 baseline + MVS), AI-Assisted (MoGe-2 prior + Metal MVS), and Compare (A/B).
struct HomeView: View {
    @StateObject private var store = ScanStore()

    @State private var activeTab: HomeRootTab = .aiAssisted
    @State private var showNamePrompt = false
    @State private var selectedMode: ScanMode = .room
    @State private var pendingProfile: PipelineProfile = .aiAssisted
    @State private var autoBuildComparison = true
    @State private var newFloorName = "Ground floor"
    @State private var showScanner = false
    @State private var pendingPayload: PendingScanPayload?
    @State private var openedRecord: ScanRecord?
    @State private var compareSeedID: String?

    var body: some View {
        NavigationStack {
            TabView(selection: $activeTab) {
                profileWorkspace(for: .normal)
                    .tabItem {
                        Label("Normal", systemImage: "cube")
                    }
                    .tag(HomeRootTab.normal)

                profileWorkspace(for: .aiAssisted)
                    .tabItem {
                        Label("AI-Assisted", systemImage: "sparkles")
                    }
                    .tag(HomeRootTab.aiAssisted)

                CompareView(store: store, initialSeedID: compareSeedID)
                    .tabItem {
                        Label("Compare", systemImage: "square.split.2x1")
                    }
                    .tag(HomeRootTab.compare)
            }
            .tint(WeScanTheme.crimson)
            .navigationDestination(item: $openedRecord) { record in
                ScanDetailView(record: record, store: store)
            }
            .alert(selectedMode == .object ? "Name This Object" : "Name This Space", isPresented: $showNamePrompt) {
                TextField(selectedMode == .object ? "e.g. Chair / Bottle" : "Ground floor", text: $newFloorName)
                Button("Start Scanner") { showScanner = true }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text(pendingProfile == .aiAssisted
                     ? "Uses MoGe-2 ViT-S Normal with aspect-true letterboxing, calibrated depth, and Metal MVS."
                     : "Uses the depth-anything-v2 baseline: DepthAnythingV2 Metric Indoor + Metal GPU MVS.")
            }
            .fullScreenCover(isPresented: $showScanner) {
                ScannerView(
                    floorName: newFloorName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? (selectedMode == .object ? "Object" : "Ground floor")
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
        .preferredColorScheme(.dark)
    }

    @ViewBuilder
    private func profileWorkspace(for profile: PipelineProfile) -> some View {
        let filteredScans = store.scans.filter { $0.pipelineProfile == profile }

        ZStack {
            DarkGridBackground()

            VStack(spacing: 0) {
                HStack {
                    WeScanLogoPill()
                    Spacer()
                    HStack(spacing: 6) {
                        Circle()
                            .fill(profile == .aiAssisted ? WeScanTheme.trackingGreen : WeScanTheme.meshCyan)
                            .frame(width: 7, height: 7)
                        Text(profile.badgeText)
                            .font(.system(size: 10, weight: .bold))
                            .foregroundColor(.white)
                    }
                    .padding(.horizontal, 11)
                    .padding(.vertical, 6)
                    .background(
                        Capsule()
                            .fill((profile == .aiAssisted ? WeScanTheme.trackingGreen : WeScanTheme.meshCyan).opacity(0.18))
                            .overlay(
                                Capsule().stroke(
                                    (profile == .aiAssisted ? WeScanTheme.trackingGreen : WeScanTheme.meshCyan).opacity(0.50),
                                    lineWidth: 1
                                )
                            )
                    )
                }
                .padding(.horizontal, 18)
                .padding(.top, 10)
                .padding(.bottom, 10)

                if profile == .aiAssisted {
                    pipelineCard
                        .padding(.horizontal, 16)
                        .padding(.bottom, 10)
                }

                if filteredScans.isEmpty {
                    emptyProfileView(for: profile)
                } else {
                    List {
                        ForEach(filteredScans) { scan in
                            ScanCardRow(scan: scan, store: store)
                                .listRowBackground(Color.clear)
                                .listRowSeparator(.hidden)
                                .listRowInsets(EdgeInsets(top: 6, leading: 16, bottom: 6, trailing: 16))
                                .onTapGesture {
                                    openedRecord = scan
                                }
                        }
                        .onDelete { offsets in
                            for idx in offsets {
                                store.delete(filteredScans[idx])
                            }
                        }
                    }
                    .listStyle(.plain)
                    .scrollContentBackground(.hidden)
                }

                HStack(spacing: 12) {
                    Button {
                        pendingProfile = profile
                        selectedMode = .room
                        newFloorName = filteredScans.filter { $0.mode == .room }.isEmpty
                            ? "Ground floor"
                            : "Floor \(filteredScans.filter { $0.mode == .room }.count + 1)"
                        showNamePrompt = true
                    } label: {
                        VStack(spacing: 4) {
                            HStack(spacing: 7) {
                                Image(systemName: "house.and.flag.fill")
                                Text(profile == .aiAssisted ? "Scan Room" : "Scan Room (Baseline)")
                            }
                            .font(.system(size: 15, weight: .bold))
                            Text(profile == .aiAssisted ? "Room: ViT-L HQ · MVS" : "DA2 Metric + MVS")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(.white.opacity(0.84))
                        }
                        .foregroundColor(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(WeScanTheme.crimson, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
                        .shadow(color: WeScanTheme.crimson.opacity(0.40), radius: 12, y: 4)
                    }

                    Button {
                        pendingProfile = profile
                        selectedMode = .object
                        newFloorName = "Object \(filteredScans.filter { $0.mode == .object }.count + 1)"
                        showNamePrompt = true
                    } label: {
                        VStack(spacing: 4) {
                            HStack(spacing: 7) {
                                Image(systemName: "cube.transparent.fill")
                                Text(profile == .aiAssisted ? "Scan Object" : "Scan Object (Baseline)")
                            }
                            .font(.system(size: 15, weight: .bold))
                            Text(profile == .aiAssisted ? "MoGe-2 8mm + MVS" : "DA2 8mm + MVS")
                                .font(.system(size: 11, weight: .medium))
                                .foregroundColor(.white.opacity(0.86))
                        }
                        .foregroundColor(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 14)
                        .background(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .fill(Color(red: 30 / 255, green: 108 / 255, blue: 196 / 255))
                        )
                        .shadow(color: WeScanTheme.meshCyan.opacity(0.32), radius: 12, y: 4)
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
            }
        }
    }

    private var pipelineCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: "cube.transparent.fill")
                    .font(.system(size: 18, weight: .bold))
                    .foregroundColor(WeScanTheme.meshCyan)
                    .frame(width: 34, height: 34)
                    .background(WeScanTheme.meshCyan.opacity(0.15), in: RoundedRectangle(cornerRadius: 10))

                VStack(alignment: .leading, spacing: 2) {
                    Text("MoGe-2 ViT-L Normal (Room HQ) + Metal MVS")
                        .font(.system(size: 13, weight: .bold))
                        .foregroundColor(.white)
                    Text("ViT-L portrait pass · calibrated ZNCC plane sweep · 1.8 cm TSDF")
                        .font(.system(size: 11))
                        .foregroundColor(WeScanTheme.textSecondary)
                        .lineLimit(1)
                }

                Spacer()
            }

            Toggle(isOn: $autoBuildComparison) {
                Text("Also build Normal baseline after scan (for Compare tab)")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(WeScanTheme.textSecondary)
            }
            .tint(WeScanTheme.meshCyan)
        }
        .padding(12)
        .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(WeScanTheme.borderDark, lineWidth: 1))
    }

    private func emptyProfileView(for profile: PipelineProfile) -> some View {
        VStack(spacing: 16) {
            Spacer()
            ZStack {
                Circle()
                    .fill(WeScanTheme.meshCyan.opacity(0.12))
                    .frame(width: 86, height: 86)
                Image(systemName: profile == .aiAssisted ? "sparkles" : "cube.transparent.fill")
                    .font(.system(size: 40))
                    .foregroundColor(WeScanTheme.meshCyan)
            }

            VStack(spacing: 6) {
                Text(profile == .aiAssisted ? "AI-Assisted Reconstruction" : "Normal Baseline Reconstruction")
                    .font(.system(size: 19, weight: .bold))
                    .foregroundColor(.white)
                Text(profile == .aiAssisted
                     ? "MoGe-2 ViT-L HQ metric depth prior (Room), ViT-S (Object), scale-calibrated plane-sweep MVS, TSDF mesh and CAD floor plan."
                     : "Standard DepthAnythingV2 Metric Small + Metal GPU Multi-View Stereo pipeline preserved for comparison.")
                    .font(.system(size: 12))
                    .foregroundColor(WeScanTheme.textSecondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 28)
            }

            VStack(alignment: .leading, spacing: 10) {
                FeaturePillRow(
                    icon: "house.and.flag.fill",
                    title: profile == .aiAssisted ? "MoGe-2 ViT-S Normal (CoreML)" : "DA2 Metric + Metal MVS",
                    sub: profile == .aiAssisted ? "Aspect-true letterbox input · calibrated MVS · sharp HD textures" : "Baseline indoor metric estimation"
                )
                FeaturePillRow(
                    icon: "cpu.fill",
                    title: profile == .aiAssisted ? "Plane-Sweep ZNCC MVS + TSDF" : "100% On-Device",
                    sub: profile == .aiAssisted ? "Dense 96-step sweep · robust scale alignment · 1.8 cm voxels" : "Fast off-device-compatible Metal TSDF + MRF USDZ"
                )
            }
            .padding(14)
            .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(WeScanTheme.borderDark, lineWidth: 1))
            .padding(.horizontal, 20)

            Spacer()
        }
    }
}

private struct FeaturePillRow: View {
    let icon: String
    let title: String
    let sub: String

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .bold))
                .foregroundColor(WeScanTheme.meshCyan)
                .frame(width: 28, height: 28)
                .background(WeScanTheme.meshCyan.opacity(0.14), in: RoundedRectangle(cornerRadius: 8))
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .semibold)).foregroundColor(.white)
                Text(sub).font(.system(size: 11)).foregroundColor(WeScanTheme.textSecondary)
            }
            Spacer()
        }
    }
}

private struct ScanCardRow: View {
    let scan: ScanRecord
    let store: ScanStore

    var body: some View {
        HStack(spacing: 14) {
            let thumbURL = store.fileURL(scanID: scan.id, filename: scan.thumbnailFilename)
            if let img = UIImage(contentsOfFile: thumbURL.path) {
                Image(uiImage: img)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
                    .frame(width: 74, height: 74)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            } else {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(WeScanTheme.bgDark)
                    .frame(width: 74, height: 74)
                    .overlay(Image(systemName: "cube").foregroundColor(WeScanTheme.meshCyan))
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(scan.name)
                        .font(.system(size: 15, weight: .bold))
                        .foregroundColor(.white)
                        .lineLimit(1)
                    Text(scan.mode == .object ? "OBJECT" : "ROOM")
                        .font(.system(size: 9, weight: .heavy))
                        .foregroundColor(.white)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(scan.mode == .object ? Color.blue.opacity(0.75) : WeScanTheme.crimson.opacity(0.8), in: Capsule())
                    if scan.pairedComparisonID != nil {
                        Text("A/B")
                            .font(.system(size: 8, weight: .heavy))
                            .foregroundColor(.white)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(WeScanTheme.trackingGreen, in: Capsule())
                    }
                }

                Text(scan.engineLabel)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundColor(WeScanTheme.textSecondary)
                    .lineLimit(1)

                HStack(spacing: 10) {
                    if scan.mode == .object {
                        Label(String(format: "%.0f×%.0f×%.0f cm", scan.widthMeters * 100, scan.depthMeters * 100, scan.heightMeters * 100), systemImage: "cube")
                    } else {
                        Label(String(format: "%.1f×%.1f m", scan.widthMeters, scan.depthMeters), systemImage: "ruler")
                        Label(String(format: "%.1f m²", scan.areaSqMeters), systemImage: "square.dashed")
                    }
                }
                .font(.system(size: 11, weight: .semibold))
                .foregroundColor(WeScanTheme.meshCyan)
            }

            Spacer()

            VStack(alignment: .trailing, spacing: 4) {
                Image(systemName: "chevron.right")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(WeScanTheme.textSecondary)
                Text("\(max(1, scan.triangleCount / 1000))k tris")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundColor(WeScanTheme.textSecondary)
            }
        }
        .padding(12)
        .background(WeScanTheme.cardDark, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(WeScanTheme.borderDark, lineWidth: 1))
    }
}
