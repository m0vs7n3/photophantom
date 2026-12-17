import SwiftUI

enum DetailTab: String, CaseIterable {
    case model3D = "3D Model"
    case cadPlan = "CAD Plan"
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}

/// Interactive Studio 3D & CAD Floor Plan workspace matching f_08–f_11 with 1-tap Studio HD upgrade.
struct ScanDetailView: View {
    let record: ScanRecord
    @ObservedObject var store: ScanStore
    @Environment(\.dismiss) private var dismiss

    @State private var selectedTab: DetailTab = .model3D
    @State private var darkStudio = true
    @State private var floorPlan: CADFloorPlan?
    @State private var showRenameAlert = false
    @State private var draftName = ""
    @State private var shareItems: [Any] = []
    @State private var showShareSheet = false

    @State private var isUpgradingStudio = false
    @State private var upgradeProgress: Double = 0
    @State private var upgradeStatus = ""
    @State private var upgradeError: String?
    @State private var showCompareSheet = false

    private var currentRecord: ScanRecord {
        store.scans.first(where: { $0.id == record.id }) ?? record
    }

    var body: some View {
        ZStack {
            VStack(spacing: 0) {
                HStack(spacing: 8) {
                    Button {
                        dismiss()
                    } label: {
                        Image(systemName: "chevron.left")
                            .font(.system(size: 15, weight: .bold))
                            .foregroundColor(headerForeground)
                            .frame(width: 34, height: 34)
                            .background(headerButtonFill, in: Circle())
                    }

                    Button {
                        draftName = currentRecord.name
                        showRenameAlert = true
                    } label: {
                        VStack(alignment: .leading, spacing: 1) {
                            HStack(spacing: 4) {
                                Text(currentRecord.name)
                                    .font(.system(size: 15, weight: .bold))
                                    .foregroundColor(headerForeground)
                                    .lineLimit(1)
                                Image(systemName: "pencil")
                                    .font(.system(size: 10, weight: .semibold))
                                    .foregroundColor(.gray)
                            }
                            HStack(spacing: 5) {
                                if currentRecord.isStudioHD {
                                    Text("STUDIO HD")
                                        .font(.system(size: 8, weight: .heavy))
                                        .foregroundColor(.white)
                                        .padding(.horizontal, 5)
                                        .padding(.vertical, 1.5)
                                        .background(WeScanTheme.trackingGreen, in: Capsule())
                                }
                                Text(currentRecord.engineLabel)
                                    .font(.system(size: 10, weight: .medium))
                                    .foregroundColor(.gray)
                                    .lineLimit(1)
                            }
                        }
                    }

                    Spacer()

                    Picker("Mode", selection: $selectedTab) {
                        ForEach(DetailTab.allCases, id: \.self) { tab in
                            Text(tab.rawValue).tag(tab)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 156)

                    if selectedTab == .model3D {
                        Button {
                            darkStudio.toggle()
                        } label: {
                            Image(systemName: darkStudio ? "sun.max.fill" : "moon.fill")
                                .font(.system(size: 14, weight: .bold))
                                .foregroundColor(headerForeground)
                                .frame(width: 32, height: 32)
                                .background(headerButtonFill, in: Circle())
                        }
                    }

                    Menu {
                        Button { showCompareSheet = true } label: {
                            Label("Compare A/B (Normal vs AI)", systemImage: "square.split.2x1")
                        }
                        if !currentRecord.isStudioHD {
                            Button { triggerStudioUpgrade() } label: {
                                Label("Upgrade to Studio HD (M5)", systemImage: "sparkles")
                            }
                        }
                        Divider()
                        Button { shareFile(currentRecord.usdzFilename) } label: {
                            Label("Export USDZ", systemImage: "arkit")
                        }
                        Button { shareFile(currentRecord.plyFilename) } label: {
                            Label("Export Color Mesh (PLY)", systemImage: "cube")
                        }
                        Button { shareFile(currentRecord.objFilename) } label: {
                            Label("Export Mesh (OBJ)", systemImage: "square.3.layers.3d")
                        }
                        Divider()
                        Button { shareFile(currentRecord.dxfFilename) } label: {
                            Label("Export CAD DXF", systemImage: "ruler")
                        }
                        Button { shareFile(currentRecord.svgFilename) } label: {
                            Label("Export Vector SVG", systemImage: "doc.richtext")
                        }
                    } label: {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 14, weight: .bold))
                            .foregroundColor(headerForeground)
                            .frame(width: 32, height: 32)
                            .background(headerButtonFill, in: Circle())
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(headerBackground)

                // Top banner for 1-tap Studio HD upgrade when viewing an On-Device scan
                if !currentRecord.isStudioHD && selectedTab == .model3D {
                    HStack(spacing: 10) {
                        if isUpgradingStudio {
                            ProgressView(value: upgradeProgress)
                                .tint(WeScanTheme.meshCyan)
                            Text(upgradeStatus)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                        } else {
                            Image(systemName: "sparkles")
                                .foregroundColor(WeScanTheme.meshCyan)
                            Text(currentRecord.mode == .object
                                 ? "Ready for sub-mm Apple Photogrammetry on Mac M5"
                                 : "Ready for VGGT-1B Neural 3D on Mac M5")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundColor(.white)
                                .lineLimit(1)
                            Spacer()
                            Button {
                                triggerStudioUpgrade()
                            } label: {
                                Text("Upgrade Studio HD")
                                    .font(.system(size: 11, weight: .bold))
                                    .foregroundColor(.white)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(WeScanTheme.crimson, in: Capsule())
                            }
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(Color(red: 20 / 255, green: 26 / 255, blue: 36 / 255))
                }

                Group {
                    if selectedTab == .model3D {
                        Model3DViewport(
                            record: currentRecord,
                            store: store,
                            floorPlan: floorPlan,
                            darkTheme: darkStudio
                        )
                        .id("\(currentRecord.id)_\(currentRecord.isStudioHD)_\(currentRecord.triangleCount)")
                    } else if let plan = floorPlan {
                        CADFloorPlanView(record: currentRecord, plan: plan, store: store)
                    } else {
                        ProgressView("Loading CAD Floor Plan...")
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background(WeScanTheme.studioCream)
                    }
                }
            }
        }
        .navigationBarHidden(true)
        .onAppear {
            floorPlan = store.loadFloorPlan(for: currentRecord)
        }
        .alert("Rename Floor / Space", isPresented: $showRenameAlert) {
            TextField("e.g. Ground floor", text: $draftName)
            Button("Save") { store.rename(scanID: currentRecord.id, newName: draftName) }
            Button("Cancel", role: .cancel) {}
        }
        .alert("Studio M5 Unavailable", isPresented: Binding(
            get: { upgradeError != nil },
            set: { if !$0 { upgradeError = nil } }
        )) {
            Button("OK", role: .cancel) { upgradeError = nil }
        } message: {
            Text(upgradeError ?? "")
        }
        .sheet(isPresented: $showShareSheet) {
            ShareSheet(items: shareItems)
        }
        .sheet(isPresented: $showCompareSheet) {
            NavigationStack {
                CompareView(store: store, initialSeedID: currentRecord.id)
                    .toolbar {
                        ToolbarItem(placement: .topBarTrailing) {
                            Button("Done") { showCompareSheet = false }
                                .foregroundColor(.white)
                        }
                    }
            }
            .preferredColorScheme(.dark)
        }
    }

    private func triggerStudioUpgrade() {
        guard !isUpgradingStudio else { return }
        isUpgradingStudio = true
        upgradeProgress = 0.05
        upgradeStatus = "Connecting to Mac M5 Studio..."

        let rec = currentRecord
        let dir = store.scanDirectory(for: rec.id)
        let bounds: [String: Float] = [
            "widthMeters": rec.widthMeters,
            "depthMeters": rec.depthMeters,
            "heightMeters": rec.heightMeters,
            "areaSqMeters": rec.areaSqMeters
        ]

        Task {
            guard let baseURL = await StudioClient.shared.discoverStudioURL() else {
                await MainActor.run {
                    isUpgradingStudio = false
                    upgradeError = "Could not reach PhotoPhantom Studio on your Mac (192.168.100.122:8787 / 4669.local:8787 / 172.20.10.4:8787). Make sure your iPhone and Mac are on the same Wi-Fi or Hotspot."
                }
                return
            }

            do {
                let sRes = try await StudioClient.shared.reconstructOnStudio(
                    baseURL: baseURL,
                    scanDirectory: dir,
                    mode: rec.mode,
                    arkitBounds: bounds
                ) { prog, msg in
                    DispatchQueue.main.async {
                        upgradeProgress = prog
                        upgradeStatus = msg
                    }
                }

                await MainActor.run {
                    var updated = rec
                    updated.isStudioHD = true
                    updated.engineLabel = sRes.engine
                    updated.widthMeters = sRes.widthMeters
                    updated.depthMeters = sRes.depthMeters
                    updated.heightMeters = sRes.heightMeters
                    updated.areaSqMeters = sRes.areaSqMeters
                    updated.triangleCount = sRes.triangleCount
                    store.save(updated)
                    isUpgradingStudio = false
                }
            } catch {
                await MainActor.run {
                    isUpgradingStudio = false
                    upgradeError = error.localizedDescription
                }
            }
        }
    }

    private var isLightBar: Bool { selectedTab == .cadPlan || !darkStudio }
    private var headerBackground: Color { isLightBar ? WeScanTheme.studioCream : WeScanTheme.bgDark }
    private var headerForeground: Color { isLightBar ? WeScanTheme.cadWallDark : .white }
    private var headerButtonFill: Color { isLightBar ? Color.black.opacity(0.07) : Color.white.opacity(0.10) }

    private func shareFile(_ filename: String) {
        let url = store.fileURL(scanID: currentRecord.id, filename: filename)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        shareItems = [url]
        showShareSheet = true
    }
}
