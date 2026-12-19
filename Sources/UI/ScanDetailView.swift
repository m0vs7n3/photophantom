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

/// Detail plate view for inspecting 3D USDZ meshes, 2D CAD floorplans, and exporting assets.
struct ScanDetailView: View {
    let record: ScanRecord
    @ObservedObject var store: ScanStore

    @State private var selectedTab: DetailTab = .model3D
    @State private var darkStudio = false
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
        VStack(spacing: 0) {
            // Segmented view switcher directly under the native navigation bar
            VStack(spacing: 8) {
                HStack(spacing: 12) {
                    Picker("View Mode", selection: $selectedTab) {
                        ForEach(DetailTab.allCases, id: \.self) { tab in
                            Text(tab.rawValue).tag(tab)
                        }
                    }
                    .pickerStyle(.segmented)

                    if selectedTab == .model3D {
                        Button {
                            darkStudio.toggle()
                        } label: {
                            Image(systemName: darkStudio ? "sun.max" : "moon")
                                .font(.body.weight(.medium))
                                .foregroundColor(WeScanTheme.ink)
                                .frame(width: 44, height: 36)
                                .background(
                                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                                        .stroke(WeScanTheme.hairline, lineWidth: 1)
                                )
                        }
                        .accessibilityLabel(darkStudio ? "Switch to light backdrop" : "Switch to dark backdrop")
                    }
                }
                .padding(.horizontal, 16)

                if !currentRecord.isStudioHD && selectedTab == .model3D {
                    CatalogRule()
                    HStack(spacing: 10) {
                        if isUpgradingStudio {
                            ProgressView(value: upgradeProgress)
                                .tint(WeScanTheme.signalRed)
                            Text(upgradeStatus)
                                .font(.caption.weight(.medium))
                                .foregroundColor(WeScanTheme.ink)
                                .lineLimit(1)
                        } else {
                            Text(currentRecord.mode == .object
                                 ? "Mac Studio HD · Photogrammetry"
                                 : "Mac Studio HD · VGGT-1B")
                                .font(WeScanTheme.plateCode(11))
                                .foregroundColor(WeScanTheme.inkSecondary)
                                .lineLimit(1)
                            Spacer()
                            Button {
                                triggerStudioUpgrade()
                            } label: {
                                Text("Upgrade")
                                    .font(.caption.weight(.semibold))
                                    .foregroundColor(WeScanTheme.signalRed)
                                    .padding(.horizontal, 12)
                                    .frame(minHeight: 32)
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 3)
                                            .stroke(WeScanTheme.signalRed, lineWidth: 1)
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 6)
                }

                CatalogRule()
            }
            .padding(.top, 6)
            .background(WeScanTheme.paper)

            Group {
                if selectedTab == .model3D {
                    Model3DViewport(
                        record: currentRecord,
                        store: store,
                        floorPlan: floorPlan,
                        darkTheme: darkStudio
                    )
                    .id("\(currentRecord.id)_\(currentRecord.isStudioHD)_\(currentRecord.triangleCount)_\(darkStudio)")
                } else if let plan = floorPlan {
                    CADFloorPlanView(record: currentRecord, plan: plan, store: store)
                } else {
                    ProgressView("Loading CAD Floor Plan...")
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(WeScanTheme.studioCream)
                }
            }

            PlateCaptionStrip(
                plateCode: currentRecord.mode == .object ? "OBJ" : "PLN",
                title: currentRecord.engineLabel,
                metrics: currentRecord.mode == .object
                    ? String(format: "%.0f×%.0f×%.0f cm · %dk tris",
                             currentRecord.widthMeters * 100,
                             currentRecord.depthMeters * 100,
                             currentRecord.heightMeters * 100,
                             max(1, currentRecord.triangleCount / 1000))
                    : String(format: "%.2f×%.2f m · %.1f m² · %dk tris",
                             currentRecord.widthMeters,
                             currentRecord.depthMeters,
                             currentRecord.areaSqMeters,
                             max(1, currentRecord.triangleCount / 1000))
            )
        }
        .background(WeScanTheme.paper.ignoresSafeArea())
        .navigationTitle(currentRecord.name)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Menu {
                    Button {
                        draftName = currentRecord.name
                        showRenameAlert = true
                    } label: {
                        Label("Rename Scan", systemImage: "pencil")
                    }
                    Button {
                        showCompareSheet = true
                    } label: {
                        Label("Compare A/B", systemImage: "square.split.2x1")
                    }
                    if !currentRecord.isStudioHD {
                        Button {
                            triggerStudioUpgrade()
                        } label: {
                            Label("Upgrade on Mac Studio", systemImage: "desktopcomputer")
                        }
                    }
                    Divider()
                    Button { shareFile(currentRecord.usdzFilename) } label: {
                        Label("Export USDZ", systemImage: "arkit")
                    }
                    Button { shareFile(currentRecord.plyFilename) } label: {
                        Label("Export PLY Mesh", systemImage: "cube")
                    }
                    Button { shareFile(currentRecord.objFilename) } label: {
                        Label("Export OBJ Mesh", systemImage: "square.3.layers.3d")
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
                        .frame(minWidth: 44, minHeight: 44)
                }
                .accessibilityLabel("Scan actions and export")
            }
        }
        .onAppear {
            floorPlan = store.loadFloorPlan(for: currentRecord)
        }
        .alert("Rename Scan", isPresented: $showRenameAlert) {
            TextField("e.g. Room 01", text: $draftName)
            Button("Save") { store.rename(scanID: currentRecord.id, newName: draftName) }
            Button("Cancel", role: .cancel) {}
        }
        .alert("Mac Studio Unavailable", isPresented: Binding(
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
                                .tint(WeScanTheme.signalRed)
                        }
                    }
            }
        }
    }

    private func triggerStudioUpgrade() {
        guard !isUpgradingStudio else { return }
        isUpgradingStudio = true
        upgradeProgress = 0.05
        upgradeStatus = "Connecting to Mac Studio..."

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
                    upgradeError = "Could not reach PhotoPhantom Studio on your local network. Ensure your iPhone and Mac are on the same Wi-Fi network."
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

    private func shareFile(_ filename: String) {
        let url = store.fileURL(scanID: currentRecord.id, filename: filename)
        guard FileManager.default.fileExists(atPath: url.path) else { return }
        shareItems = [url]
        showShareSheet = true
    }
}
