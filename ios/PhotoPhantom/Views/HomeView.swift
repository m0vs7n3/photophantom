// Home screen: brand header, model status, scan library list with thumbnails,
// new capture buttons, rename/delete, and navigation to results.
import SwiftUI
import PhotoPhantomKit

struct CaptureContext: Identifiable {
    let id = UUID()
    let store: SessionStore
    let mode: ScanMode
    let title: String
}

struct ResultContext: Identifiable {
    let id = UUID()
    let bundleURL: URL
    let title: String
    let result: ReconstructionResult?
}

struct HomeView: View {
    @EnvironmentObject private var appModel: AppModel
    @Environment(\.scenePhase) private var scenePhase

    @State private var captureContext: CaptureContext?
    @State private var resultContext: ResultContext?
    @State private var pendingResult: ResultContext?

    @State private var showRenameAlert = false
    @State private var renameTarget: ScanItem?
    @State private var renameText = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    brandHeader
                        .listRowInsets(EdgeInsets(top: 10, leading: 16, bottom: 10, trailing: 16))
                        .listRowBackground(Color.clear)
                }

                Section {
                    if appModel.scans.isEmpty {
                        emptyState
                            .listRowBackground(Color.clear)
                    } else {
                        ForEach(appModel.scans) { item in
                            NavigationLink(value: item.bundleURL) {
                                ScanRowView(
                                    item: item,
                                    hasReconstruction: appModel.artifacts(for: item).hasMesh
                                )
                            }
                            .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                                Button(role: .destructive) {
                                    appModel.delete(item)
                                } label: {
                                    Label("Delete", systemImage: "trash")
                                }
                                Button {
                                    beginRename(item)
                                } label: {
                                    Label("Rename", systemImage: "pencil")
                                }
                                .tint(.blue)
                            }
                            .contextMenu {
                                Button {
                                    beginRename(item)
                                } label: {
                                    Label("Rename", systemImage: "pencil")
                                }
                                Button(role: .destructive) {
                                    appModel.delete(item)
                                } label: {
                                    Label("Delete", systemImage: "trash")
                                }
                            }
                        }
                    }
                } header: {
                    Text("Scans")
                } footer: {
                    if !appModel.scans.isEmpty {
                        Text("Swipe a scan to rename or delete it. Scans with a cube badge have a 3D model ready to preview and share.")
                            .font(.caption2)
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar(.hidden, for: .navigationBar)
            .navigationDestination(for: URL.self) { url in
                ResultView(bundleURL: url, title: scanTitle(for: url), initialResult: nil)
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                newScanBar
            }
            .refreshable {
                await MainActor.run {
                    appModel.refreshAll()
                }
            }
            .onAppear {
                appModel.refreshAll()
            }
            .onChange(of: scenePhase) { _, newPhase in
                if newPhase == .active {
                    appModel.refreshScans()
                    appModel.refreshModelStatus()
                }
            }
            .alert("Rename Scan", isPresented: $showRenameAlert) {
                TextField("Scan title", text: $renameText)
                Button("Save") {
                    if let target = renameTarget {
                        appModel.rename(target, to: renameText)
                    }
                    renameTarget = nil
                }
                Button("Cancel", role: .cancel) {
                    renameTarget = nil
                }
            } message: {
                Text("Choose a new display name for this scan.")
            }
        }
        .alert("PhotoPhantom", isPresented: errorAlertPresented) {
            Button("OK") {
                appModel.lastError = nil
            }
        } message: {
            Text(appModel.lastError ?? "Something went wrong.")
        }
        .fullScreenCover(item: $captureContext, onDismiss: presentPendingResult) { ctx in
            CaptureContainerView(store: ctx.store, mode: ctx.mode, title: ctx.title) { result in
                captureContext = nil
                appModel.refreshScans()
                if let result {
                    pendingResult = ResultContext(bundleURL: ctx.store.bundleURL, title: ctx.title, result: result)
                }
            }
            .environmentObject(appModel)
        }
        .fullScreenCover(item: $resultContext) { ctx in
            NavigationStack {
                ResultView(bundleURL: ctx.bundleURL, title: ctx.title, initialResult: ctx.result)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Done") {
                                resultContext = nil
                            }
                        }
                    }
            }
            .environmentObject(appModel)
        }
    }

    // MARK: Brand header

    private var brandHeader: some View {
        HStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color.accentColor, Color.purple],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 52, height: 52)
                Image(systemName: "cube.transparent.fill")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(.white)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text("PhotoPhantom")
                    .font(.title2.weight(.bold))
                Text("On-device 3D capture & reconstruction")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            Spacer(minLength: 8)
            NavigationLink {
                ModelSetupView()
            } label: {
                ModelStatusBadge(status: appModel.modelStatus)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Model status: \(appModel.modelStatus.badgeText). Open model setup.")
        }
    }

    // MARK: Empty state

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 46, weight: .light))
                .foregroundStyle(.secondary)
            Text("No scans yet")
                .font(.headline)
            Text("Tap New Object Scan or New Room Scan below. Sweep 8+ prefix frames around your subject, keep circling until you have at least 12 frames, then tap Finish to build a 3D model on this iPhone.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 28)
        .padding(.horizontal, 8)
    }

    // MARK: New scan bar

    private var newScanBar: some View {
        HStack(spacing: 12) {
            newScanButton(title: "New Object Scan", systemImage: "cube.transparent", mode: .object, tint: .accentColor)
            newScanButton(title: "New Room Scan", systemImage: "house.and.flag", mode: .room, tint: .teal)
        }
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .background(.bar)
    }

    private func newScanButton(title: String, systemImage: String, mode: ScanMode, tint: Color) -> some View {
        Button {
            startCapture(mode: mode)
        } label: {
            Label(title, systemImage: systemImage)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 14)
                .background(tint, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        }
        .buttonStyle(.plain)
    }

    // MARK: Actions

    private func startCapture(mode: ScanMode) {
        do {
            let store = try appModel.createSession(mode: mode)
            let manifest = try? store.loadManifest()
            let title = manifest?.title ?? (mode == .object ? "Object Scan" : "Room Scan")
            captureContext = CaptureContext(store: store, mode: manifest?.mode ?? mode, title: title)
        } catch {
            appModel.lastError = "Could not create a new scan: \(error.localizedDescription)"
        }
    }

    private func presentPendingResult() {
        guard let pending = pendingResult else { return }
        pendingResult = nil
        // Slight delay lets the capture cover finish dismissing before presenting the result.
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 350_000_000)
            if resultContext == nil {
                resultContext = pending
            }
        }
    }

    private func beginRename(_ item: ScanItem) {
        renameTarget = item
        renameText = item.title
        showRenameAlert = true
    }

    private func scanTitle(for url: URL) -> String {
        let target = url.standardizedFileURL
        if let match = appModel.scans.first(where: { $0.bundleURL.standardizedFileURL == target }) {
            return match.title
        }
        return url.deletingPathExtension().lastPathComponent
    }

    private var errorAlertPresented: Binding<Bool> {
        Binding(
            get: { appModel.lastError != nil },
            set: { newValue in
                if !newValue { appModel.lastError = nil }
            }
        )
    }
}
