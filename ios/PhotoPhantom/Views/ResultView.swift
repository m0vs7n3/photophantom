// Scan result screen: QuickLook USDZ preview, model stats, report.json summary,
// sharing and the "Reconstruct on iPhone" fallback.
import SwiftUI
import UIKit
import CoreFoundation
import QuickLook
import PhotoPhantomKit

// MARK: - QuickLook preview wrapper

struct QuickLookPreview: UIViewControllerRepresentable {
    let url: URL

    func makeCoordinator() -> Coordinator {
        Coordinator(url: url)
    }

    func makeUIViewController(context: Context) -> QLPreviewController {
        let controller = QLPreviewController()
        controller.dataSource = context.coordinator
        return controller
    }

    func updateUIViewController(_ controller: QLPreviewController, context: Context) {
        if context.coordinator.url != url {
            context.coordinator.url = url
            controller.reloadData()
        }
    }

    final class Coordinator: NSObject, QLPreviewControllerDataSource {
        var url: URL

        init(url: URL) {
            self.url = url
        }

        func numberOfPreviewItems(in controller: QLPreviewController) -> Int { 1 }

        func previewController(_ controller: QLPreviewController, previewItemAt index: Int) -> QLPreviewItem {
            url as NSURL
        }
    }
}

// MARK: - report.json summary

struct ReportSummary {
    struct Entry: Identifiable {
        let id = UUID()
        let key: String
        let value: String
    }

    let entries: [Entry]

    /// Flattens top-level scalar values (and short scalar arrays) of report.json.
    static func load(from url: URL) -> ReportSummary? {
        guard let data = try? Data(contentsOf: url),
              let object = try? JSONSerialization.jsonObject(with: data),
              let dict = object as? [String: Any] else {
            return nil
        }
        var entries: [Entry] = []
        for key in dict.keys.sorted() {
            guard let value = dict[key] else { continue }
            if value is NSNull {
                continue
            }
            if let number = value as? NSNumber {
                if CFGetTypeID(number) == CFBooleanGetTypeID() {
                    entries.append(Entry(key: key, value: number.boolValue ? "yes" : "no"))
                } else {
                    let d = number.doubleValue
                    if d == d.rounded() && abs(d) < 1e12 {
                        entries.append(Entry(key: key, value: "\(Int(d))"))
                    } else {
                        entries.append(Entry(key: key, value: String(format: "%.3f", d)))
                    }
                }
            } else if let string = value as? String {
                entries.append(Entry(key: key, value: string))
            } else if let array = value as? [Any], array.count <= 6, array.allSatisfy({ $0 is String || $0 is NSNumber }) {
                entries.append(Entry(key: key, value: array.map { "\($0)" }.joined(separator: ", ")))
            }
        }
        return ReportSummary(entries: Array(entries.prefix(32)))
    }
}

// MARK: - ResultView

struct ResultView: View {
    @EnvironmentObject private var appModel: AppModel
    let bundleURL: URL
    let title: String

    @State private var result: ReconstructionResult?
    @State private var artifacts: ReconstructionArtifacts
    @State private var manifest: SessionManifest?
    @State private var frameCount = 0
    @State private var report: ReportSummary?
    @State private var showProcessing = false

    init(bundleURL: URL, title: String, initialResult: ReconstructionResult? = nil) {
        self.bundleURL = bundleURL
        self.title = title
        _result = State(initialValue: initialResult)
        _artifacts = State(initialValue: ReconstructionArtifacts.locate(in: bundleURL))
    }

    private var hasMesh: Bool { artifacts.hasMesh }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                headerCard
                if hasMesh {
                    previewCard
                    statsCard
                    if let report, !report.entries.isEmpty {
                        reportCard(report)
                    }
                    shareCard
                } else {
                    notReadyCard
                    captureInfoCard
                }
            }
            .padding(16)
        }
        .background(Color(.systemGroupedBackground).ignoresSafeArea())
        .navigationTitle(title)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.visible, for: .navigationBar)
        .toolbar {
            if let primary = artifacts.primaryMeshURL {
                ToolbarItem(placement: .primaryAction) {
                    ShareLink(item: primary) {
                        Label("Share", systemImage: "square.and.arrow.up")
                    }
                }
            }
        }
        .onAppear {
            load()
        }
        .fullScreenCover(isPresented: $showProcessing) {
            ProcessingView(store: SessionStore(bundleURL: bundleURL), title: title) { newResult in
                showProcessing = false
                if let newResult {
                    result = newResult
                }
                appModel.refreshScans()
                load()
            }
            .environmentObject(appModel)
        }
    }

    // MARK: Data loading

    private func load() {
        artifacts = ReconstructionArtifacts.locate(in: bundleURL)
        let store = SessionStore(bundleURL: bundleURL)
        if let loaded = try? store.loadManifest() {
            manifest = loaded
            frameCount = loaded.frameCount
        } else if let frames = try? store.loadFrames() {
            frameCount = frames.count
        }
        if let reportURL = artifacts.reportURL {
            report = ReportSummary.load(from: reportURL)
        } else {
            report = nil
        }
    }

    // MARK: Header

    private var headerCard: some View {
        HStack(alignment: .center, spacing: 12) {
            ZStack {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [Color.accentColor, Color.purple],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 46, height: 46)
                Image(systemName: hasMesh ? "cube.fill" : "cube.transparent")
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(.white)
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.headline)
                    .lineLimit(2)
                Text(subtitleText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 6)
            Text(hasMesh ? "3D Ready" : "Not built")
                .font(.caption2.weight(.bold))
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background((hasMesh ? Color.green : Color.orange).opacity(0.16), in: Capsule())
                .foregroundStyle(hasMesh ? Color.green : Color.orange)
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var subtitleText: String {
        var parts: [String] = []
        if let manifest {
            parts.append(manifest.mode == .object ? "Object scan" : "Room scan")
        }
        parts.append("\(frameCount) frame\(frameCount == 1 ? "" : "s")")
        return parts.joined(separator: " · ")
    }

    // MARK: Preview

    @ViewBuilder private var previewCard: some View {
        if let usdzURL = artifacts.usdzURL {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("3D Preview")
                        .font(.subheadline.weight(.semibold))
                    Spacer()
                    Text("USDZ · QuickLook")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                QuickLookPreview(url: usdzURL)
                    .frame(height: 380)
                    .frame(maxWidth: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .background(Color.black, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            }
            .padding(14)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        } else if let glbURL = artifacts.glbURL {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    Image(systemName: "cube.transparent.fill")
                        .font(.title2)
                        .foregroundStyle(.purple)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("GLB mesh ready")
                            .font(.subheadline.weight(.semibold))
                        Text("In-app QuickLook preview needs a USDZ. The GLB is valid — share it to view it in another app.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                ShareLink(item: glbURL) {
                    Label("Share mesh.glb", systemImage: "square.and.arrow.up")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                }
            }
            .padding(14)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
    }

    // MARK: Stats

    private var statsCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Model Stats")
                .font(.subheadline.weight(.semibold))
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                statTile("Frames", "\(result?.frameCount ?? frameCount)")
                if let result {
                    statTile("Vertices", compactNumber(result.vertexCount))
                    statTile("Triangles", compactNumber(result.triangleCount))
                    statTile("Build time", PhotoPhantomFormat.duration(result.elapsedSeconds))
                    if let peak = result.peakMemoryMB {
                        statTile("Peak memory", "\(Int(peak.rounded())) MB")
                    }
                }
                if result == nil, let report {
                    ForEach(Array(report.entries.prefix(5))) { entry in
                        statTile(prettyKey(entry.key), entry.value)
                    }
                }
            }
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private func statTile(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.system(.headline, design: .rounded).weight(.bold))
                .lineLimit(1)
                .minimumScaleFactor(0.6)
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(Color(.tertiarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private func compactNumber(_ value: Int) -> String {
        if value >= 1_000_000 { return String(format: "%.2fM", Double(value) / 1_000_000.0) }
        if value >= 10_000 { return String(format: "%.1fk", Double(value) / 1_000.0) }
        return "\(value)"
    }

    private func prettyKey(_ key: String) -> String {
        key.replacingOccurrences(of: "_", with: " ").capitalized
    }

    // MARK: Report

    private func reportCard(_ report: ReportSummary) -> some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 6) {
                ForEach(report.entries) { entry in
                    HStack(alignment: .top, spacing: 10) {
                        Text(entry.key)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                        Spacer(minLength: 8)
                        Text(entry.value)
                            .font(.caption.monospaced())
                            .multilineTextAlignment(.trailing)
                    }
                }
            }
            .padding(.top, 8)
        } label: {
            Label("report.json", systemImage: "doc.text.magnifyingglass")
                .font(.subheadline.weight(.semibold))
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    // MARK: Share

    private var shareCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Share & Export")
                .font(.subheadline.weight(.semibold))
            if let usdz = artifacts.usdzURL {
                ShareLink(item: usdz) {
                    shareRow(
                        "Share mesh.usdz",
                        subtitle: "USDZ · QuickLook, AR Quick Look, Messages",
                        systemImage: "square.and.arrow.up"
                    )
                }
                .buttonStyle(.plain)
            }
            if let glb = artifacts.glbURL {
                ShareLink(item: glb) {
                    shareRow(
                        "Share mesh.glb",
                        subtitle: "glTF binary · Blender, web viewers",
                        systemImage: "square.and.arrow.up"
                    )
                }
                .buttonStyle(.plain)
            }
            if let reportURL = artifacts.reportURL {
                ShareLink(item: reportURL) {
                    shareRow(
                        "Share report.json",
                        subtitle: "Run stats and pipeline details",
                        systemImage: "doc"
                    )
                }
                .buttonStyle(.plain)
            }
        }
        .padding(14)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private func shareRow(_ title: String, subtitle: String, systemImage: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: systemImage)
                .foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.primary)
                Text(subtitle)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            Spacer(minLength: 4)
            Image(systemName: "chevron.right")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
        .padding(10)
        .background(Color(.tertiarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .contentShape(Rectangle())
    }

    // MARK: Not reconstructed

    private var notReadyCard: some View {
        VStack(spacing: 12) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 42, weight: .light))
                .foregroundStyle(.secondary)
            Text("No 3D model yet")
                .font(.headline)
            Text(notReadyMessage)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            Button {
                showProcessing = true
            } label: {
                Label("Reconstruct on iPhone", systemImage: "cpu")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 13)
                    .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            }
            .buttonStyle(.plain)
            if !appModel.modelStatus.isValid {
                Label("Model bundle is not ready — check Model Setup on the home screen.", systemImage: "exclamationmark.triangle.fill")
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
            }
        }
        .padding(18)
        .frame(maxWidth: .infinity)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    private var notReadyMessage: String {
        if frameCount == 0 {
            return "This scan has no usable frames. Capture a new scan with at least 12 sharp frames around the subject (8-frame prefix plus online steps)."
        }
        return "This scan holds \(frameCount) frame\(frameCount == 1 ? "" : "s"). Run on-device reconstruction to fuse them into a 3D mesh."
    }

    @ViewBuilder private var captureInfoCard: some View {
        if let manifest {
            VStack(alignment: .leading, spacing: 8) {
                Text("Capture")
                    .font(.subheadline.weight(.semibold))
                infoRow("Mode", manifest.mode == .object ? "Object" : "Room")
                infoRow("Pattern", patternLabel(manifest.capturePattern))
                infoRow("Frames", "\(manifest.frameCount)")
                infoRow("Trajectory", String(format: "%.2f m", manifest.trajectoryLengthMeters))
                infoRow("State", stateLabel(manifest.state))
                infoRow("Source", manifest.sourceDetail)
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        }
    }

    private func infoRow(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.caption.weight(.medium))
                .multilineTextAlignment(.trailing)
        }
    }

    private func patternLabel(_ pattern: CapturePattern) -> String {
        switch pattern {
        case .orbit: return "Orbit"
        case .walkthrough: return "Walkthrough"
        case .rotation: return "Rotation"
        }
    }

    private func stateLabel(_ state: SessionState) -> String {
        switch state {
        case .capturing: return "Capturing"
        case .paused: return "Paused"
        case .captured: return "Captured"
        case .processing: return "Processing"
        case .ready: return "Ready"
        case .failed: return "Failed"
        }
    }
}
