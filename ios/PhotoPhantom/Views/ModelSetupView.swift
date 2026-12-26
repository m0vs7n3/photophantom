// Model setup: shows the active LingBot Core AI bundle, validation results, copy
// instructions, and discovered bundles under Documents.
import SwiftUI
import PhotoPhantomKit

// MARK: - Status badge (used on Home + Model Setup)

struct ModelStatusBadge: View {
    let status: ModelStatus

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.caption2.weight(.bold))
            Text(label)
                .font(.caption2.weight(.semibold))
                .lineLimit(1)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(color.opacity(0.18), in: Capsule())
        .foregroundStyle(color)
        .overlay(Capsule().strokeBorder(color.opacity(0.35), lineWidth: 1))
    }

    private var label: String {
        status.badgeText
    }

    private var icon: String {
        switch status {
        case .validated: return "checkmark.seal.fill"
        case .missing: return "shippingbox"
        case .incomplete: return "exclamationmark.triangle.fill"
        case .invalid: return "xmark.octagon.fill"
        }
    }

    private var color: Color {
        switch status {
        case .validated: return .green
        case .missing: return .orange
        case .incomplete: return .orange
        case .invalid: return .red
        }
    }
}

// MARK: - Model Setup screen

struct ModelSetupView: View {
    @EnvironmentObject private var appModel: AppModel

    var body: some View {
        List {
            Section("Active Model") {
                activeStatusSection
            }

            Section("Copy the LingBot bundle") {
                instructionsSection
            }

            Section {
                if appModel.discoveredBundles.isEmpty {
                    Text("No model bundles found under Documents yet. Copy an exported fp16 folder to Documents/LingBotModels/fp16, then tap Re-scan Documents.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(appModel.discoveredBundles) { bundle in
                        bundleRow(bundle)
                    }
                }
            } header: {
                Text("Bundles found in Documents")
            } footer: {
                Text("PhotoPhantom looks for manifest.json inside folders under Documents (default: Documents/LingBotModels/fp16). The selected bundle is stored on this device.")
            }

            Section {
                Button {
                    appModel.discoverModelBundles()
                    appModel.refreshModelStatus()
                } label: {
                    Label("Re-scan Documents", systemImage: "arrow.clockwise")
                }

                if appModel.selectedModelRelativePath != nil {
                    Button(role: .destructive) {
                        appModel.resetModelSelectionToDefault()
                    } label: {
                        Label("Reset to default (LingBotModels/fp16)", systemImage: "arrow.uturn.backward")
                    }
                }
            }
        }
        .navigationTitle("Model Setup")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.visible, for: .navigationBar)
        .onAppear {
            appModel.discoverModelBundles()
            appModel.refreshModelStatus()
        }
        .refreshable {
            appModel.discoverModelBundles()
            appModel.refreshModelStatus()
        }
    }

    // MARK: Active status

    @ViewBuilder private var activeStatusSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                ModelStatusBadge(status: appModel.modelStatus)
                Spacer()
                if let relative = appModel.selectedModelRelativePath {
                    Text(relative)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }

            Text(appModel.activeModelDirectory.path)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)

            switch appModel.modelStatus {
            case .validated(_, let precision, let totalBytes, let warnings):
                Label(
                    "Validated · precision \(precision) · \(PhotoPhantomFormat.bytes(totalBytes))",
                    systemImage: "checkmark.seal.fill"
                )
                .font(.footnote.weight(.medium))
                .foregroundStyle(.green)
                if !warnings.isEmpty {
                    ForEach(warnings, id: \.self) { warning in
                        Label(warning, systemImage: "exclamationmark.triangle")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                }
            case .incomplete(_, let missing, let totalBytes):
                Label(
                    "Missing \(missing.count) asset\(missing.count == 1 ? "" : "s") · \(PhotoPhantomFormat.bytes(totalBytes)) present",
                    systemImage: "exclamationmark.triangle.fill"
                )
                .font(.footnote.weight(.medium))
                .foregroundStyle(.orange)
                ForEach(missing, id: \.self) { path in
                    Text("• \(path)")
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }
            case .invalid(_, let message):
                Label("Could not load bundle: \(message)", systemImage: "xmark.octagon.fill")
                    .font(.footnote)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            case .missing:
                Text("No manifest.json in this folder yet. Follow the steps below to copy an exported model bundle.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }

    // MARK: Instructions

    @ViewBuilder private var instructionsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            instructionStep(
                1,
                "On the Mac, export the Core AI bundle with tools/lingbot_iphone (phase2_validate.py / export_coreai.py). The result is a folder such as models/iphone_lingbot2/fp16 (or the A/B/C variant folder) holding manifest.json, specials.bin and the compiled *.aimodel assets."
            )
            instructionStep(
                2,
                "Copy that whole folder into the app's Documents/LingBotModels/fp16. Keep the folder name fp16 and keep all files together — asset paths in manifest.json are relative to the folder."
            )
            instructionStep(
                3,
                "Finder: select the iPhone in the sidebar, open Files → PhotoPhantom, then drag the fp16 folder into Documents/LingBotModels. Files app: On My iPhone → PhotoPhantom → LingBotModels. Command line: xcrun devicectl device copy to --device <udid> --domain-type appDataContainer --domain-identifier <bundle-id> --source <path/to/fp16> --destination Documents/LingBotModels/fp16."
            )
            instructionStep(
                4,
                "Return here and tap Re-scan Documents. Pick the bundle under “Bundles found in Documents” if it lives in a differently named folder. When the badge reads Model ready, reconstruction can run entirely on this iPhone."
            )

            Divider()

            Text("Expected files inside the bundle folder")
                .font(.caption.weight(.semibold))
            VStack(alignment: .leading, spacing: 5) {
                expectedFile("manifest.json", "schema v1 bundle description: precision, geometry, sequence limits, functions, assets")
                expectedFile("specials.bin", "camera + register special tokens (10 × 1024 float32, 40,960 bytes)")
                expectedFile("*.aimodel", "compiled Core AI functions listed in manifest.json (frame_encoder, stream chunks, camera_head, depth_head, …)")
            }
        }
        .padding(.vertical, 4)
    }

    private func instructionStep(_ number: Int, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Text("\(number)")
                .font(.caption.weight(.bold))
                .foregroundStyle(Color.accentColor)
                .frame(width: 20, height: 20)
                .background(Color.accentColor.opacity(0.16), in: Circle())
            Text(text)
                .font(.footnote)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func expectedFile(_ name: String, _ detail: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(name)
                .font(.caption.monospaced().weight(.semibold))
                .frame(minWidth: 92, alignment: .leading)
            Text(detail)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: Bundle rows

    @ViewBuilder private func bundleRow(_ bundle: ModelBundleSummary) -> some View {
        let isActive = bundle.directory.standardizedFileURL.path == appModel.activeModelDirectory.standardizedFileURL.path
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: bundle.isValid ? "shippingbox.fill" : "shippingbox")
                    .foregroundStyle(bundle.isValid ? Color.green : Color.orange)
                Text(bundle.displayName)
                    .font(.headline)
                    .lineLimit(1)
                Spacer(minLength: 4)
                if isActive {
                    Label("Active", systemImage: "checkmark.circle.fill")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(.green)
                }
            }

            Text(bundle.relativePath)
                .font(.caption2.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .truncationMode(.middle)

            HStack(spacing: 6) {
                tag("precision \(bundle.precision)", color: .blue)
                if let geometry = bundle.geometryText {
                    tag(geometry, color: .purple)
                }
                if let count = bundle.functionCount {
                    tag("\(count) functions", color: .teal)
                }
            }

            if let limits = bundle.limitsText {
                Text(limits)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if let error = bundle.errorMessage {
                Label(error, systemImage: "xmark.octagon")
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            } else if !bundle.isValid {
                Text(bundle.missingAssets.isEmpty
                     ? "Validation failed."
                     : "Missing: \(bundle.missingAssets.joined(separator: ", "))")
                    .font(.caption2)
                    .foregroundStyle(.orange)
                    .lineLimit(4)
            } else {
                Text("\(PhotoPhantomFormat.bytes(bundle.totalBytes)) · validated")
                    .font(.caption2)
                    .foregroundStyle(.green)
            }

            if !isActive {
                Button {
                    appModel.selectModelBundle(at: bundle.directory)
                } label: {
                    Label("Use this bundle", systemImage: "checkmark.circle")
                        .font(.footnote.weight(.semibold))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .padding(.top, 2)
            }
        }
        .padding(.vertical, 4)
    }

    private func tag(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(color.opacity(0.15), in: Capsule())
            .foregroundStyle(color)
            .lineLimit(1)
    }
}
