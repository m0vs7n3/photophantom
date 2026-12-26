// Scan list row: first-frame thumbnail, title, capture metadata and reconstruction badge.
import SwiftUI
import UIKit
import ImageIO
import PhotoPhantomKit

struct ScanRowView: View {
    let item: ScanItem
    let hasReconstruction: Bool

    @State private var thumbnail: UIImage?
    @State private var didAttemptThumbnail = false

    var body: some View {
        HStack(spacing: 12) {
            thumbnailView

            VStack(alignment: .leading, spacing: 4) {
                Text(item.title)
                    .font(.headline)
                    .lineLimit(1)
                Text(subtitle)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                if let summary = item.countSummary, !summary.isEmpty {
                    Text(summary)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 4)

            VStack(alignment: .trailing, spacing: 6) {
                stateBadge
                if hasReconstruction {
                    Label("3D", systemImage: "cube.fill")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(Color.accentColor, in: Capsule())
                        .accessibilityLabel("3D model available")
                }
            }
        }
        .padding(.vertical, 4)
        .task(id: item.bundleURL) {
            loadThumbnailIfNeeded()
        }
    }

    private var subtitle: String {
        let modeText = item.manifest.mode == .object ? "Object" : "Room"
        let countText = "\(item.frameCount) frame\(item.frameCount == 1 ? "" : "s")"
        return "\(modeText) · \(countText) · \(stateLabel(item.manifest.state))"
    }

    // MARK: Thumbnail

    @ViewBuilder private var thumbnailView: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(Color.secondary.opacity(0.14))
            if let thumbnail {
                Image(uiImage: thumbnail)
                    .resizable()
                    .scaledToFill()
            } else {
                Image(systemName: item.manifest.mode == .object ? "cube.transparent" : "house")
                    .font(.title3)
                    .foregroundStyle(.secondary)
            }
        }
        .frame(width: 58, height: 58)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private func loadThumbnailIfNeeded() {
        guard !didAttemptThumbnail else { return }
        didAttemptThumbnail = true
        guard let data = Self.firstFrameJPEGData(bundleURL: item.bundleURL) else { return }
        thumbnail = Self.downsample(data: data, maxPixel: 160)
    }

    /// Reads the first frame JPEG from the `.formline` bundle (`frames.jsonl`, falling back
    /// to the first `.jpg` in `frames/`).
    private static func firstFrameJPEGData(bundleURL: URL) -> Data? {
        let store = SessionStore(bundleURL: bundleURL)
        if let frames = try? store.loadFrames(), let first = frames.first {
            let url = store.frameURL(for: first)
            if let data = try? Data(contentsOf: url) {
                return data
            }
        }
        let dir = store.framesDirURL
        if let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path).sorted() {
            if let name = names.first(where: { $0.lowercased().hasSuffix(".jpg") || $0.lowercased().hasSuffix(".jpeg") }) {
                return try? Data(contentsOf: dir.appendingPathComponent(name))
            }
        }
        return nil
    }

    private static func downsample(data: Data, maxPixel: Int) -> UIImage? {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        if let source = CGImageSourceCreateWithData(data as CFData, nil),
           let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) {
            return UIImage(cgImage: cgImage)
        }
        return UIImage(data: data)
    }

    // MARK: State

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

    private var stateColor: Color {
        switch item.manifest.state {
        case .capturing, .paused: return .blue
        case .captured: return .orange
        case .processing: return .purple
        case .ready: return .green
        case .failed: return .red
        }
    }

    private var stateBadge: some View {
        Text(stateLabel(item.manifest.state))
            .font(.caption2.weight(.semibold))
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(stateColor.opacity(0.16), in: Capsule())
            .foregroundStyle(stateColor)
    }
}
