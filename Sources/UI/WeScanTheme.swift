import SwiftUI
import UIKit

/// Swiss architecture catalog design tokens: warm archival paper ground, black ink,
/// hairline rules, and one signal red accent across Light and Dark appearances.
enum WeScanTheme {
    private static func adaptive(light: UIColor, dark: UIColor) -> Color {
        Color(UIColor { traits in
            traits.userInterfaceStyle == .dark ? dark : light
        })
    }

    // Surfaces
    static let paper = adaptive(
        light: UIColor(red: 246 / 255, green: 244 / 255, blue: 239 / 255, alpha: 1),
        dark: UIColor(red: 17 / 255, green: 18 / 255, blue: 20 / 255, alpha: 1)
    )
    static let paperSecondary = adaptive(
        light: UIColor(red: 237 / 255, green: 234 / 255, blue: 226 / 255, alpha: 1),
        dark: UIColor(red: 26 / 255, green: 27 / 255, blue: 30 / 255, alpha: 1)
    )
    static let paperElevated = adaptive(
        light: UIColor(red: 252 / 255, green: 251 / 255, blue: 248 / 255, alpha: 1),
        dark: UIColor(red: 34 / 255, green: 35 / 255, blue: 39 / 255, alpha: 1)
    )

    // Ink & Rules
    static let ink = adaptive(
        light: UIColor(red: 17 / 255, green: 17 / 255, blue: 17 / 255, alpha: 1),
        dark: UIColor(red: 242 / 255, green: 240 / 255, blue: 235 / 255, alpha: 1)
    )
    static let inkSecondary = adaptive(
        light: UIColor(red: 86 / 255, green: 83 / 255, blue: 77 / 255, alpha: 1),
        dark: UIColor(red: 162 / 255, green: 158 / 255, blue: 150 / 255, alpha: 1)
    )
    static let hairline = adaptive(
        light: UIColor(red: 17 / 255, green: 17 / 255, blue: 17 / 255, alpha: 0.14),
        dark: UIColor(red: 242 / 255, green: 240 / 255, blue: 235 / 255, alpha: 0.16)
    )
    static let ruleStrong = adaptive(
        light: UIColor(red: 17 / 255, green: 17 / 255, blue: 17 / 255, alpha: 0.88),
        dark: UIColor(red: 242 / 255, green: 240 / 255, blue: 235 / 255, alpha: 0.82)
    )

    // Single accent: Signal Red
    static let signalRed = adaptive(
        light: UIColor(red: 214 / 255, green: 40 / 255, blue: 40 / 255, alpha: 1),
        dark: UIColor(red: 236 / 255, green: 68 / 255, blue: 68 / 255, alpha: 1)
    )

    // Functional camera tracking telemetry
    static let trackingOK = Color(red: 34 / 255, green: 160 / 255, blue: 107 / 255)
    static let trackingWarn = Color(red: 217 / 255, green: 145 / 255, blue: 24 / 255)

    // Fixed architectural paper / dark viewport tones for CAD & SceneKit
    static let studioCream = Color(red: 246 / 255, green: 244 / 255, blue: 239 / 255)
    static let cadWallDark = Color(red: 17 / 255, green: 17 / 255, blue: 17 / 255)
    static let viewportDark = Color(red: 17 / 255, green: 18 / 255, blue: 20 / 255)

    // Aliases retained for shared callers
    static let bgDark = paper
    static let cardDark = paperElevated
    static let borderDark = hairline
    static let crimson = signalRed
    static let meshCyan = ink
    static let trackingGreen = trackingOK
    static let textSecondary = inkSecondary

    // Typography: Helvetica Neue display over SF body with tabular digits
    static func displayTitle(_ size: CGFloat = 28) -> Font {
        .custom("HelveticaNeue-Bold", size: size, relativeTo: .title)
    }

    static func displayHeading(_ size: CGFloat = 18) -> Font {
        .custom("HelveticaNeue-Medium", size: size, relativeTo: .headline)
    }

    static func plateCode(_ size: CGFloat = 11) -> Font {
        .system(size: size, weight: .semibold, design: .monospaced)
    }

    static func metricText(_ size: CGFloat = 12) -> Font {
        .system(size: size, weight: .medium, design: .default).monospacedDigit()
    }
}

/// Crisp 0.5pt hairline or 1pt structural rule.
struct CatalogRule: View {
    var strong: Bool = false

    var body: some View {
        Rectangle()
            .fill(strong ? WeScanTheme.ruleStrong : WeScanTheme.hairline)
            .frame(height: strong ? 1.0 : 0.5)
    }
}

/// Minimal Swiss archive header with catalog code and heavy rule.
struct CatalogMasthead: View {
    let title: String
    let catalogMeta: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text("PHOTOPHANTOM")
                    .font(WeScanTheme.plateCode(11))
                    .tracking(1.1)
                    .foregroundColor(WeScanTheme.inkSecondary)
                Spacer()
                if let catalogMeta {
                    Text(catalogMeta)
                        .font(WeScanTheme.plateCode(11))
                        .foregroundColor(WeScanTheme.inkSecondary)
                        .lineLimit(1)
                }
            }

            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(title)
                    .font(WeScanTheme.displayTitle(30))
                    .tracking(-0.7)
                    .foregroundColor(WeScanTheme.ink)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                Circle()
                    .fill(WeScanTheme.signalRed)
                    .frame(width: 7, height: 7)
                    .offset(y: -2)
                Spacer()
            }

            CatalogRule(strong: true)
        }
        .padding(.horizontal, 20)
        .padding(.top, 8)
        .padding(.bottom, 6)
    }
}

/// Catalog plate caption strip beneath previews, 3D viewports, and floorplans.
struct PlateCaptionStrip: View {
    let plateCode: String
    let title: String
    let metrics: String

    var body: some View {
        VStack(spacing: 0) {
            CatalogRule()
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text(plateCode)
                    .font(WeScanTheme.plateCode(11))
                    .foregroundColor(WeScanTheme.signalRed)
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundColor(WeScanTheme.ink)
                    .lineLimit(1)
                Spacer(minLength: 8)
                Text(metrics)
                    .font(WeScanTheme.metricText(12))
                    .foregroundColor(WeScanTheme.inkSecondary)
                    .lineLimit(1)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(WeScanTheme.paper)
        }
    }
}

/// Compact architectural wordmark kept for overlay headers.
struct WeScanLogoPill: View {
    var lightSurface: Bool = false

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(WeScanTheme.signalRed)
                .frame(width: 7, height: 7)
            Text("PhotoPhantom")
                .font(WeScanTheme.displayHeading(15))
                .tracking(-0.2)
                .foregroundColor(lightSurface ? WeScanTheme.cadWallDark : .white)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            Rectangle()
                .fill(lightSurface ? Color.white.opacity(0.92) : Color.black.opacity(0.68))
                .overlay(
                    Rectangle()
                        .stroke(lightSurface ? Color.black.opacity(0.14) : Color.white.opacity(0.22), lineWidth: 0.75)
                )
        )
    }
}

/// Clean archival paper ground (replaces the old dark grid background).
struct DarkGridBackground: View {
    var body: some View {
        WeScanTheme.paper.ignoresSafeArea()
    }
}
