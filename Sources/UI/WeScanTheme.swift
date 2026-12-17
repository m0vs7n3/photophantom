import SwiftUI

/// Visual tokens matching PhotoPhantom's dark-slate scanner, crimson telemetry, and Studio CAD cream aesthetics.
enum WeScanTheme {
    static let bgDark = Color(red: 13 / 255, green: 17 / 255, blue: 23 / 255)
    static let cardDark = Color(red: 22 / 255, green: 27 / 255, blue: 34 / 255)
    static let borderDark = Color.white.opacity(0.10)
    static let crimson = Color(red: 216 / 255, green: 44 / 255, blue: 46 / 255)
    static let meshCyan = Color(red: 88 / 255, green: 166 / 255, blue: 255 / 255)
    static let trackingGreen = Color(red: 52 / 255, green: 211 / 255, blue: 153 / 255)
    static let studioCream = Color(red: 245 / 255, green: 243 / 255, blue: 238 / 255)
    static let cadWallDark = Color(red: 26 / 255, green: 34 / 255, blue: 45 / 255)
    static let textSecondary = Color(red: 148 / 255, green: 163 / 255, blue: 184 / 255)
}

/// Branded PhotoPhantom logo pill matching the top-left badge in the reference screens.
struct WeScanLogoPill: View {
    var lightSurface: Bool = false

    var body: some View {
        HStack(spacing: 8) {
            ZStack {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(WeScanTheme.crimson)
                    .frame(width: 24, height: 24)
                Text("S")
                    .font(.system(size: 15, weight: .black, design: .rounded))
                    .foregroundColor(.white)
            }
            Text("PhotoPhantom")
                .font(.system(size: 16, weight: .bold, design: .rounded))
                .foregroundColor(lightSurface ? WeScanTheme.cadWallDark : .white)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(lightSurface ? Color.white.opacity(0.92) : WeScanTheme.cardDark.opacity(0.92))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(lightSurface ? Color.black.opacity(0.08) : WeScanTheme.borderDark, lineWidth: 1)
                )
        )
    }
}

/// Subtle perspective-style architectural grid backdrop for Studio dark screens.
struct DarkGridBackground: View {
    var body: some View {
        ZStack {
            WeScanTheme.bgDark.ignoresSafeArea()
            GeometryReader { geo in
                Path { path in
                    let step: CGFloat = 38
                    var x: CGFloat = 0
                    while x <= geo.size.width {
                        path.move(to: CGPoint(x: x, y: 0))
                        path.addLine(to: CGPoint(x: x, y: geo.size.height))
                        x += step
                    }
                    var y: CGFloat = 0
                    while y <= geo.size.height {
                        path.move(to: CGPoint(x: 0, y: y))
                        path.addLine(to: CGPoint(x: geo.size.width, y: y))
                        y += step
                    }
                }
                .stroke(Color.white.opacity(0.045), lineWidth: 1)
            }
            .ignoresSafeArea()
        }
    }
}
