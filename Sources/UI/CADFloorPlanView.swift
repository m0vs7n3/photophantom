import SwiftUI

/// Architectural warm-cream 2D CAD floor plan with metric dimension callouts, walls,
/// top-down scan underlay, and interactive camera photo pins matching f_11.jpg.
struct CADFloorPlanView: View {
    let record: ScanRecord
    let plan: CADFloorPlan
    let store: ScanStore

    @State private var selectedPinIndex: Int = 0
    @State private var zoom: CGFloat = 1.0
    @State private var lastZoom: CGFloat = 1.0
    @State private var pan: CGSize = .zero
    @State private var lastPan: CGSize = .zero

    private var underlayImage: UIImage? {
        let url = store.fileURL(scanID: record.id, filename: plan.orthoUnderlayFilename)
        return UIImage(contentsOfFile: url.path)
    }

    var body: some View {
        ZStack {
            WeScanTheme.studioCream.ignoresSafeArea()

            // Subtle architectural graph paper grid
            GeometryReader { geo in
                Path { path in
                    let step: CGFloat = 28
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
                .stroke(Color.black.opacity(0.045), lineWidth: 1)

                blueprintCanvas(in: geo.size)
                    .scaleEffect(zoom)
                    .offset(pan)
                    .gesture(
                        MagnificationGesture()
                            .onChanged { v in zoom = min(4.0, max(0.7, lastZoom * v)) }
                            .onEnded { _ in lastZoom = zoom }
                    )
                    .simultaneousGesture(
                        DragGesture()
                            .onChanged { v in
                                pan = CGSize(width: lastPan.width + v.translation.width,
                                             height: lastPan.height + v.translation.height)
                            }
                            .onEnded { _ in lastPan = pan }
                    )
            }

            // Floating bottom-right interactive Room Photo Card matching f_11.jpg
            if !plan.photoPins.isEmpty {
                let safeIdx = min(selectedPinIndex, plan.photoPins.count - 1)
                let activePin = plan.photoPins[safeIdx]
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        PhotoPinCard(
                            pin: activePin,
                            index: safeIdx,
                            total: plan.photoPins.count,
                            imageURL: store.fileURL(scanID: record.id, filename: activePin.imageFilename),
                            onSelectIndex: { newIdx in selectedPinIndex = newIdx }
                        )
                        .padding(.trailing, 16)
                        .padding(.bottom, 16)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func blueprintCanvas(in size: CGSize) -> some View {
        let padX: CGFloat = 58
        let padTop: CGFloat = 52
        let padBot: CGFloat = plan.photoPins.isEmpty ? 64 : 180
        let availW = max(120, size.width - padX * 2)
        let availH = max(120, size.height - padTop - padBot)

        let spanX = CGFloat(max(0.4, plan.maxX - plan.minX))
        let spanZ = CGFloat(max(0.4, plan.maxY - plan.minY))
        let pxPerMeter = min(availW / spanX, availH / spanZ)

        let drawW = spanX * pxPerMeter
        let drawH = spanZ * pxPerMeter
        let originX = (size.width - drawW) * 0.5
        let originY = padTop + (availH - drawH) * 0.5

        let mapPt: (Float, Float) -> CGPoint = { wx, wz in
            CGPoint(
                x: originX + CGFloat(wx - plan.minX) * pxPerMeter,
                y: originY + CGFloat(wz - plan.minY) * pxPerMeter
            )
        }

        return ZStack(alignment: .topLeading) {
            // Soft translucent ortho floor underlay
            if let img = underlayImage {
                Image(uiImage: img)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(width: drawW, height: drawH)
                    .opacity(0.48)
                    .position(x: originX + drawW * 0.5, y: originY + drawH * 0.5)
            }

            // CAD Walls, Camera Trajectory & Dimension Callouts
            Canvas { ctx, _ in
                // Camera walk path
                if plan.path.count >= 2 {
                    var pathLine = Path()
                    for (idx, pt) in plan.path.enumerated() {
                        let p = mapPt(pt.planX, pt.planY)
                        if idx == 0 { pathLine.move(to: p) } else { pathLine.addLine(to: p) }
                    }
                    ctx.stroke(pathLine, with: .color(WeScanTheme.crimson.opacity(0.32)),
                               style: StrokeStyle(lineWidth: 2, dash: [4, 4]))
                }

                // Thick architectural CAD walls
                for w in plan.walls {
                    let p0 = mapPt(w.x1, w.y1)
                    let p1 = mapPt(w.x2, w.y2)
                    var seg = Path()
                    seg.move(to: p0); seg.addLine(to: p1)
                    ctx.stroke(seg, with: .color(WeScanTheme.cadWallDark),
                               style: StrokeStyle(lineWidth: 6.5, lineCap: .square))
                }

                // Active photo waypoint FOV cone
                if !plan.photoPins.isEmpty {
                    let active = plan.photoPins[min(selectedPinIndex, plan.photoPins.count - 1)]
                    let c = mapPt(active.planX, active.planY)
                    let r: CGFloat = 44
                    let fov: CGFloat = 0.88
                    var cone = Path()
                    cone.move(to: c)
                    cone.addArc(center: c, radius: r,
                                startAngle: .radians(CGFloat(active.yawRadians) - fov * 0.5),
                                endAngle: .radians(CGFloat(active.yawRadians) + fov * 0.5),
                                clockwise: false)
                    cone.closeSubpath()
                    ctx.fill(cone, with: .color(WeScanTheme.crimson.opacity(0.24)))
                }

                // Bottom Horizontal Width Dimension Line
                let dimY = originY + drawH + 26
                var horiz = Path()
                horiz.move(to: CGPoint(x: originX, y: dimY))
                horiz.addLine(to: CGPoint(x: originX + drawW, y: dimY))
                horiz.move(to: CGPoint(x: originX, y: dimY - 6))
                horiz.addLine(to: CGPoint(x: originX, y: dimY + 6))
                horiz.move(to: CGPoint(x: originX + drawW, y: dimY - 6))
                horiz.addLine(to: CGPoint(x: originX + drawW, y: dimY + 6))
                ctx.stroke(horiz, with: .color(WeScanTheme.crimson.opacity(0.85)), lineWidth: 1.5)

                // Left Vertical Depth Dimension Line
                let dimX = originX - 24
                var vert = Path()
                vert.move(to: CGPoint(x: dimX, y: originY))
                vert.addLine(to: CGPoint(x: dimX, y: originY + drawH))
                vert.move(to: CGPoint(x: dimX - 6, y: originY))
                vert.addLine(to: CGPoint(x: dimX + 6, y: originY))
                vert.move(to: CGPoint(x: dimX - 6, y: originY + drawH))
                vert.addLine(to: CGPoint(x: dimX + 6, y: originY + drawH))
                ctx.stroke(vert, with: .color(WeScanTheme.cadWallDark.opacity(0.75)), lineWidth: 1.5)
            }

            // Room Name + Area Callout Badge centered inside blueprint
            VStack(spacing: 2) {
                Text(record.name.uppercased())
                    .font(.system(size: 11, weight: .bold))
                    .foregroundColor(WeScanTheme.cadWallDark)
                Text(String(format: "%.1f m²", plan.areaSqMeters))
                    .font(.system(size: 11, weight: .heavy))
                    .foregroundColor(WeScanTheme.crimson)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Color.white.opacity(0.88), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.black.opacity(0.08), lineWidth: 1))
            .position(x: originX + drawW * 0.5, y: originY + drawH * 0.5)

            // Outer Dimension Pill Labels
            Text(String(format: "%.2f m", plan.widthMeters))
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(WeScanTheme.crimson)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Color.white, in: Capsule())
                .overlay(Capsule().stroke(WeScanTheme.crimson.opacity(0.45), lineWidth: 1))
                .position(x: originX + drawW * 0.5, y: originY + drawH + 26)

            Text(String(format: "%.2f m", plan.depthMeters))
                .font(.system(size: 11, weight: .bold))
                .foregroundColor(WeScanTheme.cadWallDark)
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(Color.white, in: Capsule())
                .overlay(Capsule().stroke(Color.black.opacity(0.18), lineWidth: 1))
                .rotationEffect(.degrees(-90))
                .position(x: originX - 24, y: originY + drawH * 0.5)

            // Tappable Waypoint Dots on Floor Plan
            ForEach(Array(plan.photoPins.enumerated()), id: \.element.id) { idx, pin in
                let pt = mapPt(pin.planX, pin.planY)
                let isSelected = (idx == selectedPinIndex)
                Button {
                    selectedPinIndex = idx
                } label: {
                    Circle()
                        .fill(isSelected ? WeScanTheme.crimson : Color.black.opacity(0.45))
                        .frame(width: isSelected ? 14 : 10, height: isSelected ? 14 : 10)
                        .overlay(Circle().stroke(Color.white, lineWidth: isSelected ? 2.5 : 1.5))
                        .shadow(color: .black.opacity(0.25), radius: 3)
                }
                .position(pt)
            }
        }
    }
}

/// Floating architectural photo card matching the right overlay card in f_11.jpg.
struct PhotoPinCard: View {
    let pin: PhotoPin
    let index: Int
    let total: Int
    let imageURL: URL
    let onSelectIndex: (Int) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ZStack(alignment: .topLeading) {
                if let uiImg = UIImage(contentsOfFile: imageURL.path) {
                    Image(uiImage: uiImg)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 210, height: 120)
                        .clipped()
                } else {
                    Rectangle()
                        .fill(Color.gray.opacity(0.2))
                        .frame(width: 210, height: 120)
                }

                HStack(spacing: 5) {
                    Circle().fill(WeScanTheme.crimson).frame(width: 6, height: 6)
                    Text(String(format: "%02d/%02d", index + 1, total))
                        .font(.system(size: 11, weight: .bold, design: .monospaced))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color.black.opacity(0.68), in: Capsule())
                .padding(8)
            }
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(pin.label.uppercased())
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(WeScanTheme.cadWallDark)
                    Text(String(format: "Pos (%.1f, %.1f) m", pin.planX, pin.planY))
                        .font(.system(size: 10, weight: .medium))
                        .foregroundColor(.gray)
                }
                Spacer()
                HStack(spacing: 5) {
                    ForEach(0..<min(total, 6), id: \.self) { i in
                        Button {
                            onSelectIndex(i)
                        } label: {
                            Capsule()
                                .fill(i == index ? WeScanTheme.crimson : Color.gray.opacity(0.35))
                                .frame(width: i == index ? 14 : 6, height: 6)
                        }
                    }
                }
            }
            .padding(.horizontal, 4)
        }
        .padding(8)
        .frame(width: 226)
        .background(Color.white, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .shadow(color: .black.opacity(0.16), radius: 14, y: 4)
    }
}
