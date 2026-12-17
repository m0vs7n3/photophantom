import Foundation
import CoreGraphics
import simd

/// Generates an axis-aligned 2D CAD floor plan, colored orthographic underlay,
/// architectural dimension lines, SVG vector export, and AutoCAD DXF export from a metric 3D mesh.
enum CADFloorPlanGenerator {
    struct Output {
        let floorPlan: CADFloorPlan
        let heightMeters: Float
        let floorPlanJSONFilename: String
        let svgFilename: String
        let dxfFilename: String
        let thumbnailFilename: String
    }

    static func generate(
        mesh: MeshData,
        keyframes: [CapturedKeyframe],
        trajectoryWorld: [SIMD3<Float>],
        mode: ScanMode = .room,
        outputDirectory: URL
    ) -> Output {
        try? FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let jsonName = "floorplan.json"
        let svgName = "floorplan.svg"
        let dxfName = "floorplan.dxf"
        let underlayName = "ortho_underlay.png"
        let thumbName = "thumbnail.jpg"

        guard !mesh.positions.isEmpty else {
            let emptyPlan = CADFloorPlan(
                dominantRotationRad: 0,
                floorElevationY: 0,
                minX: 0, maxX: 1, minY: 0, maxY: 1,
                widthMeters: 0, depthMeters: 0, areaSqMeters: 0,
                orthoUnderlayFilename: underlayName,
                walls: [], path: [], photoPins: []
            )
            return Output(
                floorPlan: emptyPlan,
                heightMeters: 0,
                floorPlanJSONFilename: jsonName,
                svgFilename: svgName,
                dxfFilename: dxfName,
                thumbnailFilename: thumbName
            )
        }

        var minYPos: Float = 1e9, maxYPos: Float = -1e9
        for p in mesh.positions {
            minYPos = min(minYPos, p.y)
            maxYPos = max(maxYPos, p.y)
        }
        let heightMeters = max(0.01, maxYPos - minYPos)

        // 1. Estimate floor elevation (peak Y among horizontal upward-facing floor vertices)
        let floorY = (mode == .object) ? minYPos : estimateFloorElevation(mesh: mesh)

        // 2. Estimate dominant room angle modulo 90 degrees (skip for arbitrary 3D objects)
        let domAngle = (mode == .object) ? 0.0 : estimateDominantAngle(mesh: mesh, floorY: floorY)
        let cosA = cos(-domAngle)
        let sinA = sin(-domAngle)

        @inline(__always)
        func rotateXZ(_ wx: Float, _ wz: Float) -> (Float, Float) {
            (wx * cosA - wz * sinA, wx * sinA + wz * cosA)
        }

        // 3. Project vertices into 2D aligned coordinates (rx, rz)
        var rotX = [Float](repeating: 0, count: mesh.positions.count)
        var rotZ = [Float](repeating: 0, count: mesh.positions.count)
        var minRX: Float = 1e9, maxRX: Float = -1e9
        var minRZ: Float = 1e9, maxRZ: Float = -1e9

        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            let (rx, rz) = rotateXZ(p.x, p.z)
            rotX[i] = rx
            rotZ[i] = rz
            minRX = min(minRX, rx); maxRX = max(maxRX, rx)
            minRZ = min(minRZ, rz); maxRZ = max(maxRZ, rz)
        }

        let cellSize: Float = (mode == .object) ? 0.01 : 0.04
        let pad: Float = (mode == .object) ? 0.04 : 0.16
        let gridMinX = minRX - pad
        let gridMinZ = minRZ - pad
        let gridW = max(16, min(1024, Int(ceil((maxRX - minRX + 2 * pad) / cellSize))))
        let gridH = max(16, min(1024, Int(ceil((maxRZ - minRZ + 2 * pad) / cellSize))))

        var occMask = [Bool](repeating: false, count: gridW * gridH)
        var wallMask = [Bool](repeating: false, count: gridW * gridH)
        var colMinY = [Float](repeating: 1e9, count: gridW * gridH)
        var colMaxY = [Float](repeating: -1e9, count: gridW * gridH)
        var colCount = [Int](repeating: 0, count: gridW * gridH)

        let wallLowY = floorY + 0.38
        let wallHighY = floorY + 2.20

        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            let n = mesh.normals[i]
            let ix = Int(((rotX[i] - gridMinX) / cellSize).rounded())
            let iz = Int(((rotZ[i] - gridMinZ) / cellSize).rounded())
            guard ix >= 0 && ix < gridW && iz >= 0 && iz < gridH else { continue }
            let idx = iz * gridW + ix
            occMask[idx] = true

            if abs(n.y) < 0.42 && p.y >= wallLowY && p.y <= wallHighY {
                colMinY[idx] = min(colMinY[idx], p.y)
                colMaxY[idx] = max(colMaxY[idx], p.y)
                colCount[idx] += 1
            }
        }

        let minColSpan: Float = (mode == .object) ? 0.04 : 0.08
        let minColHits = (mode == .object) ? 2 : 2
        for idx in 0..<(gridW * gridH) {
            if colCount[idx] >= minColHits && (colMaxY[idx] - colMinY[idx]) >= minColSpan {
                wallMask[idx] = true
            }
        }

        // Morphological 3x3 close on wall mask to seal small gaps
        let closedWalls = morphClose(mask: wallMask, width: gridW, height: gridH)

        // Extract crisp horizontal & vertical architectural wall segments
        var walls = extractAxisAlignedWalls(
            wallMask: closedWalls,
            width: gridW,
            height: gridH,
            gridMinX: gridMinX,
            gridMinZ: gridMinZ,
            cellSize: cellSize,
            mode: mode
        )

        // Tighter outer bounds derived from occupied cells
        var tightlyMinX = maxRX, tightlyMaxX = minRX
        var tightlyMinZ = maxRZ, tightlyMaxZ = minRZ
        var occCount = 0
        for iz in 0..<gridH {
            for ix in 0..<gridW where occMask[iz * gridW + ix] {
                occCount += 1
                let wx = gridMinX + (Float(ix) + 0.5) * cellSize
                let wz = gridMinZ + (Float(iz) + 0.5) * cellSize
                tightlyMinX = min(tightlyMinX, wx)
                tightlyMaxX = max(tightlyMaxX, wx)
                tightlyMinZ = min(tightlyMinZ, wz)
                tightlyMaxZ = max(tightlyMaxZ, wz)
            }
        }

        let widthMeters = max(0.01, tightlyMaxX - tightlyMinX)
        let depthMeters = max(0.01, tightlyMaxZ - tightlyMinZ)
        let areaSqMeters = Float(occCount) * cellSize * cellSize

        if walls.isEmpty {
            walls = [
                WallSegment(id: "w0", x1: tightlyMinX, y1: tightlyMinZ, x2: tightlyMaxX, y2: tightlyMinZ, thickness: 0.12),
                WallSegment(id: "w1", x1: tightlyMaxX, y1: tightlyMinZ, x2: tightlyMaxX, y2: tightlyMaxZ, thickness: 0.12),
                WallSegment(id: "w2", x1: tightlyMaxX, y1: tightlyMaxZ, x2: tightlyMinX, y2: tightlyMaxZ, thickness: 0.12),
                WallSegment(id: "w3", x1: tightlyMinX, y1: tightlyMaxZ, x2: tightlyMinX, y2: tightlyMinZ, thickness: 0.12)
            ]
        }

        // 4. Render colored top-down orthographic underlay & Home screen thumbnail
        renderOrthoUnderlay(
            mesh: mesh,
            rotX: rotX,
            rotZ: rotZ,
            floorY: floorY,
            ceilingClip: (mode == .object) ? 1e9 : (floorY + 2.15),
            minX: tightlyMinX - ((mode == .object) ? 0.03 : 0.10),
            maxX: tightlyMaxX + ((mode == .object) ? 0.03 : 0.10),
            minZ: tightlyMinZ - ((mode == .object) ? 0.03 : 0.10),
            maxZ: tightlyMaxZ + ((mode == .object) ? 0.03 : 0.10),
            underlayURL: outputDirectory.appendingPathComponent(underlayName),
            thumbnailURL: outputDirectory.appendingPathComponent(thumbName)
        )

        // 5. Transform trajectory and keyframe camera pins into rotated floor plan space
        let path: [TrajectoryPoint] = trajectoryWorld.map { wp in
            let (px, py) = rotateXZ(wp.x, wp.z)
            return TrajectoryPoint(worldX: wp.x, worldY: wp.y, worldZ: wp.z, planX: px, planY: py)
        }

        let pins: [PhotoPin] = keyframes.enumerated().map { idx, kf in
            let camPos = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)
            // ARKit camera looks along -Z column
            let fwdWorld = -SIMD3<Float>(kf.cameraTransform.columns.2.x, kf.cameraTransform.columns.2.y, kf.cameraTransform.columns.2.z)
            let (px, py) = rotateXZ(camPos.x, camPos.z)
            let (fx, fy) = rotateXZ(fwdWorld.x, fwdWorld.z)
            let yaw = atan2(fy, fx)
            return PhotoPin(
                id: kf.id,
                label: kf.label,
                subtitle: String(format: "Viewpoint %02d/%02d", idx + 1, keyframes.count),
                imageFilename: kf.imageFilename,
                planX: px,
                planY: py,
                yawRadians: yaw,
                worldX: camPos.x,
                worldY: camPos.y,
                worldZ: camPos.z
            )
        }

        let plan = CADFloorPlan(
            dominantRotationRad: domAngle,
            floorElevationY: floorY,
            minX: tightlyMinX,
            maxX: tightlyMaxX,
            minY: tightlyMinZ,
            maxY: tightlyMaxZ,
            widthMeters: widthMeters,
            depthMeters: depthMeters,
            areaSqMeters: areaSqMeters,
            orthoUnderlayFilename: underlayName,
            walls: walls,
            path: path,
            photoPins: pins
        )

        if let jsonData = try? JSONEncoder().encode(plan) {
            try? jsonData.write(to: outputDirectory.appendingPathComponent(jsonName))
        }
        writeSVG(plan: plan, to: outputDirectory.appendingPathComponent(svgName))
        writeDXF(plan: plan, to: outputDirectory.appendingPathComponent(dxfName))

        return Output(
            floorPlan: plan,
            heightMeters: heightMeters,
            floorPlanJSONFilename: jsonName,
            svgFilename: svgName,
            dxfFilename: dxfName,
            thumbnailFilename: thumbName
        )
    }

    private static func estimateFloorElevation(mesh: MeshData) -> Float {
        var ys: [Float] = []
        ys.reserveCapacity(mesh.positions.count / 4)
        for i in 0..<mesh.positions.count where mesh.normals[i].y > 0.65 {
            ys.append(mesh.positions[i].y)
        }
        if ys.isEmpty {
            ys = mesh.positions.map { $0.y }
        }
        ys.sort()
        guard !ys.isEmpty else { return 0 }
        // Histogram in 5 cm bins among lowest 45% of floor-normal points
        let minY = ys.first!
        let maxY = ys.last!
        let span = max(0.1, maxY - minY)
        let bins = max(1, min(120, Int(ceil(span / 0.05))))
        var counts = [Int](repeating: 0, count: bins)
        for y in ys {
            let b = min(bins - 1, max(0, Int((y - minY) / 0.05)))
            counts[b] += 1
        }
        let bestBin = counts.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        return minY + (Float(bestBin) + 0.5) * 0.05
    }

    private static func estimateDominantAngle(mesh: MeshData, floorY: Float) -> Float {
        let bins = 90 // 1-degree bins across [0, pi/2)
        var hist = [Float](repeating: 0, count: bins)
        var sumSin4 = [Float](repeating: 0, count: bins)
        var sumCos4 = [Float](repeating: 0, count: bins)
        let halfPi = Float.pi * 0.5

        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            let n = mesh.normals[i]
            guard abs(n.y) < 0.40 && p.y >= floorY + 0.25 && p.y <= floorY + 2.2 else { continue }
            var ang = atan2(n.z, n.x)
            while ang < 0 { ang += halfPi }
            while ang >= halfPi { ang -= halfPi }
            let bin = min(bins - 1, max(0, Int(ang / halfPi * Float(bins))))
            hist[bin] += 1.0
            sumSin4[bin] += sin(4.0 * ang)
            sumCos4[bin] += cos(4.0 * ang)
        }

        let bestBin = hist.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        guard hist[bestBin] > 0 else { return 0 }
        var refined = 0.25 * atan2(sumSin4[bestBin], sumCos4[bestBin])
        while refined < 0 { refined += halfPi }
        while refined >= halfPi { refined -= halfPi }
        if refined < 0.03 || abs(refined - halfPi) < 0.03 { return 0 }
        return refined
    }

    private static func morphClose(mask: [Bool], width: Int, height: Int) -> [Bool] {
        var dilated = [Bool](repeating: false, count: width * height)
        for y in 0..<height {
            for x in 0..<width where mask[y * width + x] {
                for dy in -1...1 {
                    let ny = y + dy
                    guard ny >= 0 && ny < height else { continue }
                    for dx in -1...1 {
                        let nx = x + dx
                        guard nx >= 0 && nx < width else { continue }
                        dilated[ny * width + nx] = true
                    }
                }
            }
        }
        var eroded = [Bool](repeating: false, count: width * height)
        for y in 1..<(height - 1) {
            for x in 1..<(width - 1) {
                var allTrue = true
                for dy in -1...1 {
                    for dx in -1...1 {
                        if !dilated[(y + dy) * width + (x + dx)] {
                            allTrue = false
                            break
                        }
                    }
                    if !allTrue { break }
                }
                eroded[y * width + x] = allTrue
            }
        }
        return eroded
    }

    private static func extractAxisAlignedWalls(
        wallMask: [Bool],
        width: Int,
        height: Int,
        gridMinX: Float,
        gridMinZ: Float,
        cellSize: Float,
        mode: ScanMode
    ) -> [WallSegment] {
        var rawSegments: [WallSegment] = []
        let minRunCells = (mode == .object) ? 6 : 8 // >= 32 cm wall length in room mode
        let maxGap = 3

        // Horizontal wall runs along X (with gap bridging)
        for z in 0..<height {
            var startX: Int? = nil
            var gapCount = 0
            var lastActiveX = 0
            for x in 0...width {
                let active = (x < width) && wallMask[z * width + x]
                if active {
                    if startX == nil { startX = x }
                    lastActiveX = x
                    gapCount = 0
                } else if let sx = startX {
                    gapCount += 1
                    if x == width || gapCount > maxGap {
                        if lastActiveX - sx + 1 >= minRunCells {
                            let wy = gridMinZ + (Float(z) + 0.5) * cellSize
                            let wx1 = gridMinX + Float(sx) * cellSize
                            let wx2 = gridMinX + Float(lastActiveX + 1) * cellSize
                            rawSegments.append(WallSegment(
                                id: "wh_\(rawSegments.count)",
                                x1: wx1, y1: wy, x2: wx2, y2: wy, thickness: 0.12
                            ))
                        }
                        startX = nil
                        gapCount = 0
                    }
                }
            }
        }

        // Vertical wall runs along Z (with gap bridging)
        for x in 0..<width {
            var startZ: Int? = nil
            var gapCount = 0
            var lastActiveZ = 0
            for z in 0...height {
                let active = (z < height) && wallMask[z * width + x]
                if active {
                    if startZ == nil { startZ = z }
                    lastActiveZ = z
                    gapCount = 0
                } else if let sz = startZ {
                    gapCount += 1
                    if z == height || gapCount > maxGap {
                        if lastActiveZ - sz + 1 >= minRunCells {
                            let wx = gridMinX + (Float(x) + 0.5) * cellSize
                            let wy1 = gridMinZ + Float(sz) * cellSize
                            let wy2 = gridMinZ + Float(lastActiveZ + 1) * cellSize
                            rawSegments.append(WallSegment(
                                id: "wv_\(rawSegments.count)",
                                x1: wx, y1: wy1, x2: wx, y2: wy2, thickness: 0.12
                            ))
                        }
                        startZ = nil
                        gapCount = 0
                    }
                }
            }
        }

        // 1. Suppress closely-parallel duplicate strips within 0.18 m
        var deduped: [WallSegment] = []
        for seg in rawSegments.sorted(by: { $0.lengthMeters > $1.lengthMeters }) {
            let isHoriz = abs(seg.y1 - seg.y2) < 1e-4
            var redundant = false
            for k in deduped {
                let kHoriz = abs(k.y1 - k.y2) < 1e-4
                guard isHoriz == kHoriz else { continue }
                if isHoriz {
                    if abs(seg.y1 - k.y1) < 0.18 {
                        let overlap = min(max(seg.x1, seg.x2), max(k.x1, k.x2)) - max(min(seg.x1, seg.x2), min(k.x1, k.x2))
                        if overlap > 0.35 * seg.lengthMeters { redundant = true; break }
                    }
                } else {
                    if abs(seg.x1 - k.x1) < 0.18 {
                        let overlap = min(max(seg.y1, seg.y2), max(k.y1, k.y2)) - max(min(seg.y1, seg.y2), min(k.y1, k.y2))
                        if overlap > 0.35 * seg.lengthMeters { redundant = true; break }
                    }
                }
            }
            if !redundant {
                deduped.append(seg)
            }
        }

        // 2. Merge collinear segments within 0.14 m laterally and <= 0.32 m gap
        var horiz = deduped.filter { abs($0.y1 - $0.y2) < 1e-4 }
        var vert = deduped.filter { abs($0.x1 - $0.x2) < 1e-4 }

        func mergeHoriz(_ list: [WallSegment]) -> [WallSegment] {
            var res = list.sorted { min($0.x1, $0.x2) < min($1.x1, $1.x2) }
            var changed = true
            while changed {
                changed = false
                outer: for i in 0..<res.count {
                    for j in (i + 1)..<res.count {
                        let a = res[i], b = res[j]
                        guard abs(a.y1 - b.y1) <= 0.14 else { continue }
                        let a0 = min(a.x1, a.x2), a1 = max(a.x1, a.x2)
                        let b0 = min(b.x1, b.x2), b1 = max(b.x1, b.x2)
                        let gap = max(b0 - a1, a0 - b1)
                        if gap <= 0.32 {
                            let avgY = (a.y1 * a.lengthMeters + b.y1 * b.lengthMeters) / max(1e-4, a.lengthMeters + b.lengthMeters)
                            res[i] = WallSegment(id: a.id, x1: min(a0, b0), y1: avgY, x2: max(a1, b1), y2: avgY, thickness: 0.12)
                            res.remove(at: j)
                            changed = true
                            break outer
                        }
                    }
                }
            }
            return res
        }

        func mergeVert(_ list: [WallSegment]) -> [WallSegment] {
            var res = list.sorted { min($0.y1, $0.y2) < min($1.y1, $1.y2) }
            var changed = true
            while changed {
                changed = false
                outer: for i in 0..<res.count {
                    for j in (i + 1)..<res.count {
                        let a = res[i], b = res[j]
                        guard abs(a.x1 - b.x1) <= 0.14 else { continue }
                        let a0 = min(a.y1, a.y2), a1 = max(a.y1, a.y2)
                        let b0 = min(b.y1, b.y2), b1 = max(b.y1, b.y2)
                        let gap = max(b0 - a1, a0 - b1)
                        if gap <= 0.32 {
                            let avgX = (a.x1 * a.lengthMeters + b.x1 * b.lengthMeters) / max(1e-4, a.lengthMeters + b.lengthMeters)
                            res[i] = WallSegment(id: a.id, x1: avgX, y1: min(a0, b0), x2: avgX, y2: max(a1, b1), thickness: 0.12)
                            res.remove(at: j)
                            changed = true
                            break outer
                        }
                    }
                }
            }
            return res
        }

        horiz = mergeHoriz(horiz)
        vert = mergeVert(vert)

        // 3. Snap endpoints to nearby orthogonal walls for crisp architectural corners
        let cornerSnap: Float = (mode == .object) ? 0.04 : 0.18
        for i in 0..<horiz.count {
            var h = horiz[i]
            var x0 = min(h.x1, h.x2), x1 = max(h.x1, h.x2)
            for v in vert {
                let vy0 = min(v.y1, v.y2) - cornerSnap
                let vy1 = max(v.y1, v.y2) + cornerSnap
                guard h.y1 >= vy0 && h.y1 <= vy1 else { continue }
                if abs(x0 - v.x1) <= cornerSnap { x0 = v.x1 }
                if abs(x1 - v.x1) <= cornerSnap { x1 = v.x1 }
            }
            horiz[i] = WallSegment(id: h.id, x1: x0, y1: h.y1, x2: x1, y2: h.y1, thickness: 0.12)
        }
        for i in 0..<vert.count {
            var v = vert[i]
            var y0 = min(v.y1, v.y2), y1 = max(v.y1, v.y2)
            for h in horiz {
                let hx0 = min(h.x1, h.x2) - cornerSnap
                let hx1 = max(h.x1, h.x2) + cornerSnap
                guard v.x1 >= hx0 && v.x1 <= hx1 else { continue }
                if abs(y0 - h.y1) <= cornerSnap { y0 = h.y1 }
                if abs(y1 - h.y1) <= cornerSnap { y1 = h.y1 }
            }
            vert[i] = WallSegment(id: v.id, x1: v.x1, y1: y0, x2: v.x1, y2: y1, thickness: 0.12)
        }

        let minKeep: Float = (mode == .object) ? 0.12 : 0.48
        return (horiz + vert).filter { $0.lengthMeters >= minKeep }
    }

    private static func renderOrthoUnderlay(
        mesh: MeshData,
        rotX: [Float],
        rotZ: [Float],
        floorY: Float,
        ceilingClip: Float,
        minX: Float,
        maxX: Float,
        minZ: Float,
        maxZ: Float,
        underlayURL: URL,
        thumbnailURL: URL
    ) {
        let imgW = 1024
        let imgH = 1024
        let spanX = max(0.08, maxX - minX)
        let spanZ = max(0.08, maxZ - minZ)
        let scale = Float(imgW - 32) / max(spanX, spanZ)
        let offX = (Float(imgW) - spanX * scale) * 0.5
        let offZ = (Float(imgH) - spanZ * scale) * 0.5

        var underlayRGBA = [UInt8](repeating: 0, count: imgW * imgH * 4) // transparent outside scan
        var thumbRGBA = [UInt8](repeating: 0, count: imgW * imgH * 4)
        for i in 0..<(imgW * imgH) {
            thumbRGBA[i * 4 + 0] = 20
            thumbRGBA[i * 4 + 1] = 24
            thumbRGBA[i * 4 + 2] = 31
            thumbRGBA[i * 4 + 3] = 255
        }

        var bestY = [Float](repeating: -1e9, count: imgW * imgH)
        let splatRadius = max(3, min(8, Int(ceil(0.032 * scale))))

        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            if p.y > ceilingClip { continue } // Cut off ceiling so interior floor & furniture remain clearly visible!
            let ix = Int((offX + (rotX[i] - minX) * scale).rounded())
            let iz = Int((offZ + (rotZ[i] - minZ) * scale).rounded())
            guard ix >= splatRadius && ix < imgW - splatRadius && iz >= splatRadius && iz < imgH - splatRadius else { continue }

            let c = mesh.colors[i]
            let r = UInt8(min(255, max(0, Int((c.x * 255.0).rounded()))))
            let g = UInt8(min(255, max(0, Int((c.y * 255.0).rounded()))))
            let b = UInt8(min(255, max(0, Int((c.z * 255.0).rounded()))))

            for dy in -splatRadius...splatRadius {
                for dx in -splatRadius...splatRadius where (dx * dx + dy * dy) <= splatRadius * splatRadius {
                    let pIdx = (iz + dy) * imgW + (ix + dx)
                    if p.y > bestY[pIdx] {
                        bestY[pIdx] = p.y
                        underlayRGBA[pIdx * 4 + 0] = r
                        underlayRGBA[pIdx * 4 + 1] = g
                        underlayRGBA[pIdx * 4 + 2] = b
                        underlayRGBA[pIdx * 4 + 3] = 195
                        thumbRGBA[pIdx * 4 + 0] = r
                        thumbRGBA[pIdx * 4 + 1] = g
                        thumbRGBA[pIdx * 4 + 2] = b
                        thumbRGBA[pIdx * 4 + 3] = 255
                    }
                }
            }
        }

        _ = MeshPostProcessor.savePNG(rgba: underlayRGBA, width: imgW, height: imgH, to: underlayURL)
        _ = MeshPostProcessor.saveJPEG(rgba: thumbRGBA, width: imgW, height: imgH, to: thumbnailURL)
    }

    static func writeSVG(plan: CADFloorPlan, to url: URL) {
        let pxPerMeter: Float = 85.0
        let pad: Float = 75.0
        let padBottom: Float = 115.0
        let wPx = max(360.0, plan.widthMeters * pxPerMeter + pad * 2)
        let hPx = max(380.0, plan.depthMeters * pxPerMeter + pad + padBottom)

        func tx(_ x: Float) -> Float { pad + (x - plan.minX) * pxPerMeter }
        func ty(_ y: Float) -> Float { pad + (y - plan.minY) * pxPerMeter }

        var svg = """
        <svg xmlns="http://www.w3.org/2000/svg" width="\(Int(wPx))" height="\(Int(hPx))" viewBox="0 0 \(Int(wPx)) \(Int(hPx))">
          <rect width="100%" height="100%" fill="#F6F4EF"/>
          <g stroke="#E4E0D8" stroke-width="1">
        """
        let gridStep: Float = 0.5
        var gx = floor(plan.minX / gridStep) * gridStep
        while gx <= plan.maxX + gridStep {
            let px = tx(gx)
            svg += String(format: "    <line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\"/>\n", px, ty(plan.minY) - 16, px, ty(plan.maxY) + 16)
            gx += gridStep
        }
        var gy = floor(plan.minY / gridStep) * gridStep
        while gy <= plan.maxY + gridStep {
            let py = ty(gy)
            svg += String(format: "    <line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\"/>\n", tx(plan.minX) - 16, py, tx(plan.maxX) + 16, py)
            gy += gridStep
        }
        svg += "  </g>\n  <g stroke=\"#1A222E\" stroke-width=\"7\" stroke-linecap=\"square\">\n"
        for w in plan.walls {
            svg += String(format: "    <line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\"/>\n",
                          tx(w.x1), ty(w.y1), tx(w.x2), ty(w.y2))
        }
        svg += "  </g>\n  <g fill=\"#3A4658\" font-family=\"Helvetica, sans-serif\" font-size=\"11\" font-weight=\"600\">\n"
        for w in plan.walls where w.lengthMeters >= 0.70 {
            let mx = (tx(w.x1) + tx(w.x2)) * 0.5
            let my = (ty(w.y1) + ty(w.y2)) * 0.5 - 6
            svg += String(format: "    <text x=\"%.1f\" y=\"%.1f\" text-anchor=\"middle\">%.2fm</text>\n", mx, my, w.lengthMeters)
        }
        svg += "  </g>\n"

        // Metric dimension lines
        let x0 = tx(plan.minX), x1 = tx(plan.maxX)
        let y0 = ty(plan.minY), y1 = ty(plan.maxY)
        let dimY = y1 + 36
        let dimX = x0 - 36
        svg += String(format: """
          <g stroke="#C62828" stroke-width="1.8" fill="#C62828" font-family="Helvetica, sans-serif" font-size="14" font-weight="600">
            <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>
            <text x="%.1f" y="%.1f" text-anchor="middle">%.2f m</text>
            <line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f"/>
            <text x="%.1f" y="%.1f" text-anchor="middle" transform="rotate(-90 %.1f %.1f)">%.2f m</text>
            <text x="%.1f" y="%.1f" text-anchor="middle" fill="#1C2430">Area: %.1f m²</text>
          </g>
        </svg>
        """,
        x0, dimY, x1, dimY,
        (x0 + x1) * 0.5, dimY + 20, plan.widthMeters,
        dimX, y0, dimX, y1,
        dimX - 16, (y0 + y1) * 0.5, dimX - 16, (y0 + y1) * 0.5, plan.depthMeters,
        (x0 + x1) * 0.5, (y0 + y1) * 0.5, plan.areaSqMeters)

        try? svg.write(to: url, atomically: true, encoding: .utf8)
    }

    static func writeDXF(plan: CADFloorPlan, to url: URL) {
        var dxf = """
        0
        SECTION
        2
        HEADER
        9
        $INSUNITS
        70
        6
        0
        ENDSEC
        0
        SECTION
        2
        ENTITIES

        """
        for w in plan.walls {
            dxf += String(format: """
            0
            LINE
            8
            WALLS
            10
            %.4f
            20
            %.4f
            30
            0.0
            11
            %.4f
            21
            %.4f
            31
            0.0

            """, w.x1, w.y1, w.x2, w.y2)
        }
        if plan.path.count >= 2 {
            for i in 0..<(plan.path.count - 1) {
                let a = plan.path[i]
                let b = plan.path[i + 1]
                dxf += String(format: """
                0
                LINE
                8
                CAMERA_PATH
                10
                %.4f
                20
                %.4f
                30
                0.0
                11
                %.4f
                21
                %.4f
                31
                0.0

                """, a.planX, a.planY, b.planX, b.planY)
            }
        }
        dxf += """
        0
        ENDSEC
        0
        EOF
        """
        try? dxf.write(to: url, atomically: true, encoding: .utf8)
    }
}
