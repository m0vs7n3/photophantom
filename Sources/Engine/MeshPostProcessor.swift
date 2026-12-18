import Foundation
import CoreGraphics
import ImageIO
import SceneKit
import UniformTypeIdentifiers
import simd
#if canImport(UIKit)
import UIKit
private typealias PlatformColor = UIColor
#else
import AppKit
private typealias PlatformColor = NSColor
#endif

/// Quantized vertex spatial key for welding seam vertices across TSDF brick boundaries.
private struct VertexSpatialKey: Hashable {
    let qx: Int32
    let qy: Int32
    let qz: Int32

    init(_ p: SIMD3<Float>, scale: Float = 1000.0) {
        self.qx = Int32((p.x * scale).rounded())
        self.qy = Int32((p.y * scale).rounded())
        self.qz = Int32((p.z * scale).rounded())
    }
}

/// On-device mesh refinement, floater pruning, Taubin smoothing, multi-view HD photo UV projection,
/// and multi-format export (PLY, OBJ, full-color texture-mapped USDZ).
enum MeshPostProcessor {
    struct Output {
        let mesh: MeshData
        let plyFilename: String
        let objFilename: String
        let usdzFilename: String
    }

    static func processAndExport(
        volume: TSDFVolume,
        keyframes: [CapturedKeyframe],
        mode: ScanMode = .room,
        planarSnapStrength: Float = 0.72,
        outputDirectory: URL,
        progressHandler: ((String, Double) -> Void)? = nil
    ) -> Output {
        try? FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        progressHandler?("Extracting volumetric isosurface...", 0.15)
        var welded = extractAndWeldFullMesh(volume: volume, minWeight: 0.45)

        if !welded.isEmpty {
            progressHandler?("Pruning disconnected floaters...", 0.35)
            welded = pruneSmallComponents(mesh: welded, minTriangles: mode.minPruneTriangles)

            progressHandler?("Refining surface geometry...", 0.52)
            welded = taubinSmooth(mesh: welded, passes: 3, lambda: 0.42, mu: -0.43)
            recomputeSmoothNormals(mesh: &welded)

            if mode == .room && planarSnapStrength > 0.05 {
                progressHandler?("Snapping architectural floor & wall planes...", 0.60)
                snapArchitecturalPlanes(mesh: &welded, alpha: planarSnapStrength)
                recomputeSmoothNormals(mesh: &welded)
            }

            if !keyframes.isEmpty {
                progressHandler?("Sharpening surface colors...", 0.68)
                sharpenColorsWithKeyframes(mesh: &welded, keyframes: keyframes)
            }
        }

        progressHandler?("Projecting HD multi-view textures & exporting USDZ...", 0.78)
        let plyName = "mesh.ply"
        let objName = "mesh.obj"
        let usdzName = "model.usdz"

        writePLY(mesh: welded, to: outputDirectory.appendingPathComponent(plyName))
        writeVertexColorOBJ(mesh: welded, to: outputDirectory.appendingPathComponent(objName))
        exportHDTexturedUSDZ(
            mesh: welded,
            keyframes: keyframes,
            voxelSize: volume.voxelSize,
            outputDirectory: outputDirectory,
            usdzFilename: usdzName
        )

        return Output(
            mesh: welded,
            plyFilename: plyName,
            objFilename: objName,
            usdzFilename: usdzName
        )
    }

    /// Extracts triangles from every TSDF brick and welds boundary vertices within 1 mm.
    static func extractAndWeldFullMesh(volume: TSDFVolume, minWeight: Float) -> MeshData {
        var posAccum: [SIMD3<Float>] = []
        var colAccum: [SIMD4<Float>] = []
        var counts: [Int] = []
        var keyToIdx: [VertexSpatialKey: UInt32] = [:]
        var indices: [UInt32] = []

        for key in volume.blocks.keys {
            let blockMesh = MarchingCubes.extractBlockMesh(blockKey: key, volume: volume, minWeight: minWeight)
            guard !blockMesh.isEmpty else { continue }

            var localToGlobal = [UInt32](repeating: 0, count: blockMesh.positions.count)
            for i in 0..<blockMesh.positions.count {
                let p = blockMesh.positions[i]
                let c = blockMesh.colors[i]
                let sk = VertexSpatialKey(p)
                if let existing = keyToIdx[sk] {
                    localToGlobal[i] = existing
                    let idx = Int(existing)
                    posAccum[idx] += p
                    colAccum[idx] += c
                    counts[idx] += 1
                } else {
                    let newIdx = UInt32(posAccum.count)
                    keyToIdx[sk] = newIdx
                    posAccum.append(p)
                    colAccum.append(c)
                    counts.append(1)
                    localToGlobal[i] = newIdx
                }
            }

            var t = 0
            while t + 2 < blockMesh.indices.count {
                let i0 = localToGlobal[Int(blockMesh.indices[t])]
                let i1 = localToGlobal[Int(blockMesh.indices[t + 1])]
                let i2 = localToGlobal[Int(blockMesh.indices[t + 2])]
                t += 3
                if i0 != i1 && i1 != i2 && i0 != i2 {
                    indices.append(i0)
                    indices.append(i1)
                    indices.append(i2)
                }
            }
        }

        var out = MeshData()
        out.positions.reserveCapacity(posAccum.count)
        out.colors.reserveCapacity(posAccum.count)
        out.normals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: posAccum.count)
        out.indices = indices

        for i in 0..<posAccum.count {
            let inv = 1.0 / Float(max(counts[i], 1))
            out.positions.append(posAccum[i] * inv)
            var col = colAccum[i] * inv
            col.w = 1.0
            out.colors.append(col)
        }

        recomputeSmoothNormals(mesh: &out)
        return out
    }

    /// Removes tiny floating triangle islands below minTriangles via connected-component BFS.
    static func pruneSmallComponents(mesh: MeshData, minTriangles: Int) -> MeshData {
        let triCount = mesh.triangleCount
        guard triCount > minTriangles else { return mesh }
        let vCount = mesh.positions.count

        var vertToTris = [[Int]](repeating: [], count: vCount)
        for t in 0..<triCount {
            vertToTris[Int(mesh.indices[t * 3 + 0])].append(t)
            vertToTris[Int(mesh.indices[t * 3 + 1])].append(t)
            vertToTris[Int(mesh.indices[t * 3 + 2])].append(t)
        }

        var visited = [Bool](repeating: false, count: triCount)
        var keepTri = [Bool](repeating: false, count: triCount)
        var components: [[Int]] = []
        var largestComponent: [Int] = []

        for startT in 0..<triCount where !visited[startT] {
            var comp: [Int] = [startT]
            visited[startT] = true
            var head = 0
            while head < comp.count {
                let cur = comp[head]
                head += 1
                for k in 0..<3 {
                    let v = Int(mesh.indices[cur * 3 + k])
                    for nbT in vertToTris[v] where !visited[nbT] {
                        visited[nbT] = true
                        comp.append(nbT)
                    }
                }
            }
            if comp.count > largestComponent.count {
                largestComponent = comp
            }
            components.append(comp)
        }

        let effectiveMin = (minTriangles >= 350) ? max(minTriangles, largestComponent.count / 45) : minTriangles
        var anyKept = false
        for comp in components where comp.count >= effectiveMin {
            anyKept = true
            for t in comp { keepTri[t] = true }
        }
        if !anyKept {
            for t in largestComponent { keepTri[t] = true }
        }

        var remap = [Int](repeating: -1, count: vCount)
        var out = MeshData()
        for t in 0..<triCount where keepTri[t] {
            for k in 0..<3 {
                let oldV = Int(mesh.indices[t * 3 + k])
                let newV: Int
                if remap[oldV] >= 0 {
                    newV = remap[oldV]
                } else {
                    newV = out.positions.count
                    remap[oldV] = newV
                    out.positions.append(mesh.positions[oldV])
                    out.normals.append(mesh.normals[oldV])
                    out.colors.append(mesh.colors[oldV])
                }
                out.indices.append(UInt32(newV))
            }
        }
        return out
    }

    /// Volume-preserving Taubin (lambda / mu) smoothing to soften voxel quantization stair-steps cleanly.
    static func taubinSmooth(mesh: MeshData, passes: Int, lambda: Float, mu: Float) -> MeshData {
        var cur = mesh
        let vCount = cur.positions.count
        guard vCount > 0 && !cur.indices.isEmpty else { return cur }

        var neighbors = [Set<Int>](repeating: [], count: vCount)
        let triCount = cur.triangleCount
        for t in 0..<triCount {
            let a = Int(cur.indices[t * 3 + 0])
            let b = Int(cur.indices[t * 3 + 1])
            let c = Int(cur.indices[t * 3 + 2])
            neighbors[a].insert(b); neighbors[a].insert(c)
            neighbors[b].insert(a); neighbors[b].insert(c)
            neighbors[c].insert(a); neighbors[c].insert(b)
        }

        var scratch = cur.positions
        func laplacianStep(factor: Float) {
            for v in 0..<vCount {
                let nbs = neighbors[v]
                guard !nbs.isEmpty else {
                    scratch[v] = cur.positions[v]
                    continue
                }
                var avg = SIMD3<Float>.zero
                for nb in nbs { avg += cur.positions[nb] }
                avg /= Float(nbs.count)
                scratch[v] = cur.positions[v] + factor * (avg - cur.positions[v])
            }
            cur.positions = scratch
        }

        for _ in 0..<passes {
            laplacianStep(factor: lambda)
            laplacianStep(factor: mu)
        }
        return cur
    }

    /// Detects dominant horizontal floor and vertical wall planes via multi-plane RANSAC and softly snaps
    /// architectural inliers onto planar surfaces while leaving furniture/objects untouched.
    static func snapArchitecturalPlanes(mesh: inout MeshData, alpha: Float = 0.72) {
        let snapAlpha = max(0.0, min(0.95, alpha))
        let vCount = mesh.positions.count
        guard vCount > 200 else { return }

        // 1. Detect dominant horizontal floor Y via 4 cm histogram among upward-facing vertices
        var floorYs: [Float] = []
        floorYs.reserveCapacity(vCount / 4)
        for i in 0..<vCount where mesh.normals[i].y > 0.72 {
            floorYs.append(mesh.positions[i].y)
        }
        var floorY: Float = 0
        if floorYs.count >= 60 {
            floorYs.sort()
            let minY = floorYs.first!
            let maxY = floorYs.last!
            let bins = max(1, min(160, Int(ceil((maxY - minY) / 0.04))))
            var counts = [Int](repeating: 0, count: bins)
            for y in floorYs {
                let b = min(bins - 1, max(0, Int((y - minY) / 0.04)))
                counts[b] += 1
            }
            let bestBin = counts.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
            let estFloorY = minY + (Float(bestBin) + 0.5) * 0.04
            var sumY: Float = 0
            var cntY = 0
            for y in floorYs where abs(y - estFloorY) < 0.045 {
                sumY += y
                cntY += 1
            }
            if cntY >= 50 {
                floorY = sumY / Float(cntY)
                for i in 0..<vCount where mesh.normals[i].y > 0.72 && abs(mesh.positions[i].y - floorY) < 0.040 {
                    mesh.positions[i].y = (1.0 - snapAlpha) * mesh.positions[i].y + snapAlpha * floorY
                }
            }
        } else if let minP = mesh.positions.min(by: { $0.y < $1.y }) {
            floorY = minP.y
        }

        // 2. Detect up to 8 dominant vertical walls and flatten minor monocular wave distortion
        var remaining: [Int] = []
        remaining.reserveCapacity(vCount / 2)
        for i in 0..<vCount {
            let p = mesh.positions[i]
            let n = mesh.normals[i]
            if abs(n.y) < 0.35 && p.y >= floorY + 0.18 && p.y <= floorY + 2.40 {
                remaining.append(i)
            }
        }
        let minPlaneInliers = max(100, remaining.count / 20)
        for _ in 0..<8 {
            guard remaining.count >= minPlaneInliers else { break }
            let strideStep = max(1, remaining.count / 96)
            var bestInliers: [Int] = []
            var bestNormal = SIMD2<Float>(1, 0)
            var bestDist: Float = 0

            for sIdx in stride(from: 0, to: remaining.count, by: strideStep) {
                let seedIdx = remaining[sIdx]
                let n3 = mesh.normals[seedIdx]
                let hLen = hypot(n3.x, n3.z)
                guard hLen > 0.2 else { continue }
                let nh = SIMD2<Float>(n3.x / hLen, n3.z / hLen)
                let p3 = mesh.positions[seedIdx]
                let d0 = nh.x * p3.x + nh.y * p3.z

                var inliers: [Int] = []
                inliers.reserveCapacity(remaining.count / 4)
                for (posIdx, vIdx) in remaining.enumerated() {
                    let nv = mesh.normals[vIdx]
                    let nvh = SIMD2<Float>(nv.x, nv.z)
                    let nvLen = simd_length(nvh)
                    guard nvLen > 0.2 && simd_dot(nh, nvh / nvLen) > 0.94 else { continue }
                    let pv = mesh.positions[vIdx]
                    let dist = abs(nh.x * pv.x + nh.y * pv.z - d0)
                    if dist < 0.040 {
                        inliers.append(posIdx)
                    }
                }
                if inliers.count > bestInliers.count {
                    bestInliers = inliers
                    bestNormal = nh
                    bestDist = d0
                }
            }

            guard bestInliers.count >= minPlaneInliers else { break }

            // Fit exact 2D line via covariance of (x, z) inliers
            var meanX = 0.0, meanZ = 0.0
            for posIdx in bestInliers {
                let p = mesh.positions[remaining[posIdx]]
                meanX += Double(p.x); meanZ += Double(p.z)
            }
            meanX /= Double(bestInliers.count)
            meanZ /= Double(bestInliers.count)
            var cxx = 0.0, cxz = 0.0, czz = 0.0
            for posIdx in bestInliers {
                let p = mesh.positions[remaining[posIdx]]
                let dx = Double(p.x) - meanX
                let dz = Double(p.z) - meanZ
                cxx += dx * dx; cxz += dx * dz; czz += dz * dz
            }
            // Smallest eigenvector of 2x2 covariance matrix gives exact line normal
            let trace = cxx + czz
            let det = cxx * czz - cxz * cxz
            let disc = sqrt(max(0.0, trace * trace * 0.25 - det))
            let lambdaMin = trace * 0.5 - disc
            var fnx = cxz
            var fnz = lambdaMin - cxx
            let flen = hypot(fnx, fnz)
            if flen > 1e-8 {
                fnx /= flen; fnz /= flen
                var nh = SIMD2<Float>(Float(fnx), Float(fnz))
                if simd_dot(nh, bestNormal) < 0 { nh = -nh }
                let dFit = nh.x * Float(meanX) + nh.y * Float(meanZ)
                bestNormal = nh
                bestDist = dFit
            }

            // Gently snap wall inliers onto fitted plane
            for posIdx in bestInliers {
                let vIdx = remaining[posIdx]
                let p = mesh.positions[vIdx]
                let signedD = bestNormal.x * p.x + bestNormal.y * p.z - bestDist
                mesh.positions[vIdx].x -= snapAlpha * signedD * bestNormal.x
                mesh.positions[vIdx].z -= snapAlpha * signedD * bestNormal.y
            }

            // Remove used vertices from remaining pool
            var removeMask = [Bool](repeating: false, count: remaining.count)
            for posIdx in bestInliers { removeMask[posIdx] = true }
            remaining = remaining.enumerated().compactMap { removeMask[$0.offset] ? nil : $0.element }
        }
    }

    static func recomputeSmoothNormals(mesh: inout MeshData) {
        let vCount = mesh.positions.count
        guard vCount > 0 else { return }
        var accum = [SIMD3<Float>](repeating: .zero, count: vCount)

        let triCount = mesh.triangleCount
        for t in 0..<triCount {
            let i0 = Int(mesh.indices[t * 3 + 0])
            let i1 = Int(mesh.indices[t * 3 + 1])
            let i2 = Int(mesh.indices[t * 3 + 2])
            let p0 = mesh.positions[i0]
            let p1 = mesh.positions[i1]
            let p2 = mesh.positions[i2]
            let cross = simd_cross(p1 - p0, p2 - p0)
            accum[i0] += cross
            accum[i1] += cross
            accum[i2] += cross
        }

        mesh.normals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: vCount)
        for v in 0..<vCount {
            let len = simd_length(accum[v])
            if len > 1e-6 {
                mesh.normals[v] = accum[v] / len
            }
        }
    }

    /// Projects vertices into sharp captured keyframes to enhance vertex color detail (used by PLY/OBJ & fallback triangles).
    static func sharpenColorsWithKeyframes(mesh: inout MeshData, keyframes: [CapturedKeyframe]) {
        guard !keyframes.isEmpty && !mesh.positions.isEmpty else { return }

        struct KFProj {
            let worldToCam: simd_float4x4
            let camPos: SIMD3<Float>
            let fx: Float
            let fy: Float
            let cx: Float
            let cy: Float
            let width: Int
            let height: Int
            let rgb: [UInt8]
        }

        let kfs: [KFProj] = keyframes.compactMap { kf in
            guard !kf.previewRGB.isEmpty else { return nil }
            let sx = Float(kf.previewWidth) / Float(max(kf.rawWidth, 1))
            let sy = Float(kf.previewHeight) / Float(max(kf.rawHeight, 1))
            return KFProj(
                worldToCam: simd_inverse(kf.cameraTransform),
                camPos: SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z),
                fx: kf.intrinsics.columns.0.x * sx,
                fy: kf.intrinsics.columns.1.y * sy,
                cx: kf.intrinsics.columns.2.x * sx,
                cy: kf.intrinsics.columns.2.y * sy,
                width: kf.previewWidth,
                height: kf.previewHeight,
                rgb: kf.previewRGB
            )
        }
        guard !kfs.isEmpty else { return }

        let inv255: Float = 1.0 / 255.0
        for v in 0..<mesh.positions.count {
            let pw = mesh.positions[v]
            let nw = mesh.normals[v]

            var bestScore: Float = -1e9
            var bestRGB = SIMD3<Float>(mesh.colors[v].x, mesh.colors[v].y, mesh.colors[v].z)

            for kf in kfs {
                let toCam = kf.camPos - pw
                let dist = simd_length(toCam)
                guard dist > 0.12 && dist < 4.5 else { continue }
                let facing = simd_dot(nw, toCam / dist)
                guard facing > 0.25 else { continue }

                let pc = kf.worldToCam * SIMD4<Float>(pw, 1.0)
                let z = -pc.z
                guard z > 0.12 else { continue }

                let u = kf.fx * (pc.x / z) + kf.cx
                let pv = kf.fy * (-pc.y / z) + kf.cy
                guard u >= 2 && u <= Float(kf.width - 3) && pv >= 2 && pv <= Float(kf.height - 3) else { continue }

                let cxNorm = abs(u / Float(kf.width) - 0.5) + abs(pv / Float(kf.height) - 0.5)
                let score = facing * 2.0 - cxNorm - 0.15 * dist
                if score > bestScore {
                    bestScore = score
                    let ui = Int(u.rounded())
                    let vi = Int(pv.rounded())
                    let base = (vi * kf.width + ui) * 3
                    bestRGB = SIMD3<Float>(
                        Float(kf.rgb[base]) * inv255,
                        Float(kf.rgb[base + 1]) * inv255,
                        Float(kf.rgb[base + 2]) * inv255
                    )
                }
            }

            if bestScore > -1e8 {
                let old = SIMD3<Float>(mesh.colors[v].x, mesh.colors[v].y, mesh.colors[v].z)
                let blended = 0.65 * bestRGB + 0.35 * old
                mesh.colors[v] = SIMD4<Float>(blended.x, blended.y, blended.z, 1.0)
            }
        }
    }

    // MARK: - HD Multi-View Photo Texture Mapping -> USDZ

    /// Projects HD keyframe photos onto visible unoccluded mesh triangles using a software Z-buffer,
    /// producing a multi-material photo-textured USDZ model alongside a vertex-color fallback atlas for unseen faces.
    static func exportHDTexturedUSDZ(
        mesh: MeshData,
        keyframes: [CapturedKeyframe],
        voxelSize: Float,
        outputDirectory: URL,
        usdzFilename: String
    ) {
        let usdzURL = outputDirectory.appendingPathComponent(usdzFilename)
        guard !mesh.isEmpty else { return }

        struct KeyframeTarget {
            let cgImage: CGImage
            let worldToCam: simd_float4x4
            let camPos: SIMD3<Float>
            let fxNorm: Float   // fx / rawWidth
            let fyNorm: Float   // fy / rawHeight
            let cxNorm: Float   // cx / rawWidth
            let cyNorm: Float   // cy / rawHeight
            let zBuf: [Float]   // zW x zH visibility depth buffer
        }

        let zW = 640
        let zH = 480
        let triCount = mesh.triangleCount
        let maxOcclusionSlack = max(0.035, 2.8 * voxelSize)

        var targets: [KeyframeTarget] = []
        for kf in keyframes.prefix(36) {
            let rawURL = outputDirectory.appendingPathComponent(kf.rawPhotoFilename)
            guard let src = CGImageSourceCreateWithURL(rawURL as CFURL, nil),
                  let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { continue }

            let rawWf = Float(max(kf.rawWidth, 1))
            let rawHf = Float(max(kf.rawHeight, 1))
            let fxN = kf.intrinsics.columns.0.x / rawWf
            let fyN = kf.intrinsics.columns.1.y / rawHf
            let cxN = kf.intrinsics.columns.2.x / rawWf
            let cyN = kf.intrinsics.columns.2.y / rawHf
            let w2c = simd_inverse(kf.cameraTransform)
            let camP = SIMD3<Float>(kf.cameraTransform.columns.3.x, kf.cameraTransform.columns.3.y, kf.cameraTransform.columns.3.z)

            // Build software depth z-buffer for accurate occlusion testing
            var zBuf = [Float](repeating: 1e9, count: zW * zH)
            let fzW = Float(zW), fzH = Float(zH)

            var projPts = [SIMD3<Float>](repeating: .zero, count: mesh.positions.count)
            var projValid = [Bool](repeating: false, count: mesh.positions.count)
            for v in 0..<mesh.positions.count {
                let pc = w2c * SIMD4<Float>(mesh.positions[v], 1.0)
                let z = -pc.z
                guard z > 0.10 else { continue }
                let u = (fxN * (pc.x / z) + cxN) * fzW
                let py = (fyN * (-pc.y / z) + cyN) * fzH
                projPts[v] = SIMD3<Float>(u, py, z)
                projValid[v] = true
            }

            for t in 0..<triCount {
                let i0 = Int(mesh.indices[t * 3 + 0])
                let i1 = Int(mesh.indices[t * 3 + 1])
                let i2 = Int(mesh.indices[t * 3 + 2])
                guard projValid[i0] && projValid[i1] && projValid[i2] else { continue }
                let a = projPts[i0], b = projPts[i1], c = projPts[i2]
                let minX = max(0, Int(floor(min(a.x, min(b.x, c.x)))))
                let maxX = min(zW - 1, Int(ceil(max(a.x, max(b.x, c.x)))))
                let minY = max(0, Int(floor(min(a.y, min(b.y, c.y)))))
                let maxY = min(zH - 1, Int(ceil(max(a.y, max(b.y, c.y)))))
                guard minX <= maxX && minY <= maxY else { continue }

                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
                guard abs(area) > 0.1 else { continue }
                let invArea = 1.0 / area

                for py in minY...maxY {
                    let fy = Float(py) + 0.5
                    let rOff = py * zW
                    for px in minX...maxX {
                        let fx = Float(px) + 0.5
                        let w0 = ((b.x - fx) * (c.y - fy) - (b.y - fy) * (c.x - fx)) * invArea
                        let w1 = ((c.x - fx) * (a.y - fy) - (c.y - fy) * (a.x - fx)) * invArea
                        let w2 = 1.0 - w0 - w1
                        if w0 >= -0.01 && w1 >= -0.01 && w2 >= -0.01 {
                            let z = w0 * a.z + w1 * b.z + w2 * c.z
                            if z < zBuf[rOff + px] {
                                zBuf[rOff + px] = z
                            }
                        }
                    }
                }
            }

            targets.append(KeyframeTarget(
                cgImage: cgImg,
                worldToCam: w2c,
                camPos: camP,
                fxNorm: fxN,
                fyNorm: fyN,
                cxNorm: cxN,
                cyNorm: cyN,
                zBuf: zBuf
            ))
        }

        // If no raw HD photos are available, fall back to clean per-triangle vertex-color atlas USDZ
        if targets.isEmpty {
            exportVertexColorAtlasUSDZ(mesh: mesh, usdzURL: usdzURL)
            return
        }

        // Assign each triangle using MRF spatial coherence over top-4 unoccluded keyframes + exposure matching
        struct ViewCandidate {
            let keyframeIndex: Int
            let score: Float
            let uv0: SIMD2<Float>
            let uv1: SIMD2<Float>
            let uv2: SIMD2<Float>
        }

        struct TriAssignment {
            let triIndex: Int
            let keyframeIndex: Int
            let uv0: SIMD2<Float>
            let uv1: SIMD2<Float>
            let uv2: SIMD2<Float>
        }

        var candidatesByTri = [[ViewCandidate]](repeating: [], count: triCount)
        var fallbackTris: [Int] = []
        let fzW = Float(zW), fzH = Float(zH)

        for t in 0..<triCount {
            let i0 = Int(mesh.indices[t * 3 + 0])
            let i1 = Int(mesh.indices[t * 3 + 1])
            let i2 = Int(mesh.indices[t * 3 + 2])
            let p0 = mesh.positions[i0]
            let p1 = mesh.positions[i1]
            let p2 = mesh.positions[i2]
            let centroid = (p0 + p1 + p2) / 3.0
            let cross = simd_cross(p1 - p0, p2 - p0)
            let crossLen = simd_length(cross)
            guard crossLen > 1e-8 else { continue }
            let faceN = cross / crossLen

            var triCands: [ViewCandidate] = []
            triCands.reserveCapacity(6)

            for (kIdx, kt) in targets.enumerated() {
                let toCam = kt.camPos - centroid
                let dist = simd_length(toCam)
                guard dist > 0.10 && dist < 4.8 else { continue }
                let cosTheta = simd_dot(faceN, toCam / dist)
                guard cosTheta > 0.14 else { continue }

                @inline(__always)
                func projectPt(_ p: SIMD3<Float>) -> (u: Float, v: Float, z: Float)? {
                    let pc = kt.worldToCam * SIMD4<Float>(p, 1.0)
                    let z = -pc.z
                    guard z > 0.10 else { return nil }
                    let u = kt.fxNorm * (pc.x / z) + kt.cxNorm
                    let v = kt.fyNorm * (-pc.y / z) + kt.cyNorm
                    guard u >= 0.02 && u <= 0.98 && v >= 0.02 && v <= 0.98 else { return nil }
                    let zx = min(zW - 1, max(0, Int((u * fzW).rounded())))
                    let zy = min(zH - 1, max(0, Int((v * fzH).rounded())))
                    let zClosest = kt.zBuf[zy * zW + zx]
                    guard z <= zClosest + maxOcclusionSlack else { return nil }
                    return (u, v, z)
                }

                guard let q0 = projectPt(p0),
                      let q1 = projectPt(p1),
                      let q2 = projectPt(p2) else { continue }

                let edgeMargin = max(
                    max(abs(q0.u - 0.5), abs(q0.v - 0.5)),
                    max(max(abs(q1.u - 0.5), abs(q1.v - 0.5)), max(abs(q2.u - 0.5), abs(q2.v - 0.5)))
                )
                let score = (cosTheta * cosTheta) / (dist + 0.30) * (1.15 - 0.4 * edgeMargin)
                triCands.append(ViewCandidate(
                    keyframeIndex: kIdx,
                    score: score,
                    uv0: SIMD2<Float>(q0.u, q0.v),
                    uv1: SIMD2<Float>(q1.u, q1.v),
                    uv2: SIMD2<Float>(q2.u, q2.v)
                ))
            }

            if triCands.isEmpty {
                fallbackTris.append(t)
            } else {
                triCands.sort { $0.score > $1.score }
                if triCands.count > 4 { triCands.removeSubrange(4...) }
                candidatesByTri[t] = triCands
            }
        }

        // Build triangle edge adjacency graph for MRF label coherence smoothing
        struct EdgePair: Hashable {
            let a: Int
            let b: Int
            init(_ u: Int, _ v: Int) {
                if u < v { a = u; b = v } else { a = v; b = u }
            }
        }
        var edgeToTris: [EdgePair: [Int]] = [:]
        edgeToTris.reserveCapacity(triCount * 2)
        for t in 0..<triCount where !candidatesByTri[t].isEmpty {
            let i0 = Int(mesh.indices[t * 3 + 0])
            let i1 = Int(mesh.indices[t * 3 + 1])
            let i2 = Int(mesh.indices[t * 3 + 2])
            edgeToTris[EdgePair(i0, i1), default: []].append(t)
            edgeToTris[EdgePair(i1, i2), default: []].append(t)
            edgeToTris[EdgePair(i2, i0), default: []].append(t)
        }
        var triNeighbors = [[Int]](repeating: [], count: triCount)
        for (_, inc) in edgeToTris where inc.count >= 2 && inc.count <= 3 {
            for a in 0..<inc.count {
                for b in (a + 1)..<inc.count {
                    triNeighbors[inc[a]].append(inc[b])
                    triNeighbors[inc[b]].append(inc[a])
                }
            }
        }

        var chosenChoice = [Int](repeating: 0, count: triCount)
        var chosenLabel = [Int](repeating: -1, count: triCount)
        for t in 0..<triCount where !candidatesByTri[t].isEmpty {
            chosenLabel[t] = candidatesByTri[t][0].keyframeIndex
        }

        for _ in 0..<4 {
            var nextChoice = chosenChoice
            var nextLabel = chosenLabel
            for t in 0..<triCount {
                let cands = candidatesByTri[t]
                guard cands.count >= 2 else { continue }
                let nbrs = triNeighbors[t]
                guard !nbrs.isEmpty else { continue }
                let topScore = max(cands[0].score, 1e-5)
                let invNbrCount = 1.0 / Float(nbrs.count)

                var bestIdx = chosenChoice[t]
                var bestEnergy: Float = -1e9
                for (cIdx, cand) in cands.enumerated() {
                    guard cand.score >= 0.45 * topScore else { continue }
                    var sameCount = 0
                    for n in nbrs where chosenLabel[n] == cand.keyframeIndex {
                        sameCount += 1
                    }
                    let unary = cand.score / topScore
                    let pairwise = 0.85 * Float(sameCount) * invNbrCount
                    let energy = unary + pairwise
                    if energy > bestEnergy {
                        bestEnergy = energy
                        bestIdx = cIdx
                    }
                }
                nextChoice[t] = bestIdx
                nextLabel[t] = cands[bestIdx].keyframeIndex
            }
            chosenChoice = nextChoice
            chosenLabel = nextLabel
        }

        var buckets = [[TriAssignment]](repeating: [], count: targets.count)
        for t in 0..<triCount {
            let cands = candidatesByTri[t]
            guard !cands.isEmpty else { continue }
            let chosen = cands[chosenChoice[t]]
            buckets[chosen.keyframeIndex].append(TriAssignment(
                triIndex: t,
                keyframeIndex: chosen.keyframeIndex,
                uv0: chosen.uv0,
                uv1: chosen.uv1,
                uv2: chosen.uv2
            ))
        }

        // Balance per-keyframe brightness across active views so seams are invisible
        let balancedImages = normalizeKeyframeExposures(targets.map { $0.cgImage })

        // Build unified unrolled geometry with per-keyframe SCNGeometryElement + SCNMaterial
        var unrolledPos: [SIMD3<Float>] = []
        var unrolledNorm: [SIMD3<Float>] = []
        var unrolledUV: [SIMD2<Float>] = []
        unrolledPos.reserveCapacity(triCount * 3)
        unrolledNorm.reserveCapacity(triCount * 3)
        unrolledUV.reserveCapacity(triCount * 3)

        var elements: [SCNGeometryElement] = []
        var materials: [SCNMaterial] = []

        for (kIdx, tris) in buckets.enumerated() where !tris.isEmpty {
            var matIndices: [UInt32] = []
            matIndices.reserveCapacity(tris.count * 3)
            for item in tris {
                let t = item.triIndex
                let i0 = Int(mesh.indices[t * 3 + 0])
                let i1 = Int(mesh.indices[t * 3 + 1])
                let i2 = Int(mesh.indices[t * 3 + 2])
                let base = UInt32(unrolledPos.count)
                unrolledPos.append(mesh.positions[i0]); unrolledPos.append(mesh.positions[i1]); unrolledPos.append(mesh.positions[i2])
                unrolledNorm.append(mesh.normals[i0]); unrolledNorm.append(mesh.normals[i1]); unrolledNorm.append(mesh.normals[i2])
                unrolledUV.append(item.uv0); unrolledUV.append(item.uv1); unrolledUV.append(item.uv2)
                matIndices.append(base); matIndices.append(base + 1); matIndices.append(base + 2)
            }

            let elem = SCNGeometryElement(
                data: matIndices.withUnsafeBufferPointer { Data(buffer: $0) },
                primitiveType: .triangles,
                primitiveCount: tris.count,
                bytesPerIndex: MemoryLayout<UInt32>.size
            )
            elements.append(elem)

            let mat = SCNMaterial()
            mat.lightingModel = .lambert
            mat.diffuse.contents = balancedImages[kIdx]
            mat.diffuse.wrapS = .clamp
            mat.diffuse.wrapT = .clamp
            mat.emission.contents = PlatformColor.black
            mat.specular.contents = PlatformColor.black
            mat.isDoubleSided = true
            materials.append(mat)
        }

        // Fallback vertex-color texture atlas for triangles unseen by any keyframe
        if !fallbackTris.isEmpty,
           let fallbackAtlas = buildColorAtlasCGImage(mesh: mesh, triIndices: fallbackTris) {
            var matIndices: [UInt32] = []
            matIndices.reserveCapacity(fallbackTris.count * 3)
            for (localIdx, t) in fallbackTris.enumerated() {
                let i0 = Int(mesh.indices[t * 3 + 0])
                let i1 = Int(mesh.indices[t * 3 + 1])
                let i2 = Int(mesh.indices[t * 3 + 2])
                let base = UInt32(unrolledPos.count)
                unrolledPos.append(mesh.positions[i0]); unrolledPos.append(mesh.positions[i1]); unrolledPos.append(mesh.positions[i2])
                unrolledNorm.append(mesh.normals[i0]); unrolledNorm.append(mesh.normals[i1]); unrolledNorm.append(mesh.normals[i2])
                let uv = fallbackAtlas.uvs[localIdx]
                unrolledUV.append(uv); unrolledUV.append(uv); unrolledUV.append(uv)
                matIndices.append(base); matIndices.append(base + 1); matIndices.append(base + 2)
            }

            let elem = SCNGeometryElement(
                data: matIndices.withUnsafeBufferPointer { Data(buffer: $0) },
                primitiveType: .triangles,
                primitiveCount: fallbackTris.count,
                bytesPerIndex: MemoryLayout<UInt32>.size
            )
            elements.append(elem)

            let mat = SCNMaterial()
            mat.lightingModel = .lambert
            mat.diffuse.contents = fallbackAtlas.image
            mat.diffuse.magnificationFilter = .nearest
            mat.diffuse.minificationFilter = .nearest
            mat.emission.contents = PlatformColor.black
            mat.specular.contents = PlatformColor.black
            mat.isDoubleSided = true
            materials.append(mat)
        }

        guard !elements.isEmpty else {
            exportVertexColorAtlasUSDZ(mesh: mesh, usdzURL: usdzURL)
            return
        }

        let vCount = unrolledPos.count
        let posSrc = SCNGeometrySource(
            data: unrolledPos.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .vertex, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let normSrc = SCNGeometrySource(
            data: unrolledNorm.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .normal, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let uvSrc = SCNGeometrySource(
            data: unrolledUV.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .texcoord, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 2, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD2<Float>>.stride
        )

        let geom = SCNGeometry(sources: [posSrc, normSrc, uvSrc], elements: elements)
        geom.materials = materials

        let scene = SCNScene()
        scene.rootNode.addChildNode(SCNNode(geometry: geom))
        try? FileManager.default.removeItem(at: usdzURL)
        _ = scene.write(to: usdzURL, options: nil, delegate: nil, progressHandler: nil)
    }

    private static func buildColorAtlasCGImage(
        mesh: MeshData,
        triIndices: [Int]
    ) -> (image: CGImage, uvs: [SIMD2<Float>])? {
        let count = triIndices.count
        guard count > 0 else { return nil }
        let cellPx = 3
        let cellsPerSide = max(1, Int(ceil(sqrt(Double(count)))))
        let texSize = min(1024, max(64, cellsPerSide * cellPx))
        let maxCols = texSize / cellPx

        var rgba = [UInt8](repeating: 255, count: texSize * texSize * 4)
        var uvs: [SIMD2<Float>] = []
        uvs.reserveCapacity(count)

        for (localIdx, t) in triIndices.enumerated() {
            let i0 = Int(mesh.indices[t * 3 + 0])
            let i1 = Int(mesh.indices[t * 3 + 1])
            let i2 = Int(mesh.indices[t * 3 + 2])
            let col = (mesh.colors[i0] + mesh.colors[i1] + mesh.colors[i2]) / 3.0
            let rr = UInt8(min(255, max(0, Int((col.x * 255.0).rounded()))))
            let gg = UInt8(min(255, max(0, Int((col.y * 255.0).rounded()))))
            let bb = UInt8(min(255, max(0, Int((col.z * 255.0).rounded()))))

            let cappedT = min(localIdx, maxCols * maxCols - 1)
            let gx = cappedT % maxCols
            let gy = cappedT / maxCols
            let px0 = gx * cellPx
            let py0 = gy * cellPx

            for dy in 0..<cellPx {
                for dx in 0..<cellPx {
                    let pIdx = ((py0 + dy) * texSize + (px0 + dx)) * 4
                    rgba[pIdx + 0] = rr
                    rgba[pIdx + 1] = gg
                    rgba[pIdx + 2] = bb
                    rgba[pIdx + 3] = 255
                }
            }
            uvs.append(SIMD2<Float>((Float(px0) + 1.5) / Float(texSize),
                                    (Float(py0) + 1.5) / Float(texSize)))
        }

        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(
                  width: texSize, height: texSize, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: texSize * 4, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              )
        else { return nil }
        return (cg, uvs)
    }

    static func exportVertexColorAtlasUSDZ(mesh: MeshData, usdzURL: URL) {
        guard !mesh.isEmpty else { return }
        let triCount = mesh.triangleCount
        let allTris = Array(0..<triCount)
        guard let atlas = buildColorAtlasCGImage(mesh: mesh, triIndices: allTris) else { return }

        var unrolledPos: [SIMD3<Float>] = []
        var unrolledNorm: [SIMD3<Float>] = []
        var unrolledUV: [SIMD2<Float>] = []
        var unrolledIdx: [UInt32] = []
        unrolledPos.reserveCapacity(triCount * 3)
        unrolledNorm.reserveCapacity(triCount * 3)
        unrolledUV.reserveCapacity(triCount * 3)
        unrolledIdx.reserveCapacity(triCount * 3)

        for t in 0..<triCount {
            let i0 = Int(mesh.indices[t * 3 + 0])
            let i1 = Int(mesh.indices[t * 3 + 1])
            let i2 = Int(mesh.indices[t * 3 + 2])
            let base = UInt32(unrolledPos.count)
            unrolledPos.append(mesh.positions[i0]); unrolledPos.append(mesh.positions[i1]); unrolledPos.append(mesh.positions[i2])
            unrolledNorm.append(mesh.normals[i0]); unrolledNorm.append(mesh.normals[i1]); unrolledNorm.append(mesh.normals[i2])
            let uv = atlas.uvs[t]
            unrolledUV.append(uv); unrolledUV.append(uv); unrolledUV.append(uv)
            unrolledIdx.append(base); unrolledIdx.append(base + 1); unrolledIdx.append(base + 2)
        }

        let vCount = unrolledPos.count
        let posSrc = SCNGeometrySource(
            data: unrolledPos.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .vertex, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let normSrc = SCNGeometrySource(
            data: unrolledNorm.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .normal, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let uvSrc = SCNGeometrySource(
            data: unrolledUV.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .texcoord, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 2, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD2<Float>>.stride
        )
        let elem = SCNGeometryElement(
            data: unrolledIdx.withUnsafeBufferPointer { Data(buffer: $0) },
            primitiveType: .triangles, primitiveCount: triCount, bytesPerIndex: MemoryLayout<UInt32>.size
        )

        let geom = SCNGeometry(sources: [posSrc, normSrc, uvSrc], elements: [elem])
        let mat = SCNMaterial()
        mat.lightingModel = .lambert
        mat.diffuse.contents = atlas.image
        mat.diffuse.magnificationFilter = .nearest
        mat.diffuse.minificationFilter = .nearest
        mat.emission.contents = PlatformColor.black
        mat.specular.contents = PlatformColor.black
        mat.isDoubleSided = true
        geom.materials = [mat]

        let scene = SCNScene()
        scene.rootNode.addChildNode(SCNNode(geometry: geom))
        try? FileManager.default.removeItem(at: usdzURL)
        _ = scene.write(to: usdzURL, options: nil, delegate: nil, progressHandler: nil)
    }

    private static func normalizeKeyframeExposures(_ images: [CGImage]) -> [CGImage] {
        guard images.count >= 2 else { return images }
        let sampleW = 32, sampleH = 24
        var medians: [Float] = []
        medians.reserveCapacity(images.count)
        let colorSpace = CGColorSpaceCreateDeviceRGB()

        for img in images {
            var rgba = [UInt8](repeating: 0, count: sampleW * sampleH * 4)
            guard let ctx = CGContext(
                data: &rgba,
                width: sampleW, height: sampleH,
                bitsPerComponent: 8, bytesPerRow: sampleW * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else {
                medians.append(0.5)
                continue
            }
            ctx.interpolationQuality = .low
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: sampleW, height: sampleH))
            var lums: [Float] = []
            lums.reserveCapacity(sampleW * sampleH)
            for p in 0..<(sampleW * sampleH) {
                let r = Float(rgba[p * 4 + 0]) / 255.0
                let g = Float(rgba[p * 4 + 1]) / 255.0
                let b = Float(rgba[p * 4 + 2]) / 255.0
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b
                if l > 0.04 && l < 0.96 { lums.append(l) }
            }
            if lums.isEmpty {
                medians.append(0.5)
            } else {
                lums.sort()
                medians.append(lums[lums.count / 2])
            }
        }

        let sortedMedians = medians.sorted()
        let globalMedian = sortedMedians[sortedMedians.count / 2]
        guard globalMedian > 0.05 else { return images }

        return zip(images, medians).map { img, med in
            let gain = min(1.18, max(0.84, globalMedian / max(med, 0.05)))
            guard abs(gain - 1.0) > 0.025 else { return img }
            let w = img.width, h = img.height
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            guard let ctx = CGContext(
                data: &rgba,
                width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return img }
            ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            var lut = [UInt8](repeating: 0, count: 256)
            for v in 0..<256 {
                lut[v] = UInt8(min(255, max(0, Int((Float(v) * gain).rounded()))))
            }
            for i in stride(from: 0, to: w * h * 4, by: 4) {
                rgba[i + 0] = lut[Int(rgba[i + 0])]
                rgba[i + 1] = lut[Int(rgba[i + 1])]
                rgba[i + 2] = lut[Int(rgba[i + 2])]
            }
            return ctx.makeImage() ?? img
        }
    }

    static func writePLY(mesh: MeshData, to url: URL) {
        var out = ""
        out.reserveCapacity(mesh.positions.count * 48 + mesh.indices.count * 12)
        out += "ply\nformat ascii 1.0\n"
        out += "element vertex \(mesh.positions.count)\n"
        out += "property float x\nproperty float y\nproperty float z\n"
        out += "property float nx\nproperty float ny\nproperty float nz\n"
        out += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        out += "element face \(mesh.triangleCount)\n"
        out += "property list uchar int vertex_indices\nend_header\n"

        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            let n = mesh.normals[i]
            let c = mesh.colors[i]
            let r = min(255, max(0, Int((c.x * 255.0).rounded())))
            let g = min(255, max(0, Int((c.y * 255.0).rounded())))
            let b = min(255, max(0, Int((c.z * 255.0).rounded())))
            out += String(format: "%.4f %.4f %.4f %.4f %.4f %.4f %d %d %d\n", p.x, p.y, p.z, n.x, n.y, n.z, r, g, b)
        }

        let triCount = mesh.triangleCount
        for t in 0..<triCount {
            let i0 = mesh.indices[t * 3 + 0]
            let i1 = mesh.indices[t * 3 + 1]
            let i2 = mesh.indices[t * 3 + 2]
            out += "3 \(i0) \(i1) \(i2)\n"
        }

        try? out.write(to: url, atomically: true, encoding: .utf8)
    }

    static func writeVertexColorOBJ(mesh: MeshData, to url: URL) {
        var out = "# PhotoPhantom Reconstructed Mesh (metric meters)\n"
        out.reserveCapacity(mesh.positions.count * 40 + mesh.indices.count * 12)
        for i in 0..<mesh.positions.count {
            let p = mesh.positions[i]
            let c = mesh.colors[i]
            out += String(format: "v %.4f %.4f %.4f %.4f %.4f %.4f\n", p.x, p.y, p.z, c.x, c.y, c.z)
        }
        for n in mesh.normals {
            out += String(format: "vn %.4f %.4f %.4f\n", n.x, n.y, n.z)
        }
        let triCount = mesh.triangleCount
        for t in 0..<triCount {
            let i0 = mesh.indices[t * 3 + 0] + 1
            let i1 = mesh.indices[t * 3 + 1] + 1
            let i2 = mesh.indices[t * 3 + 2] + 1
            out += "f \(i0)//\(i0) \(i1)//\(i1) \(i2)//\(i2)\n"
        }
        try? out.write(to: url, atomically: true, encoding: .utf8)
    }

    static func savePNG(rgba: [UInt8], width: Int, height: Int, to url: URL) -> Bool {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cgImg = CGImage(
                  width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(dest, cgImg, nil)
        return CGImageDestinationFinalize(dest)
    }

    static func saveJPEG(rgba: [UInt8], width: Int, height: Int, to url: URL) -> Bool {
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cgImg = CGImage(
                  width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(dest, cgImg, nil)
        return CGImageDestinationFinalize(dest)
    }
}
