// Kit-B: naive Surface Nets isosurface extraction + mesh cleanup (Phase 2 contract).
// Pure Swift + Foundation only (Linux + iOS). Uses GeometryTypes (Vec3/Mat4) math.
import Foundation

/// Naive Surface Nets isosurface extraction.
///
/// Field convention: `field[x + nx * (y + ny * z)]`, negative = inside, positive = outside.
/// The sample `(0, 0, 0)` sits at `origin`; samples are `voxelSize` apart.
/// One vertex is placed per sign-change cell (average of the edge crossings in that cell) and
/// one quad (two triangles) is emitted per sign-change grid edge. Winding and normals point
/// from negative to positive (outward).
public enum SurfaceNets {
    /// Isosurface extraction on the full grid (every sample counts as observed).
    public static func extract(field: [Float], nx: Int, ny: Int, nz: Int, origin: Vec3, voxelSize: Float) throws -> TriMesh {
        try extract(field: field, nx: nx, ny: ny, nz: nz, origin: origin, voxelSize: voxelSize, observed: nil)
    }

    /// Isosurface extraction that ignores cells containing at least one unobserved sample.
    /// `observed` (when non-nil) must have `nx * ny * nz` entries; skipping those boundary cells
    /// avoids phantom "skirt" walls where a truncated band meets unobserved space.
    public static func extract(field: [Float], nx: Int, ny: Int, nz: Int, origin: Vec3, voxelSize: Float,
                               observed: [Bool]?) throws -> TriMesh {
        guard nx >= 2, ny >= 2, nz >= 2, voxelSize.isFinite, voxelSize > 0 else {
            throw ReconstructionError.fusionFailed("SurfaceNets: invalid grid \(nx)x\(ny)x\(nz) or voxel size \(voxelSize)")
        }
        guard field.count == nx * ny * nz else {
            throw ReconstructionError.fusionFailed("SurfaceNets: field has \(field.count) values, expected \(nx * ny * nz)")
        }
        if let observed = observed, observed.count != nx * ny * nz {
            throw ReconstructionError.fusionFailed("SurfaceNets: observed mask has \(observed.count) values, expected \(nx * ny * nz)")
        }
        guard field.allSatisfy({ $0.isFinite }) else {
            throw ReconstructionError.fusionFailed("SurfaceNets: field contains non-finite values")
        }

        let cnx = nx - 1, cny = ny - 1, cnz = nz - 1
        let observedMask = observed
        let sy = nx, sz = nx * ny
        let csy = cnx, csz = cnx * cny
        let invVoxel = 1 / voxelSize
        var cellVertex = [Int32](repeating: -1, count: cnx * cny * cnz)
        var cornerValues = [Float](repeating: 0, count: 8)

        var positions: [Float] = []
        var normals: [Float] = []
        positions.reserveCapacity(8192)
        normals.reserveCapacity(8192)

        // Corner bit code: bit0 = x, bit1 = y, bit2 = z. Edge pairs of cell corners.
        let edges: [(Int, Int)] = [
            (0, 1), (2, 3), (4, 5), (6, 7), // x edges
            (0, 2), (1, 3), (4, 6), (5, 7), // y edges
            (0, 4), (1, 5), (2, 6), (3, 7), // z edges
        ]

        func nodeGradient(_ ix: Int, _ iy: Int, _ iz: Int) -> Vec3 {
            let xm = ix > 0 ? ix - 1 : 0
            let xp = ix < nx - 1 ? ix + 1 : nx - 1
            let ym = iy > 0 ? iy - 1 : 0
            let yp = iy < ny - 1 ? iy + 1 : ny - 1
            let zm = iz > 0 ? iz - 1 : 0
            let zp = iz < nz - 1 ? iz + 1 : nz - 1
            let gx = (field[xp + iy * sy + iz * sz] - field[xm + iy * sy + iz * sz]) * invVoxel / Float(xp - xm)
            let gy = (field[ix + yp * sy + iz * sz] - field[ix + ym * sy + iz * sz]) * invVoxel / Float(yp - ym)
            let gz = (field[ix + iy * sy + zp * sz] - field[ix + iy * sy + zm * sz]) * invVoxel / Float(zp - zm)
            return Vec3(gx, gy, gz)
        }

        // Pass 1: one vertex per sign-change cell.
        for cz in 0..<cnz {
            for cy in 0..<cny {
                let cellRow = cz * csz + cy * csy
                let gridRow = cz * sz + cy * sy
                for cx in 0..<cnx {
                    let i000 = cx + gridRow
                    let i100 = i000 + 1
                    let i010 = i000 + sy
                    let i110 = i010 + 1
                    let i001 = i000 + sz
                    let i101 = i001 + 1
                    let i011 = i001 + sy
                    let i111 = i011 + 1

                    let v0 = field[i000], v1 = field[i100], v2 = field[i010], v3 = field[i110]
                    let v4 = field[i001], v5 = field[i101], v6 = field[i011], v7 = field[i111]

                    var mask: UInt32 = 0
                    if v0 < 0 { mask |= 1 << 0 }
                    if v1 < 0 { mask |= 1 << 1 }
                    if v2 < 0 { mask |= 1 << 2 }
                    if v3 < 0 { mask |= 1 << 3 }
                    if v4 < 0 { mask |= 1 << 4 }
                    if v5 < 0 { mask |= 1 << 5 }
                    if v6 < 0 { mask |= 1 << 6 }
                    if v7 < 0 { mask |= 1 << 7 }
                    if mask == 0 || mask == 255 { continue }
                    if let observed = observedMask {
                        if !(observed[i000] && observed[i100] && observed[i010] && observed[i110] &&
                             observed[i001] && observed[i101] && observed[i011] && observed[i111]) { continue }
                    }
                    cornerValues[0] = v0; cornerValues[1] = v1; cornerValues[2] = v2; cornerValues[3] = v3
                    cornerValues[4] = v4; cornerValues[5] = v5; cornerValues[6] = v6; cornerValues[7] = v7

                    var lx: Float = 0, ly: Float = 0, lz: Float = 0
                    var crossings: Float = 0
                    for (ea, eb) in edges {
                        let va = cornerValues[ea]
                        let vb = cornerValues[eb]
                        let ina = va < 0
                        let inb = vb < 0
                        if ina == inb { continue }
                        let t = va / (va - vb)
                        let ax = Float(ea & 1), ay = Float((ea >> 1) & 1), az = Float((ea >> 2) & 1)
                        let bx = Float(eb & 1), by = Float((eb >> 1) & 1), bz = Float((eb >> 2) & 1)
                        lx += ax + t * (bx - ax)
                        ly += ay + t * (by - ay)
                        lz += az + t * (bz - az)
                        crossings += 1
                    }
                    guard crossings > 0 else { continue }
                    lx /= crossings; ly /= crossings; lz /= crossings

                    let vertexIndex = Int32(positions.count / 3)
                    cellVertex[cellRow + cx] = vertexIndex
                    positions.append(origin.x + (Float(cx) + lx) * voxelSize)
                    positions.append(origin.y + (Float(cy) + ly) * voxelSize)
                    positions.append(origin.z + (Float(cz) + lz) * voxelSize)

                    // Trilinear interpolation of the corner field gradients.
                    let wx0 = 1 - lx, wx1 = lx
                    let wy0 = 1 - ly, wy1 = ly
                    let wz0 = 1 - lz, wz1 = lz
                    let g000 = nodeGradient(cx, cy, cz)
                    let g100 = nodeGradient(cx + 1, cy, cz)
                    let g010 = nodeGradient(cx, cy + 1, cz)
                    let g110 = nodeGradient(cx + 1, cy + 1, cz)
                    let g001 = nodeGradient(cx, cy, cz + 1)
                    let g101 = nodeGradient(cx + 1, cy, cz + 1)
                    let g011 = nodeGradient(cx, cy + 1, cz + 1)
                    let g111 = nodeGradient(cx + 1, cy + 1, cz + 1)
                    let c000 = g000 * (wx0 * wy0 * wz0)
                    let c100 = g100 * (wx1 * wy0 * wz0)
                    let c010 = g010 * (wx0 * wy1 * wz0)
                    let c110 = g110 * (wx1 * wy1 * wz0)
                    let c001 = g001 * (wx0 * wy0 * wz1)
                    let c101 = g101 * (wx1 * wy0 * wz1)
                    let c011 = g011 * (wx0 * wy1 * wz1)
                    let c111 = g111 * (wx1 * wy1 * wz1)
                    let gLow = c000 + c100 + c010 + c110
                    let gHigh = c001 + c101 + c011 + c111
                    let n = vecNormalize(gLow + gHigh)
                    normals.append(n.x)
                    normals.append(n.y)
                    normals.append(n.z)
                }
            }
        }

        let vertexCount = positions.count / 3
        guard vertexCount > 0 else { return .empty }

        func emitQuad(_ c0: Int32, _ c1: Int32, _ c2: Int32, _ c3: Int32, flip: Bool, into indices: inout [UInt32]) {
            if c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 { return }
            let a = Int(c0)
            var b = Int(c1)
            var d = Int(c3)
            let c = Int(c2)
            if flip { swap(&b, &d) }
            let ia = a * 3, ib = b * 3, ic = c * 3, id = d * 3
            let acx = positions[ia] - positions[ic], acy = positions[ia + 1] - positions[ic + 1], acz = positions[ia + 2] - positions[ic + 2]
            let bdx = positions[ib] - positions[id], bdy = positions[ib + 1] - positions[id + 1], bdz = positions[ib + 2] - positions[id + 2]
            let dAC = acx * acx + acy * acy + acz * acz
            let dBD = bdx * bdx + bdy * bdy + bdz * bdz
            let ua = UInt32(a), ub = UInt32(b), uc = UInt32(c), ud = UInt32(d)
            if dBD < dAC {
                // Split along b-d.
                indices.append(ua); indices.append(ub); indices.append(ud)
                indices.append(ub); indices.append(uc); indices.append(ud)
            } else {
                // Split along a-c.
                indices.append(ua); indices.append(ub); indices.append(uc)
                indices.append(ua); indices.append(uc); indices.append(ud)
            }
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(vertexCount * 3)

        // Pass 2a: sign-change edges along x. Order (y-1,z-1),(y,z-1),(y,z),(y-1,z) faces +x.
        if cny >= 2 && cnz >= 2 {
            for k in 0..<(cnz - 1) {
                for j in 0..<(cny - 1) {
                    let cellRow = k * csz + j * csy
                    for i in 0..<cnx {
                        let n0 = i + (j + 1) * sy + (k + 1) * sz
                        let a0 = field[n0], a1 = field[n0 + 1]
                        let in0 = a0 < 0
                        if in0 == (a1 < 0) { continue }
                        let c00 = cellVertex[cellRow + i]
                        let c01 = cellVertex[cellRow + csy + i]
                        let c11 = cellVertex[cellRow + csy + csz + i]
                        let c10 = cellVertex[cellRow + csz + i]
                        emitQuad(c00, c01, c11, c10, flip: !in0, into: &indices)
                    }
                }
            }
        }

        // Pass 2b: sign-change edges along y. Order (x-1,z-1),(x-1,z),(x,z),(x,z-1) faces +y.
        if cnx >= 2 && cnz >= 2 {
            for k in 0..<(cnz - 1) {
                for j in 0..<cny {
                    let cellRow = k * csz + j * csy
                    for i in 0..<(cnx - 1) {
                        let n0 = (i + 1) + j * sy + (k + 1) * sz
                        let a0 = field[n0], a1 = field[n0 + sy]
                        let in0 = a0 < 0
                        if in0 == (a1 < 0) { continue }
                        let cA = cellVertex[cellRow + i]
                        let cB = cellVertex[cellRow + csz + i]
                        let cC = cellVertex[cellRow + csz + i + 1]
                        let cD = cellVertex[cellRow + i + 1]
                        emitQuad(cA, cB, cC, cD, flip: !in0, into: &indices)
                    }
                }
            }
        }

        // Pass 2c: sign-change edges along z. Order (x-1,y-1),(x,y-1),(x,y),(x-1,y) faces +z.
        if cnx >= 2 && cny >= 2 {
            for k in 0..<cnz {
                for j in 0..<(cny - 1) {
                    let cellRow = k * csz + j * csy
                    for i in 0..<(cnx - 1) {
                        let n0 = (i + 1) + (j + 1) * sy + k * sz
                        let a0 = field[n0], a1 = field[n0 + sz]
                        let in0 = a0 < 0
                        if in0 == (a1 < 0) { continue }
                        let cA = cellVertex[cellRow + i]
                        let cB = cellVertex[cellRow + i + 1]
                        let cC = cellVertex[cellRow + csy + i + 1]
                        let cD = cellVertex[cellRow + csy + i]
                        emitQuad(cA, cB, cC, cD, flip: !in0, into: &indices)
                    }
                }
            }
        }

        guard !indices.isEmpty else { return .empty }

        // Fallback normals for vertices where the field gradient vanished.
        var needsFallback = false
        var vi = 0
        while vi < normals.count {
            if normals[vi] == 0 && normals[vi + 1] == 0 && normals[vi + 2] == 0 { needsFallback = true; break }
            vi += 3
        }
        if needsFallback {
            var acc = [Float](repeating: 0, count: vertexCount * 3)
            var t = 0
            while t < indices.count {
                let ia = Int(indices[t]) * 3, ib = Int(indices[t + 1]) * 3, ic = Int(indices[t + 2]) * 3
                let ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2]
                let e1 = Vec3(positions[ib] - ax, positions[ib + 1] - ay, positions[ib + 2] - az)
                let e2 = Vec3(positions[ic] - ax, positions[ic + 1] - ay, positions[ic + 2] - az)
                let fn = vecCross(e1, e2)
                acc[ia] += fn.x; acc[ia + 1] += fn.y; acc[ia + 2] += fn.z
                acc[ib] += fn.x; acc[ib + 1] += fn.y; acc[ib + 2] += fn.z
                acc[ic] += fn.x; acc[ic + 1] += fn.y; acc[ic + 2] += fn.z
                t += 3
            }
            for v in 0..<vertexCount {
                let o = v * 3
                if normals[o] == 0 && normals[o + 1] == 0 && normals[o + 2] == 0 {
                    let n = vecNormalize(Vec3(acc[o], acc[o + 1], acc[o + 2]))
                    if n.x != 0 || n.y != 0 || n.z != 0 {
                        normals[o] = n.x; normals[o + 1] = n.y; normals[o + 2] = n.z
                    } else {
                        normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0
                    }
                }
            }
        }

        return TriMesh(positions: positions, normals: normals, colors: nil, indices: indices)
    }
}

/// Mesh post-processing helpers: Taubin smoothing, connectivity cleanup and lightweight decimation.
public enum MeshSmoothing {
    /// Taubin (lambda/mu) smoothing. Preserves vertex count and triangle count, limits shrinkage.
    /// Normals (when present) are recomputed from the smoothed geometry.
    public static func taubin(_ mesh: inout TriMesh, iterations: Int, lambda: Float = 0.5, mu: Float = -0.53) {
        let n = mesh.vertexCount
        guard iterations > 0, n > 0, mesh.positions.count == n * 3, mesh.indices.count >= 3 else { return }

        // Build CSR adjacency (duplicates from shared edges are harmless for umbrella averaging).
        var degree = [Int32](repeating: 0, count: n)
        var t = 0
        let indexCount = mesh.indices.count
        while t + 2 < indexCount {
            let a = Int(mesh.indices[t]), b = Int(mesh.indices[t + 1]), c = Int(mesh.indices[t + 2])
            t += 3
            guard a < n, b < n, c < n else { continue }
            if a != b { degree[a] += 1; degree[b] += 1 }
            if b != c { degree[b] += 1; degree[c] += 1 }
            if c != a { degree[c] += 1; degree[a] += 1 }
        }
        var offsets = [Int32](repeating: 0, count: n + 1)
        for i in 0..<n { offsets[i + 1] = offsets[i] + degree[i] }
        var cursor = offsets
        var neighbors = [Int32](repeating: 0, count: Int(offsets[n]))
        t = 0
        while t + 2 < indexCount {
            let a = Int(mesh.indices[t]), b = Int(mesh.indices[t + 1]), c = Int(mesh.indices[t + 2])
            t += 3
            guard a < n, b < n, c < n else { continue }
            if a != b {
                neighbors[Int(cursor[a])] = Int32(b); cursor[a] += 1
                neighbors[Int(cursor[b])] = Int32(a); cursor[b] += 1
            }
            if b != c {
                neighbors[Int(cursor[b])] = Int32(c); cursor[b] += 1
                neighbors[Int(cursor[c])] = Int32(b); cursor[c] += 1
            }
            if c != a {
                neighbors[Int(cursor[c])] = Int32(a); cursor[c] += 1
                neighbors[Int(cursor[a])] = Int32(c); cursor[a] += 1
            }
        }

        var p = mesh.positions
        var q = p
        let factors: [Float] = [lambda, mu]
        for _ in 0..<iterations {
            for factor in factors {
                for v in 0..<n {
                    let start = Int(offsets[v]), end = Int(offsets[v + 1])
                    let o = v * 3
                    if start == end {
                        q[o] = p[o]; q[o + 1] = p[o + 1]; q[o + 2] = p[o + 2]
                        continue
                    }
                    var sx: Float = 0, sy: Float = 0, sz: Float = 0
                    for e in start..<end {
                        let nb = Int(neighbors[e]) * 3
                        sx += p[nb]; sy += p[nb + 1]; sz += p[nb + 2]
                    }
                    let inv = 1 / Float(end - start)
                    q[o] = p[o] + factor * (sx * inv - p[o])
                    q[o + 1] = p[o + 1] + factor * (sy * inv - p[o + 1])
                    q[o + 2] = p[o + 2] + factor * (sz * inv - p[o + 2])
                }
                swap(&p, &q)
            }
        }
        mesh.positions = p
        if mesh.normals != nil {
            mesh.normals = geometricNormals(positions: p, indices: mesh.indices)
        }
    }

    /// Keeps only the largest connected component (by referenced vertex count), dropping
    /// unreferenced vertices and compacting positions/normals/colors/indices.
    public static func largestComponent(_ mesh: TriMesh) -> TriMesh {
        let vc = mesh.vertexCount
        guard vc > 0, mesh.positions.count == vc * 3, mesh.indices.count >= 3 else { return .empty }

        var parent = [Int32](repeating: 0, count: vc)
        for i in 0..<vc { parent[i] = Int32(i) }
        func find(_ x: Int32) -> Int32 {
            var r = x
            while parent[Int(r)] != r { r = parent[Int(r)] }
            var c = x
            while parent[Int(c)] != r {
                let next = parent[Int(c)]
                parent[Int(c)] = r
                c = next
            }
            return r
        }
        func union(_ a: Int32, _ b: Int32) {
            let ra = find(a), rb = find(b)
            if ra == rb { return }
            if ra < rb { parent[Int(rb)] = ra } else { parent[Int(ra)] = rb }
        }

        var used = [Bool](repeating: false, count: vc)
        var t = 0
        let indexCount = mesh.indices.count
        while t + 2 < indexCount {
            let a = Int(mesh.indices[t]), b = Int(mesh.indices[t + 1]), c = Int(mesh.indices[t + 2])
            t += 3
            guard a < vc, b < vc, c < vc else { continue }
            used[a] = true; used[b] = true; used[c] = true
            union(Int32(a), Int32(b))
            union(Int32(b), Int32(c))
        }

        var counts = [Int](repeating: 0, count: vc)
        for v in 0..<vc where used[v] { counts[Int(find(Int32(v)))] += 1 }
        var bestRoot: Int32 = -1
        var bestCount = 0
        for v in 0..<vc where counts[v] > bestCount {
            bestCount = counts[v]
            bestRoot = Int32(v)
        }
        guard bestRoot >= 0 else { return .empty }

        var remap = [Int32](repeating: -1, count: vc)
        var newVC = 0
        for v in 0..<vc where used[v] && find(Int32(v)) == bestRoot {
            remap[v] = Int32(newVC)
            newVC += 1
        }

        let srcNormals: [Float]? = (mesh.normals?.count == vc * 3) ? mesh.normals : nil
        let srcColors: [Float]? = (mesh.colors?.count == vc * 3) ? mesh.colors : nil
        var positions: [Float] = []
        positions.reserveCapacity(newVC * 3)
        var normals: [Float]? = srcNormals != nil ? [] : nil
        var colors: [Float]? = srcColors != nil ? [] : nil
        if normals != nil { normals!.reserveCapacity(newVC * 3) }
        if colors != nil { colors!.reserveCapacity(newVC * 3) }

        for v in 0..<vc where remap[v] >= 0 {
            let o = v * 3
            positions.append(mesh.positions[o])
            positions.append(mesh.positions[o + 1])
            positions.append(mesh.positions[o + 2])
            if let sn = srcNormals {
                normals?.append(sn[o]); normals?.append(sn[o + 1]); normals?.append(sn[o + 2])
            }
            if let sc = srcColors {
                colors?.append(sc[o]); colors?.append(sc[o + 1]); colors?.append(sc[o + 2])
            }
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(indexCount)
        t = 0
        while t + 2 < indexCount {
            let a = Int(mesh.indices[t]), b = Int(mesh.indices[t + 1]), c = Int(mesh.indices[t + 2])
            t += 3
            guard a < vc, b < vc, c < vc else { continue }
            let ra = remap[a], rb = remap[b], rc = remap[c]
            if ra < 0 || rb < 0 || rc < 0 { continue }
            indices.append(UInt32(ra)); indices.append(UInt32(rb)); indices.append(UInt32(rc))
        }
        guard !indices.isEmpty else { return .empty }
        return TriMesh(positions: positions, normals: normals, colors: colors, indices: indices)
    }

    /// Lightweight decimation by greedy vertex clustering (approximate, not feature preserving).
    /// Returns a mesh with at most `targetTriangles` triangles when achievable without collapsing
    /// everything; otherwise the closest non-empty approximation. Topology and silhouette fidelity
    /// are not guaranteed - it exists to bound export size, not for CAD-grade results.
    public static func decimate(_ mesh: TriMesh, targetTriangles: Int) -> TriMesh {
        let vc = mesh.vertexCount
        let triCount = mesh.triangleCount
        guard targetTriangles > 0, triCount > targetTriangles, vc >= 4, mesh.positions.count == vc * 3, mesh.indices.count >= 3 else {
            return mesh
        }
        var bmin = Vec3(repeating: Float.greatestFiniteMagnitude)
        var bmax = Vec3(repeating: -Float.greatestFiniteMagnitude)
        for v in 0..<vc {
            let o = v * 3
            let p = Vec3(mesh.positions[o], mesh.positions[o + 1], mesh.positions[o + 2])
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return mesh }
            bmin = Vec3(Swift.min(bmin.x, p.x), Swift.min(bmin.y, p.y), Swift.min(bmin.z, p.z))
            bmax = Vec3(Swift.max(bmax.x, p.x), Swift.max(bmax.y, p.y), Swift.max(bmax.z, p.z))
        }
        let diag = max(vecLength(bmax - bmin), 1e-6)
        let targetVerts = Float(targetTriangles) * 0.5
        // Surface vertices scale roughly with resolution^2; adapt from there.
        var cellsPerAxis = max(targetVerts.squareRoot(), 1.0)
        var best: TriMesh? = nil
        var fallback: TriMesh? = nil // smallest non-empty result that still exceeds the target

        for _ in 0..<20 {
            let cellSize = diag / cellsPerAxis
            let candidate = cluster(mesh, bmin: bmin, cellSize: cellSize)
            let t = candidate.triangleCount
            if t == 0 {
                // Too coarse: increase resolution to recover triangles.
                cellsPerAxis *= 1.6
            } else if t <= targetTriangles {
                if t > (best?.triangleCount ?? 0) { best = candidate }
                if Float(t) >= Float(targetTriangles) * 0.65 { break }
                cellsPerAxis *= 1.25 // too aggressive: refine
            } else {
                if fallback == nil || t < fallback!.triangleCount { fallback = candidate }
                cellsPerAxis /= 1.5 // too many triangles: coarsen
            }
            if cellsPerAxis > 8192 || cellsPerAxis < 0.5 { break }
        }
        if let best = best, best.triangleCount > 0 { return best }
        if let fallback = fallback { return fallback }
        return mesh
    }

    /// Area-weighted vertex normals derived from triangle winding.
    public static func geometricNormals(positions: [Float], indices: [UInt32]) -> [Float] {
        let vc = positions.count / 3
        var normals = [Float](repeating: 0, count: vc * 3)
        guard vc > 0, indices.count >= 3 else { return normals }
        var t = 0
        while t + 2 < indices.count {
            let a = Int(indices[t]), b = Int(indices[t + 1]), c = Int(indices[t + 2])
            t += 3
            guard a < vc, b < vc, c < vc else { continue }
            let ia = a * 3, ib = b * 3, ic = c * 3
            let ax = positions[ia], ay = positions[ia + 1], az = positions[ia + 2]
            let e1 = Vec3(positions[ib] - ax, positions[ib + 1] - ay, positions[ib + 2] - az)
            let e2 = Vec3(positions[ic] - ax, positions[ic + 1] - ay, positions[ic + 2] - az)
            let fn = vecCross(e1, e2)
            normals[ia] += fn.x; normals[ia + 1] += fn.y; normals[ia + 2] += fn.z
            normals[ib] += fn.x; normals[ib + 1] += fn.y; normals[ib + 2] += fn.z
            normals[ic] += fn.x; normals[ic + 1] += fn.y; normals[ic + 2] += fn.z
        }
        for v in 0..<vc {
            let o = v * 3
            let n = vecNormalize(Vec3(normals[o], normals[o + 1], normals[o + 2]))
            if n.x != 0 || n.y != 0 || n.z != 0 {
                normals[o] = n.x; normals[o + 1] = n.y; normals[o + 2] = n.z
            } else {
                normals[o] = 0; normals[o + 1] = 1; normals[o + 2] = 0
            }
        }
        return normals
    }

    // MARK: - Vertex clustering

    private struct CellKey: Hashable {
        let x: Int32
        let y: Int32
        let z: Int32
    }

    private static func cluster(_ mesh: TriMesh, bmin: Vec3, cellSize: Float) -> TriMesh {
        let vc = mesh.vertexCount
        let inv = 1 / max(cellSize, 1e-9)
        let p = mesh.positions
        let srcNormals: [Float]? = (mesh.normals?.count == vc * 3) ? mesh.normals : nil
        let srcColors: [Float]? = (mesh.colors?.count == vc * 3) ? mesh.colors : nil

        var map = [CellKey: Int32](minimumCapacity: max(vc / 2, 16))
        var remap = [UInt32](repeating: 0, count: vc)
        var sums: [Float] = [] // 9 floats per cluster: position xyz, normal xyz, color xyz
        var counts: [Float] = []
        sums.reserveCapacity(min(vc, 4096) * 9)
        counts.reserveCapacity(min(vc, 4096))

        for v in 0..<vc {
            let o = v * 3
            let x = p[o], y = p[o + 1], z = p[o + 2]
            let key = CellKey(
                x: Int32(((x - bmin.x) * inv).rounded(.down)),
                y: Int32(((y - bmin.y) * inv).rounded(.down)),
                z: Int32(((z - bmin.z) * inv).rounded(.down))
            )
            let ci: Int32
            if let existing = map[key] {
                ci = existing
            } else {
                ci = Int32(counts.count)
                map[key] = ci
                sums.append(contentsOf: [Float](repeating: 0, count: 9))
                counts.append(0)
            }
            remap[v] = UInt32(ci)
            let so = Int(ci) * 9
            sums[so] += x; sums[so + 1] += y; sums[so + 2] += z
            if let sn = srcNormals {
                sums[so + 3] += sn[o]; sums[so + 4] += sn[o + 1]; sums[so + 5] += sn[o + 2]
            }
            if let sc = srcColors {
                sums[so + 6] += sc[o]; sums[so + 7] += sc[o + 1]; sums[so + 8] += sc[o + 2]
            }
            counts[Int(ci)] += 1
        }

        let newVC = counts.count
        var positions = [Float](repeating: 0, count: newVC * 3)
        var normals: [Float]? = srcNormals != nil ? [Float](repeating: 0, count: newVC * 3) : nil
        var colors: [Float]? = srcColors != nil ? [Float](repeating: 0, count: newVC * 3) : nil
        for ci in 0..<newVC {
            let so = ci * 9
            let d = ci * 3
            let invCount = 1 / counts[ci]
            positions[d] = sums[so] * invCount
            positions[d + 1] = sums[so + 1] * invCount
            positions[d + 2] = sums[so + 2] * invCount
            if normals != nil {
                let n = vecNormalize(Vec3(sums[so + 3], sums[so + 4], sums[so + 5]))
                normals![d] = n.x; normals![d + 1] = n.y; normals![d + 2] = n.z
            }
            if colors != nil {
                colors![d] = Swift.min(Swift.max(sums[so + 6] * invCount, 0), 1)
                colors![d + 1] = Swift.min(Swift.max(sums[so + 7] * invCount, 0), 1)
                colors![d + 2] = Swift.min(Swift.max(sums[so + 8] * invCount, 0), 1)
            }
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(mesh.indices.count)
        var seen = Set<UInt64>(minimumCapacity: mesh.indices.count / 3)
        var t = 0
        while t + 2 < mesh.indices.count {
            let a = Int(mesh.indices[t]), b = Int(mesh.indices[t + 1]), c = Int(mesh.indices[t + 2])
            t += 3
            guard a < vc, b < vc, c < vc else { continue }
            let ra = remap[a], rb = remap[b], rc = remap[c]
            if ra == rb || rb == rc || ra == rc { continue }
            // Deduplicate faces that collapsed onto the same cluster triple.
            let lo = Int32(Swift.min(ra, Swift.min(rb, rc)))
            let hi = Int32(Swift.max(ra, Swift.max(rb, rc)))
            let mid = Int32(Int32(ra) + Int32(rb) + Int32(rc) - lo - hi)
            let key = (UInt64(UInt32(bitPattern: lo)) << 42) | (UInt64(UInt32(bitPattern: mid)) << 21) | UInt64(UInt32(bitPattern: hi))
            if !seen.insert(key).inserted { continue }
            indices.append(ra); indices.append(rb); indices.append(rc)
        }

        if normals != nil {
            // Repair normals that cancelled out inside a cluster.
            let geo = geometricNormals(positions: positions, indices: indices)
            for ci in 0..<newVC {
                let d = ci * 3
                if normals![d] == 0 && normals![d + 1] == 0 && normals![d + 2] == 0 {
                    normals![d] = geo[d]; normals![d + 1] = geo[d + 1]; normals![d + 2] = geo[d + 2]
                }
            }
        }

        return TriMesh(positions: positions, normals: normals, colors: colors, indices: indices)
    }
}
