// Kit-B: dense truncated signed distance field (TSDF) fusion (Phase 2 contract).
// Pure Swift + Foundation only (Linux + iOS).
//
// Camera convention (matches the Core AI depth/pose decoder, OpenCV-style pinhole):
//   camera looks along +z, x right, y down; `depth` is metric z-depth along +z;
//   `u = fx * X / Z + cx`, `v = fy * Y / Z + cy` with pixel centres at integer coordinates.
//   `cameraToWorld` maps camera coordinates to world (metric, Sim(3)-anchored) coordinates.
//
// Field sign: tsdf = (depth - z_cam) / truncation, so negative is behind the observed
// surface (inside) and positive is in front of it (outside). Voxels never observed are
// masked out during extraction (cells touching them are skipped), so unobserved space
// never closes a surface or forms "skirt" walls at the rim of the scanned region.
import Foundation

public final class TSDFFusion {
    public let options: FusionOptions

    /// Hard cap on any grid dimension (and therefore on memory). The default keeps the
    /// TSDF + weight arrays at ~45 MB each (224^3 voxels); capped at 320 internally.
    public var maxGridDimension: Int = 224

    /// Classic TSDF free-space carving: voxels in front of a measured depth surface are
    /// driven to +1, which removes phantom surfaces when later views see behind them.
    public var carveFreeSpace: Bool = true

    /// Fraction of depth samples trimmed from each end of each axis when estimating bounds
    /// (rejects stray far/background samples without shrinking to the median).
    public var boundsTrimFraction: Float = 0.005

    public init(options: FusionOptions = .init()) {
        self.options = options
    }

    public func fuse(frames: [FusionFrame]) throws -> TriMesh {
        guard !frames.isEmpty else {
            throw ReconstructionError.fusionFailed("TSDF fusion requires at least one frame")
        }
        let requestedVoxel = options.voxelSize
        guard requestedVoxel.isFinite, requestedVoxel > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: invalid voxel size \(requestedVoxel)")
        }
        guard options.truncationVoxels.isFinite, options.truncationVoxels > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: invalid truncation \(options.truncationVoxels)")
        }
        guard options.minDepth.isFinite, options.maxDepth.isFinite, options.minDepth > 0, options.maxDepth > options.minDepth else {
            throw ReconstructionError.fusionFailed("TSDF fusion: invalid depth range [\(options.minDepth), \(options.maxDepth)]")
        }
        for (index, frame) in frames.enumerated() {
            let count = frame.width * frame.height
            guard frame.width > 1, frame.height > 1, frame.fx > 0, frame.fy > 0,
                  frame.fx.isFinite, frame.fy.isFinite, frame.cx.isFinite, frame.cy.isFinite else {
                throw ReconstructionError.fusionFailed("TSDF fusion: frame \(index) has invalid intrinsics or size")
            }
            guard frame.depth.count == count else {
                throw ReconstructionError.fusionFailed("TSDF fusion: frame \(index) depth has \(frame.depth.count) values, expected \(count)")
            }
            if let confidence = frame.confidence, confidence.count != count {
                throw ReconstructionError.fusionFailed("TSDF fusion: frame \(index) confidence has \(confidence.count) values, expected \(count)")
            }
        }

        let minDepth = options.minDepth
        let maxDepth = options.maxDepth
        let minConfidence = options.minConfidence
        let trimFraction = min(max(boundsTrimFraction, 0), 0.2)

        // --- 1. Bounds estimation from depth samples + camera centres -------------
        var xs: [Float] = []
        var ys: [Float] = []
        var zs: [Float] = []
        var camMin = Vec3(repeating: Float.greatestFiniteMagnitude)
        var camMax = Vec3(repeating: -Float.greatestFiniteMagnitude)
        let samplesPerFrame = 4096

        for frame in frames {
            let centre = frame.cameraToWorld.translation
            camMin = TSDFFusion.vmin(camMin, centre)
            camMax = TSDFFusion.vmax(camMax, centre)

            let count = frame.width * frame.height
            let stride = max(1, count / samplesPerFrame)
            let invFx = 1 / frame.fx
            let invFy = 1 / frame.fy
            let w = frame.width
            let depth = frame.depth
            let confidence = frame.confidence
            var pixel = 0
            while pixel < count {
                let d = depth[pixel]
                if d.isFinite && d >= minDepth && d <= maxDepth {
                    var valid = true
                    if let conf = confidence {
                        let c = conf[pixel]
                        if !c.isFinite || c < minConfidence { valid = false }
                    }
                    if valid {
                        let u = Float(pixel % w)
                        let v = Float(pixel / w)
                        let pc = Vec3((u - frame.cx) * d * invFx, (v - frame.cy) * d * invFy, d)
                        let pw = frame.cameraToWorld.transformPoint(pc)
                        if pw.x.isFinite && pw.y.isFinite && pw.z.isFinite {
                            xs.append(pw.x); ys.append(pw.y); zs.append(pw.z)
                        }
                    }
                }
                pixel += stride
            }
        }
        guard xs.count >= 8 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: only \(xs.count) valid depth samples")
        }
        xs.sort(); ys.sort(); zs.sort()
        let lo = Int(Float(xs.count - 1) * trimFraction)
        let hi = min(xs.count - 1, Int((Float(xs.count - 1) * (1 - trimFraction)).rounded(.up)))
        var gridMin = Vec3(xs[lo], ys[lo], zs[lo])
        var gridMax = Vec3(xs[hi], ys[hi], zs[hi])
        // Always keep the camera centres inside the volume (stable bounds, carving).
        gridMin = TSDFFusion.vmin(gridMin, camMin)
        gridMax = TSDFFusion.vmax(gridMax, camMax)

        let minExtent = max(requestedVoxel * 4, 1e-3)
        var extent = gridMax - gridMin
        if extent.x < minExtent { let c = 0.5 * (gridMin.x + gridMax.x); gridMin.x = c - 0.5 * minExtent; gridMax.x = c + 0.5 * minExtent }
        if extent.y < minExtent { let c = 0.5 * (gridMin.y + gridMax.y); gridMin.y = c - 0.5 * minExtent; gridMax.y = c + 0.5 * minExtent }
        if extent.z < minExtent { let c = 0.5 * (gridMin.z + gridMax.z); gridMin.z = c - 0.5 * minExtent; gridMax.z = c + 0.5 * minExtent }

        // Padding covers the full truncation band around the observed samples.
        var voxel = requestedVoxel
        var truncation = options.truncationVoxels * voxel
        var maxExtent = max(extent.x, max(extent.y, extent.z))
        let pad = max(3 * truncation, 0.02 * maxExtent) + voxel
        gridMin = gridMin - Vec3(repeating: pad)
        gridMax = gridMax + Vec3(repeating: pad)
        extent = gridMax - gridMin
        maxExtent = max(extent.x, max(extent.y, extent.z))

        // --- 2. Voxel size capping to bound memory --------------------------------
        let cap = max(16, min(maxGridDimension, 320))
        var nx = Int((extent.x / voxel).rounded(.up)) + 1
        var ny = Int((extent.y / voxel).rounded(.up)) + 1
        var nz = Int((extent.z / voxel).rounded(.up)) + 1
        let requestedMaxDim = max(nx, max(ny, nz))
        if requestedMaxDim > cap {
            // Coarsen the voxel so the longest axis spans `cap` samples.
            voxel = maxExtent / Float(cap - 1)
            truncation = options.truncationVoxels * voxel
            nx = min(cap, Int((extent.x / voxel).rounded(.up)) + 1)
            ny = min(cap, Int((extent.y / voxel).rounded(.up)) + 1)
            nz = min(cap, Int((extent.z / voxel).rounded(.up)) + 1)
        }
        guard voxel.isFinite, voxel > 0, truncation.isFinite, truncation > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: invalid voxel computation")
        }
        let origin = gridMin
        let total = nx * ny * nz
        guard total > 0, total <= 64_000_000 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: grid \(nx)x\(ny)x\(nz) is too large")
        }

        // --- 3. Integrate every frame into the dense volume -----------------------
        var tsdf = [Float](repeating: 0, count: total)
        var weight = [Float](repeating: 0, count: total)
        let sy = nx, sz = nx * ny
        let carve = carveFreeSpace

        for frame in frames {
            // World-space AABB of the view frustum clipped to the depth range.
            let near = max(minDepth, 0.02)
            let far = maxDepth
            let invFx = 1 / frame.fx
            let invFy = 1 / frame.fy
            let w = frame.width
            let h = frame.height
            let cx = frame.cx
            let cy = frame.cy
            var fMin = Vec3(repeating: Float.greatestFiniteMagnitude)
            var fMax = Vec3(repeating: -Float.greatestFiniteMagnitude)
            let us: (Float, Float) = (-0.5, Float(w) - 0.5)
            let vs: (Float, Float) = (-0.5, Float(h) - 0.5)
            for u in [us.0, us.1] {
                for v in [vs.0, vs.1] {
                    for d in [near, far] {
                        let pc = Vec3((u - cx) * d * invFx, (v - cy) * d * invFy, d)
                        let pw = frame.cameraToWorld.transformPoint(pc)
                        fMin = TSDFFusion.vmin(fMin, pw)
                        fMax = TSDFFusion.vmax(fMax, pw)
                    }
                }
            }
            let margin = truncation + voxel
            let ix0 = max(0, Int(((fMin.x - margin - origin.x) / voxel).rounded(.down)))
            let ix1 = min(nx - 1, Int(((fMax.x + margin - origin.x) / voxel).rounded(.up)))
            let iy0 = max(0, Int(((fMin.y - margin - origin.y) / voxel).rounded(.down)))
            let iy1 = min(ny - 1, Int(((fMax.y + margin - origin.y) / voxel).rounded(.up)))
            let iz0 = max(0, Int(((fMin.z - margin - origin.z) / voxel).rounded(.down)))
            let iz1 = min(nz - 1, Int(((fMax.z + margin - origin.z) / voxel).rounded(.up)))
            if ix0 > ix1 || iy0 > iy1 || iz0 > iz1 { continue }

            // Camera coordinates are affine in the voxel indices: cam = base + i*ax + j*ay + k*az.
            let inv = frame.cameraToWorld.inverse
            let m = inv.storage
            let ax = Vec3(m[0] * voxel, m[4] * voxel, m[8] * voxel)
            let ay = Vec3(m[1] * voxel, m[5] * voxel, m[9] * voxel)
            let az = Vec3(m[2] * voxel, m[6] * voxel, m[10] * voxel)
            let base = Vec3(
                m[0] * origin.x + m[1] * origin.y + m[2] * origin.z + m[3],
                m[4] * origin.x + m[5] * origin.y + m[6] * origin.z + m[7],
                m[8] * origin.x + m[9] * origin.y + m[10] * origin.z + m[11]
            )

            let depth = frame.depth
            let confidence = frame.confidence
            let fx = frame.fx, fy = frame.fy
            let wLimit = Float(w - 1), hLimit = Float(h - 1)

            var k = iz0
            while k <= iz1 {
                let planeK = base + az * Float(k) + ay * Float(iy0) + ax * Float(ix0)
                var j = iy0
                while j <= iy1 {
                    // Advance from the k-layer / iy0 anchor to the current row.
                    var c = planeK + ay * Float(j - iy0)
                    var idx = ix0 + j * sy + k * sz
                    var i = ix0
                    while i <= ix1 {
                        let cz = c.z
                        if cz > 1e-4 {
                            let invZ = 1 / cz
                            let uf = fx * c.x * invZ + cx
                            let vf = fy * c.y * invZ + cy
                            if uf >= 0 && uf <= wLimit && vf >= 0 && vf <= hLimit {
                                var ui = Int(uf + 0.5)
                                var vi = Int(vf + 0.5)
                                if ui > w - 1 { ui = w - 1 }
                                if vi > h - 1 { vi = h - 1 }
                                let pixel = ui + vi * w
                                let d = depth[pixel]
                                if d.isFinite && d >= minDepth && d <= maxDepth {
                                    var valid = true
                                    var wgt: Float = 1
                                    if let conf = confidence {
                                        let cv = conf[pixel]
                                        if !cv.isFinite || cv < minConfidence {
                                            valid = false
                                        } else {
                                            wgt = cv
                                        }
                                    } else if minConfidence > 1 {
                                        valid = false
                                    }
                                    if valid && wgt > 0 {
                                        let sdf = d - cz
                                        var value: Float = 0
                                        var update = false
                                        if sdf < truncation {
                                            if sdf > -truncation {
                                                value = sdf / truncation
                                                update = true
                                            }
                                        } else if carve {
                                            value = 1
                                            update = true
                                        }
                                        if update {
                                            let oldW = weight[idx]
                                            if oldW == 0 {
                                                tsdf[idx] = value
                                                weight[idx] = wgt
                                            } else {
                                                let newW = oldW + wgt
                                                tsdf[idx] = (tsdf[idx] * oldW + value * wgt) / newW
                                                weight[idx] = newW
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        c = c + ax
                        idx += 1
                        i += 1
                    }
                    j += 1
                }
                k += 1
            }
        }

        // Cells touching unobserved voxels are left out of the isosurface, so the truncated
        // band never closes into "skirt" walls against unobserved space. Weight is freed first.
        var observed = [Bool](repeating: false, count: total)
        for i in 0..<total where weight[i] > 0 {
            observed[i] = true
        }
        weight = []

        // --- 4. Surface extraction + cleanup --------------------------------------
        var mesh = try SurfaceNets.extract(field: tsdf, nx: nx, ny: ny, nz: nz, origin: origin, voxelSize: voxel, observed: observed)
        tsdf = []
        observed = []
        guard mesh.vertexCount > 0, mesh.triangleCount > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion produced an empty surface (grid \(nx)x\(ny)x\(nz), voxel \(voxel) m)")
        }

        mesh = MeshSmoothing.largestComponent(mesh)
        guard mesh.triangleCount > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: surface extraction left no connected component")
        }
        if options.taubinIterations > 0 {
            MeshSmoothing.taubin(&mesh, iterations: options.taubinIterations)
        }
        if let target = options.decimateToTargetTriangles, target > 0, mesh.triangleCount > target {
            mesh = MeshSmoothing.decimate(mesh, targetTriangles: target)
        }
        guard mesh.vertexCount > 0, mesh.triangleCount > 0 else {
            throw ReconstructionError.fusionFailed("TSDF fusion: cleanup removed all triangles")
        }
        return mesh
    }

    // MARK: - Small componentwise SIMD helpers (no `simd` module)

    @inline(__always) private static func vmin(_ a: Vec3, _ b: Vec3) -> Vec3 {
        Vec3(Swift.min(a.x, b.x), Swift.min(a.y, b.y), Swift.min(a.z, b.z))
    }

    @inline(__always) private static func vmax(_ a: Vec3, _ b: Vec3) -> Vec3 {
        Vec3(Swift.max(a.x, b.x), Swift.max(a.y, b.y), Swift.max(a.z, b.z))
    }
}
