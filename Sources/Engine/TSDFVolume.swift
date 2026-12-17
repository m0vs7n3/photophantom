import Foundation
import CoreGraphics
import simd

/// Spatial hash key for an 8x8x8 TSDF voxel brick.
struct BlockKey: Hashable {
    let x: Int32
    let y: Int32
    let z: Int32
}

/// Dense 8x8x8 voxel brick storing truncated signed distance, integration weight, and RGB color.
final class TSDFBlock {
    static let dim = 8
    static let voxelCount = 512 // 8 * 8 * 8

    var tsdf: [Float]
    var weight: [Float]
    var r: [Float]
    var g: [Float]
    var b: [Float]

    init() {
        self.tsdf = [Float](repeating: 1.0, count: Self.voxelCount)
        self.weight = [Float](repeating: 0.0, count: Self.voxelCount)
        self.r = [Float](repeating: 0.0, count: Self.voxelCount)
        self.g = [Float](repeating: 0.0, count: Self.voxelCount)
        self.b = [Float](repeating: 0.0, count: Self.voxelCount)
    }
}

/// Sparse block-hashed Truncated Signed Distance Function (TSDF) volume supporting dual-resolution
/// reconstruction, per-pixel stereo confidence weighting, free-space carving, and object focus cropping.
final class TSDFVolume {
    let voxelSize: Float
    let truncDist: Float
    let maxWeight: Float
    let maxBlocks: Int
    let minDepthMeters: Float
    let maxDepthMeters: Float

    private(set) var blocks: [BlockKey: TSDFBlock] = [:]

    var blockWorldSpan: Float {
        voxelSize * Float(TSDFBlock.dim)
    }

    init(
        voxelSize: Float = 0.025,
        truncDist: Float = 0.075,
        maxWeight: Float = 36.0,
        maxBlocks: Int = 28_000,
        minDepthMeters: Float = 0.25,
        maxDepthMeters: Float = 4.00
    ) {
        self.voxelSize = voxelSize
        self.truncDist = truncDist
        self.maxWeight = maxWeight
        self.maxBlocks = maxBlocks
        self.minDepthMeters = minDepthMeters
        self.maxDepthMeters = maxDepthMeters
    }

    convenience init(mode: ScanMode) {
        self.init(
            voxelSize: mode.voxelSize,
            truncDist: mode.truncDist,
            maxWeight: 36.0,
            maxBlocks: mode.maxBlocks,
            minDepthMeters: mode.minDepthMeters,
            maxDepthMeters: mode.maxDepthMeters
        )
    }

    func reset() {
        blocks.removeAll(keepingCapacity: false)
    }

    /// Fuses one metric depth + RGB frame (with optional confidence weights & object focus sphere)
    /// and performs free-space carving on previously allocated frustum bricks to eliminate ghosts.
    @discardableResult
    func integrate(
        depthMeters: [Float],
        confidenceWeights: [Float]? = nil,
        isMVSMask: [Bool]? = nil,
        rgb: [UInt8],
        width: Int,
        height: Int,
        rawWidth: Int,
        rawHeight: Int,
        intrinsics: simd_float3x3,
        cameraTransform: simd_float4x4,
        focusCenter: SIMD3<Float>? = nil,
        focusRadius: Float = 0.28
    ) -> Set<BlockKey> {
        // Optional silhouette edge pruning ONLY on non-MVS neural pixels (never erode crisp MVS edges)
        var effectiveDepth = depthMeters
        if width > 2 && height > 2 {
            for y in 1..<(height - 1) {
                let row = y * width
                for x in 1..<(width - 1) {
                    let i = row + x
                    let z = depthMeters[i]
                    guard z > 0 else { continue }
                    if isMVSMask?[i] == true { continue }
                    let l = depthMeters[i - 1], r = depthMeters[i + 1]
                    let u = depthMeters[i - width], d = depthMeters[i + width]
                    if l <= 0 || r <= 0 || u <= 0 || d <= 0 {
                        effectiveDepth[i] = 0
                        continue
                    }
                    let maxDiff = max(max(abs(z - l), abs(z - r)), max(abs(z - u), abs(z - d)))
                    if (maxDiff / z) > 0.22 {
                        effectiveDepth[i] = 0
                    }
                }
            }
        }
        let sx = Float(width) / Float(max(rawWidth, 1))
        let sy = Float(height) / Float(max(rawHeight, 1))
        let fx = intrinsics.columns.0.x * sx
        let fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx
        let cy = intrinsics.columns.2.y * sy

        let blockSpan = blockWorldSpan
        let invBlockSpan = 1.0 / blockSpan
        let pixelStride = voxelSize < 0.015 ? 1 : 2

        // Step 1: Identify candidate blocks near observed 3D surface hits
        var candidateKeys = Set<BlockKey>()
        candidateKeys.reserveCapacity(320)

        for v in stride(from: 2, to: height - 2, by: pixelStride) {
            let row = v * width
            for u in stride(from: 2, to: width - 2, by: pixelStride) {
                let d = effectiveDepth[row + u]
                guard d >= minDepthMeters && d <= maxDepthMeters else { continue }

                let xCam = (Float(u) - cx) / fx * d
                let yCam = -(Float(v) - cy) / fy * d
                let zCam = -d
                let pw4 = cameraTransform * SIMD4<Float>(xCam, yCam, zCam, 1.0)
                let pw = SIMD3<Float>(pw4.x, pw4.y, pw4.z)

                if let fc = focusCenter, simd_length(pw - fc) > focusRadius {
                    continue
                }

                let bx = Int32(floor(pw.x * invBlockSpan))
                let by = Int32(floor(pw.y * invBlockSpan))
                let bz = Int32(floor(pw.z * invBlockSpan))

                candidateKeys.insert(BlockKey(x: bx, y: by, z: bz))

                let localX = pw.x - Float(bx) * blockSpan
                let localY = pw.y - Float(by) * blockSpan
                let localZ = pw.z - Float(bz) * blockSpan
                if localX < truncDist { candidateKeys.insert(BlockKey(x: bx - 1, y: by, z: bz)) }
                if localX > blockSpan - truncDist { candidateKeys.insert(BlockKey(x: bx + 1, y: by, z: bz)) }
                if localY < truncDist { candidateKeys.insert(BlockKey(x: bx, y: by - 1, z: bz)) }
                if localY > blockSpan - truncDist { candidateKeys.insert(BlockKey(x: bx, y: by + 1, z: bz)) }
                if localZ < truncDist { candidateKeys.insert(BlockKey(x: bx, y: by, z: bz - 1)) }
                if localZ > blockSpan - truncDist { candidateKeys.insert(BlockKey(x: bx, y: by, z: bz + 1)) }
            }
        }

        // Step 2: Also queue already-allocated bricks inside view frustum for free-space carving
        let worldToCam = simd_inverse(cameraTransform)
        let blockHalfDiag = blockSpan * 0.87
        for key in blocks.keys where !candidateKeys.contains(key) {
            let centerW = SIMD3<Float>(
                (Float(key.x) + 0.5) * blockSpan,
                (Float(key.y) + 0.5) * blockSpan,
                (Float(key.z) + 0.5) * blockSpan
            )
            if let fc = focusCenter, simd_length(centerW - fc) > focusRadius + blockSpan {
                continue
            }
            let cc = worldToCam * SIMD4<Float>(centerW, 1.0)
            let zc = -cc.z
            guard zc >= max(0.05, minDepthMeters - blockHalfDiag) && zc <= maxDepthMeters + blockHalfDiag else { continue }
            let u = fx * (cc.x / max(zc, 0.1)) + cx
            let v = fy * (-cc.y / max(zc, 0.1)) + cy
            let pad = max(fx, fy) * blockHalfDiag / max(zc, 0.15)
            if u >= -pad && u <= Float(width) + pad && v >= -pad && v <= Float(height) + pad {
                candidateKeys.insert(key)
            }
        }

        guard !candidateKeys.isEmpty else { return [] }

        var dirtyBlocks = Set<BlockKey>()
        dirtyBlocks.reserveCapacity(candidateKeys.count)

        let maxX = Float(width - 2)
        let maxY = Float(height - 2)
        let inv255: Float = 1.0 / 255.0

        // Step 3: Project every voxel in candidate blocks into calibrated depth frame
        for key in candidateKeys {
            let isNewBlock = (blocks[key] == nil)
            if isNewBlock {
                if let fc = focusCenter {
                    let bCenter = SIMD3<Float>(
                        (Float(key.x) + 0.5) * blockSpan,
                        (Float(key.y) + 0.5) * blockSpan,
                        (Float(key.z) + 0.5) * blockSpan
                    )
                    if simd_length(bCenter - fc) > focusRadius + blockSpan { continue }
                }
                guard blocks.count < maxBlocks else { continue }
            }

            let block = blocks[key] ?? {
                let b = TSDFBlock()
                blocks[key] = b
                return b
            }()

            let originX = Float(key.x) * blockSpan + 0.5 * voxelSize
            let originY = Float(key.y) * blockSpan + 0.5 * voxelSize
            let originZ = Float(key.z) * blockSpan + 0.5 * voxelSize

            var modified = false
            for vz in 0..<TSDFBlock.dim {
                let wz = originZ + Float(vz) * voxelSize
                let zOff = vz * 64
                for vy in 0..<TSDFBlock.dim {
                    let wy = originY + Float(vy) * voxelSize
                    let yzOff = zOff + vy * 8
                    for vx in 0..<TSDFBlock.dim {
                        let wx = originX + Float(vx) * voxelSize
                        if let fc = focusCenter {
                            let dFocus = simd_length(SIMD3<Float>(wx, wy, wz) - fc)
                            if dFocus > focusRadius { continue }
                        }

                        let vc = worldToCam * SIMD4<Float>(wx, wy, wz, 1.0)
                        let zCam = -vc.z
                        guard zCam >= max(0.08, minDepthMeters - truncDist) && zCam <= maxDepthMeters + truncDist else { continue }

                        let u = fx * (vc.x / zCam) + cx
                        let v = fy * (-vc.y / zCam) + cy
                        guard u >= 1.0 && u <= maxX && v >= 1.0 && v <= maxY else { continue }

                        let ui = Int(u.rounded())
                        let vi = Int(v.rounded())
                        let pIdx = vi * width + ui
                        let d = effectiveDepth[pIdx]
                        guard d > 0 else { continue }

                        let sdf = d - zCam
                        guard sdf >= -truncDist else { continue }

                        let idx = yzOff + vx
                        let oldW = block.weight[idx]

                        let confW = confidenceWeights?[pIdx] ?? 1.0
                        if sdf > 1.5 * truncDist {
                            // Gentle free-space carving: never let low-confidence neural prior erase MVS surfaces
                            guard oldW > 0 && (confW >= 2.0 || oldW < 2.2) else { continue }
                            let carveW: Float = 0.14
                            let newW = min(maxWeight, oldW + carveW)
                            block.tsdf[idx] = (block.tsdf[idx] * oldW + 1.0 * carveW) / newW
                            block.weight[idx] = newW
                            modified = true
                        } else {
                            // Surface band TSDF weighted by MVS confidence * inverse-square camera distance
                            let normalizedTSDF = max(-1.0, min(1.0, sdf / truncDist))
                            let distW = min(1.0, 1.8 / (zCam * zCam + 1.0))
                            let baseW = confW * distW
                            let newW = min(maxWeight, oldW + baseW)
                            block.tsdf[idx] = (block.tsdf[idx] * oldW + normalizedTSDF * baseW) / newW
                            block.weight[idx] = newW

                            let rgbBase = pIdx * 3
                            let rr = Float(rgb[rgbBase]) * inv255
                            let gg = Float(rgb[rgbBase + 1]) * inv255
                            let bb = Float(rgb[rgbBase + 2]) * inv255
                            block.r[idx] = (block.r[idx] * oldW + rr * baseW) / newW
                            block.g[idx] = (block.g[idx] * oldW + gg * baseW) / newW
                            block.b[idx] = (block.b[idx] * oldW + bb * baseW) / newW
                            modified = true
                        }
                    }
                }
            }

            if modified {
                dirtyBlocks.insert(key)
            }
        }

        return dirtyBlocks
    }

    /// Samples visible surface voxel centers in the current camera frustum for Model-to-Frame self-anchoring.
    func sampleVisibleSurfacePoints(
        cameraTransform: simd_float4x4,
        intrinsics: simd_float3x3,
        rawWidth: Int,
        rawHeight: Int,
        maxPoints: Int = 350
    ) -> [SIMD3<Float>] {
        guard !blocks.isEmpty else { return [] }
        let worldToCam = simd_inverse(cameraTransform)
        let blockSpan = blockWorldSpan
        let fx = intrinsics.columns.0.x
        let fy = intrinsics.columns.1.y
        let cx = intrinsics.columns.2.x
        let cy = intrinsics.columns.2.y
        let fw = Float(rawWidth)
        let fh = Float(rawHeight)

        var points: [SIMD3<Float>] = []
        points.reserveCapacity(maxPoints)

        for (key, block) in blocks {
            let centerW = SIMD3<Float>(
                (Float(key.x) + 0.5) * blockSpan,
                (Float(key.y) + 0.5) * blockSpan,
                (Float(key.z) + 0.5) * blockSpan
            )
            let cc = worldToCam * SIMD4<Float>(centerW, 1.0)
            let zc = -cc.z
            guard zc >= max(0.08, minDepthMeters - 0.1) && zc <= maxDepthMeters + 0.25 else { continue }

            let originX = Float(key.x) * blockSpan + 0.5 * voxelSize
            let originY = Float(key.y) * blockSpan + 0.5 * voxelSize
            let originZ = Float(key.z) * blockSpan + 0.5 * voxelSize

            for vz in stride(from: 0, to: 8, by: 2) {
                let wz = originZ + Float(vz) * voxelSize
                let zOff = vz * 64
                for vy in stride(from: 0, to: 8, by: 2) {
                    let wy = originY + Float(vy) * voxelSize
                    let yzOff = zOff + vy * 8
                    for vx in stride(from: 0, to: 8, by: 2) {
                        let idx = yzOff + vx
                        if block.weight[idx] < 1.8 || abs(block.tsdf[idx]) > 0.25 { continue }
                        let wx = originX + Float(vx) * voxelSize
                        let vc = worldToCam * SIMD4<Float>(wx, wy, wz, 1.0)
                        let zCam = -vc.z
                        guard zCam >= minDepthMeters && zCam <= maxDepthMeters else { continue }
                        let u = fx * (vc.x / zCam) + cx
                        let v = fy * (-vc.y / zCam) + cy
                        if u >= fw * 0.05 && u <= fw * 0.95 && v >= fh * 0.05 && v <= fh * 0.95 {
                            points.append(SIMD3<Float>(wx, wy, wz))
                            if points.count >= maxPoints { return points }
                        }
                    }
                }
            }
        }
        return points
    }

    /// Reads TSDF + RGB at global integer voxel indices across block boundaries.
    @inline(__always)
    func sampleVoxel(gx: Int32, gy: Int32, gz: Int32) -> (tsdf: Float, weight: Float, r: Float, g: Float, b: Float)? {
        let bx = gx >= 0 ? (gx >> 3) : ((gx - 7) / 8)
        let by = gy >= 0 ? (gy >> 3) : ((gy - 7) / 8)
        let bz = gz >= 0 ? (gz >> 3) : ((gz - 7) / 8)

        guard let block = blocks[BlockKey(x: bx, y: by, z: bz)] else { return nil }
        let lx = Int(gx - bx * 8)
        let ly = Int(gy - by * 8)
        let lz = Int(gz - bz * 8)
        let idx = lz * 64 + ly * 8 + lx
        return (block.tsdf[idx], block.weight[idx], block.r[idx], block.g[idx], block.b[idx])
    }

    /// Renders a compact 2D top-down colored coverage map around the camera for the live bottom-left minimap.
    func renderTopDownMinimap(
        cameraPos: SIMD3<Float>,
        radiusMeters: Float = 5.5,
        size: Int = 160
    ) -> CGImage? {
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        for i in 0..<(size * size) {
            pixels[i * 4 + 0] = 24
            pixels[i * 4 + 1] = 28
            pixels[i * 4 + 2] = 34
            pixels[i * 4 + 3] = 255
        }

        var bestY = [Float](repeating: -1e9, count: size * size)
        let invScale = Float(size) / (2.0 * radiusMeters)
        let half = Float(size) * 0.5
        let blockSpan = blockWorldSpan

        for (key, block) in blocks {
            let bxWorld = Float(key.x) * blockSpan
            let bzWorld = Float(key.z) * blockSpan
            if abs(bxWorld + blockSpan * 0.5 - cameraPos.x) > radiusMeters + blockSpan { continue }
            if abs(bzWorld + blockSpan * 0.5 - cameraPos.z) > radiusMeters + blockSpan { continue }

            let originX = bxWorld + 0.5 * voxelSize
            let originY = Float(key.y) * blockSpan + 0.5 * voxelSize
            let originZ = bzWorld + 0.5 * voxelSize

            for vz in stride(from: 0, to: 8, by: 1) {
                let wz = originZ + Float(vz) * voxelSize
                let zIdx = vz * 64
                for vy in stride(from: 0, to: 8, by: 2) {
                    let wy = originY + Float(vy) * voxelSize
                    if wy > cameraPos.y + 1.1 || wy < cameraPos.y - 2.4 { continue }
                    let yzIdx = zIdx + vy * 8
                    for vx in 0..<8 {
                        let idx = yzIdx + vx
                        if block.weight[idx] < 1.2 || abs(block.tsdf[idx]) > 0.45 { continue }
                        let wx = originX + Float(vx) * voxelSize
                        let ix = Int((half + (wx - cameraPos.x) * invScale).rounded())
                        let iy = Int((half + (wz - cameraPos.z) * invScale).rounded())
                        guard ix >= 0 && ix < size && iy >= 0 && iy < size else { continue }
                        let p = iy * size + ix
                        if wy > bestY[p] {
                            bestY[p] = wy
                            pixels[p * 4 + 0] = UInt8(min(255, max(0, Int(block.r[idx] * 255.0))))
                            pixels[p * 4 + 1] = UInt8(min(255, max(0, Int(block.g[idx] * 255.0))))
                            pixels[p * 4 + 2] = UInt8(min(255, max(0, Int(block.b[idx] * 255.0))))
                            pixels[p * 4 + 3] = 255
                        }
                    }
                }
            }
        }

        let cfData = Data(pixels) as CFData
        guard let provider = CGDataProvider(data: cfData) else { return nil }
        return CGImage(
            width: size,
            height: size,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: size * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }
}
