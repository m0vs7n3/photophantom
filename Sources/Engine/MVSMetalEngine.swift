import Foundation
import Metal
import simd

/// Input frame prepared at MVS working resolution (384x288) for GPU Plane Sweep + Geometric Consistency.
struct MVSKeyframeInput {
    let rgba: [UInt8]                // 384 * 288 * 4 RGBA8
    let neuralMetricDepth: [Float]   // 384 * 288 in meters (from Metric Indoor CoreML model)
    let cameraTransform: simd_float4x4
    let intrinsics: simd_float3x3    // For rawWidth x rawHeight
    let rawWidth: Int
    let rawHeight: Int
}

/// Output dense metric depth & fusion confidence produced for one keyframe.
struct MVSDenseFrame {
    let width: Int
    let height: Int
    let depthMeters: [Float]
    let confidenceWeights: [Float]
    let isMVSVerified: [Bool]
    let rgb: [UInt8]                 // 384 * 288 * 3 RGB8
    let mvsVerifiedCount: Int
}

/// Exact Swift mirror of Metal `struct MVSParams` (keep 16-byte struct alignment identical!).
private struct MVSParamsGPU {
    var refToNbr: (simd_float4x4, simd_float4x4, simd_float4x4, simd_float4x4)
    var nbrToRef: (simd_float4x4, simd_float4x4, simd_float4x4, simd_float4x4)
    var intrinsics: SIMD4<Float>
    var width: UInt32
    var height: UInt32
    var numNbrs: UInt32
    var isObjectMode: UInt32
    var minDepth: Float
    var maxDepth: Float
    var focusDist: Float
    var padding: Float = 0
}

/// Portable Apple Metal GPU Multi-View Stereo + Locally-Anchored Metric Neural Depth Fusion Engine.
final class MVSMetalEngine {
    static let mvsWidth = 384
    static let mvsHeight = 288

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let sweepPSO: MTLComputePipelineState
    private let consistPSO: MTLComputePipelineState
    private let bilateralPSO: MTLComputePipelineState

    init(metalSourcePath: String? = nil) throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw NSError(domain: "PhotoPhantom.MVSMetal", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Metal GPU device unavailable."
            ])
        }
        self.device = dev
        self.commandQueue = queue

        let lib: MTLLibrary
        if let path = metalSourcePath, FileManager.default.fileExists(atPath: path) {
            let src = try String(contentsOfFile: path, encoding: .utf8)
            lib = try dev.makeLibrary(source: src, options: nil)
        } else if let url = Bundle.main.url(forResource: "MVSMetalKernels", withExtension: "txt")
                    ?? Bundle.main.url(forResource: "MVS", withExtension: "metal"),
                  let src = try? String(contentsOf: url, encoding: .utf8) {
            lib = try dev.makeLibrary(source: src, options: nil)
        } else if let defLib = dev.makeDefaultLibrary(),
                  defLib.functionNames.contains("mvs_plane_sweep") {
            lib = defLib
        } else {
            throw NSError(domain: "PhotoPhantom.MVSMetal", code: -2, userInfo: [
                NSLocalizedDescriptionKey: "Could not load MVS.metal kernels."
            ])
        }

        guard let f1 = lib.makeFunction(name: "mvs_plane_sweep"),
              let f2 = lib.makeFunction(name: "mvs_geometric_consistency"),
              let f3 = lib.makeFunction(name: "joint_bilateral_depth_filter") else {
            throw NSError(domain: "PhotoPhantom.MVSMetal", code: -3, userInfo: [
                NSLocalizedDescriptionKey: "Missing required Metal compute kernel."
            ])
        }

        self.sweepPSO = try dev.makeComputePipelineState(function: f1)
        self.consistPSO = try dev.makeComputePipelineState(function: f2)
        self.bilateralPSO = try dev.makeComputePipelineState(function: f3)
    }

    func computeFusedDepths(
        keyframes: [MVSKeyframeInput],
        mode: ScanMode,
        focusCenter: SIMD3<Float>? = nil,
        tuning: AITuningProfile? = nil
    ) -> [MVSDenseFrame] {
        let n = keyframes.count
        guard n > 0 else { return [] }
        let w = Self.mvsWidth
        let h = Self.mvsHeight
        let pixCount = w * h

        // Extract RGB8 arrays directly from RGBA8
        let rgbList: [[UInt8]] = keyframes.map { kf in
            var out = [UInt8](repeating: 0, count: pixCount * 3)
            for i in 0..<pixCount {
                out[i * 3 + 0] = kf.rgba[i * 4 + 0]
                out[i * 3 + 1] = kf.rgba[i * 4 + 1]
                out[i * 3 + 2] = kf.rgba[i * 4 + 2]
            }
            return out
        }

        // Single-frame fallback without neighbors
        if n < 2 {
            return keyframes.enumerated().map { idx, kf in
                let wArr = [Float](repeating: 1.0, count: pixCount)
                let mArr = [Bool](repeating: false, count: pixCount)
                return MVSDenseFrame(
                    width: w, height: h, depthMeters: kf.neuralMetricDepth,
                    confidenceWeights: wArr, isMVSVerified: mArr,
                    rgb: rgbList[idx], mvsVerifiedCount: 0
                )
            }
        }

        // Allocate GPU textures for all keyframes
        var rgbaTexs: [MTLTexture] = []
        var priorTexs: [MTLTexture] = []
        var depthMVSTexs: [MTLTexture] = []
        var confMVSTexs: [MTLTexture] = []
        var verifiedTexs: [MTLTexture] = []

        for kf in keyframes {
            rgbaTexs.append(makeRGBA8Texture(bytes: kf.rgba, width: w, height: h))
            priorTexs.append(makeR32FTexture(floats: kf.neuralMetricDepth, width: w, height: h))
            depthMVSTexs.append(makeR32FTexture(floats: nil, width: w, height: h))
            confMVSTexs.append(makeR32FTexture(floats: nil, width: w, height: h))
            verifiedTexs.append(makeR32FTexture(floats: nil, width: w, height: h))
        }

        // Choose up to 4 neighboring keyframes with healthy stereo baseline & shared heading
        let nbrSets: [[Int]] = (0..<n).map { refIdx in
            selectNeighbors(for: refIdx, keyframes: keyframes, mode: mode)
        }

        // Prepare uniform parameters per keyframe
        var paramsList: [MVSParamsGPU] = []
        for k in 0..<n {
            let ref = keyframes[k]
            let sx = Float(w) / Float(max(ref.rawWidth, 1))
            let sy = Float(h) / Float(max(ref.rawHeight, 1))
            let intr = SIMD4<Float>(
                ref.intrinsics.columns.0.x * sx,
                ref.intrinsics.columns.1.y * sy,
                ref.intrinsics.columns.2.x * sx,
                ref.intrinsics.columns.2.y * sy
            )
            let refInv = simd_inverse(ref.cameraTransform)
            let nbrs = nbrSets[k]

            var r2n = [simd_float4x4](repeating: matrix_identity_float4x4, count: 4)
            var n2r = [simd_float4x4](repeating: matrix_identity_float4x4, count: 4)
            for (slot, nIdx) in nbrs.prefix(4).enumerated() {
                let nbr = keyframes[nIdx]
                r2n[slot] = simd_inverse(nbr.cameraTransform) * ref.cameraTransform
                n2r[slot] = refInv * nbr.cameraTransform
            }

            let camPos = SIMD3<Float>(ref.cameraTransform.columns.3.x, ref.cameraTransform.columns.3.y, ref.cameraTransform.columns.3.z)
            let fDist: Float = focusCenter.map { simd_length($0 - camPos) } ?? 0.45

            paramsList.append(MVSParamsGPU(
                refToNbr: (r2n[0], r2n[1], r2n[2], r2n[3]),
                nbrToRef: (n2r[0], n2r[1], n2r[2], n2r[3]),
                intrinsics: intr,
                width: UInt32(w),
                height: UInt32(h),
                numNbrs: UInt32(min(4, nbrs.count)),
                isObjectMode: (mode == .object) ? 1 : 0,
                minDepth: mode.minDepthMeters,
                maxDepth: mode.maxDepthMeters,
                focusDist: fDist
            ))
        }

        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (w + 15) / 16, height: (h + 15) / 16, depth: 1)

        // Dispatch Pass 1 (Plane Sweep) & Pass 2 (Geometric Consistency) across all frames on GPU
        if let cmd1 = commandQueue.makeCommandBuffer(),
           let enc1 = cmd1.makeComputeCommandEncoder() {
            enc1.setComputePipelineState(sweepPSO)
            for k in 0..<n {
                let nbrs = nbrSets[k]
                var p = paramsList[k]
                enc1.setBytes(&p, length: MemoryLayout<MVSParamsGPU>.stride, index: 0)
                enc1.setTexture(rgbaTexs[k], index: 0)
                enc1.setTexture(rgbaTexs[nbrs.count > 0 ? nbrs[0] : k], index: 1)
                enc1.setTexture(rgbaTexs[nbrs.count > 1 ? nbrs[1] : k], index: 2)
                enc1.setTexture(rgbaTexs[nbrs.count > 2 ? nbrs[2] : k], index: 3)
                enc1.setTexture(rgbaTexs[nbrs.count > 3 ? nbrs[3] : k], index: 4)
                enc1.setTexture(priorTexs[k], index: 5)
                enc1.setTexture(depthMVSTexs[k], index: 6)
                enc1.setTexture(confMVSTexs[k], index: 7)
                enc1.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            }
            enc1.endEncoding()
            cmd1.commit()
            cmd1.waitUntilCompleted()
        }

        if let cmd2 = commandQueue.makeCommandBuffer(),
           let enc2 = cmd2.makeComputeCommandEncoder() {
            enc2.setComputePipelineState(consistPSO)
            for k in 0..<n {
                let nbrs = nbrSets[k]
                var p = paramsList[k]
                enc2.setBytes(&p, length: MemoryLayout<MVSParamsGPU>.stride, index: 0)
                enc2.setTexture(depthMVSTexs[k], index: 0)
                enc2.setTexture(confMVSTexs[k], index: 1)
                enc2.setTexture(depthMVSTexs[nbrs.count > 0 ? nbrs[0] : k], index: 2)
                enc2.setTexture(depthMVSTexs[nbrs.count > 1 ? nbrs[1] : k], index: 3)
                enc2.setTexture(depthMVSTexs[nbrs.count > 2 ? nbrs[2] : k], index: 4)
                enc2.setTexture(depthMVSTexs[nbrs.count > 3 ? nbrs[3] : k], index: 5)
                enc2.setTexture(verifiedTexs[k], index: 6)
                enc2.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            }
            enc2.endEncoding()
            cmd2.commit()
            cmd2.waitUntilCompleted()
        }

        // Pass 3: Estimate global median affine depth calibration from well-constrained frames
        // so low-texture frames pointing at blank walls inherit accurate metric scale too.
        var allVerified: [[Float]] = []
        var frameCalibs: [(nPairs: Int, globA: Float, globB: Float)] = []
        allVerified.reserveCapacity(n)
        frameCalibs.reserveCapacity(n)

        for k in 0..<n {
            let mvsVerified = readR32FTexture(verifiedTexs[k], width: w, height: h)
            allVerified.append(mvsVerified)
            frameCalibs.append(fitGlobalAffineScale(
                verifiedMVS: mvsVerified,
                neuralPrior: keyframes[k].neuralMetricDepth,
                width: w, height: h,
                minDepth: mode.minDepthMeters,
                maxDepth: mode.maxDepthMeters
            ))
        }

        let strongAs = frameCalibs.filter { $0.nPairs >= 80 }.map { $0.globA }.sorted()
        let strongBs = frameCalibs.filter { $0.nPairs >= 80 }.map { $0.globB }.sorted()
        let fallbackA: Float = strongAs.isEmpty ? 1.0 : strongAs[strongAs.count / 2]
        let fallbackB: Float = strongBs.isEmpty ? 0.0 : strongBs[strongBs.count / 2]
        let priorTrustWeight = tuning?.priorTrustWeight ?? 1.0

        // Pass 4: MVS-Anchored Spatially-Varying Residual Alignment + Pass 5 GPU Bilateral Filter
        var mergedTexs: [MTLTexture] = []
        var filteredTexs: [MTLTexture] = []
        var verifiedLists: [[Float]] = []
        var verifiedCounts: [Int] = []
        var isMVSMasks: [[Bool]] = []

        for k in 0..<n {
            let mvsVerified = allVerified[k]
            let prior = keyframes[k].neuralMetricDepth
            let calib = frameCalibs[k]
            let useA = (calib.nPairs >= 40) ? calib.globA : fallbackA
            let useB = (calib.nPairs >= 40) ? calib.globB : fallbackB
            let (aligned, confWeights, mvsMask, mvsCount) = anchorPriorToVerifiedMVS(
                verifiedMVS: mvsVerified,
                neuralPrior: prior,
                globA: useA,
                globB: useB,
                hasScanCalib: !strongAs.isEmpty,
                priorTrustWeight: priorTrustWeight,
                width: w,
                height: h,
                minDepth: mode.minDepthMeters,
                maxDepth: mode.maxDepthMeters
            )
            verifiedLists.append(confWeights)
            verifiedCounts.append(mvsCount)
            isMVSMasks.append(mvsMask)
            mergedTexs.append(makeR32FTexture(floats: aligned, width: w, height: h))
            filteredTexs.append(makeR32FTexture(floats: nil, width: w, height: h))
        }

        if let cmd3 = commandQueue.makeCommandBuffer(),
           let enc3 = cmd3.makeComputeCommandEncoder() {
            enc3.setComputePipelineState(bilateralPSO)
            for k in 0..<n {
                var p = paramsList[k]
                enc3.setBytes(&p, length: MemoryLayout<MVSParamsGPU>.stride, index: 0)
                enc3.setTexture(mergedTexs[k], index: 0)
                enc3.setTexture(rgbaTexs[k], index: 1)
                enc3.setTexture(filteredTexs[k], index: 2)
                enc3.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            }
            enc3.endEncoding()
            cmd3.commit()
            cmd3.waitUntilCompleted()
        }

        var results: [MVSDenseFrame] = []
        results.reserveCapacity(n)
        for k in 0..<n {
            let filtered = readR32FTexture(filteredTexs[k], width: w, height: h)
            results.append(MVSDenseFrame(
                width: w,
                height: h,
                depthMeters: filtered,
                confidenceWeights: verifiedLists[k],
                isMVSVerified: isMVSMasks[k],
                rgb: rgbList[k],
                mvsVerifiedCount: verifiedCounts[k]
            ))
        }
        return results
    }

    private func selectNeighbors(for refIdx: Int, keyframes: [MVSKeyframeInput], mode: ScanMode) -> [Int] {
        let ref = keyframes[refIdx]
        let refPos = SIMD3<Float>(ref.cameraTransform.columns.3.x, ref.cameraTransform.columns.3.y, ref.cameraTransform.columns.3.z)
        let refFwd = -SIMD3<Float>(ref.cameraTransform.columns.2.x, ref.cameraTransform.columns.2.y, ref.cameraTransform.columns.2.z)
        let minB: Float = (mode == .object) ? 0.05 : 0.14
        let idealB: Float = (mode == .object) ? 0.18 : 0.42

        var scored: [(idx: Int, score: Float)] = []
        for (j, cand) in keyframes.enumerated() where j != refIdx {
            let cPos = SIMD3<Float>(cand.cameraTransform.columns.3.x, cand.cameraTransform.columns.3.y, cand.cameraTransform.columns.3.z)
            let cFwd = -SIMD3<Float>(cand.cameraTransform.columns.2.x, cand.cameraTransform.columns.2.y, cand.cameraTransform.columns.2.z)
            let dist = simd_length(cPos - refPos)
            let cosA = simd_dot(simd_normalize(refFwd), simd_normalize(cFwd))
            guard dist >= minB && dist <= 1.5 && cosA > 0.35 else { continue }
            let baselineScore = exp(-abs(dist - idealB) / max(0.05, idealB))
            let temporalScore = 1.0 / (1.0 + 0.06 * Float(abs(j - refIdx)))
            scored.append((j, baselineScore * cosA * (0.55 + 0.45 * temporalScore)))
        }
        scored.sort { $0.score > $1.score }
        var picks = scored.prefix(4).map { $0.idx }
        if picks.isEmpty {
            for off in [-2, -1, 1, 2] {
                let j = refIdx + off
                if j >= 0 && j < keyframes.count && j != refIdx { picks.append(j) }
            }
        }
        return Array(picks.prefix(4))
    }

    private func fitGlobalAffineScale(
        verifiedMVS: [Float],
        neuralPrior: [Float],
        width: Int,
        height: Int,
        minDepth: Float,
        maxDepth: Float
    ) -> (nPairs: Int, globA: Float, globB: Float) {
        let count = width * height
        var pairs: [(zMVS: Float, zPrior: Float)] = []
        var ratios: [Float] = []
        for i in 0..<count {
            let zm = verifiedMVS[i]
            let zp = neuralPrior[i]
            if zm >= minDepth && zm <= maxDepth && zp > 0.15 {
                pairs.append((zm, zp))
                ratios.append(zm / zp)
            }
        }
        guard pairs.count >= 24 else { return (pairs.count, 1.0, 0.0) }
        ratios.sort()
        let medRatio = max(0.30, min(3.00, ratios[ratios.count / 2]))
        var sumX = 0.0, sumY = 0.0, sumXX = 0.0, sumXY = 0.0
        var inliers = 0
        for p in pairs {
            let r = p.zMVS / p.zPrior
            guard r >= 0.55 * medRatio && r <= 1.65 * medRatio else { continue }
            let x = Double(1.0 / p.zPrior)
            let y = Double(1.0 / p.zMVS)
            sumX += x; sumY += y; sumXX += x * x; sumXY += x * y
            inliers += 1
        }
        if inliers >= 20 {
            let dn = Double(inliers)
            let denom = dn * sumXX - sumX * sumX
            if abs(denom) > 1e-8 {
                let a = (dn * sumXY - sumX * sumY) / denom
                let b = (sumY - a * sumX) / dn
                if a >= 0.30 && a <= 3.00 && abs(b) <= 0.02 {
                    return (pairs.count, Float(a), Float(b))
                }
            }
        }
        return (pairs.count, 1.0 / medRatio, 0.0)
    }

    /// Anchors monocular neural metric depth onto MVS-verified pixels using outlier-trimmed affine
    /// inverse-depth fit plus a smooth 12x9 spatially-varying residual multiplier field.
    private func anchorPriorToVerifiedMVS(
        verifiedMVS: [Float],
        neuralPrior: [Float],
        globA: Float,
        globB: Float,
        hasScanCalib: Bool,
        priorTrustWeight: Float = 1.0,
        width: Int,
        height: Int,
        minDepth: Float,
        maxDepth: Float
    ) -> (depth: [Float], weights: [Float], isMVS: [Bool], mvsCount: Int) {
        let count = width * height
        var outDepth = [Float](repeating: 0, count: count)
        var outWeight = [Float](repeating: 1.0, count: count)
        var outMask = [Bool](repeating: false, count: count)

        var pairs: [(idx: Int, zMVS: Float, zPrior: Float)] = []
        pairs.reserveCapacity(count / 3)
        for i in 0..<count {
            let zm = verifiedMVS[i]
            let zp = neuralPrior[i]
            if zm >= minDepth && zm <= maxDepth && zp > 0.15 {
                pairs.append((i, zm, zp))
            }
        }

        let nPairs = pairs.count

        // Compute 12x9 spatially-varying scale ratio correction regularized toward 1.0
        let gridW = 12
        let gridH = 9
        var cellLogs = [[Float]](repeating: [], count: gridW * gridH)
        for p in pairs {
            let x = p.idx % width
            let y = p.idx / width
            let gx = min(gridW - 1, (x * gridW) / width)
            let gy = min(gridH - 1, (y * gridH) / height)
            let predInv = globA * (1.0 / p.zPrior) + globB
            if predInv > 0.12 {
                let predZ = 1.0 / predInv
                let ratio = max(0.65, min(1.50, p.zMVS / predZ))
                cellLogs[gy * gridW + gx].append(ratio)
            }
        }

        var cellMult = [Float](repeating: 1.0, count: gridW * gridH)
        var cellFilled = [Bool](repeating: false, count: gridW * gridH)
        for c in 0..<(gridW * gridH) where cellLogs[c].count >= 3 {
            let s = cellLogs[c].sorted()
            let med = s[s.count / 2]
            let alpha = min(1.0, Float(cellLogs[c].count) / 10.0)
            cellMult[c] = alpha * med + (1.0 - alpha) * 1.0
            cellFilled[c] = true
        }

        // Diffuse populated MVS residual multipliers across textureless walls/surfaces
        for _ in 0..<6 {
            var nextMult = cellMult
            var nextFilled = cellFilled
            for gy in 0..<gridH {
                for gx in 0..<gridW {
                    let c = gy * gridW + gx
                    if cellFilled[c] { continue }
                    var sumM: Float = 0
                    var cnt = 0
                    if gx > 0 && cellFilled[c - 1] { sumM += cellMult[c - 1]; cnt += 1 }
                    if gx + 1 < gridW && cellFilled[c + 1] { sumM += cellMult[c + 1]; cnt += 1 }
                    if gy > 0 && cellFilled[c - gridW] { sumM += cellMult[c - gridW]; cnt += 1 }
                    if gy + 1 < gridH && cellFilled[c + gridW] { sumM += cellMult[c + gridW]; cnt += 1 }
                    if cnt > 0 {
                        nextMult[c] = sumM / Float(cnt)
                        nextFilled[c] = true
                    }
                }
            }
            cellMult = nextMult
            cellFilled = nextFilled
        }

        let hasStrongMVS = nPairs >= 80
        for y in 0..<height {
            let row = y * width
            let fy = (Float(y) + 0.5) / Float(height) * Float(gridH) - 0.5
            let y0 = max(0, min(gridH - 1, Int(floor(fy))))
            let y1 = min(gridH - 1, y0 + 1)
            let wy = max(0.0, min(1.0, fy - Float(y0)))

            for x in 0..<width {
                let idx = row + x
                let zm = verifiedMVS[idx]
                if zm >= minDepth && zm <= maxDepth {
                    outDepth[idx] = zm
                    outWeight[idx] = 5.0
                    outMask[idx] = true
                    continue
                }

                let zp = neuralPrior[idx]
                guard zp > 0.15 else { continue }
                let invZ = globA * (1.0 / zp) + globB
                guard invZ > 0.10 else { continue }
                var zAligned = 1.0 / invZ

                if nPairs >= 24 {
                    let fx = (Float(x) + 0.5) / Float(width) * Float(gridW) - 0.5
                    let x0 = max(0, min(gridW - 1, Int(floor(fx))))
                    let x1 = min(gridW - 1, x0 + 1)
                    let wx = max(0.0, min(1.0, fx - Float(x0)))

                    let m00 = cellMult[y0 * gridW + x0]
                    let m10 = cellMult[y0 * gridW + x1]
                    let m01 = cellMult[y1 * gridW + x0]
                    let m11 = cellMult[y1 * gridW + x1]
                    let mult = (1.0 - wx) * (1.0 - wy) * m00 + wx * (1.0 - wy) * m10 +
                               (1.0 - wx) * wy * m01 + wx * wy * m11
                    zAligned *= mult
                }

                if zAligned >= minDepth && zAligned <= maxDepth {
                    outDepth[idx] = zAligned
                    let baseTrust: Float = hasStrongMVS ? 1.0 : (hasScanCalib ? 0.72 : 0.60)
                    outWeight[idx] = min(2.0, baseTrust * priorTrustWeight)
                    outMask[idx] = false
                }
            }
        }

        return (outDepth, outWeight, outMask, nPairs)
    }

    private func makeRGBA8Texture(bytes: [UInt8], width: Int, height: Int) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead]
        let tex = device.makeTexture(descriptor: desc)!
        bytes.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: width * 4
            )
        }
        return tex
    }

    private func makeR32FTexture(floats: [Float]?, width: Int, height: Int) -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        let tex = device.makeTexture(descriptor: desc)!
        if let f = floats {
            f.withUnsafeBytes { ptr in
                tex.replace(
                    region: MTLRegionMake2D(0, 0, width, height),
                    mipmapLevel: 0,
                    withBytes: ptr.baseAddress!,
                    bytesPerRow: width * MemoryLayout<Float>.size
                )
            }
        }
        return tex
    }

    private func readR32FTexture(_ tex: MTLTexture, width: Int, height: Int) -> [Float] {
        var out = [Float](repeating: 0, count: width * height)
        out.withUnsafeMutableBytes { ptr in
            tex.getBytes(
                ptr.baseAddress!,
                bytesPerRow: width * MemoryLayout<Float>.size,
                from: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0
            )
        }
        return out
    }
}
