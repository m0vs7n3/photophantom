import Foundation
import simd

/// Performs multi-view 5x5 Zero-Mean Normalized Cross-Correlation (ZNCC) plane-sweep depth refinement
/// between consecutive well-tracked keyframes with bilinear sub-pixel sampling and parabolic refinement.
final class StereoDepthRefiner {
    struct ReferenceFrame {
        let gray: [UInt8]
        let width: Int
        let height: Int
        let fx: Float
        let fy: Float
        let cx: Float
        let cy: Float
        let cameraTransform: simd_float4x4
    }

    struct Result {
        let depthMeters: [Float]
        let confidenceWeights: [Float]
        let matchedPixelCount: Int
    }

    private var prevFrame: ReferenceFrame?

    func reset() {
        prevFrame = nil
    }

    func refine(
        depthMeters: [Float],
        gray: [UInt8],
        width: Int,
        height: Int,
        rawWidth: Int,
        rawHeight: Int,
        intrinsics: simd_float3x3,
        cameraTransform: simd_float4x4,
        minDepth: Float,
        maxDepth: Float,
        minBaseline: Float
    ) -> Result {
        let sx = Float(width) / Float(max(rawWidth, 1))
        let sy = Float(height) / Float(max(rawHeight, 1))
        let fx = intrinsics.columns.0.x * sx
        let fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx
        let cy = intrinsics.columns.2.y * sy

        var refined = depthMeters
        var weights = [Float](repeating: 0.85, count: width * height)
        var matchedCount = 0

        let curPos = SIMD3<Float>(cameraTransform.columns.3.x, cameraTransform.columns.3.y, cameraTransform.columns.3.z)

        guard let prev = prevFrame else {
            prevFrame = ReferenceFrame(
                gray: gray, width: width, height: height,
                fx: fx, fy: fy, cx: cx, cy: cy, cameraTransform: cameraTransform
            )
            return Result(depthMeters: refined, confidenceWeights: weights, matchedPixelCount: 0)
        }

        let prevPos = SIMD3<Float>(prev.cameraTransform.columns.3.x, prev.cameraTransform.columns.3.y, prev.cameraTransform.columns.3.z)
        let baseline = simd_length(curPos - prevPos)

        guard baseline >= minBaseline && baseline <= 0.75 else {
            if baseline > 0.75 {
                prevFrame = ReferenceFrame(
                    gray: gray, width: width, height: height,
                    fx: fx, fy: fy, cx: cx, cy: cy, cameraTransform: cameraTransform
                )
            }
            return Result(depthMeters: refined, confidenceWeights: weights, matchedPixelCount: 0)
        }

        let curToPrev = simd_inverse(prev.cameraTransform) * cameraTransform
        let pW = prev.width
        let pH = prev.height
        let pGray = prev.gray

        let invFx = 1.0 / fx
        let invFy = 1.0 / fy
        let factors: [Float] = [0.84, 0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16]
        var scores = [Float](repeating: -1.0, count: 9)
        var aPatch = [Float](repeating: 0, count: 25)

        for y in 3..<(height - 3) {
            let row = y * width
            for x in 3..<(width - 3) {
                let idx = row + x
                let z0 = depthMeters[idx]
                guard z0 >= minDepth && z0 <= maxDepth else { continue }

                // 5x5 current gray patch statistics; skip low-texture surfaces
                var sumA: Float = 0
                var kIdx = 0
                for dy in -2...2 {
                    let gRow = (y + dy) * width
                    for dx in -2...2 {
                        let v = Float(gray[gRow + x + dx])
                        aPatch[kIdx] = v
                        sumA += v
                        kIdx += 1
                    }
                }
                let meanA = sumA / 25.0
                var varA: Float = 0
                for i in 0..<25 {
                    let d = aPatch[i] - meanA
                    aPatch[i] = d
                    varA += d * d
                }
                // Variance threshold (~std > 9 across 25 pixels)
                guard varA > 2000.0 else { continue }

                let rx = (Float(x) - cx) * invFx
                let ry = -(Float(y) - cy) * invFy
                let rayCam = SIMD3<Float>(rx, ry, -1.0)

                var bestK = 4
                var bestScore: Float = -2.0
                var minScore: Float = 2.0

                for k in 0..<9 {
                    let zk = z0 * factors[k]
                    let pCam = rayCam * zk
                    let pPrev = curToPrev * SIMD4<Float>(pCam, 1.0)
                    let pz = -pPrev.z
                    guard pz > 0.12 else {
                        scores[k] = -1.0
                        continue
                    }
                    let puF = prev.fx * (pPrev.x / pz) + prev.cx
                    let pvF = prev.fy * (-pPrev.y / pz) + prev.cy
                    guard puF >= 2.5 && puF <= Float(pW - 4) && pvF >= 2.5 && pvF <= Float(pH - 4) else {
                        scores[k] = -1.0
                        continue
                    }

                    let ix = Int(floor(puF))
                    let iy = Int(floor(pvF))
                    let tx = puF - Float(ix)
                    let ty = pvF - Float(iy)
                    let w00 = (1.0 - tx) * (1.0 - ty)
                    let w10 = tx * (1.0 - ty)
                    let w01 = (1.0 - tx) * ty
                    let w11 = tx * ty

                    var sumB: Float = 0
                    var sumBB: Float = 0
                    var sumAB: Float = 0
                    var pOff = 0
                    for dy in -2...2 {
                        let r0 = (iy + dy) * pW + ix
                        let r1 = (iy + dy + 1) * pW + ix
                        for dx in -2...2 {
                            let bv = w00 * Float(pGray[r0 + dx]) +
                                     w10 * Float(pGray[r0 + dx + 1]) +
                                     w01 * Float(pGray[r1 + dx]) +
                                     w11 * Float(pGray[r1 + dx + 1])
                            sumB += bv
                            sumBB += bv * bv
                            sumAB += aPatch[pOff] * bv
                            pOff += 1
                        }
                    }
                    let varB = sumBB - (sumB * sumB) / 25.0
                    guard varB > 350.0 else {
                        scores[k] = -1.0
                        continue
                    }
                    let zncc = sumAB / sqrt(varA * varB)
                    scores[k] = zncc
                    if zncc > bestScore {
                        bestScore = zncc
                        bestK = k
                    }
                    if zncc < minScore {
                        minScore = zncc
                    }
                }

                if bestScore > 0.78 && (bestScore - minScore) > 0.16 && (bestK == 4 || bestScore - scores[4] >= 0.025) {
                    var delta: Float = 0
                    if bestK > 0 && bestK < 8 {
                        let sL = scores[bestK - 1]
                        let sC = scores[bestK]
                        let sR = scores[bestK + 1]
                        let denom = sL - 2.0 * sC + sR
                        if abs(denom) > 1e-4 {
                            delta = max(-0.5, min(0.5, 0.5 * (sL - sR) / denom))
                        }
                    }
                    let zMVS = z0 * (0.84 + 0.04 * (Float(bestK) + delta))
                    if zMVS >= minDepth && zMVS <= maxDepth {
                        refined[idx] = 0.88 * zMVS + 0.12 * z0
                        weights[idx] = 2.4
                        matchedCount += 1
                    }
                }
            }
        }

        prevFrame = ReferenceFrame(
            gray: gray, width: width, height: height,
            fx: fx, fy: fy, cx: cx, cy: cy, cameraTransform: cameraTransform
        )

        return Result(depthMeters: refined, confidenceWeights: weights, matchedPixelCount: matchedCount)
    }
}
