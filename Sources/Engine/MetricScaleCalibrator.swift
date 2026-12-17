import Foundation
import simd

/// Output of per-frame metric scale recovery and depth edge filtering.
struct CalibratedDepthResult {
    let width: Int
    let height: Int
    /// Metric depth in meters aligned to raw capturedImage; 0.0 means invalid/masked pixel.
    let depthMeters: [Float]
    let rgb: [UInt8]
    let inlierCount: Int
    let medianErrorMeters: Float
    let medianRelError: Float
    let isCalibrated: Bool
    let scaleA: Float
    let shiftB: Float
}

/// Converts per-frame normalized inverse-depth predictions (1/z ~ a * D + b [+ c*(D-m)^2], a > 0)
/// into exact metric depth per frame using 96-iteration 2-point RANSAC against ARKit VIO feature points,
/// ARPlaneAnchors, AND visible existing TSDF surface anchors (Model-to-Frame self-anchoring).
/// Zero cross-frame EMA lag: every frame receives its exact scale and strict quality gating.
final class MetricScaleCalibrator {
    var minDepthMeters: Float = 0.25
    var maxDepthMeters: Float = 4.00
    var maxEdgeGradientRatio: Float = 0.12
    var ransacIterations: Int = 96
    var inlierRelThreshold: Float = 0.08
    var maxMedianRelError: Float = 0.09
    var minRequiredInliers: Int = 6

    func reset() {}

    func configure(for mode: ScanMode) {
        self.minDepthMeters = mode.minDepthMeters
        self.maxDepthMeters = mode.maxDepthMeters
        self.maxEdgeGradientRatio = (mode == .object) ? 0.16 : 0.20
    }

    /// Calibrates normalized disparity [0..1] (larger = closer) purely for the current frame.
    func calibrate(
        disparity: [Float],
        rgb: [UInt8],
        width: Int,
        height: Int,
        rawWidth: Int,
        rawHeight: Int,
        intrinsics: simd_float3x3,
        cameraTransform: simd_float4x4,
        worldAnchors: [SIMD3<Float>],
        hasExistingTSDF: Bool = false
    ) -> CalibratedDepthResult {
        let sx = Float(width) / Float(max(rawWidth, 1))
        let sy = Float(height) / Float(max(rawHeight, 1))
        let fx = intrinsics.columns.0.x * sx
        let fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx
        let cy = intrinsics.columns.2.y * sy

        let worldToCam = simd_inverse(cameraTransform)

        var samples: [(disp: Float, invZ: Float, zGt: Float)] = []
        samples.reserveCapacity(min(worldAnchors.count, 1024))

        let marginX = Float(width) * 0.04
        let marginY = Float(height) * 0.04
        let maxAnchorZ = maxDepthMeters + 0.80
        let minAnchorZ = max(0.12, minDepthMeters - 0.04)

        for pw in worldAnchors {
            let pc4 = worldToCam * SIMD4<Float>(pw, 1.0)
            let zGt = -pc4.z
            guard zGt >= minAnchorZ && zGt <= maxAnchorZ else { continue }

            let u = fx * (pc4.x / zGt) + cx
            let v = fy * (-pc4.y / zGt) + cy
            guard u >= marginX && u <= Float(width - 1) - marginX &&
                  v >= marginY && v <= Float(height - 1) - marginY else { continue }

            let ix = Int(u.rounded())
            let iy = Int(v.rounded())
            let d = disparity[iy * width + ix]
            guard d.isFinite && d > 0.025 else { continue }

            samples.append((disp: d, invZ: 1.0 / zGt, zGt: zGt))
        }

        let requiredInliers = hasExistingTSDF ? minRequiredInliers : min(5, minRequiredInliers)
        var frameA: Float = 0
        var frameB: Float = 0
        var frameC: Float = 0
        var meanD: Float = 0
        var bestInliers: [Int] = []
        var medianErr: Float = 9.99
        var medianRel: Float = 9.99

        if samples.count >= max(5, requiredInliers) {
            let n = samples.count
            let maxPairs = min(ransacIterations, (n * (n - 1)) / 2)
            for iter in 0..<maxPairs {
                let i = (iter * 11) % n
                var j = (iter * 19 + 5) % n
                if i == j { j = (j + 1) % n }

                let d1 = samples[i].disp
                let d2 = samples[j].disp
                let denom = d2 - d1
                guard abs(denom) > 0.015 else { continue }

                let candA = (samples[j].invZ - samples[i].invZ) / denom
                guard candA > 0.04 && candA < 22.0 else { continue }
                let candB = samples[i].invZ - candA * d1
                guard candB > -1.5 && candB < 6.0 else { continue }

                var inliers: [Int] = []
                inliers.reserveCapacity(n)
                for k in 0..<n {
                    let predInv = candA * samples[k].disp + candB
                    guard predInv > 0.10 else { continue }
                    let predZ = 1.0 / predInv
                    let relErr = abs(predZ - samples[k].zGt) / samples[k].zGt
                    if relErr <= inlierRelThreshold {
                        inliers.append(k)
                    }
                }
                if inliers.count > bestInliers.count {
                    bestInliers = inliers
                }
            }

            if bestInliers.count >= requiredInliers,
               let refined = fitLeastSquares(samples: samples, indices: bestInliers),
               refined.a > 0.04 {
                frameA = refined.a
                frameB = refined.b

                // Check disparity span for optional subtle ridge-regularized quadratic bow correction
                var mnD: Float = 1.0, mxD: Float = 0.0, sumD: Float = 0
                for idx in bestInliers {
                    let d = samples[idx].disp
                    mnD = min(mnD, d); mxD = max(mxD, d)
                    sumD += d
                }
                meanD = sumD / Float(bestInliers.count)
                if bestInliers.count >= 24 && (mxD - mnD) > 0.25,
                   let quad = fitQuadraticRidge(samples: samples, indices: bestInliers, meanD: meanD, maxCurveRatio: 0.30, linearA: frameA),
                   quad.a > 0.04 {
                    frameA = quad.a
                    frameB = quad.b
                    frameC = quad.c
                }

                var errs: [Float] = []
                var rels: [Float] = []
                errs.reserveCapacity(bestInliers.count)
                rels.reserveCapacity(bestInliers.count)
                for idx in bestInliers {
                    let d = samples[idx].disp
                    let predInv = frameA * d + frameB + frameC * (d - meanD) * (d - meanD)
                    if predInv > 0.10 {
                        let predZ = 1.0 / predInv
                        errs.append(abs(predZ - samples[idx].zGt))
                        rels.append(abs(predZ - samples[idx].zGt) / samples[idx].zGt)
                    }
                }
                if !errs.isEmpty {
                    errs.sort()
                    rels.sort()
                    medianErr = errs[errs.count / 2]
                    medianRel = rels[rels.count / 2]
                }
            }
        }

        let isValid = (bestInliers.count >= requiredInliers && frameA > 0.04 && medianRel <= maxMedianRelError)
        guard isValid else {
            return CalibratedDepthResult(
                width: width,
                height: height,
                depthMeters: [Float](repeating: 0, count: width * height),
                rgb: rgb,
                inlierCount: bestInliers.count,
                medianErrorMeters: medianErr,
                medianRelError: medianRel,
                isCalibrated: false,
                scaleA: 0,
                shiftB: 0
            )
        }

        let rawDepth = convertToMeters(disparity: disparity, a: frameA, b: frameB, c: frameC, meanD: meanD)
        let filteredDepth = filterDiscontinuities(depth: rawDepth, width: width, height: height)

        return CalibratedDepthResult(
            width: width,
            height: height,
            depthMeters: filteredDepth,
            rgb: rgb,
            inlierCount: bestInliers.count,
            medianErrorMeters: medianErr,
            medianRelError: medianRel,
            isCalibrated: true,
            scaleA: frameA,
            shiftB: frameB
        )
    }

    private func fitLeastSquares(
        samples: [(disp: Float, invZ: Float, zGt: Float)],
        indices: [Int]
    ) -> (a: Float, b: Float)? {
        var sumD: Double = 0
        var sumY: Double = 0
        var sumDD: Double = 0
        var sumDY: Double = 0
        let count = Double(indices.count)
        guard count >= 2 else { return nil }

        for idx in indices {
            let d = Double(samples[idx].disp)
            let y = Double(samples[idx].invZ)
            sumD += d
            sumY += y
            sumDD += d * d
            sumDY += d * y
        }
        let denom = count * sumDD - sumD * sumD
        guard abs(denom) > 1e-8 else { return nil }
        let a = (count * sumDY - sumD * sumY) / denom
        let b = (sumY - a * sumD) / count
        return (Float(a), Float(b))
    }

    /// 3x3 ridge-regularized fit for y = a*d + b + c*(d - meanD)^2 with bounded non-linearity.
    private func fitQuadraticRidge(
        samples: [(disp: Float, invZ: Float, zGt: Float)],
        indices: [Int],
        meanD: Float,
        maxCurveRatio: Float,
        linearA: Float
    ) -> (a: Float, b: Float, c: Float)? {
        // Fit residual r = invZ - (linearA * d + ...) -> actually solve 3x3 normal equations directly with L2 ridge on c
        var m00 = 0.0, m01 = 0.0, m02 = 0.0
        var m11 = Double(indices.count), m12 = 0.0
        var m22 = 1e-2 // Ridge penalty on c
        var rhs0 = 0.0, rhs1 = 0.0, rhs2 = 0.0

        for idx in indices {
            let d = Double(samples[idx].disp)
            let q = (d - Double(meanD)) * (d - Double(meanD))
            let y = Double(samples[idx].invZ)
            m00 += d * d
            m01 += d
            m02 += d * q
            m12 += q
            m22 += q * q
            rhs0 += d * y
            rhs1 += y
            rhs2 += q * y
        }

        // Gaussian elimination for 3x3 symmetric system
        var A = [
            [m00, m01, m02, rhs0],
            [m01, m11, m12, rhs1],
            [m02, m12, m22, rhs2]
        ]
        for col in 0..<3 {
            var pivot = col
            for r in (col + 1)..<3 where abs(A[r][col]) > abs(A[pivot][col]) {
                pivot = r
            }
            if pivot != col { A.swapAt(col, pivot) }
            guard abs(A[col][col]) > 1e-9 else { return nil }
            let inv = 1.0 / A[col][col]
            for j in col..<4 { A[col][j] *= inv }
            for r in 0..<3 where r != col {
                let f = A[r][col]
                for j in col..<4 { A[r][j] -= f * A[col][j] }
            }
        }

        let a = Float(A[0][3])
        let b = Float(A[1][3])
        let c = Float(A[2][3])
        let maxC = maxCurveRatio * linearA
        guard a > 0.04 && abs(c) <= maxC else { return nil }
        return (a, b, c)
    }

    private func convertToMeters(disparity: [Float], a: Float, b: Float, c: Float, meanD: Float) -> [Float] {
        var depth = [Float](repeating: 0, count: disparity.count)
        let minInv = 1.0 / maxDepthMeters
        let maxInv = 1.0 / minDepthMeters

        for i in 0..<disparity.count {
            let d = disparity[i]
            guard d > 0.025 else { continue }
            let dm = d - meanD
            let invZ = a * d + b + c * dm * dm
            guard invZ >= minInv && invZ <= maxInv else { continue }
            depth[i] = 1.0 / invZ
        }
        return depth
    }

    /// Removes flying pixels along strong depth discontinuity silhouettes so foreground/background sheets never fuse.
    private func filterDiscontinuities(depth: [Float], width: Int, height: Int) -> [Float] {
        var out = depth
        guard width > 2 && height > 2 else { return out }

        for y in 1..<(height - 1) {
            let row = y * width
            for x in 1..<(width - 1) {
                let idx = row + x
                let z = depth[idx]
                guard z > 0 else { continue }

                let l = depth[idx - 1]
                let r = depth[idx + 1]
                let u = depth[idx - width]
                let d = depth[idx + width]

                if l <= 0 || r <= 0 || u <= 0 || d <= 0 {
                    out[idx] = 0
                    continue
                }
                let maxDiff = max(max(abs(z - l), abs(z - r)), max(abs(z - u), abs(z - d)))
                if (maxDiff / z) > maxEdgeGradientRatio {
                    out[idx] = 0
                }
            }
        }
        return out
    }
}
