// Sim(3) trajectory alignment mirroring mac_engine/lingbot_mps.py.
// Pure Swift + Foundation only (uses lead-owned Mat4 / det3 / symmetricEigen3).
import Foundation

/// Result of sliding-window Sim(3) anchoring.
public struct WindowedAlignment: Equatable, Sendable {
    /// Per-frame local scales after the 3-frame median filter (Float32 like Python).
    public var scales: [Float]
    /// Windowed ATE RMSE in metres (nil when fewer than 3 frames).
    public var windowATEScaled: Float?
    /// Global Sim(3) scale magnitude used for clamping.
    public var globalScale: Float

    public init(scales: [Float], windowATEScaled: Float?, globalScale: Float) {
        self.scales = scales
        self.windowATEScaled = windowATEScaled
        self.globalScale = globalScale
    }
}

public enum Sim3Alignment {
    /// Multiplies the OpenGL camera-to-world pose by `diag(1,-1,-1,1)` on the
    /// right (negates columns 1 and 2), converting OpenGL camera axes to OpenCV.
    public static func openGLToOpenCV(_ pose: Mat4) -> Mat4 {
        var s = pose.storage
        for r in 0..<4 {
            s[r * 4 + 1] = -s[r * 4 + 1]
            s[r * 4 + 2] = -s[r * 4 + 2]
        }
        return Mat4(s)
    }

    // MARK: - Umeyama Sim(3)

    /// Least-squares similarity `dst ≈ s * R * src + t` (Umeyama 1991).
    /// Returns rotation as 9 row-major doubles and translation as 3 doubles.
    public static func umeyamaSim3(src: [Vec3], dst: [Vec3]) -> (scale: Double, rotation: [Double], translation: [Double]) {
        precondition(src.count == dst.count, "umeyamaSim3 requires equal point counts")
        let sPts = src.map { [Double($0.x), Double($0.y), Double($0.z)] }
        let dPts = dst.map { [Double($0.x), Double($0.y), Double($0.z)] }
        let result = umeyamaDouble(sPts, dPts)
        return (result.scale, result.rotation, result.translation)
    }

    static func umeyamaDouble(_ src: [[Double]], _ dst: [[Double]]) -> (scale: Double, rotation: [Double], translation: [Double]) {
        let n = src.count
        precondition(n == dst.count, "umeyamaDouble requires equal point counts")
        let identity: [Double] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        if n == 0 { return (1.0, identity, [0, 0, 0]) }

        var muS = [0.0, 0.0, 0.0]
        var muD = [0.0, 0.0, 0.0]
        for i in 0..<n {
            for k in 0..<3 {
                muS[k] += src[i][k]
                muD[k] += dst[i][k]
            }
        }
        for k in 0..<3 {
            muS[k] /= Double(n)
            muD[k] /= Double(n)
        }

        // H = (dc^T @ sc) / n, row-major 3x3: H[r*3+c] = sum_i dc_i[r] * sc_i[c] / n.
        var H = [Double](repeating: 0, count: 9)
        var varS = 0.0
        for i in 0..<n {
            var sc = [0.0, 0.0, 0.0]
            var dc = [0.0, 0.0, 0.0]
            for k in 0..<3 {
                sc[k] = src[i][k] - muS[k]
                dc[k] = dst[i][k] - muD[k]
                varS += sc[k] * sc[k]
            }
            for r in 0..<3 {
                for c in 0..<3 {
                    H[r * 3 + c] += dc[r] * sc[c]
                }
            }
        }
        for i in 0..<9 { H[i] /= Double(n) }
        varS /= Double(n)

        // M = H^T H (symmetric PSD); its eigenvectors are right singular vectors V.
        var M = [Double](repeating: 0, count: 9)
        for r in 0..<3 {
            for c in 0..<3 {
                var sum = 0.0
                for k in 0..<3 { sum += H[k * 3 + r] * H[k * 3 + c] }
                M[r * 3 + c] = sum
            }
        }
        let eig = symmetricEigen3(M)
        // Columns of V sorted by descending singular value.
        var triples: [(value: Double, col: [Double])] = []
        for j in 0..<3 {
            let col = [eig.vectors[j], eig.vectors[3 + j], eig.vectors[6 + j]]
            triples.append((max(eig.values[j], 0), col))
        }
        triples.sort { $0.value > $1.value }

        let V: [[Double]] = triples.map { $0.col }       // V[i] is column i
        let singular = triples.map { $0.value.squareRoot() }
        var U: [[Double]] = []
        U.reserveCapacity(3)
        for i in 0..<3 {
            let s = singular[i]
            var u = [0.0, 0.0, 0.0]
            if s > 1e-12 {
                for r in 0..<3 {
                    u[r] = (H[r * 3 + 0] * V[i][0] + H[r * 3 + 1] * V[i][1] + H[r * 3 + 2] * V[i][2]) / s
                }
                let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).squareRoot()
                if norm > 1e-12 {
                    for r in 0..<3 { u[r] /= norm }
                }
            }
            // Complete with an orthogonal unit vector when singular value is ~0.
            if s <= 1e-12 || (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) < 0.5 {
                var best = [1.0, 0.0, 0.0]
                var bestScore = -1.0
                for axis in 0..<3 {
                    var e = [0.0, 0.0, 0.0]
                    e[axis] = 1.0
                    for prev in U {
                        let d = e[0] * prev[0] + e[1] * prev[1] + e[2] * prev[2]
                        for k in 0..<3 { e[k] -= d * prev[k] }
                    }
                    let norm = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).squareRoot()
                    if norm > bestScore {
                        bestScore = norm
                        best = e.map { $0 / max(norm, 1e-15) }
                    }
                }
                u = best
            }
            U.append(u)
        }

        // R0 = U * V^T, entry (r,c) = sum_k U[k][r] * V[k][c].
        func compose(_ Ucols: [[Double]], _ Vcols: [[Double]]) -> [Double] {
            var R = [Double](repeating: 0, count: 9)
            for r in 0..<3 {
                for c in 0..<3 {
                    var sum = 0.0
                    for k in 0..<3 { sum += Ucols[k][r] * Vcols[k][c] }
                    R[r * 3 + c] = sum
                }
            }
            return R
        }
        var R0 = compose(U, V)
        var detSign = 1.0
        if det3(R0) < 0 {
            detSign = -1.0
            // Flip the last column of U (smallest singular direction).
            for r in 0..<3 { U[2][r] = -U[2][r] }
            R0 = compose(U, V)
        }
        let R = R0
        let scale = (singular[0] + singular[1] + detSign * singular[2]) / max(varS, 1e-12)
        // t = mu_d - s * R * mu_s
        var translation = [0.0, 0.0, 0.0]
        for r in 0..<3 {
            let rmu = R[r * 3 + 0] * muS[0] + R[r * 3 + 1] * muS[1] + R[r * 3 + 2] * muS[2]
            translation[r] = muD[r] - scale * rmu
        }
        return (scale, R, translation)
    }

    // MARK: - Global alignment

    /// Aligns OpenCV predicted camera-to-world poses to `.formline` OpenGL GT poses.
    /// Mirrors `align_poses_and_depths` (for fewer than 3 frames returns GT poses, scale 1, ATE 0).
    public static func alignGlobal(
        predC2WCV: [Mat4],
        gtC2WGL: [Mat4]
    ) -> (alignedC2WCV: [Mat4], scale: Float, ateRMSE: Float) {
        precondition(predC2WCV.count == gtC2WGL.count, "pose count mismatch")
        let n = predC2WCV.count
        let gtCV = gtC2WGL.map { openGLToOpenCV($0) }
        if n < 3 {
            return (gtCV, 1.0, 0.0)
        }
        let src = predC2WCV.map { pose -> [Double] in
            let t = pose.translation
            return [Double(t.x), Double(t.y), Double(t.z)]
        }
        let dst = gtCV.map { pose -> [Double] in
            let t = pose.translation
            return [Double(t.x), Double(t.y), Double(t.z)]
        }
        let fit = umeyamaDouble(src, dst)
        let s = fit.scale
        let R = fit.rotation
        let t = fit.translation

        var aligned: [Mat4] = []
        aligned.reserveCapacity(n)
        var errSq = 0.0
        for i in 0..<n {
            let p = predC2WCV[i]
            let pr = p.rotation3x3
            var rot = [Float](repeating: 0, count: 9)
            for r in 0..<3 {
                for c in 0..<3 {
                    var sum = 0.0
                    for k in 0..<3 { sum += R[r * 3 + k] * Double(pr[k * 3 + c]) }
                    rot[r * 3 + c] = Float(sum)
                }
            }
            let pt = p.translation
            var tx = [Double](repeating: 0, count: 3)
            for r in 0..<3 {
                tx[r] = s * (R[r * 3 + 0] * Double(pt.x) + R[r * 3 + 1] * Double(pt.y) + R[r * 3 + 2] * Double(pt.z)) + t[r]
            }
            aligned.append(Mat4(rotation: rot, translation: Vec3(Float(tx[0]), Float(tx[1]), Float(tx[2]))))
            let dx = tx[0] - dst[i][0]
            let dy = tx[1] - dst[i][1]
            let dz = tx[2] - dst[i][2]
            errSq += dx * dx + dy * dy + dz * dz
        }
        let ate = (errSq / Double(n)).squareRoot()
        return (aligned, Float(s), Float(ate))
    }

    // MARK: - Sliding-window alignment

    /// Sliding-window local Sim(3) anchoring mirroring `align_windowed_sim3`.
    /// Local scales are clamped to `[0.35, 2.8] * globalScale` and median-filtered
    /// across 3 frames. Apply the returned scales to predicted depths with
    /// `applyScale(depths:scales:)`.
    public static func alignWindowed(
        predC2WCV: [Mat4],
        gtC2WGL: [Mat4],
        halfWindow: Int = 4
    ) -> WindowedAlignment {
        precondition(predC2WCV.count == gtC2WGL.count, "pose count mismatch")
        let n = predC2WCV.count
        let gtCV = gtC2WGL.map { openGLToOpenCV($0) }
        if n < 3 {
            return WindowedAlignment(
                scales: [Float](repeating: 1, count: n),
                windowATEScaled: nil,
                globalScale: 1
            )
        }
        let src = predC2WCV.map { pose -> [Double] in
            let t = pose.translation
            return [Double(t.x), Double(t.y), Double(t.z)]
        }
        let dst = gtCV.map { pose -> [Double] in
            let t = pose.translation
            return [Double(t.x), Double(t.y), Double(t.z)]
        }

        let g = umeyamaDouble(src, dst)
        let gScale = abs(g.scale) > 1e-6 ? abs(g.scale) : 1.0
        let gR = g.rotation
        let gT = g.translation

        let hw = max(0, halfWindow)
        var rawScales = [Double](repeating: gScale, count: n)
        var errs = [Double](repeating: 0, count: n)

        for i in 0..<n {
            var lo = max(0, i - hw)
            var hi = min(n, i + hw + 1)
            if hi - lo < 4 {
                lo = max(0, min(lo, n - 4))
                hi = min(n, max(hi, 4))
            }
            let ws = Array(src[lo..<hi])
            let wd = Array(dst[lo..<hi])
            let m = ws.count

            var meanS = [0.0, 0.0, 0.0]
            var meanD = [0.0, 0.0, 0.0]
            for j in 0..<m {
                for k in 0..<3 {
                    meanS[k] += ws[j][k]
                    meanD[k] += wd[j][k]
                }
            }
            for k in 0..<3 {
                meanS[k] /= Double(m)
                meanD[k] /= Double(m)
            }
            var varS = 0.0
            var varD = 0.0
            for j in 0..<m {
                for k in 0..<3 {
                    let ds = ws[j][k] - meanS[k]
                    let dd = wd[j][k] - meanD[k]
                    varS += ds * ds
                    varD += dd * dd
                }
            }
            varS /= Double(m)
            varD /= Double(m)

            var sLoc: Double
            var rLoc: [Double]
            var tLoc: [Double]
            if varS < 1e-8 || varD < 1e-8 {
                sLoc = gScale
                rLoc = gR
                tLoc = gT
            } else {
                let fit = umeyamaDouble(ws, wd)
                sLoc = fit.scale
                if !sLoc.isFinite || sLoc <= 0 {
                    sLoc = gScale
                }
                sLoc = min(max(sLoc, 0.35 * gScale), 2.8 * gScale)
                rLoc = fit.rotation
                tLoc = fit.translation
            }
            rawScales[i] = sLoc

            // p_aligned = s_loc * (r_loc @ src[i]) + t_loc
            let p = src[i]
            var aligned = [0.0, 0.0, 0.0]
            for r in 0..<3 {
                aligned[r] = sLoc * (rLoc[r * 3 + 0] * p[0] + rLoc[r * 3 + 1] * p[1] + rLoc[r * 3 + 2] * p[2]) + tLoc[r]
            }
            let ex = aligned[0] - dst[i][0]
            let ey = aligned[1] - dst[i][1]
            let ez = aligned[2] - dst[i][2]
            errs[i] = (ex * ex + ey * ey + ez * ez).squareRoot()
        }

        // 3-frame median filter on local scales (numpy.median semantics).
        var smooth = rawScales
        for i in 0..<n {
            let lo = max(0, i - 1)
            let hi = min(n, i + 2)
            let window = rawScales[lo..<hi].sorted()
            let count = window.count
            if count == 0 {
                smooth[i] = rawScales[i]
            } else if count % 2 == 1 {
                smooth[i] = window[count / 2]
            } else {
                smooth[i] = 0.5 * (window[count / 2 - 1] + window[count / 2])
            }
        }
        let errMean = errs.reduce(0.0) { $0 + $1 * $1 } / Double(n)
        let windowATE = errMean.squareRoot()
        return WindowedAlignment(
            scales: smooth.map { Float($0) },
            windowATEScaled: Float(windowATE),
            globalScale: Float(gScale)
        )
    }

    // MARK: - Depth scaling

    /// Per-frame depth scaling `depth[i] * scales[i]` (Float32 arithmetic like Python).
    public static func applyScale(depths: [[Float]], scales: [Float]) -> [[Float]] {
        var out: [[Float]] = []
        out.reserveCapacity(depths.count)
        for i in depths.indices {
            let s: Float = i < scales.count ? scales[i] : 1
            out.append(depths[i].map { $0 * s })
        }
        return out
    }

    /// Scales one frame's depth buffer by `scales[frameIndex]`.
    public static func scaleDepths(_ depths: [Float], scales: [Float], frameIndex: Int) -> [Float] {
        guard frameIndex >= 0, frameIndex < scales.count else { return depths }
        let s = scales[frameIndex]
        return depths.map { $0 * s }
    }
}
