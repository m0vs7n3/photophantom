// LingBot-Map 2.0 geometry / RoPE / attention-mask pure math.
// Mirrors tools/lingbot_iphone/export_coreai.py host helpers exactly.
// Foundation only (Foundation + built-in SIMD types); no simd/Accelerate.
import Foundation

public enum LingBotGeometryError: Error, LocalizedError, Sendable {
    case invalidSize(String)
    case invalidSequence(String)
    case invalidFrameRange(String)

    public var errorDescription: String? {
        switch self {
        case .invalidSize(let detail): return "Invalid geometry size: \(detail)"
        case .invalidSequence(let detail): return "Invalid sequence geometry: \(detail)"
        case .invalidFrameRange(let detail): return "Invalid frame range: \(detail)"
        }
    }
}

public struct LingBotGeometry: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let patches: Int
    public let gridW: Int
    public let gridH: Int
    public let tokensPerFrame: Int
    public let prefixFrames: Int
    public let window: Int
    public let maxFrames: Int
    public let paddedCapacity: Int
    public let prefixPatchSlots: Int
    public let windowPatchSlots: Int
    public let specialSlots: Int
    /// Unpadded active capacity (prefix + window patches + specials).
    public let activeTotalCapacity: Int

    public static let specialTokens = 5
    public static let patchSize = 16
    public static let cacheAlign = 64
    public static let maxSeqLen = 1024
    /// Additive SDPA mask value for disallowed keys.
    public static let maskedValue: Float = -1e4
    /// Instance alias of `LingBotGeometry.maskedValue`.
    public var maskedValue: Float { Self.maskedValue }

    public init(width: Int, height: Int, window: Int, maxFrames: Int, prefixFrames: Int = 8) throws {
        guard width > 0, height > 0, width % Self.patchSize == 0, height % Self.patchSize == 0 else {
            throw LingBotGeometryError.invalidSize("width/height must be positive multiples of 16, got \(width)x\(height)")
        }
        guard prefixFrames >= 0 else {
            throw LingBotGeometryError.invalidSequence("prefixFrames must be non-negative")
        }
        guard window >= 0 else {
            throw LingBotGeometryError.invalidSequence("window must be non-negative")
        }
        guard maxFrames >= prefixFrames else {
            throw LingBotGeometryError.invalidSequence("maxFrames (\(maxFrames)) must be >= prefixFrames (\(prefixFrames))")
        }
        self.width = width
        self.height = height
        self.gridW = width / Self.patchSize
        self.gridH = height / Self.patchSize
        self.patches = gridW * gridH
        self.tokensPerFrame = patches + Self.specialTokens
        self.prefixFrames = prefixFrames
        self.window = window
        self.maxFrames = maxFrames
        self.prefixPatchSlots = prefixFrames * patches
        self.windowPatchSlots = window * patches
        self.specialSlots = maxFrames * Self.specialTokens
        self.activeTotalCapacity = prefixPatchSlots + windowPatchSlots + specialSlots
        self.paddedCapacity = ((activeTotalCapacity + Self.cacheAlign - 1) / Self.cacheAlign) * Self.cacheAlign
    }

    // MARK: - Frame (DINOv3 rotate-half) RoPE

    /// Real DINOv3 frame-attention RoPE tables, each `[frames * T * 64]` row-major.
    /// Special tokens get cos=1, sin=0; patches use max-normalized centres,
    /// periods base 100 over 32 frequencies, angles doubled to 64 (rotate-half).
    public func frameRoPECosSin(frames: Int = 1) -> (cos: [Float], sin: [Float]) {
        precondition(frames >= 0, "frames must be non-negative")
        if frames == 0 { return ([], []) }
        let T = tokensPerFrame
        let D = 64
        let maxHW = Double(max(gridW, gridH))

        // Periods: base ** (2*k / (head_dim/2)) for k in 0..<16.
        var periods = [Double](repeating: 1, count: 16)
        for k in 0..<16 {
            periods[k] = pow(100.0, 2.0 * Double(k) / 32.0)
        }

        // One-frame table in natural order: 5 specials then P patches (y-major).
        var frameCos = [Float](repeating: 0, count: T * D)
        var frameSin = [Float](repeating: 0, count: T * D)
        // Special tokens: cos = 1, sin = 0.
        for t in 0..<Self.specialTokens {
            for d in 0..<D {
                frameCos[t * D + d] = 1
                frameSin[t * D + d] = 0
            }
        }
        for y in 0..<gridH {
            let coordY = 2.0 * (Double(y) + 0.5) / maxHW - 1.0
            for x in 0..<gridW {
                let coordX = 2.0 * (Double(x) + 0.5) / maxHW - 1.0
                let token = Self.specialTokens + y * gridW + x
                let base = token * D
                for k in 0..<16 {
                    let angleY = 2.0 * Double.pi * coordY / periods[k]
                    let angleX = 2.0 * Double.pi * coordX / periods[k]
                    let cy = Float(cos(angleY)), sy = Float(sin(angleY))
                    let cx = Float(cos(angleX)), sx = Float(sin(angleX))
                    // First half (doubled) in positions 0..<32, second half 32..<64.
                    frameCos[base + k] = cy
                    frameSin[base + k] = sy
                    frameCos[base + 16 + k] = cx
                    frameSin[base + 16 + k] = sx
                    frameCos[base + 32 + k] = cy
                    frameSin[base + 32 + k] = sy
                    frameCos[base + 32 + 16 + k] = cx
                    frameSin[base + 32 + 16 + k] = sx
                }
            }
        }
        var cosOut = [Float]()
        var sinOut = [Float]()
        cosOut.reserveCapacity(frames * T * D)
        sinOut.reserveCapacity(frames * T * D)
        for _ in 0..<frames {
            cosOut.append(contentsOf: frameCos)
            sinOut.append(contentsOf: frameSin)
        }
        return (cosOut, sinOut)
    }

    // MARK: - Global (adjacent-pair) RoPE

    /// Real global-block RoPE tables, each `[frames * T * 64]` row-major, in
    /// natural order. Uses adjacent-pair phase convention (`sin[2k]=-sin θ_k`,
    /// `sin[2k+1]=+sin θ_k`), `fhw` split (20,22,22), absolute frame clock.
    public func globalRoPECosSin(frameStart: Int, frames: Int) -> (cos: [Float], sin: [Float]) {
        precondition(frames > 0, "frames must be positive")
        precondition(frameStart >= 0 && frameStart + frames <= Self.maxSeqLen,
                     "frame range [\(frameStart), \(frameStart + frames)) exceeds max_seq_len=\(Self.maxSeqLen)")
        let T = tokensPerFrame
        let D = 64
        let half = 32
        let theta = 10000.0
        // fhw_dim for head_dim 64 -> (20, 22, 22)
        let invT = (0..<10).map { 1.0 / pow(theta, 2.0 * Double($0) / 20.0) }
        let invH = (0..<11).map { 1.0 / pow(theta, 2.0 * Double($0) / 22.0) }
        let invW = (0..<11).map { 1.0 / pow(theta, 2.0 * Double($0) / 22.0) }
        let maxHW = Double(max(gridH, gridW))

        var coordsH = [Double](repeating: 0, count: gridH)
        for y in 0..<gridH { coordsH[y] = 2.0 * (Double(y) + 0.5) / maxHW - 1.0 }
        var coordsW = [Double](repeating: 0, count: gridW)
        for x in 0..<gridW { coordsW[x] = 2.0 * (Double(x) + 0.5) / maxHW - 1.0 }

        // Precompute spatial phase angles (in double, like Python float64).
        var hSpace = [[Double]](repeating: [Double](repeating: 0, count: 11), count: gridH)
        for y in 0..<gridH {
            for k in 0..<11 { hSpace[y][k] = coordsH[y] * invH[k] }
        }
        var wSpace = [[Double]](repeating: [Double](repeating: 0, count: 11), count: gridW)
        for x in 0..<gridW {
            for k in 0..<11 { wSpace[x][k] = coordsW[x] * invW[k] }
        }
        // Discrete table rows 0..<5 for special h/w phases.
        var hSpecial = [[Double]](repeating: [Double](repeating: 0, count: 11), count: Self.specialTokens)
        for s in 0..<Self.specialTokens {
            for k in 0..<11 { hSpecial[s][k] = Double(s) * invH[k] }
        }
        var wSpecial = [[Double]](repeating: [Double](repeating: 0, count: 11), count: Self.specialTokens)
        for s in 0..<Self.specialTokens {
            for k in 0..<11 { wSpecial[s][k] = Double(s) * invW[k] }
        }

        var cosOut = [Float]()
        var sinOut = [Float]()
        cosOut.reserveCapacity(frames * T * D)
        sinOut.reserveCapacity(frames * T * D)

        var angles = [Double](repeating: 0, count: half)

        @inline(__always)
        func emitToken(angles: [Double], cosOut: inout [Float], sinOut: inout [Float]) {
            for k in 0..<half {
                let c = Float(cos(angles[k]))
                let s = Float(sin(angles[k]))
                cosOut.append(c)
                cosOut.append(c)
                sinOut.append(-s)
                sinOut.append(s)
            }
        }

        for offset in 0..<frames {
            let f = frameStart + offset
            var tPhases = [Double](repeating: 0, count: 10)
            for k in 0..<10 { tPhases[k] = Double(f) * invT[k] }

            // 5 specials.
            for s in 0..<Self.specialTokens {
                for k in 0..<10 { angles[k] = tPhases[k] }
                for k in 0..<11 { angles[10 + k] = hSpecial[s][k] }
                for k in 0..<11 { angles[21 + k] = wSpecial[s][k] }
                emitToken(angles: angles, cosOut: &cosOut, sinOut: &sinOut)
            }
            // Patches, y-major.
            for y in 0..<gridH {
                for x in 0..<gridW {
                    for k in 0..<10 { angles[k] = tPhases[k] }
                    for k in 0..<11 { angles[10 + k] = hSpace[y][k] }
                    for k in 0..<11 { angles[21 + k] = wSpace[x][k] }
                    emitToken(angles: angles, cosOut: &cosOut, sinOut: &sinOut)
                }
            }
        }
        return (cosOut, sinOut)
    }

    // MARK: - Attention masks

    /// Additive SDPA mask for online step, row-major `[T, paddedCapacity]`
    /// (i.e. broadcast `[1,1,T,cap]`). 0 valid, `maskedValue` masked.
    public func stepAttnMask(committedAfter: Int) -> [Float] {
        precondition(committedAfter > prefixFrames && committedAfter <= maxFrames,
                     "committedAfter must be in (\(prefixFrames), \(maxFrames)], got \(committedAfter)")
        let cap = paddedCapacity
        let winFrames = min(max(committedAfter - prefixFrames, 0), window)
        let winEnd = prefixPatchSlots + winFrames * patches
        let specStart = prefixPatchSlots + windowPatchSlots
        let specEnd = specStart + min(committedAfter, maxFrames) * Self.specialTokens

        var row = [Float](repeating: Self.maskedValue, count: cap)
        for i in 0..<min(prefixPatchSlots, cap) { row[i] = 0 }
        for i in min(prefixPatchSlots, cap)..<min(winEnd, cap) { row[i] = 0 }
        for i in min(specStart, cap)..<min(specEnd, cap) { row[i] = 0 }

        var out = [Float]()
        out.reserveCapacity(tokensPerFrame * cap)
        for _ in 0..<tokensPerFrame {
            out.append(contentsOf: row)
        }
        return out
    }

    /// Additive prefix-causal `[N, N]` mask for the batched camera head.
    /// Prefix frames 0..<prefixFrames attend all prefix frames; i >= prefixFrames attends j <= i.
    public func cameraAttnMask(numFrames: Int) -> [Float] {
        precondition(numFrames > 0, "numFrames must be positive")
        var out = [Float]()
        out.reserveCapacity(numFrames * numFrames)
        for i in 0..<numFrames {
            for j in 0..<numFrames {
                let allowed = (j <= i) || (j < prefixFrames)
                out.append(allowed ? 0 : Self.maskedValue)
            }
        }
        return out
    }
}
