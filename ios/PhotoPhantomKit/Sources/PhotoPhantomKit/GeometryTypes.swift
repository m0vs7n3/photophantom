// Lead-owned shared math types for PhotoPhantomKit (Phase 2 contract).
// Pure Swift + Foundation only (compiles and tests on Linux and iOS).
import Foundation

public typealias Vec3 = SIMD3<Float>

@inline(__always) public func vecLength(_ v: Vec3) -> Float { (v.x * v.x + v.y * v.y + v.z * v.z).squareRoot() }
@inline(__always) public func vecDot(_ a: Vec3, _ b: Vec3) -> Float { a.x * b.x + a.y * b.y + a.z * b.z }
@inline(__always) public func vecCross(_ a: Vec3, _ b: Vec3) -> Vec3 {
    Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}
@inline(__always) public func vecNormalize(_ v: Vec3) -> Vec3 {
    let l = vecLength(v)
    return l > 1e-12 ? v / l : Vec3(0, 0, 0)
}

/// Row-major 4x4 matrix of Float: element(row, col) == storage[row * 4 + col].
public struct Mat4: Equatable, Sendable, Codable {
    public var storage: [Float]

    public init(_ storage: [Float]) {
        precondition(storage.count == 16, "Mat4 requires 16 elements, got \(storage.count)")
        self.storage = storage
    }

    public static let identity = Mat4([
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ])

    public init(rotation R: [Float], translation t: Vec3) {
        precondition(R.count == 9, "rotation must be row-major 3x3")
        self.storage = [
            R[0], R[1], R[2], t.x,
            R[3], R[4], R[5], t.y,
            R[6], R[7], R[8], t.z,
            0, 0, 0, 1,
        ]
    }

    /// Decode a 4x4 JSON matrix from `.formline` frames.jsonl (row-major [[Double]]).
    public init?(rowMajorDoubles rows: [[Double]]) {
        guard rows.count == 4, rows.allSatisfy({ $0.count == 4 }) else { return nil }
        self.storage = rows.flatMap { $0.map { Float($0) } }
    }

    /// Encode as row-major [[Double]] for `.formline` records.
    public func rowMajorDoubles() -> [[Double]] {
        (0..<4).map { r in (0..<4).map { c in Double(storage[r * 4 + c]) } }
    }

    public func row(_ r: Int) -> SIMD4<Float> {
        SIMD4<Float>(storage[r * 4], storage[r * 4 + 1], storage[r * 4 + 2], storage[r * 4 + 3])
    }

    public subscript(row r: Int, col c: Int) -> Float {
        get { storage[r * 4 + c] }
        set { storage[r * 4 + c] = newValue }
    }

    public func transformPoint(_ p: Vec3) -> Vec3 {
        let x = storage[0] * p.x + storage[1] * p.y + storage[2] * p.z + storage[3]
        let y = storage[4] * p.x + storage[5] * p.y + storage[6] * p.z + storage[7]
        let z = storage[8] * p.x + storage[9] * p.y + storage[10] * p.z + storage[11]
        let w = storage[12] * p.x + storage[13] * p.y + storage[14] * p.z + storage[15]
        if abs(w) > 1e-12 { return Vec3(x / w, y / w, z / w) }
        return Vec3(x, y, z)
    }

    public func transformDirection(_ v: Vec3) -> Vec3 {
        Vec3(
            storage[0] * v.x + storage[1] * v.y + storage[2] * v.z,
            storage[4] * v.x + storage[5] * v.y + storage[6] * v.z,
            storage[8] * v.x + storage[9] * v.y + storage[10] * v.z
        )
    }

    public var rotation3x3: [Float] {
        [storage[0], storage[1], storage[2],
         storage[4], storage[5], storage[6],
         storage[8], storage[9], storage[10]]
    }

    public var translation: Vec3 { Vec3(storage[3], storage[7], storage[11]) }

    public var transposed: Mat4 {
        Mat4((0..<4).flatMap { r in (0..<4).map { c in storage[c * 4 + r] } })
    }

    /// General 4x4 inverse; falls back to identity if singular.
    public var inverse: Mat4 {
        // Gauss-Jordan with pivot on augmented 4x8 Float matrix.
        var a = (0..<4).map { r in (0..<4).map { c in Double(storage[r * 4 + c]) } }
        var inv = (0..<4).map { r in (0..<4).map { c in r == c ? 1.0 : 0.0 } }
        for col in 0..<4 {
            var pivot = col
            for r in (col + 1)..<4 where abs(a[r][col]) > abs(a[pivot][col]) { pivot = r }
            if abs(a[pivot][col]) < 1e-12 { return .identity }
            if pivot != col {
                a.swapAt(pivot, col)
                inv.swapAt(pivot, col)
            }
            let d = a[col][col]
            for c in 0..<4 { a[col][c] /= d; inv[col][c] /= d }
            for r in 0..<4 where r != col {
                let f = a[r][col]
                if f == 0 { continue }
                for c in 0..<4 {
                    a[r][c] -= f * a[col][c]
                    inv[r][c] -= f * inv[col][c]
                }
            }
        }
        return Mat4(inv.flatMap { $0.map { Float($0) } })
    }

    public static func * (lhs: Mat4, rhs: Mat4) -> Mat4 {
        var out = [Float](repeating: 0, count: 16)
        for r in 0..<4 {
            for c in 0..<4 {
                var s: Float = 0
                for k in 0..<4 { s += lhs.storage[r * 4 + k] * rhs.storage[k * 4 + c] }
                out[r * 4 + c] = s
            }
        }
        return Mat4(out)
    }
}

/// Symmetric 3x3 matrix utilities for Umeyama Sim(3) alignment.
@inline(__always) public func det3(_ m: [Double]) -> Double {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// 3x3 Jacobi eigen-decomposition of a real symmetric matrix (row-major 9).
/// Returns eigenvalues and eigenvectors as column vectors: eigenvector j is [v[0*3+j], v[1*3+j], v[2*3+j]].
public func symmetricEigen3(_ matrix: [Double], maxIterations: Int = 64) -> (values: [Double], vectors: [Double]) {
    var a = matrix
    var v: [Double] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    for _ in 0..<maxIterations {
        // Find largest off-diagonal element.
        var p = 0, q = 1
        var maxOff = abs(a[1])
        if abs(a[2]) > maxOff { p = 0; q = 2; maxOff = abs(a[2]) }
        if abs(a[5]) > maxOff { p = 1; q = 2; maxOff = abs(a[5]) }
        if maxOff < 1e-15 { break }
        let app = a[p * 3 + p], aqq = a[q * 3 + q], apq = a[p * 3 + q]
        let theta = 0.5 * atan2(2 * apq, aqq - app)
        let c = cos(theta), s = sin(theta)
        // Rotate rows/cols p,q of A.
        for k in 0..<3 {
            let akp = a[k * 3 + p], akq = a[k * 3 + q]
            a[k * 3 + p] = c * akp - s * akq
            a[k * 3 + q] = s * akp + c * akq
        }
        for k in 0..<3 {
            let apk = a[p * 3 + k], aqk = a[q * 3 + k]
            a[p * 3 + k] = c * apk - s * aqk
            a[q * 3 + k] = s * apk + c * aqk
        }
        for k in 0..<3 {
            let vkp = v[k * 3 + p], vkq = v[k * 3 + q]
            v[k * 3 + p] = c * vkp - s * vkq
            v[k * 3 + q] = s * vkp + c * vkq
        }
    }
    return ([a[0], a[4], a[8]], v)
}
