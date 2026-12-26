// Pure host-side decode / selection helpers for the on-device LingBot engine.
//
// Mirrors the Python host post-processing exactly:
//   - `activate_pose_raw`: identity on dims 0..<7, ReLU on dims 7..<9 (fov)
//   - `decode_pose_enc` (eval_parity.py): quaternion XYZW (scalar last) -> OpenCV
//     camera-to-world rotation, translation = act[0..<3], intrinsics from fov
//   - `decode_depth_conf`: depth = exp(raw), conf = 1 + exp(raw) in FP32
// No Core AI / UIKit dependency so this file is pure Swift + PhotoPhantomKit.
import Foundation
import PhotoPhantomKit

/// Decoded per-frame camera (+ pinhole intrinsics at the processed resolution).
struct DecodedCamera: Sendable {
    /// Model camera-to-world pose in OpenCV camera convention (x-right, y-down, z-forward).
    var c2wCV: Mat4
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
}

enum HostDecode {
    /// Quaternion (x, y, z, w) -> row-major 3x3 rotation (matches upstream
    /// `quat_to_mat` / eval_parity `_quat_xyzw_to_mat`).
    static func quatXYZWToRotation(x: Float, y: Float, z: Float, w: Float) -> [Float] {
        let i = Double(x)
        let j = Double(y)
        let k = Double(z)
        let r = Double(w)
        let normSq = i * i + j * j + k * k + r * r
        let twoS = 2.0 / max(normSq, 1e-12)
        let r00 = 1.0 - twoS * (j * j + k * k)
        let r01 = twoS * (i * j - k * r)
        let r02 = twoS * (i * k + j * r)
        let r10 = twoS * (i * j + k * r)
        let r11 = 1.0 - twoS * (i * i + k * k)
        let r12 = twoS * (j * k - i * r)
        let r20 = twoS * (i * k - j * r)
        let r21 = twoS * (j * k + i * r)
        let r22 = 1.0 - twoS * (i * i + j * j)
        return [
            Float(r00), Float(r01), Float(r02),
            Float(r10), Float(r11), Float(r12),
            Float(r20), Float(r21), Float(r22),
        ]
    }

    /// Decodes flat `pose_enc` `[count, 9]` (Float host array) into cameras.
    /// Layout per row: `[T(3), quat_xyzw(4), fov_h, fov_w]`; ReLU is applied to
    /// `fov_h` / `fov_w` before computing pinhole intrinsics at `width x height`.
    static func decodePoseEncodings(
        _ flat: [Float], count: Int, width: Int, height: Int
    ) throws -> [DecodedCamera] {
        guard count > 0 else {
            throw ReconstructionError.inferenceFailed("camera_head returned zero poses")
        }
        guard flat.count == count * 9 else {
            throw ReconstructionError.inferenceFailed(
                "camera_head pose_enc has \(flat.count) values; expected \(count * 9)")
        }
        let w = Double(width)
        let h = Double(height)
        guard w > 0, h > 0 else {
            throw ReconstructionError.inferenceFailed("Invalid processed image size \(width)x\(height) for pose decode")
        }

        var result: [DecodedCamera] = []
        result.reserveCapacity(count)
        for i in 0..<count {
            let base = i * 9
            let tx = flat[base]
            let ty = flat[base + 1]
            let tz = flat[base + 2]
            let qx = flat[base + 3]
            let qy = flat[base + 4]
            let qz = flat[base + 5]
            let qw = flat[base + 6]
            // Host activation: ReLU on dims 7: (fov_h, fov_w).
            let fovH = max(flat[base + 7], 0)
            let fovW = max(flat[base + 8], 0)
            guard tx.isFinite, ty.isFinite, tz.isFinite,
                  qx.isFinite, qy.isFinite, qz.isFinite, qw.isFinite,
                  fovH.isFinite, fovW.isFinite else {
                throw ReconstructionError.inferenceFailed(
                    "camera_head produced non-finite pose values for frame \(i): \(Array(flat[base..<(base + 9)]))")
            }
            let rot = quatXYZWToRotation(x: qx, y: qy, z: qz, w: qw)
            let c2w = Mat4(rotation: rot, translation: Vec3(tx, ty, tz))

            let halfH = Double(fovH) * 0.5
            let halfW = Double(fovW) * 0.5
            let tanH = tan(halfH)
            let tanW = tan(halfW)
            guard tanH.isFinite, tanW.isFinite, tanH > 1e-6, tanW > 1e-6 else {
                throw ReconstructionError.inferenceFailed(
                    "camera_head produced invalid field of view for frame \(i): fov_h=\(fovH), fov_w=\(fovW)")
            }
            let fy = (h * 0.5) / tanH
            let fx = (w * 0.5) / tanW
            guard fx.isFinite, fy.isFinite, fx > 0, fy > 0 else {
                throw ReconstructionError.inferenceFailed(
                    "camera_head produced invalid intrinsics for frame \(i): fx=\(fx), fy=\(fy)")
            }
            result.append(DecodedCamera(
                c2wCV: c2w,
                fx: Float(fx),
                fy: Float(fy),
                cx: Float(w * 0.5),
                cy: Float(h * 0.5)
            ))
        }
        return result
    }

    /// Host FP32 decode of raw depth/conf logits (channel already squeezed or
    /// `[n, 1, H, W]` flattened in row-major order):
    /// `depth = exp(depth_raw)`, `conf = 1 + exp(conf_raw)`.
    static func decodeDepthConf(
        depthRaw: [Float], confRaw: [Float]
    ) throws -> (depth: [Float], conf: [Float]) {
        guard depthRaw.count == confRaw.count else {
            throw ReconstructionError.inferenceFailed(
                "depth_head output size mismatch: depth_raw \(depthRaw.count), conf_raw \(confRaw.count)")
        }
        var depth = [Float](repeating: 0, count: depthRaw.count)
        var conf = [Float](repeating: 0, count: confRaw.count)
        for i in 0..<depthRaw.count {
            depth[i] = Float(exp(Double(depthRaw[i])))
            conf[i] = 1.0 + Float(exp(Double(confRaw[i])))
        }
        return (depth, conf)
    }

    /// Threshold that keeps the top `keepFraction` (e.g. 0.85) of finite values.
    /// Returns `-infinity` when there is nothing to filter.
    static func confidenceThreshold(values: [Float], keepFraction: Double) -> Float {
        let finiteValues = values.filter { $0.isFinite }
        guard !finiteValues.isEmpty else { return -Float.infinity }
        let clamped = min(max(keepFraction, 0.0), 1.0)
        if clamped >= 1.0 { return finiteValues.min() ?? -Float.infinity }
        if clamped <= 0.0 { return Float.greatestFiniteMagnitude }
        let sorted = finiteValues.sorted()
        let drop = Int((Double(sorted.count) * (1.0 - clamped)).rounded(.down))
        let index = min(max(drop, 0), sorted.count - 1)
        return sorted[index]
    }

    /// Median of finite positive values (used for adaptive fusion voxel/depth caps).
    static func medianPositive(_ values: [Float]) -> Float? {
        let positive = values.filter { $0.isFinite && $0 > 0 }
        guard !positive.isEmpty else { return nil }
        let sorted = positive.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 1 { return sorted[mid] }
        return 0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

enum FrameSelector {
    /// Sorts frames by index and selects at most `maxFrames`, always keeping the
    /// first `prefixFrames` frames intact (they are the model's streaming prefix
    /// and stay in the KV cache). Any excess is uniformly strided from the
    /// post-prefix frames, always including the last captured frame.
    static func select(frames: [FrameRecord], maxFrames: Int, prefixFrames: Int) -> [FrameRecord] {
        let sorted = frames.sorted { $0.index < $1.index }
        guard sorted.count > maxFrames, maxFrames > 0 else { return sorted }

        let prefixCount = min(max(prefixFrames, 0), maxFrames, sorted.count)
        let prefix = Array(sorted.prefix(prefixCount))
        let remaining = Array(sorted.dropFirst(prefixCount))
        let slots = maxFrames - prefixCount
        guard slots > 0, !remaining.isEmpty else { return prefix }
        if remaining.count <= slots { return prefix + remaining }

        var chosen: [FrameRecord] = []
        chosen.reserveCapacity(slots)
        var lastIndex = -1
        for k in 0..<slots {
            let raw = slots == 1
                ? remaining.count - 1
                : Int((Double(k) * Double(remaining.count - 1) / Double(slots - 1)).rounded())
            var idx = min(max(raw, lastIndex + 1), remaining.count - 1)
            // If clamping collides with the tail, backtrack to keep strictly increasing.
            if idx <= lastIndex { idx = lastIndex + 1 }
            if idx >= remaining.count { break }
            chosen.append(remaining[idx])
            lastIndex = idx
        }
        return prefix + chosen
    }
}
