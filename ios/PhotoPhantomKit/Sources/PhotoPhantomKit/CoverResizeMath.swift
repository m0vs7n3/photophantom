// Cover-resize crop metadata math mirroring mac_engine/lingbot_mps.py
// `cover_resize_with_crop_meta` (Phase 2 contract). Foundation only.
import Foundation

public struct CoverCropMeta: Codable, Equatable, Sendable {
    public var rawW: Int
    public var rawH: Int
    public var outW: Int
    public var outH: Int
    public var scale: Double
    public var left: Int
    public var top: Int

    public init(rawW: Int, rawH: Int, outW: Int, outH: Int, scale: Double, left: Int, top: Int) {
        self.rawW = rawW
        self.rawH = rawH
        self.outW = outW
        self.outH = outH
        self.scale = scale
        self.left = left
        self.top = top
    }

    private enum CodingKeys: String, CodingKey {
        case rawW = "raw_w"
        case rawH = "raw_h"
        case outW = "out_w"
        case outH = "out_h"
        case scale, left, top
    }
}

public enum CoverResizeMath {
    /// Computes the exact crop metadata used by `cover_resize_with_crop_meta`:
    /// scale = max(outW/rawW, outH/rawH), resized extents rounded with
    /// Python's banker's rounding, then centered crop offsets.
    public static func coverCrop(rawW: Int, rawH: Int, outW: Int, outH: Int) -> CoverCropMeta {
        precondition(rawW > 0 && rawH > 0 && outW > 0 && outH > 0, "dimensions must be positive")
        let scale = max(Double(outW) / Double(rawW), Double(outH) / Double(rawH))
        // Python round() uses round-half-to-even.
        let resW = Int((Double(rawW) * scale).rounded(.toNearestOrEven))
        let resH = Int((Double(rawH) * scale).rounded(.toNearestOrEven))
        let left = Int(floor(Double(resW - outW) / 2.0))
        let top = Int(floor(Double(resH - outH) / 2.0))
        return CoverCropMeta(
            rawW: rawW,
            rawH: rawH,
            outW: outW,
            outH: outH,
            scale: scale,
            left: left,
            top: top
        )
    }

    /// Valid raw-image box that received cropped depth after `uncrop_depth_to_raw`
    /// (x0, y0 inclusive; x1, y1 exclusive), matching the Python rounding.
    public static func validRawBox(meta: CoverCropMeta) -> (x0: Int, y0: Int, x1: Int, y1: Int) {
        let x0 = Int((Double(meta.left) / meta.scale).rounded(.toNearestOrEven))
        let y0 = Int((Double(meta.top) / meta.scale).rounded(.toNearestOrEven))
        let x1 = min(meta.rawW, Int((Double(meta.left + meta.outW) / meta.scale).rounded(.toNearestOrEven)))
        let y1 = min(meta.rawH, Int((Double(meta.top + meta.outH) / meta.scale).rounded(.toNearestOrEven)))
        return (x0, y0, x1, y1)
    }
}
