// JPEG frame preprocessing for LingBot-Map 2.0 on-device inference.
//
// Mirrors `cover_resize_with_crop_meta` in mac_engine/lingbot_mps.py:
//   scale = max(outW / rawW, outH / rawH)
//   resized = cv2.resize(rgb, (round(rawW*scale), round(rawH*scale)), INTER_AREA)
//   left = (resW - outW) // 2, top = (resH - outH) // 2
//   cropped = resized[top:top+outH, left:left+outW]
// then RGB channel order, float [0, 1], CHW [3, H, W] (the frame_encoder asset
// applies ImageNet normalization internally).
//
// The resize uses a separable area (box) filter over the exact source footprint
// of each cropped destination pixel, approximating OpenCV INTER_AREA. The
// crop metadata comes from PhotoPhantomKit's `CoverResizeMath.coverCrop` so the
// geometry matches the Python pipeline (used for raw-frame mapping if needed).
import Foundation
import UIKit
import CoreGraphics
import PhotoPhantomKit

enum ImagePreprocessor {
    /// One resampled tap contributing to an output pixel.
    private struct Tap {
        let index: Int
        let weight: Float
    }

    /// Loads `jpegURL`, normalises EXIF orientation to upright, cover-resizes and
    /// centre-crops to `width x height`, and returns both:
    /// - `chw`: planar RGB Float32 `[3, height, width]` in `[0, 1]` (NCHW input)
    /// - `rgbUInt8`: interleaved RGB `[height, width, 3]` UInt8 for vertex colours
    static func processedRGB(
        jpegURL: URL, width: Int, height: Int
    ) throws -> (chw: [Float], rgbUInt8: [UInt8]) {
        guard width > 0, height > 0 else {
            throw ReconstructionError.invalidSession(
                "Invalid model geometry \(width)x\(height) for frame preprocessing")
        }

        let decoded = try decodeUprightRGB(jpegURL: jpegURL)
        let rawW = decoded.width
        let rawH = decoded.height
        let rgba = decoded.rgbx

        let meta = CoverResizeMath.coverCrop(rawW: rawW, rawH: rawH, outW: width, outH: height)
        let scale = meta.scale
        guard scale.isFinite, scale > 0 else {
            throw ReconstructionError.invalidSession(
                "Invalid cover-resize scale for frame \(jpegURL.lastPathComponent)")
        }

        let invScale = 1.0 / scale
        let xTaps = makeTaps(offsetPx: meta.left, count: width, invScale: invScale, limit: rawW)
        let yTaps = makeTaps(offsetPx: meta.top, count: height, invScale: invScale, limit: rawH)

        guard let minRow = yTaps.compactMap({ $0.first?.index }).min(),
              let maxRow = yTaps.compactMap({ $0.last?.index }).max(),
              minRow <= maxRow, maxRow < rawH else {
            throw ReconstructionError.invalidSession(
                "Cover crop for frame \(jpegURL.lastPathComponent) falls outside the source image "
                    + "(\(rawW)x\(rawH) -> \(width)x\(height))")
        }

        // Pass 1: horizontal area resample of the needed source rows into a
        // temporary [rows, width, 3] float buffer (still RGB, 0...255).
        let rowCount = maxRow - minRow + 1
        var horizontal = [Float](repeating: 0, count: rowCount * width * 3)
        rgba.withUnsafeBufferPointer { src in
            horizontal.withUnsafeMutableBufferPointer { dst in
                for y in minRow...maxRow {
                    let srcRowBase = y * rawW * 4
                    let dstRowBase = (y - minRow) * width * 3
                    for x in 0..<width {
                        var r: Float = 0
                        var g: Float = 0
                        var b: Float = 0
                        for tap in xTaps[x] {
                            let p = srcRowBase + tap.index * 4
                            let w = tap.weight
                            r += Float(src[p]) * w
                            g += Float(src[p + 1]) * w
                            b += Float(src[p + 2]) * w
                        }
                        let o = dstRowBase + x * 3
                        dst[o] = r
                        dst[o + 1] = g
                        dst[o + 2] = b
                    }
                }
            }
        }

        // Pass 2: vertical area resample -> UInt8 RGB + planar float CHW.
        let plane = width * height
        var chw = [Float](repeating: 0, count: 3 * plane)
        var rgbUInt8 = [UInt8](repeating: 0, count: plane * 3)
        horizontal.withUnsafeBufferPointer { src in
            chw.withUnsafeMutableBufferPointer { chwBuf in
                rgbUInt8.withUnsafeMutableBufferPointer { rgbBuf in
                    for y in 0..<height {
                        let taps = yTaps[y]
                        for x in 0..<width {
                            var r: Float = 0
                            var g: Float = 0
                            var b: Float = 0
                            for tap in taps {
                                let o = ((tap.index - minRow) * width + x) * 3
                                let w = tap.weight
                                r += src[o] * w
                                g += src[o + 1] * w
                                b += src[o + 2] * w
                            }
                            let rClamped = r.isFinite ? min(max(r, 0), 255) : 0
                            let gClamped = g.isFinite ? min(max(g, 0), 255) : 0
                            let bClamped = b.isFinite ? min(max(b, 0), 255) : 0
                            let r8 = UInt8(rClamped.rounded())
                            let g8 = UInt8(gClamped.rounded())
                            let b8 = UInt8(bClamped.rounded())
                            let pixel = y * width + x
                            rgbBuf[pixel * 3] = r8
                            rgbBuf[pixel * 3 + 1] = g8
                            rgbBuf[pixel * 3 + 2] = b8
                            // Match torch: uint8 pixels / 255 in Float32 (0...1).
                            chwBuf[pixel] = Float(r8) / 255.0
                            chwBuf[plane + pixel] = Float(g8) / 255.0
                            chwBuf[2 * plane + pixel] = Float(b8) / 255.0
                        }
                    }
                }
            }
        }
        return (chw, rgbUInt8)
    }

    /// Convenience: only the planar CHW floats for a list of frames.
    static func processedCHW(jpegURLs: [URL], width: Int, height: Int) throws -> [[Float]] {
        var out: [[Float]] = []
        out.reserveCapacity(jpegURLs.count)
        for url in jpegURLs {
            out.append(try processedRGB(jpegURL: url, width: width, height: height).chw)
        }
        return out
    }

    // MARK: - Decode

    /// Decodes a JPEG to upright RGBA8 bytes (row-major, 4 bytes/pixel:
    /// R, G, B, A; JPEGs are opaque so alpha == 255). EXIF orientation is
    /// normalised via `UIImage.draw(in:)`.
    private static func decodeUprightRGB(jpegURL: URL) throws -> (rgbx: [UInt8], width: Int, height: Int) {
        guard let image = UIImage(contentsOfFile: jpegURL.path) else {
            throw ReconstructionError.invalidSession(
                "Could not decode JPEG frame '\(jpegURL.lastPathComponent)'")
        }
        let pixelW = Int((image.size.width * image.scale).rounded())
        let pixelH = Int((image.size.height * image.scale).rounded())
        guard pixelW > 0, pixelH > 0 else {
            throw ReconstructionError.invalidSession(
                "Frame '\(jpegURL.lastPathComponent)' has zero dimensions")
        }

        var rgbx = [UInt8](repeating: 0, count: pixelW * pixelH * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let bytesPerRow = pixelW * 4
        let ok: Bool = rgbx.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress,
                  let ctx = CGContext(
                    data: base,
                    width: pixelW,
                    height: pixelH,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo
                  ) else {
                return false
            }
            ctx.interpolationQuality = .none
            // CoreGraphics origin is bottom-left; flip so UIKit draws top-down.
            ctx.translateBy(x: 0, y: CGFloat(pixelH))
            ctx.scaleBy(x: 1, y: -1)
            UIGraphicsPushContext(ctx)
            image.draw(in: CGRect(x: 0, y: 0, width: CGFloat(pixelW), height: CGFloat(pixelH)))
            UIGraphicsPopContext()
            return true
        }
        guard ok else {
            throw ReconstructionError.invalidSession(
                "Could not create a \(pixelW)x\(pixelH) bitmap context for frame '\(jpegURL.lastPathComponent)'")
        }
        return (rgbx, pixelW, pixelH)
    }

    // MARK: - Area filter taps

    /// Builds normalized 1-D area-filter taps for destination pixels
    /// `offsetPx ..< offsetPx + count` of a cv2-style `INTER_AREA` resize of
    /// factor `scale = 1 / invScale`. Each output pixel spans the source
    /// interval `[(offsetPx + k) * invScale, (offsetPx + k + 1) * invScale]`.
    private static func makeTaps(offsetPx: Int, count: Int, invScale: Double, limit: Int) -> [[Tap]] {
        var result: [[Tap]] = []
        result.reserveCapacity(count)
        for k in 0..<count {
            let s0 = Double(offsetPx + k) * invScale
            let s1 = s0 + invScale
            let i0 = max(0, Int(floor(s0)))
            let i1 = min(limit - 1, Int(ceil(s1)) - 1)
            var taps: [Tap] = []
            var total: Float = 0
            if i1 >= i0 {
                for i in i0...i1 {
                    let lo = max(s0, Double(i))
                    let hi = min(s1, Double(i + 1))
                    let overlap = hi - lo
                    if overlap > 0 {
                        let w = Float(overlap)
                        taps.append(Tap(index: i, weight: w))
                        total += w
                    }
                }
            }
            if total > 0 {
                for j in 0..<taps.count {
                    taps[j] = Tap(index: taps[j].index, weight: taps[j].weight / total)
                }
            } else {
                let center = min(max(Int(floor((s0 + s1) * 0.5)), 0), max(limit - 1, 0))
                taps = [Tap(index: center, weight: 1)]
            }
            result.append(taps)
        }
        return result
    }
}
