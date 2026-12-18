import Foundation
import CoreML
import CoreImage
import UIKit
import ARKit

/// Output of one on-device neural metric depth inference aligned to raw ARKit image coordinates.
struct NeuralDepthFrame {
    let width: Int          // Live TSDF integration width (259)
    let height: Int         // Live TSDF integration height (196)
    let rawWidth: Int       // Original ARFrame.capturedImage width
    let rawHeight: Int      // Original ARFrame.capturedImage height
    /// Normalized inverse depth (disparity) in (0, 1], larger = closer, aligned to raw capturedImage for live preview.
    let disparity: [Float]
    /// Metric depth in meters at 384x288 raw camera coordinates for Metal GPU MVS keyframe fusion.
    let mvsDepthMeters: [Float]
    /// Interleaved RGB bytes (3 * width * height) aligned to raw capturedImage.
    let rgb: [UInt8]
    /// Grayscale luminance bytes (width * height) aligned to raw capturedImage.
    let gray: [UInt8]
}

/// Dual-backend CoreML metric depth engine supporting:
/// - Normal: DepthAnythingV2MetricIndoorSmallF16 (518x392)
/// - AI-Assisted: MoGe-2 ViT-S Normal (768x512, metric scale + validity mask) with graceful DA2 fallback.
final class DepthEngine {
    static let targetWidth = 259
    static let targetHeight = 196
    static let mvsWidth = 384
    static let mvsHeight = 288

    let profile: PipelineProfile
    let activeModelName: String

    private enum BackendKind {
        case da2Metric
        case moge2
    }

    private let backend: BackendKind
    private let inW: Int
    private let inH: Int

    private let coreMLModel: MLModel
    private let ciContext: CIContext
    private var modelInputPB: CVPixelBuffer?
    private var rgbPixelBuffer: CVPixelBuffer?
    private var rgba384PixelBuffer: CVPixelBuffer?
    private var rgbaModelPixelBuffer: CVPixelBuffer?

    init(profile: PipelineProfile = .normal) throws {
        self.profile = profile
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all

        if profile == .aiAssisted,
           let url = Self.locateModel(named: "MoGe2ViTSNormal") {
            self.coreMLModel = try Self.loadModel(at: url, config: cfg)
            self.backend = .moge2
            self.activeModelName = "MoGe-2 ViT-S Normal"
            self.inW = 768
            self.inH = 512
        } else if let url = Self.locateModel(named: "DepthAnythingV2MetricIndoorSmallF16") {
            self.coreMLModel = try Self.loadModel(at: url, config: cfg)
            self.backend = .da2Metric
            self.activeModelName = "DepthAnythingV2 Metric Small"
            self.inW = 518
            self.inH = 392
        } else {
            throw NSError(domain: "PhotoPhantom.DepthEngine", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "No metric depth CoreML model found in app bundle."
            ])
        }

        self.ciContext = CIContext(options: [.useSoftwareRenderer: false])
    }

    private static func locateModel(named name: String) -> URL? {
        Bundle.main.url(forResource: name, withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: name, withExtension: "mlpackage")
    }

    private static func loadModel(at url: URL, config: MLModelConfiguration) throws -> MLModel {
        if url.pathExtension == "mlpackage" {
            let compiled = try MLModel.compileModel(at: url)
            return try MLModel(contentsOf: compiled, configuration: config)
        }
        return try MLModel(contentsOf: url, configuration: config)
    }

    /// Runs aspect-preserving upright metric depth inference and maps both 259x196 live disparity
    /// and 384x288 metric depth back to raw ARKit camera coordinates.
    func estimateDisparity(
        capturedImage: CVPixelBuffer,
        interfaceOrientation: UIInterfaceOrientation
    ) throws -> NeuralDepthFrame {
        let rawW = CVPixelBufferGetWidth(capturedImage)
        let rawH = CVPixelBufferGetHeight(capturedImage)
        let cgOrient = cgOrientation(for: interfaceOrientation)
        let isPortrait = (cgOrient == .right || cgOrient == .left)
        let active = modelActiveRect(
            uprightW: CGFloat(isPortrait ? rawH : rawW),
            uprightH: CGFloat(isPortrait ? rawW : rawH)
        )

        let rawDepth = try runMetricInference(
            ciImage: CIImage(cvPixelBuffer: capturedImage),
            orientation: cgOrient,
            isPortrait: isPortrait
        )

        let mW = Self.mvsWidth
        let mH = Self.mvsHeight
        var mvsDepth = [Float](repeating: 0, count: mW * mH)
        sampleBufferToRaw(
            targetW: mW, targetH: mH,
            outW: inW, outH: inH,
            orientation: cgOrient, activeRect: active,
            readPixel: { ox, oy in rawDepth[oy * inW + ox] },
            into: &mvsDepth
        )

        let targetW = Self.targetWidth
        let targetH = Self.targetHeight
        var disparity = [Float](repeating: 0, count: targetW * targetH)
        sampleBufferToRaw(
            targetW: targetW, targetH: targetH,
            outW: inW, outH: inH,
            orientation: cgOrient, activeRect: active,
            readPixel: { ox, oy in
                let d = max(0.20, rawDepth[oy * inW + ox])
                return d > 0.05 ? min(1.0, 0.25 / d) : 0.0
            },
            into: &disparity
        )

        let (rgb, gray) = extractScaledRGBAndGray(from: capturedImage, rawW: rawW, rawH: rawH, targetW: targetW, targetH: targetH)

        return NeuralDepthFrame(
            width: targetW,
            height: targetH,
            rawWidth: rawW,
            rawHeight: rawH,
            disparity: disparity,
            mvsDepthMeters: mvsDepth,
            rgb: rgb,
            gray: gray
        )
    }

    /// Runs metric depth inference and extracts aligned 384x288 metric depth + RGBA8 bytes for a captured MVS keyframe.
    func captureMVSMetricAndRGBA(
        capturedImage: CVPixelBuffer,
        interfaceOrientation: UIInterfaceOrientation,
        cachedMVSDepth: [Float]? = nil
    ) throws -> (depthMeters: [Float], rgba: [UInt8]) {
        let mW = Self.mvsWidth
        let mH = Self.mvsHeight
        let depth384: [Float]
        if let cached = cachedMVSDepth, cached.count == mW * mH {
            depth384 = cached
        } else {
            let cgOrient = cgOrientation(for: interfaceOrientation)
            let isPortrait = (cgOrient == .right || cgOrient == .left)
            let bw = CVPixelBufferGetWidth(capturedImage), bh = CVPixelBufferGetHeight(capturedImage)
            let active = modelActiveRect(
                uprightW: CGFloat(isPortrait ? bh : bw),
                uprightH: CGFloat(isPortrait ? bw : bh)
            )
            let raw = try runMetricInference(ciImage: CIImage(cvPixelBuffer: capturedImage), orientation: cgOrient, isPortrait: isPortrait)
            var out = [Float](repeating: 0, count: mW * mH)
            sampleBufferToRaw(
                targetW: mW, targetH: mH,
                outW: inW, outH: inH,
                orientation: cgOrient, activeRect: active,
                readPixel: { ox, oy in raw[oy * inW + ox] },
                into: &out
            )
            depth384 = out
        }

        let rgba = extractRGBA(from: CIImage(cvPixelBuffer: capturedImage), srcW: CVPixelBufferGetWidth(capturedImage), srcH: CVPixelBufferGetHeight(capturedImage), dstW: mW, dstH: mH)
        return (depth384, rgba)
    }

    /// Offline helper for Compare / DualComparisonRunner: predicts aligned 384x288 metric depth & RGBA from a saved raw JPEG.
    func estimateMVSInputFromRawCGImage(_ cgImage: CGImage) throws -> (depthMeters: [Float], rgba: [UInt8]) {
        let raw = try runMetricInference(ciImage: CIImage(cgImage: cgImage), orientation: .up, isPortrait: false)
        let mW = Self.mvsWidth
        let mH = Self.mvsHeight
        let active = modelActiveRect(uprightW: CGFloat(cgImage.width), uprightH: CGFloat(cgImage.height))
        var out = [Float](repeating: 0, count: mW * mH)
        sampleBufferToRaw(
            targetW: mW, targetH: mH,
            outW: inW, outH: inH,
            orientation: .up, activeRect: active,
            readPixel: { ox, oy in raw[oy * inW + ox] },
            into: &out
        )
        let rgba = extractRGBA(from: CIImage(cgImage: cgImage), srcW: cgImage.width, srcH: cgImage.height, dstW: mW, dstH: mH)
        return (out, rgba)
    }

    private func runMetricInference(
        ciImage: CIImage,
        orientation: CGImagePropertyOrientation,
        isPortrait: Bool
    ) throws -> [Float] {
        switch backend {
        case .da2Metric:
            let inPB = try prepareModelInputBuffer(from: ciImage, orientation: orientation, isPortrait: isPortrait)
            let provider = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: inPB)])
            let prediction = try coreMLModel.prediction(from: provider)
            guard let multi = prediction.featureValue(for: "depthMeters")?.multiArrayValue else {
                throw NSError(domain: "PhotoPhantom.DepthEngine", code: -2, userInfo: [
                    NSLocalizedDescriptionKey: "Unexpected DA2 CoreML depthMeters output."
                ])
            }
            var rawDepth = [Float](repeating: 0, count: inW * inH)
            let strides = multi.strides.map { $0.intValue }
            let sY = strides.count >= 4 ? strides[2] : inW
            let sX = strides.count >= 4 ? strides[3] : 1
            if multi.dataType == .float16 {
                let ptr = multi.dataPointer.bindMemory(to: Float16.self, capacity: multi.count)
                for y in 0..<inH {
                    let row = y * inW
                    let srcRow = y * sY
                    for x in 0..<inW {
                        rawDepth[row + x] = Float(ptr[srcRow + x * sX])
                    }
                }
            } else {
                let ptr = multi.dataPointer.bindMemory(to: Float32.self, capacity: multi.count)
                for y in 0..<inH {
                    let row = y * inW
                    let srcRow = y * sY
                    for x in 0..<inW {
                        rawDepth[row + x] = ptr[srcRow + x * sX]
                    }
                }
            }
            return rawDepth

        case .moge2:
            let inPB = try prepareModelInputBuffer(from: ciImage, orientation: orientation, isPortrait: isPortrait)
            let ma = try MLMultiArray(shape: [1, 3, NSNumber(value: inH), NSNumber(value: inW)], dataType: .float32)
            let plane = inW * inH
            CVPixelBufferLockBaseAddress(inPB, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(inPB) {
                let bpr = CVPixelBufferGetBytesPerRow(inPB)
                let src = base.assumingMemoryBound(to: UInt8.self)
                let dst = ma.dataPointer.bindMemory(to: Float.self, capacity: 3 * plane)
                let inv255: Float = 1.0 / 255.0
                for y in 0..<inH {
                    let sRow = src + y * bpr
                    let dRow = y * inW
                    for x in 0..<inW {
                        let p = dRow + x
                        dst[0 * plane + p] = Float(sRow[x * 4 + 2]) * inv255
                        dst[1 * plane + p] = Float(sRow[x * 4 + 1]) * inv255
                        dst[2 * plane + p] = Float(sRow[x * 4 + 0]) * inv255
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(inPB, .readOnly)

            let provider = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: ma)])
            let prediction = try coreMLModel.prediction(from: provider)
            guard let pts = prediction.featureValue(for: "points")?.multiArrayValue,
                  let msk = prediction.featureValue(for: "mask")?.multiArrayValue,
                  let ms = prediction.featureValue(for: "metric_scale")?.multiArrayValue else {
                throw NSError(domain: "PhotoPhantom.DepthEngine", code: -3, userInfo: [
                    NSLocalizedDescriptionKey: "Unexpected MoGe-2 CoreML output features."
                ])
            }
            let mScale = ms[0].floatValue
            let pSy = pts.strides[1].intValue, pSx = pts.strides[2].intValue, pSc = pts.strides[3].intValue
            let mSy = msk.strides[1].intValue, mSx = msk.strides[2].intValue
            var rawDepth = [Float](repeating: 0, count: plane)

            if pts.dataType == .float16 {
                let pp = pts.dataPointer.bindMemory(to: Float16.self, capacity: pts.count)
                let mp = msk.dataPointer.bindMemory(to: Float16.self, capacity: msk.count)
                for y in 0..<inH {
                    let row = y * inW
                    for x in 0..<inW {
                        let mv = Float(mp[y * mSy + x * mSx])
                        let zv = Float(pp[y * pSy + x * pSx + 2 * pSc]) * mScale
                        rawDepth[row + x] = (mv > 0.25 && zv.isFinite && zv > 0.08) ? zv : 0.0
                    }
                }
            } else {
                let pp = pts.dataPointer.bindMemory(to: Float32.self, capacity: pts.count)
                let mp = msk.dataPointer.bindMemory(to: Float32.self, capacity: msk.count)
                for y in 0..<inH {
                    let row = y * inW
                    for x in 0..<inW {
                        let mv = mp[y * mSy + x * mSx]
                        let zv = pp[y * pSy + x * pSx + 2 * pSc] * mScale
                        rawDepth[row + x] = (mv > 0.25 && zv.isFinite && zv > 0.08) ? zv : 0.0
                    }
                }
            }
            return rawDepth
        }
    }

    private func prepareModelInputBuffer(
        from sourceCI: CIImage,
        orientation: CGImagePropertyOrientation,
        isPortrait: Bool
    ) throws -> CVPixelBuffer {
        if modelInputPB == nil ||
            CVPixelBufferGetWidth(modelInputPB!) != inW ||
            CVPixelBufferGetHeight(modelInputPB!) != inH {
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [
                kCVPixelBufferCGImageCompatibilityKey: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
            ]
            CVPixelBufferCreate(
                kCFAllocatorDefault,
                inW, inH,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary,
                &pb
            )
            modelInputPB = pb
        }
        guard let pb = modelInputPB else {
            throw NSError(domain: "PhotoPhantom.DepthEngine", code: -5, userInfo: [
                NSLocalizedDescriptionKey: "Failed to allocate CoreML input buffer."
            ])
        }

        var upright = sourceCI.oriented(orientation)
        upright = upright.transformed(by: CGAffineTransform(translationX: -upright.extent.origin.x,
                                                            y: -upright.extent.origin.y))

        let dstRect = CGRect(x: 0, y: 0, width: inW, height: inH)
        // Preserve the true image aspect ratio in every orientation (no stretching): fit inside the tensor, pad with black.
        let rect = modelActiveRect(uprightW: upright.extent.width, uprightH: upright.extent.height)
        let scale = rect.w / max(upright.extent.width, 1)
        let scaled = upright.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let centered = scaled.transformed(by: CGAffineTransform(translationX: rect.x, y: rect.y))
        let rendered: CIImage
        if rect.x > 0.5 || rect.y > 0.5 {
            let blackBG = CIImage(color: .black).cropped(to: dstRect)
            rendered = centered.composited(over: blackBG).cropped(to: dstRect)
        } else {
            rendered = centered.cropped(to: dstRect)
        }

        ciContext.render(rendered, to: pb, bounds: dstRect, colorSpace: CGColorSpaceCreateDeviceRGB())
        return pb
    }

    /// Active (non-padded) model-space rectangle for an upright image of the given size.
    private func modelActiveRect(uprightW: CGFloat, uprightH: CGFloat) -> (x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat) {
        let w = max(uprightW, 1), h = max(uprightH, 1)
        let scale = min(CGFloat(inW) / w, CGFloat(inH) / h)
        let aw = w * scale, ah = h * scale
        return ((CGFloat(inW) - aw) * 0.5, (CGFloat(inH) - ah) * 0.5, aw, ah)
    }

    private func sampleBufferToRaw(
        targetW: Int,
        targetH: Int,
        outW: Int,
        outH: Int,
        orientation: CGImagePropertyOrientation,
        activeRect: (x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat),
        readPixel: (Int, Int) -> Float,
        into output: inout [Float]
    ) {
        let invTW = 1.0 / Float(max(targetW - 1, 1))
        let invTH = 1.0 / Float(max(targetH - 1, 1))
        // Inset 2px from the active region so letterbox boundary pixels never bleed
        let minOX = Float(activeRect.x) + 2.0
        let minOY = Float(activeRect.y) + 2.0
        let spanOX = max(1.0, Float(activeRect.w) - 5.0)
        let spanOY = max(1.0, Float(activeRect.h) - 5.0)

        for y in 0..<targetH {
            let ny = Float(y) * invTH
            let rowBase = y * targetW
            for x in 0..<targetW {
                let nx = Float(x) * invTW
                let (ux, uy) = rawToUprightNormalized(nx: nx, ny: ny, orientation: orientation)
                let ox = min(outW - 1, max(0, Int((minOX + ux * spanOX).rounded())))
                let oy = min(outH - 1, max(0, Int((minOY + uy * spanOY).rounded())))
                output[rowBase + x] = readPixel(ox, oy)
            }
        }
    }

    private func rawToUprightNormalized(
        nx: Float,
        ny: Float,
        orientation: CGImagePropertyOrientation
    ) -> (Float, Float) {
        switch orientation {
        case .up:
            return (nx, ny)
        case .down:
            return (1.0 - nx, 1.0 - ny)
        case .right:
            return (1.0 - ny, nx)
        case .left:
            return (ny, 1.0 - nx)
        default:
            return (nx, ny)
        }
    }

    private func extractRGBA(from ciImg: CIImage, srcW: Int, srcH: Int, dstW: Int, dstH: Int) -> [UInt8] {
        if rgba384PixelBuffer == nil ||
            CVPixelBufferGetWidth(rgba384PixelBuffer!) != dstW ||
            CVPixelBufferGetHeight(rgba384PixelBuffer!) != dstH {
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [
                kCVPixelBufferCGImageCompatibilityKey: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
            ]
            CVPixelBufferCreate(
                kCFAllocatorDefault, dstW, dstH, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb
            )
            rgba384PixelBuffer = pb
        }
        var rgba = [UInt8](repeating: 255, count: dstW * dstH * 4)
        guard let pb = rgba384PixelBuffer else { return rgba }

        let scaled = ciImg.transformed(by: CGAffineTransform(
            scaleX: CGFloat(dstW) / CGFloat(max(srcW, 1)),
            y: CGFloat(dstH) / CGFloat(max(srcH, 1))
        ))
        ciContext.render(scaled, to: pb, bounds: CGRect(x: 0, y: 0, width: dstW, height: dstH), colorSpace: CGColorSpaceCreateDeviceRGB())

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return rgba }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let src = base.assumingMemoryBound(to: UInt8.self)
        for y in 0..<dstH {
            let sRow = src + y * bpr
            let dRow = y * dstW * 4
            for x in 0..<dstW {
                rgba[dRow + x * 4 + 0] = sRow[x * 4 + 2]
                rgba[dRow + x * 4 + 1] = sRow[x * 4 + 1]
                rgba[dRow + x * 4 + 2] = sRow[x * 4 + 0]
                rgba[dRow + x * 4 + 3] = 255
            }
        }
        return rgba
    }

    private func extractScaledRGBAndGray(
        from capturedImage: CVPixelBuffer,
        rawW: Int,
        rawH: Int,
        targetW: Int,
        targetH: Int
    ) -> ([UInt8], [UInt8]) {
        if rgbPixelBuffer == nil {
            var pb: CVPixelBuffer?
            let attrs: [CFString: Any] = [
                kCVPixelBufferCGImageCompatibilityKey: true,
                kCVPixelBufferCGBitmapContextCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary
            ]
            CVPixelBufferCreate(
                kCFAllocatorDefault,
                targetW,
                targetH,
                kCVPixelFormatType_32BGRA,
                attrs as CFDictionary,
                &pb
            )
            rgbPixelBuffer = pb
        }

        var rgb = [UInt8](repeating: 0, count: targetW * targetH * 3)
        var gray = [UInt8](repeating: 0, count: targetW * targetH)
        guard let pb = rgbPixelBuffer else { return (rgb, gray) }

        let ciImg = CIImage(cvPixelBuffer: capturedImage)
        let sx = CGFloat(targetW) / CGFloat(rawW)
        let sy = CGFloat(targetH) / CGFloat(rawH)
        let scaled = ciImg.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        ciContext.render(
            scaled,
            to: pb,
            bounds: CGRect(x: 0, y: 0, width: targetW, height: targetH),
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return (rgb, gray) }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let src = base.assumingMemoryBound(to: UInt8.self)

        for y in 0..<targetH {
            let srcRow = src + y * bpr
            let grayRow = y * targetW
            let dstRow = grayRow * 3
            for x in 0..<targetW {
                let b = srcRow[x * 4]
                let g = srcRow[x * 4 + 1]
                let r = srcRow[x * 4 + 2]
                let dstIdx = dstRow + x * 3
                rgb[dstIdx] = r
                rgb[dstIdx + 1] = g
                rgb[dstIdx + 2] = b
                gray[grayRow + x] = UInt8((77 * Int(r) + 150 * Int(g) + 29 * Int(b)) >> 8)
            }
        }
        return (rgb, gray)
    }

    private func cgOrientation(for uiOrientation: UIInterfaceOrientation) -> CGImagePropertyOrientation {
        switch uiOrientation {
        case .landscapeRight:
            return .up
        case .landscapeLeft:
            return .down
        case .portraitUpsideDown:
            return .left
        case .portrait, .unknown:
            return .right
        @unknown default:
            return .right
        }
    }
}
