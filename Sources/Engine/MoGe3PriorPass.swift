import Foundation
import CoreML
import CoreGraphics
import ImageIO
import UIKit
import simd

/// High-quality MoGe-3 ViT-L Normal (CoreML, 512x768 letterboxed input) prior pass for AI-Assisted scans.
///
/// Loads the community CoreML conversion `MoGe3ViTLNormal.mlmodelc` (ebowwa/moge-3-coreml, 633 MB FP16),
/// feeds the saved upright keyframe photo through an aspect-true black letterbox, multiplies the metric
/// scale head, and resamples the metric depth onto the 384x288 raw-camera MVS grid used by Metal MVS.
final class MoGe3PriorPass {
    static let mvsW = 384
    static let mvsH = 288
    private static let inW = 768
    private static let inH = 512

    private let compiledURL: URL
    private var model: MLModel?

    init() throws {
        guard let url = Bundle.main.url(forResource: "MoGe3ViTLNormal", withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: "MoGe3ViTLNormal", withExtension: "mlpackage") else {
            throw NSError(domain: "PhotoPhantom.MoGe3", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "MoGe3ViTLNormal model missing from bundle."
            ])
        }
        self.compiledURL = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
    }

    deinit { model = nil }

    private func ensureModel() throws -> MLModel {
        if let m = model { return m }
        let cfg = MLModelConfiguration()
        #if targetEnvironment(simulator)
        cfg.computeUnits = .cpuOnly
        #else
        // .all can hand back ANE-layout outputs; GPU is deterministic and matches the offline harness.
        cfg.computeUnits = .cpuAndGPU
        #endif
        let m = try MLModel(contentsOf: compiledURL, configuration: cfg)
        model = m
        return m
    }

    /// Replace each keyframe's live prior depth with MoGe-3 ViT-L metric depth. On any per-frame failure the
    /// original (MoGe-2 ViT-S live) depth is kept so reconstruction still completes.
    func refine(
        inputs: inout [MVSKeyframeInput],
        keyframes: [CapturedKeyframe],
        outputDirectory: URL,
        progress: ((Int, Int) -> Void)? = nil
    ) {
        guard inputs.count == keyframes.count, !keyframes.isEmpty else { return }
        let total = keyframes.count
        guard (try? ensureModel()) != nil else {
            progress?(total, total)
            return
        }
        for k in 0..<total {
            autoreleasepool {
                let kf = keyframes[k]
                let photoURL = outputDirectory.appendingPathComponent(kf.imageFilename)
                if let src = CGImageSourceCreateWithURL(photoURL as CFURL, nil),
                   let cg = CGImageSourceCreateImageAtIndex(src, 0, nil),
                   let depth = computeMVSPrior(cgImage: cg, keyframe: kf) {
                    let old = inputs[k]
                    inputs[k] = MVSKeyframeInput(
                        rgba: old.rgba,
                        neuralMetricDepth: depth,
                        cameraTransform: old.cameraTransform,
                        intrinsics: old.intrinsics,
                        rawWidth: old.rawWidth,
                        rawHeight: old.rawHeight
                    )
                }
            }
            progress?(k + 1, total)
        }
    }

    private func computeMVSPrior(cgImage: CGImage, keyframe: CapturedKeyframe) -> [Float]? {
        guard let model = try? ensureModel() else { return nil }
        let imgW = cgImage.width, imgH = cgImage.height
        guard imgW > 0, imgH > 0 else { return nil }

        let inW = Self.inW, inH = Self.inH
        let scale = min(CGFloat(inW) / CGFloat(imgW), CGFloat(inH) / CGFloat(imgH))
        let aw = CGFloat(imgW) * scale
        let ah = CGFloat(imgH) * scale
        let ox = (CGFloat(inW) - aw) * 0.5
        let oy = (CGFloat(inH) - ah) * 0.5

        // Aspect-true letterbox into an opaque black RGBA8 canvas.
        var rgba = [UInt8](repeating: 0, count: inW * inH * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: inW, height: inH, bitsPerComponent: 8, bytesPerRow: inW * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: inW, height: inH))
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: ox, y: oy, width: aw, height: ah))

        let plane = inW * inH
        guard let input = try? MLMultiArray(
            shape: [1, 3, NSNumber(value: inH), NSNumber(value: inW)], dataType: .float32
        ) else { return nil }
        let dst = input.dataPointer.bindMemory(to: Float.self, capacity: 3 * plane)
        let inv255: Float = 1.0 / 255.0
        for p in 0..<plane {
            let base = p * 4
            dst[p] = Float(rgba[base + 0]) * inv255
            dst[plane + p] = Float(rgba[base + 1]) * inv255
            dst[2 * plane + p] = Float(rgba[base + 2]) * inv255
        }

        guard let pred = try? model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: input)
        ])) else { return nil }
        guard let pts = pred.featureValue(for: "points")?.multiArrayValue,
              let msk = pred.featureValue(for: "mask")?.multiArrayValue,
              let msArr = pred.featureValue(for: "metric_scale")?.multiArrayValue else { return nil }
        let metricScale = msArr[0].floatValue
        guard metricScale.isFinite, metricScale > 0.01 else { return nil }

        let shape = pts.shape.map { $0.intValue }
        guard shape.count == 4, shape[1] > 0, shape[2] > 0 else { return nil }
        let OH = shape[1], OW = shape[2]
        let pSy = pts.strides[1].intValue
        let pSx = pts.strides[2].intValue
        let pSc = pts.strides[3].intValue
        let mShape = msk.shape.map { $0.intValue }
        let mSy = msk.strides[mShape.count - 2].intValue
        let mSx = msk.strides[mShape.count - 1].intValue
        let ptsFP16 = pts.dataType == .float16
        let mskFP16 = msk.dataType == .float16
        guard (ptsFP16 || pts.dataType == .float32), (mskFP16 || msk.dataType == .float32) else { return nil }

        let orientRaw = keyframe.orientationRaw != 0
            ? keyframe.orientationRaw
            : (imgH > imgW ? CGImagePropertyOrientation.right.rawValue : CGImagePropertyOrientation.up.rawValue)
        let orient = CGImagePropertyOrientation(rawValue: UInt32(orientRaw)) ?? .right
        let oxF = Float(ox), oyF = Float(oy), awF = Float(aw), ahF = Float(ah)

        let mW = Self.mvsW, mH = Self.mvsH
        var out = [Float](repeating: 0, count: mW * mH)
        var valid = 0
        msk.withUnsafeBytes { (maskBytes: UnsafeRawBufferPointer) in
            pts.withUnsafeBytes { (pointBytes: UnsafeRawBufferPointer) in
                guard maskBytes.count > 0, pointBytes.count > 0 else { return }
                @inline(__always) func maskAt(_ x: Int, _ y: Int) -> Float {
                    let i = y * mSy + x * mSx
                    let offset = i * (mskFP16 ? 2 : 4)
                    guard offset + (mskFP16 ? 2 : 4) <= maskBytes.count else { return 0 }
                    return mskFP16
                        ? Float(maskBytes.load(fromByteOffset: offset, as: Float16.self))
                        : maskBytes.load(fromByteOffset: offset, as: Float.self)
                }
                @inline(__always) func pointZ(_ x: Int, _ y: Int) -> Float {
                    let i = y * pSy + x * pSx + 2 * pSc
                    let offset = i * (ptsFP16 ? 2 : 4)
                    guard offset + (ptsFP16 ? 2 : 4) <= pointBytes.count else { return 0 }
                    return ptsFP16
                        ? Float(pointBytes.load(fromByteOffset: offset, as: Float16.self))
                        : pointBytes.load(fromByteOffset: offset, as: Float.self)
                }
                for ty in 0..<mH {
                    let ny = (Float(ty) + 0.5) / Float(mH)
                    for tx in 0..<mW {
                        let nx = (Float(tx) + 0.5) / Float(mW)
                        let (ux, uy) = Self.rawToUprightNormalized(nx: nx, ny: ny, orientation: orient)
                        let ix = min(OW - 1, max(0, Int(oxF + ux * awF)))
                        let iy = min(OH - 1, max(0, Int(oyF + uy * ahF)))
                        guard maskAt(ix, iy) > 0.25 else { continue }
                        let z = pointZ(ix, iy) * metricScale
                        if z.isFinite, z > 0.08 {
                            out[ty * mW + tx] = z
                            valid += 1
                        }
                    }
                }
            }
        }
        return valid > mW * mH / 20 ? out : nil
    }

    private static func rawToUprightNormalized(
        nx: Float, ny: Float, orientation: CGImagePropertyOrientation
    ) -> (Float, Float) {
        switch orientation {
        case .up: return (nx, ny)
        case .down: return (1.0 - nx, 1.0 - ny)
        case .right: return (1.0 - ny, nx)
        case .left: return (ny, 1.0 - nx)
        case .upMirrored: return (1.0 - nx, ny)
        case .downMirrored: return (nx, 1.0 - ny)
        case .leftMirrored: return (1.0 - ny, 1.0 - nx)
        case .rightMirrored: return (ny, nx)
        @unknown default: return (nx, ny)
        }
    }

    // MARK: - Debug self-check (cold model load + one real inference)

    #if DEBUG
    /// Run with `-moge3selfcheck`; prints one `MOGE3_SELFCHECK` line to the console.
    static func runSelfCheck() {
        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let pass = try MoGe3PriorPass()
            _ = try pass.ensureModel()
            let t1 = CFAbsoluteTimeGetCurrent()
            guard let url = Bundle.main.url(forResource: "moge3_probe", withExtension: "jpg"),
                  let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
                print("MOGE3_SELFCHECK image FAIL")
                return
            }
            let kf = CapturedKeyframe(
                id: "selfcheck", label: "", imageFilename: "", rawPhotoFilename: "",
                timestamp: 0, cameraTransform: matrix_identity_float4x4,
                intrinsics: simd_float3x3(diagonal: SIMD3<Float>(1456.9, 1456.9, 1)),
                rawWidth: 1920, rawHeight: 1440, previewWidth: 259, previewHeight: 196,
                previewRGB: [], orientationRaw: CGImagePropertyOrientation.right.rawValue
            )
            let d = pass.computeMVSPrior(cgImage: cg, keyframe: kf)
            let t2 = CFAbsoluteTimeGetCurrent()
            let valid = (d ?? []).filter { $0 > 0 }.count
            let med = (d ?? []).filter { $0 > 0 }.sorted().dropFirst(valid / 2).first ?? 0
            print(String(format: "MOGE3_SELFCHECK load=%.2fs infer=%.2fs ok=%@ valid=%d medDepth=%.2f",
                         t1 - t0, t2 - t1, d != nil ? "YES" : "NO", valid, med))
        } catch {
            print("MOGE3_SELFCHECK FAIL \(error)")
        }
    }
    #endif
}
