import Foundation
import CoreML
import CoreGraphics
import ImageIO

/// High-quality MoGe-2 ViT-L Normal (331M params, mixed fp16 CoreML) prior pass for AI-Assisted Room mode.
/// Runs the upright keyframe photo through the package's native `portrait` (728×966) or `landscape` (966×728)
/// function, recovers MoGe's focal-conditioned z-shift, scales by the learned metric scale, and resamples the
/// metric depth back onto the 384×288 raw-camera MVS grid used by the Metal plane-sweep stage.
final class LargePriorRefiner {
    static let mvsW = 384
    static let mvsH = 288
    private static let inPortraitW = 728
    private static let inPortraitH = 966
    private static let inLandscapeW = 966
    private static let inLandscapeH = 728

    private let compiledURL: URL
    private var model: MLModel?
    private var loadedPortrait: Bool?

    init() throws {
        guard let url = Bundle.main.url(forResource: "MoGe2ViTLNormal", withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: "MoGe2ViTLNormal", withExtension: "mlpackage") else {
            throw NSError(domain: "PhotoPhantom.LargePrior", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "MoGe2ViTLNormal model missing from bundle."
            ])
        }
        if url.pathExtension == "mlmodelc" {
            self.compiledURL = url
        } else {
            self.compiledURL = try MLModel.compileModel(at: url)
        }
    }

    deinit { model = nil }

    private func ensureModel(portrait: Bool) throws -> MLModel {
        if let m = model, loadedPortrait == portrait { return m }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndGPU
        cfg.functionName = portrait ? "portrait" : "landscape"
        model = nil
        let m = try MLModel(contentsOf: compiledURL, configuration: cfg)
        model = m
        loadedPortrait = portrait
        return m
    }

    /// Replace each MVS keyframe's fast prior depth with the ViT-L metric prior computed from its upright photo.
    func refine(
        inputs: inout [MVSKeyframeInput],
        keyframes: [CapturedKeyframe],
        outputDirectory: URL,
        progress: ((Int, Int) -> Void)? = nil
    ) {
        guard inputs.count == keyframes.count else { return }
        let total = keyframes.count
        for k in 0..<total {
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
            progress?(k + 1, total)
        }
    }

    private func computeMVSPrior(cgImage: CGImage, keyframe: CapturedKeyframe) -> [Float]? {
        let imgW = cgImage.width, imgH = cgImage.height
        let isPortrait = imgH > imgW
        guard let model = try? ensureModel(portrait: isPortrait) else { return nil }
        let inW = isPortrait ? Self.inPortraitW : Self.inLandscapeW
        let inH = isPortrait ? Self.inPortraitH : Self.inLandscapeH

        // Resize upright photo to the model input grid as planar RGB float32 [0,1]
        var rgba = [UInt8](repeating: 0, count: inW * inH * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: inW, height: inH, bitsPerComponent: 8, bytesPerRow: inW * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: inW, height: inH))

        let plane = inW * inH
        guard let input = try? MLMultiArray(shape: [1, 3, NSNumber(value: inH), NSNumber(value: inW)], dataType: .float32) else { return nil }
        let inPtr = input.dataPointer.bindMemory(to: Float.self, capacity: 3 * plane)
        let inv255: Float = 1.0 / 255.0
        for p in 0..<plane {
            inPtr[p] = Float(rgba[p * 4 + 0]) * inv255
            inPtr[plane + p] = Float(rgba[p * 4 + 1]) * inv255
            inPtr[2 * plane + p] = Float(rgba[p * 4 + 2]) * inv255
        }

        guard let pred = try? model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: input)
        ])) else { return nil }
        guard let pts = pred.featureValue(for: "points")?.multiArrayValue,
              let msk = pred.featureValue(for: "mask")?.multiArrayValue,
              let msArr = pred.featureValue(for: "metric_scale")?.multiArrayValue else { return nil }
        let metricScale = msArr[0].floatValue
        guard metricScale.isFinite, metricScale > 0.01 else { return nil }

        // Shapes: points [1, 3, OH, OW] (float32), mask [1, 1, OH, OW] (float32)
        let shape = pts.shape.map { $0.intValue }
        guard shape.count == 4 else { return nil }
        let OH = shape[2], OW = shape[3]
        let cOff = pts.strides[1].intValue, sY = pts.strides[2].intValue, sX = pts.strides[3].intValue
        let mSY = msk.strides[msk.shape.count - 2].intValue, mSX = msk.strides[msk.shape.count - 1].intValue
        let ptsFP16 = (pts.dataType == .float16)
        let mskFP16 = (msk.dataType == .float16)
        let p16 = ptsFP16 ? pts.dataPointer.bindMemory(to: Float16.self, capacity: pts.count) : nil
        let p32 = ptsFP16 ? nil : pts.dataPointer.bindMemory(to: Float.self, capacity: pts.count)
        let m16 = mskFP16 ? msk.dataPointer.bindMemory(to: Float16.self, capacity: msk.count) : nil
        let m32 = mskFP16 ? nil : msk.dataPointer.bindMemory(to: Float.self, capacity: msk.count)

        @inline(__always) func pointAt(_ x: Int, _ y: Int) -> (Float, Float, Float) {
            let i = y * sY + x * sX
            if let p = p16 {
                return (Float(p[i]), Float(p[i + cOff]), Float(p[i + 2 * cOff]))
            } else if let p = p32 {
                return (p[i], p[i + cOff], p[i + 2 * cOff])
            }
            return (0, 0, 0)
        }
        @inline(__always) func maskAt(_ x: Int, _ y: Int) -> Float {
            let i = y * mSY + x * mSX
            if let m = m16 { return Float(m[i]) }
            if let m = m32 { return m[i] }
            return 0
        }

        // Focal normalized to MoGe's half-diagonal view-plane coordinates (derived from ARKit intrinsics)
        let orientRaw = keyframe.orientationRaw != 0 ? keyframe.orientationRaw : (isPortrait ? CGImagePropertyOrientation.right.rawValue : CGImagePropertyOrientation.up.rawValue)
        let orient = CGImagePropertyOrientation(rawValue: orientRaw) ?? (isPortrait ? .right : .up)
        let rawW = max(keyframe.rawWidth, 1), rawH = max(keyframe.rawHeight, 1)
        let fxRaw = keyframe.intrinsics.columns.0.x
        let fyRaw = keyframe.intrinsics.columns.1.y
        let diag = Float(sqrt(Double(inW * inW + inH * inH)))
        let focalTensor: Float
        if isPortrait {
            // upright horizontal axis corresponds to raw camera vertical axis (90° rotation)
            focalTensor = (fyRaw > 1 ? fyRaw : fxRaw) * Float(inW) / Float(rawH)
        } else {
            focalTensor = (fxRaw > 1 ? fxRaw : fyRaw) * Float(inW) / Float(rawW)
        }
        let focalNorm = 2.0 * focalTensor / diag

        // MoGe recover_focal_shift: min |focal * xy / (z + shift) - uv| on a 64×64 masked grid
        let gh = min(64, OH), gw = min(64, OW)
        let aspect = Float(OW) / Float(OH)
        let spanX = aspect / sqrt(1 + aspect * aspect)
        let spanY = 1 / sqrt(1 + aspect * aspect)
        var uv: [SIMD2<Float>] = []
        var xy: [SIMD2<Float>] = []
        var zs: [Float] = []
        uv.reserveCapacity(gh * gw); xy.reserveCapacity(gh * gw); zs.reserveCapacity(gh * gw)
        for gy in 0..<gh {
            let sy = min(OH - 1, Int((Float(gy) + 0.5) / Float(gh) * Float(OH)))
            let v = -spanY * Float(OH - 1) / Float(OH) + 2 * spanY * Float(OH - 1) / Float(OH) * Float(sy) / Float(OH - 1)
            for gx in 0..<gw {
                let sx = min(OW - 1, Int((Float(gx) + 0.5) / Float(gw) * Float(OW)))
                guard maskAt(sx, sy) > 0.5 else { continue }
                let (x, y, z) = pointAt(sx, sy)
                guard z.isFinite, x.isFinite, y.isFinite else { continue }
                let u = -spanX * Float(OW - 1) / Float(OW) + 2 * spanX * Float(OW - 1) / Float(OW) * Float(sx) / Float(OW - 1)
                uv.append(SIMD2(u, v)); xy.append(SIMD2(x, y)); zs.append(z)
            }
        }
        guard uv.count >= 20, focalNorm.isFinite, focalNorm > 0.05 else { return nil }
        var shift: Float = 0
        for _ in 0..<60 {
            var num: Float = 0, den: Float = 0
            for i in 0..<uv.count {
                let zz = zs[i] + shift
                if abs(zz) < 1e-3 { continue }
                let inv = 1 / zz
                let px = focalNorm * xy[i].x * inv, py = focalNorm * xy[i].y * inv
                let rx = px - uv[i].x, ry = py - uv[i].y
                let jx = -px * inv, jy = -py * inv
                let w = 1.0 / (1.0 + (rx * rx + ry * ry) * 0.25)
                num += w * (rx * jx + ry * jy)
                den += w * (jx * jx + jy * jy)
            }
            if den < 1e-9 { break }
            let step = -num / den
            shift += max(-2.0, min(2.0, step))
            if abs(step) < 1e-5 { break }
        }
        guard shift.isFinite, abs(shift) < 5.0 else { return nil }

        // Resample metric depth back onto the 384×288 raw-camera grid used by MVS / TSDF
        let mW = Self.mvsW, mH = Self.mvsH
        var depthOut = [Float](repeating: 0, count: mW * mH)
        var valid = 0
        for ty in 0..<mH {
            let ny = (Float(ty) + 0.5) / Float(mH)
            for tx in 0..<mW {
                let nx = (Float(tx) + 0.5) / Float(mW)
                let (ux, uy) = Self.rawToUprightNormalized(nx: nx, ny: ny, orientation: orient)
                let ox = min(OW - 1, max(0, Int(ux * Float(OW))))
                let oy = min(OH - 1, max(0, Int(uy * Float(OH))))
                guard maskAt(ox, oy) > 0.25 else { continue }
                let (_, _, z) = pointAt(ox, oy)
                let zm = (z + shift) * metricScale
                if zm.isFinite && zm > 0.02 {
                    depthOut[ty * mW + tx] = zm
                    valid += 1
                }
            }
        }
        return valid > mW * mH / 20 ? depthOut : nil
    }

    private static func rawToUprightNormalized(
        nx: Float, ny: Float, orientation: CGImagePropertyOrientation
    ) -> (Float, Float) {
        switch orientation {
        case .up: return (nx, ny)
        case .down: return (1.0 - nx, 1.0 - ny)
        case .right: return (1.0 - ny, nx)
        case .left: return (ny, 1.0 - nx)
        default: return (nx, ny)
        }
    }
}
