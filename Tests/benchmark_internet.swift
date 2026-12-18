import Foundation
import CoreML
import CoreVideo
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import AppKit
import simd

struct TUMDatasetJSON: Codable {
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let width: Int
    let height: Int
    let depth_scale: Float
    let frames: [TUMFrameJSON]
}

struct TUMFrameJSON: Codable {
    let rgb: String
    let depth: String
    let transform: [Float]
}

func makeRGBPixelBuffer(from cgImage: CGImage, width: Int, height: Int) -> CVPixelBuffer? {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [
        kCVPixelBufferCGImageCompatibilityKey as String: true,
        kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
    ]
    let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    guard status == kCVReturnSuccess, let pixelBuffer = pb else { return nil }
    CVPixelBufferLockBaseAddress(pixelBuffer, [])
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
    let cs = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let ctx = CGContext(data: base, width: width, height: height, bitsPerComponent: 8, bytesPerRow: bpr, space: cs, bitmapInfo: bitmapInfo) else {
        return nil
    }
    ctx.interpolationQuality = .high
    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pixelBuffer
}

func extractRGBA(from cgImage: CGImage, width: Int, height: Int) -> [UInt8] {
    var rgba = [UInt8](repeating: 0, count: width * height * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    if let ctx = CGContext(
        data: &rgba,
        width: width, height: height,
        bitsPerComponent: 8, bytesPerRow: width * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) {
        ctx.interpolationQuality = .high
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    }
    return rgba
}

func loadGTDepth(path: String, depthScale: Float, outW: Int, outH: Int) -> [Float]? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    let w = cgImg.width, h = cgImg.height
    var raw16 = [UInt16](repeating: 0, count: w * h)
    let cs = CGColorSpaceCreateDeviceGray()
    let bitmapInfo = CGBitmapInfo.byteOrder16Little.rawValue | CGImageAlphaInfo.none.rawValue
    let ok = raw16.withUnsafeMutableBytes { ptr -> Bool in
        guard let ctx = CGContext(
            data: ptr.baseAddress,
            width: w, height: h,
            bitsPerComponent: 16, bytesPerRow: w * 2,
            space: cs,
            bitmapInfo: bitmapInfo
        ) else { return false }
        ctx.interpolationQuality = .none
        ctx.draw(cgImg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    guard ok else { return nil }
    var out = [Float](repeating: 0, count: outW * outH)
    for y in 0..<outH {
        let sy = min(h - 1, Int((Float(y) + 0.5) * Float(h) / Float(outH)))
        for x in 0..<outW {
            let sx = min(w - 1, Int((Float(x) + 0.5) * Float(w) / Float(outW)))
            let d = Float(raw16[sy * w + sx]) / depthScale
            out[y * outW + x] = d
        }
    }
    return out
}

func bilinearResize(_ src: [Float], sw: Int, sh: Int, dw: Int, dh: Int) -> [Float] {
    var dst = [Float](repeating: 0, count: dw * dh)
    for y in 0..<dh {
        let fy = (Float(y) + 0.5) * Float(sh) / Float(dh) - 0.5
        let y0 = max(0, min(sh - 1, Int(floor(fy))))
        let y1 = max(0, min(sh - 1, y0 + 1))
        let wy = max(0, min(1, fy - Float(y0)))
        for x in 0..<dw {
            let fx = (Float(x) + 0.5) * Float(sw) / Float(dw) - 0.5
            let x0 = max(0, min(sw - 1, Int(floor(fx))))
            let x1 = max(0, min(sw - 1, x0 + 1))
            let wx = max(0, min(1, fx - Float(x0)))
            let v00 = src[y0 * sw + x0]
            let v10 = src[y0 * sw + x1]
            let v01 = src[y1 * sw + x0]
            let v11 = src[y1 * sw + x1]
            dst[y * dw + x] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy
        }
    }
    return dst
}

func saveJPEG(cgImage: CGImage, to url: URL) {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
    let opts = [kCGImageDestinationLossyCompressionQuality: 0.92] as CFDictionary
    CGImageDestinationAddImage(dest, cgImage, opts)
    CGImageDestinationFinalize(dest)
}

func percentile(_ sorted: [Float], _ p: Float) -> Float {
    guard !sorted.isEmpty else { return 0 }
    let idx = min(sorted.count - 1, max(0, Int(Float(sorted.count - 1) * p)))
    return sorted[idx]
}

/// Aspect-preserving letterbox for MoGe-2 (768x512): black padding, image centred at native aspect.
func makeMogeLetterbox(from cgImg: CGImage, dstW: Int, dstH: Int) -> (pixels: [Float], activeW: Int, activeH: Int, padX: Int, padY: Int) {
    var rgba = [UInt8](repeating: 0, count: dstW * dstH * 4)
    let sw = CGFloat(cgImg.width), sh = CGFloat(cgImg.height)
    let scale = min(CGFloat(dstW) / sw, CGFloat(dstH) / sh)
    let w2 = sw * scale, h2 = sh * scale
    let ox = (CGFloat(dstW) - w2) * 0.5, oy = (CGFloat(dstH) - h2) * 0.5
    let cs = CGColorSpaceCreateDeviceRGB()
    if let ctx = CGContext(data: &rgba, width: dstW, height: dstH, bitsPerComponent: 8, bytesPerRow: dstW * 4,
                           space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) {
        ctx.interpolationQuality = .high
        ctx.draw(cgImg, in: CGRect(x: ox, y: oy, width: w2, height: h2))
    }
    let activeW = Int(w2.rounded()), activeH = Int(h2.rounded())
    let padX = Int((CGFloat(dstW) - CGFloat(activeW)) * 0.5), padY = Int((CGFloat(dstH) - CGFloat(activeH)) * 0.5)
    var out = [Float](repeating: 0, count: dstW * dstH * 4)
    for i in 0..<(dstW * dstH * 4) { out[i] = Float(rgba[i]) / 255.0 }
    return (out, activeW, activeH, padX, padY)
}

// Parse CLI args
@main
struct BenchmarkRunner {
static func main() throws {
let args = CommandLine.arguments
func argValue(_ flag: String, default def: String) -> String {
    if let i = args.firstIndex(of: flag), i + 1 < args.count { return args[i + 1] }
    return def
}

let datasetPath = argValue("--dataset", default: "/tmp/wescan_bench/tum_room/frames.json")
let modeStr = argValue("--mode", default: "room")
let maxViews = Int(argValue("--max-views", default: "20")) ?? 20
let outDirPath = argValue("--out", default: "/tmp/wescan_bench/out_room")
let modelPath = argValue("--model", default: "/tmp/wescan_bench/DepthAnythingV2MetricIndoorSmallF16.mlmodelc")
let modelKind = argValue("--model-kind", default: "da2")
let metalPath = argValue("--metal", default: "/Users/johan/.gemini/antigravity/scratch/weScan/Sources/Engine/MVS.metal")
let depthDir = argValue("--depth-dir", default: "")
let scanMode: ScanMode = (modeStr == "object") ? .object : .room

let data = try Data(contentsOf: URL(fileURLWithPath: datasetPath))
let dataset = try JSONDecoder().decode(TUMDatasetJSON.self, from: data)
let outDir = URL(fileURLWithPath: outDirPath)
try? FileManager.default.removeItem(at: outDir)
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let totalAvail = dataset.frames.count
let take = min(totalAvail, maxViews)
let selectedIndices: [Int]
if take <= 1 {
    selectedIndices = totalAvail > 0 ? [0] : []
} else if take == totalAvail {
    selectedIndices = Array(0..<totalAvail)
} else {
    selectedIndices = (0..<take).map { i in
        Int((Float(i) * Float(totalAvail - 1) / Float(take - 1)).rounded())
    }
}
let selected = selectedIndices.map { dataset.frames[$0] }
print(String(format: "=== Benchmark: %@ (%d views, mode=%@) ===", datasetPath, selected.count, modeStr))

let tStartAll = CFAbsoluteTimeGetCurrent()

// 1. CoreML Metric Depth Inference
let cfg = MLModelConfiguration()
cfg.computeUnits = .all
let mlModel = try MLModel(contentsOf: URL(fileURLWithPath: modelPath), configuration: cfg)

let intrinsics = simd_float3x3(columns: (
    SIMD3<Float>(dataset.fx, 0, 0),
    SIMD3<Float>(0, dataset.fy, 0),
    SIMD3<Float>(dataset.cx, dataset.cy, 1)
))

let mvsW = MVSMetalEngine.mvsWidth
let mvsH = MVSMetalEngine.mvsHeight
var mvsInputs: [MVSKeyframeInput] = []
var capturedKeyframes: [CapturedKeyframe] = []
var gtDepths: [[Float]?] = []

let tCoreMLStart = CFAbsoluteTimeGetCurrent()
for (k, fr) in selected.enumerated() {
    let imgURL = URL(fileURLWithPath: fr.rgb)
    guard let src = CGImageSourceCreateWithURL(imgURL as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        fatalError("Failed loading image \(fr.rgb)")
    }
    let neuralMVS: [Float]
    let rgbaMVS = extractRGBA(from: cgImg, width: mvsW, height: mvsH)
    if modelKind == "da3bin" {
        // Precomputed depth maps (mvsW x mvsH Float32) for external backends evaluated offline
        let dsName = URL(fileURLWithPath: datasetPath).deletingLastPathComponent().lastPathComponent
        let fname = String(format: "%@/%@/mvs_%02d.bin", depthDir, dsName, k)
        let raw = try Data(contentsOf: URL(fileURLWithPath: fname))
        var buf = [Float](repeating: 0, count: mvsW * mvsH)
        precondition(raw.count == mvsW * mvsH * MemoryLayout<Float>.size, "bad depth bin size")
        _ = raw.withUnsafeBytes { memcpy(&buf, $0.baseAddress!, mvsW * mvsH * MemoryLayout<Float>.size) }
        neuralMVS = buf
    } else if modelKind == "moge2" {
        let mW = 768, mH = 512
        let lb = makeMogeLetterbox(from: cgImg, dstW: mW, dstH: mH)
        let ma = try MLMultiArray(shape: [1, 3, NSNumber(value: mH), NSNumber(value: mW)], dataType: .float32)
        let plane = mW * mH
        let ptr = ma.dataPointer.bindMemory(to: Float.self, capacity: 3 * plane)
        for p in 0..<plane {
            ptr[0 * plane + p] = lb.pixels[p * 4 + 0]
            ptr[1 * plane + p] = lb.pixels[p * 4 + 1]
            ptr[2 * plane + p] = lb.pixels[p * 4 + 2]
        }
        let fp = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(multiArray: ma)])
        let out = try mlModel.prediction(from: fp)
        let pts = out.featureValue(for: "points")!.multiArrayValue!
        let msk = out.featureValue(for: "mask")!.multiArrayValue!
        let ms = out.featureValue(for: "metric_scale")!.multiArrayValue!
        let mScale = ms[0].floatValue
        let pSy = pts.strides[1].intValue, pSx = pts.strides[2].intValue, pSc = pts.strides[3].intValue
        let mSy = msk.strides[1].intValue, mSx = msk.strides[2].intValue
        var raw768 = [Float](repeating: 0, count: plane)
        if pts.dataType == .float16 {
            let pp = pts.dataPointer.bindMemory(to: Float16.self, capacity: pts.count)
            let mp = msk.dataPointer.bindMemory(to: Float16.self, capacity: msk.count)
            for y in 0..<mH {
                for x in 0..<mW {
                    let mv = Float(mp[y * mSy + x * mSx])
                    let zv = Float(pp[y * pSy + x * pSx + 2 * pSc]) * mScale
                    raw768[y * mW + x] = (mv > 0.25 && zv.isFinite && zv > 0.08) ? zv : 0.0
                }
            }
        } else {
            let pp = pts.dataPointer.bindMemory(to: Float.self, capacity: pts.count)
            let mp = msk.dataPointer.bindMemory(to: Float.self, capacity: msk.count)
            for y in 0..<mH {
                for x in 0..<mW {
                    let mv = mp[y * mSy + x * mSx]
                    let zv = pp[y * pSy + x * pSx + 2 * pSc] * mScale
                    raw768[y * mW + x] = (mv > 0.25 && zv.isFinite && zv > 0.08) ? zv : 0.0
                }
            }
        }
        // Crop the letterboxed active region before resampling to MVS grid
        var active = [Float](repeating: 0, count: lb.activeW * lb.activeH)
        for y in 0..<lb.activeH {
            for x in 0..<lb.activeW {
                let sx = min(mW - 1, max(0, lb.padX + x)), sy = min(mH - 1, max(0, lb.padY + y))
                active[y * lb.activeW + x] = raw768[sy * mW + sx]
            }
        }
        neuralMVS = bilinearResize(active, sw: lb.activeW, sh: lb.activeH, dw: mvsW, dh: mvsH)
    } else {
        let pb = makeRGBPixelBuffer(from: cgImg, width: 518, height: 392)!
        let fp = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pb)])
        let out = try mlModel.prediction(from: fp)
        let multi = out.featureValue(for: "depthMeters")!.multiArrayValue!
        let count = 392 * 518
        var rawDepth = [Float](repeating: 0, count: count)
        let strides = multi.strides.map { $0.intValue }
        let sY = strides[2], sX = strides[3]
        if multi.dataType == .float16 {
            let ptr = multi.dataPointer.bindMemory(to: Float16.self, capacity: multi.count)
            for y in 0..<392 {
                for x in 0..<518 {
                    rawDepth[y * 518 + x] = Float(ptr[y * sY + x * sX])
                }
            }
        } else {
            let ptr = multi.dataPointer.bindMemory(to: Float.self, capacity: multi.count)
            for y in 0..<392 {
                for x in 0..<518 {
                    rawDepth[y * 518 + x] = ptr[y * sY + x * sX]
                }
            }
        }
        neuralMVS = bilinearResize(rawDepth, sw: 518, sh: 392, dw: mvsW, dh: mvsH)
    }
    var previewRGB = [UInt8](repeating: 0, count: mvsW * mvsH * 3)
    for p in 0..<(mvsW * mvsH) {
        previewRGB[p * 3 + 0] = rgbaMVS[p * 4 + 0]
        previewRGB[p * 3 + 1] = rgbaMVS[p * 4 + 1]
        previewRGB[p * 3 + 2] = rgbaMVS[p * 4 + 2]
    }

    let m = fr.transform
    let tf = simd_float4x4(columns: (
        SIMD4<Float>(m[0], m[1], m[2], m[3]),
        SIMD4<Float>(m[4], m[5], m[6], m[7]),
        SIMD4<Float>(m[8], m[9], m[10], m[11]),
        SIMD4<Float>(m[12], m[13], m[14], m[15])
    ))

    let rawName = String(format: "raw_%02d.jpg", k)
    saveJPEG(cgImage: cgImg, to: outDir.appendingPathComponent(rawName))

    mvsInputs.append(MVSKeyframeInput(
        rgba: rgbaMVS,
        neuralMetricDepth: neuralMVS,
        cameraTransform: tf,
        intrinsics: intrinsics,
        rawWidth: dataset.width,
        rawHeight: dataset.height
    ))
    capturedKeyframes.append(CapturedKeyframe(
        id: String(format: "kf_%02d", k),
        label: String(format: "View %02d", k + 1),
        imageFilename: rawName,
        rawPhotoFilename: rawName,
        timestamp: Double(k),
        cameraTransform: tf,
        intrinsics: intrinsics,
        rawWidth: dataset.width,
        rawHeight: dataset.height,
        previewWidth: mvsW,
        previewHeight: mvsH,
        previewRGB: previewRGB
    ))
    gtDepths.append(loadGTDepth(path: fr.depth, depthScale: dataset.depth_scale, outW: mvsW, outH: mvsH))
}
let tCoreML = CFAbsoluteTimeGetCurrent() - tCoreMLStart

// Estimate object focus center from central camera rays if Object Mode
var focusCenter: SIMD3<Float>? = nil
if scanMode == .object {
    var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
    for inp in mvsInputs {
        let midZ = inp.neuralMetricDepth[(mvsH / 2) * mvsW + (mvsW / 2)]
        let clampedZ = min(1.3, max(0.45, midZ))
        let wp = inp.cameraTransform * SIMD4<Float>(0, 0, -clampedZ, 1)
        xs.append(wp.x); ys.append(wp.y); zs.append(wp.z)
    }
    xs.sort(); ys.sort(); zs.sort()
    focusCenter = SIMD3<Float>(percentile(xs, 0.5), percentile(ys, 0.5), percentile(zs, 0.5))
    print(String(format: "Object FocusCenter: (%.3f, %.3f, %.3f)", focusCenter!.x, focusCenter!.y, focusCenter!.z))
}

// 2. Metal GPU MVS + Spatial Anchor Fusion
let tMVSStart = CFAbsoluteTimeGetCurrent()
let mvsEngine = try MVSMetalEngine(metalSourcePath: metalPath)
let fusedFrames = mvsEngine.computeFusedDepths(keyframes: mvsInputs, mode: scanMode, focusCenter: focusCenter)
let tMVS = CFAbsoluteTimeGetCurrent() - tMVSStart

// 3. Quantitative GT Error Evaluation
var rawErrs: [Float] = []
var fusedErrs: [Float] = []
var mvsOnlyErrs: [Float] = []
var totalMVS = 0
for k in 0..<fusedFrames.count {
    totalMVS += fusedFrames[k].mvsVerifiedCount
    guard let gt = gtDepths[k] else { continue }
    let raw = mvsInputs[k].neuralMetricDepth
    let fused = fusedFrames[k].depthMeters
    let mask = fusedFrames[k].isMVSVerified
    for i in stride(from: 0, to: mvsW * mvsH, by: 4) {
        let g = gt[i]
        guard g >= 0.35 && g <= 4.2 else { continue }
        rawErrs.append(abs(raw[i] - g))
        fusedErrs.append(abs(fused[i] - g))
        if mask[i] { mvsOnlyErrs.append(abs(fused[i] - g)) }
    }
    if k % 4 == 0 {
        var fE: [Float] = [], mE: [Float] = [], gV: [Float] = []
        for i in stride(from: 0, to: mvsW * mvsH, by: 8) {
            let g = gt[i]
            guard g >= 0.35 && g <= 4.2 else { continue }
            gV.append(g)
            fE.append(abs(fused[i] - g))
            if mask[i] { mE.append(abs(fused[i] - g)) }
        }
        fE.sort(); mE.sort(); gV.sort()
        print(String(format: "  fr %02d | GTmed=%.2fm | mvsPts=%5d | fusedMed=%.1fcm | mvsMed=%.1fcm",
                     k, percentile(gV, 0.5), fusedFrames[k].mvsVerifiedCount,
                     percentile(fE, 0.5) * 100, percentile(mE, 0.5) * 100))
    }
}
rawErrs.sort(); fusedErrs.sort(); mvsOnlyErrs.sort()
let pct3cm = Float(fusedErrs.filter { $0 <= 0.03 }.count) / Float(max(1, fusedErrs.count)) * 100.0
let pct5cm = Float(fusedErrs.filter { $0 <= 0.05 }.count) / Float(max(1, fusedErrs.count)) * 100.0
print(String(format: "Accuracy | Raw Neural median=%.1fcm (p90=%.1fcm) | Fused median=%.1fcm (%.1f%% <=3cm, %.1f%% <=5cm) | MVS-verified(%d pts) median=%.1fcm",
             percentile(rawErrs, 0.5) * 100, percentile(rawErrs, 0.9) * 100,
             percentile(fusedErrs, 0.5) * 100, pct3cm, pct5cm,
             totalMVS, percentile(mvsOnlyErrs, 0.5) * 100))

// 4. TSDF Fusion
let tTSDFStart = CFAbsoluteTimeGetCurrent()
let volume = TSDFVolume(mode: scanMode)
for k in 0..<fusedFrames.count {
    let f = fusedFrames[k]
    let inp = mvsInputs[k]
    _ = volume.integrate(
        depthMeters: f.depthMeters,
        confidenceWeights: f.confidenceWeights,
        isMVSMask: f.isMVSVerified,
        rgb: f.rgb,
        width: f.width,
        height: f.height,
        rawWidth: inp.rawWidth,
        rawHeight: inp.rawHeight,
        intrinsics: inp.intrinsics,
        cameraTransform: inp.cameraTransform,
        focusCenter: focusCenter,
        focusRadius: scanMode.objectFocusRadius ?? 0.30
    )
}
let tTSDF = CFAbsoluteTimeGetCurrent() - tTSDFStart

// 5. Meshing + Planar Snap + MRF Texture USDZ
let tMeshStart = CFAbsoluteTimeGetCurrent()
let meshOut = MeshPostProcessor.processAndExport(
    volume: volume,
    keyframes: capturedKeyframes,
    mode: scanMode,
    outputDirectory: outDir
)
let tMesh = CFAbsoluteTimeGetCurrent() - tMeshStart

// 6. CAD Floor Plan
let tCADStart = CFAbsoluteTimeGetCurrent()
let traj = capturedKeyframes.map { SIMD3<Float>($0.cameraTransform.columns.3.x, $0.cameraTransform.columns.3.y, $0.cameraTransform.columns.3.z) }
let cadOut = CADFloorPlanGenerator.generate(
    mesh: meshOut.mesh,
    keyframes: capturedKeyframes,
    trajectoryWorld: traj,
    mode: scanMode,
    outputDirectory: outDir
)
let tCAD = CFAbsoluteTimeGetCurrent() - tCADStart
let tTotal = CFAbsoluteTimeGetCurrent() - tStartAll

let usdzBytes = (try? FileManager.default.attributesOfItem(atPath: outDir.appendingPathComponent(meshOut.usdzFilename).path)[.size] as? Int) ?? 0
print(String(format: "Timing   | CoreML=%.2fs | MetalMVS=%.2fs | TSDF=%.2fs | Mesh+USDZ=%.2fs | CAD=%.2fs | TOTAL=%.2fs",
             tCoreML, tMVS, tTSDF, tMesh, tCAD, tTotal))
print(String(format: "Output   | %d verts, %d tris | %d blocks | USDZ=%.2f MB | Walls=%d Area=%.1f m²",
             meshOut.mesh.positions.count, meshOut.mesh.triangleCount, volume.blocks.count,
             Double(usdzBytes) / 1048576.0, cadOut.floorPlan.walls.count, cadOut.floorPlan.areaSqMeters))
}
}
