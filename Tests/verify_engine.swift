import Foundation
import CoreGraphics
import ImageIO
import SceneKit
import UniformTypeIdentifiers
import simd

func assertCheck(_ cond: Bool, _ msg: String, quiet: Bool = false) {
    if !cond {
        fputs("FAIL: \(msg)\n", stderr)
        exit(1)
    }
    if !quiet {
        print("PASS: \(msg)")
    }
}

func makeLookAtTransform(eye: SIMD3<Float>, target: SIMD3<Float>) -> simd_float4x4 {
    let f = simd_normalize(target - eye)
    let upRef = SIMD3<Float>(0, 1, 0)
    let r = simd_normalize(simd_cross(f, upRef))
    let u = simd_cross(r, f)
    return simd_float4x4(
        SIMD4<Float>(r.x, r.y, r.z, 0),
        SIMD4<Float>(u.x, u.y, u.z, 0),
        SIMD4<Float>(-f.x, -f.y, -f.z, 0),
        SIMD4<Float>(eye.x, eye.y, eye.z, 1)
    )
}

func writeRGBJPEG(rgb: [UInt8], width: Int, height: Int, to url: URL) {
    var rgba = [UInt8](repeating: 255, count: width * height * 4)
    for i in 0..<(width * height) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0]
        rgba[i * 4 + 1] = rgb[i * 3 + 1]
        rgba[i * 4 + 2] = rgb[i * 3 + 2]
        rgba[i * 4 + 3] = 255
    }
    _ = MeshPostProcessor.saveJPEG(rgba: rgba, width: width, height: height, to: url)
}

@main
struct EngineVerify {
    static func main() {
        // 1. Verify Marching Cubes 256-case tables
        for idx in 0..<256 {
            let edgesMask = MarchingCubes.edgeTable[idx]
            let tris = MarchingCubes.triTable[idx]
            assertCheck(tris.last == -1, "triTable[\(idx)] ends with -1", quiet: true)
            let rawEdges = tris.dropLast()
            assertCheck(rawEdges.count % 3 == 0, "triTable[\(idx)] multiple of 3", quiet: true)
            var usedMask = 0
            for e in rawEdges {
                assertCheck(e >= 0 && e < 12, "triTable[\(idx)] edge", quiet: true)
                assertCheck((edgesMask & (1 << e)) != 0, "triTable[\(idx)] edge mask", quiet: true)
                usedMask |= (1 << e)
            }
            assertCheck(usedMask == edgesMask, "triTable[\(idx)] exact mask", quiet: true)
        }
        print("PASS: All 256 MarchingCubes lookup cases verified!")

        runObjectModeVerification()
        runRoomModeVerification()
        print("\nALL UPGRADED MACOS OBJECT & ROOM TESTS PASSED!")
    }

    // MARK: - Test A: 6mm Object Mode + ZNCC MVS + Focus Crop + HD Photo UV USDZ
    static func runObjectModeVerification() {
        print("\n=== TEST A: OBJECT MODE (6mm TSDF + ZNCC MVS + HD UV USDZ) ===")
        let objDir = URL(fileURLWithPath: "/tmp/wescan_verify_object")
        try? FileManager.default.removeItem(at: objDir)
        try? FileManager.default.createDirectory(at: objDir, withIntermediateDirectories: true)

        // Box: 14 cm (X in [-0.07, 0.07]) x 18 cm (Y in [0, 0.18]) x 10 cm (Z in [-0.05, 0.05])
        // Seated on a wood desk y=0, surrounded by a room at distance ~2m
        struct Hit { let t: Float; let r: UInt8; let g: UInt8; let b: UInt8; let isObject: Bool }
        func traceObjectScene(origin: SIMD3<Float>, dir: SIMD3<Float>) -> Hit? {
            var bestT: Float = 1e9
            var hitPos = SIMD3<Float>.zero
            var kind = 0 // 1=object, 2=desk, 3=far wall

            // Desk y = 0
            if dir.y < -1e-4 {
                let t = (0.0 - origin.y) / dir.y
                if t > 0.12 && t < bestT {
                    let p = origin + t * dir
                    if abs(p.x) <= 1.2 && abs(p.z) <= 1.2 {
                        bestT = t; hitPos = p; kind = 2
                    }
                }
            }
            // Background walls at +/- 2.0m
            for pl in [(0, Float(-2.0)), (0, Float(2.0)), (2, Float(-2.0)), (2, Float(2.0))] {
                let dC = pl.0 == 0 ? dir.x : dir.z
                let oC = pl.0 == 0 ? origin.x : origin.z
                if abs(dC) > 1e-4 {
                    let t = (pl.1 - oC) / dC
                    if t > 0.12 && t < bestT {
                        let p = origin + t * dir
                        if p.y >= -0.5 && p.y <= 2.0 { bestT = t; hitPos = p; kind = 3 }
                    }
                }
            }
            // Object AABB: [-0.07..0.07] x [0..0.18] x [-0.05..0.05]
            let boxMin = SIMD3<Float>(-0.07, 0.0, -0.05)
            let boxMax = SIMD3<Float>(0.07, 0.18, 0.05)
            let invD = SIMD3<Float>(1.0 / (abs(dir.x) > 1e-6 ? dir.x : 1e-6),
                                    1.0 / (abs(dir.y) > 1e-6 ? dir.y : 1e-6),
                                    1.0 / (abs(dir.z) > 1e-6 ? dir.z : 1e-6))
            let t0s = (boxMin - origin) * invD
            let t1s = (boxMax - origin) * invD
            let tMin = max(simd_min(t0s, t1s).x, max(simd_min(t0s, t1s).y, simd_min(t0s, t1s).z))
            let tMax = min(simd_max(t0s, t1s).x, min(simd_max(t0s, t1s).y, simd_max(t0s, t1s).z))
            if tMax >= max(0.12, tMin) && tMin < bestT {
                bestT = tMin
                hitPos = origin + tMin * dir
                kind = 1
            }

            guard bestT < 100.0 else { return nil }
            if kind == 1 {
                // Non-periodic multi-frequency asymmetric object texture: TOP HALF RED/GOLD, BOTTOM HALF TEAL/NAVY
                let hVal = abs(sin(hitPos.x * 87.0 + hitPos.z * 53.0) + cos(hitPos.y * 131.0 - hitPos.x * 29.0))
                let band = Int((hVal * 10.0).rounded()) % 3
                if hitPos.y > 0.09 {
                    if band == 0 { return Hit(t: bestT, r: 225, g: 45, b: 45, isObject: true) }
                    if band == 1 { return Hit(t: bestT, r: 245, g: 205, b: 65, isObject: true) }
                    return Hit(t: bestT, r: 245, g: 115, b: 40, isObject: true)
                } else {
                    if band == 0 { return Hit(t: bestT, r: 25, g: 160, b: 215, isObject: true) }
                    if band == 1 { return Hit(t: bestT, r: 240, g: 244, b: 248, isObject: true) }
                    return Hit(t: bestT, r: 40, g: 75, b: 140, isObject: true)
                }
            } else if kind == 2 {
                let grain = UInt8(145 + Int(18 * sin(hitPos.x * 45.0)))
                return Hit(t: bestT, r: grain, g: grain - 30, b: grain - 65, isObject: false)
            } else {
                return Hit(t: bestT, r: 210, g: 210, b: 215, isObject: false)
            }
        }

        let w = 259, h = 196
        let rawW = 960, rawH = 720
        let intrinsics = simd_float3x3(
            SIMD3<Float>(760, 0, 0),
            SIMD3<Float>(0, 760, 0),
            SIMD3<Float>(480, 360, 1)
        )
        let sx = Float(w) / Float(rawW)
        let sy = Float(h) / Float(rawH)
        let fx = intrinsics.columns.0.x * sx, fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx, cy = intrinsics.columns.2.y * sy

        let calibrator = MetricScaleCalibrator()
        calibrator.configure(for: .object)
        let stereo = StereoDepthRefiner()
        let volume = TSDFVolume(mode: .object)
        let focusCenter = SIMD3<Float>(0, 0.09, 0)
        var keyframes: [CapturedKeyframe] = []
        var trajectory: [SIMD3<Float>] = []

        var beforeMAESum: Double = 0
        var afterMAESum: Double = 0
        var maeCount = 0

        // Orbit 16 views 360 deg around object at ~46 cm radius (baseline ~18 cm > 2.5 cm)
        for step in 0..<16 {
            let angle = Float(step) / 16.0 * 2.0 * Float.pi
            let camPos = SIMD3<Float>(cos(angle) * 0.45, 0.24, sin(angle) * 0.45)
            let camTransform = makeLookAtTransform(eye: camPos, target: focusCenter)
            trajectory.append(camPos)

            var disp = [Float](repeating: 0, count: w * h)
            var rgb = [UInt8](repeating: 0, count: w * h * 3)
            var gray = [UInt8](repeating: 0, count: w * h)
            var gtDepth = [Float](repeating: 0, count: w * h)
            var anchors: [SIMD3<Float>] = []

            let trueA: Float = 2.60 + 0.15 * sin(Float(step)) // vary per-frame normalized scale!
            let trueB: Float = 0.22 + 0.05 * cos(Float(step))

            var isObjMask = [Bool](repeating: false, count: w * h)

            for v in 0..<h {
                for u in 0..<w {
                    let dirCam = simd_normalize(SIMD3<Float>((Float(u) - cx) / fx, -(Float(v) - cy) / fy, -1.0))
                    let dW4 = camTransform * SIMD4<Float>(dirCam, 0)
                    let dirW = SIMD3<Float>(dW4.x, dW4.y, dW4.z)
                    if let hit = traceObjectScene(origin: camPos, dir: dirW) {
                        let z = hit.t * (-dirCam.z)
                        gtDepth[v * w + u] = z
                        isObjMask[v * w + u] = hit.isObject
                        // Inject 10% monocular bias on object depth ONLY while keeping true textured RGB
                        let noisyZ = z * (hit.isObject ? 1.10 : 1.0)
                        let invZ = 1.0 / noisyZ
                        disp[v * w + u] = max(0.04, min(1.0, (invZ - trueB) / trueA))
                        let pIdx = (v * w + u) * 3
                        rgb[pIdx] = hit.r; rgb[pIdx + 1] = hit.g; rgb[pIdx + 2] = hit.b
                        gray[v * w + u] = UInt8((77 * Int(hit.r) + 150 * Int(hit.g) + 29 * Int(hit.b)) >> 8)
                        if u % 22 == 0 && v % 20 == 0 {
                            anchors.append(camPos + hit.t * dirW)
                        }
                    }
                }
            }

            if step >= 2 {
                anchors.append(contentsOf: volume.sampleVisibleSurfacePoints(
                    cameraTransform: camTransform, intrinsics: intrinsics, rawWidth: rawW, rawHeight: rawH, maxPoints: 200
                ))
            }

            let cal = calibrator.calibrate(
                disparity: disp, rgb: rgb, width: w, height: h, rawWidth: rawW, rawHeight: rawH,
                intrinsics: intrinsics, cameraTransform: camTransform, worldAnchors: anchors, hasExistingTSDF: step >= 2
            )
            assertCheck(cal.isCalibrated, "Object frame \(step) calibrated (inliers=\(cal.inlierCount))", quiet: true)

            let ref = stereo.refine(
                depthMeters: cal.depthMeters, gray: gray, width: w, height: h, rawWidth: rawW, rawHeight: rawH,
                intrinsics: intrinsics, cameraTransform: camTransform,
                minDepth: ScanMode.object.minDepthMeters, maxDepth: ScanMode.object.maxDepthMeters,
                minBaseline: ScanMode.object.minStereoBaselineMeters
            )

            if step > 0 {
                for i in 0..<(w * h) where isObjMask[i] && ref.confidenceWeights[i] > 1.5 && gtDepth[i] > 0 && cal.depthMeters[i] > 0 {
                    beforeMAESum += Double(abs(cal.depthMeters[i] - gtDepth[i]))
                    afterMAESum += Double(abs(ref.depthMeters[i] - gtDepth[i]))
                    maeCount += 1
                }
            }

            volume.integrate(
                depthMeters: ref.depthMeters, confidenceWeights: ref.confidenceWeights,
                rgb: cal.rgb, width: w, height: h, rawWidth: rawW, rawHeight: rawH,
                intrinsics: intrinsics, cameraTransform: camTransform,
                focusCenter: focusCenter, focusRadius: 0.32
            )

            // Save a real sharp 960x720 raytraced HD photo every 2 steps (8 keyframes)
            if step % 2 == 0 {
                var hdRGB = [UInt8](repeating: 0, count: rawW * rawH * 3)
                let hfx = intrinsics.columns.0.x, hfy = intrinsics.columns.1.y
                let hcx = intrinsics.columns.2.x, hcy = intrinsics.columns.2.y
                for v in 0..<rawH {
                    for u in 0..<rawW {
                        let dirCam = simd_normalize(SIMD3<Float>((Float(u) - hcx) / hfx, -(Float(v) - hcy) / hfy, -1.0))
                        let dW4 = camTransform * SIMD4<Float>(dirCam, 0)
                        if let hit = traceObjectScene(origin: camPos, dir: SIMD3<Float>(dW4.x, dW4.y, dW4.z)) {
                            let p = (v * rawW + u) * 3
                            hdRGB[p] = hit.r; hdRGB[p + 1] = hit.g; hdRGB[p + 2] = hit.b
                        }
                    }
                }
                let rawName = String(format: "raw_%02d.jpg", keyframes.count + 1)
                writeRGBJPEG(rgb: hdRGB, width: rawW, height: rawH, to: objDir.appendingPathComponent(rawName))
                keyframes.append(CapturedKeyframe(
                    id: "kf_\(step)", label: "Orbit \(keyframes.count + 1)",
                    imageFilename: rawName, rawPhotoFilename: rawName, timestamp: TimeInterval(step),
                    cameraTransform: camTransform, intrinsics: intrinsics,
                    rawWidth: rawW, rawHeight: rawH, previewWidth: w, previewHeight: h, previewRGB: rgb
                ))
            }
        }

        let beforeMAE = beforeMAESum / Double(max(1, maeCount))
        let afterMAE = afterMAESum / Double(max(1, maeCount))
        print(String(format: "MVS matched pixels=%d, MAE before=%.4fm -> after=%.4fm", maeCount, beforeMAE, afterMAE))
        assertCheck(maeCount > 500 && afterMAE < beforeMAE * 0.60, "ZNCC stereo cut depth error by >40%")

        let out = MeshPostProcessor.processAndExport(
            volume: volume, keyframes: keyframes, mode: .object, outputDirectory: objDir
        )
        print("Object mesh: \(out.mesh.positions.count) verts, \(out.mesh.triangleCount) tris")
        assertCheck(out.mesh.triangleCount > 2500, "Object reconstructed >2500 triangles (\(out.mesh.triangleCount))")

        let cadOut = CADFloorPlanGenerator.generate(
            mesh: out.mesh, keyframes: keyframes, trajectoryWorld: trajectory, mode: .object, outputDirectory: objDir
        )
        print(String(format: "Object bounds: %.3fm x %.3fm x %.3fm",
                     cadOut.floorPlan.widthMeters, cadOut.floorPlan.depthMeters, cadOut.heightMeters))
        assertCheck(cadOut.floorPlan.widthMeters < 0.72 && cadOut.floorPlan.depthMeters < 0.72, "Background walls excluded via focus sphere")
        let usdzSize = (try? FileManager.default.attributesOfItem(atPath: objDir.appendingPathComponent(out.usdzFilename).path)[.size] as? Int) ?? 0
        print("Object HD USDZ size: \(usdzSize) B")
        assertCheck(usdzSize > 10_000, "Object HD photo-textured USDZ non-empty")
    }

    // MARK: - Test B: Room Mode (2.5cm + Free-Space Carving + CAD Bounds)
    static func runRoomModeVerification() {
        print("\n=== TEST B: ROOM MODE (2.5cm TSDF + Free-Space Carving + CAD) ===")
        let roomDir = URL(fileURLWithPath: "/tmp/wescan_verify_room")
        try? FileManager.default.removeItem(at: roomDir)
        try? FileManager.default.createDirectory(at: roomDir, withIntermediateDirectories: true)

        struct RayHit { let t: Float; let r: UInt8; let g: UInt8; let b: UInt8 }
        func traceSyntheticRoom(origin: SIMD3<Float>, dir: SIMD3<Float>) -> RayHit? {
            var bestT: Float = 1e9
            var hitPos = SIMD3<Float>.zero
            var hitType = 0
            if dir.y < -1e-4 {
                let t = (0.0 - origin.y) / dir.y
                if t > 0.25 && t < bestT {
                    let p = origin + t * dir
                    if p.x >= -2.0 && p.x <= 2.0 && p.z >= -1.5 && p.z <= 1.5 { bestT = t; hitPos = p; hitType = 0 }
                }
            }
            for pl in [(0, Float(-2.0)), (0, Float(2.0)), (2, Float(-1.5)), (2, Float(1.5))] {
                let dC = (pl.0 == 0) ? dir.x : dir.z
                let oC = (pl.0 == 0) ? origin.x : origin.z
                if abs(dC) > 1e-4 {
                    let t = (pl.1 - oC) / dC
                    if t > 0.25 && t < bestT {
                        let p = origin + t * dir
                        if p.y >= 0.0 && p.y <= 2.4 && p.x >= -2.01 && p.x <= 2.01 && p.z >= -1.51 && p.z <= 1.51 {
                            bestT = t; hitPos = p; hitType = 1
                        }
                    }
                }
            }
            guard bestT < 100.0 else { return nil }
            if hitType == 0 {
                let plank = (Int(floor(hitPos.x * 5)) % 2 == 0) ? 185 : 165
                return RayHit(t: bestT, r: UInt8(plank), g: UInt8(plank - 35), b: UInt8(plank - 80))
            } else {
                let stripe = abs(sin(hitPos.x * 3.0 + hitPos.z * 3.0)) > 0.9 ? 210 : 235
                return RayHit(t: bestT, r: UInt8(stripe), g: UInt8(stripe - 5), b: UInt8(stripe - 10))
            }
        }

        let w = 259, h = 196, rawW = 1920, rawH = 1440
        let intrinsics = simd_float3x3(SIMD3<Float>(1440, 0, 0), SIMD3<Float>(0, 1440, 0), SIMD3<Float>(960, 720, 1))
        let sx = Float(w) / Float(rawW), sy = Float(h) / Float(rawH)
        let fx = intrinsics.columns.0.x * sx, fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx, cy = intrinsics.columns.2.y * sy

        let calibrator = MetricScaleCalibrator()
        calibrator.configure(for: .room)
        let volume = TSDFVolume(mode: .room)

        // Inject an artificial floating ghost surface at (1.5, 0.8, 0.0) in the path of view rays!
        let ghostDepth = [Float](repeating: 1.0, count: w * h)
        let ghostRGB = [UInt8](repeating: 200, count: w * h * 3)
        let ghostCam = makeLookAtTransform(eye: SIMD3(0.5, 0.8, 0.0), target: SIMD3(1.5, 0.8, 0.0))
        volume.integrate(depthMeters: ghostDepth, rgb: ghostRGB, width: w, height: h, rawWidth: rawW, rawHeight: rawH, intrinsics: intrinsics, cameraTransform: ghostCam)
        let ghostCheckVoxel = (gx: Int32(1.5 / 0.025), gy: Int32(0.8 / 0.025), gz: Int32(0))
        let preGhost = volume.sampleVoxel(gx: ghostCheckVoxel.gx, gy: ghostCheckVoxel.gy, gz: ghostCheckVoxel.gz)?.tsdf ?? 1.0
        assertCheck(abs(preGhost) < 0.25, "Injected ghost exists before carving (tsdf=\(preGhost))")

        var trajectory: [SIMD3<Float>] = []
        for step in 0..<24 {
            let a = Float(step) / 24.0 * 2.0 * Float.pi
            let camPos = SIMD3<Float>(cos(a) * 0.75, 1.35, sin(a) * 0.50)
            let lookTarget = SIMD3<Float>(cos(a) * 1.95, 0.75, sin(a) * 1.45)
            let camTransform = makeLookAtTransform(eye: camPos, target: lookTarget)
            trajectory.append(camPos)

            var disp = [Float](repeating: 0, count: w * h)
            var rgb = [UInt8](repeating: 0, count: w * h * 3)
            var anchors: [SIMD3<Float>] = []
            let trueA: Float = 1.90, trueB: Float = 0.12

            for v in 0..<h {
                for u in 0..<w {
                    let dirCam = simd_normalize(SIMD3<Float>((Float(u) - cx) / fx, -(Float(v) - cy) / fy, -1.0))
                    let dW4 = camTransform * SIMD4<Float>(dirCam, 0)
                    if let hit = traceSyntheticRoom(origin: camPos, dir: SIMD3<Float>(dW4.x, dW4.y, dW4.z)) {
                        let z = hit.t * (-dirCam.z)
                        if z >= 0.25 && z <= 4.0 {
                            disp[v * w + u] = max(0.04, min(1.0, (1.0 / z - trueB) / trueA))
                            let p = (v * w + u) * 3
                            rgb[p] = hit.r; rgb[p + 1] = hit.g; rgb[p + 2] = hit.b
                            if u % 28 == 0 && v % 24 == 0 { anchors.append(camPos + hit.t * SIMD3<Float>(dW4.x, dW4.y, dW4.z)) }
                        }
                    }
                }
            }
            for k in stride(from: 0, to: anchors.count, by: 5) { anchors[k] += SIMD3<Float>(0.9, -0.7, 1.3) }

            let cal = calibrator.calibrate(
                disparity: disp, rgb: rgb, width: w, height: h, rawWidth: rawW, rawHeight: rawH,
                intrinsics: intrinsics, cameraTransform: camTransform, worldAnchors: anchors, hasExistingTSDF: step > 0
            )
            assertCheck(cal.isCalibrated, "Room frame \(step) calibrated", quiet: true)
            for _ in 0..<3 {
                volume.integrate(
                    depthMeters: cal.depthMeters, rgb: cal.rgb, width: w, height: h,
                    rawWidth: rawW, rawHeight: rawH, intrinsics: intrinsics, cameraTransform: camTransform
                )
            }
        }

        let postGhost = volume.sampleVoxel(gx: ghostCheckVoxel.gx, gy: ghostCheckVoxel.gy, gz: ghostCheckVoxel.gz)?.tsdf ?? 1.0
        print("Ghost TSDF before=\(preGhost) -> after carving=\(postGhost)")
        assertCheck(postGhost > 0.35, "Free-space carving erased transient ghost")

        let meshOut = MeshPostProcessor.processAndExport(volume: volume, keyframes: [], mode: .room, outputDirectory: roomDir)
        let cadOut = CADFloorPlanGenerator.generate(mesh: meshOut.mesh, keyframes: [], trajectoryWorld: trajectory, mode: .room, outputDirectory: roomDir)
        print(String(format: "Room mesh: %d tris | CAD: %.2fm x %.2fm, area=%.2fm^2, walls=%d",
                     meshOut.mesh.triangleCount, cadOut.floorPlan.widthMeters, cadOut.floorPlan.depthMeters,
                     cadOut.floorPlan.areaSqMeters, cadOut.floorPlan.walls.count))

        let maxDim = max(cadOut.floorPlan.widthMeters, cadOut.floorPlan.depthMeters)
        let minDim = min(cadOut.floorPlan.widthMeters, cadOut.floorPlan.depthMeters)
        assertCheck(abs(maxDim - 4.0) < 0.25 && abs(minDim - 3.0) < 0.25, "CAD recovered 4.0m x 3.0m within tolerance")
        assertCheck(cadOut.floorPlan.walls.count >= 4, "CAD extracted >=4 walls")
    }
}
