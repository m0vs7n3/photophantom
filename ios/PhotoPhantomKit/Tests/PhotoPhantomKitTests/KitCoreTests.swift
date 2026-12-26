// Kit-A core tests: session storage, scan library, manifest/bundle, RoPE/masks,
// Sim(3) alignment, cover-resize math and capture policy (Phase 2 contract).
import XCTest
@testable import PhotoPhantomKit

private let fixturesURL = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent()
    .appendingPathComponent("Fixtures", isDirectory: true)

private func fixtureData(_ name: String) throws -> Data {
    try Data(contentsOf: fixturesURL.appendingPathComponent(name))
}

private func decodeFixture<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
    try JSONDecoder().decode(T.self, from: fixtureData(name))
}

private func tempDirectory(_ label: String = "kit-a") throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("PhotoPhantomKitTests-\(label)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
    guard a.count == b.count else { return .infinity }
    var best: Float = 0
    for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > best { best = d }
    }
    return best
}

private func maxAbsDiffD(_ a: [Double], _ b: [Double]) -> Double {
    guard a.count == b.count else { return .infinity }
    var best = 0.0
    for i in 0..<a.count {
        let d = abs(a[i] - b[i])
        if d > best { best = d }
    }
    return best
}

final class KitCoreTests: XCTestCase {

    // MARK: - Geometry / RoPE / masks

    struct GeometryFixture: Decodable {
        struct Rope: Decodable { let frames: Int; let cos: [Float]; let sin: [Float] }
        struct GlobalRope: Decodable {
            let frame_start: Int
            let frames: Int
            let cos: [Float]
            let sin: [Float]
        }
        struct CameraMask: Decodable { let num_frames: Int; let values: [Float] }
        let width: Int
        let height: Int
        let window: Int
        let maxFrames: Int
        let frame_rope: Rope
        let global_rope: GlobalRope
        let global_rope_zero: GlobalRope
        let step_masks: [String: [Float]]
        let camera_mask: CameraMask
        let masked_value: Float
    }

    func testGeometryCountsAndValidation() throws {
        let geo = try LingBotGeometry(width: 64, height: 64, window: 4, maxFrames: 12)
        XCTAssertEqual(geo.width, 64)
        XCTAssertEqual(geo.height, 64)
        XCTAssertEqual(geo.gridW, 4)
        XCTAssertEqual(geo.gridH, 4)
        XCTAssertEqual(geo.patches, 16)
        XCTAssertEqual(geo.tokensPerFrame, 21)
        XCTAssertEqual(geo.prefixFrames, 8)
        XCTAssertEqual(geo.prefixPatchSlots, 128)
        XCTAssertEqual(geo.windowPatchSlots, 64)
        XCTAssertEqual(geo.specialSlots, 60)
        XCTAssertEqual(geo.activeTotalCapacity, 252)
        XCTAssertEqual(geo.paddedCapacity, 256)

        // Config A geometry from the dry-run manifest (256x144, window 8, max 16).
        let configA = try LingBotGeometry(width: 256, height: 144, window: 8, maxFrames: 16)
        XCTAssertEqual(configA.gridW, 16)
        XCTAssertEqual(configA.gridH, 9)
        XCTAssertEqual(configA.patches, 144)
        XCTAssertEqual(configA.tokensPerFrame, 149)
        XCTAssertEqual(configA.prefixPatchSlots, 1152)
        XCTAssertEqual(configA.windowPatchSlots, 1152)
        XCTAssertEqual(configA.specialSlots, 80)
        XCTAssertEqual(configA.activeTotalCapacity, 2384)
        XCTAssertEqual(configA.paddedCapacity, 2432)

        // Default prefixFrames = 8.
        let geoDefault = try LingBotGeometry(width: 64, height: 64, window: 2, maxFrames: 10)
        XCTAssertEqual(geoDefault.prefixFrames, 8)

        XCTAssertThrowsError(try LingBotGeometry(width: 60, height: 64, window: 4, maxFrames: 12))
        XCTAssertThrowsError(try LingBotGeometry(width: 64, height: 0, window: 4, maxFrames: 12))
        XCTAssertThrowsError(try LingBotGeometry(width: 64, height: 64, window: -1, maxFrames: 12))
        XCTAssertThrowsError(try LingBotGeometry(width: 64, height: 64, window: 4, maxFrames: 4))
    }

    func testFrameRoPEMatchesPython() throws {
        let fixture = try decodeFixture("geometry_fixture.json", as: GeometryFixture.self)
        let geo = try LingBotGeometry(width: fixture.width, height: fixture.height,
                                      window: fixture.window, maxFrames: fixture.maxFrames)
        let out = geo.frameRoPECosSin(frames: fixture.frame_rope.frames)
        XCTAssertEqual(out.cos.count, fixture.frame_rope.cos.count)
        XCTAssertEqual(out.sin.count, fixture.frame_rope.sin.count)
        XCTAssertLessThan(maxAbsDiff(out.cos, fixture.frame_rope.cos), 1e-5)
        XCTAssertLessThan(maxAbsDiff(out.sin, fixture.frame_rope.sin), 1e-5)
        // Specials: cos=1, sin=0 for the first 5 tokens of each frame.
        let T = geo.tokensPerFrame
        for f in 0..<fixture.frame_rope.frames {
            for s in 0..<5 {
                let base = (f * T + s) * 64
                for d in 0..<64 {
                    XCTAssertEqual(out.cos[base + d], 1.0, accuracy: 1e-6)
                    XCTAssertEqual(out.sin[base + d], 0.0, accuracy: 1e-6)
                }
            }
        }
        // Default frames == 1.
        let one = geo.frameRoPECosSin()
        XCTAssertEqual(one.cos.count, T * 64)
        XCTAssertEqual(one.cos, Array(out.cos.prefix(T * 64)))
    }

    func testGlobalRoPEMatchesPython() throws {
        let fixture = try decodeFixture("geometry_fixture.json", as: GeometryFixture.self)
        let geo = try LingBotGeometry(width: fixture.width, height: fixture.height,
                                      window: fixture.window, maxFrames: fixture.maxFrames)

        let main = geo.globalRoPECosSin(frameStart: fixture.global_rope.frame_start,
                                       frames: fixture.global_rope.frames)
        XCTAssertEqual(main.cos.count, fixture.global_rope.cos.count)
        XCTAssertEqual(main.sin.count, fixture.global_rope.sin.count)
        XCTAssertLessThan(maxAbsDiff(main.cos, fixture.global_rope.cos), 1e-5)
        XCTAssertLessThan(maxAbsDiff(main.sin, fixture.global_rope.sin), 1e-5)

        // Adjacent-pair convention: cos[2k] == cos[2k+1], sin[2k] == -sin[2k+1].
        let T = geo.tokensPerFrame
        for token in 0..<(T * fixture.global_rope.frames) {
            let base = token * 64
            for k in 0..<32 {
                XCTAssertEqual(main.cos[base + 2 * k], main.cos[base + 2 * k + 1], accuracy: 1e-7)
                XCTAssertEqual(main.sin[base + 2 * k], -main.sin[base + 2 * k + 1], accuracy: 1e-7)
            }
        }

        let zero = geo.globalRoPECosSin(frameStart: fixture.global_rope_zero.frame_start,
                                        frames: fixture.global_rope_zero.frames)
        XCTAssertLessThan(maxAbsDiff(zero.cos, fixture.global_rope_zero.cos), 1e-5)
        XCTAssertLessThan(maxAbsDiff(zero.sin, fixture.global_rope_zero.sin), 1e-5)
    }

    func testStepAndCameraMasksMatchPython() throws {
        let fixture = try decodeFixture("geometry_fixture.json", as: GeometryFixture.self)
        let geo = try LingBotGeometry(width: fixture.width, height: fixture.height,
                                      window: fixture.window, maxFrames: fixture.maxFrames)
        XCTAssertEqual(LingBotGeometry.maskedValue, -1e4)
        XCTAssertEqual(LingBotGeometry.maskedValue, fixture.masked_value)
        XCTAssertEqual(geo.maskedValue, -1e4)

        let T = geo.tokensPerFrame
        let cap = geo.paddedCapacity
        for (key, expected) in fixture.step_masks {
            guard let committed = Int(key) else { XCTFail("bad key \(key)"); continue }
            let mask = geo.stepAttnMask(committedAfter: committed)
            XCTAssertEqual(mask.count, T * cap)
            XCTAssertEqual(mask.count, expected.count)
            XCTAssertLessThanOrEqual(maxAbsDiff(mask, expected), 1e-5, "step mask \(committed)")
            // Every row is identical to the first.
            for row in 1..<T {
                XCTAssertEqual(Array(mask[(row * cap)..<((row + 1) * cap)]),
                               Array(mask[0..<cap]))
            }
        }

        // Explicit valid-slot layout for committedAfter = 9:
        // prefix 128 patches, 1 window frame (16), specials 9*5 at offset 128+64.
        let m9 = geo.stepAttnMask(committedAfter: 9)
        XCTAssertEqual(m9[0], 0)
        XCTAssertEqual(m9[127], 0)
        XCTAssertEqual(m9[128], 0)
        XCTAssertEqual(m9[143], 0)
        XCTAssertEqual(m9[144], -1e4)
        XCTAssertEqual(m9[191], -1e4)
        XCTAssertEqual(m9[192], 0)
        XCTAssertEqual(m9[236], 0)
        XCTAssertEqual(m9[237], -1e4)
        XCTAssertEqual(m9[255], -1e4)

        let m12 = geo.stepAttnMask(committedAfter: 12)
        XCTAssertEqual(m12[251], 0)
        XCTAssertEqual(m12[252], -1e4)

        let cam = geo.cameraAttnMask(numFrames: fixture.camera_mask.num_frames)
        XCTAssertEqual(cam.count, fixture.camera_mask.values.count)
        XCTAssertLessThanOrEqual(maxAbsDiff(cam, fixture.camera_mask.values), 1e-5)
        let N = fixture.camera_mask.num_frames
        for i in 0..<N {
            for j in 0..<N {
                let allowed = (j <= i) || (j < 8)
                XCTAssertEqual(cam[i * N + j], allowed ? 0 : -1e4, "camera mask \(i),\(j)")
            }
        }
        // Small N (< prefix) is fully bidirectional.
        let small = geo.cameraAttnMask(numFrames: 4)
        XCTAssertEqual(small, [Float](repeating: 0, count: 16))
    }

    // MARK: - Sim(3) alignment

    struct Sim3Case: Decodable {
        struct Umeyama: Decodable { let scale: Double; let rotation: [Double]; let translation: [Double] }
        struct Global: Decodable { let aligned: [[Double]]; let scale: Double; let ate_rmse: Double }
        struct Windowed: Decodable {
            let half_window: Int
            let scales: [Float]
            let window_ate_scaled: Float
            let global_scale: Float
            let anchored_depths: [[Float]]
        }
        let n: Int
        let pred_c2w_cv: [[Double]]
        let gt_c2w_gl: [[Double]]
        let depths: [[Double]]
        let umeyama: Umeyama
        let align_global: Global
        let align_windowed: Windowed
    }

    struct Sim3Fixture: Decodable {
        let main: Sim3Case
        let degenerate: Sim3Case
        let small: Sim3Case
        let small_one: Sim3Case
    }

    private func mat4FromFlat(_ flat: [Double]) -> Mat4 {
        let rows = (0..<4).map { r in Array(flat[(r * 4)..<(r * 4 + 4)]) }
        return Mat4(rowMajorDoubles: rows)!
    }

    private func checkSim3Case(_ tc: Sim3Case, name: String) throws {
        let pred = tc.pred_c2w_cv.map { mat4FromFlat($0) }
        let gt = tc.gt_c2w_gl.map { mat4FromFlat($0) }
        XCTAssertEqual(pred.count, tc.n)
        XCTAssertEqual(gt.count, tc.n)

        // Umeyama directly on translations (CV GT translations equal GL translations).
        // For n < 3 the similarity fit is under-determined (alignGlobal/alignWindowed
        // short-circuit to the identity fit), so only compare for n >= 3.
        let gtCV = gt.map { Sim3Alignment.openGLToOpenCV($0) }
        if tc.n >= 3 {
            let src = pred.map { $0.translation }
            let dst = gtCV.map { $0.translation }
            let um = Sim3Alignment.umeyamaSim3(src: src, dst: dst)
            XCTAssertEqual(um.scale, tc.umeyama.scale, accuracy: 1e-5, "\(name) umeyama scale")
            XCTAssertEqual(um.rotation.count, 9)
            XCTAssertEqual(um.translation.count, 3)
            XCTAssertLessThan(maxAbsDiffD(um.rotation, tc.umeyama.rotation), 1e-5, "\(name) umeyama R")
            XCTAssertLessThan(maxAbsDiffD(um.translation, tc.umeyama.translation), 1e-5, "\(name) umeyama t")
        }

        // alignGlobal.
        let global = Sim3Alignment.alignGlobal(predC2WCV: pred, gtC2WGL: gt)
        XCTAssertEqual(global.scale, Float(tc.align_global.scale), accuracy: 1e-5, "\(name) global scale")
        XCTAssertEqual(global.ateRMSE, Float(tc.align_global.ate_rmse), accuracy: 1e-4, "\(name) global ate")
        XCTAssertEqual(global.alignedC2WCV.count, tc.n)
        for i in 0..<tc.n {
            let got = global.alignedC2WCV[i].storage.map { Double($0) }
            let expected = tc.align_global.aligned[i]
            for k in 0..<16 {
                XCTAssertEqual(got[k], expected[k], accuracy: 1e-4, "\(name) aligned[\(i)][\(k)]")
            }
        }

        // alignWindowed.
        let win = Sim3Alignment.alignWindowed(predC2WCV: pred, gtC2WGL: gt,
                                              halfWindow: tc.align_windowed.half_window)
        XCTAssertEqual(win.scales.count, tc.n)
        XCTAssertEqual(win.scales, tc.align_windowed.scales, "\(name) scales")
        if tc.n < 3 {
            XCTAssertNil(win.windowATEScaled)
            XCTAssertEqual(win.globalScale, 1.0, accuracy: 1e-6)
            XCTAssertEqual(win.scales, [Float](repeating: 1, count: tc.n))
        } else {
            let ate: Float = try XCTUnwrap(win.windowATEScaled)
            XCTAssertEqual(ate, tc.align_windowed.window_ate_scaled, accuracy: 1e-4, "\(name) window ate")
            XCTAssertEqual(win.globalScale, tc.align_windowed.global_scale, accuracy: 1e-5, "\(name) global scale")
        }
        let depths = tc.depths.map { $0.map { Float($0) } }
        let scaled = Sim3Alignment.applyScale(depths: depths, scales: win.scales)
        XCTAssertEqual(scaled.count, tc.n)
        for i in 0..<tc.n {
            XCTAssertEqual(scaled[i].count, tc.align_windowed.anchored_depths[i].count)
            XCTAssertLessThan(maxAbsDiff(scaled[i], Array(tc.align_windowed.anchored_depths[i])),
                              1e-4, "\(name) anchored depths frame \(i)")
        }
    }

    func testSim3AlignmentMatchesPython() throws {
        let fixture = try decodeFixture("sim3_fixture.json", as: Sim3Fixture.self)
        try checkSim3Case(fixture.main, name: "main")
        try checkSim3Case(fixture.degenerate, name: "degenerate")
        try checkSim3Case(fixture.small, name: "small")
        try checkSim3Case(fixture.small_one, name: "small_one")
    }

    func testSim3ConventionsAndDepthScaleHelpers() {
        // openGLToOpenCV right-multiplies diag(1,-1,-1,1): negate columns 1 and 2.
        let pose = Mat4([
            1, 2, 3, 10,
            4, 5, 6, 20,
            7, 8, 9, 30,
            0, 0, 0, 1,
        ])
        let cv = Sim3Alignment.openGLToOpenCV(pose)
        XCTAssertEqual(cv.storage, [
            1, -2, -3, 10,
            4, -5, -6, 20,
            7, -8, -9, 30,
            0, 0, 0, 1,
        ])

        // Known similarity: dst = 2 * I * src + (1,2,3).
        let src: [Vec3] = [Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 2, 0), Vec3(0, 0, 3)]
        let dst: [Vec3] = src.map { Vec3(2 * $0.x + 1, 2 * $0.y + 2, 2 * $0.z + 3) }
        let fit = Sim3Alignment.umeyamaSim3(src: src, dst: dst)
        XCTAssertEqual(fit.scale, 2.0, accuracy: 1e-6)
        XCTAssertLessThan(maxAbsDiffD(fit.rotation, [1, 0, 0, 0, 1, 0, 0, 0, 1]), 1e-12)
        XCTAssertEqual(fit.translation[0], 1.0, accuracy: 1e-6)
        XCTAssertEqual(fit.translation[1], 2.0, accuracy: 1e-6)
        XCTAssertEqual(fit.translation[2], 3.0, accuracy: 1e-6)

        let scaled = Sim3Alignment.scaleDepths([1, 2, 3], scales: [0.5, 2.0], frameIndex: 1)
        XCTAssertEqual(scaled, [2, 4, 6])
        let unscaled = Sim3Alignment.scaleDepths([1, 2, 3], scales: [0.5, 2.0], frameIndex: 5)
        XCTAssertEqual(unscaled, [1, 2, 3])
        let applied = Sim3Alignment.applyScale(depths: [[1, 2], [3, 4]], scales: [0.5, 2.0])
        XCTAssertEqual(applied, [[0.5, 1.0], [6.0, 8.0]])
    }

    // MARK: - Cover resize math

    struct CoverCase: Decodable {
        let rawW: Int
        let rawH: Int
        let outW: Int
        let outH: Int
        let scale: Double
        let left: Int
        let top: Int
    }
    struct CoverFixture: Decodable { let cases: [CoverCase] }

    func testCoverCropMatchesPython() throws {
        let fixture = try decodeFixture("cover_fixture.json", as: CoverFixture.self)
        for c in fixture.cases {
            let meta = CoverResizeMath.coverCrop(rawW: c.rawW, rawH: c.rawH, outW: c.outW, outH: c.outH)
            XCTAssertEqual(meta.rawW, c.rawW)
            XCTAssertEqual(meta.rawH, c.rawH)
            XCTAssertEqual(meta.outW, c.outW)
            XCTAssertEqual(meta.outH, c.outH)
            XCTAssertEqual(meta.scale, c.scale, accuracy: 1e-12,
                           "scale \(c.rawW)x\(c.rawH) -> \(c.outW)x\(c.outH)")
            XCTAssertEqual(meta.left, c.left, "left \(c.rawW)x\(c.rawH) -> \(c.outW)x\(c.outH)")
            XCTAssertEqual(meta.top, c.top, "top \(c.rawW)x\(c.rawH) -> \(c.outW)x\(c.outH)")
        }
        // Tie case: 2x3 -> 3x2 has 3*1.5 = 4.5, Python round() (banker's) = 4.
        let tie = CoverResizeMath.coverCrop(rawW: 2, rawH: 3, outW: 3, outH: 2)
        XCTAssertEqual(tie.left, 0)
        XCTAssertEqual(tie.top, 1)

        let portrait = CoverResizeMath.coverCrop(rawW: 3024, rawH: 4032, outW: 256, outH: 144)
        XCTAssertEqual(portrait.scale, 256.0 / 3024.0, accuracy: 1e-12)
        let box = CoverResizeMath.validRawBox(meta: portrait)
        XCTAssertEqual(box.x0, 0)
        XCTAssertEqual(box.x1, 3024)
        XCTAssertGreaterThan(box.y1, box.y0)
    }

    // MARK: - Capture policy

    func testCapturePolicyObjectAndRoom() {
        let object = CapturePolicy.object
        let room = CapturePolicy.room
        XCTAssertEqual(CapturePolicy.policy(for: .object), object)
        XCTAssertEqual(CapturePolicy.policy(for: .room), room)

        // Typical object acceptance.
        XCTAssertTrue(object.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 0.3,
                                         translationMeters: 0.05, rotationDegrees: 0))
        XCTAssertTrue(object.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: -0.9,
                                         translationMeters: 0, rotationDegrees: 9))
        // Tracking / sharpness / EV gates.
        XCTAssertFalse(object.shouldAccept(tracking: .limited, sharpness: 0.5, evDelta: 0,
                                           translationMeters: 1, rotationDegrees: 90))
        XCTAssertFalse(object.shouldAccept(tracking: .notAvailable, sharpness: 0.5, evDelta: 0,
                                           translationMeters: 1, rotationDegrees: 90))
        XCTAssertFalse(object.shouldAccept(tracking: .normal, sharpness: object.minSharpness - 0.01,
                                           evDelta: 0, translationMeters: 1, rotationDegrees: 90))
        XCTAssertFalse(object.shouldAccept(tracking: .normal, sharpness: 0.5,
                                           evDelta: object.evJumpLimit + 0.01,
                                           translationMeters: 1, rotationDegrees: 90))
        XCTAssertFalse(object.shouldAccept(tracking: .normal, sharpness: 0.5,
                                           evDelta: -object.evJumpLimit - 0.01,
                                           translationMeters: 1, rotationDegrees: 90))
        // Insufficient motion in both axes.
        XCTAssertFalse(object.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 0,
                                           translationMeters: object.minTranslation * 0.5,
                                           rotationDegrees: object.minRotation * 0.5))

        // Room thresholds are stricter for motion, looser for EV.
        XCTAssertFalse(room.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 0,
                                         translationMeters: 0.06, rotationDegrees: 9))
        XCTAssertTrue(room.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 0,
                                        translationMeters: 0.13, rotationDegrees: 0))
        XCTAssertTrue(room.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 1.6,
                                        translationMeters: 0.2, rotationDegrees: 0))
        XCTAssertFalse(object.shouldAccept(tracking: .normal, sharpness: 0.5, evDelta: 1.6,
                                           translationMeters: 0.2, rotationDegrees: 0))
        XCTAssertTrue(object.maxCandidateFrames > 0)
        XCTAssertTrue(room.maxCandidateFrames > 0)
    }

    // MARK: - Session models

    func testSessionModelsCodable() throws {
        let created = Date(timeIntervalSince1970: 1_700_000_000.125)
        let updated = Date(timeIntervalSince1970: 1_700_000_123.5)
        let manifest = SessionManifest(
            id: "11111111-2222-3333-4444-555555555555",
            title: "Kitchen",
            mode: .room,
            capturePattern: .walkthrough,
            sourceDetail: "iPhone 17 Pro",
            createdAt: created,
            updatedAt: updated,
            frameCount: 3,
            trajectoryLengthMeters: 1.25,
            state: .captured
        )
        let data = try JSONEncoder().encode(manifest)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let expectedKeys: Set<String> = [
            "schemaVersion", "id", "title", "mode", "capturePattern", "source",
            "sourceDetail", "createdAt", "updatedAt", "frameCount",
            "trajectoryLengthMeters", "state",
        ]
        XCTAssertEqual(Set(object.keys), expectedKeys)
        XCTAssertEqual(object["schemaVersion"] as? Int, 1)
        XCTAssertEqual(object["mode"] as? String, "room")
        XCTAssertEqual(object["capturePattern"] as? String, "walkthrough")
        XCTAssertEqual(object["source"] as? String, "iphone")
        XCTAssertEqual(object["state"] as? String, "captured")
        let createdString = try XCTUnwrap(object["createdAt"] as? String)
        XCTAssertTrue(createdString.contains("T"))
        XCTAssertNotNil(ISO8601DateFormatter().date(from: createdString.replacingOccurrences(of: ".125Z", with: "Z")))

        let decoded = try JSONDecoder().decode(SessionManifest.self, from: data)
        XCTAssertEqual(decoded, manifest)

        // Defaults.
        let defaulted = SessionManifest(title: "Obj", mode: .object)
        XCTAssertEqual(defaulted.schemaVersion, 1)
        XCTAssertEqual(defaulted.source, "iphone")
        XCTAssertEqual(defaulted.sourceDetail, "iPhone camera-only")
        XCTAssertEqual(defaulted.capturePattern, .orbit)
        XCTAssertEqual(defaulted.state, .capturing)
        XCTAssertEqual(defaulted.frameCount, 0)
        XCTAssertFalse(defaulted.id.isEmpty)

        // Unknown state decodes as failed; all known states round-trip.
        let unknown = try JSONDecoder().decode(SessionState.self, from: Data("\"archived\"".utf8))
        XCTAssertEqual(unknown, .failed)
        for state in SessionState.allCases {
            let encoded = try JSONEncoder().encode(state)
            XCTAssertEqual(try JSONDecoder().decode(SessionState.self, from: encoded), state)
        }
        // TrackingQuality raw values match docs.
        XCTAssertEqual(TrackingQuality.normal.rawValue, "normal")
        XCTAssertEqual(TrackingQuality.limited.rawValue, "limited")
        XCTAssertEqual(TrackingQuality.notAvailable.rawValue, "notAvailable")
        XCTAssertEqual(ScanMode.room.rawValue, "room")
        XCTAssertEqual(CapturePattern.rotation.rawValue, "rotation")
    }

    func testFrameRecordCodingAndComputedProperties() throws {
        let intrinsics: [[Double]] = [[500, 0, 320], [0, 510, 240], [0, 0, 1]]
        let c2w: [[Double]] = [
            [1, 0, 0, 0.5],
            [0, 1, 0, 1.5],
            [0, 0, 1, -2.0],
            [0, 0, 0, 1],
        ]
        let record = FrameRecord(
            index: 4,
            filename: "frames/frame_000004.jpg",
            timestamp: 1.75,
            width: 640,
            height: 480,
            intrinsics: intrinsics,
            cameraToWorld: c2w,
            gravity: [0, -1, 0],
            exposureDuration: 0.008,
            iso: 125,
            ev: -0.25,
            trackingState: .normal,
            sharpness: 0.61,
            motionDeltaMeters: 0.08,
            rotationDeltaDegrees: 6.5,
            coverageBin: 7
        )
        XCTAssertEqual(record.fx, 500)
        XCTAssertEqual(record.fy, 510)
        XCTAssertEqual(record.cx, 320)
        XCTAssertEqual(record.cy, 240)
        let m = record.c2wMatrix
        XCTAssertEqual(m.storage[3], 0.5)
        XCTAssertEqual(m.storage[7], 1.5)
        XCTAssertEqual(m.storage[11], -2.0)

        let data = try JSONEncoder().encode(record)
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let expectedKeys: Set<String> = [
            "index", "filename", "timestamp", "width", "height", "intrinsics",
            "cameraToWorld", "gravity", "exposureDuration", "iso", "ev",
            "trackingState", "sharpness", "motionDeltaMeters",
            "rotationDeltaDegrees", "coverageBin",
        ]
        XCTAssertEqual(Set(obj.keys), expectedKeys)
        XCTAssertEqual(obj["trackingState"] as? String, "normal")
        XCTAssertEqual(try JSONDecoder().decode(FrameRecord.self, from: data), record)

        // Optional fields omitted when nil.
        let minimal = FrameRecord(
            index: 0, filename: "frames/frame_000000.jpg", timestamp: 0,
            width: 64, height: 64, intrinsics: intrinsics, cameraToWorld: c2w
        )
        let minimalObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(minimal)) as? [String: Any]
        )
        XCTAssertNil(minimalObj["exposureDuration"])
        XCTAssertNil(minimalObj["iso"])
        XCTAssertNil(minimalObj["ev"])
        XCTAssertNil(minimalObj["coverageBin"])
        XCTAssertNotNil(minimalObj["trackingState"])
        XCTAssertEqual(try JSONDecoder().decode(FrameRecord.self,
                                                from: JSONEncoder().encode(minimal)), minimal)

        // Missing optional/extra keys decode gracefully.
        let json = """
        {"index":2,"filename":"frames/frame_000002.jpg","timestamp":2.5,"width":64,"height":64,
         "intrinsics":[[1,0,0],[0,1,0],[0,0,1]],
         "cameraToWorld":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
         "gravity":[0,-1,0],"trackingState":"limited","sharpness":0.1,
         "motionDeltaMeters":0.2,"rotationDeltaDegrees":3.0,"unknownKey":123}
        """
        let tolerant = try JSONDecoder().decode(FrameRecord.self, from: Data(json.utf8))
        XCTAssertEqual(tolerant.index, 2)
        XCTAssertEqual(tolerant.trackingState, .limited)
        XCTAssertEqual(tolerant.sharpness, 0.1)
        XCTAssertNil(tolerant.coverageBin)
    }

    // MARK: - SessionStore

    private func makeRecord(index: Int, translation: (Double, Double, Double), delta: Double = 0.5) -> FrameRecord {
        FrameRecord(
            index: index,
            filename: String(format: "frames/frame_%06d.jpg", index),
            timestamp: Double(index),
            width: 64,
            height: 48,
            intrinsics: [[60, 0, 32], [0, 60, 24], [0, 0, 1]],
            cameraToWorld: [
                [1, 0, 0, translation.0],
                [0, 1, 0, translation.1],
                [0, 0, 1, translation.2],
                [0, 0, 0, 1],
            ],
            gravity: [0, -1, 0],
            trackingState: .normal,
            sharpness: 0.5,
            motionDeltaMeters: delta,
            rotationDeltaDegrees: 5,
            coverageBin: 0
        )
    }

    func testSessionStoreCreateAppendLoadRoundtrip() throws {
        let root = try tempDirectory("store")
        defer { try? FileManager.default.removeItem(at: root) }
        let bundle = root.appendingPathComponent("Kitchen.formline", isDirectory: true)
        let manifest = SessionManifest(title: "Kitchen", mode: .room, capturePattern: .walkthrough)
        let store = try SessionStore.create(at: bundle, manifest: manifest)
        XCTAssertEqual(store.bundleURL, bundle)
        XCTAssertEqual(store.framesDirURL.lastPathComponent, "frames")
        XCTAssertEqual(store.framesLogURL.lastPathComponent, "frames.jsonl")
        XCTAssertEqual(store.manifestURL.lastPathComponent, "manifest.json")
        XCTAssertEqual(store.reconstructionsDirURL.lastPathComponent, "reconstructions")
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.framesDirURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.framesLogURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.reconstructionsDirURL.path))
        let loaded = try store.loadManifest()
        XCTAssertEqual(loaded.id, manifest.id)
        XCTAssertEqual(loaded.title, "Kitchen")
        XCTAssertEqual(loaded.mode, .room)
        XCTAssertEqual(loaded.capturePattern, .walkthrough)
        XCTAssertEqual(try store.loadFrames().count, 0)

        let jpeg = Data([0xFF, 0xD8, 0xFF, 0xE0, 0x01, 0x02, 0xFF, 0xD9])
        let records = [
            makeRecord(index: 0, translation: (0, 0, 0)),
            makeRecord(index: 1, translation: (0.5, 0, 0)),
            makeRecord(index: 2, translation: (1.0, 0.2, 0)),
        ]
        for rec in records {
            try store.appendFrame(jpegData: jpeg, record: rec)
            XCTAssertEqual(try Data(contentsOf: store.frameURL(for: rec)), jpeg)
        }
        let frames = try store.loadFrames()
        XCTAssertEqual(frames, records)
        let log = try String(contentsOf: store.framesLogURL, encoding: .utf8)
        let lines = log.split(separator: "\n").filter { !$0.isEmpty }
        XCTAssertEqual(lines.count, 3)
        for line in lines {
            XCTAssertNotNil(try JSONSerialization.jsonObject(with: Data(line.utf8)))
        }

        // Atomic manifest write replaces contents.
        var updated = loaded
        updated.title = "Kitchen v2"
        updated.frameCount = 3
        updated.trajectoryLengthMeters = 1.02
        updated.updatedAt = Date(timeIntervalSince1970: 1_800_000_000)
        try store.saveManifest(updated)
        let reloaded = try store.loadManifest()
        XCTAssertEqual(reloaded.title, "Kitchen v2")
        XCTAssertEqual(reloaded.frameCount, 3)
        XCTAssertEqual(reloaded.trajectoryLengthMeters, 1.02, accuracy: 1e-12)

        // Static atomic write creates nested directories.
        let nested = root.appendingPathComponent("a/b/c.json")
        try SessionStore.atomicWrite(Data("hello".utf8), to: nested)
        XCTAssertEqual(try String(contentsOf: nested, encoding: .utf8), "hello")
        try SessionStore.atomicWrite(Data("replaced".utf8), to: nested)
        XCTAssertEqual(try String(contentsOf: nested, encoding: .utf8), "replaced")

        // Output directory helper.
        let out = try store.outputDirectory(name: "iphone")
        XCTAssertEqual(out.lastPathComponent, "iphone")
        XCTAssertEqual(out.deletingLastPathComponent().lastPathComponent, "reconstructions")
        XCTAssertTrue(FileManager.default.fileExists(atPath: out.path))

        // Missing/corrupt manifest errors.
        let empty = SessionStore(bundleURL: root.appendingPathComponent("Nope.formline"))
        XCTAssertThrowsError(try empty.loadManifest())
        let corruptBundle = root.appendingPathComponent("Corrupt.formline")
        try FileManager.default.createDirectory(at: corruptBundle, withIntermediateDirectories: true)
        try Data("{not json".utf8).write(to: corruptBundle.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try SessionStore(bundleURL: corruptBundle).loadManifest())
    }

    func testSessionStoreRecoveryDropsCorruptTailMissingJPEGAndTemps() throws {
        let root = try tempDirectory("recover")
        defer { try? FileManager.default.removeItem(at: root) }
        let bundle = root.appendingPathComponent("Crash.formline", isDirectory: true)
        let manifest = SessionManifest(title: "Crash", mode: .object)
        let store = try SessionStore.create(at: bundle, manifest: manifest)
        let jpeg = Data([0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9])
        try store.appendFrame(jpegData: jpeg, record: makeRecord(index: 0, translation: (0, 0, 0)))
        try store.appendFrame(jpegData: jpeg, record: makeRecord(index: 1, translation: (0.5, 0, 0)))
        try store.appendFrame(jpegData: jpeg, record: makeRecord(index: 2, translation: (1.5, 0, 0)))

        // Delete frame 1 JPEG (record must be dropped on load/recover).
        try FileManager.default.removeItem(at: store.frameURL(for: makeRecord(index: 1, translation: (0, 0, 0))))
        // Append a truncated JSON tail simulating a crash mid-write.
        let handle = try FileHandle(forWritingTo: store.framesLogURL)
        _ = try handle.seekToEnd()
        try handle.write(contentsOf: Data("{\"index\":3,\"filename\":\"frames/frame_000003".utf8))
        try handle.close()
        // Leftover temp files.
        let tmp1 = bundle.appendingPathComponent(".tmp.leftover")
        let tmp2 = store.framesDirURL.appendingPathComponent(".tmp.123")
        try Data("tmp".utf8).write(to: tmp1)
        try Data("tmp".utf8).write(to: tmp2)

        // loadFrames drops records with missing JPEGs and skips corrupt tail.
        let beforeRecover = try store.loadFrames()
        XCTAssertEqual(beforeRecover.map(\.index), [0, 2])

        let repaired = try store.recover()
        XCTAssertEqual(repaired.frameCount, 2)
        XCTAssertEqual(repaired.trajectoryLengthMeters, 1.5, accuracy: 1e-9)
        XCTAssertEqual(repaired.id, manifest.id)
        XCTAssertEqual(repaired.title, "Crash")
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmp1.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmp2.path))

        let afterRecover = try store.loadFrames()
        XCTAssertEqual(afterRecover.map(\.index), [0, 2])
        let log = try String(contentsOf: store.framesLogURL, encoding: .utf8)
        XCTAssertEqual(log.split(separator: "\n").filter { !$0.isEmpty }.count, 2)
        XCTAssertFalse(log.contains("frame_000003"))
        let manifestData = try Data(contentsOf: store.manifestURL)
        let manifestObj = try XCTUnwrap(JSONSerialization.jsonObject(with: manifestData) as? [String: Any])
        XCTAssertEqual(manifestObj["frameCount"] as? Int, 2)

        // Recovery also works when only motionDeltaMeters are available.
        let records = afterRecover
        XCTAssertEqual(SessionStore.reconciledTrajectory(records), 1.5, accuracy: 1e-9)
    }

    // MARK: - ScanLibrary

    func testScanLibraryLifecycle() throws {
        let root = try tempDirectory("library")
        defer { try? FileManager.default.removeItem(at: root) }
        let library = ScanLibrary(rootURL: root)
        XCTAssertEqual(library.rootURL, root)
        XCTAssertEqual(try library.list().count, 0)

        let s1 = try library.createSession(mode: .object, title: "My Object")
        XCTAssertEqual(s1.bundleURL.lastPathComponent, "My Object.formline")
        XCTAssertEqual(s1.bundleURL.deletingLastPathComponent().path, root.path)
        let m1 = try s1.loadManifest()
        XCTAssertEqual(m1.title, "My Object")
        XCTAssertEqual(m1.mode, .object)
        XCTAssertEqual(m1.capturePattern, .orbit)
        XCTAssertEqual(m1.state, .capturing)
        XCTAssertEqual(m1.source, "iphone")

        // Duplicate title gets a unique folder but keeps the requested title.
        let s2 = try library.createSession(mode: .object, title: "My Object")
        XCTAssertEqual(s2.bundleURL.lastPathComponent, "My Object 2.formline")
        XCTAssertEqual(try s2.loadManifest().title, "My Object")

        // Default room title & pattern, unsafe characters sanitized.
        let s3 = try library.createSession(mode: .room, title: nil)
        XCTAssertEqual(s3.bundleURL.lastPathComponent, "Room Scan.formline")
        XCTAssertEqual(try s3.loadManifest().title, "Room Scan")
        XCTAssertEqual(try s3.loadManifest().mode, .room)
        XCTAssertEqual(try s3.loadManifest().capturePattern, .walkthrough)
        let s4 = try library.createSession(mode: .object, title: "a/b:c")
        XCTAssertEqual(s4.bundleURL.lastPathComponent, "a-b-c.formline")

        // Corrupt bundle without manifest is skipped.
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Broken.formline"),
                                                withIntermediateDirectories: true)

        // Seed frame counts/trajectory and distinct updatedAt for ordering.
        var m = try s1.loadManifest()
        m.frameCount = 5
        m.trajectoryLengthMeters = 2.34
        m.updatedAt = Date(timeIntervalSince1970: 300)
        try s1.saveManifest(m)
        var m3 = try s3.loadManifest()
        m3.frameCount = 1
        m3.updatedAt = Date(timeIntervalSince1970: 200)
        try s3.saveManifest(m3)
        var m2 = try s2.loadManifest()
        m2.updatedAt = Date(timeIntervalSince1970: 100)
        try s2.saveManifest(m2)
        var m4 = try s4.loadManifest()
        m4.updatedAt = Date(timeIntervalSince1970: 50)
        try s4.saveManifest(m4)

        let items = try library.list()
        XCTAssertEqual(items.count, 4)
        XCTAssertEqual(items.map(\.bundleURL.lastPathComponent),
                       ["My Object.formline", "Room Scan.formline", "My Object 2.formline", "a-b-c.formline"])
        XCTAssertEqual(items[0].id, m.id)
        XCTAssertEqual(items[0].title, "My Object")
        XCTAssertEqual(items[0].frameCount, 5)
        XCTAssertEqual(items[0].manifest.trajectoryLengthMeters, 2.34, accuracy: 1e-9)
        let summary = try XCTUnwrap(items[0].countSummary)
        XCTAssertTrue(summary.contains("5 frames"))
        XCTAssertTrue(summary.contains("2.3 m"))
        let item3 = try XCTUnwrap(items.first { $0.bundleURL == s3.bundleURL })
        XCTAssertEqual(item3.countSummary, "1 frame")

        // Rename keeps bundle URL, updates manifest title.
        try library.rename(items[0], to: "  Renamed Object  ")
        let renamedManifest = try s1.loadManifest()
        XCTAssertEqual(renamedManifest.title, "Renamed Object")
        XCTAssertTrue(FileManager.default.fileExists(atPath: s1.bundleURL.path))
        XCTAssertThrowsError(try library.rename(items[0], to: "   "))

        // Delete removes directory and listing entry.
        try library.delete(items[1])
        XCTAssertFalse(FileManager.default.fileExists(atPath: s3.bundleURL.path))
        let afterDelete = try library.list()
        XCTAssertEqual(afterDelete.count, 3)
        XCTAssertFalse(afterDelete.contains { $0.bundleURL == s3.bundleURL })

        let disk = ScanLibrary.availableDiskMB()
        XCTAssertTrue(disk.isFinite)
        XCTAssertGreaterThanOrEqual(disk, 0)
    }

    // MARK: - Manifest / ModelBundle / Specials

    func testModelManifestDecodesPendingFixture() throws {
        let manifest = try decodeFixture("manifest_pending.json", as: ModelManifest.self)
        XCTAssertEqual(manifest.schemaVersion, 1)
        XCTAssertEqual(manifest.model.name, "lingbot-map-v2-base-streaming")
        XCTAssertEqual(manifest.model.sourceRepo, "robbyant/lingbot-map-v2-base-streaming")
        XCTAssertNotNil(manifest.model.sourceSha256)
        XCTAssertNil(manifest.model.upstreamCommit)
        XCTAssertEqual(manifest.precision, "fp16")
        XCTAssertEqual(manifest.geometry.width, 256)
        XCTAssertEqual(manifest.geometry.height, 144)
        XCTAssertEqual(manifest.geometry.patchesPerFrame, 144)
        XCTAssertEqual(manifest.geometry.tokensPerFrame, 149)
        XCTAssertEqual(manifest.sequence.prefixFrames, 8)
        XCTAssertEqual(manifest.sequence.window, 8)
        XCTAssertEqual(manifest.sequence.maxFrames, 16)
        XCTAssertEqual(manifest.sequence.capacity.prefixPatchSlots, 1152)
        XCTAssertEqual(manifest.sequence.capacity.windowPatchSlots, 1152)
        XCTAssertEqual(manifest.sequence.capacity.specialSlots, 80)
        XCTAssertEqual(manifest.sequence.capacity.activeTotalCapacity, 2384)
        XCTAssertEqual(manifest.sequence.capacity.paddedTotalCapacity, 2432)
        XCTAssertEqual(manifest.partition.numChunks, 6)
        XCTAssertEqual(manifest.partition.chunkLayers, 4)
        XCTAssertEqual(manifest.partition.featureLayers, [4, 11, 17, 23])
        XCTAssertEqual(manifest.partition.stateLayout, "prefix_patches | window_patches | special_tokens")
        XCTAssertEqual(manifest.functions.count, 15)
        let names = Set(manifest.functions.map(\.name))
        XCTAssertTrue(names.contains("frame_encoder"))
        XCTAssertTrue(names.contains("stream_chunk_0_prefill"))
        XCTAssertTrue(names.contains("stream_chunk_5_step"))
        XCTAssertTrue(names.contains("camera_head"))
        XCTAssertTrue(names.contains("depth_head"))
        XCTAssertTrue(manifest.assets.isEmpty)

        let encoder = try XCTUnwrap(manifest.functions.first { $0.name == "frame_encoder" })
        XCTAssertEqual(encoder.entrypoint, "main")
        XCTAssertEqual(encoder.asset, "frame_encoder.aimodel")
        XCTAssertEqual(encoder.inputs.count, 1)
        XCTAssertEqual(encoder.inputs[0].name, "images")
        XCTAssertEqual(encoder.inputs[0].dtype, "float16")
        XCTAssertEqual(encoder.inputs[0].shape, [.symbol("n"), .int(3), .int(144), .int(256)])
        XCTAssertEqual(encoder.inputs[0].shape[0].symbolValue, "n")
        XCTAssertNil(encoder.inputs[0].shape[0].intValue)
        XCTAssertEqual(encoder.outputs.count, 1)
        XCTAssertEqual(encoder.outputs[0].shape, [.symbol("n"), .int(144), .int(1024)])

        let prefill = try XCTUnwrap(manifest.functions.first { $0.name == "stream_chunk_0_prefill" })
        XCTAssertEqual(prefill.inputs.count, 5)
        XCTAssertEqual(prefill.inputs[1].shape, [.int(8), .int(149), .int(64)])
        XCTAssertEqual(prefill.inputs[1].dtype, "float32")
        XCTAssertEqual(prefill.states.count, 8)
        XCTAssertEqual(prefill.states[0].name, "k_l0")
        XCTAssertEqual(prefill.states[0].shape, [.int(16), .int(2432), .int(64)])
        XCTAssertEqual(prefill.states[0].dtype, "float16")

        // extra decoded as JSONValue.
        if case .object(let extra)? = manifest.extra {
            XCTAssertEqual(extra["pending"], .bool(true))
            XCTAssertEqual(extra["config"], .string("A"))
        } else {
            XCTFail("expected extra object")
        }

        // Round-trip encode/decode.
        let reencoded = try JSONEncoder().encode(manifest)
        XCTAssertEqual(try JSONDecoder().decode(ModelManifest.self, from: reencoded), manifest)

        // ShapeDim decodes both int and string, and unknown top-level keys are ignored.
        let dimInt = try JSONDecoder().decode(ShapeDim.self, from: Data("149".utf8))
        XCTAssertEqual(dimInt, .int(149))
        let dimSym = try JSONDecoder().decode(ShapeDim.self, from: Data("\"n\"".utf8))
        XCTAssertEqual(dimSym, .symbol("n"))
        XCTAssertEqual(dimSym.description, "n")
        XCTAssertEqual(dimInt.description, "149")
    }

    private func makeSampleBundle(at dir: URL) throws -> ModelManifest {
        var manifest = try decodeFixture("manifest_pending.json", as: ModelManifest.self)
        let f = dir.appendingPathComponent("frame_encoder.aimodel", isDirectory: true)
        try FileManager.default.createDirectory(at: f, withIntermediateDirectories: true)
        let payloadA = Data(repeating: 0x41, count: 128)
        let payloadB = Data(repeating: 0x42, count: 64)
        try payloadA.write(to: f.appendingPathComponent("model.bin"))
        try payloadB.write(to: f.appendingPathComponent("weights.bin"))
        let camAsset = dir.appendingPathComponent("camera_head.aimodel")
        let payloadC = Data(repeating: 0x43, count: 50)
        try payloadC.write(to: camAsset)
        let specials = try fixtureData("specials.bin")
        try specials.write(to: dir.appendingPathComponent("specials.bin"))
        manifest.assets = [
            AssetSpec(path: "frame_encoder.aimodel", bytes: 192, sha256: nil, function: "frame_encoder"),
            AssetSpec(path: "camera_head.aimodel", bytes: 50, sha256: nil, function: "camera_head"),
            AssetSpec(path: "specials.bin", bytes: 40_960, sha256: nil, function: nil),
        ]
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: dir.appendingPathComponent("manifest.json"))
        return manifest
    }

    func testModelBundleValidationAndDiscovery() throws {
        let root = try tempDirectory("models")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDir = root.appendingPathComponent("LingBotModels/fp16", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let manifest = try makeSampleBundle(at: modelDir)

        let bundle = try ModelBundle(directory: modelDir)
        XCTAssertEqual(bundle.directory, modelDir)
        XCTAssertEqual(bundle.precision, "fp16")
        XCTAssertEqual(bundle.manifest, manifest)

        let fn = try bundle.function(named: "frame_encoder")
        XCTAssertEqual(fn.asset, "frame_encoder.aimodel")
        XCTAssertEqual(try bundle.function(named: "depth_head").asset, "depth_head.aimodel")
        XCTAssertThrowsError(try bundle.function(named: "nope"))

        let assetURL = try bundle.assetURL(for: "frame_encoder")
        XCTAssertEqual(assetURL.lastPathComponent, "frame_encoder.aimodel")
        XCTAssertTrue(FileManager.default.fileExists(atPath: assetURL.path))
        XCTAssertEqual(try bundle.assetURL(for: "camera_head").lastPathComponent, "camera_head.aimodel")
        // Function whose asset file does not exist throws.
        XCTAssertThrowsError(try bundle.assetURL(for: "depth_head"))

        let report = try bundle.validate()
        XCTAssertTrue(report.ok)
        XCTAssertTrue(report.missingAssets.isEmpty)
        XCTAssertEqual(report.totalBytes, 192 + 50 + 40_960)
        XCTAssertTrue(report.warnings.isEmpty)

        // Deleting an asset makes validate report it.
        try FileManager.default.removeItem(at: modelDir.appendingPathComponent("specials.bin"))
        let badReport = try bundle.validate()
        XCTAssertFalse(badReport.ok)
        XCTAssertEqual(badReport.missingAssets, ["specials.bin"])
        XCTAssertEqual(badReport.totalBytes, 192 + 50)

        // Fresh init throws on missing assets.
        XCTAssertThrowsError(try ModelBundle(directory: modelDir)) { error in
            guard case ModelBundleError.missingAssets(let paths) = error else {
                return XCTFail("expected missingAssets, got \(error)")
            }
            XCTAssertEqual(paths, ["specials.bin"])
        }
        // Missing manifest.
        let emptyDir = root.appendingPathComponent("Empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        XCTAssertThrowsError(try ModelBundle(directory: emptyDir))
        // Unsupported schema version.
        let v2 = root.appendingPathComponent("V2")
        try FileManager.default.createDirectory(at: v2, withIntermediateDirectories: true)
        var m2 = manifest
        m2.schemaVersion = 2
        try JSONEncoder().encode(m2).write(to: v2.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try ModelBundle(directory: v2)) { error in
            guard case ModelBundleError.unsupportedSchemaVersion(2) = error else {
                return XCTFail("expected unsupportedSchemaVersion, got \(error)")
            }
        }

        // Size mismatch is only a warning, not missing.
        let mismatchRoot = root.appendingPathComponent("Mismatch", isDirectory: true)
        try FileManager.default.createDirectory(at: mismatchRoot, withIntermediateDirectories: true)
        var mm = try makeSampleBundle(at: mismatchRoot)
        mm.assets[0].bytes = 999
        try JSONEncoder().encode(mm).write(to: mismatchRoot.appendingPathComponent("manifest.json"))
        let mismatchBundle = try ModelBundle(directory: mismatchRoot)
        let mismatchReport = try mismatchBundle.validate()
        XCTAssertTrue(mismatchReport.ok)
        XCTAssertEqual(mismatchReport.warnings.count, 1)
        XCTAssertTrue(mismatchReport.warnings[0].contains("size mismatch"))

        // Path traversal is rejected.
        let escapeRoot = root.appendingPathComponent("Escape", isDirectory: true)
        try FileManager.default.createDirectory(at: escapeRoot, withIntermediateDirectories: true)
        var esc = manifest
        esc.assets = [AssetSpec(path: "../fp16/specials.bin", bytes: nil, sha256: nil, function: nil)]
        try JSONEncoder().encode(esc).write(to: escapeRoot.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try ModelBundle(directory: escapeRoot))

        // Discovery finds */manifest.json (skipping formline/aimodel/hidden dirs).
        let docs = root.appendingPathComponent("Documents", isDirectory: true)
        let bf16 = docs.appendingPathComponent("LingBotModels/bf16", isDirectory: true)
        try FileManager.default.createDirectory(at: bf16, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: bf16.appendingPathComponent("manifest.json"))
        let docsFp16 = docs.appendingPathComponent("LingBotModels/fp16", isDirectory: true)
        try FileManager.default.createDirectory(at: docsFp16, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: docsFp16.appendingPathComponent("manifest.json"))
        try FileManager.default.createDirectory(at: docs.appendingPathComponent("Fake.formline"),
                                                withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: docs.appendingPathComponent("Fake.formline/manifest.json"))
        try FileManager.default.createDirectory(at: docs.appendingPathComponent("Nested/inside.aimodel"),
                                                withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: docs.appendingPathComponent("Nested/inside.aimodel/manifest.json"))
        try FileManager.default.createDirectory(at: docs.appendingPathComponent(".hidden"),
                                                withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: docs.appendingPathComponent(".hidden/manifest.json"))
        XCTAssertEqual(ModelBundle.discover(in: docs).map(\.lastPathComponent), ["bf16", "fp16"])
        XCTAssertTrue(ModelBundle.discover(in: root.appendingPathComponent("DoesNotExist")).isEmpty)
    }

    struct SpecialsFixture: Decodable {
        let camera: [Float]
        let register: [Float]
        let patches: [Float]
        let n: Int
        let P: Int
        let tokens_start0: [Float]
        let tokens_start3: [Float]
        let tokens_n1_start0: [Float]
    }

    func testLingBotSpecialsAndFrameTokensMatchPython() throws {
        let fixture = try decodeFixture("specials_fixture.json", as: SpecialsFixture.self)
        let data = try fixtureData("specials.bin")
        XCTAssertEqual(data.count, LingBotSpecials.byteCount)
        XCTAssertEqual(data.count, 40_960)
        let specials = try LingBotSpecials(data: data)
        XCTAssertEqual(specials.camera.count, 2048)
        XCTAssertEqual(specials.register.count, 8192)
        XCTAssertLessThanOrEqual(maxAbsDiff(specials.camera, fixture.camera), 1e-7)
        XCTAssertLessThanOrEqual(maxAbsDiff(specials.register, fixture.register), 1e-7)

        // Load via URL / bundle directory / ModelBundle.
        let loaded = try LingBotSpecials(bundleDirectory: fixturesURL)
        XCTAssertEqual(loaded.camera, specials.camera)
        XCTAssertEqual(loaded.register, specials.register)
        XCTAssertEqual(try LingBotSpecials(contentsOf: fixturesURL.appendingPathComponent("specials.bin")).camera,
                       specials.camera)
        XCTAssertThrowsError(try LingBotSpecials(data: Data(repeating: 0, count: 100)))

        // Frame token assembly variants.
        let t0 = specials.frameTokens(patches: fixture.patches, n: fixture.n, start: 0)
        XCTAssertEqual(t0.count, fixture.tokens_start0.count)
        XCTAssertEqual(t0, fixture.tokens_start0)

        let t3 = specials.frameTokens(patches: fixture.patches, n: fixture.n, start: 3)
        XCTAssertEqual(t3.count, fixture.tokens_start3.count)
        XCTAssertEqual(t3, fixture.tokens_start3)

        let p = fixture.P
        let patches1 = Array(fixture.patches.prefix(p * 1024))
        let tn1 = specials.frameTokens(patches: patches1, n: 1, start: 0)
        XCTAssertEqual(tn1, fixture.tokens_n1_start0)

        // Row layout check: frame 0 start=0 uses camera variant 0, frame 1 uses variant 1.
        let T = p + 5
        XCTAssertEqual(Array(t0[0..<1024]), Array(specials.camera[0..<1024]))
        XCTAssertEqual(Array(t0[(T * 1024)..<(T * 1024 + 1024)]),
                       Array(specials.camera[1024..<2048]))
        XCTAssertEqual(Array(t0[1024..<(1024 + 4 * 1024)]),
                       Array(specials.register[0..<4096]))
        XCTAssertEqual(Array(t3[0..<1024]), Array(specials.camera[1024..<2048]))

        // Memberwise init round-trips through the binary representation.
        let rebuilt = LingBotSpecials(camera: specials.camera, register: specials.register)
        XCTAssertEqual(rebuilt.frameTokens(patches: fixture.patches, n: fixture.n, start: 0), t0)
    }
}
