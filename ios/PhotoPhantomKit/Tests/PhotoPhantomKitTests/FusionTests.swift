import XCTest
import PhotoPhantomKit

final class FusionTests: XCTestCase {

    // MARK: - Synthetic scene helpers

    private func makePose(yaw: Float, pitch: Float, translation t: Vec3) -> Mat4 {
        let cy = Float(cos(Double(yaw))), sy = Float(sin(Double(yaw)))
        let cp = Float(cos(Double(pitch))), sp = Float(sin(Double(pitch)))
        // Ry(yaw) * Rx(pitch): camera looks along +z (OpenCV convention).
        let R: [Float] = [
            cy, sy * sp, sy * cp,
            0, cp, -sp,
            -sy, cy * sp, cy * cp,
        ]
        return Mat4(rotation: R, translation: t)
    }

    /// Depth frame looking at a fronto-parallel plane at world z = planeZ (exact ray/plane hit).
    private func planeFrame(pose: Mat4, planeZ: Float, fx: Float = 60, fy: Float = 60,
                            width: Int = 64, height: Int = 48,
                            confidence: [Float]? = nil, rgb: [UInt8]? = nil) -> FusionFrame {
        let cx = Float(width) * 0.5
        let cy = Float(height) * 0.5
        var depth = [Float](repeating: 0, count: width * height)
        let camPos = pose.translation
        for v in 0..<height {
            for u in 0..<width {
                let dirCam = Vec3((Float(u) - cx) / fx, (Float(v) - cy) / fy, 1)
                let dirWorld = pose.transformDirection(dirCam)
                if abs(dirWorld.z) > 1e-6 {
                    let t = (planeZ - camPos.z) / dirWorld.z
                    if t > 0 { depth[u + v * width] = t }
                }
            }
        }
        return FusionFrame(cameraToWorld: pose, fx: fx, fy: fy, cx: cx, cy: cy,
                           width: width, height: height, depth: depth,
                           confidence: confidence, rgb: rgb)
    }

    private func planePoses() -> [Mat4] {
        [
            makePose(yaw: 0, pitch: 0, translation: Vec3(0, 0, 0)),
            makePose(yaw: 0.12, pitch: 0.05, translation: Vec3(0.06, 0.02, -0.02)),
            makePose(yaw: -0.15, pitch: -0.04, translation: Vec3(-0.07, -0.01, 0.03)),
            makePose(yaw: 0.05, pitch: -0.08, translation: Vec3(0.02, -0.05, -0.05)),
        ]
    }

    private func fusePlane(voxelSize: Float = 0.025, maxGrid: Int = 224, carve: Bool = true,
                           target: Int? = nil, poses: [Mat4]? = nil, rgb: [UInt8]? = nil) throws -> TriMesh {
        var options = FusionOptions(voxelSize: voxelSize)
        if let target { options.decimateToTargetTriangles = target }
        let fusion = TSDFFusion(options: options)
        fusion.maxGridDimension = maxGrid
        fusion.carveFreeSpace = carve
        let frames = (poses ?? planePoses()).map { planeFrame(pose: $0, planeZ: 1.0, rgb: rgb) }
        return try fusion.fuse(frames: frames)
    }

    private func makeSphereField(n: Int, radius: Float = 1.0, voxel: Float = 0.1)
        -> (field: [Float], origin: Vec3, voxel: Float) {
        let half = Float(n - 1) * voxel * 0.5
        let origin = Vec3(-half, -half, -half)
        var field = [Float](repeating: 0, count: n * n * n)
        for k in 0..<n {
            for j in 0..<n {
                for i in 0..<n {
                    let p = origin + Vec3(Float(i), Float(j), Float(k)) * voxel
                    field[i + n * (j + n * k)] = vecLength(p) - radius
                }
            }
        }
        return (field, origin, voxel)
    }

    /// Unit square facing the camera at the origin: z = 1, normal (0, 0, -1), CCW toward -z.
    private func quadMesh(normals: [Float]? = [0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1],
                          colors: [Float]? = nil) -> TriMesh {
        let positions: [Float] = [
            -0.2, -0.2, 1,
            0.2, -0.2, 1,
            0.2, 0.2, 1,
            -0.2, 0.2, 1,
        ]
        return TriMesh(positions: positions, normals: normals, colors: colors, indices: [0, 2, 1, 0, 3, 2])
    }

    private func solidRGB(width: Int, height: Int, _ r: UInt8, _ g: UInt8, _ b: UInt8) -> [UInt8] {
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b
        }
        return rgb
    }

    private func assertFusionFailed(_ expression: @autoclosure () throws -> Any,
                                    file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try expression(), file: file, line: line) { error in
            guard case ReconstructionError.fusionFailed = error else {
                XCTFail("Expected ReconstructionError.fusionFailed, got \(error)", file: file, line: line)
                return
            }
        }
    }

    // MARK: - SurfaceNets

    func testSurfaceNetsSphere() throws {
        let n = 28
        let (field, origin, voxel) = makeSphereField(n: n, radius: 1.0, voxel: 0.1)
        let mesh = try SurfaceNets.extract(field: field, nx: n, ny: n, nz: n, origin: origin, voxelSize: voxel)

        XCTAssertGreaterThan(mesh.vertexCount, 400, "expected a sphere tessellation, got \(mesh.vertexCount) vertices")
        XCTAssertGreaterThan(mesh.triangleCount, 800)
        XCTAssertLessThan(mesh.vertexCount, 20000)
        XCTAssertEqual(mesh.indices.count, mesh.triangleCount * 3)
        XCTAssertEqual(mesh.normals?.count, mesh.vertexCount * 3)
        XCTAssertTrue(mesh.indices.allSatisfy { Int($0) < mesh.vertexCount })

        // Vertices lie on the analytic sphere and normals point outward.
        var radialErrorSum: Float = 0
        var maxRadialError: Float = 0
        var outwardDots: [Float] = []
        var offset = 0
        let normals = try XCTUnwrap(mesh.normals)
        for v in 0..<mesh.vertexCount {
            let o = v * 3
            let p = Vec3(mesh.positions[o], mesh.positions[o + 1], mesh.positions[o + 2])
            let r = vecLength(p)
            let err = abs(r - 1.0)
            radialErrorSum += err
            maxRadialError = max(maxRadialError, err)
            let n = Vec3(normals[o], normals[o + 1], normals[o + 2])
            XCTAssertEqual(vecLength(n), 1.0, accuracy: 1e-3, "normals must be unit length")
            let dot = vecDot(n, p / r)
            outwardDots.append(dot)
            offset += 3
        }
        XCTAssertLessThan(radialErrorSum / Float(mesh.vertexCount), 0.02, "mean radial error too large")
        XCTAssertLessThan(maxRadialError, 0.09, "vertex too far off the analytic sphere")
        let meanOutward = outwardDots.reduce(0, +) / Float(outwardDots.count)
        XCTAssertGreaterThan(meanOutward, 0.95, "normals should point outward on average")
        XCTAssertGreaterThan(outwardDots.filter { $0 > 0.9 }.count, Int(Double(outwardDots.count) * 0.95))

        // Closed, consistently oriented manifold: every directed edge appears once, with its reverse.
        var directed: [UInt64: Int] = [:]
        for t in stride(from: 0, to: mesh.indices.count, by: 3) {
            let a = UInt64(mesh.indices[t]), b = UInt64(mesh.indices[t + 1]), c = UInt64(mesh.indices[t + 2])
            for (p, q) in [(a, b), (b, c), (c, a)] {
                directed[(p << 32) | q, default: 0] += 1
            }
        }
        var boundaryOrInconsistent = 0
        var duplicated = 0
        for (key, count) in directed {
            let p = key >> 32, q = key & 0xFFFF_FFFF
            if count != 1 { duplicated += 1 }
            if (directed[(q << 32) | p] ?? 0) != 1 { boundaryOrInconsistent += 1 }
        }
        XCTAssertEqual(boundaryOrInconsistent, 0, "sphere mesh should be a closed, consistently oriented surface")
        XCTAssertEqual(duplicated, 0)
    }

    func testSurfaceNetsEmptyFieldReturnsEmptyMesh() throws {
        let n = 8
        let field = [Float](repeating: 1.5, count: n * n * n)
        let mesh = try SurfaceNets.extract(field: field, nx: n, ny: n, nz: n, origin: Vec3(-0.4, -0.4, -0.4), voxelSize: 0.1)
        XCTAssertEqual(mesh.vertexCount, 0)
        XCTAssertEqual(mesh.triangleCount, 0)
        XCTAssertEqual(mesh.indices.count, 0)
    }

    func testSurfaceNetsRejectsInvalidInput() {
        assertFusionFailed(try SurfaceNets.extract(field: [1, 2, 3, 4], nx: 2, ny: 2, nz: 2, origin: .zero, voxelSize: 0.1))
        assertFusionFailed(try SurfaceNets.extract(field: [1, 1, 1, 1, 1, 1, 1, 1], nx: 2, ny: 2, nz: 2, origin: .zero, voxelSize: 0))
        let withNaN: [Float] = [1, -1, 1, 1, Float.nan, 1, -1, 1]
        assertFusionFailed(try SurfaceNets.extract(field: withNaN, nx: 2, ny: 2, nz: 2, origin: .zero, voxelSize: 0.1))
    }

    func testSurfaceNetsPlaneOrientationFollowsFieldSign() throws {
        // Field increasing along +z: plane z = 0 (negative below, positive above) -> normals +z.
        let n = 12
        let voxel: Float = 0.1
        let origin = Vec3(-0.55, -0.55, -0.55)
        var field = [Float](repeating: 0, count: n * n * n)
        for k in 0..<n {
            for j in 0..<n {
                for i in 0..<n {
                    let z = origin.z + Float(k) * voxel
                    field[i + n * (j + n * k)] = z
                }
            }
        }
        let mesh = try SurfaceNets.extract(field: field, nx: n, ny: n, nz: n, origin: origin, voxelSize: voxel)
        XCTAssertGreaterThan(mesh.triangleCount, 50)
        let normals = try XCTUnwrap(mesh.normals)
        for v in 0..<mesh.vertexCount {
            let o = v * 3
            XCTAssertEqual(normals[o], 0, accuracy: 1e-3)
            XCTAssertEqual(normals[o + 1], 0, accuracy: 1e-3)
            XCTAssertEqual(normals[o + 2], 1, accuracy: 1e-3)
            XCTAssertEqual(mesh.positions[o + 2], 0, accuracy: 1e-3)
        }
        // Triangle winding agrees with the +z normals.
        for t in stride(from: 0, to: mesh.indices.count, by: 3) {
            let ia = Int(mesh.indices[t]) * 3, ib = Int(mesh.indices[t + 1]) * 3, ic = Int(mesh.indices[t + 2]) * 3
            let a = Vec3(mesh.positions[ia], mesh.positions[ia + 1], mesh.positions[ia + 2])
            let b = Vec3(mesh.positions[ib], mesh.positions[ib + 1], mesh.positions[ib + 2])
            let c = Vec3(mesh.positions[ic], mesh.positions[ic + 1], mesh.positions[ic + 2])
            let fn = vecCross(b - a, c - a)
            XCTAssertGreaterThan(fn.z, 0, "triangle winding should face +z")
        }
    }

    // MARK: - TSDF fusion

    func testTSDFFusionFrontoParallelPlane() throws {
        let mesh = try fusePlane(voxelSize: 0.025)
        XCTAssertGreaterThan(mesh.vertexCount, 200)
        XCTAssertGreaterThan(mesh.triangleCount, 300)
        XCTAssertEqual(mesh.indices.count, mesh.triangleCount * 3)
        let normals = try XCTUnwrap(mesh.normals)
        XCTAssertEqual(normals.count, mesh.vertexCount * 3)
        XCTAssertTrue(mesh.indices.allSatisfy { Int($0) < mesh.vertexCount })

        var zSum: Float = 0
        var absDevSum: Float = 0
        var maxDev: Float = 0
        var outwardCount = 0
        for v in 0..<mesh.vertexCount {
            let o = v * 3
            let z = mesh.positions[o + 2]
            let dev = abs(z - 1.0)
            zSum += z
            absDevSum += dev
            maxDev = max(maxDev, dev)
            // Surface is viewed from z < 1, so outward normals should point toward -z.
            XCTAssertEqual(normals[o], 0, accuracy: 0.15)
            XCTAssertEqual(normals[o + 1], 0, accuracy: 0.15)
            XCTAssertLessThan(normals[o + 2], -0.8)
            if normals[o + 2] < -0.9 { outwardCount += 1 }
        }
        let vc = Float(mesh.vertexCount)
        XCTAssertEqual(zSum / vc, 1.0, accuracy: 0.01, "mean surface z should sit on the plane")
        XCTAssertLessThan(absDevSum / vc, 0.02, "mean deviation from the plane too large")
        XCTAssertLessThan(maxDev, 0.05, "a vertex strayed too far from the plane")
        XCTAssertGreaterThan(outwardCount, Int(Double(mesh.vertexCount) * 0.9))
    }

    func testTSDFFusionWithoutCarvingStillReconstructsPlane() throws {
        let mesh = try fusePlane(voxelSize: 0.03, carve: false)
        XCTAssertGreaterThan(mesh.triangleCount, 200)
        var zSum: Float = 0
        for v in 0..<mesh.vertexCount { zSum += mesh.positions[v * 3 + 2] }
        XCTAssertEqual(zSum / Float(mesh.vertexCount), 1.0, accuracy: 0.02)
    }

    func testTSDFFusionCapsGridDimensions() throws {
        // 2 mm voxels over a ~1.3 m scene would need >600^3 voxels; the cap must coarsen instead.
        let mesh = try fusePlane(voxelSize: 0.002, maxGrid: 40)
        XCTAssertGreaterThan(mesh.vertexCount, 60)
        XCTAssertGreaterThan(mesh.triangleCount, 80)
        let normals = try XCTUnwrap(mesh.normals)
        var zSum: Float = 0
        for v in 0..<mesh.vertexCount {
            let o = v * 3
            XCTAssertLessThan(abs(mesh.positions[o + 2] - 1.0), 0.06, "coarsened voxel grid should still land near z=1")
            XCTAssertLessThan(normals[o + 2], -0.8)
            zSum += mesh.positions[o + 2]
        }
        XCTAssertEqual(zSum / Float(mesh.vertexCount), 1.0, accuracy: 0.03)
    }

    func testTSDFFusionDecimationOption() throws {
        let full = try fusePlane(voxelSize: 0.025)
        let target = max(full.triangleCount / 4, 20)
        let decimated = try fusePlane(voxelSize: 0.025, target: target)
        XCTAssertGreaterThan(decimated.triangleCount, 0)
        XCTAssertLessThanOrEqual(decimated.triangleCount, target)
        XCTAssertLessThan(decimated.vertexCount, full.vertexCount)
        XCTAssertEqual(decimated.normals?.count, decimated.vertexCount * 3)
        XCTAssertEqual(decimated.indices.count, decimated.triangleCount * 3)
        XCTAssertTrue(decimated.indices.allSatisfy { Int($0) < decimated.vertexCount })
        let normals = try XCTUnwrap(decimated.normals)
        for v in 0..<decimated.vertexCount {
            let o = v * 3
            let len = (normals[o] * normals[o] + normals[o + 1] * normals[o + 1] + normals[o + 2] * normals[o + 2]).squareRoot()
            XCTAssertEqual(len, 1.0, accuracy: 1e-2)
        }
    }

    func testTSDFFusionThrowsOnEmptyOrInvalidFrames() {
        assertFusionFailed(try TSDFFusion().fuse(frames: []))

        let pose = Mat4.identity
        // Empty depth map (all zeros): no valid samples.
        let emptyDepth = FusionFrame(cameraToWorld: pose, fx: 60, fy: 60, cx: 32, cy: 24, width: 64, height: 48,
                                     depth: [Float](repeating: 0, count: 64 * 48))
        assertFusionFailed(try TSDFFusion().fuse(frames: [emptyDepth]))

        // Depth buffer whose size does not match width * height.
        let badSize = FusionFrame(cameraToWorld: pose, fx: 60, fy: 60, cx: 32, cy: 24, width: 64, height: 48,
                                  depth: [Float](repeating: 1, count: 10))
        assertFusionFailed(try TSDFFusion().fuse(frames: [badSize]))

        // Confidence mismatch.
        let badConfidence = FusionFrame(cameraToWorld: pose, fx: 60, fy: 60, cx: 32, cy: 24, width: 64, height: 48,
                                        depth: [Float](repeating: 1, count: 64 * 48), confidence: [1, 2, 3])
        assertFusionFailed(try TSDFFusion().fuse(frames: [badConfidence]))

        // Bad voxel size.
        var options = FusionOptions()
        options.voxelSize = 0
        assertFusionFailed(try TSDFFusion(options: options).fuse(frames: [emptyDepth]))
    }

    func testTSDFFusionRespectsMinConfidenceAndDepthRange() throws {
        let lowConfidence = [Float](repeating: 0.1, count: 64 * 48)
        let frame = planeFrame(pose: Mat4.identity, planeZ: 1.0, confidence: lowConfidence)
        var options = FusionOptions(voxelSize: 0.03, minConfidence: 0.5, maxDepth: 10, minDepth: 0.05)
        options.minConfidence = 0.5
        assertFusionFailed(try TSDFFusion(options: options).fuse(frames: [frame]))

        // High enough confidence: fuses normally.
        let good = [Float](repeating: 2.0, count: 64 * 48)
        let goodFrame = planeFrame(pose: Mat4.identity, planeZ: 1.0, confidence: good)
        let mesh = try TSDFFusion(options: options).fuse(frames: [goodFrame])
        XCTAssertGreaterThan(mesh.triangleCount, 100)

        // Plane beyond maxDepth: rejected.
        var nearOptions = FusionOptions(voxelSize: 0.03)
        nearOptions.maxDepth = 0.5
        assertFusionFailed(try TSDFFusion(options: nearOptions).fuse(frames: [planeFrame(pose: Mat4.identity, planeZ: 1.0)]))
    }

    // MARK: - Smoothing / connectivity

    private func gridMesh(n: Int, jitter: Float) -> TriMesh {
        var seed: UInt32 = 0x1234_5678
        func nextRandom() -> Float {
            seed = seed &* 1664525 &+ 1013904223
            return Float(seed >> 8) / Float(1 << 24) - 0.5
        }
        var positions: [Float] = []
        positions.reserveCapacity(n * n * 3)
        for k in 0..<n {
            for i in 0..<n {
                let y = nextRandom() * 2 * jitter
                positions.append(Float(i) * 0.1)
                positions.append(y)
                positions.append(Float(k) * 0.1)
            }
        }
        var indices: [UInt32] = []
        for k in 0..<(n - 1) {
            for i in 0..<(n - 1) {
                let a = UInt32(i + k * n)
                let b = UInt32(i + 1 + k * n)
                let c = UInt32(i + 1 + (k + 1) * n)
                let d = UInt32(i + (k + 1) * n)
                indices.append(contentsOf: [a, b, c, a, c, d])
            }
        }
        return TriMesh(positions: positions, normals: nil, colors: nil, indices: indices)
    }

    /// Out-of-plane roughness of a sheet mesh: mean squared displacement from the y = 0 plane.
    /// The jittered grid lives in the xz plane, so this isolates the high-frequency normal noise
    /// that Taubin smoothing is meant to remove.
    private func heightRoughness(_ mesh: TriMesh) -> Float {
        let n = mesh.vertexCount
        guard n > 0 else { return 0 }
        var total: Float = 0
        for v in 0..<n {
            let y = mesh.positions[v * 3 + 1]
            total += y * y
        }
        return total / Float(n)
    }

    func testTaubinReducesRoughnessAndPreservesTopology() {
        var mesh = gridMesh(n: 14, jitter: 0.003)
        let before = mesh
        let roughBefore = heightRoughness(mesh)
        XCTAssertGreaterThan(roughBefore, 0)
        var yAbsBefore: Float = 0
        for v in 0..<mesh.vertexCount { yAbsBefore += abs(mesh.positions[v * 3 + 1]) }
        yAbsBefore /= Float(mesh.vertexCount)

        MeshSmoothing.taubin(&mesh, iterations: 8)

        let roughAfter = heightRoughness(mesh)
        XCTAssertEqual(mesh.vertexCount, before.vertexCount)
        XCTAssertEqual(mesh.triangleCount, before.triangleCount)
        XCTAssertEqual(mesh.indices, before.indices)
        XCTAssertLessThan(roughAfter, roughBefore * 0.25, "Taubin smoothing should remove most high-frequency jitter")
        var yAbsAfter: Float = 0
        for v in 0..<mesh.vertexCount { yAbsAfter += abs(mesh.positions[v * 3 + 1]) }
        yAbsAfter /= Float(mesh.vertexCount)
        XCTAssertLessThan(yAbsAfter, yAbsBefore * 0.5)
        XCTAssertTrue(mesh.positions.allSatisfy { $0.isFinite })

        // Zero iterations is a no-op.
        var untouched = before
        MeshSmoothing.taubin(&untouched, iterations: 0)
        XCTAssertEqual(untouched.positions, before.positions)

        // Normals, when present, are recomputed and stay unit length.
        var withNormals = before
        withNormals.normals = MeshSmoothing.geometricNormals(positions: before.positions, indices: before.indices)
        MeshSmoothing.taubin(&withNormals, iterations: 2)
        let normals = withNormals.normals ?? []
        XCTAssertEqual(normals.count, withNormals.vertexCount * 3)
        for v in 0..<withNormals.vertexCount {
            let o = v * 3
            let len = (normals[o] * normals[o] + normals[o + 1] * normals[o + 1] + normals[o + 2] * normals[o + 2]).squareRoot()
            XCTAssertEqual(len, 1.0, accuracy: 1e-3)
        }
    }

    func testLargestComponentRemovesDisconnectedPieces() throws {
        // Octahedron (6 vertices, 8 triangles) + detached far triangle + unreferenced vertex.
        let octa: [Float] = [
            1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1,
        ]
        let octaIndices: [UInt32] = [
            0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4,
            2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5,
        ]
        let stray: [Float] = [10, 10, 10, 10.5, 10, 10, 10, 10.5, 10]
        let unused: [Float] = [-20, -20, -20]
        let positions = octa + stray + unused
        var indices = octaIndices
        let base = UInt32(octa.count / 3)
        indices.append(contentsOf: [base, base + 1, base + 2])
        let normals = [Float](repeating: 0, count: (positions.count / 3) * 3)
        let colors = [Float](repeating: 0.5, count: (positions.count / 3) * 3)
        let combined = TriMesh(positions: positions, normals: normals, colors: colors, indices: indices)
        XCTAssertEqual(combined.vertexCount, 10)
        XCTAssertEqual(combined.triangleCount, 9)

        let cleaned = MeshSmoothing.largestComponent(combined)
        XCTAssertEqual(cleaned.vertexCount, 6)
        XCTAssertEqual(cleaned.triangleCount, 8)
        XCTAssertEqual(cleaned.normals?.count, 18)
        XCTAssertEqual(cleaned.colors?.count, 18)
        XCTAssertEqual(cleaned.indices, octaIndices)
        XCTAssertLessThan(cleaned.positions.map { abs($0) }.max() ?? 0, 1.01)

        // A larger second component wins instead (3x3 grid patch = 9 vertices, 8 triangles).
        var secondPositions = octa
        var indices2 = octaIndices
        for k in 0..<3 {
            for i in 0..<3 {
                secondPositions.append(contentsOf: [10 + Float(i) * 0.2, 10, 10 + Float(k) * 0.2])
            }
        }
        for k in 0..<2 {
            for i in 0..<2 {
                let a = base + UInt32(i + k * 3)
                let b = base + UInt32(i + 1 + k * 3)
                let c = base + UInt32(i + 1 + (k + 1) * 3)
                let d = base + UInt32(i + (k + 1) * 3)
                indices2.append(contentsOf: [a, b, c, a, c, d])
            }
        }
        let second = TriMesh(positions: secondPositions, normals: nil, colors: nil, indices: indices2)
        let pickedSecond = MeshSmoothing.largestComponent(second)
        XCTAssertEqual(pickedSecond.vertexCount, 9)
        XCTAssertEqual(pickedSecond.triangleCount, 8)
        XCTAssertGreaterThan(pickedSecond.positions.min() ?? 0, 9, "the detached 3x3 patch should be kept")

        // Empty mesh stays empty.
        XCTAssertEqual(MeshSmoothing.largestComponent(.empty).triangleCount, 0)
    }

    // MARK: - VertexColorBaker

    func testVertexColorBakerColorsQuadFromFrame() throws {
        let width = 80, height = 60
        let cx = Float(width) * 0.5, cy = Float(height) * 0.5
        let fx: Float = 50, fy: Float = 50
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for v in 0..<height {
            for u in 0..<width {
                let i = (u + v * width) * 3
                if u < 40 {
                    rgb[i] = 255; rgb[i + 1] = 0; rgb[i + 2] = 0
                } else {
                    rgb[i] = 0; rgb[i + 1] = 255; rgb[i + 2] = 0
                }
            }
        }
        let frame = FusionFrame(cameraToWorld: .identity, fx: fx, fy: fy, cx: cx, cy: cy,
                                width: width, height: height,
                                depth: [Float](repeating: 1.0, count: width * height),
                                confidence: [Float](repeating: 1.0, count: width * height),
                                rgb: rgb)
        let mesh = quadMesh()
        let baked = VertexColorBaker.bake(mesh: mesh, frames: [frame], maxViewsPerVertex: 4)
        let colors = try XCTUnwrap(baked.colors)
        XCTAssertEqual(colors.count, baked.vertexCount * 3)
        XCTAssertTrue(colors.allSatisfy { $0 >= 0 && $0 <= 1 })
        XCTAssertEqual(baked.positions, mesh.positions)
        XCTAssertEqual(baked.indices, mesh.indices)

        // Left vertices (x = -0.2) project to u = 30 (red); right vertices (x = 0.2) to u = 50 (green).
        // Vertex order: 0 = (-0.2,-0.2), 1 = (0.2,-0.2), 2 = (0.2,0.2), 3 = (-0.2,0.2).
        for v in [0, 3] {
            XCTAssertGreaterThan(colors[v * 3], 0.9, "left vertex should be red")
            XCTAssertLessThan(colors[v * 3 + 1], 0.1)
            XCTAssertLessThan(colors[v * 3 + 2], 0.1)
        }
        for v in [1, 2] {
            XCTAssertLessThan(colors[v * 3], 0.1)
            XCTAssertGreaterThan(colors[v * 3 + 1], 0.9, "right vertex should be green")
            XCTAssertLessThan(colors[v * 3 + 2], 0.1)
        }
    }

    func testVertexColorBakerWithoutRGBReturnsMeshUnchanged() {
        let mesh = quadMesh()
        let frame = FusionFrame(cameraToWorld: .identity, fx: 50, fy: 50, cx: 40, cy: 30,
                                width: 80, height: 60, depth: [Float](repeating: 1.0, count: 80 * 60))
        let baked = VertexColorBaker.bake(mesh: mesh, frames: [frame])
        XCTAssertNil(baked.colors)
        XCTAssertEqual(baked.positions, mesh.positions)
        XCTAssertEqual(baked.indices, mesh.indices)
    }

    func testVertexColorBakerRejectsOccludedAndBackFacingVertices() throws {
        let width = 80, height = 60
        let blue = solidRGB(width: width, height: height, 0, 0, 255)

        // Occluder in front of the quad (depth 0.6 vs vertex z = 1.0).
        let occluded = FusionFrame(cameraToWorld: .identity, fx: 50, fy: 50, cx: 40, cy: 30,
                                   width: width, height: height,
                                   depth: [Float](repeating: 0.6, count: width * height), rgb: blue)
        let occludedBake = VertexColorBaker.bake(mesh: quadMesh(), frames: [occluded])
        let occludedColors = try XCTUnwrap(occludedBake.colors)
        for i in stride(from: 0, to: occludedColors.count, by: 3) {
            XCTAssertLessThan(occludedColors[i + 2], 0.8, "occluded quad must not receive the occluder's blue")
            XCTAssertEqual(occludedColors[i], occludedColors[i + 1], accuracy: 1e-4)
            XCTAssertEqual(occludedColors[i + 2], occludedColors[i], accuracy: 1e-4)
        }

        // Back-facing normals (+z) should be rejected by the facing term.
        let visible = FusionFrame(cameraToWorld: .identity, fx: 50, fy: 50, cx: 40, cy: 30,
                                  width: width, height: height,
                                  depth: [Float](repeating: 1.0, count: width * height), rgb: blue)
        let backNormals: [Float] = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]
        let backBake = VertexColorBaker.bake(mesh: quadMesh(normals: backNormals), frames: [visible])
        let backColors = try XCTUnwrap(backBake.colors)
        for i in stride(from: 0, to: backColors.count, by: 3) {
            XCTAssertLessThan(backColors[i + 2], 0.8, "back-facing vertices must not be coloured")
        }

        // Front-facing quad with the same frame does receive the blue colour.
        let frontBake = VertexColorBaker.bake(mesh: quadMesh(), frames: [visible])
        let frontColors = try XCTUnwrap(frontBake.colors)
        for i in stride(from: 0, to: frontColors.count, by: 3) {
            XCTAssertGreaterThan(frontColors[i + 2], 0.9)
            XCTAssertLessThan(frontColors[i], 0.1)
        }
    }

    func testVertexColorBakerOnFusedPlane() throws {
        let width = 64, height = 48
        let red = solidRGB(width: width, height: height, 255, 0, 0)
        let mesh = try fusePlane(voxelSize: 0.03, rgb: red)
        XCTAssertGreaterThan(mesh.triangleCount, 100)
        let frames = planePoses().map { planeFrame(pose: $0, planeZ: 1.0, rgb: red) }
        let baked = VertexColorBaker.bake(mesh: mesh, frames: frames)
        let colors = try XCTUnwrap(baked.colors)
        XCTAssertEqual(colors.count, mesh.vertexCount * 3)
        var meanR: Float = 0, meanG: Float = 0, meanB: Float = 0
        for v in 0..<baked.vertexCount {
            let o = v * 3
            meanR += colors[o]; meanG += colors[o + 1]; meanB += colors[o + 2]
        }
        let vc = Float(baked.vertexCount)
        meanR /= vc; meanG /= vc; meanB /= vc
        XCTAssertGreaterThan(meanR, 0.85, "fused plane vertices should pick up the red texture")
        XCTAssertLessThan(meanG, 0.12)
        XCTAssertLessThan(meanB, 0.12)
    }

    // MARK: - GLB writer

    private func u32LE(_ bytes: [UInt8], _ offset: Int) -> UInt32 {
        UInt32(bytes[offset]) | (UInt32(bytes[offset + 1]) << 8) | (UInt32(bytes[offset + 2]) << 16) | (UInt32(bytes[offset + 3]) << 24)
    }

    private func floatLE(_ bytes: [UInt8], _ offset: Int) -> Float {
        Float(bitPattern: u32LE(bytes, offset))
    }

    func testGLBWriterProducesValidGLB() throws {
        let mesh = quadMesh(colors: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0])
        let data = try GLBWriter.data(for: mesh)
        let bytes = [UInt8](data)

        // Header: magic "glTF", version 2, total length.
        XCTAssertEqual(Array(bytes[0..<4]), [0x67, 0x6C, 0x54, 0x46])
        XCTAssertEqual(u32LE(bytes, 4), 2)
        XCTAssertEqual(Int(u32LE(bytes, 8)), bytes.count)
        XCTAssertGreaterThan(bytes.count, 20)

        // JSON chunk.
        let jsonLength = Int(u32LE(bytes, 12))
        XCTAssertEqual(jsonLength % 4, 0)
        XCTAssertEqual(u32LE(bytes, 16), 0x4E4F534A)
        let jsonData = Data(bytes[20..<(20 + jsonLength)])
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: jsonData) as? [String: Any])
        let asset = try XCTUnwrap(json["asset"] as? [String: Any])
        XCTAssertEqual(asset["version"] as? String, "2.0")
        XCTAssertEqual(json["scene"] as? Int, 0)

        let buffers = try XCTUnwrap(json["buffers"] as? [[String: Any]])
        XCTAssertEqual(buffers.count, 1)
        XCTAssertNil(buffers[0]["uri"], "GLB must embed its buffer, not reference an external URI")

        let meshes = try XCTUnwrap(json["meshes"] as? [[String: Any]])
        XCTAssertEqual(meshes.count, 1)
        let primitives = try XCTUnwrap(meshes[0]["primitives"] as? [[String: Any]])
        XCTAssertEqual(primitives.count, 1)
        let primitive = primitives[0]
        XCTAssertEqual(primitive["mode"] as? Int, 4, "primitive must be a triangle list")
        let attributes = try XCTUnwrap(primitive["attributes"] as? [String: Any])
        XCTAssertNotNil(attributes["POSITION"])
        XCTAssertNotNil(attributes["NORMAL"])
        XCTAssertNotNil(attributes["COLOR_0"])
        XCTAssertNotNil(primitive["material"])

        let materials = try XCTUnwrap(json["materials"] as? [[String: Any]])
        XCTAssertEqual(materials.count, 1)
        XCTAssertNotNil((materials[0]["extensions"] as? [String: Any])?["KHR_materials_unlit"])
        XCTAssertTrue((json["extensionsUsed"] as? [String] ?? []).contains("KHR_materials_unlit"))

        // BIN chunk.
        let binHeader = 20 + jsonLength
        let binLength = Int(u32LE(bytes, binHeader))
        XCTAssertEqual(binLength % 4, 0)
        XCTAssertEqual(u32LE(bytes, binHeader + 4), 0x004E4942)
        XCTAssertEqual(binHeader + 8 + binLength, bytes.count)
        let binStart = binHeader + 8
        let bufferViews = try XCTUnwrap(json["bufferViews"] as? [[String: Any]])
        let accessors = try XCTUnwrap(json["accessors"] as? [[String: Any]])
        XCTAssertEqual(accessors.count, 4)
        XCTAssertEqual(Int(u32LE(bytes, 8)), binStart + binLength)

        // POSITION accessor: float VEC3 with min/max matching the mesh.
        let posAccessorIndex = try XCTUnwrap(attributes["POSITION"] as? Int)
        let posAccessor = accessors[posAccessorIndex]
        XCTAssertEqual(posAccessor["componentType"] as? Int, 5126)
        XCTAssertEqual(posAccessor["type"] as? String, "VEC3")
        XCTAssertEqual(posAccessor["count"] as? Int, mesh.vertexCount)
        let posView = bufferViews[posAccessor["bufferView"] as? Int ?? 0]
        let posOffset = binStart + (posView["byteOffset"] as? Int ?? 0)
        XCTAssertEqual(posView["byteLength"] as? Int, mesh.vertexCount * 12)
        let minArray = try XCTUnwrap(posAccessor["min"] as? [Double])
        let maxArray = try XCTUnwrap(posAccessor["max"] as? [Double])
        XCTAssertEqual(minArray.count, 3)
        XCTAssertEqual(maxArray.count, 3)
        var expectedMin = [Float](repeating: .greatestFiniteMagnitude, count: 3)
        var expectedMax = [Float](repeating: -.greatestFiniteMagnitude, count: 3)
        for v in 0..<mesh.vertexCount {
            for k in 0..<3 {
                let value = floatLE(bytes, posOffset + (v * 3 + k) * 4)
                let expected = mesh.positions[v * 3 + k]
                XCTAssertEqual(value, expected, accuracy: 1e-6, "POSITION buffer must round-trip")
                expectedMin[k] = min(expectedMin[k], expected)
                expectedMax[k] = max(expectedMax[k], expected)
            }
        }
        for k in 0..<3 {
            XCTAssertEqual(Float(minArray[k]), expectedMin[k], accuracy: 1e-6)
            XCTAssertEqual(Float(maxArray[k]), expectedMax[k], accuracy: 1e-6)
        }

        // NORMAL and COLOR_0 round-trip.
        let normalAccessor = accessors[try XCTUnwrap(attributes["NORMAL"] as? Int)]
        XCTAssertEqual(normalAccessor["componentType"] as? Int, 5126)
        XCTAssertEqual(normalAccessor["type"] as? String, "VEC3")
        let normalView = bufferViews[normalAccessor["bufferView"] as? Int ?? 0]
        let normalOffset = binStart + (normalView["byteOffset"] as? Int ?? 0)
        for v in 0..<mesh.vertexCount {
            for k in 0..<3 {
                XCTAssertEqual(floatLE(bytes, normalOffset + (v * 3 + k) * 4), mesh.normals![v * 3 + k], accuracy: 1e-6)
            }
        }
        let colorAccessor = accessors[try XCTUnwrap(attributes["COLOR_0"] as? Int)]
        XCTAssertEqual(colorAccessor["componentType"] as? Int, 5126)
        XCTAssertEqual(colorAccessor["type"] as? String, "VEC3")
        let colorView = bufferViews[colorAccessor["bufferView"] as? Int ?? 0]
        let colorOffset = binStart + (colorView["byteOffset"] as? Int ?? 0)
        for v in 0..<mesh.vertexCount {
            for k in 0..<3 {
                XCTAssertEqual(floatLE(bytes, colorOffset + (v * 3 + k) * 4), mesh.colors![v * 3 + k], accuracy: 1e-6)
            }
        }

        // Indices: uint32 SCALAR, round-trip.
        let indexAccessor = accessors[try XCTUnwrap(primitive["indices"] as? Int)]
        XCTAssertEqual(indexAccessor["componentType"] as? Int, 5125)
        XCTAssertEqual(indexAccessor["type"] as? String, "SCALAR")
        XCTAssertEqual(indexAccessor["count"] as? Int, mesh.indices.count)
        let indexView = bufferViews[indexAccessor["bufferView"] as? Int ?? 0]
        XCTAssertEqual(indexView["target"] as? Int, 34963)
        let indexOffset = binStart + (indexView["byteOffset"] as? Int ?? 0)
        for i in 0..<mesh.indices.count {
            XCTAssertEqual(u32LE(bytes, indexOffset + i * 4), mesh.indices[i])
        }
        for v in bufferViews {
            XCTAssertEqual((v["byteOffset"] as? Int ?? 0) % 4, 0, "bufferView offsets must be 4-byte aligned")
            XCTAssertEqual((v["byteLength"] as? Int ?? 0) % 4, 0)
        }
    }

    func testGLBWriterWriteReadAndOptionalAttributes() throws {
        let mesh = quadMesh(colors: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("photophantom-test-\(UUID().uuidString).glb")
        defer { try? FileManager.default.removeItem(at: url) }
        try GLBWriter.write(mesh, to: url)
        let readBack = try Data(contentsOf: url)
        XCTAssertEqual(readBack, try GLBWriter.data(for: mesh))
        let bytes = [UInt8](readBack)
        XCTAssertEqual(Int(u32LE(bytes, 8)), bytes.count)

        // Mesh without normals/colors: only POSITION + indices accessors.
        var bare = mesh
        bare.normals = nil
        bare.colors = nil
        let bareData = try GLBWriter.data(for: bare)
        let bareBytes = [UInt8](bareData)
        let jsonLength = Int(u32LE(bareBytes, 12))
        let json = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(bareBytes[20..<(20 + jsonLength)])) as? [String: Any])
        let primitives = try XCTUnwrap((json["meshes"] as? [[String: Any]])?.first?["primitives"] as? [[String: Any]])
        let attributes = try XCTUnwrap(primitives[0]["attributes"] as? [String: Any])
        XCTAssertNotNil(attributes["POSITION"])
        XCTAssertNil(attributes["NORMAL"])
        XCTAssertNil(attributes["COLOR_0"])
        XCTAssertEqual((json["accessors"] as? [[String: Any]])?.count, 2)

        // Non-unit normals and out-of-range colours are sanitised for glTF validity.
        var messy = mesh
        messy.normals = [0, 0, -2, 0, 0, 3, 0, 0, 0, 0, 0, -10]
        messy.colors = [2, -1, 0.5, 0, 1, 0, 0, 0, 1, 1, 1, 0]
        let messyBytes = [UInt8](try GLBWriter.data(for: messy))
        let messyJsonLength = Int(u32LE(messyBytes, 12))
        let messyJson = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(messyBytes[20..<(20 + messyJsonLength)])) as? [String: Any])
        let messyAttrs = try XCTUnwrap((((messyJson["meshes"] as? [[String: Any]])?.first?["primitives"] as? [[String: Any]])?.first)?["attributes"] as? [String: Any])
        let messAccessors = try XCTUnwrap(messyJson["accessors"] as? [[String: Any]])
        let messViews = try XCTUnwrap(messyJson["bufferViews"] as? [[String: Any]])
        let messBinStart = 20 + messyJsonLength + 8
        let normalAcc = messAccessors[try XCTUnwrap(messyAttrs["NORMAL"] as? Int)]
        let normalOff = messBinStart + (messViews[normalAcc["bufferView"] as? Int ?? 0]["byteOffset"] as? Int ?? 0)
        XCTAssertEqual(floatLE(messyBytes, normalOff + 8), -1, accuracy: 1e-5)   // (0,0,-2) -> unit
        XCTAssertEqual(floatLE(messyBytes, normalOff + 20), 1, accuracy: 1e-5)   // (0,0,3) -> unit
        XCTAssertEqual(floatLE(messyBytes, normalOff + 32), -1, accuracy: 1e-5)  // zero -> geometric normal
        XCTAssertEqual(floatLE(messyBytes, normalOff + 44), -1, accuracy: 1e-5)  // (0,0,-10) -> unit
        let colorAcc = messAccessors[try XCTUnwrap(messyAttrs["COLOR_0"] as? Int)]
        let colorOff = messBinStart + (messViews[colorAcc["bufferView"] as? Int ?? 0]["byteOffset"] as? Int ?? 0)
        XCTAssertEqual(floatLE(messyBytes, colorOff), 1, accuracy: 1e-6)
        XCTAssertEqual(floatLE(messyBytes, colorOff + 4), 0, accuracy: 1e-6)
        XCTAssertEqual(floatLE(messyBytes, colorOff + 8), 0.5, accuracy: 1e-6)

        // Invalid meshes throw.
        assertFusionFailed(try GLBWriter.data(for: .empty))
        var badIndex = mesh
        badIndex.indices = [0, 1, 99]
        assertFusionFailed(try GLBWriter.data(for: badIndex))
        var badPosition = mesh
        badPosition.positions[0] = .nan
        assertFusionFailed(try GLBWriter.data(for: badPosition))
    }

    // MARK: - OBJ writer

    func testOBJWriterWritesVerticesNormalsAndFaces() throws {
        let mesh = quadMesh(colors: [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("photophantom-test-\(UUID().uuidString).obj")
        defer { try? FileManager.default.removeItem(at: url) }
        try OBJWriter.write(mesh, to: url)
        let text = try String(contentsOf: url, encoding: .utf8)

        var vertexLines: [[Substring]] = []
        var normalLines: [[Substring]] = []
        var faceLines: [[Substring]] = []
        var parsedFaces: [UInt32] = []
        var normalRefs: [Int] = []
        for rawLine in text.split(separator: "\n") {
            let parts = rawLine.split(separator: " ")
            guard let head = parts.first else { continue }
            switch head {
            case "v":
                XCTAssertEqual(parts.count, 4, "v lines must be x y z")
                vertexLines.append(Array(parts.dropFirst()))
            case "vn":
                XCTAssertEqual(parts.count, 4)
                normalLines.append(Array(parts.dropFirst()))
            case "f":
                XCTAssertEqual(parts.count, 4, "faces must be triangles")
                faceLines.append(Array(parts.dropFirst()))
                for ref in parts.dropFirst() {
                    let comps = ref.split(separator: "/", omittingEmptySubsequences: false)
                    XCTAssertEqual(comps.count, 3)
                    XCTAssertEqual(comps[0], comps[2], "v//vn form with matching indices")
                    let vi = Int(comps[0]) ?? -1
                    XCTAssertGreaterThanOrEqual(vi, 1, "OBJ indices are 1-based")
                    normalRefs.append(Int(comps[2]) ?? -1)
                    parsedFaces.append(UInt32(vi - 1))
                }
            default:
                break
            }
        }
        XCTAssertEqual(vertexLines.count, mesh.vertexCount)
        XCTAssertEqual(normalLines.count, mesh.vertexCount)
        XCTAssertEqual(faceLines.count, mesh.triangleCount)
        XCTAssertEqual(parsedFaces, mesh.indices)
        XCTAssertEqual(normalRefs.map { $0 - 1 }, mesh.indices.map { Int($0) })
        for v in 0..<mesh.vertexCount {
            for k in 0..<3 {
                let parsed = try XCTUnwrap(Float(String(vertexLines[v][k])))
                XCTAssertEqual(parsed, mesh.positions[v * 3 + k], accuracy: 1e-5)
                let parsedN = try XCTUnwrap(Float(String(normalLines[v][k])))
                XCTAssertEqual(parsedN, mesh.normals![v * 3 + k], accuracy: 1e-5)
            }
        }

        // Without normals: v + f lines only, 3 indices per face.
        var bare = mesh
        bare.normals = nil
        bare.colors = nil
        try OBJWriter.write(bare, to: url)
        let bareText = try String(contentsOf: url, encoding: .utf8)
        let bareLines = bareText.split(separator: "\n")
        XCTAssertEqual(bareLines.filter { $0.hasPrefix("v ") }.count, bare.vertexCount)
        XCTAssertEqual(bareLines.filter { $0.hasPrefix("vn ") }.count, 0)
        let fLines = bareLines.filter { $0.hasPrefix("f ") }
        XCTAssertEqual(fLines.count, bare.triangleCount)
        for line in fLines {
            XCTAssertEqual(line.split(separator: " ").count, 4)
        }

        assertFusionFailed(try OBJWriter.write(.empty, to: url))
    }
}
