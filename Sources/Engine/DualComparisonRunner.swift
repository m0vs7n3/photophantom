import Foundation
import CoreGraphics
import ImageIO
import simd

/// Reconstructs any saved scan from its persisted keyframes.json + raw_XX.jpg images
/// under either Normal (DA2 Metric + MVS) or AI-Assisted (MoGe-2 ViT-S Normal + Metal MVS)
/// for apples-to-apples A/B comparison inside the Compare tab.
enum DualComparisonRunner {
    static func reconstructCounterpart(
        from source: ScanRecord,
        targetProfile: PipelineProfile,
        store: ScanStore,
        progressHandler: ((String, Double) -> Void)? = nil
    ) throws -> ScanRecord {
        let t0 = CFAbsoluteTimeGetCurrent()
        let srcDir = store.scanDirectory(for: source.id)
        let kfURL = srcDir.appendingPathComponent("keyframes.json")
        let kfData = try Data(contentsOf: kfURL)
        let entries = try JSONDecoder().decode([KeyframePoseEntry].self, from: kfData)
        guard entries.count >= 2 else {
            throw NSError(domain: "PhotoPhantom.Compare", code: -1, userInfo: [
                NSLocalizedDescriptionKey: "Need at least 2 saved keyframes to run A/B comparison."
            ])
        }

        let newID = UUID().uuidString
        let dstDir = store.scanDirectory(for: newID)
        try FileManager.default.createDirectory(at: dstDir, withIntermediateDirectories: true)

        // Copy keyframes.json and raw/display photos into the counterpart scan directory
        try? FileManager.default.copyItem(at: kfURL, to: dstDir.appendingPathComponent("keyframes.json"))

        progressHandler?("Loading \(targetProfile.depthModelDisplayName)...", 0.08)
        let depthEngine = try DepthEngine(profile: targetProfile)
        let mvsW = MVSMetalEngine.mvsWidth
        let mvsH = MVSMetalEngine.mvsHeight

        var mvsInputs: [MVSKeyframeInput] = []
        var capturedKeyframes: [CapturedKeyframe] = []
        var trajectoryWorld: [SIMD3<Float>] = []

        for (i, entry) in entries.enumerated() {
            let inferredRaw = entry.rawPhotoFilename
                ?? entry.filename.replacingOccurrences(of: "photo_", with: "raw_")
            let rawSrcURL = srcDir.appendingPathComponent(inferredRaw)
            let dispSrcURL = srcDir.appendingPathComponent(entry.filename)

            let readURL = FileManager.default.fileExists(atPath: rawSrcURL.path) ? rawSrcURL : dispSrcURL
            guard let imgSrc = CGImageSourceCreateWithURL(readURL as CFURL, nil),
                  let cgImg = CGImageSourceCreateImageAtIndex(imgSrc, 0, nil) else { continue }

            // Copy photos into counterpart directory so USDZ & CAD pins are self-contained
            let rawDstURL = dstDir.appendingPathComponent(inferredRaw)
            let dispDstURL = dstDir.appendingPathComponent(entry.filename)
            if FileManager.default.fileExists(atPath: rawSrcURL.path) {
                try? FileManager.default.copyItem(at: rawSrcURL, to: rawDstURL)
            }
            if FileManager.default.fileExists(atPath: dispSrcURL.path) {
                try? FileManager.default.copyItem(at: dispSrcURL, to: dispDstURL)
            }

            let pair = try depthEngine.estimateMVSInputFromRawCGImage(cgImg)
            let m = entry.cameraTransform
            let tf = simd_float4x4(columns: (
                SIMD4<Float>(m[0], m[1], m[2], m[3]),
                SIMD4<Float>(m[4], m[5], m[6], m[7]),
                SIMD4<Float>(m[8], m[9], m[10], m[11]),
                SIMD4<Float>(m[12], m[13], m[14], m[15])
            ))
            let km = entry.intrinsics
            let intr = simd_float3x3(columns: (
                SIMD3<Float>(km[0], km[1], km[2]),
                SIMD3<Float>(km[3], km[4], km[5]),
                SIMD3<Float>(km[6], km[7], km[8])
            ))

            var previewRGB = [UInt8](repeating: 0, count: mvsW * mvsH * 3)
            for p in 0..<(mvsW * mvsH) {
                previewRGB[p * 3 + 0] = pair.rgba[p * 4 + 0]
                previewRGB[p * 3 + 1] = pair.rgba[p * 4 + 1]
                previewRGB[p * 3 + 2] = pair.rgba[p * 4 + 2]
            }

            mvsInputs.append(MVSKeyframeInput(
                rgba: pair.rgba,
                neuralMetricDepth: pair.depthMeters,
                cameraTransform: tf,
                intrinsics: intr,
                rawWidth: entry.rawWidth,
                rawHeight: entry.rawHeight
            ))
            capturedKeyframes.append(CapturedKeyframe(
                id: UUID().uuidString,
                label: "Waypoint \(i + 1)",
                imageFilename: entry.filename,
                rawPhotoFilename: inferredRaw,
                timestamp: Double(i),
                cameraTransform: tf,
                intrinsics: intr,
                rawWidth: entry.rawWidth,
                rawHeight: entry.rawHeight,
                previewWidth: mvsW,
                previewHeight: mvsH,
                previewRGB: previewRGB,
                orientationRaw: UInt32(entry.orientationRaw ?? 0)
            ))
            trajectoryWorld.append(SIMD3<Float>(tf.columns.3.x, tf.columns.3.y, tf.columns.3.z))

            let pct = 0.10 + 0.25 * Double(i + 1) / Double(entries.count)
            progressHandler?("Inferring \(targetProfile.displayName) depth (\(i + 1)/\(entries.count))...", pct)
        }

        guard mvsInputs.count >= 2 else {
            throw NSError(domain: "PhotoPhantom.Compare", code: -2, userInfo: [
                NSLocalizedDescriptionKey: "Failed loading raw keyframes from scan."
            ])
        }

        var focusCenter: SIMD3<Float>? = nil
        if source.mode == .object {
            var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
            for inp in mvsInputs {
                let d = min(1.3, max(0.35, inp.neuralMetricDepth[(mvsH / 2) * mvsW + (mvsW / 2)]))
                let wp = inp.cameraTransform * SIMD4<Float>(0, 0, -d, 1)
                xs.append(wp.x); ys.append(wp.y); zs.append(wp.z)
            }
            xs.sort(); ys.sort(); zs.sort()
            focusCenter = SIMD3<Float>(xs[xs.count / 2], ys[ys.count / 2], zs[zs.count / 2])
        }

        var usedMoGe3 = false
        if targetProfile == .aiAssisted, let refiner = try? MoGe3PriorPass() {
            progressHandler?("Running MoGe-3 ViT-L HQ prior pass...", 0.36)
            refiner.refine(inputs: &mvsInputs, keyframes: capturedKeyframes, outputDirectory: srcDir) { done, total in
                let pct = 0.36 + 0.08 * Double(done) / Double(max(total, 1))
                progressHandler?("MoGe-3 ViT-L depth pass (\(done)/\(total))...", pct)
            }
            usedMoGe3 = true
        }

        let tuning: AITuningProfile? = (targetProfile == .aiAssisted)
            ? AITuningProfile.defaultProfile(for: source.mode)
            : nil

        progressHandler?("Running Metal GPU Multi-View Stereo...", 0.45)
        let mvsEngine = try MVSMetalEngine()
        let fused = mvsEngine.computeFusedDepths(
            keyframes: mvsInputs,
            mode: source.mode,
            focusCenter: focusCenter,
            tuning: tuning
        )

        var totalMVS = 0
        for f in fused { totalMVS += f.mvsVerifiedCount }
        let mvsPct = Float(totalMVS) / Float(max(1, fused.count * mvsW * mvsH)) * 100.0

        let hdVolume = TSDFVolume(mode: source.mode)
        let radius = source.mode.objectFocusRadius ?? 0.55
        for k in 0..<fused.count {
            let f = fused[k]
            let inp = mvsInputs[k]
            _ = hdVolume.integrate(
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
                focusRadius: radius
            )
        }

        let snapStrength: Float = (source.mode == .object) ? 0.0 : (tuning?.planarSnapStrength ?? 0.72)
        let meshOut = MeshPostProcessor.processAndExport(
            volume: hdVolume,
            keyframes: capturedKeyframes,
            mode: source.mode,
            planarSnapStrength: snapStrength,
            outputDirectory: dstDir
        ) { msg, pct in
            progressHandler?(msg, 0.55 + 0.35 * pct)
        }

        let cadOut = CADFloorPlanGenerator.generate(
            mesh: meshOut.mesh,
            keyframes: capturedKeyframes,
            trajectoryWorld: trajectoryWorld,
            mode: source.mode,
            outputDirectory: dstDir
        )

        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let baseTitle = source.name
            .replacingOccurrences(of: " (Normal)", with: "")
            .replacingOccurrences(of: " (AI-Assisted)", with: "")
        let newRecord = ScanRecord(
            id: newID,
            name: "\(baseTitle) (\(targetProfile.displayName))",
            mode: source.mode,
            createdAt: Date(),
            durationSeconds: source.durationSeconds,
            widthMeters: cadOut.floorPlan.widthMeters,
            depthMeters: cadOut.floorPlan.depthMeters,
            heightMeters: cadOut.heightMeters,
            areaSqMeters: cadOut.floorPlan.areaSqMeters,
            triangleCount: meshOut.mesh.triangleCount,
            photoCount: capturedKeyframes.count,
            isStudioHD: false,
            engineLabel: targetProfile == .aiAssisted
                ? (usedMoGe3 ? "MoGe-3 + Metal MVS" : "MoGe-2 + Metal MVS")
                : "Normal · DA2 + MVS",
            plyFilename: meshOut.plyFilename,
            objFilename: meshOut.objFilename,
            usdzFilename: meshOut.usdzFilename,
            floorPlanJSONFilename: cadOut.floorPlanJSONFilename,
            svgFilename: cadOut.svgFilename,
            dxfFilename: cadOut.dxfFilename,
            thumbnailFilename: cadOut.thumbnailFilename,
            pipelineProfile: targetProfile,
            depthModelName: targetProfile == .aiAssisted && usedMoGe3
                ? "MoGe-3 ViT-L Normal + MVS"
                : depthEngine.activeModelName,
            aiTunerSummary: (targetProfile == .aiAssisted && source.mode == .room) ? "Snap \(Int((tuning?.planarSnapStrength ?? 0.72) * 100))%" : nil,
            processingSeconds: elapsed,
            mvsCoveragePercent: mvsPct,
            wallCount: cadOut.floorPlan.walls.count,
            pairedComparisonID: source.id
        )

        store.save(newRecord)
        store.linkPair(firstID: source.id, secondID: newID)
        return newRecord
    }
}
