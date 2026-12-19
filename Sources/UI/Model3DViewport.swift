import SwiftUI
import SceneKit
import QuickLook

/// Loads the HD photo-textured model.usdz (with fallback to vertex-color PLY) for 360° SceneKit inspection.
final class ModelSceneLoader {
    struct LoadedModel {
        let node: SCNNode
        let minBounds: SIMD3<Float>
        let maxBounds: SIMD3<Float>
        let center: SIMD3<Float>
        let extent: Float
    }

    static func load(usdzURL: URL, plyURL: URL) -> LoadedModel? {
        if let usdzScene = try? SCNScene(url: usdzURL, options: nil) {
            let container = SCNNode()
            for child in usdzScene.rootNode.childNodes {
                container.addChildNode(child)
            }
            // Preserve Apple Photogrammetry PBR materials; neutralize white emission burnout on Lambert meshes
            container.enumerateChildNodes { node, _ in
                guard let geom = node.geometry else { return }
                for mat in geom.materials {
                    if mat.lightingModel == .physicallyBased {
                        mat.emission.contents = UIColor.black
                    } else {
                        mat.lightingModel = .lambert
                        mat.emission.contents = UIColor.black
                        mat.specular.contents = UIColor.black
                    }
                    mat.isDoubleSided = true
                }
            }
            let (bMin, bMax) = container.boundingBox
            let mn = SIMD3<Float>(bMin.x, bMin.y, bMin.z)
            let mx = SIMD3<Float>(bMax.x, bMax.y, bMax.z)
            let span = mx - mn
            let maxSpan = max(0.05, max(span.x, max(span.y, span.z)))
            if mn.x.isFinite && mx.x.isFinite && maxSpan > 0.05 {
                let center = (mn + mx) * 0.5
                return LoadedModel(node: container, minBounds: mn, maxBounds: mx, center: center, extent: maxSpan)
            }
        }
        return loadPLY(plyURL: plyURL)
    }

    static func loadPLY(plyURL: URL) -> LoadedModel? {
        guard let text = try? String(contentsOf: plyURL, encoding: .utf8) else { return nil }
        let lines = text.components(separatedBy: .newlines)

        var vertexCount = 0
        var faceCount = 0
        var headerEndIdx = 0
        for (idx, line) in lines.enumerated() {
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("element vertex ") {
                vertexCount = Int(t.replacingOccurrences(of: "element vertex ", with: "")) ?? 0
            } else if t.hasPrefix("element face ") {
                faceCount = Int(t.replacingOccurrences(of: "element face ", with: "")) ?? 0
            } else if t == "end_header" {
                headerEndIdx = idx + 1
                break
            }
        }
        guard vertexCount > 0 && faceCount > 0 && headerEndIdx + vertexCount <= lines.count else { return nil }

        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD4<Float>] = []
        positions.reserveCapacity(vertexCount)
        normals.reserveCapacity(vertexCount)
        colors.reserveCapacity(vertexCount)

        var mn = SIMD3<Float>(1e9, 1e9, 1e9)
        var mx = SIMD3<Float>(-1e9, -1e9, -1e9)

        for i in 0..<vertexCount {
            let parts = lines[headerEndIdx + i].split(separator: " ", omittingEmptySubsequences: true)
            guard parts.count >= 9,
                  let x = Float(parts[0]), let y = Float(parts[1]), let z = Float(parts[2]),
                  let nx = Float(parts[3]), let ny = Float(parts[4]), let nz = Float(parts[5]),
                  let r = Float(parts[6]), let g = Float(parts[7]), let b = Float(parts[8])
            else { continue }
            let p = SIMD3<Float>(x, y, z)
            positions.append(p)
            normals.append(SIMD3<Float>(nx, ny, nz))
            colors.append(SIMD4<Float>(r / 255.0, g / 255.0, b / 255.0, 1.0))
            mn = simd_min(mn, p)
            mx = simd_max(mx, p)
        }

        var indices: [UInt32] = []
        indices.reserveCapacity(faceCount * 3)
        let faceStart = headerEndIdx + vertexCount
        for f in 0..<faceCount where faceStart + f < lines.count {
            let parts = lines[faceStart + f].split(separator: " ", omittingEmptySubsequences: true)
            guard parts.count >= 4,
                  let i0 = UInt32(parts[1]), let i1 = UInt32(parts[2]), let i2 = UInt32(parts[3])
            else { continue }
            indices.append(i0); indices.append(i1); indices.append(i2)
        }
        guard !indices.isEmpty else { return nil }

        let vCount = positions.count
        let posSrc = SCNGeometrySource(
            data: positions.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .vertex, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let normSrc = SCNGeometrySource(
            data: normals.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .normal, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD3<Float>>.stride
        )
        let colSrc = SCNGeometrySource(
            data: colors.withUnsafeBufferPointer { Data(buffer: $0) },
            semantic: .color, vectorCount: vCount, usesFloatComponents: true,
            componentsPerVector: 4, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<SIMD4<Float>>.stride
        )
        let element = SCNGeometryElement(
            data: indices.withUnsafeBufferPointer { Data(buffer: $0) },
            primitiveType: .triangles, primitiveCount: indices.count / 3,
            bytesPerIndex: MemoryLayout<UInt32>.size
        )

        let geom = SCNGeometry(sources: [posSrc, normSrc, colSrc], elements: [element])
        let mat = SCNMaterial()
        mat.lightingModel = .lambert
        mat.diffuse.contents = UIColor.white
        mat.emission.contents = UIColor.black
        mat.specular.contents = UIColor.black
        mat.isDoubleSided = true
        geom.materials = [mat]

        let center = (mn + mx) * 0.5
        let size = mx - mn
        let maxSpan = max(0.05, max(size.x, max(size.y, size.z)))
        return LoadedModel(
            node: SCNNode(geometry: geom),
            minBounds: mn,
            maxBounds: mx,
            center: center,
            extent: maxSpan
        )
    }
}

struct QuickLookARSheet: UIViewControllerRepresentable {
    let url: URL

    func makeCoordinator() -> Coordinator { Coordinator(url: url) }

    func makeUIViewController(context: Context) -> UINavigationController {
        let controller = QLPreviewController()
        controller.dataSource = context.coordinator
        return UINavigationController(rootViewController: controller)
    }

    func updateUIViewController(_ uiViewController: UINavigationController, context: Context) {}

    final class Coordinator: NSObject, QLPreviewControllerDataSource {
        let url: URL
        init(url: URL) { self.url = url }
        func numberOfPreviewItems(in controller: QLPreviewController) -> Int { 1 }
        func previewController(_ controller: QLPreviewController, previewItemAt index: Int) -> QLPreviewItem {
            url as NSURL
        }
    }
}

struct SceneKitModelRepresentable: UIViewRepresentable {
    let usdzURL: URL
    let plyURL: URL
    let mode: ScanMode
    let floorPlan: CADFloorPlan?
    let darkTheme: Bool
    let topDownMode: Bool
    let showCameraPath: Bool

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.allowsCameraControl = true
        view.defaultCameraController.interactionMode = .orbitTurntable
        view.defaultCameraController.inertiaEnabled = true
        view.antialiasingMode = .multisampling4X
        view.rendersContinuously = false

        let scene = SCNScene()
        view.scene = scene
        context.coordinator.buildScene(
            view: view,
            usdzURL: usdzURL,
            plyURL: plyURL,
            mode: mode,
            floorPlan: floorPlan,
            darkTheme: darkTheme,
            topDown: topDownMode,
            showPath: showCameraPath
        )
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        context.coordinator.updateDisplay(view: view, darkTheme: darkTheme, topDown: topDownMode, showPath: showCameraPath)
    }

    final class Coordinator {
        private var modelExtent: Float = 1.0
        private var modelHeight: Float = 0.5
        private var pathNode: SCNNode?
        private var gridNode: SCNNode?
        private var cameraNode: SCNNode?
        private var lastTopDown: Bool?

        func buildScene(
            view: SCNView,
            usdzURL: URL,
            plyURL: URL,
            mode: ScanMode,
            floorPlan: CADFloorPlan?,
            darkTheme: Bool,
            topDown: Bool,
            showPath: Bool
        ) {
            guard let scene = view.scene else { return }
            scene.rootNode.childNodes.forEach { $0.removeFromParentNode() }

            let amb = SCNNode()
            amb.light = SCNLight()
            amb.light?.type = .ambient
            amb.light?.intensity = 650
            amb.light?.color = UIColor.white
            scene.rootNode.addChildNode(amb)

            scene.lightingEnvironment.contents = UIColor(white: 0.92, alpha: 1.0)
            scene.lightingEnvironment.intensity = 1.25

            let dir = SCNNode()
            dir.light = SCNLight()
            dir.light?.type = .directional
            dir.light?.intensity = 550
            dir.eulerAngles = SCNVector3(-Float.pi / 3, Float.pi / 4, 0)
            scene.rootNode.addChildNode(dir)

            if let loaded = ModelSceneLoader.load(usdzURL: usdzURL, plyURL: plyURL) {
                modelExtent = loaded.extent
                modelHeight = max(0.05, loaded.maxBounds.y - loaded.minBounds.y)
                let container = SCNNode()
                loaded.node.position = SCNVector3(-loaded.center.x, -loaded.minBounds.y, -loaded.center.z)
                container.addChildNode(loaded.node)
                scene.rootNode.addChildNode(container)

                if mode == .room, let plan = floorPlan, plan.path.count >= 2 {
                    let pNode = buildTrajectoryNode(
                        path: plan.path,
                        offset: SIMD3(-loaded.center.x, -loaded.minBounds.y + 0.04, -loaded.center.z)
                    )
                    pathNode = pNode
                    scene.rootNode.addChildNode(pNode)
                }

                let step: Float = (mode == .object) ? 0.10 : 1.0
                let span = max(mode == .object ? 0.8 : 4.0, loaded.extent * 1.6)
                let gNode = buildMetricGrid(extent: span, step: step, dark: darkTheme)
                gridNode = gNode
                scene.rootNode.addChildNode(gNode)
            }

            let cam = SCNNode()
            cam.camera = SCNCamera()
            cam.camera?.zNear = 0.02
            cam.camera?.zFar = 100.0
            scene.rootNode.addChildNode(cam)
            cameraNode = cam
            view.pointOfView = cam

            updateDisplay(view: view, darkTheme: darkTheme, topDown: topDown, showPath: showPath)
        }

        func updateDisplay(view: SCNView, darkTheme: Bool, topDown: Bool, showPath: Bool) {
            view.backgroundColor = darkTheme
                ? UIColor(red: 17 / 255, green: 18 / 255, blue: 20 / 255, alpha: 1.0)
                : UIColor(red: 246 / 255, green: 244 / 255, blue: 239 / 255, alpha: 1.0)
            pathNode?.isHidden = !showPath
            gridNode?.geometry?.firstMaterial?.diffuse.contents = darkTheme
                ? UIColor.white.withAlphaComponent(0.14)
                : UIColor.black.withAlphaComponent(0.10)

            if lastTopDown != topDown, let cam = cameraNode {
                lastTopDown = topDown
                let d = max(0.32, modelExtent * 1.45)
                if topDown {
                    cam.position = SCNVector3(0, d * 1.20, 0.01)
                    cam.look(at: SCNVector3(0, modelHeight * 0.4, 0))
                } else {
                    cam.position = SCNVector3(d * 0.78, max(d * 0.65, modelHeight * 0.85), d * 0.90)
                    cam.look(at: SCNVector3(0, modelHeight * 0.42, 0))
                }
            }
        }

        private func buildTrajectoryNode(path: [TrajectoryPoint], offset: SIMD3<Float>) -> SCNNode {
            let parent = SCNNode()
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = UIColor(red: 1.0, green: 0.42, blue: 0.56, alpha: 0.95)

            for i in 0..<(path.count - 1) {
                let a = SIMD3<Float>(path[i].worldX, path[i].worldY, path[i].worldZ) + offset
                let b = SIMD3<Float>(path[i + 1].worldX, path[i + 1].worldY, path[i + 1].worldZ) + offset
                let diff = b - a
                let len = simd_length(diff)
                guard len > 0.01 else { continue }
                let cyl = SCNCylinder(radius: 0.022, height: CGFloat(len))
                cyl.materials = [mat]
                let seg = SCNNode(geometry: cyl)
                seg.position = SCNVector3((a.x + b.x) * 0.5, (a.y + b.y) * 0.5, (a.z + b.z) * 0.5)
                seg.look(at: SCNVector3(b.x, b.y, b.z), up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 1, 0))
                parent.addChildNode(seg)
            }
            return parent
        }

        private func buildMetricGrid(extent: Float, step: Float, dark: Bool) -> SCNNode {
            let count = Int(ceil((extent * 0.5) / step))
            let half = Float(count) * step
            var verts: [SIMD3<Float>] = []
            var indices: [Int32] = []
            for i in -count...count {
                let f = Float(i) * step
                let base0 = Int32(verts.count)
                verts.append(SIMD3<Float>(f, -0.002, -half)); verts.append(SIMD3<Float>(f, -0.002, half))
                indices.append(base0); indices.append(base0 + 1)
                let base1 = Int32(verts.count)
                verts.append(SIMD3<Float>(-half, -0.002, f)); verts.append(SIMD3<Float>(half, -0.002, f))
                indices.append(base1); indices.append(base1 + 1)
            }
            let src = SCNGeometrySource(vertices: verts.map { SCNVector3($0.x, $0.y, $0.z) })
            let elem = SCNGeometryElement(indices: indices, primitiveType: .line)
            let geom = SCNGeometry(sources: [src], elements: [elem])
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = dark ? UIColor.white.withAlphaComponent(0.14) : UIColor.black.withAlphaComponent(0.10)
            geom.materials = [mat]
            return SCNNode(geometry: geom)
        }
    }
}

/// Interactive Studio 3D Model tab displaying HD photo-textured USDZ in true metric scale.
struct Model3DViewport: View {
    let record: ScanRecord
    let store: ScanStore
    let floorPlan: CADFloorPlan?
    let darkTheme: Bool

    @State private var topDownMode = false
    @State private var showCameraPath: Bool
    @State private var showQuickLook = false

    init(record: ScanRecord, store: ScanStore, floorPlan: CADFloorPlan?, darkTheme: Bool) {
        self.record = record
        self.store = store
        self.floorPlan = floorPlan
        self.darkTheme = darkTheme
        _showCameraPath = State(initialValue: record.mode == .room)
    }

    var body: some View {
        ZStack {
            SceneKitModelRepresentable(
                usdzURL: store.fileURL(scanID: record.id, filename: record.usdzFilename),
                plyURL: store.fileURL(scanID: record.id, filename: record.plyFilename),
                mode: record.mode,
                floorPlan: floorPlan,
                darkTheme: darkTheme,
                topDownMode: topDownMode,
                showCameraPath: showCameraPath
            )
            .ignoresSafeArea(edges: .bottom)

            VStack {
                Spacer()
                HStack(alignment: .bottom) {
                    HStack(spacing: 10) {
                        if record.mode == .object {
                            Label(
                                String(format: "%.1f × %.1f × %.1f cm",
                                       record.widthMeters * 100,
                                       record.depthMeters * 100,
                                       record.heightMeters * 100),
                                systemImage: "cube.fill"
                            )
                        } else {
                            Label(String(format: "%.2f m", record.widthMeters), systemImage: "arrow.left.and.right")
                            Label(String(format: "%.2f m", record.depthMeters), systemImage: "arrow.up.and.down")
                            Label(String(format: "%.1f m²", record.areaSqMeters), systemImage: "square.dashed")
                        }
                    }
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(darkTheme ? .white : WeScanTheme.cadWallDark)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(darkTheme ? WeScanTheme.cardDark.opacity(0.88) : Color.white.opacity(0.92))
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .stroke(darkTheme ? WeScanTheme.borderDark : Color.black.opacity(0.08), lineWidth: 1)
                            )
                    )

                    Spacer()

                    HStack(spacing: 8) {
                        Button {
                            topDownMode.toggle()
                        } label: {
                            Image(systemName: topDownMode ? "view.3d" : "square.tophalf.filled")
                                .font(.system(size: 15, weight: .semibold))
                                .foregroundColor(topDownMode ? .white : (darkTheme ? .white : WeScanTheme.cadWallDark))
                                .frame(width: 44, height: 44)
                                .background(
                                    topDownMode
                                        ? WeScanTheme.signalRed
                                        : (darkTheme ? Color(white: 0.14, opacity: 0.9) : Color.white.opacity(0.92)),
                                    in: Circle()
                                )
                                .overlay(
                                    Circle().stroke(darkTheme ? Color.white.opacity(0.2) : Color.black.opacity(0.14), lineWidth: 0.75)
                                )
                        }
                        .accessibilityLabel(topDownMode ? "Switch to 3D perspective" : "Switch to top-down view")

                        if record.mode == .room {
                            Button {
                                showCameraPath.toggle()
                            } label: {
                                Image(systemName: "point.topleft.down.curvedto.point.bottomright.up")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundColor(showCameraPath ? .white : (darkTheme ? .white : WeScanTheme.cadWallDark))
                                    .frame(width: 44, height: 44)
                                    .background(
                                        showCameraPath
                                            ? WeScanTheme.ink
                                            : (darkTheme ? Color(white: 0.14, opacity: 0.9) : Color.white.opacity(0.92)),
                                        in: Circle()
                                    )
                                    .overlay(
                                        Circle().stroke(darkTheme ? Color.white.opacity(0.2) : Color.black.opacity(0.14), lineWidth: 0.75)
                                    )
                            }
                            .accessibilityLabel(showCameraPath ? "Hide camera path" : "Show camera path")
                        }

                        Button {
                            showQuickLook = true
                        } label: {
                            HStack(spacing: 5) {
                                Image(systemName: "arkit")
                                Text("AR")
                            }
                            .font(.subheadline.weight(.semibold))
                            .foregroundColor(.white)
                            .padding(.horizontal, 14)
                            .frame(minHeight: 44)
                            .background(WeScanTheme.signalRed, in: Capsule())
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 18)
            }
        }
        .sheet(isPresented: $showQuickLook) {
            QuickLookARSheet(url: store.fileURL(scanID: record.id, filename: record.usdzFilename))
        }
    }
}
