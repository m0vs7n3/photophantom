import Foundation
import SceneKit

@main
struct USDZMetrics {
    static func main() {
        guard CommandLine.arguments.count >= 2 else {
            fputs("Usage: usdz_metrics <model.usdz>\n", stderr)
            exit(1)
        }
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        guard let scene = try? SCNScene(url: url, options: nil) else {
            print("{}")
            exit(0)
        }
        let root = scene.rootNode
        let (bMin, bMax) = root.boundingBox
        var triCount = 0
        root.enumerateChildNodes { node, _ in
            guard let geom = node.geometry else { return }
            for elem in geom.elements where elem.primitiveType == .triangles {
                triCount += elem.primitiveCount
            }
        }
        let dx = max(0.0, Float(bMax.x - bMin.x))
        let dy = max(0.0, Float(bMax.y - bMin.y))
        let dz = max(0.0, Float(bMax.z - bMin.z))
        let dict: [String: Any] = [
            "widthMeters": dx,
            "depthMeters": dz,
            "heightMeters": dy,
            "triangleCount": triCount
        ]
        if let data = try? JSONSerialization.data(withJSONObject: dict),
           let s = String(data: data, encoding: .utf8) {
            print(s)
        }
    }
}
