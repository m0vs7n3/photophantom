// Kit-B: Wavefront OBJ writer (Phase 2 contract).
// Pure Swift + Foundation only (Linux + iOS). Writes v/vn/f with 1-based indices.
import Foundation

public enum OBJWriter {
    public static func write(_ mesh: TriMesh, to url: URL) throws {
        let vertexCount = mesh.vertexCount
        let indexCount = mesh.indices.count
        guard vertexCount > 0, mesh.positions.count == vertexCount * 3 else {
            throw ReconstructionError.fusionFailed("OBJWriter: mesh has no positions")
        }
        guard indexCount >= 3, indexCount % 3 == 0 else {
            throw ReconstructionError.fusionFailed("OBJWriter: mesh indices must contain at least one triangle")
        }
        for p in mesh.positions where !p.isFinite {
            throw ReconstructionError.fusionFailed("OBJWriter: non-finite vertex position")
        }
        for i in mesh.indices where Int(i) >= vertexCount {
            throw ReconstructionError.fusionFailed("OBJWriter: index \(i) out of range for \(vertexCount) vertices")
        }

        let hasNormals: Bool = {
            guard let n = mesh.normals, n.count == vertexCount * 3 else { return false }
            return n.allSatisfy { $0.isFinite }
        }()

        var lines: [String] = []
        lines.reserveCapacity(vertexCount * (hasNormals ? 2 : 1) + indexCount / 3 + 4)
        lines.append("# PhotoPhantom mesh export (metres, Y-up, triangle list)")
        lines.append("o PhotoPhantomMesh")

        if let colors = mesh.colors, colors.count == vertexCount * 3 {
            // Vertex colours are not part of core OBJ; record them as comments for consumers that want them.
            lines.append("# vertex_colors R G B (0..1), one line per vertex in order")
            for v in 0..<vertexCount {
                let o = v * 3
                lines.append(String(format: "# vc %d %.4f %.4f %.4f", v + 1, colors[o], colors[o + 1], colors[o + 2]))
            }
        }

        for v in 0..<vertexCount {
            let o = v * 3
            lines.append(String(format: "v %.6f %.6f %.6f", mesh.positions[o], mesh.positions[o + 1], mesh.positions[o + 2]))
        }
        if hasNormals, let normals = mesh.normals {
            for v in 0..<vertexCount {
                let o = v * 3
                lines.append(String(format: "vn %.6f %.6f %.6f", normals[o], normals[o + 1], normals[o + 2]))
            }
        }
        var t = 0
        while t + 2 < indexCount {
            let a = Int(mesh.indices[t]) + 1
            let b = Int(mesh.indices[t + 1]) + 1
            let c = Int(mesh.indices[t + 2]) + 1
            t += 3
            if hasNormals {
                lines.append("f \(a)//\(a) \(b)//\(b) \(c)//\(c)")
            } else {
                lines.append("f \(a) \(b) \(c)")
            }
        }
        let text = lines.joined(separator: "\n") + "\n"
        guard let data = text.data(using: .utf8) else {
            throw ReconstructionError.fusionFailed("OBJWriter: failed to encode UTF-8")
        }
        try data.write(to: url, options: .atomic)
    }
}
