// Kit-B: vertex color baking from posed RGB-D frames (Phase 2 contract).
// Pure Swift + Foundation only (Linux + iOS).
import Foundation

/// Projects every mesh vertex into the fusion frames, checks visibility against the frame's
/// depth map, and blends bilinearly sampled RGB colours weighted by facing angle, distance
/// and pixel confidence. Output colours are linearised-free sRGB values in 0...1 (byte/255).
public enum VertexColorBaker {
    /// Neutral fallback colour for vertices that are not visible in any coloured frame.
    public static let defaultColor: Vec3 = Vec3(0.72, 0.72, 0.72)

    public static func bake(mesh: TriMesh, frames: [FusionFrame], maxViewsPerVertex: Int = 4) -> TriMesh {
        let vertexCount = mesh.vertexCount
        guard vertexCount > 0, mesh.positions.count == vertexCount * 3 else { return mesh }

        // Only frames that actually carry RGB at the expected resolution can colour vertices.
        struct View {
            let frame: FusionFrame
            let inverse: Mat4
            let cameraPosition: Vec3
            let rgb: [UInt8]
        }
        var views: [View] = []
        views.reserveCapacity(frames.count)
        for frame in frames {
            let pixelCount = frame.width * frame.height
            guard let rgb = frame.rgb, rgb.count == pixelCount * 3, frame.width > 1, frame.height > 1,
                  frame.fx > 0, frame.fy > 0, frame.depth.count == pixelCount else { continue }
            views.append(View(frame: frame, inverse: frame.cameraToWorld.inverse,
                              cameraPosition: frame.cameraToWorld.translation, rgb: rgb))
        }
        // No coloured input at all: leave the mesh untouched (colors stays nil / unchanged).
        guard !views.isEmpty else { return mesh }

        let srcNormals: [Float]? = (mesh.normals?.count == vertexCount * 3) ? mesh.normals : nil
        let normals = srcNormals ?? MeshSmoothing.geometricNormals(positions: mesh.positions, indices: mesh.indices)
        let existingColors: [Float]? = (mesh.colors?.count == vertexCount * 3) ? mesh.colors : nil
        let maxViews = max(1, maxViewsPerVertex)

        var outColors = [Float](repeating: 0, count: vertexCount * 3)
        var candidates: [(weight: Float, r: Float, g: Float, b: Float)] = []
        candidates.reserveCapacity(views.count)

        let defaultRGB = VertexColorBaker.defaultColor

        for v in 0..<vertexCount {
            let o = v * 3
            let position = Vec3(mesh.positions[o], mesh.positions[o + 1], mesh.positions[o + 2])
            var normal = Vec3(normals[o], normals[o + 1], normals[o + 2])
            let nLen = vecLength(normal)
            if nLen > 1e-8 { normal = normal / nLen }

            candidates.removeAll(keepingCapacity: true)
            for view in views {
                let frame = view.frame
                let pc = view.inverse.transformPoint(position)
                let z = pc.z
                if z <= 1e-4 || !z.isFinite { continue }
                let invZ = 1 / z
                let u = frame.fx * pc.x * invZ + frame.cx
                let vf = frame.fy * pc.y * invZ + frame.cy
                guard u >= -0.5, u <= Float(frame.width) - 0.5, vf >= -0.5, vf <= Float(frame.height) - 0.5 else { continue }

                // Visibility against the frame's depth map (nearest pixel, tolerant to sensor noise).
                let ui = min(max(Int((u + 0.5).rounded(.down)), 0), frame.width - 1)
                let vi = min(max(Int((vf + 0.5).rounded(.down)), 0), frame.height - 1)
                let pixel = ui + vi * frame.width
                let depth = frame.depth[pixel]
                guard depth.isFinite, depth > 0 else { continue }
                let tolerance = max(0.02, 0.035 * depth)
                guard abs(depth - z) <= tolerance else { continue }

                // Facing term: reject back-facing samples for smooth/Lambertian blending.
                let toCamera = view.cameraPosition - position
                let toCameraLen = vecLength(toCamera)
                guard toCameraLen > 1e-8 else { continue }
                // Degenerate vertex normals fall back to the view direction (facing = 1).
                let facing: Float = nLen > 1e-8 ? vecDot(normal, toCamera / toCameraLen) : 1
                guard facing > 0.05 else { continue }

                var weight: Float = 1
                if let confidence = frame.confidence, confidence.count == frame.width * frame.height {
                    let c = confidence[pixel]
                    guard c.isFinite, c > 0 else { continue }
                    weight = c
                }
                // Prefer close, front-facing, confident views.
                weight *= facing * facing / max(z * z, 0.01)

                // Bilinear RGB sample (pixel centres at integer coordinates).
                let x0 = min(max(Int(u.rounded(.down)), 0), frame.width - 1)
                let y0 = min(max(Int(vf.rounded(.down)), 0), frame.height - 1)
                let x1 = min(x0 + 1, frame.width - 1)
                let y1 = min(y0 + 1, frame.height - 1)
                let tx = min(max(u - Float(x0), 0), 1)
                let ty = min(max(vf - Float(y0), 0), 1)
                let rgb = view.rgb
                let i00 = (x0 + y0 * frame.width) * 3
                let i10 = (x1 + y0 * frame.width) * 3
                let i01 = (x0 + y1 * frame.width) * 3
                let i11 = (x1 + y1 * frame.width) * 3
                let w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty
                let inv = 1.0 / 255.0
                let r = (Float(rgb[i00]) * w00 + Float(rgb[i10]) * w10 + Float(rgb[i01]) * w01 + Float(rgb[i11]) * w11) * Float(inv)
                let g = (Float(rgb[i00 + 1]) * w00 + Float(rgb[i10 + 1]) * w10 + Float(rgb[i01 + 1]) * w01 + Float(rgb[i11 + 1]) * w11) * Float(inv)
                let b = (Float(rgb[i00 + 2]) * w00 + Float(rgb[i10 + 2]) * w10 + Float(rgb[i01 + 2]) * w01 + Float(rgb[i11 + 2]) * w11) * Float(inv)
                candidates.append((weight, r, g, b))
            }

            if candidates.isEmpty {
                if let existing = existingColors {
                    outColors[o] = existing[o]; outColors[o + 1] = existing[o + 1]; outColors[o + 2] = existing[o + 2]
                } else {
                    outColors[o] = defaultRGB.x; outColors[o + 1] = defaultRGB.y; outColors[o + 2] = defaultRGB.z
                }
                continue
            }
            if candidates.count > maxViews {
                candidates.sort { $0.weight > $1.weight }
                candidates.removeLast(candidates.count - maxViews)
            }
            var sumW: Float = 0, sumR: Float = 0, sumG: Float = 0, sumB: Float = 0
            for c in candidates {
                sumW += c.weight
                sumR += c.r * c.weight
                sumG += c.g * c.weight
                sumB += c.b * c.weight
            }
            if sumW > 1e-12 {
                let invW = 1 / sumW
                outColors[o] = min(max(sumR * invW, 0), 1)
                outColors[o + 1] = min(max(sumG * invW, 0), 1)
                outColors[o + 2] = min(max(sumB * invW, 0), 1)
            } else {
                outColors[o] = defaultRGB.x; outColors[o + 1] = defaultRGB.y; outColors[o + 2] = defaultRGB.z
            }
        }

        var result = mesh
        result.colors = outColors
        return result
    }
}
