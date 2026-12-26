// Kit-B: binary glTF 2.0 (.glb) writer (Phase 2 contract).
// Pure Swift + Foundation only (Linux + iOS). Self-contained: single embedded BIN chunk,
// no external URIs. Emits POSITION, optional NORMAL, optional COLOR_0 (float VEC3) and
// uint32 indices, with an unlit vertex-colour material (KHR_materials_unlit).
import Foundation

public enum GLBWriter {
    public static func data(for mesh: TriMesh) throws -> Data {
        let vertexCount = mesh.vertexCount
        let indexCount = mesh.indices.count
        guard vertexCount > 0, mesh.positions.count == vertexCount * 3 else {
            throw ReconstructionError.fusionFailed("GLBWriter: mesh has no positions")
        }
        guard indexCount >= 3, indexCount % 3 == 0 else {
            throw ReconstructionError.fusionFailed("GLBWriter: mesh indices must contain at least one triangle")
        }
        for p in mesh.positions where !p.isFinite {
            throw ReconstructionError.fusionFailed("GLBWriter: non-finite vertex position")
        }
        for i in mesh.indices where Int(i) >= vertexCount {
            throw ReconstructionError.fusionFailed("GLBWriter: index \(i) out of range for \(vertexCount) vertices")
        }

        let hasNormals: Bool = {
            guard let n = mesh.normals, n.count == vertexCount * 3 else { return false }
            return n.allSatisfy { $0.isFinite }
        }()
        let hasColors: Bool = {
            guard let c = mesh.colors, c.count == vertexCount * 3 else { return false }
            return c.allSatisfy { $0.isFinite }
        }()
        // glTF validators require unit-length normals and COLOR_0 values in 0...1.
        let normalsToWrite: [Float]? = hasNormals ? sanitizedNormals(mesh.normals!, vertexCount: vertexCount,
                                                                    positions: mesh.positions, indices: mesh.indices) : nil
        let colorsToWrite: [Float]? = hasColors ? mesh.colors!.map { min(max($0, 0), 1) } : nil

        // POSITION bounds (required by the glTF spec).
        var pMin = Vec3(repeating: Float.greatestFiniteMagnitude)
        var pMax = Vec3(repeating: -Float.greatestFiniteMagnitude)
        for v in 0..<vertexCount {
            let o = v * 3
            let x = mesh.positions[o], y = mesh.positions[o + 1], z = mesh.positions[o + 2]
            pMin.x = min(pMin.x, x); pMin.y = min(pMin.y, y); pMin.z = min(pMin.z, z)
            pMax.x = max(pMax.x, x); pMax.y = max(pMax.y, y); pMax.z = max(pMax.z, z)
        }

        // --- Binary payload layout (all elements 4-byte aligned) -------------------
        let posLength = vertexCount * 12
        let normLength = hasNormals ? vertexCount * 12 : 0
        let colorLength = hasColors ? vertexCount * 12 : 0
        let indexLength = indexCount * 4
        let posOffset = 0
        let normOffset = posOffset + posLength
        let colorOffset = normOffset + normLength
        let indexOffset = colorOffset + colorLength
        let binLength = indexOffset + indexLength

        var bin = Data()
        bin.reserveCapacity(binLength)
        appendFloats(mesh.positions, to: &bin)
        if hasNormals, let normals = normalsToWrite {
            appendFloats(normals, to: &bin)
        }
        if hasColors, let colors = colorsToWrite {
            appendFloats(colors, to: &bin)
        }
        appendUInt32s(mesh.indices, to: &bin)
        precondition(bin.count == binLength, "GLBWriter: binary layout mismatch")

        // --- JSON ------------------------------------------------------------------
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []
        var attributes: [String: Any] = [:]

        bufferViews.append([
            "buffer": 0,
            "byteOffset": posOffset,
            "byteLength": posLength,
            "target": 34962,
        ])
        accessors.append([
            "bufferView": 0,
            "byteOffset": 0,
            "componentType": 5126,
            "count": vertexCount,
            "type": "VEC3",
            "min": [Double(pMin.x), Double(pMin.y), Double(pMin.z)],
            "max": [Double(pMax.x), Double(pMax.y), Double(pMax.z)],
        ])
        attributes["POSITION"] = 0

        var nextAccessor = 1
        if hasNormals {
            let viewIndex = bufferViews.count
            bufferViews.append([
                "buffer": 0,
                "byteOffset": normOffset,
                "byteLength": normLength,
                "target": 34962,
            ])
            accessors.append([
                "bufferView": viewIndex,
                "byteOffset": 0,
                "componentType": 5126,
                "count": vertexCount,
                "type": "VEC3",
            ])
            attributes["NORMAL"] = nextAccessor
            nextAccessor += 1
        }
        if hasColors {
            let viewIndex = bufferViews.count
            bufferViews.append([
                "buffer": 0,
                "byteOffset": colorOffset,
                "byteLength": colorLength,
                "target": 34962,
            ])
            accessors.append([
                "bufferView": viewIndex,
                "byteOffset": 0,
                "componentType": 5126,
                "count": vertexCount,
                "type": "VEC3",
            ])
            attributes["COLOR_0"] = nextAccessor
            nextAccessor += 1
        }
        let indexView = bufferViews.count
        bufferViews.append([
            "buffer": 0,
            "byteOffset": indexOffset,
            "byteLength": indexLength,
            "target": 34963,
        ])
        let indexAccessor = nextAccessor
        accessors.append([
            "bufferView": indexView,
            "byteOffset": 0,
            "componentType": 5125,
            "count": indexCount,
            "type": "SCALAR",
        ])

        let primitive: [String: Any] = [
            "attributes": attributes,
            "indices": indexAccessor,
            "material": 0,
            "mode": 4,
        ]
        let baseColor: [Double] = hasColors ? [1, 1, 1, 1] : [0.78, 0.78, 0.78, 1]
        let material: [String: Any] = [
            "name": "PhotoPhantomUnlit",
            "pbrMetallicRoughness": [
                "baseColorFactor": baseColor,
                "metallicFactor": 0,
                "roughnessFactor": 1,
            ],
            "doubleSided": true,
            "extensions": ["KHR_materials_unlit": [String: Any]()],
        ]
        let json: [String: Any] = [
            "asset": [
                "version": "2.0",
                "generator": "PhotoPhantomKit GLBWriter",
            ],
            "extensionsUsed": ["KHR_materials_unlit"],
            "scene": 0,
            "scenes": [["name": "PhotoPhantomScene", "nodes": [0]]],
            "nodes": [["name": "PhotoPhantomMesh", "mesh": 0]],
            "meshes": [[
                "name": "PhotoPhantomMesh",
                "primitives": [primitive],
            ]],
            "materials": [material],
            "accessors": accessors,
            "bufferViews": bufferViews,
            "buffers": [["byteLength": binLength]],
        ]

        var jsonData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        while jsonData.count % 4 != 0 { jsonData.append(0x20) } // space padding per GLB spec
        while bin.count % 4 != 0 { bin.append(0x00) }          // zero padding per GLB spec

        // --- GLB container ---------------------------------------------------------
        let totalLength = 12 + 8 + jsonData.count + 8 + bin.count
        var glb = Data()
        glb.reserveCapacity(totalLength)
        glb.append(contentsOf: [0x67, 0x6C, 0x54, 0x46]) // "glTF"
        appendUInt32(2, to: &glb)                        // version
        appendUInt32(UInt32(totalLength), to: &glb)
        appendUInt32(UInt32(jsonData.count), to: &glb)
        appendUInt32(0x4E4F534A, to: &glb)               // "JSON"
        glb.append(jsonData)
        appendUInt32(UInt32(bin.count), to: &glb)
        appendUInt32(0x004E4942, to: &glb)               // "BIN\0"
        glb.append(bin)
        precondition(glb.count == totalLength, "GLBWriter: container length mismatch")
        return glb
    }

    public static func write(_ mesh: TriMesh, to url: URL) throws {
        let data = try data(for: mesh)
        try data.write(to: url, options: .atomic)
    }

    // MARK: - Vertex attribute sanitising

    private static func sanitizedNormals(_ normals: [Float], vertexCount: Int,
                                         positions: [Float], indices: [UInt32]) -> [Float] {
        var out = [Float](repeating: 0, count: vertexCount * 3)
        var fallback: [Float]? = nil
        for v in 0..<vertexCount {
            let o = v * 3
            let n = Vec3(normals[o], normals[o + 1], normals[o + 2])
            let len = vecLength(n)
            if len > 1e-8 {
                out[o] = n.x / len; out[o + 1] = n.y / len; out[o + 2] = n.z / len
            } else {
                if fallback == nil {
                    fallback = MeshSmoothing.geometricNormals(positions: positions, indices: indices)
                }
                let f = fallback!
                out[o] = f[o]; out[o + 1] = f[o + 1]; out[o + 2] = f[o + 2]
            }
        }
        return out
    }

    // MARK: - Little-endian helpers

    private static func appendUInt32(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32s(_ values: [UInt32], to data: inout Data) {
        if values.isEmpty { return }
        let le = values.map { $0.littleEndian }
        le.withUnsafeBufferPointer { buffer in
            let raw = UnsafeRawBufferPointer(start: UnsafeRawPointer(buffer.baseAddress!), count: buffer.count * 4)
            data.append(contentsOf: raw)
        }
    }

    private static func appendFloats(_ values: [Float], to data: inout Data) {
        if values.isEmpty { return }
        var le = [UInt32](repeating: 0, count: values.count)
        for i in 0..<values.count { le[i] = values[i].bitPattern.littleEndian }
        le.withUnsafeBufferPointer { buffer in
            let raw = UnsafeRawBufferPointer(start: UnsafeRawPointer(buffer.baseAddress!), count: buffer.count * 4)
            data.append(contentsOf: raw)
        }
    }
}
