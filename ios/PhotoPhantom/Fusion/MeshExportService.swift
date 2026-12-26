// PhotoPhantom app target (iOS 27): exports a fused TriMesh to USDZ for QuickLook preview/sharing.
// This file lives in the app target only (it imports ModelIO and is never compiled on Linux or
// imported by PhotoPhantomKit).
import Foundation
import ModelIO
import PhotoPhantomKit

/// Creates a USDZ file from a `TriMesh` using Model I/O (`MDLMesh` -> `MDLAsset.export`).
public enum MeshExportService {
    public enum ExportError: LocalizedError {
        case emptyMesh
        case invalidGeometry(String)
        case unsupportedFormat(String)
        case exportFailed(String)

        public var errorDescription: String? {
            switch self {
            case .emptyMesh:
                return "The mesh has no exportable triangles."
            case .invalidGeometry(let detail):
                return "The mesh contains invalid geometry: \(detail)"
            case .unsupportedFormat(let ext):
                return "This device cannot export Model I/O assets with extension '.\(ext)'."
            case .exportFailed(let detail):
                return "USDZ export failed: \(detail)"
            }
        }
    }

    public static func exportUSDZ(mesh: TriMesh, to url: URL) throws {
        let vertexCount = mesh.vertexCount
        let indexCount = mesh.indices.count
        guard vertexCount > 0, mesh.positions.count == vertexCount * 3, indexCount >= 3, indexCount % 3 == 0 else {
            throw ExportError.emptyMesh
        }
        for value in mesh.positions where !value.isFinite {
            throw ExportError.invalidGeometry("Non-finite vertex position.")
        }
        for index in mesh.indices where Int(index) >= vertexCount {
            throw ExportError.invalidGeometry("Index \(index) is out of range for \(vertexCount) vertices.")
        }

        // Use stored normals/colors when they are complete, otherwise derive neutral ones.
        let normals: [Float] = {
            if let existing = mesh.normals, existing.count == vertexCount * 3, existing.allSatisfy({ $0.isFinite }) {
                return existing
            }
            return MeshSmoothing.geometricNormals(positions: mesh.positions, indices: mesh.indices)
        }()
        let colors: [Float] = {
            if let existing = mesh.colors, existing.count == vertexCount * 3, existing.allSatisfy({ $0.isFinite }) {
                return existing
            }
            return [Float](repeating: 0.72, count: vertexCount * 3)
        }()

        // Interleaved vertex buffer: float3 position, float3 normal, float3 color = 36 bytes per vertex.
        let stride = MemoryLayout<Float>.size * 9
        var vertexData = Data()
        vertexData.reserveCapacity(vertexCount * stride)
        for v in 0..<vertexCount {
            let o = v * 3
            appendFloat(mesh.positions[o], to: &vertexData)
            appendFloat(mesh.positions[o + 1], to: &vertexData)
            appendFloat(mesh.positions[o + 2], to: &vertexData)
            appendFloat(normals[o], to: &vertexData)
            appendFloat(normals[o + 1], to: &vertexData)
            appendFloat(normals[o + 2], to: &vertexData)
            appendFloat(min(max(colors[o], 0), 1), to: &vertexData)
            appendFloat(min(max(colors[o + 1], 0), 1), to: &vertexData)
            appendFloat(min(max(colors[o + 2], 0), 1), to: &vertexData)
        }

        var indexData = Data()
        indexData.reserveCapacity(indexCount * MemoryLayout<UInt32>.size)
        for index in mesh.indices {
            appendUInt32(index, to: &indexData)
        }

        let descriptor = MDLVertexDescriptor()
        descriptor.attributes = NSMutableArray(array: [
            MDLVertexAttribute(name: MDLVertexAttributePosition, format: .float3, offset: 0, bufferIndex: 0),
            MDLVertexAttribute(name: MDLVertexAttributeNormal, format: .float3, offset: 12, bufferIndex: 0),
            MDLVertexAttribute(name: MDLVertexAttributeColor, format: .float3, offset: 24, bufferIndex: 0),
        ])
        descriptor.layouts = NSMutableArray(array: [
            MDLVertexBufferLayout(stride: stride),
        ])

        let vertexBuffer = MDLMeshBufferData(type: .vertex, data: vertexData)
        let indexBuffer = MDLMeshBufferData(type: .index, data: indexData)

        // White base colour so the per-vertex colour attribute drives the USDZ appearance.
        let material = MDLMaterial(name: "PhotoPhantomVertexColor", scatteringFunction: MDLScatteringFunction())
        material.setProperty(MDLMaterialProperty(name: "baseColor", semantic: .baseColor, float4: SIMD4<Float>(1, 1, 1, 1)))

        let submesh = MDLSubmesh(indexBuffer: indexBuffer,
                                 indexCount: indexCount,
                                 indexType: .uInt32,
                                 geometryType: .triangles,
                                 material: material)
        submesh.name = "PhotoPhantomSubmesh"

        let mdlMesh = MDLMesh(vertexBuffer: vertexBuffer,
                              vertexCount: vertexCount,
                              descriptor: descriptor,
                              submeshes: [submesh])
        mdlMesh.name = "PhotoPhantomMesh"

        let asset = MDLAsset(bufferAllocator: MDLMeshBufferDataAllocator())
        asset.add(mdlMesh)

        let fileExtension = url.pathExtension
        guard !fileExtension.isEmpty, MDLAsset.canExportFileExtension(fileExtension) else {
            throw ExportError.unsupportedFormat(fileExtension)
        }
        if FileManager.default.fileExists(atPath: url.path) {
            do { try FileManager.default.removeItem(at: url) } catch {
                throw ExportError.exportFailed("Could not replace existing file: \(error.localizedDescription)")
            }
        }
        do {
            try asset.export(to: url)
        } catch {
            throw ExportError.exportFailed(error.localizedDescription)
        }
    }

    // MARK: - Little-endian byte helpers (glTF/USD readers expect native little-endian data)

    private static func appendFloat(_ value: Float, to data: inout Data) {
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }

    private static func appendUInt32(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
}
