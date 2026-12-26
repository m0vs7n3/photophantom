// Lead-owned shared fusion/mesh types (Phase 2 contract).
import Foundation

/// One posed, metric-scaled depth frame for on-device fusion.
public struct FusionFrame: Sendable {
    public var cameraToWorld: Mat4
    public var fx: Float
    public var fy: Float
    public var cx: Float
    public var cy: Float
    public var width: Int
    public var height: Int
    /// Row-major [height * width], metric depth in metres (already Sim(3)-anchored).
    public var depth: [Float]
    /// Optional per-pixel confidence [height * width]; nil means uniform weight 1.
    public var confidence: [Float]?
    /// Optional RGB pixels at processed resolution [height * width * 3] UInt8 for vertex colors.
    public var rgb: [UInt8]?

    public init(cameraToWorld: Mat4, fx: Float, fy: Float, cx: Float, cy: Float,
                width: Int, height: Int, depth: [Float], confidence: [Float]? = nil, rgb: [UInt8]? = nil) {
        self.cameraToWorld = cameraToWorld
        self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
        self.width = width; self.height = height
        self.depth = depth; self.confidence = confidence; self.rgb = rgb
    }
}

/// Triangle mesh produced by fusion (positions/normals/colors: 3 floats per vertex).
public struct TriMesh: Sendable {
    public var positions: [Float]
    public var normals: [Float]?
    public var colors: [Float]?
    public var indices: [UInt32]

    public init(positions: [Float] = [], normals: [Float]? = nil, colors: [Float]? = nil, indices: [UInt32] = []) {
        self.positions = positions
        self.normals = normals
        self.colors = colors
        self.indices = indices
    }

    public var vertexCount: Int { positions.count / 3 }
    public var triangleCount: Int { indices.count / 3 }
    public static let empty = TriMesh()
}

/// Options for TSDF fusion + surface extraction.
public struct FusionOptions: Sendable {
    public var voxelSize: Float
    public var truncationVoxels: Float = 3.0
    public var minConfidence: Float = 0.0
    public var maxDepth: Float = 10.0
    public var minDepth: Float = 0.05
    public var taubinIterations: Int = 4
    public var decimateToTargetTriangles: Int? = nil

    public init(voxelSize: Float = 0.005, minConfidence: Float = 0.0, maxDepth: Float = 10.0, minDepth: Float = 0.05) {
        self.voxelSize = voxelSize
        self.minConfidence = minConfidence
        self.maxDepth = maxDepth
        self.minDepth = minDepth
    }
}
