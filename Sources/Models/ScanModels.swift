import Foundation
import simd

/// Reconstruction profile differentiating the DepthAnythingV2 baseline from the MoGe-2 ViT-S + Metal MVS pipeline.
enum PipelineProfile: String, Codable, CaseIterable, Identifiable {
    case normal = "normal"
    case aiAssisted = "aiAssisted"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .normal: return "Normal"
        case .aiAssisted: return "AI-Assisted"
        }
    }

    var badgeText: String {
        switch self {
        case .normal: return "Normal · DA2 + MVS"
        case .aiAssisted: return "MoGe-2 + MVS"
        }
    }

    var depthModelDisplayName: String {
        switch self {
        case .normal: return "DepthAnythingV2 Metric Small"
        case .aiAssisted: return "MoGe-2 ViT-S Normal + MVS"
        }
    }
}

/// Static per-mode pipeline parameters (recorded in scan metadata; no online tuner).
struct AITuningProfile: Codable, Equatable {
    var sceneClass: String
    var keyframeBaselineMeters: Float
    var planarSnapStrength: Float
    var mvsZnccThreshold: Float
    var priorTrustWeight: Float
    var tunerSource: String
    var liveGuidance: String

    static func defaultProfile(for mode: ScanMode) -> AITuningProfile {
        switch mode {
        case .room:
            return AITuningProfile(
                sceneClass: "Architectural Room",
                keyframeBaselineMeters: 0.24,
                planarSnapStrength: 0.72,
                mvsZnccThreshold: 0.64,
                priorTrustWeight: 1.0,
                tunerSource: "Static scene profile",
                liveGuidance: "Slide laterally across walls & floor"
            )
        case .object:
            return AITuningProfile(
                sceneClass: "Close Object",
                keyframeBaselineMeters: 0.10,
                planarSnapStrength: 0.25,
                mvsZnccThreshold: 0.64,
                priorTrustWeight: 1.0,
                tunerSource: "Static scene profile",
                liveGuidance: "Orbit smoothly 360° around object"
            )
        }
    }
}

/// Scanning preset differentiating room-scale architectural capture vs close-range high-detail object capture.
enum ScanMode: String, Codable, CaseIterable {
    case room = "room"
    case object = "object"

    var displayName: String {
        switch self {
        case .room: return "Room / Space"
        case .object: return "Object / Detail"
        }
    }

    var badgeText: String {
        switch self {
        case .room: return "ROOM · 1.8cm"
        case .object: return "OBJECT · 8mm"
        }
    }

    var voxelSize: Float {
        switch self {
        case .room: return 0.018     // 1.8 cm crisp architectural voxels
        case .object: return 0.008   // 8 mm clean watertight object voxels
        }
    }

    var truncDist: Float {
        switch self {
        case .room: return 0.054
        case .object: return 0.024
        }
    }

    var maxBlocks: Int {
        switch self {
        case .room: return 42_000
        case .object: return 36_000
        }
    }

    var minDepthMeters: Float {
        switch self {
        case .room: return 0.25
        case .object: return 0.14
        }
    }

    var maxDepthMeters: Float {
        switch self {
        case .room: return 4.00
        case .object: return 1.65
        }
    }

    var minStereoBaselineMeters: Float {
        switch self {
        case .room: return 0.07
        case .object: return 0.025
        }
    }

    var maxKeyframes: Int {
        switch self {
        case .room: return 28
        case .object: return 28
        }
    }

    var minPruneTriangles: Int {
        switch self {
        case .room: return 260
        case .object: return 350
        }
    }

    var objectFocusRadius: Float? {
        switch self {
        case .room: return nil
        case .object: return 0.55
        }
    }
}

/// Captured HD keyframe image paired with camera pose & intrinsics for HD multi-view UV projection & CAD pins.
struct CapturedKeyframe {
    let id: String
    let label: String
    let imageFilename: String       // Upright display JPEG for CAD photo card
    let rawPhotoFilename: String    // Raw ARFrame-aligned 960x720 JPEG matching camera intrinsics
    let timestamp: TimeInterval
    let cameraTransform: simd_float4x4
    let intrinsics: simd_float3x3
    let rawWidth: Int
    let rawHeight: Int
    let previewWidth: Int
    let previewHeight: Int
    let previewRGB: [UInt8]
    /// CGImagePropertyOrientation rawValue of the raw ARKit frame used for this keyframe (0 = unknown/legacy).
    var orientationRaw: UInt32 = 0
}

/// 2D architectural wall segment in rotated room-aligned coordinates (meters).
struct WallSegment: Codable, Identifiable {
    let id: String
    let x1: Float
    let y1: Float
    let x2: Float
    let y2: Float
    let thickness: Float

    var lengthMeters: Float {
        hypot(x2 - x1, y2 - y1)
    }
}

/// Interactive camera waypoint & photo pin displayed on both 3D view and 2D CAD floor plan.
struct PhotoPin: Codable, Identifiable {
    let id: String
    let label: String
    let subtitle: String
    let imageFilename: String
    let planX: Float
    let planY: Float
    let yawRadians: Float
    let worldX: Float
    let worldY: Float
    let worldZ: Float
}

/// 3D + 2D trajectory point recorded during scanning.
struct TrajectoryPoint: Codable {
    let worldX: Float
    let worldY: Float
    let worldZ: Float
    let planX: Float
    let planY: Float
}

/// Architectural 2D CAD floor plan summary & geometry metadata.
struct CADFloorPlan: Codable {
    let dominantRotationRad: Float
    let floorElevationY: Float
    let minX: Float
    let maxX: Float
    let minY: Float
    let maxY: Float
    let widthMeters: Float
    let depthMeters: Float
    let areaSqMeters: Float
    let orthoUnderlayFilename: String
    let walls: [WallSegment]
    let path: [TrajectoryPoint]
    let photoPins: [PhotoPin]
}

/// Serializable keyframe camera pose + intrinsics saved into keyframes.json for Studio M5 & A/B re-reconstruction.
struct KeyframePoseEntry: Codable {
    let filename: String
    let rawPhotoFilename: String?
    let rawWidth: Int
    let rawHeight: Int
    let cameraTransform: [Float] // 16 column-major floats
    let intrinsics: [Float]      // 9 column-major floats
    let orientationRaw: Int?     // CGImagePropertyOrientation rawValue (nil on older scans)

    init(filename: String, rawPhotoFilename: String? = nil, rawWidth: Int, rawHeight: Int, cameraTransform: [Float], intrinsics: [Float], orientationRaw: Int? = nil) {
        self.filename = filename
        self.rawPhotoFilename = rawPhotoFilename
        self.rawWidth = rawWidth
        self.rawHeight = rawHeight
        self.cameraTransform = cameraTransform
        self.intrinsics = intrinsics
        self.orientationRaw = orientationRaw
    }
}

/// Persistent metadata record for a completed non-LiDAR scan stored in Documents/Scans/<id>/.
struct ScanRecord: Codable, Identifiable, Hashable {
    let id: String
    var name: String
    let mode: ScanMode
    let createdAt: Date
    let durationSeconds: TimeInterval
    var widthMeters: Float
    var depthMeters: Float
    var heightMeters: Float
    var areaSqMeters: Float
    var triangleCount: Int
    let photoCount: Int
    var isStudioHD: Bool
    var engineLabel: String
    let plyFilename: String
    let objFilename: String
    let usdzFilename: String
    let floorPlanJSONFilename: String
    let svgFilename: String
    let dxfFilename: String
    let thumbnailFilename: String
    var pipelineProfile: PipelineProfile
    var depthModelName: String
    var aiTunerSummary: String?
    var processingSeconds: Double
    var mvsCoveragePercent: Float
    var wallCount: Int
    var pairedComparisonID: String?

    init(
        id: String,
        name: String,
        mode: ScanMode = .room,
        createdAt: Date,
        durationSeconds: TimeInterval,
        widthMeters: Float,
        depthMeters: Float,
        heightMeters: Float = 0,
        areaSqMeters: Float,
        triangleCount: Int,
        photoCount: Int,
        isStudioHD: Bool = false,
        engineLabel: String = "PhotoPhantom Pro v3 · Metal MVS",
        plyFilename: String,
        objFilename: String,
        usdzFilename: String,
        floorPlanJSONFilename: String,
        svgFilename: String,
        dxfFilename: String,
        thumbnailFilename: String,
        pipelineProfile: PipelineProfile = .normal,
        depthModelName: String = "DepthAnythingV2 Metric Small",
        aiTunerSummary: String? = nil,
        processingSeconds: Double = 0,
        mvsCoveragePercent: Float = 0,
        wallCount: Int = 0,
        pairedComparisonID: String? = nil
    ) {
        self.id = id
        self.name = name
        self.mode = mode
        self.createdAt = createdAt
        self.durationSeconds = durationSeconds
        self.widthMeters = widthMeters
        self.depthMeters = depthMeters
        self.heightMeters = heightMeters
        self.areaSqMeters = areaSqMeters
        self.triangleCount = triangleCount
        self.photoCount = photoCount
        self.isStudioHD = isStudioHD
        self.engineLabel = engineLabel
        self.plyFilename = plyFilename
        self.objFilename = objFilename
        self.usdzFilename = usdzFilename
        self.floorPlanJSONFilename = floorPlanJSONFilename
        self.svgFilename = svgFilename
        self.dxfFilename = dxfFilename
        self.thumbnailFilename = thumbnailFilename
        self.pipelineProfile = pipelineProfile
        self.depthModelName = depthModelName
        self.aiTunerSummary = aiTunerSummary
        self.processingSeconds = processingSeconds
        self.mvsCoveragePercent = mvsCoveragePercent
        self.wallCount = wallCount
        self.pairedComparisonID = pairedComparisonID
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        mode = (try? c.decode(ScanMode.self, forKey: .mode)) ?? .room
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        durationSeconds = try c.decode(TimeInterval.self, forKey: .durationSeconds)
        widthMeters = try c.decode(Float.self, forKey: .widthMeters)
        depthMeters = try c.decode(Float.self, forKey: .depthMeters)
        heightMeters = (try? c.decode(Float.self, forKey: .heightMeters)) ?? 0
        areaSqMeters = try c.decode(Float.self, forKey: .areaSqMeters)
        triangleCount = try c.decode(Int.self, forKey: .triangleCount)
        photoCount = try c.decode(Int.self, forKey: .photoCount)
        isStudioHD = (try? c.decode(Bool.self, forKey: .isStudioHD)) ?? false
        engineLabel = (try? c.decode(String.self, forKey: .engineLabel)) ?? "On-Device TSDF"
        plyFilename = try c.decode(String.self, forKey: .plyFilename)
        objFilename = try c.decode(String.self, forKey: .objFilename)
        usdzFilename = try c.decode(String.self, forKey: .usdzFilename)
        floorPlanJSONFilename = try c.decode(String.self, forKey: .floorPlanJSONFilename)
        svgFilename = try c.decode(String.self, forKey: .svgFilename)
        dxfFilename = try c.decode(String.self, forKey: .dxfFilename)
        thumbnailFilename = try c.decode(String.self, forKey: .thumbnailFilename)
        pipelineProfile = (try? c.decode(PipelineProfile.self, forKey: .pipelineProfile)) ?? .normal
        depthModelName = (try? c.decode(String.self, forKey: .depthModelName)) ?? "DepthAnythingV2 Metric Small"
        aiTunerSummary = try? c.decode(String.self, forKey: .aiTunerSummary)
        processingSeconds = (try? c.decode(Double.self, forKey: .processingSeconds)) ?? 0
        mvsCoveragePercent = (try? c.decode(Float.self, forKey: .mvsCoveragePercent)) ?? 0
        wallCount = (try? c.decode(Int.self, forKey: .wallCount)) ?? 0
        pairedComparisonID = try? c.decode(String.self, forKey: .pairedComparisonID)
    }

    static func == (lhs: ScanRecord, rhs: ScanRecord) -> Bool {
        lhs.id == rhs.id &&
        lhs.name == rhs.name &&
        lhs.mode == rhs.mode &&
        lhs.pipelineProfile == rhs.pipelineProfile &&
        lhs.pairedComparisonID == rhs.pairedComparisonID &&
        lhs.widthMeters == rhs.widthMeters &&
        lhs.areaSqMeters == rhs.areaSqMeters &&
        lhs.isStudioHD == rhs.isStudioHD &&
        lhs.triangleCount == rhs.triangleCount
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(id)
        hasher.combine(name)
        hasher.combine(mode)
        hasher.combine(pipelineProfile)
        hasher.combine(pairedComparisonID)
        hasher.combine(widthMeters)
        hasher.combine(areaSqMeters)
        hasher.combine(isStudioHD)
    }
}
