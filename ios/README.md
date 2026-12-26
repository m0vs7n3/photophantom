# PhotoPhantom for iPhone (Phase 2)

Clean-room SwiftUI/Swift app for running **LingBot-Map 2.0 Base Streaming** on-device with Apple Core AI, plus capture, fusion, and export. This replaces the removed old iPhone tier and implements Phases 2 and 5–6 of [`docs/IPHONE_LINGBOT2_PLAN.md`](../docs/IPHONE_LINGBOT2_PLAN.md).

```
ARKit capture (.formline) → preprocess → frame_encoder → 6× stream chunks (prefill + step, KV cache states)
  → camera_head + depth_head → FP32 decode → Sim(3) anchor to VIO → TSDF → Surface Nets → vertex colors
  → mesh.glb + mesh.usdz + report.json
```

## Layout

```text
ios/
├── INTERFACES.md                    # frozen Phase 2 contract (public APIs + manifest/specials layout)
├── CoreAIRuntimeNotes.md            # Core AI runtime flow, API assumptions, memory lifecycle
├── project.yml                      # XcodeGen project (iOS 27.0, SwiftUI app target + PhotoPhantomKit package)
├── PhotoPhantomKit/                 # pure Swift package, compiles + tests on Linux and iOS
│   ├── Sources/PhotoPhantomKit/
│   │   ├── GeometryTypes.swift      # Vec3/Mat4 + 3×3 eigen helpers
│   │   ├── FusionTypes.swift        # FusionFrame, TriMesh, FusionOptions
│   │   ├── PipelineTypes.swift      # ReconstructionProgress/Result/Error
│   │   ├── SessionModels.swift      # .formline Codable models
│   │   ├── SessionStore.swift       # crash-safe .formline reader/writer
│   │   ├── ScanLibrary.swift        # Documents scan library
│   │   ├── LingBotManifest.swift    # manifest v1 + ModelBundle + LingBotSpecials (specials.bin)
│   │   ├── LingBotGeometry.swift    # RoPE cos/sin, step/camera masks, cache counts
│   │   ├── Sim3Alignment.swift      # Umeyama + windowed global alignment
│   │   ├── CoverResizeMath.swift    # cover-crop/centre-crop geometry
│   │   ├── CapturePolicy.swift      # keyframe acceptance thresholds
│   │   ├── TSDFFusion.swift         # TSDF integration
│   │   ├── SurfaceNets.swift        # surface nets, Taubin, largest component
│   │   ├── VertexColorBaker.swift   # per-vertex best-view color baking
│   │   ├── GLBWriter.swift          # binary glTF 2.0 writer
│   │   └── OBJWriter.swift          # OBJ writer
│   └── Tests/PhotoPhantomKitTests/  # XCTest suites (KitCoreTests, FusionTests)
└── PhotoPhantom/                    # iOS 27 app target (SwiftUI + ARKit + Core AI + ModelIO)
    ├── PhotoPhantomApp.swift
    ├── AppModel.swift
    ├── Capture/ARCaptureController.swift, CaptureView.swift
    ├── Views/HomeView.swift, ModelSetupView.swift, ProcessingView.swift, ResultView.swift
    ├── Services/ReconstructionService.swift
    ├── CoreAI/NDArraySupport.swift, CoreAIModelRunner.swift, ImagePreprocessor.swift, LingBotOnDeviceEngine.swift
    ├── Fusion/MeshExportService.swift
    └── Resources/Info.plist
```

## What works where

| Component | Linux (this repo's CI/dev host) | macOS 27 / iPhone 17 |
| :--- | :--- | :--- |
| `PhotoPhantomKit` pure Swift (session, manifest, RoPE/masks, alignment, TSDF, Surface Nets, GLB/OBJ) | `swift test` passes | same |
| iOS app target (UIKit/ARKit/CoreAI/ModelIO) | source only, not compiled | `xcodegen generate` + `xcodebuild` |
| On-device inference | — | Core AI `.aimodel` assets exported on Mac (Phase 1/2 Python tools) |
| On-device capture/fusion/export | — | app |

## Prerequisites (macOS 27 / Apple silicon)

- Xcode 27 with the Metal Toolchain installed (Xcode → Settings → Components or `xcodebuild -downloadComponent MetalToolchain`)
- `coreai-torch` + `coreai-opt` (Python) for export, `xcodegen` (`brew install xcodegen`) for the Xcode project
- iPhone 17-class device on iOS 27 (Core AI framework); the app deployment target is iOS 27.0

## 1. Export the on-device model bundle (Mac)

From the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch safetensors numpy opencv-python Pillow einops huggingface_hub pyyaml pytest coreai-torch coreai-opt
git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2
python -m tools.lingbot_iphone.fetch_weights --out models/lingbot-map-v2-base-streaming --verify

# Export config A (256×144, 16 frames) — or A,B,C; optional AOT compile:
python -m tools.lingbot_iphone.phase2_validate --configs A --out-dir models/iphone_lingbot2 --compile-aot
```

Output bundle for the app: `models/iphone_lingbot2/A/fp16/` containing `manifest.json`, `specials.bin`, and 15 `*.aimodel` bundles (`frame_encoder`, `stream_chunk_{0..5}_{prefill,step}`, `camera_head`, `depth_head`). Copy that folder into the app's Documents at `LingBotModels/fp16` (Files app / Finder with file sharing enabled, or `xcrun devicectl device copy to`).

Optional one-time AOT compile per asset (faster first load):
`xcrun coreai-build compile <function>.aimodel --platform iOS --preferred-compute neural-engine`

## 2. Build and run the app

```bash
cd ios
xcodegen generate
xcodebuild -project PhotoPhantom.xcodeproj -scheme PhotoPhantom \
  -destination 'id=<DEVICE_UDID>' -allowProvisioningUpdates \
  DEVELOPMENT_TEAM=<YOUR_TEAM_ID> build
xcrun devicectl device install app --device <DEVICE_UDID> <PATH_TO>/PhotoPhantom.app
```

On the device:
1. Open **Model setup** and confirm `LingBotModels/fp16` validates (manifest + all assets + `specials.bin`).
2. Tap **New Object Scan** or **New Room Scan**. Sweep slowly for the first 8 keyframes (the model prefix stays in the KV cache), then continue around/walk through with overlap. Capture uses only RGB + ARKit VIO poses/intrinsics/gravity — never `sceneDepth`.
3. Finish capture → **Reconstruct**. Stages: preprocess → frame encoder → streaming chunks → camera head → depth head → Sim(3) anchor → TSDF/Surface Nets → vertex color bake → GLB/USDZ export.
4. Result view shows a Quick Look preview of `mesh.usdz`, stats, and the share sheet for `mesh.glb`/`mesh.usdz`. Outputs are saved under the scan bundle's `reconstructions/iphone/` (`mesh.glb`, `mesh.usdz`, `report.json`). Sessions remain forward-compatible with the Mac engine (`.formline`).

## Kit tests

```bash
# macOS / Xcode toolchain
swift test --package-path ios/PhotoPhantomKit

# this Linux dev host (swift 6.3.3 + ncurses shim)
LD_LIBRARY_PATH=/tmp/opencode/swiftlibs swift test --package-path ios/PhotoPhantomKit
```

The Kit contains no Apple-only imports and is covered by XCTest for `.formline` recovery, manifest/specials decoding, RoPE/mask parity against the Python exporter, Umeyama/windowed Sim(3) alignment, TSDF/Surface Nets, Taubin smoothing, vertex color baking, and GLB/OBJ output.

## Implementation notes and limitations

- **Pose conventions**: the model outputs OpenCV camera-to-world poses (z-forward); `.formline` VIO poses are OpenGL Y-up (z-back). `Sim3Alignment` converts the VIO poses with `diag(1,-1,-1,1)` exactly like `mac_engine/lingbot_mps.py`; fusion uses the aligned model poses + depths in a single OpenCV convention.
- **KV cache states**: each of the six stream chunks owns 8 state NDArrays (`k_l{layer}`/`v_l{layer}` for its four layers, shape `[16, padded_capacity, 64]`). They are allocated once per scan from the exported function state descriptors, zeroed at scan start, updated in place by `stream_chunk_*_prefill` then `stream_chunk_*_step` for frames 8…N-1.
- **Specials**: `frame_encoder` returns DINOv3 patch tokens; the 5 special tokens per frame (camera + 4 register) come from `specials.bin` and are assembled by `LingBotSpecials.frameTokens(patches:n:start:)` in natural order (5 specials then patches).
- **Depth/pose decode** happens on host in FP32: `depth = exp(depth_raw)`, `conf = 1 + exp(conf_raw)`, ReLU on pose fov dims `7:`, then quaternion→rotation and pinhole intrinsics from fov.
- **Fusion MVP** produces vertex-colored meshes (no UV atlas yet) and a GLB with an unlit vertex-color material; USDZ is exported via ModelIO for Quick Look. Decimation is optional/limited.
- **Core AI API surface**: the app uses `AIModel(contentsOf:)`, `loadFunction(named:)`, `NDArray` + `InferenceFunction.MutableViews` states and `function.run(inputs:states:)` per Apple's Core AI docs / `apple/coreai-models` helpers. This code path cannot be compiled or run on Linux; the first Xcode 27 build on macOS is the verification step, and `ios/INTERFACES.md` records the exact manifest/tensor contract.
- **Not yet implemented**: model download/import UI beyond Files/Documents copy, activation/KV-cache quantization on device (Phase 4), on-device UV texture atlas, real-time preview, Mac companion offload UI.
