# Core AI on-device runtime notes

This directory contains the app-target (iOS 27, `import CoreAI`) runtime that
turns a `.formline` capture into `reconstructions/iphone/{mesh.glb,mesh.usdz,report.json}`
with the exported LingBot-Map 2.0 Core AI bundle.

| File | Role |
| :--- | :--- |
| `NDArraySupport.swift` | Stride-aware NDArray fill/read/zero helpers adapted from Apple's BSD-3 `coreai-models` `NDArray+Helpers.swift` (Float16/Float32 only, throws `ReconstructionError` instead of trapping). |
| `CoreAIModelRunner.swift` | Actor wrapping `AIModel(contentsOf:)` + `loadFunction(named:)`. Validates manifest tensor specs against the asset `FunctionDescriptor` (names, ranks, static dims, dtypes), resolves dynamic dims per call, allocates persistent state NDArrays from state descriptors, binds `InferenceFunction.MutableViews`, reads named outputs, supports staged unloading. |
| `ImagePreprocessor.swift` | Upright JPEG decode (UIKit/CoreGraphics) + cover-resize/centre-crop with a separable area filter matching `cv2.INTER_AREA` (`CoverResizeMath.coverCrop`). Returns planar RGB `[3,H,W]` in `[0,1]` plus interleaved RGB `UInt8` for vertex colors. |
| `HostDecode.swift` | Pure host math: pose ReLU + quaternion XYZW -> OpenCV c2w + pinhole intrinsics from fov, `depth=exp(raw)`, `conf=1+exp(raw)`, confidence quantile threshold, frame selection. Verified against `eval_parity.decode_pose_enc` (error < 1e-15). |
| `RuntimeTelemetry.swift` | `phys_footprint` sampling via `task_vm_info` + `ProcessInfo.thermalState` guards. |
| `LingBotOnDeviceEngine.swift` | `OnDeviceReconstructionService` (`ReconstructionService`) full orchestration. |

## Function flow (matches `tools/lingbot_iphone/export_coreai.py::_run_exported_scan_async`)

Geometry comes from the manifest (`LingBotGeometry(width:height:window:maxFrames:prefixFrames:)`);
cache capacities come from `LingBotGeometry` (`paddedCapacity`).

1. **Select frames**: sorted by `index`. The first `prefixFrames` (8) are always kept
   intact (streaming prefix); if there are more than `maxFrames`, the remaining slots are
   uniformly strided over the post-prefix frames including the last frame. Capture needs
   at least `min(12, maxFrames)` readable frames (`ReconstructionError.notEnoughFrames`).
2. **Preprocess** each selected JPEG (`store.frameURL(for:)`) to `[3,H,W]` Float32 RGB in
   `[0,1]`; keep RGB `UInt8` for fusion. (The `frame_encoder` asset applies ImageNet
   normalization internally.)
3. **`frame_encoder`**: batches of `<= 4` with dynamic batch `n` -> `tokens [n,P,1024]`.
   For each frame `i`: `LingBotSpecials.frameTokens(patches: patches_i, n: 1, start: i == 0 ? 0 : 1)`
   -> natural-order tokens `[T,1024]` (5 specials + P patches). The encoder asset is
   unloaded once encoding finishes.
4. **`stream_chunk_{0..5}_prefill`**: each chunk allocates its 8 persistent states
   (`k_l{layer}`, `v_l{layer}`) once from its state descriptors, zero-filled at scan
   start. Inputs: `tokens [8,T,1024]`, `frame_rope_cos/sin [8,T,64]` float32
   (`frameRoPECosSin(frames: N)` sliced to the prefix), `global_rope_cos/sin [8,T,64]`
   (`globalRoPECosSin(frameStart: 0, frames: 8)`). Chunk outputs `tokens` feed the next
   chunk; outputs `feature_{4,11,17,23}` `[8,T,2048]` and `camera_token [8,2048]` are
   collected per frame. The prefill asset is unloaded after its single call; states stay
   alive in `CoreAIStateSet`.
5. **`stream_chunk_{0..5}_step`** for each online frame `i = prefix..<N`:
   `tokens = tokens_all[i] [1,T,1024]`, frame RoPE slice for frame `i`, global RoPE from
   `globalRoPECosSin(frameStart: i, frames: 1)`, additive `attn_mask [1,1,T,cap]` from
   `stepAttnMask(committedAfter: i + 1)`. Chunks run sequentially for the frame, reusing
   the same state sets. Step inputs are allocated once per chunk and refilled in place.
   Features and `camera_token` are collected per frame.
6. **`camera_head`**: `camera_tokens [N,2048]` + `attn_mask [N,N]`
   (`cameraAttnMask(numFrames: N)`) -> raw `pose_enc [N,9]`. Host applies ReLU to dims
   7: (fov), decodes quaternion XYZW -> rotation, translation = `pose_enc[0..<3]` (an
   OpenCV camera-to-world pose), and intrinsics `fx=(W/2)/tan(fov_w/2)`,
   `fy=(H/2)/tan(fov_h/2)`, `cx=W/2`, `cy=H/2` at the processed resolution.
7. **`depth_head`**: batches of 2 frames with `feature_{4,11,17,23} [n,T,2048]` +
   `images [n,3,H,W]` -> `depth_raw/conf_raw [n,1,H,W]`. Host FP32 decode:
   `depth = exp(raw)`, `conf = 1 + exp(raw)`.
8. **Sim(3) anchoring**: `Sim3Alignment.alignGlobal` / `alignWindowed(halfWindow: 4)`
   with the model poses (OpenCV c2w) and `.formline` VIO poses (OpenGL c2w; the Kit
   applies `diag(1,-1,-1,1)` internally). Each depth map is multiplied by the windowed
   local scale (fallback `|globalScale|`, then 1).
9. **Filter + fusion**: keep the top 85% of confidence values globally and depths in
   `[0.05 m, depthCap]` (adaptive from median depth and scan mode: object
   `clamp(2.5*median, 0.5, 6.0)` m, room `clamp(4*median, 4, 15)` m). Low-confidence /
   out-of-range pixels get depth 0 and confidence 0. Voxel size adapts to median depth
   and mode: object `clamp(1.8*median/220, 3.5, 10)` mm, room
   `clamp(2.6*median/220, 15, 45)` mm. `TSDFFusion(options:).fuse(frames:)` then
   `VertexColorBaker.bake(mesh:frames:)`. Fusion uses the aligned model poses (OpenCV,
   z-forward) with z-depth and intrinsics consistently; the mesh lives in the ARKit
   Y-up world frame.
10. **Export**: `store.outputDirectory(name: "iphone")`; `GLBWriter.write` ->
    `mesh.glb`; `MeshExportService.exportUSDZ` -> `mesh.usdz` (a USDZ failure is
    recorded in `warnings`/`report.json` and the scan still succeeds with GLB);
    `report.json` via `SessionStore.atomicWrite` (config, stage timings, per-function
    timings, sampled peak memory, thermal state, frame counts, alignment metrics,
    fusion parameters, vertex/triangle counts, outputs, warnings).

## Progress, cancellation, thermal, memory

- Progress stages/fractions: `prepare` 0.01-0.02, `preprocess` 0.03-0.10,
  `frame_encoder` 0.10-0.18, `streaming` prefill 0.18-0.38 + online 0.38-0.68,
  `camera_head` 0.69, `depth_head` 0.73-0.78, `alignment` 0.80, `fusion` 0.83-0.91,
  `export` 0.93, `done` 1.0. `fraction` is clamped to `[0,1]`.
- `Task.checkCancellation()` / `ReconstructionError.cancelled` at every stage boundary,
  each frame preprocess, encoder batch, chunk prefill/step, depth/camera call, and
  before/after fusion; `CancellationError` from Core AI is mapped to
  `ReconstructionError.cancelled`.
- `ProcessInfo.thermalState`: `.critical` at start throws a clear error; `.critical`
  during online streaming stops gracefully; `.critical` before fusion records a warning.
  `.serious` at start records a warning. Start/end thermal states go into `report.json`.
- **Memory lifecycle** (important for FP16 assets):
  `frame_encoder` asset is unloaded after encoding; each `stream_chunk_k_prefill` asset
  is unloaded after its single prefill call; all 6 `stream_chunk_k_step` assets stay
  resident during online streaming (necessary because each online frame runs all chunks
  in order) and are unloaded together with the KV states immediately afterwards;
  `camera_head` is unloaded before `depth_head`; everything is unloaded (`unloadAll()`)
  and host feature/token buffers are freed before Sim(3)/fusion. Peak memory is sampled
  at stage boundaries via `task_vm_info.phys_footprint` (reported as
  `memory.peakFootprintMB` with the sampling method noted).

## Core AI Swift API assumptions to verify on the first macOS 27 / Xcode 27 build

This code cannot be compiled on Linux; it was statically type-checked against a mock
Core AI module mirroring Apple's `coreai-models` reference usage, and the runner +
engine orchestration were executed end-to-end on Linux against that mock (with
`ImagePreprocessor` / `MeshExportService` stubbed) using the dry-run manifest shapes,
real `PhotoPhantomKit` (specials, RoPE/masks, Sim(3), TSDF, vertex colors, GLB) and a
12-frame synthetic `.formline` session. Pose/depth host decode was checked against
`tools/lingbot_iphone/eval_parity.py` (max error < 1e-15), and the area-filter resize
against `cv2.resize(..., INTER_AREA)` (rounding-level differences only). Confirm these
exact signatures against the iOS 27 SDK:

1. `let model = try await AIModel(contentsOf: url)` (async throws).
2. `try model.loadFunction(named: entrypoint) -> InferenceFunction?` and
   `model.functionDescriptor(for: entrypoint) -> FunctionDescriptor?`.
3. `FunctionDescriptor`: `inputNames/stateNames/outputNames: [String]` and
   `inputDescriptor(of:) / stateDescriptor(of:) / outputDescriptor(of:)` returning a
   tensor descriptor enum with a `.ndArray(NDArrayDescriptor)` case (pattern matched as
   `guard case .ndArray(let d) = descriptor.inputDescriptor(of: name)`).
4. `NDArrayDescriptor`: `shape: [Int]` with dynamic dims encoded as negative values,
   `scalarType` with `.float16` / `.float32`, `resolvingDynamicDimensions([Int])`, and
   `preferredStrides: [Int]`.
5. `NDArray(descriptor:)`, `.shape`, `.scalarType`, `.view(as:)` /
   `.mutableView(as:)` with `withUnsafePointer` / `withUnsafeMutablePointer` yielding
   `(ptr, shape, strides)` where shape/strides are indexable (`Span<Int>` or `[Int]`).
6. `InferenceFunction.MutableViews()` + `insert(&state, for: name)` +
   `try await fn.run(inputs: inputs, states: consume stateViews, outputViews: InferenceFunction.MutableViews())`
   returning an output collection where `outputs.remove("name")?.ndArray` yields the
   output NDArray.
7. `NDArray` is safe to hold across awaits and return from the runner actor
   (Swift 5 language mode / minimal strict concurrency is set in `project.yml`).
8. Exported assets must match the manifest's dynamic batch declarations
   (`frame_encoder` `images [n,3,H,W]` / `tokens [n,P,1024]`, `camera_head`
   `camera_tokens [n,2048]` / `attn_mask [n,n]` / `pose_enc [n,9]`, `depth_head`
   features `[n,T,2048]` / maps `[n,1,H,W]`). A static-n export would fail with a
   clear manifest/descriptor or element-count error when the selected frame count
   or encoder batch size differs from the static value.

If `InferenceFunction.run` lacks the `outputViews:` argument, drop that argument; if
the output collection does not have `remove(_:)`, iterate its named entries instead. If
dynamic dims are reported as a positive sentinel rather than negative, update
`resolve(...)` in `CoreAIModelRunner.swift`.

## macOS preflight / build commands

```bash
# 1. Validate + export the bundle on macOS 27 (Apple silicon)
python -m tools.lingbot_iphone.phase2_validate --configs A --out-dir models/iphone_lingbot2 --compile-aot

# Manual export if needed:
python -m tools.lingbot_iphone.export_coreai --weights-dir models/lingbot-map-v2-base-streaming \
    --out-dir models/iphone_lingbot2/fp16 --precision fp16 --config A

# Optional AOT compilation per asset for iOS (adds Neural Engine preference):
xcrun coreai-build compile frame_encoder.aimodel --platform iOS --preferred-compute neural-engine
# repeat for stream_chunk_{0..5}_{prefill,step}.aimodel, camera_head.aimodel, depth_head.aimodel

# 2. Copy bundle to the device's Documents/LingBotModels/fp16
xcrun devicectl device copy to --device <UDID> \
    --domain-type appDataContainer --domain-identifier io.github.m0vs7n3.photophantom \
    --source models/iphone_lingbot2/fp16 --destination Documents/LingBotModels/fp16

# 3. Build the iOS 27 app
cd ios && xcodegen generate
xcodebuild -project PhotoPhantom.xcodeproj -scheme PhotoPhantom \
    -destination 'id=<UDID>' -allowProvisioningUpdates DEVELOPMENT_TEAM=<TEAM> build
```

First-run checks on device: `manifest.json` + `specials.bin` validate in Model setup;
first reconstruction prints stage timings and `memory.peakFootprintMB` into
`reconstructions/iphone/report.json`.

## Known limitations / follow-ups

- **FP16 memory**: the six `stream_chunk_k_step` assets duplicate the prefill weights
  (FP16 weights total ~2.3 GB across all 15 functions). Staged unloading keeps only the
  active phase resident (peak is during streaming: 6 step assets + KV states), but
  compressed weights (Phase 4: INT8/INT4/MXFP4) are needed to comfortably stay under
  the 1.8 GB target on 8 GB iPhones.
- **Depth filtering**: host filtering is confidence-quantile + depth-range only; the
  Mac pipeline's multi-view depth consistency filter is not ported (Kit-B TSDF does
  free-space carving and confidence weighting).
- **USDZ**: exported via `MeshExportService` (ModelIO); if it fails the run still returns
  `glbURL` and `usdzURL == nil`, with the error in `report.json`.
- **Minimum frames**: 12 (matches Capture guidance and config C `max_frames`); the model
  itself needs at least the 8-frame prefix.
- Core AI `.aimodel` AOT compilation and runtime execution require macOS 27 / iOS 27
  (Xcode 27 SDK); none of this directory compiles on Linux.
