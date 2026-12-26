# Running LingBot-Map 2.0 on iPhone — Clean-Room Plan

**Status:** proposal for implementation · 2026-12-26  
**Replaces:** the removed Swift/CoreML "Tier A" iPhone stack (monocular Depth Anything + Vision masks + VIO fitting + MVS/TSDF + floor-plan heuristics)  
**Target:** offline iPhone reconstruction with the **same LingBot-Map 2.0 Base Streaming** model that now runs on the Mac engine, in **≤ 2 minutes per scan**, without a Mac or NVIDIA GPU.

---

## 0. Target contract

| Item | Target |
| :--- | :--- |
| Baseline device | iPhone 17 — A19, 16-core Neural Engine (~35 TOPS reported), 8 GB RAM, 68.2 GB/s, iOS 27.x |
| Stretch device | iPhone 17 Pro / iPhone Air — A19 Pro, 12 GB RAM (larger resolution/frame configs) |
| Input | `.formline` capture session: 16–24 selected RGB keyframes (multiples-of-16 processing size), ARKit VIO poses + intrinsics + gravity |
| Output | Posed depth maps + textured mesh (GLB/USDZ) + confidence; optional point cloud |
| Latency (end-to-end) | **p95 ≤ 120 s** on iPhone 17; target 45–90 s; includes preprocess, inference, fusion, export |
| Peak memory | **≤ 1.8 GB `phys_footprint`** target / 2.2 GB hard cap (iPhone 17, 8 GB) |
| Quality gate | Within 1.0 dB masked PSNR, 0.02 masked SSIM, 2 pts F1@5 cm, +10 % pose ATE of native FP16 iPhone run; calibrated against Mac `mac_lite` |
| Reliability | 13/13 real scenes; 3-run latency variance < 5 %; no `.critical` thermal in a single scan; 30-scan soak without jetsam |
| Not required | Real-time streaming preview, LiDAR, cloud, App Store commercial distribution |

**Licence note:** LingBot-Map 2.0 code/weights are **CC BY-NC 4.0** with DINOv3/FAIR non-commercial components. This is a research/personal build. Do not ship the weights commercially or bundle them in an App Store binary without checking upstream terms.

---

## 1. What was purged, and why this plan starts from zero

The old iPhone tier was an accumulation of single-image depth heuristics (DA3/DA2 CoreML + foreground masks + RANSAC metric scaling + sparse tracker + 4-DoF pose graph + TSDF + DXF/SVG room extraction). It shared nothing with the Mac engine except the `.formline` session, and the iOS target did not even compile from the public tree (references to a missing `ScanLibraryStore`, git-ignored model paths in `project.yml`). It has been removed from the repository, history, release and tags.

The new iPhone path is intentionally **one model, one session, one fusion step**:

```
.formline capture  →  LingBot-Map 2.0 on-device (Core AI)  →  confidence-filtered depth + poses  →  Sim(3) anchor to VIO  →  TSDF/mesh/texture  →  GLB/USDZ
```

No monocular depth model, no segmentation, no heuristics for scale before the transformer.

---

## 2. Model reality check (measured from the released checkpoint)

Source: `robbyant/lingbot-map-v2-base-streaming/model.safetensors` (SHA-256 in upstream config; 4,627,343,400 bytes, all FP32 tensors).

### 2.1 Parameters and weight footprint

| Component | Params | Share | FP16 size |
| :--- | ---: | ---: | ---: |
| DINOv3 ViT-L/16 image encoder — 24 blocks, dim 1024, 16 heads, 4 storage tokens + CLS | 302.4 M | 26.1 % | 0.605 GB |
| Frame blocks — 24 alternating blocks (per-frame attention over 5 special + P patches) | 302.4 M | 26.1 % | 0.605 GB |
| Global blocks — 24 blocks (causal cross-frame attention, produces the KV cache) | 302.4 M | 26.1 % | 0.605 GB |
| Camera head — 4 iterations × 4 trunk blocks, dim 2048 (weights reused across iterations) | 216.2 M | 18.7 % | 0.432 GB |
| DPT depth head — layers {4, 11, 17, 23}, dim_in 2048, features 256 | 32.7 M | 2.8 % | 0.065 GB |
| Patch embed / norms / tokens / misc | 0.8 M | 0.1 % | 0.002 GB |
| **Total** | **1,156.8 M** | 100 % | **2.31 GB** |

- The checkpoint is stored FP32 (4.63 GB); FP16 is 2.31 GB. `model_weights.pt` has the same parameter count.
- There are **342 weight matrices ≥ 4,096 elements** (`Linear`/`Conv`), across 3 × 24 blocks + camera head + depth head.
- **FP16 does not fit** alongside KV cache, activations, and the OS on an 8 GB iPhone. Weight compression is mandatory, not optional.

### 2.2 Token geometry (inputs must be multiples of 16)

`P = (W/16)·(H/16)` patches per frame; each frame adds **5 special tokens** (1 camera + 4 register). `T = P + 5` tokens per frame enter the global blocks. The DINOv3 encoder separately uses `P + 5` tokens (1 CLS + 4 storage).

| Processing size | Patches P | Tokens/frame T | Notes |
| :--- | ---: | ---: | :--- |
| 224 × 128 | 112 | 117 | minimum viable / thermal fallback |
| 256 × 144 | 144 | 149 | **baseline candidate** |
| 320 × 192 | 240 | 245 | quality candidate |
| 384 × 224 | 336 | 341 | Mac Lite/INT4 size |
| 512 × 288 | 576 | 581 | Mac Heavy size (too large for phone) |

### 2.3 Sequence / KV-cache geometry

Upstream config: `scale_frames = 8` (initialization prefix — **mandatory**, trained into the model), `sliding_window = 64`, `max_frames = 1024`.

Active cached tokens at frame count `N` (window `W`, when `W ≥ N − 8`):
```
tokens_cache = N · P + 5 · N            # patch tokens for prefix(8) + window(W) frames, + 5 special tokens for every committed frame
```
Each cached token costs `24 layers × 1024 dims × 2 (K,V) × 2 bytes = 96 KiB` in FP16. With upstream `W = 64`, the cache is many GB — unusable on a phone. The phone config must shrink `W` to 4–8 and keep `N ≤ 24`.

FP16 KV cache in MiB (window = N − 8, i.e. all post-prefix frames in window):

| Size | N = 12 (win 4) | N = 16 (win 8) | N = 24 (win 16) |
| :--- | ---: | ---: | ---: |
| 224 × 128 | 132 | 176 | 263 |
| **256 × 144** | **168** | **224** | 335 |
| 320 × 192 | 276 | 368 | 551 |
| 384 × 224 | 384 | 512 | 767 |
| 512 × 288 | 654 | 872 | 1,307 |

With a smaller window (e.g. 24 frames, W = 8): `tokens = 16·P + 5·24`; at 256×144 that is 2,424 tokens → 227 MiB. Special tokens are kept for all committed frames, patches only for prefix + window.

### 2.4 Compute ordering (estimates to validate on device)

Per online frame (N = 16 cache assumed, excluding camera/depth heads):
- Linear work of the three 302 M stacks: `2 × 907 M × T` FLOPs; global attention: `24 × 2 × 2 × T × (16T) × 1024`.
- 256×144: ~305 GFLOP/frame; 8-frame prefix prefill ~2.3 TFLOP; a 16-frame scan ≈ **4.7 TFLOP** total plus camera/depth heads.
- 320×192: ~539 GFLOP/frame; 24-frame scan ≈ **12 TFLOP**.
- Camera head: tiny FLOPs, but 216 M weights × 4 iterations of weight reads per call — **batch all frames through it once** (with a prefix-causal mask matching streaming) instead of once per frame, or amortise across chunks.
- A19 ANE peak is ~35 TOPS FP16 (reported); sustained efficiency on a transformer with SDPA/RoPE/LayerNorm is the unknown. At 15–30 % utilization, 4.7 TFLOP is **~10–30 s of pure ANE compute**; realistic end-to-end (preprocess + memory traffic + fusion + export) is the 45–90 s target. Measure, don't assume.

### 2.5 Weight-compression ladder (for 1.157 B params)

| Recipe | Effective bits/weight | Raw weight size | Comment |
| :--- | ---: | ---: | :--- |
| FP16 | 16 | 2.31 GB | parity baseline; over budget with KV |
| INT8 symmetric per-channel (`coreai-opt` `presets.w8()`) | ~8 | 1.16 GB | safe first compression; +scales |
| INT4 affine per-block 32 (`presets.w4_per_block()`, `PerBlockGranularity(block_size=32)`) | ~4.25–5 | 0.62–0.72 GB | scales/metadata included; 4-bit weight-only |
| MXFP4 per-block 32 (E2M1 values + E8M0 scales) | ~4.25 | ~0.62 GB | supported by `coreai-opt` (`torch.float4_e2m1fn_x2`, `scale_dtype=torch.float8_e8m0fnu`) |
| 4-bit palettization, per-grouped-channel, group 32 (FP16 LUTs) | ~12 (4 + 8 LUT) | ~1.74 GB | 16-entry FP16 LUT per 32 weights; fine granularity but LUT overhead is high |
| 4-bit palettization, group 64 (FP16 LUTs) | ~8 (4 + 4 LUT) | ~1.16 GB | same size as INT8 unless LUT entries are also quantized |
| 4-bit palettization with INT8 LUTs (`joint_compression`), group 32 / 64 | ~8 / ~6 | ~1.16 / ~0.87 GB | quantized LUT halves LUT overhead; check accuracy |
| Mixed precision (planned) | **~4.5–5.5** | **~0.65–0.80 GB** | bulk 4-bit/FP4, sensitive layers 8-bit/FP16 |

> Always report `coreai_opt.inspection.bits_per_weight()`; never quote just the bit-width. Parameter volume is dominated by MLP/QKV linears, so sensitivity-guided mixed precision is the safe way to get under 0.85 GB.

---

## 3. On-device stack decision

### Primary: Core AI (iOS 27+ / macOS 27+ toolchain)

As of December 2026 Apple's forward path for neural inference is **Core AI**, with Core ML kept for compatibility:

| Piece | Role |
| :--- | :--- |
| `coreai-torch` 0.4.x | `torch.export` → `AIProgram` → `.aimodel`; `TorchConverter.add_exported_program(..., input_names, output_names, state_names)`; handles SDPA and common ops; `get_decomp_table()` for decomp; custom Metal kernels/lowerings when an op is missing |
| `coreai-opt` 0.6.x | PyTorch-native compression before export: `Quantizer` / `QuantizerConfig` (`presets.w4()`, `w4_per_block()`, `w8()`), mixed precision per module/op, calibration mode, FP4/FP8 specs, `KMeansPalettizer`, `KVCacheQuantConfig`, QAT schedules; `bits_per_weight()` inspector |
| Swift `CoreAI` framework | `AIModel(contentsOf:)` → `loadFunction(named:)` → `InferenceFunction.run(inputs:states:outputViews:)` async; `NDArray` + `MutableView` (zero-copy); **states** are in-place mutable `NDArray`s passed via `InferenceFunction.MutableViews` under `consume`; output views avoid allocations |
| Deployment | `.aimodel` is specialized per device at load time; use ahead-of-time compile / `AIModelCache` and prewarm outside interactive UI; model asset lives on disk (not in app binary) |

Key development rules learned from shipping Core AI/Core ML transformers (`coreai-torch` docs & community reports):
- Only intended KV buffers become states: `register_buffer(...)` + in-place mutation in `forward()`. **Any in-place mutation of a user input turns it into a state** — clone or use out-of-place ops.
- Always pass explicit `input_names`, `output_names`, `state_names` and assert the descriptor in Swift (`function.descriptor.stateNames`); the converter checks counts but cannot detect reordering. Use an asymmetric canary test on first integration.
- Keep shapes static (resolution, token counts, cache capacity). Dynamic dims only where tested; avoid dynamic reshape/gather/scatter/roll in the hot path.
- State/cache trailing dimensions should be multiples of 32/64 (power-of-two where possible); pad capacity and mask unused slots.
- Test stateful vs stateless cache I/O empirically on the target device. If in-place states compile or schedule poorly on ANE, use the same chunk graph with the cache as ordinary fixed-shape inputs/outputs and let the host swap buffers.

### Fallback: Core ML 9.0 (only if iOS 18–26 support is required)

- `coremltools` 9.0 (`mlprogram`, iOS 18+ `ct.StateType`/`MLState`, iOS 26 deployment target).
- On iOS 18–26, `MLState` in-place updates are repeatedly reported to fail ANE compilation (Core ML error −14) or fall back to CPU/GPU. The proven pattern there is **stateless**: fixed-shape KV caches as ordinary inputs/outputs, updated with `slice_update`/concat-and-slice, one model per layer chunk, cache dims padded to powers of two. Keep this as a contingency, not the primary plan.
- Core ML also supports 4-bit palettization (per-grouped-channel, group 16/32/64) and per-block INT4 quantization; the same compression logic applies, but Core AI has the richer FP4/FP8/mixed-precision tooling and the newer runtime.

### Not chosen

- **MLX Swift** — Mac-oriented; model port effort is comparable and there is no ANE path.  
- **ExecuTorch / ONNX Runtime** — CoreML delegate lacks the direct state/specialization control needed here.  
- **Custom Metal kernels only** — no ANE; reserve for isolated ops if Core AI coverage demands it.

---

## 4. Runtime architecture

### 4.1 Capture and frame selection (new minimal capture app)

Reuse the `.formline` format (`docs/FORMLINE_SESSION.md`): RGB JPEG frames + `frames.jsonl` (VIO `cameraToWorld`, intrinsics, gravity, timestamps, sharpness, motion deltas). ARKit `ARWorldTrackingConfiguration`, **never** `sceneDepth`/`smoothedSceneDepth`.

- Capture **24–32 candidate keyframes** with guidance; select **16–24** for inference.
- First 8 selected frames = model prefix: they stay in cache forever, so they should span the strongest sweep of the scene (not 8 nearly identical frames). Guide the user to move continuously at capture start.
- Online frames: keep baseline controlled (roughly 10–25 % overlap between consecutive selected frames); the model is causal streaming and was trained on video-like motion. Big jumps degrade it.
- Processing size: cover-resize + centre-crop to a multiple of 16 (`cv2` semantics: scale = max(outW/rawW, outH/rawH), centre crop, area resize). Store crop metadata to map depth back to the raw frame. Upright JPEGs mean no orientation branch.

### 4.2 Model partitioning (functions inside `.aimodel` assets)

Everything is fixed-shape per function; layer chunks keep peak working set and compile time manageable, and give ANE-friendly islands (on-chip SRAM working set matters; avoid multi-hundred-MB single ops).

| Function | Inputs | Outputs | Weights | Notes |
| :--- | :--- | :--- | ---: | :--- |
| `frame_encoder` | RGB `[n, 3, H, W]` fp16 (n = 1–4, or fixed 4) | tokens `[n, P, 1024]` | 302 M | DINOv3 patch conv + 24 encoder blocks + final norm; per-frame independent; batch frames to reuse weights |
| `stream_chunk_k` (k = 0…5; 4 layers each) | tokens `[n, T, 1024]`, RoPE cos/sin tables for current frames, KV cache(s) | tokens `[n, T, 1024]`, features at layers 4/11/17/23 (`frame_tokens‖tokens` → `[n, T, 2048]`), camera token `[n, 2048]` at layer 23, updated KV | ~100.8 M each | 4 alternating frame blocks + global blocks per chunk; global blocks read/write the KV cache |
| `camera_head` | camera tokens `[N, 2048]` (all selected frames), camera KV cache | raw pose_enc `[N, 9]` | 216 M | 4 iterations × 4 trunk blocks; runs once per scan using prefix-causal mask that reproduces upstream streaming (prefix frames attend within prefix; frame i > 8 attends frames ≤ i). Verify parity; if batch mask is risky, run prefix + one call per online frame |
| `depth_head` | 4 feature tensors `[n, T, 2048]` (head strips the 5 special tokens) | raw depth logits `[n, 1, H, W]` + confidence logits `[n, 1, H, W]` | 32.7 M | run at the end in frame batches (independent across frames); host applies `exp` / `expm1` and clamp in FP32 |

Export/precision handling:
- **RoPE**: patch `WanRotaryPosEmbed` complex tensors (`complex128/64`) to real cos/sin tables in FP16/FP32 supplied as function inputs (precomputed on host per frame position) or baked constants for the fixed DINOv3 encoder grid. Never put complex tensors in the graph.
- **DINOv3 encoder**: fold `LinearKMaskedBias` bias mask into the QKV bias at export; fold LayerScale into downstream weights where possible; keep LayerNorm eps explicit.
- **Heads**: export raw pre-activation values. `depth_head` uses `exp` and `expp1` — decode on CPU/GPU in FP32 to avoid FP16 overflow near boundaries. Camera pose activation (`activate_pose` / `decode_predictions`) also on host.
- **Static graph hygiene**: remove autocast/CUDA branches, dropout, dynamic `if training`; replace dynamic concatenations with fixed layouts; use `n` as a single dynamic export dim only if `TorchConverter` handles it cleanly — otherwise separate fixed-shape `prefill` (n = 8) and `step` (n = 1) functions, or n = 2 for frame batching.
- **Decomposition**: `torch.export.export` → `.run_decompositions(coreai_torch.get_decomp_table())` → `TorchConverter.add_exported_program(...).to_coreai()` → `AIProgram.save_asset("chunk_k.aimodel")`. If `slice_update` mutation gets functionalized away, apply the documented `remove_functionalization` fix (check `coreai-torch` docs) before conversion.
- Ship a small `manifest.json` (function names, input/output/state names, shapes, dtype, resolution, frame count, window, asset hashes, model version). The Swift runtime validates against `function.descriptor`.

### 4.3 KV cache layout and update

- Cache per chunk: `k_cache` and `v_cache` shaped `[L_chunk, cap_tokens, 1024]` FP16 (or `[L_chunk, 16, cap_tokens, 64]` if SDPA layout wants heads first — pick what lowers cleanly). `L_chunk = 4`.
- **Token layout in cache** (matching upstream semantics):
  - prefix patch tokens: frames 0…7, always resident;
  - sliding-window patch tokens: last `W` committed frames after prefix;
  - special tokens (5 per frame) for **all** committed frames, packed in chronological order.
- Capacity: `cap = round_up_64(8·P + W·P + 5·N_max)` (e.g. 256×144, N=16, W=8 → 2,384 → pad to 2,432/2,560; keep 64-aligned; test powers-of-two alignment constraint on device). Mask unused slots with additive −1e4 mask so SDPA output is exact; do not rely on zero padding without mask.
- Update strategy options, in preference order:
  1. **Core AI states**: in-place region write at a static slice offset derived from a scalar `write_pos`? Dynamic slicing may lower poorly on ANE. Safer: in-graph **concat-and-slice**: cache output = `concat([cache, new_k])[..., -cap:, :]` (fixed slice, one concat per chunk) — moving the sliding boundary is a static slice; prefix is protected by concatenating `[prefix fixed, window shifted, new]` from separate state slices or masking overflow slots. Even simpler: keep prefix state separate (`k_prefix [L, 8·T, 1024]`) and window state (`k_window [L, cap_window, 1024]`), each updated with fixed concat/slice; attention concatenates them plus a third `k_special` state (`[L, 5·N_max, 1024]`) — 3 states per chunk, 18 total, or pack K/V pairs into fewer tensors.
  2. If states are slow/broken on device: same tensors as ordinary inputs/outputs; host swaps references. Cost is a few MB memcpy/hand-off per chunk; negligible versus compute.
- Keep the **per-scan state reset**: allocate fresh `NDArray` states at scan start (zeros) and never reuse across scans.
- State sizes (FP16, all 24 layers): equals the table in §2.3. Per 4-layer chunk: 1/6 of that (e.g., 37 MiB at 256×144/N=16). Per-call KV bytes touched per online step ≈ 2 × 37 MiB read/write = 148 MiB → ~74 MiB/chunk? (K+V each chunk read + written) — measure; at 68 GB/s this is a few milliseconds of raw bandwidth, not the bottleneck.

### 4.4 Sequence modes and per-scan flow

Two phase functions per chunk (or one dynamic-n function):

1. **Prefix prefill** — n = 8 frames:
   - `frame_encoder` on 8 frames (2 batches of 4);
   - streaming chunks k = 0…5 on all 8 frames at once with full bidirectional attention within the prefix, writing prefix patch + special KV and collecting layer features {4, 11, 17, 23};
   - `camera_head` prefix pass (8 poses).
2. **Online steps** — for each frame i = 8…N−1:
   - `frame_encoder` on 1 frame (or collect features for 4 frames in one call? The model is causal: each step's global attention depends on previous step's K/V, so global chunks run per frame; frame encoder is independent and can batch 4 frames ahead);
   - streaming chunks k = 0…5 on 1 frame, update KV, collect features;
   - `camera_head` step for frame i (or deferred batched causal pass — see above).
3. **Heads** — `depth_head` batched 2–4 frames over the collected features; `camera_head` batched if chosen.
4. **Host post** — decode depth/conf; Sim(3) align to ARKit VIO; filter; fuse; export.

Optimisations once working:
- Skip depth for frames that fusion will drop (low sharpness/coverage) — depth head is cheap, do after selection.
- Depth-head chunking if activation memory spikes at n = 4.
- Overlap frame encoder of frame i+1 with streaming step i via async `CoreAI` tasks (Core AI inference function can be called concurrently; keep separate states per stream).

### 4.5 Host math to port from `mac_engine/lingbot_mps.py`

Already present and tested on Mac — port to Swift/Accelerate:
- cover-resize/crop metadata and uncrop (`cover_resize_with_crop_meta`, `uncrop_depth_to_raw`);
- `umeyama_sim3`, `align_poses_and_depths`, `align_windowed_sim3` (window ±4 frames, clamped local scales, 3-frame median) — use the same conventions: LingBot OpenCV c2w vs `.formline` OpenGL c2w (`diag(1,−1,−1,1)`);
- anchors: ARKit VIO poses give metric scale and gravity; apply global Sim(3) and per-frame windowed Sim(3) to depth maps; compare to Mac `mac_engine/lingbot_mps.py` outputs for parity;
- fusion parameters from `mac_engine/mesh_and_texture.py`: confidence-filtered depth, multi-view filter, TSDF truncation, etc.

### 4.6 On-device fusion and texturing

- Inputs: aligned metric depths, confidences, poses, intrinsics, RGB frames, masks not needed.
- Filter: confidence threshold (e.g. top 80–90 %), optional 3×3 patch consistency across neighbouring frames (cheap in Metal; improves completeness), remove sky/background via depth range/confidence.
- TSDF: uniform grid sized from camera bounding box: object 160³–192³ at 4–8 mm voxels; room 256³–320³ at 20–40 mm. Weight by confidence; truncate at 3 voxels; use Metal compute (or Accelerate vDSP) with FP32. Memory: 320³ × 4 bytes ≈ 131 MB distance + 65 MB weights; fine.
- Surface Nets + Taubin smoothing (2 passes) + largest component; decimate to target triangles (quadric or simple edge-collapse); UV atlas 1024²/2048²; texture from best-view projection with visibility test (depth buffer) and red-channel confidence; export GLB/USDZ via ModelIO/GLTFKit; optionally OBJ.
- Budget: 5–20 s for fusion/texturing on A19 GPU; guard memory.
- Quality gate with existing evaluators: masked PSNR/SSIM via Blender renders, Chamfer/F1@5 cm on `real_04/05/06` from `eval/scripts/eval_conference.py`.

### 4.7 Runtime memory budget (Config A: 256×144, N = 16, W = 8)

| Item | Target |
| :--- | ---: |
| Compressed weights (mixed ~4.5–5.5 bpw) | 0.65–0.80 GB |
| KV cache FP16 (2,384 tokens) | 0.22 GB |
| Activations / feature maps (features for 16 frames: 16×4×149×2048×2 B ≈ 39 MB + chunk working buffers) | 0.15–0.30 GB |
| Core AI runtime / CUDA-free framework overhead / SwiftUI/app | 0.25–0.35 GB |
| **Peak `phys_footprint` target** | **≤ 1.8 GB** (hard cap 2.2 GB) |

If over budget: quantize/compress KV cache (`KVCacheQuantConfig`), release encoder models before fusion, run depth head one frame at a time, chunk layers into 8 chunks.

### 4.8 UX and device behaviour

- New SwiftUI/Swift 6 app under `ios/` (clean slate; capture-only foundation can use the `.formline` spec):
  1. **Capture**: ARKit RGB + VIO; step guidance "start sweep (8 prefix frames) → orbit/walk → finish"; enforce 24–32 candidates/16–24 selected; keep motion gentle.
  2. **Prepare model** (first run only): download/verify `.aimodel` assets + manifest (Application Support, checksums); trigger specialization/AOT compile with progress; never block interactive UI without explanation.
  3. **Reconstruct**: staged progress from runtime callbacks (`Frame features i/N`, `Streaming layer chunk k/6 frame i/N`, `Depth & pose`, `Fusion & texture`, `Export`); ETA from measured per-stage ms; cancel immediately frees states/models.
  4. **Result**: viewer + GLB/USDZ share; "Reconstruct on Mac" remains available by exporting `.formline` for the existing `mac_engine.server` (optional fallback for older phones).
- Thermal/memory: observe `ProcessInfo.thermalState`; on `.serious` finish current scan with Config C asset (if preloaded) or pause between scans; `.critical` cancel gracefully; `autoreleasepool` around per-frame loops; stream frames from disk one at a time (already the `.formline` model).
- Offline only; camera + local files; no analytics.

---

## 5. Conversion and compression workflow (Phase 1–4 detail)

### 5.1 Repository additions (Phase 1)

```
tools/lingbot_iphone/
├── README.md
├── fetch_weights.py            # download + verify base-streaming checkpoint (not committed)
├── reference.py                # loads upstream model; export-friendly wrapper (no FlashInfer/CUDA)
├── export_coreai.py            # torch.export → coreai-torch → chunk .aimodel assets + manifest
├── compress_coreai.py          # coreai-opt recipes (w8, w4_per_block, mxfp4, mixed, QAT)
├── sensitivity.py              # per-module sensitivity + bits_per_weight report
├── eval_parity.py              # PyTorch vs Core AI on Mac (tokens/depth/pose/mesh)
└── manifest.py                 # shared schema for assets/runtime
ios/
├── PhotoPhantom/               # new SwiftUI app (Phase 5)
│   ├── Capture/                # ARKit capture → .formline
│   ├── CoreAI/                 # LingBotRuntime.swift, AssetManifest, tensor helpers
│   ├── Fusion/                 # TSDF, SurfaceNets, Texture, Export
│   └── Tests/
eval/scripts/eval_iphone.py     # iPhone benchmark results → metrics tables (new)
```

### 5.2 Reference wrapper (PyTorch, export-friendly)

Starting point derived from `mac_engine/lingbot_mps.py` + upstream `gcr_stream.py`:
- Load upstream `GCRStream.from_pretrained("robbyant/lingbot-map-v2-base-streaming")` (BF16 on Mac; CPU/FP32 for reference).
- Build a deterministic sequence engine in pure PyTorch that matches upstream streaming exactly for N frames:
  - store caches per layer as tensors (prefix + window + specials), not FlashInfer pages;
  - implement `stream_step(tokens)` for n = 1 and `prefill(tokens)` for n = 8 using the same `pack_tokens/unpack_tokens`, RoPE tables, and `F.scaled_dot_product_attention`;
  - verify by running upstream `GCRStream` on CPU/GPU for a fixed 16-frame input (needs CUDA for upstream; alternatively trust the MPS port's outputs and compare against it) and compare pose/depth outputs after alignment (tolerance: tokens ~1e-3 FP16, depth relative < 1%, pose ATE delta < 1 mm).
- Replace complex tensors with precomputed cos/sin inputs; fold masked QKV bias; use out-of-place ops; no in-place mutation of user inputs (KV buffers are the only mutable buffers).
- Recommended split for export:
  - `encoder`: DINOv3 patch embed + 24 blocks + norm, input `[n,3,H,W]` → `[n,P,1024]`; use dynamic `n ∈ {1,4,8}` if clean, else fixed n=1 and n=4 assets;
  - `chunk_k` × 6: each owns layers `4k…4k+3` (frame block → global block), input tokens `[n,T,1024]`, RoPE tables for frame positions, KV states for 4 layers; outputs tokens, optional feature heads (`layer 4, 11, 17, 23`) and camera token at layer 23; `n = 1` (online) and `n = 8` (prefill) functions with the same weights — verify `TorchConverter` multi-entrypoint or duplicate assets (weights may not be shared across functions; measure size);
  - `camera_head`: input camera tokens `[N,2048]`, outputs raw pose `[N,9]`; 4 iteration loop unrolled over shared trunk weights;
  - `depth_head`: inputs 4 feature tensors `[n,P? ,2048]` per frame (note: features are stored at token length T with specials; head strips the first 5 specials to P and reshapes H/16×W/16), outputs raw depth/conf logits `[n,1,H,W]` or patch-level; unroll DPT upsample layers; keep conv/upsample shapes static.
- Per-function manifest entries: `name`, `entrypoint`, `inputs[{name,shape,dtype}]`, `states[{name,shape,dtype}]`, `outputs[...]`, `chunk_layers`, `grid_wh`, `tests` (hash).

### 5.3 Quantization sweep (with `coreai-opt`)

Run on the **PyTorch reference wrapper before conversion** (per coreai-opt workflow), finalize for Core AI backend, then export with `coreai-torch`; validate each step on Mac and then device.

| Step | Recipe (start) | Target | Gate before next step |
| :--- | :--- | :--- | :--- |
| Q0 | FP16 cast (`cast_to_16_bit_precision`) | parity | depth rel error < 1 %, pose ATE Δ < 5 mm / 0.5°, already on device |
| Q1 | `QuantizerConfig.presets.w8()` on Linear/Conv, skip norms/embeddings | ~1.16 GB | quality within 0.2 dB PSNR / 1 % ATE of Q0 |
| Q2 | weight-only INT4 per-block 32 (`presets.w4_per_block()` / `QuantizationSpec(dtype=torch.int4, granularity=PerBlockGranularity(block_size=32))`) and MXFP4 (`float4_e2m1fn_x2`, block 32, E8M0 scale) on bulk linears | 0.62–0.72 GB | full-model quality within gate; record bpw |
| Q3 | mixed precision: sensitivity ordering on 32–64 calibration sequences (from `eval/real_360/sessions`), 4-bit bulk MLP/QKV, 8-bit boundary blocks/camera trunk, FP16 patch embed, norms, first/last encoder blocks, depth head proj | 0.65–0.80 GB | gates in §7 |
| Q4 | activation quantization (only if latency gate fails): W8A8 / FP8 activations with `calibration_mode()` on 64–128 frames; skip softmax/concat/norm via `op_type_config` | — | latency gain ≥ 1.3×, quality gate |
| Q5 | KV cache quant (`KVCacheQuantConfig`, INT8) if memory-bound | −50 % KV | PSNR/ATE gate |
| Q6 | QAT (`DKMTrainingSpec` / quantizer QAT schedule) only if Q2/Q3/Q4 fail gates; fine-tune highest-sensitivity blocks with depth L1 + confidence BCE + pose L1 | — | recover ≥ 80 % of FP16 gap |

Practical notes:
- `coreai-opt` presets: `QuantizerConfig.presets.w4()`, `.w4_per_block()`, `.w8()`; YAML configs are useful for reproducible recipes; `without(nn.LayerNorm, ...)` to keep sensitive ops FP16; `only_for(nn.Linear, nn.Conv2d)`.
- `KMeansPalettizer` (`KMeansPalettizerConfig.presets.w4/w6/w8`) is an alternative for ANE; always inspect effective bpw accounting for LUT entries, and try `enable_per_channel_scale` / per-grouped-channel granularity.
- Calibration data must be real `.formline` frames at the target resolution, covering both object and room mode, including low-texture surfaces.
- Finalize each quantizer to Core AI backend (`quantizer.finalize(backend=opt.ExportBackend.CoreAI)`), then `cast_to_16_bit_precision` the exported program, then `TorchConverter`.

### 5.4 Export and validation sequence

1. `reference.py`: run on M5; save golden outputs for 2 fixture sequences (object + room) at 256×144 and 320×192: per-frame token sums, pose_enc, depth, conf.
2. `export_coreai.py`: export all functions (FP16 first) to `models/iphone_lingbot2/fp16/*.aimodel` + manifest. Run `coreai-torch` on Mac; check no unsupported op errors. If an op fails, prefer graph rewrite; otherwise register a Metal kernel/lowering via `coreai-torch` custom kernel API.
3. `eval_parity.py`: execute `.aimodel` via Core AI runtime on Mac vs golden outputs (host-side float64 decode both); assert tolerances. Inspect per-function latency with Xcode Core AI performance report / Instruments on Mac and then on iPhone.
4. Compress + re-export (Q1…Q3); rerun parity + quality metrics on the eval sessions (Mac Core AI first, then device).
5. Manifest asset set for device: per function × precision tier (Config A/B/C share functions; resolution changes token count and shapes → separate assets per resolution; window/capacity can be selected at runtime if cache tensors are explicit I/O).

---

## 6. Configuration candidates (decide in Phase 3)

| Config | Size | N frames | Window W | KV FP16 | Weight target | Est. inference FLOPs | Target use |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **A — default** | 256×144 | 16 (8+8) | 8 | 224 MiB | ~0.7 GB | ~4.7 TFLOP | iPhone 17 baseline, ≤ 120 s p95 |
| **B — quality** | 320×192 | 16–24 | 8 | 368–551 MiB | ~0.7 GB | ~8.9–12 TFLOP | iPhone 17 Pro / Cool phone, second pass |
| **C — light** | 224×128 | 12 (8+4) | 4 | 132 MiB | ~0.6–0.7 GB | ~2.5 TFLOP | thermal fallback, low-memory phone |

Prefix is always 8 unless the model is retrained. Keep window ≤ 16; measure the quality drop from shrinking 64 → 8 on the matched scenes before locking config A.

---

## 7. Acceptance gates and measurement protocol

Datasets: the 13 real sessions already used by the Mac evaluation (Tanks and Temples ×6, Nerfstudio ×1, BOP YCB-V ×4, ARKitScenes ×2). Split calibration (e.g. `tat_family`, `real_04`, `real_05`) vs hold-out (the rest) and never tune on hold-out.

| Gate | Threshold |
| :--- | :--- |
| Numeric parity: Core AI FP16 vs PyTorch MPS/Mac reference | depth median relative error < 1 %; pose ATE delta < 5 mm / 0.5°; rendered PSNR delta < 0.2 dB |
| Compressed vs FP16 (same config) | masked PSNR Δ ≤ 1.0 dB; masked SSIM Δ ≤ 0.02; F1@5 cm Δ ≤ 2 pts; pose ATE ≤ +10 % |
| vs Mac `mac_lite` reference | quality within the above envelope on hold-out scenes; no catastrophic scene (< −3 dB) |
| Latency | p95 ≤ 120 s end-to-end on iPhone 17 Config A; report per-stage breakdown (preprocess / encoder / streaming / heads / anchor / fusion / export) |
| Memory | peak `phys_footprint` ≤ 1.8 GB target (hard fail > 2.2 GB); no jetsam over 30 scans |
| Thermal / battery | ≤ `.fair` at end of a scan; 5 back-to-back scans never `.critical`; latency degradation < 20 % at run 5 |
| Reliability | 13/13 scenes complete; 3 repeats per scene latency CV < 5 % |
| Usability | first-run model preparation communicates progress; scan cancel works; share produces valid GLB/USDZ |

Instrument with `os_signpost` + Xcode Instruments; export a JSON report per run (per-function latency, peak memory, thermal state, config, asset hashes). Keep the Mac `eval/scripts/eval_conference.py` as the metric reference.

---

## 8. Phased delivery plan

| Phase | Work | Deliverables | Exit gate | Effort |
| :--- | :--- | :--- | :--- | ---: |
| **0 — Purge** | Remove old iPhone tier, docs, paper, release, tags; clean README/docs | this repo state | remote has only Mac engine + plan | done |
| **1 — Reference & export plumbing** | `reference.py` exact streaming engine; golden outputs; export graph hygiene (RoPE, bias mask, raw heads); chunk split; manifest | `tools/lingbot_iphone/` scripts; golden fixtures; PyTorch parity | tokens/depth/pose match upstream/MPS pure-PyTorch; exportable graph | 2–3 d |
| **2 — Core AI FP16 chunks** | `TorchConverter` export; Mac Core AI validation; iPhone model-viewer compile check; performance report (ANE placement); initial device timing | FP16 `.aimodel` assets; parity report; per-chunk timing | gates Q0; ANE plan for SDPA/linear chunks | 3–4 d |
| **3 — Sequence geometry sweep** | Sweep sizes {224×128, 256×144, 320×192}, N {12,16,24}, W {4,8}, config A/B/C; pick product configs on Mac and spot-check iPhone | sweep JSON + decision | quality/latency projections meet gates | 2–3 d |
| **4 — Compression sweep** | Q1–Q3 (and Q4/Q5/Q6 only if gates fail); calibration set; sensitivity report; finalize mixed recipe | compressed `.aimodel` set; bits-per-weight + quality/latency table | compressed gates + latency gate on iPhone | 4–5 d |
| **5 — iPhone app + runtime** | New `ios/` app: capture `.formline` + selection; Core AI runner (async, `MutableViews` states, progress, cancel, thermal); asset download/cache; result viewer | runnable TestFlight-style local build; runtime tests | end-to-end inference on device within memory/latency target | 5–7 d |
| **6 — Fusion & export** | Confidence filter, sim3 anchor (Swift), TSDF, Surface Nets, decimate, texture, GLB/USDZ; integrate into runtime; UI result | `Fusion/` module + viewer | mesh metrics meet gates; fusion ≤ 25 s | 4–6 d |
| **7 — Evaluation & polish** | Full 13-scene device suite, 30-scan soak, docs (`docs/IPHONE_RESULTS.md`), CI/lint, README update | results JSON + README; tagged release (if desired) | all §7 gates | 3–4 d |

Critical path: Core AI operator coverage and state/cache performance (Phases 2/4), then on-device memory (Phase 5). Total ~4–5 focused weeks. Phases can start with Phase 1 immediately; no dependency on Apple beyond a Mac with Xcode 27 + a provisioned iPhone running iOS 27.

---

## 9. Risks and fallbacks

| Risk | Likelihood | Impact | Mitigation |
| :--- | :---: | :---: | :--- |
| Core AI lacks an op (RoPE layout, SDPA variant, DPT upsample) or lowers it off ANE | Medium | High | Rewrite graph to supported equivalents; split kernels; `coreai-torch` custom Metal kernel/lowering; fall back to Core ML 9 path if unavoidable |
| In-place state update slow/rejected on ANE | Medium | High | Explicit KV input/output + concat/slice; pinned/tested shapes; per-chunk states; verify with Xcode performance report |
| Memory jetsam (8 GB device) | Medium | High | Config A/C; 4-bit mixed weights; KV quant; 4-layer chunks; release stage memory; `phys_footprint` CI gate |
| Latency > 120 s | Medium | Medium | Config C; W=4; activation quantization (W8A8); avoid camera-head per-frame calls; chunk fusion; profile first |
| Quality drop after 4-bit/FP4 | Medium | Medium | Sensitivity-guided mixed precision; keep heads/embeddings FP16; 6-bit/8-bit fallback; QAT last resort |
| Long first-load/specialization time | High | Medium | AOT compile; prewarm with `AIModelCache`; show explicit "Prepare models" step; cache artifacts |
| Thermal throttling on long scans | Medium | Medium | Config selection by thermal state; shorter scans; optional cooldown; measure 5-scan soak |
| Weight licence / distribution | Known | High for product | Keep research-only; host weights from upstream HF; do not bundle in App Store build; document non-commercial terms |
| Fusion/texture quality below old pipeline | Low–Medium | Medium | Reuse Mac `mesh_and_texture.py` parameters; confidence weighting, BVH visibility texturing; evaluate on GT scenes |

---

## 10. Immediate next actions (start here)

1. Add `tools/lingbot_iphone/reference.py` — deterministic streaming wrapper around upstream `GCRStream` with explicit caches and no FlashInfer/CUDA assumptions; generate golden outputs for two fixture `.formline` sessions at 256×144.
2. Export the four graph pieces with `torch.export` (encoder, one 4-layer chunk, camera head, depth head) and round-trip through `coreai-torch` to `.aimodel` on the M5 Mac; assert output parity on Mac.
3. Inspect the first chunk with Xcode's Core AI model viewer/performance report: confirm ANE placement of linear/SDPA ops, compile time, and memory. This answers the two biggest unknowns (op coverage and state performance) before any iPhone UI work.
4. Run the sequence sweep (sizes/frames/window) on Mac-in-PyTorch with metrics from `eval/scripts/eval_conference.py` to lock Config A/B/C; then rerun with `coreai-opt` Q1–Q3.
5. Only after the above gates pass: build the new `ios/` capture + Core AI runtime, then fusion.

---

## References

- LingBot-Map 2.0: https://github.com/Robbyant/lingbot-map-v2 · weights https://huggingface.co/robbyant/lingbot-map-v2-base-streaming (CC BY-NC 4.0; DINOv3/FAIR components)
- Apple Core AI: https://developer.apple.com/documentation/coreai · https://developer.apple.com/core-ai/ · WWDC26 session 324 “Meet Core AI”
- `coreai-torch`: https://apple.github.io/coreai-torch/ · https://github.com/apple/coreai-torch
- `coreai-opt`: https://apple.github.io/coreai-optimization/ · https://github.com/apple/coreai-optimization
- Core ML / coremltools (fallback): https://apple.github.io/coremltools/ · stateful models & optimization guides
- Mac reference implementation in this repo: `mac_engine/lingbot_mps.py`, `mac_engine/mesh_and_texture.py`, `eval/scripts/run_conference_mac.py`
