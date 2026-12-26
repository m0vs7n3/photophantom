# Can an iPhone 17 run LingBot-Map 2.0 on-device? — Linux feasibility simulation

**Date:** 2026-12-26 · **Branch:** `sim/iphone17-feasibility` · **Verdict up front: CONDITIONAL GO on runtime/memory; MIXED on quality** — Config A + 4-bit/mixed weights fits an iPhone 17 8 GB and runs comfortably in ≤120 s (estimated), but 256×144 phone quality is 2–4 dB below the 512×288 baseline and only partially meets strict reconstruction thresholds. Details in §1/§5/§8.

> **Scope and honesty statement.** This study simulates the iPhone 17 pipeline on a Linux aarch64 host (10 cores, 14 GB RAM, CPU only). **No Core AI runtime, Neural Engine, or iPhone was available.** Quality is *measured* by running the pure-PyTorch `tools/lingbot_iphone/reference.py` engine at phone-sized geometry on real collected media. Compression/memory uses header-exact byte accounting, small real-weight block replicas with `coreai-opt`, and analytical activation/runtime estimates. Latency is an *analytical roofline estimate* for A19 (35 TOPS, 68.2 GB/s), not a device measurement. All estimates are labelled; real-device validation remains mandatory.

---

## 1. Executive summary

| Question | Answer from this simulation |
| :--- | :--- |
| Can an iPhone 17 (A19, 8 GB) run LingBot-Map 2.0 end-to-end in ≤ 120 s? | **Yes, conditionally.** Under the A19 roofline, Config A core inference is ~0.44–1.54 s estimated (memory-bound), and end-to-end with fixed overhead + 10–25 s fusion is **~21–31 s** across 10–35 % ANE efficiency. Even a 0.5–2 % ANE degradation sanity case stays under 120 s for A/B/C. |
| Does it fit in 8 GB? | **Only with weight compression.** FP16 weights alone are 2.314 GB → ~3.1–3.3 GB peak (NO-GO). **Q3 mixed = 0.702 GB** (4.85 bpw), **INT4 per-block32 = 0.654 GB**, **MXFP4 = 0.618 GB**, **W8 = 1.160 GB**. Config A + Q3 mixed: **~1.67 GB peak incl. fusion** (within 1.8 GB target); W8 is ~2.13 GB (over target, under 2.2 GB hard cap). |
| Does it produce decent 3D reconstruction? | **Partially / conditionally.** Measured with the PyTorch reference on real sequences: Config A 10 scenes mean reprojection PSNR **18.99 dB / SSIM 0.545** (7/10 pass absolute sanity gates); B 4 scenes **19.80 dB / 0.581**; C 8 scenes **19.08 dB / 0.542**; baseline H (512×288, one scene `apt_a`) **29.90 dB / 0.907**. On `apt_a`, A/B/C are **−4.24 / −2.23 / −2.97 dB** vs H — none meets the strict H−1.5 dB envelope, but visual meshes are recognizable (e.g. `apt_a` interior, `ray_tank` tank floor/rim/rays) and depth consistency changes only +0.005–0.008. **B is the quality sweet spot where memory allows; A on 8 GB trades fidelity for memory safety.** Full results in §5. |
| Does it replace the old iPhone tier? | Yes as a model path: one transformer stream + host decode + TSDF gives plausible geometry; no monocular depth heuristics. Missing pieces are UV-atlas texturing (MVP is vertex-colored), on-device latency/memory verification, and real-device quantization quality. |
| Recommended phone build | **Config A (256×144, 16 frames, window 8) + Q3 mixed weights**, depth-head batch ≤4 (or chunked to 2–4) → estimated 1.67 GB incl. fusion, ~22–31 s, for 8 GB iPhone 17. **Config B (320×192, 16–24 frames, N=16 measured) + Q3 mixed** gives +0.8 dB PSNR vs A and is CONDITIONAL on 8 GB (2.16 GB incl. fusion; becomes GO with depth chunk-4 / INT8 KV → ~1.76–1.81 GB) and **GO on iPhone 17 Pro 12 GB**. **Config C** is the hot-device/thermal fallback (1.47 GB, lowest quality). |

**Binding constraint:** memory, not the 120 s latency gate. **Biggest unknowns:** real ANE op coverage/placement for masked SDPA/DPT ops, Core AI per-call/state-copy overhead, real activation/runtime footprint, end-to-end quantized quality on device, and thermal throttling over repeated scans.

---

## 2. Target device and assumptions

| Item | Value used |
| :--- | :--- |
| Device | iPhone 17: Apple A19, 16-core Neural Engine (reported ~35 TOPS FP16), 8 GB LPDDR5X (reported 68.2 GB/s), iOS 27 / Core AI |
| Stretch device | iPhone 17 Pro (A19 Pro, 12 GB) with an assumed usable app budget of 2.5 GB (not an official iOS limit) |
| Memory gates | 8 GB device: 1.8 GB target `phys_footprint`, 2.2 GB hard cap |
| Latency gate | p95 end-to-end ≤ 120 s (offline scan: capture → preprocess → inference → Sim(3) anchoring → fusion → export) |
| Roofline rule | per stage `t = max(FLOPs/(35 TOPS × eff_c), bytes/(68.2 GB/s × eff_m))`, scenarios eff_c = 10 / 20 / 35 %, eff_m = 70 / 80 % |
| Fixed costs | launch/runtime overhead 2–5 s (mid 3.5 s); fusion/texturing 10–25 s (mid 17.5 s, from plan §4.6) |
| App/runtime footprint | 0.25–0.35 GB (plan §4.7 range; not measured on iOS) |
| Model configs | **A** 256×144, 16 frames, window 8 · **B** 320×192, 24 frames, window 8 (B16 = 16 frames) · **C** 224×128, 12 frames, window 4 · **H** 512×288, 16 frames, window 8 (high-res quality baseline) |

These assumptions are optimistic for a first Core AI deployment because ANE efficiency and runtime overhead are unmeasured. The 0.5–2 % degraded efficiency table in [`docs/sim_assets/perf_tables.md`](sim_assets/perf_tables.md) brackets the plan's original 10–30 s inference expectation and still passes ≤ 120 s for A/B/C.

---

## 3. Collected real photo/video data

Full provenance (exact URLs, licences, attribution, selected frame indices, notes) is in [`tools/lingbot_iphone/sim/dataset_manifest.json`](../tools/lingbot_iphone/sim/dataset_manifest.json). Bundles live in `/tmp/opencode/sim/sequences/` (not committed). Contact sheet: [`docs/sim_assets/dataset_sheet.jpg`](sim_assets/dataset_sheet.jpg). **17 sequences, 338 frames, 99.5 MB JPEG**, all real-world public media (no synthetic/CGI):

| Sequence | Kind | Source type | Frames | Original res | Licence | Source |
| :--- | :--- | :--- | ---: | :---: | :--- | :--- |
| `apt_a`, `apt_b` | room | LingBot HF example | 21, 20 | 3840×2160 | CC BY-NC 4.0 | huggingface.co/datasets/robbyant/lingbot-map-v2-examples (apartment) |
| `uni_a`, `uni_b` | outdoor | LingBot HF example | 20, 20 | 518×294 | CC BY-NC 4.0 | same (university) |
| `court_a`, `court_b` | outdoor | LingBot HF example | 21, 20 | 518×294 | CC BY-NC 4.0 | same (courthouse) |
| `bund_a`, `bund_b` | outdoor | LingBot HF example | 20, 20 | 1920×1080 | CC BY-NC 4.0 | same (bund) |
| `demo_apt_pip`, `demo_store_pip` | room | LingBot demo video | 20, 20 | PIP crop 384×216 | CC BY-NC 4.0 | huggingface.co/datasets/robbyant/lingbot-map-v2-demo (demo.mp4; real footage only in PIP inset) |
| `bus_athens` | room | Wikimedia video | 20 | 3840×2160 → 1920×1080 | CC0 1.0 | Commons `Interior_de_un_autobus_Atenas.webm` |
| `gallery_love` | room | Wikimedia video | 20 | 1920×1080 | CC BY 3.0 | Commons `Australian_Love_Stories_Exhibition_…webm` |
| `cathedral` | room | Wikimedia video | 16 | 1920×886 | CC0 1.0 | Commons `Interior_de_la_Catedral_Basílica_…webm` |
| `dam_square` | outdoor | Wikimedia video | 20 | 3840×2160 → 1920×1080 | CC0 1.0 | Commons `Dam_square_Amsterdam_115830.webm` |
| `sf_cable` | outdoor | Wikimedia video | 20 | 1920×1080 | CC BY-SA 4.0 | Commons `San_Francisco.-_To_love_travel_in_cable_car.ogv` |
| `liberty` | object | Wikimedia video | 20 | 1080×1920 | CC0 1.0 | Commons `View_of_Statue_of_Liberty_on_a_Boat.webm` |
| `ray_tank` | object | Wikimedia video | 20 | 640×426 | CC0 1.0 | Commons `V03_Round_Ray_Touch_Tank,_Waves_Gallery.webm` |

**Paper/repo media**: 23 supplementary items extracted and listed in `supplementary_media`: 7 figure pages from the LingBot-Map 2.0 technical report (`third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf`: Figs 1, 2, 3, 6, 7, 8, 9), repo assets (`assets/teaser.webp`, `assets/demo-preview.jpg`, 6 example collages), and 7 demo-film stills. These are single/composite visuals, not multi-view sequences, and are not fed to reconstruction; the real multi-view video sequences are `demo_apt_pip`/`demo_store_pip` (cropped from the demo's real-footage picture-in-picture). Fetch failures are recorded in `failed_or_rejected_sources` (3 Commons HTTP 429s; 3 downloaded videos rejected as static/montage).

**Pose caveat:** none of these public media come with ARKit VIO poses. Bundles store placeholder identity poses (`pose_source: "none"`) and dummy pinhole intrinsics; they are **never** used for Sim(3) anchoring or fusion. Quality is evaluated with LingBot's own predicted poses/intrinsics/depths via multi-view reprojection consistency, and fusion uses model poses directly.

---

## 4. Simulation method

1. **Reference streaming engine** (`tools/lingbot_iphone/reference.py`): pure PyTorch CPU fp16 (heads fp32) implementation of LingBot-Map 2.0 Base Streaming with the actual 1.157 B-parameter checkpoint: 8-frame prefix prefill + online steps, 5 special tokens/frame, sliding window, real sin/cos RoPE, raw head outputs decoded on host. No CUDA/FlashInfer.
2. **Configs** A/B/C/H as in §2. Frames are cover-resized + centre-cropped to each config size (cv2 area resize, same as plan). Config A/B/C run on all available sequences within the compute timebox; baseline H on a representative subset (see §5 for exact coverage).
3. **Quality metrics** (per sequence × config):
   - *Reprojection PSNR / SSIM*: warp adjacent predicted frame pair through predicted depth + poses + intrinsics, bilinear sample, mask invalid/occluded/out-of-bounds pixels and depth-inconsistent warps; PSNR over valid RGB pixels; grayscale SSIM (skimage) over the same mask.
   - *Depth consistency*: median `|z_warped − z_target| / z_target` over valid pixels.
   - *Pose stability*: per-step translation/rotation deltas (mean/max), cumulative path, second-difference jitter; no VIO GT exists for public video so no absolute ATE/Sim(3) error is claimed.
   - *Depth/confidence statistics*: median/p10/p90, finite fractions, confidence p90.
   - *CPU runtime and peak RSS* for the reference engine (not an iPhone timing).
4. **Fusion sanity**: Python TSDF/voxel integration from predicted poses/depths/confidences → `skimage.measure.marching_cubes` → textured/vertex-colored GLB via `trimesh`; counts of vertices/triangles, mesh validity, render contact sheets (software z-buffer) in `docs/sim_assets/`. This validates geometry coherence, not production texturing quality.
5. **Compression & memory** (`run_compression.py`): safetensors header inventory (1,156,796,676 params); exact per-tensor bit accounting for recipes validated byte-for-byte against `coreai_opt.inspection.bits_per_weight` on 21 replica runs; block-level sensitivity on real sampled tensors for one frame block, one global block, one encoder block, one camera trunk block, tiny model; KV cache token/byte formula; memory budget per config; safe `RLIMIT_AS` mmap reservation probe (not a model load).
6. **Roofline model** (`perf_model.py`): per-function FLOPs, weight bytes, activation/KV traffic from architecture + manifest shapes; A19 roofline at 10/20/35 % compute efficiency and 70/80 % memory efficiency; sensitivity sweeps; verdict classification. **All perf/memory numbers are analytical estimates.**

---

## 5. Quality and reconstruction results

### 5.1 Coverage and measured scores

23 reference-run evaluations were completed on Linux CPU (fp16 backbone/fp32 heads, 10 threads, finite outputs on every run); wall time ≈21.7 min for all quality runs (baseline H is expensive: 375.9 s for one sequence). Full per-sequence/category data and thresholds: [`tools/lingbot_iphone/sim/results/quality_metrics.json`](../tools/lingbot_iphone/sim/results/quality_metrics.json).

| Config | Evaluated sequences | N | Mean CPU runtime | Peak RSS (CPU) | Mean reproj. PSNR | Mean reproj. SSIM | Mean depth consistency (rel) | Absolute "decent" | vs H (same seq, n=1) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** 256×144 w8 | 10: apt_a, apt_b, uni_a, uni_b, court_a, bund_a, bus_athens, gallery_love, liberty, ray_tank | 16 | 52.3 s | 3,744 MB | **18.99 ± 3.17 dB** | **0.545 ± 0.18** | 0.0375 | 7/10 | **−4.24 dB / −0.110 SSIM** |
| **B** 320×192 w8 | 4: apt_a, court_a, bus_athens, ray_tank | 16* | 81.2 s | 5,465 MB | **19.80 dB** | **0.581** | **0.0197** | 1/4 | **−2.23 dB / −0.058 SSIM** |
| **C** 224×128 w4 | 8: apt_a, apt_b, uni_a, court_a, bus_athens, gallery_love, liberty, ray_tank | 12 | **19.6 s** | 4,398 MB | **19.08 dB** | **0.542** | 0.0371 | 4/8 | **−2.97 dB / −0.117 SSIM** |
| **H** 512×288 w8 (baseline) | 1: apt_a | 16 | 375.9 s | 5,625 MB | **29.90 dB** | **0.907** | **0.0064** | 1/1 | — |

\*B was timeboxed to N=16 frames instead of 24 (`N_truncated=true`). H was completed only on `apt_a`; planned `court_a`/`ray_tank` baseline runs were stopped at the timebox, so all vs-H deltas are **n=1** and should be treated as indicative, not statistically robust. Not evaluated at all: `court_b, bund_b, demo_apt_pip, demo_store_pip, cathedral, dam_square, sf_cable`; C skipped `uni_b, bund_a`. Fusion/renders were computed on a representative subset (apt_a, court_a, ray_tank; 10 fused runs, all `mesh_ok=true`, mean A: 26.7k verts / 51.9k tris / GLB 1.05 MB / point coverage 0.221).

**Thresholds used** (`quality_metrics.json.thresholds`): *decent* = all absolute guards pass (reprojection PSNR ≥12 dB, SSIM ≥0.20, depth consistency ≤0.10, valid fraction ≥0.10, geometry coverage ≥0.25, finite=1, pose rotation mean ≤30°/max ≤80°, pose translation/jitter ≤ depth-scaled limits, mesh ≥500 verts/tris and ≤2M tris, point coverage ≥0.20) **AND**, where a same-sequence H run exists, vs-H envelope (**PSNR ≥ H−1.5 dB, SSIM ≥ H−0.03, depth consistency ≤ H+0.02**). No A/B/C run meets the strict vs-H envelope on `apt_a`; depth consistency passes (+0.005…+0.008). The config-level pass rate is therefore driven by absolute gates for sequences without H: **A 7/10, B 1/4, C 4/8** (B's single pass misses because `ray_tank` B fusion coverage 0.14 < 0.20 and `court_a` is a fast-motion failure; B otherwise has the best phone-config reprojection metrics).

### 5.2 Per-sequence highlights and failure modes

| Sequence | A (256×144) | B (320×192, N16) | C (224×128) | H (512×288) | Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `apt_a` (room) | 25.67 dB / 0.797 | **27.67 / 0.849** | 26.93 / 0.790 | **29.90 / 0.907** | Best-case room; B closest to baseline, A/C ~3–4 dB below H |
| `apt_b` (room) | 19.91 / 0.618 | — | 20.09 / 0.705 | — | recognisable, lower overlap than apt_a |
| `bus_athens` (room) | 19.6 / ~0.68 | 19.8 / ~0.69 | ~19.6 / ~0.68 | — | stable across configs |
| `liberty` (object) | 21.71 / 0.727 | — | 21.74 / 0.667 | — | object-like capture works at C too |
| `ray_tank` (object) | 17.00 / 0.463 | 17.38 / 0.445 | 17.59 / 0.448 | — | overhead tank; geometry recognisable, low texture |
| `uni_a` (outdoor) | low (SSIM 0.237; depth-cons 0.092) | — | low (SSIM 0.216; depth-cons 0.127) | — | 518×294/20-frame source, snowy low-detail clip; depth-consistency gate fails |
| `gallery_love` (room) | fail | — | fail | — | source video has single-frame cuts → pose rotation spikes 163°/93° in one step |
| `court_a` (outdoor) | fail (13.3 dB / 0.271) | fail | fail | — | fast handheld orbit (25°/frame mean, 40° max); adjacent overlap too small; fused facade thin/broken (point coverage 0.07) |
| `bund_a` (outdoor) | — (not evaluated) | — | — | — | timeboxed out |

**Visual inspection** (render sheets in `docs/sim_assets/quality_*_render.jpg`; GLB samples `quality_court_a_{A,B,C}_mesh.glb`):

- **`apt_a` / H (512×288):** fused mesh (51,343 verts / 100,365 tris, 2.03 MB GLB, point coverage 0.44) clearly reconstructs the living-room/kitchen: cabinets, island, doorway, fridge are recognizable, with a coherent partial room shell (open ceiling/far corners missing; single pass, no loop closure). `apt_a` A/B/C render sheets ([A](sim_assets/quality_apt_a_A_render.jpg), [B](sim_assets/quality_apt_a_B_render.jpg), [C](sim_assets/quality_apt_a_C_render.jpg), [H](sim_assets/quality_apt_a_H_render.jpg)) show the same layout at lower fidelity.
- **`court_a` / A:** only a thin, broken courthouse facade slab with columns/roofline fragments (6,911 verts / 13,382 tris, coverage 0.07); the source is a fast handheld orbit with low overlap (valid fraction 0.24) — this is a capture-regime failure, not a model crash.
- **`ray_tank` / A:** overhead touch tank; mesh (34,852 verts / 67,999 tris, 1.37 MB, coverage 0.32) captures the sandy floor, dark tank rim and several ray-shaped blobs; the first frame view is mostly background/outside the fused shell.

### 5.3 Quality interpretation and "decent" verdict

- **It reconstructs recognizable 3D geometry from ordinary real photos/video on the phone-sized configs**, especially for well-overlapped room/object clips (e.g. `apt_a` B = 27.67 dB / SSIM 0.849 vs H 29.90/0.907; `liberty` 21.7 dB; `ray_tank` recognizable tank). Depth consistency stays low (~0.02–0.04) and poses remain stable on normal captures.
- **But 256×144/224×128 is not "baseline-equivalent decent":** on the one scene with a 512×288 reference, A/C lose ~3–4 dB PSNR and ~0.11 SSIM; B loses ~2.2 dB / 0.06 SSIM. The strict vs-H envelope (H−1.5 dB, SSIM−0.03) is **not met** by any phone config on `apt_a`. With only n=1 baseline scene this threshold comparison is weak evidence; full-resolution baseline runs and ground-truth datasets (Tanks & Temples/YCB/ARKitScenes with real poses) are still needed.
- **Capture regime matters more than model config:** fast orbits, hard cuts, low-resolution/snowy sources, and static/ambiguous scenes fail absolute gates regardless of A/B/C. The app's guidance (smooth sweep, overlap, first 8 prefix frames, 12+ frames) is not optional.
- **Quantized-model quality is not measured end-to-end here** (only single-block sensitivity in §6.2). Full-model Q3/W4/MXFP4 quality must pass the plan gates on device before shipping; expect some further drop, especially on MXFP4 (block-level camera/encoder errors were highest).
- **Fusion MVP is diagnostic:** Python TSDF with marching cubes and vertex colors (not the app's Swift TSDF/USDZ/texturing); mesh stats validate geometric coherence, not final rendering quality.



---

## 6. Compression and memory analysis

### 6.1 Weight recipes (header-exact accounting, 1,156,796,676 params)

Checkpoint: 1,365 tensors, all F32, 1,156.80 M params (FP32 4.627 GB; FP16 2.314 GB). 341 Linear/Conv weight matrices, 340 ≥ 4,096 elements. `coreai-opt 0.6.0` finalized on Linux with `ExportBackend.Torch` fallback (`ok_torch_fallback`); Core AI backend unavailable here.

| Recipe | Weight bytes (GB) | GiB | Effective bpw | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `q0_fp16` | 2.3136 | 2.1547 | 16.000 | parity baseline; also checked streaming load peak 2.381 GB |
| `q1_w8` | 1.1597 | 1.0800 | 8.020 | INT8 symmetric per-channel; after fixing config to cover `LinearKMaskedBias` (24 DINOv3 QKV, 75.5 M) and `ConvTranspose2d` (2.1 M) |
| `q2_w4_per_block32` | 0.6538 | 0.6089 | 4.522 | INT4 symmetric per-block32 + FP16 scales; in=3 patch proj, 9-wide embed_pose, 64-elem output weight stay FP16; FP32-scale variant 0.7260 GB / 5.02 bpw |
| `q2_mxfp4` | 0.6177 | 0.5753 | 4.272 | E2M1 values per-block32 + E8M0 8-bit scales |
| `q3_mixed` | **0.7017** | **0.6535** | **4.853** | INT8: encoder blocks 0/23, camera trunk attn.proj/mlp.fc2, depth output convs (109.4 M params); INT4: encoder blocks 1–22, frame/global blocks, remaining camera/depth (1,045.2 M); FP16: patch-embed/tokens/norms/remainder (2.2 M) |

**Config fixes found during the study (applied in `configs/`):**
- `q3_mixed.yaml` originally used `.*patch_embed.*: null`, which matched the whole DINOv3 encoder (`aggregator.patch_embed.*`), leaving all 24 encoder blocks FP16 (1.125 GB / 7.78 bpw). Now rewritten with real module names: patch-embed projection/tokens/norms FP16, `aggregator.patch_embed.blocks.0|23` INT8, blocks 1–22 INT4; literal YAML now equals the intended allocation (0.702 GB).
- `q1_w8.yaml` originally missed `LinearKMaskedBias` and `ConvTranspose2d` (exact-class matching); added module types; weight size reduced 1.237 → 1.160 GB.

### 6.2 Block-level quantization sensitivity (measured, real sampled tensors, `coreai-opt 0.6.0`, FP16 baseline)

Small standalone replicas built from actual layer weights (one frame block, one global block, one DINOv3 encoder block, one camera trunk block; inputs `[1,33,1024]`/`[1,4,2048]` fp16). This measures local numerical perturbation, **not** full-model end-to-end quality; full-model quantized inference on iPhone remains a gate.

| Replica | Recipe | max abs | rel L2 | cosine |
| :--- | :--- | ---: | ---: | ---: |
| frame block | q1_w8 | 0.0073 | 0.00025 | 0.99999997 |
| frame block | q2_w4_per_block32 | 0.111 | 0.00234 | 0.9999973 |
| frame block | q2_mxfp4 | 0.161 | 0.00325 | 0.9999947 |
| global block | q1_w8 | 0.0156 | 0.00027 | 0.99999996 |
| global block | q2_w4_per_block32 | 0.189 | 0.00291 | 0.9999958 |
| global block | q2_mxfp4 | 0.199 | 0.00383 | 0.9999927 |
| encoder block 0 (real names) | q3_mixed (INT8) | 0.0312 | 0.00083 | 0.9999997 |
| encoder block 0 (real names) | q2_w4_per_block32 | 0.215 | 0.00945 | 0.9999555 |
| encoder block 0 (real names) | q2_mxfp4 | 0.465 | 0.0129 | 0.9999181 |
| camera trunk block | q3_mixed (INT8) | 0.172 | 0.00263 | 0.9999966 |
| camera trunk block | q2_w4_per_block32 | 0.180 | 0.00300 | 0.9999955 |
| camera trunk block | q2_mxfp4 | 0.652 | 0.00874 | 0.9999621 |

4-bit/mixed block outputs remain close to FP16 locally (cosine ≥ 0.9999 for single blocks); MXFP4 is consistently noisier than INT4-block32 on encoder/camera blocks (max abs up to 0.65 on the camera block). All 26 sensitivity child runs succeeded (peak RSS 0.35–1.42 GB).

### 6.3 KV cache (FP16 = 96 KiB/token; INT8 estimate = 48 KiB/token)

| Config | Size | N | W | Active tokens | Padded cap | KV FP16 active | KV FP16 padded | KV INT8 estimate |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 256×144 | 16 | 8 | 2,384 | 2,432 | **223.5 MiB** (0.234 GB) | 228.0 MiB | 111.75 MiB |
| B | 320×192 | 24 | 8 | 3,960 | 3,968 | **371.25 MiB** (0.389 GB) | 372.0 MiB | 185.6 MiB |
| C | 224×128 | 12 | 4 | 1,404 | 1,408 | **131.6 MiB** (0.138 GB) | 132.0 MiB | 65.8 MiB |

Formula verified against the plan (all 15 table cells match): `8P + min(max(N−8,0),W)·P + 5N` tokens; each token = 24 layers × 1024 dims × 2 (K,V) × 2 bytes.

### 6.4 Memory budgets vs iPhone 17 8 GB (weights + KV exact; activations + runtime overhead estimated)

| Config | Recipe | Low / **mid** / high GB | ≤ 1.8 GB target (mid) | ≤ 2.2 GB hard (high) |
| :--- | :--- | :---: | :---: | :---: |
| A | q0_fp16 | 2.948 / 3.048 / 3.148 | no | no |
| A | q1_w8 | 1.794 / 1.894 / 1.994 | no | yes |
| A | q2_w4_per_block32 | 1.288 / 1.388 / 1.488 | **yes** | yes |
| A | q2_mxfp4 | 1.252 / 1.352 / 1.452 | **yes** | yes |
| A | **q3_mixed** | 1.336 / **1.436** / 1.536 | **yes** | yes |
| B (N=24) | q2_w4 / mxfp4 / q3_mixed | 1.513–1.561 / 1.567–1.671 / 1.707–1.791 | yes | yes |
| B (N=24) | q1_w8 | 2.019 / 2.129 / 2.249 | no | no (high); Pro yes |
| C | q3_mixed | 1.240 / **1.320** / 1.410 | **yes** | yes |

Adding the ~0.20 GB fusion overlay (conservative "weights still resident") keeps A+Q3 at **1.67 GB** worst case; the roofline model in §7 gives 1.47/1.67 GB inference/+fusion. Config B+Q3 reaches 2.16 GB incl. fusion (within 2.2 GB hard cap but above the 1.8 GB soft target); depth-head batch chunking (batch 4 → ~1.81 GB; W4 → 1.76 GB; or INT8 KV) brings B into target. **FP16 fails the memory cap for every config.**

`RLIMIT_AS` probe: a pure mmap reservation of the budget (no model loaded) fits 1.8 GB decimal for A/B/C q3_mixed mid and for C high; B high fails 1.8 GB decimal but passes 2.2 GB; FP16 A fails all caps. With torch+coreai_opt imported first (~806 MB virtual baseline), 1.8 GiB caps fail due to PyTorch virtual mappings, illustrating that `RLIMIT_AS` is not equivalent to iOS `phys_footprint`; a real device Instruments measurement is still required. No host OOM was risked.

---

## 7. Performance roofline estimates (A19, not measured)

Model: 1,156,796,676 params; per-function FLOPs and traffic from manifest shapes (see [`docs/sim_assets/perf_tables.md`](sim_assets/perf_tables.md) for full 75-row latency tables, per-stage breakdowns, and sensitivity). Total estimated FLOPs: **A = 5.29 TFLOP**, **B24 = 13.99 TFLOP**, **B16 = 9.15 TFLOP**, **C = 3.04 TFLOP**, **H = 25.44 TFLOP** (backbone dominates; depth head ≈ 0.5 TFLOP for A; camera head negligible compute but reads 4×216.2 M = 864.7 M weight elements per batched call).

### 7.1 Core inference time estimates (seconds; memory efficiency 80%)

| Config | Precision | Core @10% ANE | Core @20% | Core @35% | Dominant stage @20% |
| :--- | :--- | ---: | ---: | ---: | :--- |
| A | FP16 / W8 / W4 / MXFP4 / Q3 | 1.54 / 1.52 / 1.51 / 1.51 / 1.52 | 0.79 / 0.77 / 0.76 / 0.76 / 0.76 | 0.61 / 0.47 / 0.44 / 0.44 / 0.44 | stream_steps (memory-bound) |
| B (N=24) | any | 4.00–4.02 | 2.00–2.03 | 1.15–1.30 | stream_steps |
| C | any | 0.87–0.90 | 0.44–0.49 | 0.26–0.36 | stream_prefill (39.6%) |

Even at 10 % ANE efficiency, core inference is small relative to the fixed runtime overhead (2–5 s) and fusion (10–25 s). With fusion mid 17.5 s and overhead mid 3.5 s, e2e mid is ~21–25 s and e2e max (25 s fusion + 5 s overhead) ~30–34 s for all A/B/C configs; the 0.5–2 % efficiency sanity table still passes ≤ 120 s for A/B/C (e.g. A e2e_max ~60 s, B ~110 s). **Latency is not the binding constraint under the roofline; memory is.**

### 7.2 Memory + verdict table (neutral 20 % efficiency, 80 % memory efficiency)

| Config | Precision | E2E mid (s) | E2E max (s) | Peak inference (GB) | Peak + fusion (GB) | iPhone 17 8 GB verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| A | FP16 | 21.8 | 30.8 | 3.08 | 3.28 | **NO-GO** (memory) |
| A | W8 | 21.8 | 30.8 | 1.93 | 2.13 | CONDITIONAL (≤2.2 hard, >1.8 target) |
| A | W4 | 21.8 | 30.8 | 1.42 | 1.62 | **GO** |
| A | MXFP4 | 21.8 | 30.8 | 1.38 | 1.58 | **GO** |
| A | **Q3 mixed** | 21.8 | 30.8 | **1.47** | **1.67** | **GO (recommended)** |
| B (N=24) | W4 / MXFP4 / Q3 | 23.0 | 32.0 | 1.87–1.96 | 2.07–2.16 | CONDITIONAL (GO with depth chunk4 / INT8 KV) |
| B16 | W4 / MXFP4 / Q3 | 22.3 | 31.3 | 1.68–1.77 | 1.88–1.97 | CONDITIONAL (depth chunk4 → GO) |
| C | W4 / MXFP4 / Q3 | 21.4 | 30.4 | 1.19–1.27 | 1.39–1.47 | **GO** (thermal fallback) |

Verdicts per scenario:
- **iPhone 17 8 GB:** **GO** for A + Q3 mixed (also A + W4/MXFP4, C + 4-bit/mixed) in optimistic/neutral/pessimistic efficiency (e2e max ~30.4–31.5 s; peak incl. fusion 1.67 GB). **CONDITIONAL** for B24 + 4-bit/mixed (within 2.2 GB hard cap, over 1.8 GB target) and A + W8. **NO-GO** for FP16.
- **iPhone 17 Pro 12 GB (≤2.5 GB assumed):** **GO** for B24 + Q3 mixed (2.16 GB incl. fusion) as well as A/C + 4-bit/mixed; W8/B24 is conditional (2.62 GB; depth chunking helps); FP16 still NO-GO. 12 GB gives more headroom for activations/runtime uncertainty and thermal.
- **Sensitivity:** resolution is the strongest lever (224×128 → 384×224 = 3.24× core latency, +0.70 GB memory), then frame count (12→24 = 2.02× latency, +0.18 GB), precision only affects memory materially (FP16→MXFP4 −1.70 GB), window 4→16 and static-graph KV padding add only a few percent. The static-range graph attends over padded capacity and copies the cache buffer: ~1.5–3× active KV traffic, relevant mainly at high efficiency.

---

## 8. Risks, unknowns and what must be measured on real hardware

1. **ANE op coverage and placement:** masked SDPA, RoPE tables, DPT ConvTranspose/upsample, LayerNorm. Unsupported ops falling to CPU/GPU could multiply latency; the roofline assumes most FLOPs execute on ANE. *Measure per-function Core AI performance report/Xcode Instruments on iPhone 17.*
2. **Core AI runtime overhead / state copies:** real `InferenceFunction.run` launch cost, MLState/state update cost, full-capacity KV copies. *Measure per-call latency and KV traffic; if static KV padded copy is expensive, switch to windowed/active-state forms or INT8 KV.*
3. **Actual memory footprint:** activations and runtime are estimates (0.15–0.35 GB + 0.25–0.35 GB). *Instrument `phys_footprint` per stage on iPhone 17; verify Config A+Q3 ≤ 1.8 GB and test B+chunking.*
4. **Quantized quality end-to-end:** only single-block sensitivity was measured; full-model 4-bit/mixed quality vs FP16 must pass plan gates (masked PSNR Δ ≤ 1 dB, SSIM Δ ≤ 0.02, F1@5 cm Δ ≤ 2 pts, pose ATE +10 %). *Run exported `.aimodel` parity and quality on Mac/iPhone; re-run block vs full-model.*
5. **ANE efficiency calibration:** roofline scenarios 10–35 %; plan's own 10–30 s estimate implies ~0.5–2 % effective peak or overhead-dominated execution; even at 0.5 % A/B/C pass 120 s, so verdict is robust, but real timings determine UX (wait vs preview). *Measure per-frame/step times.*
6. **Thermal/battery:** fusion + repeated scans on 8 GB device; *run 5-scan and 30-scan soak, monitor thermalState and latency drift; Config C fallback.*
7. **Fusion quality:** vertex-colored TSDF MVP on model poses (no VIO anchoring on these public sequences); real ARKit capture with VIO poses + Sim(3) anchoring still needs device evaluation, plus UV texture atlas (not implemented).
8. **Model/licence:** LingBot weights and example media CC BY-NC 4.0; research/personal use only; Wikimedia clips have their own CC licences (see manifest). Weights not committed.

---

## 9. Reproducibility and deliverables

All commands and file descriptions are in [`tools/lingbot_iphone/sim/README.md`](../tools/lingbot_iphone/sim/README.md) and the frozen contract [`tools/lingbot_iphone/sim/INTERFACES.md`](../tools/lingbot_iphone/sim/INTERFACES.md).

```bash
cd /tmp/opencode/phase1/photophantom
PY=/tmp/opencode/phase1/.venv/bin/python
$PY tools/lingbot_iphone/sim/dataset_curation.py all   # or verify/summary
$PY tools/lingbot_iphone/sim/run_quality.py --out /tmp/opencode/sim/results/quality_metrics.json
$PY tools/lingbot_iphone/sim/run_compression.py --out /tmp/opencode/sim/results/compression_metrics.json
$PY tools/lingbot_iphone/sim/perf_model.py --out /tmp/opencode/sim/results/perf_model.json \
  --report docs/sim_assets/perf_tables.md --repo-json tools/lingbot_iphone/sim/results/perf_model.json
```

Committed simulation artifacts: this report; `docs/sim_assets/perf_tables.md`, `dataset_sheet.jpg`, quality render sheets/GLB samples; `tools/lingbot_iphone/sim/{dataset_curation.py, run_quality.py, metrics.py, run_compression.py, perf_model.py, INTERFACES.md, README.md}`; JSON results under `tools/lingbot_iphone/sim/results/` (`dataset_manifest.json`, `quality_metrics.json`, `compression_metrics.json`, `perf_model.json`). Raw data/weights stay in `/tmp/opencode/sim` and `/home/johann/.cache/opencode/lingbot-weights` (not committed).

### Key limitations of this simulation
- No Core AI/ANE execution; no iPhone latency, power, thermal, or `phys_footprint` measurements. All device-level resource claims are analytical estimates.
- Quality measured on CPU PyTorch reference (fp16/fp32) at reduced resolutions; no end-to-end quantized-model quality, no UV texture atlas evaluation, no VIO/Sim(3) ground-truth pose test (public sequences lack VIO poses).
- Public video sequences are not dataset ground truth (Tanks & Temples/YCB/ARKitScenes GT not downloaded); metrics are multi-view consistency proxies (reprojection PSNR/SSIM, depth consistency, pose stability, mesh sanity).
- Config H baseline only on a representative subset (timeboxed CPU inference).
