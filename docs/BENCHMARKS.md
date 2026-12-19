# PhotoPhantom benchmarks — protocol and reproduction

All numbers in the paper and README come from the Swift geometry engine (`Sources/Engine/*`) compiled into
[`Tests/benchmark_internet.swift`](../Tests/benchmark_internet.swift) and run headlessly on the Apple M5 Mac (16 GB).

> **Headline (final run set, Dec 19 2026):** TUM Room 32 views — MoGe-2 ViT-S raw 11.1 cm → MVS 5.1 cm → fused 10.0 cm;
> MoGe-2 ViT-L HQ raw 8.5 → MVS 4.9 → fused 8.1 cm. TUM Desk 28 views — ViT-S 8.3 → 3.0 → 3.6 cm; ViT-L HQ 8.6 → 3.0 → 3.1 cm.
> MoGe-3 ViT-L CoreML (new, measured) — 10.2 → 5.0 → 9.7 cm Room, 7.5 → 3.0 → 3.3 cm Desk at ≈0.3 s/frame.

## Protocol

- **Dataset:** TUM RGB-D `freiburg1_room` (32 selected keyframes) and `freiburg1_desk` (28 keyframes room mode, 24 object
  mode), using the registered 640×480 RGB/depth frames and ground-truth poses (GT used only for evaluation; the app uses
  ARKit poses).
- **`frames.json`** (the harness input): `{fx, fy, cx, cy, width, height, depth_scale, frames: [{rgb, depth, transform}]}`
  with TUM `freiburg1` intrinsics (`fx=517.3, fy=516.5, cx=318.6, cy=255.3`, `depth_scale=5000`). `transform` is 16 floats
  column-major: camera-to-world in a Y-up world with ARKit camera axes (X right, Y up, Z back), obtained from TUM groundtruth
  by mapping world Z-up to Y-up and flipping camera Y/Z (`A · R · diag(1,−1,−1)`).
- **Metrics:** median absolute depth error (cm) between prediction and ground truth over valid pixels; p90; fraction ≤3 cm and
  ≤5 cm for the fused surface. `Raw` = single-frame neural depth resampled to the 384×288 MVS grid; `MVS` = ZNCC-verified
  stereo points (median error of verified pixels); `Fused` = full TSDF mesh surface median error.
- **Timings:** CoreML stage (preprocessing + inference, model load excluded), Metal MVS, TSDF, mesh+USDZ, CAD. `Time` in the
  tables is the sum of these five. `TOTAL` printed by the harness also includes CoreML model load (~0.2–25 s depending on
  cache/thermal state) and is not the pipeline time. Run-to-run timings on the 16 GB M5 fluctuated ~1.5× with thermal state;
  accuracy numbers were stable.
- **CAD floorplan:** wall count from 2D Hough + orthogonal clustering varies by ±1 between runs (hash-order dependent); floor
  area is stable to ±0.1 m². Tables report the run set of Dec 19; the paper reports area only.

## Final results (rebuilt from the committed source, Dec 19 2026)

| Scene · views · mode | Prior | Raw med (p90) | MVS med (pts) | Fused med (≤3 cm / ≤5 cm) | Mesh tris · USDZ · area | Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Room 32 · room | DA2 Normal | 63.2 cm (101.7) | 9.0 cm (21,042) | 18.1 cm (10.2% / 16.8%) | 338,486 · 47.39 MB · 12.3 m² | 7.68 s |
| Room 32 · room | MoGe-2 ViT-S | 11.1 cm (36.7) | 5.1 cm (26,315) | 10.0 cm (18.3% / 29.3%) | 247,929 · 39.09 MB · 11.2 m² | 8.26 s |
| Room 32 · room | MoGe-2 ViT-L HQ | 8.5 cm (29.7) | 4.9 cm (26,697) | 8.1 cm (21.8% / 33.3%) | 247,113 · 39.01 MB · 11.6 m² | 4.57 s† |
| Room 32 · room | MoGe-3 ViT-L CoreML | 10.2 cm (41.8) | 5.0 cm (26,581) | 9.7 cm (19.7% / 30.3%) | 257,471 · 39.96 MB · 11.7 m² | 15.04 s‡ |
| Desk 28 · room | DA2 Normal | 58.2 cm (89.2) | 3.4 cm (70,750) | 6.2 cm (30.8% / 44.3%) | 222,110 · 34.62 MB · 6.5 m² | 7.26 s |
| Desk 28 · room | MoGe-2 ViT-S | 8.3 cm (29.8) | 3.0 cm (70,645) | 3.6 cm (43.7% / 60.4%) | 127,926 · 25.94 MB · 5.5 m² | 6.44 s |
| Desk 28 · room | MoGe-2 ViT-L HQ | 8.6 cm (25.9) | 3.0 cm (69,377) | 3.1 cm (49.4% / 63.7%) | 130,544 · 26.18 MB · 5.9 m² | 4.19 s† |
| Desk 28 · room | MoGe-3 ViT-L CoreML | 7.5 cm (24.7) | 3.0 cm (70,710) | 3.3 cm (46.9% / 62.1%) | 129,840 · 26.11 MB · 5.8 m² | 14.44 s‡ |
| Desk 24 · object | DA2 Normal | 59.5 cm (91.7) | 3.1 cm (92,557) | 5.1 cm (35.9% / 49.4%) | 212,590 · 31.17 MB · 0.9 m² | 5.03 s |
| Desk 24 · object | MoGe-2 ViT-S | 8.0 cm (27.1) | 3.2 cm (67,044) | 4.5 cm (37.5% / 52.8%) | 221,172 · 31.94 MB · 0.9 m² | 6.38 s |

† ViT-L rows use precomputed depth maps (`--model-kind da3bin`), so the CoreML prior is excluded from Time.
‡ Includes the MoGe-3 CoreML stage: 10.80 s for 32 Room views (~338 ms/frame), 10.10 s for 28 Desk views (~361 ms/frame);
earlier cooler runs measured 282 ms/frame (9.03 s / 7.87 s).

### Depth-only priors (same harness)

| Prior | Input · package size | Latency / frame | Room raw (p90) | Desk raw (p90) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Depth Anything V2 Metric Indoor Small | 518×392 FP16 · 47 MB | ~50 ms | 63.2 (101.7) | 58.2 (89.2) | Normal baseline; drifts at room range |
| DA3-Small-3views | 3 views 392² · 71.5 MB | 91.3 ms | 20.9* | 7.9* | *Umeyama GT-aligned; no native metric scale |
| DepthPro2-S (w4) | 640×360 · 51.4 MB | 27.8 ms | 19.4 (GT 8.2*) | 17.4 (GT 5.0*) | Fast, sharp, weak raw metric scale |
| MoGe-2 ViT-S Normal | 512×768 FP16 · 69 MB | 85–100 ms | 11.1 (36.7) | 8.3 (29.8) | Shipped default (aspect-true letterbox) |
| MoGe-2 ViT-L Normal | 966×728 mixed · 738 MB | — | 8.5 (29.7) | 8.6 (25.9) | Shipped HQ Room pass; precomputed depths in harness |
| MoGe-3 ViT-L CoreML | 512×768 FP16 · 633 MB | 282–361 ms | 10.2 (41.8) | 7.5 (24.7) | Community CoreML, measured; not shipped |

\* GT-aligned (oracle) values. DA3/DepthPro2-S rows are from the initial model-selection pass with stretched input;
MoGe-2/MoGe-3 rows use the final aspect-true letterbox. DA2 latency varies 45–55 ms with run load in the final set.

### Engine-upgrade bundle (Dec 18, before vs after)

Measured on identical keyframes with MoGe-2 ViT-S (see [ENGINE_UPGRADE_2026-12-18.md](ENGINE_UPGRADE_2026-12-18.md)):
aspect-true letterbox (was stretched), 96-step narrowed sweep `[0.55·z₀, 1.75·z₀]` (was 64-step `[0.32, 2.25]`), pure-scale
calibration `|b| ≤ 0.02`, finer TSDF (1.8 cm / 8 mm, full-pixel), sharper textures (1920×1440 q0.90).

| Scene | Raw | MVS | Fused | Mesh tris |
| :--- | :---: | :---: | :---: | :---: |
| Room 32: before → after | 13.3 → **11.1 cm** | 5.6 → **5.1 cm** | 14.9 → **10.0 cm** | 152,693 → **247,929** |
| Desk 28: before → after | 10.3 → **8.3 cm** | 3.1 → **3.0 cm** | 4.1 → **3.6 cm** | 92,094 → **127,926** |
| Desk 24 object: before → after | 9.6 → **8.0 cm** | 3.2 → **3.2 cm** | 5.1 → **4.5 cm** | 198,150 → **221,172** |

## Reproduce

```bash
# 1. Compile the harness from the committed sources (macOS, Xcode CLT)
swiftc -O Tests/benchmark_internet.swift \
  Sources/Engine/MVSMetalEngine.swift Sources/Engine/TSDFVolume.swift Sources/Engine/MarchingCubes.swift \
  Sources/Engine/MeshPostProcessor.swift Sources/Engine/CADFloorPlanGenerator.swift \
  Sources/Engine/MetricScaleCalibrator.swift Sources/Engine/StereoDepthRefiner.swift \
  Sources/Models/ScanModels.swift -o bench

# 2. Compile CoreML packages (after ./scripts/download_models.sh)
xcrun coremlcompiler compile Models/MoGe2ViTSNormal.mlpackage /tmp/models/
xcrun coremlcompiler compile Models/DepthAnythingV2MetricIndoorSmallF16.mlpackage /tmp/models/

# 3. Run from the repository root (example: TUM Room 32 views, MoGe-2 ViT-S)
./bench --dataset /path/to/tum_room/frames.json --max-views 32 --mode room \
        --metal Sources/Engine/MVS.metal \
        --model /tmp/models/MoGe2ViTSNormal.mlmodelc --model-kind moge2 --out /tmp/out_room

# Desk, room mode (28 views) / object mode (24 views): same command with tum_desk/frames.json
# Normal baseline: --model /tmp/models/DepthAnythingV2MetricIndoorSmallF16.mlmodelc --model-kind da2
```

Run the harness from the repository root (or pass `--metal`); the MVS shader source is read from `Sources/Engine/MVS.metal`.

### Precomputed ViT-L depths

The ViT-L rows were produced by running MoGe-2 ViT-L (Kaziko CoreML, landscape letterbox + focal-shift recovery) on each
TUM frame, resampling the metric depth to the 384×288 MVS grid (`mvs_XX.bin`, Float32) and feeding them via:

```bash
./bench --dataset .../tum_room/frames.json --max-views 32 --mode room \
        --model-kind da3bin --depth-dir /path/to/vitl_depths \
        --metal Sources/Engine/MVS.metal \
        --model /tmp/models/MoGe2ViTSNormal.mlmodelc --out /tmp/out_vitl_room
```

`vitl_depths/` must contain `tum_room/mvs_00.bin … mvs_31.bin` and `tum_desk/mvs_00.bin … mvs_27.bin`.

### MoGe-3 ViT-L (community CoreML)

1. Download `moge3_vitl.mlpackage` from [ebowwa/moge-3-coreml](https://huggingface.co/ebowwa/moge-3-coreml)
   (663 MB FP16 weights; CC BY-NC-SA 4.0 upstream).
2. `xcrun coremlcompiler compile moge3_vitl.mlpackage /tmp/models/`
3. Run with the MoGe-2 branch (identical I/O: input `image` float32 1×3×512×768; outputs `points`, `normal`, `mask`,
   `metric_scale`):

```bash
./bench --dataset .../tum_room/frames.json --max-views 32 --mode room \
        --metal Sources/Engine/MVS.metal \
        --model /tmp/models/moge3_vitl.mlmodelc --model-kind moge2 --out /tmp/out_moge3_room
```

Observed: Room raw 10.2 cm → MVS 5.0 → fused 9.7 cm; Desk raw 7.5 → MVS 3.0 → fused 3.3 cm; CoreML stage ~10.8 s / 32 views
and ~10.1 s / 28 views (~282–361 ms/frame depending on thermal state). Official weights:
[microsoft/moge-3-vitl](https://huggingface.co/microsoft/moge-3-vitl) (1.48 GB), [microsoft/moge-3-vitg](https://huggingface.co/microsoft/moge-3-vitg)
(5.0 GB); the reference PyTorch code requires FlexGEMM/Triton (CUDA only, no macOS).

## Tested and rejected variants

- **Horizontal-flip test-time averaging:** raw room 11.1 → 10.1 cm, desk 8.3 → 8.2 cm, at 2× CoreML cost — not enabled.
- **640×480 MVS grid with 5×5 patches:** room MVS 7.7 cm (worse) — rejected.
- **Relaxed ZNCC thresholds with the earlier wide sweep:** room fused 13.0 cm — reverted.
- **Two-tier scene tuner prototype (Vision telemetry + LFM2.5-VL-450M Q4 via LeapSDK):** 450M-parameter download and
  ~3.5 s asynchronous latency for no measured accuracy gain — removed from the final build; static per-mode profiles used.
- **MoGe-3 ViT-L CoreML:** best raw desk score (7.5 cm) but fused room 9.7 cm (trails MoGe-2 ViT-L 8.1 cm) at ≈0.3 s/frame
  with a noisy per-frame metric-scale head — measured, not shipped.

## Protocol note on Table 1

DA3-Small-3views and DepthPro2-S rows come from the initial model-selection pass with stretched inputs; only the MoGe-2
and MoGe-3 rows use the final aspect-true letterbox. All end-to-end rows and the MoGe rows in the tables above were re-run
from the committed Dec 19, 2026 source.

## Notes and known limits

- **Totals include model load** in the harness `Timing | TOTAL=` line (sometimes ~9–25 s after cache/thermal changes); use
  the per-stage sum for pipeline time.
- **CAD wall count is run-sensitive (±1)** because wall clustering iterates hash-ordered collections and the coarse TUM room
  contains few true walls; area is stable.
- **iPhone measurements** are not timed per stage; the `Floor 2` device scan in the paper is qualitative only.
- **Thermal state** affects timings (~1.5× observed) but not accuracy.
