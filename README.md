# PhotoPhantom

Camera-only 3D reconstruction on Apple silicon. The working engine in this repository is a CUDA-free PyTorch MPS port of **LingBot-Map 2.0** (a causal streaming geometry transformer with a sliding-window KV cache), producing posed depth maps, pose graphs, and textured meshes from plain `.formline` RGB sessions.

> **Status (2026-12-26):** the previous on-device iPhone tier (Swift/CoreML monocular-depth + MVS/TSDF stack) has been removed together with its model release, tags, benchmarks, and paper. This repository now contains the validated Mac engine only, plus the clean-room plan for running LingBot-Map 2.0 itself on iPhone using Apple's current on-device stack.
>
> **iPhone plan → [`docs/IPHONE_LINGBOT2_PLAN.md`](docs/IPHONE_LINGBOT2_PLAN.md)**

## Layout

```text
photophantom/
├── mac_engine/
│   ├── lingbot_mps.py       # LingBot-Map 2.0 on PyTorch MPS (FP16, INT8, INT4-g64)
│   ├── mesh_and_texture.py  # TSDF fusion, surface extraction, UV texturing, GLB/OBJ export
│   ├── server.py            # FastAPI + Bonjour companion server for Mac reconstruction
│   └── render_showcase.py   # Offline turnaround renders for inspection
├── eval/
│   ├── scripts/             # Dataset → .formline conversion, Mac batch runners, metrics, figures
│   └── reports/mac_results.json  # Saved Mac benchmark results (INT4 / INT8 / FP16)
├── docs/
│   ├── IPHONE_LINGBOT2_PLAN.md   # Phased plan: LingBot-Map 2.0 on iPhone (Core AI, iOS 27+)
│   ├── FORMLINE_SESSION.md       # `.formline` capture bundle format
│   └── MAC_RESULTS.md            # Mac engine measured results
├── tools/lingbot_iphone/     # iPhone export tooling: reference, Core AI partition, parity, compression, specials.bin, Phase-2 validator
│   └── README.md             # Commands, interface contract, known blockers
├── ios/                      # On-device iPhone app (SwiftUI/ARKit/Core AI) + PhotoPhantomKit Swift package
│   ├── README.md             # Build, export, model bundle install, architecture, limitations
│   ├── project.yml           # XcodeGen project (iOS 27.0)
│   ├── PhotoPhantomKit/      # Pure Swift: .formline store, manifest/specials, RoPE/masks, Sim(3), TSDF/Surface Nets, GLB/OBJ
│   └── PhotoPhantom/         # App: ARKit capture, Core AI runtime/engine, fusion, SwiftUI views
├── LICENSE                  # MIT (code only; model weights keep their own licences)
└── README.md
```

## What the Mac engine does

- **LingBot-Map 2.0 Base Streaming** (`dinov3_vitl16_causal24`): a DINOv3 ViT-L/16 patch encoder, 24 alternating frame/global transformer blocks, a 4-iteration camera-pose head, and a DPT depth head (1.157 B parameters total).
- **CUDA-free runtime**: FlashInfer's paged KV cache is replaced by an MPS sliding-window cache (`MPSKVCache`) backed by `F.scaled_dot_product_attention`; Metal-unsupported `complex128`/`float64` rotary tensors are cast to `float32`/`complex64`.
- **Compressed checkpoints**: all 288 aggregator linears (≥ 4,096 parameters) are weight-quantized — symmetric per-output-channel **INT8** (1,343.7 MB) or per-group-64 **INT4** (937.5 MB) — against the 4,413 MB FP16/FP32 source weights. On eager MPS, INT8 is 1.59× faster than INT4 (3.77 vs 2.38 FPS) because 4-bit unpacking expands into extra elementwise Metal kernels.
- **Geometry pipeline**: per-frame sliding-window Sim(3) anchoring against session VIO poses, multi-view depth filtering, `UniformTSDFVolume` fusion, Connected-component cleanup, Taubin smoothing, quadric decimation, `xatlas` UV packing, and BVH-gated photo texturing.

## Requirements

- macOS 14+ and an Apple silicon Mac (tested on M5, 16 GB unified memory)
- Python 3.11+
- `torch` with MPS, `safetensors`, `numpy`, `opencv-python`, `Pillow`, `open3d`, `scikit-image`, `trimesh`, `xatlas`, `fastapi`, `uvicorn`, `python-multipart`, `zeroconf`
- Optional: Blender 4.x for evaluation renders; `tectonic` is no longer required (paper removed)

## Model files

Model weights are intentionally not committed. Fetch the upstream code and place the checkpoints under `models/`:

```bash
git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2
# Place base-streaming weights at:
#   models/lingbot-map-v2-base-streaming/model.safetensors  (plus config.json)
# The compressed INT8/INT4 checkpoints are generated locally on first use:
#   models/lingbot-map-v2-lite-int8.safetensors
#   models/lingbot-map-v2-ultra-int4.safetensors
```

LingBot-Map 2.0 code and weights are released by the Robbyant Team under **CC BY-NC 4.0**; DINOv3 components carry the FAIR Noncommercial Research / DINOv3 licences. Check the upstream licences before redistributing weights or derived checkpoints. This repository's own code is MIT-licensed.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch safetensors numpy opencv-python Pillow open3d scikit-image trimesh xatlas fastapi uvicorn python-multipart zeroconf

git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2
# copy `models/lingbot-map-v2-base-streaming/` as above

# Single session (tiers: mac_heavy | mac_lite | mac_int4)
python -m mac_engine.lingbot_mps \
  --session path/to/scan.formline --out outputs/scan \
  --tier mac_lite

# Companion server: HTTP API on :8765 and Bonjour service _formline._tcp
python -m mac_engine.server
```

`mac_engine.mesh_and_texture.reconstruct_textured_mesh(session_dir, lingbot_dir, out_dir, tier=...)` fuses a `lingbot_mps` output directory into a textured mesh. See `eval/scripts/run_mac_batch.py` and `eval/scripts/run_conference_mac.py` for end-to-end batch runs.

The `.formline` input format is documented in [`docs/FORMLINE_SESSION.md`](docs/FORMLINE_SESSION.md). Dataset conversion scripts under `eval/scripts/` build `.formline` bundles from Tanks and Temples, Nerfstudio, BOP YCB-Video, ARKitScenes, and synthetic fixtures.

## Measured Mac results

Full per-scene tables are in [`docs/MAC_RESULTS.md`](docs/MAC_RESULTS.md); raw JSON is in [`eval/reports/mac_results.json`](eval/reports/mac_results.json). Matched nine-scene means:

| Tier | Checkpoint | Mean PSNR ↑ | Masked SSIM ↑ | Mean runtime (s) ↓ | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **B-INT4** (384×224, win 12) | 937.5 MB | 15.97 dB | 0.404 | 18.94 | 5,335 |
| **B-INT8** (384×224, win 12) | 1,343.7 MB | 16.45 dB | 0.430 | **15.14** | 5,656 |
| **C-FP16** (512×288, win 64) | 4,413.0 MB | **17.84 dB** | **0.531** | 64.19 | 5,960 |

## iPhone

The on-device iPhone tier has been removed. The replacement plan — running LingBot-Map 2.0 on iPhone 17-class hardware with Apple's Core AI runtime (`.aimodel`), weight/activation compression from `coreai-opt`, fixed-shape layer chunks, and a host-managed or stateful KV cache, targeting ≤ 2 minutes per scan — is in [`docs/IPHONE_LINGBOT2_PLAN.md`](docs/IPHONE_LINGBOT2_PLAN.md).

**Phase 1 tooling is implemented in [`tools/lingbot_iphone/`](tools/lingbot_iphone/README.md):** pure-PyTorch CPU/MPS streaming reference, 15-function Core AI partition + exporter (now also writes `specials.bin`), golden/parity harness, `coreai-opt` compression recipes, and `phase2_validate.py` (plan mode on Linux; full export/parity/AOT checks on macOS 27). **Phase 2** adds the on-device app in [`ios/`](ios/README.md): a SwiftUI/ARKit capture app (camera-only `.formline`), the Core AI on-device runtime for the 15-function partition, Sim(3) VIO anchoring, TSDF/Surface Nets fusion with vertex colors, and GLB/USDZ export. The pure-Swift `PhotoPhantomKit` compiles and passes **35 XCTest cases on Linux**; Python tooling passes **78 tests** on Linux. Core AI `.aimodel` conversion, the exported parity run, and the iOS app build/run remain for a macOS 27 / Apple silicon + iPhone 17 host (`coreai-torch` has no Linux aarch64 wheel; UIKit/ARKit/CoreAI cannot compile here). See the tool and iOS READMEs for commands and exact blockers.


**iPhone 17 feasibility study:** [`docs/IPHONE17_SIM_REPORT.md`](docs/IPHONE17_SIM_REPORT.md) — Linux simulation over 17 real collected sequences (338 frames), compression/memory budgets and A19 roofline verdict: CONDITIONAL GO on runtime/memory (Config A + Q3 mixed ≈1.67 GB incl. fusion, ~22–31 s est.), MIXED on quality (recognisable meshes but 2–4 dB below 512×288 baseline; no device measurements). Code/data in [`tools/lingbot_iphone/sim/`](tools/lingbot_iphone/sim/README.md).

## Licence and credits

Code: [MIT](LICENSE). Upstream models and datasets remain under their own licences: LingBot-Map 2.0 (Robbyant Team, CC BY-NC 4.0), DINOv3 (Meta FAIR), Tanks and Temples, Nerfstudio, BOP YCB-Video, and ARKitScenes. See the upstream repository for full notices.
