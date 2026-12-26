# `tools/lingbot_iphone` — Phase 1: LingBot-Map 2.0 iPhone export tooling

Implements Phase 1 of [`docs/IPHONE_LINGBOT2_PLAN.md`](../../docs/IPHONE_LINGBOT2_PLAN.md): an export-friendly pure-PyTorch streaming reference, the Core AI partition/export pipeline, parity checks, and `coreai-opt` compression scaffolding.

This directory is self-contained Python and runs on any platform with PyTorch (Linux/macOS) for the reference, dry-run, parity, and compression pieces. `.aimodel` export and exported parity require **macOS 27 on Apple silicon with Xcode 27 + `coreai-torch`** (not available on Linux).

## Files

| File | Purpose |
| :--- | :--- |
| `constants.py` | Frozen geometry, sequence, config presets (A/B/C), cache counts, expected function names, upstream/weights path resolution. |
| `INTERFACES.md` | Frozen Phase 1 interface contract. |
| `reference.py` | `LingBotReference`: pure-PyTorch (CPU/MPS) streaming reference (`prefill(8)` + `step(1)`), real sin/cos RoPE helpers, folded masked-bias linears, explicit prefix/window/special KV cache, raw + decoded outputs. No CUDA/FlashInfer. |
| `manifest.py` | Manifest schema v1 (`build_manifest`, `validate_manifest`, `save_manifest`, `load_manifest`, `file_asset`, directory-bundle hashing via `path_bytes` / `sha256_path`). |
| `fetch_weights.py` | Download/verify `robbyant/lingbot-map-v2-base-streaming` (`config.json` + `model.safetensors`); `find_weights_dir`. |
| `export_coreai.py` | Partitions the model into `frame_encoder`, `stream_chunk_{0..5}_{prefill,step}`, `camera_head`, `depth_head`; `export_all(...)` runs `torch.export` → `coreai_torch.TorchConverter` → `.aimodel` + `manifest.json` + `specials.bin`; `write_specials_bin(...)` writes the 10×1024 float32 special-token table; `--dry-run` validates everything with PyTorch only; `run_exported_scan(...)` runs the assets via the Core AI Python runtime on macOS. |
| `phase2_validate.py` | Phase 2 macOS 27 validation driver: preflight → `export_all` per config → manifest/asset/specials verification → optional `coreai-build` AOT compile → `eval_parity golden`/`check`/`exported`; writes combined `phase2_report.json`. Runs `--plan` on Linux without importing Core AI. |
| `eval_parity.py` | CLI: `golden` (synthetic object/room fixtures → reference outputs), `check` (reference vs golden), `exported` (Core AI assets vs golden); emits JSON reports with plan §7 tolerances. |
| `compress_coreai.py` + `configs/` | `coreai-opt` recipes `q0_fp16`, `q1_w8`, `q2_w4_per_block32`, `q2_mxfp4`, `q3_mixed`; tiny-model smoke CLI; `bits_per_weight` report; Core AI finalize/export hooks. |
| `sensitivity.py` | Per-module sensitivity ranking + mixed-precision YAML skeleton from calibration inputs (`--quick` analytical proxy for huge models). |
| `test_*.py` | 78 pytest tests covering RoPE/cache/upstream parity, manifest/export dry-run/MXFP4/mixed compression, parity comparison thresholds, and Phase 2 `specials.bin` + `phase2_validate` CLI. |

## Setup

```bash
# 1. Upstream source (not committed)
git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2

# 2. Python deps
python3 -m venv .venv && . .venv/bin/activate
pip install torch safetensors numpy opencv-python Pillow einops huggingface_hub pyyaml pytest
pip install coreai-opt            # optional, for compression recipes on Linux/macOS

# 3. Weights (4.63 GB, not committed; set LINGBOT_WEIGHTS_DIR to keep them elsewhere)
python -m tools.lingbot_iphone.fetch_weights \
  --out models/lingbot-map-v2-base-streaming --verify

# macOS 27 / Apple silicon only (for .aimodel conversion + exported parity):
python3 -m pip install -U coreai-torch coreai-opt
python3 -c "import coreai_torch, coreai; print(coreai_torch.__version__)"
```

Use a Python 3.11–3.13 environment. Run all commands from the repository root. `LINGBOT_MAP2_SRC` and `LINGBOT_WEIGHTS_DIR` override the default paths.

## Quick start

### Reference engine

```python
import torch
from tools.lingbot_iphone.reference import LingBotReference

ref = LingBotReference.from_weights(device="cpu", dtype=torch.float32, window=8, max_frames=16)
out = ref.prefill(torch.rand(8, 3, 144, 256))       # 8-frame prefix
for i in range(8):
    out = ref.step(torch.rand(3, 144, 256))        # online frame
print(out.tokens.shape, out.depth.shape, ref.cache_state())
```

`FrameOutput` fields: `tokens [n,T,1024]`, `features {4,11,17,23: [n,T,2048]}`, `camera_token [n,2048]`, raw `pose_enc [n,9]` (apply ReLU to dims `7:` on host), raw `depth_raw` / `conf_raw [n,1,H,W]` (host: `depth = exp(raw)`, `conf = 1 + exp(raw)` in FP32), plus decoded `poses_c2w`, `intrinsics`, `depth`, `depth_conf`.

### Core AI export (PyTorch-only dry run on any OS; `.aimodel` on macOS 27)

```bash
# Validates all 15 graphs with torch.export/torch.forward on synthetic inputs
python -m tools.lingbot_iphone.export_coreai --dry-run --config A \
  --out-dir models/iphone_lingbot2/dryrun

# Full conversion (macOS 27 / Apple silicon + coreai-torch)
python -m tools.lingbot_iphone.export_coreai \
  --weights-dir models/lingbot-map-v2-base-streaming \
  --out-dir models/iphone_lingbot2/fp16 \
  --precision fp16 --config A
```

Config A = 256×144, 16 frames (8 prefix + 8 online), window 8; B = 320×192, 24 frames; C = 224×128, 12 frames.

**Partition and I/O** (details are machine-readable in the generated `manifest.json`):

- `frame_encoder`: `images [n,3,H,W]` → `tokens [n,P,1024]` (DINOv3 patch tokens).
- `stream_chunk_{k}_prefill` (n = 8) / `stream_chunk_{k}_step` (n = 1), k = 0..5, four alternating frame+global layers each: `tokens [n,T,1024]` + `frame_rope_cos/sin [n,T,64]` + `global_rope_cos/sin [n,T,64]` (+ `attn_mask [1,1,T,cap]` for `step`) → `tokens`, optional `feature_{4,11,17,23} [n,T,2048]`, `camera_token [n,2048]` at layer 23.
- KV cache states: 8 registered buffers per chunk, `k_l{layer}` / `v_l{layer}` for its four global layers, shape `[16, padded_capacity, 64]` (heads, tokens, head_dim). Token axis layout: `prefix patches (8·P) | window patches (W·P, newest first) | special tokens (5·N_max, newest first) | zero padding`. Config A has 1,152 + 1,152 + 80 = 2,384 active slots padded to 2,432. Prefill overwrites all slots; step uses static concat+slice; the same state NDArrays are reused for all steps of a scan.
- `camera_head`: `camera_tokens [n,2048]` + additive `attn_mask [n,n]` (prefix-causal, from `build_camera_attn_mask`) → raw `pose_enc [n,9]`.
- `depth_head`: `feature_4/11/17/23 [n,T,2048]` + `images [n,3,H,W]` → raw `depth_raw`, `conf_raw [n,1,H,W]`.
- `specials.bin` (next to `manifest.json`, written in both dry-run/pending and real exports): exactly 10 rows × 1024 float32 little-endian = 40,960 bytes, order `camera[0]`, `camera[1]`, `register[0,0..3]`, `register[1,0..3]` (`camera` template `[2,1,1024]`, `register` template `[2,4,1024]`; variant 0 = prefix frame 0, variant 1 = all other frames). Manifest declares `extra.specials = {"path":"specials.bin","dtype":"float32","rows":10,"dim":1024,"camera_shape":[2,1,1024],"register_shape":[2,4,1024]}` and an `assets` entry with `"function": "specials"` (bytes + sha256); pending manifests include the specials file asset while `extra.pending` stays `true`.
- RoPE tables are real float32 cos/sin computed host-side by `frame_rope_cos_sin` / `global_rope_cos_sin`; step mask by `build_step_attn_mask`; decode helpers `activate_pose_raw`, `decode_depth_conf`.

### Parity checks

```bash
# Generate synthetic fixtures + reference golden outputs (needs weights; any OS)
python -m tools.lingbot_iphone.eval_parity golden --out eval/golden --config A

# Fine for CPU smoke tests: smaller geometry
python -m tools.lingbot_iphone.eval_parity golden --out /tmp/golden_small \
  --width 64 --height 64 --max-frames 12 --window 4

# Re-run reference and compare to golden
python -m tools.lingbot_iphone.eval_parity check --golden /tmp/golden_small

# Compare exported .aimodel assets against golden (macOS 27 + Core AI runtime)
python -m tools.lingbot_iphone.eval_parity exported \
  --asset-dir models/iphone_lingbot2/fp16 --golden eval/golden
```

`golden` saves deterministic object/room fixtures, per-frame depth/confidence/pose summaries, final-frame tokens, and `golden_meta.json`. `--synthetic-only` writes fixtures without weights. Tolerances (plan §7) are in `eval_parity.TOLERANCES`: tokens max abs `2e-2`, depth median relative `1e-2`, pose translation `5e-3 m`, rotation `0.5°`, mesh PSNR delta `0.2 dB`. The mesh PSNR gate belongs to the later fusion evaluation.

### Compression (`coreai-opt` 0.6.0)

```bash
# List recipes
python -m tools.lingbot_iphone.compress_coreai --list

# Tiny model smoke run (works on Linux without weights/Core AI)
python -m tools.lingbot_iphone.compress_coreai --module tiny --recipe q1_w8 --apply \
  --out /tmp/q1_report.json

# Sensitivity ranking + suggested mixed config on a tiny model
python -m tools.lingbot_iphone.sensitivity --module tiny --calibration-images 2 \
  --max-modules 8 --out /tmp/sens.json --yaml-out /tmp/q3_generated.yaml

# Real LingBot (needs weights; uses reference/export loaders)
python -m tools.lingbot_iphone.compress_coreai --module lingbot --recipe q3_mixed --apply \
  --out /tmp/q3_report.json
```

Recipes on the tiny 352 k-parameter smoke model (`coreai_opt 0.6.0`): `q0_fp16` 16.0 bpw, `q1_w8` 9.23 bpw, `q2_w4_per_block32` 5.66 bpw, `q2_mxfp4` 5.00 bpw, `q3_mixed` 6.77 bpw. All prepare and run a finite forward pass. `finalize(backend=ExportBackend.CoreAI)` requires the Core AI backend package (macOS); on Linux it records the error and falls back unless `--strict-coreai` is passed. `coreai_opt.inspection.bits_per_weight()` is measured on the prepared fake-quant model before finalize.

## Tests

```bash
python -m py_compile tools/lingbot_iphone/*.py
python -m pytest tools/lingbot_iphone -q        # 78 passed (weights present runs real-weight smoke too)
```

Tests that need weights are skipped when `LINGBOT_WEIGHTS_DIR` / `models/lingbot-map-v2-base-streaming` is absent. `test_reference.py` covers real sin/cos RoPE parity with upstream, `LinearKMaskedBias` folding, cache prefill/step/window/special/rollback semantics, tiny synthetic 24-layer outputs, camera/depth head parity, and the optional real-weights streaming smoke test. `test_export.py` covers manifest/file+directory assets, dry-run export, `specials.bin` + manifest `extra.specials`/asset entry, chunk state ordering, torch.export checks, and cache/mask semantics. `test_phase2.py` covers `specials.bin` layout/roundtrip (mocked + real weights if present) and the `phase2_validate` CLI (`--help`, `--plan` report schema, blocked real-mode exit 2 on non-macOS). `test_eval_parity.py` covers fixture determinism, tolerance boundaries, decoding, CLI and exported-runtime guards. `test_compression.py` covers recipes, MXFP4/mixed config construction, tiny compression forwards, and sensitivity ranking.

## Phase 2 — macOS 27 validation + iPhone bundle

Phase 2 adds `phase2_validate.py`, which runs the complete on-Mac validation chain and writes a combined `phase2_report.json`:

```bash
# On macOS 27 / Apple silicon (full export + manifest verify + optional AOT + parity):
python -m tools.lingbot_iphone.phase2_validate \
  --configs A,B,C --out-dir models/iphone_lingbot2 --compile-aot

# Options: --weights-dir PATH, --precision fp16, --skip-export, --skip-parity,
#          --report PATH (default <out-dir>/phase2_report.json), --seed 0
# Plan only (any OS, including Linux; never imports coreai/coreai_torch, exits 0):
python -m tools.lingbot_iphone.phase2_validate --plan --out-dir /tmp/phase2_plan --configs A,B,C
```

What the real macOS run does per config:
1. Preflight: darwin/arm64, macOS ≥ 27, Xcode + Metal toolchain hints, `coreai_torch` and `coreai.runtime`/`coreai.authoring` imports, `coreai-opt` version, `find_weights_dir`, writable out dir.
2. `export_coreai.export_all(..., do_export=True)` → `<out-dir>/<config>/<precision>/`.
3. Manifest verification with `manifest.load_manifest` + `validate_manifest(asset_root=...)` (sizes/SHA-256 of all assets, `specials.bin` is 40,960 bytes, `extra.specials` + `"function": "specials"` asset entry present).
4. Optional `--compile-aot`: `xcrun coreai-build compile <asset>.aimodel --platform iOS --preferred-compute neural-engine` per asset (status recorded per asset; skipped if `coreai-build` is unavailable).
5. Parity subprocesses: `eval_parity golden --out <out-dir>/reports/<config>/<precision>/golden --config <cfg> --weights-dir ...`, `eval_parity check --golden ...`, `eval_parity exported --asset-dir ... --golden ...`.

Exit codes: `0` pass (or `--plan`), `2` blocked (non-macOS host, missing Core AI/weights; report `status: "blocked"` includes exact macOS commands), `1` validation ran but export/manifest/parity failed. `phase2_report.json` schema: `{schema_version:1, mode:"macos"|"plan", status, created_utc, platform, checks, configs:{A:{export,manifest,aot,parity}}, pass, blockers, warnings, macos_commands}`.

Expected output layout (per config):

```text
models/iphone_lingbot2/<config>/fp16/
  manifest.json          # schema v1, extra.specials + assets entry for specials.bin
  specials.bin           # 10 x 1024 float32 LE = 40,960 bytes
  frame_encoder.aimodel
  stream_chunk_{0..5}_prefill.aimodel
  stream_chunk_{0..5}_step.aimodel
  camera_head.aimodel
  depth_head.aimodel
```

Copy the contents of `models/iphone_lingbot2/<config>/fp16/` into the iPhone app's `Documents/LingBotModels/fp16/` (Files app/Finder file sharing or `xcrun devicectl device copy to`); the app discovers bundles at `LingBotModels/fp16/manifest.json` and reads `specials.bin` via `LingBotSpecials`.

## Known gaps / exact blockers

- **No `.aimodel` was produced on the Linux aarch64 dev host.** `coreai-torch 0.4.4` depends on `coreai-core==1.0.0`, which only publishes wheels for macOS arm64 and manylinux x86_64. Running `export_coreai` without `--dry-run` writes `export_report.json` with `status: "blocked"` and exits 2 with the exact macOS install/run commands. Run the macOS command above to produce `*.aimodel` + `manifest.json`.
- **Exported parity (`eval_parity exported`) requires macOS 27 + the Core AI Python runtime** (`coreai.authoring.AIModelAsset`, `coreai.runtime.NDArray`). On Linux it exits 2 with an explanatory report (assets are still checked for presence, size, and sha256).
- **Full-size golden (`--config A`) was not run on this CPU-only host**; the 64×64 / 12-frame smoke golden completed end-to-end (13.2 s, two scenes) and `check` passed (`tokens_max_abs=0`, `depth_rel_median≈1.5e-4`, pose translation 0, rotation ≈0.02°).
- `q3_mixed.yaml` module-name regexes are a **skeleton** based on expected LingBot module names; refine with `sensitivity.py --yaml-out` on real weights.
- **QAT (plan Q6) is intentionally a `NotImplementedError` stub**; `q4` activation quantization and `q5` KV-cache quantization are documented in the plan/configs but not implemented in Phase 1.
- The reference/cache layout in `reference.py` uses dynamic concat/trim; only `export_coreai.py` builds the static padded cache buffers for Core AI.
- Model weights are not committed (keep them under `models/`, gitignored; LingBot-Map 2.0 weights are CC BY-NC 4.0).

## Feasibility simulation (iPhone 17)

`tools/lingbot_iphone/sim/` contains the Linux feasibility study: 17 collected real sequences (338 frames, provenance/licences in `sim/dataset_manifest.json`), reference-engine quality/fusion runs on configs A/B/C/H, coreai-opt compression/memory analysis, and the A19 roofline model. See [`docs/IPHONE17_SIM_REPORT.md`](../../docs/IPHONE17_SIM_REPORT.md) and [`sim/README.md`](sim/README.md). All device latency/memory figures are analytical estimates, not iPhone measurements.
