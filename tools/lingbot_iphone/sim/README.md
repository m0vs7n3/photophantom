# iPhone 17 LingBot-Map 2.0 feasibility simulation

Linux simulation for the question: *can an iPhone 17-class device (A19, 8 GB, iOS 27 Core AI) run LingBot-Map 2.0 end-to-end and produce decent 3D reconstruction?*

**All performance/memory numbers are analytical estimates, not iPhone measurements.** Quality numbers are measured by running the pure-PyTorch reference engine on CPU at phone-sized geometry; quantization sensitivity is measured on standalone block replicas (the full 1.157 B model was never loaded quantized on CPU); no Core AI/ANE execution is possible on Linux.

Contract & ownership: [`INTERFACES.md`](INTERFACES.md). Full report: [`docs/IPHONE17_SIM_REPORT.md`](../../../docs/IPHONE17_SIM_REPORT.md).

## Contents

| File | Purpose |
| :--- | :--- |
| `dataset_curation.py` | Downloads/selects frames, builds/verifies `.formline` bundles, contact sheet. |
| `dataset_manifest.json` | 17 sequences / 338 frames with URLs, licences, attribution + 23 supplementary paper/repo media items. |
| `run_quality.py`, `metrics.py`, `results/quality_metrics.json` | Reference-engine streaming on configs A/B/C/H, reprojection/depth/pose metrics, Python TSDF/mesh sanity, renders. |
| `run_compression.py`, `results/compression_metrics.json` | Header-exact weight/KV accounting, coreai-opt recipe sensitivity on real block replicas, memory budgets, RLIMIT check. |
| `perf_model.py`, `results/perf_model.json` | Per-function FLOPs/traffic, A19 roofline estimates, memory budgets, sensitivity, verdict. |

Small outputs (JSON, render sheets, GLB samples) are committed under `results/` and `docs/sim_assets/`. Raw downloads/frames stay in `/tmp/opencode/sim` (symlinked to `/home/johann/.cache/opencode/sim-data`), never committed.

## Reproduce

```bash
cd /tmp/opencode/phase1/photophantom
PY=/tmp/opencode/phase1/.venv/bin/python

# 1) Data (raw media under /tmp/opencode/sim; requires network + ffmpeg + pymupdf)
$PY tools/lingbot_iphone/sim/dataset_curation.py all

# 2) Quality + fusion (full reference inference on CPU; ~1 h)
$PY tools/lingbot_iphone/sim/run_quality.py --out /tmp/opencode/sim/results/quality_metrics.json

# 3) Compression + memory (~2-3 min; does not load full model)
$PY tools/lingbot_iphone/sim/run_compression.py --out /tmp/opencode/sim/results/compression_metrics.json

# 4) Performance model (pure Python, ~1 s; ingests compression_metrics.json)
$PY tools/lingbot_iphone/sim/perf_model.py \
  --out /tmp/opencode/sim/results/perf_model.json \
  --report docs/sim_assets/perf_tables.md \
  --repo-json tools/lingbot_iphone/sim/results/perf_model.json
```

Configs: **A** 256×144 / 16 frames / window 8; **B** 320×192 / 24 (B16 = 16) / window 8; **C** 224×128 / 12 / window 4; **H** 512×288 / 16 / window 8 baseline.
