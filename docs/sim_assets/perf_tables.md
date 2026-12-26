# LingBot-Map 2.0 on iPhone 17 — Analytical Performance Tables

> **ANALYTICAL ESTIMATES ONLY - not device measurements.** Generated 2026-12-26T12:59:10Z by `tools/lingbot_iphone/sim/perf_model.py`.
> All latency, traffic and memory figures are roofline/accounting estimates from model anatomy and export manifest
> shapes, using reported A19 figures (35 TOPS FP16, 68.2 GB/s). They are not measurements and must be validated on device.

## 1. Assumptions snapshot

| Item | Value |
| :--- | :--- |
| Device / NPU | iPhone 17 / iPhone 17 Pro (Apple A19 / A19 Pro, 16-core ANE) |
| Peak FP16 compute | 35 TOPS = 35 TFLOP/s (2 FLOPs per MAC) |
| Peak memory bandwidth | 68.2 GB/s (decimal) |
| Compute efficiency scenarios | 10% (pessimistic) / 20% (neutral) / 35% (optimistic) of peak |
| Memory efficiency scenarios | 70% (pessimistic) / 80% (neutral, optimistic); main latency table at 80% |
| Roofline rule | per stage: `t = max(FLOPs/(peak*eff_c), bytes/(BW*eff_m))`, summed over stages |
| Fixed launch/runtime overhead | 2–5 s (mid 3.5 s) |
| Fusion + texturing (on-device, plan §4.6) | 10–25 s (mid 17.5 s) |
| Activation traffic overlay | `tokens × D × 2 B × 10` per transformer block-layer (secondary overlay; sensitivity 0/20 shown) |
| Runtime + app footprint | 0.30 GB (range 0.25–0.35) |
| Fusion buffers overlay | 0.20 GB (worst case: weights not released); released case reported too |
| Latency gate | p95 end-to-end ≤ 120 s (evaluated on worst-case overhead+fusion) |
| Memory gates | iPhone 17 8 GB: ≤ 1.8 GB target, ≤ 2.2 GB hard; iPhone 17 Pro 12 GB budget ≤ 2.5 GB |

## 2. Architecture and parameter accounting

Parameter source: safetensors header: /tmp/opencode/phase1/photophantom/models/lingbot-map-v2-base-streaming/model.safetensors. Total **1,156,796,676** parameters (1156.80 M); safetensors stored FP32 = 4.627 GB; FP16 = 2.314 GB.

| Component | Params (M) | Share | FP16 (GB) | FLOPs accounting | Notes |
| :--- | ---: | ---: | ---: | :--- | :--- |
| DINOv3 ViT-L/16 encoder blocks (24) | 302.43 | 26.1% | 0.605 | 24 × [2·12D²·nT linear + n·4·T²·D attention] + n patch-embed conv 2·3·D·256·P | 12.601M/block (includes extra DINOv3 qk-norm/ls params vs frame/global 12.599M) |
| Frame blocks (24, per-frame attention) | 302.36 | 26.1% | 0.605 | 24 × [2·12D²·nT linear + n·4·T²·D attention] | 12.5985M/block: qkv 3D², proj D², MLP 8D² (hidden 4D), norms/biases/ls |
| Global blocks (24, causal cross-frame KV) | 302.36 | 26.1% | 0.605 | 24 × [2·12D²·tokens linear + 4·T·K·D attention] | Prefill K=8T (bidirectional over 8T); step K=active cached tokens |
| Camera head (4 iters × 4 CameraBlocks dim 2048) | 216.17 | 18.7% | 0.432 | 4 iters × [4 blocks · (2·50.33M·n linear + 4·n²·2048 attn) + modulation/branch] | Weights reused across 4 iterations → 4×216.17M = 864.7M weight elements read per batched call |
| DPT depth head (layers 4,11,17,23) | 32.65 | 2.8% | 0.065 | Per frame: projects + ConvTranspose/Conv resize + layer RNs + 4 refinenets + output convs (exact DPT op list in code) | Convs at H/4..H/2 dominate; 0.513 TFLOP for A N=16 (~32.1 GFLOP/frame at 256×144) |
| Misc (patch embed + CLS/storage/norm + agg tokens) | 0.81 | 0.1% | 0.002 | patch_embed conv 2·3·1024·256·P per frame; CLS/storage/norm negligible | patch_embed.proj 0.787M + CLS/storage/mask tokens/norm/rope 0.008M + aggregator special tokens 0.010M = 0.806M; weight traffic bucketed with frame_encoder/stream_chunks |
| **Total** | **1156.80** | **100%** | **2.314** | | |

Notes: `D = 1024`, `T = P + 5` tokens per frame (`P = (W/16)·(H/16)` patches + 1 camera + 4 register special tokens), `MLP hidden = 4D = 4096` (camera 8192). Linear FLOPs use weight matrices only (`12·D² = 12,582,912` per 1024-dim block); LayerNorm/RoPE/softmax/activation FLOPs are omitted (<1%). The encoder internally computes on `P + 5` tokens (1 CLS + 4 storage + P patches) and outputs `P` patch tokens. Camera head verified: `CameraBlock(2048, 16)` = qkv 3·2048² + proj 2048² + MLP 2048→8192→2048 = 50.33M linear weights (50.36M total) × 4 blocks × 4 iterations + embed_pose 18K + poseLN_modulation 12.58M + pose_branch 2.11M ≈ 216.17M; weights are shared across iterations so each call reads 4×216.17M elements.

## 3. Precision recipes and weight footprint

| Recipe | coreai-opt key | Effective bpw | Weight bytes (GB) | Source | Per-function GB (encoder / stream / camera / depth) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| FP16 | `q0_fp16` | 16.000 | 2.314 | compression_metrics.json (Exact analytic storage accounting from safetensors header (no weights loaded): quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas.) | 0.606 / 1.209 / 0.432 / 0.065 |
| W8 | `q1_w8` | 8.020 | 1.160 | compression_metrics.json (Exact analytic storage accounting from safetensors header (no weights loaded): quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas.) | 0.304 / 0.606 / 0.217 / 0.033 |
| W4 | `q2_w4_per_block32` | 4.522 | 0.654 | compression_metrics.json (Exact analytic storage accounting from safetensors header (no weights loaded): quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas.) | 0.172 / 0.341 / 0.122 / 0.018 |
| MXFP4 | `q2_mxfp4` | 4.272 | 0.618 | compression_metrics.json (Exact analytic storage accounting from safetensors header (no weights loaded): quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas.) | 0.163 / 0.322 / 0.115 / 0.017 |
| Q3_mixed | `q3_mixed` | 4.853 | 0.702 | compression_metrics.json (Exact analytic storage accounting from safetensors header (no weights loaded): quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas.) | 0.183 / 0.341 / 0.159 / 0.019 |

Analytical byte accounting from the checkpoint header: FP16 = 16 bpw; W8 = INT8 per-channel on all Linear/Conv weights ≥4096 elements (1,155,431,424 params) + FP16 scales (~0.02 bpw) + FP16 remainder; W4 = INT4 per-block32 + FP16 scale (4.5 bpw) on 1,154,626,560 params (patch_embed.proj in_channels=3, embed_pose 9-wide, output_conv2.2 64-elem weights stay FP16); MXFP4 = 4.25 bpw on same set; Q3 mixed = INT8 on 109.38M params (encoder blocks 0/23, camera attn.proj+mlp.fc2, depth output convs), INT4 on 1,045.24M, FP16 on 2.17M remainder/norms/biases. The q3_mixed YAML regexes were corrected to the real module tree (aggregator.patch_embed.blocks.0/23 INT8, blocks 1..22 INT4, patch-embed/tokens/norms FP16). compression_metrics.json supplies header-exact recipe sizes (Q3 0.702 GB / 4.853 bpw; W8 1.160 GB / 8.020 bpw after adding LinearKMaskedBias and ConvTranspose2d coverage).
Compression metrics ingest: header-exact accounting from compression_metrics.json.

## 4. Token geometry and KV-cache budget

| Config | Size | N | W | P | T=P+5 | Prefix slots | Window slots | Special slots | Capacity tokens (padded) | Active final tokens | KV capacity FP16 (GB / MiB) | KV final active (GB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 256×144 | 16 | 8 | 144 | 149 | 1152 | 1152 | 80 | 2432 | 2384 | 0.239 / 228.0 | 0.234 |
| B | 320×192 | 24 | 8 | 240 | 245 | 1920 | 1920 | 120 | 3968 | 3960 | 0.390 / 372.0 | 0.389 |
| B16 | 320×192 | 16 | 8 | 240 | 245 | 1920 | 1920 | 80 | 3968 | 3920 | 0.390 / 372.0 | 0.385 |
| C | 224×128 | 12 | 4 | 112 | 117 | 896 | 448 | 60 | 1408 | 1404 | 0.138 / 132.0 | 0.138 |
| H | 512×288 | 16 | 8 | 576 | 581 | 4608 | 4608 | 80 | 9344 | 9296 | 0.919 / 876.0 | 0.914 |

Cache layout (manifest): prefix patches (8·P, resident) | window patches (W·P newest-first; whole W·P slots always allocated) | special tokens (5·N newest-first) | zero padding to 64-token alignment. Each token costs 24 layers × 1024 dims × 2 (K,V) × 2 bytes = 96 KiB (98,304 B) in FP16. Active cached tokens after frame i (0-based) committed_after = i+1: `K_i = 8·P + min(max(i+1-8,0), W)·P + 5·(i+1)`; the exported step graph nevertheless attends over the full padded capacity with an additive mask and copies the full cache buffer (modeled as the `static_graph` sensitivity).

## 5. Estimated latency vs config × precision × compute efficiency

All latency values are **analytical estimates** in seconds, memory efficiency 80%. Each cell: `core / e2e_mid` where `core` = sum of per-stage roofline times, `e2e_mid` = core + fixed overhead mid (3.5 s) + fusion mid (17.5 s). Pass/fail (P/F) is evaluated on `e2e_max` = core + 5 s + 25 s vs 120 s. B16 = 320×192 on 16 frames; H = 512×288 high-res baseline.

### Compute efficiency 10% (3.50 TFLOP/s effective), memory efficiency 80% (54.6 GB/s)

| Config | FLOPs (TFLOP) | FP16 core / e2e_mid (P/F) | W8 core / e2e_mid (P/F) | W4 core / e2e_mid (P/F) | MXFP4 core / e2e_mid (P/F) | Q3_mixed core / e2e_mid (P/F) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5.29 | 1.54 / 22.5 (P) | 1.52 / 22.5 (P) | 1.51 / 22.5 (P) | 1.51 / 22.5 (P) | 1.52 / 22.5 (P) |
| B | 13.99 | 4.02 / 25.0 (P) | 4.00 / 25.0 (P) | 4.00 / 25.0 (P) | 4.00 / 25.0 (P) | 4.00 / 25.0 (P) |
| B16 | 9.15 | 2.64 / 23.6 (P) | 2.62 / 23.6 (P) | 2.61 / 23.6 (P) | 2.61 / 23.6 (P) | 2.62 / 23.6 (P) |
| C | 3.04 | 0.89 / 21.9 (P) | 0.88 / 21.9 (P) | 0.87 / 21.9 (P) | 0.87 / 21.9 (P) | 0.87 / 21.9 (P) |
| H | 25.44 | 7.29 / 28.3 (P) | 7.28 / 28.3 (P) | 7.27 / 28.3 (P) | 7.27 / 28.3 (P) | 7.27 / 28.3 (P) |

### Compute efficiency 20% (7.00 TFLOP/s effective), memory efficiency 80% (54.6 GB/s)

| Config | FLOPs (TFLOP) | FP16 core / e2e_mid (P/F) | W8 core / e2e_mid (P/F) | W4 core / e2e_mid (P/F) | MXFP4 core / e2e_mid (P/F) | Q3_mixed core / e2e_mid (P/F) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5.29 | 0.79 / 21.8 (P) | 0.77 / 21.8 (P) | 0.76 / 21.8 (P) | 0.76 / 21.8 (P) | 0.76 / 21.8 (P) |
| B | 13.99 | 2.03 / 23.0 (P) | 2.01 / 23.0 (P) | 2.00 / 23.0 (P) | 2.00 / 23.0 (P) | 2.01 / 23.0 (P) |
| B16 | 9.15 | 1.33 / 22.3 (P) | 1.32 / 22.3 (P) | 1.31 / 22.3 (P) | 1.31 / 22.3 (P) | 1.31 / 22.3 (P) |
| C | 3.04 | 0.49 / 21.5 (P) | 0.45 / 21.4 (P) | 0.44 / 21.4 (P) | 0.44 / 21.4 (P) | 0.44 / 21.4 (P) |
| H | 25.44 | 3.66 / 24.7 (P) | 3.65 / 24.6 (P) | 3.64 / 24.6 (P) | 3.64 / 24.6 (P) | 3.64 / 24.6 (P) |

### Compute efficiency 35% (12.25 TFLOP/s effective), memory efficiency 80% (54.6 GB/s)

| Config | FLOPs (TFLOP) | FP16 core / e2e_mid (P/F) | W8 core / e2e_mid (P/F) | W4 core / e2e_mid (P/F) | MXFP4 core / e2e_mid (P/F) | Q3_mixed core / e2e_mid (P/F) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 5.29 | 0.61 / 21.6 (P) | 0.47 / 21.5 (P) | 0.44 / 21.4 (P) | 0.44 / 21.4 (P) | 0.44 / 21.4 (P) |
| B | 13.99 | 1.30 / 22.3 (P) | 1.16 / 22.2 (P) | 1.15 / 22.1 (P) | 1.15 / 22.1 (P) | 1.15 / 22.2 (P) |
| B16 | 9.15 | 0.83 / 21.8 (P) | 0.76 / 21.8 (P) | 0.75 / 21.8 (P) | 0.75 / 21.8 (P) | 0.76 / 21.8 (P) |
| C | 3.04 | 0.36 / 21.4 (P) | 0.28 / 21.3 (P) | 0.26 / 21.3 (P) | 0.26 / 21.3 (P) | 0.26 / 21.3 (P) |
| H | 25.44 | 2.11 / 23.1 (P) | 2.09 / 23.1 (P) | 2.08 / 23.1 (P) | 2.08 / 23.1 (P) | 2.09 / 23.1 (P) |

Note: FLOPs are identical across precisions (weight-only quantization). e2e range = core + overhead/fusion [2–5 s + 10–25 s]; at 70% memory efficiency memory times are 80/70 = 1.143× the 80% values. A second table in the JSON gives e2e_min/e2e_max per row.

## 6. Scenario summary (pessimistic / neutral / optimistic)

Scenarios: pessimistic = compute 10% & memory 70%; neutral = 20% & 80%; optimistic = 35% & 80%. Values are e2e_mid (s) / peak memory incl. fusion overlay (GB).

| Config | Precision | FLOPs TFLOP | Pessimistic core / e2e / mem | Neutral core / e2e / mem | Optimistic core / e2e / mem | Dominant stage (neutral) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| A | FP16 | 5.29 | 1.54 / 22.5 / 3.28 | 0.79 / 21.8 / 3.28 | 0.61 / 21.6 / 3.28 | stream_steps (memory) |
| A | W8 | 5.29 | 1.52 / 22.5 / 2.13 | 0.77 / 21.8 / 2.13 | 0.47 / 21.5 / 2.13 | stream_steps (compute) |
| A | W4 | 5.29 | 1.51 / 22.5 / 1.62 | 0.76 / 21.8 / 1.62 | 0.44 / 21.4 / 1.62 | stream_steps (compute) |
| A | MXFP4 | 5.29 | 1.51 / 22.5 / 1.58 | 0.76 / 21.8 / 1.58 | 0.44 / 21.4 / 1.58 | stream_steps (compute) |
| A | Q3_mixed | 5.29 | 1.52 / 22.5 / 1.67 | 0.76 / 21.8 / 1.67 | 0.44 / 21.4 / 1.67 | stream_steps (compute) |
| B | FP16 | 13.99 | 4.02 / 25.0 / 3.77 | 2.03 / 23.0 / 3.77 | 1.30 / 22.3 / 3.77 | stream_steps (compute) |
| B | W8 | 13.99 | 4.01 / 25.0 / 2.61 | 2.01 / 23.0 / 2.61 | 1.16 / 22.2 / 2.61 | stream_steps (compute) |
| B | W4 | 13.99 | 4.00 / 25.0 / 2.11 | 2.00 / 23.0 / 2.11 | 1.15 / 22.1 / 2.11 | stream_steps (compute) |
| B | MXFP4 | 13.99 | 4.00 / 25.0 / 2.07 | 2.00 / 23.0 / 2.07 | 1.15 / 22.1 / 2.07 | stream_steps (compute) |
| B | Q3_mixed | 13.99 | 4.00 / 25.0 / 2.16 | 2.01 / 23.0 / 2.16 | 1.15 / 22.2 / 2.16 | stream_steps (compute) |
| B16 | FP16 | 9.15 | 2.64 / 23.6 / 3.58 | 1.33 / 22.3 / 3.58 | 0.83 / 21.8 / 3.58 | stream_steps (compute) |
| B16 | W8 | 9.15 | 2.62 / 23.6 / 2.43 | 1.32 / 22.3 / 2.43 | 0.76 / 21.8 / 2.43 | stream_steps (compute) |
| B16 | W4 | 9.15 | 2.62 / 23.6 / 1.92 | 1.31 / 22.3 / 1.92 | 0.75 / 21.8 / 1.92 | stream_steps (compute) |
| B16 | MXFP4 | 9.15 | 2.62 / 23.6 / 1.88 | 1.31 / 22.3 / 1.88 | 0.75 / 21.8 / 1.88 | stream_steps (compute) |
| B16 | Q3_mixed | 9.15 | 2.62 / 23.6 / 1.97 | 1.31 / 22.3 / 1.97 | 0.76 / 21.8 / 1.97 | stream_steps (compute) |
| C | FP16 | 3.04 | 0.90 / 21.9 / 3.08 | 0.49 / 21.5 / 3.08 | 0.36 / 21.4 / 3.08 | stream_prefill (compute) |
| C | W8 | 3.04 | 0.88 / 21.9 / 1.93 | 0.45 / 21.4 / 1.93 | 0.28 / 21.3 / 1.93 | stream_prefill (compute) |
| C | W4 | 3.04 | 0.87 / 21.9 / 1.42 | 0.44 / 21.4 / 1.42 | 0.26 / 21.3 / 1.42 | stream_prefill (compute) |
| C | MXFP4 | 3.04 | 0.87 / 21.9 / 1.39 | 0.44 / 21.4 / 1.39 | 0.26 / 21.3 / 1.39 | stream_prefill (compute) |
| C | Q3_mixed | 3.04 | 0.88 / 21.9 / 1.47 | 0.44 / 21.4 / 1.47 | 0.26 / 21.3 / 1.47 | stream_prefill (compute) |
| H | FP16 | 25.44 | 7.30 / 28.3 / 4.63 | 3.66 / 24.7 / 4.63 | 2.11 / 23.1 / 4.63 | stream_steps (compute) |
| H | W8 | 25.44 | 7.28 / 28.3 / 3.48 | 3.65 / 24.6 / 3.48 | 2.09 / 23.1 / 3.48 | stream_steps (compute) |
| H | W4 | 25.44 | 7.27 / 28.3 / 2.97 | 3.64 / 24.6 / 2.97 | 2.08 / 23.1 / 2.97 | stream_steps (compute) |
| H | MXFP4 | 25.44 | 7.27 / 28.3 / 2.94 | 3.64 / 24.6 / 2.94 | 2.08 / 23.1 / 2.94 | stream_steps (compute) |
| H | Q3_mixed | 25.44 | 7.27 / 28.3 / 3.02 | 3.64 / 24.6 / 3.02 | 2.09 / 23.1 / 3.02 | stream_steps (compute) |

## 7. Per-stage breakdown (neutral efficiency 20% compute / 80% memory)

Groups aggregate frames/chunks. `t_c` = FLOPs/(7 TFLOP/s), `t_m` = bytes/(54.56 GB/s), `t_stage` = sum over stages of max(t_c, t_m). `bytes` = weights + KV + activation overlay (×10) traffic.

### Config A + Q3_mixed (core 0.764 s; dominant stream_steps [compute])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 1478.4 | 1.650 | 0.000 | 1.175 | 2.826 | 0.211 | 0.052 | 0.211 | 27.6% | compute |
| stream_prefill | 1597.0 | 0.341 | 0.234 | 1.172 | 1.747 | 0.228 | 0.032 | 0.228 | 29.9% | compute |
| stream_steps | 1675.6 | 2.729 | 2.582 | 1.172 | 6.483 | 0.239 | 0.119 | 0.239 | 31.3% | compute |
| camera_head | 27.7 | 0.635 | 0.000 | 0.016 | 0.651 | 0.004 | 0.012 | 0.012 | 1.6% | memory |
| depth_head | 513.5 | 0.019 | 0.000 | 1.607 | 1.625 | 0.073 | 0.030 | 0.073 | 9.6% | compute |

### Config A + FP16 (core 0.792 s; dominant stream_steps [memory])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 1478.4 | 5.458 | 0.000 | 1.175 | 6.633 | 0.211 | 0.122 | 0.211 | 26.7% | compute |
| stream_prefill | 1597.0 | 1.209 | 0.234 | 1.172 | 2.616 | 0.228 | 0.048 | 0.228 | 28.8% | compute |
| stream_steps | 1675.6 | 9.676 | 2.582 | 1.172 | 13.430 | 0.239 | 0.246 | 0.247 | 31.2% | memory |
| camera_head | 27.7 | 1.729 | 0.000 | 0.016 | 1.745 | 0.004 | 0.032 | 0.032 | 4.0% | memory |
| depth_head | 513.5 | 0.065 | 0.000 | 1.607 | 1.672 | 0.073 | 0.031 | 0.073 | 9.3% | compute |

### Config A + W8 (core 0.768 s; dominant stream_steps [compute])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 1478.4 | 2.737 | 0.000 | 1.175 | 3.912 | 0.211 | 0.072 | 0.211 | 27.5% | compute |
| stream_prefill | 1597.0 | 0.606 | 0.234 | 1.172 | 2.012 | 0.228 | 0.037 | 0.228 | 29.7% | compute |
| stream_steps | 1675.6 | 4.850 | 2.582 | 1.172 | 8.604 | 0.239 | 0.158 | 0.239 | 31.2% | compute |
| camera_head | 27.7 | 0.866 | 0.000 | 0.016 | 0.882 | 0.004 | 0.016 | 0.016 | 2.1% | memory |
| depth_head | 513.5 | 0.033 | 0.000 | 1.607 | 1.640 | 0.073 | 0.030 | 0.073 | 9.5% | compute |

### Config B + Q3_mixed (core 2.005 s; dominant stream_steps [compute])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 3702.1 | 3.117 | 0.000 | 2.899 | 6.016 | 0.529 | 0.110 | 0.529 | 26.4% | compute |
| stream_prefill | 2792.5 | 0.341 | 0.385 | 1.927 | 2.653 | 0.399 | 0.049 | 0.399 | 19.9% | compute |
| stream_steps | 6179.3 | 5.458 | 10.487 | 3.854 | 19.799 | 0.883 | 0.363 | 0.883 | 44.0% | compute |
| camera_head | 41.6 | 0.635 | 0.000 | 0.024 | 0.658 | 0.006 | 0.012 | 0.012 | 0.6% | memory |
| depth_head | 1279.5 | 0.019 | 0.000 | 4.016 | 4.034 | 0.183 | 0.074 | 0.183 | 9.1% | compute |

### Config C + Q3_mixed (core 0.443 s; dominant stream_prefill [compute])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 866.2 | 0.917 | 0.000 | 0.692 | 1.609 | 0.124 | 0.029 | 0.124 | 27.9% | compute |
| stream_prefill | 1227.5 | 0.341 | 0.184 | 0.920 | 1.445 | 0.175 | 0.026 | 0.175 | 39.6% | compute |
| stream_steps | 627.2 | 1.365 | 0.745 | 0.460 | 2.569 | 0.090 | 0.047 | 0.090 | 20.2% | compute |
| camera_head | 20.8 | 0.635 | 0.000 | 0.012 | 0.647 | 0.003 | 0.012 | 0.012 | 2.7% | memory |
| depth_head | 298.5 | 0.019 | 0.000 | 0.937 | 0.956 | 0.043 | 0.018 | 0.043 | 9.6% | compute |

### Config H + Q3_mixed (core 3.642 s; dominant stream_steps [compute])

| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| frame_encoder | 6160.0 | 1.650 | 0.000 | 4.583 | 6.234 | 0.880 | 0.114 | 0.880 | 24.2% | compute |
| stream_prefill | 8003.8 | 0.341 | 0.914 | 4.569 | 5.824 | 1.143 | 0.107 | 1.143 | 31.4% | compute |
| stream_steps | 9198.4 | 2.729 | 9.887 | 4.569 | 17.185 | 1.314 | 0.315 | 1.314 | 36.1% | compute |
| camera_head | 27.7 | 0.635 | 0.000 | 0.016 | 0.651 | 0.004 | 0.012 | 0.012 | 0.3% | memory |
| depth_head | 2047.2 | 0.019 | 0.000 | 6.426 | 6.444 | 0.292 | 0.118 | 0.292 | 8.0% | compute |

## 8. Peak memory budget

`Peak inference` = weights + KV capacity (FP16) + retained features/tokens/images + working activations + runtime/app 0.30 GB. `Peak + fusion` adds 0.20 GB fusion buffers worst-case (weights retained). `Weights released for fusion` = fusion buffers 0.20 + runtime 0.30 + 0.05 GB compact inputs. All in decimal GB.

| Config | Precision | Weights | KV cap | Retained | Working (driver) | Runtime | Peak inference | Peak + fusion | Fusion (weights released) | ≤1.8 target (inf / +fusion) | ≤2.2 hard (inf / +fusion) | ≤2.5 Pro (+fusion) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| A | FP16 | 2.314 | 0.239 | 0.048 | 0.178 (depth_head_work) | 0.30 | 3.079 | 3.279 | 0.550 | N / N | N / N | N / N |
| A | W8 | 1.160 | 0.239 | 0.048 | 0.178 (depth_head_work) | 0.30 | 1.925 | 2.125 | 0.550 | N / N | Y / Y | Y / Y |
| A | W4 | 0.654 | 0.239 | 0.048 | 0.178 (depth_head_work) | 0.30 | 1.419 | 1.619 | 0.550 | Y / Y | Y / Y | Y / Y |
| A | MXFP4 | 0.618 | 0.239 | 0.048 | 0.178 (depth_head_work) | 0.30 | 1.383 | 1.583 | 0.550 | Y / Y | Y / Y | Y / Y |
| A | Q3_mixed | 0.702 | 0.239 | 0.048 | 0.178 (depth_head_work) | 0.30 | 1.467 | 1.667 | 0.550 | Y / Y | Y / Y | Y / Y |
| B | FP16 | 2.314 | 0.390 | 0.118 | 0.446 (depth_head_work) | 0.30 | 3.568 | 3.768 | 0.550 | N / N | N / N | N / N |
| B | W8 | 1.160 | 0.390 | 0.118 | 0.446 (depth_head_work) | 0.30 | 2.414 | 2.614 | 0.550 | N / N | N / N | Y / N |
| B | W4 | 0.654 | 0.390 | 0.118 | 0.446 (depth_head_work) | 0.30 | 1.908 | 2.108 | 0.550 | N / N | Y / Y | Y / Y |
| B | MXFP4 | 0.618 | 0.390 | 0.118 | 0.446 (depth_head_work) | 0.30 | 1.872 | 2.072 | 0.550 | N / N | Y / Y | Y / Y |
| B | Q3_mixed | 0.702 | 0.390 | 0.118 | 0.446 (depth_head_work) | 0.30 | 1.956 | 2.156 | 0.550 | N / N | Y / Y | Y / Y |
| B16 | FP16 | 2.314 | 0.390 | 0.079 | 0.297 (depth_head_work) | 0.30 | 3.380 | 3.580 | 0.550 | N / N | N / N | N / N |
| B16 | W8 | 1.160 | 0.390 | 0.079 | 0.297 (depth_head_work) | 0.30 | 2.226 | 2.426 | 0.550 | N / N | N / N | Y / Y |
| B16 | W4 | 0.654 | 0.390 | 0.079 | 0.297 (depth_head_work) | 0.30 | 1.720 | 1.920 | 0.550 | Y / N | Y / Y | Y / Y |
| B16 | MXFP4 | 0.618 | 0.390 | 0.079 | 0.297 (depth_head_work) | 0.30 | 1.684 | 1.884 | 0.550 | Y / N | Y / Y | Y / Y |
| B16 | Q3_mixed | 0.702 | 0.390 | 0.079 | 0.297 (depth_head_work) | 0.30 | 1.768 | 1.968 | 0.550 | Y / N | Y / Y | Y / Y |
| C | FP16 | 2.314 | 0.138 | 0.028 | 0.104 (depth_head_work) | 0.30 | 2.884 | 3.084 | 0.550 | N / N | N / N | N / N |
| C | W8 | 1.160 | 0.138 | 0.028 | 0.104 (depth_head_work) | 0.30 | 1.730 | 1.930 | 0.550 | Y / N | Y / Y | Y / Y |
| C | W4 | 0.654 | 0.138 | 0.028 | 0.104 (depth_head_work) | 0.30 | 1.225 | 1.425 | 0.550 | Y / Y | Y / Y | Y / Y |
| C | MXFP4 | 0.618 | 0.138 | 0.028 | 0.104 (depth_head_work) | 0.30 | 1.188 | 1.388 | 0.550 | Y / Y | Y / Y | Y / Y |
| C | Q3_mixed | 0.702 | 0.138 | 0.028 | 0.104 (depth_head_work) | 0.30 | 1.272 | 1.472 | 0.550 | Y / Y | Y / Y | Y / Y |
| H | FP16 | 2.314 | 0.919 | 0.187 | 0.714 (depth_head_work) | 0.30 | 4.433 | 4.633 | 0.550 | N / N | N / N | N / N |
| H | W8 | 1.160 | 0.919 | 0.187 | 0.714 (depth_head_work) | 0.30 | 3.279 | 3.479 | 0.550 | N / N | N / N | N / N |
| H | W4 | 0.654 | 0.919 | 0.187 | 0.714 (depth_head_work) | 0.30 | 2.773 | 2.973 | 0.550 | N / N | N / N | N / N |
| H | MXFP4 | 0.618 | 0.919 | 0.187 | 0.714 (depth_head_work) | 0.30 | 2.737 | 2.937 | 0.550 | N / N | N / N | N / N |
| H | Q3_mixed | 0.702 | 0.919 | 0.187 | 0.714 (depth_head_work) | 0.30 | 2.821 | 3.021 | 0.550 | N / N | N / N | N / N |

Working activation driver is the batched DPT depth head for all configs (per-frame working ≈ 11.2 MB at 256×144, 18.6 MB at 320×192, 8.7 MB at 224×128, 44.6 MB at 512×288; multiplied by batch N). Mitigation: depth-head batch chunking (e.g. 4 frames) cuts working memory ~N/4× at the cost of extra weight reads (small: 32.65M params per extra call).

## 9. Sensitivity analysis

### 9.1 Resolution sweep (N=16, W=8, Q3_mixed, neutral 20%/80%)

| Size | P | T | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) | KV cap (GB) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224×128 | 112 | 117 | 4.08 | 0.591 | 21.6 | 1.367 | 1.567 | 0.189 |
| 256×144 | 144 | 149 | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 | 0.239 |
| 320×192 | 240 | 245 | 9.15 | 1.315 | 22.3 | 1.768 | 1.968 | 0.390 |
| 384×224 | 336 | 341 | 13.36 | 1.916 | 22.9 | 2.069 | 2.269 | 0.541 |
| 512×288 | 576 | 581 | 25.44 | 3.642 | 24.6 | 2.821 | 3.021 | 0.919 |

### 9.2 Frame-count sweep (256×144, W=8, Q3_mixed, neutral)

| N | Capacity tokens | KV cap (GB) | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 2368 | 0.233 | 3.27 | 0.476 | 21.5 | 1.376 | 1.576 |
| 12 | 2368 | 0.233 | 3.93 | 0.571 | 21.6 | 1.404 | 1.604 |
| 14 | 2432 | 0.239 | 4.61 | 0.667 | 21.7 | 1.439 | 1.639 |
| 16 | 2432 | 0.239 | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| 20 | 2432 | 0.239 | 6.67 | 0.959 | 22.0 | 1.524 | 1.724 |
| 24 | 2432 | 0.239 | 8.04 | 1.155 | 22.2 | 1.580 | 1.780 |

### 9.3 Window sweep (N=24, Q3_mixed, neutral)

| Size | W | Capacity tokens | KV cap (GB) | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256×144 | 2 | 1600 | 0.157 | 7.90 | 1.134 | 22.1 | 1.499 |
| 256×144 | 4 | 1856 | 0.182 | 7.95 | 1.142 | 22.1 | 1.524 |
| 256×144 | 8 | 2432 | 0.239 | 8.04 | 1.155 | 22.2 | 1.580 |
| 256×144 | 16 | 3584 | 0.352 | 8.12 | 1.166 | 22.2 | 1.694 |
| 320×192 | 2 | 2560 | 0.252 | 13.60 | 1.948 | 22.9 | 1.818 |
| 320×192 | 4 | 3008 | 0.296 | 13.75 | 1.971 | 23.0 | 1.862 |
| 320×192 | 8 | 3968 | 0.390 | 13.99 | 2.005 | 23.0 | 1.956 |
| 320×192 | 16 | 5888 | 0.579 | 14.20 | 2.035 | 23.0 | 2.145 |

### 9.4 Structural / precision variants (Config A unless noted, Q3_mixed, neutral unless noted)

| Variant | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A baseline Q3 (active KV, prefix-batched encoder, batched heads, act overlay x10) | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| A batched encoder all N (single frame_encoder call n=N) | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| A heads per frame (camera+depth called at prefill and each step) | 5.29 | 0.857 | 21.9 | 1.378 | 1.578 |
| A heads per frame + per-frame encoder | 5.29 | 0.857 | 21.9 | 1.378 | 1.578 |
| A depth head in 4-frame batches | 5.29 | 0.764 | 21.8 | 1.347 | 1.547 |
| A static-graph capacity KV (full-buffer copy + masked SDPA over padded cap) | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| A no activation overlay (act_factor=0, weight+KV only) | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| A activation overlay x20 (act_factor=20) | 5.29 | 0.764 | 21.8 | 1.467 | 1.667 |
| A FP16 baseline | 5.29 | 0.792 | 21.8 | 3.079 | 3.279 |
| A FP16 static-graph capacity KV | 5.29 | 0.849 | 21.8 | 3.079 | 3.279 |
| A W8 baseline | 5.29 | 0.768 | 21.8 | 1.925 | 2.125 |
| A W4 baseline | 5.29 | 0.761 | 21.8 | 1.419 | 1.619 |
| A MXFP4 baseline | 5.29 | 0.761 | 21.8 | 1.383 | 1.583 |
| A Q3 KV int8 (kv_scale=0.5), 35% eff | 5.29 | 0.442 | 21.4 | 1.348 | 1.548 |
| A Q3 KV fp16, 35% eff | 5.29 | 0.442 | 21.4 | 1.467 | 1.667 |
| A Q3 static-graph capacity KV, 35% eff | 5.29 | 0.482 | 21.5 | 1.467 | 1.667 |
| B24 Q3 baseline | 13.99 | 2.005 | 23.0 | 1.956 | 2.156 |
| B24 Q3 depth head 4-frame batches | 13.99 | 2.005 | 23.0 | 1.607 | 1.807 |
| B24 Q3 depth head 8-frame batches | 13.99 | 2.005 | 23.0 | 1.659 | 1.859 |
| B24 Q3 KV int8 + depth 4-frame batches | 13.99 | 2.005 | 23.0 | 1.412 | 1.612 |
| B24 W4 depth head 4-frame batches | 13.99 | 2.003 | 23.0 | 1.559 | 1.759 |
| C Q3 baseline | 3.04 | 0.443 | 21.4 | 1.272 | 1.472 |
| C Q3 depth head 4-frame batches | 3.04 | 0.443 | 21.4 | 1.214 | 1.414 |

### 9.5 Degraded-efficiency sanity check (Q3_mixed; 0.5%, 1%, 2% of peak; memory efficiency 70%)

| Config | Eff | Core (s) | e2e_mid (s) | e2e_max (s) | Latency pass (max ≤120 s) | Dominant stage |
| :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| A | 0.5% | 30.2 | 51.2 | 60.2 | Y | stream_steps (compute) |
| A | 1.0% | 15.1 | 36.1 | 45.1 | Y | stream_steps (compute) |
| A | 2.0% | 7.6 | 28.6 | 37.6 | Y | stream_steps (compute) |
| B | 0.5% | 80.0 | 101.0 | 110.0 | Y | stream_steps (compute) |
| B | 1.0% | 40.0 | 61.0 | 70.0 | Y | stream_steps (compute) |
| B | 2.0% | 20.0 | 41.0 | 50.0 | Y | stream_steps (compute) |
| B16 | 0.5% | 52.3 | 73.3 | 82.3 | Y | stream_steps (compute) |
| B16 | 1.0% | 26.1 | 47.1 | 56.1 | Y | stream_steps (compute) |
| B16 | 2.0% | 13.1 | 34.1 | 43.1 | Y | stream_steps (compute) |
| C | 0.5% | 17.4 | 38.4 | 47.4 | Y | stream_prefill (compute) |
| C | 1.0% | 8.7 | 29.7 | 38.7 | Y | stream_prefill (compute) |
| C | 2.0% | 4.3 | 25.3 | 34.3 | Y | stream_prefill (compute) |

### 9.6 Lever ranking (latency and memory)

| Lever | Low case | High case | Latency low (s) | Latency high (s) | Effect (×, ≥1) | Ratio hi/lo | Mem low (GB) | Mem high (GB) | Δ mem (GB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| compute efficiency environment (10% -> 35%, A Q3) | A Q3 10% c / 70% m | A Q3 35% c / 80% m | 1.518 | 0.442 | 3.44× | 0.29× | 1.467 | 1.467 | +0.000 |
| resolution (224x128 -> 384x224, N=16,W=8,Q3) | 224x128 N16 W8 Q3 | 384x224 N16 W8 Q3 | 0.591 | 1.916 | 3.24× | 3.24× | 1.367 | 2.069 | +0.702 |
| frame count N (12 -> 24, 256x144,W=8,Q3) | 256x144 N12 W8 Q3 | 256x144 N24 W8 Q3 | 0.571 | 1.155 | 2.02× | 2.02× | 1.404 | 1.580 | +0.176 |
| batched heads vs per-frame heads (A Q3, neutral) | A baseline Q3 (active KV, prefix-batched encoder, batched heads, act overlay x10) | A heads per frame (camera+depth called at prefill and each step) | 0.764 | 0.857 | 1.12× | 1.12× | 1.467 | 1.378 | -0.089 |
| static-graph full-capacity KV vs active-token lower bound (A Q3, 35% eff) | A Q3 KV fp16, 35% eff | A Q3 static-graph capacity KV, 35% eff | 0.442 | 0.482 | 1.09× | 1.09× | 1.467 | 1.467 | +0.000 |
| precision (FP16 -> MXFP4, A, neutral) | A FP16 | A MXFP4 | 0.792 | 0.761 | 1.04× | 0.96× | 3.079 | 1.383 | -1.696 |
| window W (4 -> 16, 256x144,N=24,Q3) | 256x144 N24 W4 Q3 | 256x144 N24 W16 Q3 | 1.142 | 1.166 | 1.02× | 1.02× | 1.524 | 1.694 | +0.170 |
| activation overlay factor (0 -> 20, A Q3, neutral) | A no activation overlay (act_factor=0, weight+KV only) | A activation overlay x20 (act_factor=20) | 0.764 | 0.764 | 1.00× | 1.00× | 1.467 | 1.467 | +0.000 |
| batched encoder (all N frames) vs prefix-8 + per-step calls (A Q3, neutral) | A baseline Q3 (active KV, prefix-batched encoder, batched heads, act overlay x10) | A batched encoder all N (single frame_encoder call n=N) | 0.764 | 0.764 | 1.00× | 1.00× | 1.467 | 1.467 | +0.000 |

**Which lever matters most.** Latency lever ranking (core inference, effect >=1x): external ANE compute efficiency 3.44x (10%->35%, a scenario variable); design levers: resolution 3.24x (224x128->384x224), frame count N 2.02x (12->24), head batching 1.12x (per-frame vs batched heads), static-graph full-capacity KV 1.09x at 35% eff, precision 1.04x (FP16 slightly slower than MXFP4 at neutral because steps are compute-bound), window W 1.02x (4->16 at N=24), activation overlay and batched-encoder 1.00x at neutral (both memory-side effects that only matter when memory-bound or when call launch overhead is counted). Memory ranking (peak inference delta): precision -1.70 GB (FP16 3.08 GB -> MXFP4 1.38 GB for A; the only lever that changes pass/fail), resolution +0.70 GB (224x128->384x224), N +0.18 GB (12->24), window +0.17 GB (4->16), depth chunking -0.09 GB on A and -0.37 GB on B24 (0.45 -> 0.07 GB working at 4-frame batches). Bottom line: resolution is the top design lever for both core latency and memory; 4-bit/mixed precision is mandatory for 8 GB memory; N and W are secondary; batching camera/depth heads once is cheap and avoids 9x head weight traffic; avoid full-capacity masked SDPA + full-buffer cache copies where possible; note the 120 s end-to-end gate is dominated by fixed overhead (2-5 s) + fusion/texturing (10-25 s), not by the model roofline, unless effective throughput falls below ~1% of peak.

## 10. Bottleneck stage by config × precision (neutral efficiency)

| Config | Precision | Dominant group | Bound | Share of core | Compute time (s) | Memory time (s) | Core (s) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| A | FP16 | stream_steps | memory | 31.2% | 0.239 | 0.246 | 0.792 |
| A | W8 | stream_steps | compute | 31.2% | 0.239 | 0.158 | 0.768 |
| A | W4 | stream_steps | compute | 31.4% | 0.239 | 0.119 | 0.761 |
| A | MXFP4 | stream_steps | compute | 31.5% | 0.239 | 0.116 | 0.761 |
| A | Q3_mixed | stream_steps | compute | 31.3% | 0.239 | 0.119 | 0.764 |
| B | FP16 | stream_steps | compute | 43.6% | 0.883 | 0.618 | 2.025 |
| B | W8 | stream_steps | compute | 43.9% | 0.883 | 0.441 | 2.010 |
| B | W4 | stream_steps | compute | 44.1% | 0.883 | 0.363 | 2.003 |
| B | MXFP4 | stream_steps | compute | 44.1% | 0.883 | 0.357 | 2.002 |
| B | Q3_mixed | stream_steps | compute | 44.0% | 0.883 | 0.363 | 2.005 |
| B16 | FP16 | stream_steps | compute | 32.2% | 0.429 | 0.290 | 1.335 |
| B16 | W8 | stream_steps | compute | 32.6% | 0.429 | 0.201 | 1.319 |
| B16 | W4 | stream_steps | compute | 32.7% | 0.429 | 0.162 | 1.312 |
| B16 | MXFP4 | stream_steps | compute | 32.7% | 0.429 | 0.160 | 1.311 |
| B16 | Q3_mixed | stream_steps | compute | 32.7% | 0.429 | 0.162 | 1.315 |
| C | FP16 | stream_prefill | compute | 35.7% | 0.175 | 0.042 | 0.492 |
| C | W8 | stream_prefill | compute | 39.2% | 0.175 | 0.031 | 0.447 |
| C | W4 | stream_prefill | compute | 39.8% | 0.175 | 0.026 | 0.441 |
| C | MXFP4 | stream_prefill | compute | 39.9% | 0.175 | 0.026 | 0.440 |
| C | Q3_mixed | stream_prefill | compute | 39.6% | 0.175 | 0.026 | 0.443 |
| H | FP16 | stream_steps | compute | 35.9% | 1.314 | 0.442 | 3.662 |
| H | W8 | stream_steps | compute | 36.0% | 1.314 | 0.354 | 3.646 |
| H | W4 | stream_steps | compute | 36.1% | 1.314 | 0.315 | 3.639 |
| H | MXFP4 | stream_steps | compute | 36.1% | 1.314 | 0.312 | 3.639 |
| H | Q3_mixed | stream_steps | compute | 36.1% | 1.314 | 0.315 | 3.642 |

## 11. Verdict summary

Status rule per config × precision × scenario: **GO** if end-to-end (worst-case overhead+fusion) latency ≤ 120 s and peak with fusion overlay ≤ memory target; **CONDITIONAL** if latency passes and memory is only over target when fusion buffers are counted (weights must be released before fusion) or exceeds target but stays within hard cap / 2.5 GB Pro budget; **NO-GO** otherwise. All statuses are based on analytical estimates under the stated scenarios.

### iPhone 17 (8 GB; target 1.8 GB, hard 2.2 GB)

**Overall (neutral): GO** — GO (conditional on quantization-quality gates and on-device memory measurement) for Config A + 4-bit mixed quantization: Q3_mixed (0.70 GB weights; peak inference 1.47 GB, 1.67 GB incl. fusion buffers <= 1.8 GB target), W4 (0.65 GB; 1.42/1.62 GB) or MXFP4 (0.62 GB; 1.38/1.58 GB). Analytical latency is far below 120 s at 10-35% ANE efficiency (e2e_max 30.4-31.5 s, dominated by fixed overhead + fusion). Config C + Q3/W4/MXFP4 is GO as thermal/low-memory fallback (1.47/1.27 GB). Config B24 is CONDITIONAL on 8 GB for Q3/W4/MXFP4 (inference peak 1.87-1.96 GB, +fusion 2.07-2.16 GB: over the 1.8 GB target, within the 2.2 GB hard cap). Mitigations make B24 viable on 8 GB: depth-head 4-frame chunking cuts peak to 1.61/1.81 GB (Q3), 1.56/1.76 GB (W4, GO on 8 GB), or 1.41/1.61 GB (Q3 + chunk4 + KV int8, GO). B16 + Q3 has inference peak 1.77 GB (passes target) but +fusion 1.97 GB (CONDITIONAL unless weights are released before fusion or depth is chunked -> ~1.55/1.75 GB). W8 is CONDITIONAL on 8 GB (A: 1.93 GB inference / 2.13 GB +fusion, over target but within 2.2 GB hard; C: 1.73/1.93 GB). FP16 is NO-GO (A: 3.08/3.28 GB; B24: 3.57/3.77 GB).

- **Optimistic** (GO): A + Q3_mixed — e2e_max 30.4 s, peak+fusion 1.67 GB. latency and worst-case memory (1.67 GB) within 1.8 GB target
- **Neutral** (GO): A + Q3_mixed — e2e_max 30.8 s, peak+fusion 1.67 GB. latency and worst-case memory (1.67 GB) within 1.8 GB target
- **Pessimistic** (GO): A + Q3_mixed — e2e_max 31.5 s, peak+fusion 1.67 GB. latency and worst-case memory (1.67 GB) within 1.8 GB target

**Optimistic status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 30.6 / 3.28 | COND / 30.5 / 2.13 | GO / 30.4 / 1.62 | GO / 30.4 / 1.58 | GO / 30.4 / 1.67 |
| B | NO-GO / 31.3 / 3.77 | NO-GO / 31.2 / 2.61 | COND / 31.1 / 2.11 | COND / 31.1 / 2.07 | COND / 31.2 / 2.16 |
| B16 | NO-GO / 30.8 / 3.58 | NO-GO / 30.8 / 2.43 | COND / 30.8 / 1.92 | COND / 30.8 / 1.88 | COND / 30.8 / 1.97 |
| C | NO-GO / 30.4 / 3.08 | COND / 30.3 / 1.93 | GO / 30.3 / 1.42 | GO / 30.3 / 1.39 | GO / 30.3 / 1.47 |
| H | NO-GO / 32.1 / 4.63 | NO-GO / 32.1 / 3.48 | NO-GO / 32.1 / 2.97 | NO-GO / 32.1 / 2.94 | NO-GO / 32.1 / 3.02 |

**Neutral status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 30.8 / 3.28 | COND / 30.8 / 2.13 | GO / 30.8 / 1.62 | GO / 30.8 / 1.58 | GO / 30.8 / 1.67 |
| B | NO-GO / 32.0 / 3.77 | NO-GO / 32.0 / 2.61 | COND / 32.0 / 2.11 | COND / 32.0 / 2.07 | COND / 32.0 / 2.16 |
| B16 | NO-GO / 31.3 / 3.58 | NO-GO / 31.3 / 2.43 | COND / 31.3 / 1.92 | COND / 31.3 / 1.88 | COND / 31.3 / 1.97 |
| C | NO-GO / 30.5 / 3.08 | COND / 30.4 / 1.93 | GO / 30.4 / 1.42 | GO / 30.4 / 1.39 | GO / 30.4 / 1.47 |
| H | NO-GO / 33.7 / 4.63 | NO-GO / 33.6 / 3.48 | NO-GO / 33.6 / 2.97 | NO-GO / 33.6 / 2.94 | NO-GO / 33.6 / 3.02 |

**Pessimistic status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 31.5 / 3.28 | COND / 31.5 / 2.13 | GO / 31.5 / 1.62 | GO / 31.5 / 1.58 | GO / 31.5 / 1.67 |
| B | NO-GO / 34.0 / 3.77 | NO-GO / 34.0 / 2.61 | COND / 34.0 / 2.11 | COND / 34.0 / 2.07 | COND / 34.0 / 2.16 |
| B16 | NO-GO / 32.6 / 3.58 | NO-GO / 32.6 / 2.43 | COND / 32.6 / 1.92 | COND / 32.6 / 1.88 | COND / 32.6 / 1.97 |
| C | NO-GO / 30.9 / 3.08 | COND / 30.9 / 1.93 | GO / 30.9 / 1.42 | GO / 30.9 / 1.39 | GO / 30.9 / 1.47 |
| H | NO-GO / 37.3 / 4.63 | NO-GO / 37.3 / 3.48 | NO-GO / 37.3 / 2.97 | NO-GO / 37.3 / 2.94 | NO-GO / 37.3 / 3.02 |

### iPhone 17 Pro (12 GB; budget 2.5 GB)

**Overall (neutral): GO** — GO for Config B24 (N=24, W=8) + Q3_mixed (peak inference 1.96 GB, +fusion 2.16 GB <= 2.5 GB budget), W4 (1.91/2.11 GB) or MXFP4 (1.87/2.07 GB), and for B16/A with all four compressed recipes. Depth-head 4-frame chunking is still recommended on B24 to cut activation working set (~0.45 GB -> ~0.10 GB). Config A + W8 is GO on Pro (1.93/2.13 GB), B16 + W8 is GO (2.23/2.43 GB); B24 + W8 is CONDITIONAL (2.42/2.62 GB, over 2.5 only with fusion buffers retained; depth chunking brings it to ~2.07/2.27 GB, GO). FP16 remains NO-GO against the 2.5 GB budget (3.08-3.77 GB + fusion).

- **Optimistic** (GO): B + Q3_mixed — e2e_max 31.2 s, peak+fusion 2.16 GB. latency and worst-case memory (2.16 GB) within 2.5 GB target
- **Neutral** (GO): B + Q3_mixed — e2e_max 32.0 s, peak+fusion 2.16 GB. latency and worst-case memory (2.16 GB) within 2.5 GB target
- **Pessimistic** (GO): B + Q3_mixed — e2e_max 34.0 s, peak+fusion 2.16 GB. latency and worst-case memory (2.16 GB) within 2.5 GB target

**Optimistic status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 30.6 / 3.28 | GO / 30.5 / 2.13 | GO / 30.4 / 1.62 | GO / 30.4 / 1.58 | GO / 30.4 / 1.67 |
| B | NO-GO / 31.3 / 3.77 | COND / 31.2 / 2.61 | GO / 31.1 / 2.11 | GO / 31.1 / 2.07 | GO / 31.2 / 2.16 |
| B16 | NO-GO / 30.8 / 3.58 | GO / 30.8 / 2.43 | GO / 30.8 / 1.92 | GO / 30.8 / 1.88 | GO / 30.8 / 1.97 |
| C | NO-GO / 30.4 / 3.08 | GO / 30.3 / 1.93 | GO / 30.3 / 1.42 | GO / 30.3 / 1.39 | GO / 30.3 / 1.47 |
| H | NO-GO / 32.1 / 4.63 | NO-GO / 32.1 / 3.48 | NO-GO / 32.1 / 2.97 | NO-GO / 32.1 / 2.94 | NO-GO / 32.1 / 3.02 |

**Neutral status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 30.8 / 3.28 | GO / 30.8 / 2.13 | GO / 30.8 / 1.62 | GO / 30.8 / 1.58 | GO / 30.8 / 1.67 |
| B | NO-GO / 32.0 / 3.77 | COND / 32.0 / 2.61 | GO / 32.0 / 2.11 | GO / 32.0 / 2.07 | GO / 32.0 / 2.16 |
| B16 | NO-GO / 31.3 / 3.58 | GO / 31.3 / 2.43 | GO / 31.3 / 1.92 | GO / 31.3 / 1.88 | GO / 31.3 / 1.97 |
| C | NO-GO / 30.5 / 3.08 | GO / 30.4 / 1.93 | GO / 30.4 / 1.42 | GO / 30.4 / 1.39 | GO / 30.4 / 1.47 |
| H | NO-GO / 33.7 / 4.63 | NO-GO / 33.6 / 3.48 | NO-GO / 33.6 / 2.97 | NO-GO / 33.6 / 2.94 | NO-GO / 33.6 / 3.02 |

**Pessimistic status matrix (status / e2e_max s / peak+fusion GB):**

| Config | FP16 | W8 | W4 | MXFP4 | Q3_mixed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | NO-GO / 31.5 / 3.28 | GO / 31.5 / 2.13 | GO / 31.5 / 1.62 | GO / 31.5 / 1.58 | GO / 31.5 / 1.67 |
| B | NO-GO / 34.0 / 3.77 | COND / 34.0 / 2.61 | GO / 34.0 / 2.11 | GO / 34.0 / 2.07 | GO / 34.0 / 2.16 |
| B16 | NO-GO / 32.6 / 3.58 | GO / 32.6 / 2.43 | GO / 32.6 / 1.92 | GO / 32.6 / 1.88 | GO / 32.6 / 1.97 |
| C | NO-GO / 30.9 / 3.08 | GO / 30.9 / 1.93 | GO / 30.9 / 1.42 | GO / 30.9 / 1.39 | GO / 30.9 / 1.47 |
| H | NO-GO / 37.3 / 4.63 | NO-GO / 37.3 / 3.48 | NO-GO / 37.3 / 2.97 | NO-GO / 37.3 / 2.94 | NO-GO / 37.3 / 3.02 |

### Recommendation

- **iPhone 17 (8 GB):** GO (conditional on quantization-quality gates and on-device memory measurement) for Config A + 4-bit mixed quantization: Q3_mixed (0.70 GB weights; peak inference 1.47 GB, 1.67 GB incl. fusion buffers <= 1.8 GB target), W4 (0.65 GB; 1.42/1.62 GB) or MXFP4 (0.62 GB; 1.38/1.58 GB). Analytical latency is far below 120 s at 10-35% ANE efficiency (e2e_max 30.4-31.5 s, dominated by fixed overhead + fusion). Config C + Q3/W4/MXFP4 is GO as thermal/low-memory fallback (1.47/1.27 GB). Config B24 is CONDITIONAL on 8 GB for Q3/W4/MXFP4 (inference peak 1.87-1.96 GB, +fusion 2.07-2.16 GB: over the 1.8 GB target, within the 2.2 GB hard cap). Mitigations make B24 viable on 8 GB: depth-head 4-frame chunking cuts peak to 1.61/1.81 GB (Q3), 1.56/1.76 GB (W4, GO on 8 GB), or 1.41/1.61 GB (Q3 + chunk4 + KV int8, GO). B16 + Q3 has inference peak 1.77 GB (passes target) but +fusion 1.97 GB (CONDITIONAL unless weights are released before fusion or depth is chunked -> ~1.55/1.75 GB). W8 is CONDITIONAL on 8 GB (A: 1.93 GB inference / 2.13 GB +fusion, over target but within 2.2 GB hard; C: 1.73/1.93 GB). FP16 is NO-GO (A: 3.08/3.28 GB; B24: 3.57/3.77 GB).
- **iPhone 17 Pro (12 GB):** GO for Config B24 (N=24, W=8) + Q3_mixed (peak inference 1.96 GB, +fusion 2.16 GB <= 2.5 GB budget), W4 (1.91/2.11 GB) or MXFP4 (1.87/2.07 GB), and for B16/A with all four compressed recipes. Depth-head 4-frame chunking is still recommended on B24 to cut activation working set (~0.45 GB -> ~0.10 GB). Config A + W8 is GO on Pro (1.93/2.13 GB), B16 + W8 is GO (2.23/2.43 GB); B24 + W8 is CONDITIONAL (2.42/2.62 GB, over 2.5 only with fusion buffers retained; depth chunking brings it to ~2.07/2.27 GB, GO). FP16 remains NO-GO against the 2.5 GB budget (3.08-3.77 GB + fusion).
- **Binding constraint:** Under the stated A19 roofline (35 TOPS FP16, 68.2 GB/s, 10-35% ANE efficiency) the 120 s latency gate is NOT binding for A/B/B16/C at any precision (core inference 0.3-7.3 s across the full config/precision grid); peak memory is the binding gate, and for 8 GB only 4-bit/mixed weights pass 1.8 GB (FP16 2.31 GB weights alone fails; W8 1.16 GB lands between target and hard cap). With the 0.5-2% degraded efficiency sensitivity (bracketing the plan §2.4 10-30 s figure), D/C still pass and A/B pass at <=2% (A e2e_max 37.6 s, B 50 s); A at 0.5% has e2e_max 60 s and B at 0.5% 110 s, so latency only becomes binding if effective throughput drops below ~0.4% of peak.
- **Primary recommendation (8 GB):** Config `A` + `Q3_mixed` (fallbacks W4/MXFP4; thermal fallback `C` + Q3_mixed).
- **Primary recommendation (12 GB Pro):** Config `B` (N=24, W=8) + `Q3_mixed` (fallbacks W4/MXFP4, or B16 + Q3_mixed; depth-head chunking recommended to cut activation memory).

### Top risks / unknowns

- **ANE op coverage / placement (SDPA with additive mask, RoPE in FP32, DPT upsample/interpolate, convtranspose)** — Any large op lowered to GPU/CPU or split into many kernels invalidates the 10-35% ANE compute-efficiency assumption; could push steps from compute-bound to memory/launch-bound. *Mitigation:* Rewrite graph to supported equivalents; inspect Xcode Core AI performance report / ANE placement; prototype one chunk early on device.
- **Core AI runtime call/launch and state-copy overhead (6 chunk assets x (1+(N-8)) calls; full-buffer KV copy)** — Fixed overhead assumed 2-5 s plus ~65-110 model calls per scan; per-call overhead of tens of ms or non-fused full-buffer copies could add seconds to tens of seconds. Exported step graph runs masked SDPA over padded capacity and copies the full cache (1.5-3x KV traffic vs active-token lower bound). *Mitigation:* Measure per-function latency; fuse chunks or reduce call count; avoid full-buffer copies (slice/update active window only); quantize KV cache (int8 halves KV bytes); build step attention over active lengths if Core AI supports dynamic shapes.
- **Memory: runtime footprint, activation expansion, weight decompression, jetsam on 8 GB** — Peak estimates assume compressed weights stay compressed on device (no FP16 expansion), runtime/app 0.25-0.35 GB, and batched depth-head activation working set proportional to N (dominant on B24: ~0.45 GB; A: ~0.18 GB). Any expansion or extra IOSurface copies can push A+W8 (1.93 GB inference / 2.13 GB +fusion) and B24 + 4-bit (1.87-1.96 / 2.07-2.16 GB) beyond the 1.8 GB target toward the 2.2 GB hard cap. *Mitigation:* Config A + 4-bit mixed; batch depth head in 2-4 frame chunks (cuts B24 working set ~0.33 GB for a small weight-read cost); release weights/KV before fusion; measure phys_footprint over 30 scans.
- **Thermal throttling and sustained performance over 5 back-to-back scans / long scans** — Model inference is short (core 0.3-4.0 s for phone configs at 10-35% efficiency; up to 7.3 s for H) relative to fusion (10-25 s), so sustained thermal load is dominated by fusion/texturing; ANE/GPU throttle could still degrade chunk latency. Not modeled here. *Mitigation:* Use Config C as thermal fallback; monitor ProcessInfo.thermalState; measure 5-scan soak and latency degradation <20%.
- **Compression quality and actual compressed sizes (subagent 3 values)** — Analytical recipe sizes are from safetensors header + recipe bit-widths; the q3_mixed YAML regexes were corrected to the real module tree (aggregator.patch_embed.blocks.0/23 INT8, 1..22 INT4) and match compression_metrics.json (0.702 GB / 4.853 bpw). Actual Core AI asset sizes may include small metadata overhead; quality drop must still meet gates (PSNR delta <=1 dB, pose ATE +10%). *Mitigation:* Run Core AI export parity + full-model quantized quality sweep on macOS/iPhone; refine mixed recipe from real sensitivity data.
- **Weight bytes vs physical memory: 1.157 B params FP16 = 2.314 GB cannot fit 8 GB device alongside KV/activations/OS** — FP16 is NO-GO for both phone targets; W8 exceeds 1.8 GB target on 8 GB. *Mitigation:* 4-bit/mixed precision (Q3_mixed/W4/MXFP4); keep heads/embeddings in higher precision for quality as needed.
- **Analytical vs plan section 2.4 figure: plan quotes 4.7 TFLOP ~ 10-30 s pure ANE compute at 15-30% utilization** — Arithmetic check: 4.7e12 / (35e12 * 0.15..0.30) = 0.45-0.90 s, ~10-30x smaller than the plan text. The plan figure corresponds to ~0.5-1.3% of peak, i.e. runtime-overhead-dominated rather than roofline compute. This model uses the specified 10/20/35% scenarios and also reports a degraded 0.5-2% sensitivity to bracket the plan's expectation. *Mitigation:* Treat real-device per-function timing as the arbiter; if measured inference is ~10-30 s, latency is still within 120 s for A/B/C under all tested configs, so it does not change the memory-driven verdict.

### What needs measurement on real hardware

- Per-function ANE placement and latency (frame_encoder n=8/n=1, each stream chunk prefill/step, camera_head, depth_head) via os_signpost + Xcode Core AI performance report.
- Peak phys_footprint of the full scan at each stage and during fusion/export (weights + KV states + activations + runtime) for A+Q3_mixed, A+W8, B24+Q3_mixed with/without depth chunking.
- Actual compressed asset sizes / bits per weight from coreai-opt for q1_w8, q2_w4_per_block32, q2_mxfp4, q3_mixed (reconcile with subagent 3).
- Per-call launch overhead and KV state-update cost (full-capacity copy vs active slice) on Core AI runtime; verify whether SDPA runs on ANE with additive mask.
- Thermal/latency degradation over 5 back-to-back scans, and fusion/texturing time on A19 GPU (assumed 10-25 s).
- Quality of quantized models vs FP16 (PSNR delta <=1 dB, SSIM delta <=0.02, F1@5 cm delta <=2 pts, pose ATE +10%).
- Impact of KV cache int8 quantization and depth-head batching chunk size on memory/latency.

## 12. Definitions and caveats

- ALL NUMBERS ARE ANALYTICAL ESTIMATES, NOT DEVICE MEASUREMENTS.
- Architecture verified from the released safetensors header (read header only; model tensors never loaded): total 1,156,796,676 params (FP16 2.314 GB). Plan section 2.1 bucket rounding (302.4/302.4/302.4/216.2/32.7/0.8 M) matches; exact encoder blocks are 12,601,344 params each (302.432M), frame/global 12,598,528 each (302.365M), camera 216.175M, depth 32.655M, patch embed/tokens/norms 0.796M, aggregator special tokens 0.010M.
- Per-step global attention FLOPs per layer = 4*T*K*D (QK^T + AV, 2 matmuls x 2*T*K*D); K is the active cached token count including the pending frame. Prefix prefill K=8T bidirectional over packed tokens.
- Step chunk exported graph actually performs SDPA over padded capacity cap with an additive mask and copies the full cache buffer (concat+slice+copy_), so real KV traffic is ~3*cap tokens per layer per step vs active (2*mutable + K); static-graph sensitivity quantifies this (1.5-3x KV traffic, matters only at high compute efficiency / memory-bound steps).
- Camera head: weights are shared across 4 iterations, so a batched call over all N frames reads 4 x 216.17M = 864.7M weight elements once, instead of once per frame; per-frame calls (reference streaming) multiply weight reads by 1+(N-8) and are reported in the structural sensitivity. Same batching logic applies to depth head (32.65M params per call).
- Batched DPT depth head FLOPs are not negligible: ~36.7 GFLOP/frame at 256x144 (~0.59 TFLOP for 16 frames, ~11% of Config A total), driven by ConvTranspose resize layers and 256-channel refinenet convs at H/4..H/2 plus output_conv1/2 at H/2..H.
- Roofline check vs plan section 2.4: 4.7 TFLOP / (35 TOPS x 15-30%) = 0.45-0.90 s, not 10-30 s; the plan text appears to assume ~0.5-1.3% effective peak or include unmodeled runtime overhead. This model follows the specified 10/20/35% efficiency scenarios and adds a degraded 0.5-2% sanity table. Under the roofline, the 120 s latency gate is not binding for phone configs; memory is the binding gate.
- Q3 mixed regexes were corrected to real LingBot-Map 2.0 module names (aggregator.patch_embed.blocks.0/23 INT8; blocks 1..22, frame/global blocks INT4 per-block32; camera trunk attn.proj/mlp.fc2 and depth output convs INT8; patch embed/tokens/norms FP16). compression_metrics.json supplies header-exact recipe sizes (Q3 0.702 GB / 4.853 bpw; W8 1.160 GB / 8.020 bpw after adding LinearKMaskedBias and ConvTranspose2d coverage).
- Recipe weight sizes are header-exact; actual Core AI .aimodel asset size may add small metadata. Latency/memory remain analytical estimates (no iPhone/ANE measurements).
- Config B evaluated at N=24 (primary) and N=16 variant (B16); KV capacity for both is 3,968 padded tokens (special slots differ only in limit) -> ~0.39 GB FP16.
- Fusion/texturing 10-25 s and runtime/app 0.25-0.35 GB are plan-level estimates included to make end-to-end latency and peak memory comparable to section 7 gates.

