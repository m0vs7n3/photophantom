# PhotoPhantom — Mac engine results

Measured on an Apple M5 MacBook (16 GB unified memory, macOS 27.2.1, PyTorch 2.16.0 MPS), CUDA-free. Raw numbers: [`eval/reports/mac_results.json`](../eval/reports/mac_results.json).

## Tiers

| Tier | Precision | Resolution | Sliding window | Frames | Checkpoint size |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `mac_int4` | INT4 symmetric, group size 64 | 384×224 | 12 | ≤ 20 | 937.5 MB |
| `mac_lite` | INT8 symmetric, per output channel | 384×224 | 12 | ≤ 20 | 1,343.7 MB |
| `mac_heavy` | FP16 aggregator, FP32 camera/depth heads | 512×288 | 64 | ≤ 36 | 4,413.0 MB |

All three weight-quantize the 288 aggregator linear layers with at least 4,096 parameters. On eager PyTorch MPS, `mac_lite` (INT8) reaches 3.77 FPS versus 2.38 FPS for `mac_int4` because INT4 unpacking launches extra elementwise Metal kernels per layer; the extra precision also helps quality.

## Matched nine-scene comparison

Nine real scenes evaluated by all three Mac tiers: six Tanks and Temples scenes, `real_04_patterned_box` (BOP YCB-V), `real_05_small_room` and `real_06_multi_room` (ARKitScenes).

| Tier | Mean PSNR ↑ | Masked SSIM ↑ | Rendered coverage | Median ATE (m) ↓ | Window ATE (m) ↓ | F1@5 cm ↑ | Mean runtime (s) ↓ | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mac_int4` | 15.97 dB | 0.404 | 31.6% | 0.111 | 0.089 | 0.254 | 18.94 | 5,335 |
| `mac_lite` | 16.45 dB | 0.430 | 31.4% | 0.100 | 0.086 | 0.254 | 15.14 | 5,656 |
| `mac_heavy` | **17.84 dB** | **0.531** | 40.5% | **0.055** | 0.040 | **0.302** | 64.19 | 5,960 |

## Per-scene PSNR / wall time

| Scene | `mac_int4` PSNR / time | `mac_lite` PSNR / time | `mac_heavy` PSNR / time |
| :--- | ---: | ---: | ---: |
| `tat_family` | 18.04 dB / 20.8 s | 18.85 dB / 16.5 s | 20.60 dB / 88.9 s |
| `tat_horse` | 16.93 dB / 27.0 s | 16.97 dB / 15.8 s | 19.38 dB / 67.6 s |
| `tat_truck` | 15.00 dB / 19.5 s | 15.42 dB / 14.3 s | 19.24 dB / 76.9 s |
| `tat_meetingroom` | 16.74 dB / 16.7 s | 16.91 dB / 10.1 s | 18.60 dB / 43.7 s |
| `tat_barn` | 17.74 dB / 12.0 s | 19.13 dB / 10.8 s | 22.35 dB / 46.7 s |
| `tat_caterpillar` | 15.28 dB / 17.1 s | 15.60 dB / 18.9 s | 16.19 dB / 151.4 s |
| `ns_kitchen` | — | — | 17.11 dB / 22.0 s |
| `real_04_patterned_box` | 15.69 dB / 31.4 s | 16.25 dB / 30.3 s | 12.73 dB / 35.0 s |
| `real_05_small_room` | 12.37 dB / 15.7 s | 12.48 dB / 11.4 s | 16.01 dB / 38.3 s |
| `real_06_multi_room` | — (anchor off) | — (anchor off) | 15.43 dB / 29.3 s |

## Saved ablations (Mac)

- **Global vs. sliding-window Sim(3) anchoring** on `real_05_small_room` / `real_06_multi_room`: per-frame VIO-anchored scale reduces median pose ATE for every tier and rescues `real_06` INT8 from a no-mesh failure; on single rooms global scaling keeps slightly higher completeness.
- **3×3 patch-tolerant MVS depth filter vs. 1-px filter**: the filter is both a quality and speed gate — it prunes noisy depth, cuts triangle count, lowers export time, and improves F1@5 cm on `real_05`.
- **BVH-gated 55/45 texture blending vs. naive averaging**: BVH-gated photo texturing adds ≈ 2.4 dB PSNR over naive averaging on `tat_family` and `tat_truck`.

## Key engineering findings

- Replacing FlashInfer's CUDA paged KV cache with `MPSKVCache` and casting `complex128` RoPE tables to `complex64` is what makes the upstream model run on Metal at all.
- INT8 is the sensible Mac default; INT4 only wins on disk size, not eager-MPS throughput.
- Uniform 320³ TSDF grids leave floor holes in dense scenes; a sparse hash-grid TSDF is the obvious next quality step.
- Feed-forward transformer drift on long multi-room walks still needs VIO anchoring (or loop closure) before fusion.

*The previous Swift/CoreML iPhone tier, its benchmark artifacts, paper, poster, model release, and git tags were removed from this repository on 2026-12-26. See [`IPHONE_LINGBOT2_PLAN.md`](IPHONE_LINGBOT2_PLAN.md).*
