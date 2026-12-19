<p align="center">
  <img src="docs/assets/banner.png" alt="PhotoPhantom — metric 3D reconstruction and CAD floorplans on a LiDAR-free iPhone" width="100%">
</p>

<p align="center">
  <a href="deliverables/PhotoPhantom_Research_Paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b?style=for-the-badge" alt="Paper PDF"></a>
  <a href="https://github.com/m0vs7n3/photophantom/releases/tag/weights-v1"><img src="https://img.shields.io/badge/Weights-release-0f766e?style=for-the-badge" alt="Weights release"></a>
  <img src="https://img.shields.io/badge/iOS-18%2B%20%C2%B7%20iPhone%2017-111827?style=for-the-badge&logo=apple&logoColor=white" alt="iOS 18+ tested on iPhone 17">
  <img src="https://img.shields.io/badge/SwiftUI%20%C2%B7%20Metal%20%C2%B7%20CoreML-0f766e?style=for-the-badge" alt="SwiftUI, Metal, CoreML">
  <img src="https://img.shields.io/badge/Code-MIT-2563eb?style=for-the-badge" alt="Code MIT">
  <img src="https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-6b7280?style=for-the-badge" alt="Model weights CC BY-NC-SA 4.0">
</p>

<h3 align="center">Metric 3D reconstruction and CAD floorplans on a standard, LiDAR-free iPhone.</h3>
<p align="center">
<b>ARKit VIO poses</b> → <b>CoreML metric depth prior</b> → <b>Metal plane-sweep ZNCC MVS</b> → <b>weighted TSDF + Marching Cubes</b> → <b>textured USDZ + vector CAD floorplan</b>
</p>

---

## What is PhotoPhantom?

**PhotoPhantom** (app name `weScan`, bundle `com.wescan.scanner`) turns an ordinary iPhone camera into a metric 3D scanner
and floorplan tool. It needs **no LiDAR, no server, and no cloud account**:

- **Capture:** ARKit 6-DoF visual-inertial poses, intrinsics and keyframes (motion-gated: 0.24 m translation, or rotation
  with ≥ 0.10 m baseline) saved as 1920×1440 raw frames + upright photos + `keyframes.json`.
- **Prior:** a single-frame CoreML metric-depth model — **MoGe-2 ViT-S Normal** (69 MB, ~85–100 ms/frame) by default, with
  an automatic **MoGe-2 ViT-L HQ Room pass** (738 MB) on AI-Assisted room scans, and **Depth Anything V2 Metric Indoor Small**
  as the Normal-tab baseline. Inputs are aspect-true letterboxed.
- **Geometry:** a hand-written **Metal plane-sweep ZNCC MVS** stage (96-step inverse-depth sweep in `[0.55·z₀, 1.75·z₀]`,
  5–8 neighbours, sub-pixel parabola, geometric consistency, pure-scale calibration), followed by **weighted TSDF fusion**
  (1.8 cm room / 8 mm object voxels) and **Marching Cubes**.
- **Surfaces:** Taubin smoothing, planar wall snap, 2048² UV texture atlas baked from the raw 1920×1440 frames, textured
  **USDZ**, and vector **CAD floorplans** (orthographic occupancy grid → 2D Hough walls → DXF / SVG / JSON).

The same Swift geometry engine runs headlessly on an Apple Silicon Mac against TUM RGB-D ground truth, which is where the
accuracy numbers below are measured.

<table>
  <tr>
    <td align="center"><img src="docs/assets/hero_room.png" alt="TUM Room reconstruction" width="100%"><br><sub><b>TUM Room · 32 views</b> · raw 11.1 → MVS 5.1 → fused 10.0 cm · 247,929 tris</sub></td>
    <td align="center"><img src="docs/assets/hero_desk.png" alt="TUM Desk room-mode reconstruction" width="100%"><br><sub><b>TUM Desk · 28 views</b> · raw 8.3 → MVS 3.0 → fused 3.6 cm · 127,926 tris</sub></td>
    <td align="center"><img src="docs/assets/hero_object.png" alt="TUM Desk object-mode reconstruction" width="100%"><br><sub><b>TUM Desk · object mode</b> · raw 8.0 → MVS 3.2 → fused 4.5 cm · 221,172 tris</sub></td>
  </tr>
</table>

---

## Results at a glance

### End-to-end on TUM RGB-D (Apple M5, same Swift engine as the app)

| Scene · views | Prior | Raw | MVS (pts) | Fused (≤5 cm) | Mesh · USDZ | Area | Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Room · 32 | DA2 Normal | 63.2 cm | 9.0 cm (21,042) | 18.1 cm (16.8%) | 338,486 · 47.4 MB | 12.3 m² | 7.68 s |
| Room · 32 | **MoGe-2 ViT-S** | **11.1 cm** | **5.1 cm** (26,315) | **10.0 cm** (29.3%) | 247,929 · 39.1 MB | 11.2 m² | 8.26 s |
| Room · 32 | **MoGe-2 ViT-L HQ** | **8.5 cm** | **4.9 cm** (26,697) | **8.1 cm** (33.3%) | 247,113 · 39.0 MB | 11.6 m² | 4.57 s† |
| Room · 32 | MoGe-3 ViT-L CoreML | 10.2 cm | 5.0 cm (26,581) | 9.7 cm (30.3%) | 257,471 · 40.0 MB | 11.7 m² | 15.04 s‡ |
| Desk · 28 | DA2 Normal | 58.2 cm | 3.4 cm (70,750) | 6.2 cm (44.3%) | 222,110 · 34.6 MB | 6.5 m² | 7.26 s |
| Desk · 28 | **MoGe-2 ViT-S** | **8.3 cm** | **3.0 cm** (70,645) | **3.6 cm** (60.4%) | 127,926 · 25.9 MB | 5.5 m² | 6.44 s |
| Desk · 28 | **MoGe-2 ViT-L HQ** | **8.6 cm** | **3.0 cm** (69,377) | **3.1 cm** (63.7%) | 130,544 · 26.2 MB | 5.9 m² | 4.19 s† |
| Desk · 28 | MoGe-3 ViT-L CoreML | 7.5 cm | 3.0 cm (70,710) | 3.3 cm (62.1%) | 129,840 · 26.1 MB | 5.8 m² | 14.44 s‡ |
| Desk object · 24 | DA2 Normal | 59.5 cm | 3.1 cm (92,557) | 5.1 cm (49.4%) | 212,590 · 31.2 MB | 0.9 m² | 5.03 s |
| Desk object · 24 | **MoGe-2 ViT-S** | **8.0 cm** | **3.2 cm** (67,044) | **4.5 cm** (52.8%) | 221,172 · 31.9 MB | 0.9 m² | 6.38 s |

<sub>Raw = single-frame neural depth; MVS = ZNCC-verified stereo; Fused = full TSDF mesh surface median error vs. ground truth.
Time = CoreML depth stage + Metal MVS + TSDF + mesh/USDZ + CAD (model load excluded; wall-clock on the 16 GB M5 varies with thermal state).
† Precomputed ViT-L depth maps (prior excluded from time). ‡ Includes the MoGe-3 CoreML stage (10.80 s Room, 10.10 s Desk).
Full protocol, tables and failure analysis: [paper PDF](deliverables/PhotoPhantom_Research_Paper.pdf) · [docs/BENCHMARKS.md](docs/BENCHMARKS.md).</sub>

**What the numbers say**

- **The prior sets raw error.** Swapping Depth Anything V2 for MoGe-2 ViT-S cuts raw room error **63.2 → 11.1 cm (5.7×)**;
  the ViT-L HQ prior reaches **8.5 cm**.
- **MVS carries textured accuracy.** Plane-sweep ZNCC cuts raw error **2.2×** on Room (11.1 → 5.1 cm) and **2.8×** on Desk
  (8.3 → 3.0 cm). The fused room surface (10.0 cm) is worse than its stereo points because blank walls are filled by the prior.
- **The swept band is prior-sensitive.** Centring `[0.55, 1.75]·z₀` on a poor prior clips true depth: the DA2 baseline fuses to
  **18.1 cm**, versus 10.0 cm with MoGe-2 ViT-S.
- **Newest ≠ best default yet.** MoGe-3 ViT-L (Aug 2026) via community CoreML gives the best raw Desk score (**7.5 cm**) but
  fuses to 9.7 / 3.3 cm — behind the older MoGe-2 ViT-L (8.1 / 3.1 cm) — at **≈3.5–3.8× the ViT-S latency** (~0.3 s/frame on the M5).

<p align="center"><img src="docs/assets/hero_room_vitl.png" alt="TUM Room with MoGe-2 ViT-L HQ prior" width="52%"><br><sub><b>MoGe-2 ViT-L HQ Room pass</b> · raw 8.5 → MVS 4.9 → fused 8.1 cm · 247,113 tris · 39.0 MB USDZ (precomputed-depth benchmark)</sub></p>

---

## Depth priors evaluated (including MoGe-3)

| Prior (CoreML) | Source | Size | Latency / frame | Room raw (p90) | Desk raw (p90) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Depth Anything V2 Metric Indoor Small | release asset `weights-v1` | 47 MB | ~50 ms | 63.2 cm (101.7) | 58.2 cm (89.2) | Normal-tab baseline |
| Depth Anything 3 Small (3 views, 392²) | initial shootout | 71.5 MB | 91.3 ms | 20.9 cm* | 7.9 cm* | No native metric scale |
| DepthPro2-S (4-bit) | initial shootout | 51.4 MB | 27.8 ms | 19.4 (8.2* GT) | 17.4 (5.0* GT) | Runner-up; weak metric scale |
| **MoGe-2 ViT-S Normal** | [ebowwa/moge-2-vits-normal-coreml](https://huggingface.co/ebowwa/moge-2-vits-normal-coreml) | 69 MB | 85–100 ms | **11.1 cm (36.7)** | **8.3 cm (29.8)** | **Shipped default** |
| **MoGe-2 ViT-L Normal** | [Kaziko/moge-2-vitl-normal-coreml](https://huggingface.co/Kaziko/moge-2-vitl-normal-coreml) | 738 MB | —† | **8.5 cm (29.7)** | **8.6 cm (25.9)** | **Shipped HQ Room pass** |
| MoGe-3 ViT-L (community CoreML) | [ebowwa/moge-3-coreml](https://huggingface.co/ebowwa/moge-3-coreml) | 633 MB | 282–361 ms | 10.2 cm (41.8) | **7.5 cm (24.7)** | Measured, not shipped |

<sub>* GT-aligned oracle (model has no native metric scale at this input size). Initial-shootout rows used the first stretched-input
protocol; MoGe-2/MoGe-3 rows use the final aspect-true letterbox. Latency = CoreML depth stage incl. preprocessing on the M5
(model load excluded). † ViT-L rows use precomputed depth maps in the harness.</sub>

### About MoGe-3 (checked on Hugging Face, Dec 2026)

- **Weights:** [microsoft/moge-3-vitl](https://huggingface.co/microsoft/moge-3-vitl) (1.48 GB) and
  [microsoft/moge-3-vitg](https://huggingface.co/microsoft/moge-3-vitg) (5.0 GB), released 2026-08-18 under
  **CC BY-NC-SA 4.0** (non-commercial). Paper: *Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric
  Refinement*, [arXiv:2607.17967](https://arxiv.org/abs/2607.17967).
- **Runtime:** the reference implementation depends on FlexGEMM/Triton and is CUDA-only (no macOS wheels), so on Apple
  Silicon it is only practical through community CoreML conversions — e.g.
  [ebowwa/moge-3-coreml](https://huggingface.co/ebowwa/moge-3-coreml) provides ViT-L FP16 (633 MB), int8 (318 MB) and int4 (160 MB),
  plus ViT-G (2.3 GB), with the same input/output layout as the MoGe-2 CoreML path (512×768 input; `points`, `normal`, `mask`,
  `metric_scale`).
- **Result here:** the ViT-L conversion drops into our benchmark unchanged (`--model-kind moge2`): raw **10.2 / 7.5 cm**,
  MVS **5.0 / 3.0 cm**, fused **9.7 / 3.3 cm** at **282–361 ms/frame**. It is measured but not shipped: ~3.7× the ViT-S latency,
  fused Room trails MoGe-2 ViT-L (8.1 cm), and the converter reports a noisy per-frame metric-scale head that needs a per-frame
  scale solve in multi-frame fusion. See [Roadmap](#roadmap).

---

## Pipeline

<p align="center"><img src="docs/assets/paper_fig1.png" alt="PhotoPhantom pipeline: capture, prior, plane-sweep MVS, TSDF, post-process, floorplan" width="100%"></p>

| Stage | Implementation | Notes |
| :--- | :--- | :--- |
| 1 · Capture | [`ScannerController.swift`](Sources/UI/ScannerController.swift) | ARKit VIO poses, keyframe gate, live TSDF preview, 1920×1440 raw + upright JPEGs |
| 2 · Prior | [`DepthEngine.swift`](Sources/Engine/DepthEngine.swift), [`LargePriorRefiner.swift`](Sources/Engine/LargePriorRefiner.swift) | MoGe-2 ViT-S (default AI), MoGe-2 ViT-L HQ Room pass (focal-shift recovery + resample), DA2 baseline |
| 3 · MVS | [`MVSMetalEngine.swift`](Sources/Engine/MVSMetalEngine.swift), [`MVS.metal`](Sources/Engine/MVS.metal) | Plane-sweep ZNCC, 96-step band around the prior, sub-pixel peak, pure-scale calibration |
| 4 · Fuse | [`TSDFVolume.swift`](Sources/Engine/TSDFVolume.swift), [`MarchingCubes.swift`](Sources/Engine/MarchingCubes.swift) | Weighted TSDF, 1.8 cm / 8 mm voxels, Marching Cubes |
| 5 · Surfaces | [`MeshPostProcessor.swift`](Sources/Engine/MeshPostProcessor.swift) | Taubin smoothing, planar snap, 2048² UV atlas from raw frames, textured USDZ / OBJ / PLY |
| 6 · Floorplan | [`CADFloorPlanGenerator.swift`](Sources/Engine/CADFloorPlanGenerator.swift) | Occupancy grid → 2D Hough walls → DXF, SVG, JSON; A/B Compare runner |

<p align="center">
  <img src="docs/assets/floorplan_room.png" alt="CAD floorplan from TUM Room reconstruction" width="46%">
  <img src="docs/assets/phone_floor2.jpg" alt="iPhone 17 device scan Floor 2 preview" width="34%">
</p>
<p align="center"><sub><b>Left:</b> CAD floorplan output of the 32-view Room reconstruction (7 wall segments, 11.2 m²). <b>Right:</b> qualitative on-device result on iPhone 17
— scan “Floor 2”, 15 frames / 35.7 s, 12.9 m², 153k triangles, 15.2 MB USDZ. No LiDAR ground truth exists for the device scan.</sub></p>

---

## Quick start

**Requirements:** macOS with Xcode 27 (iOS 18+ deployment target, tested on iPhone 17 / iOS 27), [XcodeGen](https://github.com/yonaskolb/XcodeGen),
Python 3 with `huggingface_hub` (for the weight download script).

```bash
git clone https://github.com/m0vs7n3/photophantom.git
cd photophantom

# 1. Fetch CoreML weights into Models/ (gitignored; ~855 MB total)
python3 -m pip install huggingface_hub
./scripts/download_models.sh

# 2. Generate the Xcode project (set your DEVELOPMENT_TEAM in project.yml if needed)
xcodegen generate
open weScan.xcodeproj

# or build Release from the command line
xcodebuild -project weScan.xcodeproj -scheme weScan -configuration Release \
  -destination 'generic/platform=iOS' build
```

Install on a paired iPhone and pull saved scans back to the Mac:

```bash
xcrun devicectl device install app --device <name> <DerivedData>/Build/Products/Release-iphoneos/weScan.app
./scripts/pull_device_scans.sh <name>          # copies Documents/Scans to ~/Documents/PhotoPhantom_Scans
```

Inside the app:

- **Normal** tab runs Depth Anything V2 + Metal MVS + TSDF (A/B baseline).
- **AI-Assisted** tab runs MoGe-2 ViT-S + MVS + TSDF; **Room mode** additionally runs the MoGe-2 ViT-L HQ pass.
- AI-Assisted scans build a **Normal baseline counterpart** automatically so the **Compare** tab shows both results.
- Scans are stored under `Documents/Scans/<uuid>/` (`model.usdz`, `mesh.obj/.ply`, `photo_XX.jpg`, `raw_XX.jpg`,
  `keyframes.json`, `floorplan.{json,svg,dxf}`, `metadata.json`).
- Optional: `studio_server/studio_server.py` exposes an Apple Photogrammetry / VGGT-1B backend on `:8787` for the in-app
  Studio HD tier.

### Reproduce the benchmarks

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the exact `swiftc` build line, CoreML compilation, and the TUM RGB-D
commands. The harness is [`Tests/benchmark_internet.swift`](Tests/benchmark_internet.swift); it writes `model.usdz`,
`mesh.obj`, `mesh.ply`, `floorplan.*` and prints the accuracy/timing lines quoted above.

---

## Repository layout

```
Sources/
  App/WeScanApp.swift
  Models/ScanModels.swift, ScanStore.swift
  Engine/  DepthEngine, LargePriorRefiner, MVSMetalEngine + MVS.metal, TSDFVolume,
           MarchingCubes, MeshPostProcessor, CADFloorPlanGenerator, MetricScaleCalibrator,
           StereoDepthRefiner, DualComparisonRunner, StudioClient
  UI/      ScannerController, ScannerView, ProcessingView, HomeView, ScanDetailView,
           CompareView, Model3DViewport, CADFloorPlanView, WeScanTheme
Models/                CoreML package manifests (weights downloaded by scripts/download_models.sh)
scripts/               download_models.sh, pull_device_scans.sh, build_paper.py, deck/poster builders
Tests/                 benchmark_internet.swift, verify_engine.swift
docs/                  BENCHMARKS.md, ENGINE_UPGRADE_2026-12-18.md, assets/ (paper figures, renders)
deliverables/          Research paper (PDF/DOCX), posters, presentation decks, cheat sheet
studio_server/         Optional Flask server for the in-app Studio HD tier (Apple Photogrammetry / VGGT-1B)
```

---

## Roadmap

- **MoGe-3 (next HQ pass):** add a per-frame scale/shift solve so the sharper MoGe-3 ViT-L (and possibly ViT-G) geometry can be
  fused reliably; evaluate the int4/int8 CoreML packages for latency; keep CC BY-NC-SA weights optional/downloaded separately.
- **On-device latency & thermal profile:** per-stage iPhone timings for CoreML, Metal MVS, TSDF, and the ViT-L HQ pass.
- **Floorplan robustness:** stabilise wall extraction (run-to-run wall count varies ±1 on the coarse TUM room scan; the
  environment has few real walls) and test on larger real rooms.
- **Loop closure / long walks:** pose-graph optimisation or rerun ARKit session anchors for multi-room scans.
- **Hard surfaces:** mirrors, glass and dark reflective floors still route to the prior and remain unvalidated.
- **Tuner (optional):** the first two-tier Vision/VLM tuner was removed for simplicity; revisit only with a controlled ablation.

---

## Paper, poster and deliverables

- **Research paper (PDF):** [`deliverables/PhotoPhantom_Research_Paper.pdf`](deliverables/PhotoPhantom_Research_Paper.pdf)
  ([DOCX](deliverables/PhotoPhantom_Research_Paper.docx)) — *PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep
  Multi-View Stereo on a Non-LiDAR Smartphone*, Murod Olimjonov (230782, CS1), CAU Computer Vision final project, Dec 2026.
- **Benchmarks & reproduction:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- **Engine upgrade log:** [`docs/ENGINE_UPGRADE_2026-12-18.md`](docs/ENGINE_UPGRADE_2026-12-18.md)
- **Coursework artefacts:** posters and presentation decks are in [`deliverables/`](deliverables/) (earlier build numbers).

```bibtex
@misc{olimjonov2026photophantom,
  title  = {PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone},
  author = {Olimjonov, Murod},
  year   = {2026},
  note   = {Computer Vision final project, Central Asian University},
  url    = {https://github.com/m0vs7n3/photophantom}
}
```

---

## License and third-party weights

- **Code in this repository:** MIT (see [LICENSE](LICENSE)).
- **Model weights (not stored in git):**
  - **MoGe / MoGe-2 / MoGe-3** weights: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial;
    Microsoft, arXiv:2410.19115 / 2507.02546 / 2607.17967). Community CoreML conversions by
    [ebowwa](https://huggingface.co/ebowwa/moge-2-vits-normal-coreml) and
    [Kaziko](https://huggingface.co/Kaziko/moge-2-vitl-normal-coreml) are MIT-licensed packages.
  - **Depth Anything V2 Metric Indoor Small** weights: Apache-2.0. The CoreML package is attached to the
    [`weights-v1`](https://github.com/m0vs7n3/photophantom/releases/tag/weights-v1) release.
  - **TUM RGB-D** is used for evaluation only and is not redistributed (license: research use).
- The app is a university research prototype; MoGe weights are **non-commercial** — do not ship to the App Store as-is.

## Acknowledgements

Microsoft Research (MoGe, MoGe-2, MoGe-3), Apple (CoreML, Metal, ARKit, CoreML Tools), the community CoreML converts
(`ebowwa`, `Kaziko`), the TUM RGB-D benchmark, and supervisor Ibragim Atadjanov (Central Asian University).
An AI coding assistant (OpenCode) helped implement part of the pipeline, harness and figures; all measurements were run and
verified locally.
