# PhotoPhantom — On-Device Non-LiDAR 3D Reconstruction + Real-Time VLM Tuning

**PhotoPhantom** is an iOS + Metal + CoreML 3D scanner designed for standard **non-LiDAR iPhones** (tested live on **iPhone 17**). It combines **ARKit 6-DoF VIO poses**, neural metric depth (**MoGe-2 ViT-S Normal** vs **Depth Anything V2 Metric Indoor**), custom **Metal GPU Plane-Sweep Multi-View Stereo**, **TSDF volumetric fusion + Marching Cubes**, automated **CAD floorplan generation (DXF/SVG/JSON)**, and an on-device **Liquid AI `LFM2.5-VL-450M` + Vision** scene tuner inside a 3-tab **Normal · AI-Assisted · Compare** app.

---

## Verified Benchmark Results (TUM RGB-D Real Datasets)

| Scene / Mode | Depth Backend | Raw Neural Med. | MVS Verified Med. | Final Fused Med. | Output Mesh & CAD | Time |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **TUM Room** (32 views) | Normal (`DA2 Metric Small`) | `63.2 cm` | `5.5 cm` | `14.0 cm` | `213,692 tris`, `8 walls`, `11.6 m²` | `3.75 s` |
| **TUM Room** (32 views) | **AI (`MoGe-2 ViT-S Normal`)** | **`13.3 cm`** (`p90 40.0 cm`) | `5.6 cm` (`10,733 pts`) | **`11.0 cm`** (`28.3% ≤5cm`) | `152,693 tris`, `7 walls`, `10.0 m²` | **`12.22 s`** |
| **TUM Desk** (28 views, room) | **AI (`MoGe-2 ViT-S Normal`)** | `10.3 cm` | **`3.1 cm`** (`28,883 pts`) | **`3.7 cm`** (`58.4% ≤5cm`) | `92,094 tris`, `4 walls`, `5.6 m²` | **`3.80 s`** |
| **TUM Desk** (24 views, object) | **AI (`MoGe-2 ViT-S Normal`)** | `9.6 cm` | **`3.2 cm`** (`50,593 pts`) | **`5.1 cm`** (`49.3% ≤5cm`) | `198,150 tris` (USDZ `31.3 MB`) | **`3.84 s`** |

| TUM Room (32v) 3D USDZ | TUM Room CAD Floorplan | TUM Desk (Room Mode) | TUM Desk (Object Mode) |
| :---: | :---: | :---: | :---: |
| ![Room](docs/assets/hero_room.png) | ![Floorplan](docs/assets/hero_floor.png) | ![Desk](docs/assets/hero_desk.png) | ![Object](docs/assets/hero_object.png) |

---

## Architecture Highlights

- **Stage 1 — ARKit 6-DoF VIO ([ScannerController.swift](Sources/UI/ScannerController.swift)):** `0.24 m` baseline keyframe capture with translation-gated rotation checks (`(dist >= 0.10 && deg >= minDeg) || deg >= 38°`), up to 28 room keyframes, saving raw high-res frames (`raw_XX.jpg`) for exact A/B replay.
- **Stage 2 — Dual CoreML Depth ([DepthEngine.swift](Sources/Engine/DepthEngine.swift)):** Clean black-letterbox preprocessing (fixing portrait edge smearing) feeding either `DepthAnythingV2MetricIndoorSmallF16` (`Normal`) or `MoGe2ViTSNormal` (`AI-Assisted`).
- **Stage 3 & 4 — Metal Plane-Sweep NCC MVS & Weighted TSDF ([MVSMetalEngine.swift](Sources/Engine/MVSMetalEngine.swift), [MVSMetalKernels.txt](Resources/MVSMetalKernels.txt)):** Adaptive neighbor warping, ZNCC cost volume, sub-pixel parabola refinement, and weighted 3D TSDF + Marching Cubes.
- **Stage 5 & 6 — Mesh Cleanup, CAD Floorplan & Live VLM Tuning ([LiquidAITunerEngine.swift](Sources/Engine/LiquidAITunerEngine.swift), [DualComparisonRunner.swift](Sources/Engine/DualComparisonRunner.swift)):** 1.5 Hz Vision/ARKit telemetry + on-device `LFM2.5-VL-450M` (`Q4_0` via `LeapSDK`) adapts `keyframeBaselineMeters`, `priorTrustWeight`, and `planarSnapStrength` live.

---

## Finals Deliverables

- **A0 Dark Academic Poster (PDF):** [`deliverables/PhotoPhantom_A0_Poster.pdf`](deliverables/PhotoPhantom_A0_Poster.pdf) — single-page 841 × 1189 mm, 15 numbered sections, built from [`scripts/poster_template.html`](scripts/poster_template.html) + [`scripts/poster.css`](scripts/poster.css) via [`scripts/build_poster.py`](scripts/build_poster.py)
- **16-Slide Finals Deck (dark, everything under the hood):** [`deliverables/PhotoPhantom_Finals_Presentation.pptx`](deliverables/PhotoPhantom_Finals_Presentation.pptx) / [`PDF`](deliverables/PhotoPhantom_Finals_Presentation.pdf) — built by [`scripts/build_presentation.py`](scripts/build_presentation.py)
- **Oral Defense & Q&A Guide:** [`deliverables/PhotoPhantom_Defense_CheatSheet.md`](deliverables/PhotoPhantom_Defense_CheatSheet.md)
- **3-Minute Quick Cheatsheet:** [`deliverables/QUICK_CHEATSHEET.md`](deliverables/QUICK_CHEATSHEET.md)
- **CAU-blue EXERTION-style A0 poster:** [`deliverables/PhotoPhantom_Poster_CAU_Blue.pdf`](deliverables/PhotoPhantom_Poster_CAU_Blue.pdf) — royal-blue CAU layout (hero phone + ZNCC chart + error ladder, 5 icon pipeline, Question / Result / Why-it-fails cards, Live demo + Takeaway), built by [`scripts/build_poster_blue.py`](scripts/build_poster_blue.py) from [`scripts/poster_blue.html`](scripts/poster_blue.html)
- **Research paper (claim-ready draft v1.0):** [`deliverables/PhotoPhantom_Research_Paper.pdf`](deliverables/PhotoPhantom_Research_Paper.pdf) / [`.docx`](deliverables/PhotoPhantom_Research_Paper.docx) — 8-page A4 technical report: classical pipeline lineage, single-frame ViT metric prior (MoGe-2), four-backend CoreML shootout (raw vs GT-aligned), TUM RGB-D results, ablations, failure analysis, limitations, 24 references. Built by [`scripts/build_paper.py`](scripts/build_paper.py).
- **CAU-blue 16-slide deck (EXERTION style):** [`deliverables/PhotoPhantom_Deck_CAU_Blue.pptx`](deliverables/PhotoPhantom_Deck_CAU_Blue.pptx) / [`PDF`](deliverables/PhotoPhantom_Deck_CAU_Blue.pdf) — same content as the dark deck in CAU-blue, built by [`scripts/build_presentation_blue.py`](scripts/build_presentation_blue.py)

---

## Building from Source

```bash
chmod +x scripts/download_models.sh
./scripts/download_models.sh
xcodegen generate
xcodebuild -project weScan.xcodeproj -scheme weScan -configuration Release -destination 'generic/platform=iOS' build
```
