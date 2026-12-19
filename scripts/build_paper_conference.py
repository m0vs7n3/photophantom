#!/usr/bin/env python3
"""Build the PhotoPhantom conference-style 2-column paper (HTML -> PDF via Headless Chromium).

Typography and layout follow IEEE/CVPR proceedings conventions:
A4 two-column serif body, booktabs tables, spanning title/abstract and top figures.
Output: deliverables/PhotoPhantom_Research_Paper.pdf
"""
import base64
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
OUT_HTML = ROOT / "deliverables" / "PhotoPhantom_Research_Paper.html"
OUT_PDF = ROOT / "deliverables" / "PhotoPhantom_Research_Paper.pdf"

CHROME_CANDIDATES = [
    Path.home() / "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    Path.home() / "Library/Caches/ms-playwright/chromium_headless_shell-1254/chrome-headless-shell-mac-arm64/chrome-headless-shell",
]


def img_uri(name: str) -> str:
    p = ASSETS / name
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main() -> None:
    fig1 = img_uri("paper_fig1.png")
    fig2 = img_uri("paper_fig2.png")
    fig3 = img_uri("paper_fig3.png")
    fig4 = img_uri("phone_floor2.jpg")
    fig_vitl = img_uri("hero_room_vitl.png")
    fig_fp = img_uri("floorplan_room.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 15mm 13.5mm 16mm 13.5mm;
    @top-left {{
      content: "PHOTOPHANTOM: METRIC DEPTH PRIORS AND PLANE-SWEEP MVS";
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 6.5pt;
      letter-spacing: 0.06em;
      color: #666;
    }}
    @top-right {{
      content: "CENTRAL ASIAN UNIVERSITY, DECEMBER 2026";
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 6.5pt;
      letter-spacing: 0.06em;
      color: #666;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.5pt;
      color: #333;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}

  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #141414;
    font-family: Georgia, "Times New Roman", Times, serif;
    font-size: 8.6pt;
    line-height: 1.3;
  }}

  /* Title block */
  .title-block {{
    text-align: center;
    padding-bottom: 4.5mm;
    margin-bottom: 4mm;
    border-bottom: 0.75pt solid #141414;
  }}
  .title-block h1 {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 16.5pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 3mm 0;
    color: #0D0D0D;
    letter-spacing: -0.01em;
  }}
  .authors {{
    font-size: 9.8pt;
    font-weight: 700;
    margin: 0 0 1mm 0;
    color: #141414;
  }}
  .affil {{
    font-size: 8.5pt;
    color: #3A3A3A;
    margin: 0 0 0.8mm 0;
  }}
  .repo-line {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 7.4pt;
    color: #555;
    margin: 0;
  }}

  /* Abstract */
  .abstract-wrap {{
    margin: 0 auto 4.5mm auto;
    padding: 0 6mm;
  }}
  .abstract-title {{
    text-align: center;
    font-size: 9.2pt;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin: 0 0 1.4mm 0;
  }}
  .abstract-text {{
    font-size: 8.3pt;
    line-height: 1.32;
    text-align: justify;
    hyphens: auto;
    margin: 0 0 1.6mm 0;
  }}
  .keywords {{
    font-size: 7.9pt;
    text-align: justify;
    margin: 0;
    color: #2B2B2B;
  }}

  /* Two-column prose */
  .cols {{
    column-count: 2;
    column-gap: 6.2mm;
    column-fill: balance;
  }}
  .span-all {{
    column-span: all;
    margin: 3.5mm 0 4mm 0;
    break-inside: avoid;
  }}

  h2 {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 10.1pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #0D0D0D;
    margin: 4mm 0 1.6mm 0;
    padding-bottom: 0.6mm;
    border-bottom: 0.5pt solid #888;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.1pt;
    font-weight: 700;
    color: #1A1A1A;
    margin: 2.6mm 0 1.1mm 0;
    break-after: avoid;
  }}

  p {{
    margin: 0 0 2mm 0;
    text-align: justify;
    hyphens: auto;
  }}
  p.noindent {{
    text-indent: 0;
  }}
  ul {{
    margin: 0 0 2mm 0;
    padding-left: 4.2mm;
  }}
  li {{
    margin-bottom: 1.1mm;
    text-align: justify;
    hyphens: auto;
  }}

  /* Equations */
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 2mm 0;
    padding: 0 1.5mm;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  .eq-body {{
    flex: 1;
    text-align: center;
    font-style: italic;
    font-family: Georgia, "Times New Roman", serif;
  }}
  .eq-body span.rm {{
    font-style: normal;
  }}
  .eq-num {{
    font-style: normal;
    font-size: 8pt;
    color: #333;
    min-width: 7mm;
    text-align: right;
  }}

  /* Figures */
  figure {{
    margin: 2.5mm 0 3mm 0;
    padding: 0;
    break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
    border: 0.4pt solid #D4D4D4;
  }}
  figcaption {{
    font-size: 7.55pt;
    line-height: 1.28;
    color: #262626;
    margin-top: 1.4mm;
    text-align: justify;
  }}
  figcaption strong {{
    color: #0D0D0D;
  }}

  .fig-pair {{
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 3mm;
    align-items: start;
  }}
    .fig-pair img {{
    width: 100%;
    height: 44mm;
    object-fit: contain;
    background: #F7F6F2;
    border: 0.4pt solid #D4D4D4;
  }}

  /* Booktabs tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.25pt;
    line-height: 1.24;
    margin: 1mm 0 0 0;
    font-variant-numeric: tabular-nums;
  }}
  table thead th {{
    text-align: left;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.7pt;
    font-weight: 700;
    color: #111;
    padding: 1.4mm 1.5mm;
    border-top: 1.0pt solid #111;
    border-bottom: 0.6pt solid #111;
    background: #F7F7F5;
  }}
  table tbody td {{
    padding: 1.15mm 1.5mm;
    border-bottom: 0.35pt solid #DEDEDE;
    vertical-align: top;
    color: #1E1E1E;
  }}
  table tbody tr:last-child td {{
    border-bottom: 1.0pt solid #111;
  }}
  table tbody tr.hl td {{
    background: #F2F4F7;
    font-weight: 700;
  }}
  th.num, td.num {{
    text-align: right;
  }}
  th.ctr, td.ctr {{
    text-align: center;
  }}
  .table-cap {{
    font-size: 7.55pt;
    line-height: 1.28;
    color: #262626;
    margin: 0 0 1.3mm 0;
    text-align: justify;
  }}
  .table-cap strong {{
    color: #0D0D0D;
  }}
  .table-note {{
    font-size: 6.8pt;
    line-height: 1.25;
    color: #4A4A4A;
    margin-top: 1mm;
    text-align: justify;
  }}

  /* References */
  .refs {{
    font-size: 7.2pt;
    line-height: 1.25;
  }}
  .refs p {{
    padding-left: 4.5mm;
    text-indent: -4.5mm;
    margin-bottom: 1.05mm;
    text-align: left;
    hyphens: none;
  }}
  .refs a {{
    color: #1F4E79;
    text-decoration: none;
  }}

  code {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 7.5pt;
    background: #F3F3F1;
    padding: 0 0.7mm;
    border-radius: 0.6mm;
  }}
</style>
</head>
<body>

<header class="title-block">
  <h1>PhotoPhantom: Single-Frame Metric Depth Priors Meet<br/>Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone</h1>
  <p class="authors">Murod Olimjonov (230782)</p>
  <p class="affil">Group CS1, Central Asian University, Tashkent, Uzbekistan &nbsp;&middot;&nbsp; Supervisor: Ibragim Atadjanov &nbsp;&middot;&nbsp; December 2026</p>
  <p class="repo-line">https://github.com/m0vs7n3/photophantom</p>
</header>

<section class="abstract-wrap">
  <div class="abstract-title">Abstract</div>
  <p class="abstract-text">
    Standard smartphones lack LiDAR depth sensors. Single-frame neural networks now estimate metric depth from one RGB image in tens of milliseconds, whereas classical multi-view stereo (MVS) recovers surface geometry whenever texture and camera translation provide parallax. We measure how much accuracy each component contributes on device through PhotoPhantom, an iOS application that combines ARKit visual-inertial poses, a CoreML metric-depth prior (MoGe-2 ViT-S during capture, with MoGe-2 ViT-L and MoGe-3 ViT-L evaluated for post-capture refinement), custom Metal plane-sweep MVS scored by zero-mean normalized cross-correlation (ZNCC), weighted truncated signed distance field (TSDF) fusion with Marching Cubes, and USDZ plus vector CAD floorplan export. On TUM RGB-D, we compare six CoreML depth priors on identical keyframes. MoGe-2 ViT-S reduces raw room median depth error from 63.2 cm (Depth Anything V2 Metric Indoor Small) to 11.1 cm (5.7&times;), ahead of DepthPro2-S (19.4 cm raw; 8.2 cm with ground-truth scale) and Depth Anything 3 Small (20.9 cm after ground-truth alignment). Plane-sweep MVS then lowers median error to 5.1 cm on the room and 3.0 cm on the desk, yielding fused mesh errors of 10.0 cm and 3.6 cm. Precomputed MoGe-2 ViT-L depths reach 8.1 cm and 3.1 cm fused. Evaluating MoGe-3 ViT-L through its community CoreML conversion yields raw errors of 10.2 cm (room) and 7.5 cm (desk), fusing to 9.7 cm and 3.3 cm at 282-361 ms per frame on an Apple M5 Mac. The shipped pipeline executes in 5.0-8.3 s on the M5 Mac and completes an end-to-end 15-frame room scan on an iPhone 17 without ground truth. We document where the prior carries the geometry (blank walls), where stereo carries the prior (textured surfaces), and the open limits around specular glass, loop closure, per-frame scale calibration for MoGe-3, and on-device timing.
  </p>
  <p class="keywords"><strong>Index Terms:</strong> 3D reconstruction, monocular metric depth, multi-view stereo, plane sweep, ZNCC, TSDF, Marching Cubes, CoreML, Metal, MoGe-2, MoGe-3.</p>
</section>

<div class="cols">

  <h2>1. Introduction</h2>
  <p>
    Recovering metric 3D structure from handheld video follows a well-established geometric chain: estimate camera poses via structure-from-motion (SfM) or visual-inertial SLAM [1, 2, 21], recover dense depth with multi-view stereo (MVS) [3, 4, 5], integrate depth maps into a truncated signed distance field (TSDF) [6], and extract a triangle mesh with Marching Cubes [7]. These stages are accurate on workstations, but matching-based MVS breaks down on blank walls and during pure camera rotation without translation, while full SfM takes minutes offline.
  </p>
  <p>
    Between 2024 and 2026, feed-forward monocular geometry networks introduced a complementary source of depth. Running inside tens of milliseconds on a mobile Neural Engine, models such as MoGe-2 [15], MoGe-3 [23], DepthPro2-S [12], and Depth Anything 3 [13] predict metric depth or 3D point maps directly from RGB pixels.
  </p>
  <p>
    For a non-LiDAR smartphone, this creates a direct engineering question: given a metric neural prior on every keyframe, how much geometry still depends on classical MVS, and how much of the final surface error does the neural prior remove? We answer this empirically with PhotoPhantom, an on-device iPhone 17 system pairing ARKit poses, CoreML metric priors, custom Metal plane-sweep MVS, weighted TSDF fusion, texture baking, and vector CAD floorplan extraction. Our contributions are:
  </p>
  <ul>
    <li><strong>Six-prior CoreML comparison on TUM RGB-D (Section 4.2).</strong> We benchmark Depth Anything V2 Metric Indoor Small, DA3-Small-3views, DepthPro2-S, MoGe-2 ViT-S, MoGe-2 ViT-L, and MoGe-3 ViT-L on identical keyframes, keeping raw deployment outputs separate from ground-truth scale oracles.</li>
    <li><strong>Hybrid prior-and-stereo pipeline (Sections 3 and 4.3).</strong> ZNCC plane-sweep MVS across 5-8 neighbor frames drops error to 5.1 cm (room) and 3.0 cm (desk). Fused TSDF meshes reach 10.0 cm and 3.6 cm with ViT-S (8.1 cm and 3.1 cm with ViT-L; 9.7 cm and 3.3 cm with MoGe-3) in 5.0-8.3 s for shipped configurations on an Apple M5 Mac.</li>
    <li><strong>Component attribution and failure analysis (Sections 4.5 and 4.6).</strong> We measure a four-part engine upgrade (aspect-true letterboxing, narrowed 96-step sweep, bounded scale calibration, finer TSDF), quantify how narrowing the band harms weak priors (DA2 fuses to 18.1 cm vs. 14.0 cm wide), and document rejected variants.</li>
    <li><strong>Device integration and open gaps (Section 4.4 and Table 4).</strong> The app is deployed to an iPhone 17 with MoGe-3 ViT-L wired into the post-capture HQ pass and a qualitative 15-frame room scan recorded. End-to-end iPhone latency, MoGe-3 per-frame scale solving, loop closure, and specular glass remain open.</li>
  </ul>

  <h2>2. Related Work</h2>
  <h3>2.1 Classical Multi-View Geometry</h3>
  <p>
    Photo Tourism [1] and COLMAP [2] recover unordered camera poses and sparse 3D points through bundle adjustment. On mobile hardware, visual-inertial SLAM systems such as ORB-SLAM3 [21] produce metric trajectories with loop closure, though its GPL-3.0 license precludes embedding in permissive app distributions. For dense recovery, Collins [4] introduced plane/space sweeping, Furukawa and Ponce [3] fused oriented patches (PMVS), and Bleyer et al. [5] formulated PatchMatch Stereo with slanted support windows. KinectFusion [6] showed that weighted TSDF updates on a GPU average depth noise into smooth surfaces extracted via Marching Cubes [7]. PhotoPhantom retains each geometric stage and replaces offline pose estimation with ARKit plus a learned prior to bound the depth search.
  </p>

  <h3>2.2 Learned Monocular and Metric Geometry</h3>
  <p>
    Early monocular networks produced affine-invariant relative depth requiring post-hoc scale fitting. Depth Anything V2 [8] improved robustness via synthetic-data pseudo-labeling over a ViT backbone [16], and Depth Pro [9] targeted sharp metric boundaries at high resolution. More recent releases split across three strategies: DepthPro2-S [12] targets temporal consistency and edge sharpness, Depth Anything 3 [13] accepts multi-view sets with optional poses, and the MoGe lineage [14, 15] predicts dense 3D point maps with a learned metric-scale head in MoGe-2. MoGe-3 (August 2026) [23] adds self-guided sparse volumetric refinement for fine geometry; because its reference PyTorch code relies on CUDA-only FlexGEMM/Triton kernels, we evaluate the community FP16 CoreML ViT-L conversion.
  </p>

  <h3>2.3 Multi-View Transformers and Matching Costs</h3>
  <p>
    DUSt3R [10] and VGGT [11] replace explicit feature matching with feed-forward transformers that jointly output poses and point maps. LingBot-Map [17] extends this concept to long streaming video via a paged KV cache. While accurate under severe viewpoint changes, these architectures exceed practical mobile memory and per-frame latency budgets at 28 keyframes. We instead use a single-frame prior and delegate multi-view geometry to classical stereo. Hirschmüller and Scharstein [18] showed that affine-invariant matching costs tolerate radiometric changes between frames; we adopt ZNCC for robustness against iPhone auto-exposure shifts.
  </p>

  <figure class="span-all">
    <img src="{fig1}" alt="Six-stage PhotoPhantom pipeline" />
    <figcaption><strong>Figure 1.</strong> PhotoPhantom six-stage reconstruction pipeline. ARKit provides metric 6-DoF poses and intrinsics (S1). A single-frame CoreML network supplies an aspect-true metric depth prior (S2). Custom Metal shaders sweep a prior-centered inverse-depth band across 5-8 neighbor views with ZNCC scoring (S3). Verified depths and fallback priors integrate into a weighted TSDF volume extracted by Marching Cubes (S4), followed by Taubin smoothing, orthogonal wall snapping, 2048&times;2048 UV texture baking to USDZ (S5), and 2D Hough CAD floorplan export plus same-frame A/B comparison (S6).</figcaption>
  </figure>

  <h2>3. Method</h2>
  <h3>3.1 System Overview</h3>
  <p>
    Figure 1 outlines the six-stage pipeline shared identically between the iOS app and our headless macOS evaluation harness (<code>Tests/benchmark_internet.swift</code>). Captured keyframes bundle a raw camera JPEG (up to 1920&times;1440), an upright display JPEG, camera-to-world pose <em>T</em> = [<em>R</em>|<em>t</em>] in meters, intrinsics <em>K</em> = (<em>f<sub>x</sub></em>, <em>f<sub>y</sub></em>, <em>c<sub>x</sub></em>, <em>c<sub>y</sub></em>), and sensor orientation. The Baseline tab runs Depth Anything V2 Metric Indoor Small. The HQ tab runs MoGe-2 ViT-S during live preview and replaces keyframe depth priors post-capture with MoGe-3 ViT-L in the latest device build (with MoGe-2 ViT-L also retained for benchmark comparison).
  </p>

  <h3>3.2 ARKit Capture and Translation-Gated Keyframes</h3>
  <p>
    ARKit fuses optical flow with IMU readings at 60 Hz to emit metric camera-to-world poses. Earlier prototypes triggered keyframes at 0.65 m spacing or any 16&deg; rotation; rotating the phone in place produces near-zero baseline <em>B</em> &rarr; 0, collapsing disparity in <em>Z</em> = <em>fB</em>/<em>d</em> and destabilizing wall triangulation. The current gate admits a keyframe after 0.24 m translation (room) or 0.10 m (object), or upon coupled motion (dist &ge; 0.10 m and deg &ge; 14-20&deg;) or deg &ge; 38&deg;, up to 28 frames per scan. Both upright display JPEGs and raw sensor-oriented JPEGs are persisted alongside <code>keyframes.json</code> so identical captures can be replayed through competing depth priors.
  </p>

  <h3>3.3 CoreML Metric Depth Priors</h3>
  <p>
    The default capture prior is MoGe-2 ViT-S Normal (CoreML FP16, 69 MB, 512&times;768 input). Earlier builds used CoreImage <code>clampedToExtent()</code>, which stretched edge columns horizontally across landscape tensors during portrait captures and generated striped wall artifacts. We replaced stretching and clamping with an aspect-true black letterbox (384&times;512 active region for 3:4 portrait; 683&times;512 for 4:3 landscape). The post-capture MoGe-3 ViT-L pass (community CoreML FP16, 633 MB, 512&times;768 input) applies identical letterboxing, multiplies the predicted 3D point-map <em>z</em> coordinate by the scalar <code>metric_scale</code> head, filters invalid pixels with <code>mask &gt; 0.25</code>, and maps upright coordinates back onto the 384&times;288 raw-camera MVS grid. On iOS Simulator, MoGe-3 runs with <code>.cpuOnly</code> to avoid zeroed GPU output buffers; on physical iPhones it executes with <code>.cpuAndGPU</code> for deterministic layout. For benchmark reference, we also evaluate MoGe-2 ViT-L Normal (738 MB mixed FP16 multifunction package) with focal-shift recovery.
  </p>

  <h3>3.4 Plane-Sweep ZNCC Multi-View Stereo</h3>
  <p>
    For reference view <em>r</em> and pixel <em>p</em> with prior depth <em>d</em><sub>0</sub>, custom Metal compute kernels sweep 96 coarse inverse-depth planes inside [0.55<em>d</em><sub>0</sub>, 1.75<em>d</em><sub>0</sub>] across 5-8 neighbor keyframes <em>k</em> via plane-induced homographies, followed by a 13-step fine sweep around the peak. Patch similarity is scored with ZNCC:
  </p>
  <div class="eq-row">
    <div class="eq-body">
      <span class="rm">ZNCC(</span>p, d<span class="rm">) = &Sigma;</span><sub>q</sub> (I<sub>r</sub>(q) &minus; &mu;<sub>r</sub>)(I<sub>k</sub>(q&prime;) &minus; &mu;<sub>k</sub>) / (N &sigma;<sub>r</sub> &sigma;<sub>k</sub>)
    </div>
    <div class="eq-num">(1)</div>
  </div>
  <p>
    Subtracting local patch means and dividing by standard deviations makes matching invariant to exposure shifts between frames. Around the winning cost index <em>i</em>, depth is refined with a parabolic sub-pixel step:
  </p>
  <div class="eq-row">
    <div class="eq-body">
      d<sup>*</sup> = d<sub>i</sub> + &frac12; (c<sub>i&minus;1</sub> &minus; c<sub>i+1</sub>) / (c<sub>i&minus;1</sub> &minus; 2c<sub>i</sub> + c<sub>i+1</sub>) &middot; &Delta;d
    </div>
    <div class="eq-num">(2)</div>
  </div>
  <p>
    A candidate passes when ZNCC &ge; 0.64, contrast margin &ge; 0.10, and multi-view geometric consistency holds within 1.45 px / 3.0%, followed by a joint bilateral filter guided by neural depth edges. Prior depth aligns to verified stereo via a robust affine fit (<em>a</em>, <em>b</em>) with intercept bounded to |<em>b</em>| &le; 0.02 m<sup>&minus;1</sup> so dense matching does not corrupt metric scale. Where texture is absent, depth falls back smoothly to the calibrated neural prior.
  </p>

  <h3>3.5 Weighted TSDF Fusion, Meshing, and CAD Export</h3>
  <p>
    Verified and prior depth maps fuse into a hashed voxel TSDF volume [6] with running weighted mean updates inside truncation band &plusmn;&tau;:
  </p>
  <div class="eq-row">
    <div class="eq-body">
      D<sub>t+1</sub>(x) = (W<sub>t</sub>(x) D<sub>t</sub>(x) + w<sub>k</sub>(x) d<sub>k</sub>(x)) / (W<sub>t</sub>(x) + w<sub>k</sub>(x))
    </div>
    <div class="eq-num">(3)</div>
  </div>
  <p>
    Room mode integrates every pixel at 1.8 cm voxels (&tau; = 5.4 cm); object mode uses 8 mm voxels (&tau; = 2.4 cm). Marching Cubes [7] extracts the zero-crossing mesh. Post-processing deletes small floating components, runs three non-shrinking Taubin &lambda;/&mu; smoothing passes [22], snaps near-vertical planes toward Manhattan axes, and projects raw 1920&times;1440 pixels using a 640&times;480 visibility z-buffer into a 2048&times;2048 UV texture atlas exported as USDZ (plus PLY/OBJ). Vector floorplans slice the mesh above floor height, build a top-down occupancy grid, extract dominant walls via 2D Hough transform and orthogonal clustering, and write DXF, SVG, and JSON. An earlier two-tier scene tuner (Vision heuristics plus an optional 450M-parameter LFM2.5-VL-450M policy via LeapSDK [19]) was removed after adding download weight and ~3.5 s async latency with no measured accuracy gain; static per-mode profiles are used instead.
  </p>

  <div class="span-all">
    <p class="table-cap"><strong>Table 1.</strong> CoreML depth-prior evaluation on TUM RGB-D Room (32 views) and Desk (28 views) using identical keyframes on an Apple M5 Mac (16 GB). Values are median absolute depth error in cm (p90 in parentheses). Asterisk (*) marks ground-truth scale oracles unavailable at deployment. DA3 and DepthPro2-S rows come from the initial stretched-input pass; MoGe-2 and MoGe-3 rows use the final aspect-true letterbox.</p>
    <table>
      <thead>
        <tr>
          <th>CoreML Depth Prior</th>
          <th>Input &middot; Weight Size</th>
          <th class="num">Latency / Frame</th>
          <th class="ctr">Room Raw Med. (p90)</th>
          <th class="ctr">Desk Raw Med. (p90)</th>
          <th>Role / Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Depth Anything V2 Metric Indoor Small</td>
          <td>518&times;392 FP16 &middot; 47 MB</td>
          <td class="num">~50 ms</td>
          <td class="ctr">63.2 cm (101.7)</td>
          <td class="ctr">58.2 cm (89.2)</td>
          <td>Baseline tab</td>
        </tr>
        <tr>
          <td>DA3-Small-3views (392&sup2;)</td>
          <td>3 views &middot; 71.5 MB</td>
          <td class="num">91.3 ms</td>
          <td class="ctr">20.9 cm* (aligned)</td>
          <td class="ctr">7.9 cm* (aligned)</td>
          <td>No native metric scale</td>
        </tr>
        <tr>
          <td>DepthPro2-S (w4)</td>
          <td>640&times;360 &middot; 51.4 MB</td>
          <td class="num">27.8 ms</td>
          <td class="ctr">19.4 cm (8.2* GT)</td>
          <td class="ctr">17.4 cm (5.0* GT)</td>
          <td>Weak raw metric scale</td>
        </tr>
        <tr class="hl">
          <td>MoGe-2 ViT-S Normal</td>
          <td>512&times;768 FP16 &middot; 69 MB</td>
          <td class="num">85-100 ms</td>
          <td class="ctr">11.1 cm (36.7)</td>
          <td class="ctr">8.3 cm (29.8)</td>
          <td>Live capture prior</td>
        </tr>
        <tr>
          <td>MoGe-2 ViT-L Normal</td>
          <td>966&times;728 mixed &middot; 738 MB</td>
          <td class="num">&mdash;&dagger;</td>
          <td class="ctr">8.5 cm (29.7)</td>
          <td class="ctr">8.6 cm (25.9)</td>
          <td>Offline HQ reference</td>
        </tr>
        <tr>
          <td>MoGe-3 ViT-L CoreML</td>
          <td>512&times;768 FP16 &middot; 633 MB</td>
          <td class="num">282-361 ms</td>
          <td class="ctr">10.2 cm (41.8)</td>
          <td class="ctr">7.5 cm (24.7)</td>
          <td>App post-capture HQ pass</td>
        </tr>
      </tbody>
    </table>
    <p class="table-note">&dagger; MoGe-2 ViT-L rows were evaluated from precomputed depth maps; CoreML inference time is excluded from that table entry. MoGe-3 CoreML latency excludes cold model load and varied between 282 ms and 361 ms per frame with M5 thermal state.</p>
  </div>

  <figure class="span-all">
    <img src="{fig2}" alt="Raw versus ground-truth aligned depth error across six CoreML priors" />
    <figcaption><strong>Figure 2.</strong> Median absolute depth error (cm, lower is better) on TUM RGB-D Room (32 views) and Desk (28 views). Solid bars show deployment-time native metric predictions; hatched bars denote ground-truth scale oracles. MoGe-2 ViT-S attains the lowest raw error among sub-100 ms models, while MoGe-2 ViT-L leads on Room (8.5 cm) and MoGe-3 ViT-L leads on Desk (7.5 cm).</figcaption>
  </figure>

  <h2>4. Experiments</h2>
  <h3>4.1 Dataset, Protocol, and Reproducibility</h3>
  <p>
    Quantitative evaluation runs on TUM RGB-D [20]: <code>freiburg1_room</code> (32 keyframes) and <code>freiburg1_desk</code> (28 keyframes in room mode, 24 in object mode), using registered 640&times;480 RGB-D frames and ground-truth poses strictly for evaluation. We report median absolute depth error (cm), p90 error, and the fraction of fused surface pixels within 5 cm. <em>Raw</em> scores single-frame neural depth resampled to the 384&times;288 MVS grid; <em>MVS</em> scores ZNCC-verified stereo pixels; <em>Fused</em> scores the full TSDF mesh surface. Timing sums CoreML depth inference (with preprocessing, excluding model load), Metal MVS, TSDF fusion, mesh/USDZ export, and CAD generation on an Apple M5 Mac (16 GB). Accuracy numbers are deterministic across repeats; timings fluctuate up to ~1.5&times; with thermal state, and CAD wall counts vary by &plusmn;1 due to hash-ordered Hough clustering (area remains within &plusmn;0.1 m&sup2;).
  </p>

  <h3>4.2 Six-Prior CoreML Shootout</h3>
  <p>
    Table 1 and Figure 2 contrast six CoreML candidates. Depth Anything V2 drifts heavily at room range (63.2 cm room, 58.2 cm desk). DepthPro2-S is fastest (27.8 ms/frame) and sharp when rescaled by ground truth (8.2 cm room), yet its raw metric output sits at 19.4 cm. DA3-Small-3views lacks native metric scale at 392&sup2; and requires 91.3 ms per 3-view batch. MoGe-2 ViT-S achieves 11.1 cm raw on Room (5.7&times; better than DA2) and 8.3 cm on Desk. MoGe-2 ViT-L lowers Room raw error to 8.5 cm (p90 29.7 cm). MoGe-3 ViT-L records the lowest Desk raw error of all priors (7.5 cm, p90 24.7 cm) and 10.2 cm on Room at 282-361 ms/frame.
  </p>

  <h3>4.3 End-to-End Reconstruction</h3>
  <p>
    Table 2 summarizes full pipeline runs. On Room, MoGe-2 ViT-S drops from 11.1 cm raw to 5.1 cm MVS-verified (26,315 points) and 10.0 cm fused (29.3% &le;5 cm, 247,929 triangles, 11.2 m&sup2;) in 8.26 s. Precomputed MoGe-2 ViT-L improves Room fused error to 8.1 cm (33.3% &le;5 cm) and Desk to 3.1 cm (63.7% &le;5 cm). MoGe-3 ViT-L achieves 9.7 cm fused on Room and 3.3 cm on Desk (15.04 s and 14.44 s including its 10.80 s and 10.10 s CoreML passes). Notably, pairing the narrow [0.55, 1.75]&middot;<em>d</em><sub>0</sub> sweep with the weak DA2 baseline hurts Room fused accuracy (18.1 cm vs. 14.0 cm with an earlier wide sweep) because centering a narrow band around a 63 cm error clips true surfaces. On the 24-view object sequence, MoGe-2 ViT-S fuses to 4.5 cm (52.8% &le;5 cm, 221,172 triangles) in 6.38 s.
  </p>

  <div class="span-all">
    <p class="table-cap"><strong>Table 2.</strong> End-to-end TUM RGB-D reconstruction metrics on Apple M5 Mac using the exact Swift/Metal engine shipped in PhotoPhantom. All depth errors are medians in cm against ground truth. Mesh USDZ sizes are decimal MB.</p>
    <table>
      <thead>
        <tr>
          <th>Scene &middot; Views &middot; Mode</th>
          <th>Prior</th>
          <th class="num">Raw</th>
          <th class="num">MVS (Verified Pts)</th>
          <th class="num">Fused (&le;5 cm)</th>
          <th class="num">Triangles &middot; USDZ</th>
          <th class="num">Area</th>
          <th class="num">Time</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Room 32 &middot; room</td><td>DA2 Baseline</td><td class="num">63.2</td><td class="num">9.0 (21,042)</td><td class="num">18.1 (16.8%)</td><td class="num">338,486 &middot; 47.4 MB</td><td class="num">12.3 m&sup2;</td><td class="num">7.68 s</td></tr>
        <tr class="hl"><td>Room 32 &middot; room</td><td>MoGe-2 ViT-S</td><td class="num">11.1</td><td class="num">5.1 (26,315)</td><td class="num">10.0 (29.3%)</td><td class="num">247,929 &middot; 39.1 MB</td><td class="num">11.2 m&sup2;</td><td class="num">8.26 s</td></tr>
        <tr><td>Room 32 &middot; room</td><td>MoGe-2 ViT-L HQ</td><td class="num">8.5</td><td class="num">4.9 (26,697)</td><td class="num">8.1 (33.3%)</td><td class="num">247,113 &middot; 39.0 MB</td><td class="num">11.6 m&sup2;</td><td class="num">4.57 s&dagger;</td></tr>
        <tr><td>Room 32 &middot; room</td><td>MoGe-3 ViT-L</td><td class="num">10.2</td><td class="num">5.0 (26,581)</td><td class="num">9.7 (30.3%)</td><td class="num">257,471 &middot; 40.0 MB</td><td class="num">11.7 m&sup2;</td><td class="num">15.04 s&ddagger;</td></tr>
        <tr><td>Desk 28 &middot; room</td><td>DA2 Baseline</td><td class="num">58.2</td><td class="num">3.4 (70,750)</td><td class="num">6.2 (44.3%)</td><td class="num">222,110 &middot; 34.6 MB</td><td class="num">6.5 m&sup2;</td><td class="num">7.26 s</td></tr>
        <tr class="hl"><td>Desk 28 &middot; room</td><td>MoGe-2 ViT-S</td><td class="num">8.3</td><td class="num">3.0 (70,645)</td><td class="num">3.6 (60.4%)</td><td class="num">127,926 &middot; 25.9 MB</td><td class="num">5.5 m&sup2;</td><td class="num">6.44 s</td></tr>
        <tr><td>Desk 28 &middot; room</td><td>MoGe-2 ViT-L HQ</td><td class="num">8.6</td><td class="num">3.0 (69,377)</td><td class="num">3.1 (63.7%)</td><td class="num">130,544 &middot; 26.2 MB</td><td class="num">5.9 m&sup2;</td><td class="num">4.19 s&dagger;</td></tr>
        <tr><td>Desk 28 &middot; room</td><td>MoGe-3 ViT-L</td><td class="num">7.5</td><td class="num">3.0 (70,710)</td><td class="num">3.3 (62.1%)</td><td class="num">129,840 &middot; 26.1 MB</td><td class="num">5.8 m&sup2;</td><td class="num">14.44 s&ddagger;</td></tr>
        <tr><td>Desk 24 &middot; object</td><td>DA2 Baseline</td><td class="num">59.5</td><td class="num">3.1 (92,557)</td><td class="num">5.1 (49.4%)</td><td class="num">212,590 &middot; 31.2 MB</td><td class="num">0.9 m&sup2;</td><td class="num">5.03 s</td></tr>
        <tr class="hl"><td>Desk 24 &middot; object</td><td>MoGe-2 ViT-S</td><td class="num">8.0</td><td class="num">3.2 (67,044)</td><td class="num">4.5 (52.8%)</td><td class="num">221,172 &middot; 31.9 MB</td><td class="num">0.9 m&sup2;</td><td class="num">6.38 s</td></tr>
      </tbody>
    </table>
    <p class="table-note">&dagger; Precomputed ViT-L depths exclude CoreML runtime. &ddagger; Includes MoGe-3 CoreML inference (10.80 s Room, 10.10 s Desk).</p>
  </div>

  <figure class="span-all">
    <img src="{fig3}" alt="Textured USDZ reconstructions and CAD underlay on TUM RGB-D" />
    <figcaption><strong>Figure 3.</strong> Output gallery from the Swift/Metal engine on TUM RGB-D: (a) Room 32 views (raw 11.1, MVS 5.1, fused 10.0 cm), (b) Desk 28 views in room mode (8.3, 3.0, 3.6 cm), (c) Desk 24 views in object mode (8.0, 3.2, 4.5 cm), and (d) top-down orthographic underlay with CAD floorplan summary (11.2 m&sup2;).</figcaption>
  </figure>

  <h3>4.4 Qualitative iPhone 17 Device Run</h3>
  <p>
    During development, seven captures were recorded on a physical iPhone 17 (no LiDAR). Figure 4 shows the complete room scan (<code>Floor 2</code>): 15 keyframes captured in 35.7 s produced 153,279 triangles, a 15.2 MB USDZ mesh, and a 12.9 m&sup2; (3.92 &times; 4.72 m) CAD floorplan. Because no ground-truth LiDAR reference exists for this capture, it serves strictly as qualitative evidence of end-to-end device execution. The current release build updates the HQ tab to run MoGe-3 ViT-L post-capture on device and passes on-device CoreML verification on the iPhone 17 (load 2.84 s, single-frame inference 6.60 s cold GPU, 110,592 valid depth pixels, median 0.70 m on probe image).
  </p>

  <figure>
    <div class="fig-pair">
      <img src="{fig4}" alt="iPhone 17 Floor 2 textured mesh preview" />
      <img src="{fig_fp}" alt="Vector CAD floorplan from TUM Room" />
    </div>
    <figcaption><strong>Figure 4.</strong> Left: qualitative iPhone 17 capture (<em>Floor 2</em>, 15 frames, 12.9 m&sup2;, 153,279 tris, 15.2 MB USDZ; no ground truth). Right: vector CAD floorplan generated from the TUM Room mesh (DXF/SVG/JSON).</figcaption>
  </figure>

  <h3>4.5 Component Attribution and Rejected Variants</h3>
  <p>
    Table 3 isolates what each stage contributes. Swapping DA2 for MoGe-2 ViT-S drives the 5.7&times; raw room error drop (63.2 &rarr; 11.1 cm). Our four-part engine upgrade (aspect-true letterbox, narrowed 96-step sweep, |<em>b</em>| &le; 0.02 scale calibration, finer 1.8 cm / 8 mm TSDF) was evaluated as one bundle on identical keyframes, dropping Room raw/MVS/fused from 13.3/5.6/14.9 cm to 11.1/5.1/10.0 cm and Desk from 10.3/3.1/4.1 cm to 8.3/3.0/3.6 cm while raising verified MVS points 2.45&times;. On textured pixels, plane-sweep stereo cuts prior error 2.2&times; (room) and 2.8&times; (desk); the gap between MVS points (5.1 cm) and the full room mesh (10.0 cm) pinpoints residual error in blank drywall filled by the prior.
  </p>
  <p>
    Several experiments were rejected on accuracy or latency grounds: horizontal-flip test-time averaging dropped room raw error 11.1 &rarr; 10.1 cm at 2&times; inference cost; a 640&times;480 MVS grid with 5&times;5 patches degraded room MVS to 7.7 cm; relaxing ZNCC thresholds on the earlier wide sweep increased room fused error to 13.0 cm; and the optional LFM2.5-VL-450M scene tuner added download size and latency without measurable gain.
  </p>

  <div class="span-all">
    <p class="table-cap"><strong>Table 3.</strong> Component attribution measured on identical TUM RGB-D keyframes. The engine upgrade row reflects a four-part bundle evaluated together.</p>
    <table>
      <thead>
        <tr>
          <th>Component / Change</th>
          <th>Comparison</th>
          <th>Room (raw / MVS / fused)</th>
          <th>Desk (raw / MVS / fused)</th>
          <th>Interpretation</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Depth prior swap</td><td>DA2 vs. MoGe-2 ViT-S</td><td>63.2 / 9.0 / 18.1 &rarr; 11.1 / 5.1 / 10.0</td><td>58.2 / 3.4 / 6.2 &rarr; 8.3 / 3.0 / 3.6</td><td>Sets raw accuracy and sweep band (5.7&times; raw gain)</td></tr>
        <tr><td>Engine upgrade bundle</td><td>Old stretch/wide &rarr; letterbox/96-step/|b|&le;0.02/TSDF</td><td>13.3 / 5.6 / 14.9 &rarr; 11.1 / 5.1 / 10.0</td><td>10.3 / 3.1 / 4.1 &rarr; 8.3 / 3.0 / 3.6</td><td>Eliminates fused regression; 2.45&times; MVS coverage</td></tr>
        <tr><td>Larger prior (ref.)</td><td>MoGe-2 ViT-S vs. ViT-L</td><td>11.1 / 5.1 / 10.0 &rarr; 8.5 / 4.9 / 8.1</td><td>8.3 / 3.0 / 3.6 &rarr; 8.6 / 3.0 / 3.1</td><td>Best room fused error; 738 MB package</td></tr>
        <tr><td>MoGe-3 CoreML</td><td>MoGe-3 ViT-L (0.3 s/fr)</td><td>10.2 / 5.0 / 9.7</td><td>7.5 / 3.0 / 3.3</td><td>Best raw desk; ~3.7&times; ViT-S latency</td></tr>
        <tr><td>Stereo refinement</td><td>Prior vs. ZNCC MVS (ViT-S)</td><td>11.1 &rarr; 5.1 cm (2.2&times;)</td><td>8.3 &rarr; 3.0 cm (2.8&times;)</td><td>Classical geometry carries textured precision</td></tr>
        <tr><td>Textureless gap</td><td>MVS points vs. full mesh</td><td>5.1 vs. 10.0 cm</td><td>3.0 vs. 3.6 cm</td><td>Residual error concentrates on blank walls</td></tr>
      </tbody>
    </table>
  </div>

  <h3>4.6 Failure Analysis of Early Room Scans</h3>
  <p>
    Moving from small objects to rooms exposed three concrete bugs in earlier builds. First (F1), ungated 16&deg; rotation keyframes produced near-zero baseline pairs where stereo triangulation collapsed walls; enforcing 0.24 m translation spacing (Section 3.2) resolved it. Second (F2), CoreImage edge clamping smeared vertical portrait stripes across the depth input; black letterboxing removed the artifact. Third (F3), narrowing the sweep band around a noisy prior worsened DA2 fused room error from 14.0 cm to 18.1 cm, showing that search bounds must match prior calibration.
  </p>

  <h2>5. Discussion and Limitations</h2>
  <h3>5.1 Division of Labor: Prior vs. Classical Geometry</h3>
  <p>
    The benchmarks separate speed, sharpness, and metric calibration. DepthPro2-S delivers crisp boundaries fast, yet requires ground-truth scaling to match MoGe-2. Conversely, MoGe-2 and MoGe-3 supply usable native metric scale so Metal MVS can tighten the search window. Even with modern ViT priors, classical stereo still removes 54% of room error on matched pixels and 64% on desk surfaces (8.3 &rarr; 3.0 cm). Learned priors supply surface continuity where matching cues vanish, such as painted drywall.
  </p>

  <h3>5.2 Temporal State and Prior Modularity</h3>
  <p>
    Single-frame ViT depth networks keep no recurrent state between frames [15, 16]. Rather than moving heavy multi-view KV-cache transformers [11, 17] onto mobile silicon, PhotoPhantom places temporal context inside ARKit VIO poses, 5-8-view plane-sweep homographies, and running TSDF voxel averages. This modularity lets us substitute newer single-frame priors (such as MoGe-3 ViT-L) without modifying the Metal stereo, fusion, or CAD modules.
  </p>

  <h3>5.3 Threats to Validity</h3>
  <p>
    <strong>Construct validity.</strong> Deployment scores use raw metric output; ground-truth aligned numbers are marked explicitly as oracles.
    <strong>Internal validity.</strong> The four-part engine upgrade was timed as one bundle; DA3 and DepthPro2-S come from an earlier stretched-input pass; MoGe-2 ViT-L rows used precomputed depths; and wall counts vary &plusmn;1 with hash order.
    <strong>External validity.</strong> Benchmarks cover two TUM sequences and one object subset on an Apple M5 Mac. On-device iPhone stage timings, multi-room ARKit drift, mirrors, glass, and dark reflective floors remain unmeasured.
    <strong>Conclusion validity.</strong> Medians reflect deterministic single-run evaluations on two indoor scenes without cross-dataset confidence intervals.
  </p>

  <div class="span-all">
    <p class="table-cap"><strong>Table 4.</strong> Summary of known failure modes and mitigation status.</p>
    <table>
      <thead>
        <tr><th>Failure Mode</th><th>Physical Cause</th><th>Observed / Expected Effect</th><th>Status</th></tr>
      </thead>
      <tbody>
        <tr><td>Blank drywall / ceiling</td><td>No texture gradient; flat ZNCC curve</td><td>Prior fills smooth wall surface</td><td>Mitigated via prior fallback</td></tr>
        <tr><td>Mirrors / clear glass</td><td>Virtual reflections shift with viewpoint</td><td>Incorrect depth behind glass</td><td>Open; out of scope</td></tr>
        <tr><td>Pure wrist rotation</td><td>Baseline B &rarr; 0 collapses disparity</td><td>Degenerate wall depth (F1)</td><td>Fixed by 0.24 m gate</td></tr>
        <tr><td>Weak prior + narrow band</td><td>Error exceeds [0.55, 1.75]&middot;d<sub>0</sub> clip</td><td>DA2 room fused 18.1 cm vs. 14.0 cm</td><td>Requires calibrated prior</td></tr>
        <tr><td>MoGe-3 scale variance</td><td>Noisy per-frame metric-scale head</td><td>Room fused 9.7 cm vs. 8.1 cm ViT-L</td><td>Per-frame scale solve planned</td></tr>
        <tr><td>Long multi-room walk</td><td>ARKit VIO drift without loop closure</td><td>Misaligned revisits in mesh/CAD</td><td>Open; pose graph planned</td></tr>
        <tr><td>On-device timing</td><td>Untimed per-stage iPhone 17 latency</td><td>Mac timings only (5.0-15.0 s)</td><td>Open measurement</td></tr>
      </tbody>
    </table>
  </div>

  <h2>6. Conclusion</h2>
  <p>
    PhotoPhantom quantifies the complementarity between single-frame metric depth priors and classical multi-view geometry on a LiDAR-free smartphone. Replacing Depth Anything V2 with MoGe-2 ViT-S lowers raw TUM Room depth error 5.7&times; (63.2 &rarr; 11.1 cm), while Metal ZNCC plane-sweep stereo refines matched geometry to 5.1 cm (room) and 3.0 cm (desk). Weighted TSDF fusion produces textured USDZ meshes and vector CAD floorplans in 5.0-8.3 s on an Apple M5 Mac for shipped MoGe-2 configurations (fused 10.0 / 3.6 cm; precomputed ViT-L 8.1 / 3.1 cm). MoGe-3 ViT-L achieves the best raw desk error (7.5 cm) and runs in the updated iOS build (post-capture HQ pass), though solving its per-frame scale variance and measuring thermal latency on iPhone 17 remain the next steps alongside loop closure and specular surface handling.
  </p>

  <h2>Data and Code Availability</h2>
  <p>
    The TUM RGB-D dataset [20] is used strictly for evaluation and is not redistributed. Source code, the Swift benchmark harness, CoreML download scripts, and documentation are available at <code>https://github.com/m0vs7n3/photophantom</code> (MIT license for repository code). MoGe-2 and MoGe-3 weights are released by Microsoft under CC BY-NC-SA 4.0 (non-commercial research use); community CoreML packages are distributed by <code>ebowwa</code> and <code>Kaziko</code> under MIT licenses. Depth Anything V2 Metric Indoor Small is Apache-2.0.
  </p>

  <h2>References</h2>
  <div class="refs">
    <p>[1] N. Snavely, S. M. Seitz, and R. Szeliski. Photo Tourism: Exploring photo collections in 3D. <em>ACM Trans. Graphics (SIGGRAPH)</em>, 25(3):835-846, 2006.</p>
    <p>[2] J. L. Sch&ouml;nberger and J.-M. Frahm. Structure-from-Motion revisited. In <em>Proc. CVPR</em>, pp. 4104-4113, 2016.</p>
    <p>[3] Y. Furukawa and J. Ponce. Accurate, dense, and robust multiview stereopsis. <em>IEEE TPAMI</em>, 32(8):1362-1376, 2010.</p>
    <p>[4] R. T. Collins. A space-sweep approach to true multi-image matching. In <em>Proc. CVPR</em>, pp. 358-363, 1996.</p>
    <p>[5] M. Bleyer, C. Rhemann, and C. Rother. PatchMatch Stereo: Stereo matching with slanted support windows. In <em>Proc. BMVC</em>, 2011.</p>
    <p>[6] R. A. Newcombe et al. KinectFusion: Real-time dense surface mapping and tracking. In <em>Proc. ISMAR</em>, pp. 127-136, 2011.</p>
    <p>[7] W. E. Lorensen and H. E. Cline. Marching Cubes: A high resolution 3D surface construction algorithm. <em>SIGGRAPH</em>, 21(4):163-169, 1987.</p>
    <p>[8] L. Yang et al. Depth Anything V2. In <em>Proc. NeurIPS</em>, 2024. arXiv:2406.09414.</p>
    <p>[9] A. Bochkovskii et al. Depth Pro: Sharp monocular metric depth in less than a second. In <em>Proc. ICLR</em>, 2025. arXiv:2410.02073.</p>
    <p>[10] S. Wang, V. Leroy, Y. Cabon, B. Chidlovskii, and J. Revaud. DUSt3R: Geometric 3D vision made easy. In <em>Proc. CVPR</em>, 2024.</p>
    <p>[11] J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, and D. Novotny. VGGT: Visual Geometry Grounded Transformer. In <em>Proc. CVPR</em>, 2025.</p>
    <p>[12] P. Hu et al. Depth Pro 2: Sharp and temporally consistent metric monocular depth. arXiv:2611.26603, 2026.</p>
    <p>[13] H. Lin et al. Depth Anything 3: Recovering the visual space from any views. arXiv:2511.10647, 2025.</p>
    <p>[14] R. Wang et al. MoGe: Unlocking accurate monocular geometry estimation for open-domain images. In <em>Proc. CVPR</em>, 2025.</p>
    <p>[15] R. Wang et al. MoGe-2: Accurate monocular geometry with metric scale and sharp details. arXiv:2507.02546, 2025.</p>
    <p>[16] A. Dosovitskiy et al. An image is worth 16x16 words: Transformers for image recognition at scale. In <em>Proc. ICLR</em>, 2021.</p>
    <p>[17] L.-Z. Chen et al. LingBot-Map: Geometric context transformer for streaming 3D reconstruction. In <em>Proc. ECCV</em>, 2026.</p>
    <p>[18] H. Hirschm&uuml;ller and D. Scharstein. Evaluation of stereo matching costs on images with radiometric differences. <em>IEEE TPAMI</em>, 31(9):1582-1599, 2009.</p>
    <p>[19] Liquid AI. LFM2.5-VL-450M model card, 2026 (evaluated in removed prototype).</p>
    <p>[20] J. Sturm, N. Engelhard, F. Endres, W. Burgard, and D. Cremers. A benchmark for the evaluation of RGB-D SLAM systems. In <em>Proc. IROS</em>, pp. 573-580, 2012.</p>
    <p>[21] C. Campos et al. ORB-SLAM3: An accurate open-source library for visual, visual-inertial and multi-map SLAM. <em>IEEE Trans. Robotics</em>, 37(6), 2021.</p>
    <p>[22] G. Taubin. Curve and surface smoothing without shrinkage. In <em>Proc. ICCV</em>, pp. 852-857, 1995.</p>
    <p>[23] L. Kong et al. Fine-detail monocular geometry estimation with self-guided sparse volumetric refinement (MoGe-3). arXiv:2607.17967, 2026.</p>
  </div>

</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    chrome = next((p for p in CHROME_CANDIDATES if p.exists()), None)
    if not chrome:
        sys.exit("Chromium binary not found")
    r = subprocess.run(
        [str(chrome), "--headless=new", "--disable-gpu", "--no-sandbox",
         "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
        capture_output=True, text=True, timeout=120
    )
    if not OUT_PDF.exists():
        sys.exit(f"Paper PDF failed: {r.stderr[-600:]}")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
