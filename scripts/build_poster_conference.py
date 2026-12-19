#!/usr/bin/env python3
"""Build the PhotoPhantom A0 Swiss Editorial / CVPR-grade poster (841mm x 1189mm, 1 page)."""
import base64
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
OUT_HTML = ROOT / "deliverables" / "PhotoPhantom_A0_Poster.html"
OUT_PDF = ROOT / "deliverables" / "PhotoPhantom_A0_Poster.pdf"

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
    room = img_uri("hero_room.png")
    room_vitl = img_uri("hero_room_vitl.png")
    desk = img_uri("hero_desk.png")
    obj = img_uri("hero_object.png")
    fp = img_uri("floorplan_room.png")
    phone = img_uri("phone_floor2.jpg")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>PhotoPhantom — A0 Poster</title>
<style>
  @page {{
    size: 841mm 1189mm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    width: 841mm;
    height: 1189mm;
    overflow: hidden;
    background: #F6F4EF;
    color: #111111;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  }}
  .sheet {{
    width: 841mm;
    height: 1189mm;
    padding: 20mm 22mm 16mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: #F6F4EF;
  }}

  /* HEADER */
  .masthead {{
    border-bottom: 1.8mm solid #111111;
    padding-bottom: 9mm;
  }}
  .meta-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 16pt;
    font-weight: 700;
    letter-spacing: 1.8pt;
    text-transform: uppercase;
    color: #5C5953;
    margin-bottom: 6mm;
  }}
  .meta-top .dot {{
    display: inline-block;
    width: 4.5mm;
    height: 4.5mm;
    border-radius: 50%;
    background: #D62828;
    margin-right: 3mm;
    vertical-align: middle;
  }}
  .title-grid {{
    display: grid;
    grid-template-columns: 1.55fr 1fr;
    gap: 14mm;
    align-items: end;
  }}
  h1 {{
    font-size: 74pt;
    font-weight: 800;
    letter-spacing: -2.2pt;
    line-height: 0.96;
    color: #111111;
  }}
  .subtitle {{
    font-size: 26pt;
    font-weight: 500;
    line-height: 1.2;
    color: #2A2926;
    margin-top: 5mm;
  }}
  .author-block {{
    text-align: right;
    font-size: 18pt;
    line-height: 1.4;
    color: #2A2926;
  }}
  .author-block strong {{
    font-size: 22pt;
    font-weight: 800;
    color: #111111;
  }}
  .author-block .repo {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 16pt;
    color: #D62828;
    font-weight: 700;
    margin-top: 2mm;
  }}

  /* KEY METRIC STRIP */
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0;
    border-bottom: 0.7mm solid #111111;
    padding: 8mm 0;
  }}
  .kpi {{
    padding: 0 9mm;
    border-left: 0.5mm solid rgba(17, 17, 17, 0.2);
  }}
  .kpi:first-child {{
    padding-left: 0;
    border-left: none;
  }}
  .kpi-num {{
    font-size: 54pt;
    font-weight: 800;
    letter-spacing: -1.5pt;
    line-height: 1.0;
    color: #111111;
    font-variant-numeric: tabular-nums;
  }}
  .kpi-num.red {{
    color: #D62828;
  }}
  .kpi-label {{
    font-size: 16pt;
    font-weight: 700;
    margin-top: 2mm;
    color: #111111;
    text-transform: uppercase;
    letter-spacing: 0.6pt;
  }}
  .kpi-sub {{
    font-size: 15pt;
    color: #5C5953;
    margin-top: 1mm;
  }}

  /* PIPELINE BAND */
  .pipe-band {{
    padding: 7mm 0;
    border-bottom: 0.5mm solid rgba(17, 17, 17, 0.22);
  }}
  .section-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 4.5mm;
    border-bottom: 0.5mm solid #111111;
    padding-bottom: 2.2mm;
  }}
  .section-head h2 {{
    font-size: 23pt;
    font-weight: 800;
    letter-spacing: -0.3pt;
    text-transform: uppercase;
    color: #111111;
  }}
  .section-head .plate {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 14pt;
    font-weight: 700;
    color: #D62828;
    letter-spacing: 0.8pt;
  }}
  .pipe-img {{
    width: 100%;
    height: auto;
    display: block;
    background: #FFFFFF;
    border: 0.45mm solid rgba(17, 17, 17, 0.18);
    padding: 2mm;
  }}

  /* MAIN 2-COLUMN EDITORIAL GRID */
  .main-grid {{
    display: grid;
    grid-template-columns: 1.04fr 1fr;
    gap: 14mm;
    padding: 8mm 0;
    flex: 1;
    align-content: start;
  }}
  .col {{
    display: flex;
    flex-direction: column;
    gap: 11mm;
  }}
  p {{
    font-size: 17.5pt;
    line-height: 1.38;
    color: #242320;
    margin-bottom: 3.2mm;
  }}
  p strong {{
    color: #111111;
  }}

  /* TABLES */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14.5pt;
    font-variant-numeric: tabular-nums;
    background: #FCFBF8;
  }}
  thead th {{
    text-align: left;
    font-size: 13pt;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    padding: 3.2mm 3mm;
    border-top: 0.8mm solid #111111;
    border-bottom: 0.55mm solid #111111;
    background: #EDEAE2;
    color: #111111;
  }}
  tbody td {{
    padding: 2.9mm 3mm;
    border-bottom: 0.35mm solid rgba(17, 17, 17, 0.14);
    color: #242320;
  }}
  tbody tr:last-child td {{
    border-bottom: 0.8mm solid #111111;
  }}
  tbody tr.hl td {{
    background: #F4EFEA;
    font-weight: 700;
    color: #111111;
  }}
  tbody tr.hl td.red {{
    color: #D62828;
  }}
  th.num, td.num {{
    text-align: right;
  }}
  .tbl-note {{
    font-size: 12.5pt;
    color: #5C5953;
    margin-top: 2.2mm;
    line-height: 1.3;
  }}

  /* FIGURES */
  .fig-box {{
    background: #FCFBF8;
    border: 0.45mm solid rgba(17, 17, 17, 0.2);
    padding: 3.5mm;
  }}
  .fig-box img {{
    width: 100%;
    display: block;
    height: auto;
  }}
  .fig-cap {{
    font-size: 13.5pt;
    line-height: 1.32;
    color: #3F3D38;
    margin-top: 2.5mm;
    padding-top: 2mm;
    border-top: 0.35mm solid rgba(17, 17, 17, 0.16);
  }}
  .fig-cap strong {{
    color: #D62828;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12.5pt;
    margin-right: 2mm;
  }}

  /* 2x2 RENDER PLATES */
  .plate-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5mm;
  }}
  .plate-card {{
    background: #FCFBF8;
    border: 0.45mm solid rgba(17, 17, 17, 0.2);
  }}
  .plate-card img {{
    width: 100%;
    height: 112mm;
    object-fit: cover;
    display: block;
    background: #14171D;
  }}
  .plate-card.mesh img {{
    object-fit: contain;
    background: #0F141D;
  }}
  .plate-card.contain img {{
    object-fit: contain;
    background: #F6F4EF;
    padding: 2mm;
  }}
  .plate-cap {{
    padding: 3mm 3.5mm;
    border-top: 0.4mm solid rgba(17, 17, 17, 0.16);
    font-size: 13.5pt;
    line-height: 1.3;
    color: #262522;
  }}
  .plate-cap .pcode {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12pt;
    font-weight: 700;
    color: #D62828;
    margin-right: 2mm;
  }}
  .plate-cap strong {{
    color: #111111;
  }}

  /* FINDINGS LIST */
  .findings {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5mm;
  }}
  .finding-item {{
    border-top: 0.7mm solid #111111;
    padding-top: 3mm;
  }}
  .finding-item .fnum {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 13.5pt;
    font-weight: 700;
    color: #D62828;
  }}
  .finding-item h3 {{
    font-size: 17pt;
    font-weight: 800;
    margin: 1mm 0 1.5mm 0;
    color: #111111;
  }}
  .finding-item p {{
    font-size: 14.5pt;
    line-height: 1.32;
    margin: 0;
  }}

  /* DEVICE + FLOORPLAN SPLIT */
  .device-split {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5mm;
  }}

  /* EQUATION */
  .eq-strip {{
    background: #EDEAE2;
    border-left: 1.8mm solid #D62828;
    padding: 4mm 5mm;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 16pt;
    color: #111111;
    line-height: 1.45;
  }}
  .eq-strip em {{
    font-style: italic;
  }}

  /* REFS */
  .refs {{
    font-size: 12pt;
    line-height: 1.32;
    color: #3F3D38;
    columns: 2;
    column-gap: 7mm;
  }}
  .refs div {{
    margin-bottom: 1.6mm;
    break-inside: avoid;
  }}

  /* FOOTER */
  footer {{
    border-top: 1.5mm solid #111111;
    padding-top: 5mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 15pt;
    color: #2A2926;
  }}
  footer strong {{
    color: #111111;
  }}
  footer .qr-txt {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 16pt;
    font-weight: 700;
    color: #111111;
    border: 0.6mm solid #111111;
    padding: 2.5mm 5mm;
    background: #FCFBF8;
  }}
</style>
</head>
<body>
<div class="sheet">

  <header class="masthead">
    <div class="meta-top">
      <span><span class="dot"></span>Central Asian University &middot; Computer Vision Final Project</span>
      <span>Category D: 3D Vision, Geometry &amp; Reconstruction &middot; December 2026</span>
    </div>
    <div class="title-grid">
      <div>
        <h1>PhotoPhantom</h1>
        <div class="subtitle">Single-Frame Metric Depth Priors Meet Plane-Sweep<br/>Multi-View Stereo on a Non-LiDAR Smartphone</div>
      </div>
      <div class="author-block">
        <strong>Murod Olimjonov (230782)</strong><br/>
        Group CS1 &middot; Tashkent, Uzbekistan<br/>
        Supervisor: Ibragim Atadjanov<br/>
        <div class="repo">github.com/m0vs7n3/photophantom</div>
      </div>
    </div>
  </header>

  <section class="kpi-strip">
    <div class="kpi">
      <div class="kpi-num red">5.7&times;</div>
      <div class="kpi-label">Raw Depth Reduction</div>
      <div class="kpi-sub">DA2 63.2 &rarr; MoGe-2 ViT-S 11.1 cm (Room)</div>
    </div>
    <div class="kpi">
      <div class="kpi-num">3.0 cm</div>
      <div class="kpi-label">Verified MVS Median</div>
      <div class="kpi-sub">Desk 28v (5.1 cm Room 32v, ZNCC GPU)</div>
    </div>
    <div class="kpi">
      <div class="kpi-num">3.1 cm</div>
      <div class="kpi-label">Best Fused Mesh</div>
      <div class="kpi-sub">Desk ViT-L HQ (8.1 cm Room, 3.6 cm ViT-S)</div>
    </div>
    <div class="kpi">
      <div class="kpi-num">5.0&ndash;8.3 s</div>
      <div class="kpi-label">Shipped Pipeline Time</div>
      <div class="kpi-sub">Apple M5 Mac harness, TUM RGB-D</div>
    </div>
  </section>

  <section class="pipe-band">
    <div class="section-head">
      <h2>Six-Stage On-Device Reconstruction Pipeline</h2>
      <span class="plate">FIG. 01 &middot; ARKIT + COREML + METAL</span>
    </div>
    <img class="pipe-img" src="{fig1}" alt="PhotoPhantom six-stage pipeline" />
  </section>

  <main class="main-grid">

    <!-- LEFT COLUMN -->
    <div class="col">
      <div>
        <div class="section-head">
          <h2>1. Problem &amp; Core Question</h2>
          <span class="plate">PL. 01</span>
        </div>
        <p>Standard iPhones carry no LiDAR sensor. Classical multi-view stereo (MVS) fails on untextured drywall and pure wrist rotation, while single-frame depth networks drift up to <strong>63 cm</strong> at room range and multi-view transformers (VGGT, DUSt3R, LingBot-Map) require server GPUs.</p>
        <p><strong>Question:</strong> When a mobile Neural Engine predicts metric depth per frame, how much geometry still depends on classical MVS, and where does each stage carry accuracy?</p>
        <div class="eq-strip">
          <em>ZNCC(p, d)</em> = &Sigma;<sub>q</sub> (<em>I<sub>r</sub></em>(q)&minus;&mu;<sub>r</sub>)(<em>I<sub>k</sub></em>(q&prime;)&minus;&mu;<sub>k</sub>) / (<em>N&sigma;<sub>r</sub>&sigma;<sub>k</sub></em>) &nbsp;&nbsp;|&nbsp;&nbsp;
          <em>D<sub>t+1</sub>(x)</em> = (<em>W<sub>t</sub>D<sub>t</sub></em> + <em>w<sub>k</sub>d<sub>k</sub></em>) / (<em>W<sub>t</sub></em> + <em>w<sub>k</sub></em>)
        </div>
      </div>

      <div>
        <div class="section-head">
          <h2>2. Six-Prior CoreML Shootout</h2>
          <span class="plate">FIG. 02 &middot; TBL. 01</span>
        </div>
        <div class="fig-box">
          <img src="{fig2}" alt="CoreML depth shootout chart" />
          <div class="fig-cap"><strong>FIG. 02</strong>Median absolute depth error (cm, lower is better) on identical TUM RGB-D keyframes. Solid = native metric output; hatched = GT-aligned oracle unavailable at deployment.</div>
        </div>
        <table style="margin-top:4mm;">
          <thead>
            <tr><th>CoreML Prior</th><th class="num">Size</th><th class="num">ms/fr</th><th class="num">Room</th><th class="num">Desk</th></tr>
          </thead>
          <tbody>
            <tr><td>DA2 Metric Indoor Small</td><td class="num">47 MB</td><td class="num">~50</td><td class="num">63.2 cm</td><td class="num">58.2 cm</td></tr>
            <tr><td>DA3-Small-3views (392&sup2;)</td><td class="num">72 MB</td><td class="num">91.3</td><td class="num">20.9*</td><td class="num">7.9*</td></tr>
            <tr><td>DepthPro2-S (w4, 640&times;360)</td><td class="num">51 MB</td><td class="num">27.8</td><td class="num">19.4 (8.2*)</td><td class="num">17.4 (5.0*)</td></tr>
            <tr class="hl"><td>MoGe-2 ViT-S Normal</td><td class="num">69 MB</td><td class="num">85&ndash;100</td><td class="num red">11.1 cm</td><td class="num red">8.3 cm</td></tr>
            <tr><td>MoGe-2 ViT-L Normal (ref.)</td><td class="num">738 MB</td><td class="num">&mdash;&dagger;</td><td class="num">8.5 cm</td><td class="num">8.6 cm</td></tr>
            <tr class="hl"><td>MoGe-3 ViT-L CoreML (app HQ)</td><td class="num">633 MB</td><td class="num">282&ndash;361</td><td class="num">10.2 cm</td><td class="num red">7.5 cm</td></tr>
          </tbody>
        </table>
        <p class="tbl-note">* GT-aligned oracle. &dagger; Precomputed depths. DA3 and DepthPro2-S used initial stretched inputs; MoGe-2/MoGe-3 use aspect-true black letterboxing.</p>
      </div>

      <div>
        <div class="section-head">
          <h2>3. Key Findings &amp; Early Failures</h2>
          <span class="plate">PL. 02</span>
        </div>
        <div class="findings">
          <div class="finding-item">
            <div class="fnum">01 / PRIOR</div>
            <h3>Learned Prior Sets Raw Scale</h3>
            <p>MoGe-2 ViT-S cuts raw room error <strong>5.7&times;</strong> over DA2. MoGe-3 ViT-L leads raw desk accuracy (<strong>7.5 cm</strong>) and runs post-capture in the updated app build.</p>
          </div>
          <div class="finding-item">
            <div class="fnum">02 / STEREO</div>
            <h3>ZNCC Carries Textured Detail</h3>
            <p>Metal 96-step plane sweep cuts ViT-S error <strong>2.2&times;</strong> on Room (5.1 cm) and <strong>2.8&times;</strong> on Desk (3.0 cm). Blank drywall accounts for the room fused gap (10.0 cm).</p>
          </div>
          <div class="finding-item">
            <div class="fnum">03 / BAND</div>
            <h3>Narrow Sweeps Need Good Priors</h3>
            <p>Centering [0.55, 1.75]&middot;<em>d</em><sub>0</sub> on MoGe-2 improves Room fused 14.9 &rarr; <strong>10.0 cm</strong>, but degrades weak DA2 baseline from 14.0 &rarr; <strong>18.1 cm</strong>.</p>
          </div>
          <div class="finding-item">
            <div class="fnum">04 / BUGS</div>
            <h3>Room Mode Root-Cause Fixes</h3>
            <p>Ungated 16&deg; wrist turns (baseline <em>B</em> &rarr; 0) fixed by <strong>0.24 m</strong> translation gate. CoreImage edge smearing fixed by aspect-true black letterbox.</p>
          </div>
        </div>
      </div>

      <div>
        <div class="section-head">
          <h2>4. Engine Upgrade &amp; Rejected Variants</h2>
          <span class="plate">TBL. 03</span>
        </div>
        <table>
          <thead>
            <tr><th>Modification</th><th>Measured Impact (TUM RGB-D)</th><th>Decision</th></tr>
          </thead>
          <tbody>
            <tr class="hl"><td>Letterbox + 96-step + |b|&le;0.02 + TSDF</td><td>Room fused 14.9 &rarr; 10.0 cm; 2.45&times; MVS pts</td><td>Shipped</td></tr>
            <tr><td>Horizontal-flip TTA (MoGe-2)</td><td>Room raw 11.1 &rarr; 10.1 cm at 2&times; CoreML cost</td><td>Rejected</td></tr>
            <tr><td>640&times;480 MVS grid (5&times;5 patch)</td><td>Room MVS degraded to 7.7 cm</td><td>Rejected</td></tr>
            <tr><td>Relaxed ZNCC on wide sweep</td><td>Room fused regressed to 13.0 cm</td><td>Reverted</td></tr>
            <tr><td>LFM2.5-VL-450M scene tuner</td><td>Extra download + ~3.5 s async; no gain</td><td>Removed</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="section-head">
          <h2>5. Failure Modes &amp; Open Limits</h2>
          <span class="plate">TBL. 04</span>
        </div>
        <table>
          <thead>
            <tr><th>Surface / Condition</th><th>Behavior</th><th>Status</th></tr>
          </thead>
          <tbody>
            <tr><td>Blank drywall / ceiling</td><td>Flat ZNCC curve; prior fills surface</td><td>Mitigated</td></tr>
            <tr><td>Mirrors / clear glass</td><td>Reflection shifts; wrong depth behind plane</td><td>Open</td></tr>
            <tr><td>Pure wrist rotation</td><td>Baseline <em>B</em> &rarr; 0 collapses stereo</td><td>Fixed (0.24 m)</td></tr>
            <tr><td>Multi-room ARKit drift</td><td>No pose-graph loop closure yet</td><td>Open</td></tr>
            <tr><td>iPhone 17 stage timing</td><td>Only Mac timings measured (5.0&ndash;15.0 s)</td><td>Open</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- RIGHT COLUMN -->
    <div class="col">
      <div>
        <div class="section-head">
          <h2>6. End-to-End 3D Reconstructions (TUM RGB-D)</h2>
          <span class="plate">PL. 03 &ndash; 06</span>
        </div>
        <div class="plate-grid">
          <div class="plate-card mesh">
            <img src="{room}" alt="TUM Room MoGe-2 ViT-S reconstruction" />
            <div class="plate-cap"><span class="pcode">PL.03</span><strong>Room 32v &middot; ViT-S:</strong> Raw 11.1 &rarr; MVS 5.1 &rarr; Fused 10.0 cm. 248k tris &middot; 8.3 s.</div>
          </div>
          <div class="plate-card mesh">
            <img src="{room_vitl}" alt="TUM Room MoGe-2 ViT-L HQ reconstruction" />
            <div class="plate-cap"><span class="pcode">PL.04</span><strong>Room 32v &middot; ViT-L HQ:</strong> Raw 8.5 &rarr; MVS 4.9 &rarr; Fused 8.1 cm. 247k tris.</div>
          </div>
          <div class="plate-card mesh">
            <img src="{desk}" alt="TUM Desk room mode reconstruction" />
            <div class="plate-cap"><span class="pcode">PL.05</span><strong>Desk 28v &middot; Room:</strong> Raw 8.3 &rarr; MVS 3.0 &rarr; Fused 3.6 cm (60.4% &le;5 cm). 6.4 s.</div>
          </div>
          <div class="plate-card mesh">
            <img src="{obj}" alt="TUM Desk object mode reconstruction" />
            <div class="plate-cap"><span class="pcode">PL.06</span><strong>Desk 24v &middot; Object:</strong> Raw 8.0 &rarr; MVS 3.2 &rarr; Fused 4.5 cm. 221k tris &middot; 6.4 s.</div>
          </div>
        </div>
      </div>

      <div>
        <div class="section-head">
          <h2>7. End-to-End Summary Table</h2>
          <span class="plate">TBL. 02 &middot; M5 MAC</span>
        </div>
        <table>
          <thead>
            <tr><th>Scene &middot; Prior</th><th class="num">Raw</th><th class="num">MVS</th><th class="num">Fused (&le;5cm)</th><th class="num">Area</th><th class="num">Time</th></tr>
          </thead>
          <tbody>
            <tr><td>Room 32 &middot; DA2 Baseline</td><td class="num">63.2</td><td class="num">9.0</td><td class="num">18.1 (16.8%)</td><td class="num">12.3 m&sup2;</td><td class="num">7.68 s</td></tr>
            <tr class="hl"><td>Room 32 &middot; MoGe-2 ViT-S</td><td class="num">11.1</td><td class="num">5.1</td><td class="num red">10.0 (29.3%)</td><td class="num">11.2 m&sup2;</td><td class="num">8.26 s</td></tr>
            <tr><td>Room 32 &middot; MoGe-2 ViT-L</td><td class="num">8.5</td><td class="num">4.9</td><td class="num">8.1 (33.3%)</td><td class="num">11.6 m&sup2;</td><td class="num">4.57 s&dagger;</td></tr>
            <tr><td>Room 32 &middot; MoGe-3 ViT-L</td><td class="num">10.2</td><td class="num">5.0</td><td class="num">9.7 (30.3%)</td><td class="num">11.7 m&sup2;</td><td class="num">15.04 s</td></tr>
            <tr class="hl"><td>Desk 28 &middot; MoGe-2 ViT-S</td><td class="num">8.3</td><td class="num">3.0</td><td class="num red">3.6 (60.4%)</td><td class="num">5.5 m&sup2;</td><td class="num">6.44 s</td></tr>
            <tr><td>Desk 28 &middot; MoGe-2 ViT-L</td><td class="num">8.6</td><td class="num">3.0</td><td class="num">3.1 (63.7%)</td><td class="num">5.9 m&sup2;</td><td class="num">4.19 s&dagger;</td></tr>
            <tr><td>Desk 28 &middot; MoGe-3 ViT-L</td><td class="num">7.5</td><td class="num">3.0</td><td class="num">3.3 (62.1%)</td><td class="num">5.8 m&sup2;</td><td class="num">14.44 s</td></tr>
          </tbody>
        </table>
      </div>

      <div>
        <div class="section-head">
          <h2>8. iPhone 17 Device Scan &amp; Vector CAD</h2>
          <span class="plate">PL. 07 &ndash; 08</span>
        </div>
        <div class="device-split">
          <div class="plate-card mesh">
            <img src="{phone}" alt="iPhone 17 Floor 2 capture" />
            <div class="plate-cap"><span class="pcode">PL.07</span><strong>iPhone 17 &ldquo;Floor 2&rdquo;:</strong> 15 frames &middot; 12.9 m&sup2; &middot; 153k tris &middot; 15.2 MB USDZ. MoGe-3 self-check: 110,592 valid px on device.</div>
          </div>
          <div class="plate-card contain">
            <img src="{fp}" alt="Vector CAD floorplan output" />
            <div class="plate-cap"><span class="pcode">PL.08</span><strong>CAD Floorplan:</strong> 2D Hough walls from mesh slice. Exports DXF, SVG, JSON.</div>
          </div>
        </div>
      </div>

      <div>
        <div class="section-head">
          <h2>9. Selected References</h2>
          <span class="plate">REF. 01 &ndash; 08</span>
        </div>
        <div class="refs">
          <div>[1] Sch&ouml;nberger &amp; Frahm. COLMAP. <em>CVPR</em> 2016.</div>
          <div>[2] Campos et al. ORB-SLAM3. <em>IEEE T-RO</em> 2021.</div>
          <div>[3] Newcombe et al. KinectFusion. <em>ISMAR</em> 2011.</div>
          <div>[4] Yang et al. Depth Anything V2. <em>NeurIPS</em> 2024.</div>
          <div>[5] Wang et al. MoGe-2. <em>arXiv:2507.02546</em>, 2025.</div>
          <div>[6] Kong et al. MoGe-3. <em>arXiv:2607.17967</em>, 2026.</div>
          <div>[7] Wang et al. VGGT. <em>CVPR</em> 2025.</div>
          <div>[8] Sturm et al. TUM RGB-D. <em>IROS</em> 2012.</div>
        </div>
      </div>
    </div>

  </main>

  <footer>
    <div>
      <strong>PhotoPhantom</strong> &middot; On-device SwiftUI, ARKit, CoreML, and Metal 3D Scanner &middot; All metrics verified on TUM RGB-D (Apple M5 Mac). MoGe weights CC BY-NC-SA 4.0; code MIT.
    </div>
    <div class="qr-txt">github.com/m0vs7n3/photophantom</div>
  </footer>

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
        sys.exit(f"Poster PDF failed: {r.stderr[-600:]}")
    print(f"Wrote {OUT_PDF} ({OUT_PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
