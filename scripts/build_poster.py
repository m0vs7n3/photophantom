#!/usr/bin/env python3
"""Build publication-grade A0 academic poster HTML matching CV Finals layout."""

import base64
from pathlib import Path

ROOT = Path("/Users/johan/.gemini/antigravity/scratch/weScan")
ASSETS = ROOT / "docs" / "assets"
OUT_HTML = ROOT / "deliverables" / "weScan_A0_Poster.html"


def b64_img(name: str) -> str:
    data = (ASSETS / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main() -> None:
    room_img = b64_img("room_preview.png")
    floor_img = b64_img("room_floorplan.png")
    desk_img = b64_img("desk_preview.png")
    obj_img = b64_img("object_preview.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>weScan — A0 Academic Poster</title>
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
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    background: #ECF0F5;
    color: #0F172A;
    font-size: 13.5pt;
    line-height: 1.4;
  }}
  .page {{
    width: 841mm;
    height: 1189mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: #ECF0F5;
  }}
  /* HERO BANNER */
  .hero {{
    background: linear-gradient(135deg, #09111E 0%, #132038 55%, #0E1A2E 100%);
    color: #FFFFFF;
    padding: 16mm 18mm 13mm 18mm;
    border-bottom: 2.5mm solid #0EA5E9;
  }}
  .hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12mm;
  }}
  .hero-left {{
    flex: 1.35;
  }}
  .kicker {{
    font-size: 13pt;
    font-weight: 800;
    letter-spacing: 1.5pt;
    color: #38BDF8;
    text-transform: uppercase;
    margin-bottom: 3.5mm;
  }}
  .hero-title-row {{
    display: flex;
    align-items: baseline;
    gap: 6mm;
    margin-bottom: 3.5mm;
  }}
  .hero-title {{
    font-size: 62pt;
    font-weight: 900;
    letter-spacing: -1.5pt;
    line-height: 1.0;
    color: #FFFFFF;
  }}
  .hero-sub {{
    font-size: 19.5pt;
    font-weight: 600;
    color: #E2E8F0;
    line-height: 1.25;
  }}
  .hero-meta {{
    margin-top: 3.5mm;
    font-size: 13pt;
    color: #94A3B8;
    font-weight: 500;
  }}
  .hero-meta strong {{
    color: #F8FAFC;
    font-weight: 700;
  }}
  .hero-right {{
    flex: 1.1;
    background: rgba(15, 23, 42, 0.78);
    border: 0.6mm solid rgba(56, 189, 248, 0.4);
    border-radius: 4mm;
    padding: 3.5mm;
  }}
  .hero-showcase-grid {{
    display: flex;
    gap: 3mm;
    align-items: stretch;
  }}
  .hero-img-box {{
    flex: 1.45;
    background: #020617;
    border-radius: 2.5mm;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    height: 46mm;
  }}
  .hero-img-box img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
  }}
  .hero-fp-box {{
    flex: 0.75;
    background: #FFFFFF;
    border-radius: 2.5mm;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    height: 46mm;
    padding: 1.5mm;
  }}
  .hero-fp-box img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
  }}
  .hero-showcase-cap {{
    margin-top: 2.2mm;
    font-size: 10.8pt;
    color: #CBD5E1;
    display: flex;
    justify-content: space-between;
  }}
  .hero-showcase-cap span.tag {{
    color: #38BDF8;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 4.5mm;
    margin-top: 7mm;
  }}
  .kpi-card {{
    background: rgba(255, 255, 255, 0.06);
    border: 0.4mm solid rgba(148, 163, 184, 0.28);
    border-top: 1.1mm solid #38BDF8;
    border-radius: 3mm;
    padding: 3.2mm 4mm;
  }}
  .kpi-card.green {{ border-top-color: #10B981; }}
  .kpi-card.amber {{ border-top-color: #F59E0B; }}
  .kpi-card.purple {{ border-top-color: #A855F7; }}
  .kpi-val {{
    font-size: 22pt;
    font-weight: 900;
    color: #FFFFFF;
    line-height: 1.1;
  }}
  .kpi-lbl {{
    font-size: 10.8pt;
    color: #94A3B8;
    margin-top: 1mm;
    font-weight: 600;
  }}

  /* 3-COLUMN BODY */
  .columns {{
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 10mm;
    padding: 11mm 16mm 9mm 16mm;
    align-items: start;
  }}
  .col {{
    zoom: 1.44;
    display: flex;
    flex-direction: column;
    gap: 9mm;
  }}
  .card {{
    background: #FFFFFF;
    border: 0.45mm solid #CBD5E1;
    border-radius: 4mm;
    padding: 6.5mm 7mm;
    box-shadow: 0 1.2mm 3mm rgba(15, 23, 42, 0.05);
    display: flex;
    flex-direction: column;
  }}
  .card-grow {{
    flex: none;
  }}
  .card-hd {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 0.45mm solid #E2E8F0;
    padding-bottom: 2.8mm;
    margin-bottom: 3.5mm;
  }}
  .card-title-wrap {{
    display: flex;
    align-items: center;
    gap: 2.8mm;
  }}
  .accent-bar {{
    width: 1.8mm;
    height: 6.5mm;
    border-radius: 1mm;
    background: #0284C7;
  }}
  .accent-bar.red {{ background: #E11D48; }}
  .accent-bar.green {{ background: #059669; }}
  .accent-bar.purple {{ background: #7C3AED; }}
  .accent-bar.amber {{ background: #D97706; }}
  .card-title {{
    font-size: 17.5pt;
    font-weight: 850;
    color: #0F172A;
    letter-spacing: -0.2pt;
  }}
  .pill {{
    font-size: 9.8pt;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.6pt;
    padding: 1.1mm 3mm;
    border-radius: 2mm;
    background: #E0F2FE;
    color: #0369A1;
    border: 0.35mm solid #BAE6FD;
    white-space: nowrap;
  }}
  .pill.red {{ background: #FFE4E6; color: #BE123C; border-color: #FECDD3; }}
  .pill.green {{ background: #D1FAE5; color: #047857; border-color: #A7F3D0; }}
  .pill.purple {{ background: #F3E8FF; color: #6D28D9; border-color: #DDD6FE; }}
  .pill.amber {{ background: #FEF3C7; color: #B45309; border-color: #FDE68A; }}

  p {{
    font-size: 13pt;
    color: #334155;
    margin-bottom: 3mm;
  }}
  p strong {{ color: #0F172A; }}

  /* TABLES */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.4pt;
    margin-top: 1.5mm;
  }}
  th {{
    text-align: left;
    background: #F1F5F9;
    color: #1E293B;
    font-weight: 800;
    text-transform: uppercase;
    font-size: 10.2pt;
    letter-spacing: 0.4pt;
    padding: 2.2mm 2.5mm;
    border-bottom: 0.5mm solid #94A3B8;
  }}
  td {{
    padding: 2.2mm 2.5mm;
    border-bottom: 0.35mm solid #E2E8F0;
    color: #334155;
    vertical-align: top;
  }}
  tr.ours td {{
    background: #EFF6FF;
    color: #0F172A;
    font-weight: 700;
    border-top: 0.5mm solid #38BDF8;
    border-bottom: 0.5mm solid #38BDF8;
  }}

  /* HYPOTHESES */
  .hyp-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 3.5mm;
    margin-bottom: 3.5mm;
  }}
  .hyp-box {{
    background: #F8FAFC;
    border: 0.4mm solid #CBD5E1;
    border-top: 1.2mm solid #0284C7;
    border-radius: 3mm;
    padding: 3.2mm;
  }}
  .hyp-box.green {{ border-top-color: #059669; }}
  .hyp-box.purple {{ border-top-color: #7C3AED; }}
  .hyp-num {{
    font-size: 21pt;
    font-weight: 900;
    color: #0284C7;
    line-height: 1.05;
  }}
  .hyp-box.green .hyp-num {{ color: #059669; }}
  .hyp-box.purple .hyp-num {{ color: #7C3AED; }}
  .hyp-title {{
    font-size: 11.8pt;
    font-weight: 800;
    color: #0F172A;
    margin: 1mm 0;
  }}
  .hyp-desc {{
    font-size: 10.8pt;
    color: #475569;
    line-height: 1.3;
  }}

  /* EQUATION BOX */
  .math-box {{
    background: #0F172A;
    color: #E2E8F0;
    border-radius: 3mm;
    padding: 3.5mm 4.5mm;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 11.5pt;
    display: flex;
    flex-direction: column;
    gap: 2mm;
    margin-top: 3mm;
  }}
  .math-box span.eq-hl {{
    color: #38BDF8;
    font-weight: 700;
  }}

  .metric-mini-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 3mm;
    margin-top: 3.5mm;
  }}
  .metric-mini {{
    background: #F8FAFC;
    border: 0.35mm solid #CBD5E1;
    border-radius: 2.5mm;
    padding: 2.5mm 3mm;
  }}
  .metric-mini strong {{
    display: block;
    font-size: 13pt;
    color: #0369A1;
  }}
  .metric-mini span {{
    font-size: 10.5pt;
    color: #475569;
  }}

  /* FULL-WIDTH STACKED RENDERS IN COL 2 */
  .render-stack {{
    display: flex;
    flex-direction: column;
    gap: 3.8mm;
    margin-top: 1.5mm;
  }}
  .render-row {{
    display: grid;
    grid-template-columns: 1.85fr 1fr;
    border: 0.45mm solid #CBD5E1;
    border-radius: 3mm;
    overflow: hidden;
    background: #0F172A;
    height: 72mm;
  }}
  .render-row img {{
    width: 100%;
    height: 72mm;
    object-fit: contain;
    background: #060B14;
    display: block;
  }}
  .render-cap {{
    padding: 3.2mm 3.8mm;
    background: #1E293B;
    color: #E2E8F0;
    font-size: 11pt;
    line-height: 1.35;
    display: flex;
    flex-direction: column;
    justify-content: center;
    border-left: 0.4mm solid #334155;
  }}
  .render-cap strong {{
    color: #38BDF8;
    font-size: 12.2pt;
    margin-bottom: 1.2mm;
  }}
  .render-cap .badge-ok {{
    display: inline-block;
    margin-top: 1.5mm;
    padding: 0.7mm 2mm;
    border-radius: 1.5mm;
    background: rgba(16, 185, 129, 0.2);
    color: #34D399;
    font-weight: 800;
    font-size: 10pt;
    align-self: flex-start;
  }}

  /* FIX BOXES */
  .fix-list {{
    display: flex;
    flex-direction: column;
    gap: 3.2mm;
  }}
  .fix-item {{
    display: flex;
    gap: 3.5mm;
    align-items: flex-start;
    background: #F8FAFC;
    border: 0.35mm solid #E2E8F0;
    border-left: 1.4mm solid #E11D48;
    border-radius: 2.5mm;
    padding: 3mm 3.5mm;
  }}
  .fix-item.blue {{ border-left-color: #0284C7; }}
  .fix-item.green {{ border-left-color: #059669; }}
  .fix-badge {{
    font-size: 10.5pt;
    font-weight: 900;
    color: #FFFFFF;
    background: #E11D48;
    border-radius: 2mm;
    padding: 1mm 2.3mm;
    min-width: 11mm;
    text-align: center;
  }}
  .fix-item.blue .fix-badge {{ background: #0284C7; }}
  .fix-item.green .fix-badge {{ background: #059669; }}
  .fix-txt {{
    font-size: 11.8pt;
    color: #334155;
    line-height: 1.32;
  }}
  .fix-txt strong {{ color: #0F172A; }}

  /* CAD + APP SPLIT */
  .cad-split {{
    display: grid;
    grid-template-columns: 1.05fr 1fr;
    gap: 4mm;
    align-items: center;
  }}
  .cad-img-wrap {{
    border: 0.45mm solid #CBD5E1;
    border-radius: 3mm;
    background: #FFFFFF;
    padding: 2mm;
    height: 60mm;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .cad-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
  }}
  .tab-stack {{
    display: flex;
    flex-direction: column;
    gap: 2.8mm;
  }}
  .tab-pill-card {{
    background: #F8FAFC;
    border: 0.35mm solid #CBD5E1;
    border-left: 1.2mm solid #0284C7;
    border-radius: 2.5mm;
    padding: 2.5mm 3.2mm;
    font-size: 11.3pt;
    color: #334155;
  }}
  .tab-pill-card.ai {{ border-left-color: #7C3AED; }}
  .tab-pill-card.cmp {{ border-left-color: #059669; }}
  .tab-pill-card strong {{
    color: #0F172A;
    font-size: 11.8pt;
  }}

  /* FUNNEL CARDS */
  .funnel-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 3mm;
    margin-bottom: 3.5mm;
  }}
  .funnel-box {{
    border-radius: 2.5mm;
    padding: 3mm 3.2mm;
    border: 0.45mm solid #FECACA;
    background: #FEF2F2;
  }}
  .funnel-box.blue {{
    border-color: #BFDBFE;
    background: #EFF6FF;
  }}
  .funnel-box.green {{
    border-color: #A7F3D0;
    background: #ECFDF5;
  }}
  .funnel-k {{
    font-size: 9.8pt;
    font-weight: 800;
    text-transform: uppercase;
    color: #991B1B;
  }}
  .funnel-box.blue .funnel-k {{ color: #1E40AF; }}
  .funnel-box.green .funnel-k {{ color: #065F46; }}
  .funnel-v {{
    font-size: 14.5pt;
    font-weight: 900;
    color: #DC2626;
    margin-top: 1mm;
    line-height: 1.15;
  }}
  .funnel-box.blue .funnel-v {{ color: #1D4ED8; }}
  .funnel-box.green .funnel-v {{ color: #047857; }}
  .funnel-s {{
    font-size: 10.5pt;
    color: #475569;
    margin-top: 0.8mm;
  }}

  .roadmap-box {{
    background: #F8FAFC;
    border: 0.4mm solid #CBD5E1;
    border-radius: 3mm;
    padding: 3.5mm 4mm;
    margin-bottom: 3.5mm;
  }}
  .roadmap-box h4 {{
    font-size: 11.8pt;
    font-weight: 850;
    color: #0F172A;
    margin-bottom: 1.5mm;
    text-transform: uppercase;
    letter-spacing: 0.4pt;
  }}
  .roadmap-box p {{
    font-size: 11.3pt;
    margin-bottom: 1.5mm;
  }}

  /* REFS */
  .refs {{
    font-size: 10.2pt;
    color: #475569;
    line-height: 1.35;
    columns: 2;
    column-gap: 4.5mm;
  }}
  .refs div {{
    margin-bottom: 1.8mm;
    break-inside: avoid;
  }}

  /* FOOTER */
  .footer {{
    background: #0F172A;
    color: #CBD5E1;
    padding: 5mm 18mm;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-top: 1mm solid #0EA5E9;
  }}
  .footer-left strong {{
    color: #FFFFFF;
    font-size: 13pt;
  }}
  .footer-left span {{
    display: block;
    font-size: 10.8pt;
    color: #94A3B8;
  }}
  .footer-right {{
    display: flex;
    align-items: center;
    gap: 5mm;
  }}
  .repo-badge {{
    background: #1E293B;
    border: 0.45mm solid #38BDF8;
    border-radius: 2.5mm;
    padding: 2.2mm 4.5mm;
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 12.5pt;
    font-weight: 700;
    color: #38BDF8;
  }}
</style>
</head>
<body>
<div class="page">

  <!-- HERO HEADER -->
  <header class="hero">
    <div class="hero-top">
      <div class="hero-left">
        <div class="kicker">CENTRAL ASIAN UNIVERSITY · COMPUTER VISION FINALS (CATEGORY D: 3D RECONSTRUCTION · DUAL-SCALE PROTOTYPE)</div>
        <div class="hero-title-row">
          <div class="hero-title">weScan</div>
          <div class="hero-sub">On-Device Non-LiDAR 3D Reconstruction via Neural Metric Depth,<br/>GPU Plane-Sweep MVS &amp; Real-Time VLM Scene Tuning</div>
        </div>
        <div class="hero-meta">
          <strong>Author:</strong> m0vs7n3 &nbsp;|&nbsp;
          <strong>Supervisor:</strong> Ibragim Atadjanov &nbsp;|&nbsp;
          <strong>Device:</strong> iPhone 17 (No LiDAR, ARKit + Metal + ANE) &nbsp;|&nbsp;
          <strong>Tashkent · Dec 2026</strong>
        </div>
      </div>

      <div class="hero-right">
        <div class="hero-showcase-grid">
          <div class="hero-img-box"><img src="{room_img}" alt="TUM Room Textured Mesh" /></div>
          <div class="hero-fp-box"><img src="{floor_img}" alt="CAD Floor Plan" /></div>
        </div>
        <div class="hero-showcase-cap">
          <span class="tag">Verified TUM RGB-D Room (MoGe-2 + Metal MVS)</span>
          <span>152,693 tris · 7 CAD walls · 10.0 m² · 12.2 s on-device</span>
        </div>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi-card">
        <div class="kpi-val">4.7× Lower Error</div>
        <div class="kpi-lbl">MoGe-2 vs DA2 Raw Depth (63.2 → 13.3 cm Room)</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-val">3.1 cm / 3.7 cm</div>
        <div class="kpi-lbl">MVS Verified / TSDF Fused Median Error (TUM Desk)</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-val">3.8 s – 12.2 s</div>
        <div class="kpi-lbl">End-to-End Reconstruction Time (&lt; 30 s Target)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">100% On-Device</div>
        <div class="kpi-lbl">ARKit 6-DoF + CoreML ANE + Custom Metal Shaders</div>
      </div>
      <div class="kpi-card purple">
        <div class="kpi-val">Normal · AI · Compare</div>
        <div class="kpi-lbl">Live LFM2.5-VL-450M Tuner + Paired A/B Diff App</div>
      </div>
    </div>
  </header>

  <!-- 3-COLUMN MAIN CONTENT -->
  <main class="columns">

    <!-- COLUMN 1 -->
    <section class="col">
      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar red"></div><div class="card-title">1. Motivation &amp; Research Gap</div></div>
          <span class="pill red">3D Without LiDAR</span>
        </div>
        <p>Standard mobile phones lack LiDAR depth sensors. Pure monocular networks like <strong>Depth Anything V2</strong> suffer <strong>58–63 cm metric scale drift</strong> in rooms, while cloud transformer models (<strong>VGGT / DUSt3R / LingBot-Map</strong>) demand server GPUs (&gt;4 GB VRAM) and cannot meet a <strong>&lt;30 s offline mobile budget</strong>.</p>
        <p><strong>Dual-Scale Positioning:</strong> Tested first on rooms and objects (Track B) before extending to specular silicone colon phantoms (<strong>PhantomMap</strong>, Track A), we investigate whether neural metric priors + GPU plane-sweep MVS + live VLM tuning close the gap on standard iPhone hardware.</p>
        <table>
          <thead>
            <tr><th>Pipeline</th><th>Poses</th><th>Depth Prior</th><th>Multi-View Ref.</th><th>On-Device</th></tr>
          </thead>
          <tbody>
            <tr><td>COLMAP / ORB-SLAM3</td><td>Offline SfM/VO</td><td>Sparse / None</td><td>CPU PatchMatch</td><td>No (Mins / GPL)</td></tr>
            <tr><td>Depth Anything V2</td><td>ARKit VIO</td><td>DA2 (63.2 cm)</td><td>Single-View Only</td><td>Yes (Warped)</td></tr>
            <tr><td>DUSt3R / VGGT [3,4]</td><td>Learned</td><td>Pointmap Transf.</td><td>Global Attention</td><td>No (GPU Server)</td></tr>
            <tr><td>LingBot-Map [1]</td><td>Streaming KV</td><td>Geom. Context</td><td>10k-Frame Mem.</td><td>No (CUDA Server)</td></tr>
            <tr class="ours"><td>weScan AI (Ours)</td><td>ARKit 6-DoF</td><td>MoGe-2 (13.3 cm)</td><td>Metal NCC + TSDF</td><td>Yes (3.8–12.2 s)</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar"></div><div class="card-title">2. Hypotheses &amp; Acceptance Criteria</div></div>
          <span class="pill">Falsifiable Scope</span>
        </div>
        <div class="hyp-grid">
          <div class="hyp-box">
            <div class="hyp-num">&lt;15 cm</div>
            <div class="hyp-title">H1 · Metric Prior</div>
            <div class="hyp-desc">MoGe-2 ViT-S reduces raw room depth error &gt;3× vs DA2 Metric Indoor without GT rescaling.</div>
          </div>
          <div class="hyp-box green">
            <div class="hyp-num">≤ 5 cm</div>
            <div class="hyp-title">H2 · MVS + TSDF</div>
            <div class="hyp-desc">GPU plane-sweep ZNCC rejects neural drift and locks multi-view geometry to ≤5 cm.</div>
          </div>
          <div class="hyp-box purple">
            <div class="hyp-num">&lt; 30 s</div>
            <div class="hyp-title">H3 · Live Tuner</div>
            <div class="hyp-desc">On-device Vision + LFM2.5-VL adapts baseline &amp; wall snap in real time within &lt;30 s budget.</div>
          </div>
        </div>
        <p style="margin-bottom:0;"><strong>Failure Discipline:</strong> Mirrors, clear glass, and untextured drywall degrade photometric matching. When Laplacian texture variance falls, our tuner boosts <code style="font-size:11pt;background:#F1F5F9;padding:0.4mm 1.2mm;border-radius:1mm;">priorTrustWeight</code> and triggers Manhattan planar wall snapping.</p>
      </div>

      <div class="card card-grow">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar"></div><div class="card-title">3. Six-Stage On-Device Architecture</div></div>
          <span class="pill">Metal + CoreML</span>
        </div>

        <svg viewBox="0 0 760 465" width="100%" style="display:block;margin:1mm 0;">
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#0284C7"/>
            </marker>
            <marker id="arrP" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#7C3AED"/>
            </marker>
          </defs>

          <!-- Stage 1 -->
          <rect x="6" y="12" width="232" height="100" rx="10" fill="#F8FAFC" stroke="#0284C7" stroke-width="2.5"/>
          <text x="18" y="38" font-size="13" font-weight="800" fill="#0369A1">1. ARKIT 6-DoF VIO</text>
          <text x="18" y="60" font-size="12" fill="#334155">1920×1440 RGB + Intrinsics K</text>
          <text x="18" y="79" font-size="12" fill="#334155">Metric VIO Pose T_cw @ 60 Hz</text>
          <text x="18" y="99" font-size="11.2" font-weight="700" fill="#0F172A">Gate: Δt≥0.24m | Δθ≥38°</text>

          <!-- Stage 2 -->
          <rect x="264" y="12" width="232" height="100" rx="10" fill="#EFF6FF" stroke="#2563EB" stroke-width="2.5"/>
          <text x="276" y="38" font-size="13" font-weight="800" fill="#1D4ED8">2. COREML DEPTH PRIOR</text>
          <text x="276" y="60" font-size="12" fill="#334155">Normal: DA2 Metric (47 MB)</text>
          <text x="276" y="79" font-size="12" font-weight="700" fill="#0F172A">AI: MoGe-2 ViT-S (69 MB)</text>
          <text x="276" y="99" font-size="11.2" fill="#334155">Black letterbox · 512×768 ANE</text>

          <!-- Stage 3 -->
          <rect x="522" y="12" width="232" height="100" rx="10" fill="#ECFDF5" stroke="#059669" stroke-width="2.5"/>
          <text x="534" y="38" font-size="13" font-weight="800" fill="#047857">3. METAL NCC MVS</text>
          <text x="534" y="60" font-size="12" fill="#334155">Plane-sweep ZNCC cost volume</text>
          <text x="534" y="79" font-size="12" fill="#334155">5–8 adaptive neighbor views</text>
          <text x="534" y="99" font-size="11.2" font-weight="700" fill="#047857">Sub-pixel parabola + Bilat.</text>

          <line x1="238" y1="62" x2="260" y2="62" stroke="#0284C7" stroke-width="3" marker-end="url(#arr)"/>
          <line x1="496" y1="62" x2="518" y2="62" stroke="#0284C7" stroke-width="3" marker-end="url(#arr)"/>

          <!-- Live Liquid AI Tuner Box -->
          <rect x="6" y="144" width="748" height="84" rx="10" fill="#F5F3FF" stroke="#7C3AED" stroke-width="2.5" stroke-dasharray="6,3"/>
          <text x="22" y="170" font-size="13.5" font-weight="800" fill="#6D28D9">LIVE CONTROL · LiquidAITunerEngine (1.5 Hz Vision + 3.5 s LFM2.5-VL-450M Q4_0)</text>
          <text x="22" y="193" font-size="12.2" fill="#334155">Monitors glare, wall texture variance, ARPlanes &amp; velocity → streams live JSON weights:</text>
          <text x="22" y="214" font-size="12.2" font-weight="700" fill="#4C1D95">keyframeBaselineMeters [0.16–0.32m]  ·  priorTrustWeight [0.05–0.45]  ·  planarSnapStrength [0.30–0.85]</text>

          <line x1="122" y1="144" x2="122" y2="116" stroke="#7C3AED" stroke-width="2.5" marker-end="url(#arrP)"/>
          <line x1="638" y1="144" x2="638" y2="116" stroke="#7C3AED" stroke-width="2.5" marker-end="url(#arrP)"/>

          <!-- Stage 4 -->
          <rect x="6" y="260" width="232" height="100" rx="10" fill="#F8FAFC" stroke="#0284C7" stroke-width="2.5"/>
          <text x="18" y="286" font-size="13" font-weight="800" fill="#0369A1">4. WEIGHTED TSDF</text>
          <text x="18" y="308" font-size="12" fill="#334155">3D Voxel Hash Grid (Metal)</text>
          <text x="18" y="327" font-size="12" fill="#334155">Ray-cast truncation fusion</text>
          <text x="18" y="347" font-size="11.2" font-weight="700" fill="#0F172A">Prunes isolated outlier voxels</text>

          <!-- Stage 5 -->
          <rect x="264" y="260" width="232" height="100" rx="10" fill="#FFFBEB" stroke="#D97706" stroke-width="2.5"/>
          <text x="276" y="286" font-size="13" font-weight="800" fill="#B45309">5. MESH + TEXTURE</text>
          <text x="276" y="308" font-size="12" fill="#334155">Marching Cubes + Taubin Smooth</text>
          <text x="276" y="327" font-size="12" fill="#334155">Manhattan Planar Wall Snap</text>
          <text x="276" y="347" font-size="11.2" font-weight="700" fill="#B45309">UV Texture Bake → Apple USDZ</text>

          <!-- Stage 6 -->
          <rect x="522" y="260" width="232" height="100" rx="10" fill="#F8FAFC" stroke="#0F172A" stroke-width="2.5"/>
          <text x="534" y="286" font-size="13" font-weight="800" fill="#0F172A">6. CAD FLOORPLAN</text>
          <text x="534" y="308" font-size="12" fill="#334155">Ortho Occupancy Histogram</text>
          <text x="534" y="327" font-size="12" fill="#334155">2D Hough Wall Extraction</text>
          <text x="534" y="347" font-size="11.2" font-weight="700" fill="#0369A1">Exports DXF + SVG + JSON</text>

          <line x1="638" y1="228" x2="122" y2="256" stroke="#7C3AED" stroke-width="2.5" marker-end="url(#arrP)"/>
          <line x1="238" y1="310" x2="260" y2="310" stroke="#0284C7" stroke-width="3" marker-end="url(#arr)"/>
          <line x1="496" y1="310" x2="518" y2="310" stroke="#0284C7" stroke-width="3" marker-end="url(#arr)"/>

          <!-- Bottom Compare Strip -->
          <rect x="6" y="382" width="748" height="68" rx="8" fill="#0F172A"/>
          <text x="22" y="409" font-size="13.5" font-weight="800" fill="#38BDF8">DUAL A/B EVALUATION ENGINE (DualComparisonRunner.swift)</text>
          <text x="22" y="432" font-size="12" fill="#E2E8F0">Persists identical raw_XX.jpg + keyframes.json → runs BOTH Normal &amp; AI pipelines on identical views.</text>
        </svg>

        <div class="math-box">
          <div><span class="eq-hl">Planar Homography:</span>  H_k(d) = K_j · ( R_jc − t_jc · nᵀ / d ) · K_c⁻¹</div>
          <div><span class="eq-hl">TSDF Fusion Update:</span> D_new(x) = ( W(x)·D(x) + w_k·d_k(x) ) / ( W(x) + w_k )</div>
        </div>

        <div class="metric-mini-grid">
          <div class="metric-mini"><strong>24–28 Views</strong><span>Keyframes per scan (&lt;30s)</span></div>
          <div class="metric-mini"><strong>5–8 Neighbors</strong><span>ZNCC plane-sweep pairs</span></div>
          <div class="metric-mini"><strong>DXF/OBJ/USDZ</strong><span>Native iOS &amp; CAD outputs</span></div>
        </div>
      </div>

      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar amber"></div><div class="card-title">4b. Core Swift &amp; Metal Modules</div></div>
          <span class="pill amber">Codebase Map</span>
        </div>
        <table>
          <thead><tr><th>Module</th><th>Responsibility</th></tr></thead>
          <tbody>
            <tr><td><code style="font-size:10.5pt;">DepthEngine.swift</code></td><td>Dual CoreML runner (DA2 vs MoGe-2) + clean portrait black letterbox</td></tr>
            <tr><td><code style="font-size:10.5pt;">MVSMetalEngine.swift</code></td><td>Plane-sweep ZNCC kernel + bilateral refinement + TSDF fusion</td></tr>
            <tr><td><code style="font-size:10.5pt;">LiquidAITunerEngine.swift</code></td><td>1.5 Hz Vision telemetry + LeapSDK LFM2.5-VL-450M JSON controller</td></tr>
            <tr><td><code style="font-size:10.5pt;">MeshPostProcessor.swift</code></td><td>Marching Cubes cleanup, Taubin smoothing, wall snapping, UV bake</td></tr>
            <tr><td><code style="font-size:10.5pt;">CADFloorPlanGenerator</code></td><td>Orthographic occupancy slicing &amp; Hough wall vector export (DXF/SVG)</td></tr>
            <tr><td><code style="font-size:10.5pt;">DualComparisonRunner</code></td><td>Replays identical raw JPEGs + poses for A/B Split 3D diffing</td></tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- COLUMN 2 -->
    <section class="col">
      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar green"></div><div class="card-title">4. SOTA CoreML Depth Shootout</div></div>
          <span class="pill green">MoGe-2 Wins</span>
        </div>
        <p>We compiled 4 frontier CoreML depth networks and benchmarked raw metric median error &amp; latency on Apple Silicon across <strong>TUM RGB-D Room (32 fr)</strong> and <strong>Desk (28 fr)</strong>:</p>

        <svg viewBox="0 0 700 180" width="100%" style="display:block;margin:1mm 0 2mm 0;">
          <text x="0" y="16" font-size="12" font-weight="800" fill="#0F172A">RAW METRIC MEDIAN ERROR ON TUM ROOM (LOWER IS BETTER, CM)</text>
          <text x="0" y="48" font-size="12" font-weight="700" fill="#475569">DA2 Metric Small (Normal)</text>
          <rect x="210" y="34" width="405" height="22" rx="4" fill="#EF4444"/>
          <text x="623" y="49" font-size="12" font-weight="800" fill="#B91C1C">63.2 cm</text>

          <text x="0" y="84" font-size="12" font-weight="700" fill="#475569">DA3-Small-3views (392px)</text>
          <rect x="210" y="70" width="134" height="22" rx="4" fill="#F59E0B"/>
          <text x="352" y="85" font-size="12" font-weight="800" fill="#B45309">20.9 cm (91.6 ms/fr)</text>

          <text x="0" y="120" font-size="12" font-weight="700" fill="#475569">DepthPro2-S w4 (640×360)</text>
          <rect x="210" y="106" width="124" height="22" rx="4" fill="#3B82F6"/>
          <text x="342" y="121" font-size="12" font-weight="800" fill="#1D4ED8">19.4 cm (28.4 ms/fr)</text>

          <text x="0" y="156" font-size="12" font-weight="800" fill="#047857">MoGe-2 ViT-S Normal (AI)</text>
          <rect x="210" y="142" width="85" height="22" rx="4" fill="#10B981"/>
          <text x="303" y="157" font-size="12.5" font-weight="900" fill="#047857">13.3 cm (62.3 ms/fr · 4.7× gain)</text>
        </svg>

        <table>
          <thead>
            <tr><th>Model (CoreML FP16/W4)</th><th>Room Med.</th><th>Desk Med.</th><th>Latency/fr</th><th>Bundle</th></tr>
          </thead>
          <tbody>
            <tr><td>DA2 Metric Indoor Small</td><td>63.2 cm</td><td>58.2 cm</td><td>Baseline</td><td>47 MB</td></tr>
            <tr><td>DA3-Small-3views (392)</td><td>20.9 cm</td><td>7.9 cm*</td><td>91.6 ms</td><td>71.5 MB</td></tr>
            <tr><td>DepthPro2-S w4 (640×360)</td><td>19.4 cm</td><td>17.4 cm</td><td>28.4 ms</td><td>51.4 MB</td></tr>
            <tr class="ours"><td>MoGe-2 ViT-S Normal</td><td>13.3 cm</td><td>10.3 cm</td><td>62.3 ms</td><td>69 MB</td></tr>
          </tbody>
        </table>
      </div>

      <div class="card card-grow">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar"></div><div class="card-title">5. End-to-End 3D Reconstructions (TUM RGB-D)</div></div>
          <span class="pill">Verified Meshes</span>
        </div>
        <p>Full Swift + CoreML + Metal output (right-3/4 view + top-down orthographic render) baked into perspective-textured Apple USDZ:</p>

        <div class="render-stack">
          <div class="render-row">
            <img src="{room_img}" alt="TUM Room Mesh" />
            <div class="render-cap">
              <strong>TUM Room (32 views · Room)</strong>
              Raw 13.3 cm → <strong>MVS 5.6 cm</strong><br/>
              Fused: <strong>11.0 cm</strong> (28.3% ≤5 cm)<br/>
              87,534 verts · 152,693 tris<br/>
              7 CAD walls · 10.0 m² · 29.8 MB USDZ
              <span class="badge-ok">TOTAL: 12.22 s</span>
            </div>
          </div>

          <div class="render-row">
            <img src="{desk_img}" alt="TUM Desk Room Mode" />
            <div class="render-cap">
              <strong>TUM Desk (28 views · Room)</strong>
              Raw 10.3 cm → <strong>MVS 3.1 cm</strong><br/>
              Fused: <strong>3.7 cm</strong> (58.4% ≤5 cm)<br/>
              92,094 tris · 28,883 MVS pts<br/>
              4 CAD walls · 5.6 m²
              <span class="badge-ok">TOTAL: 3.80 s</span>
            </div>
          </div>

          <div class="render-row">
            <img src="{obj_img}" alt="TUM Desk Object Mode" />
            <div class="render-cap">
              <strong>TUM Desk (24 views · Object)</strong>
              Raw 9.6 cm → <strong>MVS 3.2 cm</strong><br/>
              Fused: <strong>5.1 cm</strong> (49.3% ≤5 cm)<br/>
              198,150 tris · 50,593 MVS pts<br/>
              31.3 MB Textured USDZ
              <span class="badge-ok">TOTAL: 3.84 s</span>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar red"></div><div class="card-title">6. Root-Cause Room Mode Fixes</div></div>
          <span class="pill red">Failure Analysis</span>
        </div>
        <div class="fix-list">
          <div class="fix-item">
            <div class="fix-badge">FIX 1</div>
            <div class="fix-txt"><strong>Baseline 0.65 m → 0.24 m + Translation Gate:</strong> Pure 16° wrist twists previously triggered zero-parallax keyframes where epipolar triangulation is singular. Requiring <code style="font-size:10.5pt;">(dist ≥ 0.10m ∧ deg ≥ minDeg) ∨ deg ≥ 38°</code> + up to 28 frames restores wide stereo baselines.</div>
          </div>
          <div class="fix-item blue">
            <div class="fix-badge">FIX 2</div>
            <div class="fix-txt"><strong>Clean Black Letterbox (Zero Edge Smear):</strong> Replacing <code style="font-size:10.5pt;">clampedToExtent()</code> with black padding + 2 px inset cropping stopped portrait border streaks from hallucinating false vertical walls.</div>
          </div>
          <div class="fix-item green">
            <div class="fix-badge">FIX 3</div>
            <div class="fix-txt"><strong>Manhattan Planar Snapping:</strong> Adaptive <code style="font-size:10.5pt;">MeshPostProcessor</code> flattens noisy blank-wall triangles while preserving desk props via orthogonal residuals.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- COLUMN 3 -->
    <section class="col">
      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar purple"></div><div class="card-title">7. Liquid AI Real-Time Scene Tuner</div></div>
          <span class="pill purple">LFM2.5-VL-450M</span>
        </div>
        <p>Static MVS parameters fail when moving between blank walls and cluttered desks. <strong>LiquidAITunerEngine</strong> combines zero-latency Vision telemetry with an on-device multimodal VLM:</p>
        <table>
          <thead>
            <tr><th>Telemetry Signal</th><th>Rate</th><th>Adaptive Parameter</th><th>Triggered Behavior</th></tr>
          </thead>
          <tbody>
            <tr><td>Laplacian Texture Var.</td><td>1.5 Hz</td><td><code style="font-size:10.2pt;">priorTrustWeight</code></td><td>Raises MoGe-2 prior weight (→0.45) on drywall</td></tr>
            <tr><td>Specular Glare %</td><td>1.5 Hz</td><td><code style="font-size:10.2pt;">nccAcceptThresh</code></td><td>Tightens NCC consistency near glossy surfaces</td></tr>
            <tr><td>ARKit Plane + H/V Edge</td><td>1.5 Hz</td><td><code style="font-size:10.2pt;">planarSnapStrength</code></td><td>Boosts wall flattening for room captures</td></tr>
            <tr class="ours"><td>LFM2.5-VL-450M Q4_0</td><td>~3.5 s</td><td>All 3 + Baseline</td><td>Multimodal JPEG JSON tuning via LeapSDK</td></tr>
          </tbody>
        </table>
        <p style="margin-top:2.5mm;margin-bottom:0;"><strong>Zero-Network Graceful Fallback:</strong> Vision heuristics run unconditionally at 1.5 Hz offline; tapping <em>Download LFM2.5-VL</em> loads 4-bit weights on-device.</p>
      </div>

      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar amber"></div><div class="card-title">8. Automated CAD Floorplan &amp; 3-Tab iOS App</div></div>
          <span class="pill amber">Live PID 22467</span>
        </div>
        <div class="cad-split">
          <div>
            <div class="cad-img-wrap"><img src="{floor_img}" alt="Auto-Extracted CAD Floorplan" /></div>
            <div style="font-size:10.8pt;color:#475569;margin-top:1.8mm;text-align:center;">
              <strong>TUM Room CAD:</strong> 7 walls · 10.0 m² · DXF/SVG/JSON
            </div>
          </div>
          <div class="tab-stack">
            <div class="tab-pill-card"><strong>Tab 1 · Normal Mode</strong><br/>DA2 Metric Small + Metal MVS baseline (`3.75 s` reference). Toggle <em>Build Paired A/B</em> to save raw views.</div>
            <div class="tab-pill-card ai"><strong>Tab 2 · AI-Assisted Mode</strong><br/>MoGe-2 ViT-S Normal + live LiquidAITunerEngine HUD pill &amp; LFM2.5-VL loader.</div>
            <div class="tab-pill-card cmp"><strong>Tab 3 · Compare Mode</strong><br/>Replays identical saved frames for Split 3D, Normal, AI 3D, CAD Diff &amp; metrics scorecard.</div>
          </div>
        </div>
      </div>

      <div class="card card-grow">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar"></div><div class="card-title">9. Error Reduction Funnel, Roadmap &amp; Refs</div></div>
          <span class="pill">Summary &amp; Refs</span>
        </div>

        <div class="funnel-grid">
          <div class="funnel-box">
            <div class="funnel-k">1. DA2 Raw (Normal)</div>
            <div class="funnel-v">63.2 cm Room</div>
            <div class="funnel-s">58.2 cm TUM Desk</div>
          </div>
          <div class="funnel-box blue">
            <div class="funnel-k">2. MoGe-2 Raw (AI)</div>
            <div class="funnel-v">13.3 cm Room</div>
            <div class="funnel-s">10.3 cm Desk (4.7×)</div>
          </div>
          <div class="funnel-box green">
            <div class="funnel-k">3. Metal MVS + TSDF</div>
            <div class="funnel-v">5.6 / 3.1 cm</div>
            <div class="funnel-s">Fused: 11.0 / 3.7 cm</div>
          </div>
        </div>

        <div class="roadmap-box">
          <h4>Dual-Scale PhantomMap Roadmap &amp; Next Validation</h4>
          <p><strong>1. Silicone Colon Phantom Transfer (Track A):</strong> Stream USB benchtop endoscope captures through the exact same MoGe-2/Endo-prior + Metal MVS pipeline to quantify failure modes under mucosal glare and deformation.</p>
          <p style="margin-bottom:0;"><strong>2. Downstream Neural Splats (Track C):</strong> Export aligned `keyframes.json` poses into <strong>Brush / 2DGS + SuGaR</strong> for photorealistic view synthesis &amp; watertight CAD mesh benchmarks.</p>
        </div>

        <div class="refs">
          <div><strong>[1]</strong> Chen et al., "LingBot-Map: Geometric Context Transformer for Streaming 3D Recon.", ECCV 2026.</div>
          <div><strong>[2]</strong> Wang et al., "MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images", CVPR 2025.</div>
          <div><strong>[3]</strong> Wang et al., "VGGT: Visual Geometry Grounded Transformer", CVPR 2025 (Best Paper).</div>
          <div><strong>[4]</strong> Wang et al., "DUSt3R: Geometric 3D Vision Made Easy", CVPR 2024.</div>
          <div><strong>[5]</strong> Yang et al., "Depth Anything V2", NeurIPS 2024.</div>
          <div><strong>[6]</strong> Huang et al., "2D Gaussian Splatting for Geometrically Accurate Radiance Fields", SIGGRAPH 2024.</div>
          <div><strong>[7]</strong> Campos et al., "ORB-SLAM3: Visual, Visual-Inertial and Multi-Map SLAM", IEEE T-RO 2021.</div>
          <div><strong>[8]</strong> Ozyoruk et al., "EndoSLAM Dataset and Unsupervised Monocular VO &amp; Depth", MedIA 2021.</div>
        </div>
      </div>

      <div class="card">
        <div class="card-hd">
          <div class="card-title-wrap"><div class="accent-bar green"></div><div class="card-title">10. Ablation &amp; Verification Status</div></div>
          <span class="pill green">Protocol Verified</span>
        </div>
        <table>
          <thead><tr><th>Experiment</th><th>Control Baseline</th><th>Measured Outcome</th></tr></thead>
          <tbody>
            <tr><td><strong>MVS Off</strong> (Prior Only)</td><td>DA2 / MoGe-2 raw depth</td><td>63.2 → 13.3 cm (drift remains)</td></tr>
            <tr><td><strong>MVS On</strong> (Plane-Sweep)</td><td>ZNCC 5–8 views + TSDF</td><td>Locks geometry to <strong>3.1–5.6 cm</strong></td></tr>
            <tr><td><strong>Baseline Fix</strong> (0.65→0.24m)</td><td>Ungated 16° rotation</td><td>Eliminates wall stereo collapse</td></tr>
            <tr><td><strong>Device Deploy</strong> (iPhone 17)</td><td>Xcode Release + devicectl</td><td>Wireless live run (<strong>PID 22467</strong>)</td></tr>
          </tbody>
        </table>
      </div>
    </section>

  </main>

  <!-- FOOTER -->
  <footer class="footer">
    <div class="footer-left">
      <strong>weScan · On-Device 3D Computer Vision Finals Prototype (Non-LiDAR iPhone 17 + Metal + CoreML + LFM2.5-VL)</strong>
      <span>Central Asian University · 4th-Year Computer Vision (2026–2027) · Benchmark-verified on TUM RGB-D &amp; running wirelessly on iPhone 17 (PID 22467)</span>
    </div>
    <div class="footer-right">
      <div class="repo-badge">github.com/m0vs7n3/weScan-3D</div>
    </div>
  </footer>

</div>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
