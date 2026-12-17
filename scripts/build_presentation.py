#!/usr/bin/env python3
"""Build 10-slide 16:9 Computer Vision Finals presentation (.pptx) with embedded TUM renders."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path("/Users/johan/.gemini/antigravity/scratch/weScan")
ASSETS = ROOT / "docs" / "assets"
OUT_PPTX = ROOT / "deliverables" / "PhotoPhantom_Finals_Presentation.pptx"

NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(30, 41, 59)
CYAN = RGBColor(56, 189, 248)
BLUE = RGBColor(2, 132, 199)
GREEN = RGBColor(5, 150, 105)
AMBER = RGBColor(217, 119, 6)
RED = RGBColor(225, 29, 72)
PURPLE = RGBColor(124, 58, 237)
LIGHT_BG = RGBColor(241, 245, 249)
WHITE = RGBColor(255, 255, 255)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
BORDER = RGBColor(203, 213, 225)

FONT = "Helvetica Neue"


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker, title, slide_num, dark=False):
    k_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(11.2), Inches(0.32))
    tf = k_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = kicker.upper()
    r.font.name = FONT
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = CYAN if dark else BLUE

    t_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.55), Inches(11.5), Inches(0.55))
    tf2 = t_box.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = FONT
    r2.font.size = Pt(26)
    r2.font.bold = True
    r2.font.color.rgb = WHITE if dark else TEXT_DARK

    n_box = slide.shapes.add_textbox(Inches(12.1), Inches(0.32), Inches(0.8), Inches(0.4))
    p3 = n_box.text_frame.paragraphs[0]
    p3.alignment = PP_ALIGN.RIGHT
    r3 = p3.add_run()
    r3.text = f"{slide_num}/10"
    r3.font.name = FONT
    r3.font.size = Pt(12)
    r3.font.bold = True
    r3.font.color.rgb = RGBColor(148, 163, 184) if dark else TEXT_MUTED

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.16), Inches(12.23), Inches(0.03))
    line.fill.solid()
    line.fill.fore_color.rgb = CYAN if dark else BORDER
    line.line.fill.background()


def add_card(slide, left, top, width, height, title, bullets, accent=BLUE, dark=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = SLATE if dark else WHITE
    shape.line.color.rgb = RGBColor(51, 65, 85) if dark else BORDER
    shape.line.width = Pt(1)
    shape.adjustments[0] = 0.04

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.09), Inches(height))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(16)
    r0.font.bold = True
    r0.font.color.rgb = WHITE if dark else TEXT_DARK
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(5)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.name = FONT
        r.font.size = Pt(13)
        r.font.color.rgb = RGBColor(203, 213, 225) if dark else TEXT_MUTED


def add_table_box(slide, left, top, width, height, rows, col_widths=None):
    tbl_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    table = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            table.columns[i].width = Inches(w)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = NAVY
            elif r_idx == len(rows) - 1 and "PhotoPhantom" in str(row[0]) or "MoGe-2" in str(row[0]):
                cell.fill.fore_color.rgb = RGBColor(219, 234, 254)
            else:
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else LIGHT_BG
            p = cell.text_frame.paragraphs[0]
            run = p.add_run()
            run.text = str(val)
            run.font.name = FONT
            run.font.size = Pt(12 if r_idx > 0 else 12)
            run.font.bold = (r_idx == 0 or "MoGe-2" in str(row[0]) or "PhotoPhantom" in str(row[0]))
            run.font.color.rgb = WHITE if r_idx == 0 else TEXT_DARK


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: TITLE
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    add_header(s1, "Central Asian University · Computer Vision Finals (Category D: 3D Vision)", "PhotoPhantom: On-Device Non-LiDAR 3D Reconstruction", 1, dark=True)
    sub = s1.shapes.add_textbox(Inches(0.55), Inches(1.4), Inches(7.4), Inches(2.2))
    tf = sub.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Neural Metric Depth (MoGe-2 ViT-S) + Metal GPU Plane-Sweep MVS + Real-Time VLM Scene Tuning (Liquid AI LFM2.5-VL)"
    r.font.name = FONT; r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = RGBColor(226, 232, 240)
    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    r2 = p2.add_run()
    r2.text = "Author: m0vs7n3  |  Supervisor: Ibragim Atadjanov  |  Dec 2026\nTarget Hardware: Standard iPhone 17 (No LiDAR) · < 30s Reconstruction\nGitHub: https://github.com/m0vs7n3/weScan-3D"
    r2.font.name = FONT; r2.font.size = Pt(14); r2.font.color.rgb = RGBColor(148, 163, 184)

    s1.shapes.add_picture(str(ASSETS / "room_preview.png"), Inches(8.15), Inches(1.4), width=Inches(4.65))
    kpis = [
        ("4.7× Gain", "Raw Depth: 63.2 → 13.3 cm", CYAN),
        ("3.1 cm MVS", "3.7 cm Fused Desk Mesh", GREEN),
        ("3.8 – 12.2 s", "Full Pipeline on Device", AMBER),
        ("Normal vs AI", "3-Tab Live Compare UI", PURPLE),
    ]
    for i, (kv, kl, col) in enumerate(kpis):
        add_card(s1, 0.55 + i * 3.12, 5.45, 2.95, 1.45, kv, [kl], accent=col, dark=True)

    # SLIDE 2: MOTIVATION & DUAL-SCALE SCOPE
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, LIGHT_BG)
    add_header(s2, "01 · Problem & Scope", "Why Single-Camera Phone 3D Scanning Fails Today", 2)
    add_card(s2, 0.55, 1.4, 5.9, 2.7, "The Non-LiDAR Bottleneck", [
        "Most iPhones lack LiDAR depth sensors; ARKit alone only yields sparse feature points.",
        "Pure neural monocular depth (DA2 Metric) exhibits ~58–63 cm room-scale drift.",
        "Cloud transformer MVS (VGGT, DUSt3R, LingBot-Map) requires >4 GB server GPUs."
    ], accent=RED)
    add_card(s2, 0.55, 4.3, 5.9, 2.7, "Dual-Scale Research Extension (PhantomMap)", [
        "Course Proposal Link: shared reconstruction core tested first on accessible iPhone scans.",
        "Next step: transfer to bench silicone colon phantoms under low texture & specular glare.",
        "Falsifiable hypotheses: MoGe-2 <15 cm raw, Metal MVS ≤5 cm fused, <30 s total."
    ], accent=BLUE)
    add_card(s2, 6.75, 1.4, 6.0, 5.6, "Before vs After (Why Earlier Dot Clouds Failed)", [
        "v1 Naive ARKit Point Cloud: sparse dots, no surfaces, ~20–40% drift on objects.",
        "v2 DA2 Metric Only: noisy rubbery surfaces, smeared borders in portrait capture.",
        "v3 Metal MVS + DA2: clean objects, but Room Mode still failed (63 cm error + 0.65 m baseline).",
        "v4 PhotoPhantom AI (Final): MoGe-2 ViT-S Normal (13.3 cm) + 0.24 m baseline + LiquidAITunerEngine + 3-Tab Compare.",
        "Verified end-to-end on real TUM RGB-D datasets and wirelessly on iPhone 17 (PID 22467)."
    ], accent=GREEN)

    # SLIDE 3: LITERATURE & ECOSYSTEM POSITIONING
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, LIGHT_BG)
    add_header(s3, "02 · Related Work & Ecosystem", "How Modern 3D CV Stacks Relate to PhotoPhantom", 3)
    rows3 = [
        ["Method / Tool", "Core Mechanism", "Strength", "Why Not Alone on Phone?"],
        ["COLMAP / ORB-SLAM3", "SIFT/ORB + Bundle Adj. + PatchMatch", "Gold-standard geometric accuracy", "Too slow (minutes) / GPL-3.0"],
        ["DUSt3R / VGGT [CVPR'25]", "Feed-forward Multi-View Point Transformer", "Poses + depth from uncalibrated imgs", "Needs server GPU VRAM, heavy"],
        ["LingBot-Map [ECCV'26]", "Streaming paged KV-cache context", "10,000-frame trajectories @ 20 FPS", "CUDA/FlashInfer server only"],
        ["3DGS / 2DGS / Brush / SuGaR", "Gaussian splatting + surface extraction", "Photoreal views & CAD meshes (SuGaR)", "Training stage downstream of poses"],
        ["Depth Anything V2", "Single-image ViT encoder-decoder", "Fast 47 MB CoreML on ANE", "63.2 cm scale drift in rooms"],
        ["PhotoPhantom AI (Ours)", "ARKit VIO + MoGe-2 + Metal NCC + TSDF", "3.1–5.6 cm MVS + 3.8–12.2 s on-device", "Zero cloud lock-in (<30 s)"],
    ]
    add_table_box(s3, 0.55, 1.45, 12.23, 5.5, rows3, col_widths=[2.6, 3.6, 3.1, 2.93])

    # SLIDE 4: ARCHITECTURE
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, LIGHT_BG)
    add_header(s4, "03 · System Architecture", "Six-Stage On-Device Reconstruction Pipeline", 4)
    stages = [
        ("1. ARKit 6-DoF VIO", "1920×1440 frames + camera intrinsics K + pose T_cw gated by 0.24 m motion or 38° rotation.", BLUE),
        ("2. CoreML Metric Depth", "Dual backend: DA2 Small (Normal, 47 MB) vs MoGe-2 ViT-S (AI, 69 MB) via Apple Neural Engine.", BLUE),
        ("3. Metal Plane-Sweep MVS", "Custom GPU shaders warp 5–8 neighbor frames via homographies, compute ZNCC cost volume & parabola fit.", GREEN),
        ("4. Weighted TSDF + Cubes", "Fuses multi-view MVS depths + confidence into 3D truncated signed distance grid; extracts watertight mesh.", GREEN),
        ("5. Mesh Cleanup & Atlas", "Outlier island pruning, Taubin smoothing, Manhattan planar wall snapping & perspective UV texture bake to USDZ.", AMBER),
        ("6. CAD Floorplan + A/B", "2D orthographic histogram + Hough wall fit → DXF/SVG/JSON; DualComparisonRunner compares Normal vs AI.", PURPLE),
    ]
    for idx, (st, sd, col) in enumerate(stages):
        col_i = idx % 3
        row_i = idx // 3
        add_card(s4, 0.55 + col_i * 4.15, 1.45 + row_i * 2.85, 3.92, 2.6, st, [sd], accent=col)

    # SLIDE 5: COREML DEPTH SHOOTOUT
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, LIGHT_BG)
    add_header(s5, "04 · Model Evaluation", "CoreML SOTA Depth Benchmark on Real TUM RGB-D Sequences", 5)
    rows5 = [
        ["CoreML Depth Model", "TUM Room Med.", "Room p90", "TUM Desk Med.", "Speed / Size", "Selected?"],
        ["DepthAnythingV2 Metric Small (Normal)", "63.2 cm", "—", "58.2 cm", "Baseline / 47 MB", "Normal Tab"],
        ["DA3-Small-3views (392×392 Multi-View)", "20.9 cm", "—", "7.9 cm*", "91.6 ms / 71.5 MB", "Too slow for 28v"],
        ["DepthPro2-S w4 (640×360 MLState)", "19.4 cm", "58.1 cm", "17.4 cm", "28.4 ms / 51.4 MB", "Runner-up"],
        ["MoGe-2 ViT-S Normal (512×768 FP16)", "13.3 cm", "40.0 cm", "10.3 cm", "62.3 ms / 69 MB", "WINNER (AI Tab)"],
    ]
    add_table_box(s5, 0.55, 1.45, 12.23, 3.2, rows5, col_widths=[3.4, 1.7, 1.4, 1.8, 2.2, 1.73])
    add_card(s5, 0.55, 4.95, 6.0, 2.05, "Why MoGe-2 Won", [
        "Affine-invariant pointmap + metric scale head reduces room error 4.7× (63.2 → 13.3 cm).",
        "No temporal MLState fragility or 3-view batch rigidity — cleanly scores each keyframe."
    ], accent=GREEN)
    add_card(s5, 6.75, 4.95, 6.03, 2.05, "Why MVS Still Matters After MoGe-2", [
        "MoGe-2 alone has 10–13 cm drift; GPU plane-sweep NCC refines to 3.1–5.6 cm.",
        "Combines neural priors on blank drywall with exact epipolar triangulation on texture."
    ], accent=BLUE)

    # SLIDE 6: ROOT-CAUSE ROOM MODE FIXES
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, LIGHT_BG)
    add_header(s6, "05 · Failure Analysis & Engineering", "Why Room Mode Failed on iPhone & How We Fixed It", 6)
    add_card(s6, 0.55, 1.45, 4.0, 5.5, "Bug 1 · Sparse & Zero-Baseline Keys", [
        "Old Room rule: 0.65 m translation OR any 16° pure wrist rotation.",
        "Rotating phone in place gives baseline t ≈ 0 → epipolar triangulation explodes to infinity.",
        "Fix: lowered baseline to 0.24 m, gated rotation by translation (dist ≥ 0.10 m ∧ deg ≥ minDeg ∨ deg ≥ 38°), bumped max keyframes to 28."
    ], accent=RED)
    add_card(s6, 4.7, 1.45, 4.0, 5.5, "Bug 2 · Edge-Smear in Portrait Mode", [
        "Phone scans happen in portrait, while CoreML ViTs take landscape/fixed aspect.",
        "Old CIImage clampedToExtent() stretched edge pixels horizontally into false wall stripes.",
        "Fix: replaced clamp with clean black letterboxing + 2 px inset sampling in DepthEngine.swift."
    ], accent=BLUE)
    add_card(s6, 8.85, 1.45, 3.93, 5.5, "Bug 3 · Static Hyperparameters", [
        "Fixed MVS trust fails: drywall has zero texture; tabletops have rich texture + parallax.",
        "Old MeshPostProcessor distorted walls when coarse depth was noisy.",
        "Fix: dynamic priorTrustWeight + planarSnapStrength driven by LiquidAITunerEngine."
    ], accent=GREEN)

    # SLIDE 7: LIQUID AI REAL-TIME TUNER
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, LIGHT_BG)
    add_header(s7, "06 · Real-Time VLM Tuning", "LiquidAITunerEngine: On-Device Telemetry + LFM2.5-VL-450M", 7)
    add_card(s7, 0.55, 1.45, 5.9, 5.5, "Tier 1 · Zero-Latency Vision / ARKit Telemetry (1.5 Hz)", [
        "Computes Laplacian texture variance per frame (detects blank drywall vs rich wood).",
        "Measures specular pixel ratio (glare detection) and H/V edge gradient ratio.",
        "Reads ARPlaneAnchor count and translation vs angular velocity ratio.",
        "Always running even offline with zero model download required."
    ], accent=BLUE)
    add_card(s7, 6.75, 1.45, 6.03, 5.5, "Tier 2 · Liquid AI LFM2.5-VL-450M Q4_0 (~3.5 s)", [
        "Integrated via Liquid4All LeapSDK + LeapModelDownloader in Swift.",
        "User can download/warm 4-bit quantized multimodal VLM directly inside AI-Assisted tab.",
        "Receives scaled live camera JPEG and returns compact JSON scene tuning:",
        "  • keyframeBaselineMeters (0.16–0.32 m)\n  • priorTrustWeight (0.05–0.45)\n  • planarSnapStrength (0.30–0.85)"
    ], accent=PURPLE)

    # SLIDE 8: VERIFIED RESULTS + CAD
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, LIGHT_BG)
    add_header(s8, "07 · Experimental Results", "Verified 3D Meshes & Auto-Generated CAD Floorplans (TUM RGB-D)", 8)
    imgs8 = [
        ("room_preview.png", "TUM Room (32 views)", "Raw 13.3 → MVS 5.6 → Fused 11.0 cm\n152,693 tris · 12.22 s", 0.55),
        ("desk_preview.png", "TUM Desk · Room (28 views)", "Raw 10.3 → MVS 3.1 → Fused 3.7 cm\n58.4% ≤5 cm · 3.80 s", 3.65),
        ("object_preview.png", "TUM Desk · Object (24 views)", "Raw 9.6 → MVS 3.2 → Fused 5.1 cm\n198,150 tris · 3.84 s", 6.75),
        ("room_floorplan.png", "CAD Floorplan (SVG/DXF)", "7 walls · 10.0 m² · Ortho Histogram\n+ 2D Hough Line Fit", 9.85),
    ]
    for fn, cap_t, cap_s, x in imgs8:
        s8.shapes.add_picture(str(ASSETS / fn), Inches(x), Inches(1.45), width=Inches(2.93), height=Inches(3.2))
        add_card(s8, x, 4.8, 2.93, 2.1, cap_t, [cap_s], accent=BLUE)

    # SLIDE 9: 3-TAB IPHONE APP
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, LIGHT_BG)
    add_header(s9, "08 · Mobile Implementation", "3-Tab Live iPhone 17 Application (PID 22467)", 9)
    add_card(s9, 0.55, 1.45, 3.9, 5.5, "Tab 1 · Normal Mode", [
        "Baseline DepthAnythingV2MetricIndoorSmall + Metal MVS.",
        "Fast 3.75 s reference capture on TUM Room.",
        "Optional 'Build Paired A/B' toggle stores raw_XX.jpg + keyframes.json for exact apples-to-apples re-run."
    ], accent=BLUE)
    add_card(s9, 4.7, 1.45, 3.9, 5.5, "Tab 2 · AI-Assisted Mode", [
        "Uses MoGe-2 ViT-S Normal CoreML backend.",
        "Displays live LiquidAITunerEngine HUD banner during scanning (scene label, texture, trust, snap).",
        "Includes one-tap on-device LFM2.5-VL-450M downloader."
    ], accent=PURPLE)
    add_card(s9, 8.85, 1.45, 3.93, 5.5, "Tab 3 · Compare Mode", [
        "DualComparisonRunner replays any saved scan's exact poses & JPEGs through the counterpart engine.",
        "Interactive modes: Split 3D, Normal, AI 3D, and CAD Diff.",
        "Full metrics scorecard: time, MVS coverage %, verts/tris, wall count."
    ], accent=GREEN)

    # SLIDE 10: LIMITATIONS, ROADMAP & Q&A
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, NAVY)
    add_header(s10, "09 · Honest Limits & Future Work", "Limitations, PhantomMap Roadmap & Discussion", 10, dark=True)
    add_card(s10, 0.55, 1.45, 6.0, 5.5, "Current Limitations", [
        "Specular mirrors, glass windows, and pitch-black corridors starve NCC stereo matching.",
        "Extremely slow hand movement (<10 cm baseline) triggers prior fallback.",
        "Room mesh extraction runs post-capture (3.8–12.2 s) rather than streaming mesh edits at 60 Hz."
    ], accent=RED, dark=True)
    add_card(s10, 6.78, 1.45, 6.0, 5.5, "Next Steps (Dual-Scale PhantomMap)", [
        "1. Benchmark same CoreML + Metal backend on bench silicone colon phantoms & EndoSLAM sequences.",
        "2. Add optional Gaussian Splatting export (Brush / 2DGS + SuGaR) for glossy view synthesis.",
        "3. Collect multi-room iPhone user study across glossy hallways & cluttered desks.\n\nRepo: https://github.com/m0vs7n3/weScan-3D"
    ], accent=CYAN, dark=True)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Wrote {OUT_PPTX} ({OUT_PPTX.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
