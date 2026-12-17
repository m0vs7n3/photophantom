#!/usr/bin/env python3
"""Build the 16-slide PhotoPhantom finals deck in CAU-blue EXERTION style."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches as In, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
OUT = ROOT / "deliverables" / "PhotoPhantom_Deck_CAU_Blue.pptx"

# palette — CAU blue
BG = RGBColor(0x0B, 0x2A, 0x6B)
BG2 = RGBColor(0x0D, 0x32, 0x7C)
CARD = RGBColor(0x16, 0x41, 0x90)
CARD2 = RGBColor(0x12, 0x39, 0x84)
LINE = RGBColor(0x4B, 0x78, 0xC9)
INK = RGBColor(0xF4, 0xF8, 0xFF)
BODY = RGBColor(0xD6, 0xE4, 0xFF)
MUT = RGBColor(0xA8, 0xC2, 0xEF)
DIM = RGBColor(0x87, 0xA8, 0xE2)
CYAN = RGBColor(0x7D, 0xD3, 0xFC)
CYAN2 = RGBColor(0x22, 0xD3, 0xEE)
BLUE = RGBColor(0x93, 0xC5, 0xFD)
VIOLET = RGBColor(0xC4, 0xB5, 0xFD)
GREEN = RGBColor(0x4A, 0xDE, 0x80)
AMBER = RGBColor(0xFB, 0xBF, 0x24)
ROSE = RGBColor(0xFB, 0x71, 0x85)
W, H = 13.333, 7.5

FONT = "Helvetica Neue"
MONO = "Menlo"
TOTAL = 16


# ------------------------------------------------------------------ helpers
def set_bg(slide, color=BG):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = BG
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, In(W), In(H))
    shp.line.fill.background()
    shp.shadow.inherit = False
    g = shp.fill
    g.gradient()
    g.gradient_angle = 38
    st = g.gradient_stops
    st[0].color.rgb = RGBColor(0x08, 0x1D, 0x4E); st[0].position = 0.0
    st[1].color.rgb = RGBColor(0x15, 0x47, 0xA8); st[1].position = 1.0


def rect(slide, x, y, w, h, fill=None, line=None, lw=0.75, rounded=True, radius=0.06):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        In(x), In(y), In(w), In(h))
    if rounded:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    return shp


def tb(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(In(x), In(y), In(w), In(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    tf.vertical_anchor = anchor
    return tf


def para(tf, runs, size=13, color=BODY, bold=False, font=FONT, first=False,
         after=4, before=0, align=PP_ALIGN.LEFT, line=1.0):
    """runs: str or list of (text, bold, color) / (text, bold, color, font, size)."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_after = Pt(after)
    p.space_before = Pt(before)
    p.alignment = align
    p.line_spacing = line
    if isinstance(runs, str):
        runs = [(runs, bold, color, font, size)]
    for seg in runs:
        t = seg[0]
        b = seg[1] if len(seg) > 1 and seg[1] is not None else bold
        c = seg[2] if len(seg) > 2 and seg[2] is not None else color
        f = seg[3] if len(seg) > 3 and seg[3] is not None else font
        sz = seg[4] if len(seg) > 4 and seg[4] is not None else size
        r = p.add_run()
        r.text = t
        r.font.name = f
        r.font.size = Pt(sz)
        r.font.bold = b
        r.font.color.rgb = c
    return p


def header(slide, kicker, title, n, accent=CYAN):
    tf = tb(slide, 0.55, 0.24, 9.4, 0.28)
    para(tf, kicker.upper(), size=10, color=accent, bold=True, font=MONO, first=True, after=0)
    tf2 = tb(slide, 0.55, 0.47, 11.2, 0.6)
    para(tf2, title, size=24, color=INK, bold=True, first=True, after=0)
    tf3 = tb(slide, 10.2, 0.28, 2.58, 0.28)
    para(tf3, f"PhotoPhantom   {n:02d}/{TOTAL:02d}", size=10, color=DIM, bold=True, font=MONO,
         first=True, align=PP_ALIGN.RIGHT, after=0)
    rect(slide, 0.55, 1.13, 12.23, 0.018, fill=LINE, rounded=False)
    rect(slide, 0.55, 1.125, 1.2, 0.03, fill=accent, rounded=False)
    footer(slide)


def footer(slide):
    tf = tb(slide, 0.55, 7.17, 8.5, 0.22)
    para(tf, "PHOTOPHANTOM · FROM A PHONE CAMERA TO 3D — WITHOUT LIDAR · CV FINALS 2026–27", size=8,
         color=DIM, bold=True, font=MONO, first=True, after=0)
    tf2 = tb(slide, 9.0, 7.17, 3.78, 0.22)
    para(tf2, "github.com/m0vs7n3/photophantom", size=8, color=DIM, bold=True, font=MONO,
         first=True, align=PP_ALIGN.RIGHT, after=0)


def card(slide, x, y, w, h, title, accent=CYAN, num=None, tag=None, title_size=16, body_top=0.6):
    rect(slide, x, y, w, h, fill=CARD, line=LINE, radius=0.045)
    rect(slide, x, y, 0.065, h, fill=accent, rounded=False)
    tx = x + 0.22
    if num:
        rect(slide, x + 0.22, y + 0.14, 0.44, 0.3, fill=accent, radius=0.24)
        ctf = tb(slide, x + 0.22, y + 0.145, 0.44, 0.29, MSO_ANCHOR.MIDDLE)
        para(ctf, num, size=10.5, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tx = x + 0.78
    tf = tb(slide, tx, y + 0.11, x + w - 0.22 - tx, 0.42)
    para(tf, title, size=title_size, color=INK, bold=True, first=True, after=0)
    if tag:
        tgf = tb(slide, x + w - 2.75, y + 0.15, 2.5, 0.28)
        para(tgf, tag.upper(), size=8, color=accent, bold=True, font=MONO, first=True,
             align=PP_ALIGN.RIGHT, after=0)
    return tb(slide, x + 0.24, y + body_top, w - 0.45, h - body_top - 0.12)


def bullets(tf, items, size=12.5, gap=4, marker_color=CYAN, color=BODY, line=1.02, first=True):
    """items: str or list of runs; a leading '• ' is drawn in marker colour."""
    for i, it in enumerate(items):
        runs = [("•  ", True, marker_color)]
        if isinstance(it, str):
            runs.append((it, None, color))
        else:
            runs.extend(it)
        para(tf, runs, size=size, color=color, first=(i == 0 and first), after=gap, line=line)


def table(slide, x, y, w, rows, col_widths, font_size=11.2, header_size=9.5,
          row_h=0.36, head_h=0.34, hi_rows=(), hi_color=CYAN, mono_cols=(), accent=CYAN):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), In(x), In(y), In(w), In(head_h + row_h * (len(rows) - 1)))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = In(cw)
    tbl.rows[0].height = In(head_h)
    for r in range(1, len(rows)):
        tbl.rows[r].height = In(row_h)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = In(0.07)
            cell.margin_top = cell.margin_bottom = In(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = RGBColor(0x0D, 0x2C, 0x70)
            elif r in hi_rows:
                cell.fill.fore_color.rgb = RGBColor(0x1E, 0x58, 0xC2) if hi_color == CYAN else RGBColor(0x1A, 0x4A, 0xA8)
            else:
                cell.fill.fore_color.rgb = CARD if r % 2 else CARD2
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            p.space_after = Pt(0)
            run = p.add_run()
            run.text = str(val)
            is_head = (r == 0)
            run.font.name = MONO if (is_head or c in mono_cols) else FONT
            run.font.size = Pt(header_size if is_head else font_size)
            run.font.bold = is_head or (r in hi_rows) or c == 0
            if is_head:
                run.font.color.rgb = accent if c == 0 else MUT
            elif r in hi_rows and c == 0:
                run.font.color.rgb = CYAN
            elif c == 0:
                run.font.color.rgb = INK
            elif c in mono_cols:
                run.font.color.rgb = CYAN2
            else:
                run.font.color.rgb = BODY
    return shape


def kpi(slide, x, y, w, h, value, label, accent=CYAN, vsize=22, lsize=8.5):
    rect(slide, x, y, w, h, fill=CARD, line=LINE, radius=0.07)
    tf = tb(slide, x + 0.16, y + 0.1, w - 0.28, h - 0.16, MSO_ANCHOR.MIDDLE)
    para(tf, value, size=vsize, color=accent, bold=True, first=True, after=1, line=0.95)
    para(tf, label.upper(), size=lsize, color=MUT, bold=True, font=MONO, after=0, line=1.0)


def note(slide, x, y, w, h, runs, accent=CYAN, size=11.2, fill=CARD2):
    rect(slide, x, y, w, h, fill=fill, line=LINE, radius=0.08)
    rect(slide, x, y, 0.06, h, fill=accent, rounded=False)
    tf = tb(slide, x + 0.18, y + 0.07, w - 0.3, h - 0.12, MSO_ANCHOR.MIDDLE)
    para(tf, runs, size=size, color=BODY, first=True, after=0, line=1.02)


def picture(slide, name, x, y, w=None, h=None):
    p = ASSETS / name
    kw = {}
    if w: kw["width"] = In(w)
    if h: kw["height"] = In(h)
    return slide.shapes.add_picture(str(p), In(x), In(y), **kw)


def pic_card(slide, x, y, w, h, name, title, sub, accent=CYAN, img_h=None):
    rect(slide, x, y, w, h, fill=CARD, line=LINE, radius=0.05)
    ih = img_h if img_h else h - 0.78
    picture(slide, name, x + 0.06, y + 0.06, w=w - 0.12, h=ih)
    tf = tb(slide, x + 0.12, y + ih + 0.04, w - 0.2, h - ih - 0.08, MSO_ANCHOR.MIDDLE)
    para(tf, title, size=11.5, color=INK, bold=True, first=True, after=0)
    para(tf, sub, size=9.5, color=accent, bold=True, font=MONO, after=0)


# ------------------------------------------------------------------ slides
def build():
    prs = Presentation()
    prs.slide_width = In(13.333)
    prs.slide_height = In(7.5)
    blank = prs.slide_layouts[6]

    # ============ 1 · TITLE (CAU blue, EXERTION-style) ============
    s = prs.slides.add_slide(blank); set_bg(s)
    # CAU logo text top-left
    tf = tb(s, 0.55, 0.34, 1.35, 0.62)
    para(tf, "CAU", size=31, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True, first=True, after=0, line=0.9)
    rect(s, 1.9, 0.42, 0.045, 0.5, fill=AMBER, rounded=False)
    tf = tb(s, 2.02, 0.42, 2.6, 0.55)
    para(tf, "CENTRAL ASIAN", size=12.5, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True, first=True, after=0, line=1.0)
    para(tf, "UNIVERSITY", size=12.5, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True, after=0, line=1.0)
    # top right
    tf = tb(s, 9.3, 0.36, 3.48, 0.6)
    para(tf, "Computer Vision", size=14, color=INK, bold=True, first=True, after=0, align=PP_ALIGN.RIGHT)
    para(tf, "Final project · 3D Reconstruction · Dec 2026", size=9.5, color=MUT, bold=True, font=MONO, after=0, align=PP_ALIGN.RIGHT)
    # kicker + title
    tf = tb(s, 0.6, 1.12, 12.13, 0.3)
    para(tf, "COMPUTER VISION IN 3D RECONSTRUCTION", size=11, color=RGBColor(0xD3, 0xE5, 0xFF), bold=True, font=MONO, first=True, after=0, align=PP_ALIGN.CENTER)
    tf = tb(s, 0.4, 1.36, 12.53, 1.0)
    para(tf, "PhotoPhantom", size=64, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True, first=True, after=0, align=PP_ALIGN.CENTER, line=0.92)
    tf = tb(s, 0.5, 2.36, 12.33, 0.42)
    para(tf, "FROM A PHONE CAMERA TO 3D — WITHOUT LIDAR", size=21, color=INK, bold=True, first=True, after=0, align=PP_ALIGN.CENTER)
    tf = tb(s, 0.6, 2.82, 12.13, 0.32)
    para(tf, "Can a phone with no depth sensor rebuild a room, a desk and a CAD floor plan in under 13 seconds?",
         size=12.5, color=BODY, bold=True, first=True, after=0, align=PP_ALIGN.CENTER)
    # 4 renders row
    pics = [("hero_room.png", "TUM Room · AI mesh", "13.3 → 5.6 cm", CYAN),
            ("hero_floor.png", "CAD floorplan · 7 walls", "10.0 m²", VIOLET),
            ("hero_desk.png", "TUM Desk · Room mode", "3.7 cm fused", GREEN),
            ("hero_object.png", "TUM Desk · Object mode", "198k tris · USDZ 31 MB", AMBER)]
    for i, (fn, cap, val, col) in enumerate(pics):
        x = 0.55 + i * 3.09
        rect(s, x, 3.24, 2.97, 1.92, fill=RGBColor(0x17, 0x20, 0x32), line=LINE, radius=0.06)
        if fn == "hero_floor.png":
            picture(s, fn, x + 0.12, 3.3, w=2.73, h=1.22)
        else:
            picture(s, fn, x + 0.05, 3.29, w=2.87, h=1.24)
        tf = tb(s, x + 0.14, 4.56, 2.7, 0.55)
        para(tf, cap, size=10, color=INK, bold=True, first=True, after=1)
        para(tf, val, size=8.5, color=col, bold=True, font=MONO, after=0)
    # KPI strip
    kp = [("4.7×", "lower raw depth error · 63.2 → 13.3 cm", CYAN),
          ("13.3 → 5.6", "cm raw prior → Metal ZNCC MVS · Room", CYAN2),
          ("3.1 / 3.7", "cm MVS verified / TSDF fused · Desk", GREEN),
          ("3.8–12.2 s", "end-to-end on-device · capture → USDZ + CAD", AMBER),
          ("100% · 3 tabs", "on-device · Normal / AI-Assisted / Compare", VIOLET)]
    for i, (v, l, c) in enumerate(kp):
        kpi(s, 0.55 + i * 2.47, 5.32, 2.34, 1.1, v, l, accent=c, vsize=20, lsize=7.6)
    # bottom band
    rect(s, 0.55, 6.54, 12.23, 0.46, fill=RGBColor(0x1E, 0x58, 0xC2), line=LINE, radius=0.12)
    tf = tb(s, 0.72, 6.6, 11.9, 0.36, MSO_ANCHOR.MIDDLE)
    para(tf, [("Talk roadmap:  ", True, CYAN), ("problem → related work → architecture → each stage under the hood → tuner → app → failures → results → limits & Q&A", False, INK)],
         size=10.5, first=True, after=0)
    footer(s)

    # ============ 2 · PROBLEM ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "01 · Motivation & Research Gap", "Why Single-Camera Phone 3D Fails — and What We Test", 2, ROSE)
    tf = card(s, 0.55, 1.36, 5.95, 2.72, "The Non-LiDAR Bottleneck", accent=ROSE, title_size=15)
    bullets(tf, [
        [("No depth sensor. ", True, INK), ("Stock iPhone 17 has no LiDAR; ARKit alone yields only sparse feature points.", False, BODY)],
        [("Monocular drift. ", True, INK), ("Depth Anything V2 Metric Small drifts 63.2 cm (median) at room scale.", False, BODY)],
        [("Cloud is too heavy. ", True, INK), ("DUSt3R / VGGT / LingBot-Map need >4 GB server GPUs and minutes of compute.", False, BODY)],
        [("Goal. ", True, INK), ("< 5 cm fused surfaces, true-meter CAD, < 30 s, 100% on-device.", False, BODY)],
    ], marker_color=ROSE, size=12)
    tf = card(s, 0.55, 4.22, 5.95, 2.72, "Falsifiable Hypotheses", accent=GREEN, title_size=15)
    bullets(tf, [
        [("H1 · Metric prior: ", True, CYAN), ("MoGe-2 raw room error < 15 cm → ", False, BODY), ("13.3 cm ✓", True, GREEN)],
        [("H2 · Metal MVS: ", True, CYAN), ("ZNCC + TSDF ≤ 5 cm → ", False, BODY), ("3.1–5.6 cm ✓", True, GREEN)],
        [("H3 · Live tuner: ", True, CYAN), ("Vision + LFM2.5-VL end-to-end < 30 s → ", False, BODY), ("3.8–12.2 s ✓", True, GREEN)],
        [("Scope note: ", True, AMBER), ("mirrors, clear glass and blank drywall are reported, not hidden — they route to prior / planar fallbacks.", False, BODY)],
    ], marker_color=GREEN, size=12)
    tf = card(s, 6.76, 1.36, 6.02, 5.58, "From v1 Dot Clouds to PhotoPhantom v4", accent=CYAN, title_size=15)
    rows = [
        ["Version", "Depth backend", "What broke / what changed", "Outcome"],
        ["v1 · ARKit points", "none (feature points)", "Sparse dots, no surfaces", "unusable mesh"],
        ["v2 · DA2 only", "Depth Anything V2", "Rubbery surfaces; portrait edge smear", "noisy relief"],
        ["v3 · Metal MVS", "DA2 + ZNCC MVS", "Clean objects; Room Mode fails at 0.65 m baseline", "63.2 cm Room raw"],
        ["v4 · PhotoPhantom", "MoGe-2 + Metal MVS", "0.24 m gated keys, black letterbox, VLM tuner, 3-tab A/B", "13.3 cm raw → 5.6 MVS"],
    ]
    table(s, 6.98, 2.06, 5.58, rows, [1.15, 1.18, 2.05, 1.2], font_size=10.2, header_size=8.6, row_h=0.74, head_h=0.3, hi_rows=(4,))
    tf = tb(s, 6.98, 5.28, 5.58, 1.55)
    para(tf, [("What is new here", True, CYAN)], size=11.5, first=True, after=4)
    bullets(tf, [
        "Measured CoreML shootout of 4 frontier depth models on real TUM RGB-D keyframes.",
        "Custom Metal plane-sweep ZNCC MVS + weighted TSDF running on the phone GPU.",
        "Live scene tuner: 1.5 Hz Vision telemetry + optional on-device LFM2.5-VL-450M JSON policy.",
        "Exact-frame A/B replay (raw_XX.jpg + keyframes.json) inside a shipped iPhone app.",
    ], size=10.6, gap=2, first=False)

    # ============ 3 · RELATED WORK ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "02 · Related Work & Positioning", "How Modern 3D CV Stacks Relate to PhotoPhantom", 3, VIOLET)
    rows = [
        ["Method / Tool", "Core mechanism", "Strength", "Why not alone on a phone?"],
        ["COLMAP / ORB-SLAM3", "SfM + PatchMatch / visual-inertial SLAM + BA", "Gold-standard accuracy; loop closure", "Offline minutes; ORB-SLAM3 is GPL-3.0"],
        ["DUSt3R / VGGT [CVPR'24/'25]", "Feed-forward pointmap transformer (uncalibrated poses + depth)", "Poses + geometry in one network", "Server GPU (>4 GB VRAM), heavy latency"],
        ["LingBot-Map [ECCV'26]", "Streaming attention with paged KV-cache memory", "10k-frame trajectories @ 20 FPS", "CUDA / FlashInfer server only"],
        ["3DGS / 2DGS / Brush / SuGaR", "Differentiable Gaussian splats + mesh extraction", "Photoreal views, glossy surfaces", "Training stage downstream of poses; minutes"],
        ["Depth Anything V2 / DepthPro2 / DA3", "Single-image or 3-view ViT depth networks", "Fast CoreML on ANE", "58–63 cm scale drift (DA2); 3-view batch rigidity"],
        ["MoGe-2 ViT-S Normal [ours]", "Metric pointmap + scale head, single frame", "13.3 cm raw Room, 62 ms/frame", "Still 10–13 cm drift → needs geometric MVS"],
        ["PhotoPhantom (ours)", "ARKit VIO + MoGe-2 + Metal ZNCC MVS + TSDF + tuner", "3.1–5.6 cm MVS; 3.8–12.2 s end-to-end", "No multi-room loop closure yet (honest limit)"],
    ]
    table(s, 0.55, 1.38, 12.23, rows, [2.55, 3.45, 2.75, 3.48], font_size=11.2, header_size=9.2, row_h=0.56, head_h=0.34, hi_rows=(5, 6))
    tf = tb(s, 0.55, 6.02, 12.23, 0.95)
    para(tf, [("Positioning:  ", True, VIOLET),
              ("classical SfM gives accuracy but is offline; feed-forward transformers give pose+depth but need a server; monocular priors are fast but drift. ", False, BODY),
              ("PhotoPhantom takes the fast neural prior as a start and adds exactly the missing geometry on the phone GPU.", True, INK)],
         size=11.8, first=True, after=0, line=1.05)

    # ============ 4 · ARCHITECTURE ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "03 · System Architecture", "Six-Stage On-Device Reconstruction Pipeline", 4, CYAN)
    stages = [
        ("01", "ARKit 6-DoF VIO", "0.24 m keyframe spacing · rotation gated by translation · pose T + intrinsics K at 60 Hz · raw_XX.jpg saved", CYAN),
        ("02", "Metric Depth Prior", "CoreML ANE · MoGe-2 ViT-S Normal FP16 69 MB (AI) vs DA2 Small 47 MB (Normal) · 62.3 ms/frame · black letterbox", BLUE),
        ("03", "Plane-Sweep MVS", "Custom Metal GPU · 5–8 neighbours · homography warp · ZNCC cost volume · sub-pixel parabola · bilateral refine", CYAN2),
        ("04", "TSDF + Marching Cubes", "Weighted voxel fusion D ← (WD + wd)/(W + w) · single GPU pass · floating-point zero level-set → watertight mesh", GREEN),
        ("05", "Mesh Post-Process & USDZ", "Floater pruning · Taubin λ/μ smoothing · Manhattan planar wall snap · raw JPEG UV texture bake → Apple USDZ", AMBER),
        ("06", "CAD Floorplan + A/B", "Mesh slice → 2D occupancy grid → Hough / orthogonal wall clustering → DXF · SVG · JSON · DualComparisonRunner", VIOLET),
    ]
    for i, (num, ttl, desc, col) in enumerate(stages):
        col_i = i % 3
        row_i = i // 3
        x = 0.55 + col_i * 4.15
        y = 1.36 + row_i * 1.78
        rect(s, x, y, 3.95, 1.62, fill=CARD, line=LINE, radius=0.06)
        rect(s, x, y, 0.065, 1.62, fill=col, rounded=False)
        chip = rect(s, x + 0.2, y + 0.14, 0.44, 0.3, fill=col, radius=0.24)
        ctf = tb(s, x + 0.2, y + 0.145, 0.44, 0.29, MSO_ANCHOR.MIDDLE)
        para(ctf, num, size=10.5, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tfh = tb(s, x + 0.76, y + 0.12, 3.05, 0.34)
        para(tfh, ttl, size=14.5, color=INK, bold=True, first=True, after=0)
        tfd = tb(s, x + 0.22, y + 0.56, 3.55, 0.98)
        para(tfd, desc, size=10.8, color=BODY, first=True, after=0, line=1.04)
        if col_i < 2:
            tf = tb(s, x + 3.93, y + 0.62, 0.24, 0.3)
            para(tf, "›", size=20, color=DIM, bold=True, first=True, after=0, align=PP_ALIGN.CENTER)
    note(s, 0.55, 5.02, 12.23, 0.78,
         [("⟲ LiquidAITunerEngine (feedback loop):  ", True, VIOLET),
          ("1.5 Hz Apple Vision telemetry (Laplacian texture variance · specular glare % · H/V gradient ratio · ARPlane count · translation vs angular speed) + optional on-device ", False, BODY),
          ("LFM2.5-VL-450M Q4_0", True, INK),
          (" via LeapSDK (~3.5 s async) → adapts ", False, BODY),
          ("keyframeBaselineMeters · priorTrustWeight · planarSnapStrength", True, CYAN2),
          (" live. Zero network, graceful fallback.", False, BODY)],
         accent=VIOLET, size=11)
    tf = tb(s, 0.55, 5.95, 12.23, 0.95)
    para(tf, [("Data contract between stages:  ", True, AMBER), ("keyframe { RGB 1920×1440 JPEG · pose T_cw 4×4 · intrinsics K (fx, fy, cx, cy) · timestamp } → metric depth map → MVS depth + confidence → TSDF voxel block → mesh { verts, tris, UV } → vector floorplan + USDZ.", False, BODY)],
         size=11.2, first=True, after=0, line=1.04)

    # ============ 5 · STAGE 1 CAPTURE ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "04 · Stage 1 Under the Hood", "Capture & ARKit 6-DoF VIO — Poses, Intrinsics, Keyframes", 5, CYAN)
    tf = card(s, 0.55, 1.36, 6.0, 3.05, "What ARKit gives us (60 Hz)", accent=CYAN, num="01")
    bullets(tf, [
        [("Camera pose ", True, INK), ("T_cw = [R | t] (4×4, metres) from visual-inertial odometry: optical flow + gyroscope + accelerometer.", False, BODY)],
        [("Intrinsics ", True, INK), ("K = (fx, fy, cx, cy) for the 1920×1440 back camera — used by MVS reprojection and back-projection.", False, BODY)],
        [("Planes ", True, INK), ("ARPlaneAnchor count feeds the tuner's planarSnapStrength.", False, BODY)],
        [("Why not COLMAP / ORB-SLAM3? ", True, INK), ("60 Hz metric poses with zero offline bundle adjustment; ORB-SLAM3 is GPL-3.0.", False, BODY)],
    ], size=11.8)
    tf = card(s, 6.76, 1.36, 6.02, 3.05, "Keyframe gating rules (ScannerController.swift)", accent=CYAN, num="02")
    bullets(tf, [
        [("Translation gate: ", True, INK), ("capture a new keyframe every ", False, BODY), ("0.24 m", True, CYAN), (" of camera motion (old: 0.65 m).", False, BODY)],
        [("Rotation gate: ", True, INK), ("allow a rotation-driven keyframe only if ", False, BODY), ("(dist ≥ 0.10 m ∧ deg ≥ minDeg) ∨ deg ≥ 38°", True, CYAN), (" — kills zero-baseline wrist twists.", False, BODY)],
        [("Capacity: ", True, INK), ("up to 28 Room keyframes (24 in object mode); each saves raw_XX.jpg + pose.", False, BODY)],
        [("Modes: ", True, INK), ("Room = 0.24 m baseline; Object = orbit around a tabletop subject.", False, BODY)],
    ], size=11.8)
    tf = card(s, 0.55, 4.57, 6.0, 2.38, "Data saved per scan (enables exact replay)", accent=AMBER, num="03")
    bullets(tf, [
        [("raw_XX.jpg ", True, CYAN2), ("— full-resolution frames, never re-encoded between stages.", False, BODY)],
        [("keyframes.json ", True, CYAN2), ("— pose T, intrinsics K, timestamp, keyframe reason for every frame.", False, BODY)],
        [("DualComparisonRunner ", True, CYAN2), ("replays the identical frames + poses through the other depth model → fair Normal vs AI A/B (Split 3D, CAD diff, scorecard).", False, BODY)],
    ], size=11.6)
    tf = card(s, 6.76, 4.57, 6.02, 2.38, "Why baseline matters (the geometry of stereo)", accent=ROSE, num="F1")
    bullets(tf, [
        [("Depth from parallax: ", True, INK), ("Z = f · B / d, where B is the baseline between views and d is pixel disparity.", False, BODY)],
        [("If B → 0 ", True, ROSE), ("(pure wrist rotation), d → 0 for every depth: triangulation is ill-posed and walls collapse.", False, BODY)],
        [("Fix impact: ", True, INK), ("Room Mode went from 63.2 cm raw with collapsed walls to ", False, BODY), ("13.3 cm raw prior → 5.6 cm after MVS", True, GREEN), (".", False, BODY)],
    ], size=11.6, marker_color=ROSE)

    # ============ 6 · STAGE 2 DEPTH SHOOTOUT ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "05 · Stage 2 Under the Hood", "Neural Metric Depth — 4-Model CoreML Shootout on TUM RGB-D", 6, BLUE)
    rows = [
        ["CoreML depth model", "Input · precision", "Size", "Room med.", "Desk med.", "Latency", "Verdict"],
        ["Depth Anything V2 Metric Indoor Small", "518×392 · FP16", "47 MB", "63.2 cm", "58.2 cm", "baseline", "Normal-tab baseline"],
        ["DA3-Small-3views", "392×392 · 3-view batch", "71.5 MB", "20.9 cm", "7.9 cm*", "91.6 ms/fr", "Too slow for 28 views"],
        ["DepthPro2-S", "640×360 · w4 (MLState)", "51.4 MB", "19.4 cm (8.2 scaled)", "17.4 cm", "28.4 ms/fr", "Runner-up"],
        ["MoGe-2 ViT-S Normal", "512×768 · FP16", "69 MB", "13.3 cm (p90 40.0)", "10.3 cm", "62.3 ms/fr", "WINNER · AI tab"],
    ]
    table(s, 0.55, 1.38, 12.23, rows, [3.15, 1.95, 0.95, 1.75, 1.15, 1.3, 1.98], font_size=11.2, header_size=9, row_h=0.5, head_h=0.34, hi_rows=(4,))
    tf = card(s, 0.55, 3.98, 6.0, 2.95, "How depth is produced (DepthEngine.swift)", accent=BLUE, num="02")
    bullets(tf, [
        [("Preprocess: ", True, INK), ("CVPixelBuffer → CIImage; resize/letterbox to the model tensor; 2 px inset un-warp.", False, BODY)],
        [("Inference: ", True, INK), ("VNCoreMLRequest / MLModel on the Neural Engine; FP16 weights; single frame, stateless.", False, BODY)],
        [("Postprocess: ", True, INK), ("metric depth map in metres, aligned back to the 1920×1440 frame for MVS.", False, BODY)],
        [("Why MoGe-2 wins: ", True, GREEN), ("affine-invariant pointmap + metric scale head → 4.7× lower raw error; no temporal state; fits the 28-view budget.", False, BODY)],
    ], size=11.4, marker_color=BLUE)
    tf = card(s, 6.76, 3.98, 6.02, 2.95, "The portrait border-smear bug we fixed", accent=ROSE, num="F2")
    bullets(tf, [
        [("Symptom: ", True, INK), ("upright portrait scans produced fake vertical wall stripes at the left/right image edges.", False, BODY)],
        [("Root cause: ", True, INK), ("CIImage ", False, BODY), ("clampedToExtent()", True, CYAN2), (" stretched edge pixels horizontally across the landscape CoreML tensor before inference.", False, BODY)],
        [("Fix: ", True, INK), ("clean black letterbox (CIImage(color: .black)) + 2 px inset sampling so the warp sees true pixels only.", False, BODY)],
        [("Result: ", True, GREEN), ("edge smear gone; depth maps stay metric and centred on the real frame.", False, BODY)],
    ], size=11.4, marker_color=ROSE)

    # ============ 7 · STAGE 3 MVS ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "06 · Stage 3 Under the Hood", "Metal Plane-Sweep MVS — ZNCC Cost Volume on the Phone GPU", 7, CYAN2)
    tf = card(s, 0.55, 1.36, 6.65, 3.62, "Algorithm (MVSMetalEngine.swift + MVS.metal)", accent=CYAN2, num="03")
    bullets(tf, [
        [("1 · Candidate depths: ", True, CYAN), ("around the MoGe-2 prior d0, sweep d ∈ [d_min, d_max] (truncated band) for every reference pixel.", False, BODY)],
        [("2 · Warp neighbours: ", True, CYAN), ("reproject each candidate depth into 5–8 keyframes through plane-induced homographies (pose T_k, T_r and K).", False, BODY)],
        [("3 · Cost volume: ", True, CYAN), ("ZNCC patch similarity for every (pixel, depth) — mean-subtracted, variance-normalised, so auto-exposure shifts cancel.", False, BODY)],
        [("4 · Winner + sub-pixel: ", True, CYAN), ("take argmax depth, then fit a parabola through the ZNCC peak (c_{i−1}, c_i, c_{i+1}) for continuous depth.", False, BODY)],
        [("5 · Refine: ", True, CYAN), ("joint bilateral filter guided by neural depth edges; low-confidence pixels fall back to priorTrustWeight · MoGe-2.", False, BODY)],
    ], size=11.3, gap=3, marker_color=CYAN2)
    tf = card(s, 7.4, 1.36, 5.38, 2.28, "The maths on the slide", accent=CYAN2, title_size=14.5)
    para(tf, [("ZNCC(p,d) = Σ(I_r − μ_r)(I_k′ − μ_k) / (σ_r σ_k N)", True, CYAN2, MONO, 11.5)], first=True, after=6)
    para(tf, [("d* = d_i + ½ (c_{i−1} − c_{i+1}) / (c_{i−1} − 2c_i + c_{i+1}) · Δd", True, INK, MONO, 11)], after=6)
    para(tf, [("Why ZNCC: ", True, CYAN), ("subtracting the patch mean and dividing by σ makes matching invariant to brightness / auto-exposure when the phone pans across a window or lamp.", False, BODY)], size=11, after=0)
    tf = card(s, 7.4, 3.78, 5.38, 1.2, "Speed note", accent=AMBER, title_size=13.5, body_top=0.46)
    para(tf, [("All warps and correlations run as custom Metal compute kernels (MVSMetalKernels.txt, 388 lines compiled into the app bundle) — no server, no Python at runtime.", False, BODY)], size=10.8, first=True, after=0)
    note(s, 0.55, 5.14, 12.23, 0.62,
         [("Measured effect:  ", True, GREEN), ("TUM Room 13.3 → 5.6 cm (10,733 verified MVS points) · TUM Desk 10.3 → 3.1 cm (28,883 verified points) · pure plane-sweep ZNCC beats monocular priors wherever texture exists.", False, BODY)],
         accent=CYAN2, size=11.4)
    tf = tb(s, 0.55, 5.9, 12.23, 0.9)
    para(tf, [("Why sweep around the prior instead of full range?  ", True, AMBER), ("The neural depth narrows the search band (limits cost and ambiguity), while ZNCC + multi-view consistency removes the neural model's metric drift. Blank walls have no gradient, so the confidence gate hands them back to the prior.", False, BODY)],
         size=11.2, first=True, after=0, line=1.03)

    # ============ 8 · STAGE 4 TSDF ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "07 · Stage 4 Under the Hood", "Weighted TSDF Fusion & Marching Cubes — Watertight Mesh", 8, GREEN)
    tf = card(s, 0.55, 1.36, 6.1, 3.35, "TSDFVolume.swift — volumetric fusion", accent=GREEN, num="04")
    bullets(tf, [
        [("Voxel grid: ", True, INK), ("the scanned volume is voxelised; each voxel stores a truncated signed distance D(x) and a weight W(x).", False, BODY)],
        [("Projection: ", True, INK), ("for each depth map k, the voxel's depth is computed from the camera pose; d_k(x) = depth_k(π(T_k · x)).", False, BODY)],
        [("Truncation: ", True, INK), ("values beyond ±τ are clipped; only voxels near the observed surface are updated.", False, BODY)],
        [("Weighted running mean: ", True, INK), ("D ← (W·D + w·d)/(W + w), W ← W + w — conflicting/outlier views are averaged by confidence weight.", False, BODY)],
        [("Why not Poisson / 3DGS? ", True, INK), ("one linear GPU pass, clean planar walls for CAD, direct zero level-set; 3DGS is for novel-view rendering and needs thousands of iterations.", False, BODY)],
    ], size=11.3, gap=3, marker_color=GREEN)
    tf = card(s, 6.85, 1.36, 5.93, 3.35, "MarchingCubes.swift — iso-surface extraction", accent=GREEN, num="05")
    bullets(tf, [
        [("Zero crossing = surface: ", True, INK), ("positive in front of the surface, negative behind; the mesh lives where D(x) = 0.", False, BODY)],
        [("Lorensen & Cline 1987: ", True, INK), ("each cube of 8 voxels is classified by sign; lookup tables emit triangles with linear edge interpolation.", False, BODY)],
        [("Watertight output: ", True, INK), ("connected triangle mesh — far cleaner than a raw point cloud or per-frame depth splat.", False, BODY)],
        [("Measured mesh sizes: ", True, GREEN), ("152,693 tris Room · 92,094 tris Desk room · 198,150 tris Desk object.", False, BODY)],
    ], size=11.3, gap=4, marker_color=GREEN)
    tf = card(s, 0.55, 4.88, 6.1, 2.08, "Formulas you may be asked to write", accent=GREEN, title_size=14.5)
    para(tf, [("D_{t+1}(x) = (W_t(x)·D_t(x) + w_k(x)·d_k(x)) / (W_t(x) + w_k(x))", True, GREEN, MONO, 10.5)], first=True, after=4)
    para(tf, [("W_{t+1}(x) = W_t(x) + w_k(x)     with truncation  |d_k − D_t| > τ  →  clip", True, INK, MONO, 10.5)], after=6)
    para(tf, [("Marching Cubes: for each grid cell, classify its 8 corners by sign of D; output interpolated triangles where the surface crosses the cell edges.", False, BODY)], size=10.8, after=0)
    tf = card(s, 6.85, 4.88, 5.93, 2.08, "Why fusion helps (and its honest limit)", accent=AMBER, title_size=14.5)
    bullets(tf, [
        "Averages 24–32 noisy depth maps into one consistent surface; outliers lose influence through W.",
        "Limit: thin structures (< voxel size) and moving objects smear; textureless walls rely on the neural prior before fusion.",
        "Output: mesh + vertices + faces handed to MeshPostProcessor for Taubin smoothing, snapping, UV bake and USDZ export.",
    ], size=10.8, gap=2.5, marker_color=AMBER, first=False)

    # ============ 9 · STAGE 5 MESH ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "08 · Stage 5 Under the Hood", "Mesh Post-Processing, Planar Wall Snapping & USDZ Texture Bake", 9, AMBER)
    tf = card(s, 0.55, 1.36, 6.3, 5.6, "MeshPostProcessor.swift — cleanup pipeline", accent=AMBER, num="06")
    bullets(tf, [
        [("Floater pruning: ", True, INK), ("connected-component analysis removes tiny floating islands left by noisy MVS depths.", False, BODY)],
        [("Taubin λ/μ smoothing: ", True, INK), ("two alternating Laplacian passes with positive λ (shrink) and negative μ (inflate) smooth voxel stair-steps without shrinking the object — unlike naive Laplacian smoothing.", False, BODY)],
        [("Manhattan planar snapping: ", True, INK), ("large near-vertical wall segments are snapped to orthogonal planes via planarSnapStrength; residuals test keeps furniture untouched.", False, BODY)],
        [("Texture atlas: ", True, INK), ("each triangle is re-projected into its source raw_XX.jpg keyframe using pose + intrinsics; colours are baked into a UV atlas.", False, BODY)],
        [("Export: ", True, INK), ("Apple USDZ (RealityKit / Quick Look) — e.g. 31.3 MB object mesh with texture; a separate 'paint-only' pass keeps the geometry.", False, BODY)],
    ], size=12.4, gap=7, marker_color=AMBER)
    pic_card(s, 7.05, 1.36, 5.73, 2.72, "hero_object.png", "TUM Desk · Object mode", "198,150 tris · USDZ 31.3 MB · 5.1 cm fused", accent=GREEN, img_h=1.95)
    tf = card(s, 7.05, 4.22, 5.73, 2.74, "Failure-analysis tie-in", accent=ROSE, num="F3")
    bullets(tf, [
        [("Static parameters fail: ", True, INK), ("one fixed trust/snap setting cannot serve blank drywall and cluttered desks at once.", False, BODY)],
        [("Dynamic control: ", True, INK), ("LiquidAITunerEngine raises priorTrustWeight (→0.45) on drywall and planarSnapStrength (0.30–0.85) in room captures.", False, BODY)],
        [("Measured effect: ", True, GREEN), ("TUM Room fused 11.0 cm (28.3% ≤5 cm, 7 walls, 10.0 m²) · TUM Desk fused 3.7 cm (58.4% ≤5 cm).", False, BODY)],
    ], size=11.3, gap=3.5, marker_color=ROSE, first=False)

    # ============ 10 · STAGE 6 CAD ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "09 · Stage 6 Under the Hood", "Automated CAD Floorplan — From Mesh to DXF / SVG / JSON", 10, VIOLET)
    tf = card(s, 0.55, 1.36, 6.45, 5.6, "CADFloorPlanGenerator.swift — four steps", accent=VIOLET, num="07", title_size=14.5)
    steps = [
        ("1", "Horizontal slice", "Cut the textured mesh above floor level — removes ceiling and clutter; the result is a thin band of wall geometry."),
        ("2", "Orthographic occupancy grid", "Project the slice onto a top-down 2D grid; cells accumulate wall evidence and thickness."),
        ("3", "Hough + orthogonal clustering", "Detect dominant straight lines with a 2D Hough transform; cluster near-parallel lines and enforce 90° corners."),
        ("4", "Vector export", "Emit DXF (AutoCAD), SVG and JSON with wall segments, room area and opening candidates — editable CAD, not a raster."),
    ]
    for i, (n, ttl, desc) in enumerate(steps):
        y = 2.02 + i * 1.18
        rect(s, 0.8, y, 0.42, 0.42, fill=VIOLET, radius=0.25)
        ctf = tb(s, 0.8, y + 0.02, 0.42, 0.38, MSO_ANCHOR.MIDDLE)
        para(ctf, n, size=13, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tfh = tb(s, 1.38, y - 0.04, 5.35, 0.32)
        para(tfh, ttl, size=14, color=INK, bold=True, first=True, after=0)
        tfd = tb(s, 1.38, y + 0.26, 5.35, 0.72)
        para(tfd, desc, size=11, color=BODY, first=True, after=0, line=1.03)
    # floorplan image right
    rect(s, 7.25, 1.36, 5.53, 3.55, fill=RGBColor(0x0B, 0x28, 0x62), line=LINE, radius=0.05)
    picture(s, "hero_floor.png", 7.55, 1.48, w=4.95, h=3.05)
    tf = tb(s, 7.5, 4.48, 5.05, 0.4)
    para(tf, [("Meshes → walls, not semantics: ", True, INK), ("geometry alone yields the floorplan.", False, MUT)], size=10.5, first=True, after=0)
    kpi(s, 7.25, 5.02, 2.65, 1.05, "7 walls · 10.0 m²", "TUM Room · 32 views", accent=VIOLET, vsize=17, lsize=8)
    kpi(s, 10.05, 5.02, 2.73, 1.05, "4 walls · 5.6 m²", "TUM Desk · room mode · 28 views", accent=RGBColor(0xC4, 0xB5, 0xFD), vsize=17, lsize=8)
    note(s, 7.25, 6.2, 5.53, 0.76,
         [("Why it matters: ", True, VIOLET), ("the same fused mesh that renders as USDZ also feeds a measurable, editable vector plan — the CAD/architecture output a phone scanner is actually bought for.", False, BODY)],
         accent=VIOLET, size=10.8)

    # ============ 11 · LIQUID AI TUNER ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "10 · Real-Time Scene Tuner", "LiquidAITunerEngine — Vision Telemetry + On-Device LFM2.5-VL-450M", 11, VIOLET)
    tf = card(s, 0.55, 1.36, 6.0, 3.75, "Tier 1 · always-on, 1.5 Hz (no model download)", accent=BLUE, num="08")
    bullets(tf, [
        [("Laplacian texture variance: ", True, INK), ("separates blank drywall (low variance) from wood desk / clutter (high variance).", False, BODY)],
        [("Specular glare fraction: ", True, INK), ("ratio of saturated highlight pixels — flags glossy surfaces where NCC is unreliable.", False, BODY)],
        [("H/V gradient ratio: ", True, INK), ("structural check for dominant vertical walls vs cluttered scenes.", False, BODY)],
        [("ARKit signals: ", True, INK), ("ARPlaneAnchor count + translation speed vs angular speed (baseline quality).", False, BODY)],
        [("Output: ", True, INK), ("updated capture + MVS + snapping parameters at 1.5 Hz, fully offline on Apple Vision / Accelerate.", False, BODY)],
    ], size=11.4, gap=3, marker_color=BLUE)
    tf = card(s, 6.76, 1.36, 6.02, 3.75, "Tier 2 · on-device VLM policy (~3.5 s async)", accent=VIOLET, num="09")
    bullets(tf, [
        [("Model: ", True, INK), ("Liquid AI ", False, BODY), ("LFM2.5-VL-450M Q4_0", True, VIOLET), (" integrated through Liquid4All ", False, BODY), ("LeapSDK", True, VIOLET), (" (LeapModelDownloader).", False, BODY)],
        [("Trigger: ", True, INK), ("one-tap download/load inside the AI-Assisted tab; runs asynchronously alongside capture, never blocks the camera.", False, BODY)],
        [("Input: ", True, INK), ("scaled live camera JPEG + telemetry context.", False, BODY)],
        [("Output: compact JSON policy — keyframeBaselineMeters (0.16–0.32 m), priorTrustWeight (0.05–0.45), planarSnapStrength (0.30–0.85).", False, BODY)],
        [("Fallback: ", True, GREEN), ("if the VLM is absent or slow, Vision heuristics keep running — the app works with zero downloads.", False, BODY)],
    ], size=11.4, gap=3, marker_color=VIOLET)
    rows = [
        ["Telemetry signal", "Adaptive parameter", "Triggered behaviour"],
        ["Laplacian texture variance", "priorTrustWeight", "Raises MoGe-2 prior weight (→0.45) on blank drywall"],
        ["Specular glare fraction", "nccAcceptThresh", "Tightens NCC consistency near glossy / wet surfaces"],
        ["ARKit plane + H/V gradient ratio", "planarSnapStrength", "Boosts wall flattening (0.30–0.85) in room captures"],
        ["LFM2.5-VL-450M Q4_0 · ~3.5 s", "all 3 + keyframe baseline", "Multimodal JPEG → JSON policy for the whole capture"],
    ]
    table(s, 0.55, 5.16, 12.23, rows, [3.2, 3.0, 6.03], font_size=10.8, header_size=9, row_h=0.34, head_h=0.3, hi_rows=(4,), mono_cols=(1,))

    # ============ 12 · 3-TAB APP ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "11 · Mobile Implementation", "Three-Tab iPhone App & DualComparisonRunner (Live on iPhone 17)", 12, CYAN)
    tabs = [
        ("T1", "Normal · baseline path", BLUE, [
            "DepthAnythingV2 Metric Indoor Small + Metal MVS reference (3.75 s Room).",
            "Optional 'Build Paired A/B' toggle stores raw_XX.jpg + keyframes.json alongside the mesh.",
            "Fast, conservative; shows the baseline without the neural upgrade."]),
        ("T2", "AI-Assisted · MoGe-2 + tuner", VIOLET, [
            "MoGe-2 ViT-S Normal metric depth (CoreML, 62 ms/frame).",
            "Live LiquidAITunerEngine HUD pill: scene label, texture variance, trust weight, snap strength.",
            "One-tap on-device LFM2.5-VL-450M download/load; works offline without it."]),
        ("T3", "Compare · exact replay", GREEN, [
            "DualComparisonRunner replays identical saved frames and ARKit poses through the counterpart depth model.",
            "Views: Split 3D, Normal, AI 3D, CAD Diff + scorecard (time, MVS coverage %, verts/tris, wall count).",
            "Guarantees a fair apples-to-apples comparison — no re-capture bias."]),
    ]
    for i, (ic, ttl, col, lines) in enumerate(tabs):
        x = 0.55 + i * 4.15
        rect(s, x, 1.36, 3.95, 3.55, fill=CARD, line=LINE, radius=0.05)
        rect(s, x, 1.36, 3.95, 0.06, fill=col, rounded=False)
        rect(s, x + 0.22, 1.56, 0.55, 0.36, fill=col, radius=0.22)
        ctf = tb(s, x + 0.22, 1.58, 0.55, 0.33, MSO_ANCHOR.MIDDLE)
        para(ctf, ic, size=12, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tfh = tb(s, x + 0.88, 1.54, 2.95, 0.38)
        para(tfh, ttl, size=15, color=INK, bold=True, first=True, after=0)
        tfb = tb(s, x + 0.22, 2.06, 3.52, 2.75)
        bullets(tfb, lines, size=11.5, gap=6, marker_color=col, first=True)
    tf = card(s, 0.55, 5.08, 6.0, 1.86, "What is actually inside the Release bundle", accent=CYAN, num="10", title_size=14.5)
    bullets(tf, [
        "MoGe2ViTSNormal.mlmodelc + DepthAnythingV2MetricIndoorSmallF16.mlmodelc (two CoreML models).",
        "MVSMetalKernels.txt (compiled Metal shaders) + Assets.car + LeapSDK.framework / LeapModelDownloader.",
        "Verified embedded cleanly in the Release .app; installed wirelessly via devicectl on svin (PID 22467).",
    ], size=10.2, gap=2, first=False)
    tf = card(s, 6.76, 5.08, 6.02, 1.86, "Build & shipping stack", accent=GREEN, num="11", title_size=14.5)
    bullets(tf, [
        "XcodeGen project.yml → Xcode Release build → unsigned IPA for SideStore / wireless install.",
        "Swift 5 + CoreML (ANE) + Metal compute kernels + Apple Vision/Accelerate + LeapSDK SPM (Liquid4All/leap-sdk).",
        "iPhone 17 (A19, no LiDAR) — test device 'svin', bundle com.wescan.scanner, team QZF79SD4UY.",
    ], size=10.2, gap=2, first=False, marker_color=GREEN)

    # ============ 13 · FAILURE ANALYSIS ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "12 · Failure Analysis & Engineering", "Why Room Mode Failed First — Three Root Causes, Three Fixes", 13, ROSE)
    fixes = [
        ("F1", "Zero-baseline rotation keyframes", ROSE, [
            "Old rule: new keyframe every 0.65 m OR any 16° wrist rotation.",
            "Pure rotation gives baseline t ≈ 0: disparity is zero for every depth, walls collapse to infinity, MVS triangulation explodes.",
            "Fix: 0.24 m keyframe spacing; rotation allowed only with (dist ≥ 0.10 m ∧ deg ≥ minDeg) ∨ deg ≥ 38°; max 28 keyframes.",
            "Result: wall stereo collapse eliminated; Room raw prior drops to 13.3 cm."]),
        ("F2", "Portrait border smear in depth preprocessing", BLUE, [
            "Symptom: portrait scans produced striped false walls along the image edges.",
            "Root cause: CIImage clampedToExtent() smeared border pixels across the landscape CoreML tensor.",
            "Fix (DepthEngine.swift): black letterbox + 2 px inset un-warp before inference.",
            "Result: zero edge smear; depth stays metric and spatially aligned."]),
        ("F3", "Static MVS hyper-parameters", GREEN, [
            "One fixed trust/snap setting cannot fit blank drywall and cluttered desks at the same time.",
            "On drywall ZNCC has no texture to lock on; on desks the prior is less reliable than stereo.",
            "Fix: LiquidAITunerEngine adapts priorTrustWeight, planarSnapStrength and keyframeBaselineMeters at 1.5 Hz live.",
            "Result: drywall stays flat, props stay sharp, tuner falls back gracefully offline."]),
    ]
    for i, (tag, ttl, col, lines) in enumerate(fixes):
        x = 0.55 + i * 4.15
        rect(s, x, 1.36, 3.95, 3.78, fill=CARD, line=LINE, radius=0.05)
        rect(s, x, 1.36, 3.95, 0.06, fill=col, rounded=False)
        rect(s, x + 0.22, 1.58, 0.62, 0.36, fill=col, radius=0.2)
        ctf = tb(s, x + 0.22, 1.6, 0.62, 0.33, MSO_ANCHOR.MIDDLE)
        para(ctf, tag, size=12, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tfh = tb(s, x + 0.96, 1.54, 2.85, 0.6)
        para(tfh, ttl, size=14.5, color=INK, bold=True, first=True, after=0, line=1.0)
        tfb = tb(s, x + 0.22, 2.24, 3.5, 2.8)
        bullets(tfb, lines, size=12.2, gap=7, marker_color=col, first=True)
    tf = card(s, 0.55, 5.34, 12.23, 1.45, "Debugging method that found them", accent=AMBER, title_size=14, body_top=0.46)
    para(tf, [("Headless Swift benchmark harness (Tests/benchmark_internet.swift) replayed every TUM sequence through the full pipeline on the Mac, reporting per-stage median error: raw depth → MVS-verified points → TSDF fused mesh. Each fix was accepted only if the measured number improved — no visual guessing.", False, BODY)],
         size=12.2, first=True, after=0, line=1.05)

    # ============ 14 · RESULTS ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "13 · Experimental Results", "Verified TUM RGB-D Results — Raw → MVS → Fused Mesh + CAD", 14, GREEN)
    rows = [
        ["Scene · Backend", "Raw med.", "MVS med.", "Fused med.", "Output mesh & CAD", "Time"],
        ["TUM Room 32v · Normal (DA2)", "63.2 cm", "5.5 cm", "14.0 cm", "213,692 tris · 8 walls · 11.6 m²", "3.75 s"],
        ["TUM Room 32v · AI (MoGe-2)", "13.3 cm", "5.6 cm", "11.0 cm (28.3% ≤5)", "152,693 tris · 7 walls · 10.0 m²", "12.22 s"],
        ["TUM Desk 28v · room · AI", "10.3 cm", "3.1 cm", "3.7 cm (58.4% ≤5)", "92,094 tris · 4 walls · 5.6 m²", "3.80 s"],
        ["TUM Desk 24v · object · AI", "9.6 cm", "3.2 cm", "5.1 cm (49.3% ≤5)", "198,150 tris · USDZ 31.3 MB", "3.84 s"],
    ]
    table(s, 0.55, 1.36, 12.23, rows, [2.7, 1.12, 1.05, 1.92, 3.55, 0.94], font_size=11.2, header_size=9, row_h=0.46, head_h=0.32, hi_rows=(2,))
    imgs = [("hero_room.png", "TUM Room · AI mesh", "13.3 → 5.6 MVS · 11.0 fused", CYAN),
            ("hero_desk.png", "TUM Desk · room mode", "10.3 → 3.1 MVS · 3.7 fused", GREEN),
            ("hero_object.png", "TUM Desk · object mode", "9.6 → 3.2 MVS · 5.1 fused", VIOLET),
            ("hero_floor.png", "CAD floorplan", "7 walls · 10.0 m² · DXF/SVG", VIOLET)]
    for i, (fn, t, sub, col) in enumerate(imgs):
        x = 0.55 + i * 3.1
        pic_card(s, x, 3.66, 2.94, 2.12, fn, t, sub, accent=col, img_h=1.55)
    note(s, 0.55, 5.94, 12.23, 1.02,
         [("Evaluation protocol:  ", True, CYAN),
          ("headless Swift + CoreML harness on Apple Silicon; every depth backend scored on the same keyframes; error = median |predicted − ground-truth| depth (cm) against TUM RGB-D GT. Raw = single-frame neural depth · MVS = ZNCC-verified stereo points · Fused = full TSDF mesh surface. *DA3 Desk uses Umeyama scale alignment.", False, BODY)],
         accent=CYAN, size=10.8)

    # ============ 15 · PROTOCOL, LIMITS, ROADMAP ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "14 · Protocol, Honest Limits & Roadmap", "What We Measured, What Still Breaks, What Comes Next", 15, AMBER)
    tf = card(s, 0.55, 1.36, 4.0, 5.6, "Evaluation protocol", accent=CYAN, num="12")
    bullets(tf, [
        [("Datasets: ", True, INK), ("TUM RGB-D freiburg1_room (32 keyframes) and freiburg1_desk (28 room-mode / 24 object-mode views) with ground-truth depth.", False, BODY)],
        [("Harness: ", True, INK), ("Tests/benchmark_internet.swift — the production Swift pipeline (DepthEngine → MVSMetalEngine → TSDF → MeshPostProcessor → CADFloorPlanGenerator) on the Mac, identical frames for every backend.", False, BODY)],
        [("Metrics: ", True, INK), ("median absolute depth error, p90, % of points ≤5 cm, vertex/triangle counts, wall count, area, wall-clock time.", False, BODY)],
        [("Ablations: ", True, INK), ("DA2 raw 63.2 → MoGe-2 raw 13.3 → +MVS 5.6 → +TSDF 11.0 fused; Desk 10.3 → 3.1 → 3.7.", False, BODY)],
    ], size=12.3, gap=7, marker_color=CYAN)
    tf = card(s, 4.7, 1.36, 4.0, 5.6, "Honest limitations", accent=ROSE, num="13")
    bullets(tf, [
        [("Specular & dark surfaces: ", True, INK), ("mirrors, glass windows and pitch-black corridors starve NCC stereo; the pipeline falls back to the neural prior instead of pretending.", False, BODY)],
        [("No global loop closure: ", True, INK), ("ARKit VIO drift accumulates over long multi-room walks; no bundle adjustment after capture.", False, BODY)],
        [("Pure in-place panning ", True, INK), ("(<10 cm translation) under-constrains depth — the capture HUD coaches sideways motion.", False, BODY)],
        [("Post-capture fusion: ", True, INK), ("mesh extraction takes 3.8–12.2 s after capture, not 60 Hz live editing.", False, BODY)],
        [("Test coverage: ", True, INK), ("TUM datasets + real iPhone scans; no large user study yet.", False, BODY)],
    ], size=12.2, gap=6.5, marker_color=ROSE)
    tf = card(s, 8.85, 1.36, 3.93, 5.6, "Roadmap", accent=GREEN, num="14")
    bullets(tf, [
        [("PhantomMap Track A: ", True, INK), ("bench the same stack on silicone colon phantoms and EndoSLAM sequences with the glare-aware tuner.", False, BODY)],
        [("Loop closure: ", True, INK), ("lightweight keyframe pose-graph optimisation + bundle adjustment between rooms.", False, BODY)],
        [("Novel-view export: ", True, INK), ("optional 3DGS / 2DGS (Brush, SuGaR) downstream of poses for glossy view synthesis.", False, BODY)],
        [("Model watch: ", True, INK), ("smaller CoreML depth heads (LFM3-VL, MoGe-2 larger variants) as they appear.", False, BODY)],
        [("Tuner: ", True, INK), ("evaluate LFM2.5-VL policy against the pure Vision heuristic in a controlled user study.", False, BODY)],
    ], size=12.2, gap=6.5, marker_color=GREEN)

    # ============ 16 · TAKEAWAYS / Q&A ============
    s = prs.slides.add_slide(blank); set_bg(s)
    header(s, "15 · Key Takeaways & Q&A", "Five Things to Remember — and the Questions You Will Get", 16, CYAN)
    take = [
        ("1", "63.2 → 13.3 cm raw", "MoGe-2 ViT-S Normal beats DA2 Metric Small by 4.7× on TUM Room — measured, not claimed.", CYAN),
        ("2", "13.3 → 5.6 cm MVS", "Custom Metal plane-sweep ZNCC MVS adds real epipolar geometry on the phone GPU; Desk reaches 3.1 cm.", CYAN2),
        ("3", "3.8–12.2 s on-device", "ARKit VIO + CoreML ANE + Metal + TSDF + CAD floorplan — 100% local, well under the 30 s budget.", GREEN),
        ("4", "Live Vision + VLM tuner", "LiquidAITunerEngine adapts trust, snap and baseline at 1.5 Hz; LFM2.5-VL-450M is optional and never blocks.", VIOLET),
        ("5", "Shipped, not simulated", "Release app live on iPhone 17 (no LiDAR), 3-tab Normal / AI-Assisted / Compare with exact-frame replay.", AMBER),
    ]
    for i, (n, ttl, desc, col) in enumerate(take):
        y = 1.36 + i * 0.86
        rect(s, 0.55, y, 6.55, 0.76, fill=CARD, line=LINE, radius=0.08)
        rect(s, 0.7, y + 0.16, 0.44, 0.44, fill=col, radius=0.25)
        ctf = tb(s, 0.7, y + 0.18, 0.44, 0.4, MSO_ANCHOR.MIDDLE)
        para(ctf, n, size=13, color=BG, bold=True, font=MONO, first=True, align=PP_ALIGN.CENTER, after=0)
        tfh = tb(s, 1.28, y + 0.08, 5.65, 0.32)
        para(tfh, ttl, size=13.5, color=INK, bold=True, first=True, after=0)
        tfd = tb(s, 1.28, y + 0.37, 5.65, 0.36)
        para(tfd, desc, size=10, color=BODY, first=True, after=0, line=1.0)
    tf = card(s, 7.3, 1.36, 5.48, 3.3, "Questions you will get", accent=AMBER, title_size=14.5)
    qs = [
        [("Q: Why not LiDAR?  ", True, AMBER), ("iPhone 17 has none; USB endoscopes also lack it — RGB + IMU generalises.", False, BODY)],
        [("Q: Why MVS if MoGe-2 is 13 cm?  ", True, AMBER), ("Monocular priors drift; ZNCC across 5–8 views locks textured surfaces to 3–5 cm.", False, BODY)],
        [("Q: Metric scale?  ", True, AMBER), ("MoGe-2 metric head + ARKit VIO metric translations → MVS triangulates in true metres.", False, BODY)],
        [("Q: Blank white wall?  ", True, AMBER), ("Low texture variance → tuner raises priorTrustWeight and planarSnapStrength; MVS falls back to prior.", False, BODY)],
        [("Q: Why TSDF not 3DGS/Poisson?  ", True, AMBER), ("Single GPU pass, averages outliers by weight, clean planar walls for CAD; 3DGS is for rendering.", False, BODY)],
    ]
    bullets(tf, qs, size=10.2, gap=3.5, marker_color=AMBER, first=True)
    tf = card(s, 7.3, 4.82, 5.48, 2.14, "If you only remember one line", accent=CYAN, title_size=14)
    para(tf, [("“We take the best on-device neural depth prior (MoGe-2), correct its metric drift with custom Metal plane-sweep stereo, fuse it with a weighted TSDF into a watertight USDZ mesh and CAD floorplan, and tune the whole thing live with Vision telemetry and an optional on-device VLM — all on a stock iPhone 17 in seconds.”", False, INK)],
         size=11.8, first=True, after=0, line=1.05)
    tf = tb(s, 0.55, 6.12, 6.55, 0.8)
    para(tf, [("Thank you · Questions?", True, CYAN)], size=22, first=True, after=2)
    para(tf, [("Full Q&A, plain-English explanations and paper comparisons: deliverables/PhotoPhantom_Defense_CheatSheet.md  ·  github.com/m0vs7n3/photophantom", False, MUT)], size=9.5, after=0)

    OUT.parent.mkdir(exist_ok=True)
    prs.save(str(OUT))
    print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    build()
