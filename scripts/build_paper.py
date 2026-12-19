#!/usr/bin/env python3
"""Build the PhotoPhantom conference-style paper (DOCX + PDF).

Final revision: updated engine numbers (18 Dec 2026 build), ViT-L HQ pass,
MoGe-3 ViT-L CoreML evaluation, removed-tuner prototype note, author block.
Output: ~/Downloads/PhotoPhantom_Research_Paper.docx / .pdf
"""
import datetime as dt
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
OUT_DOCX = Path.home() / "Downloads" / "PhotoPhantom_Research_Paper.docx"
OUT_PDF = Path.home() / "Downloads" / "PhotoPhantom_Research_Paper.pdf"

INK = RGBColor(0x16, 0x2A, 0x3F)
TEAL = RGBColor(0x12, 0x67, 0x68)
MUT = RGBColor(0x58, 0x65, 0x73)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.7)
AVAIL = (sec.page_width - sec.left_margin - sec.right_margin) / 914400

st = doc.styles["Normal"]
st.font.name = "Calibri"; st.font.size = Pt(10.4); st.font.color.rgb = INK
rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
if rf is None:
    rf = OxmlElement("w:rFonts"); rpr.append(rf)
for a in ("w:ascii", "w:hAnsi", "w:cs"):
    rf.set(qn(a), "Calibri")
st.paragraph_format.space_after = Pt(4.5)
st.paragraph_format.line_spacing = 1.1
st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def h1(text, before=14, after=5):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.font.name = "Calibri"; r.font.size = Pt(13); r.bold = True; r.font.color.rgb = INK
    return p


def h2(text, before=9, after=2.5):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.font.name = "Calibri"; r.font.size = Pt(11); r.bold = True; r.font.color.rgb = TEAL
    return p


def para(runs, size=10.4, italic=False, align=None, after=4.5, before=0, line=1.1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(after); pf.space_before = Pt(before); pf.line_spacing = line
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align is None else align
    if isinstance(runs, str):
        runs = [(runs, None)]
    for seg in runs:
        r = p.add_run(seg[0])
        r.font.size = Pt(size); r.italic = italic
        if len(seg) > 1 and seg[1] is not None:
            r.bold = seg[1]
        r.font.color.rgb = INK
    return p


def bullet(items, size=10.4):
    for it in items:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.55); pf.first_line_indent = Cm(-0.35)
        pf.space_after = Pt(2.5); pf.line_spacing = 1.08
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run("–  "); r.font.size = Pt(size); r.font.color.rgb = TEAL; r.bold = True
        if isinstance(it, str):
            it = [(it, None)]
        for seg in it:
            if isinstance(seg, str):
                text, bold = seg, None
            else:
                text, bold = seg[0], (seg[1] if len(seg) > 1 else None)
            rr = p.add_run(text); rr.font.size = Pt(size); rr.font.color.rgb = INK
            if bold is not None:
                rr.bold = bold


def formula(parts, size=10.0, after=4.0, before=1.0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.keep_together = True
    for text, fmt in parts:
        r = p.add_run(text); r.font.size = Pt(size); r.font.color.rgb = INK
        r.italic = fmt != "up"
        if fmt == "sub":
            r.font.subscript = True
        elif fmt == "sup":
            r.font.superscript = True
    return p


def _nil(tbl):
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "nil"); b.append(x)
    tbl._tbl.tblPr.append(b)


def _mar(cell, t=24, b=24, l=52, r=52):
    tc = cell._tc.get_or_add_tcPr(); m = OxmlElement("w:tcMar")
    for tag, val in (("top", t), ("left", l), ("bottom", b), ("right", r)):
        x = OxmlElement(f"w:{tag}"); x.set(qn("w:w"), str(val)); x.set(qn("w:type"), "dxa"); m.append(x)
    tc.append(m)


def _bot(cell, color, sz):
    tc = cell._tc.get_or_add_tcPr(); bd = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom"); b.set(qn("w:val"), "single"); b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "0"); b.set(qn("w:color"), color); bd.append(b); tc.append(bd)


def table(rows, widths, font=8.2, head=8.0, bold_rows=(), center_cols=(), cap=None, first_col_bold=True):
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    scale = AVAIL / sum(widths); widths = [w * scale for w in widths]
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER; tbl.autofit = False
    _nil(tbl)
    for ri, row in enumerate(rows):
        trPr = tbl.rows[ri]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for ci, val in enumerate(row):
            c = tbl.cell(ri, ci); c.width = Inches(widths[ci]); _mar(c)
            tc = c._tc.get_or_add_tcPr()
            if ri == 0:
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "E9F1F1"); tc.append(shd)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0.5); p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            if ci in center_cols and ri > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if ri < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(val)); r.font.size = Pt(head if ri == 0 else font)
            r.bold = ri == 0 or ri in bold_rows or (ci == 0 and ri > 0 and first_col_bold)
            if ri == 0:
                r.font.color.rgb = TEAL; _bot(c, "126768", 6)
            else:
                _bot(c, "D3E1E1", 4)
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = False
    if cap:
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(7)
        for i, seg in enumerate(cap.split("**")):
            r = p.add_run(seg); r.font.size = Pt(8.6); r.bold = (i % 2 == 1); r.font.color.rgb = MUT
    return tbl


def figure(path, width_in, cap):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cp = doc.add_paragraph(); cp.paragraph_format.space_after = Pt(8)
    for i, seg in enumerate(cap.split("**")):
        r = cp.add_run(seg); r.font.size = Pt(8.7); r.bold = (i % 2 == 1); r.font.color.rgb = MUT
    return cp


def ref_p(text, url):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(2.0); pf.line_spacing = 1.04
    pf.left_indent = Cm(0.55); pf.first_line_indent = Cm(-0.55)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text + " "); r.font.size = Pt(8.6); r.font.color.rgb = INK
    rid = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    run = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    rs = OxmlElement("w:rStyle"); rs.set(qn("w:val"), "Hyperlink"); rPr.append(rs)
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rPr.append(sz)
    run.append(rPr); t = OxmlElement("w:t")
    t.text = url.replace("https://", "").replace("http://", "")
    run.append(t); h.append(run); p._p.append(h); return p


# ---------------------------------------------------------------- header/footer
hp = sec.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
rh = hp.add_run("PHOTOPHANTOM  ·  SINGLE-FRAME METRIC PRIOR + PLANE-SWEEP MVS ON A NON-LIDAR PHONE")
rh.font.size = Pt(7.5); rh.bold = True; rh.font.color.rgb = MUT

ft = sec.footer.paragraphs[0]; ft.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = ft.add_run("PhotoPhantom  ·  December 2026  ·  "); r.font.size = Pt(8); r.font.color.rgb = MUT
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
rr = OxmlElement("w:r"); rpr2 = OxmlElement("w:rPr")
sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rpr2.append(sz)
col = OxmlElement("w:color"); col.set(qn("w:val"), "586573"); rpr2.append(col)
rr.append(rpr2); tt = OxmlElement("w:t"); tt.text = "1"; rr.append(tt); fld.append(rr); ft._p.append(fld)

# ============================================================================
# TITLE BLOCK
# ============================================================================
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone")
r.font.size = Pt(18.5); r.bold = True; r.font.color.rgb = INK

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("Murod Olimjonov (230782) · Group CS1"); r.font.size = Pt(11); r.bold = True
r = p.add_run("  ·  Computer Vision Final Project, Central Asian University, Tashkent  ·  Supervisor: Ibragim Atadjanov")
r.font.size = Pt(9.5); r.font.color.rgb = MUT

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(9)
r = p.add_run("December 2026 · code, benchmark harness and model conversions: github.com/m0vs7n3/photophantom"); r.font.size = Pt(9); r.font.color.rgb = MUT

# abstract box
tbl = doc.add_table(rows=1, cols=1); _nil(tbl)
cell = tbl.cell(0, 0); cell.width = Inches(AVAIL); _mar(cell, 80, 80, 120, 120)
tc = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "EEF4F5"); tc.append(shd)
ab = cell.paragraphs[0]; ab.paragraph_format.space_after = Pt(3); ab.paragraph_format.line_spacing = 1.07
ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
ra = ab.add_run("Abstract—"); ra.bold = True; ra.font.size = Pt(9.3); ra.font.color.rgb = TEAL
rt = ab.add_run(
    "iPhones without LiDAR have no depth sensor. A single network can now predict metric depth from one RGB frame, while "
    "multi-view stereo (MVS) recovers geometry whenever texture and camera motion provide a baseline. We ask how much of "
    "each is needed on-device and build PhotoPhantom, an iPhone 17 app that combines ARKit visual-inertial poses, a "
    "single-frame MoGe-2 metric-depth prior in CoreML (ViT-S by default, ViT-L as an optional high-quality room pass), a "
    "Metal plane-sweep MVS stage scored by ZNCC, weighted TSDF fusion with Marching Cubes, and USDZ plus vector CAD "
    "floorplan export. On TUM RGB-D we compare six CoreML metric-depth priors on identical keyframes: the MoGe-2 ViT-S prior lowers "
    "raw room-depth median error from 63.2 cm (Depth Anything V2 metric baseline) to 11.1 cm (5.7×), ahead of DepthPro2-S "
    "(19.4 cm raw; 8.2 cm with ground-truth scale) and DA3-Small-3views (20.9 cm after GT alignment). Plane-sweep MVS then "
    "reduces error to 5.1 cm (room) and 3.0 cm (desk), with fused mesh errors of 10.0 and 3.6 cm; the optional ViT-L prior "
    "reaches 8.1 and 3.1 cm. We also measure the new MoGe-3 ViT-L through its community CoreML conversion (raw 10.2 / 7.5 cm; "
    "fused 9.7 / 3.3 cm at ≈0.3 s per frame) and explain why it is not yet the shipped default. Every shipped stage runs in 5.0–8.3 s on an Apple Silicon Mac; the app also completed a qualitative 15-frame room scan on the iPhone 17. We report "
    "where the prior carries the geometry (blank walls), where classical geometry carries the prior (textured desk), and "
    "what remains open: glass and mirrors, loop closure, iPhone end-to-end latency, and a per-frame scale solve for MoGe-3."
)
rt.font.size = Pt(9.3)
p = cell.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(3)
rb = p.add_run("Index Terms—"); rb.bold = True; rb.font.size = Pt(8.7); rb.font.color.rgb = TEAL
ri = p.add_run("3D reconstruction, monocular metric depth, multi-view stereo, plane sweep, ZNCC, TSDF, Marching Cubes, CoreML, Metal, MoGe-3.")
ri.font.size = Pt(8.7)
small = doc.add_paragraph(); small.paragraph_format.space_after = Pt(2)

# ============================================================================
h1("1  INTRODUCTION", before=8)
para(
    "Reconstructing metric 3D geometry from video has had a standard answer for about a decade: estimate camera poses with "
    "structure-from-motion or visual-inertial SLAM [1, 2, 21], then densify the scene with multi-view stereo (MVS) using "
    "PatchMatch, space sweep or plane sweep [3–5], fuse the per-frame depth into a truncated signed distance field [6], and "
    "extract a mesh with Marching Cubes [7]. Each stage is well understood and runs on a workstation. The weak points are "
    "also known: matching-based MVS needs textured surfaces; it needs camera motion with a non-zero baseline; and full SfM is "
    "too slow to run interactively on a phone. In 2024–26 a second family of methods arrived. Learned monocular geometry "
    "networks predict depth or a point map from a single RGB image, at tens of milliseconds per frame on a mobile Neural "
    "Engine; the newest members, MoGe-2 [15], MoGe-3 [23], DepthPro2-S [12] and Depth Anything 3 [13], additionally claim "
    "metric scale, temporal consistency or multi-view input."
)
para(
    "The two families therefore meet at a practical question for a standard, non-LiDAR phone: if a single-frame network "
    "predicts metric depth, how much geometry still has to come from classical MVS, and how much of the end-to-end error does "
    "the network actually remove? This paper reports a measured answer from a working system. PhotoPhantom combines ARKit "
    "visual-inertial poses, a CoreML MoGe-2 ViT-S prior [15] (with an optional MoGe-2 ViT-L high-quality room pass), a Metal "
    "plane-sweep ZNCC MVS stage, weighted TSDF fusion with Marching Cubes, USDZ texturing and vector CAD floorplan extraction, "
    "on an iPhone 17 without LiDAR. The same Swift geometry engine runs headlessly on an Apple Silicon Mac against TUM RGB-D "
    "ground truth [20]. We make four contributions:"
)
bullet([
    [("A CoreML depth-prior evaluation on TUM RGB-D (Sec. 4.2). ", True),
     "Depth Anything V2 metric indoor, DA3-Small-3views, DepthPro2-S, MoGe-2 ViT-S, MoGe-2 ViT-L and the new MoGe-3 ViT-L "
     "(community CoreML conversion) are compared on identical keyframes, separating raw output from ground-truth scale "
     "alignment. MoGe-2 ViT-S cuts raw room error 5.7× (63.2 → 11.1 cm); ViT-L reaches 8.5 cm and MoGe-3 10.2 cm at ≈0.3 s per frame."],
    [("A measured prior-plus-geometry pipeline (Secs. 3, 4.3). ", True),
     "Plane-sweep ZNCC over 5–8 neighbours lowers median error to 5.1 cm (room) and 3.0 cm (desk); the fused TSDF mesh reaches "
     "10.0 and 3.6 cm (ViT-L: 8.1 and 3.1 cm), yielding USDZ meshes and vector CAD floorplans in 5.0–8.3 s on a Mac."],
    [("A component and failure analysis (Secs. 4.5, 4.6, 5.1). ", True),
     "We show where the learned prior and the classical geometry each carry accuracy, measure a single-bundle engine upgrade "
     "(letterboxed prior input, 96-step prior-centred sweep, pure-scale calibration), and analyse why the narrowed band is "
     "sensitive to the prior (the Depth Anything V2 baseline fuses to 18.1 cm)."],
    [("A device path and open items. ", True),
     "The Release app was installed and launched on the iPhone 17 (qualitative 15-frame room scan); an early two-tier VLM "
     "tuner prototype was removed after adding complexity without a measured gain. Open items are MoGe-3's per-frame scale "
     "solve, glass and mirrors, loop closure and iPhone end-to-end latency (Tables 3 and 4)."],
])

para(
    "Four findings emerge. (i) A single-frame prior carries raw depth: MoGe-2 ViT-S cuts raw room error 5.7× over DA2, but "
    "its residual error concentrates on blank walls and floors. (ii) Classical geometry carries textured accuracy: "
    "plane-sweep ZNCC lowers error a further 2.2–2.8× wherever texture and parallax exist, and collapses without parallax. "
    "(iii) The search band couples the pipeline to prior quality: narrowing the sweep around a metric prior lifts MoGe-2 to "
    "10.0 cm fused, but the same narrow band degrades the weak DA2 baseline (18.1 cm versus 14.0 cm with the wide band). "
    "(iv) Newer or larger priors are not free wins: the ViT-L HQ prior reaches 8.1 cm fused (room) at 738 MB, and MoGe-3 "
    "ViT-L reaches the best raw desk score (7.5 cm) but trails ViT-L on fused room error (9.7 versus 8.1 cm) at ≈0.3 s per "
    "frame and with a noisy per-frame scale head."
)

# ============================================================================
h1("2  RELATED WORK")
h2("2.1  Classical geometry: the ten-year pipeline")
para(
    "The classical recipe alternates pose recovery and dense matching. Photo Tourism [1] and its successor COLMAP [2] solve "
    "poses and sparse structure for unordered photo collections; on a phone, visual-inertial SLAM systems such as ORB-SLAM3 "
    "[21] provide metric trajectories and loop closure without SfM. Dense MVS then propagates depth hypotheses with smoothness "
    "priors (PatchMatch Stereo [5]), warps images onto depth hypotheses chosen by plane or space sweep [4], or merges small "
    "patch reconstructions into a surface (PMVS [3]). Depth maps are fused into a volumetric TSDF on the GPU by KinectFusion "
    "[6], and Marching Cubes [7] extracts the isosurface as a triangle mesh. Our work reuses every geometric stage. What "
    "differs is where the pose and depth hypotheses come from: ARKit poses replace SfM, and a neural prior seeds and bounds "
    "the MVS depth band."
)
h2("2.2  Learned monocular depth and metric geometry (2024–2026)")
para(
    "Affine-invariant monocular depth (MiDaS lineage) must have its scale fitted after the fact; Depth Anything V2 [8] "
    "improves it with large-scale pseudo-labelling and a ViT encoder [16], and Depth Pro [9] produces zero-shot metric depth "
    "at sharp boundaries with a boundary loss and a ViT-L backbone. The 2026 models move in three directions at once: "
    "DepthPro2-S [12] adds temporal consistency and full-resolution sharpness, Depth Anything 3 [13] takes an arbitrary number "
    "of views with optional camera poses, and MoGe/MoGe-2 [14, 15] predict a single-image point map, first affine-invariant "
    "(MoGe) and then with a learned metric scale head plus synthetic-free detail refinement (MoGe-2). MoGe-3 (August 2026) [23] "
    "adds self-guided sparse volumetric refinement for fine-detail point maps, with ViT-L and ViT-G weights under CC BY-NC-SA "
    "4.0; its reference code depends on FlexGEMM/Triton and is CUDA-only, so we evaluate the community CoreML ViT-L conversion "
    "in Sec. 4.2. These are the prior candidates we compare."
)
h2("2.3  Learned multi-view and streaming geometry")
para(
    "DUSt3R [10] and VGGT [11] replace the whole matching chain with one feed-forward transformer that predicts poses, point "
    "maps and depth jointly from a set of images; LingBot-Map [17] streams such geometric context over long video with a paged "
    "KV cache. They are stronger on hard multi-view ambiguity than a single-image prior, but they need server-class GPUs and "
    "are not sized for a phone's Neural Engine at 28 keyframes. Our design keeps the single-frame prior and spends the device "
    "budget on a classical geometric check instead."
)
h2("2.4  Matching costs and learned MVS")
para(
    "How a correspondence is scored determines whether stereo survives photometric change. Hirschmüller and Scharstein [18] "
    "evaluated matching costs under radiometric differences and showed that rank and census transforms tolerate broad "
    "illumination changes where absolute intensity differences fail; zero-mean normalised cross-correlation (ZNCC) is the "
    "classical affine-invariant alternative that normalises local mean and variance. Learned MVS replaces costs and aggregation "
    "with 3D cost volumes and 3D CNNs, at a size that is not a phone default. We keep the classical ZNCC cost and use the "
    "learned depth prior to narrow the search band and to fill the low-texture pixels where no cost has a peak."
)

# ============================================================================
h1("3  METHOD")
h2("3.1  System overview")
para(
    "Figure 1 shows the six-stage pipeline; every stage is implemented and Release builds were installed and launched on the "
    "iPhone 17 test device. All accuracy and timing numbers in this paper come from the same Swift geometry code run headlessly "
    "on an Apple Silicon Mac (M5, 16 GB) against TUM RGB-D ground truth. The pipeline consumes keyframes {RGB 1920×1440 JPEG, "
    "pose T = [R|t] in metres, intrinsics K = (fx, fy, cx, cy), timestamp} and produces a textured USDZ mesh and a vector "
    "floorplan (DXF, SVG, JSON). Two depth tiers share stages 3–6: the default AI-Assisted mode uses MoGe-2 ViT-S; an optional "
    "high-quality (HQ) Room pass uses MoGe-2 ViT-L on the saved upright keyframes (Sec. 3.3). The Normal tab keeps Depth "
    "Anything V2 as a baseline for A/B comparison."
)
figure(ASSETS / "paper_fig1.png", 6.55,
       "**Figure 1.** PhotoPhantom pipeline. Stage 2 is a single-frame ViT network with a learned metric scale head (MoGe-2 "
       "ViT-S, or ViT-L for the optional HQ Room pass); stage 3 verifies and refines its depth against neighbouring views on the "
       "Metal GPU; stage 4 turns the refined maps into a surface. The earlier two-tier tuner prototype was removed from the "
       "final build (Sec. 3.5).")
h2("3.2  Capture, ARKit poses and the keyframe rule")
para(
    "ARKit visual-inertial odometry fuses camera optical flow with IMU measurements at 60 Hz and returns a metric camera-to-world "
    "pose T and intrinsics K per frame. A frame becomes a keyframe when the camera translates 0.24 m (room) or 0.10 m "
    "(object), or when a rotation is accompanied by translation: (dist ≥ 0.10 m ∧ deg ≥ 14–20°) ∨ deg ≥ 38°. The earlier v3 build used 0.65 m spacing with any 16° wrist "
    "rotation accepted; with zero translation (B → 0) the stereo relation Z = f·B/d gives zero disparity for every depth, so "
    "triangulation is ill-posed. The gate keeps up to 28 keyframes per scan (24 views are sampled for the object benchmark) "
    "and saves two renditions per keyframe: "
    "upright photo_XX.jpg (up to 1080×1440) for display and floorplan pins, and raw_XX.jpg at native sensor orientation up to "
    "1920×1440 (JPEG q 0.90) for HD UV projection, plus keyframes.json with the camera-to-world pose, raw intrinsics and "
    "orientationRaw so any scan can be replayed through another depth backend or the Studio tier."
)
h2("3.3  Single-frame metric depth priors (MoGe-2 ViT-S, ViT-L HQ pass, MoGe-3)")
para(
    "The default prior is MoGe-2 ViT-S Normal converted to CoreML at FP16 (69 MB, 512×768 input), evaluated with an "
    "aspect-true black letterbox: portrait 3:4 uses 384×512 active pixels and landscape 4:3 uses 683×512, instead of stretching "
    "the frame to the fixed tensor. (CIImage clampedToExtent() was removed after it stretched border columns across the "
    "landscape tensor and produced striped false walls.) Including letterbox preprocessing, the CoreML depth stage takes ~85–100 ms per keyframe on the test M5 (2.88 s for 32 views, 2.45 s for 28 in the reported run). The network is a Vision Transformer [16] over one "
    "RGB frame [14, 15]: patch tokens pass through a global-attention encoder and a multi-scale decoder, and heads emit a point "
    "map, a learned metric scale, a surface normal map and a mask; it keeps no state between frames. At ~90 ms per frame it is the largest prior that fits a per-keyframe budget and it has no batch-formation constraint."
)
para(
    "For AI-Assisted room scans the app can run a second, higher-quality pass: MoGe-2 ViT-L Normal (mixed FP16 CoreML, "
    "multifunction 966×728 landscape / 728×966 portrait, 738 MB package). The pass runs on the saved upright keyframes, recovers "
    "the focal-conditioned depth shift (shift a, scale b in depth = a·d + b, solved in 64×64 grid form) and resamples the "
    "refined depth to the 384×288 MVS grid. It is enabled only for Room mode and is downloaded separately "
    "(scripts/download_models.sh). The Normal baseline prior is Depth Anything V2 Metric Indoor Small [8] (CoreML FP16, 47 MB, "
    "518×392), which drifts at room range (Sec. 4.2)."
)
para(
    "Why a single-frame prior rather than a multi-view or video model? A ViT-S is the largest depth model that fits the "
    "per-keyframe budget on the phone; multi-frame models such as VGGT [11], Depth Anything 3 [13], Depth Pro 2 [12], "
    "LingBot-Map [17] or MoGe-3's volumetric refinement [23] either need a server GPU or, in the Depth Anything 3 case, ran "
    "slower (91.3 ms/frame) with weaker metric scale in our shootout. MoGe-3 is evaluated in Sec. 4.2 through a community "
    "CoreML conversion; it is not in the shipped build."
)
h2("3.4  Plane-sweep ZNCC multi-view stereo")
para(
    "For a reference keyframe r and pixel p, stage 3 sweeps candidate depths d in a band centred on the prior d0 and warps the "
    "reference patch into 5–8 neighbouring keyframes k by the plane-induced homography. The final band is [0.55·d0, 1.75·d0], "
    "sampled at 96 inverse-depth steps (coarse) with a 13-step fine sweep around the winning peak. The similarity of patch p at "
    "depth d is the zero-mean normalised cross-correlation"
)
formula([
    ("ZNCC(", "up"), ("p", None), (", ", "up"), ("d", None), (") = Σ", "up"), ("q", "sub"),
    (" (", "up"), ("I", None), ("r", "sub"), ("(", "up"), ("q", None), (") − μ", "up"), ("r", "sub"),
    ("(", "up"), ("q", None), ("))(", "up"), ("I", None), ("k", "sub"), ("(", "up"), ("q′", None),
    (") − μ", "up"), ("k", "sub"), (") / (σ", "up"), ("r", "sub"), (" σ", "up"), ("k", "sub"),
    (" ", "up"), ("N", None), ("),", "up"),
], size=10.0, after=3.0)
para(
    "which is invariant to local brightness and contrast changes. The winning depth is refined with the sub-pixel parabola "
    "through the peak,"
)
formula([
    ("d", None), ("*", None), (" = ", "up"), ("d", None), ("i", "sub"), (" + ½(", "up"),
    ("c", None), ("i−1", "sub"), (" − ", "up"), ("c", None), ("i+1", "sub"), (") / (", "up"),
    ("c", None), ("i−1", "sub"), (" − 2", "up"), ("c", None), ("i", "sub"), (" + ", "up"),
    ("c", None), ("i+1", "sub"), (")·Δ", "up"), ("d", None), (",", "up"),
], size=10.0, after=3.0)
para(
    "followed by a joint bilateral filter guided by neural depth edges. A candidate is accepted when ZNCC ≥ 0.64 with "
    "contrast margin ≥ 0.10 and geometric consistency within 1.45 px / 3.0% across views. The network prior supplies the "
    "depth scale via a robust affine fit from prior depth to metric depth (scale a, offset b), whose offset is constrained to "
    "|b| ≤ 0.02 m⁻¹ (a pure scale when the offset is unconstrained), so the denser sweep cannot corrupt the metric "
    "calibration. Where the ZNCC peak is weak (sheet-of-paper texture), the estimate falls back to the prior with a lower "
    "prior-trust weight. All warps and correlations are custom Metal compute kernels in the bundle; no server is involved."
)
h2("3.5  Weighted TSDF, Marching Cubes and the surface pipeline")
para(
    "Refined depths from 24–32 keyframes are fused into a truncated signed distance field as in KinectFusion [6]: for each "
    "depth map k the voxel depth is projected through the pose and the running weighted mean is updated as"
)
formula([
    ("D", None), ("t+1", "sub"), ("(x) = (", "up"), ("W", None), ("t", "sub"), ("(x)", "up"), ("D", None),
    ("t", "sub"), ("(x) + ", "up"), ("w", None), ("k", "sub"), ("(x)", "up"), ("d", None), ("k", "sub"),
    ("(x)) / (", "up"), ("W", None), ("t", "sub"), ("(x) + ", "up"), ("w", None), ("k", "sub"), ("(x)),   ", "up"),
    ("W", None), ("t+1", "sub"), ("(x) = ", "up"), ("W", None), ("t", "sub"), ("(x) + ", "up"), ("w", None),
    ("k", "sub"), ("(x)", "up"),
], size=9.8, after=3.0)
para(
    "within a band ±τ. The final build integrates every pixel at 1.8 cm voxels and 5.4 cm truncation for rooms and 8 mm "
    "voxels and 2.4 cm truncation for objects. Marching Cubes [7] extracts the zero level set as a watertight triangle "
    "mesh (247,929 "
    "triangles for the AI room, 127,926 for the desk room, 221,172 for the desk object; 338,486 for the DA2 baseline room). "
    "Mesh post-processing removes floater islands, applies three Taubin λ/μ passes without shrinkage [22], snaps near-vertical "
    "wall segments to orthogonal planes, and re-projects triangles into the 1920×1440 raw_XX.jpg frames (pose + intrinsics) to "
    "bake a 2048² UV texture atlas for USDZ export (a 640×480 visibility z-buffer selects the best view per triangle; 39.1 MB "
    "USDZ for the AI room). Floorplans are produced by slicing the mesh horizontally above the floor, rasterising a top-down "
    "occupancy grid, fitting dominant wall lines by 2D Hough transform with orthogonal clustering, and exporting DXF, SVG and "
    "JSON. An early build added a two-tier scene tuner (Apple Vision/Accelerate telemetry plus an optional on-device "
    "LFM2.5-VL-450M Q4 policy via LeapSDK [19] at 1.5 Hz, ~3.5 s asynchronous). It was removed in the final build: it added a "
    "450M-parameter download and latency without an isolated accuracy gain; the shipped app uses two static user-selected "
    "profiles (Normal and AI-Assisted)."
)

# ============================================================================
h1("4  EXPERIMENTS")
h2("4.1  Data, protocol and metrics")
para(
    "All quantitative results use the TUM RGB-D benchmark [20]: freiburg1_room (32 keyframes) and freiburg1_desk (28 keyframes "
    "in room mode, 24 in object mode), with RGB, ground-truth depth, poses and intrinsics per keyframe. Every depth backend is "
    "evaluated on the same frames at its native CoreML input size through the same Swift harness (Tests/benchmark_internet.swift). "
    "Error is the median absolute error between the predicted depth map and the ground-truth depth in centimetres, with the "
    "90th percentile (p90) and the fraction of pixels within 5 cm where available. Latency is the CoreML depth-stage time per "
    "frame on the test Mac (M5, 16 GB), including input preprocessing and excluding model load. Reconstruction time is "
    "wall-clock capture-to-USDZ + CAD on the same Mac. 'Raw' denotes single-frame neural depth; 'GT-aligned' denotes an "
    "evaluation-only linear/Umeyama scale fit to the ground truth and is not available to the deployed app; 'MVS' denotes "
    "ZNCC-verified stereo points; 'Fused' is the full TSDF mesh surface."
)
para(
    "Protocol reproducibility and variance. All end-to-end results and the MoGe rows of Table 1 were re-run from the "
    "committed Dec 19, 2026 source with the Swift harness (compile and run commands are in docs/BENCHMARKS.md); accuracy was "
    "identical across repeated runs, while wall-clock timings varied up to ~1.5× with thermal state and CAD wall counts by ±1 "
    "(Hough clustering iterates hash-ordered sets; floor area is stable to ±0.1 m²). The DA3/DepthPro2-S rows and the "
    "rejected variants in Sec. 4.5 were recorded earlier in the project. Table 1 marks the rows that used the initial "
    "stretched-input protocol; only the MoGe-2 and MoGe-3 rows use the final aspect-true letterbox, and each backend "
    "otherwise keeps its native preprocessing and input resolution."
)
h2("4.2  Six CoreML depth priors on identical keyframes")
para(
    "Table 1 and Figure 2 report the depth-prior study; all rows share the same TUM keyframes and error metric, while "
    "DA3 and DepthPro2-S come from the initial stretched-input pass and the MoGe rows from the final letterboxed harness. "
    "Depth Anything V2 Metric Indoor Small drifts at room range: 63.2 cm on "
    "Room, 58.2 cm on Desk. DepthPro2-S is the fastest (27.8 ms) and improves to 8.2 cm on Room once ground-truth scale is "
    "applied, but its raw metric output, which is what the app receives, is 19.4 cm. DA3-Small-3views has no raw metric scale "
    "at all; its Umeyama-aligned scores are 20.9 cm (Room) and 7.9 cm (Desk) and its 3-view batch costs 91.3 ms/frame. MoGe-2 "
    "ViT-S has both the lowest raw error of the initial four and the smallest gap between raw and aligned error; with the "
    "final aspect-true letterbox its raw error is 11.1 cm (p90 36.7) on Room and 8.3 cm (p90 29.8) on Desk. The ViT-L prior "
    "reaches 8.5 / 8.6 cm raw (p90 29.7 / 25.9)."
)
para(
    "MoGe-3 (August 2026) [23] was released after our initial shootout. Its reference implementation depends on "
    "FlexGEMM/Triton and is CUDA-only, so we evaluated the community CoreML ViT-L conversion (FP16, 512×768 input, 633 MB "
    "weights, decoded as point map times the model's metric-scale head exactly as the MoGe-2 path). On the same harness it reaches raw 10.2 cm "
    "(p90 41.8) on Room and 7.5 cm (p90 24.7) on Desk — the best raw Desk score of all priors — at ≈0.3 s/frame (282–361 ms across runs), 3.5–3.8× the ViT-S depth stage. Its fused end-to-end result (Sec. 4.3: 9.7 / 3.3 cm) does not beat the older MoGe-2 ViT-L prior "
    "(8.1 / 3.1 cm) and costs ~3.7× the latency; the converter also documents a noisy per-frame metric-scale head that requires "
    "a per-frame scale solve in multi-frame fusion. MoGe-3 is therefore measured here but not shipped in the current build."
)
table(
    [
        ["Depth backend (CoreML)", "Input · size", "Latency / frame", "Room raw med. (p90)", "Desk raw med. (p90)", "Decision"],
        ["Depth Anything V2 Metric Indoor Small", "518×392 FP16 · 47 MB", "~50 ms", "63.2 cm (101.7)", "58.2 cm (89.2)", "Normal-tab baseline"],
        ["DA3-Small-3views (392²)", "3 views · 71.5 MB", "91.3 ms", "20.9 cm* (GT-aligned)", "7.9 cm* (GT-aligned)", "No native metric; slower"],
        ["DepthPro2-S (w4)", "640×360 · 51.4 MB", "27.8 ms", "19.4 (GT 8.2* aligned)", "17.4 (GT 5.0* aligned)", "Runner-up; weak metric scale"],
        ["MoGe-2 ViT-S Normal", "512×768 FP16 · 69 MB", "85–100 ms", "11.1 cm (36.7)", "8.3 cm (29.8)", "Shipped AI default"],
        ["MoGe-2 ViT-L Normal", "966×728 mixed · 738 MB", "—†", "8.5 cm (29.7)", "8.6 cm (25.9)", "Shipped HQ Room pass"],
        ["MoGe-3 ViT-L CoreML", "512×768 FP16 · 633 MB", "282–361 ms", "10.2 cm (41.8)", "7.5 cm (24.7)", "Measured; not shipped"],
    ],
    widths=[1.75, 1.35, 0.8, 1.25, 1.25, 1.35], font=7.7, head=7.7, center_cols=(2, 3, 4),
    cap="**Table 1.** CoreML depth priors on TUM RGB-D Room (32 views) and Desk (28 views), same keyframes, Apple Silicon Mac "
        "(M5). *GT-aligned values are an evaluation-only oracle (DA3 has no native metric scale). Latency is the CoreML depth stage per frame including preprocessing (model load excluded; ranges are observed across runs on the M5 Mac). DA3 and DepthPro2-S rows are from the initial "
        "model-selection pass with stretched input; MoGe-2 and MoGe-3 rows use the final aspect-true letterbox. † ViT-L rows "
        "use precomputed depth maps, so its CoreML cost is not included here.",
)
figure(ASSETS / "paper_fig2.png", 6.5,
       "**Figure 2.** Raw metric error (solid) versus ground-truth-aligned error (hatched) on TUM RGB-D Room and Desk. "
       "DA3-Small-3views has no raw metric output; DepthPro2-S and MoGe-2 do. MoGe-2 ViT-S combines the lowest native error of "
       "the initial shootout with the smallest raw-to-aligned gap; ViT-L and the community CoreML MoGe-3 ViT-L are shown for "
       "reference (updated letterbox, same harness).")
h2("4.3  End-to-end reconstruction on TUM RGB-D")
para(
    "Table 2 and Figure 3 report the full pipeline. With the Depth Anything V2 prior the current prior-centred sweep gives "
    "63.2 cm raw, 9.0 cm MVS-verified (21,042 points) and 18.1 cm fused on the room (16.8% ≤5 cm; 338,486 triangles, 12.3 m², 7.68 s). The DA2 baseline is worse under the narrowed sweep than under the earlier wide band (14.0 cm fused), "
    "because the [0.55, 1.75]·z0 band centred on a 63-cm prior clips the true surface at many pixels: the sweep assumes a "
    "calibrated prior. With the MoGe-2 ViT-S prior the same room gives raw 11.1 cm, MVS 5.1 cm (26,315 points), fused 10.0 cm (29.3% within 5 cm), 247,929 triangles and 11.2 m² in 8.26 s. The desk is the stronger scene: raw 8.3 cm, MVS "
    "3.0 cm (70,645 points), fused 3.6 cm (60.4% within 5 cm), 127,926 triangles and 5.5 m² in 6.44 s; the 24-view desk-object run gives 8.0 → 3.2 → 4.5 cm, 221,172 triangles and a 31.9 MB USDZ in 6.38 s (DA2 object: 59.5 → 3.1 → "
    "5.1 cm)."
)
para(
    "The ViT-L HQ prior improves both scenes further: Room raw 8.5 cm, MVS 4.9 cm (26,697 points), fused 8.1 cm (33.3% ≤5 cm), "
    "247,113 triangles and 11.6 m²; Desk raw 8.6 cm, MVS 3.0 cm (69,377 points), fused 3.1 cm (63.7% ≤5 cm), 130,544 triangles and 5.9 m². Those two rows use precomputed ViT-L depth maps, so their printed totals exclude "
    "the CoreML prior. The community CoreML MoGe-3 ViT-L prior gives Room 10.2 → 5.0 → 9.7 cm (257,471 triangles, 11.7 m², 15.04 s total including 10.80 s CoreML) and Desk 7.5 → 3.0 → 3.3 cm (129,840 triangles, 5.8 m², 14.44 s including 10.10 s CoreML)."
)
table(
    [
        ["Scene · views · mode", "Prior", "Raw", "MVS (pts)", "Fused (≤5 cm)", "Mesh · USDZ", "Area", "Time"],
        ["Room 32 · room", "DA2 Normal", "63.2", "9.0 (21,042)", "18.1 (16.8%)", "338,486 · 47.4 MB", "12.3 m²", "7.68 s"],
        ["Room 32 · room", "AI ViT-S", "11.1", "5.1 (26,315)", "10.0 (29.3%)", "247,929 · 39.1 MB", "11.2 m²", "8.26 s"],
        ["Room 32 · room", "AI ViT-L HQ", "8.5", "4.9 (26,697)", "8.1 (33.3%)", "247,113 · 39.0 MB", "11.6 m²", "4.57 s†"],
        ["Room 32 · room", "AI MoGe-3 ViT-L", "10.2", "5.0 (26,581)", "9.7 (30.3%)", "257,471 · 40.0 MB", "11.7 m²", "15.04 s‡"],
        ["Desk 28 · room", "DA2 Normal", "58.2", "3.4 (70,750)", "6.2 (44.3%)", "222,110 · 34.6 MB", "6.5 m²", "7.26 s"],
        ["Desk 28 · room", "AI ViT-S", "8.3", "3.0 (70,645)", "3.6 (60.4%)", "127,926 · 25.9 MB", "5.5 m²", "6.44 s"],
        ["Desk 28 · room", "AI ViT-L HQ", "8.6", "3.0 (69,377)", "3.1 (63.7%)", "130,544 · 26.2 MB", "5.9 m²", "4.19 s†"],
        ["Desk 28 · room", "AI MoGe-3 ViT-L", "7.5", "3.0 (70,710)", "3.3 (62.1%)", "129,840 · 26.1 MB", "5.8 m²", "14.44 s‡"],
        ["Desk 24 · object", "DA2 Normal", "59.5", "3.1 (92,557)", "5.1 (49.4%)", "212,590 · 31.2 MB", "0.9 m²", "5.03 s"],
        ["Desk 24 · object", "AI ViT-S", "8.0", "3.2 (67,044)", "4.5 (52.8%)", "221,172 · 31.9 MB", "0.9 m²", "6.38 s"],
    ],
    widths=[0.95, 0.85, 0.45, 0.85, 0.8, 1.05, 0.65, 0.65], font=7.5, head=7.5, center_cols=(2, 3, 4, 6, 7),
    cap="**Table 2.** End-to-end TUM RGB-D results. Raw = single-frame prior; MVS = ZNCC-verified stereo points; Fused = full "
        "TSDF mesh surface (median depth error against ground truth); Area = floorplan occupancy area. Time = sum of CoreML "
        "depth stage, Metal MVS, TSDF, mesh/USDZ and CAD stages (model load excluded; wall-clock on the 16 GB M5 Mac varied "
        "with thermal state, 5–8 s for the shipped configurations). † Precomputed ViT-L depths: the CoreML prior is excluded "
        "from Time. ‡ Includes the MoGe-3 CoreML stage (10.80 s Room, 10.10 s Desk). USDZ sizes are decimal MB.",
)
figure(ASSETS / "paper_fig3.png", 6.55,
       "**Figure 3.** Outputs of the pipeline on TUM RGB-D: textured USDZ mesh previews for (a) Room, (b) Desk room mode, "
       "(c) Desk object mode, and (d) the top-down orthographic underlay with the CAD floorplan summary from (a). Numbers under "
       "each panel are medians in cm: raw · MVS · fused.")
h2("4.4  Device result on iPhone 17")
para(
    "The Release app was also run on the iPhone 17 test device. Seven scans were recorded during development; we report the "
    "single best completed room scan, named Floor 2, because it is the only device run whose mesh is a complete room "
    "(Figure 4). It used 15 frames in a 35.7 s app-recorded session and produced 153,279 triangles, a 15.2 MB USDZ, and a "
    "top-down floorplan covering 12.9 m² (3.92 × 4.72 m) with 52 exported wall segments. That scan was recorded with the "
    "AI-assisted MoGe-2 ViT-S build; the final build adds the optional ViT-L HQ Room pass and the engine-upgrade parameters. "
    "No ground-truth depth exists for these scans, so no error metric is computed and the scan is qualitative evidence only. "
    "The other six device runs were four object scans (0.09–0.25 m²) and two partial room attempts (0.36 and 2.35 m²) with "
    "incomplete meshes; they are development artefacts and support no claim. The Floor 2 scan shows the complete on-device "
    "path (ARKit capture, CoreML prior, Metal MVS, TSDF, USDZ and floorplan export) running on the phone; per-stage iPhone "
    "timings and accuracy remain open (Table 4)."
)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(2)
p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(ASSETS / "phone_floor2.jpg"), width=Inches(3.15))
cp = doc.add_paragraph(); cp.paragraph_format.space_after = Pt(8)
for i, seg in enumerate(("**Figure 4.** Device result on iPhone 17: the app's preview of scan 'Floor 2' (15 frames, 35.7 s, "
                         "12.9 m², 153,279 triangles, USDZ 15.2 MB). No ground-truth depth exists for this scan; it is a "
                         "qualitative device run, not an accuracy measurement.").split("**")):
    r = cp.add_run(seg); r.font.size = Pt(8.7); r.bold = (i % 2 == 1); r.font.color.rgb = MUT
h2("4.5  What the components contribute")
para(
    "Table 3 summarises what the evidence separates. The depth prior dominates raw error: swapping Depth Anything V2 for "
    "MoGe-2 ViT-S moves room raw error from 63.2 to 11.1 cm and fused from 18.1 to 10.0 cm (desk fused 6.2 to 3.6 cm). The "
    "engine-upgrade bundle (aspect-true letterbox, 96-step prior-centred sweep, pure-scale calibration, finer TSDF) was "
    "measured on the same keyframes: room raw 13.3 → 11.1 cm, MVS 5.6 → 5.1 cm, fused 14.9 → 10.0 cm, and desk raw 10.3 → "
    "8.3 cm, fused 4.1 → 3.6 cm. The MVS stage then dominates accuracy on textured scenes: it cuts raw error 2.2× on Room "
    "(11.1 → 5.1 cm) and 2.8× on Desk (8.3 → 3.0 cm). The MVS-versus-fused difference is also informative: accurate ZNCC points "
    "(5.1 cm) coexist with a 10.0 cm all-surface error on the room, which localises the remaining error in the low-texture "
    "regions that the prior fills. The ViT-L HQ pass improves fused room error to 8.1 cm and desk to 3.1 cm; the MoGe-3 "
    "ViT-L conversion achieves the best raw desk error (7.5 cm) but trails ViT-L on fused room error at ~3.7× the depth latency. The un-isolated tuner row is recorded as a removed prototype, and Table 4 lists the failure modes with their "
    "status."
)
table(
    [
        ["Change", "Setting compared", "Room (raw / MVS / fused)", "Desk (raw / MVS / fused)", "What it shows"],
        ["Depth prior", "DA2 Normal vs MoGe-2 ViT-S", "63.2 / 9.0 / 18.1 → 11.1 / 5.1 / 10.0", "58.2 / 3.4 / 6.2 → 8.3 / 3.0 / 3.6", "Prior sets raw error and feeds the sweep band (5.7× room raw gain)"],
        ["Engine upgrade bundle", "stretched input + wide sweep → letterbox + 96-step sweep + |b|≤0.02 + finer TSDF", "13.3 / 5.6 / 14.9 → 11.1 / 5.1 / 10.0", "10.3 / 3.1 / 4.1 → 8.3 / 3.0 / 3.6", "Measured single bundle; removes the room fused regression"],
        ["HQ prior", "AI ViT-S vs AI ViT-L HQ", "11.1 / 5.1 / 10.0 → 8.5 / 4.9 / 8.1", "8.3 / 3.0 / 3.6 → 8.6 / 3.0 / 3.1", "Better fused geometry; 738 MB prior, Room pass only"],
        ["Newest prior", "MoGe-3 ViT-L community CoreML", "10.2 / 5.0 / 9.7 at ≈0.3 s/fr", "7.5 / 3.0 / 3.3 at ≈0.3 s/fr", "Best raw desk; ~3.7× latency; fused does not beat ViT-L HQ"],
        ["MVS stage", "Raw vs MVS-verified (MoGe-2 ViT-S)", "11.1 → 5.1 cm (2.2×)", "8.3 → 3.0 cm (2.8×)", "Classical stereo carries textured accuracy"],
        ["Mesh surface metric", "MVS points vs full TSDF surface", "5.1 vs 10.0 cm (29.3% ≤5 cm)", "3.0 vs 3.6 cm (60.4% ≤5 cm)", "Room gap localises error in textureless walls"],
        ["Scene tuner prototype", "Vision telemetry ± LFM2.5-VL-450M vs static profiles", "Implemented in early build; removed", "—", "450M-param download and latency for no isolated gain"],
    ],
    widths=[0.9, 1.55, 1.35, 1.35, 1.55], font=7.6, head=7.6,
    cap="**Table 3.** Component summary. Quantified rows are measured on identical keyframes; the engine-upgrade row is a "
        "four-part bundle measured as a whole (Sec. 3.4); the tuner prototype was removed and is not ablated against static "
        "profiles.",
)
para(
    "Negative results and rejected variants. Test-time horizontal-flip averaging improved raw room error 11.1 → 10.1 cm "
    "and desk 8.3 → 8.2 cm at a 2× CoreML cost and was left off. A 640×480 MVS grid with 5×5 patches degraded room MVS to "
    "7.7 cm. Relaxing ZNCC thresholds while keeping the earlier wide sweep hurt room fused error to 13.0 cm and was reverted. "
    "The two-tier VLM tuner prototype and the MoGe-3 prior (Sec. 4.2) were rejected on cost/latency grounds. These rejections "
    "are part of the result: a configuration shipped only after it beat its cheaper alternative."
)
h2("4.6  Failure analysis: the first room-mode build")
para(
    "Three failures were found and fixed when the v3 engine was moved from objects to rooms. F1, zero-baseline rotation "
    "keyframes: the earlier rule captured a frame every 0.65 m or on any 16° wrist rotation; rotating in place gives no "
    "parallax and walls collapse, so it was replaced by 0.24 m spacing with translation-gated rotation (Sec. 3.2, up to 28 "
    "keyframes). F2, portrait border smear: CIImage clampedToExtent() stretched border pixels across the landscape CoreML "
    "tensor and produced striped walls; black letterboxing with a 2 px inset removed the artefact. F3, prior sensitivity and "
    "schedule tuning: the narrowed prior-centred band improves accuracy when the prior is metric (room fused 10.0 cm) but "
    "degrades the weak Depth Anything V2 baseline (18.1 cm versus 14.0 cm with the wide band), and a two-tier scene tuner "
    "prototype (Vision telemetry plus an on-device LFM2.5-VL-450M policy at 1.5 Hz) was removed in the final build because it "
    "added a 450M-parameter download and asynchronous latency without a measured accuracy gain. Static per-mode profiles are "
    "used instead. Current failure modes are listed in Table 4."
)

# ============================================================================
h1("5  DISCUSSION")
h2("5.1  What the depth comparison says")
para(
    "The six-prior table separates three properties that are often conflated: speed, sharpness and metric scale. DepthPro2-S "
    "is fastest and sharp; its raw scale is off by 19.4 cm on the room, and a ground-truth alignment is needed to see 8.2 cm. "
    "Depth Anything 3 is a multi-view model whose native output has no absolute scale at 392 px, so its 20.9 cm is an alignment "
    "oracle rather than a deployment number. Depth Anything V2 is the weakest metric estimator at room range. MoGe-2 ViT-S is "
    "the only initial model whose native output is competitive with its own aligned version (11.1 cm raw), and the residual "
    "p90 of 36.7 cm shows how far a single image still is from a measurement. The ViT-L HQ prior reaches 8.5 cm raw / 8.1 cm "
    "fused; MoGe-3 ViT-L reaches 10.2 / 9.7 cm on Room and the best raw Desk score (7.5 cm), but at ≈0.3 s/frame versus ~90 ms and with a documented noisy scale head. This is why the system treats the network as a prior: it proposes depth within "
    "a band, and geometry decides."
)
h2("5.2  Learned prior versus ten years of geometry")
para(
    "A fair description of PhotoPhantom is: the geometry stages are classical and reused, and the learned contribution is the "
    "depth prior and the failed-area handling. SfM or visual-inertial poses [1, 2, 21], patch or sweep MVS [3–5], TSDF fusion "
    "[6] and Marching Cubes [7] are ten to forty years old, and our ZNCC cost is the classical normalised correlation that "
    "Hirschmüller and Scharstein [18] evaluate as a baseline. The parts that were not available a decade ago on a phone are a "
    "metric point-map network that runs in ~85–100 ms on the Neural Engine (and a 738 MB ViT-L pass for higher-quality rooms), and "
    "a GPU shader pipeline that can sweep depth bands for 28 keyframes inside the app. The measured split is two-sided: on the "
    "desk the classical stereo stage removes about 64% of the prior error (8.3 → 3.0 cm), while on blank walls the network "
    "supplies the surface that no matching cost can recover. Presenting either half alone would misrepresent the result."
)
h2("5.3  Temporal state in single-frame priors")
para(
    "A common point of confusion is whether a ViT-based depth model is temporal. The original ViT [16] processes one image's "
    "patch tokens with no recurrence or hidden state, and MoGe-2 [15] is a single-frame model of that family: one RGB image in, "
    "a point map and metric scale out, with no previous frame entering the computation. Some 2026 vision models are multi-frame "
    "or streaming: DUSt3R and VGGT attend over several views [10, 11], Depth Anything 3 accepts any number of views [13], Depth "
    "Pro 2 has a temporally consistent video mode [12], LingBot-Map streams with a paged KV memory [17], and MoGe-3 refines the "
    "point map with sparse volumetric lifting [23]. PhotoPhantom places temporal context where it is cheap and metric: ARKit "
    "supplies the trajectory, plane-sweep MVS compares the current frame against 5–8 neighbouring keyframes with exact planar "
    "homographies, and the TSDF averages the result. The single-frame network can therefore be exchanged for a multi-view or "
    "video prior later without changing the geometry stages; our MoGe-3 CoreML measurement is a first step in that direction."
)
h2("5.4  Limitations and threats to validity")
para(
    "Table 4 lists the state of each claim. We separate four standard threat classes:"
)
bullet([
    [("Construct validity. ", True),
     "The deployment score is raw single-frame error; GT-aligned and Umeyama scores are oracles and are labelled as such. "
     "The fused-mesh metric scores all surfaces, including textureless walls where ground truth is sparse, so the "
     "MVS-versus-fused gap localises error rather than contradicting stereo accuracy."],
    [("Internal validity. ", True),
     "The engine upgrade is measured as a four-part bundle (letterbox, sweep, calibration, TSDF), not one variable at a time; "
     "the initial shootout rows (DA3, DepthPro2-S) use a different preprocessing pass than the MoGe rows (Table 1 footnote); "
     "wall counts vary by ±1 between runs; timings vary with thermal state; and the ViT-L rows use precomputed depths. "
     "Causal attribution to individual sub-changes is therefore limited."],
    [("External validity. ", True),
     "Only two TUM sequences (room, desk) and one desk-object run are measured, all on an M5 Mac; device accuracy, end-to-end "
     "iPhone latency, thermal behaviour and the separate CoreML versus Metal cost on the iPhone were not measured, and "
     "Sec. 4.4 is qualitative. Mirrors, glass, dark reflective floors, thin structures and multi-room ARKit drift are "
     "untested; MoGe-3 is a single community CoreML conversion."],
    [("Conclusion validity. ", True),
     "Accuracy was identical across repeated runs, but conclusions rest on medians from single deterministic runs without "
     "confidence intervals or per-scene variance; no learned architecture is proposed — the contribution is the integrated "
     "on-device system, the controlled six-prior comparison and the measured prior–geometry split. Finally, this is a "
     "single-author technical report written for a Computer Vision final project."],
])
table(
    [
        ["Failure / trigger", "Mechanism", "Observed or expected behaviour", "Status / mitigation"],
        ["Blank drywall or white ceiling", "No texture gradient: ZNCC peak is flat at every depth", "Prior dominates; TSDF fills a smooth wall", "Mitigated in design: prior trust, planar snap; not ablated"],
        ["Direct glare and wet highlights", "Specular pixels break patch similarity between views", "Local ZNCC drop; prior fallback", "Expected; static thresholds; unmeasured"],
        ["Mirror, window glare, dark glass", "Reflection moves with the camera; stereo sees a virtual surface", "Wrong depth behind the surface", "Not solved; out of current scope"],
        ["Pure in-place rotation", "Baseline B → 0 so disparity d → 0 for all Z", "Walls collapse to infinity (v3 failure F1)", "Fixed by 0.24 m translation-gated keyframes"],
        ["Weak prior under narrow sweep", "[0.55, 1.75] band centred on a 63 cm DA2 prior clips the true surface", "Room fused 18.1 cm vs 14.0 cm with earlier wide band", "Narrow band trades robustness for accuracy; gate prior quality"],
        ["MoGe-3 metric scale", "Converter reports a noisy per-frame metric-scale head; harness has no per-frame solve", "Raw 10.2 / 7.5 cm; fused 9.7 / 3.3 cm; not shipped", "Needs per-frame scale/shift solve (future work)"],
        ["Long multi-room walk", "ARKit VIO drift; no loop closure or bundle adjustment", "Accumulating pose error in mesh and plan", "Not solved; pose-graph loop closure is future work"],
        ["iPhone end-to-end latency", "CoreML + Metal + ViT-L HQ untimed on device; thermal drift unknown", "Expected within Mac range; not established", "Open measurement"],
        ["Scene tuner prototype (removed)", "Vision telemetry + LFM2.5-VL-450M Q4 policy at 1.5 Hz", "450M-param download + ~3.5 s async; no measured gain", "Removed from final build"],
    ],
    widths=[1.15, 1.85, 1.75, 1.65], font=7.7, head=7.7,
    cap="**Table 4.** Failure modes and evidence status. Rows labelled 'expected' are design reasoning, not measurements.",
)

# ============================================================================
h1("6  CONCLUSION")
para(
    "PhotoPhantom shows on real TUM RGB-D data what a single-frame metric prior adds to a classical multi-view pipeline on a "
    "non-LiDAR smartphone. A MoGe-2 ViT-S prior lowers raw room-depth error from 63.2 cm to 11.1 cm (5.7×) compared with a "
    "Depth Anything V2 baseline and is the strongest native-metric model of the initial four-backend shootout; a Metal "
    "plane-sweep ZNCC MVS stage then lowers error to 5.1 cm (room) and 3.0 cm (desk), and weighted TSDF fusion yields textured meshes and 6–7 wall vector floorplans in 5.0–8.3 s on the Mac (fused 10.0 and 3.6 cm). The optional MoGe-2 ViT-L HQ Room "
    "pass improves fused error to 8.1 and 3.1 cm, and a first CoreML evaluation of the newer MoGe-3 ViT-L prior reaches 10.2 / "
    "7.5 cm raw and 9.7 / 3.3 cm fused at ≈0.3 s per frame; it is promising for the next HQ pass once its per-frame scale "
    "behaviour is solved. The same pipeline ran end-to-end on the iPhone 17 for a qualitative 15-frame room scan. The prior "
    "and the geometry play different roles: the network fills the textureless parts, and the decade-old stereo stage supplies "
    "the centimetre accuracy on textured surfaces. The open work is end-to-end latency measurement on the iPhone 17, a "
    "per-frame scale solve for MoGe-3, loop closure for multi-room scans and a principled treatment of mirrors and glass."
)

# ============================================================================
h1("DATA, CODE AND ASSISTANCE")
para(
    "TUM RGB-D benchmark [20] was used for evaluation only and is not redistributed. Code, the Swift benchmark harness and "
    "CoreML evaluation scripts are at github.com/m0vs7n3/photophantom. On-device models: MoGe-2 ViT-S Normal FP16 (69 MB, "
    "community CoreML conversion), MoGe-2 ViT-L Normal mixed FP16 (738 MB package, community conversion), Depth Anything V2 "
    "Metric Indoor Small FP16 (47 MB). Evaluated but not shipped: DepthPro2-S w4 (51.4 MB), DA3-Small-3views 392 px (71.5 MB), "
    "MoGe-3 ViT-L community CoreML FP16 (633 MB). MoGe weights are released under CC BY-NC-SA 4.0 (non-commercial); the "
    "community conversions are distributed under their repository licences (MIT for the ebowwa and Kaziko packages). A "
    "two-tier VLM tuner prototype (LFM2.5-VL-450M via LeapSDK) was removed before the final build. An AI coding assistant "
    "(OpenCode) helped implement the iOS pipeline and harness, run the benchmark suite, and draft figures and text; the author "
    "set the scope, ran the device build and install, verified the measurements and is responsible for all claims."
)

h1("REFERENCES")
REFS = [
    ("[1] N. Snavely, S. M. Seitz, R. Szeliski. “Photo Tourism: Exploring Photo Collections in 3D.” ACM Trans. on Graphics (SIGGRAPH), 25(3): 835–846, 2006.", "https://phototour.cs.washington.edu/Photo_Tourism.pdf"),
    ("[2] J. L. Schönberger, J.-M. Frahm. “Structure-from-Motion Revisited.” CVPR 2016, pp. 4104–4113.", "https://doi.org/10.1109/CVPR.2016.445"),
    ("[3] Y. Furukawa, J. Ponce. “Accurate, Dense, and Robust Multiview Stereopsis.” CVPR 2007; IEEE TPAMI 32(8): 1362–1376, 2010.", "https://doi.org/10.1109/TPAMI.2009.161"),
    ("[4] R. T. Collins. “A Space-Sweep Approach to True Multi-Image Matching.” CVPR 1996, pp. 358–363.", "https://ieeexplore.ieee.org/document/517097/"),
    ("[5] M. Bleyer, C. Rhemann, C. Rother. “PatchMatch Stereo — Stereo Matching with Slanted Support Windows.” BMVC 2011.", "https://publik.tuwien.ac.at/files/PubDat_207095.pdf"),
    ("[6] R. A. Newcombe et al. “KinectFusion: Real-Time Dense Surface Mapping and Tracking.” ISMAR 2011, pp. 127–136.", "https://doi.org/10.1109/ISMAR.2011.6092378"),
    ("[7] W. E. Lorensen, H. E. Cline. “Marching Cubes: A High Resolution 3D Surface Construction Algorithm.” Computer Graphics (SIGGRAPH), 21(4): 163–169, 1987.", "https://doi.org/10.1145/37401.37422"),
    ("[8] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao. “Depth Anything V2.” NeurIPS 2024. arXiv:2406.09414.", "https://arxiv.org/abs/2406.09414"),
    ("[9] A. Bochkovskii, A. Delaunoy, H. Germain, M. Santos, Y. Zhou, S. R. Richter, V. Koltun. “Depth Pro: Sharp Monocular Metric Depth in Less Than a Second.” ICLR 2025. arXiv:2410.02073.", "https://arxiv.org/abs/2410.02073"),
    ("[10] S. Wang, V. Leroy, Y. Cabon, B. Chidlovskii, J. Revaud. “DUSt3R: Geometric 3D Vision Made Easy.” CVPR 2024. arXiv:2312.14132.", "https://arxiv.org/abs/2312.14132"),
    ("[11] J. Wang, M. Chen, N. Karaev, A. Vedaldi, C. Rupprecht, D. Novotny. “VGGT: Visual Geometry Grounded Transformer.” CVPR 2025. arXiv:2503.11651.", "https://arxiv.org/abs/2503.11651"),
    ("[12] P. Hu, M. Mihajlovic, L. Duong, L. Lipson, W. Dong, A. Delaunoy, S. R. Richter, V. Koltun. “Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth.” arXiv:2611.26603, 2026.", "https://arxiv.org/abs/2611.26603"),
    ("[13] H. Lin, S. Chen, J. H. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, B. Kang. “Depth Anything 3: Recovering the Visual Space from Any Views.” arXiv:2511.10647, 2025.", "https://arxiv.org/abs/2511.10647"),
    ("[14] R. Wang et al. “MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision.” CVPR 2025. arXiv:2410.19115.", "https://arxiv.org/abs/2410.19115"),
    ("[15] R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, J. Yang. “MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.” arXiv:2507.02546, 2025.", "https://arxiv.org/abs/2507.02546"),
    ("[16] A. Dosovitskiy et al. “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.” ICLR 2021. arXiv:2010.11929.", "https://arxiv.org/abs/2010.11929"),
    ("[17] L.-Z. Chen, J. Gao, Y. Chen, K. L. Cheng, Y. Sun et al. “LingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction.” ECCV 2026. arXiv:2604.14141.", "https://arxiv.org/abs/2604.14141"),
    ("[18] H. Hirschmüller, D. Scharstein. “Evaluation of Stereo Matching Costs on Images with Radiometric Differences.” IEEE TPAMI 31(9): 1582–1599, 2009.", "https://doi.org/10.1109/TPAMI.2008.221"),
    ("[19] Liquid AI. “LFM2.5-VL-450M.” Model card, 2026 (tuner prototype only; removed from final build).", "https://huggingface.co/LiquidAI/LFM2.5-VL-450M"),
    ("[20] J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” IEEE/RSJ IROS 2012, pp. 573–580.", "https://doi.org/10.1109/IROS.2012.6385773"),
    ("[21] C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, J. D. Tardós. “ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM.” IEEE Trans. on Robotics, 37(6), 2021.", "https://arxiv.org/abs/2007.11898"),
    ("[22] G. Taubin. “Curve and Surface Smoothing Without Shrinkage.” ICCV 1995, pp. 852–857.", "https://doi.org/10.1109/ICCV.1995.466848"),
    ("[23] L. Kong, R. Li, R. Wang, S. Xu, C. Yao, J. Xiang, J. Yang. “Fine-Detail Monocular Geometry Estimation with Self-Guided Sparse Volumetric Refinement (MoGe-3).” arXiv:2607.17967, 2026.", "https://arxiv.org/abs/2607.17967"),
]
for text, url in REFS:
    ref_p(text, url)

cp = doc.core_properties
now = dt.datetime(2026, 12, 19, 13, 10, 0)
cp.title = "PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone"
cp.author = "Murod Olimjonov"; cp.last_modified_by = "Murod Olimjonov"
cp.subject = "Computer Vision final project — technical report"
cp.keywords = "PhotoPhantom; non-LiDAR; metric depth prior; MoGe-2; MoGe-3; ViT; plane-sweep MVS; ZNCC; TSDF; Marching Cubes; CAD floorplan; TUM RGB-D; CoreML; Metal"
cp.created = now; cp.modified = now; cp.revision = 3

doc.save(str(OUT_DOCX))
print("Wrote", OUT_DOCX, f"({OUT_DOCX.stat().st_size // 1024} KB)")
r = subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DOCX.parent), str(OUT_DOCX)],
                   capture_output=True, text=True, timeout=180)
if OUT_PDF.exists():
    print("Wrote", OUT_PDF, f"({OUT_PDF.stat().st_size // 1024} KB)")
else:
    print("PDF conversion failed:", r.stderr[-400:]); sys.exit(1)
