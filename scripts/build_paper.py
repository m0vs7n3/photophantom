#!/usr/bin/env python3
"""Build the PhotoPhantom research paper (DOCX + PDF).

Output: ~/Downloads/PhotoPhantom_Research_Paper.docx / .pdf
"""
import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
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
ACC = RGBColor(0x0E, 0x5C, 0x8A)

doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.left_margin = sec.right_margin = Cm(1.9)
sec.top_margin = Cm(2.0)
sec.bottom_margin = Cm(1.8)
AVAIL = (sec.page_width - sec.left_margin - sec.right_margin) / 914400  # inches


# --------------------------------------------------------------- base styles
def style_base():
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.font.color.rgb = INK
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Calibri")
    pf = st.paragraph_format
    pf.space_after = Pt(5)
    pf.line_spacing = 1.12
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def h1(text, before=16, after=6):
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(13.5)
    r.bold = True
    r.font.color.rgb = INK
    return p


def h2(text, before=10, after=3):
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.bold = True
    r.font.color.rgb = TEAL
    return p


def para(runs, size=10.5, italic=False, align=None, after=5, before=0, color=INK, line=1.12):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(before)
    pf.line_spacing = line
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align is None else align
    if isinstance(runs, str):
        runs = [(runs, None, None)]
    for seg in runs:
        text = seg[0]
        bold = seg[1] if len(seg) > 1 else None
        it = seg[2] if len(seg) > 2 else None
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.italic = italic if it is None else it
        if bold is not None:
            r.bold = bold
        r.font.color.rgb = color
    return p


def small(text, color=MUT, size=9.2):
    return para(text, size=size, color=color, after=6, align=WD_ALIGN_PARAGRAPH.LEFT)


def _borders_nil(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "nil"); b.append(x)
    tblPr.append(b)


def _margins(cell, t=28, b=28, l=58, r=58):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", t), ("left", l), ("bottom", b), ("right", r)):
        x = OxmlElement(f"w:{tag}"); x.set(qn("w:w"), str(val)); x.set(qn("w:type"), "dxa"); mar.append(x)
    tcPr.append(mar)


def _bottom(cell, color, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    bd = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom"); b.set(qn("w:val"), "single"); b.set(qn("w:sz"), str(sz)); b.set(qn("w:space"), "0"); b.set(qn("w:color"), color)
    bd.append(b); tcPr.append(bd)


def caption(text, size=8.8):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    parts = text.split("**")
    for i, seg in enumerate(parts):
        r = p.add_run(seg)
        r.font.size = Pt(size)
        r.bold = (i % 2 == 1)
        r.font.color.rgb = MUT
        r.italic = (i % 2 == 0) and False
    return p


def table(rows, widths, font=8.2, head=8.0, first_bold=True, bold_rows=(), align_right_cols=(),
          band_rows=(), note=None, head_color="126768"):
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    scale = AVAIL / sum(widths)
    widths = [w * scale for w in widths]
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _borders_nil(tbl)
    for ri, row in enumerate(rows):
        tr = tbl.rows[ri]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.width = Inches(widths[ci])
            _margins(cell)
            tcPr = cell._tc.get_or_add_tcPr()
            if ri == 0:
                shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "E9F1F1"); tcPr.append(shd)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(1.2)
            p.paragraph_format.line_spacing = 1.02
            if ci in align_right_cols and ri > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if ri < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(val))
            r.font.size = Pt(head if ri == 0 else font)
            r.bold = ri == 0 or ri in bold_rows or (ci == 0 and first_bold and ri > 0)
            if ri == 0:
                r.font.color.rgb = TEAL
                _bottom(cell, head_color, 6)
            else:
                _bottom(cell, "D3E1E1", 4)
                if ri in band_rows:
                    p.runs[0].font.highlight_color = None
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = False
    if note:
        small(note)
    return tbl


def figure(path, width_in, cap):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.paragraph_format.space_after = Pt(9)
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for i, seg in enumerate(cap.split("**")):
        r = cp.add_run(seg)
        r.font.size = Pt(8.8)
        r.bold = (i % 2 == 1)
        r.font.color.rgb = MUT
    return cp


def ref_p(text, url):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(2.5)
    pf.line_spacing = 1.05
    pf.left_indent = Cm(0.6)
    pf.first_line_indent = Cm(-0.6)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text + " ")
    r.font.size = Pt(8.8); r.font.color.rgb = INK
    rid = p.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
    run = OxmlElement("w:r"); rPr = OxmlElement("w:rPr")
    rs = OxmlElement("w:rStyle"); rs.set(qn("w:val"), "Hyperlink"); rPr.append(rs)
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "17"); rPr.append(sz)
    run.append(rPr)
    t = OxmlElement("w:t"); t.text = url.replace("https://", "").replace("http://", "")
    run.append(t); h.append(run); p._p.append(h)
    return p


def add_page_number_footer():
    ft = sec.footer
    p = ft.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    r = p.add_run("PhotoPhantom — Technical Report (draft v1.0)  ·  ")
    r.font.size = Pt(8); r.font.color.rgb = MUT
    fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
    rr = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rpr.append(sz)
    col = OxmlElement("w:color"); col.set(qn("w:val"), "586573"); rpr.append(col)
    rr.append(rpr); tt = OxmlElement("w:t"); tt.text = "1"; rr.append(tt); fld.append(rr)
    p._p.append(fld)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    rh = hp.add_run("PHOTOPHANTOM  /  NON-LIDAR 3D RECONSTRUCTION FROM A PHONE")
    rh.font.size = Pt(7.5); rh.font.color.rgb = MUT; rh.bold = True


# ============================================================================
style_base()
add_page_number_footer()

# ---------------------------------------------------------------- title block
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("PhotoPhantom: On-Device 3D Reconstruction from a Non-LiDAR Smartphone Using a Single-Frame Metric Depth Prior and GPU Plane-Sweep Multi-View Stereo")
r.font.size = Pt(19); r.bold = True; r.font.color.rgb = INK

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("m0vs7n3"); r.font.size = Pt(11); r.bold = True; r.font.color.rgb = INK
r2 = p.add_run("  ·  Computer Vision Final Project, Central Asian University, Tashkent, Uzbekistan  ·  Supervisor: Ibragim Atadjanov")
r2.font.size = Pt(9.5); r2.font.color.rgb = MUT

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(10)
r = p.add_run("Technical report draft v1.0  ·  17 December 2026  ·  github.com/m0vs7n3/photophantom")
r.font.size = Pt(9); r.font.color.rgb = MUT

# ---------------------------------------------------------------- abstract box
tbl = doc.add_table(rows=1, cols=1)
_borders_nil(tbl)
cell = tbl.cell(0, 0); cell.width = Inches(AVAIL)
_margins(cell, 90, 90, 130, 130)
tcPr = cell._tc.get_or_add_tcPr()
shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "EEF4F5"); tcPr.append(shd)
ab = cell.paragraphs[0]
ab.paragraph_format.space_after = Pt(4)
ab.paragraph_format.line_spacing = 1.1
ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
ra = ab.add_run("Abstract—"); ra.bold = True; ra.font.size = Pt(9.5); ra.font.color.rgb = TEAL
rt = ab.add_run(
    "Depth from a single photograph has no geometric scale: classical multi-view stereo recovers metric shape only when camera "
    "motion supplies a baseline and matched texture, while the 2025–26 monocular geometry models that finally switched from "
    "affine-invariant to metric point maps are fast on the Neural Engine yet still drift by decimetres at room scale. This report "
    "takes the first integrated on-device study of that trade-off on a stock, non-LiDAR iPhone 17. PhotoPhantom pairs ARKit "
    "visual-inertial poses with MoGe-2 (ViT-S, Normal variant) as a single-frame, metric depth prior, then uses custom Metal "
    "plane-sweep multi-view stereo with zero-mean normalised cross-correlation (ZNCC) as a geometric verifier over five to eight "
    "neighbours, followed by weighted TSDF fusion, Marching Cubes, planar wall snapping and a vector CAD floorplan export. We "
    "compare four CoreML depth backends on two TUM RGB-D sequences under one fixed, ground-truth protocol. The MoGe-2 prior "
    "cuts median raw room depth error from 63.2 cm (Depth Anything V2 Metric Small indoor) to 13.4 cm (4.7×; p90 40.3 cm); "
    "DA3-Small-3views scores 20.9 cm and DepthPro2-S 19.4 cm raw, or 8.2 cm once scale is aligned. Adding GPU plane-sweep MVS "
    "lowers error to 5.6 cm (room) and 3.1 cm (desk), with fused mesh errors of 11.0 cm and 3.7 cm and vector floorplans of 7 walls "
    "(10.0 m²) and 4 walls (5.6 m²); every stage runs on the Mac in 3.8–12.2 s. Because the field's even-non-AI answer to "
    "textureless surfaces is multi-scale matching-cost robustness (Hirschmüller & Scharstein, 2009), we state plainly what a "
    "neural prior already replaces in this decade-old geometry and where it fails: specular, glass and low-texture surfaces, "
    "in-place rotation, and absence of loop closure. End-to-end latency on the iPhone and a controlled tuner ablation remain open."
)
rt.font.size = Pt(9.5); rt.font.color.rgb = INK
p = cell.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(4)
rb = p.add_run("Index Terms—"); rb.bold = True; rb.font.size = Pt(9); rb.font.color.rgb = TEAL
ri = p.add_run("3D reconstruction, monocular metric depth, multi-view stereo, plane sweep, ZNCC, TSDF, Marching Cubes, CoreML, Metal, TUM RGB-D.")
ri.font.size = Pt(9); ri.font.color.rgb = INK
small("")

# ============================================================================
h1("1  INTRODUCTION", before=10)
para(
    "Recovering dense, metric 3D geometry from photographs is one of the oldest problems in computer vision, and for almost ten "
    "years the non-AI pipeline has been standard: feature and pose recovery with structure-from-motion (SfM) such as Bundler's "
    "photo-tourism lineage [1] and COLMAP [2], followed by dense multi-view stereo with PatchMatch-style depth maps or space "
    "sweep [3, 4, 5]. In the same decade mobile phones added visual-inertial odometry (ARKit, ARCore) and visual-inertial SLAM such as "
    "ORB-SLAM3 [21] made camera trajectories practical on commodity hardware. What classical MVS still cannot do is (a) produce a dense, metric surface "
    "on a blank white wall, (b) keep up as a live phone application, and (c) hold a clean plan for a floor plan. The 2024–26 "
    "wave replaced the hand-built matching stack at the front end with learned feed-forward geometry: Depth Anything V2 [8] "
    "and Depth Pro [9] predict affine-invariant or zero-shot metric depth from one image, DUSt3R [10] and VGGT [11] predict "
    "point maps and poses in one forward pass, and Depth Pro 2 [12] and Depth Anything 3 [13] extend multi-view and temporal "
    "consistency. Yet the single-image models' metric scale is learned rather than triangulated, and the question of this report "
    "is the one a phone actually asks: when a non-LiDAR iPhone walks around a room or a desk, is a metric monocular prior plus "
    "old-fashioned GPU geometry sufficient to reach centimetre surfaces and a CAD floor plan, in seconds, on-device?"
)
para(
    "PhotoPhantom is a built and installed iOS 18+ application for the iPhone 17 (no LiDAR sensor). It differs from the "
    "monocular-only apps in one design choice: the neural network is allowed to propose, and real geometry from neighbouring "
    "frames is used to decide. The system contributes: (i) a four-backend CoreML comparison on real TUM RGB-D keyframes under "
    "one fixed protocol, showing a 4.7× raw room-error cut from the selected MoGe-2 ViT-S prior over a Depth Anything V2 "
    "baseline; (ii) a Metal compute implementation of plane-sweep ZNCC multi-view stereo that refines the neural prior to "
    "5.6 cm (room) and 3.1 cm (desk) median error, fused by weighted TSDF and Marching Cubes into watertight USDZ meshes and "
    "vector CAD floorplans; and (iii) TUM RGB-D accuracy, ablation and failure-mode analysis, including three root-cause "
    "fixes (zero-baseline keyframes, portrait edge smear, static parameters) and an honest account of where phase correlation, "
    "a decade of matching-cost work and modern priors each carry the weight. This is a single-author report; all numbers were "
    "measured with the released benchmark harness on Apple Silicon and are reported as medians with p90 tails."
)

# ============================================================================
h1("2  RELATED WORK")
h2("2.1  Classical geometry: the non-AI pipeline from photographs to 3D")
para(
    "The decade-old pipeline is an alternating pair: first estimate camera poses and sparse structure, then densify. Bundler's "
    "photo-tourism SfM [1] and its modern reimplementation COLMAP [2] solve the first half with SIFT matches, RANSAC "
    "fundamental matrices, incremental PnP and bundle adjustment. The second half is dense MVS: PatchMatch stereo propagates "
    "random depth hypotheses over slanted support windows [5], space-sweep [4] or plane sweep warps the image onto a stack of "
    "depth hypotheses and reads the peak of an aggregated matching cost, and multi-view stereo systems such as Furukawa & "
    "Ponce's PMVS [3] merge patch clouds into surfaces. "
    "KinectFusion [6] then fused noisy depth observations into a truncated signed distance field (TSDF) on the GPU; Marching "
    "Cubes [7] turns the zero level set into a triangle mesh. For a phone, the key limitation is not accuracy but latency and "
    "the corpus: SfM needs dozens of images and a well-textured scene, and runs in minutes on a workstation, not on the "
    "phone. Our work keeps the geometry (plane sweep, ZNCC, TSDF, Marching Cubes) but replaces two parts: poses come from "
    "ARKit visual-inertial odometry, and the depth search range is seeded and bounded by a learned metric prior, which is why "
    "3.8–12.2 s is sufficient on the Mac."
)

h2("2.2  Learned monocular depth and metric geometry: 2024–2026")
para(
    "MiDaS-family affine-invariant depth and its descendants estimate relative depth whose scale must be fitted post hoc; "
    "Depth Anything [8] showed that large-scale pseudo-labelled data plus a DINO/DINOv2-like ViT encoder reaches robust "
    "relative depth, and Depth Anything V2 adds a synthetic-labelled, sharper model. Depth Pro [9] was the first of this line "
    "to produce zero-shot metric depth at sharp boundaries in under a second, using a boundary-definition loss and a larger "
    "ViT-L teacher/student; our on-device DepthPro2-S (w4) is its 2026 successor [12]. Depth Anything 3 [13] moves from "
    "single-image to 'any number of views', decoupling a ViT encoder from a cross-view attention decoder so that the same "
    "network handles one or many images with camera pose optionally given; on device its 3-view small model needs the frames "
    "in a 3-image batch."
)

h2("2.3  Where MoGe-2 sits, and the temporal-state question")
para(
    "MoGe [14] first framed monocular geometry as an affine-invariant point map (one 3D point per pixel, with an unknown "
    "scale and shift); MoGe-2 [15] is the direct 2025 follow-up that adds a learned metric scale on top of the affine map and a "
    "data-refinement recipe (filtering real datasets and completing them with sharp synthetic labels) for fine-grained detail. "
    "It is a single-frame model: a Vision Transformer (ViT) [16] encoder over one RGB image, a decoder with multi-scale "
    "features, and a heads stack returning the point map, a metric-scale factor, a scale-invariant normal map, a mask and "
    "depth. Nothing is carried between frames and nothing in the input relates to earlier frames, unlike LingBot-Map's "
    "Geometric Context Attention [17], DUSt3R/VGGT's joint multi-view attention [10, 11], or Depth Pro 2's video mode [12]. "
    "Temporal state is not free while the task is metric: the scale head is a learned prior parameter fitted at inference from the "
    "single image's geometry, and the whole ViT is a global-attention model on one frame with quadratic cost in token count "
    "(16×16 patches, or a flattened grid), not a lightweight temporal network. In our shipped AI-Assisted tab, temporal "
    "consistency is obtained outside the network: ARKit supplies the pose, plane-sweep multi-view stereo checks the prior "
    "against neighbouring frames, and the TSDF averages the refined depths. This is also why MoGe-2 is fast enough for the "
    "phone's 28-keyframe budget: 60.7 ms/frame on Apple Silicon CoreML, compared with 91.3 ms for the 3-view Depth Anything "
    "3 Small batch."
)

h2("2.4  Multi-view stereo matching costs and learning-based MVS")
para(
    "A matching cost is the price of every correspondence hypothesis. Hirschmüller & Scharstein's 2009 evaluation on images "
    "with radiometric differences [18] established that rank/census transforms survive broad illumination changes while raw "
    "intensity difference (SAD) does not, and the study is still the reference for choosing a cost. Zero-mean normalised "
    "cross-correlation (ZNCC) used in our Metal kernels is the local mean- and variance-normalised cost, invariant to affine "
    "brightness and contrast changes; it is the classical 'normalised correlation' baseline that the evaluation compares "
    "against census. Learned MVS (e.g., MVSNet and its successors) replaces the cost and aggregation with 3D cost volumes "
    "and 3D CNNs, but is several hundred megabytes to gigabyte scale and is not a phone default; our choice is the opposite "
    "trade: keep the classical cost and use the learned depth prior to narrow the search range and the confidence gate to "
    "hand low-texture pixels back to the prior. Plane-induced homographies are exact for any planar depth hypothesis, which is "
    "what makes a plane sweep around the prior possible without solving a full bundle problem at inference."
)

h2("2.5  Neural depth on mobile hardware")
para(
    "CoreML, the Neural Engine and metal-compute shaders make small transformers deployable today: a 69 MB ViT-S-style depth "
    "network runs at about 62 ms per 512×768 frame on our test Mac (and the phone release carries the same .mlmodelc), while "
    "a 47 MB Depth Anything V2 metric small runs faster as the baseline. Existing phone apps either use a single-image cutout "
    "(fast, relative depth, not a multi-view surface), or rely on ARKit LiDAR meshes on Pro phones. PhotoPhantom fills the "
    "gap: metric surfaces on a standard iPhone by combining an old classical geometry engine with a 2025 single-frame metric "
    "prior."
)

# ============================================================================
h1("3  METHOD")
h2("3.1  System overview and input–output contract")
para(
    "The iPhone runs a Swift app (XcodeGen, iOS 18+, ARKit, CoreML, Metal, Apple Vision/Accelerate, Liquid4All LeapSDK; "
    "bundle com.wescan.scanner, display name PhotoPhantom) on an iPhone 17 without LiDAR. The scanner records raw_XX.jpg "
    "frames and keyframes.json (pose, intrinsics, timestamp, keyframe reason) so that any scan can be replayed. The "
    "pipeline has six stages: (1) ARKit 6-DoF capture, (2) a CoreML metric depth prior, (3) Metal plane-sweep ZNCC MVS, "
    "(4) weighted TSDF fusion + Marching Cubes, (5) mesh post-processing and USDZ texture bake, and (6) CAD floorplan "
    "vectorisation; a real-time scene tuner (LiquidAITunerEngine) sits across stages 1–3. Stage 3–6 are in a shared Swift "
    "engine that also runs on macOS, which is the platform of every measurement in this report. The data contract between "
    "stages is explicit: keyframe { RGB 1920×1440 JPEG · pose T_cw = [R|t] 4×4 in metres · intrinsics K = (fx, fy, cx, cy) · "
    "timestamp } → metric depth map → MVS depth + confidence → TSDF voxel block → mesh { vertices, triangles, UV } → vector "
    "floorplan + USDZ."
)

h2("3.2  Stage 1: capture and ARKit visual-inertial poses")
para(
    "For every keyframe, ARKit fuses camera optical flow with the IMU (gyroscope and accelerometer) to output a metric pose "
    "T_cw and intrinsics K at 60 Hz. Two gating rules decide when a frame becomes a keyframe. Translation fires at every "
    "0.24 m of camera motion (the earlier v3 app used 0.65 m). A rotation-driven keyframe is accepted only when the phone "
    "has also translated, (dist ≥ 0.10 m ∧ deg ≥ minDeg) ∨ deg ≥ 38°, which removes the zero-baseline wrist twists that "
    "broke the first Room Mode (a keyframe count rises to 28 for rooms and 24 for objects). The geometric reason is visible in "
    "the stereo relation Z = f·B/d: with a zero baseline B the disparity d is zero for every depth, so triangulation is "
    "ill-posed. ARKit is used only for poses and intrinsics; the scene depth it can provide on LiDAR phones is not used."
)

h2("3.3  Stage 2: the single-frame metric depth prior (MoGe-2 ViT-S Normal)")
para(
    "Depth is produced by MoGe-2 [15], ViT-S variant, converted to CoreML at FP16 (69 MB, 512×768 input, about 62 ms/ frame on "
    "the Mac) and, as the baseline comparison, Depth Anything V2 Metric Indoor Small [8] (CoreML FP16, 47 MB, 518×392). "
    "Preprocessing uses clean black letterboxing with a 2 px inset instead of CIImage clampedToExtent(), which had stretched "
    "portrait border pixels horizontally across the landscape tensor and produced false wall stripes at the image edges; "
    "inference is done through CoreML/Neural Engine, and the predicted metric depth map is aligned back to the 1920×1440 "
    "frame for MVS. A learned monocular model's scale is not triangulated: the metric head returns the scale, which is why it "
    "is used as a prior and not as the final surface. On the phone, MoGe-2 is the AI-Assisted tab; the Normal tab keeps the "
    "Depth Anything V2 baseline; the Compare tab replays identical saved frames and poses through the counterpart depth model."
)

h2("3.4  Stage 3: Metal plane-sweep ZNCC multi-view stereo")
para(
    "Around the MoGe-2 prior d0 for a reference pixel p, the engine sweeps candidate depths d ∈ [d_min, d_max] (a truncated "
    "band around d0) and reprojects each hypothesis into 5–8 neighbouring keyframes k through the plane-induced homography. "
    "Similarity is ZNCC over a local patch,")
para("        ZNCC(p, d) = Σ_q (I_r(q) − μ_r)(I_k(q′) − μ_k) / (σ_r σ_k N),", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para(
    "which subtracts patch means and divides by patch standard deviations, so matching is invariant to auto-exposure changes as "
    "the phone pans across a lamp or window. The winning depth is refined by a sub-pixel parabola through the peak, "
    "d* = d_i + ½(c_{i−1} − c_{i+1})/(c_{i−1} − 2c_i + c_{i+1})·Δd, and a joint bilateral filter guided by neural depth edges "
    "smooths the map. Low-confidence pixels fall back to the prior weighted by priorTrustWeight. All warps and correlations are "
    "custom Metal compute kernels (MVSMetalKernels.txt, 388 lines compiled into the app bundle); no server is involved. The "
    "design accepts that classical photometric costs are not radiometry-proof — our ZNCC is the classical cost that "
    "Hirschmüller & Scharstein [18] evaluate — and keeps the learned prior for the blank-texture case where even the best "
    "cost has no peak."
)

h2("3.5  Stage 4: weighted TSDF fusion and Marching Cubes")
para(
    "Refined depths from 24–32 keyframes are fused into a volumetric truncated signed distance field in the KinectFusion "
    "manner [6]: for each depth map k, the voxel depth d_k(x) is projected through the pose, and the running weighted mean is "
    "updated as D_{t+1}(x) = (W_t(x)·D_t(x) + w_k(x)·d_k(x)) / (W_t(x) + w_k(x)), W_{t+1}(x) = W_t(x) + w_k(x), inside a truncation "
    "band ±τ. Marching Cubes [7] extracts the zero level set as a watertight triangle mesh (152,693 triangles for the AI "
    "room, 92,094 for the desk room, 198,150 for the desk object). TSDF aggregation averages outlier depth maps by confidence "
    "weight, which is why the fused surface is robust and can still be larger than the MVS-verified point error: the fused "
    "metric scores the entire mesh surface, including textureless wall areas carried by the neural prior."
)

h2("3.6  Stage 5: mesh post-processing, planar snapping and USDZ texture bake")
para(
    "MeshPostProcessor removes floater islands by connected components, applies Taubin λ/μ smoothing (alternating Laplacian "
    "passes with positive λ and negative μ, no shrinkage [22]), snaps large near-vertical wall segments to orthogonal planes via "
    "planarSnapStrength while residuals keep furniture untouched, and re-projects each triangle into its source raw_XX.jpg "
    "keyframe (pose + intrinsics) to bake colours into a UV atlas for Apple USDZ export (31.3 MB for the desk-object mesh)."
)

h2("3.7  Stage 6: CAD floorplan vectorisation and the real-time scene tuner")
para(
    "CADFloorPlanGenerator slices the textured mesh horizontally above floor level to discard ceiling and clutter, rasterises "
    "a top-down 2D orthographic occupancy grid, fits dominant wall lines by 2D Hough transform with orthogonal clustering so "
    "corners meet at 90°, and exports vector DXF, SVG and JSON. A two-tier tuner runs across stages 1–3 at 1.5 Hz. Tier 1 is "
    "offline Apple Vision/Accelerate telemetry: Laplacian texture variance (blank drywall vs. cluttered desk), specular glare "
    "fraction, horizontal/vertical gradient ratio, ARKit plane count, and translation vs. angular speed. Tier 2 is an optional "
    "on-device vision-language policy, Liquid AI's LFM2.5-VL-450M at Q4_0 via LeapSDK [19] (~3.5 s asynchronous inference; "
    "one-tap download inside the app), which reads a scaled live JPEG and returns a compact JSON policy. Together they adapt "
    "keyframeBaselineMeters (0.16–0.32 m), priorTrustWeight (0.05–0.45), nccAcceptThresh and planarSnapStrength (0.30–0.85); "
    "if the VLM is absent or slow, the Vision heuristics keep running. The tuner is integrated and running in the app; its "
    "accuracy effect has not yet been isolated in a controlled ablation, and we report that as an open experiment, not as a "
    "result."
)

# ============================================================================
h1("4  EXPERIMENTS")
h2("4.1  Datasets, protocol and metrics")
para(
    "All quantitative results use the TUM RGB-D benchmark [20]: two sequences, freiburg1_room (32 keyframes across the room) "
    "and freiburg1_desk (28 keyframes in room mode and 24 in object mode). Each keyframe carries RGB, the dataset's "
    "ground-truth depth map and camera pose/intrinsics. The protocol is a headless Swift harness on Apple Silicon "
    "(Tests/benchmark_internet.swift plus the CoreML depth evaluation script compiled against the same keyframes): every depth "
    "backend is scored on the same frames, resolution and sequence length; error is the median absolute error between the "
    "predicted depth map and the ground-truth depth, in centimetres, with p90 and the fraction of pixels within 5 cm; latency "
    "is per-frame CoreML inference on the Mac; reconstruction time is wall-clock capture-to-USDZ + CAD on the Mac. 'Raw' "
    "means single-frame neural depth, 'MVS' ZNCC-verified stereo points and 'Fused' the full TSDF mesh surface. All timings "
    "are Mac measurements; end-to-end latency on the iPhone is pending."
)

h2("4.2  Metric depth prior selection: four CoreML backends")
para(
    "Four CoreML depth models were compiled and scored: Depth Anything V2 Metric Indoor Small [8] (baseline), DA3-Small-3views "
    "(392×392, three-view batch) [13], DepthPro2-S (w4, 640×360) [12], and MoGe-2 ViT-S Normal [15]. Table 1 and Figure 2 "
    "report the raw metric median error and the latency. Depth Anything V2 drifts badly at room scale: 63.2 cm on Room and "
    "58.2 cm on Desk. DepthPro2-S is fast (27.8 ms/frame) and accurate after alignment (8.2 cm), but its raw output is 19.4 cm "
    "off; DA3-Small-3views is the slowest per frame (91.3 ms) and produces the largest pose-scale error (Umeyama alignment "
    "20.9 cm on Room, 7.9 cm on Desk) and has no raw metric scale. MoGe-2's metric-Scale head keeps raw error lowest: 13.4 cm "
    "on Room (p90 40.3 cm; 24.6% ≤ 5 cm) and 10.3 cm on Desk, at 60.7/62.3 ms per frame. That 4.7× cut versus the baseline "
    "was decisive for the AI-Assisted tab; Depth Anything V2 remains the Normal-tab baseline for a fair A/B."
)
table([
    ["Depth model (CoreML)", "Input · precision", "Size", "TUM Room raw med. (p90; ≤5 cm)", "TUM Desk raw med. (p90; ≤5 cm)", "Latency / fr", "Decision"],
    ["Depth Anything V2 Metric Indoor Small", "518×392 · FP16", "47 MB", "63.2 cm", "58.2 cm", "baseline (fastest)", "Normal-tab baseline"],
    ["DA3-Small-3views (392)", "392×392 · 3-view batch", "71.5 MB", "20.9 cm after GT scale align*", "7.9 cm after GT scale align*", "91.3 ms", "Too slow for 28 views"],
    ["DepthPro2-S (w4, 640×360)", "640×360 · 4-bit", "51.4 MB", "19.4 cm (p90 58.1; 12.0%)", "17.4 cm (p90 43.6; 14.8%)", "27.8 ms", "Runner-up; 8.2 cm if GT-scale aligned*"],
    ["MoGe-2 ViT-S Normal (selected)", "512×768 · FP16", "69 MB", "13.4 cm (p90 40.3; 24.6%)", "10.3 cm (p90 35.4; 21.8%)", "60.7 / 62.3 ms", "AI-tab prior"],
], widths=[1.5, 0.98, 0.5, 1.45, 1.3, 0.72, 1.12], font=7.4, head=7.2, bold_rows=(4,))
caption("**Table 1.** Four-model CoreML depth comparison on TUM RGB-D Room (32 views) and Desk (28 views), same keyframes, Apple "
        "Silicon. *GT-scale alignment is an evaluation-only oracle (Umeyama for DA3, per-frame alignment for DepthPro2-S); the raw "
        "column is the deployment setting. MoGe-2 is the only model whose metric scale is native and whose raw error is comparable "
        "to its aligned error. Values are re-measured with the released eval_sota_depths harness.")

figure(ASSETS / "paper_fig2.png", 6.55,
       "**Figure 2.** Raw metric depth error (solid) versus ground-truth-aligned error (hatched) on TUM RGB-D Room and Desk. "
       "DA3-Small-3views is shown aligned only because its native output is a relative geometry with an unknown scale; DepthPro2-S "
       "improves strongly when aligned, while MoGe-2's gains are native. Lower is better; our protocol measures depth error, not "
       "downstream reconstruction.")

h2("4.3  End-to-end reconstruction results (raw → MVS → fused mesh → CAD)")
para(
    "Table 2 gives the full-pipeline results. With Depth Anything V2 as prior (Normal mode), Room raw is 63.2 cm, MVS-verified "
    "5.5 cm and fused 14.0 cm, producing 213,692 triangles, 8 CAD walls and a 3.75 s wall-clock reconstruction. With the "
    "MoGe-2 prior (AI mode), raw drops to 13.4 cm and MVS to 5.6 cm (10,733 verified points); fused is 11.0 cm (28.3% ≤5 cm), "
    "152,693 triangles, 7 walls and 10.0 m², taking 12.22 s. On the desk the prior is stronger: raw 10.3 cm, MVS 3.1 cm "
    "(28,883 points), fused 3.7 cm (58.4% ≤5 cm), 92,094 triangles, 4 walls and 5.6 m² in 3.80 s; the 24-view desk-object run "
    "gives 9.6 → 3.2 → 5.1 cm, 198,150 triangles and a 31.3 MB USDZ in 3.84 s. The important qualitative point is the causal "
    "chain: the depth prior shifts raw depth only where a network is good at it; the MVS stage does the geometry, and the fused "
    "surface then tells you how much textured coverage there really is. Every number here is a Mac measurement; the phone "
    "release carries the same models and kernels, and latency is pending."
)
table([
    ["Scene · backend", "Raw med.", "MVS med.", "Fused med. (≤5 cm)", "Output mesh and CAD", "Time (Mac)"],
    ["TUM Room 32v · Normal (DA2)", "63.2 cm", "5.5 cm", "14.0 cm", "213,692 tris · 8 walls · 11.6 m²", "3.75 s"],
    ["TUM Room 32v · AI (MoGe-2)", "13.4 cm", "5.6 cm (10,733 pts)", "11.0 cm (28.3%)", "152,693 tris · 7 walls · 10.0 m²", "12.22 s"],
    ["TUM Desk 28v · room · AI", "10.3 cm", "3.1 cm (28,883 pts)", "3.7 cm (58.4%)", "92,094 tris · 4 walls · 5.6 m²", "3.80 s"],
    ["TUM Desk 24v · object · AI", "9.6 cm", "3.2 cm (50,593 pts)", "5.1 cm (49.3%)", "198,150 tris · USDZ 31.3 MB", "3.84 s"],
], widths=[1.55, 0.62, 1.0, 0.98, 1.75, 0.72], font=7.9, head=7.9, bold_rows=(2,))
caption("**Table 2.** End-to-end TUM RGB-D results. Raw = single-frame neural depth median error; MVS = ZNCC-verified points; Fused = "
        "full TSDF mesh surface (median depth error against ground truth). Room's fused error is larger than the MVS figure "
        "because textureless walls are filled by the prior; Desk's fused 3.7 cm is the best metric on the dataset.")

h2("4.4  Ablations and component analysis")
para(
    "Four ablations already distinguish the components on TUM Room. (i) Depth prior: DA2 gives 63.2 cm raw and 14.0 cm fused, "
    "MoGe-2 gives 13.4 cm raw and 11.0 cm fused. (ii) MVS stage: raw → MVS improves 13.4 → 5.6 cm on Room and 10.3 → 3.1 cm "
    "on Desk. (iii) Mode/fusion: MVS-verified points (5.6 cm) versus the full fused surface (11.0 cm) exposes where the prior "
    "carries textureless walls. (iv) Failure fixes: the 0.24 m translation-gated keyframe rule replaces the collapsed 0.65 m / "
    "16° baseline, and black letterboxing replaces the smearing clamp. Planned ablations are the tuner (off / Vision-only / "
    "Vision+VLM), MVS off, keyframe spacing, prior fusion into an endoscopy track, and FlashInfer versus SDPA for the "
    "streaming reference; any removal without a measurable effect leaves the claimed contribution."
)

h2("4.5  Failure analysis: why Room Mode failed first")
para(
    "Three root causes were diagnosed and fixed. F1, zero-baseline rotation keyframes: the old rule captured every 0.65 m or "
    "any 16° wrist twist; a pure rotation gives t ≈ 0 and zero disparity, so walls collapse to infinity; the fix is 0.24 m "
    "spacing plus translation-gated rotation (dist ≥ 0.10 m ∧ deg ≥ minDeg, or deg ≥ 38°) and up to 28 keyframes. F2, "
    "portrait border smear: CIImage clampedToExtent() stretched border pixels across the landscape CoreML tensor and invented "
    "striped walls; the fix is clean black letterboxing with a 2 px inset un-warp. F3, static MVS hyper-parameters: one fixed "
    "trust/snap setting cannot serve blank drywall and cluttered desks at once; the tuner adapts baseline, priorTrustWeight "
    "and planarSnapStrength at 1.5 Hz live. These are not cosmetic: the first ablation is the measurement that separates "
    "the baseline Room run (63.2 cm raw, collapsed walls) from the post-fix AI run (13.4 cm raw, 5.6 cm MVS)."
)

# ============================================================================
h1("5  DISCUSSION")
h2("5.1  What the depth shootout actually says")
para(
    "The four-model comparison is not just a leaderboard. Depth Anything V2 is fast and its affine-invariant relative "
    "geometry is good, but its metric scale at room range is not: 63.2 cm of raw error. DepthPro2-S is the strongest raw, "
    "non-affine candidate after GT-scale alignment (8.2 cm) and it is the fastest (27.8 ms), yet as deployed — its raw "
    "metric output, which is what a phone can use without a scale oracle — it sits at 19.4 cm. DA3-Small-3views is a "
    "multi-view model, so its correct picture is 'needs poses and has unknown scale at 392 px' and its 3-view batch costs "
    "91.3 ms/frame. MoGe-2 wins on the axis that matters for a single-frame prior on a phone: native metric scale plus "
    "detail, at 13.4 cm raw on Room and 10.3 cm on Desk, with the smallest gap between raw and aligned numbers. That is also "
    "why the fused pipeline improves: the prior's role is only to seed a depth band around d0 so that ZNCC can run at 5–8 "
    "neighbours within the on-device budget."
)

h2("5.2  What is new relative to the decade of non-AI pipelines")
para(
    "The honest answer to 'could this be done ten years ago without AI?' is: geometry could, the prior could not. Bundler/COLMAP "
    "+ patch-based or plane-sweep MVS + TSDF + Marching Cubes is a decade-old recipe and every one of those stages is "
    "reused here [1–7], including ZNCC matching costs whose robustness limits Hirschmüller & Scharstein documented in 2009 "
    "[18]. What ten years ago was neither possible nor cheap is a metric depth prior that runs on a phone's Neural Engine in "
    "60 ms and replaces the missing texture where classical matching costs have no peak. On textured desks and rooms the "
    "classical module still dominates the accuracy, and our own numbers show exactly that: the MVS stage cuts Raw error by "
    "~2.4× on Room (13.4 → 5.6 cm) and ~3.3× on Desk (10.3 → 3.1 cm). On blank walls, the learning carries the day. This "
    "paper's contribution is the measured separation of those two effects on a real phone, with the latency and the "
    "failures in view."
)

h2("5.3  Temporal state vs. single-frame priors, answered for the record")
para(
    "A frequent examiner question is whether the depth input is temporal, because the original ViT is not: a ViT takes one "
    "fixed image's patch tokens (16×16 patches for standard ViT [16], or a flattened grid for its dense variants) and has no "
    "recurrence, hidden state or motion embedding, and MoGe-2 is a ViT-based single-view metric geometry model. The "
    "downstream pipeline adds temporal context in a separate, explicit stage: ARKit VIO gives the metric trajectory; MVS "
    "compares the current frame against 5–8 neighbour keyframes through plane homographies; TSDF averages the per-keyframe "
    "depths. Every stage therefore either is single-frame (the depth network) or is a classical multi-frame geometric stage "
    "(MVS, TSDF) — nothing is a learned temporal model. However, the statement that 'the original ViT was not temporal' does "
    "not imply that all 2026 vit-family models are single-frame: DUSt3R/VGGT, Depth Anything 3, Depth Pro 2 and LingBot-Map "
    "explicitly take multiple images or video and maintain cross-view or streaming state [10–13, 17]. Our design keeps the "
    "single-frame prior because it is 60 ms, has no temporal scale drift, and can be upgraded to any future multi-view or "
    "video prior without changing the MVS/TSDF stages."
)

h2("5.4  Limitations, failure modes and threats to validity")
para(
    "Mirrors, glass and textureless drywall starve photometric matching and route to the neural prior; there is no loop "
    "closure or bundle adjustment, so ARKit drift accumulates across long multi-room walks; pure in-place panning without "
    "≥10 cm translation under-constrains depth; fusion runs after capture rather than as a 60 Hz streaming mesh. On methods: "
    "the TUM room/desk sequences are small (32 and 28 keyframes) and every reconstruction number is a Mac measurement; the "
    "tuner's benefit is not yet ablated; the on-device CoreML latency for MoGe-2 is measured on Apple Silicon and not yet "
    "profiled separately from ARKit on the phone; and the paper reports no novel learned architecture (the novelty is the "
    "integrated system, the shootout and the failure evidence). These are stated as first-class results, not hidden."
)

# ============================================================================
h1("6  CONCLUSION")
para(
    "A stock, non-LiDAR iPhone can be given a working 3D pipeline in seconds by combining two ideas that the field usually "
    "keeps apart: a 2025 single-frame metric depth prior (MoGe-2 ViT-S Normal, 13.4 cm raw room error, 4.7× better than a "
    "Depth Anything V2 baseline) and a decade-old geometric engine — ARKit visual-inertial poses, plane-sweep ZNCC MVS on "
    "the Metal GPU, weighted TSDF, Marching Cubes, planar snapping and a vector CAD floorplan. On TUM RGB-D the prior alone "
    "is not enough (13.4 cm raw; p90 40.3 cm) and geometry alone is not enough on blank walls: together they reach 5.6 / 3.1 cm "
    "MVS-verified error and 11.0 / 3.7 cm mesh error in 3.8–12.2 s on the Mac. The open next steps are a controlled tuner "
    "ablation, end-to-end iPhone latency and thermal profiling, and the transfer test to silicone endoscopic phantoms [23, 24], where "
    "the same failure repertoire (glare, weak texture, no metric pose) is amplified."
)

# ============================================================================
h1("DATA, CODE AND MODEL AVAILABILITY")
para(
    "TUM RGB-D benchmark [20]: freiburg1_room, freiburg1_desk; used only for evaluation, not redistributed. Code: "
    "PhotoPhantom iOS app, Swift benchmark harness and CoreML evaluation scripts — github.com/m0vs7n3/photophantom. Models "
    "(all on-device CoreML): MoGe-2 ViT-S Normal FP16 (69 MB), Depth Anything V2 Metric Indoor Small FP16 (47 MB), "
    "DepthPro2-S w4 (51.4 MB), DA3-Small-3views 392 px (71.5 MB), LFM2.5-VL-450M Q4_0 via LeapSDK (policy tuner)."
)

h1("ASSISTANCE DISCLOSURE")
para(
    "An AI coding assistant (OpenCode) helped implement the iOS pipeline and benchmark harness, draft the poster and deck "
    "visuals, and edit this report. The author set the scope, ran the device build and install, verified the measurements, "
    "checked the cited papers and links, and is responsible for all claims."
)

# ============================================================================
h1("REFERENCES")
REFS = [
    ("[1] N. Snavely, S. M. Seitz, R. Szeliski. “Photo Tourism: Exploring Photo Collections in 3D.” ACM Trans. on Graphics (SIGGRAPH), 25(3): 835–846, 2006.", "https://phototour.cs.washington.edu/Photo_Tourism.pdf"),
    ("[2] J. L. Schönberger, J.-M. Frahm. “Structure-from-Motion Revisited.” CVPR 2016, pp. 4104–4113.", "https://doi.org/10.1109/CVPR.2016.445"),
    ("[3] Y. Furukawa, J. Ponce. “Accurate, Dense, and Robust Multiview Stereopsis.” CVPR 2007; IEEE TPAMI 32(8): 1362–1376, 2010.", "https://doi.org/10.1109/TPAMI.2009.161"),
    ("[4] R. T. Collins. “A Space-Sweep Approach to True Multi-Image Matching.” CVPR 1996, pp. 358–363.", "https://ieeexplore.ieee.org/document/517097/"),
    ("[5] M. Bleyer, C. Rhemann, C. Rother. “PatchMatch Stereo — Stereo Matching with Slanted Support Windows.” BMVC 2011; see also D. Galliani, K. Lasinger, K. Schindler, “Massively Parallel Multiview Stereopsis by Surface Normal Diffusion,” ICCV 2015.", "https://publik.tuwien.ac.at/files/PubDat_207095.pdf"),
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
    ("[19] Liquid AI. “LFM2.5-VL-450M.” Model card, 2026.", "https://huggingface.co/LiquidAI/LFM2.5-VL-450M"),
    ("[20] J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” IEEE/RSJ IROS 2012, pp. 573–580.", "https://doi.org/10.1109/IROS.2012.6385773"),
    ("[21] C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, J. D. Tardós. “ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM.” IEEE Trans. on Robotics, 37(6), 2021.", "https://arxiv.org/abs/2007.11898"),
    ("[22] G. Taubin. “Curve and Surface Smoothing Without Shrinkage.” ICCV 1995, pp. 852–857.", "https://doi.org/10.1109/ICCV.1995.466848"),
    ("[23] K. B. Ozyoruk et al. “EndoSLAM Dataset and an Unsupervised Monocular Visual Odometry and Depth Estimation Approach for Endoscopic Videos.” Medical Image Analysis, 71, 2021. arXiv:2006.16670.", "https://arxiv.org/abs/2006.16670"),
    ("[24] D. Recasens et al. “Endo-Depth-and-Motion: Reconstruction and Tracking in Endoscopic Videos Using Depth Networks and Photometric Constraints.” IEEE RA-L, 6(3), 2021. arXiv:2103.16525.", "https://arxiv.org/abs/2103.16525"),
]
for text, url in REFS:
    ref_p(text, url)

# ---------------------------------------------------------------- core props
import datetime as dt
cp = doc.core_properties
now = dt.datetime(2026, 12, 17, 13, 45, 0)
cp.title = "PhotoPhantom: On-Device 3D Reconstruction from a Non-LiDAR Smartphone Using a Single-Frame Metric Depth Prior and GPU Plane-Sweep Multi-View Stereo"
cp.author = "m0vs7n3"
cp.last_modified_by = "m0vs7n3"
cp.subject = "Computer Vision final project — technical report (draft v1.0)"
cp.keywords = "PhotoPhantom; single-frame metric depth; MoGe-2; ViT; plane-sweep MVS; ZNCC; TSDF; Marching Cubes; CAD floorplan; TUM RGB-D; CoreML; Metal"
cp.comments = "Draft technical report v1.0, 17 Dec 2026."
cp.created = now; cp.modified = now; cp.revision = 1

doc.save(str(OUT_DOCX))
print("Wrote", OUT_DOCX, f"({OUT_DOCX.stat().st_size // 1024} KB)")
r = subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DOCX.parent), str(OUT_DOCX)],
                   capture_output=True, text=True, timeout=180)
if OUT_PDF.exists():
    print("Wrote", OUT_PDF, f"({OUT_PDF.stat().st_size // 1024} KB)")
else:
    print("PDF conversion failed:", r.stderr[-400:]); sys.exit(1)
