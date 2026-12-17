#!/usr/bin/env python3
"""Build the PhotoPhantom conference-style paper (DOCX + PDF).

Trimmed, reviewer-facing rewrite: figures 1-3, four tables, 22 references.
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
            rr = p.add_run(seg[0]); rr.font.size = Pt(size); rr.font.color.rgb = INK
            if len(seg) > 1 and seg[1] is not None:
                rr.bold = seg[1]


def _nil(tbl):
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "nil"); b.append(x)
    tbl._tbl.tblPr.append(b)


def _mar(cell, t=26, b=26, l=54, r=54):
    tc = cell._tc.get_or_add_tcPr(); m = OxmlElement("w:tcMar")
    for tag, val in (("top", t), ("left", l), ("bottom", b), ("right", r)):
        x = OxmlElement(f"w:{tag}"); x.set(qn("w:w"), str(val)); x.set(qn("w:type"), "dxa"); m.append(x)
    tc.append(m)


def _bot(cell, color, sz):
    tc = cell._tc.get_or_add_tcPr(); bd = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom"); b.set(qn("w:val"), "single"); b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "0"); b.set(qn("w:color"), color); bd.append(b); tc.append(bd)


def table(rows, widths, font=8.2, head=8.0, bold_rows=(), center_cols=(), cap=None):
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
            r.bold = ri == 0 or ri in bold_rows or (ci == 0 and ri > 0)
            if ri == 0:
                r.font.color.rgb = TEAL; _bot(c, "126768", 6)
            else:
                _bot(c, "D3E1E1", 4)
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = False
    if cap:
        p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(7)
        for i, seg in enumerate(cap.split("**")):
            r = p.add_run(seg); r.font.size = Pt(8.7); r.bold = (i % 2 == 1); r.font.color.rgb = MUT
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
    pf.space_after = Pt(2.2); pf.line_spacing = 1.04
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
r = ft.add_run("PhotoPhantom  ·  Preprint, December 2026  ·  "); r.font.size = Pt(8); r.font.color.rgb = MUT
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
rr = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rpr.append(sz)
col = OxmlElement("w:color"); col.set(qn("w:val"), "586573"); rpr.append(col)
rr.append(rpr); tt = OxmlElement("w:t"); tt.text = "1"; rr.append(tt); fld.append(rr); ft._p.append(fld)

# ============================================================================
# TITLE BLOCK
# ============================================================================
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone")
r.font.size = Pt(18.5); r.bold = True; r.font.color.rgb = INK

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
r = p.add_run("m0vs7n3"); r.font.size = Pt(11); r.bold = True
r = p.add_run("  ·  Computer Vision Final Project, Central Asian University, Tashkent  ·  Supervisor: Ibragim Atadjanov")
r.font.size = Pt(9.5); r.font.color.rgb = MUT

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(9)
r = p.add_run("Preprint · December 2026 · code and benchmark harness: github.com/m0vs7n3/photophantom"); r.font.size = Pt(9); r.font.color.rgb = MUT

# abstract box
tbl = doc.add_table(rows=1, cols=1); _nil(tbl)
cell = tbl.cell(0, 0); cell.width = Inches(AVAIL); _mar(cell, 80, 80, 120, 120)
tc = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd")
shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), "EEF4F5"); tc.append(shd)
ab = cell.paragraphs[0]; ab.paragraph_format.space_after = Pt(3); ab.paragraph_format.line_spacing = 1.08
ab.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
ra = ab.add_run("Abstract—"); ra.bold = True; ra.font.size = Pt(9.4); ra.font.color.rgb = TEAL
rt = ab.add_run(
    "iPhones without LiDAR have no depth sensor. A single network can now predict metric depth from one RGB frame, while "
    "multi-view stereo (MVS) recovers accurate geometry whenever texture and camera motion provide a baseline. We ask how "
    "much of each is needed on-device and build PhotoPhantom, an iPhone 17 app that combines ARKit visual-inertial poses, a "
    "single-frame MoGe-2 ViT-S metric depth prior, and a Metal plane-sweep MVS stage scored by ZNCC, followed by weighted "
    "TSDF fusion, Marching Cubes and vector CAD floorplan export. On TUM RGB-D we score four CoreML depth backends under one "
    "protocol: MoGe-2 cuts raw room-depth median error from 63.2 cm (Depth Anything V2 metric baseline) to 13.4 cm (4.7×), "
    "ahead of DepthPro2-S (19.4 cm raw; 8.2 cm with ground-truth scale) and DA3-Small-3views (20.9 cm after GT alignment). "
    "Plane-sweep MVS then reduces error to 5.6 cm (room) and 3.1 cm (desk), with fused mesh errors of 11.0 and 3.7 cm and "
    "7- and 4-wall floorplans; every stage runs in 3.8–12.2 s on an Apple Silicon Mac. The shipped app also completed a "
    "15-frame room scan on the iPhone 17 (35.7 s session, 12.9 m², 153k triangles), a qualitative end-to-end device result "
    "without ground truth. We report where the prior carries the geometry (blank walls), where classical geometry carries "
    "the prior (textured desk), and what remains open: glass "
    "and mirrors, global loop closure, iPhone end-to-end latency, and a controlled tuner ablation."
)
rt.font.size = Pt(9.4)
p = cell.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(3)
rb = p.add_run("Index Terms—"); rb.bold = True; rb.font.size = Pt(8.8); rb.font.color.rgb = TEAL
ri = p.add_run("3D reconstruction, monocular metric depth, multi-view stereo, plane sweep, ZNCC, TSDF, Marching Cubes, CoreML, Metal.")
ri.font.size = Pt(8.8)
small = doc.add_paragraph(); small.paragraph_format.space_after = Pt(2)

# ============================================================================
h1("1  INTRODUCTION", before=8)
para(
    "Reconstructing metric 3D geometry from video has had a standard answer for about a decade: estimate camera poses with "
    "structure-from-motion or visual-inertial SLAM [1, 2, 21], then densify the scene with multi-view stereo (MVS) using "
    "PatchMatch, space sweep or plane sweep [3–5], fuse the per-frame depth into a truncated signed distance field [6], and "
    "extract a mesh with Marching Cubes [7]. Each stage is well understood and runs on a workstation. The weak points are also "
    "known: matching-based MVS needs textured surfaces; it needs camera motion with a non-zero baseline; and full SfM is too "
    "slow to run interactively on a phone. In 2024–26 a second family of methods arrived. Learned monocular geometry networks "
    "predict depth or a point map from a single RGB image, at a few tens of milliseconds per frame on a mobile Neural Engine; "
    "the newest members, MoGe-2 [15], DepthPro2-S [12] and Depth Anything 3 [13], additionally claim metric scale, temporal "
    "consistency or multi-view input."
)
para(
    "The two families therefore meet at a practical question for a standard, non-LiDAR phone: if a single-frame network "
    "predicts metric depth, how much geometry still has to come from classical MVS, and how much of the end-to-end error does "
    "the network actually remove? This paper reports a measured answer from a working system. PhotoPhantom combines ARKit "
    "visual-inertial poses, a CoreML MoGe-2 ViT-S prior [15], a Metal plane-sweep ZNCC MVS stage, weighted TSDF fusion with "
    "Marching Cubes, USDZ texturing and vector CAD floorplan extraction, on an iPhone 17 without LiDAR. The same Swift "
    "geometry engine runs headlessly on an Apple Silicon Mac against TUM RGB-D ground truth [20]. We make three contributions:"
)
bullet([
    [("A four-backend CoreML comparison under one protocol (Sec. 4.2). ", True),
     ("Depth Anything V2 metric indoor, DA3-Small-3views, DepthPro2-S and MoGe-2 ViT-S are scored on identical TUM "
      "keyframes, separating raw metric output from ground-truth scale alignment. The selected prior cuts raw room error "
      "4.7× (63.2 → 13.4 cm).", False)],
    [("A measured prior-plus-geometry pipeline (Secs. 3, 4.3). ", True),
     ("Plane-sweep ZNCC over 5–8 neighbours lowers median error to 5.6 cm (room) and 3.1 cm (desk); the fused TSDF mesh "
      "reaches 11.0 and 3.7 cm, yielding USDZ meshes and 7-/4-wall CAD floorplans in 3.8–12.2 s on the Mac.", False)],
    [("A component and failure analysis (Secs. 4.5, 4.6, 5.1). ", True),
     ("We report where the learned prior and the classical geometry each carry accuracy, and the three root causes that "
      "made the first room-mode build fail: zero-baseline rotation keyframes, portrait border smear, and static parameters. "
      "Figures are measured; the tuner ablation and iPhone latency stay open (Tables 3 and 4).", False)],
])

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
    "Affine-invariant monocular depth (MiDaS lineage) must have its scale fitted after the fact; Depth Anything V2 [8] improves "
    "it with large-scale pseudo-labelling and a ViT encoder [16], and Depth Pro [9] produces zero-shot metric depth at sharp "
    "boundaries with a boundary loss and a ViT-L backbone. The 2026 models move in three directions at once: DepthPro2-S [12] "
    "adds temporal consistency and full-resolution sharpness, Depth Anything 3 [13] takes an arbitrary number of views with "
    "optional camera poses, and MoGe/MoGe-2 [14, 15] predict a single-image point map, first affine-invariant (MoGe) and then "
    "with a learned metric scale head plus synthetic-free detail refinement (MoGe-2). These are the prior candidates we compare "
    "in Sec. 4.2."
)

h2("2.3  Learned multi-view and streaming geometry")
para(
    "DUSt3R [10] and VGGT [11] replace the whole matching chain with one feed-forward transformer that predicts poses, "
    "point maps and depth jointly from a set of images; LingBot-Map [17] streams such geometric context over long video with "
    "a paged KV cache. They are stronger on hard multi-view ambiguity than a single-image prior, but they need server-class "
    "GPUs and are not sized for a phone's Neural Engine at 28 keyframes. Our design keeps the single-frame prior and spends "
    "the device budget on a classical geometric check instead."
)

h2("2.4  Matching costs and learned MVS")
para(
    "How a correspondence is scored determines whether stereo survives photometric change. Hirschmüller and Scharstein [18] "
    "evaluated matching costs under radiometric differences and showed that rank and census transforms tolerate broad "
    "illumination changes where absolute intensity differences fail; zero-mean normalised cross-correlation (ZNCC) is the "
    "classical affine-invariant alternative that normalises local mean and variance. Learned MVS replaces costs and "
    "aggregation with 3D cost volumes and 3D CNNs, at a size that is not a phone default. We keep the classical ZNCC cost "
    "and use the learned depth prior to narrow the search band and to fill the low-texture pixels where no cost has a peak."
)

# ============================================================================
h1("3  METHOD")
h2("3.1  System overview")
para(
    "Figure 1 shows the six-stage pipeline; every stage is implemented and the release bundle was installed and launched on "
    "the iPhone 17 test device. All accuracy and timing numbers in this paper come from the same Swift geometry code run "
    "headlessly on an Apple Silicon Mac against TUM RGB-D ground truth. The pipeline consumes keyframes "
    "{RGB 1920×1440 JPEG, pose T_cw = [R|t] in metres, intrinsics K = (fx, fy, cx, cy), timestamp} and produces a textured "
    "USDZ mesh and a vector floorplan (DXF, SVG, JSON)."
)
figure(ASSETS / "paper_fig1.png", 6.6,
       "**Figure 1.** PhotoPhantom pipeline. Stage 2 is a single-frame ViT network with a learned metric scale head; stage 3 "
       "verifies and refines its depth against neighbouring views on the Metal GPU; stage 4 turns the refined maps into a "
       "surface. The tuner (bottom) adapts stage 1–3 parameters but is not ablated in this paper.")

h2("3.2  Capture, ARKit poses and the keyframe rule")
para(
    "ARKit visual-inertial odometry fuses camera optical flow with IMU measurements at 60 Hz and returns a metric pose T_cw and "
    "intrinsics K per frame. A frame becomes a keyframe when the camera translates 0.24 m, or when a rotation is accompanied by "
    "translation: (dist ≥ 0.10 m ∧ deg ≥ minDeg) ∨ deg ≥ 38°. The earlier v3 build used 0.65 m spacing with any 16° wrist "
    "rotation accepted; with zero translation (B → 0) the stereo relation Z = f·B/d gives zero disparity for every depth, so "
    "triangulation is ill-posed. The gate keeps up to 28 room or 24 object keyframes and saves raw_XX.jpg plus keyframes.json "
    "so that any scan can be replayed through another depth backend (the Compare tab)."
)

h2("3.3  Single-frame metric depth prior (MoGe-2 ViT-S)")
para(
    "Depth is predicted by MoGe-2, ViT-S variant, converted to CoreML at FP16 (69 MB, 512×768 input, 60.7 ms/frame room and "
    "62.3 ms desk on the test Mac). The network is a Vision Transformer [16] over one RGB frame: patch tokens pass through a "
    "global-attention encoder and a multi-scale decoder, and heads emit a point map, a learned metric scale, a normal map "
    "and a mask [14, 15]. It keeps no state between frames and takes no earlier frame as input. Temporal consistency in our "
    "system is supplied outside the network by the MVS and TSDF stages. The baseline prior is Depth Anything V2 Metric Indoor "
    "Small [8] (CoreML FP16, 47 MB, 518×392). Preprocessing letterboxes with a black border and a 2 px un-warp inset; "
    "CIImage clampedToExtent() was removed after it stretched portrait border columns across the landscape input tensor and "
    "produced striped false walls. The network output is used as a prior, never as the final surface: the learned scale is a "
    "prediction, while MVS measures geometry from the actual views."
)
para(
    "Why a single-frame prior rather than a multi-view or video model? At 60 ms per frame on the Neural Engine, a ViT-S is the "
    "largest depth model that fits the per-keyframe budget on the phone; it has no batch-formation constraint (DA3-Small needs "
    "three aligned frames), and it can be replaced by any future multi-view or video prior without touching stages 3–6. "
    "Multi-frame models such as VGGT, Depth Anything 3, Depth Pro 2 and LingBot-Map are acknowledged alternatives, but "
    "either require a server GPU or, in the Depth Anything 3 case, ran slower (91.3 ms/frame) with weaker metric scale in our "
    "shootout."
)

h2("3.4  Plane-sweep ZNCC multi-view stereo")
para(
    "For a reference keyframe r and pixel p, stage 3 sweeps candidate depths d in a band [d_min, d_max] centred on the prior "
    "d0 and warps the reference patch into 5–8 neighbouring keyframes k by the plane-induced homography. The similarity of "
    "patch p at depth d is the zero-mean normalised cross-correlation"
)
para("ZNCC(p, d) = Σ_q (I_r(q) − μ_r)(I_k(q′) − μ_k) / (σ_r σ_k N),", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=9.6, after=2)
para(
    "which is invariant to local brightness and contrast changes. The winning depth is refined with the sub-pixel parabola "
    "through the peak, d* = d_i + ½(c_{i−1} − c_{i+1})/(c_{i−1} − 2c_i + c_{i+1})·Δd, followed by a joint bilateral filter "
    "guided by neural depth edges. Where the ZNCC peak is weak (sheet-of-paper texture), the estimate falls back to the prior "
    "with weight priorTrustWeight. All warps and correlations are custom Metal compute kernels (388 lines in the bundle); "
    "no server is involved."
)

h2("3.5  Weighted TSDF, Marching Cubes and the surface pipeline")
para(
    "Refined depths from 24–32 keyframes are fused into a truncated signed distance field as in KinectFusion [6]: for each "
    "depth map k the voxel depth d_k(x) is projected through the pose and the running weighted mean updated as "
    "D_{t+1}(x) = (W_t(x)D_t(x) + w_k(x)d_k(x)) / (W_t(x) + w_k(x)), W_{t+1}(x) = W_t(x) + w_k(x), within a band ±τ. Marching "
    "Cubes [7] extracts the zero level set as a watertight triangle mesh (152,693 triangles for the AI room, 92,094 for the "
    "desk room, 198,150 for the desk object). Mesh post-processing removes floater islands, applies Taubin λ/μ smoothing "
    "without shrinkage [22], snaps near-vertical wall segments to orthogonal planes (planarSnapStrength), and re-projects "
    "triangles into raw_XX.jpg frames (pose + intrinsics) to bake a UV texture atlas for USDZ export (31.3 MB for the "
    "desk-object mesh). Floorplans are produced by slicing the mesh horizontally above the floor, rasterising a top-down "
    "occupancy grid, fitting dominant wall lines by 2D Hough transform with orthogonal clustering, and exporting DXF, SVG "
    "and JSON."
)
para(
    "A two-tier scene tuner (LiquidAITunerEngine) runs at 1.5 Hz across stages 1–3. Tier 1 is offline Apple Vision/Accelerate "
    "telemetry: Laplacian texture variance, specular glare fraction, H/V gradient ratio, ARKit plane count, and translation "
    "versus angular speed. Tier 2 is an optional on-device vision-language policy, Liquid AI LFM2.5-VL-450M at Q4_0 via "
    "LeapSDK [19] (~3.5 s asynchronous), which reads a live JPEG and returns a compact JSON policy. Together they adapt "
    "keyframeBaselineMeters (0.16–0.32 m), priorTrustWeight (0.05–0.45), nccAcceptThresh and planarSnapStrength (0.30–0.85). "
    "If the VLM is unavailable the heuristics keep running. The tuner is implemented and runs in the app; its accuracy "
    "contribution has not been isolated and is not part of the results reported below."
)

# ============================================================================
h1("4  EXPERIMENTS")
h2("4.1  Data, protocol and metrics")
para(
    "All quantitative results use the TUM RGB-D benchmark [20]: freiburg1_room (32 keyframes) and freiburg1_desk (28 keyframes "
    "in room mode, 24 in object mode), with RGB, ground-truth depth, poses and intrinsics per keyframe. Every depth backend "
    "is evaluated on the same frames at its native CoreML input size. Error is the median absolute error between the "
    "predicted depth map and the ground-truth depth in centimetres, with the 90th percentile (p90) and the fraction of pixels "
    "within 5 cm. Latency is CoreML inference per frame on the test Mac. Reconstruction time is wall-clock capture-to-USDZ + "
    "CAD on the same Mac. 'Raw' denotes single-frame neural depth; 'GT-aligned' denotes an evaluation-only linear/Umeyama "
    "scale fit to the ground truth and is not available to the deployed app; 'MVS' denotes ZNCC-verified stereo points; "
    "'Fused' is the full TSDF mesh surface."
)

h2("4.2  Four CoreML depth backends under one protocol")
para(
    "Table 1 and Figure 2 report the shootout. Depth Anything V2 Metric Indoor Small drifts at room range: 63.2 cm on Room, "
    "58.2 cm on Desk. DepthPro2-S is the fastest (27.8 ms) and improves to 8.2 cm on Room once ground-truth scale is applied, "
    "but its raw metric output, which is what the app receives, is 19.4 cm. DA3-Small-3views has no raw metric scale at all; "
    "its Umeyama-aligned scores are 20.9 cm (Room) and 7.9 cm (Desk) and its 3-view batch costs 91.3 ms/frame. MoGe-2 ViT-S "
    "has both the lowest raw error (13.4 cm Room, p90 40.3; 10.3 cm Desk) and the smallest gap between raw and aligned error, "
    "which is the property a prior on a phone needs; it was selected for the AI-Assisted tab, while the Depth Anything V2 "
    "model remains the Normal-tab baseline for A/B comparison."
)
table([
    ["Depth model (CoreML)", "Input", "Size", "Room raw med. (p90; ≤5 cm)", "Desk raw med. (p90; ≤5 cm)", "Latency / fr", "Decision"],
    ["Depth Anything V2 Metric Indoor Small", "518×392 FP16", "47 MB", "63.2 cm", "58.2 cm", "baseline", "Normal-tab baseline"],
    ["DA3-Small-3views (392)", "3 views, 392²", "71.5 MB", "20.9 cm (GT-aligned)*", "7.9 cm (GT-aligned)*", "91.3 ms", "Too slow for 28 views"],
    ["DepthPro2-S (w4)", "640×360 4-bit", "51.4 MB", "19.4 cm (58.1; 12.0%)", "17.4 cm (43.6; 14.8%)", "27.8 ms", "Runner-up; 8.2 cm if GT-aligned*"],
    ["MoGe-2 ViT-S Normal", "512×768 FP16", "69 MB", "13.4 cm (40.3; 24.6%)", "10.3 cm (35.4; 21.8%)", "60.7 / 62.3 ms", "AI-tab prior"],
], widths=[1.55, 0.8, 0.48, 1.42, 1.32, 0.72, 1.38], font=7.4, head=7.2, bold_rows=(4,),
   cap="**Table 1.** CoreML depth backends on TUM RGB-D Room (32 views) and Desk (28 views), same keyframes, Apple Silicon Mac. "
       "*GT-aligned values use ground-truth scale (Umeyama for DA3, per-frame fit for DepthPro2-S) and are an oracle for comparison, not the "
       "deployment setting. Latency is per-frame CoreML inference; DA2 is the fastest.")
figure(ASSETS / "paper_fig2.png", 6.5,
       "**Figure 2.** Raw metric error (solid) versus ground-truth-aligned error (hatched) on TUM RGB-D Room and Desk. DA3-Small-3views "
       "has no raw metric output; DepthPro2-S and MoGe-2 do. MoGe-2 combines the lowest native error with the smallest raw-to-aligned gap.")

h2("4.3  End-to-end reconstruction on TUM RGB-D")
para(
    "Table 2 and Figure 3 report the full pipeline. With the Depth Anything V2 prior the room gives 63.2 cm raw, 5.5 cm "
    "MVS-verified and 14.0 cm fused (213,692 triangles, 8 walls, 11.6 m², 3.75 s). With the MoGe-2 prior the same room gives "
    "raw 13.4 cm, MVS 5.6 cm (10,733 verified points), fused 11.0 cm (28.3% within 5 cm), 152,693 triangles, 7 walls and "
    "10.0 m² in 12.22 s. The desk is the stronger scene: raw 10.3 cm, MVS 3.1 cm (28,883 points), fused 3.7 cm (58.4% within "
    "5 cm), 92,094 triangles, 4 walls and 5.6 m² in 3.80 s. The 24-view desk-object run gives 9.6 → 3.2 → 5.1 cm, 198,150 "
    "triangles and a 31.3 MB USDZ in 3.84 s. The fused room error exceeds the MVS figure because it scores the complete mesh "
    "surface: textured points are accurate, while textureless wall areas are filled by the prior."
)
table([
    ["Scene (views) · backend", "Raw med.", "MVS med.", "Fused med. (≤5 cm)", "Mesh and CAD", "Time (Mac)"],
    ["TUM Room (32) · Normal (DA2)", "63.2 cm", "5.5 cm", "14.0 cm", "213,692 tris · 8 walls · 11.6 m²", "3.75 s"],
    ["TUM Room (32) · AI (MoGe-2)", "13.4 cm", "5.6 cm (10,733 pts)", "11.0 cm (28.3%)", "152,693 tris · 7 walls · 10.0 m²", "12.22 s"],
    ["TUM Desk (28) · room · AI", "10.3 cm", "3.1 cm (28,883 pts)", "3.7 cm (58.4%)", "92,094 tris · 4 walls · 5.6 m²", "3.80 s"],
    ["TUM Desk (24) · object · AI", "9.6 cm", "3.2 cm (50,593 pts)", "5.1 cm (49.3%)", "198,150 tris · USDZ 31.3 MB", "3.84 s"],
], widths=[1.58, 0.62, 1.0, 0.98, 1.74, 0.7], font=7.9, head=7.9, bold_rows=(2,),
   cap="**Table 2.** End-to-end TUM RGB-D results. Raw = single-frame prior; MVS = ZNCC-verified stereo points; Fused = full TSDF mesh "
       "surface (median depth error against ground truth). All timings are Mac measurements of the shared Swift engine.")
figure(ASSETS / "paper_fig3.png", 6.55,
       "**Figure 3.** Outputs of the pipeline on TUM RGB-D: textured USDZ mesh previews for (a) Room, (b) Desk room mode, (c) Desk object "
       "mode, and (d) the vector CAD floorplan extracted from (a). Numbers under each panel are medians in cm: raw → MVS → fused.")

h2("4.4  Device result on iPhone 17")
para(
    "The Release app was also run on the iPhone 17 test device. Seven scans were recorded during development; we report the "
    "single best completed room scan, named Floor 2, because it is the only device run whose mesh is a complete room (Figure 4). "
    "It used 15 frames in a 35.7 s app-recorded session and produced 153,279 triangles, a 15.2 MB USDZ, and a top-down "
    "floorplan covering 12.9 m² (3.92 × 4.72 m) with 52 exported wall segments. No ground-truth depth exists for these scans, "
    "so no error metric is computed and the scan is qualitative evidence only. The other six device runs were four object "
    "scans (0.09–0.25 m²) and two partial room attempts (0.36 and 2.35 m²) with incomplete meshes; they are development "
    "artefacts and support no claim. The Floor 2 scan shows the complete on-device path (ARKit capture, MoGe-2 CoreML, Metal "
    "MVS, TSDF, USDZ and floorplan export) running on the phone; per-stage iPhone timings remain open (Table 4)."
)
figure(ASSETS / "phone_floor2.jpg", 2.75,
       "**Figure 4.** Device result on iPhone 17: the app's preview of scan 'Floor 2' (15 frames, 35.7 s, 12.9 m², 153,279 "
       "triangles, USDZ 15.2 MB). No ground-truth depth exists for this scan; it is a qualitative device run, not an accuracy measurement.")

h2("4.5  What the components contribute")
para(
    "Table 3 summarizes what the evidence separates. Two effects are measured directly. The depth prior dominates raw error: "
    "swapping Depth Anything V2 for MoGe-2 moves room raw from 63.2 to 13.4 cm and fused from 14.0 to 11.0 cm. The MVS stage "
    "then dominates accuracy on textured scenes: it cuts raw error 2.4× on Room (13.4 → 5.6 cm) and 3.3× on Desk (10.3 → "
    "3.1 cm). The MVS-versus-fused difference is also informative: accurate ZNCC points (5.6 cm) coexist with a 11.0 cm "
    "all-surface error on the room, which localises the remaining error in the low-texture regions that the prior fills. Two "
    "further changes (keyframe gating and the letterbox fix) are diagnosed from failures and measured together with the prior "
    "swap; the tuner is implemented but not ablated. The un-isolated rows of Table 3 are the open ablations, and Table 4 lists the failure modes with their status."
)
table([
    ["Change", "Setting compared", "Room (raw / MVS / fused)", "Desk (raw / MVS / fused)", "What it shows"],
    ["Depth prior", "DA2 vs MoGe-2 (same MVS/TSDF)", "63.2 / 5.5 / 14.0 → 13.4 / 5.6 / 11.0 cm", "— (AI only run)", "Prior sets raw error; MVS and TSDF unchanged"],
    ["MVS stage", "Raw vs MVS-verified, MoGe-2", "13.4 → 5.6 cm (2.4×)", "10.3 → 3.1 cm (3.3×)", "Classical stereo carries textured accuracy"],
    ["Mesh surface metric", "MVS points vs full TSDF surface", "5.6 vs 11.0 cm (28.3% ≤5 cm)", "3.1 vs 3.7 cm (58.4% ≤5 cm)", "Room gap localises error in textureless walls"],
    ["Keyframe rule + letterbox", "v3 0.65 m / 16° rule, clamp → 0.24 m gate, black border", "Diagnosed failures; fix not isolated", "—", "Mechanism fixes (F1, F2); isolated delta pending"],
    ["Scene tuner", "Off vs Vision-only vs +VLM", "Implemented in app; not ablated", "—", "Open (Table 4)"],
], widths=[1.05, 1.45, 1.62, 1.25, 1.55], font=7.5, head=7.4,
   cap="**Table 3.** Component summary. Quantified rows are single-variable changes on identical keyframes; the keyframe/letterbox row "
       "and the tuner row are explicitly not isolated ablations.")

h2("4.6  Failure analysis: the first room-mode build")
para(
    "Three failures were found and fixed when the v3 engine was moved from objects to rooms. F1, zero-baseline rotation "
    "keyframes: the earlier rule captured a frame every 0.65 m or on any 16° wrist rotation; rotating in place gives no "
    "parallax and walls collapse, so it was replaced by 0.24 m spacing with translation-gated rotation (Sec. 3.2, up to 28 "
    "keyframes). F2, portrait border smear: CIImage clampedToExtent() stretched border pixels across the landscape CoreML "
    "tensor and produced striped walls; black letterboxing with a 2 px inset removed the artefact. F3, static parameters: "
    "fixed trust and snapping settings cannot serve both blank walls and cluttered desks; the tuner in Sec. 3.5 addresses "
    "this at 1.5 Hz, with its accuracy benefit still to be measured. Current failure modes are listed in Table 4."
)

# ============================================================================
h1("5  DISCUSSION")
h2("5.1  What the depth comparison says")
para(
    "The four-model table separates three properties that are often conflated: speed, sharpness and metric scale. DepthPro2-S "
    "is fastest and sharp; its raw scale is off by 19.4 cm on the room, and a ground-truth alignment is needed to see 8.2 cm. "
    "Depth Anything 3 is a multi-view model whose native output has no absolute scale at 392 px, so its 20.9 cm is an "
    "alignment oracle rather than a deployment number. Depth Anything V2 is the weakest metric estimator at room range. MoGe-2 "
    "is the only model whose native output is competitive with its own aligned version (13.4 versus the aligned variants of "
    "the others), and the residual p90 of 40.3 cm shows how far a single image still is from a measurement. This is why the "
    "system treats the network as a prior: it proposes depth within a band, and geometry decides."
)

h2("5.2  Learned prior versus ten years of geometry")
para(
    "A fair description of PhotoPhantom is: the geometry stages are classical and reused, and the learned contribution is the "
    "depth prior and the failed-area handling. SfM or visual-inertial poses [1, 2, 21], patch or sweep MVS [3–5], TSDF "
    "fusion [6] and Marching Cubes [7] are ten to forty years old, and our ZNCC cost is the classical normalised correlation "
    "that Hirschmüller and Scharstein [18] evaluate as a baseline. The parts that were not available a decade ago on a phone "
    "are a metric point-map network that runs in 60 ms on the Neural Engine, and a GPU shader pipeline that can sweep depth "
    "bands for 28 keyframes inside the app. The measured split is two-sided: on the desk the classical stereo stage removes "
    "about 70% of the prior error (10.3 → 3.1 cm), while on blank walls the network supplies the surface that no matching cost "
    "can recover. Presenting either half alone would misrepresent the result."
)

h2("5.3  Temporal state in single-frame priors")
para(
    "A common point of confusion is whether a ViT-based depth model is temporal. The original ViT [16] processes one image's "
    "patch tokens with no recurrence or hidden state, and MoGe-2 [15] is a single-frame model of that family: one RGB image "
    "in, a point map and metric scale out, with no previous frame entering the computation. Some 2026 vision models are "
    "multi-frame or streaming: DUSt3R and VGGT attend over several views [10, 11], Depth Anything 3 accepts any number of "
    "views [13], Depth Pro 2 has a temporally consistent video mode [12], and LingBot-Map streams with a paged KV memory "
    "[17]. PhotoPhantom places temporal context where it is cheap and metric: ARKit supplies the trajectory, plane-sweep MVS "
    "compares the current frame against 5–8 neighbouring keyframes with exact planar homographies, and the TSDF averages the "
    "result. The single-frame network can therefore be exchanged for a multi-view or video prior later without changing the "
    "geometry stages."
)

h2("5.4  Limitations, threats to validity and open items")
para(
    "Table 4 lists the state of each claim, and the limits are these. Accuracy: the TUM room and desk sequences are 32 and 28 "
    "keyframes long and every number in Sec. 4 is a Mac measurement; end-to-end latency, thermal behaviour and the separate "
    "CoreML versus Metal cost on the iPhone were not measured. Scene coverage: mirrors, clear glass and dark reflective "
    "floors have no consistent photometric match, and the current fallback routes them to the prior, which is untested there; "
    "thin structures below voxel size are not documented; pure in-place panning with less than 10 cm of translation cannot be "
    "triangulated; there is no loop closure or bundle adjustment, so ARKit drift accumulates across long multi-room walks. "
    "Method: the tuner contribution is not isolated, the keyframe and letterbox fixes are diagnosed rather than ablated one "
    "variable at a time, and no learned architecture is proposed; the novelty is the integrated on-device system, the "
    "four-model comparison and the measured prior-geometry split. Finally, the present paper is a single-author technical "
    "report."
)
table([
    ["Failure / trigger", "Mechanism", "Observed or expected behaviour", "Status / mitigation"],
    ["Blank drywall or white ceiling", "No texture gradient: ZNCC peak is flat at every depth", "Prior dominates; TSDF fills a smooth wall", "Mitigated in design: priorTrustWeight, planarSnapStrength; not ablated"],
    ["Direct glare and wet highlights", "Specular pixels break patch similarity between views", "Local ZNCC drop; prior fallback", "Expected; tuner moderates nccAcceptThresh; unmeasured"],
    ["Mirror, window glare, dark glass", "Reflection moves with the camera; stereo sees a virtual surface", "Wrong depth behind the surface", "Not solved; out of current scope"],
    ["Pure in-place rotation", "Baseline B → 0 so disparity d → 0 for all Z", "Walls collapse to infinity (v3 failure F1)", "Fixed by 0.24 m translation-gated keyframes"],
    ["Long multi-room walk", "ARKit VIO drift; no loop closure or bundle adjustment", "Accumulating pose error in mesh and plan", "Not solved; pose-graph loop closure is future work"],
    ["iPhone end-to-end latency", "CoreML + Metal untimed on device; thermal drift unknown", "Expected within Mac range; not established", "Open measurement"],
], widths=[1.25, 1.6, 1.72, 1.8], font=7.6, head=7.5,
   cap="**Table 4.** Failure modes and evidence status. Rows labelled 'expected' are design reasoning, not measurements.")

# ============================================================================
h1("6  CONCLUSION")
para(
    "PhotoPhantom shows on real TUM RGB-D data what a single-frame metric prior adds to a classical multi-view pipeline on a "
    "non-LiDAR smartphone. A MoGe-2 ViT-S prior lowers raw room-depth error from 63.2 cm to 13.4 cm (4.7×) compared with a "
    "Depth Anything V2 baseline and is the strongest native-metric model of the four backends tested (ahead of DepthPro2-S "
    "and DA3-Small-3views); a Metal plane-sweep ZNCC MVS stage then lowers error to 5.6 cm (room) and 3.1 cm (desk), and "
    "weighted TSDF fusion yields textured meshes and 7-/4-wall vector floorplans in 3.8–12.2 s on the Mac; the same pipeline "
    "ran end-to-end on the iPhone 17 for a 15-frame room scan. The prior and the "
    "geometry play different roles: the network fills the textureless parts, and the decade-old stereo stage supplies the "
    "centimetre accuracy on textured surfaces. The open work is a controlled tuner ablation, end-to-end latency measurement on "
    "the iPhone 17, loop closure for multi-room scans and a principled treatment of mirrors and glass."
)

# ============================================================================
h1("DATA, CODE AND ASSISTANCE")
para(
    "TUM RGB-D benchmark [20] was used for evaluation only and is not redistributed. Code, the Swift benchmark harness and "
    "CoreML evaluation scripts are at github.com/m0vs7n3/photophantom. On-device models: MoGe-2 ViT-S Normal FP16 (69 MB), "
    "Depth Anything V2 Metric Indoor Small FP16 (47 MB), DepthPro2-S w4 (51.4 MB), DA3-Small-3views 392 px (71.5 MB), "
    "LFM2.5-VL-450M Q4_0 via LeapSDK. "
    "An AI coding assistant (OpenCode) helped implement the iOS pipeline and harness, and draft figures and text; the author "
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
    ("[19] Liquid AI. “LFM2.5-VL-450M.” Model card, 2026.", "https://huggingface.co/LiquidAI/LFM2.5-VL-450M"),
    ("[20] J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers. “A Benchmark for the Evaluation of RGB-D SLAM Systems.” IEEE/RSJ IROS 2012, pp. 573–580.", "https://doi.org/10.1109/IROS.2012.6385773"),
    ("[21] C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, J. D. Tardós. “ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM.” IEEE Trans. on Robotics, 37(6), 2021.", "https://arxiv.org/abs/2007.11898"),
    ("[22] G. Taubin. “Curve and Surface Smoothing Without Shrinkage.” ICCV 1995, pp. 852–857.", "https://doi.org/10.1109/ICCV.1995.466848"),
]
for text, url in REFS:
    ref_p(text, url)

cp = doc.core_properties
now = dt.datetime(2026, 12, 17, 14, 10, 0)
cp.title = "PhotoPhantom: Single-Frame Metric Depth Priors Meet Plane-Sweep Multi-View Stereo on a Non-LiDAR Smartphone"
cp.author = "m0vs7n3"; cp.last_modified_by = "m0vs7n3"
cp.subject = "Computer Vision final project — preprint"
cp.keywords = "PhotoPhantom; non-LiDAR; metric depth prior; MoGe-2; ViT; plane-sweep MVS; ZNCC; TSDF; Marching Cubes; CAD floorplan; TUM RGB-D; CoreML; Metal"
cp.created = now; cp.modified = now; cp.revision = 2

doc.save(str(OUT_DOCX))
print("Wrote", OUT_DOCX, f"({OUT_DOCX.stat().st_size // 1024} KB)")
r = subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DOCX.parent), str(OUT_DOCX)],
                   capture_output=True, text=True, timeout=180)
if OUT_PDF.exists():
    print("Wrote", OUT_PDF, f"({OUT_PDF.stat().st_size // 1024} KB)")
else:
    print("PDF conversion failed:", r.stderr[-400:]); sys.exit(1)
