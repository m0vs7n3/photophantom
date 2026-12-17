#!/usr/bin/env python3
"""Rebuild phantommap_research_proposal.docx (v0.2) around the shipped PhotoPhantom v1 state.

Keeps the v0.1 document's styles (Kicker/Title/Deck/Normal/Heading/Small), page setup,
header/footer and teal callout, replacing all content with the updated research concept.
Backup of v0.1 is kept beside the output as phantommap_research_proposal_v0.1_backup.docx.
"""
import copy
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

DOWN = Path.home() / "Downloads"
OUT_DOCX = DOWN / "phantommap_research_proposal.docx"
OUT_PDF = DOWN / "phantommap_research_proposal.pdf"
BACKUP = DOWN / "phantommap_research_proposal_v0.1_backup.docx"

if not BACKUP.exists():
    shutil.copy2(OUT_DOCX, BACKUP)

doc = Document(str(BACKUP))
body = doc.element.body
for child in list(body):
    if child.tag != qn("w:sectPr"):
        body.remove(child)

SEC = doc.sections[0]
AVAIL_IN = (SEC.page_width - SEC.left_margin - SEC.right_margin) / 914400


# ----------------------------------------------------------------- helpers
def P(runs, style="Normal"):
    p = doc.add_paragraph(style=style)
    if isinstance(runs, str):
        runs = [(runs, None)]
    for seg in runs:
        text = seg[0]
        bold = seg[1] if len(seg) > 1 else None
        r = p.add_run(text)
        if bold is not None:
            r.bold = bold
    return p


def H1(text):
    return P(text, "Heading 1")


def H2(text):
    return P(text, "Heading 2")


def _set_borders_nil(tbl):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        borders.append(e)
    tblPr.append(borders)


def _cell_margins(cell, top=34, bottom=34, left=64, right=64):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{tag}")
        e.set(qn("w:w"), str(val))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tcPr.append(mar)


def _cell_bottom(cell, color, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "0")
    b.set(qn("w:color"), color)
    borders.append(b)
    tcPr.append(borders)


def callout(text):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.autofit = True
    _set_borders_nil(tbl)
    cell = tbl.cell(0, 0)
    cell.width = Inches(AVAIL_IN)
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "E9F1F1")
    tcPr.append(shd)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    r = p.add_run(text)
    r.font.color.rgb = RGBColor(0x16, 0x2A, 0x3F)
    r.font.size = Pt(9)
    return tbl


def table(rows, widths, font=8.0, head_font=7.8, first_col_bold=True,
          bold_rows=(), space_after=1.2, head_color="126768"):
    if doc.paragraphs:
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    scale = AVAIL_IN / sum(widths)
    widths = [w * scale for w in widths]
    tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.autofit = False
    _set_borders_nil(tbl)
    for ci, w in enumerate(widths):
        for cell in tbl.columns[ci].cells:
            cell.width = Inches(w)
    for ri, row in enumerate(rows):
        tr = tbl.rows[ri]._tr
        trPr = tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if ri == 0:
            th = OxmlElement("w:tblHeader")
            trPr.append(th)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            _cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0.5)
            p.paragraph_format.space_after = Pt(space_after)
            p.paragraph_format.line_spacing = 1.03
            if ri < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            r = p.add_run(str(val))
            r.font.size = Pt(head_font if ri == 0 else font)
            r.bold = ri == 0 or ri in bold_rows or (ci == 0 and first_col_bold)
            if ri == 0:
                _cell_bottom(cell, head_color, 6)
            else:
                _cell_bottom(cell, "D3E1E1", 4)
    return tbl


def hyperlink(paragraph, url, text="\u2197"):
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rs = OxmlElement("w:rStyle")
    rs.set(qn("w:val"), "Hyperlink")
    rPr.append(rs)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    h.append(run)
    paragraph._p.append(h)


def ref(text, url):
    p = doc.add_paragraph(style="Small")
    r = p.add_run(text + " ")
    hyperlink(p, url, "\u2197")
    return p


# ----------------------------------------------------------------- header / footer
hp = SEC.header.paragraphs[0]
hp.runs[0].text = "PHOTOPHANTOM  /  DUAL-SCALE 3D RECONSTRUCTION"
if len(hp.runs) > 1:
    for r in hp.runs[1:]:
        r._r.getparent().remove(r._r)
fp = SEC.footer.paragraphs[0]
fp.runs[0].text = "RESEARCH PROPOSAL  \u2022  v0.2  \u2022  17 DEC 2026     |     "

# ----------------------------------------------------------------- front matter
P("PAPER 04  /  RESEARCH CONCEPT  /  VERSION 0.2  /  17 DEC 2026", "Kicker")
P("PhotoPhantom: On-Device Non-LiDAR 3D Reconstruction and a Dual-Scale Transfer Test on Endoscopic Phantoms", "Title")
P("Can one neural-depth + GPU-stereo reconstruction core map a living room from a non-LiDAR phone \u2014 and a silicone colon phantom from an endoscope?", "Deck")
callout(
    "Core proposal: evaluate a shared 3D reconstruction core \u2014 a metric monocular depth prior, "
    "GPU plane-sweep multi-view stereo (ZNCC), weighted TSDF fusion with Marching Cubes, and a live scene tuner \u2014 "
    "first as the shipped PhotoPhantom iOS app on a non-LiDAR iPhone (Track B; measured on TUM RGB-D: 63.2 \u2192 13.3 cm "
    "raw depth error, 5.6 cm after multi-view stereo, 3.1 cm on Desk), then transferred to a bench-top endoscope "
    "traversing silicone gastrointestinal phantoms with 3D-printed lesions (Track A; planned), against domain-specific "
    "baselines. All in-body work is restricted to phantoms and public datasets; no human or animal subjects.")

# ----------------------------------------------------------------- Abstract
H1("Abstract")
P("PhotoPhantom is a working iOS 3D reconstruction system for standard non-LiDAR iPhones. It combines ARKit 6-DoF "
  "visual\u2013inertial camera poses, a CoreML metric depth prior (MoGe-2 ViT-S Normal, selected from a four-model "
  "on-device comparison), custom Metal plane-sweep ZNCC multi-view stereo, weighted TSDF fusion with Marching Cubes, "
  "mesh post-processing to USDZ, automated CAD floorplan vectorisation (DXF/SVG/JSON), and a live scene tuner that pairs "
  "1.5 Hz Vision/ARKit telemetry with an optional on-device LFM2.5-VL-450M policy. On TUM RGB-D sequences, measured with "
  "a headless Swift harness on Apple Silicon, the neural prior cuts raw room depth error from 63.2 cm to 13.3 cm (4.7\u00d7), "
  "and the stereo stage reaches 5.6 cm median error on Room and 3.1 cm on Desk; fused mesh errors are 11.0 cm and 3.7 cm, "
  "and end-to-end reconstruction takes 3.8\u201312.2 s on the Mac. iPhone timing is not yet measured. This proposal reports "
  "the Track B evidence with its limits, then asks the open research question: does the same reconstruction core transfer "
  "to endoscopic phantom imaging, where texture is weak, specularities are strong, lighting flickers and ARKit poses do "
  "not exist?")

# ----------------------------------------------------------------- 1
H1("1. Scientific problem and positioning")
P("Consider a trainee driving an endoscope through a silicone colon phantom who asks where a flat polyp sits relative to "
  "a fold seen thirty seconds ago, then pointing a phone at a desk and asking for its 3D shape. Both need the same thing: "
  "camera trajectory plus dense geometry from video. The phone problem now has a partial, working answer from this project: "
  "on a stock iPhone 17 without LiDAR, ARKit alone gives sparse points, monocular depth networks are fast on the Neural "
  "Engine but drift at room scale (the Depth Anything V2 Metric Small baseline measures 63.2 cm median error on TUM Room "
  "here [3]), and feed-forward multi-view transformers such as DUSt3R and VGGT [7, 8] or streaming foundation models such as "
  "LingBot-Map [1] need server-class GPUs. Endoscopic reconstruction faces a harder version of the same problem: tissue "
  "breaks the assumptions of classical SLAM through weak texture, strong specularities, deformation and rapid illumination "
  "change, so the field relies on small specialised depth-and-odometry networks and datasets such as EndoSLAM [4] and "
  "Endo-Depth-and-Motion [5]. Whether one geometric core survives both regimes is the research question; the app itself "
  "is engineering.")
P("LingBot-Map [1] is the nearest streaming method: geometric context attention with an anchor, a pose-reference window "
  "and trajectory memory in a paged KV cache, about 20 FPS at 518\u00d7378 over 10,000-frame sequences, state of the art "
  "among streaming methods on Oxford Spires, ETH3D and Tanks and Temples. It has no explicit loop closure and has not been "
  "tested on endoscopy. MoGe-2 [2] is the nearest monocular geometry model: it recovers a metric-scale point map with a "
  "learned scale head, which is why this project selected its ViT-S variant as the depth prior; Depth Pro 2 [9] and Depth "
  "Anything 3 [10] are the other strong single-image and multi-view alternatives tested here. ORB-SLAM3 [6] remains the "
  "classical visual\u2013inertial reference; its GPL-3.0 licence keeps it on the research bench, not in the shipped app. "
  "Neither \u201crun a streaming model on video\u201d nor \u201cbuild an endoscopy viewer\u201d is an adequate novelty claim. "
  "The distinctive working hypothesis is that a shared core \u2014 neural metric prior, GPU plane-sweep stereo, TSDF and a "
  "scene tuner \u2014 transfers measurably to phantom endoscopy with an endoscopy-appropriate depth prior, while exposing "
  "predictable, fixable failure modes under tissue-like appearance.")

# ----------------------------------------------------------------- 2
H1("2. Research questions and falsifiable hypotheses")
P([("\u2022  RQ1 \u2014 Phone generality (measured on Mac, supported). ", True),
   ("Can a neural metric prior, GPU plane-sweep stereo and a live tuner on a non-LiDAR iPhone reach centimetre-level "
    "metric surfaces (<5 cm MVS-verified) and CAD output in seconds? Track B result: yes on TUM RGB-D \u2014 raw room error "
    "63.2 \u2192 13.3 cm (4.7\u00d7), MVS 5.6 cm on Room and 3.1 cm on Desk, fused meshes 11.0 cm and 3.7 cm, 3.8\u201312.2 s "
    "on the Mac. iPhone latency is pending.", False)])
P([("\u2022  RQ2 \u2014 Failure structure and tuning (implemented, ablation pending). ", True),
   ("Do errors concentrate on specular, textureless and low-parallax regions, and does scene-adaptive tuning (Vision "
    "telemetry + optional on-device VLM) lower error relative to fixed parameters? Three root causes were diagnosed and "
    "fixed (zero-baseline rotation keyframes, portrait border smear, static hyper-parameters); a controlled tuner on/off "
    "ablation on stress passes is not yet run.", False)])
P([("\u2022  RQ3 \u2014 Transfer to phantom endoscopy (planned, Track A). ", True),
   ("Does the same core, with an endoscopy-specific depth prior and temporal fusion, reconstruct rigid silicone phantom "
    "trajectories and geometry competitively with endoscopy-specific baselines?", False)])
P([("H1 (supported on Mac). ", True),
   ("A MoGe-2 prior cuts raw room depth error by more than 3\u00d7 against a Depth Anything V2 baseline and yields \u22645 cm "
    "MVS-verified accuracy on TUM Room and Desk: observed 63.2 \u2192 13.3 cm raw (4.7\u00d7) and 5.6 / 3.1 cm MVS-verified.", False)])
P([("H2 (open). ", True),
   ("Scene-adaptive tuning lowers depth and wall error on low-texture and specular stress passes compared with the best "
    "fixed parameters. The tuner is implemented in the live app; the quantitative ablation is pending.", False)])
P([("H3 (planned). ", True),
   ("On rigid phantom sequences with ground-truth geometry, the core matches or beats unsupervised endoscopic "
    "depth-and-odometry baselines on absolute trajectory error, depth RMSE and reconstruction F1. If it collapses on "
    "tissue-like views, the failure structure plus the prior-fusion remedy becomes the contribution.", False)])

# ----------------------------------------------------------------- 3
H1("3. Formal setup")
P("A stream I = {I1, I2, \u2026} arrives from either front-end. On Track B each keyframe carries RGB (1920\u00d71440), an ARKit "
  "VIO pose T_cw = [R | t] in metres and intrinsics K = (fx, fy, cx, cy), sampled at 60 Hz; keyframes fire at 0.24 m "
  "translation; rotation-driven keys require (dist \u2265 0.10 m \u2227 deg \u2265 minDeg) or a large turn of deg \u2265 38\u00b0; up to 28 Room "
  "or 24 Object keyframes are stored. On Track A only endoscope RGB exists; poses come from phantom rail or robot "
  "odometry (ground truth and upper bound) or from a monocular depth-and-pose network [4, 5]. For a reference keyframe r "
  "with neural prior d0, the core sweeps candidate depths d \u2208 [d_min, d_max] around d0, reprojects each hypothesis into "
  "5\u20138 neighbouring keyframes k through plane-induced homographies, scores similarity by ZNCC on a local patch, takes "
  "the winner plus a sub-pixel parabola peak, and back-projects refined depths into a weighted TSDF.")
P("Ground truth for Track B is the TUM RGB-D depth benchmark [13]; for Track A it is the printed phantom CAD, calibrated "
  "step blocks and rail/robot odometry. With F1back and F1base the reconstruction F1 of the core and a domain baseline on "
  "matched sequences, define \u0394 = F1back \u2212 F1base per domain at identical frames, resolution and sequence length; the "
  "transfer claim requires \u0394 \u2265 0 with statistical intervals on rigid phantom sequences (H3), while Track B reports median "
  "absolute depth error, p90 and the fraction of points within 5 cm. No model is trained on evaluation sequences; learned "
  "components are used zero-shot from public releases.")

# ----------------------------------------------------------------- 4
H1("4. What exists now \u2014 PhotoPhantom v1 (Track B, built and verified)")
H2("4.1. Capture front-end and iOS app")
P("The app targets iOS 18+ on iPhone 17 (no LiDAR) and is built with XcodeGen and Swift against ARKit, CoreML, Metal, "
  "Apple Vision/Accelerate and Liquid4All LeapSDK. The scanner stores raw_XX.jpg frames and keyframes.json (pose, "
  "intrinsics, timestamp, reason) so any scan can be replayed exactly. It exposes three tabs: Normal (Depth Anything V2 "
  "Metric Small baseline + Metal MVS), AI-Assisted (MoGe-2 prior + live LiquidAITunerEngine HUD pill and the one-tap "
  "LFM2.5-VL downloader) and Compare (DualComparisonRunner replays identical saved frames and poses through the "
  "counterpart pipeline, showing Split 3D, Normal, AI 3D, CAD Diff and a metrics scorecard). The Release bundle embeds "
  "MoGe2ViTSNormal.mlmodelc, DepthAnythingV2MetricIndoorSmallF16.mlmodelc, the compiled Metal kernels, Assets.car and "
  "LeapSDK; it was installed and launched on the iPhone 17 test device (bundle com.wescan.scanner, display name "
  "PhotoPhantom). Source, build scripts and benchmark artefacts are public at github.com/m0vs7n3/photophantom.")

H2("4.2. Metric depth prior selection (CoreML, Neural Engine)")
P("Four CoreML depth backends were compiled and scored on the same TUM RGB-D keyframes; values are median absolute depth "
  "error (cm) and per-frame latency on Apple Silicon:")
table([
    ["Depth model (CoreML)", "Input \u00b7 precision", "Size", "Room raw", "Desk raw", "Latency", "Decision"],
    ["Depth Anything V2 Metric Indoor Small", "518\u00d7392 \u00b7 FP16", "47 MB", "63.2", "58.2", "baseline", "Normal-tab baseline"],
    ["DA3-Small-3views (392)", "392\u00d7392 \u00b7 3 views", "71.5 MB", "20.9", "7.9*", "91.6 ms", "too slow for 28 views"],
    ["DepthPro2-S (w4)", "640\u00d7360 \u00b7 4-bit", "51.4 MB", "19.4", "17.4", "28.4 ms", "runner-up"],
    ["MoGe-2 ViT-S Normal", "512\u00d7768 \u00b7 FP16", "69 MB", "13.3 (p90 40.0)", "10.3", "62.3 ms", "selected (AI tab)"],
], widths=[1.9, 1.0, 0.52, 0.9, 0.6, 0.64, 1.07], font=7.7, bold_rows=(4,))
P("*DA3 on Desk uses Umeyama scale alignment. MoGe-2 [2] wins on accuracy (4.7\u00d7 lower raw room error than the DA2 "
  "baseline), stays stateless across frames and fits the 28-view budget. A preprocessing fix replaced clampedToExtent() "
  "with clean black letterboxing and a 2 px inset: clamping had stretched portrait border pixels across the landscape "
  "tensor and produced false wall stripes at the image edges.")

H2("4.3. Plane-sweep ZNCC multi-view stereo (Metal GPU)")
P("Multi-view stereo is implemented as custom Metal compute kernels (MVSMetalKernels.txt, 388 lines compiled into the "
  "bundle) following the plane-sweep principle [15]. For each keyframe, candidate depths are swept around the MoGe-2 "
  "prior and warped into 5\u20138 neighbours; patch similarity is ZNCC [16], which subtracts the patch mean and divides by "
  "its standard deviation, so matching is invariant to auto-exposure changes as the phone pans across a lamp or window. "
  "The winning depth is refined with a sub-pixel parabola through the ZNCC peak and a joint bilateral filter guided by "
  "neural depth edges; low-confidence pixels fall back to the prior weighted by priorTrustWeight. The original Room Mode "
  "failed because a 0.65 m spacing rule or any 16\u00b0 wrist rotation created zero-baseline keyframes (t \u2248 0, no disparity); "
  "the 0.24 m translation-gated rule in \u00a73 removes that collapse.")

H2("4.4. TSDF fusion, mesh post-processing and CAD floorplan")
P("Refined depths are fused into a weighted truncated signed distance field following KinectFusion [11]: D \u2190 (W\u00b7D + "
  "w\u00b7d)/(W + w) and W \u2190 W + w inside a truncation band \u00b1\u03c4, after which Marching Cubes [12] extracts the zero level set "
  "as a watertight triangle mesh. MeshPostProcessor removes floater islands, applies Taubin \u03bb/\u03bc smoothing without "
  "shrinkage [17], snaps large near-vertical wall segments to orthogonal planes (planarSnapStrength) while leaving "
  "furniture untouched, and bakes raw JPEG colours into a UV atlas for Apple USDZ export. CADFloorPlanGenerator slices "
  "the mesh above floor level, rasterises a top-down occupancy grid, fits dominant wall lines by 2D Hough transform with "
  "orthogonal clustering, and exports vector DXF, SVG and JSON.")

H2("4.5. Live scene tuner (LiquidAITunerEngine)")
P("Two tiers adapt capture and reconstruction parameters at 1.5 Hz. Tier 1 runs offline on Apple Vision/Accelerate: "
  "Laplacian texture variance (blank drywall vs. cluttered desk), specular glare fraction, horizontal/vertical gradient "
  "ratio, ARKit plane count, and translation versus angular speed. Tier 2 is an optional on-device vision\u2013language "
  "policy, LFM2.5-VL-450M Q4_0 [14] via Liquid4All LeapSDK (~3.5 s asynchronous inference; one-tap download in the app), "
  "which reads a live JPEG and returns a compact JSON policy. Together they adapt keyframeBaselineMeters (0.16\u20130.32 m), "
  "priorTrustWeight (0.05\u20130.45), nccAcceptThresh and planarSnapStrength (0.30\u20130.85). If the VLM is absent or slow, the "
  "Vision heuristics keep running; the app works with zero downloads. The tuner is integrated and running in the app; its "
  "accuracy effect has not yet been isolated in an ablation.")

H2("4.6. Measured results on TUM RGB-D (Track B evidence)")
table([
    ["Scene \u00b7 backend", "Raw", "MVS", "Fused", "Output mesh and CAD", "Time (Mac)"],
    ["TUM Room 32v \u00b7 Normal (DA2)", "63.2 cm", "5.5 cm", "14.0 cm", "213,692 tris \u00b7 8 walls \u00b7 11.6 m\u00b2", "3.75 s"],
    ["TUM Room 32v \u00b7 AI (MoGe-2)", "13.3 cm", "5.6 cm", "11.0 cm (28.3% \u22645 cm)", "152,693 tris \u00b7 7 walls \u00b7 10.0 m\u00b2", "12.22 s"],
    ["TUM Desk 28v \u00b7 room \u00b7 AI", "10.3 cm", "3.1 cm", "3.7 cm (58.4% \u22645 cm)", "92,094 tris \u00b7 4 walls \u00b7 5.6 m\u00b2", "3.80 s"],
    ["TUM Desk 24v \u00b7 object \u00b7 AI", "9.6 cm", "3.2 cm", "5.1 cm (49.3% \u22645 cm)", "198,150 tris \u00b7 USDZ 31.3 MB", "3.84 s"],
], widths=[1.6, 0.62, 0.62, 1.12, 2.12, 0.72], font=7.7, bold_rows=(2,))
P("Protocol: headless Swift + CoreML + Metal harness on Apple Silicon; every depth backend is scored on identical "
  "keyframes against TUM RGB-D ground truth [13]; errors are median absolute depth error in cm. Raw = single-frame neural "
  "depth; MVS = ZNCC-verified stereo points; Fused = the full TSDF mesh surface, including textureless wall areas carried "
  "by the prior, which is why the fused figure can exceed the MVS figure. All timings are Mac measurements; end-to-end "
  "latency on the iPhone is pending.")

H2("4.7. Limits observed so far")
P("Mirrors, glass and blank drywall starve photometric matching and route to the neural prior; there is no loop closure "
  "or bundle adjustment, so ARKit drift accumulates across long multi-room walks; pure in-place panning without \u226510 cm "
  "translation under-constrains depth; fusion runs after capture rather than as a 60 Hz streaming mesh; and the tuner's "
  "benefit, iPhone latency and thermal behaviour are not yet measured. These are reported as first-class results, not "
  "hidden.")

# ----------------------------------------------------------------- 5
H1("5. Remaining method \u2014 Track A phantom rig and shared extensions (planned)")
H2("5.1. Bench-top phantom rig")
P("A commercial USB endoscope camera module on a straight guide tube traverses a silicone stomach/colon phantom along a "
  "repeatable rail; 3D-printed polyps, folds and calibrated step blocks of known dimensions provide geometric ground "
  "truth. A dimmable ring light reproduces illumination flicker and specular stress tests. The budget fits the $70\u2013100 "
  "envelope: camera module, silicone and tubing, printed inserts, rail hardware, plus a few hours of rented cloud GPU if "
  "remote baselines are run. Exact camera module and GPU vendor are pending and labelled as such; no human or animal "
  "tissue is used at any stage.")
H2("5.2. Adapting the core to endoscopy")
P("The core stays the same; three interfaces change. (i) Pose source: ARKit VIO is replaced by rail/robot odometry for "
  "ground truth and, for the deployable path, a monocular depth-and-pose network or visual\u2013inertial baseline [4, 5]. "
  "(ii) Depth prior: MoGe-2 zero-shot is compared with an endoscopy-trained unsupervised prior [4]; the tuner's "
  "low-texture and glare signals already target this regime, raising priorTrustWeight and tightening NCC acceptance near "
  "highlights. (iii) Geometry scale: sweep ranges, neighbour counts and TSDF voxel size are re-tuned to the endoscope's "
  "motion and phantom volume. The iOS viewer gains a remote camera-monitor mode so the same front-end serves both tracks.")
H2("5.3. Server streaming reference and classical baseline")
P("LingBot-Map [1] runs as the streaming foundation-model reference on a rented CUDA GPU (FlashInfer backend preferred, "
  "SDPA documented as fallback) in direct mode for short sequences and windowed VO mode beyond a few thousand frames; it "
  "is untested until that run happens. ORB-SLAM3 [6] runs offline on the phone track as the geometric reference only; "
  "GPL-3.0 code stays on the research workstation and out of the shipped app.")
H2("5.4. Safety, ethics and compliance")
P("Phantom-only by design: no in-vivo imaging of humans or animals, no clinical data collection, only published "
  "de-identified datasets [4, 5] plus public phantom sequences. Room captures use the student's own spaces with consent of "
  "occupants and no faces. Biosafety review covers silicone and printed materials only. The device is a bench visualisation "
  "prototype, never a diagnostic tool.")

# ----------------------------------------------------------------- 6
H1("6. Experimental programme and validation plan")
table([
    ["Evaluation axis", "Protocol and primary outcome", "Status"],
    ["Phone accuracy", "TUM Room/Desk keyframes; DA2 vs MoGe-2; raw \u2192 MVS \u2192 fused; median error, p90, % \u22645 cm, triangles, walls, area.", "Measured on Mac (\u00a74.6)"],
    ["Phone ablations", "Tuner off vs Vision-only vs +VLM; MVS on/off; 0.65 m / 16\u00b0 vs 0.24 m gated keys; clamp vs letterbox; blank-wall, glass and low-light stress passes.", "Tuner and stress ablations pending"],
    ["On-device latency", "Release build on iPhone 17, 24\u201332 keyframes, capture \u2192 USDZ + CAD; CoreML vs Metal breakdown; thermal drift.", "Pending"],
    ["Phantom transfer", "Rigid phantom sequences with ground truth; core vs EndoSLAM [4], Endo-Depth-and-Motion [5], single-frame depth and no-pose fusion; ATE, depth RMSE, reconstruction F1.", "Planned (Track A)"],
    ["Failure structure and envelope", "Specular, low-texture and flicker passes; error vs texture/glare telemetry; resolution, length and lighting sweep.", "Telemetry exists; study planned"],
    ["Viewer utility", "Timed lesion-relocalisation and measurement tasks in the viewer; task success and latency.", "Planned"],
], widths=[1.05, 4.1, 1.48], font=7.9)
P("Splits and leakage: TUM RGB-D sequences are used only for evaluation, never for training; phantom trajectories are "
  "split by phantom and trajectory so that no phantom appears in both calibration and test. All methods see identical "
  "frames, resolution and sequence length. Repeatability: learning-based baselines are run with fixed seeds where "
  "supported, repeated across trajectories, and failure cases are reported alongside intervals. Support and refutation: "
  "H1 is supported if the prior cuts raw error by >3\u00d7 and MVS-verified error is \u22645 cm (met on Mac); H2 is supported "
  "only if tuning lowers error on at least two stress passes with non-overlapping intervals, otherwise the Vision-only "
  "fallback is reported; H3 is supported only by matched-sequence gains over domain baselines on rigid phantom data \u2014 if "
  "the backend collapses on phantom views, the paper is reframed as a documented failure analysis with prior fusion as "
  "the remedy.")

# ----------------------------------------------------------------- 7
H1("7. Baselines, ablations and what the current evidence shows")
P("Track B baselines are Depth Anything V2 Metric Small (measured: 63.2 cm raw, 5.5 cm MVS, 14.0 cm fused), DepthPro2-S "
  "(19.4 cm raw), DA3-Small-3views (20.9 cm raw), ARKit sparse feature points (no dense surface), and naive single-view "
  "depth back-projection. Track A baselines are EndoSLAM unsupervised depth-and-odometry [4], Endo-Depth-and-Motion [5], "
  "single-frame depth, no-pose naive fusion, LingBot-Map on a rented GPU [1], and a privileged-pose oracle where "
  "computable.")
P("Four ablations already distinguish components on TUM Room: (i) depth prior \u2014 DA2 gives 63.2 cm raw and 14.0 cm fused, "
  "MoGe-2 gives 13.3 cm raw and 11.0 cm fused; (ii) MVS stage \u2014 raw \u2192 MVS improves 13.3 \u2192 5.6 cm on Room and "
  "10.3 \u2192 3.1 cm on Desk; (iii) mode/fusion \u2014 MVS-verified points (5.6 cm) versus full fused surface (11.0 cm) exposes "
  "where the prior carries textureless walls; (iv) failure fixes \u2014 the 0.24 m translation-gated keyframe rule replaces "
  "the collapsed 0.65 m / 16\u00b0 baseline, and black letterboxing replaces the smearing clamp. Planned ablations: tuner off / "
  "Vision-only / Vision+VLM; MVS off; keyframe spacing; prior fusion into the endoscopy track; FlashInfer versus SDPA for "
  "the streaming reference. Any removal without measurable effect leaves the claimed contribution. Primary metrics are "
  "median absolute depth error, p90, fraction \u22645 cm, absolute trajectory error, depth RMSE, reconstruction "
  "accuracy/completeness/F1, wall count and area error, wall-clock latency on Mac and iPhone, GPU hours and cost.")

# ----------------------------------------------------------------- 8
H1("8. Expected contributions and acceptance conditions")
P([("C1 \u2014 A working on-device non-LiDAR pipeline with evidence (built, measured on Mac). ", True),
   ("Swift/CoreML/Metal reconstruction on iPhone-class hardware, a four-model depth-prior comparison, and TUM RGB-D "
    "numbers (raw 63.2 \u2192 13.3 cm; MVS 5.6 / 3.1 cm; fused 11.0 / 3.7 cm; USDZ and CAD outputs).", False)])
P([("C2 \u2014 A two-tier scene tuner for prior-versus-geometry arbitration (built, evaluation pending). ", True),
   ("1.5 Hz Vision/ARKit telemetry plus an optional on-device LFM2.5-VL-450M policy that adapts trust, NCC acceptance and "
    "planar snapping under weak texture and glare, with an offline fallback.", False)])
P([("C3 \u2014 A phantom-validated dual-scale benchmark and failure taxonomy (planned). ", True),
   ("A repeatable bench rig, public phantom sequences, matched metrics across phone and endoscopic tracks, and a costed "
    "capture-to-viewer recipe.", False)])
P("The central claim \u2014 dual-scale transfer \u2014 succeeds only with matched-sequence gains over endoscopy baselines on rigid "
  "phantom data plus a predictive failure analysis. Track B evidence satisfies H1 but is not sufficient on its own; a "
  "result that merely runs the core on phantom video, or a phone-mesh screenshot, is not the claim.")

# ----------------------------------------------------------------- 9
H1("9. Feasible milestones, ownership and publication positioning")
P("M0 (done, Nov\u2013Dec 2026): PhotoPhantom built and installed on iPhone 17; CoreML depth comparison; Metal ZNCC MVS, "
  "weighted TSDF + Marching Cubes, mesh post-processing, CAD floorplan and LiquidAITunerEngine implemented; TUM "
  "Room/Desk benchmark harness run on Mac. M1 (weeks 1\u20132): phantom rig, moulds and printed inserts; reproduce the "
  "EndoSLAM baseline and run the core zero-shot on public phantom/Hamlyn sequences; measure iPhone latency; go/no-go on "
  "GPU cost. M2 (weeks 3\u20135): phantom dataset with ground truth; transfer experiments and failure taxonomy; tuner "
  "ablation (Vision vs. VLM) and stress passes; prior-fusion tests. M3 (weeks 6\u20137): ablations, operating-envelope "
  "study, statistical replication, cost accounting. M4 (week 8): manuscript, figures, demo video.")
P("Ownership: single author m0vs7n3 owns the rig, pipeline, app and evaluation; supervisor Ibragim Atadjanov. Resources: "
  "TUM RGB-D verified; PhotoPhantom code and Release app verified; four CoreML depth models verified; EndoSLAM and "
  "Hamlyn data pending; phantom rig pending; LingBot-Map GPU run untested. Room captures stay in the student's own spaces "
  "with consent; no faces; all heavy compute remote; no patient data anywhere.")
P("Possible audience: MICCAI/ICIP/IPCAI workshops on endoscopic vision for the phantom transfer study; ICCV/ECCV workshops "
  "on on-device and streaming reconstruction for the failure analysis and tuner; IROS/ICRA if real-time bench operation "
  "is substantiated. A single-phantom demo alone would not justify a main-conference claim.")

# ----------------------------------------------------------------- 10
H1("10. Principal risks and mitigations")
table([
    ["Risk", "Early check / trigger", "Fallback that preserves the question"],
    ["Endoscopy transfer degrades on tissue-like views", "Zero-shot EndoSLAM/Hamlyn run in M1", "Pre-registered failure-analysis framing; prior-fusion and glare analysis as the contribution"],
    ["Phantom rig cost or delay", "Bill of materials and print test in M1; $70\u2013100 cap", "Start from public EndoSLAM synthetic/ex-vivo sequences; 3D-print a simple phantom first"],
    ["iPhone latency or thermal limits", "Measure the Release build on iPhone 17 in M1", "Fewer keyframes or lower resolution on device; the Mac harness stays the stated evaluation platform"],
    ["Tuner benefit not significant", "Tuner on/off ablation in M2", "Report the Vision-only fallback as the contribution; drop the VLM knob if it adds nothing"],
    ["Cloud GPU budget (LingBot-Map)", "Profile cost per sequence in M1", "Cap hours and use windowed VO; if unaffordable, compare against endoscopy baselines only and mark LingBot-Map as untested"],
    ["Regulatory overreach in writing", "Every draft checked against scope", "Phantom-only, bench visualisation prototype; never claim diagnostic use"],
], widths=[1.35, 1.52, 3.76], font=7.9)
P("Permissions and safeguards: TUM RGB-D and public endoscopic datasets are used under their research terms and are not "
  "redistributed; no ethics approval for human or animal imaging is required because none is performed; phantom materials "
  "need only standard lab hygiene. Support needed: confirmation of category fit (D primary, A secondary) and access to a "
  "lab bench/rail; the supervisor's sign-off on the phantom-only scope.")

# ----------------------------------------------------------------- references
refs_h = H1("Selected references")
refs_h.paragraph_format.page_break_before = True
REFS = [
    ("[1] Chen, L.-Z., Gao, J., Chen, Y., Cheng, K. L., Sun, Y., et al. \u201cLingBot-Map: Geometric Context Transformer for Streaming 3D Reconstruction.\u201d ECCV, 2026. arXiv:2604.14141.", "https://arxiv.org/abs/2604.14141"),
    ("[2] Wang, R., Xu, S., Dong, Y., Deng, Y., Xiang, J., Lv, Z., Sun, G., Tong, X., Yang, J. \u201cMoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details.\u201d arXiv:2507.02546, 2025.", "https://arxiv.org/abs/2507.02546"),
    ("[3] Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., Zhao, H. \u201cDepth Anything V2.\u201d NeurIPS, 2024. arXiv:2406.09414.", "https://arxiv.org/abs/2406.09414"),
    ("[4] Ozyoruk, K. B., et al. \u201cEndoSLAM Dataset and an Unsupervised Monocular Visual Odometry and Depth Estimation Approach for Endoscopic Videos.\u201d Medical Image Analysis, 71, 2021. arXiv:2006.16670.", "https://arxiv.org/abs/2006.16670"),
    ("[5] Recasens, D., et al. \u201cEndo-Depth-and-Motion: Reconstruction and Tracking in Endoscopic Videos Using Depth Networks and Photometric Constraints.\u201d IEEE Robotics and Automation Letters, 6(3), 2021. arXiv:2103.16525.", "https://arxiv.org/abs/2103.16525"),
    ("[6] Campos, C., Elvira, R., G\u00f3mez Rodr\u00edguez, J. J., Montiel, J. M. M., Tard\u00f3s, J. D. \u201cORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM.\u201d IEEE Transactions on Robotics, 37(6), 2021. arXiv:2007.11898.", "https://arxiv.org/abs/2007.11898"),
    ("[7] Wang, S., Leroy, V., Cabon, Y., Chidlovskii, B., Revaud, J. \u201cDUSt3R: Geometric 3D Vision Made Easy.\u201d CVPR, 2024. arXiv:2312.14132.", "https://arxiv.org/abs/2312.14132"),
    ("[8] Wang, J., Chen, M., Karaev, N., Vedaldi, A., Rupprecht, C., Novotny, D. \u201cVGGT: Visual Geometry Grounded Transformer.\u201d CVPR, 2025. arXiv:2503.11651.", "https://arxiv.org/abs/2503.11651"),
    ("[9] Hu, P., Mihajlovic, M., Duong, L., Lipson, L., Dong, W., Delaunoy, A., Richter, S. R., Koltun, V. \u201cDepth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth.\u201d arXiv:2611.26603, 2026.", "https://arxiv.org/abs/2611.26603"),
    ("[10] Lin, H., Chen, S., Liew, J. H., Chen, D. Y., Li, Z., Shi, G., Feng, J., Kang, B. \u201cDepth Anything 3: Recovering the Visual Space from Any Views.\u201d arXiv:2511.10647, 2025.", "https://arxiv.org/abs/2511.10647"),
    ("[11] Newcombe, R. A., Davison, A. J., Izadi, S., Kohli, P., Hilliges, O., Shotton, J., et al. \u201cKinectFusion: Real-Time Dense Surface Mapping and Tracking.\u201d ISMAR, 2011. doi:10.1109/ISMAR.2011.6092378.", "https://doi.org/10.1109/ISMAR.2011.6092378"),
    ("[12] Lorensen, W. E., Cline, H. E. \u201cMarching Cubes: A High Resolution 3D Surface Construction Algorithm.\u201d ACM SIGGRAPH (Computer Graphics 21(4)), 1987. doi:10.1145/37401.37422.", "https://doi.org/10.1145/37401.37422"),
    ("[13] Sturm, J., Engelhard, N., Endres, F., Burgard, W., Cremers, D. \u201cA Benchmark for the Evaluation of RGB-D SLAM Systems.\u201d IEEE/RSJ IROS, 2012. doi:10.1109/IROS.2012.6385773.", "https://doi.org/10.1109/IROS.2012.6385773"),
    ("[14] Liquid AI. \u201cLFM2.5-VL-450M.\u201d Model card, 2026. huggingface.co/LiquidAI/LFM2.5-VL-450M.", "https://huggingface.co/LiquidAI/LFM2.5-VL-450M"),
    ("[15] Collins, R. T. \u201cA Space-Sweep Approach to True Multi-Image Matching.\u201d CVPR, 1996, pp. 358\u2013363. ieeexplore.ieee.org/document/517097.", "https://ieeexplore.ieee.org/document/517097/"),
    ("[16] Hirschm\u00fcller, H., Scharstein, D. \u201cEvaluation of Stereo Matching Costs on Images with Radiometric Differences.\u201d IEEE TPAMI, 31(9), 1582\u20131599, 2009. doi:10.1109/TPAMI.2008.221.", "https://doi.org/10.1109/TPAMI.2008.221"),
    ("[17] Taubin, G. \u201cCurve and Surface Smoothing Without Shrinkage.\u201d ICCV, 1995, pp. 852\u2013857. doi:10.1109/ICCV.1995.466848.", "https://doi.org/10.1109/ICCV.1995.466848"),
]
for text, url in REFS:
    ref(text, url)

# ----------------------------------------------------------------- resources + disclosure
H1("Data, code and model resources")
P([("Data. ", True), ("TUM RGB-D benchmark (freiburg1_room, freiburg1_desk) [13] \u2014 verified and used for all Track B "
   "numbers; not redistributed. EndoSLAM ex-vivo, synthetic and phantom splits [4] \u2014 pending download/reproduction. "
   "Endo-Depth-and-Motion and Hamlyn sequences [5] \u2014 pending. Bench silicone phantom with printed inserts \u2014 pending "
   "purchase and fabrication.", False)])
P([("Code. ", True), ("PhotoPhantom iOS app and benchmark harness \u2014 github.com/m0vs7n3/photophantom (public; Swift, "
   "CoreML, Metal, XcodeGen; verified to build and run on iPhone 17). CAD floorplan and USDZ exporters are in the same "
   "repository.", False)])
P([("Models. ", True), ("MoGe-2 ViT-S Normal (CoreML FP16, 69 MB) \u2014 verified in app; Depth Anything V2 Metric Indoor "
   "Small (CoreML FP16, 47 MB) \u2014 verified; DepthPro2-S (CoreML w4, 51.4 MB) and DA3-Small-3views (CoreML, 392 px, "
   "71.5 MB) \u2014 verified for benchmarking only; LFM2.5-VL-450M Q4_0 via LeapSDK [14] \u2014 integrated, evaluation pending; "
   "LingBot-Map [1] \u2014 untested, requires a CUDA GPU.", False)])

H1("Assistance disclosure")
P("An AI coding assistant (OpenCode) helped implement the iOS pipeline and benchmark harness, draft the poster and deck "
  "visuals, and edit this proposal. The author set the scope, ran the device build and install, verified the measurements, "
  "checked the cited papers and links, and is responsible for all claims.")

# ----------------------------------------------------------------- core properties
cp = doc.core_properties
now = dt.datetime(2026, 12, 17, 12, 45, 0)
cp.title = "PhotoPhantom: On-Device Non-LiDAR 3D Reconstruction and a Dual-Scale Transfer Test on Endoscopic Phantoms"
cp.author = "m0vs7n3"
cp.last_modified_by = "m0vs7n3"
cp.subject = "Research project proposal (v0.2) — PhotoPhantom + endoscopic phantom transfer plan"
cp.keywords = "PhotoPhantom; non-LiDAR; monocular metric depth; MoGe-2; plane-sweep MVS; ZNCC; TSDF; CAD floorplan; endoscopy phantom; EndoSLAM"
cp.comments = "v0.2 updated 17 Dec 2026 to reflect the shipped PhotoPhantom v1 state and TUM RGB-D evidence."
cp.created = now
cp.modified = now
cp.revision = 2

doc.save(str(OUT_DOCX))
print("Wrote", OUT_DOCX, f"({OUT_DOCX.stat().st_size // 1024} KB)")

# ----------------------------------------------------------------- PDF
r = subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(DOWN), str(OUT_DOCX)],
                   capture_output=True, text=True, timeout=180)
if OUT_PDF.exists():
    print("Wrote", OUT_PDF, f"({OUT_PDF.stat().st_size // 1024} KB)")
else:
    print("PDF conversion failed:", r.stderr[-400:])
    sys.exit(1)
