#!/usr/bin/env python3
"""Curate real-world image/video sources into `.formline` capture bundles.

Subagent 1 (DATA) deliverable for the iPhone 17 LingBot-Map 2.0 feasibility simulation.
Contract: tools/lingbot_iphone/sim/INTERFACES.md + docs/FORMLINE_SESSION.md.

What this script does
---------------------
1. ``build``  selects 16-21 overlapping frames per sequence from real sources
   (LingBot-Map 2.0 HF example scenes, LingBot-Map 2.0 demo video PIP insets,
   Wikimedia Commons CC0/CC-BY real videos), writes JPEG q=92 frames, the
   `.formline` ``manifest.json`` + ``frames.jsonl`` under
   ``/tmp/opencode/sim/sequences/<id>.formline/`` and writes
   ``/tmp/opencode/sim/dataset_manifest.json`` (schema in INTERFACES.md).
2. ``verify`` re-opens every bundle, PIL-verifies every JPEG, checks that
   ``frameCount`` matches ``frames.jsonl`` and the frame files on disk, checks
   required manifest/frame-record fields and identity pose/dummy intrinsics.
3. ``sheet`` renders the per-sequence sample contact sheet
   (``/tmp/opencode/sim/results/dataset_sheet.jpg``).
4. ``all`` runs build -> verify -> sheet (default).

Conventions
-----------
* ``pose_source`` is ``"none"`` for every sequence: public media has no ARKit
  VIO, so bundles carry identity ``cameraToWorld`` and dummy pinhole intrinsics
  (fx = fy = 0.85 * max(W, H), cx = W/2, cy = H/2). Sim3/fusion must use model
  poses, never these dummy values.
* ``manifest.mode`` is the `.formline` capture mode (``object`` for tabletop /
  single-object scenes, ``room`` otherwise, including outdoor walkthroughs);
  the finer ``kind`` (``object|room|outdoor``) lives in dataset_manifest.json.
* Frames are upright RGB JPEG q=92 (EXIF transpose applied). 4K video sources
  are downscaled to <=1920 px on the long edge (recorded in notes and
  ``bundle_width``/``bundle_height``); original dimensions are recorded as
  ``orig_width``/``orig_height``.
* Frame-directory sources (LingBot HF examples) are recorded by original frame
  index (``selected_frame_indices``); video sources record both the original
  frame number (``selected_frame_indices``) and ``selected_times_s``.
* Timestamps: actual relative source time for videos; assumed 30 fps source
  cadence for frame directories.

Source provenance
-----------------
* LingBot-Map 2.0 HF examples: https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples
  (apartment.tar, courthouse.tar, university.tar, bund.tar; CC BY-NC 4.0).
  Raw tars are downloaded to /tmp/opencode/sim/raw/lingbot_examples, extracted
  one scene at a time, and deleted after frame selection (only selected frames
  are kept in bundles).
* LingBot-Map 2.0 demo video: https://huggingface.co/datasets/robbyant/lingbot-map-v2-demo
  (demo.mp4; CC BY-NC 4.0). The film is mostly motion graphics / rendered point
  clouds; the only real footage is the ~384x216 picture-in-picture inset at the
  top right (bbox x=1489..1872, y=45..260 in 1920x1080). Two sequences are
  cropped from that inset and labelled as such.
* Public videos: Wikimedia Commons originals (exact file URLs, licences and
  authors are stored per sequence in SEQUENCES below and in the dataset
  manifest). Downloads live in /tmp/opencode/sim/raw/public/.
* Paper/repo visuals are copied to /tmp/opencode/sim/supplementary/ and listed
  under ``supplementary_media`` (not multi-view sequences).

Rebuild:  /tmp/opencode/phase1/.venv/bin/python tools/lingbot_iphone/sim/dataset_curation.py all
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

REPO = Path(__file__).resolve().parents[3]
SIM_ROOT = Path("/tmp/opencode/sim")
RAW = SIM_ROOT / "raw"
SEQUENCES_DIR = SIM_ROOT / "sequences"
RESULTS_DIR = SIM_ROOT / "results"
SUPP_DIR = SIM_ROOT / "supplementary"
DATASET_MANIFEST = SIM_ROOT / "dataset_manifest.json"
REPO_MANIFEST = REPO / "tools/lingbot_iphone/sim/dataset_manifest.json"
SHEET_PATH = RESULTS_DIR / "dataset_sheet.jpg"
REPO_SHEET = REPO / "docs/sim_assets/dataset_sheet.jpg"

LINGBOT_EXAMPLES_URL = "https://huggingface.co/datasets/robbyant/lingbot-map-v2-examples"
LINGBOT_DEMO_URL = "https://huggingface.co/datasets/robbyant/lingbot-map-v2-demo"
LINGBOT_LICENCE = "CC BY-NC 4.0 (LingBot-Map 2.0 repository/dataset licence)"
LINGBOT_ATTRIBUTION = "Robbyant Team, LingBot-Map 2.0 (https://github.com/robbyant/lingbot-map-v2)"

DEMO_CROP = dict(x=1489, y=45, w=384, h=216)  # 16:9 inset in demo.mp4 (1920x1080)


def _seq(**kw):
    kw.setdefault("pose_source", "none")
    return kw


def _range(start, stop_inclusive, step):
    return list(range(start, stop_inclusive + 1, step))


def _times(t0, dt, n):
    return [round(t0 + k * dt, 4) for k in range(n)]


# ---------------------------------------------------------------------------
# Curated sequence specification (frozen provenance; edit deliberately)
# ---------------------------------------------------------------------------
SEQUENCES = [
    # ---------------- LingBot-Map 2.0 HF example scenes (4 scenes) ----------
    _seq(
        id="apt_a", title="Apartment A - living room to kitchen orbit (LingBot example)",
        kind="room", mode="room", capturePattern="walkthrough", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_apartment/apartment",
        indices=_range(0, 40, 2),
        notes="apartment.tar frames 00000000.jpg.. extracted to example/apartment order; living-room orbit panning toward open kitchen. Original 4K JPEGs kept at native resolution.",
    ),
    _seq(
        id="apt_b", title="Apartment B - kitchen walkthrough (LingBot example)",
        kind="room", mode="room", capturePattern="walkthrough", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_apartment/apartment",
        indices=_range(420, 459, 2),
        notes="apartment.tar second window (directory order 420..458, later part of the walkthrough): living room sofa/TV wall -> open kitchen -> doorway walls; best-overlap late window (ORB min/median 70/497 matches/step; window 380..458 spans the same rooms). Original 4K JPEGs kept at native resolution.",
    ),
    _seq(
        id="uni_a", title="University A - snowy campus path walk (LingBot example)",
        kind="outdoor", mode="room", capturePattern="walkthrough", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_university/university",
        indices=_range(0, 95, 5),
        notes="university.tar frames 0..95 step 5: covered walkway between bare trees toward glass building (ORB median 100 matches/step).",
    ),
    _seq(
        id="uni_b", title="University B - terrace approach orbit (LingBot example)",
        kind="outdoor", mode="room", capturePattern="orbit", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_university/university",
        indices=_range(228, 323, 5),
        notes="university.tar second window: pan around green-glass building and terrace railing (ORB median 200 matches/step).",
    ),
    _seq(
        id="court_a", title="Courthouse A - front facade orbit (LingBot example)",
        kind="outdoor", mode="room", capturePattern="orbit", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_courthouse/courthouse",
        indices=_range(0, 100, 5),
        notes="courthouse.tar frames 0..100 step 5: camera orbits neoclassical courthouse from steps around right wing (ORB median 47 matches/step).",
    ),
    _seq(
        id="court_b", title="Courthouse B - colonnade and windows orbit (LingBot example)",
        kind="outdoor", mode="room", capturePattern="orbit", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_courthouse/courthouse",
        indices=_range(117, 212, 5),
        notes="courthouse.tar second window: columns, arched windows and cornice from a different orbit segment (ORB median 26 matches/step).",
    ),
    _seq(
        id="bund_a", title="The Bund A - sidewalk crowd forward ride (LingBot example)",
        kind="outdoor", mode="room", capturePattern="walkthrough", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_bund/bund",
        indices=_range(240, 278, 2),
        notes="bund.tar frames 240..278 step 2 (source frame numbers 034830..? in directory order): forward motion past stone facades, blue sign and pedestrians (ORB median 216 matches/step).",
    ),
    _seq(
        id="bund_b", title="The Bund B - intersection and crosswalk forward ride (LingBot example)",
        kind="outdoor", mode="room", capturePattern="walkthrough", source_type="lingbot_hf_example",
        source_url=LINGBOT_EXAMPLES_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="frame_dir", source="extract_bund/bund",
        indices=_range(100, 138, 2),
        notes="bund.tar second window: crossing intersection, red-brick building and road furniture (ORB median 167 matches/step).",
    ),
    # ---------------- LingBot-Map 2.0 demo video (real-footage PIP inset) -----
    _seq(
        id="demo_apt_pip", title="Demo video PIP inset - apartment kitchen walkthrough",
        kind="room", mode="room", capturePattern="walkthrough", source_type="lingbot_demo_video",
        source_url=LINGBOT_DEMO_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="video", source="lingbot_demo/demo.mp4",
        times=[round(166.95 + k * 2.0 / 24.0, 4) for k in range(20)], crop=DEMO_CROP,
        notes="demo.mp4 is motion graphics + rendered point clouds; real footage only appears in the 384x216 PIP inset (top-right, x=1489..1872, y=45..260). Cropped inset at 24 fps source times 166.95..168.53 s (2-frame step), sped-up apartment walkthrough living room->kitchen->fridge. Real pixels are only 384x216.",
    ),
    _seq(
        id="demo_store_pip", title="Demo video PIP inset - supermarket aisle walkthrough",
        kind="room", mode="room", capturePattern="walkthrough", source_type="lingbot_demo_video",
        source_url=LINGBOT_DEMO_URL, licence=LINGBOT_LICENCE, attribution=LINGBOT_ATTRIBUTION,
        source_kind="video", source="lingbot_demo/demo.mp4",
        times=_times(20.0, 0.2, 20), crop=DEMO_CROP,
        notes="Same 384x216 PIP inset crop from demo.mp4, source times 20.00..23.80 s at 0.2 s step: slow forward dolly along a warehouse-store aisle with stocked shelves, ending in a turn into the next aisle (real footage inset only; later inset frames are rapid jump cuts and were not used). Real pixels are only 384x216.",
    ),
    # ---------------- Public real videos: Wikimedia Commons -------------------
    _seq(
        id="bus_athens", title="Athens city bus interior handheld walk",
        kind="room", mode="room", capturePattern="walkthrough", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:Interior_de_un_autobus_Atenas.webm",
        licence="CC0 1.0 (public domain dedication)", attribution="Koffermejia / Wikimedia Commons",
        source_kind="video", source="public/bus_athens.webm",
        times=_times(1.0, 0.4, 20), max_side=1920,
        notes="Handheld footage inside moving Athens bus looking down aisle/doors/windows with passengers; source 3840x2160 29.97 fps VP9, frames downscaled to 1920x1080.",
    ),
    _seq(
        id="gallery_love", title="National Portrait Gallery - Australian Love Stories exhibition walkthrough",
        kind="room", mode="room", capturePattern="walkthrough", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:Australian_Love_Stories_Exhibition_Preview_National_Portrait_Gallery_Canberra_Australia.webm",
        licence="CC BY 3.0", attribution="National Portrait Gallery / Wikimedia Commons",
        source_kind="video", source="public/gallery_love_stories.webm",
        times=_times(5.0, 0.5, 20),
        notes="Gallery walkthrough panning across hung portraits and coloured walls (t=5..14.5 s, after opening title cards); source 1920x1080 25 fps VP9.",
    ),
    _seq(
        id="cathedral", title="Mazatlan Cathedral interior pan",
        kind="room", mode="room", capturePattern="rotation", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:Interior_de_la_Catedral_Bas%C3%ADlica_de_la_Inmaculada_Concepci%C3%B3n,_Mazatl%C3%A1n,_24_de_diciembre_de_2024.webm",
        licence="CC0 1.0 (public domain dedication)", attribution="DogeGamer2015MZT / Wikimedia Commons",
        source_kind="video", source="public/cathedral_24dic.webm",
        times=_times(0.5, 1.3, 16),
        notes="Handheld slow pan across cathedral interior arches/altar with visitors; nearly stationary viewpoint with rotation; source 1920x886 29.92 fps VP9 (non-standard aspect kept).",
    ),
    _seq(
        id="dam_square", title="Dam Square Amsterdam - rotating handheld pan",
        kind="outdoor", mode="room", capturePattern="rotation", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:Dam_square_Amsterdam_115830.webm",
        licence="CC0 1.0 (public domain dedication)", attribution="Quahadi / Wikimedia Commons",
        source_kind="video", source="public/dam_square.webm",
        times=_times(1.0, 1.2, 20), max_side=1920,
        notes="Handheld pan around Dam Square with Royal Palace, Nieuwe Kerk, crowds and trams; source 3840x2160 30 fps VP8, frames downscaled to 1920x1080.",
    ),
    _seq(
        id="sf_cable", title="San Francisco Powell Street cable car ride (POV)",
        kind="outdoor", mode="room", capturePattern="walkthrough", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:San_Francisco.-_To_love_travel_in_cable_car.ogv",
        licence="CC BY-SA 4.0", attribution="Pierre Andre Leclercq / Wikimedia Commons",
        source_kind="video", source="public/sf_cable_car.ogv",
        times=_times(8.0, 0.3, 20),
        notes="Forward-facing cable car POV climbing Powell Street past buildings and parked cars (t=8.0..13.7 s, after 7 s of title cards); source 1920x1080 29.97 fps Theora OGV.",
    ),
    _seq(
        id="liberty", title="Statue of Liberty from moving ferry (portrait)",
        kind="object", mode="object", capturePattern="orbit", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:View_of_Statue_of_Liberty_on_a_Boat.webm",
        licence="CC0 1.0 (public domain dedication)", attribution="Burkouri / Wikimedia Commons",
        source_kind="video", source="public/liberty_statue.webm",
        times=_times(5.0, 0.55, 20),
        notes="Portrait handheld footage from a moving boat: foreground passengers, Statue of Liberty and pedestal with parallax; tilt up to statue around t=10-15 s. Source 1080x1920 30 fps VP9.",
    ),
    _seq(
        id="ray_tank", title="Aquarium round ray touch tank overhead pan",
        kind="object", mode="object", capturePattern="orbit", source_type="public_video",
        source_url="https://commons.wikimedia.org/wiki/File:V03_Round_Ray_Touch_Tank,_Waves_Gallery.webm",
        licence="CC0 1.0 (public domain dedication)", attribution="The Fun Chronicles / Wikimedia Commons",
        source_kind="video", source="public/ray_tank.webm",
        times=_times(20.0, 2.0, 20),
        notes="Handheld overhead view moving around a shallow touch tank with swimming rays (subject motion + camera translation); t=20..58 s. Source 640x426 29.97 fps VP9.",
    ),
]

FAILED_SOURCES = [
    {"title": "File:Making of \"Akara\" Bean cake.webm", "reason": "HTTP 429 from upload.wikimedia.org during bulk download; not retried (optional tabletop cooking clip, available budget already met)"},
    {"title": "File:St Johns Church - Interior - Kolkata 2015-05-09 6599.ogv", "reason": "HTTP 429 from upload.wikimedia.org during bulk download; optional church interior"},
    {"title": "File:20251106 213507 Shengli night market walk (temp).webm", "reason": "HTTP 429 from upload.wikimedia.org during bulk download; optional night-market walk"},
    {"title": "File:Ground Level View of Jalan Teknika Selatan.webm", "reason": "downloaded, reviewed and not selected: 22.7 s campus shot is nearly static (trees/fence, minimal viewpoint change)"},
    {"title": "File:Pottery 01.webm / coffee_ceremony.webm", "reason": "downloaded, reviewed and not selected: fixed-camera or edited montage clips without multi-view camera motion"},
]

SUPPLEMENTARY = [
    # paper pages rendered with pdftoppm -r 100 -jpeg
    ("supplementary/paper_figures/page-01.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=1", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 1 - Figure 1 teaser comparison"),
    ("supplementary/paper_figures/page-03.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=3", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 3 - Figure 2 reconstruction and reconsolidation"),
    ("supplementary/paper_figures/page-05.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=5", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 5 - Figure 3 method overview"),
    ("supplementary/paper_figures/page-13.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=13", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 13 - Figure 6 long-trajectory VBR comparisons"),
    ("supplementary/paper_figures/page-16.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=16", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 16 - Figure 7 qualitative 3D reconstruction comparisons"),
    ("supplementary/paper_figures/page-19.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=19", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 19 - Figure 8 alignment across revisits"),
    ("supplementary/paper_figures/page-20.jpg", "third_party/lingbot-map-v2/docs/lingbot-map-v2_paper.pdf#page=20", "LingBot-Map 2.0 technical report, CC BY-NC 4.0", "paper/repo visual only; page 20 - Figure 9 attention across revisits"),
    ("supplementary/repo_assets/teaser.webp", "third_party/lingbot-map-v2/assets/teaser.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; README teaser image"),
    ("supplementary/repo_assets/demo-preview.jpg", "third_party/lingbot-map-v2/assets/demo-preview.jpg", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; demo video preview image"),
    ("supplementary/repo_assets/apartment.webp", "third_party/lingbot-map-v2/assets/examples/apartment.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; example scene figure (apartment)"),
    ("supplementary/repo_assets/bund.webp", "third_party/lingbot-map-v2/assets/examples/bund.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; example scene figure (bund)"),
    ("supplementary/repo_assets/courthouse.webp", "third_party/lingbot-map-v2/assets/examples/courthouse.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; example scene figure (courthouse)"),
    ("supplementary/repo_assets/university.webp", "third_party/lingbot-map-v2/assets/examples/university.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0", "paper/repo visual only; example scene figure (university)"),
    ("supplementary/repo_assets/kitti08.webp", "third_party/lingbot-map-v2/assets/examples/kitti08.webp", "LingBot-Map 2.0 repository (KITTI Odometry 08, CC BY-NC-SA 3.0), CC BY-NC 4.0 figure", "paper/repo visual only; KITTI 08 example figure"),
    ("supplementary/repo_assets/oxford_keble_college_05.webp", "third_party/lingbot-map-v2/assets/examples/oxford_keble_college_05.webp", "LingBot-Map 2.0 repository, CC BY-NC 4.0 figure", "paper/repo visual only; Oxford Keble College 05 example figure"),
    ("supplementary/demo_frames/demo_t10s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 10 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (motion-graphics scene card)"),
    ("supplementary/demo_frames/demo_t45s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 45 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (supermarket scene card with real-footage PIP inset)"),
    ("supplementary/demo_frames/demo_t85s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 85 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (O6 Museum circular sequence scene card)"),
    ("supplementary/demo_frames/demo_t100s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 100 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (campus outdoor scene card)"),
    ("supplementary/demo_frames/demo_t165s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 165 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (VBR Spagna scene card)"),
    ("supplementary/demo_frames/demo_t176s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 176 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (apartment multi-room layout card with real-footage PIP inset)"),
    ("supplementary/demo_frames/demo_t184s.jpg", LINGBOT_DEMO_URL + " demo.mp4 @ 184 s", LINGBOT_LICENCE, "paper/repo visual only; demo film still (rendered apartment interior transition)"),
    ("raw/lingbot_demo/demo.mp4", LINGBOT_DEMO_URL + "/demo.mp4", LINGBOT_LICENCE, "full demo film (209 s, 1920x1080, 251 MB) kept under /tmp/opencode/sim/raw; mostly motion graphics/rendering, real footage only in PIP insets"),
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _run(cmd, **kw):
    res = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if res.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{res.stderr[-2000:]}")
    return res


def probe_video(path: Path) -> dict:
    res = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,codec_name:format=duration",
        "-of", "json", str(path),
    ])
    info = json.loads(res.stdout)
    st = info["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = float(Fraction(int(num), int(den)))
    return {
        "width": int(st["width"]), "height": int(st["height"]), "fps": fps,
        "duration": float(info["format"]["duration"]), "codec": st.get("codec_name"),
    }


def exif_upright_to_rgb(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def save_jpeg_q92(img: Image.Image, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    exif_upright_to_rgb(img).save(dst, format="JPEG", quality=92, optimize=True)


def parse_crop(crop):
    if not crop:
        return None
    if isinstance(crop, str):
        # "w:h:x:y"
        w, h, x, y = (int(v) for v in crop.split(":"))
        return dict(w=w, h=h, x=x, y=y)
    return dict(crop)


def extract_video_frame_png(src: Path, t: float, dst_png: Path, crop=None, max_side=None) -> None:
    vf = []
    c = parse_crop(crop)
    if c:
        vf.append(f"crop={c['w']}:{c['h']}:{c['x']}:{c['y']}")
    if max_side:
        vf.append(
            f"scale='if(gte(iw,ih),min(iw,{max_side}),-2)':'if(gte(iw,ih),-2,min(ih,{max_side}))'"
        )
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.4f}", "-i", str(src), "-frames:v", "1"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-pix_fmt", "rgb24", str(dst_png)]
    _run(cmd)


def dummy_intrinsics(w: int, h: int):
    f = 0.85 * max(w, h)
    return [[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]]


IDENTITY_4X4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build_sequence(spec: dict, now_iso: str) -> dict:
    seq_id = spec["id"]
    bundle = SEQUENCES_DIR / f"{seq_id}.formline"
    if bundle.exists():
        shutil.rmtree(bundle)
    frames_dir = bundle / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    src = RAW / spec["source"]
    if not src.exists():
        raise FileNotFoundError(f"{seq_id}: missing source {src}")

    records = []
    selected = []
    selected_times = None
    orig_w = orig_h = None
    src_fps = None

    if spec["source_kind"] == "frame_dir":
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        idxs = list(spec["indices"])
        with Image.open(files[idxs[0]]) as im0:
            orig_w, orig_h = im0.size
        idx0 = idxs[0]
        for k, oi in enumerate(idxs):
            if oi < 0 or oi >= len(files):
                raise IndexError(f"{seq_id}: frame index {oi} out of range 0..{len(files)-1}")
            with Image.open(files[oi]) as im:
                rgb = exif_upright_to_rgb(im)
                w, h = rgb.size
                fn = f"frames/frame_{k:06d}.jpg"
                save_jpeg_q92(rgb, bundle / fn)
            ts = round((oi - idx0) / 30.0, 4)  # assumed 30 fps source cadence
            records.append(_record(k, fn, ts, w, h))
            selected.append(int(oi))
    elif spec["source_kind"] == "video":
        info = probe_video(src)
        orig_w, orig_h = info["width"], info["height"]
        src_fps = info["fps"]
        times = list(spec["times"])
        tmpdir = Path(tempfile.mkdtemp(prefix=f"sim_{seq_id}_"))
        try:
            for k, t in enumerate(times):
                png = tmpdir / f"f_{k:04d}.png"
                extract_video_frame_png(src, t, png, crop=spec.get("crop"), max_side=spec.get("max_side"))
                with Image.open(png) as im:
                    rgb = exif_upright_to_rgb(im)
                    w, h = rgb.size
                    fn = f"frames/frame_{k:06d}.jpg"
                    save_jpeg_q92(rgb, bundle / fn)
                ts = round(t - times[0], 4)
                records.append(_record(k, fn, ts, w, h))
                selected.append(int(round(t * src_fps)))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        selected_times = [round(t, 4) for t in times]
    else:
        raise ValueError(f"unknown source_kind {spec['source_kind']}")

    bw, bh = records[0]["width"], records[0]["height"]
    for r in records:
        if (r["width"], r["height"]) != (bw, bh):
            raise ValueError(f"{seq_id}: inconsistent frame size {r['width']}x{r['height']}")

    pose_source = spec.get("pose_source", "none")
    bundle_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"photophantom-sim/{seq_id}"))
    provenance = (
        f"source_type={spec['source_type']}; source_url={spec['source_url']}; licence={spec['licence']}; "
        f"attribution={spec['attribution']}; orig_resolution={orig_w}x{orig_h}; "
        f"bundle_resolution={bw}x{bh}; selected_frame_indices={selected}; "
        + (f"selected_times_s={selected_times}; " if selected_times is not None else "")
        + f"pose_source={pose_source}; cameraToWorld/dummy intrinsics are identity/pinhole placeholders ONLY "
        "(no ARKit VIO for public media; Sim3/fusion must use model-predicted poses/intrinsics). "
        + spec.get("notes", "")
    )
    manifest = {
        "schemaVersion": 1,
        "id": bundle_id,
        "title": spec["title"],
        "mode": spec["mode"],
        "capturePattern": spec["capturePattern"],
        "source": "real_benchmark",
        "sourceDetail": f"sim/{seq_id} ({spec['source_type']})",
        "createdAt": now_iso,
        "updatedAt": now_iso,
        "frameCount": len(records),
        "trajectoryLengthMeters": 0.0,
        "state": "captured",
        "pose_source": pose_source,
        "notes": provenance,
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (bundle / "frames.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    entry = {
        "id": seq_id,
        "name": spec["title"],
        "is_sequence": True,
        "kind": spec["kind"],
        "capture_pattern": spec["capturePattern"],
        "mode": spec["mode"],
        "source_type": spec["source_type"],
        "source_url": spec["source_url"],
        "licence": spec["licence"],
        "attribution": spec["attribution"],
        "bundle_path": str(bundle),
        "frame_count": len(records),
        "selected_frame_indices": selected,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "bundle_width": bw,
        "bundle_height": bh,
        "pose_source": pose_source,
        "notes": spec.get("notes", ""),
    }
    if selected_times is not None:
        entry["selected_times_s"] = selected_times
    if src_fps:
        entry["source_fps"] = round(float(src_fps), 3)
    if spec.get("crop"):
        entry["crop_bbox_xywh"] = [parse_crop(spec["crop"])[k] for k in ("x", "y", "w", "h")]
    return entry


def _record(k, fn, ts, w, h):
    return {
        "index": k,
        "filename": fn,
        "timestamp": ts,
        "width": w,
        "height": h,
        "intrinsics": dummy_intrinsics(w, h),
        "cameraToWorld": IDENTITY_4X4,
        "gravity": [0.0, -1.0, 0.0],
        "trackingState": "normal",
        "sharpness": 1.0,
        "motionDeltaMeters": 0.0,
        "rotationDeltaDegrees": 0.0,
        "coverageBin": 0,
    }


def write_dataset_manifest(entries, now_iso):
    supp = []
    for rel, url, lic, note in SUPPLEMENTARY:
        p = SIM_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"supplementary media missing: {p}")
        supp.append({"path": str(p), "source_url": url, "licence": lic, "notes": note})
    manifest = {
        "generated_utc": now_iso,
        "sequences": entries,
        "supplementary_media": supp,
        "failed_or_rejected_sources": FAILED_SOURCES,
        "notes": [
            "All bundles are real-world public media; no synthetic/CGI clips. The LingBot demo film is mostly motion graphics/rendered visuals - only the 384x216 real-footage PIP inset was cropped for the two demo sequences (labelled lingbot_demo_video, notes record the crop).",
            "pose_source=none for every sequence: cameraToWorld is identity and intrinsics are dummy pinholes (fx=fy=0.85*max(W,H)); do NOT use them in Sim3/fusion - use LingBot-predicted poses/intrinsics.",
            "LingBot HF example scenes were extracted one at a time; tars and extracted bulk were removed after selected frames were copied into bundles (raw/lingbot_examples and raw/extract_* deleted).",
            "4K video sources (bus_athens, dam_square) are downscaled to 1920x1080 in bundles; orig_width/orig_height keep the source size.",
            "Wikimedia Commons originals were downloaded from upload.wikimedia.org with a descriptive User-Agent; exact file licence/author were read from the Commons API (commons_info.json in raw/public).",
        ],
    }
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    DATASET_MANIFEST.write_text(text)
    REPO_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    REPO_MANIFEST.write_text(text)
    return manifest


def build_all():
    SEQUENCES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    now_iso = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    entries = []
    for spec in SEQUENCES:
        e = build_sequence(spec, now_iso)
        entries.append(e)
        print(f"built {e['id']:16s} frames={e['frame_count']:2d} bundle={e['bundle_width']}x{e['bundle_height']} orig={e['orig_width']}x{e['orig_height']}", flush=True)
    m = write_dataset_manifest(entries, now_iso)
    print(f"wrote {DATASET_MANIFEST} ({len(m['sequences'])} sequences, {len(m['supplementary_media'])} supplementary)")
    print(f"copied to {REPO_MANIFEST}")


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
REQUIRED_MANIFEST = ["schemaVersion", "id", "title", "mode", "capturePattern", "source", "sourceDetail",
                     "createdAt", "updatedAt", "frameCount", "trajectoryLengthMeters", "state"]
REQUIRED_RECORD = ["index", "filename", "timestamp", "width", "height", "intrinsics", "cameraToWorld",
                   "gravity", "trackingState", "sharpness", "motionDeltaMeters", "rotationDeltaDegrees"]


def verify_bundles(min_frames=12) -> list:
    issues, rows = [], []
    dm = json.loads(DATASET_MANIFEST.read_text())
    for entry in dm["sequences"]:
        sid = entry["id"]
        bundle = Path(entry["bundle_path"])
        mpath = bundle / "manifest.json"
        if not mpath.exists():
            issues.append(f"{sid}: missing manifest.json"); continue
        man = json.loads(mpath.read_text())
        for k in REQUIRED_MANIFEST:
            if k not in man:
                issues.append(f"{sid}: manifest missing {k}")
        if man.get("schemaVersion") != 1: issues.append(f"{sid}: schemaVersion != 1")
        if man.get("source") != "real_benchmark": issues.append(f"{sid}: source != real_benchmark")
        if man.get("mode") not in ("object", "room"): issues.append(f"{sid}: bad mode {man.get('mode')}")
        if man.get("capturePattern") not in ("orbit", "walkthrough", "rotation"): issues.append(f"{sid}: bad capturePattern")
        if man.get("pose_source") != "none": issues.append(f"{sid}: pose_source != none")
        lines = (bundle / "frames.jsonl").read_text().splitlines()
        recs = []
        for ln_i, ln in enumerate(lines):
            try:
                recs.append(json.loads(ln))
            except Exception as e:
                issues.append(f"{sid}: frames.jsonl line {ln_i} invalid: {e}")
        n = len(recs)
        if man.get("frameCount") != n:
            issues.append(f"{sid}: manifest frameCount {man.get('frameCount')} != {n} jsonl records")
        if entry["frame_count"] != n:
            issues.append(f"{sid}: dataset_manifest frame_count {entry['frame_count']} != {n}")
        if n < min_frames:
            issues.append(f"{sid}: only {n} frames (< {min_frames})")
        jpgs = sorted(p.name for p in (bundle / "frames").glob("*.jpg"))
        expect = [f"frame_{i:06d}.jpg" for i in range(n)]
        if jpgs != expect:
            issues.append(f"{sid}: frames dir mismatch (got {len(jpgs)} jpgs, expected {len(expect)})")
        for i, r in enumerate(recs):
            for k in REQUIRED_RECORD:
                if k not in r:
                    issues.append(f"{sid}[{i}]: record missing {k}")
            if r.get("index") != i: issues.append(f"{sid}[{i}]: index != {i}")
            if r.get("filename") != f"frames/frame_{i:06d}.jpg": issues.append(f"{sid}[{i}]: bad filename {r.get('filename')}")
            c2w = r.get("cameraToWorld")
            if c2w != IDENTITY_4X4: issues.append(f"{sid}[{i}]: cameraToWorld not identity")
            intr = r.get("intrinsics")
            if not (isinstance(intr, list) and len(intr) == 3 and all(len(row) == 3 for row in intr)):
                issues.append(f"{sid}[{i}]: bad intrinsics shape")
            if r.get("gravity") != [0.0, -1.0, 0.0]: issues.append(f"{sid}[{i}]: bad gravity")
            if r.get("trackingState") != "normal": issues.append(f"{sid}[{i}]: bad trackingState")
            jp = bundle / r["filename"]
            if not jp.exists():
                issues.append(f"{sid}[{i}]: missing JPEG {jp}"); continue
            try:
                with Image.open(jp) as im:
                    im.verify()
                with Image.open(jp) as im:
                    im.load()
                    if im.format != "JPEG": issues.append(f"{sid}[{i}]: not JPEG ({im.format})")
                    if im.mode != "RGB": issues.append(f"{sid}[{i}]: not RGB ({im.mode})")
                    if (im.width, im.height) != (r["width"], r["height"]):
                        issues.append(f"{sid}[{i}]: size {im.size} != record {r['width']}x{r['height']}")
                    sz = (im.width, im.height)
            except Exception as e:
                issues.append(f"{sid}[{i}]: PIL failed to load {jp.name}: {e}"); sz = None
        if entry["bundle_width"] != recs[0]["width"] or entry["bundle_height"] != recs[0]["height"]:
            issues.append(f"{sid}: dataset_manifest bundle dims mismatch")
        nbytes = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
        rows.append(dict(id=sid, kind=entry["kind"], source_type=entry["source_type"], licence=entry["licence"],
                         frame_count=n, bundle=f"{recs[0]['width']}x{recs[0]['height']}",
                         orig=f"{entry['orig_width']}x{entry['orig_height']}", mb=round(nbytes / 1e6, 1), ok=True))
    # cross-check supplementary
    for s in dm["supplementary_media"]:
        if not Path(s["path"]).exists():
            issues.append(f"supplementary missing: {s['path']}")
    if dm.get("generated_utc") and not dm["sequences"]:
        issues.append("no sequences in dataset manifest")
    if REPO_MANIFEST.exists() and REPO_MANIFEST.read_text() != DATASET_MANIFEST.read_text():
        issues.append("repo copy of dataset_manifest.json differs from /tmp/opencode/sim copy")
    return rows, issues


def verify():
    rows, issues = verify_bundles()
    print(f"verified {len(rows)} bundles, {sum(r['frame_count'] for r in rows)} frames total")
    total_mb = sum(r["mb"] for r in rows)
    print(f"total bundle bytes: {total_mb:.1f} MB")
    if issues:
        print(f"ISSUES ({len(issues)}):")
        for s in issues:
            print("  -", s)
        return 1
    print("OK: all bundles valid (PIL JPEG load, frameCount, frames.jsonl, manifest, identity pose, dummy intrinsics, repo manifest copy)")
    return 0


# ---------------------------------------------------------------------------
# contact sheet
# ---------------------------------------------------------------------------
def make_sheet(cols=5, rows=4, tw=384, th=216, quality=82):
    dm = json.loads(DATASET_MANIFEST.read_text())
    seqs = dm["sequences"]
    if len(seqs) > cols * rows:
        raise ValueError(f"{len(seqs)} sequences do not fit in {cols}x{rows} grid")
    PAD = 26
    W, H = cols * tw, rows * (th + PAD)
    sheet = Image.new("RGB", (W, H), (18, 18, 20))
    dr = ImageDraw.Draw(sheet)
    for k, e in enumerate(seqs):
        bundle = Path(e["bundle_path"])
        lines = (bundle / "frames.jsonl").read_text().splitlines()
        recs = [json.loads(l) for l in lines]
        mid = recs[len(recs) // 2]
        im = Image.open(bundle / mid["filename"]).convert("RGB")
        im.thumbnail((tw, th), Image.LANCZOS)
        cell_x = (k % cols) * tw
        cell_y = (k // cols) * (th + PAD)
        ox = cell_x + (tw - im.width) // 2
        oy = cell_y + (th - im.height) // 2
        sheet.paste(im, (ox, oy))
        label = f"{e['id']}  [{e['kind']}, {e['frame_count']}f, {e['source_type'].replace('lingbot_', 'lb_').replace('public_', 'pub_')}]"
        dr.text((cell_x + 4, cell_y + th + 6), label, fill=(240, 240, 240))
    SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(SHEET_PATH, format="JPEG", quality=quality, optimize=True, progressive=True)
    REPO_SHEET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SHEET_PATH, REPO_SHEET)
    print(f"sheet {SHEET_PATH} {sheet.size} {SHEET_PATH.stat().st_size/1024:.0f} KiB -> {REPO_SHEET}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="all", choices=["build", "verify", "sheet", "all", "summary"])
    args = ap.parse_args(argv)
    if args.cmd in ("build", "all"):
        build_all()
    if args.cmd in ("verify", "all"):
        rc = verify()
        if rc != 0 and args.cmd == "all":
            return rc
    if args.cmd in ("sheet", "all"):
        make_sheet()
    if args.cmd in ("summary",):
        dm = json.loads(DATASET_MANIFEST.read_text())
        print(f"{'id':16s} {'kind':7s} {'source_type':20s} {'frames':>6s} {'bundle':>10s} {'orig':>10s} {'licence':38s} source_url")
        for e in dm["sequences"]:
            print(f"{e['id']:16s} {e['kind']:7s} {e['source_type']:20s} {e['frame_count']:6d} "
                  f"{e['bundle_width']}x{e['bundle_height']}".ljust(1) + f" {e['orig_width']}x{e['orig_height']:<8d} {e['licence'][:38]:38s} {e['source_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
