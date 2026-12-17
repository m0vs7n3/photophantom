#!/usr/bin/env python3
"""Simple 10-slide PhotoPhantom deck: HTML -> PDF -> PNG -> PPTX (with speaker notes)."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_v3 as P

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deliverables"
CHROME = Path.home() / "Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"

room, depth, plan = P.room_svg(), P.depth_svg(), P.plan_svg()

tri = '''<svg viewBox="0 0 700 420" xmlns="http://www.w3.org/2000/svg">
<rect x="60" y="340" width="80" height="34" rx="6" fill="#7DE2D1"/><text x="100" y="396" fill="#9FB3DD" font-size="20" text-anchor="middle">camera A</text>
<rect x="500" y="340" width="80" height="34" rx="6" fill="#7DE2D1"/><text x="540" y="396" fill="#9FB3DD" font-size="20" text-anchor="middle">camera B</text>
<line x1="100" y1="340" x2="360" y2="70" stroke="#FBBF24" stroke-width="4"/>
<line x1="540" y1="340" x2="360" y2="70" stroke="#22D3EE" stroke-width="4"/>
<circle cx="360" cy="70" r="14" fill="#fff"/><text x="385" y="62" fill="#fff" font-size="24" font-weight="800">3D point</text>
<line x1="140" y1="357" x2="500" y2="357" stroke="#9FB3DD" stroke-width="2" stroke-dasharray="8 6"/>
<text x="320" y="335" fill="#9FB3DD" font-size="22" text-anchor="middle">baseline (you must move)</text></svg>'''

phone = '''<svg viewBox="0 0 400 420" xmlns="http://www.w3.org/2000/svg"><rect x="120" y="20" width="160" height="380" rx="28" fill="#0E2150" stroke="#7DE2D1" stroke-width="5"/><rect x="134" y="52" width="132" height="280" rx="10" fill="#1B3A78"/><g font-family="Helvetica" font-size="18" font-weight="800" fill="#fff"><rect x="146" y="66" width="108" height="34" rx="8" fill="#2F5BB5"/><text x="200" y="89" text-anchor="middle">Normal</text><rect x="146" y="110" width="108" height="34" rx="8" fill="#7C5CE0"/><text x="200" y="133" text-anchor="middle">AI</text><rect x="146" y="154" width="108" height="34" rx="8" fill="#0FA68C"/><text x="200" y="177" text-anchor="middle">Compare</text></g><path d="M150 300l30-40 24 24 40-50" stroke="#FBBF24" stroke-width="5" fill="none"/><circle cx="200" cy="366" r="12" fill="#7DE2D1"/></svg>'''

bars = '''<svg viewBox="0 0 700 300" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica" font-weight="800">
<text x="0" y="40" fill="#C3D2F2" font-size="24">Old depth AI</text><rect x="0" y="52" width="560" height="44" rx="8" fill="#9FB3DD"/><text x="570" y="86" fill="#fff" font-size="32">63 cm</text>
<text x="0" y="146" fill="#C3D2F2" font-size="24">MoGe-2 (AI guess)</text><rect x="0" y="158" width="118" height="44" rx="8" fill="#F59E0B"/><text x="130" y="192" fill="#fff" font-size="32">13 cm</text>
<text x="0" y="246" fill="#C3D2F2" font-size="24">+ multi-view check</text><rect x="0" y="258" width="50" height="40" rx="8" fill="#22D3EE"/><text x="62" y="290" fill="#fff" font-size="32">5.6 cm</text></svg>'''

def slide(n, title, body, art="", cls=""):
    return f'<section class="s {cls}"><div class="hd"><b>CAU</b> PhotoPhantom<span>{n}/10</span></div><h2>{title}</h2><div class="cols"><div class="tx">{body}</div><div class="art">{art}</div></div></section>'

slides = [
 '<section class="s title"><div class="hd"><b>CAU</b> Central Asian University · Computer Vision Final project<span>1/10</span></div><div class="art big">'+room+'</div><h1>PhotoPhantom</h1><h3>3D scans without LiDAR</h3><p>Can a normal iPhone build a 3D room in seconds?</p><small>m0vs7n3 · Supervisor: Ibragim Atadjanov</small></section>',
 slide(2,"The problem","<ul><li>Most iPhones have <b>no LiDAR</b></li><li>One-photo depth AI is wrong by <b>60 cm</b> in a room</li><li>Big 3D AI (VGGT, DUSt3R) needs a <b>server GPU</b></li><li>Goal: <b>centimetres, on the phone, fast</b></li></ul>", plan),
 slide(3,"Our idea: guess, then check",
  "<ol><li><b>ARKit</b> – where was the camera?</li><li><b>MoGe-2</b> – AI guesses depth</li><li><b>Multi-view check</b> – GPU tests the guess</li><li><b>TSDF</b> – fuse into a 3D mesh</li><li><b>Floor plan</b> – CAD export</li></ol>", room),
 slide(4,"MoGe-2: depth from one photo",
  "<ul><li>Vision Transformer looks at the whole photo</li><li>Outputs a 3D point for <b>every pixel</b>, in <b>meters</b></li><li>Learned size and perspective cues</li><li>Runs on the iPhone <b>Neural Engine</b></li><li>A guess, not a measurement: <b>±13 cm</b></li></ul>", depth),
 slide(5,"Triangulation: depth from two views",
  "<ul><li>Each camera gives a <b>ray</b> to the point</li><li>Two rays <b>cross</b> = 3D position</li><li>Needs <b>movement</b> (baseline)</li><li>Wrist twist = no baseline = no 3D</li><li>We capture a frame every <b>0.24 m</b></li></ul>", tri),
 slide(6,"Check, fuse, export",
  "<ul><li><b>Plane sweep</b> on GPU: try depths near the AI guess, keep where photos agree</li><li><b>TSDF</b>: average all views in a 3D grid</li><li><b>Marching Cubes</b>: grid to mesh</li><li>Slice walls: <b>floor plan</b> (DXF/SVG)</li></ul>", room),
 slide(7,"Result (TUM RGB-D, Mac test)","<ul><li><b>4.7× better</b> raw depth</li><li><b>3–6 cm</b> after multi-view</li><li>Scan in <b>4–12 s</b></li><li>Winner of 4 depth models</li></ul>", bars),
 slide(8,"Why Room mode failed",
  "<ul><li>No camera movement = <b>no triangulation</b><br>Fix: frame every <b>0.24 m</b></li><li>Edge pixels smeared walls<br>Fix: <b>black border</b></li><li>Blank walls have nothing to match<br>Fix: <b>live tuner</b></li></ul>", plan),
 slide(9,"The app: 3 tabs",
  "<ul><li><b>Normal</b>: baseline depth</li><li><b>AI-Assisted</b>: MoGe-2 + live Liquid AI tuner</li><li><b>Compare</b>: same frames, side by side</li><li>Installed and running on iPhone 17</li></ul>", phone),
 slide(10,"Takeaway",
  "<ul><li><b>AI guesses.</b> Multiple views check.</li><li>Together: <b>3–6 cm</b>, on a phone</li><li>Limits: mirrors, glass, dark rooms, no loop closure</li><li>Next: silicone colon phantoms, Gaussian splats</li></ul><p class='gh'>github.com/m0vs7n3/photophantom</p>", room),
]

NOTES = [
 "Intro: PhotoPhantom scans a room in 3D on a normal iPhone with no LiDAR. Question: can a phone build a 3D room in seconds?",
 "Problem: no LiDAR on base phones; single-photo depth AI is 60 cm off; big 3D models need server GPUs.",
 "Idea: AI makes a quick guess, geometry checks it. Five steps: ARKit pose, MoGe-2 depth, GPU multi-view check, TSDF mesh, floor plan.",
 "MoGe-2: ViT predicts a 3D point per pixel in meters, from one photo. Runs on the Neural Engine via CoreML. It is a learned guess, about 13 cm off. Depth map shown is an illustration.",
 "Triangulation: two cameras, two rays, they cross at the 3D point. Needs a baseline; rotating in place gives none. That caused the Room mode failure.",
 "Plane sweep tries candidate depths near the guess and keeps where neighbouring photos match (ZNCC). TSDF averages all views. Marching Cubes makes the mesh. Walls become a floor plan.",
 "Numbers are from the Mac on TUM RGB-D with ground truth: 63 to 13 cm raw, 5.6 cm after multi-view, 3.1 cm on the desk. Scan 4-12 s on Mac; not timed on iPhone.",
 "Three root causes: no baseline, edge smear, fixed settings on blank walls. Fixes: 0.24 m spacing, black border, live tuner.",
 "App has Normal, AI-Assisted and Compare tabs. Compare replays the same saved frames through both pipelines.",
 "Takeaway: AI guesses, views check, 3-6 cm on a phone. Limits and next steps. Repo link.",
]

CSS = '''
@page{size:1280px 720px;margin:0}*{box-sizing:border-box;margin:0;padding:0;-webkit-print-color-adjust:exact;print-color-adjust:exact}
body{font-family:-apple-system,"Helvetica Neue",Arial,sans-serif;color:#fff}
.s{width:1280px;height:720px;page-break-after:always;overflow:hidden;position:relative;padding:44px 64px;background:radial-gradient(ellipse at 50% 0%,#1B3A78,#0E2150 50%,#091433)}
.hd{font-size:20px;color:#9FB3DD;letter-spacing:1px}.hd b{color:#fff;font-size:26px;border-right:2px solid #F59E0B;padding-right:12px;margin-right:12px}.hd span{float:right}
h2{font-size:56px;font-weight:900;margin:26px 0 20px}
.cols{display:grid;grid-template-columns:1.05fr 1fr;gap:40px;align-items:center;height:470px}
ul,ol{font-size:32px;line-height:1.35;color:#E4ECFF;margin-left:34px}li{margin:12px 0}li b{color:#7DE2D1}
.art{height:440px;border-radius:18px;background:rgba(5,9,26,.55);border:1px solid #31508F;padding:14px}.art svg{width:100%;height:100%}
.title{text-align:center}.title .big{height:300px;margin:18px auto 10px;width:700px}
h1{font-size:110px;font-weight:900;letter-spacing:-2px}h3{font-size:40px;color:#D5E0FA}.title p{font-size:28px;color:#C3D2F2;margin-top:8px}.title small{display:block;margin-top:14px;font-size:20px;color:#9FB3DD}
.gh{font-family:Menlo,monospace;color:#7DE2D1;font-size:28px;margin-top:20px}
'''

def main():
    html = f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{"".join(slides)}</body></html>'
    h = OUT / "PhotoPhantom_Deck_Simple.html"; h.write_text(html)
    pdf = OUT / "PhotoPhantom_Deck_Simple.pdf"
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", h.as_uri()], capture_output=True, timeout=120)
    subprocess.run(["/opt/homebrew/bin/pdftoppm", "-png", "-r", "144", str(pdf), "/tmp/ppdeck"], check=True)
    from pptx import Presentation
    from pptx.util import Inches
    prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    for i in range(10):
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        sl.shapes.add_picture(f"/tmp/ppdeck-{i+1:02d}.png", 0, 0, prs.slide_width, prs.slide_height)
        sl.notes_slide.notes_text_frame.text = NOTES[i]
    prs.save(str(OUT / "PhotoPhantom_Deck_Simple.pptx"))
    print("done")

if __name__ == "__main__":
    main()
