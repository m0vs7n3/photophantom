#!/usr/bin/env python3
"""Build synthetic hero art (isometric room scan, depth map, floor plan) and the final poster."""
import base64, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S, CX, CY = 46, 400, 150


def iso(x, y, z):
    return (CX + (x - y) * 0.866 * S, CY + (x + y) * 0.5 * S - z * S)


def poly(pts, fill, stroke="none", sw=1, op=1):
    p = " ".join(f"{iso(*q)[0]:.1f},{iso(*q)[1]:.1f}" for q in pts)
    return f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>'


def line(a, b, col, sw=1, op=1, dash=""):
    (x1, y1), (x2, y2) = iso(*a), iso(*b)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{sw}" opacity="{op}"{d}/>'


def box(x0, y0, x1, y1, h, top, left, right, z0=0):
    out = []
    out.append(poly([(x0, y1, z0), (x1, y1, z0), (x1, y1, h), (x0, y1, h)], left))      # face y=y1
    out.append(poly([(x1, y0, z0), (x1, y1, z0), (x1, y1, h), (x1, y0, h)], right))     # face x=x1
    out.append(poly([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)], top))
    return "".join(out)


def room_svg():
    o = ['<svg viewBox="175 0 450 430" xmlns="http://www.w3.org/2000/svg"><defs>'
         '<linearGradient id="fl" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1C3566"/><stop offset="1" stop-color="#274A8A"/></linearGradient>'
         '<linearGradient id="wa" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1B2F5E"/><stop offset="1" stop-color="#22407C"/></linearGradient>'
         '<linearGradient id="wb" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#16274F"/><stop offset="1" stop-color="#1D3669"/></linearGradient>'
         '<filter id="gl"><feGaussianBlur stdDeviation="2.2"/></filter></defs>']
    W, D, H = 6, 5, 3
    o.append(poly([(0, 0, 0), (W, 0, 0), (W, D, 0), (0, D, 0)], "url(#fl)", "#3A64B4", 1.2))
    o.append(poly([(0, 0, 0), (W, 0, 0), (W, 0, H), (0, 0, H)], "url(#wa)", "#3A64B4", 1.2))
    o.append(poly([(0, 0, 0), (0, D, 0), (0, D, H), (0, 0, H)], "url(#wb)", "#3A64B4", 1.2))
    # window on wall A
    o.append(poly([(1.2, 0, 1.0), (2.8, 0, 1.0), (2.8, 0, 2.4), (1.2, 0, 2.4)], "#5BB6F0", "#BFE3FF", 1.5, 0.55))
    # mesh wireframe on floor (left half) and walls
    for i in range(0, W + 1):
        o.append(line((i, 0, 0), (i, D, 0), "#22D3EE", 0.8, 0.45))
    for j in range(0, D + 1):
        o.append(line((0, j, 0), (W, j, 0), "#22D3EE", 0.8, 0.45))
    for i in range(0, W + 1):
        o.append(line((i, 0, 0), (i, 0, H), "#22D3EE", 0.7, 0.30))
    for k in range(0, H + 1):
        o.append(line((0, 0, k), (W, 0, k), "#22D3EE", 0.7, 0.30))
    for j in range(0, D + 1):
        o.append(line((0, j, 0), (0, j, H), "#22D3EE", 0.7, 0.30))
    for k in range(0, H + 1):
        o.append(line((0, 0, k), (0, D, k), "#22D3EE", 0.7, 0.30))
    # furniture
    o.append(box(0.3, 0.4, 2.7, 2.2, 0.55, "#E8EEFB", "#A9B9DE", "#8FA3D0"))          # bed
    o.append(box(0.3, 0.4, 2.7, 0.8, 1.0, "#CBD6EE", "#8FA3D0", "#7C92C4"))            # headboard
    o.append(box(3.6, 0.5, 5.3, 1.5, 0.8, "#F2C078", "#C9965A", "#A77A44"))            # desk
    o.append(box(4.2, 0.7, 4.6, 1.0, 1.1, "#7DE2D1", "#4FB5A5", "#3C9486", z0=0.8))    # monitor
    o.append(box(3.7, 3.2, 5.7, 4.6, 0.75, "#B9A2F2", "#8C74CC", "#7560B0"))           # sofa
    o.append(box(3.7, 4.2, 5.7, 4.6, 1.3, "#A58EE6", "#7E68BE", "#6A56A2"))            # sofa back
    o.append(box(0.15, 2.8, 0.55, 4.6, 2.2, "#F5D28E", "#CFA962", "#B38D4C"))          # shelf
    o.append(box(1.4, 3.3, 2.4, 4.2, 0.4, "#FFFFFF", "#C5D0EA", "#AAB8DA"))            # rug-ish table
    # point cloud dots near furniture
    import random
    random.seed(7)
    def dots(x0, y0, x1, y1, z0, z1, n, col):
        for _ in range(n):
            x, y, z = random.uniform(x0, x1), random.uniform(y0, y1), random.uniform(z0, z1)
            px, py = iso(x, y, z)
            o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.9" fill="{col}" opacity="0.95"/>')
    dots(3.6, 0.5, 5.3, 1.5, 0.8, 1.0, 70, "#FBBF24")
    dots(3.7, 3.2, 5.7, 4.6, 0.75, 1.3, 90, "#FBBF24")
    dots(0.3, 0.4, 2.7, 2.2, 0.55, 1.0, 80, "#FBBF24")
    # camera path and frusta
    pts = [(5.8, 4.9), (5.9, 3.0), (5.4, 1.9), (4.2, 2.6), (3.0, 3.6)]
    for a, b in zip(pts, pts[1:]):
        o.append(line((a[0], a[1], 0.02), (b[0], b[1], 0.02), "#FFFFFF", 2.2, 0.9, "6 5"))
    targets = [(0.6, 0.2), (0.8, 0.3), (0.5, 0.7), (0.4, 0.4), (0.3, 0.8)]
    for (cx_, cy_), (tx, ty) in zip(pts, [(2, 1), (3.6, 1.2), (1.5, 1.8), (0.6, 2.2), (0.6, 1.2)]):
        ax, ay, az = cx_, cy_, 1.35
        dx, dy = tx - ax, ty - ay
        n = math.hypot(dx, dy); dx, dy = dx / n, dy / n
        px_, py_ = -dy, dx
        L, w, hh = 1.1, 0.55, 0.38
        c = [(ax + dx * L + px_ * w, ay + dy * L + py_ * w, az + hh), (ax + dx * L - px_ * w, ay + dy * L - py_ * w, az + hh),
             (ax + dx * L - px_ * w, ay + dy * L - py_ * w, az - hh), (ax + dx * L + px_ * w, ay + dy * L + py_ * w, az - hh)]
        for q in c:
            o.append(line((ax, ay, az), q, "#7DE2D1", 1.3, 0.9))
        o.append(poly(c, "#7DE2D1", "#7DE2D1", 1.3, 0.22))
        px, py = iso(ax, ay, az)
        o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#fff"/>')
    o.append("</svg>")
    return "".join(o)


def depth_svg():
    # synthetic depth map (turbo-like colours): near=warm, far=cool
    return ('<svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 400 260" xmlns="http://www.w3.org/2000/svg"><defs>'
            '<linearGradient id="fg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2AA7E8"/><stop offset="0.5" stop-color="#7BD389"/><stop offset="1" stop-color="#F4A23A"/></linearGradient>'
            '<linearGradient id="lg" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#F26B3A"/><stop offset="1" stop-color="#3FB6D8"/></linearGradient>'
            '<linearGradient id="rg" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#3FB6D8"/><stop offset="1" stop-color="#F0C040"/></linearGradient></defs>'
            '<rect width="400" height="260" fill="#2B5DD0"/>'
            '<polygon points="120,70 280,70 280,170 120,170" fill="#3C74E0"/>'
            '<polygon points="0,0 120,70 120,170 0,260" fill="url(#lg)"/>'
            '<polygon points="400,0 280,70 280,170 400,260" fill="url(#rg)"/>'
            '<polygon points="0,260 120,170 280,170 400,260" fill="url(#fg)"/>'
            '<polygon points="0,0 120,70 280,70 400,0" fill="#5AD1C6"/>'
            '<rect x="150" y="125" width="70" height="45" fill="#F7B544"/><rect x="236" y="140" width="34" height="30" fill="#F26B3A"/>'
            '<rect x="165" y="95" width="45" height="28" fill="#8AE0B0"/></svg>')


def plan_svg():
    return ('<svg preserveAspectRatio="xMidYMid meet" viewBox="0 0 400 260" xmlns="http://www.w3.org/2000/svg"><rect width="400" height="260" fill="#F5F2EA"/>'
            '<g stroke="#E3DECF" stroke-width="1">' + "".join(f'<line x1="{x}" y1="0" x2="{x}" y2="260"/>' for x in range(0, 400, 20)) +
            "".join(f'<line x1="0" y1="{y}" x2="400" y2="{y}"/>' for y in range(0, 260, 20)) + '</g>'
            '<rect x="50" y="30" width="300" height="200" fill="none" stroke="#10213F" stroke-width="7"/>'
            '<rect x="50" y="95" width="120" height="7" fill="#10213F"/><rect x="163" y="30" width="7" height="72" fill="#10213F"/>'
            '<rect x="147" y="25" width="42" height="14" fill="#F5F2EA"/><rect x="295" y="223" width="40" height="14" fill="#F5F2EA"/>'
            '<g fill="none" stroke="#2F6FD6" stroke-width="2.5"><rect x="62" y="42" width="80" height="45"/><rect x="215" y="45" width="85" height="40"/><rect x="230" y="160" width="95" height="50"/><rect x="62" y="130" width="30" height="80"/></g>'
            '<g font-family="Helvetica" font-size="13" fill="#C7243A" font-weight="700"><text x="205" y="140">10.0 m²</text><text x="52" y="22">6.0 m</text><text x="356" y="135">5.0 m</text></g></svg>')


def main():
    A = ROOT / "docs" / "assets"
    h = (ROOT / "scripts" / "poster_v2.html").read_text()
    start = h.index('<div class="hero">')
    end = h.index('<div class="kick">')
    hero = ('<div class="hero"><div class="big">' + room_svg() + '</div>'
            '<div class="side"><div class="lbl1">' + depth_svg() + '<span>AI depth map</span></div>'
            '<div class="fp">' + plan_svg() + '<span>CAD floor plan</span></div></div></div>\n ')
    h = h[:start] + hero + h[end:]
    h = h.replace(".hero img{", ".hero svg{position:absolute;inset:0;width:100%;height:100%}.hero .side span{position:absolute;left:10px;bottom:8px;background:rgba(5,9,26,.75);color:#fff;font-size:12px;font-weight:700;padding:3px 8px;border-radius:6px}.hero .big{background:radial-gradient(ellipse at 50% 40%,#16316B,#07102A)}.hero img{")
    # demo thumbnail -> phone glyph
    ph = ('<svg viewBox="0 0 150 96" xmlns="http://www.w3.org/2000/svg"><rect width="150" height="96" fill="#05091A"/>'
          '<rect x="52" y="8" width="46" height="80" rx="9" fill="#0E2150" stroke="#7DE2D1" stroke-width="2.5"/>'
          '<rect x="58" y="18" width="34" height="56" rx="3" fill="#1B3A78"/><path d="M62 66l10-14 8 8 8-12" stroke="#FBBF24" stroke-width="2" fill="none"/>'
          '<circle cx="75" cy="80" r="3" fill="#7DE2D1"/><path d="M20 48h24M106 48h24" stroke="#22D3EE" stroke-width="2" stroke-dasharray="4 3"/></svg>')
    import re
    h = re.sub(r'<div class="ph"><img src="__OBJ__"></div>', '<div class="ph">' + ph + '</div>', h)
    out = ROOT / "deliverables" / "PhotoPhantom_A0_Poster.html"
    out.write_text(h)
    print("wrote", out)


if __name__ == "__main__":
    main()
