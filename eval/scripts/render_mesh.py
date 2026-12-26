#!/usr/bin/env python3
"""
Headless renderer for Formline evaluation outputs.
Produces:
  1. 6-view turnaround contact sheet (front, right, back, left, 45° elevated, top-down) via Blender Cycles
  2. Cross-section cutaway PNG (vertical slice through center axis showing mug hollow interior / walls)
  3. Room dollhouse aerial cutaway + floorplan DXF/SVG preview PNGs
"""

import os
import sys
import json
import math
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

BLENDER = "/opt/homebrew/bin/blender"


def blender_render_sheet(mesh_path: Path, out_png: Path, mode: str = "object", res: int = 384, samples: int = 8):
    """Render a 3x2 multi-view contact sheet of a GLB/OBJ/PLY mesh using headless Blender."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_png.parent / f"_tmp_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    script = f"""
import os, math, bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = {samples}
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 2
scene.render.resolution_x = {res}
scene.render.resolution_y = {res}
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'

world = bpy.data.worlds.new('W')
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
bg.inputs[0].default_value = (0.94, 0.93, 0.90, 1.0)
bg.inputs[1].default_value = 0.85

path = r"{str(mesh_path)}"
ext = os.path.splitext(path)[1].lower()
if ext in ('.glb', '.gltf'):
    bpy.ops.import_scene.gltf(filepath=path)
elif ext == '.obj':
    bpy.ops.wm.obj_import(filepath=path, forward_axis='NEGATIVE_Z', up_axis='Y')
elif ext == '.ply':
    bpy.ops.wm.ply_import(filepath=path)

objs = [o for o in scene.objects if o.type == 'MESH']
if not objs:
    raise RuntimeError("No mesh objects imported")

# Rotate Formline Y-up -> Blender Z-up for clean turntable camera if OBJ/PLY didn't already
# (glTF importer auto-converts Y-up -> Z-up; OBJ importer with up_axis='Y' also converts!)
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for o in objs:
    # Ensure untextured PLY/mesh gets readable clay material
    if not o.data.materials:
        m = bpy.data.materials.new('Clay')
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = (0.68, 0.65, 0.60, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.55
        o.data.materials.append(m)
    for corner in o.bound_box:
        wc = o.matrix_world @ Vector(corner)
        mins.x = min(mins.x, wc.x); mins.y = min(mins.y, wc.y); mins.z = min(mins.z, wc.z)
        maxs.x = max(maxs.x, wc.x); maxs.y = max(maxs.y, wc.y); maxs.z = max(maxs.z, wc.z)

center = (mins + maxs) * 0.5
extent = max(maxs.x - mins.x, maxs.y - mins.y, maxs.z - mins.z, 0.01)
dist = extent * (1.85 if "{mode}" == "room" else 2.25)

cam_d = bpy.data.cameras.new('C')
cam_d.lens = 38.0
cam_d.clip_start = 0.005
cam_d.clip_end = max(100.0, extent * 20.0)
cam = bpy.data.objects.new('C', cam_d)
scene.collection.objects.link(cam)
scene.camera = cam

# Three-point studio lighting
for name, offset, energy in [
    ('Key', (1.2, -1.2, 1.6), 4.0 * extent * extent * 100.0),
    ('Fill', (-1.4, 0.9, 1.0), 2.0 * extent * extent * 100.0),
    ('Rim', (0.0, 1.4, 1.5), 2.5 * extent * extent * 100.0),
]:
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = max(energy, 0.5)
    ld.size = extent * 1.4
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = center + Vector(offset) * extent
    lo.rotation_euler = (center - lo.location).normalized().to_track_quat('-Z', 'Y').to_euler()

if "{mode}" == "room":
    views = [
        ('iso_sw', (-0.85, -0.85, 0.95)),
        ('iso_ne', (0.85, 0.85, 0.95)),
        ('iso_se', (0.85, -0.85, 0.95)),
        ('iso_nw', (-0.85, 0.85, 0.95)),
        ('top', (0.0, -0.05, 1.65)),
        ('low', (-0.80, -0.90, 0.35)),
    ]
else:
    views = [
        ('front', (0.0, -1.0, 0.25)),
        ('right', (1.0, 0.0, 0.25)),
        ('back', (0.0, 1.0, 0.25)),
        ('left', (-1.0, 0.0, 0.25)),
        ('elev45', (0.72, -0.72, 0.78)),
        ('top', (0.0, -0.08, 1.0)),
    ]

for vname, dvec in views:
    d = Vector(dvec).normalized()
    cam.location = center + d * dist
    cam.rotation_euler = (center - cam.location).normalized().to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(r"{str(tmp_dir)}", vname + ".png")
    bpy.ops.render.render(write_still=True)
"""
    script_path = tmp_dir / "_render.py"
    script_path.write_text(script)
    subprocess.run([BLENDER, "--background", "--python", str(script_path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    labels = (["iso_sw", "iso_ne", "iso_se", "iso_nw", "top", "low"] if mode == "room"
              else ["front", "right", "back", "left", "elev45", "top"])
    sheet = Image.new("RGB", (res * 3, res * 2), (240, 238, 232))
    draw = ImageDraw.Draw(sheet)
    for idx, lbl in enumerate(labels):
        p = tmp_dir / f"{lbl}.png"
        if p.exists():
            im = Image.open(p).convert("RGB")
            gx = (idx % 3) * res
            gy = (idx // 3) * res
            sheet.paste(im, (gx, gy))
            draw.rectangle([gx + 6, gy + 6, gx + 96, gy + 26], fill=(24, 25, 27))
            draw.text((gx + 12, gy + 10), lbl.upper(), fill=(247, 246, 242))
    sheet.save(out_png)
    # Clean tmp PNGs
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()
    return out_png


def render_cross_section(mesh_path: Path, out_png: Path, plane_normal=(0, 0, 1), title="Cross-section"):
    """Render an exact 2D cross-section slice (in Formline Y-up coordinates) using trimesh + matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        mesh = loaded

    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) * 0.5
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), facecolor="#F7F6F2")

    for ax, (normal, xl, yl, ttl) in zip(
        axes,
        [((0, 0, 1), "X (m)", "Y (m)", "XY Slice (z=mid)"),
         ((1, 0, 0), "Z (m)", "Y (m)", "ZY Slice (x=mid)")],
    ):
        ax.set_facecolor("#FFFFFF")
        section = mesh.section(plane_origin=center, plane_normal=normal)
        if section is not None:
            for entity in section.entities:
                pts = section.vertices[entity.points]
                if normal == (0, 0, 1):
                    ax.plot(pts[:, 0], pts[:, 1], color="#C84B31", linewidth=2.0)
                else:
                    ax.plot(pts[:, 2], pts[:, 1], color="#2E7D6F", linewidth=2.0)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl)

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def render_dxf_preview(dxf_path: Path, out_png: Path, title="DXF Floor Plan"):
    """Validate and render an AutoCAD DXF file to PNG using ezdxf + matplotlib."""
    import ezdxf
    from ezdxf.addons.drawing import RenderContext, Frontend
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()
    fig = plt.figure(figsize=(7, 6), facecolor="#F7F6F2")
    ax = fig.add_axes([0.08, 0.08, 0.84, 0.82])
    ctx = RenderContext(doc)
    out = MatplotlibBackend(ax)
    Frontend(ctx, out).draw_layout(msp, finalize=True)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, facecolor="#F7F6F2")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh", help="Path to GLB/OBJ/PLY or DXF")
    ap.add_argument("out", help="Output PNG path")
    ap.add_argument("--mode", choices=["object", "room", "section", "dxf"], default="object")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()
    p = Path(args.mesh)
    o = Path(args.out)
    if args.mode == "dxf":
        render_dxf_preview(p, o)
    elif args.mode == "section":
        render_cross_section(p, o)
    else:
        blender_render_sheet(p, o, mode=args.mode, res=args.res, samples=args.samples)
    print(f"Rendered {o}")
