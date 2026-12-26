"""Render crisp studio showcase sheets (input photos + clay geometry + textured novel views)
using Blender 5.x headless EEVEE/Workbench for real 3D reconstructions.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLENDER_SCRIPT = r'''
import bpy
import math
import os
import sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
mesh_path = argv[0]
out_dir = argv[1]
mode = argv[2]  # "textured" or "clay"
is_room = argv[3] == "1"
res = int(argv[4])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'

# World background (soft warm off-white studio)
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.94, 0.935, 0.92, 1.0)
bg.inputs[1].default_value = 0.55 if mode == "clay" else 0.85

# Import GLB / PLY / OBJ
ext = os.path.splitext(mesh_path)[1].lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=mesh_path)
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=mesh_path, forward_axis='NEGATIVE_Z', up_axis='Y')
elif ext == ".ply":
    bpy.ops.wm.ply_import(filepath=mesh_path, forward_axis='NEGATIVE_Z', up_axis='Y')

meshes = [obj for obj in scene.objects if obj.type == 'MESH']
if not meshes:
    raise RuntimeError("No mesh objects imported")

# Compute world bounding box
mn = Vector((1e9, 1e9, 1e9))
mx = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for corner in obj.bound_box:
        wc = obj.matrix_world @ Vector(corner)
        mn.x = min(mn.x, wc.x); mn.y = min(mn.y, wc.y); mn.z = min(mn.z, wc.z)
        mx.x = max(mx.x, wc.x); mx.y = max(mx.y, wc.y); mx.z = max(mx.z, wc.z)

center = (mn + mx) * 0.5
ext_v = mx - mn
diag = max(0.05, ext_v.length)

# Material override
for obj in meshes:
    if mode == "clay":
        mat = bpy.data.materials.new("ClayMat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.64, 0.62, 0.59, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.52
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    else:
        # Ensure photo texture looks bright & un-washed (preserve real photographic RGB!)
        for mat in obj.data.materials:
            if mat and mat.use_nodes:
                nt = mat.node_tree
                bsdf = nt.nodes.get("Principled BSDF")
                if bsdf:
                    bsdf.inputs["Roughness"].default_value = 0.92
                    bsdf.inputs["Metallic"].default_value = 0.0
                    # Wire texture straight through Emission lightly? No, use clean ambient + diffuse!
                    for link in list(nt.links):
                        if link.to_socket == bsdf.inputs["Base Color"]:
                            src_sock = link.from_socket
                            # Pure unlit emission shader preserves exact photographed color/lighting without double-shading!
                            emit = nt.nodes.new("ShaderNodeEmission")
                            emit.inputs["Strength"].default_value = 1.0
                            out_n = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
                            if out_n:
                                nt.links.new(src_sock, emit.inputs["Color"])
                                nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])

# Studio lighting (3-point for clay mode)
def add_area(name, loc, target, energy, size):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(lo)
    lo.location = loc
    d = (target - loc).normalized()
    lo.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()

add_area("Key", center + Vector((diag * 1.1, -diag * 0.9, diag * 1.0)), center, diag * diag * 16.0, diag * 0.55)
add_area("Fill", center + Vector((-diag * 1.2, -diag * 0.6, diag * 0.6)), center, diag * diag * 3.5, diag * 1.2)
add_area("Rim", center + Vector((0.0, diag * 1.2, diag * 0.9)), center, diag * diag * 8.0, diag * 0.8)

cam_d = bpy.data.cameras.new("Cam")
cam_d.lens = 38
cam_d.clip_start = max(0.001, diag * 0.005)
cam_d.clip_end = diag * 50.0
cam_o = bpy.data.objects.new("Cam", cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

os.makedirs(out_dir, exist_ok=True)
if is_room:
    views = [
        ("iso_sw", Vector((-0.78, -0.78, 0.72)), diag * 0.92),
        ("iso_ne", Vector((0.78, 0.78, 0.72)), diag * 0.92),
        ("front", Vector((0.0, -1.0, 0.12)), diag * 0.85),
        ("top", Vector((0.0, -0.05, 1.0)), diag * 1.02),
    ]
else:
    views = [
        ("front", Vector((0.0, -1.0, 0.22)), diag * 0.82),
        ("right", Vector((1.0, 0.0, 0.22)), diag * 0.82),
        ("back", Vector((0.0, 1.0, 0.22)), diag * 0.82),
        ("left", Vector((-1.0, 0.0, 0.22)), diag * 0.82),
        ("elev45", Vector((0.72, -0.72, 0.58)), diag * 0.80),
        ("top", Vector((0.0, -0.05, 1.0)), diag * 0.92),
    ]

for name, direction, dist in views:
    d_n = direction.normalized()
    pos = center + d_n * dist
    cam_o.location = pos
    look = (center - pos).normalized()
    cam_o.rotation_euler = look.to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(out_dir, f"{name}.png")
    bpy.ops.render.render(write_still=True)
'''


def render_mesh_views(mesh_path: Path, out_dir: Path, *, mode: str = "textured", is_room: bool = False, res: int = 512) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(BLENDER_SCRIPT)
        script_path = Path(tf.name)
    try:
        cmd = [
            "blender", "--background", "--python", str(script_path),
            "--", str(mesh_path), str(out_dir), mode, "1" if is_room else "0", str(res),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender render failed ({proc.returncode}):\n{proc.stderr[-1000:]}")
    finally:
        script_path.unlink(missing_ok=True)
    return sorted(out_dir.glob("*.png"))


def _label_tile(img: Image.Image, text: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    pad = 8
    w = min(out.width - 16, max(80, len(text) * 8 + 18))
    draw.rectangle([pad, pad, pad + w, pad + 26], fill=(22, 24, 28, 220))
    draw.text((pad + 9, pad + 6), text, fill=(250, 250, 248))
    return out


def make_showcase_sheet(
    session_dir: Path,
    recon_dir: Path,
    out_png: Path,
    *,
    is_room: bool = False,
    title: str | None = None,
    res: int = 440,
) -> Path:
    """Render & stitch Input Photo | Clay Geometry | 4 Textured Novel Views into one sheet."""
    tmp_dir = out_png.parent / f"_views_{out_png.stem}"
    tex_dir = tmp_dir / "tex"
    clay_dir = tmp_dir / "clay"
    glb_path = recon_dir / "mesh.glb"
    # Always load textured GLB for clay view too so coordinate frame & orientation match 100%!
    clay_path = glb_path

    render_mesh_views(glb_path, tex_dir, mode="textured", is_room=is_room, res=res)
    render_mesh_views(clay_path, clay_dir, mode="clay", is_room=is_room, res=res)

    # Pick representative real input photo
    recs = [json.loads(line) for line in (session_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
    sample_rec = recs[len(recs) // 3]
    in_img = Image.open(session_dir / sample_rec["filename"]).convert("RGB")
    # Center-crop square
    s = min(in_img.width, in_img.height)
    lx = (in_img.width - s) // 2
    ty = (in_img.height - s) // 2
    in_sq = in_img.crop((lx, ty, lx + s, ty + s)).resize((res, res), Image.LANCZOS)

    def load_v(d: Path, name: str) -> Image.Image:
        p = d / f"{name}.png"
        if p.exists():
            return Image.open(p).convert("RGB").resize((res, res), Image.LANCZOS)
        return Image.new("RGB", (res, res), (240, 238, 234))

    if is_room:
        tiles = [
            _label_tile(in_sq, "REAL INPUT PHOTO"),
            _label_tile(load_v(clay_dir, "iso_sw"), "CLAY GEOMETRY (SW)"),
            _label_tile(load_v(tex_dir, "iso_sw"), "TEXTURED (SW)"),
            _label_tile(load_v(tex_dir, "iso_ne"), "TEXTURED (NE)"),
            _label_tile(load_v(tex_dir, "front"), "TEXTURED (FRONT)"),
            _label_tile(load_v(tex_dir, "top"), "TEXTURED (TOP)"),
        ]
    else:
        tiles = [
            _label_tile(in_sq, "REAL INPUT PHOTO"),
            _label_tile(load_v(clay_dir, "elev45"), "CLAY GEOMETRY"),
            _label_tile(load_v(tex_dir, "front"), "TEXTURED (FRONT)"),
            _label_tile(load_v(tex_dir, "right"), "TEXTURED (RIGHT)"),
            _label_tile(load_v(tex_dir, "back"), "TEXTURED (BACK)"),
            _label_tile(load_v(tex_dir, "elev45"), "TEXTURED (3/4)"),
        ]

    cols, rows = 3, 2
    hdr = 42 if title else 0
    sheet = Image.new("RGB", (cols * res, rows * res + hdr), (245, 243, 239))
    if title:
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 13), title, fill=(32, 34, 38))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * res, hdr + r * res))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--recon", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--room", action="store_true")
    ap.add_argument("--title", default=None)
    ap.add_argument("--res", type=int, default=440)
    args = ap.parse_args()
    make_showcase_sheet(Path(args.session), Path(args.recon), Path(args.out), is_room=args.room, title=args.title, res=args.res)
