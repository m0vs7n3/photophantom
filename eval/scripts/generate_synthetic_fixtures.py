#!/usr/bin/env python3
"""
Generate labeled [SYNTHETIC] diagnostic fixtures in .formline format using Blender 5.3.
Every fixture is strictly tagged `"source": "synthetic"` in manifest.json and gt.json.
No sensor depth is exported to the session bundle — ONLY RGB, camera poses, intrinsics, gravity.
Ground truth meshes and exact tape-measure dimensions go strictly into eval/ground_truth/<name>/.
"""

import os
import sys
import json
import math
import shutil
import datetime
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT / "eval" / "datasets"
GT_DIR = ROOT / "eval" / "ground_truth"

# Blender (Z-up) -> Formline / ARKit (Y-up): x'=x, y'=z, z'=-y
R_B2F = Matrix((
    (1.0,  0.0,  0.0, 0.0),
    (0.0,  0.0,  1.0, 0.0),
    (0.0, -1.0,  0.0, 0.0),
    (0.0,  0.0,  0.0, 1.0),
))


def reset_scene(res_x=640, res_y=480, samples=16):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = -0.35
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.62, 0.60, 0.56, 1.0)
        bg.inputs[1].default_value = 0.28
    return scene


def make_camera(scene, focal_mm=26.0, sensor_width_mm=36.0):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = focal_mm
    cam_data.sensor_width = sensor_width_mm
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    res_x = scene.render.resolution_x
    res_y = scene.render.resolution_y
    fx = focal_mm / sensor_width_mm * res_x
    fy = fx  # square pixels
    cx = res_x / 2.0
    cy = res_y / 2.0
    intrinsics = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]
    return cam_obj, intrinsics


def look_at(cam_obj, loc, target, up=(0, 0, 1)):
    loc_v = Vector(loc)
    tgt_v = Vector(target)
    direction = (tgt_v - loc_v).normalized()
    # Camera looks along -Z, +Y up
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.location = loc_v
    cam_obj.rotation_euler = rot_quat.to_euler()
    bpy.context.view_layer.update()


def add_area_light(name, loc, target, energy, size=1.0, color=(1, 0.98, 0.95)):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.scene.collection.objects.link(lobj)
    direction = (Vector(target) - Vector(loc)).normalized()
    lobj.location = Vector(loc)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lobj


def make_principled_mat(name, base_color=(0.5, 0.5, 0.5, 1.0), roughness=0.5, metallic=0.0, specular=0.5):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    return mat


def make_wood_mat(name="WoodTable"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (12.0, 2.5, 1.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Distortion"].default_value = 2.2
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 6.0
    wave.inputs["Distortion"].default_value = 4.5
    wave.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (0.30, 0.18, 0.10, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (0.58, 0.40, 0.24, 1.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    return mat


def make_procedural_checker_wall_mat(name="WallTex", c1=(0.86, 0.84, 0.80, 1.0), c2=(0.74, 0.72, 0.68, 1.0), scale=8.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = c2
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = c1
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    return mat


def make_tile_floor_mat(name="TileFloor"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 2.0
    brick.inputs["Mortar Size"].default_value = 0.02
    brick.inputs["Color1"].default_value = (0.58, 0.50, 0.40, 1.0)
    brick.inputs["Color2"].default_value = (0.48, 0.40, 0.31, 1.0)
    brick.inputs["Mortar"].default_value = (0.25, 0.22, 0.18, 1.0)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.55
    return mat


def export_gt_obj(objects, out_path: Path):
    """Export selected mesh objects into a single Y-up OBJ (Formline coordinates)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("# Ground-truth mesh (Formline Y-up, meters, SYNTHETIC)\n")
        v_offset = 1
        for obj in objects:
            if obj.type != "MESH":
                continue
            deps = bpy.context.evaluated_depsgraph_get()
            ev = obj.evaluated_get(deps)
            mesh = ev.to_mesh()
            mat = R_B2F @ obj.matrix_world
            for v in mesh.vertices:
                p = mat @ v.co
                f.write(f"v {p.x:.6f} {p.y:.6f} {p.z:.6f}\n")
            for poly in mesh.polygons:
                idx = [i + v_offset for i in poly.vertices]
                if len(idx) == 3:
                    f.write(f"f {idx[0]} {idx[1]} {idx[2]}\n")
                elif len(idx) == 4:
                    f.write(f"f {idx[0]} {idx[1]} {idx[2]}\n")
                    f.write(f"f {idx[0]} {idx[2]} {idx[3]}\n")
                else:
                    for k in range(1, len(idx) - 1):
                        f.write(f"f {idx[0]} {idx[k]} {idx[k+1]}\n")
            v_offset += len(mesh.vertices)
            ev.to_mesh_clear()


def matrix_to_rows(m: Matrix):
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def write_session_meta(session_dir: Path, name: str, mode: str, pattern: str, frames_meta: list, traj_len: float):
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest = {
        "schemaVersion": 1,
        "id": name,
        "title": f"[SYNTHETIC] {name}",
        "mode": mode,
        "capturePattern": pattern,
        "source": "synthetic",
        "sourceDetail": "Blender 5.3 Cycles procedural diagnostic fixture",
        "createdAt": now,
        "updatedAt": now,
        "frameCount": len(frames_meta),
        "trajectoryLengthMeters": round(traj_len, 4),
        "state": "captured",
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with open(session_dir / "frames.jsonl", "w") as f:
        for rec in frames_meta:
            f.write(json.dumps(rec) + "\n")


def render_frames(scene, cam_obj, intrinsics, poses_spec, session_dir: Path, drift_fn=None):
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frames_meta = []
    gt_poses = []
    traj_len = 0.0
    prev_pos = None
    for i, (loc, target) in enumerate(poses_spec):
        look_at(cam_obj, loc, target)
        c2w_clean = R_B2F @ cam_obj.matrix_world
        c2w_recorded = drift_fn(i, c2w_clean) if drift_fn else c2w_clean
        pos = Vector((c2w_clean[0][3], c2w_clean[1][3], c2w_clean[2][3]))
        motion = (pos - prev_pos).length if prev_pos is not None else 0.0
        traj_len += motion
        prev_pos = pos

        fname = f"frames/frame_{i:06d}.jpg"
        scene.render.filepath = str(session_dir / fname)
        bpy.ops.render.render(write_still=True)

        rec = {
            "index": i,
            "filename": fname,
            "timestamp": round(i * 0.4, 3),
            "width": scene.render.resolution_x,
            "height": scene.render.resolution_y,
            "intrinsics": intrinsics,
            "cameraToWorld": matrix_to_rows(c2w_recorded),
            "gravity": [0.0, -1.0, 0.0],
            "exposureDuration": 0.016,
            "iso": 100.0,
            "ev": 0.0,
            "trackingState": "normal",
            "sharpness": 1.0,
            "motionDeltaMeters": round(motion, 5),
            "rotationDeltaDegrees": 15.0 if i > 0 else 0.0,
        }
        frames_meta.append(rec)
        gt_poses.append({"index": i, "cameraToWorld": matrix_to_rows(c2w_clean)})
    return frames_meta, gt_poses, traj_len


# ---------------------------------------------------------------------------
# 1. syn_01_matte_black_mug
# ---------------------------------------------------------------------------
def build_matte_black_mug():
    name = "syn_01_matte_black_mug"
    print(f"=== Generating [SYNTHETIC] {name} ===")
    sdir = DATASETS_DIR / f"{name}.formline"
    gtdir = GT_DIR / name
    if sdir.exists():
        shutil.rmtree(sdir)
    if gtdir.exists():
        shutil.rmtree(gtdir)
    sdir.mkdir(parents=True)
    gtdir.mkdir(parents=True)

    scene = reset_scene(640, 480, samples=16)
    cam, K = make_camera(scene, focal_mm=35.0)

    # Table (wood, 0.80 x 0.80 m, top at z = 0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.02))
    table = bpy.context.active_object
    table.scale = (0.90, 0.90, 0.04)
    table.data.materials.append(make_wood_mat())

    # Small colored reference coaster/markers far from mug for sparse triangulation
    marker_colors = [(0.78, 0.25, 0.18, 1), (0.18, 0.49, 0.42, 1), (0.80, 0.62, 0.20, 1), (0.22, 0.34, 0.62, 1)]
    for k, (mx, my) in enumerate([(-0.18, -0.14), (0.20, -0.15), (0.19, 0.17), (-0.18, 0.16)]):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.014, depth=0.004, location=(mx, my, 0.002))
        mk = bpy.context.active_object
        mk.data.materials.append(make_principled_mat(f"Mk{k}", marker_colors[k], roughness=0.7))

    # Matte black ceramic mug: outer R=0.041 (D=82 mm), H=0.095 m, wall=0.005 m, base=0.008 m
    outer_r = 0.041
    inner_r = 0.036
    height = 0.095
    base_t = 0.008
    segs = 64

    bm = bmesh.new()
    # Lathe profile (r, z) CCW around outside -> rim -> inside -> floor
    profile = [
        (0.0, 0.0),
        (outer_r - 0.002, 0.0),
        (outer_r, 0.003),
        (outer_r, height - 0.0025),
        ((outer_r + inner_r) * 0.5, height),
        (inner_r, height - 0.0025),
        (inner_r, base_t + 0.002),
        (inner_r - 0.002, base_t),
        (0.0, base_t),
    ]
    rings = []
    for r, z in profile:
        if r == 0.0:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            ring = []
            for s in range(segs):
                a = 2.0 * math.pi * s / segs
                ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
            rings.append(ring)

    for p in range(len(profile) - 1):
        r0, r1 = rings[p], rings[p + 1]
        if len(r0) == 1:
            for s in range(segs):
                bm.faces.new((r0[0], r1[(s + 1) % segs], r1[s]))
        elif len(r1) == 1:
            for s in range(segs):
                bm.faces.new((r0[s], r0[(s + 1) % segs], r1[0]))
        else:
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mug_mesh = bpy.data.meshes.new("MugBody")
    bm.to_mesh(mug_mesh)
    bm.free()
    mug_body = bpy.data.objects.new("MugBody", mug_mesh)
    scene.collection.objects.link(mug_body)

    # Smooth C-handle along +X side: loop spans z in [0.024, 0.072] (48 mm), inner gap ~22 mm
    # Use a swept circular tube (radius 0.0055 m) along an elliptical arc
    bm_h = bmesh.new()
    arc_steps = 28
    tube_segs = 18
    tube_r = 0.0052
    h_center_z = 0.048
    h_half_z = 0.028
    h_base_x = outer_r - 0.004
    h_reach_x = 0.031

    t_rings = []
    arc_pts = []
    for i in range(arc_steps + 1):
        t = -0.52 * math.pi + 1.04 * math.pi * (i / arc_steps)
        px = h_base_x + h_reach_x * math.cos(t)
        pz = h_center_z + h_half_z * math.sin(t)
        arc_pts.append(Vector((px, 0.0, pz)))

    for i, pt in enumerate(arc_pts):
        if i == 0:
            tan = (arc_pts[1] - arc_pts[0]).normalized()
        elif i == len(arc_pts) - 1:
            tan = (arc_pts[-1] - arc_pts[-2]).normalized()
        else:
            tan = (arc_pts[i + 1] - arc_pts[i - 1]).normalized()
        side = Vector((0.0, 1.0, 0.0))
        norm = tan.cross(side).normalized()
        ring = []
        for s in range(tube_segs):
            a = 2.0 * math.pi * s / tube_segs
            v = pt + norm * (tube_r * math.cos(a)) + side * (tube_r * math.sin(a))
            ring.append(bm_h.verts.new(v))
        t_rings.append(ring)

    for i in range(arc_steps):
        for s in range(tube_segs):
            sn = (s + 1) % tube_segs
            bm_h.faces.new((t_rings[i][s], t_rings[i][sn], t_rings[i + 1][sn], t_rings[i + 1][s]))
    # Cap ends inside mug wall
    bm_h.faces.new(t_rings[0][::-1])
    bm_h.faces.new(t_rings[-1])
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    handle_mesh = bpy.data.meshes.new("MugHandle")
    bm_h.to_mesh(handle_mesh)
    bm_h.free()
    mug_handle = bpy.data.objects.new("MugHandle", handle_mesh)
    scene.collection.objects.link(mug_handle)

    mug_mat = make_principled_mat("MatteBlackCeramic", (0.045, 0.045, 0.048, 1.0), roughness=0.58, specular=0.45)
    mug_body.data.materials.append(mug_mat)
    mug_handle.data.materials.append(mug_mat)
    for o in (mug_body, mug_handle):
        for p in o.data.polygons:
            p.use_smooth = True

    add_area_light("Key", (0.45, -0.45, 0.60), (0, 0, 0.05), energy=5.2, size=0.45, color=(1.0, 0.98, 0.94))
    add_area_light("Fill", (-0.50, 0.35, 0.45), (0, 0, 0.05), energy=2.5, size=0.60, color=(0.90, 0.94, 1.0))
    add_area_light("Rim", (0.0, 0.55, 0.50), (0, 0, 0.05), energy=3.8, size=0.40, color=(1.0, 1.0, 1.0))

    # 36 orbit views: 16 low (elev 22°), 12 mid (elev 46°), 8 high interior (elev 68°)
    poses = []
    target = (0.012, 0.0, 0.048)
    for elev_deg, n, r in [(20, 16, 0.30), (46, 12, 0.28), (68, 8, 0.24)]:
        el = math.radians(elev_deg)
        for k in range(n):
            az = 2.0 * math.pi * k / n
            x = target[0] + r * math.cos(el) * math.cos(az)
            y = target[1] + r * math.cos(el) * math.sin(az)
            z = target[2] + r * math.sin(el)
            poses.append(((x, y, z), target))

    frames_meta, gt_poses, traj_len = render_frames(scene, cam, K, poses, sdir)
    write_session_meta(sdir, name, "object", "orbit", frames_meta, traj_len)
    export_gt_obj([mug_body, mug_handle], gtdir / "gt_mesh.obj")

    # GT in Formline Y-up: height Y = 0.095, width X = 0.041 + (0.041-0.004+0.031+0.0052) = 0.1142, depth Z = 0.082
    gt = {
        "name": name,
        "source": "synthetic",
        "mode": "object",
        "objectType": "mug",
        "dimensionsMeters": {"height": 0.095, "width": 0.1142, "depth": 0.082},
        "tablePlaneY": 0.0,
        "backgroundRGB": [199, 196, 189],
        "tableRGB": [112, 74, 43],
        "objectRGB": [55, 55, 57],
        "expectWatertight": True,
        "expectHollow": True,
        "expectHandleHole": True,
        "rimCenter": [0.0, 0.095, 0.0],
        "rimInnerRadius": 0.036,
        "interiorDepth": 0.087,
        "handleHoleCenter": [0.054, 0.048, 0.0],
        "handleHoleAxis": [0.0, 0.0, 1.0],
        "handleHoleRadius": 0.009,
        "gtPoses": gt_poses,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"Done {name}: {len(frames_meta)} frames")


# ---------------------------------------------------------------------------
# 2. syn_02_white_bottle_white_table
# ---------------------------------------------------------------------------
def build_white_bottle():
    name = "syn_02_white_bottle_white_table"
    print(f"=== Generating [SYNTHETIC] {name} ===")
    sdir = DATASETS_DIR / f"{name}.formline"
    gtdir = GT_DIR / name
    if sdir.exists():
        shutil.rmtree(sdir)
    if gtdir.exists():
        shutil.rmtree(gtdir)
    sdir.mkdir(parents=True)
    gtdir.mkdir(parents=True)

    scene = reset_scene(640, 480, samples=16)
    cam, K = make_camera(scene, focal_mm=35.0)
    # Slightly darker studio backdrop behind table so bottle silhouette separates optically
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.56, 0.56, 0.54, 1.0)
        bg.inputs[1].default_value = 0.25

    # White table
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.02))
    table = bpy.context.active_object
    table.scale = (0.95, 0.95, 0.04)
    table.data.materials.append(make_principled_mat("WhiteTable", (0.87, 0.87, 0.85, 1.0), roughness=0.72))

    # Subtle gray grid edge markers around perimeter for VIO/sparse scale
    for k, (mx, my) in enumerate([(-0.22, -0.18), (0.22, -0.18), (0.22, 0.18), (-0.22, 0.18)]):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.012, depth=0.003, location=(mx, my, 0.0015))
        mk = bpy.context.active_object
        mk.data.materials.append(make_principled_mat(f"EdgeMk{k}", (0.35, 0.35, 0.36, 1.0), roughness=0.8))

    # Plain matte white bottle: height 210 mm, body R=36 mm (D=72 mm), shoulder tapering to neck R=14 mm, cap H=20 mm
    segs = 64
    profile = [
        (0.0, 0.0),
        (0.034, 0.0),
        (0.036, 0.004),
        (0.036, 0.130),
        (0.034, 0.145),
        (0.025, 0.162),
        (0.015, 0.174),
        (0.014, 0.190),
        (0.016, 0.191),
        (0.016, 0.208),
        (0.014, 0.210),
        (0.0, 0.210),
    ]
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        if r == 0.0:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * s / segs), r * math.sin(2 * math.pi * s / segs), z)) for s in range(segs)])
    for p in range(len(profile) - 1):
        r0, r1 = rings[p], rings[p + 1]
        if len(r0) == 1:
            for s in range(segs):
                bm.faces.new((r0[0], r1[(s + 1) % segs], r1[s]))
        elif len(r1) == 1:
            for s in range(segs):
                bm.faces.new((r0[s], r0[(s + 1) % segs], r1[0]))
        else:
            for s in range(segs):
                sn = (s + 1) % segs
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh_data = bpy.data.meshes.new("WhiteBottle")
    bm.to_mesh(bmesh_data)
    bm.free()
    bottle = bpy.data.objects.new("WhiteBottle", bmesh_data)
    scene.collection.objects.link(bottle)
    bottle.data.materials.append(make_principled_mat("MatteWhitePlastic", (0.91, 0.91, 0.90, 1.0), roughness=0.45))
    for p in bottle.data.polygons:
        p.use_smooth = True

    add_area_light("Key", (0.55, -0.35, 0.55), (0, 0, 0.10), energy=4.5, size=0.32, color=(1.0, 0.97, 0.92))
    add_area_light("Fill", (-0.50, 0.40, 0.40), (0, 0, 0.10), energy=1.1, size=0.55, color=(0.88, 0.92, 1.0))

    poses = []
    target = (0.0, 0.0, 0.105)
    for elev_deg, n, r in [(16, 16, 0.42), (42, 12, 0.40), (68, 4, 0.36)]:
        el = math.radians(elev_deg)
        for k in range(n):
            az = 2.0 * math.pi * k / n
            poses.append(((target[0] + r * math.cos(el) * math.cos(az),
                           target[1] + r * math.cos(el) * math.sin(az),
                           target[2] + r * math.sin(el)), target))

    frames_meta, gt_poses, traj_len = render_frames(scene, cam, K, poses, sdir)
    write_session_meta(sdir, name, "object", "orbit", frames_meta, traj_len)
    export_gt_obj([bottle], gtdir / "gt_mesh.obj")

    gt = {
        "name": name,
        "source": "synthetic",
        "mode": "object",
        "objectType": "bottle",
        "dimensionsMeters": {"height": 0.210, "width": 0.072, "depth": 0.072},
        "tablePlaneY": 0.0,
        "backgroundRGB": [210, 210, 208],
        "tableRGB": [222, 222, 218],
        "objectRGB": [232, 232, 230],
        "expectWatertight": True,
        "expectHollow": False,
        "expectHandleHole": False,
        "gtPoses": gt_poses,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"Done {name}: {len(frames_meta)} frames")


# ---------------------------------------------------------------------------
# 3. syn_03_patterned_box
# ---------------------------------------------------------------------------
def generate_pattern_image(path: Path, size=1024):
    """Generate calibrated 1 cm grid / checkerboard / fine line chart image using pure Blender pixels."""
    img = bpy.data.images.new("CalibPattern", width=size, height=size)
    pixels = [0.0] * (size * size * 4)
    # 14 x 14 cells -> 1 cm per square on 14 cm wide face
    cell = size / 14.0
    for y in range(size):
        row = int(y / cell)
        for x in range(size):
            col = int(x / cell)
            idx = (y * size + x) * 4
            # Checkerboard base with colored quadrant accents
            is_dark = (row + col) % 2 == 0
            # Fine sub-stripes in center for sharpness measurement
            in_center = (4 <= row <= 9) and (4 <= col <= 9)
            if in_center and (row in (5, 8)):
                stripe = ((x // 4) % 2) == 0
                v = 0.08 if stripe else 0.94
                pixels[idx:idx + 4] = [v, v, v, 1.0]
            elif in_center and (col in (5, 8)):
                stripe = ((y // 4) % 2) == 0
                v = 0.08 if stripe else 0.94
                pixels[idx:idx + 4] = [v, v, v, 1.0]
            elif row == 0 or row == 13 or col == 0 or col == 13:
                pixels[idx:idx + 4] = ([0.78, 0.25, 0.16, 1.0] if is_dark else [0.95, 0.94, 0.90, 1.0])
            else:
                if is_dark:
                    if row < 7 and col < 7:
                        pixels[idx:idx + 4] = [0.12, 0.22, 0.36, 1.0]
                    elif row >= 7 and col >= 7:
                        pixels[idx:idx + 4] = [0.16, 0.42, 0.34, 1.0]
                    else:
                        pixels[idx:idx + 4] = [0.12, 0.12, 0.13, 1.0]
                else:
                    pixels[idx:idx + 4] = [0.95, 0.94, 0.91, 1.0]
    img.pixels.foreach_set(pixels)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    return img


def build_patterned_box():
    name = "syn_03_patterned_box"
    print(f"=== Generating [SYNTHETIC] {name} ===")
    sdir = DATASETS_DIR / f"{name}.formline"
    gtdir = GT_DIR / name
    if sdir.exists():
        shutil.rmtree(sdir)
    if gtdir.exists():
        shutil.rmtree(gtdir)
    sdir.mkdir(parents=True)
    gtdir.mkdir(parents=True)

    scene = reset_scene(640, 480, samples=16)
    cam, K = make_camera(scene, focal_mm=35.0)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.02))
    table = bpy.context.active_object
    table.scale = (0.90, 0.90, 0.04)
    table.data.materials.append(make_wood_mat("WoodTablePat"))

    # 140 x 60 x 90 mm (width X=0.140, depth Y=0.060, height Z=0.090)
    w, d, h = 0.140, 0.060, 0.090
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, h * 0.5))
    box = bpy.context.active_object
    box.scale = (w, d, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    pat_path = gtdir / "pattern_tex.png"
    pat_img = generate_pattern_image(pat_path, size=512)
    mat = bpy.data.materials.new("CalibPatternMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = pat_img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    box.data.materials.append(mat)

    add_area_light("Key", (0.45, -0.45, 0.55), (0, 0, 0.045), energy=5.0, size=0.5)
    add_area_light("Fill", (-0.45, 0.40, 0.45), (0, 0, 0.045), energy=2.8, size=0.6)

    poses = []
    target = (0.0, 0.0, h * 0.5)
    for elev_deg, n, r in [(18, 14, 0.30), (45, 10, 0.28), (72, 4, 0.26)]:
        el = math.radians(elev_deg)
        for k in range(n):
            az = 2.0 * math.pi * k / n
            poses.append(((target[0] + r * math.cos(el) * math.cos(az),
                           target[1] + r * math.cos(el) * math.sin(az),
                           target[2] + r * math.sin(el)), target))

    frames_meta, gt_poses, traj_len = render_frames(scene, cam, K, poses, sdir)
    write_session_meta(sdir, name, "object", "orbit", frames_meta, traj_len)
    export_gt_obj([box], gtdir / "gt_mesh.obj")

    gt = {
        "name": name,
        "source": "synthetic",
        "mode": "object",
        "objectType": "patterned_box",
        "dimensionsMeters": {"height": 0.090, "width": 0.140, "depth": 0.060},
        "tablePlaneY": 0.0,
        "backgroundRGB": [199, 196, 189],
        "tableRGB": [112, 74, 43],
        "expectWatertight": True,
        "expectHollow": False,
        "expectHandleHole": False,
        "expectSharpnessAt1cm": True,
        "gtPoses": gt_poses,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"Done {name}: {len(frames_meta)} frames")


# ---------------------------------------------------------------------------
# Room wall helper with exact openings
# ---------------------------------------------------------------------------
def add_box(name, cx, cy, cz, sx, sy, sz, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    o = bpy.context.active_object
    o.name = name
    o.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    return o


def build_wall_with_openings(name, p0, p1, z0, z1, thickness, openings, mat):
    """
    Build an axis-aligned wall segment between p0=(x0,y0) and p1=(x1,y1)
    with openings: list of dict(u0, u1, z_bot, z_top).
    """
    x0, y0 = p0
    x1, y1 = p1
    is_x = abs(x1 - x0) >= abs(y1 - y0)
    length = abs(x1 - x0) if is_x else abs(y1 - y0)
    sdir = 1.0 if (x1 - x0 if is_x else y1 - y0) >= 0 else -1.0
    objs = []

    def make_seg(u0, u1, zb, zt, suffix):
        if u1 - u0 < 1e-4 or zt - zb < 1e-4:
            return
        um = 0.5 * (u0 + u1)
        zm = 0.5 * (zb + zt)
        if is_x:
            cx = x0 + sdir * um
            cy = y0
            objs.append(add_box(f"{name}_{suffix}", cx, cy, zm, u1 - u0, thickness, zt - zb, mat))
        else:
            cx = x0
            cy = y0 + sdir * um
            objs.append(add_box(f"{name}_{suffix}", cx, cy, zm, thickness, u1 - u0, zt - zb, mat))

    sorted_ops = sorted(openings, key=lambda d: d["u0"])
    cursor = 0.0
    for idx, op in enumerate(sorted_ops):
        make_seg(cursor, op["u0"], z0, z1, f"left_{idx}")
        if op["z_bot"] > z0 + 1e-3:
            make_seg(op["u0"], op["u1"], z0, op["z_bot"], f"sill_{idx}")
        if op["z_top"] < z1 - 1e-3:
            make_seg(op["u0"], op["u1"], op["z_top"], z1, f"lintel_{idx}")
        cursor = op["u1"]
    make_seg(cursor, length, z0, z1, "end")
    return objs


# ---------------------------------------------------------------------------
# 4. syn_04_room_4x5m
# ---------------------------------------------------------------------------
def build_room_4x5():
    name = "syn_04_room_4x5m"
    print(f"=== Generating [SYNTHETIC] {name} ===")
    sdir = DATASETS_DIR / f"{name}.formline"
    gtdir = GT_DIR / name
    if sdir.exists():
        shutil.rmtree(sdir)
    if gtdir.exists():
        shutil.rmtree(gtdir)
    sdir.mkdir(parents=True)
    gtdir.mkdir(parents=True)

    scene = reset_scene(640, 480, samples=12)
    cam, K = make_camera(scene, focal_mm=24.0)

    W, L, H, T = 4.0, 5.0, 2.7, 0.15
    wall_mat = make_procedural_checker_wall_mat("PlasterWall", (0.80, 0.77, 0.71, 1.0), (0.64, 0.61, 0.56, 1.0), scale=4.0)
    trim_mat = make_principled_mat("WoodTrim", (0.42, 0.28, 0.17, 1.0), roughness=0.6)
    floor_mat = make_tile_floor_mat("RoomFloor")
    ceil_mat = make_principled_mat("Ceiling", (0.93, 0.92, 0.90, 1.0), roughness=0.9)

    objs = []
    # Floor & Ceiling
    objs.append(add_box("Floor", W / 2, L / 2, -0.05, W + 2 * T, L + 2 * T, 0.10, floor_mat))
    objs.append(add_box("Ceiling", W / 2, L / 2, H + 0.05, W + 2 * T, L + 2 * T, 0.10, ceil_mat))

    # South wall (y=0, solid), North wall (y=L, window 1.40x1.20m), West wall (x=0, solid), East wall (x=W, door 0.90x2.10m)
    objs += build_wall_with_openings("South", (0, -T/2), (W, -T/2), 0, H, T, [], wall_mat)
    objs += build_wall_with_openings("North", (0, L + T/2), (W, L + T/2), 0, H, T,
                                     [{"u0": 1.30, "u1": 2.70, "z_bot": 0.90, "z_top": 2.10}], wall_mat)
    objs += build_wall_with_openings("West", (-T/2, 0), (-T/2, L), 0, H, T, [], wall_mat)
    objs += build_wall_with_openings("East", (W + T/2, 0), (W + T/2, L), 0, H, T,
                                     [{"u0": 2.00, "u1": 2.90, "z_bot": 0.0, "z_top": 2.10}], wall_mat)

    # Dark backing plane outside window and door hallway box so openings have clear depth contrast
    add_box("OutsideHall", W + 1.1, 2.45, 1.2, 2.0, 2.4, 2.6, make_principled_mat("Hall", (0.28, 0.30, 0.34, 1.0), 0.9))
    add_box("SkyPanel", 2.0, L + 0.8, 1.5, 2.2, 0.05, 1.8, make_principled_mat("Sky", (0.68, 0.82, 0.95, 1.0), 0.5))

    # Baseboards & subtle pictures for rich sparse features
    objs.append(add_box("BaseS", W / 2, 0.015, 0.06, W, 0.03, 0.12, trim_mat))
    objs.append(add_box("BaseN", W / 2, L - 0.015, 0.06, W, 0.03, 0.12, trim_mat))
    objs.append(add_box("BaseW", 0.015, L / 2, 0.06, 0.03, L, 0.12, trim_mat))
    add_box("ArtW", 0.02, 2.5, 1.45, 0.04, 0.90, 0.65, make_principled_mat("ArtW", (0.72, 0.32, 0.22, 1.0), 0.6))
    add_box("ArtS", 2.0, 0.02, 1.45, 0.90, 0.04, 0.65, make_principled_mat("ArtS", (0.20, 0.48, 0.42, 1.0), 0.6))

    add_area_light("CeilA", (1.2, 1.5, H - 0.12), (1.5, 1.5, 0.0), energy=32.0, size=1.0)
    add_area_light("CeilB", (2.8, 3.5, H - 0.12), (2.5, 3.5, 0.0), energy=32.0, size=1.0)

    # Walk-through camera orbit looking outward at all 4 walls
    poses = []
    n = 56
    for i in range(n):
        t = 2.0 * math.pi * i / n
        # Smooth oval walk inside room
        cx = 2.0 + 1.05 * math.cos(t)
        cy = 2.5 + 1.45 * math.sin(t)
        cz = 1.45 + 0.10 * math.sin(2 * t)
        # Look outward toward walls
        look_a = t + math.sin(t) * 0.25
        tx = cx + 2.4 * math.cos(look_a)
        ty = cy + 2.4 * math.sin(look_a)
        tz = 1.30 + 0.22 * math.cos(2 * t)
        poses.append(((cx, cy, cz), (tx, ty, tz)))

    frames_meta, gt_poses, traj_len = render_frames(scene, cam, K, poses, sdir)
    write_session_meta(sdir, name, "room", "walkthrough", frames_meta, traj_len)
    export_gt_obj(objs, gtdir / "gt_mesh.obj")

    gt = {
        "name": name,
        "source": "synthetic",
        "mode": "room",
        "roomCount": 1,
        "dimensionsMeters": {"width": W, "length": L, "ceilingHeight": H, "wallThickness": T},
        "walls": [
            {"id": "south", "length": W},
            {"id": "north", "length": L},  # note: labeled per axis below
        ],
        "expectedWallLengths": [4.0, 5.0, 4.0, 5.0],
        "openings": [
            {"type": "door", "wall": "east", "width": 0.90, "height": 2.10, "sill": 0.0, "center": [W, 1.35, -2.45]},
            {"type": "window", "wall": "north", "width": 1.40, "height": 1.20, "sill": 0.90, "center": [2.0, 1.50, -L]},
        ],
        "floorY": 0.0,
        "ceilingY": H,
        "gtPoses": gt_poses,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"Done {name}: {len(frames_meta)} frames, traj={traj_len:.2f} m")


# ---------------------------------------------------------------------------
# 5. syn_05_two_room_40m (with realistic VIO drift!)
# ---------------------------------------------------------------------------
def build_two_room_40m():
    name = "syn_05_two_room_40m"
    print(f"=== Generating [SYNTHETIC] {name} ===")
    sdir = DATASETS_DIR / f"{name}.formline"
    gtdir = GT_DIR / name
    if sdir.exists():
        shutil.rmtree(sdir)
    if gtdir.exists():
        shutil.rmtree(gtdir)
    sdir.mkdir(parents=True)
    gtdir.mkdir(parents=True)

    scene = reset_scene(640, 480, samples=10)
    cam, K = make_camera(scene, focal_mm=24.0)

    # Room A: x in [0, 4.0], y in [0, 5.0]
    # Shared wall at x in [4.0, 4.15], doorway y in [2.0, 2.9]
    # Room B: x in [4.15, 7.65] (width 3.50), y in [0, 4.50]
    H, T = 2.70, 0.15
    wall_mat_a = make_procedural_checker_wall_mat("WallA", (0.80, 0.77, 0.71, 1.0), (0.64, 0.61, 0.56, 1.0), scale=4.0)
    wall_mat_b = make_procedural_checker_wall_mat("WallB", (0.73, 0.78, 0.76, 1.0), (0.58, 0.65, 0.63, 1.0), scale=4.0)
    floor_mat = make_tile_floor_mat("Floor2R")
    ceil_mat = make_principled_mat("Ceil2R", (0.93, 0.92, 0.90, 1.0), 0.9)

    objs = []
    objs.append(add_box("FloorA", 2.0, 2.5, -0.05, 4.3, 5.3, 0.10, floor_mat))
    objs.append(add_box("FloorB", 5.9, 2.25, -0.05, 3.8, 4.8, 0.10, floor_mat))
    objs.append(add_box("CeilA", 2.0, 2.5, H + 0.05, 4.3, 5.3, 0.10, ceil_mat))
    objs.append(add_box("CeilB", 5.9, 2.25, H + 0.05, 3.8, 4.8, 0.10, ceil_mat))

    # Room A perimeter
    objs += build_wall_with_openings("A_S", (0, -T/2), (4.0, -T/2), 0, H, T, [], wall_mat_a)
    objs += build_wall_with_openings("A_N", (0, 5.0 + T/2), (4.0, 5.0 + T/2), 0, H, T,
                                     [{"u0": 1.3, "u1": 2.7, "z_bot": 0.9, "z_top": 2.1}], wall_mat_a)
    objs += build_wall_with_openings("A_W", (-T/2, 0), (-T/2, 5.0), 0, H, T, [], wall_mat_a)
    # Shared dividing wall with doorway
    objs += build_wall_with_openings("Shared", (4.0 + T/2, 0), (4.0 + T/2, 5.0), 0, H, T,
                                     [{"u0": 2.0, "u1": 2.9, "z_bot": 0.0, "z_top": 2.1}], wall_mat_a)
    # Room B perimeter
    objs += build_wall_with_openings("B_S", (4.15, -T/2), (7.65, -T/2), 0, H, T, [], wall_mat_b)
    objs += build_wall_with_openings("B_N", (4.15, 4.5 + T/2), (7.65, 4.5 + T/2), 0, H, T, [], wall_mat_b)
    objs += build_wall_with_openings("B_E", (7.65 + T/2, 0), (7.65 + T/2, 4.5), 0, H, T,
                                     [{"u0": 1.6, "u1": 2.9, "z_bot": 0.9, "z_top": 2.1}], wall_mat_b)

    add_box("ArtA", 0.02, 2.5, 1.45, 0.04, 0.9, 0.65, make_principled_mat("ArtA", (0.76, 0.29, 0.20, 1.0), 0.6))
    add_box("ArtB", 7.63, 1.0, 1.45, 0.04, 0.7, 0.60, make_principled_mat("ArtB", (0.18, 0.49, 0.42, 1.0), 0.6))

    add_area_light("LA", (2.0, 2.5, H - 0.12), (2.0, 2.5, 0.0), energy=38.0, size=1.2)
    add_area_light("LB", (5.9, 2.25, H - 0.12), (5.9, 2.25, 0.0), energy=36.0, size=1.2)

    # Build a >=42 m multi-loop trajectory passing through both rooms twice!
    waypoints = []
    # Loop 1: Room A perimeter
    for a in range(18):
        t = 2.0 * math.pi * a / 18
        waypoints.append((2.0 + 1.15 * math.cos(t), 2.5 + 1.55 * math.sin(t), 1.45))
    # Transition through doorway into Room B
    for s in [0.0, 0.35, 0.70, 1.0]:
        waypoints.append((3.15 + s * 1.9, 2.45, 1.45))
    # Loop 1: Room B perimeter
    for a in range(16):
        t = math.pi + 2.0 * math.pi * a / 16
        waypoints.append((5.9 + 1.05 * math.cos(t), 2.25 + 1.35 * math.sin(t), 1.45))
    # Return through doorway to Room A
    for s in [0.0, 0.35, 0.70, 1.0]:
        waypoints.append((5.05 - s * 1.9, 2.45, 1.45))
    # Loop 2: Room A (creates strong loop closure opportunity!)
    for a in range(18):
        t = 2.0 * math.pi * a / 18
        waypoints.append((2.0 + 1.10 * math.cos(t), 2.5 + 1.50 * math.sin(t), 1.45))
    # Loop 2: transition & Room B revisit
    for s in [0.0, 0.5, 1.0]:
        waypoints.append((3.15 + s * 1.9, 2.45, 1.45))
    for a in range(14):
        t = math.pi + 2.0 * math.pi * a / 14
        waypoints.append((5.9 + 1.00 * math.cos(t), 2.25 + 1.30 * math.sin(t), 1.45))
    # Final return leg into Room A (>42 m total trajectory)
    for s in [0.0, 0.5, 1.0]:
        waypoints.append((5.05 - s * 1.9, 2.45, 1.45))
    for a in range(10):
        t = 2.0 * math.pi * a / 10
        waypoints.append((2.0 + 1.05 * math.cos(t), 2.5 + 1.40 * math.sin(t), 1.45))

    # Build camera poses looking along path tangent + slightly outward
    poses = []
    for i in range(len(waypoints)):
        p = Vector(waypoints[i])
        p_next = Vector(waypoints[(i + 1) % len(waypoints)])
        d = (p_next - p)
        if d.length < 1e-3:
            d = Vector((1, 0, 0))
        else:
            d.normalize()
        # Look mostly forward/slightly outward so both walls & doorways appear
        ang = 0.35 * math.sin(i * 0.4)
        rot = Matrix.Rotation(ang, 3, "Z")
        look_d = rot @ d
        target = p + look_d * 2.0
        target.z = 1.32
        poses.append((tuple(p), tuple(target)))

    # Inject realistic cumulative VIO drift (4-DoF: x, z, yaw) reaching ~0.18 m at end
    n_tot = len(poses)

    def inject_drift(i, c2w: Matrix):
        frac = i / max(1, n_tot - 1)
        # Sinusoidal + linear drift simulating unclosed 42 m walk
        dx = 0.16 * frac + 0.04 * math.sin(frac * 3.0 * math.pi)
        dz = -0.14 * frac + 0.03 * math.cos(frac * 2.0 * math.pi)
        dyaw = math.radians(3.5 * frac)
        rot = Matrix.Rotation(dyaw, 4, "Y")
        trans = Matrix.Translation((dx, 0.0, dz))
        return trans @ rot @ c2w

    frames_meta, gt_poses, traj_len = render_frames(scene, cam, K, poses, sdir, drift_fn=inject_drift)
    write_session_meta(sdir, name, "room", "walkthrough", frames_meta, traj_len)
    export_gt_obj(objs, gtdir / "gt_mesh.obj")

    gt = {
        "name": name,
        "source": "synthetic",
        "mode": "room",
        "roomCount": 2,
        "dimensionsMeters": {
            "roomA": {"width": 4.0, "length": 5.0},
            "roomB": {"width": 3.5, "length": 4.5},
            "ceilingHeight": H,
            "wallThickness": T,
        },
        "injectedDriftMetersEnd": 0.21,
        "trajectoryLengthMeters": round(traj_len, 2),
        "floorY": 0.0,
        "ceilingY": H,
        "gtPoses": gt_poses,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"Done {name}: {len(frames_meta)} frames, traj={traj_len:.2f} m")


if __name__ == "__main__":
    targets = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    builders = {
        "syn_01_matte_black_mug": build_matte_black_mug,
        "syn_02_white_bottle_white_table": build_white_bottle,
        "syn_03_patterned_box": build_patterned_box,
        "syn_04_room_4x5m": build_room_4x5,
        "syn_05_two_room_40m": build_two_room_40m,
    }
    selected = targets if targets else list(builders.keys())
    for k in selected:
        builders[k]()
