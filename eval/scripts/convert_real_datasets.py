#!/usr/bin/env python3
"""
Convert downloaded REAL public benchmark captures into Formline `.formline` bundles.
HARD RULE: Strictly RGB + camera poses + intrinsics + gravity ONLY inside `.formline`.
Ground-truth meshes, CAD dimensions, and laser/3dod meshes live strictly under `eval/ground_truth/`.
Always saves a projection verification overlay (`_verify_<name>.jpg`) so we visually confirm pose math!
"""

import io
import json
import math
import shutil
import zipfile
import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import trimesh

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "eval" / "raw_downloads"
DATASETS = ROOT / "eval" / "datasets"
GT = ROOT / "eval" / "ground_truth"
VERIFY_DIR = ROOT / "eval" / "renders" / "dataset_verify"

# OpenCV camera (+X right, +Y down, +Z forward) -> OpenGL/ARKit camera (+X right, +Y up, -Z forward)
C_CV2GL = np.diag([1.0, -1.0, -1.0, 1.0])
# Z-up world -> Y-up world (x'=x, y'=z, z'=-y)
R_Z2Y = np.array([
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0,  0.0, 0.0, 1.0],
], dtype=np.float64)


def make_verify_overlay(img_pil: Image.Image, K: np.ndarray, c2w_gl: np.ndarray, pts_world_gl: np.ndarray, out_path: Path, title: str):
    """Project Formline Y-up world points into a camera using OpenGL (-Z forward, +Y up) convention."""
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    im = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    w2c = np.linalg.inv(c2w_gl)
    n = len(pts_world_gl)
    if n > 4000:
        idx = np.linspace(0, n - 1, 4000, dtype=int)
        pts = pts_world_gl[idx]
    else:
        pts = pts_world_gl
    hom = np.hstack([pts, np.ones((len(pts), 1))])
    pc = (w2c @ hom.T).T
    z = -pc[:, 2]
    valid = z > 0.05
    u = (pc[valid, 0] / z[valid]) * K[0, 0] + K[0, 2]
    v = -(pc[valid, 1] / z[valid]) * K[1, 1] + K[1, 2]
    for uu, vv in zip(u, v):
        if 0 <= uu < w and 0 <= vv < h:
            draw.point((int(uu), int(vv)), fill=(220, 75, 45))
    draw.rectangle([4, 4, 290, 24], fill=(20, 20, 22))
    draw.text((8, 7), title, fill=(247, 246, 242))
    im.save(out_path)


def save_manifest(sdir: Path, name: str, mode: str, pattern: str, source_detail: str, frames_meta: list):
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pts = np.array([[r["cameraToWorld"][0][3], r["cameraToWorld"][1][3], r["cameraToWorld"][2][3]] for r in frames_meta])
    traj = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
    m = {
        "schemaVersion": 1,
        "id": name,
        "title": name,
        "mode": mode,
        "capturePattern": pattern,
        "source": "real_benchmark",
        "sourceDetail": source_detail,
        "createdAt": now,
        "updatedAt": now,
        "frameCount": len(frames_meta),
        "trajectoryLengthMeters": round(traj, 3),
        "state": "captured",
    }
    (sdir / "manifest.json").write_text(json.dumps(m, indent=2))
    with open(sdir / "frames.jsonl", "w") as f:
        for r in frames_meta:
            f.write(json.dumps(r) + "\n")
    return traj


def convert_arkitscenes(video_id: str, out_name: str, target_frames: int = 60, room_count: int = 1):
    print(f"=== Converting REAL ARKitScenes {video_id} -> {out_name} ===")
    src = RAW / "arkitscenes" / video_id
    traj_file = src / "lowres_wide.traj"
    wide_zip = src / "lowres_wide.zip"
    intr_zip = src / "lowres_wide_intrinsics.zip"
    gt_ply = src / f"{video_id}_3dod_mesh.ply"
    if not wide_zip.exists() or not traj_file.exists():
        print(f"  SKIP: missing downloads for {video_id}")
        return

    sdir = DATASETS / f"{out_name}.formline"
    gtdir = GT / out_name
    if sdir.exists(): shutil.rmtree(sdir)
    if gtdir.exists(): shutil.rmtree(gtdir)
    (sdir / "frames").mkdir(parents=True)
    gtdir.mkdir(parents=True)

    # Parse trajectory: timestamp rx ry rz tx ty tz (ARKitScenes stores w2c OpenCV in Z-up world)
    traj_map = {}
    for ln in traj_file.read_text().splitlines():
        parts = ln.split()
        if len(parts) != 7: continue
        ts = float(parts[0])
        rvec = np.array([float(x) for x in parts[1:4]])
        tvec = np.array([float(x) for x in parts[4:7]])
        R_wc, _ = cv2.Rodrigues(rvec)
        w2c_cv = np.eye(4)
        w2c_cv[:3, :3] = R_wc
        w2c_cv[:3, 3] = tvec
        c2w_cv = np.linalg.inv(w2c_cv)
        c2w_gl = R_Z2Y @ c2w_cv @ C_CV2GL
        traj_map[f"{ts:.3f}"] = c2w_gl

    # Load GT mesh & convert Z-up -> Y-up
    mesh = trimesh.load(str(gt_ply), force="mesh")
    mesh.apply_transform(R_Z2Y)
    mesh.export(str(gtdir / "gt_mesh.obj"))
    verts = np.asarray(mesh.vertices)
    bmin, bmax = verts.min(0), verts.max(0)
    ext = bmax - bmin

    with zipfile.ZipFile(wide_zip) as zw, zipfile.ZipFile(intr_zip) as zi:
        img_names = sorted([n for n in zw.namelist() if n.endswith(".png")])
        intr_names = {Path(n).stem: n for n in zi.namelist() if n.endswith(".pincam")}

        # Match image timestamps to trajectory entries
        matched = []
        ts_keys = np.array([float(k) for k in traj_map.keys()])
        ts_strs = list(traj_map.keys())
        for n in img_names:
            stem = Path(n).stem
            # Format: <video_id>_<timestamp>.png
            ts_part = stem.split("_")[-1]
            if ts_part in traj_map and stem in intr_names:
                matched.append((n, intr_names[stem], traj_map[ts_part]))
            else:
                try:
                    tval = float(ts_part)
                    best_i = int(np.argmin(np.abs(ts_keys - tval)))
                    if abs(ts_keys[best_i] - tval) < 0.05 and stem in intr_names:
                        matched.append((n, intr_names[stem], traj_map[ts_strs[best_i]]))
                except ValueError:
                    pass

        if len(matched) < 10:
            raise RuntimeError(f"Too few matched ARKitScenes frames for {video_id}: {len(matched)}")

        idxs = np.linspace(0, len(matched) - 1, min(target_frames, len(matched)), dtype=int)
        frames_meta = []
        for out_i, mi in enumerate(idxs):
            iname, pname, c2w = matched[mi]
            parts = zi.read(pname).decode().strip().split()
            # pincam format: width height fx fy cx cy
            pw, ph = int(float(parts[0])), int(float(parts[1]))
            fx, fy, cx, cy = [float(x) for x in parts[2:6]]
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
            im = Image.open(io.BytesIO(zw.read(iname))).convert("RGB")
            fname = f"frames/frame_{out_i:06d}.jpg"
            im.save(sdir / fname, quality=92)
            if out_i == len(idxs) // 3:
                make_verify_overlay(im, K, c2w, verts, VERIFY_DIR / f"verify_{out_name}.jpg", f"ARKitScenes {video_id} overlay")
            frames_meta.append({
                "index": out_i,
                "filename": fname,
                "timestamp": round(out_i * 0.5, 3),
                "width": im.width,
                "height": im.height,
                "intrinsics": K.tolist(),
                "cameraToWorld": c2w.tolist(),
                "gravity": [0.0, -1.0, 0.0],
                "trackingState": "normal",
                "sharpness": 1.0,
                "motionDeltaMeters": 0.15 if out_i > 0 else 0.0,
                "rotationDeltaDegrees": 8.0 if out_i > 0 else 0.0,
            })

    traj_len = save_manifest(
        sdir, out_name, "room", "walkthrough",
        f"Apple ARKitScenes Validation video_id={video_id} (RGB+traj only, no depth)", frames_meta
    )
    gt = {
        "name": out_name,
        "source": "real_benchmark",
        "sourceDetail": f"ARKitScenes Validation {video_id}",
        "mode": "room",
        "roomCount": room_count,
        "dimensionsMeters": {
            "width": round(float(ext[0]), 3),
            "length": round(float(ext[2]), 3),
            "ceilingHeight": round(float(ext[1]), 3),
            "wallThickness": 0.15,
        },
        "floorY": round(float(bmin[1]), 3),
        "ceilingY": round(float(bmax[1]), 3),
        "trajectoryLengthMeters": round(traj_len, 2),
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"  -> {out_name}: {len(frames_meta)} frames, traj={traj_len:.1f} m, GT bounds={ext.round(2)}")


def convert_bop_object(dataset: str, scene_id: str, obj_id: int, out_name: str, obj_label: str,
                       target_frames: int = 40, expect_hollow: bool = False, expect_sharp: bool = False):
    print(f"=== Converting REAL BOP {dataset} scene {scene_id} obj {obj_id} ({obj_label}) -> {out_name} ===")
    models_zip = RAW / dataset / f"{dataset}_models.zip"
    test_zip = RAW / dataset / (f"{dataset}_test_bop19.zip" if dataset == "ycbv" else f"{dataset}_test_primesense_bop19.zip")
    if not test_zip.exists():
        print(f"  SKIP: missing {test_zip}")
        return

    sdir = DATASETS / f"{out_name}.formline"
    gtdir = GT / out_name
    if sdir.exists(): shutil.rmtree(sdir)
    if gtdir.exists(): shutil.rmtree(gtdir)
    (sdir / "frames").mkdir(parents=True)
    gtdir.mkdir(parents=True)

    # Load GT object model (mm -> m)
    with zipfile.ZipFile(models_zip) as zm:
        ply_prefix = "models/" if dataset == "ycbv" else "models_cad/"
        ply_name = f"{ply_prefix}obj_{obj_id:06d}.ply"
        tmp_ply = gtdir / "_src.ply"
        tmp_ply.write_bytes(zm.read(ply_name))
        obj_mesh = trimesh.load(str(tmp_ply), force="mesh")
        tmp_ply.unlink()
        obj_mesh.apply_scale(0.001) # mm -> meters!

    # Put object centered at origin in Y-up Formline frame, resting on y=0!
    with zipfile.ZipFile(test_zip) as zt:
        cam_json = json.loads(zt.read(f"test/{scene_id}/scene_camera.json"))
        gt_json = json.loads(zt.read(f"test/{scene_id}/scene_gt.json"))
        im_ids = sorted(gt_json.keys(), key=lambda x: int(x))
        # Keep only frames where obj_id is present
        valid = []
        for iid in im_ids:
            entry = next((e for e in gt_json[iid] if e["obj_id"] == obj_id), None)
            if entry is not None:
                valid.append((iid, entry))
        if len(valid) < 8:
            raise RuntimeError(f"Too few frames for {dataset} {scene_id} obj {obj_id}")

        # Build canonical world frame aligned to object coordinate system (Y-up: Z-up object -> Y-up!)
        # In BOP object-centric frame: obj pose T_m2c transforms model(m) -> camera_cv(m).
        # Therefore camera pose in object frame is c2w_obj_cv = inv(T_m2c).
        # Apply R_Z2Y on left so object stands upright along +Y!
        m_gt = obj_mesh.copy()
        m_gt.apply_transform(R_Z2Y)
        min_y = float(m_gt.bounds[0][1])
        shift = np.eye(4); shift[1, 3] = -min_y
        m_gt.apply_transform(shift)
        m_gt.export(str(gtdir / "gt_mesh.obj"))
        verts = np.asarray(m_gt.vertices)
        ext = m_gt.bounds[1] - m_gt.bounds[0] # [X, Y(height), Z]

        idxs = np.linspace(0, len(valid) - 1, min(target_frames, len(valid)), dtype=int)
        frames_meta = []
        for out_i, vi in enumerate(idxs):
            iid, entry = valid[vi]
            cam_e = cam_json[iid]
            K = np.array(cam_e["cam_K"], dtype=np.float64).reshape(3, 3)
            R_m2c = np.array(entry["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            t_m2c = np.array(entry["cam_t_m2c"], dtype=np.float64) * 0.001
            T_m2c = np.eye(4)
            T_m2c[:3, :3] = R_m2c
            T_m2c[:3, 3] = t_m2c
            c2w_cv = np.linalg.inv(T_m2c)
            c2w_gl = shift @ R_Z2Y @ c2w_cv @ C_CV2GL

            rgb_name = f"test/{scene_id}/rgb/{int(iid):06d}.png"
            im = Image.open(io.BytesIO(zt.read(rgb_name))).convert("RGB")
            fname = f"frames/frame_{out_i:06d}.jpg"
            im.save(sdir / fname, quality=92)
            if out_i == len(idxs) // 2:
                make_verify_overlay(im, K, c2w_gl, verts, VERIFY_DIR / f"verify_{out_name}.jpg", f"{dataset} {scene_id} {obj_label}")

            frames_meta.append({
                "index": out_i,
                "filename": fname,
                "timestamp": round(out_i * 0.3, 3),
                "width": im.width,
                "height": im.height,
                "intrinsics": K.tolist(),
                "cameraToWorld": c2w_gl.tolist(),
                "gravity": [0.0, -1.0, 0.0],
                "trackingState": "normal",
                "sharpness": 1.0,
                "motionDeltaMeters": 0.04 if out_i > 0 else 0.0,
                "rotationDeltaDegrees": 6.0 if out_i > 0 else 0.0,
            })

    save_manifest(
        sdir, out_name, "object", "orbit",
        f"BOP {dataset.upper()} scene {scene_id}, object {obj_label} (id={obj_id}, RGB+poses only)", frames_meta
    )
    gt = {
        "name": out_name,
        "source": "real_benchmark",
        "sourceDetail": f"BOP {dataset.upper()} scene={scene_id} obj={obj_label}",
        "mode": "object",
        "objectType": obj_label,
        "dimensionsMeters": {
            "width": round(float(ext[0]), 4),
            "height": round(float(ext[1]), 4),
            "depth": round(float(ext[2]), 4),
        },
        "tablePlaneY": 0.0,
        "expectWatertight": True,
        "expectHollow": expect_hollow,
        "expectHandleHole": False,
        "expectSharpnessAt1cm": expect_sharp,
    }
    (gtdir / "gt.json").write_text(json.dumps(gt, indent=2))
    print(f"  -> {out_name}: {len(frames_meta)} frames, GT dims={ext.round(3)} m")


if __name__ == "__main__":
    # 4 real objects (3 smooth/dark/white/textureless + 1 finely patterned)
    convert_bop_object("ycbv", "000055", 14, "real_01_dark_mug", "025_mug", target_frames=36, expect_hollow=False)
    convert_bop_object("ycbv", "000051", 12, "real_02_white_bottle", "021_bleach_cleanser", target_frames=36)
    convert_bop_object("ycbv", "000053", 13, "real_03_smooth_bowl", "024_bowl", target_frames=36)
    convert_bop_object("ycbv", "000059", 2,  "real_04_patterned_box", "003_cracker_box", target_frames=36, expect_sharp=True)
    # 2 real iOS room captures from Apple ARKitScenes
    convert_arkitscenes("41254400", "real_05_small_room", target_frames=56, room_count=1)
    convert_arkitscenes("41125700", "real_06_multi_room", target_frames=72, room_count=2)
