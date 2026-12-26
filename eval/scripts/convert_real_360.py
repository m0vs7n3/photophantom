"""Convert downloaded real 360° multi-view datasets (Tanks & Temples, Nerfstudio, Mip-NeRF 360)
into open Formline session bundles under eval/real_360/sessions/<scene>.formline/.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "eval" / "real_360" / "raw"
EXTRACT_DIR = ROOT / "eval" / "real_360" / "extracted"
SESS_DIR = ROOT / "eval" / "real_360" / "sessions"
GT_DIR = ROOT / "eval" / "real_360" / "ground_truth"

CV_TO_GL_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def read_colmap_cameras(path: Path) -> dict[int, dict]:
    cams = {}
    if path.suffix == ".txt":
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            p = line.split()
            cid, model, w, h = int(p[0]), p[1], int(p[2]), int(p[3])
            params = [float(x) for x in p[4:]]
            cams[cid] = _decode_cam_model(model, w, h, params)
    else:
        model_map = {
            0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
            3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
            6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
            9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
        }
        with path.open("rb") as f:
            num = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num):
                cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
                mname, nparams = model_map[mid]
                params = list(struct.unpack(f"<{nparams}d", f.read(8 * nparams)))
                cams[cid] = _decode_cam_model(mname, w, h, params)
    return cams


def _decode_cam_model(model: str, w: int, h: int, params: list[float]) -> dict:
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    else:
        fx = fy = params[0]
        cx, cy = w * 0.5, h * 0.5
    return {"w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy}


def read_colmap_images(path: Path) -> list[dict]:
    imgs = []
    if path.suffix == ".txt":
        lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
        for i in range(0, len(lines), 2):
            p = lines[i].split()
            q = np.array([float(p[1]), float(p[2]), float(p[3]), float(p[4])])
            t = np.array([float(p[5]), float(p[6]), float(p[7])])
            cid = int(p[8])
            name = " ".join(p[9:])
            imgs.append({"name": name, "cid": cid, "qvec": q, "tvec": t})
    else:
        with path.open("rb") as f:
            num = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num):
                iid = struct.unpack("<I", f.read(4))[0]
                q = np.array(struct.unpack("<4d", f.read(32)))
                t = np.array(struct.unpack("<3d", f.read(24)))
                cid = struct.unpack("<I", f.read(4))[0]
                name_b = bytearray()
                while True:
                    c = f.read(1)
                    if c == b"\x00" or not c:
                        break
                    name_b.extend(c)
                name = name_b.decode("utf-8")
                n_pts = struct.unpack("<Q", f.read(8))[0]
                f.seek(n_pts * 24, 1)
                imgs.append({"name": name, "cid": cid, "qvec": q, "tvec": t, "id": iid})
    imgs.sort(key=lambda x: x["name"])
    return imgs


def make_upright_world_transform(c2w_cv_list: list[np.ndarray]) -> np.ndarray:
    """Align scene world so average camera 'up' points along +Y (for upright Y-up rendering)."""
    # In OpenCV camera coords, +Y is DOWN, so -Y is UP.
    ups = np.array([-m[:3, 1] for m in c2w_cv_list])
    up_mean = ups.mean(axis=0)
    up_norm = np.linalg.norm(up_mean)
    if up_norm < 1e-6:
        return np.eye(4)
    up_mean /= up_norm
    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(up_mean, target)
    c = float(np.dot(up_mean, target))
    if c > 0.9999:
        R = np.eye(3)
    elif c < -0.9999:
        R = np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1.0) / (1.0 + c))
    T = np.eye(4)
    T[:3, :3] = R
    # Center camera positions in XZ and raise floor nicely near Y=0
    centers = np.array([m[:3, 3] for m in c2w_cv_list]) @ R.T
    c_mid = centers.mean(axis=0)
    T[:3, 3] = -np.array([c_mid[0], centers[:, 1].min() - 0.5, c_mid[2]])
    return T


def _find_image_file(root: Path, rel_name: str) -> Path | None:
    stem = Path(rel_name).stem
    for cand_dir in [root / "images", root / "images_2", root / "images_4", root / "rgb", root]:
        if not cand_dir.exists():
            continue
        for cand_name in [rel_name, Path(rel_name).name, f"{stem}.jpg", f"{stem}.jpeg", f"{stem}.png", f"{stem}.JPG"]:
            p = cand_dir / cand_name
            if p.exists():
                return p
    return None


def _sharpness(path: Path) -> float:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 0.0
    small = cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


def convert_colmap_scene(
    scene_dir: Path,
    out_name: str,
    title: str,
    mode: str,
    source_detail: str,
    max_frames: int = 40,
    max_image_dim: int = 1280,
) -> Path:
    # Locate sparse folder
    sparse_cands = list(scene_dir.rglob("images.bin")) + list(scene_dir.rglob("images.txt"))
    if not sparse_cands:
        raise FileNotFoundError(f"No COLMAP images file found in {scene_dir}")
    img_meta = sparse_cands[0]
    sparse_dir = img_meta.parent
    cam_meta = sparse_dir / ("cameras.bin" if img_meta.suffix == ".bin" else "cameras.txt")
    # Scene root holding images/ or images_2/
    img_root = sparse_dir.parent
    if not (img_root / "images").exists() and not (img_root / "images_2").exists():
        img_root = sparse_dir.parent.parent
    if not (img_root / "images").exists() and not (img_root / "images_2").exists():
        img_root = scene_dir

    cams = read_colmap_cameras(cam_meta)
    imgs = read_colmap_images(img_meta)

    valid_entries = []
    for im in imgs:
        p = _find_image_file(img_root, im["name"])
        if p is not None and im["cid"] in cams:
            valid_entries.append((im, p, cams[im["cid"]]))
    if len(valid_entries) < 8:
        raise RuntimeError(f"Too few matched images ({len(valid_entries)}) in {scene_dir}")

    # Uniformly subsample around full sequence
    idxs = np.linspace(0, len(valid_entries) - 1, min(max_frames, len(valid_entries))).round().astype(int).tolist()
    chosen = [valid_entries[i] for i in idxs]

    # Build raw OpenCV C2W list -> align upright Y-up world
    c2w_cv_raw = []
    for im, _, _ in chosen:
        R = qvec2rotmat(im["qvec"])
        t = im["tvec"]
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w_cv_raw.append(np.linalg.inv(w2c))

    world_align = make_upright_world_transform(c2w_cv_raw)

    out_bundle = SESS_DIR / f"{out_name}.formline"
    if out_bundle.exists():
        shutil.rmtree(out_bundle)
    (out_bundle / "frames").mkdir(parents=True, exist_ok=True)

    records = []
    traj = 0.0
    prev_pos = None
    for out_i, ((im, img_path, cam), c2w_cv) in enumerate(zip(chosen, c2w_cv_raw)):
        pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil.size
        scale_img = min(1.0, max_image_dim / max(orig_w, orig_h))
        if scale_img < 1.0:
            nw, nh = int(round(orig_w * scale_img)), int(round(orig_h * scale_img))
            pil = pil.resize((nw, nh), Image.LANCZOS)
        else:
            nw, nh = orig_w, orig_h

        rel_name = f"frames/frame_{out_i:06d}.jpg"
        out_jpg = out_bundle / rel_name
        pil.save(out_jpg, quality=93)

        # Map COLMAP camera intrinsics to resized image dimensions
        sx = nw / float(cam["w"])
        sy = nh / float(cam["h"])
        K = [
            [cam["fx"] * sx, 0.0, cam["cx"] * sx],
            [0.0, cam["fy"] * sy, cam["cy"] * sy],
            [0.0, 0.0, 1.0],
        ]

        # Upright OpenGL Y-up C2W (X right, Y up, -Z forward)
        c2w_gl = world_align @ c2w_cv @ CV_TO_GL_CAM
        pos = c2w_gl[:3, 3]
        delta = float(np.linalg.norm(pos - prev_pos)) if prev_pos is not None else 0.0
        traj += delta
        prev_pos = pos

        records.append({
            "index": out_i,
            "filename": rel_name,
            "timestamp": round(out_i * 0.5, 3),
            "width": nw,
            "height": nh,
            "intrinsics": K,
            "cameraToWorld": c2w_gl.tolist(),
            "gravity": [0.0, -1.0, 0.0],
            "trackingState": "normal",
            "sharpness": round(_sharpness(out_jpg), 2),
            "motionDeltaMeters": round(delta, 4),
            "rotationDeltaDegrees": 0.0,
        })

    manifest = {
        "schemaVersion": 1,
        "id": out_name,
        "title": title,
        "mode": mode,
        "capturePattern": "orbit" if mode == "object" else "walkthrough",
        "source": "real_benchmark",
        "sourceDetail": source_detail,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "frameCount": len(records),
        "trajectoryLengthMeters": round(traj, 3),
        "state": "captured",
    }
    (out_bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_bundle / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    # Save GT poses copy for isolated evaluation
    GT_DIR.mkdir(parents=True, exist_ok=True)
    gt_poses = {"scene": out_name, "source": source_detail, "world_align": world_align.tolist(), "frames": len(records)}
    (GT_DIR / f"{out_name}.json").write_text(json.dumps(gt_poses, indent=2))
    print(f"[convert] {out_name}: {len(records)} real photos ({nw}x{nh}), traj={traj:.2f}m -> {out_bundle}", flush=True)
    return out_bundle


def convert_nerfstudio_transforms(
    scene_dir: Path,
    out_name: str,
    title: str,
    mode: str,
    source_detail: str,
    max_frames: int = 40,
    max_image_dim: int = 1280,
) -> Path:
    tf_cands = list(scene_dir.rglob("transforms.json"))
    if not tf_cands:
        raise FileNotFoundError(f"No transforms.json in {scene_dir}")
    tf_path = tf_cands[0]
    tf_root = tf_path.parent
    data = json.loads(tf_path.read_text())
    frames = sorted(data["frames"], key=lambda x: x["file_path"])
    idxs = np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int).tolist()
    chosen = [frames[i] for i in idxs]

    # Nerfstudio transforms are already OpenGL C2W (+X right, +Y up, -Z forward), Z-up world -> map Z-up to Y-up
    zup_to_yup = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)

    out_bundle = SESS_DIR / f"{out_name}.formline"
    if out_bundle.exists():
        shutil.rmtree(out_bundle)
    (out_bundle / "frames").mkdir(parents=True, exist_ok=True)

    records = []
    traj = 0.0
    prev_pos = None
    for out_i, fr in enumerate(chosen):
        img_path = tf_root / fr["file_path"]
        if not img_path.exists():
            continue
        pil = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil.size
        scale_img = min(1.0, max_image_dim / max(orig_w, orig_h))
        nw, nh = int(round(orig_w * scale_img)), int(round(orig_h * scale_img))
        if scale_img < 1.0:
            pil = pil.resize((nw, nh), Image.LANCZOS)
        rel_name = f"frames/frame_{out_i:06d}.jpg"
        out_jpg = out_bundle / rel_name
        pil.save(out_jpg, quality=93)

        w_meta = float(fr.get("w", data.get("w", orig_w)))
        h_meta = float(fr.get("h", data.get("h", orig_h)))
        fx = float(fr.get("fl_x", data.get("fl_x", w_meta))) * (nw / w_meta)
        fy = float(fr.get("fl_y", data.get("fl_y", h_meta))) * (nh / h_meta)
        cx = float(fr.get("cx", data.get("cx", w_meta * 0.5))) * (nw / w_meta)
        cy = float(fr.get("cy", data.get("cy", h_meta * 0.5))) * (nh / h_meta)

        c2w_gl = zup_to_yup @ np.array(fr["transform_matrix"], dtype=np.float64)
        pos = c2w_gl[:3, 3]
        delta = float(np.linalg.norm(pos - prev_pos)) if prev_pos is not None else 0.0
        traj += delta
        prev_pos = pos

        records.append({
            "index": out_i,
            "filename": rel_name,
            "timestamp": round(out_i * 0.5, 3),
            "width": nw,
            "height": nh,
            "intrinsics": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            "cameraToWorld": c2w_gl.tolist(),
            "gravity": [0.0, -1.0, 0.0],
            "trackingState": "normal",
            "sharpness": round(_sharpness(out_jpg), 2),
            "motionDeltaMeters": round(delta, 4),
            "rotationDeltaDegrees": 0.0,
        })

    manifest = {
        "schemaVersion": 1,
        "id": out_name,
        "title": title,
        "mode": mode,
        "capturePattern": "orbit" if mode == "object" else "walkthrough",
        "source": "real_benchmark",
        "sourceDetail": source_detail,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "frameCount": len(records),
        "trajectoryLengthMeters": round(traj, 3),
        "state": "captured",
    }
    (out_bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_bundle / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"[convert] {out_name}: {len(records)} real photos ({nw}x{nh}), traj={traj:.2f}m -> {out_bundle}", flush=True)
    return out_bundle


def extract_if_needed(arc: Path, dst: Path) -> Path:
    if dst.exists() and any(dst.iterdir()):
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {arc.name} -> {dst}", flush=True)
    if arc.suffix == ".zip":
        with zipfile.ZipFile(arc) as zf:
            zf.extractall(dst)
    else:
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(dst)
    return dst


def main():
    SESS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("tanksandtemples/horse_2down.tar.gz", "tat_horse", "Tanks & Temples: Horse (Real 360)", "object", "Tanks & Temples horse_2down (COLMAP real photos)"),
        ("tanksandtemples/family_2down.tar.gz", "tat_family", "Tanks & Temples: Family (Real 360)", "object", "Tanks & Temples family_2down (COLMAP real photos)"),
        ("tanksandtemples/truck_2down.tar.gz", "tat_truck", "Tanks & Temples: Truck (Real 360)", "object", "Tanks & Temples truck_2down (COLMAP real photos)"),
        ("tanksandtemples/meetingroom_2down.tar.gz", "tat_meetingroom", "Tanks & Temples: Meeting Room (Real)", "room", "Tanks & Temples meetingroom_2down (COLMAP real photos)"),
        ("nerfstudio/kitchen.zip", "ns_kitchen", "Mip-NeRF 360: Kitchen (Real 360)", "object", "Nerfstudio kitchen / Mip-NeRF 360 real photos"),
    ]
    for rel, out_name, title, mode, desc in jobs:
        arc = RAW_DIR / rel
        if not arc.exists():
            print(f"[skip] missing {arc}", flush=True)
            continue
        dst = extract_if_needed(arc, EXTRACT_DIR / out_name)
        try:
            if (list(dst.rglob("images.bin")) + list(dst.rglob("images.txt"))):
                convert_colmap_scene(dst, out_name, title, mode, desc, max_frames=36)
            else:
                convert_nerfstudio_transforms(dst, out_name, title, mode, desc, max_frames=36)
        except Exception as e:
            print(f"[ERR] {out_name}: {e}", flush=True)

    # Also symlink real ARKitScenes room captures
    for ar_name in ("real_05_small_room.formline", "real_06_multi_room.formline"):
        src = ROOT / "eval" / "datasets" / ar_name
        dst = SESS_DIR / ar_name
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            print(f"[link] {ar_name} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
