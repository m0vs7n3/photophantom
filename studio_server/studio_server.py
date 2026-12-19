"""weScan Studio M5 Server — High-Precision Apple Photogrammetry & VGGT-1B Backend."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
import math
import shutil
import subprocess
import sys
import threading
import time
import uuid
import numpy as np
from flask import Flask, jsonify, request, send_file

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
RECEIVER_DIR = os.environ.get("PHOTOPHANTOM_RECEIVER_DIR", str(REPO_DIR.parent / "cv-finals-streaming-3d" / "receiver"))
RECONSTRUCT_USDZ = os.path.join(RECEIVER_DIR, "reconstruct_usdz")
USDZ_METRICS = str(BASE_DIR / "usdz_metrics")
JOBS_ROOT = str(REPO_DIR / "studio_jobs")

if RECEIVER_DIR not in sys.path:
    sys.path.insert(0, RECEIVER_DIR)
import vggt_engine

os.makedirs(JOBS_ROOT, exist_ok=True)
app = Flask(__name__)

_JOBS_LOCK = threading.Lock()
_JOBS = {}


def set_job(job_id: str, **kwargs):
    with _JOBS_LOCK:
        cur = _JOBS.get(job_id, {})
        cur.update(kwargs)
        _JOBS[job_id] = cur


def get_job(job_id: str):
    with _JOBS_LOCK:
        return dict(_JOBS.get(job_id, {}))


def inspect_usdz_metrics(usdz_path: str):
    try:
        res = subprocess.run([USDZ_METRICS, usdz_path], capture_output=True, text=True, timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip())
    except Exception:
        pass
    return {}


def load_ply_vertices(ply_path: str):
    if not os.path.exists(ply_path):
        return None
    try:
        with open(ply_path, "r") as f:
            n_verts = 0
            for line in f:
                s = line.strip()
                if s.startswith("element vertex "):
                    n_verts = int(s.split()[-1])
                elif s == "end_header":
                    break
            pts = []
            for _ in range(n_verts):
                line = f.readline()
                if not line:
                    break
                parts = line.split()
                if len(parts) >= 3:
                    pts.append((float(parts[0]), float(parts[1]), float(parts[2])))
            return np.array(pts, dtype=np.float32) if pts else None
    except Exception:
        return None


def compute_room_metrics_from_ply(ply_path: str, arkit_bounds: dict):
    pts = load_ply_vertices(ply_path)
    if pts is None or len(pts) < 100:
        return {
            "widthMeters": float(arkit_bounds.get("widthMeters", 0) or 0),
            "depthMeters": float(arkit_bounds.get("depthMeters", 0) or 0),
            "heightMeters": float(arkit_bounds.get("heightMeters", 0) or 0),
            "areaSqMeters": float(arkit_bounds.get("areaSqMeters", 0) or 0),
            "walls": [],
        }

    # Trim outer 2% outlier bounds for clean metric span
    lo = np.percentile(pts, 2, axis=0)
    hi = np.percentile(pts, 98, axis=0)
    span = hi - lo

    raw_w = float(max(0.1, span[0]))
    raw_h = float(max(0.1, span[1]))
    raw_d = float(max(0.1, span[2]))

    # Anchor VGGT normalized scene scale to ARKit metric bounds if valid
    ak_w = float(arkit_bounds.get("widthMeters", 0) or 0)
    ak_d = float(arkit_bounds.get("depthMeters", 0) or 0)
    ak_diag = math.hypot(ak_w, ak_d)
    vggt_diag = math.hypot(raw_w, raw_d)
    scale = (ak_diag / vggt_diag) if (ak_diag > 0.35 and vggt_diag > 0.05) else 1.0
    # Guard against wild scaling mismatch
    if scale < 0.25 or scale > 8.0:
        scale = 1.0

    scaled_pts = pts * scale
    slo = np.percentile(scaled_pts, 2, axis=0)
    shi = np.percentile(scaled_pts, 98, axis=0)

    width_m = float(max(0.1, shi[0] - slo[0]))
    depth_m = float(max(0.1, shi[2] - slo[2]))
    height_m = float(max(0.1, shi[1] - slo[1]))

    # Estimate occupied floor area on 5 cm grid
    cell = 0.05
    gx = np.floor((scaled_pts[:, 0] - slo[0]) / cell).astype(np.int32)
    gz = np.floor((scaled_pts[:, 2] - slo[2]) / cell).astype(np.int32)
    valid = (gx >= 0) & (gx < 512) & (gz >= 0) & (gz < 512)
    occ = np.unique(gx[valid] * 1024 + gz[valid])
    area_sqm = float(len(occ) * cell * cell)

    return {
        "widthMeters": round(width_m, 3),
        "depthMeters": round(depth_m, 3),
        "heightMeters": round(height_m, 3),
        "areaSqMeters": round(area_sqm, 3),
        "walls": [],
    }


def run_photogrammetry(photo_dir: str, out_usdz: str, job_id: str):
    set_job(job_id, progress=0.05, stage="Initializing Apple PhotogrammetrySession on M5...")
    proc = subprocess.Popen(
        [RECONSTRUCT_USDZ, photo_dir, out_usdz, "--detail", "medium", "--masking", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    last_error = None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "error" in obj:
                last_error = obj["error"]
            elif "progress" in obj:
                p = float(obj["progress"])
                st = obj.get("stage", "reconstructing")
                set_job(
                    job_id,
                    progress=min(0.95, 0.05 + 0.90 * p),
                    stage=f"PhotogrammetrySession ({st}) · {int(p * 100)}%",
                )
        except Exception:
            pass
    rc = proc.wait()
    if rc != 0 or not os.path.exists(out_usdz) or os.path.getsize(out_usdz) < 100_000:
        raise RuntimeError(last_error or f"PhotogrammetrySession exited with code {rc}")


def worker_reconstruct(job_id: str, mode: str, photo_dir: str, out_dir: str, arkit_bounds: dict):
    os.makedirs(out_dir, exist_ok=True)
    out_usdz = os.path.join(out_dir, "model.usdz")
    try:
        set_job(job_id, status="running", progress=0.02, stage="Starting weScan Studio M5...")
        engine_label = "VGGT-1B Neural 3D (M5)"
        metrics = {}

        if mode == "object":
            try:
                run_photogrammetry(photo_dir, out_usdz, job_id)
                engine_label = "Apple Photogrammetry M5"
                usdz_info = inspect_usdz_metrics(out_usdz)
                metrics = {
                    "engine": engine_label,
                    "widthMeters": float(arkit_bounds.get("widthMeters") or usdz_info.get("widthMeters") or 0.18),
                    "depthMeters": float(arkit_bounds.get("depthMeters") or usdz_info.get("depthMeters") or 0.18),
                    "heightMeters": float(arkit_bounds.get("heightMeters") or usdz_info.get("heightMeters") or 0.15),
                    "areaSqMeters": float(arkit_bounds.get("areaSqMeters") or 0.05),
                    "triangleCount": int(usdz_info.get("triangleCount") or 25000),
                    "walls": [],
                }
            except Exception as pg_err:
                set_job(
                    job_id,
                    progress=0.10,
                    stage=f"Switching to VGGT-1B Neural 3D ({pg_err})...",
                )
                info = vggt_engine.reconstruct_session(
                    photo_dir,
                    out_dir=out_dir,
                    max_views=10,
                    use_gated_only=False,
                    mode="depth",
                    stride=2,
                    export_brush=False,
                    progress_cb=lambda p, m: set_job(job_id, progress=min(0.96, p), stage=m),
                )
                ply_m = compute_room_metrics_from_ply(info["ply_path"], arkit_bounds)
                engine_label = "VGGT-1B Neural 3D (M5)"
                metrics = {
                    "engine": engine_label,
                    "widthMeters": ply_m["widthMeters"],
                    "depthMeters": ply_m["depthMeters"],
                    "heightMeters": ply_m["heightMeters"],
                    "areaSqMeters": ply_m["areaSqMeters"],
                    "triangleCount": int(info["tris"]),
                    "walls": [],
                }
        else:
            info = vggt_engine.reconstruct_session(
                photo_dir,
                out_dir=out_dir,
                max_views=8,
                use_gated_only=False,
                mode="depth",
                stride=3,
                export_brush=False,
                progress_cb=lambda p, m: set_job(job_id, progress=min(0.95, p), stage=m),
            )
            engine_label = "VGGT-1B Neural 3D (M5)"
            ply_m = compute_room_metrics_from_ply(info["ply_path"], arkit_bounds)
            metrics = {
                "engine": engine_label,
                "widthMeters": ply_m["widthMeters"],
                "depthMeters": ply_m["depthMeters"],
                "heightMeters": ply_m["heightMeters"],
                "areaSqMeters": ply_m["areaSqMeters"],
                "triangleCount": int(info["tris"]),
                "walls": ply_m.get("walls", []),
            }

        metrics_path = os.path.join(out_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        set_job(
            job_id,
            status="done",
            progress=1.0,
            stage=f"Ready! ({engine_label})",
            engine=engine_label,
            usdz_path=out_usdz,
            metrics_path=metrics_path,
        )
    except Exception as e:
        set_job(job_id, status="failed", progress=0.0, stage="Failed", error=str(e))


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "studio": "weScan Studio M5",
        "engines": ["apple_photogrammetry", "vggt_1b"],
    })


@app.route("/api/studio/reconstruct", methods=["POST"])
def start_reconstruct():
    mode = request.form.get("mode", "room").strip().lower()
    if mode not in ("room", "object"):
        mode = "room"

    arkit_bounds = {}
    raw_bounds = request.form.get("arkit_bounds_json")
    if raw_bounds:
        try:
            arkit_bounds = json.loads(raw_bounds)
        except Exception:
            pass

    files = request.files.getlist("photos")
    if not files:
        files = [v for k, v in request.files.items()]
    if len(files) < 2:
        return jsonify({"error": "At least 2 photos required"}), 400

    job_id = str(uuid.uuid4())[:12]
    job_dir = os.path.join(JOBS_ROOT, job_id)
    photo_dir = os.path.join(job_dir, "input_photos")
    meta_dir = os.path.join(job_dir, "meta")
    out_dir = os.path.join(job_dir, "output")
    os.makedirs(photo_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    saved = 0
    for idx, f in enumerate(files):
        fname = os.path.basename(f.filename or f"photo_{idx:02d}.jpg")
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            fname = f"photo_{idx:02d}.jpg"
        f.save(os.path.join(photo_dir, fname))
        saved += 1

    kf_json = request.form.get("keyframes_json")
    if kf_json:
        with open(os.path.join(meta_dir, "keyframes.json"), "w") as kf:
            kf.write(kf_json)

    set_job(job_id, status="queued", progress=0.01, stage=f"Queued ({saved} photos)...", mode=mode)
    t = threading.Thread(target=worker_reconstruct, args=(job_id, mode, photo_dir, out_dir, arkit_bounds), daemon=True)
    t.start()
    return jsonify({"job_id": job_id, "status": "queued", "photos": saved})


@app.route("/api/studio/status/<job_id>", methods=["GET"])
def status(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "Unknown job_id"}), 404
    return jsonify({
        "job_id": job_id,
        "status": job.get("status", "unknown"),
        "progress": job.get("progress", 0.0),
        "stage": job.get("stage", ""),
        "engine": job.get("engine", ""),
        "error": job.get("error"),
    })


@app.route("/api/studio/result/<job_id>/model.usdz", methods=["GET"])
def get_usdz(job_id):
    job = get_job(job_id)
    path = job.get("usdz_path")
    if not path or not os.path.exists(path):
        return jsonify({"error": "Result not ready"}), 404
    return send_file(path, mimetype="model/vnd.usdz+zip", as_attachment=False, download_name="model.usdz")


@app.route("/api/studio/result/<job_id>/metrics.json", methods=["GET"])
def get_metrics(job_id):
    job = get_job(job_id)
    path = job.get("metrics_path")
    if not path or not os.path.exists(path):
        return jsonify({"error": "Metrics not ready"}), 404
    with open(path, "r") as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    print("weScan Studio M5 starting on 0.0.0.0:8787 ...", flush=True)
    app.run(host="0.0.0.0", port=8787, threaded=True)
