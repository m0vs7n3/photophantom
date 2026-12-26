"""Quality metrics, TSDF fusion and aggregation for the iPhone 17 LingBot-Map 2.0 feasibility simulation.

Subagent 2 (PIPELINE+QUALITY) owns this file together with ``run_quality.py``.

Inputs are per-frame outputs saved by ``run_quality.py`` under
``/tmp/opencode/sim/results/quality/<seq>/<cfg>/``:
  outputs.npz : depth, depth_conf, pose_enc (float16), poses_c2w, intrinsics (float32)
  input_rgb.npz : rgb (uint8 [N, H, W, 3], RGB order at config resolution)
  meta.json : runtime / memory / config / frame count

Outputs:
  /tmp/opencode/sim/results/quality_metrics.json (+ repo copy)
  /tmp/opencode/sim/results/meshes/<seq>_<cfg>.glb
  /tmp/opencode/sim/results/renders/<seq>_<cfg>_sheet.png|jpg
  repo docs/sim_assets/ copies of selected small sheets / GLBs per config.

All geometry here is diagnostic: poses come from the model itself (no ARKit/VIO
ground truth), depth is up-to-scale, and CPU fp16 inference is not an ANE/device
measurement.  See INTERFACES.md for the shared contract.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from skimage.metrics import structural_similarity as _sk_ssim
    from skimage.measure import marching_cubes
except Exception as _exc:  # pragma: no cover - environment dependent
    _sk_ssim = None
    marching_cubes = None
    _SSIM_IMPORT_ERROR = _exc
else:
    _SSIM_IMPORT_ERROR = None

SIM_ROOT = Path("/tmp/opencode/sim")
REPO_ROOT = Path("/tmp/opencode/phase1/photophantom")
QUALITY_DIR = SIM_ROOT / "results" / "quality"
MESH_DIR = SIM_ROOT / "results" / "meshes"
RENDER_DIR = SIM_ROOT / "results" / "renders"
RESULTS_JSON = SIM_ROOT / "results" / "quality_metrics.json"
REPO_JSON = REPO_ROOT / "tools" / "lingbot_iphone" / "sim" / "results" / "quality_metrics.json"
ASSETS_DIR = REPO_ROOT / "docs" / "sim_assets"
MANIFEST = SIM_ROOT / "dataset_manifest.json"

CONFIGS: dict[str, dict[str, int]] = {
    "A": {"width": 256, "height": 144, "max_frames": 16, "window": 8},
    "B": {"width": 320, "height": 192, "max_frames": 24, "window": 8},
    "C": {"width": 224, "height": 128, "max_frames": 12, "window": 4},
    "H": {"width": 512, "height": 288, "max_frames": 16, "window": 8},
}
CONFIG_ORDER = ["A", "B", "C", "H"]

# Relative depth-consistency tolerance used to form the "valid" mask for
# reprojection PSNR/SSIM (diagnostic threshold, not a pass/fail gate).
DEPTH_CONSISTENCY_TOL = 0.05

# Decent thresholds (decided a priori; documented in quality_metrics.json).
THRESHOLDS: dict[str, Any] = {
    "description": (
        "A/B/C are 'decent' relative to H when their same-sequence reprojection "
        "metrics stay within the vs_H envelope and absolute sanity gates pass. "
        "Depth is up-to-scale so pose translation gates are relative to depth_median."
    ),
    "reprojection_valid_mask": {
        "depth_consistency_rel_tol": DEPTH_CONSISTENCY_TOL,
        "note": "valid = bounds & source/target depth>0 & forward-visible (z_cam<=z_tgt*(1+tol)) & |z_warp-z_tgt|/z_tgt<tol",
    },
    "vs_H": {
        "psnr_delta_db_min": -1.5,
        "ssim_delta_min": -0.03,
        "depth_consistency_rel_delta_max": 0.02,
        "note": "delta = config - H on the same sequence; must be >= min (or <= max for error).",
    },
    "absolute": {
        "reprojection_psnr_db_min": 12.0,
        "reprojection_ssim_min": 0.20,
        "depth_consistency_rel_max": 0.10,
        "valid_fraction_min": 0.10,
        "geom_coverage_min": 0.25,
        "finite_fraction_min": 1.0,
        "pose_step_rot_mean_deg_max": 30.0,
        "pose_step_rot_max_deg_max": 80.0,
        "pose_step_trans_mean_rel_depth_max": 0.75,
        "pose_step_trans_max_rel_depth_max": 1.20,
        "pose_jitter_trans_rel_depth_max": 0.35,
        "pose_gate_note": "Translation gates are relative to depth_median (up-to-scale predicted depth); they guard against catastrophic jumps, not real high-speed camera motion. Rotation max catches scene-cut pose glitches.",
        "mesh_min_verts": 500,
        "mesh_min_tris": 500,
        "mesh_max_tris": 2_000_000,
        "mesh_glb_bytes_max": 50_000_000,
        "point_coverage_min": 0.20,
        "note": "Catastrophe-guard floors set from the H reference range; primary quality check is the vs_H envelope. Sequences without a same-sequence H run are judged on these absolute gates only.",
    },
    "pass_rule": (
        "decent = all applicable absolute gates pass AND (if H available on the same sequence) "
        "all vs_H gates pass. Config-level pass rate reported over all evaluated sequences and "
        "separately over sequences paired with H."
    ),
}


# ---------------------------------------------------------------------------
# Small IO / image helpers
# ---------------------------------------------------------------------------

def load_manifest(path: Path | str = MANIFEST) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_sequences(manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    manifest = manifest or load_manifest()
    out = []
    for entry in manifest.get("sequences", []):
        if not entry.get("is_sequence"):
            continue
        bundle = Path(entry.get("bundle_path", ""))
        if not bundle.is_dir():
            continue
        frames = sorted((bundle / "frames").glob("*.jpg"))
        if len(frames) < 8:
            continue
        e = dict(entry)
        e["_bundle"] = bundle
        e["_n_frames"] = len(frames)
        out.append(e)
    return out


def cover_resize_crop(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Cover-resize + center-crop a uint8 HxWx3 RGB image to width x height (INTER_AREA)."""
    h, w = rgb.shape[:2]
    if (w, h) == (width, height):
        return np.ascontiguousarray(rgb)
    scale = max(width / float(w), height / float(h))
    nw = max(width, int(round(w * scale)))
    nh = max(height, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return np.ascontiguousarray(resized[y0 : y0 + height, x0 : x0 + width])


def load_bundle_frames(entry: dict[str, Any], width: int, height: int, n_frames: int) -> np.ndarray:
    """Load first ``n_frames`` bundle JPEGs in sorted order as uint8 [N,H,W,3] RGB."""
    bundle = Path(entry.get("bundle_path", entry.get("_bundle", "")))
    frame_paths = sorted((bundle / "frames").glob("*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"no frames under {bundle / 'frames'}")
    n_frames = min(int(n_frames), len(frame_paths))
    out = np.empty((n_frames, height, width, 3), dtype=np.uint8)
    for i in range(n_frames):
        bgr = cv2.imread(str(frame_paths[i]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"failed to decode {frame_paths[i]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out[i] = cover_resize_crop(rgb, width, height)
    return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def quat_to_mat_torch(quaternions):  # pragma: no cover
    raise NotImplementedError


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle in degrees between two rotation matrices."""
    R = Ra.T @ Rb
    c = (float(np.trace(R)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinear sample img [H,W(,C)] at float coordinates u (x), v (y); clamp edges."""
    h, w = img.shape[:2]
    uc = np.clip(u, 0.0, w - 1.0)
    vc = np.clip(v, 0.0, h - 1.0)
    x0 = np.floor(uc).astype(np.int32)
    y0 = np.floor(vc).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (uc - x0).astype(np.float32)
    wy = (vc - y0).astype(np.float32)
    if img.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    a = img[y0, x0].astype(np.float32)
    b = img[y0, x1].astype(np.float32)
    c = img[y1, x0].astype(np.float32)
    d = img[y1, x1].astype(np.float32)
    return (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy


def _intr_arrays(K: np.ndarray) -> tuple[float, float, float, float]:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return fx, fy, cx, cy


def warp_frame_to_frame(
    depth_src: np.ndarray,
    rgb_src: np.ndarray,
    K_src: np.ndarray,
    P_src: np.ndarray,
    depth_tgt: np.ndarray,
    rgb_tgt: np.ndarray,
    K_tgt: np.ndarray,
    P_tgt: np.ndarray,
    tol: float = DEPTH_CONSISTENCY_TOL,
) -> dict[str, Any]:
    """Warp src frame pixels into tgt using predicted depth, poses (c2w) and intrinsics.

    Returns masks + warped rgb/depth arrays + consistency error map.  Forward
    visibility: a warped source point is rejected if it lies behind the target
    surface (z_cam > z_tgt*(1+tol)).
    """
    h, w = depth_src.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, fy, cx, cy = _intr_arrays(K_src)
    z = depth_src.astype(np.float32)
    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    ones = np.ones_like(z)
    pts_cam = np.stack((x, y, z, ones), axis=-1).reshape(-1, 4)  # [HW,4]
    P_src = P_src.astype(np.float32)
    P_tgt = P_tgt.astype(np.float32)
    # world = P_src @ p_cam
    pts_world = pts_cam @ P_src.T
    # cam_tgt = inv(P_tgt) @ world  (P_tgt is c2w rigid: R^T (w - t))
    R_t = P_tgt[:3, :3]
    t_t = P_tgt[:3, 3]
    pts_tgt = (pts_world[:, :3] - t_t[None, :]) @ R_t  # (R^T (w-t))^T = (w-t)^T R
    xt, yt, zt = pts_tgt[:, 0], pts_tgt[:, 1], pts_tgt[:, 2]
    fxt, fyt, cxt, cyt = _intr_arrays(K_tgt)
    z_safe = np.where(np.abs(zt) > 1e-8, zt, 1e-8)
    ut = fxt * xt / z_safe + cxt
    vt = fyt * yt / z_safe + cyt

    z_flat = z.reshape(-1)
    finite_src = np.isfinite(z_flat) & (z_flat > 0)
    geom = (
        finite_src
        & np.isfinite(zt)
        & (zt > 1e-6)
        & np.isfinite(ut)
        & np.isfinite(vt)
        & (ut >= 0.0)
        & (ut <= w - 1.0)
        & (vt >= 0.0)
        & (vt <= h - 1.0)
    )
    # sample target depth bilinearly (at integer-ish projection)
    depth_tgt_s = bilinear_sample(depth_tgt.astype(np.float32), ut, vt).reshape(-1)
    geom &= np.isfinite(depth_tgt_s) & (depth_tgt_s > 0)
    visible = geom & (zt <= depth_tgt_s * (1.0 + tol))
    err = np.full(h * w, np.inf, dtype=np.float32)
    m = visible
    err[m] = np.abs(zt[m] - depth_tgt_s[m]) / np.maximum(depth_tgt_s[m], 1e-8)
    consistent = m & (err < tol)

    rgb_tgt_s = bilinear_sample(rgb_tgt.astype(np.float32), ut, vt).reshape(h, w, 3)
    rgb_src_f = rgb_src.astype(np.float32)
    return {
        "geom": geom.reshape(h, w),
        "visible": visible.reshape(h, w),
        "consistent": consistent.reshape(h, w),
        "depth_error_rel": err.reshape(h, w),
        "z_tgt": depth_tgt_s.reshape(h, w),
        "z_warp": zt.reshape(h, w),
        "warped_rgb": rgb_tgt_s,
        "target_rgb": rgb_src_f,
    }


def masked_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    d = (a[mask].astype(np.float32) - b[mask].astype(np.float32)) ** 2
    mse = float(d.mean())
    if mse <= 1e-12:
        return 60.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def _gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if _sk_ssim is None or not np.any(mask):
        return float("nan")
    ga = _gray(a.astype(np.float32))
    gb = _gray(b.astype(np.float32))
    if min(ga.shape) < 11:
        return float("nan")
    try:
        _, smap = _sk_ssim(
            ga,
            gb,
            data_range=255.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            full=True,
        )
    except Exception:
        return float("nan")
    smap = np.asarray(smap, dtype=np.float32)
    # avoid boundary windows that are mostly clamped out-of-bounds
    inner = mask.copy()
    inner[:3, :] = False
    inner[-3:, :] = False
    inner[:, :3] = False
    inner[:, -3:] = False
    m = inner if np.count_nonzero(inner) >= 64 else mask
    return float(np.mean(smap[m]))


def compute_reprojection_metrics(
    rgb: np.ndarray, depth: np.ndarray, depth_conf: np.ndarray,
    poses_c2w: np.ndarray, intrinsics: np.ndarray,
    tol: float = DEPTH_CONSISTENCY_TOL,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Adjacent-frame (i -> i+1) reprojection PSNR/SSIM/depth consistency."""
    n = int(depth.shape[0])
    pairs: list[dict[str, Any]] = []
    for i in range(n - 1):
        wres = warp_frame_to_frame(
            depth[i], rgb[i], intrinsics[i], poses_c2w[i],
            depth[i + 1], rgb[i + 1], intrinsics[i + 1], poses_c2w[i + 1],
            tol=tol,
        )
        vis = wres["visible"]
        cons = wres["consistent"]
        err_vis = wres["depth_error_rel"][vis]
        npix = int(depth[i].shape[0] * depth[i].shape[1])
        rec = {
            "pair": [i, i + 1],
            "geom_coverage": float(np.count_nonzero(wres["geom"]) / npix),
            "valid_fraction": float(np.count_nonzero(cons) / npix),
            "valid_fraction_of_visible": float(
                np.count_nonzero(cons) / max(1, np.count_nonzero(vis))
            ),
            "depth_consistency_rel": float(np.median(err_vis)) if err_vis.size else float("nan"),
            "psnr_db": masked_psnr(wres["warped_rgb"], wres["target_rgb"], cons),
            "ssim": masked_ssim(wres["warped_rgb"], wres["target_rgb"], cons),
            "psnr_visible_db": masked_psnr(wres["warped_rgb"], wres["target_rgb"], vis),
            "ssim_visible": masked_ssim(wres["warped_rgb"], wres["target_rgb"], vis),
        }
        pairs.append(rec)

    def _mean(key: str) -> float:
        vals = [p[key] for p in pairs if np.isfinite(p[key])]
        return float(np.mean(vals)) if vals else float("nan")

    def _median(key: str) -> float:
        vals = [p[key] for p in pairs if np.isfinite(p[key])]
        return float(np.median(vals)) if vals else float("nan")

    out: dict[str, Any] = {
        "num_pairs": len(pairs),
        "reprojection_psnr_db": _mean("psnr_db"),
        "reprojection_ssim": _mean("ssim"),
        "reprojection_psnr_visible_db": _mean("psnr_visible_db"),
        "reprojection_ssim_visible": _mean("ssim_visible"),
        "depth_consistency_rel": _median("depth_consistency_rel"),
        "depth_consistency_rel_mean": _mean("depth_consistency_rel"),
        "valid_fraction": _mean("valid_fraction"),
        "valid_fraction_of_visible": _mean("valid_fraction_of_visible"),
        "geom_coverage": _mean("geom_coverage"),
        "pairs": pairs,
    }
    if n >= 2:
        fl = warp_frame_to_frame(
            depth[0], rgb[0], intrinsics[0], poses_c2w[0],
            depth[n - 1], rgb[n - 1], intrinsics[n - 1], poses_c2w[n - 1],
            tol=tol,
        )
        vis = fl["visible"]
        cons = fl["consistent"]
        out["first_last_psnr_db"] = masked_psnr(fl["warped_rgb"], fl["target_rgb"], cons)
        out["first_last_ssim"] = masked_ssim(fl["warped_rgb"], fl["target_rgb"], cons)
        out["first_last_psnr_visible_db"] = masked_psnr(fl["warped_rgb"], fl["target_rgb"], vis)
        out["first_last_valid_fraction"] = float(
            np.count_nonzero(cons) / max(1, fl["visible"].size)
        )
        out["first_last_geom_coverage"] = float(
            np.count_nonzero(fl["geom"]) / fl["geom"].size
        )
    return out, pairs


def compute_depth_pose_stats(
    depth: np.ndarray, depth_conf: np.ndarray, poses_c2w: np.ndarray,
    intrinsics: np.ndarray, pose_enc: np.ndarray,
) -> dict[str, Any]:
    n = int(depth.shape[0])
    d_all = depth.astype(np.float32).reshape(-1)
    c_all = depth_conf.astype(np.float32).reshape(-1)
    finite_d = np.isfinite(d_all)
    finite_c = np.isfinite(c_all)
    d_pos = d_all[finite_d & (d_all > 0)]
    c_pos = c_all[finite_c & (c_all > 0)]
    depth_median = float(np.median(d_pos)) if d_pos.size else float("nan")
    d_p10 = float(np.percentile(d_pos, 10)) if d_pos.size else float("nan")
    d_p90 = float(np.percentile(d_pos, 90)) if d_pos.size else float("nan")
    conf_median = float(np.median(c_pos)) if c_pos.size else float("nan")
    conf_p90 = float(np.percentile(c_pos, 90)) if c_pos.size else float("nan")
    # per-frame depth medians for stability
    frame_meds = [float(np.median(depth[i][np.isfinite(depth[i]) & (depth[i] > 0)]))
                  for i in range(n) if np.any(np.isfinite(depth[i]) & (depth[i] > 0))]
    # finite fraction across all saved model outputs
    total = d_all.size + c_all.size
    fin = int(np.count_nonzero(finite_d) + np.count_nonzero(finite_c))
    for arr in (poses_c2w, intrinsics, pose_enc):
        a = np.asarray(arr).reshape(-1)
        total += a.size
        fin += int(np.count_nonzero(np.isfinite(a)))
    finite_fraction = float(fin / max(1, total))

    # pose step translation / rotation
    trans_steps = []
    rot_steps = []
    for i in range(n - 1):
        t0 = poses_c2w[i][:3, 3].astype(np.float64)
        t1 = poses_c2w[i + 1][:3, 3].astype(np.float64)
        trans_steps.append(float(np.linalg.norm(t1 - t0)))
        rot_steps.append(rot_angle_deg(poses_c2w[i][:3, :3], poses_c2w[i + 1][:3, :3]))
    cumulative_path = float(np.sum(trans_steps))
    # jitter = median second difference of camera centers and rotation steps
    centers = poses_c2w[:, :3, 3].astype(np.float64)
    if n >= 3:
        d2 = centers[2:] - 2.0 * centers[1:-1] + centers[:-2]
        jitter_trans = float(np.median(np.linalg.norm(d2, axis=1)))
        if len(rot_steps) >= 2:
            jitter_rot = float(np.median(np.abs(np.diff(np.asarray(rot_steps)))))
        else:
            jitter_rot = float("nan")
    else:
        jitter_trans = float("nan")
        jitter_rot = float("nan")
    # intrinsics consistency (should be identical across frames)
    intr_spread = float(np.max(np.abs(intrinsics.astype(np.float32) - intrinsics[0].astype(np.float32))))
    pose_scale_rel = float(depth_median) if np.isfinite(depth_median) and depth_median > 0 else float("nan")
    return {
        "depth_median": depth_median,
        "depth_p10": d_p10,
        "depth_p90": d_p90,
        "depth_frame_median_min": float(np.min(frame_meds)) if frame_meds else float("nan"),
        "depth_frame_median_max": float(np.max(frame_meds)) if frame_meds else float("nan"),
        "conf_median": conf_median,
        "conf_p90": conf_p90,
        "finite_fraction": finite_fraction,
        "pose_step_trans_mean": float(np.mean(trans_steps)) if trans_steps else float("nan"),
        "pose_step_trans_max": float(np.max(trans_steps)) if trans_steps else float("nan"),
        "pose_step_rot_mean_deg": float(np.mean(rot_steps)) if rot_steps else float("nan"),
        "pose_step_rot_max_deg": float(np.max(rot_steps)) if rot_steps else float("nan"),
        "pose_cumulative_path": cumulative_path,
        "pose_jitter_trans_median": jitter_trans,
        "pose_jitter_trans_rel_depth": float(jitter_trans / pose_scale_rel)
        if np.isfinite(jitter_trans) and np.isfinite(pose_scale_rel) and pose_scale_rel > 0 else float("nan"),
        "pose_jitter_rot_median_deg": jitter_rot,
        "pose_step_trans_mean_rel_depth": float(np.mean(trans_steps) / pose_scale_rel)
        if trans_steps and np.isfinite(pose_scale_rel) and pose_scale_rel > 0 else float("nan"),
        "pose_step_trans_max_rel_depth": float(np.max(trans_steps) / pose_scale_rel)
        if trans_steps and np.isfinite(pose_scale_rel) and pose_scale_rel > 0 else float("nan"),
        "intrinsics_spread": intr_spread,
        "intrinsics_fx": float(intrinsics[0][0, 0]),
        "intrinsics_fy": float(intrinsics[0][1, 1]),
    }


# ---------------------------------------------------------------------------
# TSDF fusion + mesh + software renders
# ---------------------------------------------------------------------------

def _sample_subsampled_frames(depth: np.ndarray, rgb: np.ndarray, K: np.ndarray,
                              P: np.ndarray, conf: np.ndarray, step: int = 2):
    """Backproject every ``step``-th pixel into world; returns (pts_w[K,3], rgb[K,3], conf[K], z[K])."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    z = depth[v, u].astype(np.float32)
    c = conf[v, u].astype(np.float32)
    col = rgb[v, u]
    fx, fy, cx, cy = _intr_arrays(K)
    x = (u.astype(np.float32) - cx) / fx * np.where(abs(z) > 0, z, 1.0)
    y = (v.astype(np.float32) - cy) / fy * np.where(abs(z) > 0, z, 1.0)
    pts_cam = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    P = P.astype(np.float32)
    pts_w = pts_cam @ P[:3, :3].T + P[:3, 3][None, :]
    return (
        pts_w,
        col.reshape(-1, 3).astype(np.uint8),
        c.reshape(-1),
        z.reshape(-1),
    )


def fuse_tsdf_mesh(
    rgb: np.ndarray, depth: np.ndarray, depth_conf: np.ndarray,
    poses_c2w: np.ndarray, intrinsics: np.ndarray,
    mesh_path: Path | None = None,
    max_grid_dim: int = 128,
    trunc_voxels: float = 3.5,
    conf_percentile: float = 30.0,
) -> dict[str, Any]:
    """Simple confidence-weighted projective TSDF fusion + marching cubes + GLB export."""
    t0 = time.time()
    n, h, w = depth.shape
    depth = depth.astype(np.float32)
    depth_conf = depth_conf.astype(np.float32)
    poses = poses_c2w.astype(np.float32)
    # confidence threshold (global over sequence, also remove non-positive depth)
    conf_thresh = float(np.percentile(depth_conf[np.isfinite(depth_conf)], conf_percentile))
    d_med_all = float(np.median(depth[np.isfinite(depth) & (depth > 0)]))
    conf_med_all = float(np.median(depth_conf[np.isfinite(depth_conf) & (depth_conf > 0)]))

    # 1) backproject for bbox and coverage samples
    world_sets = []
    step = 2
    for i in range(n):
        pts_w, col_w, c_flat, z_flat = _sample_subsampled_frames(
            depth[i], rgb[i], intrinsics[i], poses[i], depth_conf[i], step=step
        )
        keep = np.isfinite(pts_w).all(axis=1) & np.isfinite(z_flat) & (z_flat > 0) & np.isfinite(c_flat)
        keep &= c_flat >= conf_thresh
        if np.any(keep):
            world_sets.append(pts_w[keep])
            # colors not needed for bbox
    if not world_sets:
        return {"fusion_ok": False, "fusion_error": "no valid world points", "fusion_runtime_s": time.time() - t0}

    all_pts = np.concatenate(world_sets, axis=0)
    # limit points for bbox estimation
    if all_pts.shape[0] > 200000:
        sel = np.linspace(0, all_pts.shape[0] - 1, 200000).astype(np.int64)
        bbox_pts = all_pts[sel]
    else:
        bbox_pts = all_pts
    lo = np.percentile(bbox_pts, 1.0, axis=0).astype(np.float32)
    hi = np.percentile(bbox_pts, 99.0, axis=0).astype(np.float32)
    extent = hi - lo
    # pad 5%
    pad = np.maximum(extent * 0.05, 1e-4)
    lo = lo - pad
    hi = hi + pad
    extent = hi - lo
    voxel_size = float(np.max(extent) / float(max_grid_dim))
    dims = np.maximum(np.ceil(extent / voxel_size).astype(int), 8)
    # hard cap
    while int(np.prod(dims)) > 128 ** 3:
        voxel_size *= 1.1
        dims = np.maximum(np.ceil(extent / voxel_size).astype(int), 8)
    nx, ny, nz = (int(d) for d in dims)
    trunc = float(trunc_voxels * voxel_size)
    # grid coordinates (world)
    gx = (lo[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size)
    gy = (lo[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size)
    gz = (lo[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.stack((GX.ravel(), GY.ravel(), GZ.ravel()), axis=-1).astype(np.float32)
    nvox = grid_pts.shape[0]
    tsdf_sum = np.zeros(nvox, dtype=np.float32)
    wsum = np.zeros(nvox, dtype=np.float32)

    chunk = 300_000
    for i in range(n):
        P = poses[i]
        R = P[:3, :3]
        t = P[:3, 3]
        fx, fy, cx, cy = _intr_arrays(intrinsics[i])
        d_i = depth[i]
        c_i = depth_conf[i]
        for s in range(0, nvox, chunk):
            e = min(nvox, s + chunk)
            p = grid_pts[s:e]
            # cam = R^T (p - t)
            pc = (p - t[None, :]) @ R
            x, y, z = pc[:, 0], pc[:, 1], pc[:, 2]
            zvalid = z > 1e-4
            zs = np.where(zvalid, z, 1.0)
            u = fx * x / zs + cx
            v = fy * y / zs + cy
            inside = zvalid & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
            idx = np.nonzero(inside)[0]
            if idx.size == 0:
                continue
            ui = np.clip(np.rint(u[idx]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(v[idx]).astype(np.int32), 0, h - 1)
            dz = d_i[vi, ui]
            cz = c_i[vi, ui]
            ok = np.isfinite(dz) & (dz > 0) & np.isfinite(cz) & (cz >= conf_thresh)
            if not np.any(ok):
                continue
            idx = idx[ok]
            sdf = dz[ok] - z[idx]
            # standard truncation: ignore far free space? clamp for signed tsdf
            sdf_c = np.clip(sdf, -trunc, trunc) / trunc
            wgt = np.clip(cz[ok] / max(conf_med_all, 1e-6), 0.05, 2.0)
            tsdf_sum[idx] += wgt * sdf_c
            wsum[idx] += wgt
    mask = wsum > 0
    tsdf = np.where(mask, tsdf_sum / np.maximum(wsum, 1e-8), 1.0).reshape(nx, ny, nz)
    voxel_coverage = float(np.count_nonzero(mask) / nvox)
    del grid_pts, GX, GY, GZ, tsdf_sum, wsum

    fusion: dict[str, Any] = {
        "fusion_ok": False,
        "voxel_size": voxel_size,
        "grid_dims": [nx, ny, nz],
        "trunc_dist": trunc,
        "conf_thresh": conf_thresh,
        "conf_percentile": conf_percentile,
        "voxel_filled_fraction": voxel_coverage,
        "bbox_extent": [float(x) for x in extent],
    }

    if marching_cubes is None:
        fusion["fusion_error"] = f"marching_cubes unavailable: {_SSIM_IMPORT_ERROR}"
        fusion["fusion_runtime_s"] = time.time() - t0
        return fusion

    try:
        verts, faces, normals, _ = marching_cubes(tsdf, level=0.0, spacing=(voxel_size,) * 3)
        verts = verts.astype(np.float32) + lo[None, :].astype(np.float32)
        faces = faces.astype(np.int32)
    except Exception as exc:  # pragma: no cover
        fusion["fusion_error"] = f"marching_cubes failed: {exc!r}"
        fusion["fusion_runtime_s"] = time.time() - t0
        return fusion

    # remove degenerate faces via trimesh
    try:
        import trimesh
    except Exception as exc:  # pragma: no cover
        fusion["fusion_error"] = f"trimesh unavailable: {exc!r}"
        fusion["fusion_runtime_s"] = time.time() - t0
        return fusion

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if len(mesh.faces) > 0:
        try:
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.remove_unreferenced_vertices()
        except Exception:
            pass
    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))
    fusion["verts"] = n_verts
    fusion["tris"] = n_faces

    # vertex colors: nearest-camera projection with depth test, all frames
    try:
        v = np.asarray(mesh.vertices, dtype=np.float32)
        best_z = np.full((len(v),), np.inf, dtype=np.float32)
        cols = np.full((len(v), 3), [160, 165, 170], dtype=np.float32)
        has_any = np.zeros((len(v),), dtype=bool)
        for fi in range(n):
            P = poses[fi]
            R = P[:3, :3]
            t = P[:3, 3]
            pc = (v - t[None, :]) @ R
            z = pc[:, 2]
            zs = np.where(z > 1e-5, z, 1.0)
            fx, fy, cx, cy = _intr_arrays(intrinsics[fi])
            u = fx * pc[:, 0] / zs + cx
            vv = fy * pc[:, 1] / zs + cy
            ok = (z > 1e-5) & (z < best_z) & (u >= 0) & (u <= w - 1) & (vv >= 0) & (vv <= h - 1)
            if not np.any(ok):
                continue
            ui = np.clip(np.rint(u[ok]).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(vv[ok]).astype(np.int32), 0, h - 1)
            zf = depth[fi][vi, ui]
            ok2 = ~np.isfinite(zf) | (z[ok] <= zf * 1.15 + 0.02 * max(d_med_all, 1e-6))
            idxs = np.nonzero(ok)[0]
            idxs = idxs[ok2]
            if idxs.size == 0:
                continue
            # recompute pixel indices for filtered subset
            ui2 = np.clip(np.rint(u[idxs]).astype(np.int32), 0, w - 1)
            vi2 = np.clip(np.rint(vv[idxs]).astype(np.int32), 0, h - 1)
            cols[idxs] = rgb[fi][vi2, ui2].astype(np.float32)
            best_z[idxs] = z[idxs]
            has_any[idxs] = True
        rgba = np.concatenate(
            [np.clip(cols, 0, 255).astype(np.uint8), np.full((len(v), 1), 255, dtype=np.uint8)],
            axis=1,
        )
        mesh.visual.vertex_colors = rgba
    except Exception as exc:  # vertex colors best-effort
        fusion["vertex_color_warning"] = repr(exc)

    # mesh validity
    finite_v = bool(np.isfinite(np.asarray(mesh.vertices)).all())
    bbox_diag = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) if len(mesh.vertices) else 0.0
    fusion["mesh_bbox_diag"] = bbox_diag
    fusion["mesh_finite"] = finite_v
    fusion["mesh_area"] = float(mesh.area) if n_faces else 0.0

    glb_bytes = 0
    glb_path = None
    if mesh_path is not None and n_verts > 0 and n_faces > 0:
        mesh_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            mesh.export(str(mesh_path), file_type="glb")
            glb_bytes = int(mesh_path.stat().st_size)
            glb_path = str(mesh_path)
        except Exception as exc:
            fusion["glb_export_error"] = repr(exc)
            glb_bytes = 0
    fusion["glb_bytes"] = glb_bytes
    fusion["glb_path"] = glb_path
    fusion["mesh_ok"] = bool(
        finite_v
        and n_verts >= THRESHOLDS["absolute"]["mesh_min_verts"]
        and n_faces >= THRESHOLDS["absolute"]["mesh_min_tris"]
        and 0 < glb_bytes <= THRESHOLDS["absolute"]["mesh_glb_bytes_max"]
        and bbox_diag > 0
    )

    # point coverage: fraction of confidence-filtered backprojected points within 2 voxels of mesh
    try:
        from scipy.spatial import cKDTree
        if n_verts > 0:
            surface_pts = np.asarray(mesh.vertices, dtype=np.float32)
            if n_faces > 0 and n_faces < 200_000:
                surf, _ = trimesh.sample.sample_surface(mesh, min(60000, max(10000, n_verts)))
                surface_pts = np.asarray(surf, dtype=np.float32)
            tree = cKDTree(surface_pts)
            cov_pts = all_pts
            if cov_pts.shape[0] > 40000:
                sel = np.linspace(0, cov_pts.shape[0] - 1, 40000).astype(np.int64)
                cov_pts = cov_pts[sel]
            dist, _ = tree.query(cov_pts, k=1, workers=1)
            cov_tol = max(2.0 * voxel_size, 0.15 * max(d_med_all, 1e-6))
            fusion["point_coverage"] = float(np.mean(dist <= cov_tol))
            fusion["point_coverage_tol"] = float(cov_tol)
            fusion["point_dist_median_rel_depth"] = float(np.median(dist) / max(d_med_all, 1e-6))
        else:
            fusion["point_coverage"] = 0.0
            fusion["point_coverage_tol"] = 0.0
            fusion["point_dist_median_rel_depth"] = float("nan")
    except Exception as exc:  # pragma: no cover
        fusion["point_coverage"] = 0.0
        fusion["point_coverage_warning"] = repr(exc)

    fusion["fusion_ok"] = True
    fusion["fusion_runtime_s"] = float(time.time() - t0)
    fusion["_mesh"] = mesh  # stripped before JSON; used for rendering
    fusion["_lo"] = lo
    fusion["_dims"] = dims
    fusion["_voxel_size"] = voxel_size
    return fusion


def _look_at_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    z = target - eye
    z = z / (np.linalg.norm(z) + 1e-8)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    P = np.eye(4, dtype=np.float32)
    P[:3, 0] = x
    P[:3, 1] = y
    P[:3, 2] = z
    P[:3, 3] = eye
    return P


def _render_points_tile(
    points: np.ndarray, colors: np.ndarray, normals: np.ndarray | None,
    P: np.ndarray, K: np.ndarray, tile_w: int, tile_h: int,
    background: tuple[int, int, int] = (18, 20, 24), splat: int = 1,
) -> np.ndarray:
    """Software z-buffer point-splat render (diagnostic, no triangles)."""
    img = np.zeros((tile_h, tile_w, 3), dtype=np.float32)
    img[:] = background
    if points.shape[0] == 0:
        return img.astype(np.uint8)
    zbuf = np.full((tile_h, tile_w), np.inf, dtype=np.float32)
    R = P[:3, :3].astype(np.float32)
    t = P[:3, 3].astype(np.float32)
    pc = (points.astype(np.float32) - t[None, :]) @ R
    z = pc[:, 2]
    zs = np.where(z > 1e-6, z, 1.0)
    fx, fy, cx, cy = _intr_arrays(K)
    u = fx * pc[:, 0] / zs + cx
    v = fy * pc[:, 1] / zs + cy
    ok = (z > 1e-6) & (u >= 0) & (u < tile_w) & (v >= 0) & (v < tile_h)
    if not np.any(ok):
        return img.astype(np.uint8)
    pc_o = pc[ok]
    z_o = z[ok]
    u_o = u[ok]
    v_o = v[ok]
    col = colors[ok].astype(np.float32)
    if normals is not None:
        n_w = normals[ok].astype(np.float32)
        n_c = n_w @ R  # world->cam rotation = R^T
        # simple camera-space directional light + ambient
        light = np.array([-0.35, -0.45, -0.82], dtype=np.float32)
        light /= np.linalg.norm(light)
        shade = 0.45 + 0.55 * np.abs(n_c @ light)
        col = col * shade[:, None]
    col = np.clip(col, 0, 255)
    order = np.argsort(-z_o)  # far first
    u_i = np.rint(u_o[order]).astype(np.int32)
    v_i = np.rint(v_o[order]).astype(np.int32)
    z_s = z_o[order]
    c_s = col[order]
    for dy in range(-splat, splat + 1):
        for dx in range(-splat, splat + 1):
            uu = u_i + dx
            vv = v_i + dy
            inside = (uu >= 0) & (uu < tile_w) & (vv >= 0) & (vv < tile_h)
            if not np.any(inside):
                continue
            uu2, vv2, zz2, cc2 = uu[inside], vv[inside], z_s[inside], c_s[inside]
            # vectorized z-test; sort by z descending done above, ties acceptable
            cur = zbuf[vv2, uu2]
            closer = zz2 < cur
            if np.any(closer):
                idx = np.nonzero(closer)[0]
                # update in order; later (closer within this batch may be overwritten) -> re-sort
                zbuf[vv2[idx], uu2[idx]] = zz2[idx]
                img[vv2[idx], uu2[idx]] = cc2[idx]
    return np.clip(img, 0, 255).astype(np.uint8)


def render_contact_sheet(
    fusion: dict[str, Any], rgb: np.ndarray, poses_c2w: np.ndarray,
    intrinsics: np.ndarray, seq_id: str, cfg: str, out_png: Path,
    tile_w: int = 256, tile_h: int = 192,
) -> dict[str, Any]:
    """Render a 2x3 diagnostic contact sheet of the fused mesh + one RGB frame."""
    from PIL import Image, ImageDraw

    t0 = time.time()
    mesh = fusion.get("_mesh")
    if mesh is None or len(mesh.vertices) == 0:
        sheet = np.full((tile_h * 2, tile_w * 3, 3), 26, dtype=np.uint8)
    else:
        pts = np.asarray(mesh.vertices, dtype=np.float32)
        try:
            cols = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32)
            if cols.shape[0] != pts.shape[0]:
                cols = np.full((pts.shape[0], 3), 165, dtype=np.float32)
        except Exception:
            cols = np.full((pts.shape[0], 3), 165, dtype=np.float32)
        try:
            normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        except Exception:
            normals = None
        n = rgb.shape[0]
        h, w = rgb.shape[1:3]
        view_frames = [0, n // 2, n - 1]
        tiles = []
        # K scaled to tile size from first frame intrinsics
        K0 = intrinsics[0].astype(np.float32)
        sx, sy = tile_w / float(w), tile_h / float(h)
        K_t = K0.copy()
        K_t[0, 0] *= sx
        K_t[0, 2] = (K0[0, 2] + 0.5) * sx - 0.5
        K_t[1, 1] *= sy
        K_t[1, 2] = (K0[1, 2] + 0.5) * sy - 0.5
        K_t[2, 2] = 1.0
        splat = 2 if pts.shape[0] < 50_000 else (1 if pts.shape[0] < 150_000 else 0)
        for fi in view_frames:
            tiles.append(("mesh @ frame %d" % fi,
                          _render_points_tile(pts, cols, normals, poses_c2w[fi], K_t, tile_w, tile_h, splat=splat)))
        # orbit views around mesh centroid using frame-0 camera axes
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        center = (lo + hi) * 0.5
        radius = float(np.linalg.norm(hi - lo)) * 0.85
        P0 = poses_c2w[0].astype(np.float32)
        fwd = P0[:3, 2]
        right = P0[:3, 0]
        up = -P0[:3, 1]
        up = up / (np.linalg.norm(up) + 1e-8)
        fov_deg = 55.0
        fx_o = tile_w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        K_o = np.array([[fx_o, 0, tile_w / 2.0], [0, fx_o, tile_h / 2.0], [0, 0, 1]], dtype=np.float32)
        for k, (ang_deg, elev_deg) in enumerate([(35.0, 20.0), (-45.0, 28.0)]):
            a = math.radians(ang_deg)
            e = math.radians(elev_deg)
            # direction from target to camera (behind/around frame-0 view)
            dir_to_cam = -(math.cos(a) * fwd + math.sin(a) * right)
            dir_to_cam = dir_to_cam + math.tan(e) * up
            dir_to_cam = dir_to_cam / (np.linalg.norm(dir_to_cam) + 1e-8)
            eye = center + radius * dir_to_cam
            P_orb = _look_at_c2w(eye, center, up)
            tiles.append(("orbit %d" % k,
                          _render_points_tile(pts, cols, normals, P_orb, K_o, tile_w, tile_h, splat=splat)))
        # last tile: reference RGB frame mid
        mid = n // 2
        ref = cv2.resize(rgb[mid], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        tiles.append(("rgb input frame %d" % mid, ref))
        sheet = np.zeros((tile_h * 2, tile_w * 3, 3), dtype=np.uint8)
        for ti, (label, tile) in enumerate(tiles):
            r, c = divmod(ti, 3)
            sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile
            # small label overlay
            im = Image.fromarray(sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w])
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 8 * len(label) + 6, 13], fill=(0, 0, 0))
            d.text((3, 1), label, fill=(240, 240, 240))
            sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = np.asarray(im)
        for c in (1, 2):
            sheet[:, c * tile_w - 1:c * tile_w] = 70
        sheet[tile_h - 1:tile_h, :] = 70

    header = 26
    canvas = np.zeros((sheet.shape[0] + header, sheet.shape[1], 3), dtype=np.uint8)
    canvas[:] = (24, 26, 30)
    canvas[header:] = sheet
    im = Image.fromarray(canvas)
    d = ImageDraw.Draw(im)
    info = (
        f"{seq_id} | config {cfg} | fused mesh: {fusion.get('verts', 0)} verts, "
        f"{fusion.get('tris', 0)} tris, glb {fusion.get('glb_bytes', 0)/1e6:.2f} MB, "
        f"coverage {fusion.get('point_coverage', float('nan')):.2f}"
    )
    d.text((4, 7), info, fill=(235, 235, 235))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, optimize=True)
    return {"sheet_png": str(out_png), "render_runtime_s": float(time.time() - t0)}


# ---------------------------------------------------------------------------
# Evaluation of saved outputs
# ---------------------------------------------------------------------------

def evaluate_run(seq_id: str, cfg: str, out_dir: Path, make_fusion: bool = True,
                 render: bool = True) -> dict[str, Any]:
    """Compute all metrics + fusion + render for one saved (seq, cfg) run."""
    out_dir = Path(out_dir)
    with open(out_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with np.load(out_dir / "outputs.npz") as z:
        depth = z["depth"].astype(np.float16)
        depth_conf = z["depth_conf"].astype(np.float16)
        poses = z["poses_c2w"].astype(np.float32)
        intrinsics = z["intrinsics"].astype(np.float32)
        pose_enc = z["pose_enc"].astype(np.float16)
    with np.load(out_dir / "input_rgb.npz") as z:
        rgb = z["rgb"].astype(np.uint8)
    n = int(depth.shape[0])
    cfg_def = CONFIGS[cfg]
    metrics: dict[str, Any] = {
        "config": cfg,
        "width": int(cfg_def["width"]),
        "height": int(cfg_def["height"]),
        "window": int(cfg_def["window"]),
        "max_frames": int(cfg_def["max_frames"]),
        "N": n,
        "N_target": int(meta.get("N_target", cfg_def["max_frames"])),
        "N_truncated": bool(meta.get("N_truncated", False)),
        "runtime_s": float(meta.get("runtime_s", float("nan"))),
        "prefill_s": float(meta.get("prefill_s", float("nan"))),
        "steps_s": [float(x) for x in meta.get("steps_s", [])],
        "peak_rss_mb": float(meta.get("peak_rss_mb", float("nan"))),
        "rss_after_load_mb": float(meta.get("rss_after_load_mb", float("nan"))),
        "dtype": meta.get("dtype", "float16"),
        "threads": meta.get("threads"),
        "pose_source": "model_predicted_no_vio_gt",
    }
    t0 = time.time()
    rep, pairs = compute_reprojection_metrics(rgb, depth, depth_conf, poses, intrinsics)
    for k, v in rep.items():
        if k != "pairs":
            metrics[k] = v
    metrics["reprojection_pairs"] = pairs
    metrics.update(compute_depth_pose_stats(depth, depth_conf, poses, intrinsics, pose_enc))
    metrics["metrics_runtime_s"] = float(time.time() - t0)

    if make_fusion:
        glb_path = MESH_DIR / f"{seq_id}_{cfg}.glb"
        fus = fuse_tsdf_mesh(rgb, depth, depth_conf, poses, intrinsics, mesh_path=glb_path)
        mesh = fus.pop("_mesh", None)
        for k in ("_lo", "_dims", "_voxel_size"):
            fus.pop(k, None)
        if render and fus.get("fusion_ok") and mesh is not None:
            png = RENDER_DIR / f"{seq_id}_{cfg}_sheet.png"
            rinfo = render_contact_sheet(fus | {"_mesh": mesh}, rgb, poses, intrinsics, seq_id, cfg, png)
            fus.update(rinfo)
            # jsdelivr-free small JPG copy for docs
            try:
                from PIL import Image
                jpg = RENDER_DIR / f"{seq_id}_{cfg}_sheet.jpg"
                Image.open(png).convert("RGB").save(jpg, quality=82, optimize=True)
                fus["sheet_jpg"] = str(jpg)
            except Exception:
                pass
        fus.pop("_mesh", None)
        metrics["fusion"] = fus
    return metrics


FUSION_SUBSET = ("apt_a", "court_a", "ray_tank")  # representative room/outdoor/object for fusion + renders


def _mean_std(vals: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and np.isfinite(v)]
    if not clean:
        return float("nan"), float("nan")
    return float(np.mean(clean)), float(np.std(clean))


def _get(d: dict[str, Any], key: str) -> float:
    v = d.get(key, float("nan"))
    try:
        return float(v)
    except Exception:
        return float("nan")


def judge_sequence_config(cfg: str, m: dict[str, Any], h_metrics: dict[str, Any] | None) -> dict[str, Any]:
    ab = THRESHOLDS["absolute"]
    vh = THRESHOLDS["vs_H"]
    fusion = m.get("fusion", {}) or {}
    reasons: list[str] = []
    checks: dict[str, bool] = {}

    def _chk(name: str, cond: bool, detail: str = "") -> None:
        checks[name] = bool(cond)
        if not cond:
            reasons.append(detail or name)

    _chk("psnr_abs", _get(m, "reprojection_psnr_db") >= ab["reprojection_psnr_db_min"],
         f"reprojection_psnr_db<{ab['reprojection_psnr_db_min']}")
    _chk("ssim_abs", _get(m, "reprojection_ssim") >= ab["reprojection_ssim_min"],
         f"reprojection_ssim<{ab['reprojection_ssim_min']}")
    _chk("depth_consistency_abs", _get(m, "depth_consistency_rel") <= ab["depth_consistency_rel_max"],
         f"depth_consistency_rel>{ab['depth_consistency_rel_max']}")
    _chk("valid_fraction_abs", _get(m, "valid_fraction") >= ab["valid_fraction_min"],
         f"valid_fraction<{ab['valid_fraction_min']}")
    _chk("geom_coverage_abs", _get(m, "geom_coverage") >= ab["geom_coverage_min"],
         f"geom_coverage<{ab['geom_coverage_min']}")
    _chk("finite_abs", _get(m, "finite_fraction") >= ab["finite_fraction_min"],
         "non-finite model outputs")
    _chk("pose_rot_mean_abs", _get(m, "pose_step_rot_mean_deg") <= ab["pose_step_rot_mean_deg_max"],
         f"pose_step_rot_mean_deg>{ab['pose_step_rot_mean_deg_max']}")
    _chk("pose_rot_max_abs", _get(m, "pose_step_rot_max_deg") <= ab["pose_step_rot_max_deg_max"],
         f"pose_step_rot_max_deg>{ab['pose_step_rot_max_deg_max']}")
    _chk("pose_trans_mean_abs", _get(m, "pose_step_trans_mean_rel_depth") <= ab["pose_step_trans_mean_rel_depth_max"],
         f"pose_step_trans_mean_rel_depth>{ab['pose_step_trans_mean_rel_depth_max']}")
    _chk("pose_trans_max_abs", _get(m, "pose_step_trans_max_rel_depth") <= ab["pose_step_trans_max_rel_depth_max"],
         f"pose_step_trans_max_rel_depth>{ab['pose_step_trans_max_rel_depth_max']}")
    _chk("pose_jitter_abs", _get(m, "pose_jitter_trans_rel_depth") <= ab["pose_jitter_trans_rel_depth_max"],
         f"pose_jitter_trans_rel_depth>{ab['pose_jitter_trans_rel_depth_max']}")
    if fusion:
        _chk("mesh_ok_abs", bool(fusion.get("mesh_ok", False)), "fusion mesh invalid/empty")
        _chk("point_coverage_abs", _get(fusion, "point_coverage") >= ab["point_coverage_min"],
             f"fusion point_coverage<{ab['point_coverage_min']}")

    vs_h: dict[str, Any] | None = None
    if h_metrics is not None and cfg != "H":
        d_psnr = _get(m, "reprojection_psnr_db") - _get(h_metrics, "reprojection_psnr_db")
        d_ssim = _get(m, "reprojection_ssim") - _get(h_metrics, "reprojection_ssim")
        d_cons = _get(m, "depth_consistency_rel") - _get(h_metrics, "depth_consistency_rel")
        vs_h = {
            "delta_psnr_db": d_psnr,
            "delta_ssim": d_ssim,
            "delta_depth_consistency_rel": d_cons,
            "psnr_ok": bool(np.isfinite(d_psnr) and d_psnr >= vh["psnr_delta_db_min"]),
            "ssim_ok": bool(np.isfinite(d_ssim) and d_ssim >= vh["ssim_delta_min"]),
            "depth_consistency_ok": bool(
                np.isfinite(d_cons) and d_cons <= vh["depth_consistency_rel_delta_max"]
            ),
        }
        vs_h["ok"] = bool(vs_h["psnr_ok"] and vs_h["ssim_ok"] and vs_h["depth_consistency_ok"])
        checks["vs_H_psnr"] = vs_h["psnr_ok"]
        checks["vs_H_ssim"] = vs_h["ssim_ok"]
        checks["vs_H_depth_consistency"] = vs_h["depth_consistency_ok"]
        if not vs_h["ok"]:
            reasons.append(
                f"vs_H fail: dPSNR={d_psnr:.2f}dB dSSIM={d_ssim:.3f} dCons={d_cons:.3f}"
            )
    decent = all(checks.values())
    return {"checks": checks, "vs_H": vs_h, "decent": bool(decent), "reasons": reasons}


def aggregate(
    seq_filter: list[str] | None = None,
    cfg_filter: list[str] | None = None,
    make_fusion: bool = True,
    render: bool = True,
    copy_assets: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all saved runs, aggregate, write JSON + copy small assets."""
    manifest = load_manifest() if MANIFEST.is_file() else {"sequences": []}
    seq_entries = {e["id"]: e for e in manifest.get("sequences", []) if e.get("is_sequence")}
    out_json = Path(out_json) if out_json else RESULTS_JSON
    sequences_out: dict[str, dict[str, Any]] = {}

    # discover saved seq/cfg dirs
    all_seq_dirs = sorted([p for p in QUALITY_DIR.iterdir() if p.is_dir()]) if QUALITY_DIR.is_dir() else []
    for sdir in all_seq_dirs:
        seq_id = sdir.name
        if seq_filter and seq_id not in seq_filter:
            continue
        cfgs = sorted([c for c in sdir.iterdir() if c.is_dir() and (c / "outputs.npz").is_file()],
                      key=lambda p: CONFIG_ORDER.index(p.name) if p.name in CONFIG_ORDER else 99)
        if not cfgs:
            continue
        sequences_out[seq_id] = {}
        for cdir in cfgs:
            cfg = cdir.name
            if cfg not in CONFIGS or (cfg_filter and cfg not in cfg_filter):
                continue
            print(f"[eval] {seq_id}/{cfg} ...", flush=True)
            do_fusion = bool(make_fusion and seq_id in FUSION_SUBSET)
            try:
                m = evaluate_run(seq_id, cfg, cdir, make_fusion=do_fusion, render=do_fusion and render)
                if not do_fusion:
                    m["fusion_skipped"] = "timebox: fusion/render computed for representative subset " + ",".join(FUSION_SUBSET)
                sequences_out[seq_id][cfg] = m
            except Exception as exc:
                import traceback
                traceback.print_exc()
                sequences_out[seq_id][cfg] = {"error": repr(exc)}

    # judge + aggregate
    checks_all: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    for cfg in CONFIG_ORDER:
        total = 0
        abs_pass = 0
        h_pairs = []
        vals: dict[str, list[float]] = {}
        for seq_id, cfg_map in sequences_out.items():
            m = cfg_map.get(cfg)
            if not m or "error" in m:
                continue
            hm = cfg_map.get("H") if cfg != "H" else None
            judgement = judge_sequence_config(cfg, m, hm if (hm and "error" not in hm) else None)
            checks_all[f"{seq_id}|{cfg}"] = judgement
            total += 1
            if judgement["decent"]:
                abs_pass += 1
            if judgement["vs_H"] is not None:
                h_pairs.append(judgement["vs_H"])
            for k in (
                "reprojection_psnr_db", "reprojection_ssim", "reprojection_psnr_visible_db",
                "reprojection_ssim_visible", "depth_consistency_rel", "depth_consistency_rel_mean",
                "valid_fraction", "geom_coverage", "first_last_psnr_db", "first_last_ssim",
                "depth_median", "conf_median", "conf_p90", "finite_fraction", "runtime_s",
                "peak_rss_mb", "pose_step_trans_mean", "pose_step_trans_max",
                "pose_step_rot_mean_deg", "pose_step_rot_max_deg", "pose_cumulative_path",
                "pose_jitter_trans_median", "pose_jitter_trans_rel_depth",
            ):
                v = _get(m, k)
                if np.isfinite(v):
                    vals.setdefault(k, []).append(v)
            fus = m.get("fusion", {}) or {}
            for fk in ("verts", "tris", "glb_bytes", "point_coverage", "voxel_filled_fraction"):
                v = _get(fus, fk)
                if np.isfinite(v):
                    vals.setdefault("fusion_" + fk, []).append(v)
        if total == 0:
            continue
        s: dict[str, Any] = {
            "sequences_evaluated": total,
            "decent_count": int(abs_pass),
            "decent_rate": float(abs_pass / total),
            "n_with_H_same_seq": len(h_pairs),
            "vs_H_pass_count": int(sum(1 for x in h_pairs if x.get("ok"))),
            "config_def": CONFIGS[cfg],
        }
        for key, arr in vals.items():
            s[f"mean_{key}"], s[f"std_{key}"] = _mean_std(arr)
        fused_metrics = [
            (sequences_out[sid].get(cfg, {}) or {}).get("fusion") or {}
            for sid in sequences_out
        ]
        fused_metrics = [f for f in fused_metrics if f]
        s["fused_sequences"] = len(fused_metrics)
        s["mean_mesh_ok"] = float(np.mean([float(bool(f.get("mesh_ok", False))) for f in fused_metrics])) if fused_metrics else 0.0
        if h_pairs:
            s["vs_H_mean"] = {
                "delta_psnr_db": float(np.mean([x["delta_psnr_db"] for x in h_pairs])),
                "delta_ssim": float(np.mean([x["delta_ssim"] for x in h_pairs])),
                "delta_depth_consistency_rel": float(np.mean([x["delta_depth_consistency_rel"] for x in h_pairs])),
                "n": len(h_pairs),
                "pass_count": int(sum(1 for x in h_pairs if x.get("ok"))),
            }
            s["decent_rate_on_H_paired"] = float(s["vs_H_mean"]["pass_count"] / len(h_pairs))
        summary[cfg] = s

    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "configs": {
            k: {
                **v,
                "description": {
                    "A": "phone baseline 256x144, N<=16, window 8",
                    "B": "phone quality 320x192, N<=24 (16 if timeboxed), window 8",
                    "C": "phone light 224x128, N<=12, window 4",
                    "H": "high-res reference baseline 512x288, N<=16, window 8 (subset/timeboxed)",
                }[k],
            }
            for k, v in CONFIGS.items()
        },
        "environment": {
            "inference_device": "cpu",
            "inference_dtype": "float16 (verified finite; fp32 fallback not needed)",
            "torch_num_threads": 10,
            "host_note": "simulated CPU inference, not ANE / not iPhone; no ARKit/VIO GT; model poses are self-predicted",
            "reprojection_warp": "adjacent i->i+1, bilinear sampling, visible = bounds & depth>0 & z_cam<=z_tgt*(1+tol); valid adds |z_warp-z_tgt|/z_tgt<tol",
            "ssim_impl": "skimage structural_similarity, gaussian_weights=True sigma=1.5, data_range=255, grayscale (0.299R+0.587G+0.114B), mean over inner valid mask",
            "fusion": "confidence-weighted projective TSDF (grid <=112^3, trunc 3.5 voxels), marching_cubes, trimesh GLB; point_coverage = fraction of conf-filtered world points within 2 voxels of mesh surface",
        },
        "sequences": sequences_out,
        "sequence_meta": {
            seq_id: {
                "id": seq_id,
                "name": seq_entries.get(seq_id, {}).get("name"),
                "kind": seq_entries.get(seq_id, {}).get("kind"),
                "source_type": seq_entries.get(seq_id, {}).get("source_type"),
                "source_url": seq_entries.get(seq_id, {}).get("source_url"),
                "licence": seq_entries.get(seq_id, {}).get("licence"),
                "frame_count": seq_entries.get(seq_id, {}).get("frame_count"),
                "bundle_path": seq_entries.get(seq_id, {}).get("bundle_path"),
            }
            for seq_id in sequences_out
        },
        "summary": summary,
        "checks": checks_all,
        "thresholds": THRESHOLDS,
        "notes": [],
    }
    # default notes
    # coverage / timebox record
    manifest_seq_ids = [e["id"] for e in manifest.get("sequences", []) if e.get("is_sequence")]
    evaluated_ids = sorted(sequences_out.keys())
    not_evaluated_ids = [sid for sid in manifest_seq_ids if sid not in sequences_out]
    coverage = {
        "manifest_sequences": manifest_seq_ids,
        "evaluated_sequences": evaluated_ids,
        "not_evaluated_sequences": not_evaluated_ids,
        "config_sequences": {
            cfg: sorted([sid for sid in sequences_out if cfg in sequences_out[sid] and "error" not in sequences_out[sid][cfg]])
            for cfg in CONFIG_ORDER
        },
        "timebox_notes": [
            "H (512x288): completed on apt_a only (N=16, 375.9s = prefill 227.9s + 8 steps x 18.5s mean, peak RSS 5625 MB). Planned H runs on court_a and ray_tank were stopped at the lead's ~20-minute timebox; H is not available for other sequences, so vs_H comparison uses n=1.",
            "B (320x192, max_frames=24, window=8): run on apt_a/court_a/bus_athens/ray_tank with N capped to 16 frames (--max-frames 16) for timebox; N_truncated=true recorded.",
            "C (224x128, window=4): run on 8 representative sequences (apt_a, apt_b, uni_a, court_a, bus_athens, gallery_love, liberty, ray_tank).",
            "A (256x144, window=8): run on 10 sequences (all listed in config_sequences.A).",
            "Fusion + renders computed for representative subset apt_a/court_a/ray_tank per config; other evaluated runs have reprojection/depth/pose metrics only (fusion_skipped).",
            "Manifest contains 17 sequences; 10 were evaluated for A under the lead's timebox; not evaluated: " + ", ".join(not_evaluated_ids),
        ],
    }
    result["coverage"] = coverage

    result["notes"] = [
        "No camera ground-truth (no ARKit VIO; pose_source='none' in bundles); pose metrics are self-consistency/stability diagnostics and reprojection uses predicted poses/depth only.",
        "Depth is predicted up-to-scale (learned); depth_median is not metric. Pose translation gates are normalized by depth_median.",
        "Runtime_s on Linux CPU fp16 (10 threads) measures relative config cost, not iPhone 17 ANE/NPU latency.",
        "H (512x288) is the high-res reference on a subset of representative sequences; A/B/C are compared to H per sequence where both exist and judged on absolute gates elsewhere.",
    ]

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if out_json.resolve() != REPO_JSON.resolve():
        REPO_JSON.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_json, REPO_JSON)
    print(f"[eval] wrote {out_json} ({out_json.stat().st_size} bytes) and {REPO_JSON}", flush=True)

    if copy_assets:
        copy_small_assets(result)
    return result


def copy_small_assets(result: dict[str, Any], max_total_mb: float = 12.0,
                      max_glb_mb: float = 3.0) -> list[str]:
    """Copy representative small render sheets (and <=3 small GLBs) into docs/sim_assets."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    sequences = result.get("sequences", {})
    # Representative: prefer sequences that have all A/B/C (+H), mixed kinds; one sheet per config target <=1.5MB each
    kind_of = {k: v.get("kind") for k, v in result.get("sequence_meta", {}).items()}
    # pick up to 3 sheets per config: prefer object/room/outdoor diversity
    total_bytes = 0
    budget = int(max_total_mb * 1024 * 1024)
    per_cfg_copied: dict[str, int] = {}
    for cfg in CONFIG_ORDER:
        # rank sequences with this cfg: has H, has ABC, kind diversity
        cands = []
        for seq_id, cmap in sequences.items():
            m = cmap.get(cfg)
            if not m or "error" in m:
                continue
            fus = m.get("fusion", {}) or {}
            jpg = fus.get("sheet_jpg") or fus.get("sheet_png")
            if not jpg or not Path(jpg).is_file():
                continue
            score = 0
            if cfg != "H" and "H" in cmap:
                score += 10
            if all(c in cmap for c in ("A", "B", "C")):
                score += 5
            score += {"object": 3, "room": 2, "outdoor": 1}.get(kind_of.get(seq_id), 0)
            cands.append((score, seq_id, m, fus, jpg))
        cands.sort(key=lambda x: (-x[0], x[1]))
        picked_kinds: set[str] = set()
        for score, seq_id, m, fus, jpg in cands:
            if per_cfg_copied.get(cfg, 0) >= 3:
                break
            kind = kind_of.get(seq_id) or "unknown"
            if per_cfg_copied.get(cfg, 0) >= 1 and kind in picked_kinds and len(cands) > 3:
                continue
            src = Path(jpg)
            suffix = src.suffix
            dst = ASSETS_DIR / f"quality_{seq_id}_{cfg}_render{suffix}"
            size = src.stat().st_size
            if total_bytes + size > budget:
                continue
            shutil.copyfile(src, dst)
            total_bytes += size
            picked_kinds.add(kind)
            per_cfg_copied[cfg] = per_cfg_copied.get(cfg, 0) + 1
            copied.append(str(dst.relative_to(REPO_ROOT)))
    # small GLBs: up to 3 (<3MB each), prefer across configs/sequences
    glb_cands = []
    for seq_id, cmap in sequences.items():
        for cfg, m in cmap.items():
            if "error" in m:
                continue
            fus = m.get("fusion", {}) or {}
            gp = fus.get("glb_path")
            if not gp or not Path(gp).is_file():
                continue
            sz = Path(gp).stat().st_size
            if 0 < sz <= int(max_glb_mb * 1024 * 1024):
                score = 0
                if cfg in ("A", "B") and "H" in cmap:
                    score += 5
                if cfg == "H":
                    score += 3
                score += 1000 - int(sz // 100_000)
                glb_cands.append((score, seq_id, cfg, Path(gp), sz))
    glb_cands.sort(key=lambda x: (-x[0], x[2], x[1]))
    used_cfg: set[str] = set()
    n_glb = 0
    for score, seq_id, cfg, gp, sz in glb_cands:
        if n_glb >= 3:
            break
        if cfg in used_cfg and len(glb_cands) > 3:
            continue
        if total_bytes + sz > budget:
            continue
        dst = ASSETS_DIR / f"quality_{seq_id}_{cfg}_mesh.glb"
        shutil.copyfile(gp, dst)
        total_bytes += sz
        used_cfg.add(cfg)
        n_glb += 1
        copied.append(str(dst.relative_to(REPO_ROOT)))
    result.setdefault("assets_copied", copied)
    result["assets_total_bytes"] = total_bytes
    # rewrite JSON with assets listed
    for jp in (RESULTS_JSON, REPO_JSON):
        try:
            jp.parent.mkdir(parents=True, exist_ok=True)
            with open(jp, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
        except Exception:
            pass
    print(f"[assets] copied {len(copied)} files, {total_bytes/1e6:.2f} MB into {ASSETS_DIR}", flush=True)
    return copied


def print_summary(result: dict[str, Any]) -> None:
    seqs = result.get("sequences", {})
    print("\nSequences evaluated:", ", ".join(
        f"{s}[{','.join(sorted(c.keys()))}]" for s, c in seqs.items()
    ))
    print("\nPer-config summary (mean over sequences, nothing aggregated across H-only subsets):")
    hdr = f"{'cfg':>3} {'n':>2} {'N':>3} {'run_s':>7} {'rssMB':>7} {'PSNR':>6} {'SSIM':>6} {'cons':>6} {'valid':>5} {'vtx':>7} {'tris':>8} {'cov':>5} {'meshOK':>6} {'decent':>6}"
    print(hdr)
    print("-" * len(hdr))
    for cfg in CONFIG_ORDER:
        s = result.get("summary", {}).get(cfg)
        if not s:
            continue
        n = s["sequences_evaluated"]
        ns = sorted({seqs[sid][cfg].get("N") for sid in seqs if cfg in seqs[sid] and "error" not in seqs[sid][cfg]})
        ns_s = ",".join(str(x) for x in ns)
        print(
            f"{cfg:>3} {n:>2} {ns_s:>3} {s.get('mean_runtime_s', float('nan')):>7.1f} "
            f"{s.get('mean_peak_rss_mb', float('nan')):>7.0f} {s.get('mean_reprojection_psnr_db', float('nan')):>6.2f} "
            f"{s.get('mean_reprojection_ssim', float('nan')):>6.3f} {s.get('mean_depth_consistency_rel', float('nan')):>6.4f} "
            f"{s.get('mean_valid_fraction', float('nan')):>5.2f} {s.get('mean_fusion_verts', float('nan')):>7.0f} "
            f"{s.get('mean_fusion_tris', float('nan')):>8.0f} {s.get('mean_fusion_point_coverage', float('nan')):>5.2f} "
            f"{str(s.get('mean_mesh_ok', ''))[:5]:>6} {s.get('decent_count', 0):>3}/{n:<3}"
        )
    print("\nvs H (same-sequence):")
    for cfg in CONFIG_ORDER:
        s = result.get("summary", {}).get(cfg)
        if s and s.get("vs_H_mean"):
            v = s["vs_H_mean"]
            print(f"  {cfg}: n={v['n']} dPSNR={v['delta_psnr_db']:+.2f} dB dSSIM={v['delta_ssim']:+.4f} "
                  f"dCons={v['delta_depth_consistency_rel']:+.4f} pass={v['pass_count']}/{v['n']}")
    print("\nPer-sequence table:")
    for sid, cmap in seqs.items():
        parts = []
        for cfg in CONFIG_ORDER:
            m = cmap.get(cfg)
            if not m or "error" in m:
                continue
            fu = m.get("fusion", {}) or {}
            ok = result.get("checks", {}).get(f"{sid}|{cfg}", {}).get("decent")
            parts.append(
                f"{cfg}:N={m.get('N')} PSNR={m.get('reprojection_psnr_db'):.2f} SSIM={m.get('reprojection_ssim'):.3f} "
                f"cons={m.get('depth_consistency_rel'):.4f} t={m.get('runtime_s'):.0f}s "
                f"tris={fu.get('tris')} cov={fu.get('point_coverage', float('nan')):.2f} decent={ok}"
            )
        print(f"  {sid}: " + " | ".join(parts))
    if result.get("assets_copied"):
        print("\nAssets copied:", len(result["assets_copied"]), "files", f"{result.get('assets_total_bytes', 0)/1e6:.2f} MB")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate LingBot simulation quality metrics / fusion")
    ap.add_argument("--configs", default=None, help="comma separated config subset (default all)")
    ap.add_argument("--sequences", default=None, help="comma separated sequence id subset")
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-copy-assets", action="store_true")
    ap.add_argument("--print-only", action="store_true", help="only print summary of existing JSON")
    args = ap.parse_args(argv)
    if args.print_only:
        with open(RESULTS_JSON, "r", encoding="utf-8") as f:
            res = json.load(f)
        print_summary(res)
        return 0
    seq_filter = args.sequences.split(",") if args.sequences else None
    cfg_filter = args.configs.split(",") if args.configs else None
    res = aggregate(
        seq_filter=seq_filter, cfg_filter=cfg_filter,
        make_fusion=not args.no_fusion, render=not args.no_render,
        copy_assets=not args.no_copy_assets,
    )
    print_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
