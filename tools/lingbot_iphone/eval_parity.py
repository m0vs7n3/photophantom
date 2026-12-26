"""Golden fixtures + parity evaluation for the iPhone LingBot-Map 2.0 port.

Phase 1 tooling (see ``docs/IPHONE_LINGBOT2_PLAN.md`` sections 4.2-4.5, 5.4 and 7):

* ``golden``   - generate two deterministic synthetic fixture sequences (object-like
  and room-like), run them through the pure-PyTorch reference engine
  (``prefill(8)`` + ``step()`` per online frame) and save ``golden.npz`` +
  ``golden_meta.json``.  ``--synthetic-only`` writes fixtures + a placeholder
  report without needing weights / the reference module.
* ``check``    - rerun the reference on the stored fixtures and compare against
  the golden outputs with the section 7 numeric tolerances.
* ``exported`` - load ``manifest.json``, run the Core AI exported assets through
  ``tools.lingbot_iphone.export_coreai.run_exported_scan`` (guarded; requires
  macOS 27 + the Core AI runtime) and compare against golden.

The module imports cleanly on Linux without ``coreai``; ``torch`` and the
reference / exporter modules are imported lazily inside the functions that need
them, so the fixture generator, comparison helpers and unit tests work with
numpy alone.

Run from the repository root::

    python -m tools.lingbot_iphone.eval_parity golden --out eval/golden/phase1
    python -m tools.lingbot_iphone.eval_parity check --golden eval/golden/phase1
    python -m tools.lingbot_iphone.eval_parity exported --asset-dir models/iphone_lingbot2 --golden eval/golden/phase1
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone import manifest as manifest_mod

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

GOLDEN_SCHEMA = "lingbot-iphone-golden-v1"
PARITY_REPORT_SCHEMA = "lingbot-iphone-parity-report-v1"
SCENES = ("object", "room")
DEFAULT_SEED = 20261226
MIN_GOLDEN_FRAMES = 12  # fixtures: default 16 (>=12 per plan section 5.4)

# Stats computed for tokens and per-layer features: [mean, std, absmax, l2norm]
STATS_COLUMNS = ("mean", "std", "absmax", "l2norm")

# Plan section 7 acceptance thresholds (frozen contract).  ``mesh_psnr_delta_db``
# is evaluated by the render/fusion quality gate, not by this tensor comparison.
TOLERANCES = {
    "tokens_max_abs": 2e-2,        # token elements, max abs error
    "depth_rel_median": 1e-2,      # median |d-d'|/|d|  (< 1 %)
    "pose_translation_m": 5e-3,    # pose translation error, metres (max over frames)
    "pose_rotation_deg": 0.5,      # pose rotation error, degrees (max over frames)
    "mesh_psnr_delta_db": 0.2,     # rendered mesh PSNR delta (not computed here)
}

GATED_CHECKS = ("tokens", "depth", "pose_translation", "pose_rotation")

SETUP_COMMANDS = (
    "Setup commands (run from the repository root):\n"
    "  git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2\n"
    "  # or: export LINGBOT_MAP2_SRC=/path/to/lingbot-map-v2\n"
    "  python -m tools.lingbot_iphone.fetch_weights\n"
    "  # or: export LINGBOT_WEIGHTS_DIR=/path/to/lingbot-map-v2-base-streaming\n"
    "  python -m tools.lingbot_iphone.eval_parity golden --out <dir>"
)

COREAI_RUNTIME_MESSAGE = (
    "Core AI runtime unavailable: exported parity requires macOS 27 on Apple silicon "
    "with the Core AI framework and the Python `coreai` / `coreai-torch` packages "
    "(plus tools/lingbot_iphone/export_coreai.py exposing run_exported_scan). "
    "Run the `exported` subcommand on the Mac export machine."
)


class SetupError(RuntimeError):
    """Missing weights, upstream source, reference module or invalid golden."""


class CoreAIRuntimeUnavailable(RuntimeError):
    """Exported parity requested without the Core AI runtime (e.g. on Linux)."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    """Recursively convert numpy/paths/non-finite floats into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _round_floats(value: Any, ndigits: int = 6) -> Any:
    value = _json_safe(value)
    if isinstance(value, dict):
        return {k: _round_floats(v, ndigits) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_floats(v, ndigits) for v in value]
    if isinstance(value, float):
        return round(value, ndigits)
    return value


def _write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(obj), indent=2) + "\n")
    return path


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_numpy(x: Any) -> np.ndarray:
    """Convert numpy / torch / tensor-like to a numpy array (torch is optional)."""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy())
        except TypeError:  # e.g. bfloat16 has no numpy() until cast
            return np.asarray(x.float().numpy())
    return np.asarray(x)


# ---------------------------------------------------------------------------
# Decode helpers (host-side FP32 semantics from INTERFACES.md)
# ---------------------------------------------------------------------------


def _squeeze_channel(arr: np.ndarray) -> np.ndarray:
    """Normalize [...,1,H,W] or [...,H,W] map tensors to [...,H,W]."""
    a = np.asarray(arr)
    if a.ndim == 4 and a.shape[1] == 1:
        return a[:, 0]
    if a.ndim == 4 and a.shape[-1] == 1:
        return a[..., 0]
    return a


def decode_depth(depth_raw: Any) -> np.ndarray:
    """depth = exp(depth_raw) in FP32 (contract: raw depth logits [n,1,H,W])."""
    a = _squeeze_channel(_to_numpy(depth_raw)).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.exp(a).astype(np.float32)


def decode_depth_conf(conf_raw: Any) -> np.ndarray:
    """conf = 1 + exp(conf_raw) in FP32 (contract: raw conf logits [n,1,H,W])."""
    a = _squeeze_channel(_to_numpy(conf_raw)).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return (1.0 + np.exp(a)).astype(np.float32)


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    """Quaternion (XYZW, scalar-last) -> rotation matrices, matching upstream rotation.py."""
    q = np.asarray(q, dtype=np.float64)
    i, j, k, r = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / np.maximum(i * i + j * j + k * k + r * r, 1e-12)
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - two_s * (j * j + k * k)
    out[..., 0, 1] = two_s * (i * j - k * r)
    out[..., 0, 2] = two_s * (i * k + j * r)
    out[..., 1, 0] = two_s * (i * j + k * r)
    out[..., 1, 1] = 1.0 - two_s * (i * i + k * k)
    out[..., 1, 2] = two_s * (j * k - i * r)
    out[..., 2, 0] = two_s * (i * k - j * r)
    out[..., 2, 1] = two_s * (j * k + i * r)
    out[..., 2, 2] = 1.0 - two_s * (i * i + j * j)
    return out


def decode_pose_enc(
    pose_enc: Any, width: int | None = None, height: int | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode raw pose encoding [...,9] -> (poses_c2w [...,4,4], intrinsics or None).

    Layout: ``[T(3), quat_xyzw(4), fov_h, fov_w]``.  Host applies ReLU to dims 7:;
    rotation matrices are OpenCV camera-to-world (matches upstream decode_predictions).
    Intrinsics are only built when ``width`` and ``height`` are given.
    """
    a = _to_numpy(pose_enc).astype(np.float64)
    if a.shape[-1] != 9:
        raise ValueError(f"pose_enc last dim must be 9, got shape {a.shape}")
    act = a.copy()
    act[..., 7:] = np.maximum(act[..., 7:], 0.0)
    rot = _quat_xyzw_to_mat(act[..., 3:7])
    poses = np.zeros(a.shape[:-1] + (4, 4), dtype=np.float64)
    poses[..., :3, :3] = rot
    poses[..., :3, 3] = act[..., :3]
    poses[..., 3, 3] = 1.0
    intr = None
    if width is not None and height is not None:
        fov_h = act[..., 7]
        fov_w = act[..., 8]
        with np.errstate(divide="ignore", invalid="ignore"):
            fy = (float(height) / 2.0) / np.tan(fov_h / 2.0)
            fx = (float(width) / 2.0) / np.tan(fov_w / 2.0)
        intr = np.zeros(a.shape[:-1] + (3, 3), dtype=np.float64)
        intr[..., 0, 0] = fx
        intr[..., 1, 1] = fy
        intr[..., 0, 2] = float(width) / 2.0
        intr[..., 1, 2] = float(height) / 2.0
        intr[..., 2, 2] = 1.0
        intr = intr.astype(np.float32)
    return poses.astype(np.float32), intr


# ---------------------------------------------------------------------------
# Geometry / pose error helpers
# ---------------------------------------------------------------------------


def rot_angle_deg(R1: Any, R2: Any) -> float | np.ndarray:
    """Geodesic rotation angle in degrees between one or many rotation matrices.

    Accepts ``[3,3]`` or broadcastable batches ``[...,3,3]``; returns a Python float
    for a single pair and an ``ndarray`` for batches.
    """
    A = np.asarray(_to_numpy(R1), dtype=np.float64)
    B = np.asarray(_to_numpy(R2), dtype=np.float64)
    if A.shape[-2:] != (3, 3) or B.shape[-2:] != (3, 3):
        raise ValueError(f"rot_angle_deg expects (...,3,3) rotation matrices, got {A.shape} and {B.shape}")
    A, B = np.broadcast_arrays(A, B)
    # trace(A^T B) = sum_ij A_ij B_ij
    trace = np.einsum("...ij,...ij->...", A, B)
    cos = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos))
    if np.ndim(angle) == 0:
        return float(angle)
    return np.asarray(angle, dtype=np.float64)


class PoseError(NamedTuple):
    """Maximum per-frame translation error (m) and rotation error (deg)."""

    translation_m: float
    rotation_deg: float


def _pose_batch(poses: Any) -> np.ndarray:
    a = np.asarray(_to_numpy(poses), dtype=np.float64)
    if a.ndim == 2 and a.shape == (4, 4):
        a = a[None]
    if a.ndim == 3 and a.shape[1:] == (3, 4):
        m = np.tile(np.eye(4, dtype=np.float64), (a.shape[0], 1, 1))
        m[:, :3, :4] = a
        a = m
    if a.ndim != 3 or a.shape[1:] != (4, 4):
        raise ValueError(f"poses must be [N,4,4] (or [4,4] / [N,3,4]), got shape {a.shape}")
    return a


def pose_error_detailed(poses_a: Any, poses_b: Any) -> dict[str, Any]:
    """Per-trajectory translation (m) / rotation (deg) error summary.

    Translation and rotation use the **maximum** over frames (strictest gate);
    mean and RMSE are reported as diagnostics.  A single pose against a batch is
    broadcast across the batch.
    """
    A = _pose_batch(poses_a)
    B = _pose_batch(poses_b)
    if A.shape[0] != B.shape[0]:
        if A.shape[0] == 1:
            A = np.repeat(A, B.shape[0], axis=0)
        elif B.shape[0] == 1:
            B = np.repeat(B, A.shape[0], axis=0)
        else:
            raise ValueError(f"pose frame count mismatch: {A.shape[0]} vs {B.shape[0]}")
    dt = A[:, :3, 3] - B[:, :3, 3]
    norms = np.linalg.norm(dt, axis=-1)
    angles = np.asarray(rot_angle_deg(A[:, :3, :3], B[:, :3, :3]), dtype=np.float64).reshape(-1)
    finite = bool(np.isfinite(norms).all() and np.isfinite(angles).all())

    def _mx(a: np.ndarray) -> float:
        return float(np.max(a)) if a.size else 0.0

    def _mean(a: np.ndarray) -> float:
        return float(np.mean(a)) if a.size else 0.0

    return {
        "translation_max_m": _mx(norms),
        "translation_mean_m": _mean(norms),
        "translation_rmse_m": float(np.sqrt(np.mean(norms * norms))) if norms.size else 0.0,
        "rotation_max_deg": _mx(angles),
        "rotation_mean_deg": _mean(angles),
        "num_frames": int(A.shape[0]),
        "finite": finite,
    }


def pose_error(poses_a: Any, poses_b: Any) -> PoseError:
    """Return ``PoseError(translation_m, rotation_deg)`` (max over frames)."""
    d = pose_error_detailed(poses_a, poses_b)
    return PoseError(d["translation_max_m"], d["rotation_max_deg"])


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _frame_object(xx: np.ndarray, yy: np.ndarray, aspect: float, t: float) -> np.ndarray:
    """Object-like tabletop scene: wall/table gradient, textured sphere, shadow, checker."""
    pan = 0.07 * math.sin(2.0 * math.pi * t)
    tilt = 0.012 * math.cos(2.0 * math.pi * t)
    sx = xx + pan
    sy = yy + tilt

    # Cool wall gradient (upper region) with soft vertical bands.
    wall_r = 0.28 + 0.20 * (1.0 - sy) + 0.03 * np.sin(2.0 * math.pi * (sx * 1.5 + 0.2 * t))
    wall_g = 0.32 + 0.20 * (1.0 - sy) + 0.03 * np.sin(2.0 * math.pi * (sx * 1.3 + 0.3))
    wall_b = 0.40 + 0.18 * (1.0 - sy) + 0.03 * np.sin(2.0 * math.pi * (sx * 1.1 + 0.7))
    wall = np.stack([wall_r, wall_g, wall_b], axis=0)

    # Warm wood tabletop (lower region) with grain + subtle checker inlay.
    grain = 0.045 * np.sin(58.0 * sx + 9.0 * np.sin(13.0 * sy + 2.0 * math.pi * t) + 4.0 * t)
    grain += 0.020 * np.sin(131.0 * sx + 0.8)
    checker = (((np.floor(sx * 11.0) + np.floor(sy * 9.0)) % 2.0) * 2.0 - 1.0) * 0.035 * (sy > 0.56)
    wood_r = 0.53 + 0.10 * sy + grain + checker
    wood_g = 0.37 + 0.07 * sy + 0.7 * grain + 0.6 * checker
    wood_b = 0.22 + 0.04 * sy + 0.4 * grain + 0.4 * checker
    wood = np.stack([wood_r, wood_g, wood_b], axis=0)

    horizon = 0.36 + 0.01 * math.sin(2.0 * math.pi * t)
    table_mask = _smoothstep(horizon - 0.015, horizon + 0.015, yy)
    rgb = wall * (1.0 - table_mask)[None] + wood * table_mask[None]

    # Dominant textured sphere.
    cx = 0.50 + 0.10 * math.sin(2.0 * math.pi * t)
    cy = 0.58 + 0.025 * math.cos(2.0 * math.pi * t)
    dx = (xx - cx) * aspect / 0.36
    dy = (yy - cy) / 0.27
    r2 = dx * dx + dy * dy
    sphere_mask = _smoothstep(1.04, 0.92, r2)
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    lam = np.clip(0.38 + 0.70 * np.clip(-0.45 * dx - 0.55 * dy + 0.70 * z, 0.0, 1.0), 0.0, 1.3)
    stripe = 0.72 + 0.28 * np.sin((3.0 * dx + 2.0 * dy + 1.6 * t) * math.pi)
    sph_r = 0.86 * lam
    sph_g = 0.44 * lam * stripe + 0.10 * lam
    sph_b = 0.20 * lam * (1.0 - 0.55 * stripe)
    spec = np.clip((z - 0.80) / 0.20, 0.0, 1.0) ** 2 * 0.45
    sphere = np.stack([sph_r + spec, sph_g + spec, sph_b + spec], axis=0)
    rgb = rgb * (1.0 - sphere_mask)[None] + sphere * sphere_mask[None]

    # Cast shadow on the tabletop.
    sh_dx = (xx - (cx + 0.05)) * aspect / 0.38
    sh_dy = (yy - 0.79) / 0.085
    shadow = np.clip(1.0 - (sh_dx * sh_dx + sh_dy * sh_dy), 0.0, 1.0) * table_mask * 0.38
    rgb = rgb * (1.0 - shadow)[None]

    # Small secondary checker block on the right edge (adds geometric edges).
    blk_x = (xx - (0.84 + 0.03 * math.sin(2.0 * math.pi * t))) * aspect
    blk_y = yy - 0.74
    blk_mask = ((np.abs(blk_x) < 0.10) & (np.abs(blk_y) < 0.10)).astype(np.float32)
    blk_pat = (((np.floor(blk_x * 40.0) + np.floor(blk_y * 40.0)) % 2.0) * 2.0 - 1.0)
    block = np.stack(
        [0.70 + 0.12 * blk_pat, 0.52 + 0.10 * blk_pat, 0.24 + 0.08 * blk_pat], axis=0
    )
    rgb = rgb * (1.0 - blk_mask)[None] + block * blk_mask[None]
    return rgb


def _frame_room(xx: np.ndarray, yy: np.ndarray, aspect: float, t: float) -> np.ndarray:
    """Room-like interior scene: walls, ceiling, perspective floor checker, windows, sofa."""
    pan = 0.09 * (2.0 * t - 1.0)
    bob = 0.012 * math.sin(2.0 * math.pi * t)
    sx = xx + pan
    sy = yy + bob

    # Ceiling + wall with subtle vertical wallpaper stripes and warm gradient.
    stripes = 0.045 * np.sin(2.0 * math.pi * sx * 4.0)
    wall_r = 0.70 + 0.10 * (1.0 - sy) + stripes
    wall_g = 0.67 + 0.09 * (1.0 - sy) + stripes
    wall_b = 0.62 + 0.08 * (1.0 - sy) + stripes
    rgb = np.stack([wall_r, wall_g, wall_b], axis=0)

    ceiling_mask = _smoothstep(0.16, 0.14, sy)
    ceil_col = np.stack(
        [
            np.full_like(sx, 0.80) - 0.10 * sy,
            np.full_like(sx, 0.80) - 0.10 * sy,
            np.full_like(sx, 0.78) - 0.09 * sy,
        ],
        axis=0,
    )
    rgb = rgb * (1.0 - ceiling_mask)[None] + ceil_col * ceiling_mask[None]

    # Perspective checker floor.
    horizon = 0.47
    fy = np.maximum(sy - horizon, 0.015)
    depth = np.minimum(1.0 / fy, 22.0)
    gx = (sx - 0.5) * depth * 1.6 + 0.35 * t
    gz = depth * 0.85 + 0.55 * t
    tile_parity = ((np.floor(gx) + np.floor(gz)) % 2.0)
    edge_x = np.minimum(gx - np.floor(gx), np.ceil(gx) - gx)
    edge_z = np.minimum(gz - np.floor(gz), np.ceil(gz) - gz)
    grout = np.clip(1.0 - np.minimum(edge_x, edge_z) * 9.0, 0.0, 1.0)
    floor_a = np.stack([0.48, 0.33, 0.20], axis=0)
    floor_b = np.stack([0.36, 0.25, 0.16], axis=0)
    floor = floor_a[:, None, None] * tile_parity[None] + floor_b[:, None, None] * (1.0 - tile_parity)[None]
    floor = floor * (0.65 + 0.45 * np.clip(1.0 - (sy - horizon), 0.0, 1.0))[None]
    floor = floor * (1.0 - 0.35 * grout)[None] + 0.10 * grout[None]
    floor_mask = _smoothstep(horizon - 0.01, horizon + 0.01, sy)
    rgb = rgb * (1.0 - floor_mask)[None] + floor * floor_mask[None]

    # Two bright windows on the wall (camera pan moves them).
    for wc_x, wc_w, tint in ((0.24, 0.11, 0.0), (0.76, 0.14, 0.08)):
        wx = sx - wc_x - 0.6 * pan
        wy = sy - 0.29
        in_x = np.abs(wx) < wc_w
        in_y = (wy > -0.09) & (wy < 0.10)
        frame = (np.abs(wx) < wc_w + 0.015) & (wy > -0.105) & (wy < 0.115)
        glass = np.stack(
            [
                0.62 + 0.22 * np.clip((wy + 0.09) / 0.19, 0.0, 1.0),
                0.78 + 0.15 * np.clip((wy + 0.09) / 0.19, 0.0, 1.0),
                0.92 + 0.06 * np.clip((wy + 0.09) / 0.19, 0.0, 1.0),
            ],
            axis=0,
        )
        # mullion cross
        mull = ((np.abs(wx) < 0.012) | (np.abs(wy) < 0.012)) & in_x & in_y
        frame_mask = frame.astype(np.float32)
        rgb = rgb * (1.0 - frame_mask)[None] + 0.28 * frame_mask[None]
        glass_mask = (in_x & in_y).astype(np.float32) * (1.0 - mull.astype(np.float32))
        rgb = rgb * (1.0 - glass_mask)[None] + glass * glass_mask[None]

    # Dark doorway / furniture rectangle resting on the floor line.
    door_x = sx - 0.52 - 0.55 * pan
    door_y = sy - 0.635
    door_mask = ((np.abs(door_x) < 0.075) & (np.abs(door_y) < 0.155)).astype(np.float32)
    door = np.stack(
        [
            0.16 + 0.04 * np.sin(30.0 * door_x),
            0.13 + 0.03 * np.sin(30.0 * door_x),
            0.11 + 0.02 * np.sin(30.0 * door_x),
        ],
        axis=0,
    )
    rgb = rgb * (1.0 - door_mask)[None] + door * door_mask[None]

    # Ceiling light + radial illumination falloff.
    light = 0.84 + 0.28 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.30) ** 2) / 0.16)
    rgb = rgb * light[None]
    lamp = np.exp(-(((xx - 0.5) * aspect) ** 2 + (yy - 0.08) ** 2) / 0.004)
    rgb = rgb + 0.22 * lamp[None]
    return rgb


def generate_synthetic_sequence(
    width: int, height: int, n_frames: int, kind: str = "object", seed: int = 0
) -> np.ndarray:
    """Deterministic synthetic RGB fixture sequence ``[N,3,H,W]`` float32 in [0,1].

    Two scene kinds are provided so coverage spans both product modes:
    ``"object"`` (tabletop sphere / block / wood grain on a wall background) and
    ``"room"`` (perspective checker floor, windows, doorway, ceiling light).
    Same ``(width, height, n_frames, kind, seed)`` always returns bit-identical
    output on CPU; different kinds / seeds give different sequences.
    """
    C.validate_size(width, height)
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")
    if kind not in SCENES:
        raise ValueError(f"kind must be one of {SCENES}, got {kind!r}")
    kind_code = 7 if kind == "object" else 13
    seed_seq = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, kind_code])
    rng = np.random.default_rng(seed_seq)

    width, height = int(width), int(height)
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    aspect = width / float(height)

    frames = np.empty((n_frames, 3, height, width), dtype=np.float32)
    for i in range(n_frames):
        t = i / float(max(n_frames - 1, 1))
        if kind == "object":
            rgb = _frame_object(xx, yy, aspect, t)
        else:
            rgb = _frame_room(xx, yy, aspect, t)
        noise = rng.normal(0.0, 0.012, size=(3, height, width)).astype(np.float32)
        frames[i] = np.clip(rgb.astype(np.float32) + noise, 0.0, 1.0)
    return frames


def load_fixture_sequence(path: str | Path) -> np.ndarray:
    """Load fixture RGB ``[N,3,H,W]`` float32 from ``.npy`` or compressed ``.npz``.

    For ``.npz`` the array is read from key ``"images"`` (as written by
    ``golden``); a single-key npz is also accepted.  A directory containing
    ``fixtures.npz`` is resolved too.
    """
    p = Path(path)
    if p.is_dir():
        p = p / "fixtures.npz"
    if not p.is_file():
        raise FileNotFoundError(f"fixture sequence not found: {p}")
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
    else:
        with np.load(p, allow_pickle=False) as data:
            files = list(data.files)
            if "images" in files:
                key = "images"
            elif len(files) == 1 and files[0] not in ("kind", "seed", "width", "height"):
                key = files[0]
            else:
                raise ValueError(
                    f"fixture npz {p} has no 'images' array (keys: {files}); point at a per-scene fixture file"
                )
            arr = np.array(data[key])
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(f"fixture must have shape [N,3,H,W], got {arr.shape} from {p}")
    C.validate_size(int(arr.shape[3]), int(arr.shape[2]))
    if not np.isfinite(arr).all():
        raise ValueError(f"fixture {p} contains non-finite values")
    return arr


def _save_fixture(path: Path, images: np.ndarray, kind: str, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        images=np.asarray(images, dtype=np.float32),
        kind=np.array(kind),
        seed=np.array(int(seed), dtype=np.int64),
        width=np.array(int(images.shape[3]), dtype=np.int64),
        height=np.array(int(images.shape[2]), dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# Stats + coverage
# ---------------------------------------------------------------------------


def _tensor_stats(arr: Any) -> np.ndarray:
    """Per-frame summary stats (mean, std, absmax, l2norm) for a [n,...] tensor."""
    a = np.asarray(_to_numpy(arr), dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1)
    leading = a.shape[0] if a.ndim >= 1 else 1
    flat = a.reshape(leading, -1)
    mean = flat.mean(axis=1)
    std = flat.std(axis=1)
    absmax = np.abs(flat).max(axis=1)
    l2 = np.linalg.norm(flat, axis=1)
    return np.stack([mean, std, absmax, l2], axis=1).astype(np.float32)


def _summarize_fixture(images: np.ndarray) -> dict[str, Any]:
    a = np.asarray(images, dtype=np.float64)
    n, c, h, w = a.shape
    lum = 0.299 * a[:, 0] + 0.587 * a[:, 1] + 0.114 * a[:, 2]
    dx = np.abs(np.diff(lum, axis=-1)).mean() if w > 1 else 0.0
    dy = np.abs(np.diff(lum, axis=-2)).mean() if h > 1 else 0.0
    temporal = np.abs(np.diff(lum, axis=0)).mean() if n > 1 else 0.0
    return {
        "shape": [int(v) for v in a.shape],
        "dtype": "float32",
        "min": float(a.min()),
        "max": float(a.max()),
        "channel_mean": [float(v) for v in a.mean(axis=(0, 2, 3))],
        "channel_std": [float(v) for v in a.std(axis=(0, 2, 3))],
        "luminance_mean": float(lum.mean()),
        "luminance_std": float(lum.std()),
        "spatial_gradient_mean": float(0.5 * (dx + dy)),
        "temporal_diff_mean": float(temporal),
        "frame_diff_min": float(np.abs(np.diff(lum, axis=0)).mean(axis=(1, 2)).min()) if n > 1 else 0.0,
    }


def _summarize_outputs(payload: dict[str, np.ndarray], width: int, height: int) -> dict[str, Any]:
    """Model-relevant coverage: depth / conf distribution, pose motion, token stats."""
    depth = _squeeze_channel(np.asarray(payload["depth"], dtype=np.float64))
    conf = _squeeze_channel(np.asarray(payload["depth_conf"], dtype=np.float64))
    poses = _pose_batch(payload["poses_c2w"])
    intr = np.asarray(payload["intrinsics"], dtype=np.float64)
    pose_enc = np.asarray(payload["pose_enc"], dtype=np.float64)

    d_fin = depth[np.isfinite(depth)]
    c_fin = conf[np.isfinite(conf)]

    def _q(arr: np.ndarray, q: float) -> float | None:
        return float(np.percentile(arr, q)) if arr.size else None

    depth_per_frame = depth.reshape(depth.shape[0], -1) if depth.ndim == 3 else depth[None].reshape(1, -1)
    per_frame_med = np.array([np.nanmedian(row) if np.isfinite(row).any() else np.nan for row in depth_per_frame])
    trans_norms = np.linalg.norm(poses[:, :3, 3], axis=-1)
    rot_rel = (
        np.asarray(rot_angle_deg(poses[:, :3, :3], poses[0:1, :3, :3]), dtype=np.float64).reshape(-1)
        if poses.shape[0] > 1
        else np.zeros(1)
    )
    token_stats = np.asarray(payload["token_stats"], dtype=np.float64)

    def _range(col: int) -> list[float | None]:
        if token_stats.ndim != 2 or token_stats.shape[1] <= col:
            return [None, None]
        v = token_stats[:, col]
        v = v[np.isfinite(v)]
        return [float(v.min()), float(v.max())] if v.size else [None, None]

    feature_cov: dict[str, Any] = {}
    for layer in C.FEATURE_LAYERS:
        key = f"features_stats_{layer}"
        if key in payload:
            fs = np.asarray(payload[key], dtype=np.float64)
            feature_cov[str(layer)] = {
                "absmax_max": float(np.nanmax(fs[:, 2])) if fs.size else None,
                "std_max": float(np.nanmax(fs[:, 1])) if fs.size else None,
            }

    depth_median = _q(d_fin, 50)
    conf_median = _q(c_fin, 50)
    per_frame_range = (
        [float(np.nanmin(per_frame_med)), float(np.nanmax(per_frame_med))]
        if np.isfinite(per_frame_med).any()
        else [None, None]
    )
    depth_std = float(d_fin.std()) if d_fin.size else 0.0
    trans_span = float(trans_norms.max() - trans_norms.min()) if trans_norms.size else 0.0
    motion_present = bool(trans_span > 1e-4 or float(rot_rel.max()) > 0.1)

    out = {
        "depth": {
            "median": depth_median,
            "mean": float(d_fin.mean()) if d_fin.size else None,
            "std": depth_std,
            "min": float(d_fin.min()) if d_fin.size else None,
            "max": float(d_fin.max()) if d_fin.size else None,
            "p05": _q(d_fin, 5),
            "p25": _q(d_fin, 25),
            "p75": _q(d_fin, 75),
            "p95": _q(d_fin, 95),
            "finite_ratio": float(depth.size and np.isfinite(depth).mean()),
            "positive_ratio": float(d_fin.size and (d_fin > 0).mean()),
            "per_frame_median_range": per_frame_range,
        },
        "depth_conf": {
            "median": conf_median,
            "mean": float(c_fin.mean()) if c_fin.size else None,
            "min": float(c_fin.min()) if c_fin.size else None,
            "max": float(c_fin.max()) if c_fin.size else None,
            "p05": _q(c_fin, 5),
            "p95": _q(c_fin, 95),
            "finite_ratio": float(conf.size and np.isfinite(conf).mean()),
        },
        "poses": {
            "frames": int(poses.shape[0]),
            "translation_min_m": float(trans_norms.min()) if trans_norms.size else None,
            "translation_max_m": float(trans_norms.max()) if trans_norms.size else None,
            "translation_span_m": trans_span,
            "rotation_from_first_max_deg": float(rot_rel.max()) if rot_rel.size else None,
            "motion_present": motion_present,
        },
        "pose_enc": {
            "min": [float(v) for v in pose_enc.min(axis=0)],
            "max": [float(v) for v in pose_enc.max(axis=0)],
        },
        "intrinsics": {
            "fx_range": [float(intr[:, 0, 0].min()), float(intr[:, 0, 0].max())],
            "fy_range": [float(intr[:, 1, 1].min()), float(intr[:, 1, 1].max())],
            "cx": float(np.median(intr[:, 0, 2])),
            "cy": float(np.median(intr[:, 1, 2])),
            "resolution": [int(width), int(height)],
        },
        "tokens": {
            "columns": list(STATS_COLUMNS),
            "mean_range": _range(0),
            "std_range": _range(1),
            "absmax_max": _range(2)[1],
            "l2_range": _range(3),
        },
        "features": feature_cov,
    }
    out["flags"] = {
        "all_finite": bool(np.isfinite(depth).all() and np.isfinite(conf).all() and np.isfinite(poses).all()),
        "depth_positive": bool((depth_median or 0.0) > 0.0),
        "depth_nonconstant": bool(depth_std > 1e-8),
        "pose_motion_present": motion_present,
        "conf_above_one": bool((conf_median or 0.0) > 1.0),
    }
    return out


# ---------------------------------------------------------------------------
# Output canonicalization + comparison
# ---------------------------------------------------------------------------

_ALIASES: dict[str, tuple[str, ...]] = {
    "tokens": ("tokens", "tokens_last", "tokens_final"),
    "token_stats": ("token_stats", "tokens_stats"),
    "pose_enc": ("pose_enc", "pose"),
    "poses_c2w": ("poses_c2w", "poses", "c2w"),
    "intrinsics": ("intrinsics", "K"),
    "depth": ("depth", "depths"),
    "depth_raw": ("depth_raw", "depth_logits"),
    "conf_raw": ("conf_raw", "conf_logits", "confidence_raw"),
    "depth_conf": ("depth_conf", "conf", "confidence", "depth_confidence"),
    "camera_token": ("camera_token",),
    "features": ("features", "feature"),
    "feature_stats": ("feature_stats", "features_stats"),
}


def _canonicalize_outputs(outputs: Any) -> dict[str, Any]:
    if isinstance(outputs, (str, bytes)) or outputs is None:
        raise TypeError(f"outputs must be a mapping or output object, got {type(outputs)}")
    if not isinstance(outputs, dict):
        d: dict[str, Any] = {}
        for names in _ALIASES.values():
            for name in names:
                if hasattr(outputs, name):
                    val = getattr(outputs, name)
                    if val is not None:
                        d[name] = val
        for key in outputs.__dict__ if hasattr(outputs, "__dict__") else ():
            if key not in d:
                d[key] = getattr(outputs, key)
        outputs = d

    res: dict[str, Any] = {}
    for canon, aliases in _ALIASES.items():
        for key in aliases:
            if key in outputs and outputs[key] is not None:
                res[canon] = outputs[key]
                break

    # Flat feature_stats_<layer> keys -> {"<layer>": arr}
    flat_fs: dict[str, Any] = {}
    for layer in C.FEATURE_LAYERS:
        key = f"features_stats_{layer}"
        if key in outputs and outputs[key] is not None:
            flat_fs[str(layer)] = outputs[key]
        key2 = f"feature_stats_{layer}"
        if key2 in outputs and outputs[key2] is not None:
            flat_fs[str(layer)] = outputs[key2]
    if flat_fs and "feature_stats" not in res:
        res["feature_stats"] = flat_fs
    elif flat_fs and isinstance(res.get("feature_stats"), dict):
        merged = {str(k): v for k, v in res["feature_stats"].items()}
        merged.update(flat_fs)
        res["feature_stats"] = merged

    if "features" in res and isinstance(res["features"], dict):
        norm_f: dict[Any, Any] = {}
        for k, v in res["features"].items():
            try:
                norm_f[int(k)] = v
            except (TypeError, ValueError):
                norm_f[k] = v
        res["features"] = norm_f
    if "feature_stats" in res and isinstance(res["feature_stats"], dict):
        res["feature_stats"] = {str(k): v for k, v in res["feature_stats"].items()}
    return res


def _align_last_frame(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """If one array is frame-batched [N,...] and the other is the final frame [...], align them."""
    if a.ndim == b.ndim + 1 and a.shape[1:] == b.shape:
        return a[-1], b
    if b.ndim == a.ndim + 1 and b.shape[1:] == a.shape:
        return a, b[-1]
    return a, b


def _finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _decoded_depth_from(d: dict[str, Any]) -> np.ndarray | None:
    if d.get("depth") is not None:
        return _squeeze_channel(np.asarray(_to_numpy(d["depth"]), dtype=np.float32))
    if d.get("depth_raw") is not None:
        return decode_depth(d["depth_raw"])
    return None


def _decoded_conf_from(d: dict[str, Any]) -> np.ndarray | None:
    if d.get("depth_conf") is not None:
        return _squeeze_channel(np.asarray(_to_numpy(d["depth_conf"]), dtype=np.float32))
    if d.get("conf_raw") is not None:
        return decode_depth_conf(d["conf_raw"])
    return None


def _poses_from(d: dict[str, Any]) -> np.ndarray | None:
    if d.get("poses_c2w") is not None:
        try:
            return _pose_batch(d["poses_c2w"])
        except ValueError:
            pass
    if d.get("pose_enc") is not None:
        return decode_pose_enc(d["pose_enc"])[0]
    return None


def compare_outputs(
    golden: Any, candidate: Any, tolerances: dict[str, float] | None = None
) -> dict[str, Any]:
    """Compare candidate model outputs to golden outputs with plan section 7 tolerances.

    Both inputs are mappings (or output objects) using contract field names:
    ``tokens`` (final frame ``[T,1024]`` or all frames ``[N,T,1024]``), ``depth`` /
    ``depth_raw``, ``depth_conf`` / ``conf_raw``, ``poses_c2w`` / ``pose_enc``,
    ``intrinsics``, ``camera_token``, ``features`` / ``feature_stats``.

    Gated checks (all must pass when the golden provides the field):
      * tokens       max abs error <= TOLERANCES["tokens_max_abs"]
      * depth        median relative error <= TOLERANCES["depth_rel_median"]
      * pose_translation  max per-frame translation error <= TOLERANCES["pose_translation_m"]
      * pose_rotation     max per-frame rotation error <= TOLERANCES["pose_rotation_deg"]

    Diagnostics (not gated): token / feature stats, depth_raw, conf, pose_enc,
    intrinsics, camera_token.
    """
    tol = dict(TOLERANCES)
    if tolerances:
        tol.update({str(k): float(v) for k, v in tolerances.items()})
    g = _canonicalize_outputs(golden)
    c = _canonicalize_outputs(candidate)

    checks: dict[str, dict[str, Any]] = {
        name: {"pass": None, "metric": None, "tolerance": None} for name in GATED_CHECKS
    }
    checks["tokens"].update(tolerance=tol["tokens_max_abs"])
    checks["depth"].update(tolerance=tol["depth_rel_median"])
    checks["pose_translation"].update(tolerance=tol["pose_translation_m"])
    checks["pose_rotation"].update(tolerance=tol["pose_rotation_deg"])

    metrics: dict[str, Any] = {
        "tokens_max_abs": None,
        "tokens_mean_abs": None,
        "tokens_rel_l2": None,
        "tokens_finite": None,
        "token_stats_max_abs": None,
        "depth_rel_median": None,
        "depth_rel_p95": None,
        "depth_rel_mean": None,
        "depth_max_abs": None,
        "depth_finite": None,
        "depth_raw_max_abs": None,
        "depth_conf_rel_median": None,
        "conf_raw_max_abs": None,
        "depth_conf_finite": None,
        "pose_translation_max_m": None,
        "pose_translation_mean_m": None,
        "pose_translation_rmse_m": None,
        "pose_rotation_max_deg": None,
        "pose_rotation_mean_deg": None,
        "pose_finite": None,
        "pose_enc_max_abs": None,
        "intrinsics_rel_max": None,
        "camera_token_max_abs": None,
        "features_max_abs": None,
        "features_stats_max_abs": None,
    }
    diagnostics: dict[str, Any] = {}
    failures: list[str] = []
    warnings: list[str] = []

    # ----- tokens ---------------------------------------------------------
    if g.get("tokens") is not None:
        if c.get("tokens") is None:
            checks["tokens"]["pass"] = False
            failures.append("tokens: candidate is missing 'tokens'")
        else:
            ga = np.asarray(_to_numpy(g["tokens"]), dtype=np.float64)
            ca = np.asarray(_to_numpy(c["tokens"]), dtype=np.float64)
            ga, ca = _align_last_frame(ga, ca)
            if ga.shape != ca.shape:
                checks["tokens"]["pass"] = False
                failures.append(f"tokens: shape mismatch golden {list(ga.shape)} vs candidate {list(ca.shape)}")
            else:
                finite = bool(np.isfinite(ga).all() and np.isfinite(ca).all())
                diff = np.abs(ca - ga)
                max_abs = float(diff.max()) if diff.size else 0.0
                mean_abs = float(diff.mean()) if diff.size else 0.0
                rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(ga), 1e-12)) if diff.size else 0.0
                metrics.update(
                    tokens_max_abs=_finite_float(max_abs),
                    tokens_mean_abs=_finite_float(mean_abs),
                    tokens_rel_l2=_finite_float(rel_l2),
                    tokens_finite=finite,
                )
                ok = bool(finite and max_abs <= tol["tokens_max_abs"])
                checks["tokens"].update({"pass": ok, "metric": _finite_float(max_abs)})
                if not finite:
                    failures.append("tokens: non-finite values in golden or candidate")
                elif not ok:
                    failures.append(
                        f"tokens: max abs {max_abs:.5g} > tolerance {tol['tokens_max_abs']:.5g}"
                    )
    else:
        warnings.append("tokens: golden has no tokens; check skipped")

    # token stats (diagnostic only)
    if g.get("token_stats") is not None and c.get("token_stats") is not None:
        gs = np.asarray(_to_numpy(g["token_stats"]), dtype=np.float64)
        cs = np.asarray(_to_numpy(c["token_stats"]), dtype=np.float64)
        gs, cs = _align_last_frame(gs, cs)
        if gs.shape == cs.shape and gs.size:
            metrics["token_stats_max_abs"] = _finite_float(np.abs(cs - gs).max())
        else:
            diagnostics["token_stats_shape_mismatch"] = [list(gs.shape), list(cs.shape)]

    # ----- depth (decoded) ------------------------------------------------
    g_depth = _decoded_depth_from(g)
    c_depth = _decoded_depth_from(c)
    if g_depth is not None:
        if c_depth is None:
            checks["depth"]["pass"] = False
            failures.append("depth: candidate is missing 'depth' / 'depth_raw'")
        elif g_depth.shape != c_depth.shape:
            checks["depth"]["pass"] = False
            failures.append(
                f"depth: shape mismatch golden {list(g_depth.shape)} vs candidate {list(c_depth.shape)}"
            )
        else:
            gd = g_depth.astype(np.float64)
            cd = c_depth.astype(np.float64)
            finite = bool(np.isfinite(gd).all() and np.isfinite(cd).all())
            mask = np.isfinite(gd) & np.isfinite(cd)
            if mask.any():
                gv = gd[mask]
                cv = cd[mask]
                diff = np.abs(cv - gv)
                rel = diff / np.maximum(np.abs(gv), 1e-6)
                rel_med = float(np.median(rel))
                rel_p95 = float(np.percentile(rel, 95))
                rel_mean = float(np.mean(rel))
                max_abs = float(diff.max())
            else:
                rel_med = rel_p95 = rel_mean = max_abs = None
            metrics.update(
                depth_rel_median=_finite_float(rel_med),
                depth_rel_p95=_finite_float(rel_p95),
                depth_rel_mean=_finite_float(rel_mean),
                depth_max_abs=_finite_float(max_abs),
                depth_finite=finite,
            )
            ok = bool(finite and rel_med is not None and rel_med <= tol["depth_rel_median"])
            checks["depth"].update({"pass": ok, "metric": _finite_float(rel_med)})
            if not finite:
                failures.append("depth: non-finite values in golden or candidate")
            elif rel_med is None:
                failures.append("depth: no finite values to compare")
            elif not ok:
                failures.append(
                    f"depth: median relative error {rel_med:.5g} > tolerance {tol['depth_rel_median']:.5g}"
                )
    else:
        warnings.append("depth: golden has no depth; check skipped")

    # depth_raw / conf diagnostics (not gated)
    if g.get("depth_raw") is not None and c.get("depth_raw") is not None:
        gr = _squeeze_channel(np.asarray(_to_numpy(g["depth_raw"]), dtype=np.float64))
        cr = _squeeze_channel(np.asarray(_to_numpy(c["depth_raw"]), dtype=np.float64))
        gr, cr = _align_last_frame(gr, cr)
        if gr.shape == cr.shape and gr.size:
            metrics["depth_raw_max_abs"] = _finite_float(np.abs(cr - gr).max())
        else:
            diagnostics["depth_raw_shape_mismatch"] = [list(gr.shape), list(cr.shape)]

    g_conf = _decoded_conf_from(g)
    c_conf = _decoded_conf_from(c)
    if g_conf is not None and c_conf is not None:
        if g_conf.shape == c_conf.shape:
            gc = g_conf.astype(np.float64)
            cc = c_conf.astype(np.float64)
            mask = np.isfinite(gc) & np.isfinite(cc)
            metrics["depth_conf_finite"] = bool(np.isfinite(gc).all() and np.isfinite(cc).all())
            if mask.any():
                rel = np.abs(cc[mask] - gc[mask]) / np.maximum(np.abs(gc[mask]), 1e-6)
                metrics["depth_conf_rel_median"] = _finite_float(np.median(rel))
        else:
            diagnostics["depth_conf_shape_mismatch"] = [list(g_conf.shape), list(c_conf.shape)]
    if g.get("conf_raw") is not None and c.get("conf_raw") is not None:
        gr = _squeeze_channel(np.asarray(_to_numpy(g["conf_raw"]), dtype=np.float64))
        cr = _squeeze_channel(np.asarray(_to_numpy(c["conf_raw"]), dtype=np.float64))
        gr, cr = _align_last_frame(gr, cr)
        if gr.shape == cr.shape and gr.size:
            metrics["conf_raw_max_abs"] = _finite_float(np.abs(cr - gr).max())

    # ----- poses ----------------------------------------------------------
    g_pose = _poses_from(g)
    c_pose = _poses_from(c)
    if g_pose is not None:
        if c_pose is None:
            checks["pose_translation"]["pass"] = False
            checks["pose_rotation"]["pass"] = False
            failures.append("pose: candidate is missing 'poses_c2w' / 'pose_enc'")
        elif c_pose.shape[1:] != g_pose.shape[1:] or (
            g_pose.shape[0] != c_pose.shape[0] and g_pose.shape[0] != 1 and c_pose.shape[0] != 1
        ):
            checks["pose_translation"]["pass"] = False
            checks["pose_rotation"]["pass"] = False
            failures.append(
                f"pose: shape mismatch golden {list(g_pose.shape)} vs candidate {list(c_pose.shape)}"
            )
        else:
            pe = pose_error_detailed(g_pose, c_pose)
            metrics.update(
                pose_translation_max_m=_finite_float(pe["translation_max_m"]),
                pose_translation_mean_m=_finite_float(pe["translation_mean_m"]),
                pose_translation_rmse_m=_finite_float(pe["translation_rmse_m"]),
                pose_rotation_max_deg=_finite_float(pe["rotation_max_deg"]),
                pose_rotation_mean_deg=_finite_float(pe["rotation_mean_deg"]),
                pose_finite=bool(pe["finite"]),
            )
            ok_t = bool(pe["finite"] and pe["translation_max_m"] <= tol["pose_translation_m"])
            ok_r = bool(pe["finite"] and pe["rotation_max_deg"] <= tol["pose_rotation_deg"])
            checks["pose_translation"].update({"pass": ok_t, "metric": _finite_float(pe["translation_max_m"])})
            checks["pose_rotation"].update({"pass": ok_r, "metric": _finite_float(pe["rotation_max_deg"])})
            if not pe["finite"]:
                failures.append("pose: non-finite pose values")
            else:
                if not ok_t:
                    failures.append(
                        f"pose: translation max {pe['translation_max_m']:.5g} m > tolerance "
                        f"{tol['pose_translation_m']:.5g} m"
                    )
                if not ok_r:
                    failures.append(
                        f"pose: rotation max {pe['rotation_max_deg']:.5g} deg > tolerance "
                        f"{tol['pose_rotation_deg']:.5g} deg"
                    )
    else:
        warnings.append("pose: golden has no poses_c2w / pose_enc; check skipped")

    # pose_enc diagnostic
    if g.get("pose_enc") is not None and c.get("pose_enc") is not None:
        ge = np.asarray(_to_numpy(g["pose_enc"]), dtype=np.float64)
        ce = np.asarray(_to_numpy(c["pose_enc"]), dtype=np.float64)
        ge, ce = _align_last_frame(ge, ce)
        if ge.shape == ce.shape and ge.size:
            metrics["pose_enc_max_abs"] = _finite_float(np.abs(ce - ge).max())
        else:
            diagnostics["pose_enc_shape_mismatch"] = [list(ge.shape), list(ce.shape)]

    # intrinsics diagnostic
    if g.get("intrinsics") is not None and c.get("intrinsics") is not None:
        gi = np.asarray(_to_numpy(g["intrinsics"]), dtype=np.float64)
        ci = np.asarray(_to_numpy(c["intrinsics"]), dtype=np.float64)
        gi, ci = _align_last_frame(gi, ci)
        if gi.shape == ci.shape and gi.size:
            mask = np.isfinite(gi) & np.isfinite(ci)
            if mask.any():
                rel = np.abs(ci[mask] - gi[mask]) / np.maximum(np.abs(gi[mask]), 1e-6)
                metrics["intrinsics_rel_max"] = _finite_float(rel.max())
        else:
            diagnostics["intrinsics_shape_mismatch"] = [list(gi.shape), list(ci.shape)]

    # camera token diagnostic
    if g.get("camera_token") is not None and c.get("camera_token") is not None:
        gc = np.asarray(_to_numpy(g["camera_token"]), dtype=np.float64)
        cc = np.asarray(_to_numpy(c["camera_token"]), dtype=np.float64)
        gc, cc = _align_last_frame(gc, cc)
        if gc.shape == cc.shape and gc.size:
            metrics["camera_token_max_abs"] = _finite_float(np.abs(cc - gc).max())
        else:
            diagnostics["camera_token_shape_mismatch"] = [list(gc.shape), list(cc.shape)]

    # features (full) diagnostic
    if isinstance(g.get("features"), dict) and isinstance(c.get("features"), dict):
        layer_max: dict[str, float | None] = {}
        for layer, gv in g["features"].items():
            if layer not in c["features"]:
                continue
            ga = np.asarray(_to_numpy(gv), dtype=np.float64)
            ca = np.asarray(_to_numpy(c["features"][layer]), dtype=np.float64)
            ga, ca = _align_last_frame(ga, ca)
            if ga.shape == ca.shape and ga.size:
                layer_max[str(layer)] = _finite_float(np.abs(ca - ga).max())
            else:
                layer_max[str(layer)] = None
        if layer_max:
            vals = [v for v in layer_max.values() if v is not None]
            metrics["features_max_abs"] = max(vals) if vals else None
            diagnostics["features_max_abs_by_layer"] = layer_max

    # feature stats diagnostic (accept full features on either side by summarizing)
    def _feature_stats_of(d: dict[str, Any]) -> dict[str, np.ndarray] | None:
        fs = d.get("feature_stats")
        if isinstance(fs, dict) and fs:
            return {str(k): np.asarray(_to_numpy(v), dtype=np.float64) for k, v in fs.items()}
        feats = d.get("features")
        if isinstance(feats, dict) and feats:
            out: dict[str, np.ndarray] = {}
            for layer, v in feats.items():
                try:
                    out[str(layer)] = _tensor_stats(v).astype(np.float64)
                except Exception:
                    continue
            return out or None
        return None

    g_fs = _feature_stats_of(g)
    c_fs = _feature_stats_of(c)
    if g_fs and c_fs:
        layer_max_fs: dict[str, float | None] = {}
        for layer, gv in g_fs.items():
            if layer not in c_fs:
                continue
            ga, ca = _align_last_frame(gv, c_fs[layer])
            if ga.shape == ca.shape and ga.size:
                layer_max_fs[layer] = _finite_float(np.abs(ca - ga).max())
            else:
                layer_max_fs[layer] = None
        if layer_max_fs:
            vals = [v for v in layer_max_fs.values() if v is not None]
            metrics["features_stats_max_abs"] = max(vals) if vals else None
            diagnostics["features_stats_max_abs_by_layer"] = layer_max_fs

    evaluated = [k for k, v in checks.items() if v["pass"] is not None]
    if not evaluated:
        failures.append("no comparable gated outputs (tokens / depth / pose) present")
    overall = bool(not failures and all(v["pass"] is not False for v in checks.values()))

    return {
        "pass": overall,
        "checks": checks,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "failures": failures,
        "warnings": warnings,
        "tolerances": tol,
    }


# ---------------------------------------------------------------------------
# Reference / golden payload handling
# ---------------------------------------------------------------------------


def resolve_weights_dir(weights_dir: str | Path | None = None) -> Path:
    return Path(weights_dir).expanduser() if weights_dir else Path(C.WEIGHTS_DIR)


def _reference_module_available() -> tuple[bool, str | None]:
    try:
        spec = importlib.util.find_spec("tools.lingbot_iphone.reference")
    except Exception as exc:  # pragma: no cover - depends on broken module state
        return False, f"{type(exc).__name__}: {exc}"
    if spec is None:
        return False, "tools/lingbot_iphone/reference.py not found"
    return True, None


def ensure_reference_ready(weights_dir: str | Path | None = None) -> Path:
    """Validate directory presence only (no heavy import/load); raise SetupError."""
    reasons: list[str] = []
    ok, why = _reference_module_available()
    if not ok:
        reasons.append(f"reference module unavailable ({why})")
    wdir = resolve_weights_dir(weights_dir)
    if not wdir.is_dir():
        reasons.append(f"weights directory not found: {wdir}")
    else:
        if not (wdir / "config.json").is_file():
            reasons.append(f"missing config.json in {wdir}")
        has_weights = (
            (wdir / "model.safetensors").is_file()
            or (wdir / "model_weights.pt").is_file()
            or any(wdir.glob("*.safetensors"))
            or any(wdir.glob("*.pt"))
        )
        if not has_weights:
            reasons.append(f"missing model weights in {wdir} (expected model.safetensors or model_weights.pt)")
    upstream = Path(C.UPSTREAM_DIR)
    if not (upstream / "lingbot_map2").is_dir():
        reasons.append(
            f"upstream lingbot-map-v2 source not found at {upstream} "
            "(set LINGBOT_MAP2_SRC or clone third_party/lingbot-map-v2)"
        )
    if reasons:
        raise SetupError(
            "Reference engine unavailable:\n  - " + "\n  - ".join(reasons) + "\n\n" + SETUP_COMMANDS
        )
    return wdir


def _make_reference(weights_dir: str | Path | None, device: str, window: int, max_frames: int):
    wdir = ensure_reference_ready(weights_dir)
    try:
        import torch
        from tools.lingbot_iphone.reference import LingBotReference
    except Exception as exc:
        raise SetupError(
            f"Failed to import reference engine: {type(exc).__name__}: {exc}\n\n{SETUP_COMMANDS}"
        ) from exc
    try:
        return LingBotReference.from_weights(
            weights_dir=str(wdir),
            device=device,
            dtype=torch.float32,
            window=int(window),
            max_frames=int(max_frames),
        )
    except Exception as exc:
        raise SetupError(
            f"Failed to load LingBotReference.from_weights({wdir}, device={device!r}, "
            f"window={window}, max_frames={max_frames}): {type(exc).__name__}: {exc}"
        ) from exc


def _field(out: Any, name: str) -> Any:
    if isinstance(out, dict):
        if name in out and out[name] is not None:
            return out[name]
    else:
        val = getattr(out, name, None)
        if val is not None:
            return val
    raise AttributeError(f"reference output is missing required field {name!r}")


def _has_field(out: Any, name: str) -> bool:
    if isinstance(out, dict):
        return out.get(name) is not None
    return getattr(out, name, None) is not None


def _lookup_feature(features: Any, layer: int) -> Any:
    if isinstance(features, dict):
        for key in (layer, str(layer)):
            if key in features and features[key] is not None:
                return features[key]
    raise KeyError(f"reference features missing layer {layer}")


def _raw_map(arr: Any, label: str) -> np.ndarray:
    a = np.asarray(_to_numpy(arr), dtype=np.float32)
    if a.ndim == 3:
        a = a[:, None, :, :]
    if a.ndim != 4 or a.shape[1] != 1:
        raise ValueError(f"{label} must have shape [n,1,H,W], got {a.shape}")
    return a


def _decoded_map(arr: Any, label: str) -> np.ndarray:
    a = _squeeze_channel(np.asarray(_to_numpy(arr), dtype=np.float32))
    if a.ndim != 3:
        raise ValueError(f"{label} must have shape [n,H,W] (or [n,1,H,W]), got {a.shape}")
    return a


def _empty_accumulator() -> dict[str, list[np.ndarray]]:
    acc: dict[str, list[np.ndarray]] = {
        "token_stats": [],
        "pose_enc": [],
        "poses_c2w": [],
        "intrinsics": [],
        "depth_raw": [],
        "conf_raw": [],
        "depth": [],
        "depth_conf": [],
        "camera_token": [],
    }
    for layer in C.FEATURE_LAYERS:
        acc[f"features_stats_{layer}"] = []
    return acc


def _consume_output(
    out: Any, acc: dict[str, list[np.ndarray]], width: int, height: int
) -> np.ndarray:
    """Consume one FrameOutput (n prefix or n=1 step); return tokens [n,T,D]."""
    tokens = np.asarray(_to_numpy(_field(out, "tokens")), dtype=np.float32)
    if tokens.ndim != 3:
        raise ValueError(f"reference tokens must be [n,T,D], got {tokens.shape}")
    n = int(tokens.shape[0])
    acc["token_stats"].append(_tensor_stats(tokens))

    pose_enc = np.asarray(_to_numpy(_field(out, "pose_enc")), dtype=np.float32)
    if pose_enc.ndim == 1:
        pose_enc = pose_enc[None]
    if pose_enc.shape != (n, 9):
        raise ValueError(f"reference pose_enc must be [{n},9], got {pose_enc.shape}")
    acc["pose_enc"].append(pose_enc)

    depth_raw = _raw_map(_field(out, "depth_raw"), "depth_raw")
    conf_raw = _raw_map(_field(out, "conf_raw"), "conf_raw")
    if depth_raw.shape != (n, 1, height, width):
        raise ValueError(
            f"reference depth_raw shape {depth_raw.shape} != [{n},1,{height},{width}]"
        )
    if conf_raw.shape != (n, 1, height, width):
        raise ValueError(
            f"reference conf_raw shape {conf_raw.shape} != [{n},1,{height},{width}]"
        )
    acc["depth_raw"].append(depth_raw)
    acc["conf_raw"].append(conf_raw)

    if _has_field(out, "depth"):
        depth = _decoded_map(_field(out, "depth"), "depth")
    else:
        depth = decode_depth(depth_raw)
    if _has_field(out, "depth_conf"):
        depth_conf = _decoded_map(_field(out, "depth_conf"), "depth_conf")
    else:
        depth_conf = decode_depth_conf(conf_raw)
    if depth.shape != (n, height, width):
        raise ValueError(f"reference depth shape {depth.shape} != [{n},{height},{width}]")
    if depth_conf.shape != (n, height, width):
        raise ValueError(f"reference depth_conf shape {depth_conf.shape} != [{n},{height},{width}]")
    acc["depth"].append(depth)
    acc["depth_conf"].append(depth_conf)

    if _has_field(out, "poses_c2w"):
        poses = _pose_batch(_field(out, "poses_c2w")).astype(np.float32)
    else:
        poses = decode_pose_enc(pose_enc)[0]
    if poses.shape != (n, 4, 4):
        raise ValueError(f"reference poses_c2w must be [{n},4,4], got {poses.shape}")
    acc["poses_c2w"].append(poses)

    if _has_field(out, "intrinsics"):
        intr = np.asarray(_to_numpy(_field(out, "intrinsics")), dtype=np.float32)
    else:
        intr = decode_pose_enc(pose_enc, width, height)[1]
    if intr is None or intr.shape != (n, 3, 3):
        raise ValueError(f"reference intrinsics must be [{n},3,3], got {None if intr is None else intr.shape}")
    acc["intrinsics"].append(intr)

    features = _field(out, "features")
    if _has_field(out, "camera_token"):
        cam = np.asarray(_to_numpy(_field(out, "camera_token")), dtype=np.float32)
    else:
        cam = np.asarray(_to_numpy(_lookup_feature(features, 23)), dtype=np.float32)[:, 0, :]
    if cam.shape[0] != n:
        raise ValueError(f"reference camera_token must start with n={n}, got {cam.shape}")
    acc["camera_token"].append(cam)

    for layer in C.FEATURE_LAYERS:
        feat = np.asarray(_to_numpy(_lookup_feature(features, layer)), dtype=np.float32)
        if feat.ndim != 3 or feat.shape[0] != n:
            raise ValueError(f"reference features[{layer}] must be [n,T,D], got {feat.shape}")
        acc[f"features_stats_{layer}"].append(_tensor_stats(feat))
    return tokens


def run_reference_on_sequence(
    reference: Any,
    images: np.ndarray | str | Path,
    width: int,
    height: int,
    prefix_frames: int = C.PREFIX_FRAMES,
) -> dict[str, np.ndarray]:
    """Run the streaming reference on one fixture sequence -> golden payload dict.

    First ``prefix_frames`` frames go through ``prefill([8,3,H,W])``; remaining
    frames go through ``step(image[3,H,W])`` one at a time.  The returned dict
    holds float32 arrays: ``tokens_last`` [T,1024], ``token_stats`` [N,4],
    ``pose_enc`` [N,9], ``poses_c2w`` [N,4,4], ``intrinsics`` [N,3,3],
    ``depth_raw``/``conf_raw`` [N,1,H,W], ``depth``/``depth_conf`` [N,H,W],
    ``camera_token`` [N,2048], ``features_stats_{4,11,17,23}`` [N,4].
    """
    if not isinstance(images, np.ndarray):
        images = load_fixture_sequence(images)
    images_np = np.ascontiguousarray(images, dtype=np.float32)
    if images_np.ndim != 4 or images_np.shape[1] != 3:
        raise ValueError(f"images must be [N,3,H,W], got {images_np.shape}")
    n_frames, _, h, w = images_np.shape
    if (w, h) != (int(width), int(height)):
        raise ValueError(
            f"fixture resolution {w}x{h} does not match expected {width}x{height}"
        )
    if n_frames < prefix_frames:
        raise ValueError(f"sequence has {n_frames} frames, need at least prefix {prefix_frames}")
    if not np.isfinite(images_np).all():
        raise ValueError("images contain non-finite values")

    import torch

    if hasattr(reference, "reset"):
        reference.reset()
    acc = _empty_accumulator()
    tokens_last: np.ndarray | None = None
    with torch.inference_mode():
        prefix_out = reference.prefill(torch.from_numpy(images_np[:prefix_frames].copy()))
        tokens = _consume_output(prefix_out, acc, int(width), int(height))
        tokens_last = tokens[-1].copy()
        for i in range(prefix_frames, n_frames):
            step_out = reference.step(torch.from_numpy(images_np[i].copy()))
            tokens = _consume_output(step_out, acc, int(width), int(height))
            tokens_last = tokens[-1].copy()

    payload: dict[str, np.ndarray] = {
        "tokens_last": np.asarray(tokens_last, dtype=np.float32),
    }
    for name, chunks in acc.items():
        payload[name] = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks], axis=0)
    return payload


# ---------------------------------------------------------------------------
# Golden storage helpers
# ---------------------------------------------------------------------------

DEPTH_ARRAY_NAMES = ("depth_raw", "conf_raw", "depth", "depth_conf")
SCENE_ARRAY_NAMES = (
    "tokens_last",
    "token_stats",
    "pose_enc",
    "poses_c2w",
    "intrinsics",
    "depth_raw",
    "conf_raw",
    "depth",
    "depth_conf",
    "camera_token",
    *[f"features_stats_{layer}" for layer in C.FEATURE_LAYERS],
)


def _payload_to_compare(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert a golden/reference payload dict into compare_outputs field names."""
    out: dict[str, Any] = {}
    if "tokens" in payload and payload["tokens"] is not None:
        out["tokens"] = payload["tokens"]
    elif "tokens_last" in payload and payload["tokens_last"] is not None:
        out["tokens"] = payload["tokens_last"]
    for key in (
        "token_stats",
        "pose_enc",
        "poses_c2w",
        "intrinsics",
        "depth_raw",
        "conf_raw",
        "depth",
        "depth_conf",
        "camera_token",
    ):
        if key in payload and payload[key] is not None:
            out[key] = payload[key]
    if "features" in payload and payload["features"] is not None:
        out["features"] = payload["features"]
    feature_stats: dict[str, Any] = {}
    if isinstance(payload.get("feature_stats"), dict):
        feature_stats.update({str(k): v for k, v in payload["feature_stats"].items()})
    if isinstance(payload.get("features_stats"), dict):
        feature_stats.update({str(k): v for k, v in payload["features_stats"].items()})
    for layer in C.FEATURE_LAYERS:
        key = f"features_stats_{layer}"
        if key in payload and payload[key] is not None:
            feature_stats[str(layer)] = payload[key]
        key2 = f"feature_stats_{layer}"
        if key2 in payload and payload[key2] is not None:
            feature_stats[str(layer)] = payload[key2]
    if feature_stats:
        out["feature_stats"] = feature_stats
    return out


def _golden_scene_arrays(payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Cast payload arrays to their bounded on-disk dtypes."""
    stored: dict[str, np.ndarray] = {}
    for name in SCENE_ARRAY_NAMES:
        if name not in payload:
            continue
        arr = np.asarray(payload[name], dtype=np.float32)
        if name in DEPTH_ARRAY_NAMES:
            stored[name] = arr.astype(np.float16)
        else:
            stored[name] = arr
    return stored


def load_golden_scene(golden_npz: str | Path, scene: str) -> dict[str, np.ndarray]:
    """Load one scene's arrays from ``golden.npz`` (strips ``<scene>__`` prefix)."""
    prefix = f"{scene}__"
    with np.load(golden_npz, allow_pickle=False) as data:
        keys = [k for k in data.files if k.startswith(prefix)]
        if not keys:
            raise KeyError(f"golden npz {golden_npz} has no arrays for scene {scene!r}")
        return {k[len(prefix):]: np.array(data[k]) for k in keys}


def resolve_golden(golden: str | Path) -> dict[str, Any]:
    """Resolve a golden dir/file into ``{base_dir, meta_path, meta, npz_path}``.

    Raises SetupError if the golden is missing, malformed or a synthetic-only
    placeholder (no model outputs).
    """
    p = Path(golden).expanduser()
    if p.is_dir():
        base = p
        meta_path = base / "golden_meta.json"
        npz_path = base / "golden.npz"
    elif p.name == "golden_meta.json":
        meta_path = p
        base = p.parent
        npz_path = base / "golden.npz"
    elif p.name == "golden.npz":
        npz_path = p
        base = p.parent
        meta_path = base / "golden_meta.json"
    elif p.is_file() and p.suffix.lower() == ".npz":
        npz_path = p
        base = p.parent
        meta_path = base / "golden_meta.json"
    else:
        raise SetupError(f"Golden path not found or not a golden dir/file: {golden}")
    if not meta_path.is_file():
        raise SetupError(f"Golden metadata not found: {meta_path}")
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as exc:
        raise SetupError(f"Failed to parse golden metadata {meta_path}: {exc}") from exc
    if meta.get("synthetic_only") or meta.get("status") == "synthetic_only":
        raise SetupError(
            f"Golden directory {base} is a synthetic-only placeholder (no model outputs). "
            "Generate real golden outputs with weights:\n"
            "  python -m tools.lingbot_iphone.eval_parity golden --out <dir>"
        )
    if meta.get("status") == "nonfinite":
        raise SetupError(f"Golden {base} was generated with non-finite outputs; regenerate it.")
    if not npz_path.is_file():
        raise SetupError(
            f"Golden npz not found: {npz_path} (placeholder golden? regenerate with weights)"
        )
    return {"base_dir": base, "meta_path": meta_path, "meta": meta, "npz_path": npz_path}


def _reference_meta(weights_dir: Path | None, device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "module": "tools.lingbot_iphone.reference",
        "device": device,
        "dtype": "float32",
    }
    try:
        spec = importlib.util.find_spec("tools.lingbot_iphone.reference")
        if spec is not None and spec.origin:
            path = Path(spec.origin)
            info["module_path"] = str(path)
            info["module_sha256"] = _sha256_file(path)
        module = __import__("tools.lingbot_iphone.reference", fromlist=["*"])
        for attr in ("__version__", "VERSION", "UPSTREAM_COMMIT"):
            if hasattr(module, attr):
                info[str(attr).strip("_").lower()] = str(getattr(module, attr))
    except Exception as exc:  # pragma: no cover - depends on reference state
        info["import_error"] = f"{type(exc).__name__}: {exc}"
    info["upstream_dir"] = str(C.UPSTREAM_DIR)
    info["upstream_commit"] = _git_commit(Path(C.UPSTREAM_DIR))
    info["repo_commit"] = _git_commit(Path(C.REPO_ROOT))
    if weights_dir is not None:
        wdir = Path(weights_dir)
        info["weights_dir"] = str(wdir)
        files: dict[str, Any] = {}
        for name in ("config.json", "model.safetensors", "model_weights.pt"):
            f = wdir / name
            if f.is_file():
                files[name] = f.stat().st_size
        if files:
            info["weights_files"] = files
    return info


def _git_commit(path: Path) -> str | None:
    if not path.is_dir():
        return None
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    commit = proc.stdout.strip()
    return commit or None


# ---------------------------------------------------------------------------
# Geometry resolution
# ---------------------------------------------------------------------------


def resolve_geometry(
    config: str = "A",
    width: int | None = None,
    height: int | None = None,
    max_frames: int | None = None,
    window: int | None = None,
) -> dict[str, Any]:
    if config not in C.CONFIGS:
        raise ValueError(f"config must be one of {sorted(C.CONFIGS)}, got {config!r}")
    base = dict(C.CONFIGS[config])
    w = int(width) if width is not None else int(base["width"])
    h = int(height) if height is not None else int(base["height"])
    n = int(max_frames) if max_frames is not None else int(base["max_frames"])
    win = int(window) if window is not None else int(base["window"])
    C.validate_size(w, h)
    if n < MIN_GOLDEN_FRAMES:
        raise ValueError(f"max_frames must be >= {MIN_GOLDEN_FRAMES} for golden fixtures, got {n}")
    if n < C.PREFIX_FRAMES:
        raise ValueError(f"max_frames ({n}) must be >= prefix {C.PREFIX_FRAMES}")
    if win < 1:
        raise ValueError(f"window must be >= 1, got {win}")
    return {
        "config": config,
        "width": w,
        "height": h,
        "max_frames": n,
        "window": win,
        "patches_per_frame": C.num_patches(w, h),
        "tokens_per_frame": C.tokens_per_frame(w, h),
        "prefix_frames": C.PREFIX_FRAMES,
    }


# ---------------------------------------------------------------------------
# golden subcommand
# ---------------------------------------------------------------------------


def cmd_golden(args: argparse.Namespace) -> int:
    geom = resolve_geometry(args.config, args.width, args.height, args.max_frames, args.window)
    width, height = geom["width"], geom["height"]
    n_frames, window = geom["max_frames"], geom["window"]
    out_dir = Path(args.out).expanduser()
    seed = int(args.seed)
    device = str(args.device)
    weights_dir: Path | None = None
    if not args.synthetic_only:
        # Fail fast with setup instructions before writing anything.
        weights_dir = ensure_reference_ready(args.weights_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fixtures_meta: dict[str, Any] = {}
    fixture_images: dict[str, np.ndarray] = {}
    for scene in SCENES:
        images = generate_synthetic_sequence(width, height, n_frames, scene, seed=seed)
        path = out_dir / "fixtures" / f"{scene}.npz"
        _save_fixture(path, images, scene, seed)
        fixture_images[scene] = images
        fixtures_meta[scene] = {
            "path": f"fixtures/{scene}.npz",
            "kind": scene,
            "shape": [int(v) for v in images.shape],
            "dtype": "float32",
            "seed": seed,
        }
        fixtures_meta[scene]["sha256"] = _sha256_file(path)

    meta: dict[str, Any] = {
        "schema": GOLDEN_SCHEMA,
        "status": "synthetic_only",
        "synthetic_only": True,
        "created_utc": _utc_now(),
        "seed": seed,
        "config": {
            "name": geom["config"],
            "width": width,
            "height": height,
            "max_frames": n_frames,
            "window": window,
            "device": device,
            "dtype": "float32",
        },
        "geometry": {
            "width": width,
            "height": height,
            "patch_size": C.PATCH_SIZE,
            "patches_per_frame": geom["patches_per_frame"],
            "tokens_per_frame": geom["tokens_per_frame"],
            "feature_layers": list(C.FEATURE_LAYERS),
            "stats_columns": list(STATS_COLUMNS),
        },
        "sequence": {
            "prefix_frames": C.PREFIX_FRAMES,
            "max_frames": n_frames,
            "n_frames": n_frames,
            "window": window,
        },
        "tolerances": dict(TOLERANCES),
        "fixtures": fixtures_meta,
        "scenes": {},
        "finite": {},
        "coverage": {},
        "golden_npz": None,
        "golden_sha256": None,
        "notes": [],
    }

    # Always compute fixture-only coverage/placeholders first.
    fixture_cov: dict[str, Any] = {}
    for scene in SCENES:
        cov = _summarize_fixture(fixture_images[scene])
        fixture_cov[scene] = cov
        meta["coverage"][scene] = {"fixture": cov, "outputs": None}
        meta["scenes"][scene] = {
            "fixture": fixtures_meta[scene]["path"],
            "arrays": {},
            "finite": {},
            "coverage": {"fixture": cov, "outputs": None},
        }
        meta["finite"][scene] = {}

    if args.synthetic_only:
        meta["notes"].append(
            "Generated with --synthetic-only; no reference engine outputs were computed. "
            "Rerun without --synthetic-only (requires weights) to write golden.npz."
        )
        meta_path = _write_json(out_dir / "golden_meta.json", _round_floats(meta))
        if args.json_out:
            _write_json(args.json_out, _round_floats(meta))
        print(
            f"[eval_parity] synthetic-only fixtures written to {out_dir} "
            f"({width}x{height}, N={n_frames}, seed={seed}); placeholder report: {meta_path}"
        )
        for scene in SCENES:
            cov = fixture_cov[scene]
            print(
                f"  {scene}: fixture {cov['shape']} range=[{cov['min']:.3f},{cov['max']:.3f}] "
                f"luma_mean={cov['luminance_mean']:.3f} temporal_diff={cov['temporal_diff_mean']:.4f}"
            )
        if args.json:
            print(json.dumps(_json_safe(_round_floats(meta)), indent=2))
        return 0

    # Real golden run: load reference engine (weights were validated above).
    assert weights_dir is not None
    ref = _make_reference(weights_dir, device, window, n_frames)
    meta["reference"] = _reference_meta(weights_dir, device)
    meta["reference"]["available"] = True

    golden_arrays: dict[str, np.ndarray] = {}
    scenes_meta: dict[str, Any] = {}
    finite_summary: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    all_finite = True
    t0 = time.perf_counter()

    for scene in SCENES:
        images = fixture_images[scene]
        payload = run_reference_on_sequence(ref, images, width, height)
        stored = _golden_scene_arrays(payload)
        arrays_meta: dict[str, Any] = {}
        finite_flags: dict[str, bool] = {}
        for name, arr in stored.items():
            finite_orig = bool(np.isfinite(np.asarray(payload[name])).all())
            finite_stored = bool(np.isfinite(arr).all())
            finite_flags[name] = bool(finite_orig and finite_stored)
            if not finite_flags[name]:
                all_finite = False
            golden_arrays[f"{scene}__{name}"] = arr
            arrays_meta[name] = {
                "key": f"{scene}__{name}",
                "shape": [int(v) for v in arr.shape],
                "dtype": str(arr.dtype),
                "finite": finite_flags[name],
            }
        out_cov = _summarize_outputs(payload, width, height)
        scene_meta = {
            "fixture": fixtures_meta[scene]["path"],
            "arrays": arrays_meta,
            "finite": finite_flags,
            "coverage": {"fixture": fixture_cov[scene], "outputs": out_cov},
        }
        scenes_meta[scene] = scene_meta
        finite_summary[scene] = finite_flags
        coverage[scene] = {"fixture": fixture_cov[scene], "outputs": out_cov}
        print(
            f"[eval_parity] {scene}: depth_median={out_cov['depth']['median']:.4f} "
            f"conf_median={out_cov['depth_conf']['median']:.4f} "
            f"pose_span={out_cov['poses']['translation_span_m']:.4f} m "
            f"all_finite={out_cov['flags']['all_finite']}"
        )

    elapsed = time.perf_counter() - t0
    golden_npz = out_dir / "golden.npz"
    np.savez_compressed(golden_npz, **golden_arrays)
    meta["scenes"] = scenes_meta
    meta["finite"] = finite_summary
    meta["coverage"] = coverage
    meta["golden_npz"] = golden_npz.name
    meta["golden_sha256"] = _sha256_file(golden_npz)
    meta["elapsed_seconds"] = round(elapsed, 3)
    meta["synthetic_only"] = False
    meta["status"] = "ok" if all_finite else "nonfinite"
    if not all_finite:
        meta["notes"].append("Non-finite reference outputs detected; golden is not usable for parity.")
    meta_path = _write_json(out_dir / "golden_meta.json", _round_floats(meta))
    if args.json_out:
        _write_json(args.json_out, _round_floats(meta))
    print(
        f"[eval_parity] golden written: {golden_npz} ({golden_npz.stat().st_size / 1e6:.2f} MB) "
        f"meta={meta_path} elapsed={elapsed:.1f}s status={meta['status']}"
    )
    if args.json:
        print(json.dumps(_json_safe(_round_floats(meta)), indent=2))
    return 0 if all_finite else 1


# ---------------------------------------------------------------------------
# check subcommand
# ---------------------------------------------------------------------------


def _resolve_golden_arg(args: argparse.Namespace) -> str:
    val = getattr(args, "golden", None) or getattr(args, "golden_pos", None)
    if not val:
        raise SetupError("check requires --golden DIR_OR_FILE")
    return str(val)


def cmd_check(args: argparse.Namespace) -> int:
    golden_arg = _resolve_golden_arg(args)
    g = resolve_golden(golden_arg)
    meta = g["meta"]
    base: Path = g["base_dir"]
    try:
        cfg = meta["config"]
        seq = meta["sequence"]
        width, height = int(cfg["width"]), int(cfg["height"])
        window = int(seq["window"])
        max_frames = int(seq.get("max_frames", seq.get("n_frames", 0)))
    except Exception as exc:
        raise SetupError(f"Golden metadata {g['meta_path']} is missing config fields: {exc}") from exc

    weights_dir = ensure_reference_ready(args.weights_dir)
    device = str(cfg.get("device", "cpu"))
    ref = _make_reference(weights_dir, device, window, max_frames)

    report: dict[str, Any] = {
        "schema": PARITY_REPORT_SCHEMA,
        "command": "check",
        "created_utc": _utc_now(),
        "golden": str(base),
        "golden_meta": str(g["meta_path"]),
        "reference": _reference_meta(weights_dir, device),
        "tolerances": dict(TOLERANCES),
        "scenes": {},
        "failures": [],
        "pass": True,
    }

    all_pass = True
    for scene in meta.get("scenes", {}):
        scene_meta = meta["scenes"][scene]
        fixture_path = base / scene_meta.get("fixture", f"fixtures/{scene}.npz")
        images = load_fixture_sequence(fixture_path)
        cand_payload = run_reference_on_sequence(ref, images, width, height)
        gold_payload = load_golden_scene(g["npz_path"], scene)
        cmp = compare_outputs(
            _payload_to_compare(gold_payload), _payload_to_compare(cand_payload)
        )
        cand_finite = {
            name: bool(np.isfinite(np.asarray(arr)).all())
            for name, arr in cand_payload.items()
            if np.asarray(arr).size
        }
        report["scenes"][scene] = {
            "fixture": str(fixture_path),
            "candidate_finite": cand_finite,
            "compare": cmp,
        }
        if not cmp["pass"]:
            all_pass = False
            for failure in cmp["failures"]:
                report["failures"].append(f"{scene}: {failure}")

    report["pass"] = bool(all_pass)
    report_path = Path(args.json_out) if args.json_out else (base / "check_report.json")
    _write_json(report_path, report)

    print(f"[eval_parity] check vs golden {base}")
    for scene, entry in report["scenes"].items():
        cmp = entry["compare"]
        status = "PASS" if cmp["pass"] else "FAIL"
        m = cmp["metrics"]
        print(
            f"  [{status}] {scene}: tokens_max_abs={_fmt(m['tokens_max_abs'])} "
            f"depth_rel_median={_fmt(m['depth_rel_median'])} "
            f"pose_translation_max_m={_fmt(m['pose_translation_max_m'])} "
            f"pose_rotation_max_deg={_fmt(m['pose_rotation_max_deg'])}"
        )
        for failure in cmp["failures"]:
            print(f"      - {failure}")
    print(f"  overall: {'PASS' if all_pass else 'FAIL'}  report={report_path}")
    if args.json:
        print(json.dumps(_json_safe(report), indent=2))
    return 0 if all_pass else 1


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.3e}"
    except (TypeError, ValueError):
        return str(v)


# ---------------------------------------------------------------------------
# exported subcommand
# ---------------------------------------------------------------------------


def _ensure_coreai_runtime() -> tuple[Any, str]:
    """Return ``(run_exported_scan, module_path)`` or raise CoreAIRuntimeUnavailable."""
    if sys.platform != "darwin":
        raise CoreAIRuntimeUnavailable(
            f"{COREAI_RUNTIME_MESSAGE} (current platform: {sys.platform})"
        )
    try:
        from tools.lingbot_iphone import export_coreai
    except Exception as exc:
        raise CoreAIRuntimeUnavailable(
            f"{COREAI_RUNTIME_MESSAGE} (failed to import tools.lingbot_iphone.export_coreai: "
            f"{type(exc).__name__}: {exc})"
        ) from exc
    run_fn = getattr(export_coreai, "run_exported_scan", None)
    if run_fn is None:
        raise CoreAIRuntimeUnavailable(
            f"{COREAI_RUNTIME_MESSAGE} (export_coreai.run_exported_scan is missing)"
        )
    try:
        module_path = str(Path(export_coreai.__file__).resolve())
    except Exception:
        module_path = "tools.lingbot_iphone.export_coreai"
    return run_fn, module_path


def _discover_manifest(asset_dir: Path, manifest_arg: str | Path | None) -> Path:
    if manifest_arg:
        p = Path(manifest_arg).expanduser()
        if not p.is_file():
            raise SetupError(f"manifest not found: {p}")
        return p
    candidates = [asset_dir / "manifest.json", asset_dir.parent / "manifest.json"]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise SetupError(
        f"manifest.json not found in {asset_dir} or {asset_dir.parent}; pass --manifest PATH"
    )


def _resolve_asset_file(rel: str, manifest_root: Path, asset_dir: Path | None) -> tuple[Path | None, str | None]:
    try:
        p = manifest_mod.resolve_asset({"assets": []}, manifest_root, rel)
    except ValueError as exc:
        return None, str(exc)
    if p.exists() and (p.is_file() or p.is_dir()):
        return p, None
    if asset_dir is not None:
        for alt in (asset_dir / rel, asset_dir / Path(rel).name):
            if alt.exists() and (alt.is_file() or alt.is_dir()):
                return alt, None
    return None, f"asset not found: {rel} (looked under {manifest_root}" + (f" and {asset_dir}" if asset_dir else "") + ")"


def summarize_manifest_assets(
    manifest: dict[str, Any], manifest_root: str | Path, asset_dir: str | Path | None = None
) -> dict[str, Any]:
    """Verify manifest-listed assets on disk (bytes/sha256) and report asset sizes."""
    root = Path(manifest_root)
    adir = Path(asset_dir) if asset_dir is not None else None
    entries: list[dict[str, Any]] = []
    total_expected = 0
    total_actual = 0
    ok = True
    for asset in manifest.get("assets", []):
        rel = str(asset.get("path", ""))
        expected_bytes = asset.get("bytes")
        expected_sha = asset.get("sha256")
        resolved, error = _resolve_asset_file(rel, root, adir)
        exists = resolved is not None
        actual_bytes = manifest_mod.path_bytes(resolved) if exists else None
        size_ok = bool(exists and (expected_bytes is None or actual_bytes == int(expected_bytes)))
        sha_ok: bool | None = None
        if exists and expected_sha:
            sha_ok = manifest_mod.sha256_path(resolved) == expected_sha
        entry = {
            "path": rel,
            "resolved_path": str(resolved) if resolved else None,
            "exists": exists,
            "bytes": actual_bytes,
            "expected_bytes": int(expected_bytes) if expected_bytes is not None else None,
            "size_ok": size_ok,
            "sha256": expected_sha,
            "sha256_ok": sha_ok,
            "error": error,
        }
        if expected_bytes is not None:
            total_expected += int(expected_bytes)
        if actual_bytes is not None:
            total_actual += int(actual_bytes)
        if not exists or not size_ok or sha_ok is False:
            ok = False
            if not entry["error"]:
                if not size_ok:
                    entry["error"] = f"size mismatch: on disk {actual_bytes} != manifest {expected_bytes}"
                elif sha_ok is False:
                    entry["error"] = "sha256 mismatch"
        entries.append(entry)

    files_on_disk: list[dict[str, Any]] = []
    if adir is not None and adir.is_dir():
        seen: set[Path] = set()
        for f in sorted(adir.rglob("*.aimodel")):
            rp = f.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            try:
                rel = str(f.relative_to(adir))
            except ValueError:
                rel = f.name
            files_on_disk.append({"path": rel, "bytes": manifest_mod.path_bytes(f), "is_dir": f.is_dir()})
    disk_total = sum(int(f["bytes"]) for f in files_on_disk)
    return {
        "root": str(root),
        "asset_dir": str(adir) if adir is not None else None,
        "assets": entries,
        "asset_count": len(entries),
        "total_expected_bytes": total_expected,
        "total_actual_bytes": total_actual,
        "total_mib": total_actual / (1024.0 * 1024.0),
        "files_on_disk": files_on_disk,
        "disk_total_bytes": disk_total,
        "disk_total_mib": disk_total / (1024.0 * 1024.0),
        "ok": ok,
    }


def _function_asset_report(
    manifest: dict[str, Any], manifest_root: Path, asset_dir: Path | None
) -> dict[str, Any]:
    manifest_assets = {str(a.get("path")): a for a in manifest.get("assets", [])}
    report: dict[str, Any] = {}
    for fn in manifest.get("functions", []):
        name = str(fn.get("name"))
        rel = str(fn.get("asset", ""))
        meta_asset = manifest_assets.get(rel, {})
        resolved, error = _resolve_asset_file(rel, manifest_root, asset_dir)
        entry: dict[str, Any] = {
            "name": name,
            "entrypoint": fn.get("entrypoint"),
            "asset": rel,
            "exists": resolved is not None,
            "bytes": manifest_mod.path_bytes(resolved) if resolved is not None else None,
            "expected_bytes": meta_asset.get("bytes"),
            "sha256_ok": None,
            "inputs": len(fn.get("inputs", [])),
            "states": len(fn.get("states", [])),
            "outputs": len(fn.get("outputs", [])),
            "error": error,
        }
        if resolved is not None:
            if meta_asset.get("bytes") is not None and entry["bytes"] != int(meta_asset["bytes"]):
                entry["error"] = f"size mismatch: {entry['bytes']} != {meta_asset['bytes']}"
            elif meta_asset.get("sha256"):
                entry["sha256_ok"] = manifest_mod.sha256_path(resolved) == meta_asset["sha256"]
                if not entry["sha256_ok"]:
                    entry["error"] = "sha256 mismatch"
        report[name] = entry
    return report


def _discover_golden(asset_dir: Path) -> Path | None:
    env = os.environ.get("LINGBOT_GOLDEN_DIR")
    if env and (Path(env) / "golden_meta.json").is_file():
        return Path(env)
    candidates = [
        asset_dir / "golden",
        asset_dir.parent / "golden",
        Path(C.REPO_ROOT) / "eval" / "iphone_golden",
        Path(C.REPO_ROOT) / "eval" / "golden",
    ]
    for cand in candidates:
        if (cand / "golden_meta.json").is_file():
            return cand
    return None


def cmd_exported(args: argparse.Namespace) -> int:
    asset_dir = Path(args.asset_dir).expanduser()
    if not asset_dir.is_dir():
        raise SetupError(f"asset directory not found: {asset_dir}")
    manifest_path = _discover_manifest(asset_dir, args.manifest)
    manifest = manifest_mod.load_manifest(manifest_path)
    manifest_root = manifest_path.parent

    report: dict[str, Any] = {
        "schema": PARITY_REPORT_SCHEMA,
        "command": "exported",
        "created_utc": _utc_now(),
        "asset_dir": str(asset_dir),
        "manifest_path": str(manifest_path),
        "manifest": {
            "schema_version": manifest.get("schema_version"),
            "precision": manifest.get("precision"),
            "geometry": manifest.get("geometry"),
            "sequence": manifest.get("sequence"),
            "partition": manifest.get("partition"),
            "asset_count": len(manifest.get("assets", [])),
            "functions": [f.get("name") for f in manifest.get("functions", [])],
        },
        "runtime": {"available": False, "error": None, "platform": sys.platform},
        "assets": summarize_manifest_assets(manifest, manifest_root, asset_dir),
        "functions": _function_asset_report(manifest, manifest_root, asset_dir),
        "tolerances": dict(TOLERANCES),
        "scenes": {},
        "failures": [],
        "pass": False,
        "skipped": False,
    }

    report_path = (
        Path(args.json_out)
        if args.json_out
        else (asset_dir / "exported_parity_report.json")
    )

    def _finish(code: int, print_json: bool = False) -> int:
        try:
            _write_json(report_path, report)
        except OSError as exc:  # pragma: no cover - e.g. read-only asset dir
            print(f"[eval_parity] warning: could not write report {report_path}: {exc}", file=sys.stderr)
        if print_json:
            print(json.dumps(_json_safe(report), indent=2))
        return code

    try:
        run_fn, module_path = _ensure_coreai_runtime()
    except CoreAIRuntimeUnavailable as exc:
        report["runtime"]["error"] = str(exc)
        report["skipped"] = True
        report["pass"] = False
        report["failures"].append(str(exc))
        for entry in report["functions"].values():
            if entry.get("error"):
                report["failures"].append(f"function {entry['name']}: {entry['error']}")
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            f"[eval_parity] exported parity skipped (Core AI runtime unavailable); "
            f"manifest={manifest_path} assets={report['assets']['asset_count']} "
            f"total={report['assets']['total_mib']} MiB"
        )
        return _finish(2, print_json=getattr(args, "json", False))

    report["runtime"] = {"available": True, "error": None, "platform": sys.platform, "module_path": module_path}

    # Per-function asset failures are reported, and also fail parity.
    func_errors = {n: e["error"] for n, e in report["functions"].items() if e.get("error")}
    if func_errors or not report["assets"]["ok"]:
        for name, err in func_errors.items():
            report["failures"].append(f"function {name}: {err}")
        if not report["assets"]["ok"]:
            for a in report["assets"]["assets"]:
                if a.get("error"):
                    report["failures"].append(f"asset {a['path']}: {a['error']}")
        report["pass"] = False
        print("[eval_parity] exported parity: asset/manifest errors", file=sys.stderr)
        for f in report["failures"]:
            print(f"  - {f}", file=sys.stderr)
        return _finish(1, print_json=getattr(args, "json", False))

    golden_arg = args.golden or _discover_golden(asset_dir)
    if not golden_arg:
        raise SetupError(
            "exported parity requires --golden DIR (no golden found at "
            f"{asset_dir / 'golden'}, {asset_dir.parent / 'golden'}, or eval/golden; "
            "generate one with `eval_parity golden --out <dir>` or set LINGBOT_GOLDEN_DIR)"
        )
    g = resolve_golden(golden_arg)
    meta = g["meta"]
    base: Path = g["base_dir"]
    report["golden"] = str(base)
    cfg = meta.get("config", {})
    seq = meta.get("sequence", {})
    width, height = int(cfg.get("width", 0)), int(cfg.get("height", 0))
    manifest_geom = manifest.get("geometry", {})
    if manifest_geom.get("width") not in (None, width) or manifest_geom.get("height") not in (None, height):
        raise SetupError(
            f"manifest geometry {manifest_geom.get('width')}x{manifest_geom.get('height')} "
            f"does not match golden geometry {width}x{height}"
        )

    all_pass = True
    try:
        for scene in meta.get("scenes", {}):
            scene_entry: dict[str, Any] = {"error": None, "compare": None}
            scene_meta = meta["scenes"][scene]
            fixture_path = base / scene_meta.get("fixture", f"fixtures/{scene}.npz")
            images = load_fixture_sequence(fixture_path)
            if tuple(images.shape[2:]) != (height, width):
                scene_entry["error"] = (
                    f"fixture resolution {images.shape[2]}x{images.shape[1]} != golden {height}x{width}"
                )
                report["scenes"][scene] = scene_entry
                all_pass = False
                report["failures"].append(f"{scene}: {scene_entry['error']}")
                continue
            try:
                cand = run_fn(asset_dir, images)
            except ImportError as exc:
                raise CoreAIRuntimeUnavailable(
                    f"{COREAI_RUNTIME_MESSAGE} (runtime import error during scan: {exc})"
                ) from exc
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, (RuntimeError, NotImplementedError, ImportError)) and (
                    "coreai" in msg.lower() or "core ai" in msg.lower() or "macos" in msg.lower()
                ):
                    raise CoreAIRuntimeUnavailable(
                        f"{COREAI_RUNTIME_MESSAGE} (scan error: {msg})"
                    ) from exc
                scene_entry["error"] = msg
                report["scenes"][scene] = scene_entry
                all_pass = False
                report["failures"].append(f"{scene}: run_exported_scan failed: {msg}")
                print(f"  [FAIL] {scene}: run_exported_scan failed: {msg}")
                continue
            if not isinstance(cand, dict):
                msg = f"run_exported_scan returned {type(cand).__name__}, expected dict"
                scene_entry["error"] = msg
                report["scenes"][scene] = scene_entry
                all_pass = False
                report["failures"].append(f"{scene}: {msg}")
                print(f"  [FAIL] {scene}: {msg}")
                continue
            gold_payload = load_golden_scene(g["npz_path"], scene)
            cmp = compare_outputs(_payload_to_compare(gold_payload), cand)
            scene_entry["compare"] = cmp
            report["scenes"][scene] = scene_entry
            if not cmp["pass"]:
                all_pass = False
                for failure in cmp["failures"]:
                    report["failures"].append(f"{scene}: {failure}")
    except CoreAIRuntimeUnavailable as exc:
        report["runtime"]["available"] = False
        report["runtime"]["error"] = str(exc)
        report["skipped"] = True
        report["pass"] = False
        report["failures"].append(str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return _finish(2, print_json=getattr(args, "json", False))

    report["pass"] = bool(all_pass)
    print(
        f"[eval_parity] exported parity vs golden {base} (precision={manifest.get('precision')}, "
        f"{report['assets']['total_mib']} MiB across {report['assets']['asset_count']} assets)"
    )
    for scene, entry in report["scenes"].items():
        cmp = entry.get("compare")
        if cmp is None:
            print(f"  [FAIL] {scene}: {entry.get('error')}")
            continue
        status = "PASS" if cmp["pass"] else "FAIL"
        m = cmp["metrics"]
        print(
            f"  [{status}] {scene}: tokens_max_abs={_fmt(m['tokens_max_abs'])} "
            f"depth_rel_median={_fmt(m['depth_rel_median'])} "
            f"pose_translation_max_m={_fmt(m['pose_translation_max_m'])} "
            f"pose_rotation_max_deg={_fmt(m['pose_rotation_max_deg'])}"
        )
        for failure in cmp["failures"]:
            print(f"      - {failure}")
    print(f"  overall: {'PASS' if report['pass'] else 'FAIL'}  report={report_path}")
    return _finish(0 if report["pass"] else 1, print_json=getattr(args, "json", False))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.lingbot_iphone.eval_parity",
        description=(
            "Golden fixtures + parity evaluation for LingBot-Map 2.0 on iPhone "
            "(reference PyTorch vs exported Core AI assets)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser(
        "golden",
        help="Generate synthetic fixtures and golden reference outputs (or fixtures only with --synthetic-only).",
    )
    g.add_argument("--out", required=True, help="Output directory for fixtures/, golden.npz and golden_meta.json")
    g.add_argument("--weights-dir", default=None, help="Local lingbot-map-v2-base-streaming weights dir (default: LINGBOT_WEIGHTS_DIR or models/...)")
    g.add_argument("--config", choices=sorted(C.CONFIGS.keys()), default="A", help="Base config A/B/C (default: A)")
    g.add_argument("--width", type=int, default=None, help="Override width (multiple of 16)")
    g.add_argument("--height", type=int, default=None, help="Override height (multiple of 16)")
    g.add_argument("--max-frames", type=int, default=None, help="Override number of frames N (>=12; default config max_frames)")
    g.add_argument("--window", type=int, default=None, help="Override sliding window W")
    g.add_argument("--device", default="cpu", help="Reference device (default: cpu)")
    g.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Fixture RNG seed (default: {DEFAULT_SEED})")
    g.add_argument("--synthetic-only", action="store_true", help="Write fixtures + placeholder report without weights/reference")
    g.add_argument("--report", "--json-out", dest="json_out", default=None, help="Optional extra report JSON path (alias: --json-out)")
    g.add_argument("--json", action="store_true", help="Also print the JSON report to stdout")
    g.set_defaults(func=cmd_golden)

    c = sub.add_parser(
        "check",
        help="Rerun the reference engine on stored fixtures and compare to golden (section 7 tolerances).",
    )
    c.add_argument("--golden", default=None, help="Golden directory (or golden.npz / golden_meta.json)")
    c.add_argument("golden_pos", nargs="?", default=None, help="Golden directory (positional alternative to --golden)")
    c.add_argument("--weights-dir", default=None, help="Local weights dir (default: LINGBOT_WEIGHTS_DIR or models/...)")
    c.add_argument("--report", "--json-out", dest="json_out", default=None, help="Report JSON output path (default: <golden>/check_report.json)")
    c.add_argument("--json", action="store_true", help="Also print the JSON report to stdout")
    c.set_defaults(func=cmd_check)

    e = sub.add_parser(
        "exported",
        help="Run exported Core AI assets via run_exported_scan and compare to golden (macOS 27 + Core AI runtime).",
    )
    e.add_argument("--asset-dir", required=True, help="Directory containing exported .aimodel assets (and usually manifest.json)")
    e.add_argument("--golden", default=None, help="Golden directory (default: discovered next to assets / eval/golden, or LINGBOT_GOLDEN_DIR)")
    e.add_argument("--manifest", default=None, help="manifest.json path (default: <asset-dir>/manifest.json or its parent)")
    e.add_argument("--json-out", "--report", dest="json_out", default=None, help="Report JSON output path (default: <asset-dir>/exported_parity_report.json)")
    e.add_argument("--json", action="store_true", help="Also print the JSON report to stdout")
    e.set_defaults(func=cmd_exported)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CoreAIRuntimeUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except SetupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
