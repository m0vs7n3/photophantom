"""Core AI / torch.export partitioning for LingBot-Map 2.0 Base Streaming (iPhone).

This module turns the upstream ``NativeModel`` (DINOv3 frame encoder + 24
frame/global transformer layers + Camera4 head + DPT depth head) into a small
set of fixed-shape, export-friendly ``nn.Module`` wrappers matching the frozen
contract in ``tools/lingbot_iphone/INTERFACES.md`` and the canonical manifest
functions in ``tools/lingbot_iphone/constants.py``:

* ``frame_encoder``            images [n,3,H,W] -> DINOv3 patch tokens [n,P,1024]
* ``stream_chunk_{k}_prefill`` k=0..5, n=8  (prefix bidirectional attention; writes caches)
* ``stream_chunk_{k}_step``    k=0..5, n=1  (streaming attention over updated caches)
* ``camera_head``              camera tokens [n,2048] + mask [n,n] -> raw pose [n,9]
* ``depth_head``               4 feature maps [n,T,2048] + images [n,3,H,W] -> raw depth/conf

All graph inputs/outputs are real float tensors (never complex). RoPE tables are
computed by host helpers in this module (``frame_rope_cos_sin`` /
``global_rope_cos_sin``) and supplied as inputs.

Cache state design (see ``CACHE_LAYOUT_DESCRIPTION`` and manifest ``extra``):

* Each 4-layer chunk owns 8 registered buffers, one K and one V per global layer,
  named ``k_l{layer}`` / ``v_l{layer}`` (global layer index), shape
  ``[NUM_HEADS, padded_capacity, HEAD_DIM]`` (16 x cap x 64; token axis = 1).
* Buffer capacity is ``cache_token_counts()["padded_total_capacity"]``.
* Active token layout along axis 1:
  ``prefix_patches (8*P, chronological) | window_patches (W*P, newest frame first)
  | special_tokens (5*N_max, newest frame first) | zero padding``.
* Updates use only static concat+slice and a full-buffer ``copy_`` (no dynamic
  gather/scatter/roll). Because attention is permutation invariant over keys,
  newest-first window/special blocks let every step use the same static graph
  and a host-supplied additive attention mask.
* ``prefill`` overwrites all slots (prefix patches, window zeros, specials
  newest-first, zero padding), so host buffers may be fresh zeros per scan.
* ``step`` keeps the prefix untouched, shifts a new frame into the front of the
  window and special blocks (dropping the oldest window frame / unused padding),
  and attends with ``attn_mask`` [1,1,T,cap] (0 valid, -1e4 masked) built by
  ``build_step_attn_mask(committed_after=frame_index+1, ...)``.

``coreai_torch`` / ``coreai`` are imported lazily inside functions so importing
this module and ``--help`` / dry-run checks work on Linux without Core AI.
Core AI conversion requires macOS 27+ (Apple silicon) with ``coreai-torch``
installed (which brings in ``coreai.runtime`` / ``coreai.authoring``).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone import manifest as M
from tools.lingbot_iphone.fetch_weights import find_weights_dir, verify_checkpoint

__all__ = [
    "FrameEncoderModule",
    "StreamChunkModule",
    "StreamChunkPrefillModule",
    "StreamChunkStepModule",
    "CameraHeadModule",
    "DepthHeadModule",
    "build_export_modules",
    "load_native_model",
    "load_special_tokens",
    "write_specials_bin",
    "specials_manifest_entry",
    "frame_rope_cos_sin",
    "global_rope_cos_sin",
    "apply_rope_dino",
    "apply_rope_pairs",
    "build_step_attn_mask",
    "build_camera_attn_mask",
    "prepare_rope_placeholders",
    "build_frame_tokens",
    "activate_pose_raw",
    "decode_depth_conf",
    "example_inputs_for",
    "pending_manifest_for_modules",
    "run_dry_check",
    "export_all",
    "run_exported_scan",
    "CoreAIUnavailableError",
    "CACHE_LAYOUT_DESCRIPTION",
]

PRECISION_TO_TORCH = {
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}
TORCH_TO_DTYPE_STR = {torch.float16: "float16", torch.float32: "float32", torch.float64: "float64"}
DEFAULT_MASKED_VALUE = -1e4

COREAI_INSTALL_HINT = (
    "Core AI conversion requires macOS 27+ on Apple silicon with `coreai-torch` installed.\n"
    "On the Mac (M5, macOS 27, Xcode 27):\n"
    "  python3 -m pip install -U coreai-torch coreai-opt\n"
    "  # or install from the Apple releases / source repo: https://github.com/apple/coreai-torch\n"
    "  # verify: python3 -c \"import coreai_torch, coreai; print(coreai_torch.__version__)\"\n"
    "Then re-run:\n"
    "  python -m tools.lingbot_iphone.export_coreai --weights-dir models/lingbot-map-v2-base-streaming \\\n"
    "      --out-dir models/iphone_lingbot2/fp16 --precision fp16 --config A\n"
    "On Linux / without Core AI use the PyTorch-only check:\n"
    "  python -m tools.lingbot_iphone.export_coreai --dry-run --config A"
)

CACHE_LAYOUT_DESCRIPTION: dict[str, Any] = {
    "token_axis": 1,
    "layout": [
        "prefix_patches (8*P, chronological frames 0..7)",
        "window_patches (W*P, newest frame first)",
        "special_tokens (5*N_max, newest frame first; 5 specials per frame in cam,reg0..3 order)",
        "zero padding to cache_token_counts()['padded_total_capacity']",
    ],
    "state_names_per_chunk": "k_l{global_layer}, v_l{global_layer} for the chunk's 4 layers (8 states)",
    "state_dtype": "float16 for precision=fp16, float32 for precision=fp32",
    "prefill_update": "overwrites all slots from the 8-frame batch; window+padding zeroed",
    "step_update": "prefix unchanged; window=cat([new_patches, old_window])[:, :W*P]; special=cat([new_specials, old_special])[:, :5*N_max]; static concat+slice",
    "step_attn_mask_input": "[1,1,T,cap] additive float mask (0 valid, -1e4 masked); build with build_step_attn_mask(committed_after=frame_index+1, ...)",
    "note": "window/special newest-first ordering is equivalent to upstream chronological ordering because SDPA is permutation invariant over keys and the mask uses the same layout",
}


class CoreAIUnavailableError(ImportError):
    """Raised when Core AI runtime / coreai-torch is not importable."""


# ---------------------------------------------------------------------------
# Guarded Core AI imports
# ---------------------------------------------------------------------------

def _import_coreai_torch():
    try:
        import coreai_torch  # type: ignore
    except ImportError as exc:
        raise CoreAIUnavailableError(
            "coreai_torch is not installed in this Python environment "
            f"({type(exc).__name__}: {exc}).\n{COREAI_INSTALL_HINT}"
        ) from exc
    return coreai_torch


def _require_coreai_runtime():
    try:
        from coreai.authoring import AIModelAsset  # type: ignore
        from coreai.runtime import NDArray  # type: ignore
    except ImportError as exc:
        raise CoreAIUnavailableError(
            "Core AI runtime (`coreai.authoring` / `coreai.runtime`) is not available "
            f"in this Python environment ({type(exc).__name__}: {exc}).\n"
            "It ships with `coreai-torch` on macOS 27+ / Apple silicon. "
            "On Linux use the PyTorch reference and exported parity helpers instead.\n"
            + COREAI_INSTALL_HINT
        ) from exc
    return AIModelAsset, NDArray


# ---------------------------------------------------------------------------
# Pure math / RoPE / mask / decode helpers (no weights, CPU/GPU, export-safe)
# ---------------------------------------------------------------------------

def _fhw_dim(head_dim: int) -> tuple[int, int, int]:
    """Temporal/spatial split of head_dim used by upstream WanRotaryPosEmbed."""
    if head_dim == 64:
        return 20, 22, 22  # upstream Aggregator default fhw_dim=[20,22,22]
    t = (head_dim // 4) // 2 * 2
    h = ((head_dim - t) // 2) // 2 * 2
    w = head_dim - t - h
    if t <= 0 or h <= 0 or w <= 0 or w % 2 or h % 2 or t % 2:
        raise ValueError(f"unsupported head_dim for pair RoPE: {head_dim}")
    return t, h, w


def _dino_periods(head_dim: int, base: float = 100.0) -> torch.Tensor:
    return base ** (2.0 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2))


def build_frame_positions(width: int, height: int, frames: int = 1, *, device: str | torch.device = "cpu") -> torch.Tensor:
    """DINOv3/aggregator positions [frames, T, 2]: 5 zero specials + (y+1,x+1) patches."""
    gw, gh = C.grid_size(width, height)
    y = torch.arange(gh, device=device)
    x = torch.arange(gw, device=device)
    pos = torch.cartesian_prod(y, x) + 1  # y-major (matches PositionGetter.cartesian_prod)
    pos = torch.cat([torch.zeros(C.SPECIAL_TOKENS, 2, dtype=pos.dtype, device=device), pos], dim=0)
    return pos.unsqueeze(0).expand(frames, -1, -1).clone()


def frame_rope_cos_sin(
    width: int,
    height: int,
    frames: int = 1,
    *,
    head_dim: int = C.HEAD_DIM,
    base: float = 100.0,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real DINOv3 frame-attention RoPE tables, each ``[frames, T, head_dim]``.

    Layout matches upstream ``DinoV3RotaryPositionEmbedding2D`` / DINOv3
    ``RopePositionEmbedding``: special tokens (positions (0,0)) get cos=1, sin=0;
    patch tokens use max(H,W) normalized centres with half/half rotation
    (``apply_rope_dino`` uses rotate-half + chunk(2)).
    """
    C.validate_size(width, height)
    positions = build_frame_positions(width, height, 1, device=device)[0]  # [T,2]
    is_patch = (positions > 0).all(dim=-1)
    max_hw = float(max(C.grid_size(width, height)))  # grid is (gw, gh)
    coords = 2.0 * (positions.float() - 0.5) / max_hw - 1.0
    periods = _dino_periods(head_dim, base).to(device=device)
    angles = (2.0 * math.pi * coords[..., None] / periods).flatten(-2)  # [T, head_dim/2]
    angles = torch.cat([angles, angles], dim=-1)  # upstream .tile(2) along last dim
    cos = torch.where(is_patch[:, None], torch.cos(angles), torch.ones_like(angles))
    sin = torch.where(is_patch[:, None], torch.sin(angles), torch.zeros_like(angles))
    cos = cos.unsqueeze(0).expand(frames, -1, -1).to(dtype=dtype).contiguous()
    sin = sin.unsqueeze(0).expand(frames, -1, -1).to(dtype=dtype).contiguous()
    return cos, sin


def _1d_complex_freqs(dim: int, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Upstream get_1d_rotary_pos_embed(use_real=False) as complex128 [len(pos), dim//2]."""
    k = torch.arange(dim // 2, dtype=torch.float64, device=pos.device)
    inv = 1.0 / (theta ** (2.0 * k / float(dim)))
    angles = torch.outer(pos.to(torch.float64), inv)
    return torch.polar(torch.ones_like(angles), angles)


def global_rope_cos_sin(
    f_start: int,
    frames: int,
    width: int,
    height: int,
    *,
    head_dim: int = C.HEAD_DIM,
    theta: float = 10000.0,
    patch_start_idx: int = C.SPECIAL_TOKENS,
    max_seq_len: int = 1024,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real global-block RoPE tables in *natural* order ``[frames, T, head_dim]``.

    Matches upstream ``WanRotaryPosEmbed(spatial_normalize_coords="max")``:

    * temporal frequency table indexed by absolute frame number ``f``;
    * special token h/w phases use discrete table indices ``0..4``;
    * patch h/w phases use max(grid_h, grid_w) normalized continuous centres.

    The complex phase ``exp(i * angle_k)`` is converted to an adjacent-pair
    real convention: ``cos[2k]=cos[2k+1]=cos(angle_k)`` and
    ``sin[2k]=-sin(angle_k), sin[2k+1]=+sin(angle_k)``. The module then applies
    ``x*cos + swap_adjacent_pairs(x)*sin`` (``apply_rope_pairs``), which is
    exactly complex multiplication on adjacent channel pairs without complex
    tensors in the graph.
    """
    C.validate_size(width, height)
    if frames <= 0:
        raise ValueError("frames must be positive")
    if f_start < 0 or f_start + frames > max_seq_len:
        raise ValueError(f"frame range [{f_start}, {f_start + frames}) exceeds max_seq_len={max_seq_len}")
    gw, gh = C.grid_size(width, height)
    P = gw * gh
    T = P + patch_start_idx
    t_dim, h_dim, w_dim = _fhw_dim(head_dim)
    seq = torch.arange(max_seq_len, dtype=torch.float64, device=device)
    t_table = _1d_complex_freqs(t_dim, seq, theta)  # [max_seq_len, t_dim/2]
    h_table = _1d_complex_freqs(h_dim, seq, theta)
    w_table = _1d_complex_freqs(w_dim, seq, theta)

    coords_h = 2.0 * (torch.arange(gh, dtype=torch.float64, device=device) + 0.5) / float(max(gh, gw)) - 1.0
    coords_w = 2.0 * (torch.arange(gw, dtype=torch.float64, device=device) + 0.5) / float(max(gh, gw)) - 1.0
    h_space = _1d_complex_freqs(h_dim, coords_h, theta)  # [gh, h_dim/2]
    w_space = _1d_complex_freqs(w_dim, coords_w, theta)  # [gw, w_dim/2]

    rows = []
    for offset in range(frames):
        f = f_start + offset
        tf = t_table[f]  # [t_dim/2]
        # Build all special rows in one shot: t_f repeated, h_table[0..s), w_table[0..s)
        sp_t = tf.unsqueeze(0).expand(patch_start_idx, -1)
        sp_h = h_table[:patch_start_idx]
        sp_w = w_table[:patch_start_idx]
        sp = torch.cat([sp_t, sp_h, sp_w], dim=-1)  # [s, head_dim/2]
        # Patches: [gh, gw, head_dim/2]
        pa_t = tf.view(1, 1, -1).expand(gh, gw, -1)
        pa_h = h_space.view(gh, 1, -1).expand(gh, gw, -1)
        pa_w = w_space.view(1, gw, -1).expand(gh, gw, -1)
        patches = torch.cat([pa_t, pa_h, pa_w], dim=-1).reshape(P, -1)
        rows.append(torch.cat([sp, patches], dim=0))  # [T, head_dim/2]
    freqs = torch.stack(rows, dim=0)  # [frames, T, head_dim/2] complex128
    real = freqs.real
    imag = freqs.imag
    cos = real.repeat_interleave(2, dim=-1)  # [c0,c0,c1,c1,...]
    sin = torch.stack((-imag, imag), dim=-1).flatten(-2)  # [-s0,+s0,-s1,+s1,...]
    return cos.to(dtype=dtype).contiguous(), sin.to(dtype=dtype).contiguous()


def prepare_rope_placeholders(
    width: int,
    height: int,
    window: int,
    max_frames: int,
    phase: str,
    frame_index: int | None = None,
    *,
    head_dim: int = C.HEAD_DIM,
    dtype: torch.dtype = torch.float32,
    table_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Build all RoPE (and step mask) inputs for a stream chunk call.

    ``phase="prefill"``: frames 0..7 (f_start=0), n=8.
    ``phase="step"``: single frame ``frame_index`` (>=8); includes ``attn_mask``
    from ``build_step_attn_mask(frame_index + 1, ...)``.

    Returns keys ``frame_rope_cos``, ``frame_rope_sin``, ``global_rope_cos``,
    ``global_rope_sin`` (float32 per manifest; ``table_dtype`` override) and for
    step ``attn_mask`` in ``dtype`` (use the model compute dtype, e.g. float16
    for fp16 assets).
    """
    if phase == "prefill":
        frames = C.PREFIX_FRAMES
        f_start = 0
    elif phase == "step":
        if frame_index is None or int(frame_index) < C.PREFIX_FRAMES or int(frame_index) >= max_frames:
            raise ValueError(f"step frame_index must be in [{C.PREFIX_FRAMES}, {max_frames - 1}], got {frame_index}")
        frames = 1
        f_start = int(frame_index)
    else:
        raise ValueError(f"phase must be 'prefill' or 'step', got {phase!r}")
    fcos, fsin = frame_rope_cos_sin(width, height, frames=frames, head_dim=head_dim,
                                    dtype=table_dtype, device=device)
    gcos, gsin = global_rope_cos_sin(f_start, frames, width, height, head_dim=head_dim,
                                     dtype=table_dtype, device=device)
    out = {
        "frame_rope_cos": fcos,
        "frame_rope_sin": fsin,
        "global_rope_cos": gcos,
        "global_rope_sin": gsin,
    }
    if phase == "step":
        out["attn_mask"] = build_step_attn_mask(
            f_start + 1, width, height, window=window, max_frames=max_frames, dtype=dtype, device=device
        )
    return out


def apply_rope_dino(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE (chunk(2)) used by DINOv3 and aggregator frame blocks.

    Rotation accumulates in float32 and casts back to ``x.dtype`` (matches
    upstream DINOv3 ``SelfAttention.apply_rope`` / ``RopePositionEmbedding``).
    """
    out_dtype = x.dtype
    if x.dtype != torch.float32:
        xf = x.float()
        cos = cos.float()
        sin = sin.float()
        out = xf * cos + _rotate_half(xf) * sin
        return out.to(out_dtype)
    return x * cos + _rotate_half(x) * sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _swap_adjacent_pairs(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    pairs = x.reshape(*x.shape[:-1], half, 2)
    a = pairs[..., 0]
    b = pairs[..., 1]
    # cat of stacked list (avoids aten.stack; only reshape/slice/unsqueeze/cat)
    return torch.cat([b.unsqueeze(-1), a.unsqueeze(-1)], dim=-1).reshape(x.shape)


def apply_rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply pair-convention global RoPE: ``x*cos + swap_pairs(x)*sin``.

    Rotation accumulates in float32 and casts back to ``x.dtype`` (matches
    upstream ``apply_rotary_emb`` complex64 work-in-float32 semantics).
    """
    out_dtype = x.dtype
    if x.dtype != torch.float32:
        xf = x.float()
        cos = cos.float()
        sin = sin.float()
        out = xf * cos + _swap_adjacent_pairs(xf) * sin
        return out.to(out_dtype)
    return x * cos + _swap_adjacent_pairs(x) * sin


def _mlp_eval(mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Export-clean Mlp forward (drops zero-probability Dropout ops)."""
    x = mlp.fc1(x)
    x = mlp.act(x)
    x = mlp.fc2(x)
    return x


def build_step_attn_mask(
    committed_after: int,
    width: int,
    height: int,
    *,
    window: int = C.DEFAULT_WINDOW,
    max_frames: int = C.DEFAULT_MAX_FRAMES,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    masked_value: float = DEFAULT_MASKED_VALUE,
) -> torch.Tensor:
    """Additive SDPA mask ``[1,1,T,cap]`` for ``stream_chunk_k_step``.

    ``committed_after`` is the number of frames committed *after* this step,
    i.e. ``frame_index + 1`` for a 0-based online frame index >= 8.
    Valid keys: all prefix patches, first ``min(W, committed_after-8)*P`` window
    slots, first ``committed_after*5`` special slots; everything else is masked.
    """
    n = int(committed_after)
    if n <= C.PREFIX_FRAMES or n > max_frames:
        raise ValueError(f"committed_after must be in ({C.PREFIX_FRAMES}, {max_frames}], got {n}")
    counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
    T = counts["tokens_per_frame"]
    P = counts["patches_per_frame"]
    cap = counts["padded_total_capacity"]
    prefix = counts["prefix_patch_slots"]
    win_slots = counts["window_patch_slots"]
    spec_slots = counts["special_slots"]
    valid = torch.zeros(cap, dtype=torch.bool, device=device)
    valid[:prefix] = True
    win_frames = min(max(n - C.PREFIX_FRAMES, 0), window)
    valid[prefix:prefix + win_frames * P] = True
    spec_start = prefix + win_slots
    valid[spec_start:spec_start + min(n, max_frames) * C.SPECIAL_TOKENS] = True
    mask = torch.where(valid, torch.zeros((), dtype=dtype, device=device),
                       torch.full((), float(masked_value), dtype=dtype, device=device))
    return mask.view(1, 1, 1, cap).expand(1, 1, T, cap).contiguous()


def build_camera_attn_mask(
    num_frames: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    masked_value: float = DEFAULT_MASKED_VALUE,
) -> torch.Tensor:
    """Prefix-causal ``[N,N]`` additive mask for batched ``camera_head``.

    Prefix frames 0..7 attend all prefix frames (bidirectional); online frame
    i >= 8 attends all frames j <= i (including the prefix). This exactly
    reproduces upstream streaming camera attention accumulated across calls.
    """
    n = int(num_frames)
    if n <= 0:
        raise ValueError("num_frames must be positive")
    i = torch.arange(n, device=device).view(n, 1)
    j = torch.arange(n, device=device).view(1, n)
    allowed = (j <= i) | (j < C.PREFIX_FRAMES)
    return torch.where(
        allowed,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float(masked_value), dtype=dtype, device=device),
    ).contiguous()


def build_frame_tokens(
    patches: torch.Tensor,
    camera_template: torch.Tensor,
    register_template: torch.Tensor,
    start: int = 0,
) -> torch.Tensor:
    """Assemble natural-order tokens ``[n,T,1024]`` (5 specials then P patches).

    ``patches`` is ``[n,P,D]`` from ``frame_encoder``. ``camera_template`` is
    ``[2,1,D]`` and ``register_template`` is ``[2,4,D]`` (indices along dim 0:
    variant 0 = first frame of the start=0 prefix, variant 1 = all other
    frames), exactly matching upstream ``Aggregator.embed``.
    """
    cam = camera_template if camera_template.ndim == 3 else camera_template.squeeze(0)
    reg = register_template if register_template.ndim == 3 else register_template.squeeze(0)
    n = patches.shape[0]
    if start == 0:
        if n == 1:
            cam_v = cam[0:1]
            reg_v = reg[0:1]
        else:
            cam_v = torch.cat([cam[0:1], cam[1:2].expand(n - 1, -1, -1)], dim=0)
            reg_v = torch.cat([reg[0:1], reg[1:2].expand(n - 1, -1, -1)], dim=0)
    else:
        cam_v = cam[1:2].expand(n, -1, -1)
        reg_v = reg[1:2].expand(n, -1, -1)
    return torch.cat([cam_v, reg_v, patches], dim=1)


def activate_pose_raw(pose_raw: torch.Tensor) -> torch.Tensor:
    """Host activation for raw camera pose: identity on 0:7, ReLU on 7:9 (fov)."""
    return torch.cat([pose_raw[..., :7], F.relu(pose_raw[..., 7:])], dim=-1)


def decode_depth_conf(depth_raw: torch.Tensor, conf_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Host FP32 decode: depth=exp(depth_raw), conf=1+exp(conf_raw). Returns [n,H,W]."""
    d = depth_raw.float()
    c = conf_raw.float()
    if d.ndim == 4 and d.shape[1] == 1:
        d = d[:, 0]
    if c.ndim == 4 and c.shape[1] == 1:
        c = c[:, 0]
    return torch.exp(d), 1.0 + torch.exp(c)


# ---------------------------------------------------------------------------
# Weight loading helpers
# ---------------------------------------------------------------------------

def load_special_tokens(weights_dir: str | Path | None = None, dtype: torch.dtype = torch.float32):
    """Read only ``aggregator.camera_token`` / ``aggregator.register_token``.

    Returns ``(camera_template [2,1,D], register_template [2,4,D])``.
    """
    wd = find_weights_dir(weights_dir)
    cam_name = "aggregator.camera_token"
    reg_name = "aggregator.register_token"
    st_path = wd / "model.safetensors"
    if st_path.is_file():
        from safetensors import safe_open

        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for key in (cam_name, reg_name):
                if key not in keys:
                    raise KeyError(f"{key} not found in {st_path}")
            cam = f.get_tensor(cam_name)
            reg = f.get_tensor(reg_name)
    else:
        pt_path = wd / "model_weights.pt"
        data = torch.load(pt_path, map_location="cpu", mmap=True, weights_only=True)
        state = data.get("model", data) if isinstance(data, dict) else data
        cam = state[cam_name]
        reg = state[reg_name]
    cam = cam.detach().squeeze(0).to(dtype=dtype).contiguous()  # [2,1,D]
    reg = reg.detach().squeeze(0).to(dtype=dtype).contiguous()  # [2,4,D]
    return cam, reg


def specials_manifest_entry(path: str = "specials.bin") -> dict[str, Any]:
    """Manifest ``extra.specials`` metadata for the ``specials.bin`` token table."""
    d = int(C.EMBED_DIM)
    return {
        "path": str(path),
        "dtype": "float32",
        "rows": 10,
        "dim": d,
        "camera_shape": [2, 1, d],
        "register_shape": [2, 4, d],
    }


def write_specials_bin(
    weights_dir: str | Path | None = None,
    out_path: str | Path = "specials.bin",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Write the host-side special token table ``specials.bin``.

    Layout (frozen, see ``ios/INTERFACES.md``): 10 rows x 1024 float32
    little-endian = 40,960 bytes, in order ``camera[0]``, ``camera[1]``,
    ``register[0,0..3]`` (4 rows), ``register[1,0..3]`` (4 rows). The two
    variants correspond to the frame-first prefix frame (variant 0) and all
    other frames (variant 1), matching ``build_frame_tokens`` and
    ``LingBotSpecials.frameTokens``.
    """
    load_dtype = torch.float32 if dtype is None else dtype
    cam, reg = load_special_tokens(weights_dir, dtype=load_dtype)
    cam = cam.detach().to(device="cpu", dtype=torch.float32)
    reg = reg.detach().to(device="cpu", dtype=torch.float32)
    d = int(C.EMBED_DIM)
    if tuple(cam.shape) != (2, 1, d):
        raise ValueError(f"camera token template shape must be (2,1,{d}), got {tuple(cam.shape)}")
    if tuple(reg.shape) != (2, 4, d):
        raise ValueError(f"register token template shape must be (2,4,{d}), got {tuple(reg.shape)}")
    rows = torch.cat(
        [
            cam.reshape(2, d),
            reg.reshape(2, 4, d).reshape(8, d),
        ],
        dim=0,
    ).contiguous()
    if tuple(rows.shape) != (10, d):
        raise ValueError(f"specials table must be (10,{d}), got {tuple(rows.shape)}")
    import numpy as np

    arr = rows.numpy().astype("<f4", copy=False)
    data = arr.tobytes(order="C")
    expected_bytes = 10 * d * 4
    if len(data) != expected_bytes:
        raise RuntimeError(f"specials.bin layout produced {len(data)} bytes, expected {expected_bytes}")
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    info = specials_manifest_entry(out.name)
    info.update({
        "path": str(out),
        "bytes": len(data),
        "sha256": M.sha256_file(out),
        "shape": [10, d],
    })
    return info


def _materialize_native_buffers(native: Any, device: str | torch.device) -> None:
    """Restore non-checkpoint aggregator buffers created on the meta device."""
    C.ensure_upstream_on_path()
    from lingbot_map2.layers.rope import WanRotaryPosEmbed

    agg = native.aggregator
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1).to(device)
    agg._resnet_mean = mean
    agg._resnet_std = std
    old = getattr(agg, "rope3d", None)
    if old is not None and getattr(getattr(old, "freqs", None), "device", None) is not None:
        if old.freqs.device.type == "meta":
            agg.rope3d = WanRotaryPosEmbed(
                attention_head_dim=old.attention_head_dim,
                patch_size=tuple(old.patch_size),
                max_seq_len=old.max_seq_len,
                theta=old.theta,
                fhw_dim=list(old.fhw_dim),
                spatial_normalize_coords=old.spatial_normalize_coords,
            )
    # Any other meta buffers (persistent=False) are diagnosed loudly rather than left on meta.
    for name, buf in native.named_buffers():
        if buf.device.type == "meta":
            raise RuntimeError(f"uninitialized meta buffer after checkpoint load: {name}")


def _stream_state_dict_from_file(st_path: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Load a safetensors checkpoint, casting per tensor to avoid a 4.6 GB FP32 + cast peak.

    RoPE ``periods`` stays float32 (used to build host RoPE tables at full precision).
    """
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            if key.endswith("rope_embed.periods"):
                tensor = tensor.to(torch.float32)
            elif dtype != torch.float32:
                tensor = tensor.to(dtype=dtype)
            state[key] = tensor.contiguous()
    return state


def load_native_model(
    weights_dir: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
    verify_sha256: bool = False,
    max_frames: int | None = None,
    dtype: torch.dtype = torch.float32,
):
    """Instantiate upstream ``NativeModel`` and load the checkpoint on CPU/GPU.

    The module is created on the ``meta`` device and tensors are loaded directly
    in ``dtype`` via ``load_state_dict(assign=True)`` so an FP16 export never
    materializes two copies of the 4.6 GB FP32 weights. Non-persistent
    aggregator buffers (ImageNet mean/std, 3D RoPE frequencies) are restored
    after loading. Returns ``(native, cfg)`` where ``cfg`` is upstream
    ``CheckpointConfig``.
    """
    C.ensure_upstream_on_path()
    from lingbot_map2.models.gcr_base import NativeModel
    from lingbot_map2.utils.checkpoint import CheckpointConfig

    wd = find_weights_dir(weights_dir)
    verify_report = verify_checkpoint(wd, filename="model.safetensors") if verify_sha256 else None
    cfg = CheckpointConfig.read(wd / "config.json")
    st_path = wd / "model.safetensors"
    capacity = cfg.max_frames if max_frames is None else max(int(max_frames), C.PREFIX_FRAMES)
    with torch.device("meta"):
        native = NativeModel(cfg.spatial_rope, max_frames=capacity)
    if st_path.is_file():
        state = _stream_state_dict_from_file(st_path, dtype)
    else:
        pt_path = wd / "model_weights.pt"
        if not pt_path.is_file():
            raise FileNotFoundError(f"no model.safetensors or model_weights.pt in {wd}")
        data = torch.load(pt_path, map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(data, dict):
            raise ValueError("expected a model state dictionary or checkpoint dict")
        if data.get("training_mode", "causal") != "causal":
            raise ValueError("checkpoint metadata contradicts the causal configuration")
        raw_state = data.get("model", data)
        state = {}
        for key, tensor in raw_state.items():
            if key.endswith("rope_embed.periods"):
                state[key] = tensor.detach().to(torch.float32).contiguous()
            elif dtype != torch.float32:
                state[key] = tensor.detach().to(dtype=dtype).contiguous()
            else:
                state[key] = tensor.detach()
    native.load_state_dict(state, strict=True, assign=True)
    del state
    _materialize_native_buffers(native, device)
    native.eval()
    native.to(device)
    if verify_report is not None:
        setattr(native, "_lingbot_verify_report", verify_report)
    return native, cfg


# ---------------------------------------------------------------------------
# Export-friendly modules
# ---------------------------------------------------------------------------

def _linear_with_masked_bias(qkv: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """F.linear with DINOv3's LinearKMaskedBias folded at trace time."""
    bias = qkv.bias
    mask = getattr(qkv, "bias_mask", None)
    if bias is not None and mask is not None:
        bias = bias * mask.to(dtype=bias.dtype)
    return F.linear(x, qkv.weight, bias)


class FrameEncoderModule(nn.Module):
    """DINOv3 ViT-L/16 image encoder: images [n,3,H,W] -> patch tokens [n,P,1024].

    Strips the 1 CLS + 4 storage tokens after the final LayerNorm. Includes the
    aggregator's ImageNet normalization (``_resnet_mean`` / ``_resnet_std``)
    and precomputed real DINOv3 RoPE tables (no complex tensors, no dropout).
    """

    def __init__(self, encoder: nn.Module, resnet_mean: torch.Tensor, resnet_std: torch.Tensor,
                 width: int, height: int):
        super().__init__()
        C.validate_size(width, height)
        self.encoder = encoder
        self.width = int(width)
        self.height = int(height)
        gw, gh = C.grid_size(width, height)
        self.grid_wh = (gw, gh)
        self.patch_tokens = gw * gh
        self.tokens_per_frame = self.patch_tokens + C.SPECIAL_TOKENS
        self.embed_dim = int(encoder.embed_dim)
        self.num_heads = int(encoder.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.num_blocks = len(encoder.blocks)
        mean = resnet_mean.detach().reshape(1, 3, 1, 1).float().clone()
        std = resnet_std.detach().reshape(1, 3, 1, 1).float().clone()
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)
        if getattr(encoder, "rope_embed", None) is not None:
            sin, cos = encoder.rope_embed(H=gh, W=gw)
            sin32 = sin.detach().float().clone()
            cos32 = cos.detach().float().clone()
            self._dino_sin_f32 = sin32
            self._dino_cos_f32 = cos32
            self.register_buffer("dino_rope_sin", sin32.clone(), persistent=False)
            self.register_buffer("dino_rope_cos", cos32.clone(), persistent=False)
        else:
            self._dino_sin_f32 = None
            self._dino_cos_f32 = None
            self.dino_rope_sin = None
            self.dino_rope_cos = None

    def _apply(self, fn, recurse=True):
        # Keep the precomputed RoPE tables in float32 even when weights are cast to fp16.
        result = super()._apply(fn, recurse=recurse)
        if self._dino_sin_f32 is not None and "dino_rope_sin" in getattr(result, "_buffers", {}):
            dev = result._buffers["dino_rope_sin"].device
            result._buffers["dino_rope_sin"] = self._dino_sin_f32.to(device=dev)
            result._buffers["dino_rope_cos"] = self._dino_cos_f32.to(device=dev)
        return result

    def _block(self, blk: nn.Module, x: torch.Tensor) -> torch.Tensor:
        n, N, D = x.shape
        attn = blk.attn
        h = blk.norm1(x)
        qkv = _linear_with_masked_bias(attn.qkv, h)
        q, k, v = qkv.reshape(n, N, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        if getattr(attn, "q_norm", None) is not None and not isinstance(attn.q_norm, nn.Identity):
            q = attn.q_norm(q)
            k = attn.k_norm(k)
        if self.dino_rope_sin is not None:
            P = self.patch_tokens
            prefix = N - P
            sin = self.dino_rope_sin.view(1, 1, P, self.head_dim)
            cos = self.dino_rope_cos.view(1, 1, P, self.head_dim)
            q = torch.cat([q[:, :, :prefix], apply_rope_dino(q[:, :, prefix:], cos, sin)], dim=2)
            k = torch.cat([k[:, :, :prefix], apply_rope_dino(k[:, :, prefix:], cos, sin)], dim=2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, N, D)
        out = attn.proj(out)
        x = x + blk.ls1(out)
        x = x + blk.ls2(_mlp_eval(blk.mlp, blk.norm2(x)))
        return x

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        n = images.shape[0]
        enc = self.encoder
        x = (images - self.image_mean) / self.image_std
        x = enc.patch_embed.proj(x)  # [n,D,gh,gw]
        x = x.flatten(2).transpose(1, 2)  # [n,P,D]
        pe_norm = getattr(enc.patch_embed, "norm", None)
        if pe_norm is not None and not isinstance(pe_norm, nn.Identity):
            x = pe_norm(x)
        cls = enc.cls_token.expand(n, -1, -1)
        n_storage = int(getattr(enc, "n_storage_tokens", 0))
        if n_storage > 0:
            storage = enc.storage_tokens.expand(n, -1, -1)
            x = torch.cat([cls, storage, x], dim=1)
        else:
            x = torch.cat([cls, x], dim=1)
        for blk in enc.blocks:
            x = self._block(blk, x)
        x = enc.norm(x)
        return x[:, n_storage + 1:, :]


class StreamChunkModule(nn.Module):
    """4-layer streaming chunk (alternating frame block + global block) with KV buffers."""

    def __init__(
        self,
        chunk_index: int,
        frame_blocks: Sequence[nn.Module],
        global_blocks: Sequence[nn.Module],
        width: int,
        height: int,
        window: int = C.DEFAULT_WINDOW,
        max_frames: int = C.DEFAULT_MAX_FRAMES,
        *,
        mode: str = "prefill",
    ):
        super().__init__()
        C.validate_size(width, height)
        if mode not in ("prefill", "step"):
            raise ValueError(f"mode must be 'prefill' or 'step', got {mode!r}")
        if int(window) < 1:
            raise ValueError("window must be >= 1 (sliding window cache needs at least one frame)")
        if int(max_frames) < C.PREFIX_FRAMES:
            raise ValueError(f"max_frames must be >= {C.PREFIX_FRAMES}")
        self.chunk_index = int(chunk_index)
        self.layers = C.chunk_layer_indices(self.chunk_index)
        if len(frame_blocks) != len(self.layers) or len(global_blocks) != len(self.layers):
            raise ValueError(f"chunk {chunk_index} expects {len(self.layers)} frame/global blocks")
        self.mode = mode
        self.width = int(width)
        self.height = int(height)
        self.window = int(window)
        self.max_frames = int(max_frames)
        self.frame_blocks = nn.ModuleList(list(frame_blocks))
        self.global_blocks = nn.ModuleList(list(global_blocks))
        blk0 = self.frame_blocks[0]
        attn0 = blk0.attn
        self.embed_dim = int(attn0.qkv.in_features)
        self.num_heads = int(attn0.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.feature_dim = 2 * self.embed_dim
        self.grid_wh = C.grid_size(width, height)
        self.patches_per_frame = C.num_patches(width, height)
        self.tokens_per_frame = C.tokens_per_frame(width, height)
        counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
        self.prefix_patch_slots = counts["prefix_patch_slots"]
        self.window_patch_slots = counts["window_patch_slots"]
        self.special_slots = counts["special_slots"]
        self.active_slots = counts["active_total_capacity"]
        self.padded_capacity = counts["padded_total_capacity"]
        self.cache_capacity = self.padded_capacity
        self.pad_slots = self.padded_capacity - self.active_slots
        self.feature_layers = [l for l in C.FEATURE_LAYERS if l in self.layers]
        self.state_names: list[str] = []
        for layer in self.layers:
            k_name = f"k_l{layer}"
            v_name = f"v_l{layer}"
            self.register_buffer(k_name, torch.zeros(self.num_heads, self.cache_capacity, self.head_dim))
            self.register_buffer(v_name, torch.zeros(self.num_heads, self.cache_capacity, self.head_dim))
            self.state_names.extend([k_name, v_name])

    def share_caches_from(self, other: "StreamChunkModule") -> None:
        """Make this module's cache buffers alias ``other``'s buffers (host-owned state)."""
        if list(other.state_names) != list(self.state_names):
            raise ValueError("cannot share cache buffers between modules with different state names")
        for name in self.state_names:
            buf = other.get_buffer(name)
            mine = self.get_buffer(name)
            if tuple(mine.shape) != tuple(buf.shape):
                raise ValueError(f"cache shape mismatch for {name}: {mine.shape} vs {buf.shape}")
            self._buffers[name] = buf

    # -- IO metadata -------------------------------------------------------
    def input_names(self) -> list[str]:
        names = ["tokens", "frame_rope_cos", "frame_rope_sin", "global_rope_cos", "global_rope_sin"]
        if self.mode == "step":
            names.append("attn_mask")
        return names

    def output_names(self) -> list[str]:
        names = ["tokens"] + [f"feature_{l}" for l in self.feature_layers]
        if 23 in self.layers:
            names.append("camera_token")
        return names

    # -- Shared math -------------------------------------------------------
    def _project(self, attn: nn.Module, h: torch.Tensor):
        n, N, D = h.shape
        qkv = attn.qkv(h)
        q, k, v = qkv.reshape(n, N, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        return q, k, v

    def _frame_block(self, blk: nn.Module, tokens: torch.Tensor,
                     rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        n, T, D = tokens.shape
        attn = blk.attn
        h = blk.norm1(tokens)
        q, k, v = self._project(attn, h)
        cos = rope_cos.unsqueeze(1)  # [n,1,T,Dh] float32
        sin = rope_sin.unsqueeze(1)
        q = apply_rope_dino(q, cos, sin)
        k = apply_rope_dino(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, T, D)
        out = attn.proj(out)
        tokens = tokens + blk.ls1(out)
        tokens = tokens + blk.ls2(_mlp_eval(blk.mlp, blk.norm2(tokens)))
        return tokens

    def _pack_natural(self, x: torch.Tensor) -> torch.Tensor:
        """[n,T,C] natural order -> [1, n*T, C] packed: all patches then all specials."""
        n = x.shape[0]
        P = self.patches_per_frame
        s = C.SPECIAL_TOKENS
        patches = x[:, s:, :].reshape(n * P, x.shape[-1])
        specials = x[:, :s, :].reshape(n * s, x.shape[-1])
        return torch.cat([patches, specials], dim=0).unsqueeze(0)

    def _unpack_natural(self, x: torch.Tensor, n: int) -> torch.Tensor:
        """[1, n*T, C] packed -> [n,T,C] natural order."""
        P = self.patches_per_frame
        s = C.SPECIAL_TOKENS
        flat = x.squeeze(0)
        patches = flat[: n * P].reshape(n, P, x.shape[-1])
        specials = flat[n * P:].reshape(n, s, x.shape[-1])
        return torch.cat([specials, patches], dim=1)

    def _prefill_cache_value(self, packed_kv: torch.Tensor) -> torch.Tensor:
        """Build full capacity cache from prefill packed K or V [1,H,8*T,Dh]."""
        H = self.num_heads
        P = self.patches_per_frame
        s = C.SPECIAL_TOKENS
        frames = C.PREFIX_FRAMES
        flat = packed_kv.squeeze(0)  # [H, frames*T, Dh]
        prefix = flat[:, : frames * P, :]
        spec_chron = flat[:, frames * P: frames * P + frames * s, :]
        # newest-first special ordering via static slice+cat (no flip op)
        parts = []
        for fi in range(frames - 1, -1, -1):
            parts.append(spec_chron[:, fi * s:(fi + 1) * s, :])
        spec = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        win = torch.zeros((H, self.window_patch_slots, self.head_dim), dtype=flat.dtype, device=flat.device)
        sp_pad = self.special_slots - frames * s
        pieces = [prefix, win, spec]
        if sp_pad > 0:
            pieces.append(torch.zeros((H, sp_pad, self.head_dim), dtype=flat.dtype, device=flat.device))
        if self.pad_slots > 0:
            pieces.append(torch.zeros((H, self.pad_slots, self.head_dim), dtype=flat.dtype, device=flat.device))
        return torch.cat(pieces, dim=1)

    def _step_cache_value(self, old: torch.Tensor, packed_new_kv: torch.Tensor) -> torch.Tensor:
        """Static concat+slice update of one layer's cache from new packed K/V [1,H,T,Dh]."""
        P = self.patches_per_frame
        s = C.SPECIAL_TOKENS
        new = packed_new_kv.squeeze(0)  # [H,T,Dh]
        new_patch = new[:, :P, :]
        new_spec = new[:, P:P + s, :]
        prefix = old[:, :self.prefix_patch_slots, :]
        win_start = self.prefix_patch_slots
        win_end = win_start + self.window_patch_slots
        old_win = old[:, win_start:win_end, :]
        new_win = torch.cat([new_patch, old_win], dim=1)[:, :self.window_patch_slots, :]
        spec_end = win_end + self.special_slots
        old_spec = old[:, win_end:spec_end, :]
        new_spec_full = torch.cat([new_spec, old_spec], dim=1)[:, :self.special_slots, :]
        pieces = [prefix, new_win, new_spec_full]
        if self.pad_slots > 0:
            pieces.append(old[:, self.active_slots:, :])
        return torch.cat(pieces, dim=1)

    def _global_block_prefill(self, blk: nn.Module, tokens: torch.Tensor,
                              rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                              layer: int, layer_pos: int) -> torch.Tensor:
        n, T, D = tokens.shape
        packed = self._pack_natural(tokens)  # [1, n*T, D]
        rc = self._pack_natural(rope_cos).unsqueeze(1)  # [1,1,n*T,Dh]
        rs = self._pack_natural(rope_sin).unsqueeze(1)
        attn = blk.attn
        h = blk.norm1(packed)
        q, k, v = self._project(attn, h)
        q = apply_rope_pairs(q, rc, rs)
        k = apply_rope_pairs(k, rc, rs)
        # Write cache buffers for this layer (mutated registered buffers -> Core AI states).
        k_name = f"k_l{layer}"
        v_name = f"v_l{layer}"
        k_buf = self.get_buffer(k_name)
        v_buf = self.get_buffer(v_name)
        k_buf.copy_(self._prefill_cache_value(k).to(dtype=k_buf.dtype))
        v_buf.copy_(self._prefill_cache_value(v).to(dtype=v_buf.dtype))
        out = F.scaled_dot_product_attention(q, k, v)
        h_out = out.transpose(1, 2).reshape(1, n * T, D)
        h_out = packed + blk.ls1(attn.proj(h_out))
        h_out = h_out + blk.ls2(_mlp_eval(blk.mlp, blk.norm2(h_out)))
        return self._unpack_natural(h_out, n)

    def _global_block_step(self, blk: nn.Module, tokens: torch.Tensor,
                           rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                           attn_mask: torch.Tensor, layer: int) -> torch.Tensor:
        n, T, D = tokens.shape
        if n != 1:
            raise ValueError("stream_chunk step requires exactly 1 frame (n=1)")
        packed = self._pack_natural(tokens)  # [1, T, D]
        rc = self._pack_natural(rope_cos).unsqueeze(1)
        rs = self._pack_natural(rope_sin).unsqueeze(1)
        attn = blk.attn
        h = blk.norm1(packed)
        q, k, v = self._project(attn, h)
        q = apply_rope_pairs(q, rc, rs)
        k = apply_rope_pairs(k, rc, rs)
        k_name = f"k_l{layer}"
        v_name = f"v_l{layer}"
        k_buf = self.get_buffer(k_name)
        v_buf = self.get_buffer(v_name)
        k_full = self._step_cache_value(k_buf, k).to(dtype=k_buf.dtype)
        v_full = self._step_cache_value(v_buf, v).to(dtype=v_buf.dtype)
        k_buf.copy_(k_full)
        v_buf.copy_(v_full)
        mask = attn_mask.to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(q, k_full.unsqueeze(0), v_full.unsqueeze(0), attn_mask=mask)
        h_out = out.transpose(1, 2).reshape(1, T, D)
        h_out = packed + blk.ls1(attn.proj(h_out))
        h_out = h_out + blk.ls2(_mlp_eval(blk.mlp, blk.norm2(h_out)))
        return self._unpack_natural(h_out, 1)

    def _run(self, tokens: torch.Tensor, frame_rope_cos: torch.Tensor, frame_rope_sin: torch.Tensor,
             global_rope_cos: torch.Tensor, global_rope_sin: torch.Tensor,
             attn_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        expected_n = C.PREFIX_FRAMES if self.mode == "prefill" else 1
        if int(tokens.shape[0]) != expected_n:
            raise ValueError(f"{self.mode} chunk expects n={expected_n} frames, got {tokens.shape[0]}")
        if int(tokens.shape[1]) != self.tokens_per_frame:
            raise ValueError(f"expected T={self.tokens_per_frame} tokens/frame, got {tokens.shape[1]}")
        features: dict[int, torch.Tensor] = {}
        for layer_pos, (fblk, gblk) in enumerate(zip(self.frame_blocks, self.global_blocks)):
            layer = self.layers[layer_pos]
            frame_tokens = self._frame_block(fblk, tokens, frame_rope_cos, frame_rope_sin)
            if self.mode == "prefill":
                tokens = self._global_block_prefill(gblk, frame_tokens, global_rope_cos, global_rope_sin,
                                                    layer, layer_pos)
            else:
                if attn_mask is None:
                    raise ValueError("stream_chunk step requires attn_mask")
                tokens = self._global_block_step(gblk, frame_tokens, global_rope_cos, global_rope_sin,
                                                 attn_mask, layer)
            if layer in self.feature_layers:
                features[layer] = torch.cat([frame_tokens, tokens], dim=-1)
        outputs: list[torch.Tensor] = [tokens]
        for layer in self.feature_layers:
            outputs.append(features[layer])
        if 23 in self.layers:
            outputs.append(features[23][:, 0, :])
        return tuple(outputs)


class StreamChunkPrefillModule(StreamChunkModule):
    def __init__(self, chunk_index, frame_blocks, global_blocks, width, height,
                 window=C.DEFAULT_WINDOW, max_frames=C.DEFAULT_MAX_FRAMES):
        super().__init__(chunk_index, frame_blocks, global_blocks, width, height,
                         window=window, max_frames=max_frames, mode="prefill")

    def forward(self, tokens, frame_rope_cos, frame_rope_sin, global_rope_cos, global_rope_sin):
        return self._run(tokens, frame_rope_cos, frame_rope_sin, global_rope_cos, global_rope_sin, None)


class StreamChunkStepModule(StreamChunkModule):
    def __init__(self, chunk_index, frame_blocks, global_blocks, width, height,
                 window=C.DEFAULT_WINDOW, max_frames=C.DEFAULT_MAX_FRAMES):
        super().__init__(chunk_index, frame_blocks, global_blocks, width, height,
                         window=window, max_frames=max_frames, mode="step")

    def forward(self, tokens, frame_rope_cos, frame_rope_sin, global_rope_cos, global_rope_sin, attn_mask):
        return self._run(tokens, frame_rope_cos, frame_rope_sin, global_rope_cos, global_rope_sin, attn_mask)


class CameraHeadModule(nn.Module):
    """Batched Camera4 pose head with prefix-causal mask.

    Input: camera tokens ``[N,2048]`` and additive mask ``[N,N]`` (0 allowed,
    -1e4 masked; build with ``build_camera_attn_mask``). Output: raw final
    iteration pose ``[N,9]`` before ``activate_pose`` (host applies ReLU to
    dims 7: for field-of-view; dims 0:7 are linear).

    Why one batched call equals upstream streaming: upstream maintains 4
    per-iteration K/V banks appended one frame (or the 8-frame prefix) at a
    time and attends with an all-visible mask over the bank. For frame i, the
    visible keys are the prefix (bidirectional within frames 0..7) and all
    online frames <= i for i >= 8. Attention is softmax-weighted sum over keys,
    so computing all frames at once from full-sequence K/V with that
    prefix-causal mask gives identical outputs for every iteration.
    """

    def __init__(self, camera_head: nn.Module):
        super().__init__()
        self.head = camera_head
        self.dim_in = int(camera_head.token_norm.normalized_shape[0])
        self.num_iterations = int(camera_head.num_iterations)
        self.num_heads = int(camera_head.trunk[0].attn.num_heads)
        self.head_dim = self.dim_in // self.num_heads

    def _project(self, attn: nn.Module, h: torch.Tensor):
        n, N, D = h.shape
        qkv = attn.qkv(h)
        q, k, v = qkv.reshape(n, N, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        return q, k, v

    def _camera_block(self, blk: nn.Module, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn = blk.attn
        h = blk.norm1(x)
        q, k, v = self._project(attn, h)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(x.shape)
        out = attn.proj(out)
        x = x + blk.ls1(out)
        x = x + blk.ls2(_mlp_eval(blk.mlp, blk.norm2(x)))
        return x

    def forward(self, camera_tokens: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        n = camera_tokens.shape[0]
        x = self.head.token_norm(camera_tokens.unsqueeze(0))  # [1,N,D]
        mask = attn_mask.to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)  # [1,1,N,N]
        prediction = None
        for _iteration in range(self.num_iterations):
            if prediction is None:
                conditioning = self.head.empty_pose_tokens.expand(1, n, -1)
            else:
                conditioning = prediction
            shift, scale, gate = self.head.poseLN_modulation(
                self.head.embed_pose(conditioning)
            ).chunk(3, dim=-1)
            modulated = gate * (self.head.adaln_norm(x) * (1 + scale) + shift) + x
            for block in self.head.trunk:
                modulated = self._camera_block(block, modulated, mask)
            delta = _mlp_eval(self.head.pose_branch, self.head.trunk_norm(modulated))
            prediction = delta if prediction is None else prediction + delta
        return prediction.squeeze(0)  # [N,9] raw pre-activation


def _create_uv_grid_ref(width: int, height: int, aspect_ratio: float | None, omega_dtype: torch.dtype = torch.float32):
    """Copy of upstream heads.utils.create_uv_grid (CPU float32 constants)."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag_factor = (aspect_ratio**2 + 1.0) ** 0.5
    span_x = aspect_ratio / diag_factor
    span_y = 1.0 / diag_factor
    left_x = -span_x * (width - 1) / width
    right_x = span_x * (width - 1) / width
    top_y = -span_y * (height - 1) / height
    bottom_y = span_y * (height - 1) / height
    x_coords = torch.linspace(left_x, right_x, steps=width, dtype=omega_dtype)
    y_coords = torch.linspace(top_y, bottom_y, steps=height, dtype=omega_dtype)
    uu, vv = torch.meshgrid(x_coords, y_coords, indexing="xy")
    return torch.stack((uu, vv), dim=-1)  # [height, width, 2]


def _make_sincos_pos_embed_ref(embed_dim: int, pos: torch.Tensor, omega_0: float = 100.0) -> torch.Tensor:
    """Copy of upstream heads.utils.make_sincos_pos_embed (float64 compute, float32 out)."""
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega = omega / (embed_dim / 2.0)
    omega = 1.0 / omega_0**omega
    pos = pos.reshape(-1).to(torch.float64)
    out = torch.einsum("m,d->md", pos, omega)
    emb = torch.cat([torch.sin(out), torch.cos(out)], dim=1)
    return emb.float()


def _position_grid_to_embed_ref(pos_grid: torch.Tensor, embed_dim: int, omega_0: float = 100.0) -> torch.Tensor:
    H, W, grid_dim = pos_grid.shape
    assert grid_dim == 2
    pos_flat = pos_grid.reshape(-1, grid_dim)
    emb_x = _make_sincos_pos_embed_ref(embed_dim // 2, pos_flat[:, 0], omega_0)
    emb_y = _make_sincos_pos_embed_ref(embed_dim // 2, pos_flat[:, 1], omega_0)
    return torch.cat([emb_x, emb_y], dim=-1).view(H, W, embed_dim)


def _depth_pos_embed_const(grid_w: int, grid_h: int, channels: int, image_w: int, image_h: int, ratio: float = 0.1):
    uv = _create_uv_grid_ref(grid_w, grid_h, aspect_ratio=float(image_w) / float(image_h))
    emb = _position_grid_to_embed_ref(uv, channels) * ratio
    return emb.permute(2, 0, 1).contiguous()  # [channels, grid_h, grid_w]


class DepthHeadModule(nn.Module):
    """DPT depth/confidence head returning raw pre-activation logits.

    Inputs: ``feature_4, feature_11, feature_17, feature_23`` each ``[n,T,2048]``
    in natural order (specials indices 0..4 stripped via ``patch_start_idx=5``)
    and ``images`` ``[n,3,H,W]`` (only its batch size/H,W geometry is used).
    Outputs: raw logits ``depth_raw`` and ``conf_raw`` each ``[n,1,H,W]``.
    Host decode: ``depth=exp(depth_raw)``, ``conf=1+exp(conf_raw)`` in FP32.

    Replicates upstream ``DPTHead._forward_impl`` up to
    ``out = self.scratch.output_conv2(out)`` without ``activate_head`` and
    without FloatFunctional / in-place ReLU. Upsample positional embeddings are
    precomputed in float32 as constants and cast to module dtype.
    """

    def __init__(self, depth_head: nn.Module, width: int, height: int, patch_start_idx: int = C.SPECIAL_TOKENS):
        super().__init__()
        C.validate_size(width, height)
        self.head = depth_head
        self.width = int(width)
        self.height = int(height)
        self.patch_start_idx = int(patch_start_idx)
        self.grid_wh = C.grid_size(width, height)
        gw, gh = self.grid_wh
        self.patches_per_frame = gw * gh
        self.tokens_per_frame = self.patches_per_frame + self.patch_start_idx
        self.dim_in = int(depth_head.norm.normalized_shape[0])
        self.patch_size = int(depth_head.patch_size)
        if self.patch_size != C.PATCH_SIZE:
            raise ValueError(f"depth head patch_size {self.patch_size} != {C.PATCH_SIZE}")
        if not getattr(depth_head, "pos_embed", True):
            raise ValueError("DepthHeadModule expects pos_embed=True (published checkpoint)")
        out_conv2 = depth_head.scratch.output_conv2
        out_channels = int(out_conv2[-1].out_channels)
        if out_channels != 2:
            raise ValueError(f"depth head output_dim must be 2 (depth+conf), got {out_channels}")
        for idx, proj in enumerate(depth_head.projects):
            oc = int(proj.out_channels)
            pos = _depth_pos_embed_const(gw, gh, oc, self.width, self.height)
            self.register_buffer(f"pos_proj_{idx}", pos, persistent=False)
        conv1_channels = int(depth_head.scratch.output_conv1.out_channels)
        self.register_buffer(
            "pos_final",
            _depth_pos_embed_const(self.width, self.height, conv1_channels, self.width, self.height),
            persistent=False,
        )

    @staticmethod
    def _res_unit(unit: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # Upstream ResidualConvUnit uses nn.ReLU(inplace=True): the activation mutates
        # x before the residual add, so its residual is relu(x). Replicate exactly.
        xr = F.relu(x)
        out = unit.conv1(xr)
        if getattr(unit, "norm1", None) is not None:
            out = unit.norm1(out)
        out = F.relu(out)
        out = unit.conv2(out)
        if getattr(unit, "norm2", None) is not None:
            out = unit.norm2(out)
        return out + xr

    def _fusion(self, block: nn.Module, xs: Sequence[torch.Tensor], size=None) -> torch.Tensor:
        out = xs[0]
        if getattr(block, "has_residual", True):
            out = out + self._res_unit(block.resConfUnit1, xs[1])
        out = self._res_unit(block.resConfUnit2, out)
        if size is None and getattr(block, "size", None) is None:
            out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=bool(block.align_corners))
        else:
            target = block.size if size is None else size
            out = F.interpolate(out, size=target, mode="bilinear", align_corners=bool(block.align_corners))
        return block.out_conv(out)

    def forward(
        self,
        feature_4: torch.Tensor,
        feature_11: torch.Tensor,
        feature_17: torch.Tensor,
        feature_23: torch.Tensor,
        images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats = [feature_4, feature_11, feature_17, feature_23]
        n = images.shape[0]
        gw, gh = self.grid_wh
        P = self.patches_per_frame
        head = self.head
        outs = []
        for idx, feat in enumerate(feats):
            x = feat[:, self.patch_start_idx:, :]  # [n,P,C]
            x = head.norm(x)
            x = x.permute(0, 2, 1).reshape(n, self.dim_in, gh, gw)
            x = head.projects[idx](x)
            pos = self.get_buffer(f"pos_proj_{idx}")
            x = x + pos.to(dtype=x.dtype)
            x = head.resize_layers[idx](x)
            outs.append(x)
        l1, l2, l3, l4 = outs
        scratch = head.scratch
        l1 = scratch.layer1_rn(l1)
        l2 = scratch.layer2_rn(l2)
        l3 = scratch.layer3_rn(l3)
        l4 = scratch.layer4_rn(l4)
        out = self._fusion(scratch.refinenet4, [l4], size=l3.shape[-2:])
        out = self._fusion(scratch.refinenet3, [out, l3], size=l2.shape[-2:])
        out = self._fusion(scratch.refinenet2, [out, l2], size=l1.shape[-2:])
        out = self._fusion(scratch.refinenet1, [out, l1], size=None)
        out = scratch.output_conv1(out)
        out = F.interpolate(out, size=(self.height, self.width), mode="bilinear", align_corners=True)
        out = out + self.pos_final.to(dtype=out.dtype)
        oc2 = scratch.output_conv2
        out = oc2[0](out)
        out = F.relu(out)
        out = oc2[2](out)
        depth_raw = out[:, 0:1, :, :]
        conf_raw = out[:, 1:2, :, :]
        return depth_raw, conf_raw


# ---------------------------------------------------------------------------
# Build all export modules from an upstream NativeModel
# ---------------------------------------------------------------------------

def build_export_modules(
    native: nn.Module,
    cfg: Any,
    width: int | None = None,
    height: int | None = None,
    window: int = C.DEFAULT_WINDOW,
    max_frames: int = C.DEFAULT_MAX_FRAMES,
    dtype: torch.dtype | str = torch.float16,
) -> dict[str, nn.Module]:
    """Partition ``native`` into export-friendly modules keyed by manifest function name.

    ``cfg`` is the upstream ``CheckpointConfig`` (or None). Geometry defaults
    fall back to ``cfg.width`` / ``cfg.height`` if not given. NOTE: modules hold
    references to ``native``'s submodules and ``.to(dtype)`` is applied in place
    to avoid keeping duplicate 4.6 GB FP32 weights; use a freshly loaded
    ``NativeModel`` (see ``load_native_model``) or expect ``native`` to be cast.
    """
    if isinstance(dtype, str):
        if dtype not in PRECISION_TO_TORCH:
            raise ValueError(f"unsupported dtype {dtype!r}")
        dtype = PRECISION_TO_TORCH[dtype]
    if width is None:
        width = int(getattr(cfg, "width", C.CONFIGS["A"]["width"]))
    if height is None:
        height = int(getattr(cfg, "height", C.CONFIGS["A"]["height"]))
    C.validate_size(width, height)
    scale_frames = int(getattr(cfg, "scale_frames", C.PREFIX_FRAMES))
    if scale_frames != C.PREFIX_FRAMES:
        raise ValueError(f"checkpoint scale_frames={scale_frames} != {C.PREFIX_FRAMES} (prefix prefill is fixed at 8)")
    agg = native.aggregator
    modules: dict[str, nn.Module] = {}
    modules["frame_encoder"] = FrameEncoderModule(
        agg.patch_embed, agg._resnet_mean, agg._resnet_std, width, height
    )
    for chunk in range(C.NUM_CHUNKS):
        layers = C.chunk_layer_indices(chunk)
        frame_blocks = [agg.frame_blocks[l] for l in layers]
        global_blocks = [agg.global_blocks[l] for l in layers]
        modules[f"stream_chunk_{chunk}_prefill"] = StreamChunkPrefillModule(
            chunk, frame_blocks, global_blocks, width, height, window=window, max_frames=max_frames
        )
        modules[f"stream_chunk_{chunk}_step"] = StreamChunkStepModule(
            chunk, frame_blocks, global_blocks, width, height, window=window, max_frames=max_frames
        )
    modules["camera_head"] = CameraHeadModule(native.camera_head)
    modules["depth_head"] = DepthHeadModule(native.depth_head, width, height)
    if dtype != torch.float32:
        for mod in modules.values():
            mod.to(dtype=dtype)
    # Prefill and step wrappers model the same host-owned cache buffers between calls.
    for chunk in range(C.NUM_CHUNKS):
        pre = modules[f"stream_chunk_{chunk}_prefill"]
        step = modules[f"stream_chunk_{chunk}_step"]
        step.share_caches_from(pre)
    for mod in modules.values():
        mod.eval()
    return modules


# ---------------------------------------------------------------------------
# Inputs / manifests
# ---------------------------------------------------------------------------

def _state_specs(module: StreamChunkModule, dtype_str: str) -> list[dict[str, Any]]:
    return [
        M.tensor_spec(name, list(module.get_buffer(name).shape), dtype_str)
        for name in module.state_names
    ]


def function_specs_for_modules(
    modules: dict[str, nn.Module],
    width: int,
    height: int,
    window: int,
    max_frames: int,
    precision: str = "fp16",
    *,
    include_assets: bool = True,
) -> list[dict[str, Any]]:
    """Return manifest ``functions`` entries (without writing anything)."""
    dtype = PRECISION_TO_TORCH[precision]
    dtype_str = TORCH_TO_DTYPE_STR[dtype]
    P = C.num_patches(width, height)
    T = C.tokens_per_frame(width, height)
    gw, gh = C.grid_size(width, height)
    counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
    cap = counts["padded_total_capacity"]
    specs: list[dict[str, Any]] = []
    for name in C.EXPECTED_FUNCTIONS:
        mod = modules[name]
        entry: dict[str, Any] = {
            "name": name,
            "entrypoint": "main",
            "asset": f"{name}.aimodel",
            "inputs": [],
            "states": [],
            "outputs": [],
            "notes": "",
        }
        if name == "frame_encoder":
            D = int(mod.embed_dim)
            entry["inputs"] = [M.tensor_spec("images", ["n", 3, height, width], dtype_str)]
            entry["outputs"] = [M.tensor_spec("tokens", ["n", P, D], dtype_str)]
            entry["notes"] = (
                "DINOv3 ViT-L/16 patch embed + 24 blocks + norm; strips CLS+4 storage tokens; "
                "includes ImageNet normalization; frame-independent; dynamic batch dim n in [1,max_frames]."
            )
        elif isinstance(mod, StreamChunkModule):
            is_prefill = mod.mode == "prefill"
            n = C.PREFIX_FRAMES if is_prefill else 1
            D = int(mod.embed_dim)
            Dh = int(mod.head_dim)
            entry["inputs"] = [
                M.tensor_spec("tokens", [n, T, D], dtype_str),
                M.tensor_spec("frame_rope_cos", [n, T, Dh], "float32"),
                M.tensor_spec("frame_rope_sin", [n, T, Dh], "float32"),
                M.tensor_spec("global_rope_cos", [n, T, Dh], "float32"),
                M.tensor_spec("global_rope_sin", [n, T, Dh], "float32"),
            ]
            if not is_prefill:
                entry["inputs"].append(M.tensor_spec("attn_mask", [1, 1, T, cap], dtype_str))
            entry["states"] = _state_specs(mod, dtype_str)
            outputs = [M.tensor_spec("tokens", [n, T, D], dtype_str)]
            for layer in mod.feature_layers:
                outputs.append(M.tensor_spec(f"feature_{layer}", [n, T, 2 * D], dtype_str))
            if 23 in mod.layers:
                outputs.append(M.tensor_spec("camera_token", [n, 2 * D], dtype_str))
            entry["outputs"] = outputs
            entry["notes"] = (
                ("prefix prefill n=8, bidirectional attention over the 8 frames; writes all cache slots. "
                 if is_prefill else
                 "online step n=1; static concat+slice cache update; attention over prefix+window+specials "
                 "with host-supplied additive mask [1,1,T,cap] (build_step_attn_mask). ")
                + "frame_rope_cos/sin are float32 DINOv3 rotate-half tables [n,T,64]; global_rope_cos/sin are "
                "float32 adjacent-pair real tables [n,T,64] (global_rope_cos_sin); RoPE multiplication runs in "
                "float32 and casts Q/K back to the model dtype. States are registered buffers "
                "k_l{layer}/v_l{layer} shape [16,cap,64], newest-first window/special layout."
            )
            entry["chunk_index"] = mod.chunk_index
            entry["chunk_layers"] = list(mod.layers)
            entry["feature_layers"] = list(mod.feature_layers)
            entry["grid_wh"] = [gw, gh]
        elif name == "camera_head":
            D = int(mod.dim_in)
            entry["inputs"] = [
                M.tensor_spec("camera_tokens", ["n", D], dtype_str),
                M.tensor_spec("attn_mask", ["n", "n"], dtype_str),
            ]
            entry["outputs"] = [M.tensor_spec("pose_enc", ["n", 9], dtype_str)]
            entry["notes"] = (
                "4 iterations x 4 CameraBlocks with shared weights; prefix-causal additive mask "
                "[n,n] (build_camera_attn_mask: prefix 0..7 attend all prefix; frame i>=8 attends frames <=i). "
                "Output is raw final prediction pre-activate_pose; host applies ReLU to dims 7: (fov). "
                "Dynamic batch dim n in [1,max_frames]."
            )
        elif name == "depth_head":
            D = int(mod.dim_in)
            entry["inputs"] = [
                M.tensor_spec("feature_4", ["n", T, D], dtype_str),
                M.tensor_spec("feature_11", ["n", T, D], dtype_str),
                M.tensor_spec("feature_17", ["n", T, D], dtype_str),
                M.tensor_spec("feature_23", ["n", T, D], dtype_str),
                M.tensor_spec("images", ["n", 3, height, width], dtype_str),
            ]
            entry["outputs"] = [
                M.tensor_spec("depth_raw", ["n", 1, height, width], dtype_str),
                M.tensor_spec("conf_raw", ["n", 1, height, width], dtype_str),
            ]
            entry["notes"] = (
                "DPT head up to output_conv2 before activate_head; features strip 5 special tokens "
                "(patch_start_idx=5). Outputs raw pre-activation channels 0=depth, 1=conf. "
                "Host decodes depth=exp(depth_raw), conf=1+exp(conf_raw) in FP32. "
                "Dynamic batch dim n in [1,max_frames]."
            )
        else:
            raise KeyError(f"unexpected module name: {name}")
        specs.append(entry)
    return specs


def _example_inputs_impl(name: str, mod: nn.Module, width: int, height: int,
                         window: int, max_frames: int, dtype: torch.dtype,
                         device: str | torch.device = "cpu",
                         batch_frames: int | None = None):
    """Return (args_tuple, dynamic_shapes_or_None, input_names, output_names)."""
    dev = torch.device(device)
    P = C.num_patches(width, height)
    T = C.tokens_per_frame(width, height)
    if name == "frame_encoder":
        n = batch_frames or min(4, max_frames)
        n_dim = torch.export.Dim("n", min=1, max=max_frames)
        images = torch.rand(n, 3, height, width, dtype=dtype, device=dev)
        args = (images,)
        dynamic = ({0: n_dim},)
        return args, dynamic, ["images"], ["tokens"]
    if isinstance(mod, StreamChunkModule):
        n = C.PREFIX_FRAMES if mod.mode == "prefill" else 1
        D, Dh = int(mod.embed_dim), int(mod.head_dim)
        tokens = torch.randn(n, T, D, dtype=dtype, device=dev) * 0.02
        f_start = 0 if mod.mode == "prefill" else C.PREFIX_FRAMES
        fcos, fsin = frame_rope_cos_sin(width, height, frames=n, head_dim=Dh, dtype=torch.float32, device=dev)
        gcos, gsin = global_rope_cos_sin(f_start, n, width, height, head_dim=Dh, dtype=torch.float32, device=dev)
        inputs = [tokens, fcos, fsin, gcos, gsin]
        if mod.mode == "step":
            committed_after = min(C.PREFIX_FRAMES + 1, max_frames)
            if committed_after <= C.PREFIX_FRAMES:
                raise ValueError("max_frames must allow at least one online step for step export validation")
            mask = build_step_attn_mask(committed_after, width, height, window=window,
                                        max_frames=max_frames, dtype=dtype, device=dev)
            inputs.append(mask)
        return tuple(inputs), None, mod.input_names(), mod.output_names()
    if name == "camera_head":
        n = batch_frames or min(C.PREFIX_FRAMES, max_frames)
        n_dim = torch.export.Dim("n", min=1, max=max_frames)
        D = int(mod.dim_in)
        toks = torch.randn(n, D, dtype=dtype, device=dev) * 0.02
        mask = build_camera_attn_mask(n, dtype=dtype, device=dev)
        return (toks, mask), ({0: n_dim}, {0: n_dim, 1: n_dim}), ["camera_tokens", "attn_mask"], ["pose_enc"]
    if name == "depth_head":
        n = batch_frames or min(2, max_frames)
        n_dim = torch.export.Dim("n", min=1, max=max_frames)
        D = int(mod.dim_in)
        feats = [torch.randn(n, T, D, dtype=dtype, device=dev) * 0.02 for _ in range(4)]
        images = torch.rand(n, 3, height, width, dtype=dtype, device=dev)
        dyn = ({0: n_dim}, {0: n_dim}, {0: n_dim}, {0: n_dim}, {0: n_dim})
        return tuple(feats) + (images,), dyn, [
            "feature_4", "feature_11", "feature_17", "feature_23", "images"
        ], ["depth_raw", "conf_raw"]
    raise KeyError(f"unknown function name {name!r}")


def example_inputs_for(
    name: str,
    module: nn.Module,
    width: int,
    height: int,
    window: int,
    max_frames: int,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cpu",
):
    """Public helper: returns ``(args, dynamic_shapes, input_names, output_names)``."""
    return _example_inputs_impl(name, module, width, height, window, max_frames, dtype, device)


def _output_shapes_expected(name: str, mod: nn.Module, n: int, width: int, height: int,
                            spec: dict[str, Any]) -> list[tuple[str, tuple[int, ...], str]]:
    P = C.num_patches(width, height)
    T = C.tokens_per_frame(width, height)
    out: list[tuple[str, tuple[int, ...], str]] = []
    for tensor in spec["outputs"]:
        shape = tuple(n if s == "n" else int(s) for s in tensor["shape"])
        out.append((tensor["name"], shape, tensor["dtype"]))
    return out


def _state_dict_specs_from_module(mod: StreamChunkModule, dtype_str: str) -> dict[str, dict[str, Any]]:
    return {name: M.tensor_spec(name, list(mod.get_buffer(name).shape), dtype_str) for name in mod.state_names}


def run_dry_check(
    modules: dict[str, nn.Module],
    width: int,
    height: int,
    window: int,
    max_frames: int,
    precision: str = "fp16",
    device: str | torch.device = "cpu",
    functions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run each export module on synthetic inputs in PyTorch (CPU/GPU) and validate shapes.

    Works without weights for tiny stand-in modules; for real modules it runs
    the actual 1.15B model on synthetic inputs. Returns a JSON-friendly report
    with per-function ``status``, ``error``, ``elapsed_s``, shapes, finite flag.
    """
    if precision not in PRECISION_TO_TORCH:
        raise ValueError(f"unsupported precision {precision!r}")
    dtype = PRECISION_TO_TORCH[precision]
    dtype_str = TORCH_TO_DTYPE_STR[dtype]
    specs = {s["name"]: s for s in function_specs_for_modules(
        modules, width, height, window, max_frames, precision
    )}
    report: dict[str, Any] = {"functions": {}, "ok": True, "precision": precision,
                              "dtype": dtype_str, "device": str(device)}
    names = list(functions) if functions is not None else list(C.EXPECTED_FUNCTIONS)
    for name in names:
        entry: dict[str, Any] = {"status": "pending"}
        t0 = time.perf_counter()
        try:
            if name not in modules:
                raise KeyError(f"module {name!r} not built")
            mod = modules[name]
            args, _dyn, in_names, out_names = _example_inputs_impl(
                name, mod, width, height, window, max_frames, dtype, device
            )
            with torch.inference_mode():
                outs = mod(*args)
            if isinstance(outs, torch.Tensor):
                outs = (outs,)
            outs = tuple(outs)
            if len(outs) != len(out_names):
                raise RuntimeError(f"expected {len(out_names)} outputs {out_names}, got {len(outs)}")
            n = int(args[0].shape[0])
            expected = _output_shapes_expected(name, mod, n, width, height, specs[name])
            out_info = []
            ok = True
            for got, (exp_name, exp_shape, _exp_dtype) in zip(outs, expected):
                finite = bool(torch.isfinite(got).all().item())
                shape_ok = tuple(got.shape) == exp_shape
                info = {
                    "name": exp_name,
                    "shape": list(got.shape),
                    "expected_shape": list(exp_shape),
                    "dtype": TORCH_TO_DTYPE_STR.get(got.dtype, str(got.dtype)),
                    "finite": finite,
                    "shape_ok": shape_ok,
                    "absmax": float(got.detach().float().abs().max().item()) if got.numel() else 0.0,
                }
                out_info.append(info)
                ok = ok and shape_ok and finite
            entry.update({
                "status": "ok" if ok else "shape_or_finite_failed",
                "ok": ok,
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "inputs": [
                    {"name": nm, "shape": list(a.shape), "dtype": TORCH_TO_DTYPE_STR.get(a.dtype, str(a.dtype))}
                    for nm, a in zip(in_names, args)
                ],
                "outputs": out_info,
            })
            if name.startswith("stream_chunk_"):
                entry["states"] = [
                    {"name": nm, "shape": list(mod.get_buffer(nm).shape),
                     "dtype": TORCH_TO_DTYPE_STR.get(mod.get_buffer(nm).dtype, str(mod.get_buffer(nm).dtype))}
                    for nm in mod.state_names
                ]
            report["ok"] = report["ok"] and ok
        except Exception as exc:
            entry.update({
                "status": "error",
                "ok": False,
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            report["ok"] = False
        report["functions"][name] = entry
    return report


def pending_manifest_for_modules(
    modules: dict[str, nn.Module],
    width: int,
    height: int,
    window: int,
    max_frames: int,
    precision: str = "fp16",
    *,
    source_sha256: str | None = None,
    config_name: str | None = None,
    report_path: str = "export_report.json",
    source_repo: str = C.HF_REPO_ID,
    upstream_commit: str | None = None,
    specials_asset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-v1 manifest with no converted assets (dry-run / pending).

    ``specials_asset`` is the ``M.file_asset`` entry for ``specials.bin`` when
    the dry-run wrote it; pending manifests then declare that one asset while
    all ``.aimodel`` function assets remain pending.
    """
    functions = function_specs_for_modules(modules, width, height, window, max_frames, precision)
    counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
    dtype = PRECISION_TO_TORCH[precision]
    gw, gh = C.grid_size(width, height)
    extra = {
        "pending": True,
        "config": config_name,
        "grid_wh": [gw, gh],
        "dtype": TORCH_TO_DTYPE_STR[dtype],
        "state_layout": CACHE_LAYOUT_DESCRIPTION,
        "cache_counts": counts,
        "export_report": report_path,
        "specials": specials_manifest_entry(),
        "host_helpers": {
            "frame_rope": "frame_rope_cos_sin(width, height, frames, head_dim=64, dtype=torch.float32)",
            "global_rope": "global_rope_cos_sin(f_start, frames, width, height, head_dim=64, dtype=torch.float32)",
            "step_attn_mask": "build_step_attn_mask(committed_after=frame_index+1, width, height, window=..., max_frames=..., dtype=model_dtype)",
            "placeholders": "prepare_rope_placeholders(width, height, window, max_frames, phase, frame_index=None, dtype=model_dtype) -> dict",
            "camera_attn_mask": "build_camera_attn_mask(num_frames, dtype=model_dtype)",
            "first_tokens": "build_frame_tokens(patches, camera_template, register_template, start)",
            "pose_decode": "activate_pose_raw(pose_enc) (ReLU on dims 7:), then upstream pose_encoding_to_extri_intri",
            "depth_decode": "decode_depth_conf(depth_raw, conf_raw) -> (depth=exp, conf=1+exp) in FP32",
        },
    }
    return M.build_manifest(
        functions=functions,
        assets=[dict(specials_asset)] if specials_asset is not None else [],
        width=width,
        height=height,
        max_frames=max_frames,
        window=window,
        precision=precision,
        source_repo=source_repo,
        source_sha256=source_sha256,
        upstream_commit=upstream_commit,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# torch.export inspection + Core AI conversion
# ---------------------------------------------------------------------------

def analyze_exported_program(
    ep: torch.export.ExportedProgram,
    declared_inputs: Sequence[str],
    declared_outputs: Sequence[str],
    declared_states: Sequence[str],
) -> dict[str, Any]:
    """Inspect a decomposed ExportedProgram and verify state/input/output ordering.

    Core AI's TorchConverter maps state inputs to mutation outputs positionally.
    We assert that state input placeholder order equals mutation output order and
    return the exact names/order to pass to ``add_exported_program``.
    """
    sig = ep.graph_signature
    inputs_to_buffers = dict(getattr(sig, "inputs_to_buffers", {}) or {})
    mutated_targets = set((getattr(sig, "buffers_to_mutate", {}) or {}).values())
    user_inputs = list(getattr(sig, "user_inputs", ()) or ())
    user_inputs_to_mutate = dict(getattr(sig, "user_inputs_to_mutate", {}) or {})
    if user_inputs_to_mutate:
        raise RuntimeError("mutated user inputs are not supported; use registered buffers for state")

    state_inputs: list[str] = []
    graph_user_inputs: list[str] = []
    for node in ep.graph.nodes:
        if node.op != "placeholder":
            continue
        target = str(node.target)
        if target in user_inputs:
            graph_user_inputs.append(target)
        else:
            buf = inputs_to_buffers.get(target)
            if buf in mutated_targets:
                state_inputs.append(str(buf))
    state_outputs: list[str] = []
    user_output_count = 0
    for spec in sig.output_specs:
        kind = str(getattr(spec.kind, "name", spec.kind))
        if kind == "BUFFER_MUTATION":
            state_outputs.append(str(spec.target))
        elif kind == "USER_OUTPUT":
            user_output_count += 1
        elif kind == "USER_INPUT_MUTATION":
            raise RuntimeError("mutated user input outputs are not supported")
        else:
            raise RuntimeError(f"unexpected output spec kind: {kind}")
    if state_inputs != state_outputs:
        raise RuntimeError(
            "Core AI state ordering mismatch: state input order "
            f"{state_inputs} != mutation output order {state_outputs}. "
            "TorchConverter pairs state_names positionally; restructure forward() so "
            "buffer mutations are emitted in registration order."
        )
    if len(graph_user_inputs) != len(declared_inputs):
        raise RuntimeError(
            f"user input count mismatch: graph has {len(graph_user_inputs)} ({graph_user_inputs}), "
            f"manifest declares {len(declared_inputs)} ({list(declared_inputs)})"
        )
    if user_output_count != len(declared_outputs):
        raise RuntimeError(
            f"user output count mismatch: graph has {user_output_count}, "
            f"manifest declares {len(declared_outputs)} ({list(declared_outputs)})"
        )
    if len(state_inputs) != len(declared_states):
        raise RuntimeError(
            f"state count mismatch: graph has {len(state_inputs)} ({state_inputs}), "
            f"manifest declares {len(declared_states)} ({list(declared_states)})"
        )
    state_names = list(state_inputs)  # buffer attribute names (k_l0, v_l0, ...)
    state_spec_order = [n for n in state_names]
    node_targets = sorted({str(n.target) for n in ep.graph.nodes if n.op == "call_function"})
    return {
        "input_names": list(declared_inputs),
        "output_names": list(declared_outputs),
        "state_names": state_names,
        "state_spec_order": state_spec_order,
        "graph_user_inputs": graph_user_inputs,
        "user_output_count": user_output_count,
        "aten_op_targets": node_targets,
        "num_graph_nodes": sum(1 for _ in ep.graph.nodes),
    }


def _export_one_coreai(
    coreai_torch: Any,
    name: str,
    module: nn.Module,
    args: tuple,
    dynamic_shapes: Any,
    input_names: Sequence[str],
    output_names: Sequence[str],
    state_names_expected: Sequence[str],
    asset_path: Path,
) -> dict[str, Any]:
    """torch.export -> decomp -> TorchConverter -> .aimodel for one function."""
    t0 = time.perf_counter()
    sm = torch.export.export(module, args=args, dynamic_shapes=dynamic_shapes)
    ep = sm.run_decompositions(coreai_torch.get_decomp_table())
    io = analyze_exported_program(ep, input_names, output_names, state_names_expected)
    # state ordering from graph (analyze asserts input/output order match)
    ordered = list(io["state_names"])
    converter = coreai_torch.TorchConverter()
    converter.add_exported_program(
        ep,
        input_names=list(input_names),
        output_names=list(output_names),
        state_names=ordered,
        entrypoint_name="main",
    )
    program = converter.to_coreai()
    if asset_path.exists():
        if asset_path.is_dir():
            shutil.rmtree(asset_path)
        else:
            asset_path.unlink()
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(asset_path)
    if not asset_path.exists():
        raise RuntimeError(f"save_asset did not create {asset_path}")
    io["state_names"] = ordered
    return {
        "export_io": io,
        "asset": asset_path,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# export_all / CLI
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")


def _write_pending_artifacts(
    out_dir: Path,
    modules: dict[str, nn.Module],
    width: int,
    height: int,
    window: int,
    max_frames: int,
    precision: str,
    report: dict[str, Any],
    config_name: str | None,
    source_sha256: str | None,
    specials_asset: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = dict(report)
    report.setdefault("status", "pending")
    report["precision"] = precision
    report["geometry"] = {"width": width, "height": height}
    report["sequence"] = {"window": window, "max_frames": max_frames, "prefix_frames": C.PREFIX_FRAMES}
    report["config"] = config_name
    report_path = out_dir / "export_report.json"
    _write_json(report_path, report)
    pending = pending_manifest_for_modules(
        modules, width, height, window, max_frames, precision,
        source_sha256=source_sha256, config_name=config_name,
        report_path="export_report.json",
        specials_asset=specials_asset,
    )
    pending_path = out_dir / "manifest.pending.json"
    M.save_manifest(pending, pending_path)
    return pending_path


def export_all(
    weights_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    precision: str = "fp16",
    width: int = 256,
    height: int = 144,
    max_frames: int = 16,
    window: int = 8,
    device: str = "cpu",
    formats: Sequence[str] = ("torch", "coreai"),
    do_export: bool = True,
    *,
    config: str | None = None,
    dry_run: bool = False,
    verify_sha256: bool = False,
) -> Path:
    """Export LingBot-Map 2.0 Base Streaming modules to Core AI ``.aimodel`` assets + manifest.

    Returns the path to ``out_dir/manifest.json`` for a real export, or
    ``out_dir/manifest.pending.json`` for a dry-run/check-only run.

    * ``dry_run=True`` (CLI ``--dry-run``): builds modules from weights, runs a
      PyTorch CPU/GPU forward on synthetic example inputs to validate shapes,
      writes ``manifest.pending.json`` + ``export_report.json``. Does NOT import
      ``coreai_torch``.
    * ``do_export=True`` and ``"coreai"`` in ``formats``: requires
      ``coreai_torch``; raises ``CoreAIUnavailableError`` (an ImportError) with
      exact install/command instructions if missing (e.g. on Linux), after
      best-effort writing a blocked ``export_report.json``.
    * Conversion failures for individual functions are captured in
      ``export_report.json``; successfully converted functions and their assets
      are still written to ``manifest.json`` with real input/state/output specs
      and sha256/bytes per asset.
    """
    if precision not in PRECISION_TO_TORCH:
        raise ValueError(f"unsupported precision {precision!r}; expected 'fp16' or 'fp32'")
    dtype = PRECISION_TO_TORCH[precision]
    C.validate_size(width, height)
    if window < 1:
        raise ValueError("window must be >= 1")
    if max_frames < C.PREFIX_FRAMES:
        raise ValueError(f"max_frames must be >= {C.PREFIX_FRAMES}")
    out_path = Path(out_dir) if out_dir is not None else (C.IPHONE_MODELS_DIR / precision)
    out_path = out_path.expanduser()
    conversion_requested = bool(do_export) and ("coreai" in tuple(formats)) and not dry_run

    if conversion_requested:
        try:
            coreai_torch = _import_coreai_torch()
        except CoreAIUnavailableError as exc:
            with contextlib.suppress(Exception):
                out_path.mkdir(parents=True, exist_ok=True)
                _write_json(out_path / "export_report.json", {
                    "status": "blocked",
                    "coreai_torch_available": False,
                    "error": str(exc),
                    "precision": precision,
                    "geometry": {"width": width, "height": height},
                    "sequence": {"window": window, "max_frames": max_frames,
                                 "prefix_frames": C.PREFIX_FRAMES},
                })
            raise
    else:
        coreai_torch = None

    wd = find_weights_dir(weights_dir)
    config_json = json.loads((wd / "config.json").read_text())
    source_sha256 = config_json.get("sha256")
    native, cfg = load_native_model(wd, device="cpu", verify_sha256=verify_sha256, dtype=dtype)
    modules = build_export_modules(native, cfg, width, height, window, max_frames, dtype)

    if not conversion_requested:
        specials_path = out_path / "specials.bin"
        specials_info = write_specials_bin(wd, specials_path)
        specials_asset = M.file_asset(specials_path, out_path)
        specials_asset["function"] = "specials"
        report = {
            "status": "dry_run",
            "mode": "dry-run" if dry_run else "check_only",
            "coreai_torch_available": False,
            "weights_dir": str(wd),
            "specials": {
                "path": specials_asset["path"],
                "bytes": specials_asset["bytes"],
                "sha256": specials_asset["sha256"],
                **specials_manifest_entry(),
            },
            "torch": run_dry_check(modules, width, height, window, max_frames, precision, device),
        }
        return _write_pending_artifacts(
            out_path, modules, width, height, window, max_frames, precision,
            report, config, source_sha256, specials_asset=specials_asset,
        )

    out_path.mkdir(parents=True, exist_ok=True)
    specials_path = out_path / "specials.bin"
    write_specials_bin(wd, specials_path)
    specials_asset = M.file_asset(specials_path, out_path)
    specials_asset["function"] = "specials"
    all_specs = function_specs_for_modules(modules, width, height, window, max_frames, precision)
    specs_by_name = {s["name"]: s for s in all_specs}
    report: dict[str, Any] = {
        "status": "running",
        "coreai_torch_available": True,
        "weights_dir": str(wd),
        "precision": precision,
        "geometry": {"width": width, "height": height},
        "sequence": {"window": window, "max_frames": max_frames, "prefix_frames": C.PREFIX_FRAMES},
        "specials": {
            "path": specials_asset["path"],
            "bytes": specials_asset["bytes"],
            "sha256": specials_asset["sha256"],
            **specials_manifest_entry(),
        },
        "functions": {},
    }
    functions_out: list[dict[str, Any]] = []
    assets_out: list[dict[str, Any]] = []
    for name in C.EXPECTED_FUNCTIONS:
        spec = json.loads(json.dumps(specs_by_name[name]))  # deep copy
        entry: dict[str, Any] = {"name": name, "status": "pending"}
        t0 = time.perf_counter()
        try:
            mod = modules[name]
            args, dyn, in_names, out_names = _example_inputs_impl(
                name, mod, width, height, window, max_frames, dtype, device
            )
            asset_path = out_path / f"{name}.aimodel"
            state_expected = [s["name"] for s in spec["states"]]
            res = _export_one_coreai(
                coreai_torch, name, mod, args, dyn, in_names, out_names,
                state_expected, asset_path,
            )
            io = res["export_io"]
            # Reorder manifest state entries to the exact order used in the exported asset.
            state_lookup = {s["name"]: s for s in spec["states"]}
            graph_states = list(io["state_names"])
            missing = [s for s in graph_states if s not in state_lookup]
            if missing:
                raise RuntimeError(f"exported state names not in manifest spec: {missing}")
            spec["states"] = [state_lookup[s] for s in graph_states]
            spec["notes"] = spec.get("notes", "") + " Exported state order: " + ", ".join(graph_states) + "."
            asset_meta = M.file_asset(asset_path, out_path)
            asset_meta["function"] = name
            assets_out.append(asset_meta)
            functions_out.append(spec)
            entry.update({
                "status": "ok",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "asset": asset_meta["path"],
                "bytes": asset_meta["bytes"],
                "sha256": asset_meta["sha256"],
                "input_names": io["input_names"],
                "state_names": graph_states,
                "output_names": io["output_names"],
                "num_graph_nodes": io["num_graph_nodes"],
                "aten_ops": io["aten_op_targets"],
            })
        except Exception as exc:
            entry.update({
                "status": "error",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
        report["functions"][name] = entry

    assets_out.append(dict(specials_asset))
    ok_count = sum(1 for f in functions_out)
    report["status"] = "ok" if ok_count == len(C.EXPECTED_FUNCTIONS) else (
        "partial" if ok_count > 0 else "failed"
    )
    report["succeeded"] = ok_count
    report["failed"] = len(C.EXPECTED_FUNCTIONS) - ok_count
    report["total_elapsed_s"] = round(sum(e.get("elapsed_s", 0.0) for e in report["functions"].values()), 3)
    _write_json(out_path / "export_report.json", report)

    counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
    gw, gh = C.grid_size(width, height)
    extra = {
        "pending": False,
        "config": config,
        "grid_wh": [gw, gh],
        "dtype": TORCH_TO_DTYPE_STR[dtype],
        "state_layout": CACHE_LAYOUT_DESCRIPTION,
        "cache_counts": counts,
        "export_report": "export_report.json",
        "asset_format": "coreai .aimodel bundle per function (directory or file, hashed via sha256_path)",
        "specials": specials_manifest_entry(),
        "host_helpers": {
            "frame_rope": "frame_rope_cos_sin(width, height, frames, head_dim=64, dtype=torch.float32)",
            "global_rope": "global_rope_cos_sin(f_start, frames, width, height, head_dim=64, dtype=torch.float32)",
            "step_attn_mask": "build_step_attn_mask(committed_after=frame_index+1, width, height, window=..., max_frames=..., dtype=model_dtype)",
            "placeholders": "prepare_rope_placeholders(width, height, window, max_frames, phase, frame_index=None, dtype=model_dtype) -> dict",
            "camera_attn_mask": "build_camera_attn_mask(num_frames, dtype=model_dtype)",
            "first_tokens": "build_frame_tokens(patches, camera_template, register_template, start)",
            "pose_decode": "activate_pose_raw(pose_enc) (ReLU on dims 7:), then upstream pose_encoding_to_extri_intri",
            "depth_decode": "decode_depth_conf(depth_raw, conf_raw) -> (depth=exp, conf=1+exp) in FP32",
        },
    }
    manifest = M.build_manifest(
        functions=functions_out,
        assets=assets_out,
        width=width,
        height=height,
        max_frames=max_frames,
        window=window,
        precision=precision,
        source_repo=C.HF_REPO_ID,
        source_sha256=source_sha256,
        extra=extra,
    )
    M.validate_manifest(manifest)
    manifest_path = out_path / "manifest.json"
    M.save_manifest(manifest, manifest_path)
    M.validate_manifest(manifest, asset_root=out_path)
    return manifest_path


# ---------------------------------------------------------------------------
# Guarded Core AI runtime helper
# ---------------------------------------------------------------------------

async def _call_coreai_function(fn: Any, NDArray: Any, inputs: dict[str, Any],
                                states: dict[str, Any] | None = None,
                                desc_check: bool = True) -> dict[str, Any]:
    """Call an InferenceFunction with named inputs and optional mutable states."""
    desc = getattr(fn, "desc", None)
    if desc_check and desc is not None:
        input_names = list(getattr(desc, "input_names", []) or [])
        output_names = list(getattr(desc, "output_names", []) or [])
        state_names = list(getattr(desc, "state_names", []) or [])
        if input_names and set(input_names) != set(inputs.keys()):
            raise RuntimeError(f"input names mismatch: descriptor {input_names} vs manifest {list(inputs)}")
        if states is not None and state_names and set(state_names) != set(states.keys()):
            raise RuntimeError(f"state names mismatch: descriptor {state_names} vs host {list(states)}")
    inp = {name: NDArray(arr) for name, arr in inputs.items()}
    try:
        if states is not None:
            out = await fn(inputs=inp, state=states)
        else:
            out = await fn(inputs=inp)
    except TypeError:
        if states is not None:
            out = await fn(inp, state=states)
        else:
            out = await fn(inp)
    return {name: val.numpy() for name, val in out.items()}


async def _run_exported_scan_async(asset_dir: Path, images: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    AIModelAsset, NDArray = _require_coreai_runtime()
    functions = {f["name"]: f for f in manifest.get("functions", [])}
    missing = [n for n in C.EXPECTED_FUNCTIONS if n not in functions]
    if missing:
        raise RuntimeError(f"manifest is missing required functions: {missing}")
    geometry = manifest["geometry"]
    width, height = int(geometry["width"]), int(geometry["height"])
    seq = manifest["sequence"]
    window = int(seq["window"])
    max_frames = int(seq["max_frames"])
    counts = C.cache_token_counts(width, height, window=window, max_frames=max_frames)
    T = counts["tokens_per_frame"]
    P = counts["patches_per_frame"]
    cap = counts["padded_total_capacity"]
    precision = manifest.get("precision", "fp16")
    np_dtype = np.float16 if precision in ("fp16", "float16") else np.float32

    # Normalize images to [N,3,H,W] float32/float16
    if isinstance(images, torch.Tensor):
        imgs = images.detach().float().cpu().numpy()
    else:
        imgs = np.asarray(images)
    if imgs.ndim == 3:
        imgs = imgs[None]
    if imgs.ndim != 4 or imgs.shape[1] != 3:
        raise ValueError(f"images must have shape [N,3,H,W], got {imgs.shape}")
    N = int(imgs.shape[0])
    if (imgs.shape[2], imgs.shape[3]) != (height, width):
        raise ValueError(f"images geometry {imgs.shape[2]}x{imgs.shape[3]} != manifest {height}x{width}")
    if not (C.PREFIX_FRAMES <= N <= max_frames):
        raise ValueError(f"frame count must be in [{C.PREFIX_FRAMES}, {max_frames}], got {N}")
    imgs = np.ascontiguousarray(imgs, dtype=np_dtype)

    camera_template, register_template = load_special_tokens(
        None, dtype=(torch.float16 if np_dtype is np.float16 else torch.float32)
    )
    cam_np = camera_template.numpy()
    reg_np = register_template.numpy()

    frame_cos_t, frame_sin_t = frame_rope_cos_sin(
        width, height, frames=N, dtype=torch.float32
    )
    fc_all = frame_cos_t.numpy().astype(np.float32, copy=False)
    fs_all = frame_sin_t.numpy().astype(np.float32, copy=False)

    # features collected per frame for all 4 layers: dict layer -> [N,T,2D]
    feature_layers = C.FEATURE_LAYERS
    features_all: dict[int, np.ndarray] = {}
    tokens_all: list[np.ndarray] = [None] * N  # type: ignore[list-item]
    camera_tokens_all: list[np.ndarray] = [None] * N  # type: ignore[list-item]

    def _open(asset_rel: str):
        asset_path = M.resolve_asset(manifest, asset_dir, asset_rel)
        asset = AIModelAsset.load(asset_path)
        return asset.executable()

    def _expected_outputs(fn_name: str) -> list[str]:
        return [o["name"] for o in functions[fn_name]["outputs"]]

    def _expected_states(fn_name: str) -> list[str]:
        return [s["name"] for s in functions[fn_name].get("states", [])]

    # 1) Frame encoder: batch frames (batch <= 4) to amortize weights.
    enc_inputs = {"images": np.ascontiguousarray(imgs, dtype=np_dtype)}
    patches_all = np.empty((N, P, int(functions["frame_encoder"]["outputs"][0]["shape"][-1])), dtype=np_dtype)
    async with _open(functions["frame_encoder"]["asset"]) as model:
        fn = model.load_function(functions["frame_encoder"]["entrypoint"])
        batch = min(4, N)
        for start in range(0, N, batch):
            end = min(start + batch, N)
            out = await _call_coreai_function(fn, NDArray, {"images": enc_inputs["images"][start:end]})
            patches_all[start:end] = out["tokens"]
    # Assemble natural-order first-frame tokens using special token templates.
    for i in range(N):
        pat = torch.from_numpy(np.ascontiguousarray(patches_all[i])).unsqueeze(0)
        cam = torch.from_numpy(cam_np)
        reg = torch.from_numpy(reg_np)
        toks = build_frame_tokens(pat, cam, reg, start=(0 if i == 0 else 1)).squeeze(0).numpy()
        tokens_all[i] = np.ascontiguousarray(toks, dtype=np_dtype)

    def _collect_chunk_outputs(fn_name: str, out: dict[str, Any], frame_indices: Sequence[int]) -> np.ndarray:
        spec = functions[fn_name]
        n_local = len(frame_indices)
        for k in range(n_local):
            fi = frame_indices[k]
            tokens_all[fi] = np.ascontiguousarray(out["tokens"][k], dtype=np_dtype)
            for layer in feature_layers:
                key = f"feature_{layer}"
                if key in out:
                    if layer not in features_all:
                        shape = list(out[key].shape)
                        shape[0] = N
                        features_all[layer] = np.empty(tuple(shape), dtype=np_dtype)
                    features_all[layer][fi] = out[key][k]
            if "camera_token" in out:
                camera_tokens_all[fi] = np.ascontiguousarray(out["camera_token"][k], dtype=np_dtype)
        return np.ascontiguousarray(out["tokens"], dtype=np_dtype)

    # 2) Prefill: 8 frames through all 6 chunks; cache states start at zero.
    chunk_states: dict[int, dict[str, Any]] = {}
    for chunk in range(C.NUM_CHUNKS):
        fname = C.func_name_for_chunk(chunk, "prefill")
        state_names = _expected_states(fname)
        chunk_states[chunk] = {
            name: NDArray(np.zeros(tuple(int(s) for s in functions[fname]["states"][i]["shape"]), dtype=np_dtype))
            for i, name in enumerate(state_names)
        }
    gcos_prefill, gsin_prefill = global_rope_cos_sin(0, C.PREFIX_FRAMES, width, height, dtype=torch.float32)
    gc_p = gcos_prefill.numpy().astype(np.float32, copy=False)
    gs_p = gsin_prefill.numpy().astype(np.float32, copy=False)
    prefill_tokens = np.stack(tokens_all[:C.PREFIX_FRAMES], axis=0)
    for chunk in range(C.NUM_CHUNKS):
        fname = C.func_name_for_chunk(chunk, "prefill")
        inputs = {
            "tokens": prefill_tokens,
            "frame_rope_cos": fc_all[:C.PREFIX_FRAMES],
            "frame_rope_sin": fs_all[:C.PREFIX_FRAMES],
            "global_rope_cos": gc_p,
            "global_rope_sin": gs_p,
        }
        async with _open(functions[fname]["asset"]) as model:
            fn = model.load_function(functions[fname]["entrypoint"])
            out = await _call_coreai_function(fn, NDArray, inputs, chunk_states[chunk])
        prefill_tokens = _collect_chunk_outputs(fname, out, list(range(C.PREFIX_FRAMES)))

    # 3) Online steps: frame i=8..N-1 through all 6 chunks (each chunk's step asset kept open).
    from contextlib import AsyncExitStack

    async with AsyncExitStack() as stack:
        step_fns: dict[int, Any] = {}
        for chunk in range(C.NUM_CHUNKS):
            fname = C.func_name_for_chunk(chunk, "step")
            ex = _open(functions[fname]["asset"])
            model = await stack.enter_async_context(ex)
            step_fns[chunk] = model.load_function(functions[fname]["entrypoint"])
        for fi in range(C.PREFIX_FRAMES, N):
            tokens = tokens_all[fi][None, ...]
            committed_after = fi + 1
            mask = build_step_attn_mask(
                committed_after, width, height, window=window, max_frames=max_frames,
                dtype=(torch.float16 if np_dtype is np.float16 else torch.float32),
            ).numpy().astype(np_dtype, copy=False)
            gcos, gsin = global_rope_cos_sin(fi, 1, width, height, dtype=torch.float32)
            gc = gcos.numpy().astype(np.float32, copy=False)
            gs = gsin.numpy().astype(np.float32, copy=False)
            for chunk in range(C.NUM_CHUNKS):
                fname = C.func_name_for_chunk(chunk, "step")
                inputs = {
                    "tokens": tokens,
                    "frame_rope_cos": fc_all[fi:fi + 1],
                    "frame_rope_sin": fs_all[fi:fi + 1],
                    "global_rope_cos": gc,
                    "global_rope_sin": gs,
                    "attn_mask": mask,
                }
                out = await _call_coreai_function(
                    step_fns[chunk], NDArray, inputs, chunk_states[chunk]
                )
                tokens = _collect_chunk_outputs(fname, out, [fi])

    # 4) Camera head: batched prefix-causal call over all N frames.
    cam_tokens = np.stack(camera_tokens_all, axis=0)
    cam_mask = build_camera_attn_mask(
        N, dtype=(torch.float16 if np_dtype is np.float16 else torch.float32)
    ).numpy().astype(np_dtype, copy=False)
    async with _open(functions["camera_head"]["asset"]) as model:
        fn = model.load_function(functions["camera_head"]["entrypoint"])
        cam_out = await _call_coreai_function(
            fn, NDArray, {"camera_tokens": cam_tokens, "attn_mask": cam_mask}
        )
    pose_raw = np.asarray(cam_out["pose_enc"], dtype=np.float32)
    pose_enc = pose_raw.copy()
    pose_enc[:, 7:] = np.maximum(pose_enc[:, 7:], 0.0)

    # 5) Depth head: batched over all frames (strip 1 channel, decode host FP32).
    async with _open(functions["depth_head"]["asset"]) as model:
        fn = model.load_function(functions["depth_head"]["entrypoint"])
        # Try full batch first; fall back to batches of 2 if runtime shape constraints differ.
        depth_raw_all = []
        conf_raw_all = []
        try:
            inputs = {f"feature_{l}": features_all[l] for l in feature_layers}
            inputs["images"] = np.ascontiguousarray(imgs, dtype=np_dtype)
            out = await _call_coreai_function(fn, NDArray, inputs)
            depth_raw_all.append(out["depth_raw"])
            conf_raw_all.append(out["conf_raw"])
        except Exception:
            for start in range(0, N, 2):
                end = min(start + 2, N)
                inputs = {f"feature_{l}": np.ascontiguousarray(features_all[l][start:end]) for l in feature_layers}
                inputs["images"] = np.ascontiguousarray(imgs[start:end], dtype=np_dtype)
                out = await _call_coreai_function(fn, NDArray, inputs)
                depth_raw_all.append(out["depth_raw"])
                conf_raw_all.append(out["conf_raw"])
    depth_raw = np.concatenate(depth_raw_all, axis=0).astype(np.float32)
    conf_raw = np.concatenate(conf_raw_all, axis=0).astype(np.float32)
    depth = np.exp(depth_raw[:, 0])
    depth_conf = 1.0 + np.exp(conf_raw[:, 0])

    # Decode poses/intrinsics with upstream helper (pure torch, no CUDA).
    C.ensure_upstream_on_path()
    from lingbot_map2.utils.pose_enc import pose_encoding_to_extri_intri  # type: ignore

    with torch.no_grad():
        extr, intri = pose_encoding_to_extri_intri(
            torch.from_numpy(pose_enc)[None], (height, width)
        )
    poses_c2w = np.tile(np.eye(4, dtype=np.float32), (N, 1, 1))
    poses_c2w[:, :3, :] = extr[0].numpy().astype(np.float32)
    intrinsics = intri[0].numpy().astype(np.float32)

    tokens_final = np.stack(tokens_all, axis=0)
    return {
        "tokens": tokens_final,
        "features": {int(l): features_all[l] for l in feature_layers},
        "camera_token": cam_tokens,
        "pose_enc": pose_raw,
        "pose_enc_raw": pose_raw,
        "pose_enc_activated": pose_enc,
        "poses_c2w": poses_c2w,
        "intrinsics": intrinsics,
        "depth_raw": depth_raw,
        "conf_raw": conf_raw,
        "depth": depth,
        "depth_conf": depth_conf,
        "frame_count": N,
        "precision": precision,
        "geometry": {"width": width, "height": height},
    }


def run_exported_scan(asset_dir: str | Path, images: Any, manifest: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """Run exported Core AI ``.aimodel`` assets on an image sequence (macOS 27 runtime).

    Requires the Core AI Python runtime (``coreai.authoring.AIModelAsset`` and
    ``coreai.runtime.NDArray``; shipped with ``coreai-torch`` on macOS 27+ Apple
    silicon). On Linux this raises ``CoreAIUnavailableError`` (ImportError) with
    install instructions.

    Runtime pattern used here (matches Apple Core AI docs / WWDC26 session 324):

    * ``asset = AIModelAsset.load(path)``
    * ``async with asset.executable() as model: fn = model.load_function("main")``
    * build inputs ``{"name": NDArray(np_array)}`` and mutable state
      ``{"state_name": NDArray(np.zeros(shape, dtype))}`` (Python runtime
      ``await fn(inputs=..., state=state)``; Swift uses
      ``InferenceFunction.MutableViews`` with ``stateViews.insert(&buf, for:)``
      and ``await fn.run(inputs:inputs, states:stateViews)``)
    * states are mutated in place; the same NDArray state objects are passed to
      every step of a chunk (prefill initializes them, steps update them).

    ``images``: ``[N,3,H,W]`` float RGB in [0,1] (numpy or torch, already
    cover-resized + centre-cropped, ``N`` in ``[8, max_frames]``).
    Returns a dict matching ``reference.py`` output fields: ``tokens`` ``[N,T,1024]``,
    ``features`` {4,11,17,23 -> [N,T,2048]}, ``camera_token`` ``[N,2048]``,
    ``pose_enc`` activated raw pose ``[N,9]``, ``poses_c2w`` ``[N,4,4]``,
    ``intrinsics`` ``[N,3,3]``, ``depth_raw``/``conf_raw`` ``[N,1,H,W]``,
    ``depth``/``depth_conf`` ``[N,H,W]``.
    """
    # Guard first so Linux callers get the exact import error, not a weights error.
    _require_coreai_runtime()
    adir = Path(asset_dir).expanduser()
    if manifest is None:
        man = M.load_manifest(adir)
    elif isinstance(manifest, dict):
        man = manifest
        M.validate_manifest(man)
    else:
        man = M.load_manifest(manifest)
    return asyncio.run(_run_exported_scan_async(adir, images, man))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export LingBot-Map 2.0 Base Streaming into chunked Core AI .aimodel assets "
            "and manifest.json (use --dry-run for a PyTorch-only shape check)."
        )
    )
    parser.add_argument("--weights-dir", type=Path, default=None,
                        help="checkpoint dir (default: $LINGBOT_WEIGHTS_DIR or models/lingbot-map-v2-base-streaming)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="output dir (default: models/iphone_lingbot2/<precision>)")
    parser.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--config", choices=sorted(C.CONFIGS), default="A",
                        help="phone geometry preset A/B/C (width/height/max-frames/window)")
    parser.add_argument("--width", type=int, default=None, help="override geometry width (multiple of 16)")
    parser.add_argument("--height", type=int, default=None, help="override geometry height (multiple of 16)")
    parser.add_argument("--max-frames", type=int, default=None, help="override max committed frames")
    parser.add_argument("--window", type=int, default=None, help="override sliding window (frames, >=1)")
    parser.add_argument("--dry-run", "--check-only", dest="dry_run", action="store_true",
                        help="build modules and validate PyTorch forwards on synthetic inputs; "
                             "writes manifest.pending.json + export_report.json; no Core AI import")
    parser.add_argument("--device", default="cpu", help="torch device for dry-run / export tracing (default: cpu)")
    parser.add_argument("--verify-sha256", action="store_true",
                        help="verify checkpoint SHA-256 before loading (adds ~4.6 GB read)")
    parser.add_argument("--no-torch-format", action="store_true", help="omit 'torch' from formats")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    preset = C.CONFIGS[args.config]
    width = preset["width"] if args.width is None else args.width
    height = preset["height"] if args.height is None else args.height
    max_frames = preset["max_frames"] if args.max_frames is None else args.max_frames
    window = preset["window"] if args.window is None else args.window
    formats = ("coreai",) if args.no_torch_format else ("torch", "coreai")
    try:
        result = export_all(
            weights_dir=args.weights_dir,
            out_dir=args.out_dir,
            precision=args.precision,
            width=width,
            height=height,
            max_frames=max_frames,
            window=window,
            device=args.device,
            formats=formats,
            do_export=not args.dry_run,
            config=args.config,
            dry_run=args.dry_run,
            verify_sha256=args.verify_sha256,
        )
    except CoreAIUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
