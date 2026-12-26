"""LingBot-Map 2.0 Apple Silicon MPS runtime (Full Heavy & INT8 Compressed Lite).

Replaces FlashInfer's CUDA-only PagedKVCache with an equivalent pure-PyTorch
sliding-window KV cache backed by F.scaled_dot_product_attention.
"""

from __future__ import annotations

import collections
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
LINGBOT_SRC = ROOT / "third_party" / "lingbot-map-v2"
if str(LINGBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LINGBOT_SRC))

from lingbot_map2.aggregator.base import finish_global, join_images, pack_tokens, unpack_tokens
from lingbot_map2.aggregator.stream import prepare_global
from lingbot_map2.layers.rope import get_1d_rotary_pos_embed
from lingbot_map2.models.gcr_base import NativeModel
from lingbot_map2.utils.checkpoint import CheckpointConfig
from lingbot_map2.utils.pose_enc import decode_predictions


def _patch_rope_for_mps(native: NativeModel, device: torch.device) -> None:
    """Convert WanRotaryPosEmbed float64/complex128 storage & dynamic spatial freqs to float32/complex64 for MPS."""
    r = native.aggregator.rope3d
    if r.freqs.dtype == torch.complex128:
        r.freqs = r.freqs.to(torch.complex64).contiguous()
    r.freqs = r.freqs.to(device)
    if device.type != "mps":
        return

    def _mps_forward(ppf, pph, ppw, patch_start_idx, device, f_start=0, f_end=None):
        if r.freqs.device != device or r.freqs.dtype != torch.complex64:
            r.freqs = r.freqs.to(device=device, dtype=torch.complex64)
        t_dim, h_dim, w_dim = r.fhw_dim
        freqs = r.freqs.split_with_sizes([t_dim // 2, h_dim // 2, w_dim // 2], dim=1)
        if f_end is not None:
            ppf = f_end - f_start
            frame_slice = slice(f_start, f_end)
        else:
            frame_slice = slice(0, ppf)
        if r.spatial_normalize_coords == "max":
            spatial_freqs = []
            for size, dim in ((pph, h_dim), (ppw, w_dim)):
                coords = torch.arange(size, dtype=torch.float32, device=device)
                coords = 2.0 * (coords + 0.5) / max(pph, ppw) - 1.0
                spatial_freqs.append(
                    get_1d_rotary_pos_embed(
                        dim, coords, r.theta, use_real=False, freqs_dtype=torch.float32
                    ).to(torch.complex64)
                )
            patch_freqs_h, patch_freqs_w = spatial_freqs
        else:
            patch_freqs_h = freqs[1][patch_start_idx : patch_start_idx + pph]
            patch_freqs_w = freqs[2][patch_start_idx : patch_start_idx + ppw]

        if patch_start_idx > 0:
            freqs_special_f = freqs[0][frame_slice].reshape(ppf, 1, -1).expand(ppf, patch_start_idx, -1)
            freqs_special_h = freqs[1][:patch_start_idx].reshape(1, patch_start_idx, -1).expand(ppf, patch_start_idx, -1)
            freqs_special_w = freqs[2][:patch_start_idx].reshape(1, patch_start_idx, -1).expand(ppf, patch_start_idx, -1)
            freqs_special = torch.cat([freqs_special_f, freqs_special_h, freqs_special_w], dim=-1)
            freqs_f = freqs[0][frame_slice].reshape(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
            freqs_h = patch_freqs_h.reshape(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
            freqs_w = patch_freqs_w.reshape(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
            freqs_patches = torch.cat([freqs_f, freqs_h, freqs_w], dim=-1).reshape(ppf, pph * ppw, -1)
            out = torch.cat([freqs_special, freqs_patches], dim=1).reshape(ppf * (patch_start_idx + pph * ppw), -1)
            return out.unsqueeze(0).unsqueeze(0)

        freqs_f = freqs[0][frame_slice].reshape(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_h = patch_freqs_h.reshape(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_w = patch_freqs_w.reshape(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        return torch.cat([freqs_f, freqs_h, freqs_w], dim=-1).reshape(1, 1, ppf * pph * ppw, -1)

    r.forward = _mps_forward


def peak_rss_mb() -> float:
    """Return peak process RSS in MB on macOS (ru_maxrss is in bytes on Darwin)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MPSKVCache:
    """Pure-PyTorch prefix + sliding-window KV cache for causal streaming attention.

    Stores:
      - Prefix patch tokens for frames [0, scale)
      - Sliding window patch tokens for most recent `window` frames after prefix
      - All chronological special tokens (camera + register tokens)
    Shapes per layer:
      - patch entries: (1, heads, patches, dim)
      - special entries: (1, heads, special, dim)
    """

    def __init__(
        self,
        *,
        layers: int,
        scale: int,
        window: int,
        special: int = 5,
        dtype: torch.dtype = torch.float16,
        device: torch.device,
    ):
        self.layers = layers
        self.scale = scale
        self.window = window
        self.special = special
        self.dtype = dtype
        self.device = device
        self.count = 0
        self.prefix_k: list[list[torch.Tensor]] = [[] for _ in range(layers)]
        self.prefix_v: list[list[torch.Tensor]] = [[] for _ in range(layers)]
        self.win_k: list[collections.deque[torch.Tensor]] = [collections.deque() for _ in range(layers)]
        self.win_v: list[collections.deque[torch.Tensor]] = [collections.deque() for _ in range(layers)]
        self.spec_k: list[list[torch.Tensor]] = [[] for _ in range(layers)]
        self.spec_v: list[list[torch.Tensor]] = [[] for _ in range(layers)]

    def append_and_attend(
        self,
        layer: int,
        q_packed: torch.Tensor,
        k_nat: torch.Tensor,
        v_nat: torch.Tensor,
    ) -> torch.Tensor:
        """Append one frame's K/V and run SDPA against active history.

        q_packed: (1, heads, patches+special, dim)
        k_nat, v_nat: (1, heads, special+patches, dim) with specials first.
        Returns output in packed layout: (patches+special, heads, dim).
        """
        s = self.special
        sk = k_nat[:, :, :s, :].to(device=self.device, dtype=self.dtype)
        sv = v_nat[:, :, :s, :].to(device=self.device, dtype=self.dtype)
        pk = k_nat[:, :, s:, :].to(device=self.device, dtype=self.dtype)
        pv = v_nat[:, :, s:, :].to(device=self.device, dtype=self.dtype)

        if self.count < self.scale:
            self.prefix_k[layer].append(pk)
            self.prefix_v[layer].append(pv)
        else:
            self.win_k[layer].append(pk)
            self.win_v[layer].append(pv)
            while len(self.win_k[layer]) > self.window:
                self.win_k[layer].popleft()
                self.win_v[layer].popleft()
        self.spec_k[layer].append(sk)
        self.spec_v[layer].append(sv)

        k_all = torch.cat([*self.prefix_k[layer], *self.win_k[layer], *self.spec_k[layer]], dim=2)
        v_all = torch.cat([*self.prefix_v[layer], *self.win_v[layer], *self.spec_v[layer]], dim=2)

        q = q_packed.to(device=self.device, dtype=self.dtype)
        out = F.scaled_dot_product_attention(q, k_all, v_all)
        return out[0].transpose(0, 1)  # (seq, heads, dim)

    def commit_frame(self) -> None:
        self.count += 1


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8 weight-quantized Linear layer.

    Shrinks aggregator linear weights by ~4x vs FP32 / ~2x vs FP16 while running
    dequantized matmuls natively on Apple Silicon MPS without CUDA kernels.
    """

    def __init__(self, linear: nn.Linear, compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.compute_dtype = compute_dtype
        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float16)
        q = torch.round(w / scale.float()).clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight_q", q)
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias_fp", linear.bias.detach().to(compute_dtype))
        else:
            self.bias_fp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.weight_scale.to(x.dtype)
        b = self.bias_fp.to(x.dtype) if self.bias_fp is not None else None
        return F.linear(x, w, b)


class Int4Linear(nn.Module):
    """Per-group (g=64) symmetric 4-bit weight-quantized Linear layer.

    Packs two signed 4-bit integers (offset by +8 into [1, 15]) per uint8 byte
    plus FP16 scales per group of `group_size` input channels.
    """

    def __init__(self, linear: nn.Linear, group_size: int = 64, compute_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        self.compute_dtype = compute_dtype
        w = linear.weight.detach().float()
        pad = (group_size - (self.in_features % group_size)) % group_size
        self.pad_in = pad
        if pad > 0:
            w = F.pad(w, (0, pad))
        k_padded = w.shape[1]
        n_groups = k_padded // group_size
        wg = w.reshape(self.out_features, n_groups, group_size)
        max_abs = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 7.0).to(torch.float16)
        q = torch.round(wg / scale.float()).clamp(-7, 7).to(torch.int16) + 8  # [1..15]
        q_flat = q.reshape(self.out_features, k_padded)
        low = q_flat[:, 0::2].to(torch.uint8)
        high = q_flat[:, 1::2].to(torch.uint8)
        packed = (low & 0x0F) | ((high & 0x0F) << 4)
        self.register_buffer("weight_packed", packed.contiguous())
        self.register_buffer("weight_scale", scale.squeeze(2).contiguous())
        if linear.bias is not None:
            self.register_buffer("bias_fp", linear.bias.detach().to(compute_dtype))
        else:
            self.bias_fp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = (self.weight_packed & 0x0F).to(torch.int16) - 8
        high = ((self.weight_packed >> 4) & 0x0F).to(torch.int16) - 8
        k_padded = self.weight_packed.shape[1] * 2
        n_groups = k_padded // self.group_size
        w_q = torch.stack((low, high), dim=2).reshape(self.out_features, n_groups, self.group_size)
        w = (w_q.to(x.dtype) * self.weight_scale.to(x.dtype).unsqueeze(2)).reshape(self.out_features, k_padded)
        if self.pad_in > 0:
            w = w[:, : self.in_features]
        b = self.bias_fp.to(x.dtype) if self.bias_fp is not None else None
        return F.linear(x, w, b)


def _replace_linears_with_int8(module: nn.Module, compute_dtype: torch.dtype = torch.float16) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= 4096:
            setattr(module, name, Int8Linear(child, compute_dtype=compute_dtype))
            replaced += 1
        else:
            replaced += _replace_linears_with_int8(child, compute_dtype=compute_dtype)
    return replaced


def _replace_linears_with_int4(module: nn.Module, group_size: int = 64, compute_dtype: torch.dtype = torch.float16) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.numel() >= 4096:
            setattr(module, name, Int4Linear(child, group_size=group_size, compute_dtype=compute_dtype))
            replaced += 1
        else:
            replaced += _replace_linears_with_int4(child, group_size=group_size, compute_dtype=compute_dtype)
    return replaced


def export_compressed_int4_checkpoint(
    src_dir: Path,
    dst_path: Path,
    group_size: int = 64,
) -> dict:
    """Create a genuinely compressed INT4 group-64 LingBot-Map 2.0 checkpoint on disk."""
    cfg = CheckpointConfig.read(src_dir / "config.json")
    st_path = src_dir / "model.safetensors"
    state = load_file(str(st_path), device="cpu")
    native = NativeModel(cfg.spatial_rope, max_frames=256)
    native.load_state_dict(state, strict=True)
    del state

    native.eval()
    n_q = _replace_linears_with_int4(native.aggregator, group_size=group_size, compute_dtype=torch.float16)

    out_sd: dict[str, torch.Tensor] = {}
    for k, v in native.state_dict().items():
        if v.dtype in (torch.float32, torch.bfloat16):
            out_sd[k] = v.to(torch.float16).contiguous()
        else:
            out_sd[k] = v.contiguous()

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(dst_path))
    orig_mb = st_path.stat().st_size / (1024.0 * 1024.0)
    comp_mb = dst_path.stat().st_size / (1024.0 * 1024.0)
    stats = {
        "source_file": str(st_path),
        "source_mb": round(orig_mb, 2),
        "compressed_file": str(dst_path),
        "compressed_mb": round(comp_mb, 2),
        "compression_ratio": round(orig_mb / max(comp_mb, 1e-6), 2),
        "quantized_linear_layers": n_q,
        "group_size": group_size,
    }
    dst_path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    return stats


def export_compressed_int8_checkpoint(
    src_dir: Path,
    dst_path: Path,
) -> dict:
    """Create a genuinely compressed INT8-quantized LingBot-Map 2.0 checkpoint on disk."""
    cfg = CheckpointConfig.read(src_dir / "config.json")
    st_path = src_dir / "model.safetensors"
    state = load_file(str(st_path), device="cpu")
    native = NativeModel(cfg.spatial_rope, max_frames=256)
    native.load_state_dict(state, strict=True)
    del state

    # Cast non-quantized params to FP16 first, keep INT8 for heavy aggregator linears
    native.eval()
    n_q = _replace_linears_with_int8(native.aggregator, compute_dtype=torch.float16)

    out_sd: dict[str, torch.Tensor] = {}
    for k, v in native.state_dict().items():
        if v.dtype in (torch.float32, torch.bfloat16):
            out_sd[k] = v.to(torch.float16).contiguous()
        else:
            out_sd[k] = v.contiguous()

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(dst_path))
    orig_mb = st_path.stat().st_size / (1024.0 * 1024.0)
    comp_mb = dst_path.stat().st_size / (1024.0 * 1024.0)
    stats = {
        "source_file": str(st_path),
        "source_mb": round(orig_mb, 2),
        "compressed_file": str(dst_path),
        "compressed_mb": round(comp_mb, 2),
        "compression_ratio": round(orig_mb / max(comp_mb, 1e-6), 2),
        "quantized_linear_layers": n_q,
    }
    meta_path = dst_path.with_suffix(".json")
    meta_path.write_text(json.dumps(stats, indent=2))
    return stats


def _load_lingbot_native(
    model_dir: Path,
    *,
    tier: str,
    max_frames: int,
    device: torch.device,
) -> tuple[NativeModel, CheckpointConfig, dict]:
    cfg = CheckpointConfig.read(model_dir / "config.json")
    lite_ckpt = ROOT / "models" / "lingbot-map-v2-lite-int8.safetensors"
    int4_ckpt = ROOT / "models" / "lingbot-map-v2-ultra-int4.safetensors"

    if tier == "mac_int4":
        if not int4_ckpt.exists():
            print(f"[lingbot_mps] Building compressed INT4 group-64 checkpoint -> {int4_ckpt} ...", flush=True)
            export_compressed_int4_checkpoint(model_dir, int4_ckpt, group_size=64)
        native = NativeModel(cfg.spatial_rope, max_frames=max(cfg.scale_frames + 4, max_frames))
        _replace_linears_with_int4(native.aggregator, group_size=64, compute_dtype=torch.float16)
        state = load_file(str(int4_ckpt), device="cpu")
        native.load_state_dict(state, strict=True)
        del state
        for name, param in native.aggregator.named_parameters(recurse=True):
            if param.dtype in (torch.float32, torch.bfloat16):
                param.data = param.data.to(torch.float16)
        for name, buf in native.aggregator.named_buffers(recurse=True):
            if buf.dtype in (torch.float32, torch.bfloat16):
                buf.data = buf.data.to(torch.float16)
        native.camera_head.to(dtype=torch.float32)
        native.depth_head.to(dtype=torch.float32)
        native.eval().to(device)
        _patch_rope_for_mps(native, device)
        disk_mb = int4_ckpt.stat().st_size / (1024.0 * 1024.0)
        return native, cfg, {"tier": "mac_int4", "checkpoint_mb": round(disk_mb, 2), "precision": "INT4 g64 aggregator + FP32 heads"}

    if tier == "mac_lite":
        if not lite_ckpt.exists():
            print(f"[lingbot_mps] Building compressed INT8 checkpoint -> {lite_ckpt} ...", flush=True)
            export_compressed_int8_checkpoint(model_dir, lite_ckpt)
        native = NativeModel(cfg.spatial_rope, max_frames=max(cfg.scale_frames + 4, max_frames))
        _replace_linears_with_int8(native.aggregator, compute_dtype=torch.float16)
        state = load_file(str(lite_ckpt), device="cpu")
        native.load_state_dict(state, strict=True)
        del state
        # Keep heavy aggregator in FP16/INT8; keep geometric heads in FP32 to avoid exp() overflow
        for name, param in native.aggregator.named_parameters(recurse=True):
            if param.dtype in (torch.float32, torch.bfloat16):
                param.data = param.data.to(torch.float16)
        for name, buf in native.aggregator.named_buffers(recurse=True):
            if buf.dtype in (torch.float32, torch.bfloat16):
                buf.data = buf.data.to(torch.float16)
        native.camera_head.to(dtype=torch.float32)
        native.depth_head.to(dtype=torch.float32)
        native.eval().to(device)
        _patch_rope_for_mps(native, device)
        disk_mb = lite_ckpt.stat().st_size / (1024.0 * 1024.0)
        return native, cfg, {"tier": "mac_lite", "checkpoint_mb": round(disk_mb, 2), "precision": "INT8 aggregator + FP32 heads"}

    # mac_heavy: full aggregator weights in FP16, Camera4 & DPT heads in FP32 for exact geometry
    st_path = model_dir / "model.safetensors"
    state = load_file(str(st_path), device="cpu")
    native = NativeModel(cfg.spatial_rope, max_frames=max(cfg.scale_frames + 4, max_frames))
    native.load_state_dict(state, strict=True)
    del state
    native.aggregator.to(dtype=torch.float16)
    native.camera_head.to(dtype=torch.float32)
    native.depth_head.to(dtype=torch.float32)
    native.eval().to(device)
    _patch_rope_for_mps(native, device)
    disk_mb = st_path.stat().st_size / (1024.0 * 1024.0)
    return native, cfg, {"tier": "mac_heavy", "checkpoint_mb": round(disk_mb, 2), "precision": "FP16 aggregator + FP32 heads"}


def cover_resize_with_crop_meta(rgb: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, dict]:
    """Cover-resize and center-crop matching LingBot-Map 2.0, returning exact mapping metadata."""
    raw_h, raw_w = rgb.shape[:2]
    scale = max(out_w / raw_w, out_h / raw_h)
    res_w, res_h = round(raw_w * scale), round(raw_h * scale)
    resized = cv2.resize(rgb, (res_w, res_h), interpolation=cv2.INTER_AREA)
    left = (res_w - out_w) // 2
    top = (res_h - out_h) // 2
    cropped = resized[top : top + out_h, left : left + out_w].copy()
    return cropped, {
        "raw_w": raw_w,
        "raw_h": raw_h,
        "scale": float(scale),
        "left": int(left),
        "top": int(top),
        "out_w": int(out_w),
        "out_h": int(out_h),
    }


def uncrop_depth_to_raw(depth_crop: np.ndarray, meta: dict) -> np.ndarray:
    """Upsample predicted cropped depth back to raw photo geometry (with border clamp for unseen strips)."""
    raw_w, raw_h = meta["raw_w"], meta["raw_h"]
    out_w, out_h = meta["out_w"], meta["out_h"]
    scale = meta["scale"]
    res_w, res_h = round(raw_w * scale), round(raw_h * scale)
    left, top = meta["left"], meta["top"]
    canvas = np.zeros((res_h, res_w), dtype=np.float32)
    canvas[top : top + out_h, left : left + out_w] = depth_crop.astype(np.float32)
    # Mark uncropped regions as 0 (invalid) so fusion never invents geometry there
    full = cv2.resize(canvas, (raw_w, raw_h), interpolation=cv2.INTER_NEAREST)
    # Use linear interpolation strictly inside valid mask
    lin = cv2.resize(depth_crop.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    # Map raw valid box coordinates
    x0 = int(round(left / scale))
    y0 = int(round(top / scale))
    x1 = min(raw_w, int(round((left + out_w) / scale)))
    y1 = min(raw_h, int(round((top + out_h) / scale)))
    out = np.zeros((raw_h, raw_w), dtype=np.float32)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = cv2.resize(lin, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return out


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute Sim(3) transform (s, R, t) minimizing ||s R src + t - dst||_2."""
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2, 2] = -1.0
    R = U @ d @ Vt
    var_s = float(np.sum(sc * sc) / n)
    s = float(np.sum(S * np.diag(d)) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def align_poses_and_depths(
    pred_c2w_cv: np.ndarray,
    gt_c2w_gl: np.ndarray,
    pred_depths: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Align LingBot predicted OpenCV C2W trajectory to Formline OpenGL C2W poses.

    Returns (aligned_c2w_cv_in_gl_world, scale_factor, ate_rmse_meters).
    """
    # Convert OpenGL C2W (X-right, Y-up, Z-back) to OpenCV C2W (X-right, Y-down, Z-fwd)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    gt_c2w_cv = gt_c2w_gl @ flip
    src = pred_c2w_cv[:, :3, 3].astype(np.float64)
    dst = gt_c2w_cv[:, :3, 3].astype(np.float64)
    if len(src) < 3:
        return gt_c2w_cv, 1.0, 0.0
    s, R, t = umeyama_sim3(src, dst)
    aligned = pred_c2w_cv.copy().astype(np.float64)
    for i in range(len(aligned)):
        aligned[i, :3, :3] = R @ aligned[i, :3, :3]
        aligned[i, :3, 3] = s * (R @ aligned[i, :3, 3]) + t
    errs = np.linalg.norm(aligned[:, :3, 3] - dst, axis=1)
    ate = float(np.sqrt(np.mean(errs * errs)))
    return aligned, s, ate


@dataclass
class TierConfig:
    name: str
    width: int
    height: int
    sliding_window: int
    max_frames: int
    scale_frames: int = 8


def align_windowed_sim3(
    pred_c2w_cv: np.ndarray,
    gt_c2w_gl: np.ndarray,
    pred_depths: np.ndarray,
    half_window: int = 4,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Sliding-window local Sim(3) anchoring against session VIO/COLMAP poses.

    Mitigates causal streaming drift on long multi-room walks by estimating a local
    scale factor s_i over [i-half_window, i+half_window], smoothing with a 3-frame
    median filter, and scaling each frame's predicted depth map accordingly.
    Returns (anchored_depths, smooth_scales, window_ate_rmse, global_scale).
    """
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    gt_c2w_cv = gt_c2w_gl @ flip
    src = pred_c2w_cv[:, :3, 3].astype(np.float64)
    dst = gt_c2w_cv[:, :3, 3].astype(np.float64)
    n = len(src)
    if n < 3:
        return pred_depths.astype(np.float32), np.ones(n, dtype=np.float32), 0.0, 1.0

    g_scale, g_R, g_t = umeyama_sim3(src, dst)
    g_scale = abs(float(g_scale)) if abs(g_scale) > 1e-6 else 1.0
    raw_scales = np.full(n, g_scale, dtype=np.float64)
    errs = np.zeros(n, dtype=np.float64)

    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        if hi - lo < 4:
            lo = max(0, min(lo, n - 4))
            hi = min(n, max(hi, 4))
        ws = src[lo:hi]
        wd = dst[lo:hi]
        var_s = float(np.sum((ws - ws.mean(axis=0)) ** 2) / len(ws))
        var_d = float(np.sum((wd - wd.mean(axis=0)) ** 2) / len(wd))
        if var_s < 1e-8 or var_d < 1e-8:
            s_loc, r_loc, t_loc = g_scale, g_R, g_t
        else:
            s_loc, r_loc, t_loc = umeyama_sim3(ws, wd)
            # Clamp wild degenerate local scales to [0.35x, 2.8x] global scale
            if not np.isfinite(s_loc) or s_loc <= 0:
                s_loc = g_scale
            s_loc = float(np.clip(s_loc, 0.35 * g_scale, 2.8 * g_scale))
        raw_scales[i] = s_loc
        p_aligned = s_loc * (r_loc @ src[i]) + t_loc
        errs[i] = float(np.linalg.norm(p_aligned - dst[i]))

    # 3-frame median filter on per-frame local scale to prevent frame-to-frame popping
    smooth_scales = raw_scales.copy()
    for i in range(n):
        lo = max(0, i - 1)
        hi = min(n, i + 2)
        smooth_scales[i] = float(np.median(raw_scales[lo:hi]))

    anchored_depths = (pred_depths.astype(np.float32) * smooth_scales[:, None, None].astype(np.float32))
    window_ate = float(np.sqrt(np.mean(errs * errs)))
    return anchored_depths, smooth_scales.astype(np.float32), window_ate, g_scale


def compute_anchored_depths_for_cache(session_dir: Path, lingbot_dir: Path, half_window: int = 4) -> dict:
    """Compute pred_depths_anchored.npy on an existing cached LingBot output directory."""
    sel_indices = json.loads((lingbot_dir / "selected_indices.json").read_text())
    all_recs = [json.loads(line) for line in (session_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
    recs = [all_recs[i] for i in sel_indices]
    gt_c2w_gl = np.array([r["cameraToWorld"] for r in recs], dtype=np.float64)
    pred_c2w = np.load(lingbot_dir / "pred_poses_c2w_cv.npy")
    pred_depths = np.load(lingbot_dir / "pred_depths_raw.npy")
    anchored, scales, w_ate, g_scale = align_windowed_sim3(pred_c2w, gt_c2w_gl, pred_depths, half_window=half_window)
    np.save(lingbot_dir / "pred_depths_anchored.npy", anchored)
    np.save(lingbot_dir / "window_scales.npy", scales)
    stats_p = lingbot_dir / "model_stats.json"
    stats = json.loads(stats_p.read_text()) if stats_p.exists() else {}
    stats["window_ate_rmse_m"] = round(w_ate, 5)
    stats["window_scale_min"] = round(float(scales.min()), 4)
    stats["window_scale_max"] = round(float(scales.max()), 4)
    stats_p.write_text(json.dumps(stats, indent=2))
    return stats


TIER_CONFIGS = {
    "mac_heavy": TierConfig(
        name="mac_heavy",
        width=512,
        height=288,
        sliding_window=64,
        max_frames=36,
        scale_frames=8,
    ),
    "mac_lite": TierConfig(
        name="mac_lite",
        width=384,
        height=224,
        sliding_window=12,
        max_frames=20,
        scale_frames=8,
    ),
    "mac_int4": TierConfig(
        name="mac_int4",
        width=384,
        height=224,
        sliding_window=12,
        max_frames=20,
        scale_frames=8,
    ),
}


def load_session(session_dir: Path, max_frames: int) -> tuple[dict, list[dict], list[int]]:
    manifest = json.loads((session_dir / "manifest.json").read_text())
    all_records = [json.loads(line) for line in (session_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
    if len(all_records) <= max_frames:
        idx = list(range(len(all_records)))
    else:
        idx = np.linspace(0, len(all_records) - 1, max_frames).round().astype(int).tolist()
    return manifest, [all_records[i] for i in idx], idx


@torch.inference_mode()
def run_lingbot_session(
    session_dir: Path,
    output_dir: Path,
    *,
    tier: str = "mac_heavy",
    max_frames: int | None = None,
    device_str: str | None = None,
    model_dir: Path | None = None,
) -> dict:
    """Run LingBot-Map 2.0 (Heavy or INT8 Compressed Lite) on a Formline session bundle."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tc = TIER_CONFIGS[tier]
    use_max = max_frames if max_frames is not None else tc.max_frames
    model_dir = model_dir or (ROOT / "models" / "lingbot-map-v2-base-streaming")
    device = pick_device(device_str)

    manifest, records, sel_indices = load_session(session_dir, use_max)
    n_frames = len(records)
    print(f"[lingbot_mps] tier={tier} device={device} scene={session_dir.name} frames={n_frames} res={tc.width}x{tc.height} win={tc.sliding_window}", flush=True)

    t_load0 = time.perf_counter()
    native, cfg, model_meta = _load_lingbot_native(model_dir, tier=tier, max_frames=n_frames, device=device)
    load_sec = time.perf_counter() - t_load0
    print(f"[lingbot_mps] model loaded in {load_sec:.2f}s ({model_meta['checkpoint_mb']} MB, {model_meta['precision']})", flush=True)

    # Load and preprocess images
    frames_t = []
    crop_metas = []
    for rec in records:
        p = session_dir / rec["filename"]
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        cropped, cmeta = cover_resize_with_crop_meta(rgb, tc.width, tc.height)
        crop_metas.append(cmeta)
        frames_t.append(torch.from_numpy(cropped).permute(2, 0, 1).float() / 255.0)

    # Ensure prefix fits
    prefix = min(tc.scale_frames, n_frames)
    agg = native.aggregator
    needed = {4, 11, 17, 23}
    compute_dtype = torch.float16

    pred_poses_list = []
    pred_intri_list = []
    pred_depths_list = []
    pred_confs_list = []

    kv = None
    camera_state = None
    count = 0

    t_inf0 = time.perf_counter()

    def _run_step(imgs_1f: torch.Tensor, is_prefix: bool):
        nonlocal kv, camera_state, count
        k_frames, h, w = imgs_1f.shape[1], imgs_1f.shape[3], imgs_1f.shape[4]
        x_in = imgs_1f.to(device=device, dtype=compute_dtype)
        # Keep aggregator buffers in compute dtype cleanly
        tokens, spatial, temporal = agg.embed(x_in, count)
        patches, channels = tokens.shape[-2:]
        features = {}
        if is_prefix:
            kv = MPSKVCache(
                layers=len(agg.global_blocks),
                scale=prefix,
                window=tc.sliding_window,
                special=5,
                dtype=compute_dtype,
                device=device,
            )
            for layer, block in enumerate(agg.global_blocks):
                frame_tokens = agg.frame_blocks[layer](
                    tokens.reshape(k_frames, patches, channels), pos=spatial
                ).reshape(1, k_frames, patches, channels)
                packed, q, k, v = prepare_global(block, frame_tokens, temporal)
                # Full causal/bidirectional attention over prefix initialization frames
                out = F.scaled_dot_product_attention(q, k, v)
                out = out[0].transpose(0, 1)
                k_u = unpack_tokens(k, k_frames, patches, 5)
                v_u = unpack_tokens(v, k_frames, patches, 5)
                # Populate KV cache frame by frame for subsequent streaming
                for fi in range(k_frames):
                    # k_u shape: (1, heads, frames, patches, dim) -> k_u[:, :, fi] is (1, heads, patches, dim)
                    kf = k_u[:, :, fi]
                    vf = v_u[:, :, fi]
                    s = 5
                    if fi < kv.scale:
                        kv.prefix_k[layer].append(kf[:, :, s:, :])
                        kv.prefix_v[layer].append(vf[:, :, s:, :])
                    else:
                        kv.win_k[layer].append(kf[:, :, s:, :])
                        kv.win_v[layer].append(vf[:, :, s:, :])
                    kv.spec_k[layer].append(kf[:, :, :s, :])
                    kv.spec_v[layer].append(vf[:, :, :s, :])
                tokens = finish_global(block, packed, out)
                tokens = unpack_tokens(tokens, k_frames, patches, 5)
                if layer in needed:
                    features[layer] = torch.cat((frame_tokens, tokens), dim=-1)
            kv.count = k_frames
        else:
            for layer, block in enumerate(agg.global_blocks):
                frame_tokens = agg.frame_blocks[layer](
                    tokens.reshape(1, patches, channels), pos=spatial
                ).reshape(1, 1, patches, channels)
                packed, q, k, v = prepare_global(block, frame_tokens, temporal)
                k_u = unpack_tokens(k, 1, patches, 5)[:, :, 0]  # (1, heads, seq, dim)
                v_u = unpack_tokens(v, 1, patches, 5)[:, :, 0]
                out = kv.append_and_attend(layer, q, k_u, v_u)
                tokens = finish_global(block, packed, out)
                tokens = unpack_tokens(tokens, 1, patches, 5)
                if layer in needed:
                    features[layer] = torch.cat((frame_tokens, tokens), dim=-1)
            kv.commit_frame()

        # Run Camera4 & DPT heads in FP32 for crisp geometry stability
        f23 = features[23].float()
        poses, camera_state = native.camera_head(f23, camera_state)
        d_feats = [features[i].float() for i in (4, 11, 17, 23)]
        depth, conf = native.depth_head(d_feats, images=imgs_1f.to(device=device, dtype=torch.float32), patch_start_idx=5)
        res = decode_predictions(
            {"pose_enc": poses, "depth": depth, "depth_conf": conf},
            (h, w),
            output_device="cpu",
        )
        del features, depth, conf, poses
        count += k_frames
        return res

    # Prefix pass
    prefix_tensor = torch.stack(frames_t[:prefix], dim=0)[None]  # (1, P, 3, H, W)
    res0 = _run_step(prefix_tensor, is_prefix=True)
    pred_poses_list.append(res0["poses_c2w"])
    pred_intri_list.append(res0["intrinsics"])
    pred_depths_list.append(res0["depth"])
    pred_confs_list.append(res0["depth_conf"])
    if device.type == "mps":
        torch.mps.synchronize()
    print(f"  [lingbot_mps] prefix ({prefix} frames) done in {time.perf_counter() - t_inf0:.2f}s", flush=True)

    # Online streaming frames
    for fi in range(prefix, n_frames):
        t_f0 = time.perf_counter()
        ft = frames_t[fi][None, None]
        ri = _run_step(ft, is_prefix=False)
        pred_poses_list.append(ri["poses_c2w"])
        pred_intri_list.append(ri["intrinsics"])
        pred_depths_list.append(ri["depth"])
        pred_confs_list.append(ri["depth_conf"])
        if (fi + 1) % 8 == 0 or fi == n_frames - 1:
            if device.type == "mps":
                torch.mps.synchronize()
            print(f"  [lingbot_mps] frame {fi + 1}/{n_frames} ({time.perf_counter() - t_f0:.2f}s/f)", flush=True)

    if device.type == "mps":
        torch.mps.synchronize()
    infer_sec = time.perf_counter() - t_inf0

    pred_c2w = np.concatenate(pred_poses_list, axis=0)
    pred_intri = np.concatenate(pred_intri_list, axis=0)
    pred_depths = np.concatenate(pred_depths_list, axis=0).squeeze(-1)  # (N, H, W)
    pred_confs = np.concatenate(pred_confs_list, axis=0)
    if pred_confs.ndim == 4:
        pred_confs = pred_confs.squeeze(-1)

    # Compute global Sim(3) AND sliding-window VIO-anchored local Sim(3) alignment
    gt_c2w_gl = np.array([r["cameraToWorld"] for r in records], dtype=np.float64)
    aligned_c2w_cv, sim3_scale, ate_rmse = align_poses_and_depths(pred_c2w, gt_c2w_gl, pred_depths)
    anchored_depths, win_scales, win_ate_rmse, _ = align_windowed_sim3(pred_c2w, gt_c2w_gl, pred_depths, half_window=4)

    # Also scale predicted depth maps into metric units using the global trajectory Sim(3) scale
    metric_depths = (pred_depths * abs(sim3_scale)).astype(np.float32)

    # Save outputs
    np.save(output_dir / "pred_depths_raw.npy", pred_depths.astype(np.float32))
    np.save(output_dir / "pred_depths_metric.npy", metric_depths)
    np.save(output_dir / "pred_depths_anchored.npy", anchored_depths)
    np.save(output_dir / "window_scales.npy", win_scales)
    np.save(output_dir / "pred_conf.npy", pred_confs.astype(np.float32))
    np.save(output_dir / "pred_poses_c2w_cv.npy", pred_c2w.astype(np.float64))
    np.save(output_dir / "aligned_poses_c2w_cv.npy", aligned_c2w_cv.astype(np.float64))
    np.save(output_dir / "pred_intrinsics.npy", pred_intri.astype(np.float64))
    (output_dir / "crop_metas.json").write_text(json.dumps(crop_metas))
    (output_dir / "selected_indices.json").write_text(json.dumps(sel_indices))

    stats = {
        **model_meta,
        "scene": session_dir.name,
        "device": str(device),
        "frames": n_frames,
        "resolution": [tc.width, tc.height],
        "sliding_window": tc.sliding_window,
        "load_seconds": round(load_sec, 3),
        "inference_seconds": round(infer_sec, 3),
        "fps": round(n_frames / max(infer_sec, 1e-6), 3),
        "peak_rss_mb": round(peak_rss_mb(), 2),
        "sim3_scale": round(float(sim3_scale), 5),
        "pose_ate_rmse_m": round(float(ate_rmse), 5),
        "window_ate_rmse_m": round(float(win_ate_rmse), 5),
        "window_scale_min": round(float(win_scales.min()), 4),
        "window_scale_max": round(float(win_scales.max()), 4),
        "depth_median_m": round(float(np.median(anchored_depths)), 4),
        "conf_median": round(float(np.median(pred_confs)), 4),
    }
    (output_dir / "model_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[lingbot_mps] DONE {session_dir.name} ({tier}): inf={infer_sec:.2f}s ({stats['fps']:.2f} FPS), ATE={ate_rmse:.4f}m, RSS={stats['peak_rss_mb']:.1f}MB", flush=True)

    # Free MPS memory aggressively
    del native, kv
    if device.type == "mps":
        torch.mps.empty_cache()
    return stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", choices=["mac_heavy", "mac_lite", "mac_int4"], default="mac_heavy")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--export-lite", action="store_true")
    ap.add_argument("--export-int4", action="store_true")
    args = ap.parse_args()
    if args.export_int4:
        st = export_compressed_int4_checkpoint(
            ROOT / "models" / "lingbot-map-v2-base-streaming",
            ROOT / "models" / "lingbot-map-v2-ultra-int4.safetensors",
            group_size=64,
        )
        print(json.dumps(st, indent=2))
    elif args.export_lite:
        st = export_compressed_int8_checkpoint(
            ROOT / "models" / "lingbot-map-v2-base-streaming",
            ROOT / "models" / "lingbot-map-v2-lite-int8.safetensors",
        )
        print(json.dumps(st, indent=2))
    else:
        run_lingbot_session(
            Path(args.session),
            Path(args.out),
            tier=args.tier,
            max_frames=args.max_frames,
            device_str=args.device,
        )
