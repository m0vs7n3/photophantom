"""Pure-PyTorch (CPU/MPS) streaming reference for LingBot-Map 2.0 Base Streaming.

This module is the deterministic, export-friendly reference engine for Phase 1 of
the iPhone LingBot-Map 2.0 plan.  It reproduces upstream ``GCRStream`` streaming
semantics without FlashInfer or CUDA:

* prefix: 8 frames processed together with full bidirectional attention; prefix
  patch K/V is permanently cached;
* online steps: one frame at a time, attending over
  ``[prefix patches | sliding-window patches | all chronological special tokens]``;
* special tokens (1 camera + 4 register, 5/frame) are kept for every committed
  frame;
* post-prefix patch tokens live in a sliding window of ``window`` frames
  (including the current frame);
* RoPE is expressed with real sin/cos tables only (no complex tensors in the
  computational path): DINOv3 frame RoPE uses chunk-half pairing, global 3D RoPE
  uses adjacent-pair pairing;
* ``LinearKMaskedBias`` masks are folded into an effective bias at load time;
* all forward operations are out-of-place (no in-place mutation of user inputs
  or model buffers); mutable state lives in an explicit cache object.

Only ``torch`` is imported at module import time; upstream ``lingbot_map2``
modules are imported lazily inside weight-loading helpers so pure helpers, cache
bookkeeping and unit tests run without the upstream checkout or weights.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.lingbot_iphone import constants as C

__all__ = [
    "FrameOutput",
    "LingBotReference",
    "StreamKVCache",
    "frame_rope",
    "global_rope",
    "apply_frame_rope",
    "apply_global_rope",
    "pack_tokens",
    "unpack_tokens",
    "fold_linear_masked_bias",
    "fold_masked_biases",
    "embed_frames",
    "frame_block_forward",
    "prepare_global_qkv",
    "finish_global",
    "run_global_chunk",
    "camera_head_forward",
    "depth_head_raw",
    "quat_to_mat",
    "decode_pose_enc",
    "decode_depth",
    "load_native_model",
]


# ---------------------------------------------------------------------------
# Token packing helpers (mirroring lingbot_map2.aggregator.base)
# ---------------------------------------------------------------------------


def pack_tokens(tokens: torch.Tensor, special: int = C.SPECIAL_TOKENS) -> torch.Tensor:
    """Pack natural-order ``[..., frames, T, C]`` into patches-first, specials-last.

    Flattens the last two token axes (frames, tokens_per_frame) into one axis:
    all patch tokens across frames first, then all special tokens across frames.
    """
    return torch.cat(
        (
            tokens[..., special:, :].flatten(-3, -2),
            tokens[..., :special, :].flatten(-3, -2),
        ),
        dim=-2,
    )


def unpack_tokens(
    tokens: torch.Tensor,
    frames: int,
    patches: int,
    special: int = C.SPECIAL_TOKENS,
) -> torch.Tensor:
    """Inverse of :func:`pack_tokens` for one leading batch of ``frames`` frames.

    ``patches`` is the natural per-frame token count ``T = P + special`` (upstream
    naming).  Returns ``[batch, C, frames, T, ...]`` natural order (specials first).
    """
    boundary = frames * (patches - special)
    return torch.cat(
        (
            tokens[..., boundary:, :].unflatten(-2, (frames, special)),
            tokens[..., :boundary, :].unflatten(-2, (frames, patches - special)),
        ),
        dim=-2,
    )


# ---------------------------------------------------------------------------
# Real sin/cos RoPE helpers
# ---------------------------------------------------------------------------


def frame_rope(
    positions_or_h,
    width: int | None = None,
    n_frames: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    *,
    base: float = 100.0,
    head_dim: int = C.HEAD_DIM,
    special: int = C.SPECIAL_TOKENS,
    grid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real sin/cos tables for the DINOv3/aggregator 2D frame RoPE.

    Matches upstream ``DinoV3RotaryPositionEmbedding2D(base=100)`` with chunk-half
    pairing: the first 5 special tokens (positions ``(0, 0)``) are unrotated
    (``cos=1, sin=0``); patch positions are 1-based ``(y, x)`` and their centres
    are max-normalized by ``max(grid_h, grid_w)``.

    Two call forms:

    * ``frame_rope(positions)``: ``positions`` is a tensor ``[n, T, 2]`` using the
      upstream convention (0 for specials, 1-based patch coordinates).
    * ``frame_rope(H, W, n_frames=...)``: image pixel dimensions (multiples of
      ``PATCH_SIZE``) unless ``grid=True`` (grid patch dimensions).  Builds the
      upstream positions for ``n_frames`` identical frames.

    Returns ``(cos, sin)`` with shape ``[n, T, head_dim]`` (default head_dim 64),
    float32 unless another ``dtype`` is requested.
    """
    if torch.is_tensor(positions_or_h):
        if width is not None:
            raise TypeError("pass either a positions tensor or H, W integers, not both")
        if positions_or_h.ndim != 3 or positions_or_h.shape[-1] != 2:
            raise ValueError("positions must have shape [n, T, 2]")
        positions = positions_or_h
        dev = positions.device if device is None else torch.device(device)
        positions = positions.to(device=dev)
    else:
        h = int(positions_or_h)
        if width is None:
            raise TypeError("frame_rope(H, W) requires both height and width")
        w = int(width)
        if grid:
            gh, gw = h, w
        else:
            if h <= 0 or w <= 0 or h % C.PATCH_SIZE or w % C.PATCH_SIZE:
                raise ValueError(
                    f"H and W must be positive multiples of {C.PATCH_SIZE}, got {(h, w)}"
                )
            gh, gw = h // C.PATCH_SIZE, w // C.PATCH_SIZE
        if gh <= 0 or gw <= 0:
            raise ValueError(f"invalid patch grid {(gh, gw)}")
        n = 1 if n_frames is None else int(n_frames)
        if n < 1:
            raise ValueError("n_frames must be >= 1")
        dev = torch.device("cpu") if device is None else torch.device(device)
        y = torch.arange(gh, device=dev)
        x = torch.arange(gw, device=dev)
        patch_pos = torch.cartesian_prod(y, x) + 1  # (y, x), 1-based
        zeros = torch.zeros(special, 2, dtype=patch_pos.dtype, device=dev)
        one = torch.cat((zeros, patch_pos), dim=0)  # [T, 2]
        positions = one.unsqueeze(0).expand(n, -1, -1)

    if positions.shape[-1] != 2:
        raise ValueError("positions must have last dimension 2")
    dev = positions.device
    if head_dim % 4:
        raise ValueError("DINOv3 frame RoPE requires head_dim divisible by 4")

    is_patch = (positions > 0).all(dim=-1)  # [n, T]
    max_hw = positions.amax(dim=(1, 2)).clamp(min=1).float()  # [n]
    coords = 2.0 * (positions.float() - 0.5) / max_hw[:, None, None] - 1.0
    periods = base ** (
        2 * torch.arange(head_dim // 4, device=dev, dtype=torch.float32)
        / (head_dim // 2)
    )
    angles = (2 * np.pi * coords[..., None] / periods).flatten(-2).tile(2)
    cos = torch.where(is_patch[..., None], angles.cos(), torch.ones_like(angles))
    sin = torch.where(is_patch[..., None], angles.sin(), torch.zeros_like(angles))
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _inv_freq(dim: int, theta: float, device: torch.device) -> torch.Tensor:
    ar = torch.arange(0, dim, 2, dtype=torch.float64, device=device)[: dim // 2]
    return 1.0 / (theta ** (ar / dim))


def global_rope(
    width: int,
    height: int,
    frame_start: int = 0,
    n_frames: int = 1,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    *,
    theta: float = 10000.0,
    max_seq_len: int | None = None,
    max_frames: int | None = None,
    spatial_normalize: str = "max",
    special: int = C.SPECIAL_TOKENS,
    fhw_dim: tuple[int, int, int] = (20, 22, 22),
    grid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Real sin/cos tables equivalent to upstream ``WanRotaryPosEmbed``.

    Matches ``WanRotaryPosEmbed(attention_head_dim=64, theta=10000,
    spatial_normalize_coords=spatial_normalize)`` for frames
    ``[frame_start, frame_start + n_frames)``.  Head dimension 64 is partitioned
    into time/y/x real dims ``(20, 22, 22)`` -> 10/11/11 complex frequencies.

    Natural token order per frame ``T = 5 + P`` is used: index 0 camera token
    ``(f, h=0, w=0)``, indices 1..4 register tokens ``(f, h=k, w=k)`` with raw
    indexed frequencies, then patches in y-major order with max-normalized
    centres ``2*(coord+0.5)/max(H_grid, W_grid) - 1``.

    Upstream multiplies complex phases with adjacent-pair complex pairing in
    ``apply_rotary_emb``.  The returned ``(cos, sin)`` are full 64-wide vectors
    with each pair's phase repeated at ``2j`` and ``2j+1`` so that
    ``apply_global_rope`` performs the equivalent real rotation.

    ``width``/``height`` are image pixel dimensions (multiples of 16) unless
    ``grid=True`` in which case they are patch-grid ``(ppw, pph)``.
    """
    if spatial_normalize not in ("none", "max"):
        raise ValueError("spatial_normalize must be 'none' or 'max'")
    if len(fhw_dim) != 3 or sum(fhw_dim) != C.HEAD_DIM:
        raise ValueError(f"fhw_dim must sum to {C.HEAD_DIM}, got {fhw_dim}")
    if grid:
        ppw, pph = int(width), int(height)
    else:
        if int(width) <= 0 or int(height) <= 0 or int(width) % C.PATCH_SIZE or int(height) % C.PATCH_SIZE:
            raise ValueError(
                f"width and height must be positive multiples of {C.PATCH_SIZE}, got {(width, height)}"
            )
        ppw, pph = int(width) // C.PATCH_SIZE, int(height) // C.PATCH_SIZE
    if ppw <= 0 or pph <= 0:
        raise ValueError(f"invalid patch grid {(ppw, pph)}")
    frame_start = int(frame_start)
    n_frames = int(n_frames)
    if frame_start < 0 or n_frames < 1:
        raise ValueError("frame_start must be >= 0 and n_frames >= 1")
    if max_seq_len is None:
        max_seq_len = max(1024, int(max_frames)) if max_frames is not None else 1024
    max_seq_len = int(max_seq_len)
    f_end = frame_start + n_frames
    max_pos = max(f_end, max(pph, ppw) + special)
    if max_pos > max_seq_len:
        raise RuntimeError(
            f"global_rope: requested position {max_pos} exceeds max_seq_len={max_seq_len} "
            f"(ppf={n_frames}, pph={pph}, ppw={ppw}, special={special})"
        )

    dev = torch.device("cpu") if device is None else torch.device(device)
    t_dim, h_dim, w_dim = fhw_dim
    inv_t = _inv_freq(t_dim, theta, dev)  # [10]
    inv_h = _inv_freq(h_dim, theta, dev)  # [11]
    inv_w = _inv_freq(w_dim, theta, dev)  # [11]

    # temporal phase per frame (absolute committed frame index)
    f_idx = torch.arange(frame_start, f_end, dtype=torch.float64, device=dev)
    t_ang = f_idx[:, None] * inv_t[None, :]  # [n, 10]

    # special tokens: camera (0,0); registers k=1..4 use raw indexed frequencies
    spec_pos = torch.arange(special, dtype=torch.float64, device=dev)
    h_spec_ang = spec_pos[:, None] * inv_h[None, :]  # [special, 11]
    w_spec_ang = spec_pos[:, None] * inv_w[None, :]  # [special, 11]

    # patches: normalized centres in max mode, indexed positions in none mode
    if spatial_normalize == "max":
        denom = float(max(pph, ppw))
        cy = 2.0 * (torch.arange(pph, dtype=torch.float64, device=dev) + 0.5) / denom - 1.0
        cx = 2.0 * (torch.arange(ppw, dtype=torch.float64, device=dev) + 0.5) / denom - 1.0
    else:
        cy = torch.arange(special, special + pph, dtype=torch.float64, device=dev).to(torch.float64)
        cx = torch.arange(special, special + ppw, dtype=torch.float64, device=dev).to(torch.float64)
    h_patch_ang = cy[:, None] * inv_h[None, :]  # [pph, 11]
    w_patch_ang = cx[:, None] * inv_w[None, :]  # [ppw, 11]
    patches_per_frame = pph * ppw

    # combine: [t, h, w] concatenated on the frequency axis
    t_spec = t_ang[:, None, :].expand(n_frames, special, t_dim // 2)
    h_spec = h_spec_ang[None, :, :].expand(n_frames, special, h_dim // 2)
    w_spec = w_spec_ang[None, :, :].expand(n_frames, special, w_dim // 2)
    spec_ang = torch.cat((t_spec, h_spec, w_spec), dim=-1)  # [n, special, 32]

    h_p = (
        h_patch_ang.reshape(pph, 1, h_dim // 2)
        .expand(pph, ppw, h_dim // 2)
        .reshape(patches_per_frame, h_dim // 2)
    )
    w_p = (
        w_patch_ang.reshape(1, ppw, w_dim // 2)
        .expand(pph, ppw, w_dim // 2)
        .reshape(patches_per_frame, w_dim // 2)
    )
    t_p = t_ang[:, None, :].expand(n_frames, patches_per_frame, t_dim // 2)
    h_p = h_p[None, :, :].expand(n_frames, patches_per_frame, h_dim // 2)
    w_p = w_p[None, :, :].expand(n_frames, patches_per_frame, w_dim // 2)
    patch_ang = torch.cat((t_p, h_p, w_p), dim=-1)  # [n, P, 32]

    angles = torch.cat((spec_ang, patch_ang), dim=1)  # [n, T, 32] float64
    cos_half = torch.cos(angles)
    sin_half = torch.sin(angles)
    # Adjacent-pair complex pairing: repeat each phase for positions 2j, 2j+1.
    cos_full = cos_half.repeat_interleave(2, dim=-1)
    sin_full = sin_half.repeat_interleave(2, dim=-1)
    return cos_full.to(dtype=dtype), sin_full.to(dtype=dtype)


def apply_frame_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply DINOv3 frame RoPE with chunk-half pairing (out-of-place).

    ``x`` has shape ``[..., T, head_dim]`` (typically ``[frames, heads, T, 64]``).
    ``cos``/``sin`` are ``[frames, T, head_dim]`` (or broadcastable); when a
    leading frame dimension and a missing head axis are detected, a singleton
    head axis is inserted so per-frame tables broadcast across heads.
    """
    c = cos.to(device=x.device)
    s = sin.to(device=x.device)
    if x.ndim == 4 and c.ndim == 3 and c.shape[-2:] == x.shape[-2:] and (
        c.shape[0] == x.shape[0] or c.shape[0] == 1
    ):
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    work_dtype = torch.promote_types(c.dtype, s.dtype)
    c = c.to(work_dtype)
    s = s.to(work_dtype)
    xf = x.to(work_dtype)
    half = xf.shape[-1] // 2
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * c + rotated * s).to(x.dtype)


def apply_global_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply global 3D RoPE with adjacent-pair pairing (out-of-place).

    Equivalent to upstream ``apply_rotary_emb`` (complex multiply) using real
    ``cos``/``sin`` ``[..., seq, head_dim]`` tables from :func:`global_rope`.
    """
    c = cos.to(device=x.device)
    s = sin.to(device=x.device)
    work_dtype = torch.promote_types(c.dtype, s.dtype)
    c = c.to(work_dtype)
    s = s.to(work_dtype)
    xf = x.to(work_dtype)
    even = xf[..., 0::2]
    odd = xf[..., 1::2]
    rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
    return (xf * c + rotated * s).to(x.dtype)


# ---------------------------------------------------------------------------
# LinearKMaskedBias folding
# ---------------------------------------------------------------------------


def fold_linear_masked_bias(linear: nn.Linear) -> nn.Linear:
    """Return a plain ``nn.Linear`` with ``bias_mask`` folded into the bias.

    Upstream DINOv3 ``LinearKMaskedBias`` computes ``bias * bias_mask`` on every
    forward (with a persistent ``bias_mask`` buffer).  Folding removes the mask
    (and its NaN placeholder hazard) from the exported graph.  The input module
    is left untouched; a new ``nn.Linear`` with copied weight and effective bias
    is returned.  Non-masked linears are returned as-is.
    """
    mask = getattr(linear, "bias_mask", None)
    if mask is None:
        return linear
    if not isinstance(linear, nn.Linear):
        raise TypeError("fold_linear_masked_bias expects an nn.Linear with bias_mask")
    folded = nn.Linear(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        folded.weight.copy_(linear.weight.detach())
        if linear.bias is not None:
            b = linear.bias.detach()
            m = mask.detach().to(device=b.device, dtype=b.dtype)
            if not bool(torch.isfinite(m).all()):
                # Upstream's NaN placeholder would poison the bias; treat
                # non-finite mask entries as masked-out zeros.
                m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            folded.bias.copy_(b * m)
    folded.train(linear.training)
    return folded


def fold_masked_biases(module: nn.Module) -> nn.Module:
    """Recursively replace every ``LinearKMaskedBias`` child with a folded ``nn.Linear``."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and getattr(child, "bias_mask", None) is not None:
            setattr(module, name, fold_linear_masked_bias(child))
        else:
            fold_masked_biases(child)
    return module


# ---------------------------------------------------------------------------
# Streaming KV cache (prefix patches | sliding-window patches | special tokens)
# ---------------------------------------------------------------------------


class StreamKVCache:
    """Pure-PyTorch streaming KV cache matching upstream prefix/window/special layout.

    Per global-block layer, K and V are stored separately with RoPE already
    applied, in SDPA layout ``[1, heads, seq, head_dim]``:

    * ``k_prefix`` / ``v_prefix``: patch tokens of frames ``[0, scale)``, permanently
      resident;
    * ``k_window`` / ``v_window``: patch tokens of the last ``window`` post-prefix
      frames (the current frame is included during a pending transaction, and
      once committed);
    * ``k_special`` / ``v_special``: 5 special tokens per frame, chronological,
      for every committed frame.

    Tokens given to :meth:`write` / :meth:`commit_prefill` are in natural
    per-frame order (specials first, then patches), matching upstream
    ``unpack_tokens``.  Active attention keys/values are concatenated as
    ``[prefix patches | window patches | special tokens]``; order is irrelevant
    to softmax, matching upstream's paged plan.

    Online updates are transactional::

        cache.begin()
        cache.write(layer, k_nat, v_nat)   # for every layer
        k_all, v_all = cache.active_kv(layer, include_pending=True)
        cache.commit()                     # or cache.rollback()
    """

    def __init__(
        self,
        *,
        layers: int,
        scale: int = C.PREFIX_FRAMES,
        window: int = C.DEFAULT_WINDOW,
        special: int = C.SPECIAL_TOKENS,
        max_frames: int = C.DEFAULT_MAX_FRAMES,
        heads: int | None = None,
        head_dim: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        for name, value in (
            ("layers", layers),
            ("scale", scale),
            ("window", window),
            ("special", special),
            ("max_frames", max_frames),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if max_frames < scale:
            raise ValueError("max_frames must accommodate the initialization prefix")
        self.layers = layers
        self.scale = scale
        self.window = window
        self.special = special
        self.max_frames = max_frames
        self.heads = heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self.pending: dict[str, list[torch.Tensor | None]] | None = None
        self.reset()

    # -- state -------------------------------------------------------------
    def reset(self) -> None:
        self.k_prefix: list[torch.Tensor | None] = [None] * self.layers
        self.v_prefix: list[torch.Tensor | None] = [None] * self.layers
        self.k_window: list[torch.Tensor | None] = [None] * self.layers
        self.v_window: list[torch.Tensor | None] = [None] * self.layers
        self.k_special: list[torch.Tensor | None] = [None] * self.layers
        self.v_special: list[torch.Tensor | None] = [None] * self.layers
        self.committed_frames = 0
        self.prefix_frames = 0
        self.window_frames = 0
        self.patches_per_frame: int | None = None
        self.pending = None

    def _check_layer(self, layer: int) -> None:
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise IndexError(f"layer must be in [0, {self.layers - 1}], got {layer!r}")

    def _note_geometry(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if not torch.is_tensor(k) or not torch.is_tensor(v):
            raise TypeError("k and v must be tensors")
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("k and v must have shape [1, heads, T, head_dim]")
        if k.shape != v.shape:
            raise ValueError(f"k/v shape mismatch: {tuple(k.shape)} vs {tuple(v.shape)}")
        if k.shape[0] != 1:
            raise ValueError("cache tensors require batch dimension 1")
        tokens_per_frame = k.shape[2]
        if tokens_per_frame <= self.special:
            raise ValueError(
                f"tokens per frame ({tokens_per_frame}) must exceed special tokens ({self.special})"
            )
        patches = tokens_per_frame - self.special
        if self.patches_per_frame is None:
            self.patches_per_frame = patches
        elif self.patches_per_frame != patches:
            raise ValueError(
                f"inconsistent patches per frame: {patches} != {self.patches_per_frame}"
            )
        heads, head_dim = k.shape[1], k.shape[3]
        if self.heads is None:
            self.heads = heads
        elif self.heads != heads:
            raise ValueError(f"inconsistent heads: {heads} != {self.heads}")
        if self.head_dim is None:
            self.head_dim = head_dim
        elif self.head_dim != head_dim:
            raise ValueError(f"inconsistent head_dim: {head_dim} != {self.head_dim}")

    def _empty(self, ref: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            (1, int(self.heads), 0, int(self.head_dim)),
            dtype=ref.dtype,
            device=ref.device,
        )

    def _move(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(device=self.device, dtype=self.dtype)

    # -- prefill -----------------------------------------------------------
    def commit_prefill(
        self,
        k_by_layer: Sequence[torch.Tensor],
        v_by_layer: Sequence[torch.Tensor],
    ) -> None:
        """Commit the initialization batch of frames (typically n == scale == 8).

        ``k_by_layer`` / ``v_by_layer`` hold one tensor per layer with shape
        ``[1, heads, n_frames, T, head_dim]`` in natural per-frame order
        (specials first).  Frames with index < ``scale`` populate the permanent
        prefix; any beyond ``scale`` populate the sliding window.  Special tokens
        of every frame are stored chronologically.
        """
        if self.pending is not None:
            raise RuntimeError("nested append: commit or rollback pending frame first")
        if self.committed_frames != 0:
            raise RuntimeError("commit_prefill requires an empty cache")
        if len(k_by_layer) != self.layers or len(v_by_layer) != self.layers:
            raise ValueError(f"expected {self.layers} layer tensors")
        k0 = k_by_layer[0]
        if k0.ndim != 5:
            raise ValueError("commit_prefill expects [1, heads, n_frames, T, head_dim] tensors")
        n_frames = int(k0.shape[2])
        if n_frames <= 0:
            raise ValueError("prefill requires at least one frame")
        if self.committed_frames + n_frames > self.max_frames:
            raise ValueError("keyframe capacity reached")

        # Validate all layers before mutating anything.
        prepared: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in range(self.layers):
            k = self._move(k_by_layer[layer])
            v = self._move(v_by_layer[layer])
            if k.ndim != 5 or v.ndim != 5:
                raise ValueError("commit_prefill expects 5D per-layer tensors")
            if k.shape != v.shape:
                raise ValueError("k/v shape mismatch in commit_prefill")
            if k.shape[0] != 1 or k.shape[2] != n_frames:
                raise ValueError("commit_prefill tensors must share [1, heads, n_frames, T, head_dim]")
            tokens_per_frame = int(k.shape[3])
            if tokens_per_frame <= self.special:
                raise ValueError("tokens per frame must exceed special token count")
            patches = tokens_per_frame - self.special
            if self.patches_per_frame is None:
                self.patches_per_frame = patches
            elif self.patches_per_frame != patches:
                raise ValueError("inconsistent patches per frame across layers/frames")
            heads, head_dim = int(k.shape[1]), int(k.shape[4])
            if self.heads is None:
                self.heads = heads
            elif self.heads != heads:
                raise ValueError("inconsistent head count")
            if self.head_dim is None:
                self.head_dim = head_dim
            elif self.head_dim != head_dim:
                raise ValueError("inconsistent head_dim")
            prepared.append((k, v))

        p = int(self.patches_per_frame)
        spec = self.special
        prefix_n = min(n_frames, self.scale)
        window_start = prefix_n
        window_count_n = n_frames - window_start
        if window_count_n > self.window:
            window_start = n_frames - self.window
            window_count_n = self.window
        new_prefix_frames = prefix_n
        new_window_frames = window_count_n

        new_k_prefix: list[torch.Tensor | None] = [None] * self.layers
        new_v_prefix: list[torch.Tensor | None] = [None] * self.layers
        new_k_window: list[torch.Tensor | None] = [None] * self.layers
        new_v_window: list[torch.Tensor | None] = [None] * self.layers
        new_k_special: list[torch.Tensor | None] = [None] * self.layers
        new_v_special: list[torch.Tensor | None] = [None] * self.layers
        for layer, (k, v) in enumerate(prepared):
            heads, head_dim = int(k.shape[1]), int(k.shape[4])
            k_patches = k[:, :, :, spec:, :]  # [1, heads, n, P, hd]
            v_patches = v[:, :, :, spec:, :]
            k_specials = k[:, :, :, :spec, :]  # [1, heads, n, spec, hd]
            v_specials = v[:, :, :, :spec, :]
            k_prefix = k_patches[:, :, :prefix_n].reshape(1, heads, prefix_n * p, head_dim)
            v_prefix = v_patches[:, :, :prefix_n].reshape(1, heads, prefix_n * p, head_dim)
            if window_count_n > 0:
                k_win = k_patches[:, :, window_start:].reshape(
                    1, heads, window_count_n * p, head_dim
                )
                v_win = v_patches[:, :, window_start:].reshape(
                    1, heads, window_count_n * p, head_dim
                )
            else:
                k_win = None
                v_win = None
            new_k_prefix[layer] = k_prefix if prefix_n > 0 else None
            new_v_prefix[layer] = v_prefix if prefix_n > 0 else None
            new_k_window[layer] = k_win
            new_v_window[layer] = v_win
            new_k_special[layer] = k_specials.reshape(1, heads, n_frames * spec, head_dim)
            new_v_special[layer] = v_specials.reshape(1, heads, n_frames * spec, head_dim)

        self.k_prefix = new_k_prefix
        self.v_prefix = new_v_prefix
        self.k_window = new_k_window
        self.v_window = new_v_window
        self.k_special = new_k_special
        self.v_special = new_v_special
        self.prefix_frames = new_prefix_frames
        self.window_frames = new_window_frames
        self.committed_frames = n_frames
        self.pending = None

    # -- online transaction -------------------------------------------------
    def begin(self) -> None:
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.committed_frames >= self.max_frames:
            raise ValueError("keyframe capacity reached")
        self.pending = {
            "k": [None] * self.layers,
            "v": [None] * self.layers,
        }

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write one layer's pending frame K/V, natural order [1, heads, T, head_dim]."""
        if self.pending is None:
            raise RuntimeError("write requires an active begin() transaction")
        self._check_layer(layer)
        if self.pending["k"][layer] is not None:
            raise RuntimeError(f"layer {layer} already written in this transaction")
        if not torch.is_tensor(k) or not torch.is_tensor(v):
            raise TypeError("k and v must be tensors")
        k = self._move(k)
        v = self._move(v)
        self._note_geometry(k, v)
        self.pending["k"][layer] = k
        self.pending["v"][layer] = v

    def commit(self) -> None:
        """Commit the pending frame, updating prefix/window/special tensors."""
        if self.pending is None:
            raise RuntimeError("commit requires an active begin() transaction")
        if any(x is None for x in self.pending["k"]) or any(
            x is None for x in self.pending["v"]
        ):
            raise RuntimeError("incomplete append: not all layers written")
        if self.committed_frames >= self.max_frames:
            raise ValueError("keyframe capacity reached")
        frame_index = self.committed_frames
        p = int(self.patches_per_frame)
        spec = self.special
        new_k_prefix = list(self.k_prefix)
        new_v_prefix = list(self.v_prefix)
        new_k_window = list(self.k_window)
        new_v_window = list(self.v_window)
        new_k_special = list(self.k_special)
        new_v_special = list(self.v_special)
        max_window_tokens = self.window * p
        for layer in range(self.layers):
            k = self.pending["k"][layer]
            v = self.pending["v"][layer]
            assert k is not None and v is not None
            k_patches = k[:, :, spec:, :]
            v_patches = v[:, :, spec:, :]
            k_spec = k[:, :, :spec, :]
            v_spec = v[:, :, :spec, :]
            if frame_index < self.scale:
                old_kp = self.k_prefix[layer]
                new_k_prefix[layer] = (
                    k_patches if old_kp is None else torch.cat((old_kp, k_patches), dim=2)
                )
                old_vp = self.v_prefix[layer]
                new_v_prefix[layer] = (
                    v_patches if old_vp is None else torch.cat((old_vp, v_patches), dim=2)
                )
            else:
                old_kw = self.k_window[layer]
                kw = k_patches if old_kw is None else torch.cat((old_kw, k_patches), dim=2)
                if kw.shape[2] > max_window_tokens:
                    kw = kw[:, :, -max_window_tokens:, :]
                old_vw = self.v_window[layer]
                vw = v_patches if old_vw is None else torch.cat((old_vw, v_patches), dim=2)
                if vw.shape[2] > max_window_tokens:
                    vw = vw[:, :, -max_window_tokens:, :]
                new_k_window[layer] = kw
                new_v_window[layer] = vw
            old_ks = self.k_special[layer]
            new_k_special[layer] = (
                k_spec if old_ks is None else torch.cat((old_ks, k_spec), dim=2)
            )
            old_vs = self.v_special[layer]
            new_v_special[layer] = (
                v_spec if old_vs is None else torch.cat((old_vs, v_spec), dim=2)
            )
        self.k_prefix = new_k_prefix
        self.v_prefix = new_v_prefix
        self.k_window = new_k_window
        self.v_window = new_v_window
        self.k_special = new_k_special
        self.v_special = new_v_special
        self.committed_frames = frame_index + 1
        self.prefix_frames = min(frame_index + 1, self.scale)
        self.window_frames = min(max((frame_index + 1) - self.scale, 0), self.window)
        self.pending = None

    def rollback(self) -> None:
        """Discard the pending transaction without changing committed state."""
        self.pending = None

    def append_frame(self, k_by_layer: Sequence[torch.Tensor], v_by_layer: Sequence[torch.Tensor]) -> None:
        """Convenience: begin + write all layers + commit for one frame."""
        self.begin()
        try:
            for layer in range(self.layers):
                self.write(layer, k_by_layer[layer], v_by_layer[layer])
            self.commit()
        except Exception:
            self.rollback()
            raise

    # -- reads -------------------------------------------------------------
    def active_kv(
        self, layer: int, include_pending: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return active (K, V) ``[1, heads, seq, head_dim]`` for ``layer``.

        Order: ``[prefix patches | window patches | special tokens]``.  When
        ``include_pending`` is true and a pending frame has been written for this
        layer, its patches are appended to the window (trimmed to ``window``
        frames) and its special tokens appended to the specials.
        """
        self._check_layer(layer)
        k_avail = [
            t
            for t in (
                self.k_prefix[layer],
                self.k_window[layer],
                self.k_special[layer],
                None
                if (self.pending is None or not include_pending)
                else self.pending["k"][layer],
            )
            if t is not None
        ]
        if not k_avail:
            raise ValueError(f"cache is empty for layer {layer}")
        k_ref = k_avail[0]
        empty = self._empty(k_ref)

        k_prefix = self.k_prefix[layer]
        if k_prefix is None:
            k_prefix = empty
        v_prefix = self.v_prefix[layer]
        if v_prefix is None:
            v_prefix = empty

        # window plus pending patches (trimmed to window frames)
        k_window = self.k_window[layer]
        v_window = self.v_window[layer]
        pending_k = None
        pending_v = None
        if (
            include_pending
            and self.pending is not None
            and self.pending["k"][layer] is not None
        ):
            pending_k = self.pending["k"][layer]
            pending_v = self.pending["v"][layer]
        max_window_tokens = self.window * int(self.patches_per_frame)
        if pending_k is not None:
            pk = pending_k[:, :, self.special :, :]
            pv = pending_v[:, :, self.special :, :]
            k_win_eff = pk if k_window is None else torch.cat((k_window, pk), dim=2)
            v_win_eff = pv if v_window is None else torch.cat((v_window, pv), dim=2)
            if k_win_eff.shape[2] > max_window_tokens:
                k_win_eff = k_win_eff[:, :, -max_window_tokens:, :]
                v_win_eff = v_win_eff[:, :, -max_window_tokens:, :]
        else:
            k_win_eff = k_window if k_window is not None else empty
            v_win_eff = v_window if v_window is not None else empty

        k_special = self.k_special[layer]
        if k_special is None:
            k_special = empty
        v_special = self.v_special[layer]
        if v_special is None:
            v_special = empty
        if pending_k is not None:
            pk_s = pending_k[:, :, : self.special, :]
            pv_s = pending_v[:, :, : self.special, :]
            k_spec_eff = (
                pk_s if k_special.shape[2] == 0 else torch.cat((k_special, pk_s), dim=2)
            )
            v_spec_eff = (
                pv_s if v_special.shape[2] == 0 else torch.cat((v_special, pv_s), dim=2)
            )
        else:
            k_spec_eff = k_special
            v_spec_eff = v_special

        k_all = torch.cat((k_prefix, k_win_eff, k_spec_eff), dim=2)
        v_all = torch.cat((v_prefix, v_win_eff, v_spec_eff), dim=2)
        return k_all, v_all

    def counts(self) -> dict[str, Any]:
        """Committed token counts and sequence geometry (no tensor references)."""
        p = self.patches_per_frame
        prefix_tokens = self.prefix_frames * p if p is not None else 0
        window_tokens = self.k_window[0].shape[2] if self.k_window[0] is not None else 0
        special_tokens = self.committed_frames * self.special
        return {
            "committed_frames": self.committed_frames,
            "prefix_frames": self.prefix_frames,
            "window_frames": self.window_frames,
            "patches_per_frame": p,
            "tokens_per_frame": (p + self.special) if p is not None else None,
            "prefix_patch_tokens": prefix_tokens,
            "window_patch_tokens": int(window_tokens),
            "special_tokens": special_tokens,
            "total_tokens": int(prefix_tokens + window_tokens + special_tokens),
            "pending": self.pending is not None,
            "scale": self.scale,
            "window": self.window,
            "max_frames": self.max_frames,
        }

    def state(self) -> dict[str, Any]:
        """Introspection snapshot: counts, geometry and per-layer tensor shapes."""
        out = self.counts()
        out["layers"] = self.layers
        out["heads"] = self.heads
        out["head_dim"] = self.head_dim
        shapes = []
        for layer in range(self.layers):
            def _s(t):
                return list(t.shape) if t is not None else None

            shapes.append(
                {
                    "k_prefix": _s(self.k_prefix[layer]),
                    "v_prefix": _s(self.v_prefix[layer]),
                    "k_window": _s(self.k_window[layer]),
                    "v_window": _s(self.v_window[layer]),
                    "k_special": _s(self.k_special[layer]),
                    "v_special": _s(self.v_special[layer]),
                }
            )
        out["layer_shapes"] = shapes
        return out


# ---------------------------------------------------------------------------
# Model building / loading
# ---------------------------------------------------------------------------


def _resolve_weights_dir(weights_dir: str | Path | None) -> Path:
    path = C.WEIGHTS_DIR if weights_dir is None else Path(weights_dir).expanduser()
    return Path(path)


def _config_get(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _prepare_native_model(
    native: nn.Module,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    fold: bool = True,
) -> nn.Module:
    """Fold masks, set eval mode, cast aggregator to ``dtype`` and heads to fp32."""
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"dtype must be float32/float16/bfloat16, got {dtype!r}")
    if fold:
        fold_masked_biases(native)
    native.eval()
    target = torch.device(device)
    if isinstance(native, torch.nn.Module):
        native.to(device=target)
    agg = getattr(native, "aggregator", None)
    if agg is not None and hasattr(agg, "to"):
        agg.to(device=target, dtype=dtype)
    for name in ("camera_head", "depth_head"):
        head = getattr(native, name, None)
        if head is not None and hasattr(head, "to"):
            head.to(device=target, dtype=torch.float32)
    return native


def load_native_model(
    weights_dir: str | Path | None = None,
    max_frames: int = C.DEFAULT_MAX_FRAMES,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, Any]:
    """Load upstream ``NativeModel`` + ``CheckpointConfig`` from a local weights dir.

    The directory must contain ``config.json`` and either ``model.safetensors``
    or ``model_weights.pt``.  Weights are read with ``safetensors.torch.load_file``
    or ``torch.load(..., map_location="cpu", mmap=True, weights_only=True)``.
    ``LinearKMaskedBias`` masks are folded into plain biases; the aggregator is
    cast to ``dtype`` on ``device`` while the camera/depth heads stay float32.

    Returns ``(native, config)``.
    """
    if type(max_frames) is not int or max_frames < C.PREFIX_FRAMES:
        raise ValueError(
            f"max_frames must be an integer >= {C.PREFIX_FRAMES}, got {max_frames!r}"
        )
    root = _resolve_weights_dir(weights_dir)
    try:
        from tools.lingbot_iphone.export_coreai import load_native_model as _stream_load_native
    except Exception:
        _stream_load_native = None
    if _stream_load_native is not None:
        # Stream weights straight into a meta-initialized model (avoids holding a full
        # FP32 state dict + FP32 model simultaneously on 16 GB machines).
        native, config = _stream_load_native(
            weights_dir=root,
            device=device,
            max_frames=int(max_frames),
            dtype=dtype,
        )
        _prepare_native_model(native, dtype=dtype, device=device, fold=True)
        return native, config

    C.ensure_upstream_on_path()
    from lingbot_map2.models.gcr_base import NativeModel
    from lingbot_map2.utils.checkpoint import CheckpointConfig

    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"checkpoint config not found: {config_path}")
    safetensors_path = root / "model.safetensors"
    pt_path = root / "model_weights.pt"
    if safetensors_path.is_file():
        weights_path = safetensors_path
    elif pt_path.is_file():
        weights_path = pt_path
    else:
        raise FileNotFoundError(
            f"no model.safetensors or model_weights.pt found in {root}"
        )
    config = CheckpointConfig.read(config_path)
    if max_frames < int(config.scale_frames):
        raise ValueError("max_frames must accommodate the initialization prefix")
    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(weights_path), device="cpu")
    else:
        checkpoint_data = torch.load(weights_path, map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(checkpoint_data, dict):
            raise ValueError("expected a model state dictionary or model-only export")
        if checkpoint_data.get("training_mode", "causal") != "causal":
            raise ValueError("checkpoint metadata contradicts the causal configuration")
        state = checkpoint_data.get("model", checkpoint_data)
        del checkpoint_data
    native = NativeModel(config.spatial_rope, max_frames=int(max_frames))
    native.load_state_dict(state, strict=True)
    del state
    _prepare_native_model(native, dtype=dtype, device=device, fold=True)
    return native, config


# ---------------------------------------------------------------------------
# Forward building blocks (exposed for chunked export / unit tests)
# ---------------------------------------------------------------------------


def embed_frames(
    native: nn.Module,
    images: torch.Tensor,
    frame_start: int,
    *,
    compute_dtype: torch.dtype | None = None,
    special: int = C.SPECIAL_TOKENS,
) -> torch.Tensor:
    """DINOv3 patch embedding + camera/register special tokens.

    ``images`` is float32 ``[n, 3, H, W]`` in ``[0, 1]``.  ``frame_start`` is the
    committed-frame clock: at ``frame_start == 0`` the first frame uses the
    initial camera/register token variant (index 0) and subsequent frames use
    variant 1; any later call uses variant 1 for all frames (upstream
    ``Aggregator.embed``).  Returns natural-order tokens ``[n, T, D]``.
    """
    agg = native.aggregator
    if compute_dtype is None:
        compute_dtype = next(agg.patch_embed.parameters()).dtype
    n, channels, h, w = images.shape
    if channels != 3:
        raise ValueError("images must have 3 channels")
    device = images.device
    mean = agg._resnet_mean.to(device=device, dtype=torch.float32)
    std = agg._resnet_std.to(device=device, dtype=torch.float32)
    pixels = ((images.to(torch.float32) - mean) / std).view(n, 3, h, w)
    pixels = pixels.to(dtype=compute_dtype)
    patches = agg.patch_embed(pixels)
    if isinstance(patches, dict):
        patches = patches["x_norm_patchtokens"]
    dim = patches.shape[-1]

    specials = []
    for template in (agg.camera_token, agg.register_token):
        if frame_start == 0:
            if n == 1:
                values = template[:, :1]
            else:
                values = torch.cat(
                    (template[:, :1], template[:, 1:].expand(1, n - 1, -1, -1)),
                    dim=1,
                )
        else:
            values = template[:, 1:].expand(1, n, -1, -1)
        specials.append(values.reshape(n, -1, dim))
    tokens = torch.cat((*specials, patches), dim=1)
    if tokens.shape[1] - special != patches.shape[1]:
        raise RuntimeError("unexpected token layout in embed_frames")
    return tokens


def frame_block_forward(
    block: nn.Module,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Per-frame transformer block with real DINOv3 frame RoPE (out-of-place)."""
    normed = block.norm1(x)
    q, k, v = block.attn.project(normed)
    q = apply_frame_rope(q, cos, sin)
    k = apply_frame_rope(k, cos, sin)
    out = F.scaled_dot_product_attention(q, k, v)
    out = out.transpose(1, 2).reshape(x.shape)
    x = x + block.ls1(block.attn.proj_drop(block.attn.proj(out)))
    return x + block.ls2(block.mlp(block.norm2(x)))


def prepare_global_qkv(
    block: nn.Module,
    tokens_natural: torch.Tensor,
    rope_cos_packed: torch.Tensor,
    rope_sin_packed: torch.Tensor,
    *,
    special: int = C.SPECIAL_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack tokens, project Q/K/V, and apply real global RoPE (out-of-place).

    ``tokens_natural`` is ``[1, n, T, D]`` natural order.  ``rope_cos_packed`` /
    ``rope_sin_packed`` are ``[n*T, head_dim]`` (or broadcastable) in packed
    (patches-first, specials-last) order, e.g. from
    ``pack_tokens(global_rope(...), special)``.
    """
    packed = pack_tokens(tokens_natural, special)
    q, k, v = block.attn.project(block.norm1(packed))  # [1, heads, seq, head_dim]
    c = rope_cos_packed
    s = rope_sin_packed
    if c.ndim == 2:
        c = c[None, None]
        s = s[None, None]
    elif c.ndim == 3:
        c = c[None]
        s = s[None]
    q = apply_global_rope(q, c, s)
    k = apply_global_rope(k, c, s)
    return packed, q, k, v


def finish_global(
    block: nn.Module,
    packed: torch.Tensor,
    attention_output: torch.Tensor,
) -> torch.Tensor:
    """Pure output projection + FFN residuals for a global block.

    ``attention_output`` has shape ``[seq, heads, head_dim]`` (upstream
    ``finish_global`` layout).  Returns ``[1, seq, D]`` in packed order.
    """
    attention = block.attn
    out = attention_output[None].transpose(1, 2)
    out = out.transpose(1, 2).reshape(packed.shape)
    x = packed + block.ls1(attention.proj_drop(attention.proj(out)))
    x = x + block.ls2(block.mlp(block.norm2(x)))
    return x


def run_global_chunk(
    aggregator: nn.Module,
    tokens: torch.Tensor,
    *,
    frame_start: int,
    spatial_cos: torch.Tensor,
    spatial_sin: torch.Tensor,
    temporal_cos: torch.Tensor,
    temporal_sin: torch.Tensor,
    layer_indices: Iterable[int] | None = None,
    cache: StreamKVCache | None = None,
    feature_layers: Sequence[int] = C.FEATURE_LAYERS,
    return_kv: bool = False,
    special: int = C.SPECIAL_TOKENS,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]] | tuple[
    torch.Tensor, dict[int, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]
]:
    """Run a contiguous/subset slice of interleaved frame+global blocks.

    ``tokens`` is ``[n, T, D]`` in natural order.  ``spatial_cos/sin`` are
    ``[n, T, head_dim]`` (or ``[1, T, head_dim]``) frame-RoPE tables;
    ``temporal_cos/sin`` are ``[n, T, head_dim]`` natural-order global-RoPE
    tables.  With ``cache is None`` this performs full bidirectional attention
    across all ``n`` frames (prefix prefill mode).  With ``cache`` provided,
    ``n`` must be 1: each layer writes its pending frame into the transactional
    cache and attends over the cache's active K/V (online step mode).

    ``feature_layers`` selects which global layer indices emit
    ``cat(frame_tokens, global_tokens, dim=-1)`` into the returned features dict.

    Returns ``(tokens_out [n,T,D], features {layer: [n,T,2D]})``; when
    ``return_kv=True`` (prefix mode), also returns per-layer
    ``(k_nat, v_nat)`` each ``[1, heads, n, T, head_dim]`` in natural order,
    ready for :meth:`StreamKVCache.commit_prefill`.
    """
    if tokens.ndim != 3:
        raise ValueError("tokens must have shape [n, T, D] in natural order")
    n, t, d = tokens.shape
    p = t - special
    if p <= 0:
        raise ValueError(f"tokens per frame ({t}) must exceed special tokens ({special})")
    if cache is not None and n != 1:
        raise ValueError("online cache mode requires exactly one frame (n == 1)")

    frame_blocks = aggregator.frame_blocks
    global_blocks = aggregator.global_blocks
    if layer_indices is None:
        layer_indices = range(len(global_blocks))
    layer_indices = [int(i) for i in layer_indices]
    for i in layer_indices:
        if not 0 <= i < len(global_blocks) or i >= len(frame_blocks):
            raise IndexError(f"layer index {i} out of range")

    feature_set = set(int(i) for i in feature_layers)
    features: dict[int, torch.Tensor] = {}
    kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []

    # packed global-RoPE tables: [n*T, head_dim] (patches all frames, then specials)
    rope_cos_packed = pack_tokens(temporal_cos, special)
    rope_sin_packed = pack_tokens(temporal_sin, special)

    cur = tokens
    for layer in layer_indices:
        frame_tokens = frame_block_forward(
            frame_blocks[layer], cur, spatial_cos, spatial_sin
        )  # [n, T, D]
        frame_tokens_b = frame_tokens.unsqueeze(0)  # [1, n, T, D]
        packed, q, k, v = prepare_global_qkv(
            global_blocks[layer],
            frame_tokens_b,
            rope_cos_packed,
            rope_sin_packed,
            special=special,
        )
        if cache is None:
            attn = F.scaled_dot_product_attention(q, k, v)  # [1, heads, n*T, hd]
            attn_seq = attn[0].transpose(0, 1)  # [n*T, heads, hd]
            if return_kv:
                k_nat = unpack_tokens(k, n, t, special)  # [1, heads, n, T, hd]
                v_nat = unpack_tokens(v, n, t, special)
                kv_list.append((k_nat, v_nat))
        else:
            k_nat = unpack_tokens(k, 1, t, special)[:, :, 0]  # [1, heads, T, hd]
            v_nat = unpack_tokens(v, 1, t, special)[:, :, 0]
            cache.write(layer, k_nat, v_nat)
            k_all, v_all = cache.active_kv(layer, include_pending=True)
            attn = F.scaled_dot_product_attention(q, k_all, v_all)  # [1, heads, T, hd]
            attn_seq = attn[0].transpose(0, 1)  # [T, heads, hd]

        updated = finish_global(global_blocks[layer], packed, attn_seq)  # [1, n*T, D]
        cur = unpack_tokens(updated, n, t, special).squeeze(0)  # [n, T, D]
        if layer in feature_set:
            features[layer] = torch.cat((frame_tokens, cur), dim=-1)

    if return_kv:
        return cur, features, kv_list
    return cur, features


# ---------------------------------------------------------------------------
# Camera / depth heads (raw + decoded outputs)
# ---------------------------------------------------------------------------


def _activate_pose_linear_relu(pred: torch.Tensor) -> torch.Tensor:
    return torch.cat((pred[..., :7], F.relu(pred[..., 7:])), dim=-1)


def _camera_block_forward(
    block: nn.Module, x: torch.Tensor, bank: dict[str, torch.Tensor], layer: int
) -> torch.Tensor:
    q, k, v = block.attn.project(block.norm1(x))  # [1, heads, n, hd]
    k_new = k.unsqueeze(3)  # [1, heads, n, 1, hd]
    v_new = v.unsqueeze(3)
    key_name = f"k_{layer}"
    val_name = f"v_{layer}"
    old_k = bank.get(key_name)
    old_v = bank.get(val_name)
    new_bank_k = k_new if old_k is None else torch.cat((old_k, k_new), dim=2)
    new_bank_v = v_new if old_v is None else torch.cat((old_v, v_new), dim=2)
    bank[key_name] = new_bank_k
    bank[val_name] = new_bank_v
    key = new_bank_k.flatten(2, 3)  # [1, heads, total_frames, hd]
    value = new_bank_v.flatten(2, 3)
    out = F.scaled_dot_product_attention(q, key, value)  # all frames visible
    out = out.transpose(1, 2).reshape(x.shape)
    x = x + block.ls1(block.attn.proj_drop(block.attn.proj(out)))
    return x + block.ls2(block.mlp(block.norm2(x)))


def camera_head_forward(
    head: nn.Module,
    features: torch.Tensor,
    cache: list[dict[str, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Upstream ``CameraHead`` forward returning raw final prediction + activations.

    ``features`` is float32 ``[1, n, T, 2*dim]``.  Returns
    ``(prediction_raw [1, n, 9], poses_list each [1, n, 9], new_banks)`` where
    ``prediction_raw`` is the final accumulated pre-activation pose encoding
    (pre-ReLU on fov dims 7:) and each entry of ``poses_list`` applies
    ``ReLU`` to dims 7:.  ``new_banks`` uses shallow dictionary copies, matching
    upstream transactional camera-cache semantics.
    """
    tokens = head.token_norm(features[:, :, 0])  # [1, n, C]
    banks = (
        [dict(bank) for bank in cache]
        if cache is not None
        else [{} for _ in range(head.num_iterations)]
    )
    prediction: torch.Tensor | None = None
    poses: list[torch.Tensor] = []
    for iteration, bank in enumerate(banks):
        if prediction is None:
            conditioning = head.empty_pose_tokens.expand(*tokens.shape[:2], -1)
        else:
            conditioning = prediction.detach()
        shift, scale, gate = head.poseLN_modulation(
            head.embed_pose(conditioning)
        ).chunk(3, dim=-1)
        modulated = gate * (head.adaln_norm(tokens) * (1 + scale) + shift)
        modulated = modulated + tokens
        for layer, block in enumerate(head.trunk):
            modulated = _camera_block_forward(block, modulated, bank, layer)
        delta = head.pose_branch(head.trunk_norm(modulated))
        prediction = delta if prediction is None else prediction + delta
        poses.append(_activate_pose_linear_relu(prediction))
    assert prediction is not None
    return prediction, poses, banks


def _custom_interpolate(
    x: torch.Tensor,
    size: tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        size = (int(x.shape[-2] * scale_factor), int(x.shape[-1] * scale_factor))
    return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)


def depth_head_raw(
    head: nn.Module,
    aggregated_tokens_list: Sequence[torch.Tensor],
    images: torch.Tensor,
    patch_start_idx: int = C.SPECIAL_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream ``DPTHead`` forward stopping before ``activate_head``.

    Accepts features ``[n, T, C]`` or ``[1, n, T, C]`` and images
    ``[n, 3, H, W]`` or ``[1, n, 3, H, W]``.  Returns raw pre-activation
    ``(depth_raw, conf_raw)`` each ``[n, 1, H, W]`` float32 where
    ``depth = exp(depth_raw)`` and ``conf = 1 + exp(conf_raw)``.
    """
    feats = []
    for feat in aggregated_tokens_list:
        if feat.ndim == 3:
            feat = feat.unsqueeze(0)
        if feat.ndim != 4:
            raise ValueError("features must be [n, T, C] or [1, n, T, C]")
        feats.append(feat)
    if images.ndim == 4:
        images_b = images.unsqueeze(0)
    elif images.ndim == 5:
        images_b = images
    else:
        raise ValueError("images must be [n, 3, H, W] or [1, n, 3, H, W]")
    b, _, _, h, w = images_b.shape
    s = feats[0].shape[1]
    if getattr(head, "feature_only", False):
        raise ValueError("reference depth head requires feature_only=False")
    patch_size = int(head.patch_size)
    patch_h, patch_w = h // patch_size, w // patch_size

    outs = []
    for dpt_idx, layer_idx in enumerate(head.intermediate_layer_idx):
        x = feats[layer_idx][:, :, patch_start_idx:]  # [B, S, P, C]
        bb, ss = x.shape[0], x.shape[1]
        x = x.reshape(bb * ss, -1, x.shape[-1])
        x = head.norm(x)
        n_tok, p_tok, c_dim = x.shape
        x = x.permute(0, 2, 1).reshape(n_tok, c_dim, patch_h, patch_w)
        x = head.projects[dpt_idx](x)
        if head.pos_embed:
            x = head._apply_pos_embed(x, w, h)
        x = head.resize_layers[dpt_idx](x)
        outs.append(x)

    out = head.scratch_forward(outs)
    out = _custom_interpolate(
        out,
        (
            int(patch_h * patch_size / head.down_ratio),
            int(patch_w * patch_size / head.down_ratio),
        ),
        mode="bilinear",
        align_corners=True,
    )
    if head.pos_embed:
        out = head._apply_pos_embed(out, w, h)
    # output_conv2 with out-of-place ReLU (avoid mutating in-place module op)
    x = out
    for module in head.scratch.output_conv2:
        if isinstance(module, nn.ReLU):
            x = F.relu(x)
        else:
            x = module(x)
    raw = x.view(b, s, *x.shape[1:])  # [B, S, 2, H, W] with B=1
    if b != 1:
        raise ValueError("depth_head_raw expects batch dimension 1")
    raw = raw[0]  # [n, 2, H, W]
    depth_raw = raw[:, 0:1].to(torch.float32)
    conf_raw = raw[:, 1:2].to(torch.float32)
    return depth_raw, conf_raw


def quat_to_mat(quaternions: torch.Tensor) -> torch.Tensor:
    """Scalar-last XYZW quaternion(s) to rotation matrix (upstream formula)."""
    i, j, k, r = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def decode_pose_enc(
    pose_enc_activated: torch.Tensor, image_hw: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode activated ``pose_enc`` ``[n, 9]`` into C2W poses and intrinsics."""
    height, width = int(image_hw[0]), int(image_hw[1])
    enc = pose_enc_activated.float()
    t = enc[..., :3]
    quat = enc[..., 3:7]
    fov_h = enc[..., 7]
    fov_w = enc[..., 8]
    rot = quat_to_mat(quat)
    top = torch.cat((rot, t[..., None]), dim=-1)  # [n, 3, 4]
    bottom = torch.tensor(
        [0.0, 0.0, 0.0, 1.0], dtype=top.dtype, device=top.device
    ).view(1, 1, 4).expand(enc.shape[0], 1, 4)
    poses_c2w = torch.cat((top, bottom), dim=1)  # [n, 4, 4]

    fy = (height / 2.0) / torch.tan(fov_h / 2.0)
    fx = (width / 2.0) / torch.tan(fov_w / 2.0)
    zeros = torch.zeros_like(fx)
    ones = torch.ones_like(fx)
    row0 = torch.stack((fx, zeros, torch.full_like(fx, width / 2.0)), dim=-1)
    row1 = torch.stack((zeros, fy, torch.full_like(fy, height / 2.0)), dim=-1)
    row2 = torch.stack((zeros, zeros, ones), dim=-1)
    intrinsics = torch.stack((row0, row1, row2), dim=-2)  # [n, 3, 3]
    return poses_c2w, intrinsics


def decode_depth(
    depth_raw: torch.Tensor, conf_raw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode raw depth/conf logits in FP32: depth=exp, conf=1+exp."""
    depth = torch.exp(depth_raw.float()).squeeze(1)
    depth_conf = (1.0 + torch.exp(conf_raw.float())).squeeze(1)
    return depth, depth_conf


# ---------------------------------------------------------------------------
# FrameOutput + reference engine
# ---------------------------------------------------------------------------


@dataclass
class FrameOutput:
    """Outputs for the frames processed by one ``prefill`` or ``step`` call."""

    tokens: torch.Tensor               # [n, T, 1024] natural order (final global tokens)
    features: dict[int, torch.Tensor]  # {4, 11, 17, 23} -> [n, T, 2048]
    camera_token: torch.Tensor         # [n, 2048] = features[23][:, 0, :]
    pose_enc: torch.Tensor             # [n, 9] raw pre-ReLU on fov dims 7:
    depth_raw: torch.Tensor            # [n, 1, H, W] pre-exp
    conf_raw: torch.Tensor             # [n, 1, H, W] pre-1+exp
    poses_c2w: torch.Tensor            # [n, 4, 4] decoded OpenCV c2w
    intrinsics: torch.Tensor           # [n, 3, 3] decoded
    depth: torch.Tensor                # [n, H, W] = exp(depth_raw)
    depth_conf: torch.Tensor           # [n, H, W] = 1 + exp(conf_raw)


class LingBotReference:
    """Deterministic pure-PyTorch streaming reference (CPU/MPS friendly).

    Use :meth:`from_weights` to load the released checkpoint, or
    :meth:`from_native` with an already-loaded (or tiny synthetic) model.
    """

    def __init__(
        self,
        native: nn.Module,
        config: Any,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        window: int = C.DEFAULT_WINDOW,
        max_frames: int = C.DEFAULT_MAX_FRAMES,
    ) -> None:
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"unsupported dtype: {dtype!r}")
        if type(window) is not int or window <= 0:
            raise ValueError(f"window must be a positive integer, got {window!r}")
        if type(max_frames) is not int or max_frames < C.PREFIX_FRAMES:
            raise ValueError(
                f"max_frames must be an integer >= {C.PREFIX_FRAMES}, got {max_frames!r}"
            )
        agg = getattr(native, "aggregator", None)
        if agg is None:
            raise ValueError("native model must expose .aggregator")
        if getattr(native, "depth_head", None) is None:
            raise ValueError("LingBotReference requires a depth_head")
        if getattr(native, "camera_head", None) is None:
            raise ValueError("LingBotReference requires a camera_head")
        scale = int(_config_get(config, "scale_frames", C.PREFIX_FRAMES))
        if scale != C.PREFIX_FRAMES:
            raise ValueError(
                f"only scale_frames={C.PREFIX_FRAMES} is supported, config has {scale}"
            )
        spatial_rope = _config_get(config, "spatial_rope", "max")
        if spatial_rope not in ("max", "none"):
            raise ValueError(f"unsupported spatial_rope mode: {spatial_rope!r}")

        self.native = native
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype
        self.scale_frames = C.PREFIX_FRAMES
        self.window = window
        self.max_frames = max_frames
        self.spatial_rope = spatial_rope
        self.max_seq_len = max(1024, max_frames)

        global_blocks = agg.global_blocks
        frame_blocks = agg.frame_blocks
        if len(global_blocks) != len(frame_blocks) or len(global_blocks) == 0:
            raise ValueError("aggregator frame/global block lists must be non-empty and equal")
        self.num_layers = len(global_blocks)
        attn0 = global_blocks[0].attn
        self.heads = int(attn0.num_heads)
        self.dim = int(attn0.qkv.in_features)
        if self.dim % self.heads:
            raise ValueError("embedding dim must be divisible by heads")
        self.head_dim = self.dim // self.heads
        if self.head_dim != C.HEAD_DIM:
            raise ValueError(
                f"reference RoPE requires head_dim={C.HEAD_DIM}, got {self.head_dim}"
            )

        self._cache = StreamKVCache(
            layers=self.num_layers,
            scale=C.PREFIX_FRAMES,
            window=window,
            special=C.SPECIAL_TOKENS,
            max_frames=max_frames,
            heads=self.heads,
            head_dim=self.head_dim,
            dtype=dtype,
            device=self.device,
        )
        self._camera_cache: list[dict[str, torch.Tensor]] | None = None
        self._prefilled = False
        self._height: int | None = None
        self._width: int | None = None
        self._patches_per_frame: int | None = None
        self._tokens_per_frame: int | None = None

    # -- construction -------------------------------------------------------
    @classmethod
    def from_native(
        cls,
        native: nn.Module,
        config: Any = None,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        window: int = C.DEFAULT_WINDOW,
        max_frames: int = C.DEFAULT_MAX_FRAMES,
        fold: bool = True,
    ) -> "LingBotReference":
        """Construct from an already-loaded upstream (or synthetic) NativeModel."""
        native = _prepare_native_model(
            native, dtype=dtype, device=device, fold=fold
        )
        return cls(
            native,
            config,
            device=device,
            dtype=dtype,
            window=window,
            max_frames=max_frames,
        )

    @classmethod
    def from_weights(
        cls,
        weights_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        window: int = C.DEFAULT_WINDOW,
        max_frames: int = C.DEFAULT_MAX_FRAMES,
    ) -> "LingBotReference":
        """Load the released checkpoint from ``weights_dir`` and build a reference."""
        native, config = load_native_model(
            weights_dir, max_frames=max_frames, dtype=dtype, device=device
        )
        return cls.from_native(
            native,
            config,
            device=device,
            dtype=dtype,
            window=window,
            max_frames=max_frames,
            fold=False,
        )

    # -- public API ---------------------------------------------------------
    def reset(self) -> None:
        """Clear all streaming state (KV cache, camera cache, geometry)."""
        self._cache.reset()
        self._camera_cache = None
        self._prefilled = False
        self._height = None
        self._width = None
        self._patches_per_frame = None
        self._tokens_per_frame = None

    def cache_state(self) -> dict[str, Any]:
        """Introspection snapshot of cache bookkeeping (no tensor references)."""
        out = self._cache.state()
        out.update(
            {
                "prefilled": self._prefilled,
                "prefix_frames_config": self.scale_frames,
                "window_config": self.window,
                "max_frames_limit": self.max_frames,
                "width": self._width,
                "height": self._height,
                "patches_per_frame_config": self._patches_per_frame,
                "tokens_per_frame_config": self._tokens_per_frame,
                "camera_cache_frames": self._camera_cache_frames(),
                "camera_iterations": len(self._camera_cache) if self._camera_cache else 0,
                "num_layers": self.num_layers,
                "heads": self.heads,
                "head_dim": self.head_dim,
            }
        )
        return out

    def _camera_cache_frames(self) -> int:
        if not self._camera_cache:
            return 0
        for bank in self._camera_cache:
            for key, value in bank.items():
                if key.startswith("k_") and torch.is_tensor(value) and value.ndim >= 3:
                    return int(value.shape[2])
        return 0

    def prefill(self, images_8: torch.Tensor) -> FrameOutput:
        """Process the 8-frame initialization prefix together (bidirectional)."""
        with torch.no_grad():
            if self._prefilled or self._cache.committed_frames != 0:
                raise RuntimeError(
                    "prefill has already been called; call reset() before a new sequence"
                )
            images = self._validate_images(images_8, prefill=True)
            n, _, h, w = images.shape
            tokens = embed_frames(
                self.native, images, frame_start=0, compute_dtype=self.dtype
            )
            t = int(tokens.shape[1])
            expected_p = (w // C.PATCH_SIZE) * (h // C.PATCH_SIZE)
            p = t - C.SPECIAL_TOKENS
            if p != expected_p:
                raise RuntimeError(
                    f"token geometry mismatch: got P={p}, expected {expected_p} for {h}x{w}"
                )
            spatial_cos, spatial_sin = frame_rope(
                h,
                w,
                n_frames=n,
                device=self.device,
                dtype=torch.float32,
            )
            temporal_cos, temporal_sin = global_rope(
                w,
                h,
                0,
                n,
                device=self.device,
                dtype=torch.float32,
                max_seq_len=self.max_seq_len,
                spatial_normalize=self.spatial_rope,
            )
            tokens_out, features, kv_list = run_global_chunk(
                self.native.aggregator,
                tokens,
                frame_start=0,
                spatial_cos=spatial_cos,
                spatial_sin=spatial_sin,
                temporal_cos=temporal_cos,
                temporal_sin=temporal_sin,
                layer_indices=range(self.num_layers),
                cache=None,
                feature_layers=C.FEATURE_LAYERS,
                return_kv=True,
            )
            output, banks = self._build_output(tokens_out, features, images)
            k_by_layer = [kv[0] for kv in kv_list]
            v_by_layer = [kv[1] for kv in kv_list]
            self._cache.commit_prefill(k_by_layer, v_by_layer)
            self._camera_cache = banks
            self._height = h
            self._width = w
            self._patches_per_frame = p
            self._tokens_per_frame = t
            self._prefilled = True
            return output

    def step(self, image_1: torch.Tensor) -> FrameOutput:
        """Process one online frame causally against the cached history."""
        with torch.no_grad():
            if not self._prefilled:
                raise RuntimeError("call prefill(images_8) before step(image_1)")
            if self._cache.committed_frames >= self.max_frames:
                raise ValueError(
                    "committed temporal capacity reached; call reset() to start a new sequence"
                )
            images = self._validate_images(image_1, prefill=False)
            _, _, h, w = images.shape
            if (h, w) != (self._height, self._width):
                raise ValueError(
                    f"step geometry {(h, w)} does not match prefill geometry "
                    f"{(self._height, self._width)}"
                )
            frame_start = int(self._cache.committed_frames)
            tokens = embed_frames(
                self.native,
                images,
                frame_start=frame_start,
                compute_dtype=self.dtype,
            )
            if int(tokens.shape[1]) != self._tokens_per_frame:
                raise RuntimeError("unexpected token geometry in step")
            spatial_cos, spatial_sin = frame_rope(
                h,
                w,
                n_frames=1,
                device=self.device,
                dtype=torch.float32,
            )
            temporal_cos, temporal_sin = global_rope(
                w,
                h,
                frame_start,
                1,
                device=self.device,
                dtype=torch.float32,
                max_seq_len=self.max_seq_len,
                spatial_normalize=self.spatial_rope,
            )
            self._cache.begin()
            try:
                tokens_out, features = run_global_chunk(
                    self.native.aggregator,
                    tokens,
                    frame_start=frame_start,
                    spatial_cos=spatial_cos,
                    spatial_sin=spatial_sin,
                    temporal_cos=temporal_cos,
                    temporal_sin=temporal_sin,
                    layer_indices=range(self.num_layers),
                    cache=self._cache,
                    feature_layers=C.FEATURE_LAYERS,
                    return_kv=False,
                )
                output, banks = self._build_output(tokens_out, features, images)
                self._cache.commit()
                self._camera_cache = banks
                return output
            except Exception:
                self._cache.rollback()
                raise

    # -- internals ----------------------------------------------------------
    def _validate_images(self, images: Any, *, prefill: bool) -> torch.Tensor:
        if not torch.is_tensor(images):
            images = torch.as_tensor(images, dtype=torch.float32)
        if not images.is_floating_point():
            raise ValueError("images must be a floating point tensor in [0, 1]")
        images = images.to(device=self.device, dtype=torch.float32)
        if prefill:
            if images.ndim != 4:
                raise ValueError(
                    f"prefill expects images_8 shape [8, 3, H, W], got {tuple(images.shape)}"
                )
            n, channels, h, w = images.shape
            if n != C.PREFIX_FRAMES:
                raise ValueError(
                    f"prefill expects exactly {C.PREFIX_FRAMES} frames, got {n}"
                )
        else:
            if images.ndim == 3:
                images = images.unsqueeze(0)
            elif images.ndim != 4:
                raise ValueError(
                    f"step expects image_1 shape [3, H, W] or [1, 3, H, W], got {tuple(images.shape)}"
                )
            n, channels, h, w = images.shape
            if n != 1:
                raise ValueError(f"step expects exactly 1 frame, got {n}")
        if channels != 3:
            raise ValueError(f"images must have 3 channels, got {channels}")
        if h <= 0 or w <= 0 or h % C.PATCH_SIZE or w % C.PATCH_SIZE:
            raise ValueError(
                f"H and W must be positive multiples of {C.PATCH_SIZE}, got {(h, w)}"
            )
        if not bool(torch.isfinite(images).all()):
            raise ValueError("expected finite RGB in [0, 1]")
        if bool((images < -1e-5).any()) or bool((images > 1.0 + 1e-5).any()):
            raise ValueError("expected RGB in [0, 1]")
        return images

    def _build_output(
        self,
        tokens: torch.Tensor,
        features: dict[int, torch.Tensor],
        images: torch.Tensor,
    ) -> tuple[FrameOutput, list[dict[str, torch.Tensor]]]:
        n = int(tokens.shape[0])
        h, w = int(images.shape[-2]), int(images.shape[-1])
        missing = [layer for layer in C.FEATURE_LAYERS if layer not in features]
        if missing:
            raise RuntimeError(f"missing feature layers: {missing}")

        f23 = features[C.FEATURE_LAYERS[-1]].to(torch.float32)
        pred_raw, poses, banks = camera_head_forward(
            self.native.camera_head, f23.unsqueeze(0), self._camera_cache
        )
        raw_pose = pred_raw[0]  # [n, 9] pre-ReLU
        activated = poses[-1][0]  # [n, 9] post-ReLU

        feat_list = [
            features[layer].to(torch.float32) for layer in C.FEATURE_LAYERS
        ]
        depth_raw, conf_raw = depth_head_raw(
            self.native.depth_head,
            feat_list,
            images.to(torch.float32),
            patch_start_idx=C.SPECIAL_TOKENS,
        )
        poses_c2w, intrinsics = decode_pose_enc(activated, (h, w))
        depth, depth_conf = decode_depth(depth_raw, conf_raw)

        features_out = {
            int(layer): features[layer].detach()
            for layer in C.FEATURE_LAYERS
        }
        camera_token = features_out[C.FEATURE_LAYERS[-1]][:, 0, :].detach().clone()

        raw_tokens = tokens.detach()
        raw_pose = raw_pose.detach()
        depth_raw = depth_raw.detach()
        conf_raw = conf_raw.detach()
        poses_c2w = poses_c2w.detach()
        intrinsics = intrinsics.detach()
        depth = depth.detach()
        depth_conf = depth_conf.detach()

        to_check = [
            raw_tokens,
            raw_pose,
            depth_raw,
            conf_raw,
            poses_c2w,
            intrinsics,
            depth,
            depth_conf,
            *features_out.values(),
        ]
        for tensor in to_check:
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError("LingBotReference produced non-finite predictions")

        out = FrameOutput(
            tokens=raw_tokens,
            features=features_out,
            camera_token=camera_token,
            pose_enc=raw_pose,
            depth_raw=depth_raw,
            conf_raw=conf_raw,
            poses_c2w=poses_c2w,
            intrinsics=intrinsics,
            depth=depth,
            depth_conf=depth_conf,
        )
        return out, banks
