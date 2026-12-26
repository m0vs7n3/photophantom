"""Unit tests for the pure-PyTorch LingBot-Map 2.0 streaming reference.

All tests run on Linux CPU without model weights.  The upstream source checkout
(``third_party/lingbot-map-v2`` or ``LINGBOT_MAP2_SRC``) is used only for small
synthetic modules in parity tests and skipped if unavailable.  A real-weights
smoke test is skipped automatically unless a local checkpoint directory exists.
"""
from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.lingbot_iphone import constants as C  # noqa: E402
from tools.lingbot_iphone import reference as R  # noqa: E402


def _upstream_or_skip():
    try:
        C.ensure_upstream_on_path()
    except FileNotFoundError as exc:  # pragma: no cover - env dependent
        pytest.skip(str(exc))
    try:
        import lingbot_map2  # noqa: F401
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"upstream lingbot_map2 not importable: {exc}")


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------


def _positions_from_grid(frames: int, gh: int, gw: int, special: int = 5):
    y = torch.arange(gh)
    x = torch.arange(gw)
    patch = torch.cartesian_prod(y, x) + 1
    one = torch.cat((torch.zeros(special, 2, dtype=patch.dtype), patch), dim=0)
    return one.unsqueeze(0).expand(frames, -1, -1)


def _complex_global_reference(
    width: int,
    height: int,
    frame_start: int,
    n_frames: int,
    *,
    theta: float = 10000.0,
    max_seq_len: int = 1024,
    special: int = 5,
):
    """Independent complex reference re-derived from upstream WanRotaryPosEmbed."""
    ppw, pph = width // C.PATCH_SIZE, height // C.PATCH_SIZE
    t_dim, h_dim, w_dim = 20, 22, 22

    def inv(dim):
        ar = torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2]
        return 1.0 / (theta ** (ar / dim))

    inv_t, inv_h, inv_w = inv(t_dim), inv(h_dim), inv(w_dim)
    tables = []
    for invf in (inv_t, inv_h, inv_w):
        pos = torch.arange(max_seq_len, dtype=torch.float64)
        ang = torch.outer(pos, invf)
        tables.append(torch.polar(torch.ones_like(ang), ang))

    coords_y = (
        2.0 * (torch.arange(pph, dtype=torch.float64) + 0.5) / max(pph, ppw) - 1.0
    )
    coords_x = (
        2.0 * (torch.arange(ppw, dtype=torch.float64) + 0.5) / max(pph, ppw) - 1.0
    )
    ph_ang = torch.outer(coords_y, inv_h)
    pw_ang = torch.outer(coords_x, inv_w)
    ph = torch.polar(torch.ones_like(ph_ang), ph_ang)  # [pph, 11]
    pw = torch.polar(torch.ones_like(pw_ang), pw_ang)  # [ppw, 11]

    out = []
    for i in range(n_frames):
        f = frame_start + i
        t_ang = tables[0][f]  # [10]
        spec_t = t_ang.reshape(1, -1).expand(special, -1)
        spec_h = tables[1][:special]
        spec_w = tables[2][:special]
        spec = torch.cat((spec_t, spec_h, spec_w), dim=-1)  # [5, 32]

        pat_t = t_ang.reshape(1, 1, -1).expand(pph, ppw, -1)
        pat_h = ph.reshape(pph, 1, -1).expand(pph, ppw, -1)
        pat_w = pw.reshape(1, ppw, -1).expand(pph, ppw, -1)
        patches = torch.cat((pat_t, pat_h, pat_w), dim=-1).reshape(pph * ppw, -1)
        out.append(torch.cat((spec, patches), dim=0))
    return torch.stack(out)  # [n, T, 32] complex128


def _complex_apply_global(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Upstream apply_rotary_emb complex reference (float64 complex128)."""
    xd = x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2)
    xc = torch.view_as_complex(xd)
    while freqs.ndim < xc.ndim:
        freqs = freqs.unsqueeze(0)
    xr = torch.view_as_real(xc * freqs)
    return xr.flatten(3).to(x.dtype)


def test_frame_rope_shapes_forms_and_specials():
    positions = _positions_from_grid(3, 2, 3)  # T = 5 + 6 = 11
    cos, sin = R.frame_rope(positions, dtype=torch.float64)
    assert cos.shape == (3, 11, 64) and sin.shape == (3, 11, 64)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    assert cos.dtype == torch.float64
    # special tokens at (0,0) are unrotated
    assert torch.equal(cos[:, :5], torch.ones_like(cos[:, :5]))
    assert torch.equal(sin[:, :5], torch.zeros_like(sin[:, :5]))
    # pixels form (H, W) matches positions form
    cos_hw, sin_hw = R.frame_rope(
        32, 48, n_frames=3, dtype=torch.float64
    )  # grid 2 x 3
    assert torch.allclose(cos_hw, cos, atol=1e-7)
    assert torch.allclose(sin_hw, sin, atol=1e-7)
    # grid form
    cos_g, sin_g = R.frame_rope(2, 3, n_frames=3, grid=True, dtype=torch.float64)
    assert torch.allclose(cos_g, cos, atol=1e-7)
    # max-normalization: changing one grid dimension changes patch phases
    cos_wide, _ = R.frame_rope(32, 64, n_frames=1, dtype=torch.float64)
    assert cos_wide.shape == (1, 5 + 8, 64)
    assert torch.isfinite(cos_wide).all()


def test_frame_rope_matches_complex_chunk_half_reference():
    torch.manual_seed(0)
    positions = _positions_from_grid(2, 3, 2)  # T = 11
    cos, sin = R.frame_rope(positions, dtype=torch.float64)
    # Re-derive chunk-half phases from upstream formulas -> complex freqs.
    is_patch = (positions > 0).all(dim=-1)
    max_hw = positions.amax(dim=(1, 2)).clamp(min=1).float()
    coords = 2.0 * (positions.float() - 0.5) / max_hw[:, None, None] - 1.0
    periods = 100.0 ** (
        2.0 * torch.arange(16, dtype=torch.float32) / 32.0
    )
    angles = (2.0 * math.pi * coords[..., None] / periods).flatten(-2)  # [n,T,32]
    # DINOv3 computes cos/sin in float32; promote the same values for comparison.
    freqs = torch.complex(angles.cos(), angles.sin()).to(torch.complex128)
    freqs = torch.where(is_patch[..., None], freqs, torch.ones_like(freqs))
    assert torch.allclose(cos[..., :32], freqs.real, atol=1e-6)
    assert torch.allclose(cos[..., 32:], freqs.real, atol=1e-6)
    assert torch.allclose(sin[..., :32], freqs.imag, atol=1e-6)
    assert torch.allclose(sin[..., 32:], freqs.imag, atol=1e-6)

    x = torch.randn(2, 4, 11, 64, dtype=torch.float64)
    ours = R.apply_frame_rope(x, cos, sin)
    x1, x2 = x.chunk(2, dim=-1)
    xc = torch.complex(x1, x2)
    ref_c = xc * freqs[:, None]
    ref = torch.cat((ref_c.real, ref_c.imag), dim=-1)
    assert torch.allclose(ours, ref, atol=1e-10)


def test_global_rope_matches_complex_reference():
    for width, height, f_start, n_frames in (
        (64, 48, 0, 8),
        (64, 48, 8, 1),
        (32, 32, 4, 3),
        (80, 48, 2, 2),
    ):
        cos, sin = R.global_rope(
            width, height, f_start, n_frames, dtype=torch.float64
        )
        T = C.tokens_per_frame(width, height)
        assert cos.shape == (n_frames, T, 64)
        assert sin.shape == (n_frames, T, 64)
        assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
        freqs = _complex_global_reference(width, height, f_start, n_frames)
        assert freqs.shape == (n_frames, T, 32)
        assert torch.allclose(cos[..., 0::2], freqs.real, atol=1e-10)
        assert torch.allclose(cos[..., 1::2], freqs.real, atol=1e-10)
        assert torch.allclose(sin[..., 0::2], freqs.imag, atol=1e-10)
        assert torch.allclose(sin[..., 1::2], freqs.imag, atol=1e-10)

        # camera token temporal phase only (h=w=0 -> pure temporal frequencies)
        if n_frames == 1:
            torch.manual_seed(1)
            x = torch.randn(1, 4, T, 64, dtype=torch.float64)
            ours = R.apply_global_rope(x, cos, sin)
            ref = _complex_apply_global(x, freqs.reshape(1, 1, T, 32))
            assert torch.allclose(ours, ref, atol=1e-10)
        # multi-frame packed order rotation
        torch.manual_seed(2)
        x_packed = torch.randn(1, 4, n_frames * T, 64, dtype=torch.float64)
        packed_cos = R.pack_tokens(cos, C.SPECIAL_TOKENS)
        packed_sin = R.pack_tokens(sin, C.SPECIAL_TOKENS)
        assert packed_cos.shape == (n_frames * T, 64)
        ours = R.apply_global_rope(x_packed, packed_cos, packed_sin)
        freqs_packed = R.pack_tokens(freqs, C.SPECIAL_TOKENS)  # [n*T, 32]
        ref = _complex_apply_global(x_packed, freqs_packed.reshape(1, 1, -1, 32))
        assert torch.allclose(ours, ref, atol=1e-10)


def test_global_rope_special_token_frequencies_and_validation():
    cos, sin = R.global_rope(32, 32, 0, 1, dtype=torch.float64)
    # camera token has h=0, w=0 -> h/w phases are zero; values are interleaved
    # by adjacent pair so h/w occupy indices 2*10 .. 2*32 (20:).
    assert torch.allclose(cos[0, 0, 20:], torch.ones(44, dtype=torch.float64))
    assert torch.allclose(sin[0, 0, 20:], torch.zeros(44, dtype=torch.float64))
    # register token 1 has non-zero h/w frequencies
    assert not torch.allclose(cos[0, 1, 20:], torch.ones(44, dtype=torch.float64))

    with pytest.raises(RuntimeError):
        R.global_rope(32, 32, 1024, 1, max_seq_len=1024)
    with pytest.raises(ValueError):
        R.global_rope(33, 32, 0, 1)
    with pytest.raises(ValueError):
        R.frame_rope(33, 32, n_frames=1)


def test_global_rope_matches_upstream_wan_rope_and_frame_block_matches_upstream():
    _upstream_or_skip()
    from lingbot_map2.layers.block import Block
    from lingbot_map2.layers.rope import (
        DinoV3RotaryPositionEmbedding2D,
        PositionGetter,
        WanRotaryPosEmbed,
    )

    # --- global rope vs upstream WanRotaryPosEmbed complex freqs
    width, height, f_start, n_frames = 64, 48, 5, 3
    up_rope = WanRotaryPosEmbed(
        attention_head_dim=64,
        patch_size=(1024, 32, 32),
        max_seq_len=1024,
        theta=10000.0,
        spatial_normalize_coords="max",
    )
    ppw, pph = width // 16, height // 16
    with torch.no_grad():
        up_freqs = up_rope(
            n_frames,
            pph,
            ppw,
            5,
            device=torch.device("cpu"),
            f_start=f_start,
            f_end=f_start + n_frames,
        )
    T = C.tokens_per_frame(width, height)
    up_freqs = up_freqs.reshape(n_frames, T, 32)
    cos, sin = R.global_rope(width, height, f_start, n_frames, dtype=torch.float64)
    assert torch.allclose(cos[..., 0::2], up_freqs.real, atol=1e-10)
    assert torch.allclose(sin[..., 0::2], up_freqs.imag, atol=1e-10)

    # --- frame block forward vs upstream Block with DinoV3RotaryPositionEmbedding2D
    torch.manual_seed(0)
    block = Block(64, 1, rope=DinoV3RotaryPositionEmbedding2D(base=100))
    x = torch.randn(3, 5 + 6, 64)
    positions = torch.cat(
        (
            torch.zeros(3, 5, 2, dtype=torch.long),
            PositionGetter()(3, 2, 3, device=torch.device("cpu")) + 1,
        ),
        dim=1,
    )
    with torch.no_grad():
        ref_out = block(x, pos=positions)
        fcos, fsin = R.frame_rope(positions)
        our_out = R.frame_block_forward(block, x, fcos, fsin)
    assert torch.allclose(our_out, ref_out, atol=1e-6)

    # --- single global layer prefix parity (frame block -> global block)
    torch.manual_seed(3)
    frame_block = Block(64, 1, rope=DinoV3RotaryPositionEmbedding2D(base=100))
    global_block = Block(64, 1, rope=None)
    tokens = torch.randn(3, T, 64)
    global_positions = torch.cat(
        (
            torch.zeros(n_frames, 5, 2, dtype=torch.long),
            PositionGetter()(n_frames, pph, ppw, device=torch.device("cpu")) + 1,
        ),
        dim=1,
    )
    spatial_cos, spatial_sin = R.frame_rope(global_positions)
    temporal_cos, temporal_sin = R.global_rope(width, height, f_start, n_frames)
    agg = types.SimpleNamespace(frame_blocks=[frame_block], global_blocks=[global_block])
    with torch.no_grad():
        our_tokens, our_feats = R.run_global_chunk(
            agg,
            tokens,
            frame_start=f_start,
            spatial_cos=spatial_cos,
            spatial_sin=spatial_sin,
            temporal_cos=temporal_cos,
            temporal_sin=temporal_sin,
            layer_indices=[0],
            cache=None,
            feature_layers=[0],
        )
        # upstream-style manual computation
        ft = frame_block(tokens, pos=global_positions)  # [n, T, D]
        ft_b = ft.unsqueeze(0)
        packed = R.pack_tokens(ft_b, 5)  # [1, n*T, D]
        q, k, v = global_block.attn.project(global_block.norm1(packed))
        freq_packed = R.pack_tokens(up_freqs[:n_frames], 5).reshape(
            1, 1, n_frames * T, 32
        )
        from lingbot_map2.layers.rope import apply_rotary_emb

        q = apply_rotary_emb(q, freq_packed)
        k = apply_rotary_emb(k, freq_packed)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        attn_seq = attn[0].transpose(0, 1)
        out = R.finish_global(global_block, packed, attn_seq)
        ref_tokens = R.unpack_tokens(out, n_frames, T, 5).squeeze(0)
    assert torch.allclose(our_tokens, ref_tokens, atol=2e-5)
    assert torch.allclose(
        our_feats[0], torch.cat((ft, ref_tokens), dim=-1), atol=2e-5
    )


def test_pack_unpack_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 7, 5)
    packed = R.pack_tokens(x, 2)
    assert packed.shape == (1, 21, 5)
    # patches first across frames, then specials across frames
    assert torch.equal(packed[:, : 3 * 5], x[:, :, 2:].reshape(1, 15, 5))
    assert torch.equal(packed[:, 15:], x[:, :, :2].reshape(1, 6, 5))
    restored = R.unpack_tokens(packed, 3, 7, 2)
    assert restored.shape == x.shape
    assert torch.equal(restored, x)


# ---------------------------------------------------------------------------
# Folded LinearKMaskedBias
# ---------------------------------------------------------------------------


def test_fold_linear_masked_bias_equivalence():
    _upstream_or_skip()
    from lingbot_map2.layers.dinov3.attention import LinearKMaskedBias

    torch.manual_seed(0)
    lin = LinearKMaskedBias(16, 48, bias=True)
    with torch.no_grad():
        lin.weight.normal_(std=0.2)
        lin.bias.normal_(std=0.5)
        lin.bias_mask.fill_(1.0)
        lin.bias_mask[16:32].fill_(0.0)
    x = torch.randn(5, 16)
    orig_out = lin(x)
    folded = R.fold_linear_masked_bias(lin)
    assert type(folded) is nn.Linear
    assert not hasattr(folded, "bias_mask")
    assert torch.allclose(folded(x), orig_out, atol=1e-6)
    # source module is untouched and still masked
    assert hasattr(lin, "bias_mask")
    assert torch.allclose(
        lin.bias_mask[16:32], torch.zeros(16)
    )

    # non-masked linear returned unchanged
    plain = nn.Linear(4, 4)
    assert R.fold_linear_masked_bias(plain) is plain

    # module-level recursive fold on a tiny DINO encoder with masked qkv
    from lingbot_map2.layers.dinov3.vision_transformer import DinoVisionTransformer

    enc = DinoVisionTransformer(
        img_size=32,
        patch_size=16,
        in_chans=3,
        embed_dim=64,
        depth=2,
        num_heads=1,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
    )
    enc.init_weights()
    with torch.no_grad():
        enc.blocks[0].attn.qkv.bias.normal_(std=0.3)
    probe = torch.randn(2, 9, 64)
    with torch.no_grad():
        before = enc.blocks[0].attn.qkv(probe)
    R.fold_masked_biases(enc)
    assert all(
        not hasattr(m, "bias_mask") for m in enc.modules()
    )
    assert type(enc.blocks[0].attn.qkv) is nn.Linear
    with torch.no_grad():
        after = enc.blocks[0].attn.qkv(probe)
    assert torch.allclose(before, after, atol=1e-6)


# ---------------------------------------------------------------------------
# StreamKVCache bookkeeping
# ---------------------------------------------------------------------------


def _tagged_kv(frame: int, layer: int, heads=2, head_dim=4, special=5, patches=3):
    """Create [1, heads, T, head_dim] natural-order tensor with unique tags."""
    T = special + patches
    tok = torch.arange(T, dtype=torch.float32)
    base = torch.where(tok >= special, tok + 100.0, tok).view(1, 1, T, 1)
    marker = torch.arange(heads, dtype=torch.float32).view(1, heads, 1, 1) * 0.01
    tokens = (base + marker).expand(1, heads, T, head_dim).clone()
    return tokens * 1000.0 + float(frame) * 100000.0 + float(layer) * 10000000.0


def _patch_marker(frame: int, patch_idx: int, layer: int, head: int, special=5):
    # matches _tagged_kv value at token = special + patch_idx
    return (
        (float(special + patch_idx) + 100.0) * 1000.0
        + float(frame) * 100000.0
        + float(layer) * 10000000.0
        + float(head) * 10.0
    )


def test_cache_prefill_step_window_and_specials():
    layers, scale, window, special, patches, heads, head_dim = 2, 8, 4, 5, 3, 2, 4
    T = special + patches
    cache = R.StreamKVCache(
        layers=layers,
        scale=scale,
        window=window,
        special=special,
        max_frames=12,
        heads=heads,
        head_dim=head_dim,
        dtype=torch.float32,
    )
    # ---- prefill 8 frames
    k_pre = []
    v_pre = []
    for layer in range(layers):
        frames = torch.stack(
            [_tagged_kv(f, layer) for f in range(8)], dim=2
        )  # [1, heads, 8, T, hd]
        k_pre.append(frames)
        v_pre.append(frames * 2.0)  # distinguish K/V
    # ------
    cache.commit_prefill(k_pre, v_pre)
    counts = cache.counts()
    assert counts["committed_frames"] == 8
    assert counts["prefix_frames"] == 8
    assert counts["window_frames"] == 0
    assert counts["prefix_patch_tokens"] == 8 * patches
    assert counts["window_patch_tokens"] == 0
    assert counts["special_tokens"] == 8 * special
    assert counts["total_tokens"] == 8 * patches + 8 * special
    assert not counts["pending"]
    assert cache.k_prefix[0].shape == (1, heads, 8 * patches, head_dim)
    assert cache.k_window[0] is None
    assert cache.k_special[0].shape == (1, heads, 8 * special, head_dim)

    k_all, v_all = cache.active_kv(0)
    assert k_all.shape == (1, heads, 8 * patches + 8 * special, head_dim)
    assert torch.allclose(v_all, k_all * 2.0)
    # prefix block = frame-major patches f0p0..f0p2, f1p0...
    f_idx = torch.arange(8, dtype=torch.float32).view(8, 1, 1, 1)
    p_idx = torch.arange(patches, dtype=torch.float32).view(1, patches, 1, 1)
    h_idx = torch.arange(heads, dtype=torch.float32).view(1, 1, heads, 1)
    pref_vals = ((special + p_idx) + 100.0) * 1000.0 + f_idx * 100000.0 + h_idx * 10.0
    exp_pref_tensor = (
        pref_vals.expand(8, patches, heads, head_dim)
        .reshape(8 * patches, heads, head_dim)
        .permute(1, 0, 2)
        .unsqueeze(0)
    )
    assert torch.allclose(k_all[:, :, : 8 * patches], exp_pref_tensor)
    # specials chronological: frame0 tokens0..4, frame1 tokens0..4, ...
    for f in range(8):
        for tok in range(special):
            idx = 8 * patches + f * special + tok
            val = (float(tok) * 1000.0 + float(f) * 100000.0)
            assert torch.allclose(
                k_all[:, :, idx, :],
                torch.full((1, heads, head_dim), val)
                + torch.arange(heads).view(1, heads, 1) * 10.0,
            )

    # rollback leaves committed state untouched; incomplete append cannot commit
    cache.begin()
    cache.write(0, _tagged_kv(99, 0), _tagged_kv(99, 0))
    cache.rollback()
    assert cache.counts()["committed_frames"] == 8
    assert not cache.counts()["pending"]
    cache.begin()
    cache.write(0, _tagged_kv(99, 0), _tagged_kv(99, 0))
    with pytest.raises(RuntimeError):
        cache.commit()
    cache.rollback()
    assert cache.counts()["committed_frames"] == 8

    # ---- online steps frames 8..11 (window=4)
    for f in range(8, 12):
        cache.begin()
        for layer in range(layers):
            kv = _tagged_kv(f, layer)
            cache.write(layer, kv, kv * 3.0)
        # pending transactions are visible to attention but not yet committed
        assert cache.counts()["committed_frames"] == f
        assert cache.counts()["pending"]
        n_win_frames = min(f + 1 - 8, window)
        total_expected = 8 * patches + n_win_frames * patches + (f + 1) * special
        k_need, v_need = cache.active_kv(0, include_pending=True)
        assert k_need.shape == (1, heads, total_expected, head_dim)
        win_start = 8 * patches
        win_end = win_start + n_win_frames * patches
        assert torch.allclose(v_need[:, :, :win_start], k_need[:, :, :win_start] * 2.0)
        assert torch.allclose(v_need[:, :, win_start:win_end], k_need[:, :, win_start:win_end] * 3.0)
        # prefix-frame specials keep their prefill v (*2); post-prefix committed and
        # pending current-frame specials are *3
        prefix_spec_end = win_end + 8 * special
        assert torch.allclose(v_need[:, :, win_end:prefix_spec_end], k_need[:, :, win_end:prefix_spec_end] * 2.0)
        assert torch.allclose(v_need[:, :, prefix_spec_end:], k_need[:, :, prefix_spec_end:] * 3.0)
        # committed-only view excludes the pending frame
        k_old, _ = cache.active_kv(0, include_pending=False)
        old_total = 8 * patches + min(max(f - 8, 0), window) * patches + f * special
        assert k_old.shape == (1, heads, old_total, head_dim)
        # window patch tokens are the last n_win_frames frames (f included)
        win_slice = k_need[:, :, 8 * patches : 8 * patches + n_win_frames * patches]
        win_frames_expected = list(range(f - n_win_frames + 1, f + 1))
        idx = 0
        for wf in win_frames_expected:
            for p in range(patches):
                val = (float(special + p) + 100.0) * 1000.0 + float(wf) * 100000.0
                expected = torch.full((1, heads, head_dim), val) + torch.arange(heads).view(1, heads, 1) * 10.0
                assert torch.allclose(win_slice[:, :, idx, :], expected)
                idx += 1
        # specials last tokens belong to current frame f
        spec_start = 8 * patches + n_win_frames * patches
        assert k_need.shape[2] == spec_start + (f + 1) * special
        for tok in range(special):
            idx_s = spec_start + f * special + tok
            val = float(tok) * 1000.0 + float(f) * 100000.0
            assert torch.allclose(
                k_need[:, :, idx_s, :],
                torch.full((1, heads, head_dim), val)
                + torch.arange(heads).view(1, heads, 1) * 10.0,
            )
        cache.commit()
        after = cache.counts()
        assert after["committed_frames"] == f + 1
        assert after["prefix_frames"] == 8
        assert after["window_frames"] == n_win_frames
        assert after["prefix_patch_tokens"] == 8 * patches
        assert after["window_patch_tokens"] == n_win_frames * patches
        assert after["special_tokens"] == (f + 1) * special
        assert not after["pending"]
        # prefix is never evicted
        assert cache.k_prefix[0].shape == (1, heads, 8 * patches, head_dim)
        k_after, _ = cache.active_kv(1)
        assert k_after.shape[2] == 8 * patches + n_win_frames * patches + (f + 1) * special

    # window holds exactly frames 8..11 patches; specials chronological to 12 frames
    final = cache.counts()
    assert final["window_frames"] == 4
    assert final["window_patch_tokens"] == 4 * 3
    assert final["special_tokens"] == 12 * 5
    k_final, _ = cache.active_kv(0)
    # check window frames order 8,9,10,11
    win = k_final[:, :, 8 * 3 : 8 * 3 + 4 * 3]
    idx = 0
    for wf in (8, 9, 10, 11):
        for p in range(3):
            val = (float(5 + p) + 100.0) * 1000.0 + float(wf) * 100000.0
            expected = torch.full((1, heads, head_dim), val) + torch.arange(heads).view(1, heads, 1) * 10.0
            assert torch.allclose(win[:, :, idx, :], expected)
            idx += 1

    # capacity reached
    with pytest.raises(ValueError):
        cache.begin()
    assert cache.counts()["committed_frames"] == 12

    # reset clears bookkeeping
    cache.reset()
    empty = cache.counts()
    assert empty["committed_frames"] == 0
    assert empty["prefix_patch_tokens"] == 0
    assert empty["window_patch_tokens"] == 0
    assert empty["special_tokens"] == 0
    assert cache.k_prefix[0] is None


# ---------------------------------------------------------------------------
# Tiny synthetic model path (no weights)
# ---------------------------------------------------------------------------


def _make_tiny_native():
    _upstream_or_skip()
    from lingbot_map2.heads.camera_head import CameraHead
    from lingbot_map2.heads.dpt_head import DPTHead
    from lingbot_map2.layers.block import Block
    from lingbot_map2.layers.dinov3.vision_transformer import DinoVisionTransformer

    dim, heads, n_layers = 64, 1, len(range(C.NUM_LAYERS))
    torch.manual_seed(7)

    class TinyAggregator(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = DinoVisionTransformer(
                img_size=32,
                patch_size=16,
                in_chans=3,
                embed_dim=dim,
                depth=2,
                num_heads=heads,
                ffn_ratio=4,
                qkv_bias=True,
                drop_path_rate=0.0,
                layerscale_init=1e-5,
                norm_layer="layernormbf16",
                ffn_layer="mlp",
                ffn_bias=True,
                proj_bias=True,
                n_storage_tokens=4,
                mask_k_bias=True,
                pos_embed_rope_base=100,
                pos_embed_rope_normalize_coords="max",
                pos_embed_rope_dtype="fp32",
            )
            self.patch_embed.init_weights()
            self.frame_blocks = nn.ModuleList(
                [Block(dim, heads, rope=None) for _ in range(n_layers)]
            )
            self.global_blocks = nn.ModuleList(
                [Block(dim, heads, rope=None) for _ in range(n_layers)]
            )
            self.camera_token = nn.Parameter(torch.randn(1, 2, 1, dim) * 0.02)
            self.register_token = nn.Parameter(torch.randn(1, 2, 4, dim) * 0.02)
            self.register_buffer(
                "_resnet_mean",
                torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "_resnet_std",
                torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
                persistent=False,
            )

    class TinyNative(nn.Module):
        def __init__(self):
            super().__init__()
            self.aggregator = TinyAggregator()
            self.camera_head = CameraHead(
                dim_in=2 * dim, num_heads=heads, trunk_depth=2
            )
            self.depth_head = DPTHead(
                dim_in=2 * dim,
                patch_size=16,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
                features=16,
                out_channels=[16, 32, 64, 64],
                intermediate_layer_idx=[0, 1, 2, 3],
                pos_embed=True,
            )
            # Keep decoded fov positive so focal lengths are finite.
            with torch.no_grad():
                self.camera_head.pose_branch.fc2.bias[7:9].fill_(1.0)

    return TinyNative().eval()


def _tiny_config():
    return types.SimpleNamespace(
        name="tiny",
        sha256="a" * 64,
        schema_version=1,
        training_mode="causal",
        architecture="dinov3_vitl16_causal24",
        spatial_rope="max",
        scale_frames=C.PREFIX_FRAMES,
        sliding_window=4,
        camera_iterations=C.CAMERA_ITERATIONS,
        max_frames=16,
        width=32,
        height=32,
    )


@pytest.fixture(scope="module")
def tiny_reference():
    native = _make_tiny_native()
    return R.LingBotReference.from_native(
        native,
        _tiny_config(),
        device="cpu",
        dtype=torch.float32,
        window=2,
        max_frames=16,
    )


def test_tiny_reference_output_shapes_and_raw_decoded_relations(tiny_reference):
    ref = tiny_reference
    ref.reset()
    torch.manual_seed(11)
    images = torch.rand(8, 3, 32, 32)
    images_copy = images.clone()
    assert not ref.cache_state()["prefilled"]

    out = ref.prefill(images)
    assert torch.equal(images, images_copy)  # user input not mutated
    T = 4 + 5  # P=4 for 32x32, 5 specials
    assert out.tokens.shape == (8, T, 64)
    assert set(out.features.keys()) == set(C.FEATURE_LAYERS)
    for layer in C.FEATURE_LAYERS:
        assert out.features[layer].shape == (8, T, 2 * 64)
        assert torch.isfinite(out.features[layer]).all()
    assert out.camera_token.shape == (8, 128)
    assert torch.allclose(out.camera_token, out.features[23][:, 0, :])
    assert out.pose_enc.shape == (8, 9)
    assert out.depth_raw.shape == (8, 1, 32, 32)
    assert out.conf_raw.shape == (8, 1, 32, 32)
    assert out.poses_c2w.shape == (8, 4, 4)
    assert out.intrinsics.shape == (8, 3, 3)
    assert out.depth.shape == (8, 32, 32)
    assert out.depth_conf.shape == (8, 32, 32)
    for tensor in (
        out.tokens,
        out.pose_enc,
        out.depth_raw,
        out.conf_raw,
        out.poses_c2w,
        out.intrinsics,
        out.depth,
        out.depth_conf,
    ):
        assert torch.isfinite(tensor).all()

    # raw -> decoded relations
    assert torch.allclose(out.depth, torch.exp(out.depth_raw.float()).squeeze(1), atol=1e-6)
    assert torch.allclose(
        out.depth_conf, 1.0 + torch.exp(out.conf_raw.float()).squeeze(1), atol=1e-6
    )
    # pose_enc is raw pre-ReLU; decoded pose uses ReLU on dims 7:
    activated = torch.cat((out.pose_enc[:, :7], torch.relu(out.pose_enc[:, 7:])), dim=-1)
    poses_ref, intri_ref = R.decode_pose_enc(activated, (32, 32))
    assert torch.allclose(out.poses_c2w, poses_ref, atol=1e-5)
    assert torch.allclose(out.intrinsics, intri_ref, atol=1e-4)
    # decoded pose rotation equals quaternion from activated pose
    rot = R.quat_to_mat(activated[:, 3:7])
    assert torch.allclose(out.poses_c2w[:, :3, :3], rot, atol=1e-5)
    assert torch.allclose(out.poses_c2w[:, :3, 3], activated[:, :3], atol=1e-5)
    assert torch.allclose(
        out.poses_c2w[:, 3, :], torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(8, 4)
    )
    # intrinsics from activated fov: fy=(H/2)/tan(fov_h/2), fx=(W/2)/tan(fov_w/2)
    fov_h, fov_w = activated[:, 7], activated[:, 8]
    assert torch.allclose(out.intrinsics[:, 0, 0], 16.0 / torch.tan(fov_w / 2), atol=1e-4)
    assert torch.allclose(out.intrinsics[:, 1, 1], 16.0 / torch.tan(fov_h / 2), atol=1e-4)
    assert torch.allclose(out.intrinsics[:, 0, 2], torch.full((8,), 16.0))
    assert torch.allclose(out.intrinsics[:, 1, 2], torch.full((8,), 16.0))
    assert torch.allclose(out.intrinsics[:, 2, 2], torch.ones(8))

    # raw pose_enc matches raw camera head output on features[23]
    raw_pose, poses, _ = R.camera_head_forward(
        ref.native.camera_head,
        out.features[23].unsqueeze(0).float(),
        ref._camera_cache,
    )
    assert torch.allclose(out.pose_enc, raw_pose[0], atol=1e-6)
    assert torch.allclose(poses[-1][0], activated, atol=1e-5)

    # cache bookkeeping after prefill
    state = ref.cache_state()
    assert state["prefilled"] is True
    assert state["committed_frames"] == 8
    assert state["prefix_patch_tokens"] == 8 * 4
    assert state["window_patch_tokens"] == 0
    assert state["special_tokens"] == 8 * 5
    assert state["total_tokens"] == 8 * 4 + 8 * 5
    assert state["camera_cache_frames"] == 8
    assert state["num_layers"] == 24
    assert state["heads"] == 1
    assert state["head_dim"] == 64
    assert len(state["layer_shapes"]) == 24

    # ---- online steps with window=2
    for step_i, f in enumerate((8, 9, 10)):
        torch.manual_seed(100 + step_i)
        img = torch.rand(3, 32, 32)
        if step_i == 1:
            img_in = img.unsqueeze(0)  # exercise [1, 3, H, W] form
        else:
            img_in = img
        img_copy = img_in.clone()
        sout = ref.step(img_in)
        assert torch.equal(img_in, img_copy)
        assert sout.tokens.shape == (1, T, 64)
        for layer in C.FEATURE_LAYERS:
            assert sout.features[layer].shape == (1, T, 128)
            assert torch.isfinite(sout.features[layer]).all()
        assert sout.camera_token.shape == (1, 128)
        assert sout.pose_enc.shape == (1, 9)
        assert sout.depth_raw.shape == (1, 1, 32, 32)
        assert sout.conf_raw.shape == (1, 1, 32, 32)
        assert sout.poses_c2w.shape == (1, 4, 4)
        assert sout.intrinsics.shape == (1, 3, 3)
        assert sout.depth.shape == (1, 32, 32)
        assert sout.depth_conf.shape == (1, 32, 32)
        assert torch.allclose(
            sout.depth, torch.exp(sout.depth_raw).squeeze(1), atol=1e-6
        )
        assert torch.allclose(
            sout.depth_conf, 1.0 + torch.exp(sout.conf_raw).squeeze(1), atol=1e-6
        )
        assert torch.isfinite(sout.tokens).all()
        assert torch.isfinite(sout.depth).all() and torch.isfinite(sout.pose_enc).all()

        n_win_frames = min(step_i + 1, 2)
        st = ref.cache_state()
        assert st["committed_frames"] == f + 1
        assert st["prefix_patch_tokens"] == 8 * 4
        assert st["window_patch_tokens"] == n_win_frames * 4
        assert st["window_frames"] == n_win_frames
        assert st["special_tokens"] == (f + 1) * 5
        assert st["camera_cache_frames"] == f + 1
        assert not st["pending"]

    # reset -> deterministic prefill repeat
    ref.reset()
    st = ref.cache_state()
    assert not st["prefilled"] and st["committed_frames"] == 0
    out2 = ref.prefill(images)
    assert torch.allclose(out2.tokens, out.tokens, atol=1e-6)
    assert torch.allclose(out2.pose_enc, out.pose_enc, atol=1e-5)
    assert torch.allclose(out2.depth_raw, out.depth_raw, atol=1e-5)


def test_tiny_reference_error_handling(tiny_reference):
    ref = tiny_reference
    ref.reset()
    with pytest.raises(RuntimeError):
        ref.step(torch.rand(3, 32, 32))  # step before prefill
    with pytest.raises(ValueError):
        ref.prefill(torch.rand(4, 3, 32, 32))  # wrong prefix count
    with pytest.raises(ValueError):
        ref.prefill(torch.rand(8, 3, 33, 32))  # non-multiple-of-16
    with pytest.raises(ValueError):
        ref.prefill(torch.rand(8, 3, 32, 32) * 2.0)  # out of [0,1]
    ok = ref.prefill(torch.rand(8, 3, 32, 32))
    with pytest.raises(RuntimeError):
        ref.prefill(torch.rand(8, 3, 32, 32))  # double prefill
    with pytest.raises(ValueError):
        ref.step(torch.rand(3, 32, 16))  # geometry mismatch
    with pytest.raises(ValueError):
        ref.step(torch.rand(2, 3, 32, 32))  # step accepts only one frame
    ref.reset()


def test_chunked_global_layers_match_full(tiny_reference):
    ref = tiny_reference
    native = ref.native
    torch.manual_seed(21)
    images = torch.rand(2, 3, 32, 32)
    tokens = R.embed_frames(native, images, frame_start=0, compute_dtype=torch.float32)
    T = tokens.shape[1]
    spatial_cos, spatial_sin = R.frame_rope(32, 32, n_frames=2)
    temporal_cos, temporal_sin = R.global_rope(32, 32, 0, 2)

    with torch.no_grad():
        full_tokens, full_feats = R.run_global_chunk(
            native.aggregator,
            tokens,
            frame_start=0,
            spatial_cos=spatial_cos,
            spatial_sin=spatial_sin,
            temporal_cos=temporal_cos,
            temporal_sin=temporal_sin,
        )
        # chunk boundaries matching 4-layer chunks
        cur = tokens
        chunk_feats = {}
        for k in range(C.NUM_CHUNKS):
            layers = C.chunk_layer_indices(k)
            cur, feats = R.run_global_chunk(
                native.aggregator,
                cur,
                frame_start=0,
                spatial_cos=spatial_cos,
                spatial_sin=spatial_sin,
                temporal_cos=temporal_cos,
                temporal_sin=temporal_sin,
                layer_indices=layers,
                feature_layers=C.chunk_feature_layers(k),
            )
            chunk_feats.update(feats)
        assert torch.allclose(cur, full_tokens, atol=1e-6)
        assert set(full_feats.keys()) == {4, 11, 17, 23}
        assert set(chunk_feats.keys()) == {4, 11, 17, 23}
        for layer in C.FEATURE_LAYERS:
            assert torch.allclose(chunk_feats[layer], full_feats[layer], atol=1e-6)
        # prefix-mode KV shapes [1, heads, n, T, head_dim]
        out_tok, feats, kv = R.run_global_chunk(
            native.aggregator,
            tokens,
            frame_start=0,
            spatial_cos=spatial_cos,
            spatial_sin=spatial_sin,
            temporal_cos=temporal_cos,
            temporal_sin=temporal_sin,
            layer_indices=[0],
            return_kv=True,
        )
        k0, v0 = kv[0]
        assert k0.shape == (1, 1, 2, T, 64)
        assert v0.shape == (1, 1, 2, T, 64)


def test_heads_match_upstream_camera_and_depth():
    _upstream_or_skip()
    from lingbot_map2.heads.camera_head import CameraHead
    from lingbot_map2.heads.dpt_head import DPTHead

    torch.manual_seed(5)
    cam = CameraHead(dim_in=128, num_heads=1, trunk_depth=2).eval()
    feat = torch.randn(1, 8, 9, 128)
    with torch.no_grad():
        upstream_poses, upstream_banks = cam(feat)
        raw_pose, our_poses, our_banks = R.camera_head_forward(cam, feat, None)
    for a, b in zip(upstream_poses, our_poses):
        assert torch.allclose(a, b, atol=1e-6)
    feat1 = torch.randn(1, 1, 9, 128)
    with torch.no_grad():
        up_poses_step, up_banks_step = cam(feat1, upstream_banks)
        raw_step, our_poses_step, our_banks_step = R.camera_head_forward(cam, feat1, our_banks)
    assert torch.allclose(up_poses_step[-1], our_poses_step[-1], atol=1e-6)
    assert torch.allclose(up_banks_step[0]["k_0"], our_banks_step[0]["k_0"], atol=1e-6)

    torch.manual_seed(6)
    dpt = DPTHead(
        dim_in=128,
        patch_size=16,
        output_dim=2,
        activation="exp",
        conf_activation="expp1",
        features=16,
        out_channels=[16, 32, 64, 64],
        intermediate_layer_idx=[0, 1, 2, 3],
        pos_embed=True,
    ).eval()
    feats = [torch.randn(1, 3, 9, 128) for _ in range(4)]
    imgs = torch.rand(1, 3, 3, 32, 32)
    with torch.no_grad():
        up_depth, up_conf = dpt(feats, images=imgs, patch_start_idx=5)
        depth_raw, conf_raw = R.depth_head_raw(dpt, feats, imgs, patch_start_idx=5)
    depth, conf = R.decode_depth(depth_raw, conf_raw)
    assert torch.allclose(depth, up_depth[0].squeeze(-1), atol=1e-5)
    assert torch.allclose(conf, up_conf[0], atol=1e-5)


# ---------------------------------------------------------------------------
# Optional real-weights smoke test (skipped unless a local checkpoint exists)
# ---------------------------------------------------------------------------


_REAL_WEIGHTS_DIR = Path(os.environ.get("LINGBOT_WEIGHTS_DIR", C.WEIGHTS_DIR))
_HAS_REAL_WEIGHTS = (_REAL_WEIGHTS_DIR / "config.json").is_file() and (
    (_REAL_WEIGHTS_DIR / "model.safetensors").is_file()
    or (_REAL_WEIGHTS_DIR / "model_weights.pt").is_file()
)


@pytest.mark.skipif(
    not _HAS_REAL_WEIGHTS,
    reason=f"real LingBot weights not present at {_REAL_WEIGHTS_DIR}",
)
def test_real_weights_streaming_smoke():
    ref = R.LingBotReference.from_weights(
        _REAL_WEIGHTS_DIR,
        device="cpu",
        dtype=torch.float32,
        window=1,
        max_frames=11,
    )
    torch.manual_seed(0)
    images = torch.rand(8, 3, 32, 32)
    out = ref.prefill(images)
    assert out.tokens.shape == (8, 4 + 5, 1024)
    for layer in C.FEATURE_LAYERS:
        assert out.features[layer].shape == (8, 9, 2048)
        assert torch.isfinite(out.features[layer]).all()
    assert out.depth_raw.shape == (8, 1, 32, 32)
    assert torch.isfinite(out.depth).all() and torch.isfinite(out.poses_c2w).all()
    assert torch.allclose(out.depth, torch.exp(out.depth_raw.float()).squeeze(1), rtol=1e-5)
    state = ref.cache_state()
    assert state["prefix_patch_tokens"] == 8 * 4
    assert state["window_patch_tokens"] == 0
    assert state["special_tokens"] == 40
    for i in range(3):
        torch.manual_seed(10 + i)
        sout = ref.step(torch.rand(3, 32, 32))
        assert sout.tokens.shape == (1, 9, 1024)
        assert sout.depth.shape == (1, 32, 32)
        assert torch.isfinite(sout.tokens).all()
        assert torch.isfinite(sout.depth).all()
        assert torch.isfinite(sout.pose_enc).all()
    final = ref.cache_state()
    assert final["committed_frames"] == 11
    assert final["prefix_patch_tokens"] == 8 * 4
    assert final["window_patch_tokens"] == 1 * 4  # window=1 keeps only frame 10
    assert final["special_tokens"] == 11 * 5
    ref.reset()
    assert ref.cache_state()["committed_frames"] == 0
