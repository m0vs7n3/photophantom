"""Unit tests for manifest, weight lookup, and core-AI exporter plumbing.

Runs on Linux with torch CPU only: no weights and no ``coreai_torch`` / Core AI
runtime are required. Tiny randomly initialized stand-in modules exercise the
graph partitioning, cache updates, masks, RoPE tables, and raw head outputs.
When upstream ``lingbot_map2`` is available (``LINGBOT_MAP2_SRC`` or
``third_party/lingbot-map-v2``), additional exact cross-checks run against the
upstream reference modules; otherwise those few tests skip.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone import export_coreai as E
from tools.lingbot_iphone import fetch_weights as FW
from tools.lingbot_iphone import manifest as M

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Optional upstream import (skip cross-checks when unavailable)
# ---------------------------------------------------------------------------

def _upstream_available() -> bool:
    try:
        C.ensure_upstream_on_path()
        import lingbot_map2  # noqa: F401

        return True
    except Exception:
        return False


requires_upstream = pytest.mark.skipif(not _upstream_available(), reason="upstream lingbot_map2 not available")


# ---------------------------------------------------------------------------
# Tiny stand-in modules matching the attribute contract used by the wrappers
# ---------------------------------------------------------------------------

class MiniScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(0.5 * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class MiniMlp(nn.Module):
    def __init__(self, dim_in: int, dim_hidden: int | None = None, dim_out: int | None = None, act: str = "gelu"):
        super().__init__()
        dim_hidden = dim_hidden or 2 * dim_in
        dim_out = dim_out or dim_in
        self.fc1 = nn.Linear(dim_in, dim_hidden)
        self.fc2 = nn.Linear(dim_hidden, dim_out)
        self.act = nn.GELU() if act == "gelu" else nn.SiLU()
        self.drop = nn.Dropout(0.0)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class MiniAttn(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = True, masked_bias: bool = False):
        super().__init__()
        self.num_heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        if masked_bias:
            self.qkv.register_buffer("bias_mask", torch.ones(3 * dim))
            self.qkv.bias_mask[dim:2 * dim] = 0.0
        self.q_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(dim // heads) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)


class MiniBlock(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool = True, masked_bias: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MiniAttn(dim, heads, qk_norm=qk_norm, masked_bias=masked_bias)
        self.ls1 = MiniScale(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MiniMlp(dim)
        self.ls2 = MiniScale(dim)


class MiniPatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.norm = nn.Identity()


class MiniEncoder(nn.Module):
    """Stand-in for DINOv3 encoder (no rope_embed; exercised through wrappers)."""

    def __init__(self, dim: int = 128, heads: int = 2, depth: int = 2, n_storage: int = 4):
        super().__init__()
        self.embed_dim = dim
        self.num_heads = heads
        self.n_blocks = depth
        self.patch_size = 16
        self.patch_embed = MiniPatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.n_storage_tokens = n_storage
        self.storage_tokens = nn.Parameter(torch.randn(1, n_storage, dim) * 0.02)
        self.blocks = nn.ModuleList([MiniBlock(dim, heads, qk_norm=False, masked_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.mask_token = nn.Parameter(torch.zeros(1, dim))
        self.rope_embed = None


class MiniCameraHead(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 2, trunk_depth: int = 2, iterations: int = 4):
        super().__init__()
        self.num_iterations = iterations
        self.trunk = nn.ModuleList([MiniBlock(dim, heads, qk_norm=False) for _ in range(trunk_depth)])
        self.token_norm = nn.LayerNorm(dim)
        self.trunk_norm = nn.LayerNorm(dim)
        self.empty_pose_tokens = nn.Parameter(torch.zeros(1, 1, 9))
        self.embed_pose = nn.Linear(9, dim)
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.pose_branch = MiniMlp(dim, dim // 2, 9)


class MiniResUnit(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)
        self.norm1 = None
        self.norm2 = None


class MiniFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True, align_corners: bool = True):
        super().__init__()
        self.has_residual = has_residual
        self.size = None
        self.align_corners = align_corners
        self.out_conv = nn.Conv2d(features, features, 1)
        if has_residual:
            self.resConfUnit1 = MiniResUnit(features)
        self.resConfUnit2 = MiniResUnit(features)


class MiniScratch(nn.Module):
    def __init__(self, in_ch: list[int], features: int):
        super().__init__()
        self.layer1_rn = nn.Conv2d(in_ch[0], features, 3, padding=1, bias=False)
        self.layer2_rn = nn.Conv2d(in_ch[1], features, 3, padding=1, bias=False)
        self.layer3_rn = nn.Conv2d(in_ch[2], features, 3, padding=1, bias=False)
        self.layer4_rn = nn.Conv2d(in_ch[3], features, 3, padding=1, bias=False)
        self.refinenet1 = MiniFusionBlock(features, has_residual=True)
        self.refinenet2 = MiniFusionBlock(features, has_residual=True)
        self.refinenet3 = MiniFusionBlock(features, has_residual=True)
        self.refinenet4 = MiniFusionBlock(features, has_residual=False)
        self.output_conv1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 1),
        )


class MiniDptHead(nn.Module):
    """Stand-in with the same structure/attributes as upstream DPTHead."""

    def __init__(self, dim_in: int = 256, features: int = 16, out_channels=(8, 16, 32, 32)):
        super().__init__()
        self.patch_size = 16
        self.pos_embed = True
        self.feature_only = False
        self.down_ratio = 1
        self.intermediate_layer_idx = [0, 1, 2, 3]
        self.norm = nn.LayerNorm(dim_in)
        self.projects = nn.ModuleList([nn.Conv2d(dim_in, oc, 1) for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, stride=4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, stride=2, padding=1),
        ])
        self.scratch = MiniScratch(list(out_channels), features)


def _tiny_chunks_and_native(dim=128, heads=2, width=32, height=16, window=2, max_frames=11):
    torch.manual_seed(0)
    frame_blocks = [MiniBlock(dim, heads) for _ in range(24)]
    global_blocks = [MiniBlock(dim, heads) for _ in range(24)]
    for blk in frame_blocks + global_blocks:
        for p in blk.parameters():
            nn.init.normal_(p, std=0.05)
    chunks = {}
    for k in range(C.NUM_CHUNKS):
        layers = C.chunk_layer_indices(k)
        fb = [frame_blocks[l] for l in layers]
        gb = [global_blocks[l] for l in layers]
        chunks[k] = (
            E.StreamChunkPrefillModule(k, fb, gb, width, height, window, max_frames).eval(),
            E.StreamChunkStepModule(k, fb, gb, width, height, window, max_frames).eval(),
        )
    return chunks


def _tiny_native(dim=128, heads=2):
    torch.manual_seed(1)
    encoder = MiniEncoder(dim=dim, heads=heads, depth=2)
    frame_blocks = [MiniBlock(dim, heads) for _ in range(24)]
    global_blocks = [MiniBlock(dim, heads) for _ in range(24)]
    camera = MiniCameraHead(dim=2 * dim, heads=4, trunk_depth=2)
    depth = MiniDptHead(dim_in=2 * dim, features=16, out_channels=(8, 16, 32, 32))
    for mod in (encoder, camera, depth):
        for p in mod.parameters():
            nn.init.normal_(p, std=0.02)
    for blk in frame_blocks + global_blocks:
        for p in blk.parameters():
            nn.init.normal_(p, std=0.02)
    agg = SimpleNamespace(
        patch_embed=encoder,
        _resnet_mean=torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
        _resnet_std=torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
        frame_blocks=nn.ModuleList(frame_blocks),
        global_blocks=nn.ModuleList(global_blocks),
    )
    # object.__setattr__ style container that Module.to() can traverse
    native = nn.Module()
    native.aggregator = nn.Module()
    native.aggregator.patch_embed = encoder
    native.aggregator.register_buffer("_resnet_mean", agg._resnet_mean, persistent=False)
    native.aggregator.register_buffer("_resnet_std", agg._resnet_std, persistent=False)
    native.aggregator.frame_blocks = nn.ModuleList(frame_blocks)
    native.aggregator.global_blocks = nn.ModuleList(global_blocks)
    native.camera_head = camera
    native.depth_head = depth
    return native


# ---------------------------------------------------------------------------
# Constants + manifest
# ---------------------------------------------------------------------------

def test_constants_geometry_and_configs():
    assert C.PATCH_SIZE == 16 and C.EMBED_DIM == 1024 and C.NUM_HEADS == 16 and C.HEAD_DIM == 64
    assert C.NUM_LAYERS == 24 and C.NUM_CHUNKS == 6 and C.CHUNK_LAYERS == 4 and C.PREFIX_FRAMES == 8
    assert C.FEATURE_LAYERS == (4, 11, 17, 23)
    assert C.grid_size(256, 144) == (16, 9)
    assert C.num_patches(256, 144) == 144
    assert C.tokens_per_frame(256, 144) == 149
    with pytest.raises(ValueError):
        C.validate_size(250, 144)
    with pytest.raises(ValueError):
        C.validate_size(256, 0)

    counts = C.cache_token_counts(256, 144, window=8, max_frames=16)
    assert counts == {
        "patches_per_frame": 144,
        "tokens_per_frame": 149,
        "prefix_patch_slots": 8 * 144,
        "window_patch_slots": 8 * 144,
        "special_slots": 5 * 16,
        "active_total_capacity": 1152 + 1152 + 80,
        "padded_total_capacity": 2432,  # round_up_64(2384)
    }
    cc = C.cache_token_counts(224, 128, window=4, max_frames=12)
    assert cc["patches_per_frame"] == 112
    assert cc["active_total_capacity"] == 8 * 112 + 4 * 112 + 5 * 12
    assert cc["padded_total_capacity"] == 1408
    with pytest.raises(ValueError):
        C.cache_token_counts(256, 144, window=-1, max_frames=16)
    with pytest.raises(ValueError):
        C.cache_token_counts(256, 144, window=8, max_frames=4)

    for preset, name in ((C.CONFIGS["A"], "A"), (C.CONFIGS["B"], "B"), (C.CONFIGS["C"], "C")):
        C.validate_size(preset["width"], preset["height"])
        assert preset["max_frames"] >= C.PREFIX_FRAMES
        assert preset["window"] >= 1
    assert C.CONFIGS["A"] == {"width": 256, "height": 144, "max_frames": 16, "window": 8}
    assert C.CONFIGS["B"] == {"width": 320, "height": 192, "max_frames": 24, "window": 8}
    assert C.CONFIGS["C"] == {"width": 224, "height": 128, "max_frames": 12, "window": 4}

    assert C.chunk_layer_indices(0) == [0, 1, 2, 3]
    assert C.chunk_layer_indices(5) == [20, 21, 22, 23]
    with pytest.raises(ValueError):
        C.chunk_layer_indices(6)
    assert C.chunk_feature_layers(0) == []
    assert C.chunk_feature_layers(1) == [4]
    assert C.chunk_feature_layers(2) == [11]
    assert C.chunk_feature_layers(3) == []
    assert C.chunk_feature_layers(4) == [17]
    assert C.chunk_feature_layers(5) == [23]
    assert len(C.EXPECTED_FUNCTIONS) == 1 + 6 + 6 + 1 + 1 == 15
    assert C.EXPECTED_FUNCTIONS[0] == "frame_encoder"
    assert C.EXPECTED_FUNCTIONS[1] == "stream_chunk_0_prefill"
    assert C.EXPECTED_FUNCTIONS[7] == "stream_chunk_0_step"
    assert C.EXPECTED_FUNCTIONS[-2:] == ["camera_head", "depth_head"]
    assert C.func_name_for_chunk(5, "step") == "stream_chunk_5_step"

    active = C.active_cache_tokens(9, 256, 144, window=8)
    assert active == {"prefix_patches": 8 * 144, "window_patches": 144, "special_tokens": 9 * 5,
                      "total": 8 * 144 + 144 + 45}


def _sample_manifest(tmp_path: Path, asset_paths: list[Path]) -> dict:
    functions = [{
        "name": "frame_encoder",
        "entrypoint": "main",
        "asset": asset_paths[0].name,
        "inputs": [M.tensor_spec("images", ["n", 3, 144, 256], "float16")],
        "states": [],
        "outputs": [M.tensor_spec("tokens", ["n", 144, 1024], "float16")],
        "notes": "test",
    }]
    assets = [M.file_asset(p, tmp_path) for p in asset_paths]
    return M.build_manifest(
        functions=functions, assets=assets, width=256, height=144, max_frames=16, window=8,
        precision="fp16", source_sha256="a" * 64, extra={"hello": "world"},
    )


def test_manifest_schema_roundtrip_and_assets(tmp_path: Path):
    assert M.SCHEMA_VERSION == 1
    f = tmp_path / "frame_encoder.aimodel"
    payload = b"fake aimodel bytes"
    f.write_bytes(payload)
    d = tmp_path / "stream_chunk_0_prefill.aimodel"
    d.mkdir()
    (d / "program.bin").write_bytes(b"abc")
    (d / "metadata.json").write_text("{}")

    assert M.sha256_file(f) == hashlib.sha256(payload).hexdigest()
    assert M.sha256_path(f) == M.sha256_file(f)
    assert M.path_bytes(f) == len(payload)
    assert M.path_bytes(d) == len(b"abc") + 2
    h1 = M.sha256_path(d)
    (d / "metadata.json").write_text("{ }")
    assert M.sha256_path(d) != h1

    man = _sample_manifest(tmp_path, [f])
    M.validate_manifest(man)
    M.validate_manifest(man, asset_root=tmp_path)
    out = M.save_manifest(man, tmp_path / "sub" / "manifest.json")
    loaded = M.load_manifest(out)
    assert loaded["schema_version"] == 1
    assert loaded["geometry"]["patches_per_frame"] == 144
    assert loaded["geometry"]["tokens_per_frame"] == 149
    assert loaded["sequence"]["capacity"]["padded_total_capacity"] == 2432
    assert loaded["partition"]["feature_layers"] == [4, 11, 17, 23]
    assert loaded["extra"]["hello"] == "world"
    assert M.load_manifest(tmp_path / "sub") == loaded

    # directory asset in manifest validates too
    man2 = _sample_manifest(tmp_path, [d])
    M.validate_manifest(man2, asset_root=tmp_path)

    # tampering detected
    f.write_bytes(payload + b"!")
    with pytest.raises(ValueError):
        M.validate_manifest(man, asset_root=tmp_path)
    f.unlink()
    with pytest.raises(FileNotFoundError):
        M.validate_manifest(man, asset_root=tmp_path)

    # asset path traversal rejected
    with pytest.raises(ValueError):
        M.resolve_asset(man, tmp_path, "../escape.bin")
    assert M.resolve_asset(man, tmp_path, "frame_encoder.aimodel") == f.resolve()

    # schema errors
    bad = json.loads(json.dumps(man))
    bad["schema_version"] = 2
    with pytest.raises(ValueError):
        M.validate_manifest(bad)
    dup = json.loads(json.dumps(man))
    dup["functions"].append(dup["functions"][0])
    with pytest.raises(ValueError):
        M.validate_manifest(dup)
    missing = json.loads(json.dumps(man))
    del missing["functions"][0]["outputs"]
    with pytest.raises(ValueError):
        M.validate_manifest(missing)
    spec = M.tensor_spec("x", ["n", 4], "float16")
    assert spec == {"name": "x", "shape": ["n", 4], "dtype": "float16"}


# ---------------------------------------------------------------------------
# fetch_weights
# ---------------------------------------------------------------------------

def _write_fake_checkpoint(root: Path, weight_bytes: bytes = b"weights-bytes", name: str = "model.safetensors") -> str:
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(weight_bytes).hexdigest()
    (root / "config.json").write_text(json.dumps({"sha256": digest, "name": "fake"}))
    (root / name).write_bytes(weight_bytes)
    return digest


def test_find_weights_dir_explicit_env_and_error(tmp_path: Path, monkeypatch):
    wd = tmp_path / "weights"
    digest = _write_fake_checkpoint(wd)
    assert FW.find_weights_dir(wd) == wd.resolve()
    with pytest.raises(FileNotFoundError) as exc:
        FW.find_weights_dir(tmp_path / "missing")
    assert "fetch_weights" in str(exc.value)

    monkeypatch.setenv("LINGBOT_WEIGHTS_DIR", str(wd))
    assert FW.find_weights_dir() == wd.resolve()

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("LINGBOT_WEIGHTS_DIR", str(empty))
    monkeypatch.setattr(C, "WEIGHTS_DIR", tmp_path / "nope")
    with pytest.raises(FileNotFoundError) as exc:
        FW.find_weights_dir()
    msg = str(exc.value)
    assert "LINGBOT_WEIGHTS_DIR" in msg or "fetch_weights" in msg
    assert "config.json" in msg

    # model_weights.pt is accepted as fallback
    pt_dir = tmp_path / "pt"
    _write_fake_checkpoint(pt_dir, b"pt-bytes", name="model_weights.pt")
    assert FW.find_weights_dir(pt_dir) == pt_dir.resolve()
    assert digest


def test_verify_checkpoint_config_sum_sums_and_pinned(tmp_path: Path, monkeypatch):
    wd = tmp_path / "w"
    digest = _write_fake_checkpoint(wd)
    rep = FW.verify_checkpoint(wd)
    assert rep["verified"] is True and rep["sha256"] == digest
    assert rep["matches_config_sha256"] is True

    # tampered weights fail
    (wd / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        FW.verify_checkpoint(wd)

    # SHA256SUMS takes precedence over config.json sha (pt sha vs safetensors sha)
    st = wd / "model.safetensors"
    st.write_bytes(b"safe-bytes")
    st_sha = hashlib.sha256(b"safe-bytes").hexdigest()
    pt_sha = "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"
    (wd / "config.json").write_text(json.dumps({"sha256": pt_sha}))
    (wd / "SHA256SUMS").write_text(f"{st_sha}  model.safetensors\n{pt_sha}  model_weights.pt\n")
    rep = FW.verify_checkpoint(wd)
    assert rep["verified"] and rep["expected_source"] == "SHA256SUMS"
    assert rep["expected_sha256"] == st_sha and rep["config_matches_sums_model_weights"]

    # pinned upstream safetensors digest fallback when SHA256SUMS absent
    (wd / "SHA256SUMS").unlink()
    monkeypatch.setitem(FW._SAFETENSORS_RELEASE_MAP, pt_sha, st_sha)
    rep = FW.verify_checkpoint(wd)
    assert rep["verified"] and "pinned" in rep["expected_source"]

    # mismatched pinned digest fails with expected digest in message
    monkeypatch.setitem(FW._SAFETENSORS_RELEASE_MAP, pt_sha, "0" * 63 + "1")
    with pytest.raises(RuntimeError) as exc:
        FW.verify_checkpoint(wd)
    assert "0"*63 + "1" in str(exc.value) or "mismatch" in str(exc.value)


def test_download_checkpoint_with_mock_hub(tmp_path: Path, monkeypatch, capsys):
    src = tmp_path / "hub"
    digest = _write_fake_checkpoint(src)
    (src / "SHA256SUMS").write_text(f"{digest}  model.safetensors\n")
    calls = []

    class FakeHub:
        @staticmethod
        def hf_hub_download(repo_id, filename, revision=None, local_dir=None, cache_dir=None):
            calls.append((repo_id, filename, revision, local_dir))
            p = Path(local_dir) / filename
            p.write_bytes((src / filename).read_bytes())
            return str(p)

    monkeypatch.setitem(sys.modules, "huggingface_hub", FakeHub)
    out = tmp_path / "out"
    rep = FW.download_checkpoint(out, repo_id="fake/repo", verify=True)
    assert (out / "config.json").read_bytes() == (src / "config.json").read_bytes()
    assert (out / "model.safetensors").read_bytes() == (src / "model.safetensors").read_bytes()
    assert rep["files"]["config.json"]["bytes"] > 0
    assert rep["files"]["model.safetensors"]["bytes"] == len(b"weights-bytes")
    assert rep["verification"]["verified"] is True
    assert {c[1] for c in calls} >= {"config.json", "model.safetensors"}
    FW._print_report(rep)
    printed = capsys.readouterr().out
    assert "model.safetensors" in printed and "verified" in printed


# ---------------------------------------------------------------------------
# CLI / guard behavior
# ---------------------------------------------------------------------------

def _run_cli(module: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120,
    )


def test_cli_help_exits_zero():
    for mod in ("tools.lingbot_iphone.export_coreai", "tools.lingbot_iphone.fetch_weights"):
        res = _run_cli(mod, "--help")
        assert res.returncode == 0, res.stderr
        assert "usage:" in res.stdout.lower()
    res = _run_cli("tools.lingbot_iphone.export_coreai", "--help")
    for flag in ("--weights-dir", "--out-dir", "--precision", "--config", "--width", "--height",
                 "--max-frames", "--window", "--dry-run", "--device"):
        assert flag in res.stdout


def _coreai_installed() -> bool:
    import importlib.util

    return importlib.util.find_spec("coreai_torch") is not None or importlib.util.find_spec("coreai") is not None


def test_coreai_guards_raise_clear_errors():
    if not _coreai_installed():
        with pytest.raises(ImportError) as exc:
            E._import_coreai_torch()
        msg = str(exc.value)
        assert "coreai_torch" in msg and "macOS 27" in msg and "pip install" in msg
        assert "export_coreai --dry-run" in msg
        assert isinstance(exc.value, E.CoreAIUnavailableError)

        with pytest.raises(ImportError) as exc2:
            E.run_exported_scan("/nonexistent/asset_dir", torch.zeros(1, 3, 16, 16))
        msg2 = str(exc2.value)
        assert "Core AI" in msg2 and "macOS 27" in msg2
    else:
        pytest.skip("Core AI is installed; guard error path not applicable")


# ---------------------------------------------------------------------------
# RoPE helpers, masks, host helpers
# ---------------------------------------------------------------------------

def test_rope_helpers_pure_math():
    cos, sin = E.frame_rope_cos_sin(64, 32, frames=3)
    P = C.num_patches(64, 32)
    assert cos.shape == sin.shape == (3, P + 5, 64)
    # special tokens unrotated
    assert torch.equal(cos[:, :5], torch.ones_like(cos[:, :5]))
    assert torch.equal(sin[:, :5], torch.zeros_like(sin[:, :5]))
    # patches rotated
    assert cos[:, 5:].std() > 0.1
    # rotate-half applied to a constant vector with 1/0 rope leaves it unchanged
    x = torch.randn(3, 4, P + 5, 64)
    rot = E.apply_rope_dino(x, cos[:, None], sin[:, None])
    assert torch.equal(rot[:, :, :5], x[:, :, :5])
    norm_in = (x * x).sum(-1)
    norm_out = (rot * rot).sum(-1)
    assert torch.allclose(norm_in, norm_out, atol=1e-4)

    gcos, gsin = E.global_rope_cos_sin(0, 2, 64, 32)
    assert gcos.shape == gsin.shape == (2, P + 5, 64)
    # pair convention: even/odd cos duplicates, sin odd = +s, even = -s
    assert torch.allclose(gcos[..., 0::2], gcos[..., 1::2])
    assert torch.allclose(gsin[..., 0::2], -gsin[..., 1::2])
    y = torch.randn(2, 4, P + 5, 64)
    gr = E.apply_rope_pairs(y, gcos[:, None], gsin[:, None])
    assert torch.allclose((y * y).sum(-1), (gr * gr).sum(-1), atol=1e-4)
    # frames differ temporally for frame index > 0
    gcos1, gsin1 = E.global_rope_cos_sin(5, 1, 64, 32)
    assert not torch.allclose(gcos1[0, 0], gcos[0, 0])
    with pytest.raises(ValueError):
        E.global_rope_cos_sin(1023, 4, 64, 32, max_seq_len=1024)

    # placeholder helper
    ph = E.prepare_rope_placeholders(64, 32, window=2, max_frames=11, phase="prefill")
    assert set(ph) == {"frame_rope_cos", "frame_rope_sin", "global_rope_cos", "global_rope_sin"}
    assert ph["frame_rope_cos"].shape == (8, P + 5, 64)
    st = E.prepare_rope_placeholders(64, 32, window=2, max_frames=11, phase="step", frame_index=8, dtype=torch.float16)
    assert st["frame_rope_cos"].shape == (1, P + 5, 64)
    assert st["frame_rope_cos"].dtype == torch.float32 and st["attn_mask"].dtype == torch.float16
    assert st["attn_mask"].shape == (1, 1, P + 5, C.cache_token_counts(64, 32, window=2, max_frames=11)["padded_total_capacity"])
    with pytest.raises(ValueError):
        E.prepare_rope_placeholders(64, 32, 2, 11, phase="step", frame_index=7)
    with pytest.raises(ValueError):
        E.prepare_rope_placeholders(64, 32, 2, 11, phase="bogus")


@requires_upstream
def test_rope_helpers_match_upstream():
    from lingbot_map2.layers.rope import (
        DinoV3RotaryPositionEmbedding2D,
        PositionGetter,
        WanRotaryPosEmbed,
        apply_rotary_emb,
    )

    torch.manual_seed(0)
    width, height, frames = 64, 32, 3
    gw, gh = C.grid_size(width, height)
    P = gw * gh
    T = P + 5
    cos, sin = E.frame_rope_cos_sin(width, height, frames=frames)
    positions = PositionGetter()(frames, gh, gw, device=torch.device("cpu")) + 1
    positions = torch.cat([torch.zeros(frames, 5, 2, dtype=positions.dtype), positions], dim=1)
    q = torch.randn(frames, 4, T, 64)
    up = DinoV3RotaryPositionEmbedding2D(base=100)(q, positions)
    mine = E.apply_rope_dino(q, cos[:, None], sin[:, None])
    assert torch.allclose(up, mine, atol=1e-6)

    f_start = 5
    wan = WanRotaryPosEmbed(attention_head_dim=64, patch_size=(32, 32, 32), max_seq_len=64,
                            theta=10000.0, spatial_normalize_coords="max")
    wan.freqs = wan.freqs.to(torch.complex64)
    freqs_nat = wan(frames, gh, gw, 5, device=torch.device("cpu"), f_start=f_start, f_end=f_start + frames)
    from lingbot_map2.aggregator.base import pack_tokens

    freqs_packed = pack_tokens(freqs_nat.reshape(1, 1, frames, T, -1), 5)
    gcos, gsin = E.global_rope_cos_sin(f_start, frames, width, height, max_seq_len=64)
    packed_cos = pack_tokens(gcos.reshape(1, 1, frames, T, -1), 5)
    packed_sin = pack_tokens(gsin.reshape(1, 1, frames, T, -1), 5)
    qg = torch.randn(1, 4, frames * T, 64)
    up_g = apply_rotary_emb(qg, freqs_packed)
    mine_g = E.apply_rope_pairs(qg, packed_cos, packed_sin)
    assert torch.allclose(up_g, mine_g, atol=1e-5)


def test_masks_and_step_cache_geometry():
    counts = C.cache_token_counts(256, 144, window=8, max_frames=16)
    cap, T, P = counts["padded_total_capacity"], counts["tokens_per_frame"], counts["patches_per_frame"]
    prefix, win, spec = counts["prefix_patch_slots"], counts["window_patch_slots"], counts["special_slots"]

    m = E.build_step_attn_mask(9, 256, 144, window=8, max_frames=16)
    assert m.shape == (1, 1, T, cap) and m.dtype == torch.float32
    allowed = (m == 0)[0, 0, 0]
    assert allowed[:prefix].all()
    assert allowed[prefix:prefix + P].all()
    assert not allowed[prefix + P:prefix + win].any()
    assert allowed[prefix + win:prefix + win + 5 * 9].all()
    assert not allowed[prefix + win + 5 * 9:].any()
    # every query row has identical visibility (global step attends all active keys)
    assert torch.equal((m == 0)[0, 0], (m == 0)[0, 0, :1].expand(T, cap))

    # once window/max fill, all slots valid
    m_full = E.build_step_attn_mask(16, 256, 144, window=8, max_frames=16)
    allowed_full = (m_full == 0)[0, 0, 0]
    assert allowed_full[:prefix + win + spec].all()
    assert not allowed_full[prefix + win + spec:].any()
    with pytest.raises(ValueError):
        E.build_step_attn_mask(8, 256, 144, window=8, max_frames=16)
    with pytest.raises(ValueError):
        E.build_step_attn_mask(17, 256, 144, window=8, max_frames=16)

    cm = E.build_camera_attn_mask(10)
    assert cm.shape == (10, 10)
    a = cm == 0
    assert a[:8, :8].all() and not a[:8, 8:].any()
    for i in range(8, 10):
        assert a[i, :i + 1].all() and not a[i, i + 1:].any()
    with pytest.raises(ValueError):
        E.build_camera_attn_mask(0)

    # host decode helpers
    raw = torch.tensor([[1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 0.5, -0.25, 0.75]])
    act = E.activate_pose_raw(raw)
    assert torch.equal(act[..., :7], raw[..., :7])
    assert torch.equal(act[..., 7:], torch.relu(raw[..., 7:]))
    d_raw = torch.zeros(2, 1, 3, 4)
    c_raw = torch.zeros(2, 1, 3, 4)
    d, c = E.decode_depth_conf(d_raw, c_raw)
    assert d.shape == (2, 3, 4) and torch.allclose(d, torch.ones_like(d))
    assert torch.allclose(c, 2 * torch.ones_like(c))


def test_build_frame_tokens_and_load_special_tokens(tmp_path: Path):
    D, P = 8, 2
    cam = torch.arange(2 * 1 * D, dtype=torch.float32).view(2, 1, D)
    reg = torch.arange(2 * 4 * D, dtype=torch.float32).view(2, 4, D)
    patches = torch.randn(8, P, D)
    t0 = E.build_frame_tokens(patches, cam, reg, start=0)
    assert t0.shape == (8, P + 5, D)
    assert torch.equal(t0[0, 0], cam[0, 0])
    assert torch.equal(t0[0, 1:5], reg[0])
    assert torch.equal(t0[5, 0], cam[1, 0])
    assert torch.equal(t0[5, 1:5], reg[1])
    assert torch.equal(t0[:, 5:], patches)
    t1 = E.build_frame_tokens(patches[:3], cam, reg, start=8)
    assert torch.equal(t1[0, 0], cam[1, 0])
    assert torch.equal(t1[2, 1:5], reg[1])
    # single-frame start 0 uses variant 0
    t_single = E.build_frame_tokens(patches[:1], cam, reg, start=0)
    assert torch.equal(t_single[0, 0], cam[0, 0])

    # load_special_tokens with a minimal safetensors file
    from safetensors.torch import save_file

    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "config.json").write_text(json.dumps({"sha256": "a" * 64}))
    cam_full = torch.randn(1, 2, 1, 16)
    reg_full = torch.randn(1, 2, 4, 16)
    save_file({"aggregator.camera_token": cam_full, "aggregator.register_token": reg_full},
              str(wd / "model.safetensors"))
    cam_l, reg_l = E.load_special_tokens(wd, dtype=torch.float32)
    assert torch.equal(cam_l, cam_full.squeeze(0))
    assert torch.equal(reg_l, reg_full.squeeze(0))
    cam_h, reg_h = E.load_special_tokens(wd, dtype=torch.float16)
    assert cam_h.dtype == torch.float16 and reg_h.dtype == torch.float16


# ---------------------------------------------------------------------------
# Chunk modules vs independent streaming reference
# ---------------------------------------------------------------------------

class _ChunkStreamRef:
    """Independent streaming reference mirroring upstream MPSKVCache semantics.

    Operates on MiniBlock attributes with pure PyTorch; global attention over
    chronological prefix patches + chronological window patches + chronological
    specials, using the same real RoPE tables passed to the wrappers.
    """

    def __init__(self, frame_blocks, global_blocks, width, height, window):
        self.fb = frame_blocks
        self.gb = global_blocks
        self.window = window
        self.P = C.num_patches(width, height)
        self.T = C.tokens_per_frame(width, height)
        self.heads = frame_blocks[0].attn.num_heads
        self.Dh = frame_blocks[0].attn.qkv.in_features // self.heads
        self.prefix_k = [[] for _ in range(len(frame_blocks))]
        self.prefix_v = [[] for _ in range(len(frame_blocks))]
        self.win_k = [[] for _ in range(len(frame_blocks))]
        self.win_v = [[] for _ in range(len(frame_blocks))]
        self.spec_k = [[] for _ in range(len(frame_blocks))]
        self.spec_v = [[] for _ in range(len(frame_blocks))]

    def _project(self, attn, h):
        n, N, D = h.shape
        qkv = attn.qkv(h)
        q, k, v = qkv.reshape(n, N, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        return attn.q_norm(q), attn.k_norm(k), v

    def _frame(self, blk, tokens, fc, fs):
        n, T, D = tokens.shape
        h = blk.norm1(tokens)
        q, k, v = self._project(blk.attn, h)
        q = E.apply_rope_dino(q, fc.unsqueeze(1), fs.unsqueeze(1))
        k = E.apply_rope_dino(k, fc.unsqueeze(1), fs.unsqueeze(1))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(n, T, D)
        out = blk.attn.proj(out)
        x = tokens + blk.ls1(out)
        return x + blk.ls2(E._mlp_eval(blk.mlp, blk.norm2(x)))

    def _global_attn(self, blk, ft, gc, gs):
        n, T, D = ft.shape
        P, s = self.P, C.SPECIAL_TOKENS
        pat = ft[:, s:, :].reshape(n * P, D)
        sp = ft[:, :s, :].reshape(n * s, D)
        packed = torch.cat([pat, sp], dim=0).unsqueeze(0)
        rp = torch.cat([gc[:, s:, :].reshape(n * P, self.Dh), gc[:, :s, :].reshape(n * s, self.Dh)], dim=0)
        rs = torch.cat([gs[:, s:, :].reshape(n * P, self.Dh), gs[:, :s, :].reshape(n * s, self.Dh)], dim=0)
        h = blk.norm1(packed)
        q, k, v = self._project(blk.attn, h)
        q = E.apply_rope_pairs(q, rp.unsqueeze(0).unsqueeze(0), rs.unsqueeze(0).unsqueeze(0))
        k = E.apply_rope_pairs(k, rp.unsqueeze(0).unsqueeze(0), rs.unsqueeze(0).unsqueeze(0))
        return packed, q, k, v

    @staticmethod
    def _unpack(x, n, P, s):
        D = x.shape[-1]
        flat = x.squeeze(0)
        return torch.cat([flat[n * P:].reshape(n, s, D), flat[:n * P].reshape(n, P, D)], dim=1)

    def _finish(self, blk, packed, qkv_out, n, P, s):
        D = packed.shape[-1]
        out = qkv_out.transpose(1, 2).reshape(1, n * (P + s), D)
        out = packed + blk.ls1(blk.attn.proj(out))
        out = out + blk.ls2(E._mlp_eval(blk.mlp, blk.norm2(out)))
        return self._unpack(out, n, P, s)

    def prefill(self, tokens, fc, fs, gc, gs):
        n = tokens.shape[0]
        P, s = self.P, C.SPECIAL_TOKENS
        feats = {}
        for li in range(len(self.fb)):
            ft = self._frame(self.fb[li], tokens, fc, fs)
            packed, q, k, v = self._global_attn(self.gb[li], ft, gc, gs)
            out = F.scaled_dot_product_attention(q, k, v)
            # packed K/V layout: [1, heads, n*P patches (frame-major), n*s specials (frame-major), Dh]
            kp = k.squeeze(0)[:, :n * P, :].reshape(self.heads, n, P, self.Dh)
            vp = v.squeeze(0)[:, :n * P, :].reshape(self.heads, n, P, self.Dh)
            ks = k.squeeze(0)[:, n * P:, :].reshape(self.heads, n, s, self.Dh)
            vs = v.squeeze(0)[:, n * P:, :].reshape(self.heads, n, s, self.Dh)
            for fi in range(n):
                self.prefix_k[li].append(kp[:, fi])
                self.prefix_v[li].append(vp[:, fi])
                self.spec_k[li].append(ks[:, fi])
                self.spec_v[li].append(vs[:, fi])
            tokens = self._finish(self.gb[li], packed, out, n, P, s)
            feats[li] = torch.cat([ft, tokens], dim=-1)
        return tokens, feats

    def step(self, token1, fc, fs, gc, gs):
        P, s = self.P, C.SPECIAL_TOKENS
        tokens = token1[None]
        feats = {}
        for li in range(len(self.fb)):
            ft = self._frame(self.fb[li], tokens, fc, fs)  # [1,T,D]
            packed, q, k, v = self._global_attn(self.gb[li], ft, gc, gs)  # [1, ...], n=1
            # k [1,heads,T,Dh] packed order: P patches then s specials
            kn = k[0]  # [heads, T, Dh]
            vn = v[0]
            self.win_k[li].append(kn[:, :P, :])
            self.win_v[li].append(vn[:, :P, :])
            if len(self.win_k[li]) > self.window:
                self.win_k[li].pop(0)
                self.win_v[li].pop(0)
            self.spec_k[li].append(kn[:, P:P + s, :])
            self.spec_v[li].append(vn[:, P:P + s, :])
            k_all = torch.cat([*self.prefix_k[li], *self.win_k[li], *self.spec_k[li]], dim=1)
            v_all = torch.cat([*self.prefix_v[li], *self.win_v[li], *self.spec_v[li]], dim=1)
            out = F.scaled_dot_product_attention(q, k_all[None], v_all[None])
            tokens = self._finish(self.gb[li], packed, out, 1, P, s)
            feats[li] = torch.cat([ft, tokens], dim=-1)
        return tokens[0], feats


def test_stream_chunks_prefill_step_and_cache_layout():
    dim, heads, width, height = 128, 2, 32, 16
    window, max_frames, N = 2, 11, 11
    chunks = _tiny_chunks_and_native(dim=dim, heads=heads, width=width, height=height,
                                     window=window, max_frames=max_frames)
    frame_blocks = chunks[0][0].frame_blocks
    # gather all 24 frame/global blocks from chunk modules (they share references per chunk)
    fbs = [None] * 24
    gbs = [None] * 24
    for k in range(6):
        pre = chunks[k][0]
        for i, layer in enumerate(pre.layers):
            fbs[layer] = pre.frame_blocks[i]
            gbs[layer] = pre.global_blocks[i]
    ref = _ChunkStreamRef(fbs, gbs, width, height, window)

    T = C.tokens_per_frame(width, height)
    P = C.num_patches(width, height)
    torch.manual_seed(123)
    all_tokens = torch.randn(N, T, dim) * 0.5
    fc, fs = E.frame_rope_cos_sin(width, height, frames=N, head_dim=dim // heads)

    with torch.inference_mode():
        ref_tok, ref_feats = ref.prefill(all_tokens[:8], fc[:8], fs[:8],
                                         *E.global_rope_cos_sin(0, 8, width, height, head_dim=dim // heads))
        tok = all_tokens[:8]
        expected_outs = {}
        for k in range(6):
            pre, st = chunks[k]
            gc, gs = E.global_rope_cos_sin(0, 8, width, height, head_dim=dim // heads)
            outs = pre(tok, fc[:8], fs[:8], gc, gs)
            od = dict(zip(pre.output_names(), outs))
            tok = od["tokens"]
            expected_outs[k] = od
            for layer in pre.feature_layers:
                assert torch.allclose(od[f"feature_{layer}"], ref_feats[layer], atol=2e-4)
            if 23 in pre.layers:
                assert torch.allclose(od["camera_token"], ref_feats[23][:, 0, :], atol=2e-4)
        assert torch.allclose(tok, ref_tok, atol=2e-4)
        assert expected_outs[5]["camera_token"].shape == (8, 2 * dim)

        # prefill cache layout: prefix chronological, window zero, specials newest-first, padding zero
        for k in range(6):
            pre, st = chunks[k]
            for li, layer in enumerate(pre.layers):
                kb = pre.get_buffer(f"k_l{layer}")
                vb = pre.get_buffer(f"v_l{layer}")
                assert kb.shape == (heads, pre.cache_capacity, dim // heads)
                pref = torch.cat(ref.prefix_k[layer], dim=1)
                spec = torch.cat(list(reversed(ref.spec_k[layer])), dim=1)
                assert torch.allclose(kb[:, :pre.prefix_patch_slots], pref, atol=1e-4)
                assert torch.allclose(vb[:, :pre.prefix_patch_slots], torch.cat(ref.prefix_v[layer], dim=1), atol=1e-4)
                assert kb[:, pre.prefix_patch_slots:pre.prefix_patch_slots + pre.window_patch_slots].abs().max() == 0
                s0 = pre.prefix_patch_slots + pre.window_patch_slots
                assert torch.allclose(kb[:, s0:s0 + 8 * 5], spec, atol=1e-4)
                assert kb[:, pre.active_slots:].abs().max() == 0
                # hand off host-owned cache to the step module's buffers (host shares NDArrays)
                st.get_buffer(f"k_l{layer}").copy_(kb)
                st.get_buffer(f"v_l{layer}").copy_(vb)

        for fi in range(8, N):
            r_tok, r_feats = ref.step(all_tokens[fi], fc[fi:fi + 1], fs[fi:fi + 1],
                                      *E.global_rope_cos_sin(fi, 1, width, height, head_dim=dim // heads))
            tok = all_tokens[fi][None]
            mask = E.build_step_attn_mask(fi + 1, width, height, window=window, max_frames=max_frames)
            for k in range(6):
                pre, st = chunks[k]
                gc, gs = E.global_rope_cos_sin(fi, 1, width, height, head_dim=dim // heads)
                od = dict(zip(st.output_names(), st(tok, fc[fi:fi + 1], fs[fi:fi + 1], gc, gs, mask)))
                tok = od["tokens"]
                for layer in st.feature_layers:
                    assert torch.allclose(od[f"feature_{layer}"], r_feats[layer][None], atol=2e-4)
                if 23 in st.layers:
                    assert torch.allclose(od["camera_token"], r_feats[23][:, 0, :], atol=2e-4)
            assert torch.allclose(tok[0], r_tok, atol=2e-4)
            # window/special cache layout after each step (check chunk 0 layer 0)
            st = chunks[0][1]
            kb = st.get_buffer("k_l0")
            exp_win = torch.cat(list(reversed(ref.win_k[0])), dim=1)
            got_win = kb[:, st.prefix_patch_slots:st.prefix_patch_slots + window * P]
            exp_full = torch.zeros_like(got_win)
            exp_full[:, :exp_win.shape[1]] = exp_win
            assert torch.allclose(got_win, exp_full, atol=1e-4)
            s0 = st.prefix_patch_slots + st.window_patch_slots
            exp_spec = torch.cat(list(reversed(ref.spec_k[0])), dim=1)
            got_spec = kb[:, s0:s0 + (fi + 1) * 5]
            assert torch.allclose(got_spec, exp_spec, atol=1e-4)
            assert kb[:, st.active_slots:].abs().max() == 0


# ---------------------------------------------------------------------------
# Camera head vs per-frame streaming bank reference
# ---------------------------------------------------------------------------

def _camera_ref_stream(head: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Per-frame upstream CameraHead streaming using banks (returns activated poses)."""
    # reuse module's parameters directly; implement upstream CameraBlock math
    def project(attn, h):
        n, N, D = h.shape
        qkv = attn.qkv(h)
        q, k, v = qkv.reshape(n, N, 3, attn.num_heads, D // attn.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        return attn.q_norm(q), attn.k_norm(k), v

    def block(x, attn_bank, blk):
        q, k, v = project(blk.attn, blk.norm1(x))
        bank_k = k.unsqueeze(3) if attn_bank.get("k") is None else torch.cat([attn_bank["k"], k.unsqueeze(3)], dim=2)
        bank_v = v.unsqueeze(3) if attn_bank.get("v") is None else torch.cat([attn_bank["v"], v.unsqueeze(3)], dim=2)
        attn_bank["k"], attn_bank["v"] = bank_k, bank_v
        key = bank_k.flatten(2, 3)
        val = bank_v.flatten(2, 3)
        visible = torch.ones(x.shape[0], 1, q.shape[2], key.shape[2], dtype=torch.bool)
        out = F.scaled_dot_product_attention(q, key, val, attn_mask=visible)
        out = out.transpose(1, 2).reshape(x.shape)
        out = blk.attn.proj(out)
        x = x + blk.ls1(out)
        return x + blk.ls2(E._mlp_eval(blk.mlp, blk.norm2(x)))

    banks = [{f"l{i}": {"k": None, "v": None} for i in range(len(head.trunk))} for _ in range(head.num_iterations)]
    poses_out = []
    chunks = [tokens[:8], tokens[8:9], tokens[9:10], tokens[10:11]]
    for piece in chunks:
        if piece.shape[0] == 0:
            continue
        feats = piece.reshape(1, piece.shape[0], 1, -1)
        x0 = head.token_norm(feats[:, :, 0])
        prediction = None
        for it in range(head.num_iterations):
            if prediction is None:
                cond = head.empty_pose_tokens.expand(1, piece.shape[0], -1)
            else:
                cond = prediction.detach()
            shift, scale, gate = head.poseLN_modulation(head.embed_pose(cond)).chunk(3, dim=-1)
            mod = gate * (head.adaln_norm(x0) * (1 + scale) + shift) + x0
            for li, blk in enumerate(head.trunk):
                mod = block(mod, banks[it][f"l{li}"], blk)
            delta = E._mlp_eval(head.pose_branch, head.trunk_norm(mod))
            prediction = delta if prediction is None else prediction + delta
        poses_out.append(E.activate_pose_raw(prediction[0]))
    return torch.cat(poses_out, dim=0)


def test_camera_head_batched_matches_streaming_banks():
    torch.manual_seed(7)
    dim = 64
    head = MiniCameraHead(dim=dim, heads=2, trunk_depth=2, iterations=4).eval()
    for p in head.parameters():
        nn.init.normal_(p, std=0.05)
    mod = E.CameraHeadModule(head).eval()
    tokens = torch.randn(10, dim) * 0.5
    mask = E.build_camera_attn_mask(10)
    with torch.inference_mode():
        raw = mod(tokens, mask)
        ref = _camera_ref_stream(head, tokens)
    assert raw.shape == (10, 9)
    # raw output is pre-ReLU on dims 7:; applying host activation matches upstream activated poses
    assert torch.allclose(E.activate_pose_raw(raw), ref, atol=1e-5)

    # fp16 wrapper forward (CPU supported)
    head16 = E.CameraHeadModule(head).to(torch.float16).eval()
    with torch.inference_mode():
        raw16 = head16(tokens.half(), mask.half())
    assert raw16.dtype == torch.float16 and raw16.shape == (10, 9)
    assert torch.isfinite(raw16).all()


# ---------------------------------------------------------------------------
# Depth head raw slicing vs manual upstream-semantics reference
# ---------------------------------------------------------------------------

def _dpt_manual_raw(head: MiniDptHead, feats, images, width, height, patch_start_idx=5):
    """Reference DPT forward up to output_conv2, including upstream inplace-ReLU residuals."""
    B, S, _, H, W = images.shape
    gh, gw = H // head.patch_size, W // head.patch_size
    outs = []
    for idx, feat in enumerate(feats):
        x = feat[:, :, patch_start_idx:].reshape(B * S, -1, feat.shape[-1])
        x = head.norm(x)
        x = x.permute(0, 2, 1).reshape(B * S, x.shape[-1], gh, gw)
        x = head.projects[idx](x)
        # replicate _apply_pos_embed constant
        uv = E._create_uv_grid_ref(gw, gh, aspect_ratio=W / H)
        pos = E._position_grid_to_embed_ref(uv, x.shape[1]) * 0.1
        x = x + pos.permute(2, 0, 1)[None]
        x = head.resize_layers[idx](x)
        outs.append(x)
    l1, l2, l3, l4 = outs
    l1 = head.scratch.layer1_rn(l1)
    l2 = head.scratch.layer2_rn(l2)
    l3 = head.scratch.layer3_rn(l3)
    l4 = head.scratch.layer4_rn(l4)

    def res(unit, x):
        # upstream nn.ReLU(inplace=True) mutates x so residual adds relu(x)
        xr = F.relu(x)
        out = unit.conv2(F.relu(unit.conv1(xr)))
        return out + xr

    def fusion(block, xs, size=None):
        out = xs[0]
        if block.has_residual:
            out = out + res(block.resConfUnit1, xs[1])
        out = res(block.resConfUnit2, out)
        if size is None and block.size is None:
            out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=block.align_corners)
        else:
            out = F.interpolate(out, size=block.size if size is None else size,
                                mode="bilinear", align_corners=block.align_corners)
        return block.out_conv(out)

    out = fusion(head.scratch.refinenet4, [l4], size=l3.shape[2:])
    out = fusion(head.scratch.refinenet3, [out, l3], size=l2.shape[2:])
    out = fusion(head.scratch.refinenet2, [out, l2], size=l1.shape[2:])
    out = fusion(head.scratch.refinenet1, [out, l1], size=None)
    out = head.scratch.output_conv1(out)
    out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=True)
    uv = E._create_uv_grid_ref(W, H, aspect_ratio=W / H)
    pos = E._position_grid_to_embed_ref(uv, out.shape[1]) * 0.1
    out = out + pos.permute(2, 0, 1)[None]
    out = head.scratch.output_conv2(out)
    return out


def test_depth_head_raw_slicing_and_shapes():
    torch.manual_seed(11)
    width, height, n = 32, 16, 2
    dim_in = 64
    head = MiniDptHead(dim_in=dim_in, features=16, out_channels=(8, 16, 32, 32)).eval()
    for p in head.parameters():
        nn.init.normal_(p, std=0.05)
    mod = E.DepthHeadModule(head, width, height).eval()
    T = C.tokens_per_frame(width, height)
    feats = [torch.randn(n, T, dim_in) for _ in range(4)]
    images = torch.rand(n, 3, height, width)
    with torch.inference_mode():
        draw, craw = mod(*feats, images)
        ref_raw = _dpt_manual_raw(head, [f.unsqueeze(0) for f in feats], images.unsqueeze(0), width, height)
    assert draw.shape == craw.shape == (n, 1, height, width)
    assert torch.allclose(draw, ref_raw[:, 0:1], atol=1e-5)
    assert torch.allclose(craw, ref_raw[:, 1:2], atol=1e-5)
    # host decode matches exp / 1+exp on split channels (not on summed channels)
    d, c = E.decode_depth_conf(draw, craw)
    assert torch.allclose(d, torch.exp(ref_raw[:, 0]), atol=1e-5)
    assert torch.allclose(c, 1 + torch.exp(ref_raw[:, 1]), atol=1e-5)

    # fp16 forward
    mod16 = E.DepthHeadModule(head, width, height).to(torch.float16).eval()
    with torch.inference_mode():
        d16, c16 = mod16(*[f.half() for f in feats], images.half())
    assert d16.dtype == torch.float16 and d16.shape == (n, 1, height, width)

    # tiny random conv stub for raw channel slicing: verify module rejects wrong output_dim
    bad = MiniDptHead(dim_in=dim_in, features=16, out_channels=(8, 16, 32, 32))
    bad.scratch.output_conv2[2] = nn.Conv2d(32, 3, 1)
    with pytest.raises(ValueError):
        E.DepthHeadModule(bad, width, height)


@requires_upstream
def test_depth_head_tiny_matches_upstream_dpt_head():
    from lingbot_map2.heads.dpt_head import DPTHead

    torch.manual_seed(0)
    W, H, n, dim_in = 64, 32, 2, 64
    dpt = DPTHead(dim_in=dim_in, patch_size=16, output_dim=2, activation="exp", conf_activation="expp1",
                  features=16, out_channels=[8, 16, 32, 32]).eval()
    mod = E.DepthHeadModule(dpt, W, H).eval()
    T = C.tokens_per_frame(W, H)
    feats = [torch.randn(n, T, dim_in) for _ in range(4)]
    images = torch.rand(n, 3, H, W)
    with torch.inference_mode():
        draw, craw = mod(*feats, images)
        preds, conf = dpt([f.unsqueeze(0) for f in feats], images=images.unsqueeze(0), patch_start_idx=5)
    d, c = E.decode_depth_conf(draw, craw)
    assert torch.allclose(d, preds[0, :, :, :, 0], atol=1e-6)
    assert torch.allclose(c, conf[0], atol=1e-6)


@requires_upstream
def test_frame_encoder_tiny_matches_upstream_encoder():
    from lingbot_map2.layers.dinov3.vision_transformer import DinoVisionTransformer

    torch.manual_seed(0)
    enc = DinoVisionTransformer(
        img_size=16, patch_size=16, embed_dim=128, depth=2, num_heads=2, ffn_ratio=4,
        qkv_bias=True, norm_layer="layernormbf16", ffn_layer="mlp",
        n_storage_tokens=4, mask_k_bias=True, pos_embed_rope_dtype="fp32",
    ).eval()
    enc.init_weights()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    mod = E.FrameEncoderModule(enc, mean, std, 64, 32).eval()
    imgs = torch.rand(3, 3, 32, 64)
    with torch.inference_mode():
        mine = mod(imgs)
        up = enc.forward_features((imgs - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1))["x_norm_patchtokens"]
    assert mine.shape == (3, C.num_patches(64, 32), 128)
    assert torch.allclose(mine, up, atol=1e-4)


# ---------------------------------------------------------------------------
# torch.export structure (no coreai_torch needed)
# ---------------------------------------------------------------------------

def _stateful_chunks_fp(dtype=torch.float32):
    chunks = _tiny_chunks_and_native(width=32, height=16, window=2, max_frames=11)
    pre, st = chunks[5]
    pre = pre.to(dtype=dtype).eval()
    st = st.to(dtype=dtype).eval()
    return pre, st


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_torch_export_state_ordering_and_static_graph(dtype):
    pre, st = _stateful_chunks_fp(dtype)
    for name, mod in (("stream_chunk_5_prefill", pre), ("stream_chunk_5_step", st)):
        args, dyn, in_names, out_names = E.example_inputs_for(
            name, mod, 32, 16, 2, 11, dtype=dtype
        )
        assert dyn is None
        ep = torch.export.export(mod, args=args)
        raw_ops = {str(n.target) for n in ep.graph.nodes if n.op == "call_function"}
        assert "aten.scaled_dot_product_attention.default" in raw_ops
        assert not any("complex" in str(t) for t in raw_ops)
        ep_d = ep.run_decompositions()
        io = E.analyze_exported_program(ep_d, in_names, out_names, mod.state_names)
        assert io["input_names"] == in_names
        assert io["output_names"] == out_names
        assert io["state_names"] == mod.state_names
        assert len(io["state_names"]) == 8
        assert io["state_names"][:2] == ["k_l20", "v_l20"]
        assert io["state_names"][-2:] == ["k_l23", "v_l23"]
        # no complex or float64 values anywhere in graph metadata
        for node in ep_d.graph.nodes:
            v = node.meta.get("val")
            vals = v if isinstance(v, (list, tuple)) else [v]
            for x in vals:
                if isinstance(x, torch.Tensor):
                    assert not x.is_complex()
                    assert x.dtype != torch.float64


def test_torch_export_dynamic_batch_standins():
    tiny_native = _tiny_native()
    modules = {
        "frame_encoder": E.FrameEncoderModule(tiny_native.aggregator.patch_embed,
                                              tiny_native.aggregator._resnet_mean,
                                              tiny_native.aggregator._resnet_std, 32, 16).eval(),
        "camera_head": E.CameraHeadModule(tiny_native.camera_head).eval(),
        "depth_head": E.DepthHeadModule(tiny_native.depth_head, 32, 16).eval(),
    }
    for name, mod in modules.items():
        args, dyn, in_names, out_names = E.example_inputs_for(name, mod, 32, 16, 2, 11, dtype=torch.float32)
        ep = torch.export.export(mod, args=args, dynamic_shapes=dyn)
        ep_d = ep.run_decompositions()
        io = E.analyze_exported_program(ep_d, in_names, out_names, [])
        assert io["input_names"] == in_names and io["output_names"] == out_names
        # dynamic batch: exported program should expose a symbolic input batch dim
        out_val = ep_d.graph.find_nodes(op="output")[0].args[0]
        first_out = out_val[0] if isinstance(out_val, (list, tuple)) else out_val
        assert isinstance(first_out.meta["val"].shape[0], torch.SymInt)


# ---------------------------------------------------------------------------
# export_all dry-run with tiny stand-in native (no weights / no coreai_torch)
# ---------------------------------------------------------------------------

def test_export_all_dry_run_and_blocked_report(tmp_path: Path, monkeypatch):
    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "config.json").write_text(json.dumps({"sha256": "b" * 64}))
    tiny_native = _tiny_native(dim=128, heads=2)
    cfg = SimpleNamespace(scale_frames=8, width=32, height=16)
    cam_special = torch.arange(2 * 1024, dtype=torch.float32).view(2, 1, 1024)
    reg_special = torch.arange(2 * 4 * 1024, dtype=torch.float32).view(2, 4, 1024)
    monkeypatch.setattr(E, "find_weights_dir", lambda explicit=None: wd)
    monkeypatch.setattr(E, "load_native_model", lambda *a, **k: (tiny_native, cfg))
    monkeypatch.setattr(E, "load_special_tokens", lambda *a, **k: (cam_special.clone(), reg_special.clone()))

    out_dir = tmp_path / "export"
    pending_path = E.export_all(
        weights_dir=wd, out_dir=out_dir, precision="fp32", width=32, height=16,
        max_frames=11, window=2, device="cpu", dry_run=True, do_export=False, config="A",
    )
    assert pending_path == out_dir / "manifest.pending.json"
    pending = M.load_manifest(pending_path)
    assert pending["extra"]["pending"] is True
    assert pending["precision"] == "fp32"
    assert [f["name"] for f in pending["functions"]] == list(C.EXPECTED_FUNCTIONS)
    assert len(pending["assets"]) == 1
    specials_asset = pending["assets"][0]
    assert specials_asset["path"] == "specials.bin"
    assert specials_asset["function"] == "specials"
    assert specials_asset["bytes"] == 40960
    assert pending["extra"]["specials"] == {
        "path": "specials.bin",
        "dtype": "float32",
        "rows": 10,
        "dim": 1024,
        "camera_shape": [2, 1, 1024],
        "register_shape": [2, 4, 1024],
    }
    specials_bytes = (out_dir / "specials.bin").read_bytes()
    assert len(specials_bytes) == 40960
    assert hashlib.sha256(specials_bytes).hexdigest() == specials_asset["sha256"]
    specials_t = torch.frombuffer(bytearray(specials_bytes), dtype=torch.float32).view(10, 1024)
    expected_rows = torch.cat([cam_special.reshape(2, 1024), reg_special.reshape(8, 1024)], dim=0)
    assert torch.equal(specials_t, expected_rows)
    M.validate_manifest(pending, asset_root=out_dir)
    fn_map = {f["name"]: f for f in pending["functions"]}
    # spec shapes / states / outputs
    fe = fn_map["frame_encoder"]
    assert fe["inputs"][0]["name"] == "images" and fe["inputs"][0]["shape"] == ["n", 3, 16, 32]
    assert fe["outputs"][0]["name"] == "tokens" and fe["outputs"][0]["shape"] == ["n", 2, 128]
    ch5p = fn_map["stream_chunk_5_prefill"]
    assert [i["name"] for i in ch5p["inputs"]] == [
        "tokens", "frame_rope_cos", "frame_rope_sin", "global_rope_cos", "global_rope_sin"
    ]
    assert [i["dtype"] for i in ch5p["inputs"]] == ["float32", "float32", "float32", "float32", "float32"]
    assert ch5p["inputs"][0]["shape"] == [8, 7, 128]
    assert [o["name"] for o in ch5p["outputs"]] == ["tokens", "feature_23", "camera_token"]
    assert ch5p["outputs"][1]["shape"] == [8, 7, 256]
    assert ch5p["outputs"][2]["shape"] == [8, 256]
    assert [s["name"] for s in ch5p["states"]] == [
        "k_l20", "v_l20", "k_l21", "v_l21", "k_l22", "v_l22", "k_l23", "v_l23"
    ]
    cap = C.cache_token_counts(32, 16, window=2, max_frames=11)["padded_total_capacity"]
    assert ch5p["states"][0]["shape"] == [2, cap, 64]
    ch5s = fn_map["stream_chunk_5_step"]
    assert ch5s["inputs"][-1]["name"] == "attn_mask"
    assert ch5s["inputs"][-1]["shape"] == [1, 1, 7, cap]
    cam = fn_map["camera_head"]
    assert [i["name"] for i in cam["inputs"]] == ["camera_tokens", "attn_mask"]
    assert cam["outputs"][0]["name"] == "pose_enc" and cam["outputs"][0]["shape"] == ["n", 9]
    dpt = fn_map["depth_head"]
    assert [i["name"] for i in dpt["inputs"]] == [
        "feature_4", "feature_11", "feature_17", "feature_23", "images"
    ]
    assert [o["name"] for o in dpt["outputs"]] == ["depth_raw", "conf_raw"]
    assert dpt["outputs"][0]["shape"] == ["n", 1, 16, 32]

    report = json.loads((out_dir / "export_report.json").read_text())
    assert report["status"] == "dry_run"
    assert report["torch"]["ok"] is True
    for name in C.EXPECTED_FUNCTIONS:
        assert report["torch"]["functions"][name]["status"] == "ok", (name, report["torch"]["functions"][name])

    if not _coreai_installed():
        blocked_dir = tmp_path / "blocked"
        with pytest.raises(ImportError) as exc:
            E.export_all(weights_dir=wd, out_dir=blocked_dir, precision="fp32", width=32, height=16,
                         max_frames=11, window=2, do_export=True, config="A")
        assert "coreai_torch" in str(exc.value)
        rep = json.loads((blocked_dir / "export_report.json").read_text())
        assert rep["status"] == "blocked" and rep["coreai_torch_available"] is False
        assert "coreai_torch" in rep["error"] and "macOS 27" in rep["error"]
    else:
        pytest.skip("Core AI is installed; blocked-conversion path not applicable")


def test_run_dry_check_catches_bad_module_shapes(tmp_path: Path):
    tiny = _tiny_native()
    modules = E.build_export_modules(tiny, SimpleNamespace(scale_frames=8, width=32, height=16),
                                     32, 16, window=2, max_frames=11, dtype=torch.float32)
    report = E.run_dry_check(modules, 32, 16, 2, 11, precision="fp32", functions=["frame_encoder"])
    assert report["ok"] is True
    assert report["functions"]["frame_encoder"]["outputs"][0]["shape"] == [4, 2, 128]

    # a module returning the wrong output shape must be reported as failed
    class BadEncoder(nn.Module):
        embed_dim = 128

        def forward(self, images):
            return torch.zeros(images.shape[0], 1, 1)

    bad_modules = dict(modules)
    bad_modules["frame_encoder"] = BadEncoder()
    bad_report = E.run_dry_check(bad_modules, 32, 16, 2, 11, precision="fp32", functions=["frame_encoder"])
    assert bad_report["ok"] is False
    assert bad_report["functions"]["frame_encoder"]["status"] == "shape_or_finite_failed"
    assert bad_report["functions"]["frame_encoder"]["outputs"][0]["shape_ok"] is False
