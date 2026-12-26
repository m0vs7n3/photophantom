"""Tests for compression recipes, coreai-opt wrapper and sensitivity analysis.

Runs on Linux: tests that construct/apply coreai_opt configs skip cleanly with
``pytest.importorskip("coreai_opt")`` if coreai-opt is not installed. Tiny
model mode requires no LingBot weights.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.lingbot_iphone import compress_coreai as cc  # noqa: E402
from tools.lingbot_iphone import sensitivity as se  # noqa: E402

EXPECTED_RECIPES = ("q0_fp16", "q1_w8", "q2_w4_per_block32", "q2_mxfp4", "q3_mixed")
VALID_DTYPES = ("fp16", "int8", "int4_per_block32")


def _tiny_calibration(n: int = 2, seed: int = 123) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 3, 16, 16, generator=g) for _ in range(n)]


def _forward_finite(model: nn.Module, inputs) -> bool:
    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    args = tuple(x.to(dtype) if x.is_floating_point() else x for x in inputs)
    model.eval()
    with torch.no_grad():
        out = model(*args) if isinstance(args, tuple) else model(args)
    tensors = list(cc._iter_tensors(out))
    return bool(tensors) and all(bool(torch.isfinite(t).all().item()) for t in tensors)


# --------------------------------------------------------------------------- #
# Recipes registry / YAML / config construction
# --------------------------------------------------------------------------- #
def test_recipes_registry_yaml_and_configs():
    pytest.importorskip("coreai_opt")
    from coreai_opt.quantization import QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity

    assert tuple(cc.RECIPES.keys()) == EXPECTED_RECIPES
    assert [r["name"] for r in cc.list_recipes()] == list(EXPECTED_RECIPES)
    assert cc.RECIPE_NAMES == EXPECTED_RECIPES

    for name in EXPECTED_RECIPES:
        yaml_path = cc.CONFIG_DIR / cc.RECIPES[name]["yaml"]
        assert yaml_path.is_file(), f"missing YAML for {name}"
        text = cc.get_recipe_yaml(name)
        # Reproducible recipe parses through coreai_opt's own YAML loader.
        cfg_yaml = QuantizerConfig.from_yaml(io.StringIO(text))
        cfg_build = cc.get_recipe_config(name)
        assert isinstance(cfg_yaml, QuantizerConfig)
        assert isinstance(cfg_build, QuantizerConfig)

    # q0: quantization disabled everywhere (handled as fp16 cast by compressor).
    q0 = cc.get_recipe_config("q0_fp16")
    lin_cfg = q0.get_module_config("fc", nn.Linear(8, 8))
    assert lin_cfg.op_state_spec.get("*") is None or all(v is None for v in lin_cfg.op_state_spec.values())

    # q1: INT8 per-channel on Linear/Conv only; LayerNorm disabled.
    q1 = cc.get_recipe_config("q1_w8")
    w_lin = q1.get_module_config("fc", nn.Linear(8, 8)).op_state_spec["weight"]
    assert w_lin.dtype == torch.int8
    assert w_lin.granularity.__class__.__name__ == "PerChannelGranularity"
    w_conv = q1.get_module_config("conv", nn.Conv2d(8, 8, 3)).op_state_spec["weight"]
    assert w_conv.dtype == torch.int8
    ln_cfg = q1.get_module_config("norm", nn.LayerNorm(8))
    assert ln_cfg.op_state_spec.get("weight") is None

    # q2_w4_per_block32: INT4 per-block 32.
    q2 = cc.get_recipe_config("q2_w4_per_block32")
    w4 = q2.global_config.op_state_spec["weight"]
    assert w4.dtype == torch.int4
    assert isinstance(w4.granularity, PerBlockGranularity)
    assert w4.granularity.block_size == 32
    assert w4.qscheme.value == "symmetric"

    # q2_mxfp4: float4_e2m1fn_x2 + per-block32 + float8_e8m0fnu scale dtype.
    qmx = cc.get_recipe_config("q2_mxfp4")
    wmx = qmx.global_config.op_state_spec["weight"]
    assert wmx.dtype == torch.float4_e2m1fn_x2
    assert wmx.granularity.block_size == 32
    assert wmx.scale_dtype == torch.float8_e8m0fnu

    # q3_mixed: first/last encoder block + heads INT8, bulk frame/global INT4,
    # patch embed / norms disabled.
    q3 = cc.get_recipe_config("q3_mixed")
    assert len(q3.module_name_configs) >= 5
    dummy = nn.Linear(8, 8)
    assert q3.get_module_config("encoder.blocks.0.attn.qkv", dummy).op_state_spec["weight"].dtype == torch.int8
    assert q3.get_module_config("encoder.blocks.23.mlp.fc1", dummy).op_state_spec["weight"].dtype == torch.int8
    assert q3.get_module_config("encoder.blocks.12.mlp.fc1", dummy).op_state_spec["weight"].dtype == torch.int4
    assert q3.get_module_config("frame_blocks.3.attn.qkv", dummy).op_state_spec["weight"].dtype == torch.int4
    assert q3.get_module_config("global_blocks.7.mlp.fc2", dummy).op_state_spec["weight"].dtype == torch.int4
    assert q3.get_module_config("camera_head.trunk.final_proj", dummy).op_state_spec["weight"].dtype == torch.int8
    assert q3.get_module_config("depth_head.output_proj", dummy).op_state_spec["weight"].dtype == torch.int8
    assert q3.get_module_config("patch_embed.proj", dummy).op_state_spec.get("weight") is None
    assert q3.get_module_config("encoder.norm", nn.LayerNorm(8)).op_state_spec.get("weight") is None

    # q1 small-weight threshold applies when a model is supplied.
    tiny = cc.build_tiny_model(seed=0)
    q1_model = cc.get_recipe_config("q1_w8", model=tiny)
    assert len(q1_model.module_name_configs) > 0
    assert q1_model.get_module_config("camera_head.final_proj", nn.Linear(64, 9)).op_state_spec.get("weight") is None
    assert q1_model.get_module_config("encoder.blocks.0.attn.qkv", nn.Linear(64, 192)).op_state_spec["weight"].dtype == torch.int8


def test_mxfp4_config_constructs_directly():
    pytest.importorskip("coreai_opt")
    from coreai_opt.quantization import QuantizationSpec
    from coreai_opt.quantization.spec import PerBlockGranularity

    spec = QuantizationSpec(
        dtype=torch.float4_e2m1fn_x2,
        qscheme="symmetric",
        granularity=PerBlockGranularity(axis=-1, block_size=32),
        scale_dtype=torch.float8_e8m0fnu,
    )
    assert spec.dtype == torch.float4_e2m1fn_x2
    assert spec.scale_dtype == torch.float8_e8m0fnu
    assert spec.granularity.block_size == 32


# --------------------------------------------------------------------------- #
# Tiny-model compression smoke
# --------------------------------------------------------------------------- #
def test_tiny_compression_smoke():
    pytest.importorskip("coreai_opt")
    example_inputs = cc.make_tiny_example_inputs(seed=0)
    base_model = cc.build_tiny_model(seed=0)
    base_params = sum(p.numel() for p in base_model.parameters())
    fp32_bytes = base_params * 4
    fp16_bytes = base_params * 2

    reports = {}
    for recipe in EXPECTED_RECIPES:
        model = cc.build_tiny_model(seed=0)
        finalized, report = cc.finalize_for_coreai(model, recipe, example_inputs)
        reports[recipe] = report
        assert isinstance(finalized, nn.Module)
        assert report["recipe"] == recipe
        assert report["parameter_count"] == base_params
        assert report["status"] in ("ok", "ok_fp16_cast", "ok_torch_fallback", "prepared_only")
        assert report["forward_ok"] is True, report.get("forward_error")
        assert report["forward_finite"] is True, report.get("forward_error")
        # Finalized/prepared model runs and produces finite outputs.
        assert _forward_finite(finalized, example_inputs)
        bpw = report["bpw"]
        assert bpw is not None and bpw > 0
        if report["finalized_backend"] == "torch":
            # Linux without coreai/coreai_torch extras: CoreAI error recorded.
            assert report["coreai_finalize_error"]

    # Sanity bounds on effective bits-per-weight (tiny unquantized biases/norms
    # remain FP32 in the prepared coreai_opt model and small weights are skipped).
    assert reports["q0_fp16"]["bpw"] == pytest.approx(16.0, abs=0.01)
    assert 7.0 < reports["q1_w8"]["bpw"] < 11.5
    assert reports["q2_w4_per_block32"]["bpw"] < 6.5
    assert reports["q2_mxfp4"]["bpw"] < reports["q2_w4_per_block32"]["bpw"]
    assert reports["q2_mxfp4"]["bpw"] < 5.8
    assert reports["q3_mixed"]["bpw"] < reports["q1_w8"]["bpw"]
    assert reports["q3_mixed"]["bpw"] <= 7.0

    # Effective storage drops below FP32 for all quantized/16-bit recipes and
    # below FP16 for the quantized recipes.
    for recipe in EXPECTED_RECIPES:
        assert reports[recipe]["estimated_size_bytes"] < fp32_bytes
    for recipe in ("q1_w8", "q2_w4_per_block32", "q2_mxfp4", "q3_mixed"):
        assert reports[recipe]["estimated_size_bytes"] < fp16_bytes
        assert reports[recipe]["bpw"] < 16.0

    # compress_module returns only the model.
    compressed = cc.compress_module(cc.build_tiny_model(seed=0), "q1_w8", example_inputs)
    assert isinstance(compressed, nn.Module)
    assert _forward_finite(compressed, example_inputs)


def test_calibration_mode_loop_supported():
    pytest.importorskip("coreai_opt")
    tiny = cc.build_tiny_model(seed=0)
    ex = cc.make_tiny_example_inputs(seed=0)
    cal = cc.make_calibration_batches(ex, 2, seed=0)
    _model, report = cc.finalize_for_coreai(tiny, "q3_mixed", ex, calibration_batches=cal)
    assert report["calibration_samples"] == 2
    assert report["forward_ok"] is True


# --------------------------------------------------------------------------- #
# bits_per_weight wrapper
# --------------------------------------------------------------------------- #
def test_bits_per_weight_report_wrapper(monkeypatch):
    tiny = cc.build_tiny_model(seed=0)
    half = cc.build_tiny_model(seed=0).to(dtype=torch.float16)
    report_half = cc.bits_per_weight_report(half)
    assert report_half["bpw"] == pytest.approx(16.0, abs=0.01)
    assert report_half["total_weights"] == sum(p.numel() for p in tiny.parameters())

    try:
        import coreai_opt  # noqa: F401
    except Exception:
        coreai_opt = None
    if coreai_opt is not None:
        report_fp32 = cc.bits_per_weight_report(tiny)
        assert report_fp32["available"] is True
        assert report_fp32["method"] == "coreai_opt"
        assert report_fp32["bpw"] == pytest.approx(32.0, abs=0.01)
        assert "source" in report_fp32 and "estimated_size_bytes" in report_fp32

    # Analytic fallback path when coreai_opt is unavailable.
    monkeypatch.setattr(cc, "_require_coreai_opt", lambda: (_ for _ in ()).throw(ImportError("missing")))
    fallback = cc.bits_per_weight_report(cc.build_tiny_model(seed=0).to(dtype=torch.float16))
    assert fallback["available"] is False
    assert fallback["method"] == "analytic_fallback"
    assert fallback["bpw"] == pytest.approx(16.0, abs=0.01)
    assert fallback["error"]


def test_qat_stub():
    with pytest.raises(NotImplementedError) as excinfo:
        cc.qat_not_implemented()
    assert "QAT" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Sensitivity analysis
# --------------------------------------------------------------------------- #
def test_sensitivity_tiny_report_determinism_and_cap():
    pytest.importorskip("coreai_opt")
    from coreai_opt.quantization import QuantizerConfig

    model = cc.build_tiny_model(seed=0)
    cal = _tiny_calibration(2, seed=123)
    rep = se.analyze_sensitivity(model, cal, max_modules=6, seed=7)
    rep2 = se.analyze_sensitivity(model, cal, max_modules=6, seed=7)

    assert rep["schema_version"] == se.SENSITIVITY_SCHEMA_VERSION
    assert rep["mode"] == "simulated"
    assert set(rep.keys()) >= {"summary", "modules", "model"}
    assert len(rep["modules"]) == 6  # capped by max_modules
    assert rep["model"]["max_modules"] == 6
    assert rep["model"]["num_leaf_linear_conv"] > 6

    required_keys = {
        "name",
        "params",
        "numel",
        "bpw_estimate",
        "sensitivity_score",
        "recipe_scores",
        "suggested_dtype",
        "suggested_bits",
    }
    for entry in rep["modules"]:
        assert required_keys <= set(entry.keys())
        assert isinstance(entry["name"], str) and entry["name"]
        assert entry["numel"] > 0 and entry["params"] >= entry["numel"]
        assert entry["suggested_dtype"] in VALID_DTYPES
        assert entry["bpw_estimate"] > 0
        assert set(entry["recipe_scores"].keys()) == {"w8", "w4_per_block32"}

    # Monotonic descending ranking.
    scores = [e["sensitivity_score"] for e in rep["modules"]]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert all(isinstance(s, float) for s in scores)

    # Summary recommends mixed allocation within target bpw <= 5.5.
    summary = rep["summary"]
    assert summary["target_bpw"] == pytest.approx(5.5)
    assert summary["effective_bpw_estimate"] <= 5.5 + 1e-9
    assert summary["meets_target"] is True
    assert set(summary["recommended_counts"].keys()) == set(VALID_DTYPES)
    assert sum(summary["recommended_counts"].values()) == len(rep["modules"])
    assert "top_sensitive_modules" in summary

    # Deterministic under fixed seed (names, scores, allocation).
    assert [e["name"] for e in rep["modules"]] == [e["name"] for e in rep2["modules"]]
    assert [e["sensitivity_score"] for e in rep["modules"]] == [e["sensitivity_score"] for e in rep2["modules"]]
    assert [e["suggested_dtype"] for e in rep["modules"]] == [e["suggested_dtype"] for e in rep2["modules"]]
    assert json.dumps(rep["summary"], sort_keys=True) == json.dumps(rep2["summary"], sort_keys=True)

    # coreai_opt inspection embedded.
    inspection = rep["model"]["coreai_opt_bits_per_weight"]
    assert inspection["available"] is True
    assert inspection["bpw"] == pytest.approx(32.0, abs=0.01)

    # Generated YAML parses via coreai_opt.
    yaml_path = se.write_mixed_yaml(rep, "/tmp/opencode/phase1/test_sens_mixed.yaml")
    cfg = QuantizerConfig.from_yaml(str(yaml_path))
    assert isinstance(cfg, QuantizerConfig)
    assert len(cfg.module_name_configs) == sum(
        1 for e in rep["modules"] if e["suggested_dtype"] in ("fp16", "int8")
    )


def test_sensitivity_quick_proxy_and_full_model_stats():
    model = cc.build_tiny_model(seed=0)
    quick = se.analyze_sensitivity(model, [], quick=True, seed=3)
    assert quick["mode"] == se.QUICK_PROXY_TAG
    assert quick["model"]["num_modules_analyzed"] == quick["model"]["num_leaf_linear_conv"]
    scores = [e["sensitivity_score"] for e in quick["modules"]]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert quick["summary"]["effective_bpw_estimate"] <= 5.5 + 1e-9
    assert quick["summary"]["meets_target"] is True
    assert all(e["suggested_dtype"] in VALID_DTYPES for e in quick["modules"])
    # quick mode has analytical weight stats, no output drift simulation.
    assert all("weight_stats" in e for e in quick["modules"])

    # Respects max_modules in quick mode too.
    capped = se.analyze_sensitivity(model, [], quick=True, max_modules=3, seed=3)
    assert len(capped["modules"]) == 3

    stats = se.collect_module_stats(model, cc.make_tiny_example_inputs(seed=0))
    assert stats["module_count"] == quick["model"]["num_leaf_linear_conv"]
    assert "encoder.blocks.0.attn.qkv" in stats["modules"]
    sample = stats["modules"]["encoder.blocks.0.attn.qkv"]
    assert {"dynamic_range", "kurtosis", "outlier_fraction", "params", "shape", "module_type"} <= set(sample.keys())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _run_cli(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_cli_list_and_tiny_apply(tmp_path):
    pytest.importorskip("coreai_opt")
    from coreai_opt.quantization import QuantizerConfig

    res = _run_cli(["tools.lingbot_iphone.compress_coreai", "--list"], timeout=60)
    assert res.returncode == 0, res.stderr
    for name in EXPECTED_RECIPES:
        assert name in res.stdout

    out_json = tmp_path / "q1_report.json"
    out_yaml = tmp_path / "q1_recipe.yaml"
    res = _run_cli(
        [
            "tools.lingbot_iphone.compress_coreai",
            "--module",
            "tiny",
            "--recipe",
            "q1_w8",
            "--apply",
            "--out",
            str(out_json),
            "--yaml-out",
            str(out_yaml),
        ]
    )
    assert res.returncode == 0, res.stderr + res.stdout
    report = json.loads(out_json.read_text())
    assert report["recipe"] == "q1_w8"
    assert report["status"].startswith("ok")
    assert report["parameter_count"] > 0
    assert report["bpw"] is not None and 7.0 < report["bpw"] < 11.5
    assert report["forward_ok"] is True
    assert report["qat"] == "not_implemented"
    assert out_yaml.is_file()
    assert isinstance(QuantizerConfig.from_yaml(str(out_yaml)), QuantizerConfig)


def test_cli_sensitivity_tiny_quick(tmp_path):
    pytest.importorskip("coreai_opt")
    from coreai_opt.quantization import QuantizerConfig

    out_json = tmp_path / "sens.json"
    out_yaml = tmp_path / "q3_mixed_generated.yaml"
    res = _run_cli(
        [
            "tools.lingbot_iphone.sensitivity",
            "--module",
            "tiny",
            "--quick",
            "--calibration-images",
            "2",
            "--max-modules",
            "5",
            "--out",
            str(out_json),
            "--yaml-out",
            str(out_yaml),
        ],
        timeout=120,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    report = json.loads(out_json.read_text())
    assert report["mode"] == se.QUICK_PROXY_TAG
    assert len(report["modules"]) == 5
    assert report["summary"]["effective_bpw_estimate"] <= 5.5 + 1e-9
    assert out_yaml.is_file()
    assert isinstance(QuantizerConfig.from_yaml(str(out_yaml)), QuantizerConfig)


def test_lingbot_loader_clear_error_without_weights(tmp_path):
    missing = tmp_path / "no-weights-here"
    with pytest.raises(FileNotFoundError) as excinfo:
        cc.load_model_for_cli("lingbot", weights_dir=missing)
    msg = str(excinfo.value)
    assert "weights not found" in msg.lower()
    assert "LINGBOT_WEIGHTS_DIR" in msg or "fetch_weights" in msg
