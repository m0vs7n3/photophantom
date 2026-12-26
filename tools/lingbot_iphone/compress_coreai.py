"""coreai-opt compression recipes for the iPhone LingBot-Map 2.0 pipeline.

Recipes live in ``tools/lingbot_iphone/configs/*.yaml`` and mirror plan
``docs/IPHONE_LINGBOT2_PLAN.md`` section 5.3:

===============  ==========================================================
Recipe           Summary
===============  ==========================================================
``q0_fp16``      FP16 parity baseline (no weight quantization; cast to 16-bit)
``q1_w8``        Weight-only INT8 symmetric per-channel (Linear/Conv2d),
                 skipping norms/embeddings and weights < 4096 elements
``q2_w4_per_block32``  Weight-only INT4 symmetric per-block32
``q2_mxfp4``     MXFP4: float4_e2m1fn_x2 values, per-block32, E8M0 scales
``q3_mixed``     Sensitivity-guided mixed: FP16 patch embed/norms, INT8
                 first/last encoder blocks + camera/depth heads, INT4 bulk
===============  ==========================================================

Workflow (plan section 5.3 / 5.4)
---------------------------------
1. On any Linux/macOS host with ``coreai_opt`` (``coreai-opt`` 0.6.x):

   .. code-block:: bash

      python -m tools.lingbot_iphone.compress_coreai --list
      python -m tools.lingbot_iphone.compress_coreai --module tiny --recipe q1_w8 --apply \
          --out /tmp/q1_w8_report.json
      python -m tools.lingbot_iphone.compress_coreai --module lingbot --recipe q3_mixed --apply \
          --out /tmp/q3_mixed_report.json --yaml-out /tmp/q3_mixed.yaml

   ``--module tiny`` builds a small LingBot-like ``nn.Module`` (Conv2d patch
   embed, encoder/frame/global blocks, LayerNorm, camera + depth heads) and
   needs no weights. ``--module lingbot`` lazily loads the real PyTorch
   reference model via ``reference.py`` / ``export_coreai.py`` and prints a
   clear message if weights are missing.

2. ``compress_module()`` / ``finalize_for_coreai()`` call
   ``coreai_opt.quantization.Quantizer(model, config).prepare(example_inputs)``,
   optionally run a ``quantizer.calibration_mode()`` loop, and call
   ``quantizer.finalize(backend=coreai_opt.ExportBackend.CoreAI)``. If the
   Core AI export extension (``coreai`` / ``coreai_torch``) is unavailable
   (e.g. this Linux venv), the error is recorded in the report and we fall
   back to ``ExportBackend.Torch`` so the quantized model still runs and can be
   evaluated.

3. Export hook: after ``finalize_for_coreai(model, recipe, example_inputs)``
   returns a model finalized for Core AI, export on a macOS host with
   ``coreai-torch`` installed:

   .. code-block:: python

      import torch, coreai_torch
      from tools.lingbot_iphone.compress_coreai import finalize_for_coreai
      model, report = finalize_for_coreai(model, "q3_mixed", example_inputs)
      # then per chunk/function: torch.export -> decomp -> coreai_torch -> .aimodel
      ep = torch.export.export(model, example_inputs)
      ep = ep.run_decompositions(coreai_torch.get_decomp_table())
      converter = coreai_torch.TorchConverter()
      converter.add_exported_program(ep, input_names=[...], output_names=[...], state_names=[...])
      program = converter.to_coreai()
      program.save_asset("chunk_k.aimodel")

   Or run the repo exporter (see ``python -m tools.lingbot_iphone.export_coreai
   --help`` / ``export_coreai.export_all(...)`` for the exact CLI flags on the
   lead's branch), then ``python -m tools.lingbot_iphone.eval_parity check`` at
   each step Q0-Q3. ``cast_to_16_bit_precision(exported_program)`` can be
   applied to the ``torch.export`` program after quantization finalize to cast
   remaining FP32 ops/IO to 16-bit (plan section 5.3 note).

QAT (plan Q6) is intentionally NOT implemented here: ``qat_not_implemented()``
is a documented stub. Activation quantization / KV-cache quantization are
config extensions that can be layered onto the same ``QuantizerConfig`` later.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover - import style depends on how the tool is invoked
    from . import constants as C
except ImportError:  # pragma: no cover
    from tools.lingbot_iphone import constants as C

CONFIG_DIR = C.TOOL_DIR / "configs"
RECIPE_YAML = {
    "q0_fp16": "q0_fp16.yaml",
    "q1_w8": "q1_w8.yaml",
    "q2_w4_per_block32": "q2_w4_per_block32.yaml",
    "q2_mxfp4": "q2_mxfp4.yaml",
    "q3_mixed": "q3_mixed.yaml",
}

# Registry of reproducible recipes. Each entry points at the YAML recipe in
# configs/ (parseable with coreai_opt.QuantizerConfig.from_yaml) and records
# metadata used by the builder/CLI. q0 is handled specially (no Quantizer).
RECIPES: dict[str, dict[str, Any]] = {
    "q0_fp16": {
        "name": "q0_fp16",
        "yaml": RECIPE_YAML["q0_fp16"],
        "description": "FP16 parity baseline: no weight quantization; cast model to 16-bit.",
        "quantized": False,
        "needs_calibration": False,
        "target_effective_bpw": 16.0,
        "qat": "not_implemented",
    },
    "q1_w8": {
        "name": "q1_w8",
        "yaml": RECIPE_YAML["q1_w8"],
        "description": (
            "Weight-only INT8 symmetric per-channel for Linear/Conv2d; skips "
            "norms, embeddings and small weights (< 4096 elements)."
        ),
        "quantized": True,
        "needs_calibration": False,
        "small_weight_numel_threshold": 4096,
        "target_effective_bpw": 8.25,
        "qat": "not_implemented",
    },
    "q2_w4_per_block32": {
        "name": "q2_w4_per_block32",
        "yaml": RECIPE_YAML["q2_w4_per_block32"],
        "description": "Weight-only INT4 symmetric per-block (block_size=32); norms/embeddings FP.",
        "quantized": True,
        "needs_calibration": False,
        "target_effective_bpw": 4.75,
        "qat": "not_implemented",
    },
    "q2_mxfp4": {
        "name": "q2_mxfp4",
        "yaml": RECIPE_YAML["q2_mxfp4"],
        "description": (
            "MXFP4 weight-only: torch.float4_e2m1fn_x2 values, per-block 32, "
            "torch.float8_e8m0fnu scales (~4.25 bpw)."
        ),
        "quantized": True,
        "needs_calibration": False,
        "target_effective_bpw": 4.4,
        "qat": "not_implemented",
    },
    "q3_mixed": {
        "name": "q3_mixed",
        "yaml": RECIPE_YAML["q3_mixed"],
        "description": (
            "Sensitivity-guided mixed recipe: FP16 patch embed/norms, INT8 first/last "
            "encoder blocks + camera/depth head finals, INT4 per-block32 bulk linears."
        ),
        "quantized": True,
        "needs_calibration": False,  # optional activation quant later; key supported
        "target_effective_bpw": 5.5,
        "qat": "not_implemented",
    },
}
RECIPE_NAMES = tuple(RECIPES.keys())

QAT_NOT_IMPLEMENTED_MESSAGE = (
    "QAT is not implemented in Phase 1 (plan section 5.3 Q6). The Q2/Q3 recipes are "
    "post-training weight-only quantization. When QAT is needed, configure a "
    "coreai_opt QATSchedule on ModuleQuantizerConfig and train with "
    "quantizer.training_mode() + quantizer.step(), using depth L1 + confidence BCE + "
    "pose L1 losses (upstream notes mention DKMTrainingSpec). Keep this stub as the "
    "single entry point so the training loop can be added later without changing CLI."
)


# --------------------------------------------------------------------------- #
# Guarded coreai_opt imports
# --------------------------------------------------------------------------- #
def _require_coreai_opt():
    """Import and return ``coreai_opt`` or raise a clear ImportError.

    ``coreai_opt`` is optional for importing this module and for ``--list``;
    it is required only when constructing/quantizing configs. ``coreai_torch``
    is not imported here (only available on macOS with the ``coreai`` extras).
    """
    try:
        import coreai_opt  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "coreai_opt is required for quantization recipes and compression, but "
            f"could not be imported ({type(exc).__name__}: {exc}). Install coreai-opt "
            "0.6.x (e.g. `pip install coreai-opt` in the project venv / macOS host) "
            "and re-run."
        ) from exc
    return coreai_opt


def _coreai_api() -> SimpleNamespace:
    """Return the coreai_opt classes we use, tolerating minor API layout changes."""
    opt = _require_coreai_opt()
    try:
        import importlib

        quant = importlib.import_module("coreai_opt.quantization")
        cfg_mod = importlib.import_module("coreai_opt.quantization.config")
        spec_mod = importlib.import_module("coreai_opt.quantization.spec")
        common = importlib.import_module("coreai_opt.common")
    except Exception as exc:  # pragma: no cover
        raise ImportError(f"coreai_opt is installed but its quantization API is incomplete: {exc}") from exc
    Quantizer = getattr(quant, "Quantizer", None) or getattr(opt, "Quantizer", None)
    QuantizerConfig = getattr(quant, "QuantizerConfig", None) or getattr(cfg_mod, "QuantizerConfig", None)
    if Quantizer is None or QuantizerConfig is None:
        raise ImportError("coreai_opt.quantization must expose Quantizer and QuantizerConfig")
    ExportBackend = getattr(opt, "ExportBackend", None) or getattr(common, "ExportBackend", None)
    return SimpleNamespace(
        opt=opt,
        Quantizer=Quantizer,
        QuantizerConfig=QuantizerConfig,
        QuantizationSpec=getattr(spec_mod, "QuantizationSpec", None) or getattr(quant, "QuantizationSpec", None),
        ModuleQuantizerConfig=getattr(cfg_mod, "ModuleQuantizerConfig", None) or getattr(quant, "ModuleQuantizerConfig", None),
        ExecutionMode=getattr(cfg_mod, "ExecutionMode", None) or getattr(quant, "ExecutionMode", None),
        PerBlockGranularity=getattr(spec_mod, "PerBlockGranularity", None),
        PerChannelGranularity=getattr(spec_mod, "PerChannelGranularity", None),
        ExportBackend=ExportBackend,
    )


def _import_yaml():
    try:
        import yaml
    except Exception as exc:  # pragma: no cover
        raise ImportError("PyYAML is required to read recipe YAML files (pip install pyyaml)") from exc
    return yaml


# --------------------------------------------------------------------------- #
# Recipe registry / YAML helpers
# --------------------------------------------------------------------------- #
def list_recipes() -> list[dict[str, Any]]:
    """Return metadata dicts for all registered recipes (deterministic order)."""
    out = []
    for name in RECIPE_NAMES:
        meta = dict(RECIPES[name])
        meta["yaml_path"] = str(CONFIG_DIR / meta["yaml"])
        out.append(meta)
    return out


def get_recipe_yaml(name: str) -> str:
    """Return the raw YAML text of recipe ``name``."""
    if name not in RECIPES:
        raise KeyError(f"unknown recipe {name!r}; available: {', '.join(RECIPE_NAMES)}")
    path = CONFIG_DIR / RECIPES[name]["yaml"]
    return path.read_text(encoding="utf-8")


def _load_recipe_config_dict(name: str) -> dict[str, Any]:
    yaml = _import_yaml()
    data = yaml.safe_load(get_recipe_yaml(name))
    if not isinstance(data, dict) or "quantization_config" not in data:
        raise ValueError(f"recipe YAML {RECIPES[name]['yaml']} must contain a 'quantization_config' mapping")
    return data


def _small_weight_skipped_modules(model: nn.Module, threshold: int) -> list[str]:
    """Leaf Linear/Conv module names whose weight numel is below ``threshold``."""
    skipped: list[str] = []
    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        weight = getattr(mod, "weight", None)
        if isinstance(mod, (nn.Linear, nn.modules.conv._ConvNd)) and isinstance(weight, torch.Tensor):
            if weight.numel() < threshold:
                skipped.append(mod_name)
    return skipped


def get_recipe_config(
    name: str,
    model: nn.Module | None = None,
    execution_mode: str | None = None,
):
    """Build the ``coreai_opt.QuantizerConfig`` for ``name``.

    The YAML in ``configs/`` is parsed through
    ``coreai_opt.QuantizerConfig.from_yaml`` (via ``from_dict`` after optional
    model-specific augmentation). Passing ``model`` enables the q1 small-weight
    threshold: leaf Linear/Conv modules with fewer elements than
    ``RECIPES["q1_w8"]["small_weight_numel_threshold"]`` (4096) get an explicit
    disabled ``module_name_configs`` entry. ``execution_mode`` may be
    ``"graph"`` or ``"eager"`` to override the YAML default.
    """
    if name not in RECIPES:
        raise KeyError(f"unknown recipe {name!r}; available: {', '.join(RECIPE_NAMES)}")
    api = _coreai_api()
    config_dict = copy.deepcopy(_load_recipe_config_dict(name)["quantization_config"])

    if execution_mode is not None:
        config_dict["execution_mode"] = str(getattr(execution_mode, "value", execution_mode))

    threshold = RECIPES[name].get("small_weight_numel_threshold")
    if model is not None and threshold:
        name_cfgs = config_dict.get("module_name_configs") or {}
        for mod_name in _small_weight_skipped_modules(model, int(threshold)):
            # Disabled module config (None normalizes to "compress nothing").
            name_cfgs[re.escape(mod_name)] = None
        config_dict["module_name_configs"] = name_cfgs

    return api.QuantizerConfig.from_dict({"quantization_config": config_dict})


def dump_recipe_yaml(name: str, path: str | Path, model: nn.Module | None = None) -> Path:
    """Write a coreai_opt-parseable YAML recipe to ``path``.

    With ``model`` provided, q1_w8 includes model-specific small-weight disable
    entries; other recipes copy the curated YAML (preserving comments).
    """
    if name not in RECIPES:
        raise KeyError(f"unknown recipe {name!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if name == "q1_w8" and model is not None:
        yaml = _import_yaml()
        config_dict = copy.deepcopy(_load_recipe_config_dict(name)["quantization_config"])
        threshold = int(RECIPES[name]["small_weight_numel_threshold"])
        name_cfgs = dict(config_dict.get("module_name_configs") or {})
        skipped = _small_weight_skipped_modules(model, threshold)
        for mod_name in skipped:
            name_cfgs[re.escape(mod_name)] = None
        config_dict["module_name_configs"] = name_cfgs
        header = (
            f"# {name}: generated by tools/lingbot_iphone/compress_coreai.py\n"
            f"# model-specific small_weight_numel_threshold={threshold}; "
            f"{len(skipped)} small module(s) disabled.\n"
        )
        text = header + yaml.safe_dump({"quantization_config": config_dict}, sort_keys=False)
    else:
        text = get_recipe_yaml(name)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# bits-per-weight / size inspection
# --------------------------------------------------------------------------- #
def bits_per_weight_report(model: nn.Module) -> dict[str, Any]:
    """Measure (or estimate) bits-per-weight for a PyTorch model.

    Uses ``coreai_opt.inspection.bits_per_weight`` when available and tolerates
    API differences (dataclass with ``.bpw`` in 0.6.0, dict, or bare float).
    ``bits_per_weight`` only accepts plain / prepared models, not finalized
    graph modules; call this on the prepared model before ``finalize()``. If
    coreai_opt is missing or the call fails, an analytic fallback based on
    parameter dtype/element_size is returned with ``available=False``.
    """
    total_params = int(sum(p.numel() for p in model.parameters()))
    info: dict[str, Any] = {
        "available": False,
        "bpw": None,
        "total_bits": None,
        "total_weights": total_params,
        "per_module_map": {},
        "source": None,
        "method": None,
        "error": None,
        "parameter_count": total_params,
    }
    try:
        _require_coreai_opt()
        from coreai_opt import inspection as _inspection

        fn = getattr(_inspection, "bits_per_weight", None)
        if fn is None:  # pragma: no cover - older/newer layout fallback
            from coreai_opt.inspection.bits_per_weight import bits_per_weight as fn  # type: ignore
        raw = fn(model)
        per_module: dict[str, float] = {}
        if hasattr(raw, "bpw"):
            bpw = float(raw.bpw)
            total_bits = int(getattr(raw, "total_bits", round(bpw * total_params)))
            total_weights = int(getattr(raw, "total_weights", total_params))
            per_module = {str(k): float(v) for k, v in dict(getattr(raw, "per_module_map", {}) or {}).items()}
        elif isinstance(raw, dict):
            bpw = float(raw.get("bpw"))
            total_weights = int(raw.get("total_weights", total_params))
            total_bits = int(raw.get("total_bits", round(bpw * total_weights)))
            per_module = {str(k): float(v) for k, v in dict(raw.get("per_module_map", {}) or {}).items()}
        elif isinstance(raw, (int, float)):
            bpw = float(raw)
            total_weights = total_params
            total_bits = int(round(bpw * total_weights))
        else:
            raise TypeError(f"unexpected bits_per_weight return type {type(raw).__name__}")
        size_bytes = int(math.ceil(total_bits / 8.0)) if total_bits is not None else None
        info.update(
            available=True,
            bpw=bpw,
            total_bits=total_bits,
            total_weights=total_weights,
            per_module_map=per_module,
            source="coreai_opt.inspection.bits_per_weight",
            method="coreai_opt",
            size_bytes=size_bytes,
            estimated_size_bytes=size_bytes,
            parameter_count=total_weights,
        )
        return info
    except Exception as exc:  # coreai_opt missing or unsupported model type
        info["error"] = f"{type(exc).__name__}: {exc}"

    # Analytic fallback: count parameter storage bits at their current dtype.
    total_bits = 0
    total_weights = 0
    per_bits: dict[str, int] = {}
    per_weights: dict[str, int] = {}
    for pname, p in model.named_parameters():
        bits = int(p.numel() * p.element_size() * 8)
        total_bits += bits
        total_weights += int(p.numel())
        owner = pname.rsplit(".", 1)[0] if "." in pname else ""
        per_bits[owner] = per_bits.get(owner, 0) + bits
        per_weights[owner] = per_weights.get(owner, 0) + int(p.numel())
    bpw = (total_bits / total_weights) if total_weights else 0.0
    info.update(
        available=False,
        bpw=bpw,
        total_bits=total_bits,
        total_weights=total_weights,
        per_module_map={k: v / per_weights[k] for k, v in per_bits.items() if per_weights.get(k)},
        source="analytic_fallback_parameter_element_size",
        method="analytic_fallback",
        size_bytes=int(math.ceil(total_bits / 8.0)),
        estimated_size_bytes=int(math.ceil(total_bits / 8.0)),
        parameter_count=total_weights,
    )
    return info


# --------------------------------------------------------------------------- #
# Tiny LingBot-like model for smoke tests (no weights needed)
# --------------------------------------------------------------------------- #
class _TinyBlock(nn.Module):
    """Small transformer-like block: attention qkv/proj + MLP + LayerNorms."""

    def __init__(self, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, 3 * dim)
        self.attn.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, hidden)
        self.mlp.fc2 = nn.Linear(hidden, dim)
        self._dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.attn.qkv(self.norm1(x)).chunk(3, dim=-1)
        attn = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self._dim), dim=-1) @ v
        x = x + self.attn.proj(attn)
        x = x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x


class TinyLingBotLike(nn.Module):
    """Tiny LingBot-shaped model mirroring the plan's module naming.

    * ``patch_embed``: Conv2d(3 -> 64, k=4, s=4) (FP16-sensitive in q3)
    * ``encoder.blocks.{0,1,2,3,23}``: first/last blocks are INT8 in q3,
      middle blocks are bulk INT4 (real model has 24 blocks; tiny keeps 0, 1,
      2, 3 and the last index 23 so first/last pattern matching is exercised)
    * ``encoder.norm``: LayerNorm (kept full precision)
    * ``frame_blocks.{0,1}`` and ``global_blocks.{0,1}``: bulk INT4 blocks
    * ``camera_head.trunk.final_proj`` / ``camera_head.final_proj``: INT8 in q3
    * ``depth_head.proj`` / ``depth_head.output_conv`` / ``depth_head.final_proj``:
      INT8 in q3; output_conv has 64 input channels (divisible by 32) so
      per-block32 quantization is actually exercised on a Conv2d.
    """

    def __init__(self, dim: int = 64, hidden: int = 128):
        super().__init__()
        self.dim = dim
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleDict({k: _TinyBlock(dim, hidden) for k in ("0", "1", "2", "3", "23")})
        self.encoder.norm = nn.LayerNorm(dim)
        self.frame_blocks = nn.ModuleDict({"0": _TinyBlock(dim, hidden), "1": _TinyBlock(dim, hidden)})
        self.global_blocks = nn.ModuleDict({"0": _TinyBlock(dim, hidden), "1": _TinyBlock(dim, hidden)})
        self.camera_head = nn.Module()
        self.camera_head.trunk = nn.Module()
        self.camera_head.trunk.final_proj = nn.Linear(dim, dim)
        self.camera_head.final_proj = nn.Linear(dim, 9)
        self.depth_head = nn.Module()
        self.depth_head.proj = nn.Linear(dim, dim)
        self.depth_head.output_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.depth_head.final_proj = nn.Linear(dim * 4 * 4, 2)

    def forward(self, images: torch.Tensor):
        # images: [B, 3, 16, 16] -> [B, 64, 4, 4] -> tokens [B, 16, 64]
        h = self.patch_embed(images)
        b, d, gh, gw = h.shape
        tokens = h.flatten(2).transpose(1, 2)
        for key in ("0", "1", "2", "3", "23"):
            tokens = self.encoder.blocks[key](tokens)
        tokens = self.encoder.norm(tokens)
        for key in ("0", "1"):
            tokens = self.frame_blocks[key](tokens)
        for key in ("0", "1"):
            tokens = self.global_blocks[key](tokens)
        cam = tokens.mean(dim=1)
        pose = self.camera_head.final_proj(F.relu(self.camera_head.trunk.final_proj(cam)))
        depth = self.depth_head.proj(tokens).transpose(1, 2).reshape(b, d, gh, gw)
        depth = self.depth_head.output_conv(depth).flatten(1)
        depth = self.depth_head.final_proj(depth)
        return pose, depth


def build_tiny_model(seed: int = 0) -> TinyLingBotLike:
    """Deterministically construct the tiny smoke-test model."""
    torch.manual_seed(int(seed))
    model = TinyLingBotLike().eval()
    return model


def make_tiny_example_inputs(batch_size: int = 2, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """Deterministic tiny example inputs: images [B, 3, 16, 16] float32."""
    g = torch.Generator().manual_seed(int(seed))
    return (torch.randn(batch_size, 3, 16, 16, generator=g),)


# Backwards-friendly alias
TinyModel = TinyLingBotLike


# --------------------------------------------------------------------------- #
# Input / batch normalization helpers
# --------------------------------------------------------------------------- #
def normalize_example_inputs(example_inputs: Any) -> tuple[Any, ...]:
    """Normalize example inputs to a tuple of positional args for torch.export."""
    if isinstance(example_inputs, torch.Tensor):
        return (example_inputs,)
    if isinstance(example_inputs, dict):
        return (example_inputs,)
    if isinstance(example_inputs, tuple):
        return example_inputs
    if isinstance(example_inputs, list):
        return tuple(example_inputs)
    return (example_inputs,)


def normalize_calibration_batches(calibration_batches: Any) -> list[Any]:
    """Normalize calibration data into a list of batches.

    A batch may be a Tensor (single positional arg), a tuple/list of positional
    args, or a dict of keyword args. A bare Tensor/dict is treated as one batch;
    a bare tuple is treated as one batch of positional args; a list is treated
    as a sequence of batches.
    """
    if calibration_batches is None:
        return []
    if isinstance(calibration_batches, (torch.Tensor, dict)):
        return [calibration_batches]
    if isinstance(calibration_batches, tuple):
        return [calibration_batches]
    if isinstance(calibration_batches, list):
        return calibration_batches
    # generic iterable / generator
    return list(calibration_batches)


def _call_model(model: nn.Module, batch: Any):
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def _cast_inputs_to_dtype(batch: Any, dtype: torch.dtype) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(dtype=dtype) if batch.is_floating_point() else batch
    if isinstance(batch, tuple):
        return tuple(_cast_inputs_to_dtype(x, dtype) for x in batch)
    if isinstance(batch, list):
        return [_cast_inputs_to_dtype(x, dtype) for x in batch]
    if isinstance(batch, dict):
        return {k: _cast_inputs_to_dtype(v, dtype) for k, v in batch.items()}
    return batch


def _iter_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _iter_tensors(x)
    elif isinstance(obj, dict):
        for key in sorted(obj.keys(), key=str):
            yield from _iter_tensors(obj[key])


def _outputs_finite(outputs: Any) -> bool:
    tensors = list(_iter_tensors(outputs))
    if not tensors:
        return True
    return all(bool(torch.isfinite(t).all().item()) for t in tensors if t.is_floating_point())


def _model_forward_dtype(model: nn.Module, default: torch.dtype = torch.float32) -> torch.dtype:
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return default


# --------------------------------------------------------------------------- #
# Compression workflow
# --------------------------------------------------------------------------- #
def qat_not_implemented(*args: Any, **kwargs: Any):
    """Documented stub: QAT (plan section 5.3 Q6) is intentionally not implemented."""
    raise NotImplementedError(QAT_NOT_IMPLEMENTED_MESSAGE)


def _run_compression(
    model: nn.Module,
    recipe: str,
    example_inputs: Any,
    *,
    calibration_batches: Any = None,
    config: Any = None,
    execution_mode: str | None = None,
    cast_fp16: bool = True,
    strict_coreai: bool = False,
    allow_torch_fallback: bool = True,
    module_kind: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    if recipe not in RECIPES:
        raise KeyError(f"unknown recipe {recipe!r}; available: {', '.join(RECIPE_NAMES)}")
    meta = RECIPES[recipe]
    example_inputs = normalize_example_inputs(example_inputs)
    work = copy.deepcopy(model)
    work.eval()
    parameter_count = int(sum(p.numel() for p in work.parameters()))

    report: dict[str, Any] = {
        "recipe": recipe,
        "recipe_description": meta["description"],
        "module_kind": module_kind or "custom",
        "yaml": meta["yaml"],
        "model_class": type(model).__name__,
        "parameter_count": parameter_count,
        "execution_mode": execution_mode or "graph",
        "status": "not_started",
        "finalized_backend": None,
        "backend_requested": None,
        "coreai_finalize_error": None,
        "torch_fallback_error": None,
        "calibration_samples": 0,
        "calibration_requested": calibration_batches is not None,
        "bpw": None,
        "bits_per_weight": None,
        "bpw_method": None,
        "bpw_source": None,
        "estimated_size_bytes": None,
        "estimated_size_gb": None,
        "bpw_info": None,
        "qat": meta.get("qat", "not_implemented"),
        "notes": [],
        "forward_ok": None,
        "forward_finite": None,
        "forward_error": None,
    }

    if recipe == "q0_fp16":
        if cast_fp16:
            work = work.to(dtype=torch.float16)
            report["status"] = "ok_fp16_cast"
            report["finalized_backend"] = "fp16_cast"
            report["backend_requested"] = "none"
            report["notes"].append(
                "Cast model parameters/buffers to float16 (nn.Module path). For an "
                "ExportedProgram use coreai_opt.casting.cast_to_16_bit_precision(ep)."
            )
        else:
            report["status"] = "ok_no_compression"
            report["finalized_backend"] = "none"
            report["backend_requested"] = "none"
        final_model: nn.Module = work
        bpw_info = bits_per_weight_report(final_model)
        report["bpw_info"] = bpw_info
        report["bpw"] = bpw_info["bpw"]
        report["bits_per_weight"] = bpw_info["bpw"]
        report["bpw_method"] = bpw_info["method"]
        report["bpw_source"] = bpw_info["source"]
        if bpw_info.get("size_bytes") is not None:
            report["estimated_size_bytes"] = bpw_info["size_bytes"]
            report["estimated_size_gb"] = bpw_info["size_bytes"] / (1024**3)
        _forward_check(final_model, example_inputs, report)
        return final_model, report

    api = _coreai_api()
    cfg = config if config is not None else get_recipe_config(recipe, model=work, execution_mode=execution_mode)
    if execution_mode is not None:
        report["execution_mode"] = str(getattr(execution_mode, "value", execution_mode))
    else:
        report["execution_mode"] = str(getattr(getattr(cfg, "execution_mode", None), "value", getattr(cfg, "execution_mode", "graph")))

    quantizer = api.Quantizer(work, cfg)
    prepared = quantizer.prepare(example_inputs)
    report["status"] = "prepared"
    report["prepared_model_type"] = type(prepared).__name__

    # Effective bpw must be measured while the model is in prepared (fake-quant)
    # form; finalized graph models fold weights to dense and bits_per_weight
    # rejects them (NotImplementedError in coreai_opt 0.6.0).
    bpw_info = bits_per_weight_report(prepared)
    report["bpw_info"] = bpw_info
    report["bpw"] = bpw_info["bpw"]
    report["bits_per_weight"] = bpw_info["bpw"]
    report["bpw_method"] = bpw_info["method"]
    report["bpw_source"] = bpw_info["source"]
    if bpw_info.get("size_bytes") is not None:
        report["estimated_size_bytes"] = bpw_info["size_bytes"]
        report["estimated_size_gb"] = bpw_info["size_bytes"] / (1024**3)

    # Optional calibration pass (weight-only recipes are already valid after
    # prepare(); activation quantization added later to q3 needs this loop).
    batches = normalize_calibration_batches(calibration_batches)
    if batches:
        calibrated = 0
        with torch.no_grad():
            with quantizer.calibration_mode():
                for batch in batches:
                    _call_model(prepared, batch)
                    calibrated += 1
        report["calibration_samples"] = calibrated
        report["notes"].append(f"Ran calibration_mode() on {calibrated} batch(es).")

    # Finalize: prefer Core AI backend; record and fall back when extension missing.
    report["backend_requested"] = "coreai"
    finalized: nn.Module | None = None
    try:
        finalized = quantizer.finalize(backend=api.ExportBackend.CoreAI)
        report["finalized_backend"] = "coreai"
        report["status"] = "ok"
    except Exception as exc:
        report["coreai_finalize_error"] = f"{type(exc).__name__}: {exc}"
        if strict_coreai:
            raise
        if allow_torch_fallback:
            try:
                finalized = quantizer.finalize(backend=api.ExportBackend.Torch)
                report["finalized_backend"] = "torch"
                report["status"] = "ok_torch_fallback"
                report["notes"].append(
                    "coreai_opt CoreAI backend unavailable (missing coreai/coreai_torch "
                    "extras); finalized with ExportBackend.Torch for local evaluation. "
                    "Re-run finalize(backend=ExportBackend.CoreAI) on macOS before export."
                )
            except Exception as exc2:
                report["torch_fallback_error"] = f"{type(exc2).__name__}: {exc2}"
        if finalized is None:
            finalized = prepared
            report["finalized_backend"] = "prepared_fake_quant_only"
            report["status"] = "prepared_only"
            report["notes"].append("Finalize failed for all backends; returning prepared model.")

    report["finalized_model_type"] = type(finalized).__name__
    _forward_check(finalized, example_inputs, report)
    return finalized, report


def _forward_check(model: nn.Module, example_inputs: tuple[Any, ...], report: dict[str, Any]) -> None:
    model.eval()
    dtype = _model_forward_dtype(model)
    inputs = tuple(_cast_inputs_to_dtype(x, dtype) for x in example_inputs)
    try:
        with torch.no_grad():
            outputs = _call_model(model, inputs)
        report["forward_ok"] = True
        report["forward_finite"] = _outputs_finite(outputs)
    except Exception as exc:
        report["forward_ok"] = False
        report["forward_finite"] = False
        report["forward_error"] = f"{type(exc).__name__}: {exc}"


def compress_module(
    model: nn.Module,
    recipe: str,
    example_inputs: Any,
    *,
    calibration_batches: Any = None,
    **kwargs: Any,
) -> nn.Module:
    """Compress/finalize ``model`` with the named coreai_opt recipe.

    Returns the finalized model (Core AI backend when available, otherwise
    Torch backend or the prepared fake-quant model). Raises ImportError with
    instructions if coreai_opt is not installed. For q0_fp16 returns a float16
    cast copy (no Quantizer). See ``finalize_for_coreai`` for the report variant.
    """
    finalized, _report = _run_compression(
        model, recipe, example_inputs, calibration_batches=calibration_batches, **kwargs
    )
    return finalized


def finalize_for_coreai(
    model: nn.Module,
    recipe: str,
    example_inputs: Any,
    calibration_batches: Any = None,
    **kwargs: Any,
) -> tuple[nn.Module, dict[str, Any]]:
    """Prepare/finalize ``model`` with coreai_opt and return ``(model, report)``.

    Pipeline: ``get_recipe_config`` -> ``Quantizer(model, config).prepare`` ->
    optional ``calibration_mode()`` loop -> ``finalize(backend=CoreAI)``.
    If the Core AI finalize extension (``coreai`` / ``coreai_torch``) is not
    installed, the exception is recorded under ``coreai_finalize_error`` and the
    model is finalized with ``ExportBackend.Torch`` (unless ``strict_coreai=True``
    or ``allow_torch_fallback=False``).

    Next steps (on a macOS host with coreai-torch): call
    ``torch.export.export(model, example_inputs)``, run
    ``.run_decompositions(coreai_torch.get_decomp_table())``, convert with
    ``coreai_torch.TorchConverter.add_exported_program(...).to_coreai()``, and
    save each chunk with ``AIProgram.save_asset("<name>.aimodel")`` via
    ``tools/lingbot_iphone/export_coreai.py`` (use
    ``export_coreai.export_all(weights_dir=..., out_dir=..., precision=...)`` or
    ``python -m tools.lingbot_iphone.export_coreai --help``). Optionally apply
    ``coreai_opt.casting.cast_to_16_bit_precision(exported_program)`` after
    finalize to cast remaining FP32 ops/IO, then validate with
    ``python -m tools.lingbot_iphone.eval_parity`` per plan section 5.4.
    """
    return _run_compression(model, recipe, example_inputs, calibration_batches=calibration_batches, **kwargs)


# --------------------------------------------------------------------------- #
# Lazy LingBot loader (only used by --module lingbot; needs weights)
# --------------------------------------------------------------------------- #
def _extract_nn_module(obj: Any, depth: int = 0) -> nn.Module | None:
    if obj is None or depth > 3:
        return None
    if isinstance(obj, nn.Module):
        return obj
    for attr in ("model", "module", "net", "torch_model", "_model", "wrapper", "native_model"):
        if hasattr(obj, attr):
            found = _extract_nn_module(getattr(obj, attr), depth + 1)
            if found is not None:
                return found
    return None


def _call_with_supported_kwargs(fn, **candidates):
    import inspect

    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        kwargs = {}
        for key, value in candidates.items():
            if key in params:
                kwargs[key] = value
        return fn(**kwargs)
    except (TypeError, ValueError):
        return fn(**candidates)


def load_lingbot_model(weights_dir: str | Path | None = None, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Lazily load the real LingBot PyTorch reference model (requires weights)."""
    wd = Path(weights_dir) if weights_dir is not None else C.WEIGHTS_DIR
    weight_files = [wd / "model.safetensors", wd / "model_weights.pt", wd / "model.pt"]
    if not wd.is_dir() or not any(p.is_file() for p in weight_files):
        raise FileNotFoundError(
            f"LingBot-Map 2.0 weights not found in {wd}. Download them with "
            "`python -m tools.lingbot_iphone.fetch_weights` or set LINGBOT_WEIGHTS_DIR "
            "to a directory containing config.json + model.safetensors. "
            "Use --module tiny to smoke-test recipes without weights."
        )
    errors: list[str] = []
    # 1) reference.py: load_native_model / LingBotReference internals
    try:
        from tools.lingbot_iphone import reference as ref  # type: ignore
    except Exception as exc:
        ref = None
        errors.append(f"reference.py import failed: {type(exc).__name__}: {exc}")
    if ref is not None:
        loader = getattr(ref, "load_native_model", None)
        if callable(loader):
            try:
                obj = _call_with_supported_kwargs(loader, weights_dir=str(wd), checkpoint_dir=str(wd), device=device)
                model = _extract_nn_module(obj)
                if model is not None:
                    return model.to(device).eval(), {"source": "reference.load_native_model", "weights_dir": str(wd)}
                errors.append("reference.load_native_model returned no nn.Module attribute")
            except Exception as exc:
                errors.append(f"reference.load_native_model failed: {type(exc).__name__}: {exc}")
        ref_cls = getattr(ref, "LingBotReference", None)
        if ref_cls is not None and hasattr(ref_cls, "from_weights"):
            try:
                obj = _call_with_supported_kwargs(ref_cls.from_weights, weights_dir=str(wd), device=device)
                model = _extract_nn_module(obj)
                if model is not None:
                    return model.to(device).eval(), {
                        "source": "reference.LingBotReference.from_weights",
                        "weights_dir": str(wd),
                    }
                errors.append("LingBotReference.from_weights returned no nn.Module attribute")
            except Exception as exc:
                errors.append(f"LingBotReference.from_weights failed: {type(exc).__name__}: {exc}")
    # 2) export_coreai.py build_export_modules
    try:
        from tools.lingbot_iphone import export_coreai as exporter  # type: ignore
    except Exception as exc:
        exporter = None
        errors.append(f"export_coreai.py import failed: {type(exc).__name__}: {exc}")
    if exporter is not None:
        builder = getattr(exporter, "build_export_modules", None)
        if callable(builder):
            try:
                obj = _call_with_supported_kwargs(builder, weights_dir=str(wd), device=device)
                model = _extract_nn_module(obj)
                if model is not None:
                    return model.to(device).eval(), {"source": "export_coreai.build_export_modules", "weights_dir": str(wd)}
                if isinstance(obj, dict):
                    errors.append(
                        "export_coreai.build_export_modules returned a dict of modules "
                        f"({', '.join(map(str, obj.keys()))}); compress each export module separately"
                    )
                    return _ModuleDictWrapper(obj).eval(), {
                        "source": "export_coreai.build_export_modules",
                        "weights_dir": str(wd),
                        "module_keys": list(map(str, obj.keys())),
                    }
                errors.append("export_coreai.build_export_modules returned no nn.Module")
            except Exception as exc:
                errors.append(f"export_coreai.build_export_modules failed: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "LingBot weights exist at "
        f"{wd}, but neither reference.py nor export_coreai.py could provide an nn.Module. "
        + ("Details: " + " | ".join(errors) if errors else "Make sure the Phase 1 reference/export "
           "modules are present.")
    )


class _ModuleDictWrapper(nn.Module):
    """Container for a dict of exported modules (no single forward; used for per-module ops)."""

    def __init__(self, modules: dict[str, nn.Module]):
        super().__init__()
        self.modules_map = nn.ModuleDict({str(k): v for k, v in modules.items()})

    def forward(self, *args, **kwargs):  # pragma: no cover - CLI needs a single callable
        raise RuntimeError(
            "LingBot export modules are a dict; run compress_coreai on each module "
            "(chunk) separately with its own example_inputs, or load the reference nn.Module."
        )


def load_model_for_cli(
    module_kind: str,
    *,
    seed: int = 0,
    device: str = "cpu",
    weights_dir: str | Path | None = None,
    width: int | None = None,
    height: int | None = None,
) -> tuple[nn.Module, tuple[Any, ...], dict[str, Any]]:
    """Load ``tiny`` or ``lingbot`` model + example inputs for the CLIs."""
    if module_kind == "tiny":
        model = build_tiny_model(seed=seed)
        return model, make_tiny_example_inputs(seed=seed), {"source": "tiny"}
    if module_kind == "lingbot":
        model, info = load_lingbot_model(weights_dir=weights_dir, device=device)
        width = int(width or C.CONFIGS["A"]["width"])
        height = int(height or C.CONFIGS["A"]["height"])
        C.validate_size(width, height)
        g = torch.Generator().manual_seed(int(seed))
        images = torch.rand(1, 3, height, width, generator=g)
        return model, (images,), info
    raise ValueError(f"unknown module kind {module_kind!r}; expected 'tiny' or 'lingbot'")


def make_calibration_batches(
    example_inputs: tuple[Any, ...], count: int, seed: int = 0
) -> list[tuple[torch.Tensor, ...]]:
    """Create ``count`` deterministic synthetic batches shaped like example_inputs."""
    batches: list[tuple[torch.Tensor, ...]] = []
    if count <= 0:
        return batches
    g = torch.Generator().manual_seed(int(seed) + 101)
    for _ in range(int(count)):
        args = []
        for t in example_inputs:
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                args.append(torch.rand(t.shape, generator=g, dtype=t.dtype) * 2.0 - 1.0)
            elif isinstance(t, torch.Tensor):
                args.append(t.clone())
            else:
                args.append(t)
        batches.append(tuple(args))
    return batches


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.lingbot_iphone.compress_coreai",
        description="Apply coreai-opt compression recipes (q0_fp16, q1_w8, q2_w4_per_block32, q2_mxfp4, q3_mixed).",
    )
    p.add_argument("--list", action="store_true", help="List recipes, YAML paths and coreai_opt availability.")
    p.add_argument("--recipe", choices=list(RECIPE_NAMES), help="Recipe name from configs/*.yaml.")
    p.add_argument("--module", choices=["tiny", "lingbot"], default="tiny", help="Model source (default: tiny).")
    p.add_argument("--apply", action="store_true", help="Run compression and emit a JSON report.")
    p.add_argument("--out", "--report", dest="out", default=None, help="Report JSON path (stdout if omitted).")
    p.add_argument("--yaml-out", dest="yaml_out", default=None, help="Write recipe YAML to this path.")
    p.add_argument("--execution-mode", choices=["graph", "eager"], default=None, help="Override YAML execution_mode.")
    p.add_argument("--calibration-images", type=int, default=0, help="Synthetic calibration batches for calibration_mode().")
    p.add_argument("--no-cast-fp16", action="store_true", help="q0_fp16 only: leave model FP32 (no cast).")
    p.add_argument("--strict-coreai", action="store_true", help="Fail if CoreAI finalize is unavailable (no Torch fallback).")
    p.add_argument("--qat", action="store_true", help="Show QAT stub status (not implemented in Phase 1).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=None, help="LingBot example input width (default Config A).")
    p.add_argument("--height", type=int, default=None, help="LingBot example input height (default Config A).")
    p.add_argument("--weights-dir", default=None, help="Override LINGBOT_WEIGHTS_DIR for --module lingbot.")
    return p


def _coreai_opt_version() -> str | None:
    try:
        import coreai_opt

        return str(getattr(coreai_opt, "__version__", "installed"))
    except Exception:
        return None


def _print_recipes() -> int:
    version = _coreai_opt_version()
    print(f"coreai_opt: {version if version else 'NOT INSTALLED (recipe construction requires coreai-opt 0.6.x)'}")
    for meta in list_recipes():
        print(
            f"{meta['name']:20s} yaml={meta['yaml']:26s} quantized={str(meta['quantized']):5s} "
            f"target_bpw={meta['target_effective_bpw']:<5} {meta['description']}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.qat:
        try:
            qat_not_implemented()
        except NotImplementedError as exc:
            print(f"QAT not implemented: {exc}")
            return 2

    if args.list:
        return _print_recipes()

    if not args.recipe:
        parser.error("--recipe is required unless --list or --qat is given")

    if not args.apply:
        try:
            config = get_recipe_config(args.recipe, execution_mode=args.execution_mode)
        except ImportError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(
            f"recipe={args.recipe} yaml={RECIPES[args.recipe]['yaml']} "
            f"description={RECIPES[args.recipe]['description']}"
        )
        print(f"QuantizerConfig constructed: {type(config).__name__} (execution_mode={getattr(config, 'execution_mode', None)})")
        if args.yaml_out:
            path = dump_recipe_yaml(args.recipe, args.yaml_out)
            print(f"wrote recipe YAML: {path}")
        return 0

    try:
        model, example_inputs, info = load_model_for_cli(
            args.module,
            seed=args.seed,
            weights_dir=args.weights_dir,
            width=args.width,
            height=args.height,
        )
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    calibration_batches = None
    if args.calibration_images and args.calibration_images > 0:
        calibration_batches = make_calibration_batches(example_inputs, args.calibration_images, seed=args.seed)

    try:
        finalized, report = _run_compression(
            model,
            args.recipe,
            example_inputs,
            calibration_batches=calibration_batches,
            execution_mode=args.execution_mode,
            cast_fp16=not args.no_cast_fp16,
            strict_coreai=args.strict_coreai,
            module_kind=args.module,
        )
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        failed = {
            "recipe": args.recipe,
            "module_kind": args.module,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "qat": "not_implemented",
        }
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(failed, indent=2), encoding="utf-8")
        print(f"error: compression failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report["model_info"] = info
    if args.yaml_out:
        try:
            path = dump_recipe_yaml(args.recipe, args.yaml_out, model=model)
            report["yaml_out"] = str(path)
        except Exception as exc:
            report["yaml_out_error"] = f"{type(exc).__name__}: {exc}"

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"recipe={report['recipe']} module={report['module_kind']} status={report['status']} "
            f"params={report['parameter_count']} bpw={report['bpw']} backend={report['finalized_backend']}"
        )
        print(f"wrote report: {out_path}")
    else:
        print(json.dumps(report, indent=2))
    return 0 if str(report.get("status", "")).startswith(("ok", "prepared")) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
