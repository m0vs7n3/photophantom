"""Per-module sensitivity ranking and mixed bit-allocation report.

Plan ``docs/IPHONE_LINGBOT2_PLAN.md`` section 5.3 Q3: rank modules by
sensitivity on calibration frames, keep sensitive modules at FP16/INT8 and put
bulk frame/global block linears at INT4 per-block32, targeting an effective
<= 5.5 bits per weight (bpw) over the whole model.

Public API
----------
``collect_module_stats(model, example_inputs=None)``
    Cheap weight statistics per leaf Linear/Conv module (dynamic range,
    kurtosis, outlier fraction). Does not need forward passes.

``analyze_sensitivity(model, calibration_inputs, recipes=("w8", "w4_per_block32"),
metric_fn=None, device="cpu", max_modules=None, quick=False, seed=0,
target_bpw=5.5)``
    Deterministic per-module sensitivity report:

    * normal mode: for each leaf Linear/Conv module, fake-quantize *only that
      module's weight* with pure-PyTorch symmetric per-channel INT8 and/or
      per-block32 INT4, run the calibration batches, measure relative output
      drift against the FP32 baseline, restore the weight, and continue. Works
      without coreai_opt installed.
    * ``quick=True``: analytical proxy only (weight dynamic range x heavy-tail
      kurtosis / outlier fraction), no forward passes; intended for the full
      1.157 B LingBot model or when calibration frames are unavailable.
    * ``max_modules`` caps the number of analyzed leaf modules (the largest
      weight matrices are chosen deterministically). Unanalyzed Linear/Conv
      weights are treated as bulk INT4 in the model-level bpw accounting.

    The report contains per-module ``name``, ``params``, ``numel``,
    ``bpw_estimate`` (storage bpw including scale overhead for the suggested
    dtype), ``sensitivity_score``, ``recipe_scores`` and ``suggested_dtype``,
    sorted by descending sensitivity, plus a ``summary`` with a greedy mixed
    allocation (bulk INT4, top-K sensitive INT8/FP16) whose estimated effective
    bpw is guaranteed <= ``target_bpw`` when the all-INT4 baseline fits.
    ``summary["meets_target"]`` records the check. A model-level
    ``coreai_opt.inspection.bits_per_weight`` report is embedded when available.

``write_mixed_yaml(report, path)``
    Emit a coreai_opt-compatible ``QuantizerConfig`` YAML skeleton: global INT4
    per-block32, norms/embeddings disabled, and ``module_name_configs`` entries
    keeping the suggested-FP16 modules disabled and suggested-INT8 modules at
    INT8 per-channel. Parse with ``coreai_opt.QuantizerConfig.from_yaml()``.

CLI
---
.. code-block:: bash

   python -m tools.lingbot_iphone.sensitivity --module tiny --calibration-images 4 \\
       --out /tmp/sensitivity_tiny.json --yaml-out /tmp/q3_mixed_generated.yaml
   python -m tools.lingbot_iphone.sensitivity --module lingbot --quick \\
       --out /tmp/sensitivity_lingbot.json --yaml-out /tmp/q3_mixed_generated.yaml

``--module tiny`` runs on Linux without weights; ``--module lingbot`` lazily
loads the reference model through ``compress_coreai.load_model_for_cli`` and
prints a clear error (exit 2) if weights/reference are unavailable.

Limitations / notes
-------------------
* Pure-PyTorch fake-quant is an approximation of coreai_opt's fake quantizers
  (symmetric INT8 per-channel max/127 and INT4 per-block32 max/7 on rows of the
  weight, padding to a multiple of 32 if needed). It is deterministic and cheap;
  final gates still require running ``eval_parity`` / quality metrics on the
  real compressed model.
* Weight scales in ``bpw_estimate`` follow coreai_opt's storage accounting:
  INT8 per-channel = 8 bits + one 32-bit scale per output channel; INT4
  per-block32 = 4 bits + one 32-bit scale per 32 weights; MXFP4 would be 4.25
  (not part of this allocator); FP16 = 16 bits. Non-Linear/Conv parameters
  (biases, norms, embeddings) and un-analyzed weights are accounted at 16 bits
  (FP16) in the effective-bpw summary.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # pragma: no cover
    from . import constants as C
except ImportError:  # pragma: no cover
    from tools.lingbot_iphone import constants as C

SENSITIVITY_SCHEMA_VERSION = 1
QUICK_PROXY_TAG = "quick_analytical_proxy"

_STYLE_FP16 = "fp16"
_STYLE_INT8 = "int8"
_STYLE_INT4 = "int4_per_block32"
_VALID_STYLES = (_STYLE_FP16, _STYLE_INT8, _STYLE_INT4)
_STYLE_BITS = {_STYLE_FP16: 16, _STYLE_INT8: 8, _STYLE_INT4: 4}


# --------------------------------------------------------------------------- #
# Pure-PyTorch fake quantization (deterministic, no coreai_opt dependency)
# --------------------------------------------------------------------------- #
def fake_quant_per_channel_int8(weight: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quant (max_abs / 127)."""
    w = weight.detach().float()
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(flat / scale[:, None]), -127.0, 127.0)
    return (q * scale[:, None]).reshape_as(w).to(dtype=weight.dtype)


def fake_quant_per_block32_int4(weight: torch.Tensor) -> torch.Tensor:
    """Symmetric INT4 fake quant with 32-element blocks over flattened input channels.

    For Linear weights ``[out, in]`` blocks cover 32 input channels per output
    channel; for Conv weights ``[out, in, kh, kw]`` each output channel row is
    flattened across ``in * kh * kw`` and padded to a multiple of 32 if needed
    (zero padding does not change block max-abs). Symmetric range [-7, 7]
    (max_abs / 7).
    """
    w = weight.detach().float()
    rows = w.reshape(w.shape[0], -1)
    n = rows.shape[1]
    pad = (32 - n % 32) % 32
    if pad:
        rows = F.pad(rows, (0, pad))
    blocks = rows.reshape(rows.shape[0], -1, 32)
    scale = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    q = torch.clamp(torch.round(blocks / scale), -7.0, 7.0)
    dq = (q * scale).reshape(rows.shape[0], -1)[:, :n]
    return dq.reshape_as(w).to(dtype=weight.dtype)


def fake_quant_mxfp4(weight: torch.Tensor) -> torch.Tensor:
    """Approximate MXFP4 fake quant: block32 E8M0 power-of-2 scale, E2M1 grid.

    Optional helper for experiments; the default recipes are ``w8`` and
    ``w4_per_block32``. E2M1 representable magnitudes are
    {0, 0.5, 1, 1.5, 2, 3, 4, 6}; block scale follows OCP MX:
    ``2 ** (floor(log2(max_abs)) - 2)`` so the largest value maps <= 6.
    """
    w = weight.detach().float()
    rows = w.reshape(w.shape[0], -1)
    n = rows.shape[1]
    pad = (32 - n % 32) % 32
    if pad:
        rows = F.pad(rows, (0, pad))
    blocks = rows.reshape(rows.shape[0], -1, 32)
    max_abs = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    exp = torch.floor(torch.log2(max_abs)) - 2.0
    scale = torch.pow(2.0, exp)
    x = blocks / scale
    sign = torch.sign(x)
    ax = x.abs()
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=ax.dtype)
    # nearest grid value
    idx = (ax.unsqueeze(-1) - grid).abs().argmin(dim=-1)
    quant = sign * grid[idx]
    dq = (quant * scale).reshape(rows.shape[0], -1)[:, :n]
    return dq.reshape_as(w).to(dtype=weight.dtype)


_FAKE_QUANT_FUNCS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "w8": fake_quant_per_channel_int8,
    "int8": fake_quant_per_channel_int8,
    "w8_per_channel": fake_quant_per_channel_int8,
    "per_channel_int8": fake_quant_per_channel_int8,
    "w4_per_block32": fake_quant_per_block32_int4,
    "w4": fake_quant_per_block32_int4,
    "int4": fake_quant_per_block32_int4,
    "int4_per_block32": fake_quant_per_block32_int4,
    "w4_per_block": fake_quant_per_block32_int4,
    "mxfp4": fake_quant_mxfp4,
    "fp4": fake_quant_mxfp4,
}


def _resolve_recipe(name_or_fn: Any) -> tuple[str, Callable[[torch.Tensor], torch.Tensor]]:
    if callable(name_or_fn):
        return getattr(name_or_fn, "__name__", "custom"), name_or_fn
    key = str(name_or_fn)
    fn = _FAKE_QUANT_FUNCS.get(key.lower())
    if fn is None:
        raise ValueError(
            f"unknown sensitivity recipe {key!r}; supported: {', '.join(sorted(_FAKE_QUANT_FUNCS))}"
        )
    return key, fn


# --------------------------------------------------------------------------- #
# Module discovery / batching helpers
# --------------------------------------------------------------------------- #
def _is_leaf_weight_module(mod: nn.Module) -> bool:
    return isinstance(mod, (nn.Linear, nn.modules.conv._ConvNd)) and isinstance(
        getattr(mod, "weight", None), torch.Tensor
    ) and mod.weight.numel() > 0


def _candidate_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    out: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if not name:
            continue
        if _is_leaf_weight_module(mod):
            out.append((name, mod))
    return out


def _normalize_batch(batch: Any) -> Any:
    if isinstance(batch, torch.Tensor):
        return (batch,)
    if isinstance(batch, dict):
        return batch
    if isinstance(batch, (tuple, list)):
        return tuple(batch)
    return (batch,)


def _normalize_calibration_inputs(calibration_inputs: Any) -> list[Any]:
    if calibration_inputs is None:
        return []
    if isinstance(calibration_inputs, torch.Tensor):
        return [_normalize_batch(calibration_inputs)]
    if isinstance(calibration_inputs, dict):
        return [calibration_inputs]
    if isinstance(calibration_inputs, tuple):
        if all(isinstance(x, torch.Tensor) for x in calibration_inputs):
            return [tuple(calibration_inputs)]
        return [_normalize_batch(x) for x in calibration_inputs]
    if isinstance(calibration_inputs, list):
        return [_normalize_batch(x) for x in calibration_inputs]
    return [_normalize_batch(x) for x in list(calibration_inputs)]


def _move_batch(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    if isinstance(batch, tuple):
        return tuple(x.to(device) if isinstance(x, torch.Tensor) else x for x in batch)
    if isinstance(batch, list):
        return [x.to(device) if isinstance(x, torch.Tensor) else x for x in batch]
    return batch


def _forward_batch(model: nn.Module, batch: Any) -> Any:
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def _flatten_outputs(obj: Any) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, (tuple, list)):
        out: list[torch.Tensor] = []
        for x in obj:
            out.extend(_flatten_outputs(x))
        return out
    if isinstance(obj, dict):
        out = []
        for key in sorted(obj.keys(), key=str):
            out.extend(_flatten_outputs(obj[key]))
        return out
    return []


def _tensor_lists_sq_norm(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    total = torch.zeros((), dtype=torch.float64)
    for t in tensors:
        if t.is_floating_point():
            total = total + t.detach().double().pow(2).sum()
        else:
            total = total + t.detach().double().pow(2).sum()
    return total


def _relative_l2_drift(base_tensors: Sequence[torch.Tensor], pert_tensors: Sequence[torch.Tensor], base_sq: torch.Tensor) -> float:
    if len(base_tensors) != len(pert_tensors):
        raise ValueError("perturbed output structure differs from baseline")
    diff_sq = torch.zeros((), dtype=torch.float64)
    for b, p in zip(base_tensors, pert_tensors):
        if b.shape != p.shape:
            raise ValueError(f"perturbed output shape {tuple(p.shape)} != baseline {tuple(b.shape)}")
        diff_sq = diff_sq + (p.detach().double() - b.detach().double()).pow(2).sum()
    if float(base_sq) <= 1e-24:
        return float(torch.sqrt(diff_sq).item())
    return float(torch.sqrt(diff_sq / base_sq).item())


# --------------------------------------------------------------------------- #
# Statistics / quick proxy
# --------------------------------------------------------------------------- #
def _weight_stats(weight: torch.Tensor) -> dict[str, float]:
    w = weight.detach().float().reshape(-1)
    n = max(int(w.numel()), 1)
    mean = w.mean()
    std = w.std(unbiased=False).clamp_min(1e-12)
    abs_w = w.abs()
    mean_abs = abs_w.mean().clamp_min(1e-12)
    max_abs = abs_w.max()
    centered = w - mean
    kurt = ((centered.pow(4)).mean() / std.pow(4)).item()
    outlier_fraction = float((abs_w > (mean_abs * 8.0)).float().mean().item())
    return {
        "mean_abs": float(mean_abs.item()),
        "max_abs": float(max_abs.item()),
        "std": float(std.item()),
        "kurtosis": float(kurt),
        "dynamic_range": float((max_abs / mean_abs).item()),
        "outlier_fraction": outlier_fraction,
        "numel": n,
    }


def _quick_proxy_scores(stats: dict[str, float]) -> dict[str, float]:
    """Analytical proxy: higher dynamic range / heavy tails => more sensitive."""
    dr = max(stats["dynamic_range"], 1.0)
    excess_kurt = max(stats["kurtosis"] - 3.0, 0.0)
    outlier = max(stats["outlier_fraction"], 0.0)
    w8 = dr
    w4 = dr * (1.0 + math.log1p(excess_kurt)) * (1.0 + 5.0 * outlier)
    mxfp4 = dr * (1.0 + 0.5 * math.log1p(excess_kurt)) * (1.0 + 3.0 * outlier)
    return {
        "w8": float(w8),
        "w4_per_block32": float(w4),
        "mxfp4": float(mxfp4),
    }


def collect_module_stats(model: nn.Module, example_inputs: Any = None) -> dict[str, Any]:
    """Collect cheap per-module weight statistics for leaf Linear/Conv modules.

    ``example_inputs`` is accepted for API symmetry / future activation stats
    and is unused in this pure-weight implementation. Returns a dict keyed by
    module name with weight stats plus ``module_type`` and ``params``.
    """
    modules: dict[str, Any] = {}
    for name, mod in _candidate_modules(model):
        w = mod.weight.detach()
        stats = _weight_stats(w)
        stats.update(
            {
                "name": name,
                "module_type": type(mod).__name__,
                "params": int(sum(p.numel() for p in mod.parameters())),
                "shape": [int(s) for s in w.shape],
            }
        )
        modules[name] = stats
    return {
        "module_count": len(modules),
        "total_parameters": int(sum(p.numel() for p in model.parameters())),
        "modules": modules,
    }


# --------------------------------------------------------------------------- #
# Bit accounting / mixed allocation
# --------------------------------------------------------------------------- #
def _style_bits(weight_shape: Sequence[int], numel: int, style: str) -> int:
    """Storage bits estimate for a weight tensor in a quantization style.

    Mirrors coreai_opt.inspection.bits_per_weight accounting:
    INT8 per-channel: 8 bits/weight + one 32-bit scale per output channel;
    INT4 per-block32: 4 bits/weight + one 32-bit scale per 32-weight block;
    FP16: 16 bits/weight.
    """
    if numel <= 0:
        return 0
    out_ch = int(weight_shape[0]) if weight_shape else 1
    if style == _STYLE_FP16:
        return int(numel * 16)
    if style == _STYLE_INT8:
        return int(numel * 8 + out_ch * 32)
    if style == _STYLE_INT4:
        num_blocks = int(math.ceil(numel / 32.0))
        return int(numel * 4 + num_blocks * 32)
    raise ValueError(f"unknown style {style!r}")


def _bulk_int4_bits(numel: int) -> int:
    if numel <= 0:
        return 0
    return int(numel * 4 + int(math.ceil(numel / 32.0)) * 32)


def _allocate_mixed(
    entries: list[dict[str, Any]],
    *,
    total_params: int,
    all_bulk_weight_numel: int,
    target_bpw: float,
    top_fp16_frac: float,
    top_int8_frac: float,
) -> dict[str, Any]:
    """Greedy mixed bit allocation: bulk INT4, top-K sensitive INT8/FP16."""
    analyzed_numel = sum(int(e["numel"]) for e in entries)
    unanalyzed_bulk_numel = max(0, int(all_bulk_weight_numel) - analyzed_numel)
    non_bulk_params = max(0, int(total_params) - int(all_bulk_weight_numel))

    for e in entries:
        e["suggested_dtype"] = _STYLE_INT4
        e["suggested_bits"] = 4

    base_bits = sum(_style_bits(e["weight_shape"], e["numel"], _STYLE_INT4) for e in entries)
    base_bits += _bulk_int4_bits(unanalyzed_bulk_numel)
    base_bits += non_bulk_params * 16
    target_bits = float(target_bpw) * max(int(total_params), 1)
    remaining = target_bits - base_bits

    ranked = sorted(entries, key=lambda e: (-float(e["sensitivity_score"]), e["name"]))
    n = len(ranked)
    fp16_quota = min(n, max(1, int(math.ceil(n * top_fp16_frac)))) if n else 0
    int8_quota = min(n, max(1, int(math.ceil(n * top_int8_frac)))) if n > 1 else 0

    fp16_used = 0
    int8_used = 0
    if remaining > 0 and n:
        # Pass 1: give FP16 to the most sensitive modules while budget allows;
        # if FP16 does not fit, try INT8 for the same module.
        for e in ranked:
            if fp16_used >= fp16_quota:
                break
            extra_fp16 = _style_bits(e["weight_shape"], e["numel"], _STYLE_FP16) - _style_bits(
                e["weight_shape"], e["numel"], _STYLE_INT4
            )
            if extra_fp16 <= remaining + 1e-9:
                e["suggested_dtype"] = _STYLE_FP16
                e["suggested_bits"] = 16
                remaining -= extra_fp16
                fp16_used += 1
            elif int8_used < int8_quota:
                extra_int8 = _style_bits(e["weight_shape"], e["numel"], _STYLE_INT8) - _style_bits(
                    e["weight_shape"], e["numel"], _STYLE_INT4
                )
                if extra_int8 <= remaining + 1e-9:
                    e["suggested_dtype"] = _STYLE_INT8
                    e["suggested_bits"] = 8
                    remaining -= extra_int8
                    int8_used += 1
        # Pass 2: spend remaining budget on INT8 upgrades for the next most
        # sensitive modules (up to the INT8 quota).
        for e in ranked:
            if int8_used >= int8_quota:
                break
            if e["suggested_dtype"] != _STYLE_INT4:
                continue
            extra_int8 = _style_bits(e["weight_shape"], e["numel"], _STYLE_INT8) - _style_bits(
                e["weight_shape"], e["numel"], _STYLE_INT4
            )
            if extra_int8 <= remaining + 1e-9:
                e["suggested_dtype"] = _STYLE_INT8
                e["suggested_bits"] = 8
                remaining -= extra_int8
                int8_used += 1

    # Per-entry bpw estimate for the chosen style.
    for e in entries:
        style = e["suggested_dtype"]
        bits = _style_bits(e["weight_shape"], e["numel"], style)
        e["bpw_estimate"] = float(bits / max(int(e["numel"]), 1))
        e["bpw_estimate_method"] = "analytic_storage_bits_incl_scales"
        e["storage_bits_estimate"] = int(bits)

    final_bits = 0
    for e in entries:
        final_bits += _style_bits(e["weight_shape"], e["numel"], e["suggested_dtype"])
    final_bits += _bulk_int4_bits(unanalyzed_bulk_numel)
    final_bits += non_bulk_params * 16
    effective_bpw = float(final_bits / max(int(total_params), 1))

    counts = Counter(e["suggested_dtype"] for e in entries)
    params_by_style: dict[str, int] = {s: 0 for s in _VALID_STYLES}
    bits_by_style: dict[str, int] = {s: 0 for s in _VALID_STYLES}
    for e in entries:
        params_by_style[e["suggested_dtype"]] += int(e["numel"])
        bits_by_style[e["suggested_dtype"]] += int(e["storage_bits_estimate"])

    return {
        "base_all_int4_bits": int(base_bits),
        "base_all_int4_bpw": float(base_bits / max(int(total_params), 1)),
        "final_bits": int(final_bits),
        "effective_bpw_estimate": effective_bpw,
        "target_bpw": float(target_bpw),
        "meets_target": bool(effective_bpw <= float(target_bpw) + 1e-9),
        "recommended_counts": {s: int(counts.get(s, 0)) for s in _VALID_STYLES},
        "recommended_params": params_by_style,
        "recommended_bits": bits_by_style,
        "top_k": {"fp16_quota": fp16_quota, "int8_quota": int8_quota, "fp16_used": fp16_used, "int8_used": int8_used},
        "unanalyzed_bulk_weight_numel": int(unanalyzed_bulk_numel),
        "non_bulk_parameter_numel": int(non_bulk_params),
    }


# --------------------------------------------------------------------------- #
# Main sensitivity analysis
# --------------------------------------------------------------------------- #
def _combine_recipe_scores(recipe_scores: dict[str, float]) -> float:
    if not recipe_scores:
        return 0.0
    values = list(recipe_scores.values())
    w4_key = None
    for key in recipe_scores:
        lk = key.lower()
        if lk.startswith("w4") or lk in ("int4", "int4_per_block32", "mxfp4", "fp4"):
            w4_key = key
            break
    if w4_key is not None and len(recipe_scores) > 1:
        others = [v for k, v in recipe_scores.items() if k != w4_key]
        return float(0.75 * recipe_scores[w4_key] + 0.25 * (sum(others) / len(others)))
    return float(sum(values) / len(values))


def analyze_sensitivity(
    model: nn.Module,
    calibration_inputs: Any,
    recipes: Sequence[Any] = ("w8", "w4_per_block32"),
    metric_fn: Callable[[Any, Any], float] | None = None,
    device: str | torch.device = "cpu",
    max_modules: int | None = None,
    quick: bool = False,
    seed: int = 0,
    target_bpw: float = 5.5,
    top_fp16_frac: float = 0.05,
    top_int8_frac: float = 0.20,
    model_kind: str | None = None,
) -> dict[str, Any]:
    """Compute a deterministic per-module sensitivity ranking report.

    See module docstring for the report schema and limitations.
    """
    if max_modules is not None and int(max_modules) <= 0:
        raise ValueError("max_modules must be positive or None")
    torch.manual_seed(int(seed))
    dev = torch.device(device)
    recipe_fns = [_resolve_recipe(r) for r in recipes]
    recipe_names = [name for name, _ in recipe_fns]

    work = copy.deepcopy(model).to(dev).eval()
    all_candidates = _candidate_modules(work)
    total_candidate_count = len(all_candidates)
    selected = all_candidates
    if max_modules is not None and len(selected) > int(max_modules):
        selected = sorted(selected, key=lambda item: (-item[1].weight.numel(), item[0]))[: int(max_modules)]
        selected = sorted(selected, key=lambda item: item[0])

    batches = _normalize_calibration_inputs(calibration_inputs)
    batches = [_move_batch(b, dev) for b in batches]
    if not quick and not batches:
        raise ValueError("calibration_inputs must contain at least one batch unless quick=True")

    base_outputs: list[Any] = []
    base_norms: list[torch.Tensor] = []
    base_tensor_lists: list[list[torch.Tensor]] = []
    if not quick:
        with torch.no_grad():
            for batch in batches:
                out = _forward_batch(work, batch)
                tensors = _flatten_outputs(out)
                if not tensors:
                    raise ValueError("model produced no tensor outputs to measure sensitivity")
                base_outputs.append(out)
                base_tensor_lists.append(tensors)
                base_norms.append(_tensor_lists_sq_norm(tensors))

    def drift_for_current_weights() -> float:
        if metric_fn is not None:
            vals: list[float] = []
            with torch.no_grad():
                for idx, batch in enumerate(batches):
                    out = _forward_batch(work, batch)
                    val = metric_fn(base_outputs[idx], out)
                    if isinstance(val, torch.Tensor):
                        val = val.detach().float().item()
                    vals.append(float(val))
            return float(sum(vals) / max(len(vals), 1))
        vals = []
        with torch.no_grad():
            for idx, batch in enumerate(batches):
                out = _forward_batch(work, batch)
                pert_tensors = _flatten_outputs(out)
                vals.append(_relative_l2_drift(base_tensor_lists[idx], pert_tensors, base_norms[idx]))
        return float(sum(vals) / max(len(vals), 1))

    entries: list[dict[str, Any]] = []
    t0 = time.time()
    for name, mod in selected:
        weight = mod.weight
        numel = int(weight.numel())
        shape = [int(s) for s in weight.shape]
        entry: dict[str, Any] = {
            "name": name,
            "module_type": type(mod).__name__,
            "params": int(sum(p.numel() for p in mod.parameters())),
            "numel": numel,
            "weight_shape": shape,
            "bias_numel": int(mod.bias.numel()) if getattr(mod, "bias", None) is not None else 0,
            "quick_proxy": bool(quick),
            "recipe_scores": {},
            "sensitivity_score": 0.0,
            "suggested_dtype": _STYLE_INT4,
            "suggested_bits": 4,
            "bpw_estimate": 0.0,
            "bpw_estimate_method": "analytic_storage_bits_incl_scales",
        }
        if quick:
            stats = _weight_stats(weight)
            entry["weight_stats"] = {
                "dynamic_range": stats["dynamic_range"],
                "kurtosis": stats["kurtosis"],
                "outlier_fraction": stats["outlier_fraction"],
                "mean_abs": stats["mean_abs"],
                "max_abs": stats["max_abs"],
            }
            proxy = _quick_proxy_scores(stats)
            # Map analytical proxies onto the requested recipe names.
            scores: dict[str, float] = {}
            for rname in recipe_names:
                lk = rname.lower()
                if lk.startswith("w4") or lk in ("int4", "int4_per_block32"):
                    scores[rname] = float(proxy["w4_per_block32"])
                elif lk in ("mxfp4", "fp4"):
                    scores[rname] = float(proxy["mxfp4"])
                elif lk.startswith("w8") or lk in ("int8", "w8_per_channel"):
                    scores[rname] = float(proxy["w8"])
                else:
                    scores[rname] = float(proxy["w4_per_block32"])
            entry["recipe_scores"] = scores
            entry["sensitivity_score"] = _combine_recipe_scores(scores)
        else:
            original = weight.detach().clone()
            scores = {}
            try:
                for rname, fn in recipe_fns:
                    with torch.no_grad():
                        qw = fn(original.to(dtype=torch.float32)).to(dtype=original.dtype, device=original.device)
                        weight.copy_(qw)
                    scores[rname] = drift_for_current_weights()
            finally:
                with torch.no_grad():
                    weight.copy_(original)
            entry["recipe_scores"] = {k: float(v) for k, v in scores.items()}
            entry["sensitivity_score"] = _combine_recipe_scores(scores)
        entries.append(entry)

    elapsed = time.time() - t0

    total_params = int(sum(p.numel() for p in model.parameters()))
    all_bulk_weight_numel = int(
        sum(int(mod.weight.numel()) for _, mod in all_candidates)
    )
    allocation = _allocate_mixed(
        entries,
        total_params=total_params,
        all_bulk_weight_numel=all_bulk_weight_numel,
        target_bpw=float(target_bpw),
        top_fp16_frac=float(top_fp16_frac),
        top_int8_frac=float(top_int8_frac),
    )

    # Model-level coreai_opt bits_per_weight inspection (optional, guarded).
    inspection: dict[str, Any]
    try:
        try:
            from .compress_coreai import bits_per_weight_report  # type: ignore
        except ImportError:  # pragma: no cover
            from tools.lingbot_iphone.compress_coreai import bits_per_weight_report  # type: ignore
        inspection = bits_per_weight_report(model)
    except Exception as exc:  # pragma: no cover - only if torch/compress module unavailable
        inspection = {
            "available": False,
            "bpw": None,
            "error": f"{type(exc).__name__}: {exc}",
            "source": "unavailable",
        }

    # Rank descending by sensitivity; deterministic tie-break on name.
    entries.sort(key=lambda e: (-float(e["sensitivity_score"]), e["name"]))
    top_sensitive = [
        {
            "name": e["name"],
            "sensitivity_score": float(e["sensitivity_score"]),
            "numel": int(e["numel"]),
            "suggested_dtype": e["suggested_dtype"],
        }
        for e in entries[:10]
    ]

    notes = []
    if quick:
        notes.append(
            "quick=True: sensitivity scores are analytical proxies "
            "(weight dynamic range x heavy-tail kurtosis/outlier factor); no "
            "calibration forwards were run."
        )
    else:
        notes.append(
            "Sensitivity simulated by fake-quantizing one leaf Linear/Conv weight at "
            "a time and measuring relative output L2 drift (or metric_fn) over "
            f"{len(batches)} calibration batch(es)."
        )
    if max_modules is not None and total_candidate_count > len(selected):
        notes.append(
            f"Analyzed the {len(selected)} largest of {total_candidate_count} leaf "
            "Linear/Conv modules (max_modules cap); un-analyzed bulk weights are "
            "accounted as INT4 per-block32 in the bpw summary."
        )
    if not allocation["meets_target"]:
        notes.append(
            f"All-INT4 baseline ({allocation['base_all_int4_bpw']:.3f} bpw) already "
            f"exceeds target {target_bpw} bpw; no sensitive upgrades were applied."
        )

    summary = {
        "mode": QUICK_PROXY_TAG if quick else "simulated",
        "recipes": recipe_names,
        "target_bpw": float(target_bpw),
        "effective_bpw_estimate": float(allocation["effective_bpw_estimate"]),
        "base_all_int4_bpw": float(allocation["base_all_int4_bpw"]),
        "meets_target": bool(allocation["meets_target"]),
        "recommended_counts": allocation["recommended_counts"],
        "recommended_params": allocation["recommended_params"],
        "recommended_bits": allocation["recommended_bits"],
        "top_k": allocation["top_k"],
        "unanalyzed_bulk_weight_numel": allocation["unanalyzed_bulk_weight_numel"],
        "non_bulk_parameter_numel": allocation["non_bulk_parameter_numel"],
        "top_sensitive_modules": top_sensitive,
        "recommendation": (
            "bulk Linear/Conv weights at INT4 per-block32; keep top-K sensitive "
            "modules at FP16/INT8; norms/embeddings and biases at FP16"
        ),
        "notes": notes,
    }

    return {
        "schema_version": SENSITIVITY_SCHEMA_VERSION,
        "module_kind": model_kind or "custom",
        "mode": QUICK_PROXY_TAG if quick else "simulated",
        "device": str(dev),
        "seed": int(seed),
        "recipes": recipe_names,
        "elapsed_seconds": float(elapsed),
        "model": {
            "class": type(model).__name__,
            "total_parameters": total_params,
            "bulk_linear_conv_weight_numel": all_bulk_weight_numel,
            "num_leaf_linear_conv": total_candidate_count,
            "num_modules_analyzed": len(entries),
            "max_modules": int(max_modules) if max_modules is not None else None,
            "baseline_fp16_bpw": 16.0,
            "coreai_opt_bits_per_weight": inspection,
        },
        "summary": summary,
        "modules": entries,
    }


# --------------------------------------------------------------------------- #
# YAML skeleton for coreai_opt mixed recipe
# --------------------------------------------------------------------------- #
def _weight_only_config_dict(dtype: str, granularity: dict[str, Any], scale_dtype: str | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {"dtype": dtype, "qscheme": "symmetric", "granularity": granularity}
    if scale_dtype is not None:
        spec["scale_dtype"] = scale_dtype
    return {"op_input_spec": None, "op_output_spec": None, "op_state_spec": {"weight": spec}}


def build_mixed_config_dict(report: dict[str, Any], execution_mode: str = "graph") -> dict[str, Any]:
    """Build a coreai_opt QuantizerConfig dict from a sensitivity report."""
    module_name_configs: dict[str, Any] = {}
    entries = sorted(report.get("modules", []), key=lambda e: e["name"])
    for e in entries:
        name = str(e["name"])
        pattern = re.escape(name)
        dtype = e.get("suggested_dtype", _STYLE_INT4)
        if dtype == _STYLE_FP16:
            module_name_configs[pattern] = None
        elif dtype == _STYLE_INT8:
            module_name_configs[pattern] = _weight_only_config_dict(
                "int8", {"type": "per_channel", "axis": None}
            )
        # INT4 modules inherit global_config below (keeps YAML compact).
    global_cfg = _weight_only_config_dict(
        "int4", {"type": "per_block", "axis": None, "block_size": 32}
    )
    return {
        "quantization_config": {
            "global_config": global_cfg,
            "module_type_configs": {
                "torch.nn.modules.normalization.LayerNorm": None,
                "torch.nn.modules.sparse.Embedding": None,
            },
            "module_name_configs": module_name_configs,
            "execution_mode": execution_mode,
        }
    }


def write_mixed_yaml(report: dict[str, Any], path: str | Path, execution_mode: str = "graph") -> Path:
    """Write a coreai_opt-compatible mixed-precision YAML skeleton to ``path``."""
    try:
        import yaml
    except Exception as exc:  # pragma: no cover
        raise ImportError("PyYAML is required to write YAML skeletons (pip install pyyaml)") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = build_mixed_config_dict(report, execution_mode=execution_mode)
    summary = report.get("summary", {})
    header = (
        "# q3_mixed_generated: sensitivity-guided mixed recipe skeleton\n"
        "# Generated by tools/lingbot_iphone/sensitivity.py\n"
        f"# mode={report.get('mode')} target_bpw={summary.get('target_bpw')} "
        f"effective_bpw_estimate={summary.get('effective_bpw_estimate')} "
        f"meets_target={summary.get('meets_target')}\n"
        f"# recommended_counts={summary.get('recommended_counts')}\n"
        "# Global: INT4 per-block32 weight-only; norms/embeddings disabled; "
        "module_name_configs overrides keep FP16 (null) / INT8 modules.\n"
        "# Parse with: coreai_opt.QuantizerConfig.from_yaml(path)\n"
    )
    text = header + yaml.safe_dump(config, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.lingbot_iphone.sensitivity",
        description="Per-module quantization sensitivity ranking + mixed bit-allocation report.",
    )
    p.add_argument("--module", choices=["tiny", "lingbot"], default="tiny", help="Model source (default: tiny).")
    p.add_argument("--calibration-images", type=int, default=4, help="Number of calibration images/batches (default: 4).")
    p.add_argument("--quick", action="store_true", help="Use analytical proxy (no calibration forwards).")
    p.add_argument("--max-modules", type=int, default=None, help="Cap analyzed leaf Linear/Conv modules.")
    p.add_argument("--recipes", nargs="+", default=["w8", "w4_per_block32"], help="Quantization recipes to simulate.")
    p.add_argument("--target-bpw", type=float, default=5.5, help="Effective bpw budget for mixed allocation (default 5.5).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="Write full JSON report to this path.")
    p.add_argument("--yaml-out", dest="yaml_out", default=None, help="Write generated coreai_opt mixed YAML skeleton.")
    p.add_argument("--device", default="cpu")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--weights-dir", default=None)
    return p


def _synthetic_calibration_for_tiny(count: int, seed: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed) + 17)
    return [torch.randn(1, 3, 16, 16, generator=g) for _ in range(max(int(count), 0))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        try:
            from .compress_coreai import load_model_for_cli, make_calibration_batches  # type: ignore
        except ImportError:  # pragma: no cover
            from tools.lingbot_iphone.compress_coreai import load_model_for_cli, make_calibration_batches  # type: ignore
    except Exception as exc:  # pragma: no cover
        print(f"error: cannot import compress_coreai helpers: {exc}", file=sys.stderr)
        return 2

    try:
        model, example_inputs, info = load_model_for_cli(
            args.module,
            seed=args.seed,
            device=args.device,
            weights_dir=args.weights_dir,
            width=args.width,
            height=args.height,
        )
    except (FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    n_images = max(int(args.calibration_images), 0)
    if args.module == "tiny":
        calibration_inputs = _synthetic_calibration_for_tiny(n_images, args.seed)
    else:
        calibration_inputs = make_calibration_batches(example_inputs, n_images, seed=args.seed)

    try:
        report = analyze_sensitivity(
            model,
            calibration_inputs,
            recipes=args.recipes,
            device=args.device,
            max_modules=args.max_modules,
            quick=args.quick,
            seed=args.seed,
            target_bpw=args.target_bpw,
            model_kind=args.module,
        )
    except Exception as exc:
        print(f"error: sensitivity analysis failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    report["model_info"] = info
    report["calibration_images_requested"] = n_images

    if args.yaml_out:
        try:
            yaml_path = write_mixed_yaml(report, args.yaml_out)
            report["yaml_out"] = str(yaml_path)
        except Exception as exc:
            report["yaml_out_error"] = f"{type(exc).__name__}: {exc}"

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        print(f"wrote sensitivity report: {out_path}")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
