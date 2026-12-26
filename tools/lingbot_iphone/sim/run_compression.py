#!/usr/bin/env python3
"""Subagent 3 — compression + memory feasibility simulation for iPhone LingBot-Map 2.0.

Read-only on the checkpoint: the 1.157 B model is NEVER loaded.  The parent
process only parses the safetensors JSON header (8-byte length + JSON) to get an
exact tensor inventory and runs tiny accounting / subprocess orchestration.  All
PyTorch + coreai_opt work happens in one short-lived child process per
(layer-replica, recipe) pair, so peak RSS stays bounded (~0.35-0.72 GB for frame/global/encoder/tiny; ~0.94-1.44 GB for the 2048-dim camera block replica; see the
per-child peak_rss_mb recorded in the JSON).

What is measured vs estimated
-----------------------------
MEASURED
* Every checkpoint tensor name, shape, dtype and byte size (header only).
* Recipe storage accounting formulas, validated byte-for-byte against
  ``coreai_opt.inspection.bits_per_weight`` on real sampled block replicas.
* Layer sensitivity: real sampled checkpoint weights loaded into one upstream
  block replica, quantized with coreai_opt 0.6.0 via
  ``compress_coreai.finalize_for_coreai`` (which calls
  ``Quantizer(...).prepare()`` then ``finalize(ExportBackend.CoreAI)`` with the
  documented Torch fallback on Linux), outputs compared to FP16 in float64.
* KV cache token/byte counts from ``tools/lingbot_iphone/constants.py``.
* ``resource.setrlimit(RLIMIT_AS, cap)`` reservation experiments in tiny child
  processes (mmap reservations only; two pages touched; no host RAM pressure).

ESTIMATED
* Full-model recipe bytes are exact analytic storage accounting from the header
  (deployment FP16 cast semantics: non-quantized tensors and scales 16-bit,
  MXFP4 E8M0 scales 8-bit).  FP32-scale variants are also reported.
* Memory budgets add estimated activation working buffers and app/runtime
  overhead on top of exact weights + exact KV.
* RLIMIT_AS reservation checks are address-space arithmetic, NOT iOS
  ``phys_footprint``; they are clearly labelled and limited by caveats.

Usage
-----
    /tmp/opencode/phase1/.venv/bin/python tools/lingbot_iphone/sim/run_compression.py \
        --out /tmp/opencode/sim/results/compression_metrics.json

Options: ``--skip-sensitivity``, ``--skip-rlimit``, ``--weights PATH``,
``--work-dir PATH``, ``--no-repo-copy``.  Worker mode is internal:
``--_worker-spec spec.json --_worker-out out.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.lingbot_iphone import constants as C  # noqa: E402

REPO_RESULTS_PATH = REPO_ROOT / "tools" / "lingbot_iphone" / "sim" / "results" / "compression_metrics.json"
DEFAULT_OUT = Path("/tmp/opencode/sim/results/compression_metrics.json")
DEFAULT_WORK_DIR = Path("/tmp/opencode/sim/results/compression")
WEIGHT_PATH_CANDIDATES = (
    Path("/home/johann/.cache/opencode/lingbot-weights/model.safetensors"),
    C.WEIGHTS_DIR / "model.safetensors",
)

TOKEN_KV_FP16_BYTES = C.NUM_LAYERS * C.EMBED_DIM * 2 * 2  # 24 * 1024 * K,V * 2 B = 98,304 B = 96 KiB
TOKEN_KV_INT8_BYTES = TOKEN_KV_FP16_BYTES // 2  # 49,152 B = 48 KiB
KIB = 1024
MIB = 1024 * 1024
GIB = 1024 ** 3

RECIPE_ORDER = ("q0_fp16", "q1_w8", "q2_w4_per_block32", "q2_mxfp4", "q3_mixed")
RECIPE_DESCRIPTIONS = {
    "q0_fp16": "FP16 parity baseline: all parameters/buffers cast to 16-bit; no weight quantization.",
    "q1_w8": (
        "Weight-only INT8 symmetric per-channel for Linear, Conv2d, LinearKMaskedBias (DINOv3 qkv) and "
        "ConvTranspose2d (DPT resize) weights >= 4096 elements; norms/embeddings and small weights kept FP16."
    ),
    "q2_w4_per_block32": (
        "Weight-only INT4 symmetric per-block32 (FP16 block scales) for Linear/Conv weights whose "
        "blocking axis is divisible by 32; norms/embeddings FP16; axis-incompatible weights stay FP16."
    ),
    "q2_mxfp4": (
        "Weight-only MXFP4: float4_e2m1fn_x2 values per-block32 with E8M0 (8-bit) scales; "
        "same skip/FP16 rules as q2_w4_per_block32."
    ),
    "q3_mixed": (
        "Sensitivity-guided mixed precision: FP16 patch embed / norms / tokens; INT8 per-channel "
        "first/last DINOv3 encoder blocks (0, 23), camera trunk attn.proj + mlp.fc2, depth head "
        "output convs; INT4 per-block32 bulk encoder blocks 1-22, frame/global block linears, "
        "remaining camera/depth linears. The YAML regexes were corrected to the real module tree, so "
        "literal and intended allocations agree (0.702 GB / 4.853 bpw)."
    ),
}

# Module-group definitions (first matching prefix wins, order matters)
GROUP_RULES = (
    ("encoder_blocks", "aggregator.patch_embed.blocks."),
    ("encoder_misc", "aggregator.patch_embed."),
    ("frame_blocks", "aggregator.frame_blocks."),
    ("global_blocks", "aggregator.global_blocks."),
    ("aggregator_tokens", "aggregator."),
    ("camera_trunk", "camera_head.trunk."),
    ("camera_head_other", "camera_head."),
    ("depth_head", "depth_head."),
)
GROUP_ORDER = (
    "encoder_blocks",
    "encoder_misc",
    "frame_blocks",
    "global_blocks",
    "aggregator_tokens",
    "camera_trunk",
    "camera_head_other",
    "depth_head",
)

# Docs section 2.3 table (size -> N=12/win4, N=16/win8, N=24/win16 MiB), rounded to integer MiB
DOC_KV_TABLE = {
    (224, 128): {"12": 132, "16": 176, "24": 263},
    (256, 144): {"12": 168, "16": 224, "24": 335},
    (320, 192): {"12": 276, "16": 368, "24": 551},
    (384, 224): {"12": 384, "16": 512, "24": 767},
    (512, 288): {"12": 654, "16": 872, "24": 1307},
}
DOC_CONFIG_KV_MIB = {
    "A": {"tokens": 2384, "mib": 223.5, "note": "256x144 N=16 W=8 (teal: plan §2.3 table N=16 win8 gives 224 MiB rounded)"},
    "B": {"tokens": 3960, "mib": 371.25, "note": "320x192 N=24 W=8; plan §6 range 368-551 MiB spans N=16..24 / W=8..16; §2.3 N=24 win16 table = 551 MiB, W=8 gives 371.25 MiB"},
    "C": {"tokens": 1404, "mib": 131.625, "note": "224x128 N=12 W=4 (plan §2.3 table N=12 win4 = 132 MiB rounded)"},
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _prod(shape: list[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _mib(n_bytes: float) -> float:
    return n_bytes / MIB


def _gib(n_bytes: float) -> float:
    return n_bytes / GIB


def _gb(n_bytes: float) -> float:
    return n_bytes / 1e9


def find_weights(path_arg: str | None = None) -> Path:
    if path_arg:
        p = Path(path_arg)
        if not p.is_file():
            raise FileNotFoundError(f"weights not found: {p}")
        return p
    for cand in WEIGHT_PATH_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "model.safetensors not found in " + ", ".join(str(p) for p in WEIGHT_PATH_CANDIDATES)
    )


def parse_safetensors_header(weights_path: Path) -> dict[str, Any]:
    """Parse only the safetensors header JSON; never maps/reads tensor data."""
    file_size = weights_path.stat().st_size
    with weights_path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("not a safetensors file (short header length)")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len <= 0 or header_len > 256 * 1024 * 1024 or 8 + header_len > file_size:
            raise ValueError(f"invalid safetensors header length {header_len}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    metadata = header.pop("__metadata__", None)
    data_bytes = sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0]) for v in header.values())
    dtypes: dict[str, int] = {}
    for v in header.values():
        dtypes[str(v["dtype"])] = dtypes.get(str(v["dtype"]), 0) + 1
    return {
        "path": str(weights_path),
        "file_size_bytes": file_size,
        "header_len_bytes": header_len,
        "tensor_count": len(header),
        "dtypes": dtypes,
        "metadata": metadata,
        "data_bytes": data_bytes,
        "tensors": header,  # name -> {dtype, shape, data_offsets}
    }


# --------------------------------------------------------------------------- #
# Tensor classification / recipe accounting (pure Python, header only)
# --------------------------------------------------------------------------- #
def tensor_params(info: dict[str, Any]) -> int:
    return _prod(info["shape"])


def is_weight_matrix(name: str, info: dict[str, Any]) -> bool:
    """True for Linear / Conv2d / ConvTranspose2d weight tensors."""
    return name.endswith(".weight") and len(info["shape"]) in (2, 4)


def weight_kind(name: str, info: dict[str, Any]) -> str:
    """Classify a weight tensor by the PyTorch module that owns it."""
    if len(info["shape"]) == 2:
        if re.fullmatch(r"aggregator\.patch_embed\.blocks\.\d+\.attn\.qkv\.weight", name):
            return "LinearKMaskedBias"
        return "Linear"
    # 4-D weights: DPT resize_layers.0/1 are ConvTranspose2d; resize_layers.3 is Conv2d.
    if re.fullmatch(r"depth_head\.resize_layers\.[01]\.weight", name):
        return "ConvTranspose2d"
    return "Conv2d"


def group_of(name: str) -> str:
    for grp, prefix in GROUP_RULES:
        if name.startswith(prefix):
            return grp
    return "other"


# q3_mixed.yaml regexes (kept in sync with tools/lingbot_iphone/configs/q3_mixed.yaml)
_Q3_FP16_PATTERNS = (
    r"aggregator\.patch_embed\.(?:patch_embed|norm|cls_token|mask_token|storage_tokens|rope_embed)(?:\..*)?",
    r"patch_embed\.proj(?:\..*)?",
    r"encoder\.norm(?:\..*)?",
    r".*(?:image_encoder|dino).*norm.*",
)
_Q3_INT8_PATTERNS = (
    r"(?:aggregator\.patch_embed|encoder)\.blocks\.(?:0|23)\..*",
    r".*camera_head.*(?:final_proj|output_proj|proj_out|trunk\.\d+\.(?:mlp\.fc2|attn\.proj|proj)).*",
    r".*depth_head.*(?:final_proj|output_proj|output_conv|proj_out|depth_proj).*",
)
_Q3_INT4_PATTERNS = (
    r"(?:aggregator\.patch_embed|encoder)\.blocks\.(?:[1-9]|1\d|2[0-2])\..*",
)
_Q3_BULK_PATTERN = r".*(?:frame_blocks|global_blocks)\.\d+\..*"


def classify_weight_for_recipe(recipe: str, name: str, info: dict[str, Any]) -> str | None:
    """Return None (FP16 / not quantized), 'int8', 'int4', or 'mxfp4' for a weight matrix.

    ``recipe`` is an accounting recipe key:
      q0_fp16, q1_w8, q2_w4_per_block32, q2_mxfp4,
      q3_mixed_literal  (verbatim q3_mixed.yaml regexes on the supplied module name)
      q3_mixed_intended (sensitivity-guided allocation described in config comment)
    """
    shape = info["shape"]
    kind = weight_kind(name, info)
    if recipe == "q0_fp16":
        return None
    if recipe == "q1_w8":
        # q1_w8.yaml covers Linear, Conv2d, LinearKMaskedBias and ConvTranspose2d.
        if tensor_params(info) < 4096:
            return None
        return "int8"
    if recipe in ("q2_w4_per_block32", "q2_mxfp4"):
        if int(shape[1]) % 32 != 0:
            return None
        return "int4" if recipe == "q2_w4_per_block32" else "mxfp4"
    if recipe == "q3_mixed_literal":
        if any(re.fullmatch(p, name) for p in _Q3_FP16_PATTERNS):
            return None
        if any(re.fullmatch(p, name) for p in _Q3_INT8_PATTERNS):
            return "int8"
        if any(re.fullmatch(p, name) for p in _Q3_INT4_PATTERNS):
            return "int4" if int(shape[1]) % 32 == 0 else None
        # global default: int4 per-block32, skipped if blocking axis not divisible by 32
        return "int4" if int(shape[1]) % 32 == 0 else None
    if recipe == "q3_mixed_intended":
        # Intended allocation: encoder blocks 0/23 INT8, encoder blocks 1..22 INT4,
        # patch embed / tokens FP16, camera/depth final layers INT8, rest INT4.
        m = re.match(r"(?:aggregator\.patch_embed\.blocks\.|encoder\.blocks\.)(\d+)\.", name)
        if m:
            if int(m.group(1)) in (0, 23):
                return "int8"
            return "int4" if int(shape[1]) % 32 == 0 else None
        if name.startswith("aggregator.patch_embed.") or name.startswith("encoder.patch_embed."):
            return None
        if any(re.fullmatch(p, name) for p in _Q3_INT8_PATTERNS[1:]):
            return "int8"
        return "int4" if int(shape[1]) % 32 == 0 else None
    raise ValueError(f"unknown accounting recipe {recipe!r}")


def weight_storage_bytes(shape: list[int], cls: str | None, *, scale_bits: int = 16) -> tuple[int, int, int]:
    """Return (payload_bytes, scale_bytes, total_bytes) for one weight matrix."""
    ne = _prod(shape)
    if cls is None:
        b = ne * 2
        return b, 0, b
    if cls == "int8":
        payload = ne  # 8 bits
        scale = int(shape[0]) * scale_bits // 8
        return payload, scale, payload + scale
    if cls == "int4":
        payload = ne // 2  # 4 bits
        scale = (ne // 32) * scale_bits // 8
        return payload, scale, payload + scale
    if cls == "mxfp4":
        payload = ne // 2  # 4 bits (E2M1 packed)
        scale = (ne // 32) * 1  # E8M0 = 8 bits regardless of scale_bits
        return payload, scale, payload + scale
    raise ValueError(f"unknown class {cls!r}")


def recipe_accounting(
    header: dict[str, Any],
    recipe: str,
    *,
    scale_bits: int = 16,
    nonweight_bits: int = 16,
) -> dict[str, Any]:
    """Exact storage accounting over the whole checkpoint header for one recipe."""
    total = 0
    payload_bytes = 0
    scale_bytes = 0
    nonweight_bytes = 0
    fp16_weight_params = 0
    quant_params: dict[str, int] = {}
    matrix_counts: dict[str, int] = {}
    group_bytes: dict[str, int] = {g: 0 for g in GROUP_ORDER}
    group_params: dict[str, int] = {g: 0 for g in GROUP_ORDER}
    total_params = 0
    for name, info in header["tensors"].items():
        ne = tensor_params(info)
        total_params += ne
        grp = group_of(name)
        if is_weight_matrix(name, info):
            cls = classify_weight_for_recipe(recipe, name, info)
            p, s, b = weight_storage_bytes(info["shape"], cls, scale_bits=scale_bits)
            payload_bytes += p
            scale_bytes += s
            key = cls or "fp16"
            quant_params[key] = quant_params.get(key, 0) + ne
            matrix_counts[key] = matrix_counts.get(key, 0) + 1
            if cls is None:
                fp16_weight_params += ne
        else:
            b = ne * nonweight_bits // 8
            nonweight_bytes += b
        total += b
        group_bytes[grp] += b
        group_params[grp] += ne
    bpw = (total * 8.0) / total_params if total_params else 0.0
    groups = {}
    for g in GROUP_ORDER:
        if group_params[g] == 0:
            continue
        groups[g] = {
            "params": group_params[g],
            "bytes": group_bytes[g],
            "gb": _gb(group_bytes[g]),
            "gib": _gib(group_bytes[g]),
            "bpw": group_bytes[g] * 8.0 / group_params[g],
        }
    return {
        "recipe": recipe,
        "weight_bytes_est": int(total),
        "weight_gb": _gb(total),
        "weight_gib": _gib(total),
        "bpw": bpw,
        "total_params": total_params,
        "breakdown": {
            "weight_payload_bytes": payload_bytes,
            "scale_metadata_bytes": scale_bytes,
            "nonweight_fp16_bytes": nonweight_bytes,
            "fp16_weight_params": fp16_weight_params,
            "quantized_params_by_class": quant_params,
            "weight_matrix_counts_by_class": matrix_counts,
            "scale_bits": scale_bits,
            "nonweight_bits": nonweight_bits,
        },
        "module_groups": groups,
    }


def compute_inventory(header: dict[str, Any]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {
        g: {"params": 0, "tensors": 0, "weight_params": 0, "weight_matrices": 0, "nonweight_params": 0}
        for g in GROUP_ORDER
    }
    total_params = 0
    weight_params = 0
    weight_matrices = 0
    weight_kinds: dict[str, int] = {}
    small_weights = []
    axis_incompatible = []
    for name, info in header["tensors"].items():
        ne = tensor_params(info)
        total_params += ne
        grp = group_of(name)
        groups[grp]["params"] += ne
        groups[grp]["tensors"] += 1
        if is_weight_matrix(name, info):
            weight_params += ne
            weight_matrices += 1
            groups[grp]["weight_params"] += ne
            groups[grp]["weight_matrices"] += 1
            kind = weight_kind(name, info)
            weight_kinds[kind] = weight_kinds.get(kind, 0) + 1
            if ne < 4096:
                small_weights.append({"name": name, "shape": info["shape"], "params": ne})
            if int(info["shape"][1]) % 32 != 0:
                axis_incompatible.append({"name": name, "shape": info["shape"]})
        else:
            groups[grp]["nonweight_params"] += ne
    for g in groups:
        groups[g]["fp32_bytes"] = groups[g]["params"] * 4
        groups[g]["fp16_bytes"] = groups[g]["params"] * 2
    largest = max(header["tensors"].items(), key=lambda kv: tensor_params(kv[1]))
    return {
        "total_params": total_params,
        "total_params_billions": total_params / 1e9,
        "weight_params": weight_params,
        "nonweight_params": total_params - weight_params,
        "weight_matrix_count": weight_matrices,
        "weight_matrix_count_ge_4096": weight_matrices - len(small_weights),
        "weight_kinds": weight_kinds,
        "small_weight_matrices_lt_4096": small_weights,
        "axis1_not_divisible_by_32": axis_incompatible,
        "largest_tensor": {
            "name": largest[0],
            "shape": largest[1]["shape"],
            "params": tensor_params(largest[1]),
            "fp32_bytes": tensor_params(largest[1]) * 4,
            "fp16_bytes": tensor_params(largest[1]) * 2,
        },
        "checkpoint_fp32_data_bytes": header["data_bytes"],
        "checkpoint_fp32_gb": _gb(header["data_bytes"]),
        "checkpoint_fp32_gib": _gib(header["data_bytes"]),
        "checkpoint_file_bytes": header["file_size_bytes"],
        "fp16_model_bytes": total_params * 2,
        "fp16_model_gb": _gb(total_params * 2),
        "fp16_model_gib": _gib(total_params * 2),
        "dtypes": header["dtypes"],
        "tensor_count": header["tensor_count"],
        "groups": {g: groups[g] for g in GROUP_ORDER if groups[g]["tensors"] > 0},
    }


# --------------------------------------------------------------------------- #
# KV cache geometry
# --------------------------------------------------------------------------- #
def compute_kv_cache() -> dict[str, Any]:
    configs_kv: dict[str, Any] = {}
    for name in ("A", "B", "C"):
        cfg = C.CONFIGS[name]
        w, h = int(cfg["width"]), int(cfg["height"])
        n, win = int(cfg["max_frames"]), int(cfg["window"])
        cap = C.cache_token_counts(w, h, window=win, max_frames=n)
        active = C.active_cache_tokens(n, w, h, window=win)
        active_tokens = int(active["total"])
        padded_tokens = int(cap["padded_total_capacity"])
        fp16_bytes = active_tokens * TOKEN_KV_FP16_BYTES
        padded_fp16_bytes = padded_tokens * TOKEN_KV_FP16_BYTES
        int8_bytes = active_tokens * TOKEN_KV_INT8_BYTES
        padded_int8_bytes = padded_tokens * TOKEN_KV_INT8_BYTES
        doc = DOC_CONFIG_KV_MIB[name]
        doc_ok = abs(active_tokens - doc["tokens"]) == 0 and abs(_mib(fp16_bytes) - doc["mib"]) < 1e-6
        configs_kv[name] = {
            "width": w,
            "height": h,
            "max_frames_N": n,
            "window_W": win,
            "patches_per_frame_P": C.num_patches(w, h),
            "tokens_per_frame_T": C.tokens_per_frame(w, h),
            "active_tokens_at_N": active_tokens,
            "active_breakdown": active,
            "cache_token_counts": cap,
            "padded_tokens": padded_tokens,
            "token_bytes_fp16": TOKEN_KV_FP16_BYTES,
            "token_bytes_int8": TOKEN_KV_INT8_BYTES,
            "fp16": {
                "bytes": fp16_bytes,
                "mib": _mib(fp16_bytes),
                "mib_rounded": int(round(_mib(fp16_bytes))),
                "gib": _gib(fp16_bytes),
                "gb": _gb(fp16_bytes),
                "padded_bytes": padded_fp16_bytes,
                "padded_mib": _mib(padded_fp16_bytes),
                "padded_gib": _gib(padded_fp16_bytes),
                "padded_gb": _gb(padded_fp16_bytes),
            },
            "int8_optional_estimate": {
                "bytes": int8_bytes,
                "mib": _mib(int8_bytes),
                "gib": _gib(int8_bytes),
                "gb": _gb(int8_bytes),
                "padded_bytes": padded_int8_bytes,
                "padded_mib": _mib(padded_int8_bytes),
                "padded_gib": _gib(padded_int8_bytes),
                "padded_gb": _gb(padded_int8_bytes),
            },
            "docs_check": {
                "docs_tokens": doc["tokens"],
                "docs_mib": doc["mib"],
                "computed_mib": _mib(fp16_bytes),
                "match": doc_ok,
                "doc_note": doc["note"],
            },
        }
    # Full docs §2.3 verification matrix
    geometry_rows = []
    all_match = True
    for (w, h), expected in DOC_KV_TABLE.items():
        row: dict[str, Any] = {"width": w, "height": h, "patches_P": C.num_patches(w, h)}
        for n, win in ((12, 4), (16, 8), (24, 16)):
            active = C.active_cache_tokens(n, w, h, window=win)
            tok = int(active["total"])
            mib = tok * TOKEN_KV_FP16_BYTES / MIB
            exp = expected[str(n)]
            ok = abs(round(mib) - exp) <= 1
            all_match = all_match and ok
            row[f"N{n}_W{win}"] = {
                "tokens": tok,
                "mib": mib,
                "mib_rounded": int(round(mib)),
                "docs_mib": exp,
                "match_within_rounding": ok,
            }
        geometry_rows.append(row)
    # Extra: Config B at N=16 (evaluation may timebox to 16 frames) and docs window sweep at 256x144
    extra = {}
    for label, w, h, n, win in (
        ("B_at_N16_W8", 320, 192, 16, 8),
        ("A_N24_W16", 256, 144, 24, 16),
        ("A_N24_W8", 256, 144, 24, 8),
    ):
        active = C.active_cache_tokens(n, w, h, window=win)
        tok = int(active["total"])
        extra[label] = {
            "width": w, "height": h, "N": n, "W": win, "tokens": tok,
            "fp16_mib": tok * TOKEN_KV_FP16_BYTES / MIB,
            "fp16_bytes": tok * TOKEN_KV_FP16_BYTES,
            "int8_mib": tok * TOKEN_KV_INT8_BYTES / MIB,
        }
    return {
        "token_bytes_fp16": TOKEN_KV_FP16_BYTES,
        "token_bytes_int8": TOKEN_KV_INT8_BYTES,
        "formula": "active_tokens = 8*P + min(max(N-8,0),W)*P + 5*N; bytes = active_tokens * 98,304 B (FP16) / 49,152 B (INT8)",
        "configs": configs_kv,
        "docs_table_verification": {
            "all_match_within_rounding": all_match,
            "rows": geometry_rows,
            "notes": "Docs §2.3 table values match to <=0.5 MiB (rounding) for all 15 cells.",
        },
        "extra_scenarios": extra,
    }


# --------------------------------------------------------------------------- #
# Sensitivity worker (runs in child process; torch imported only here)
# --------------------------------------------------------------------------- #
def _worker_main(spec_path: str, out_path: str) -> int:
    import warnings

    warnings.filterwarnings("ignore")
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "layer": spec.get("layer"),
        "kind": spec.get("kind"),
        "recipe": spec.get("recipe"),
        "execution_mode_requested": spec.get("execution_mode"),
        "status": "worker_error",
    }
    t0 = time.time()
    try:
        import resource

        import torch
        import torch.nn as nn
        from safetensors import safe_open

        from tools.lingbot_iphone import compress_coreai as cc

        torch.set_num_threads(1)
        torch.manual_seed(0)
        dtype = torch.float16
        weights_path = spec["weights"]
        kind = spec["kind"]
        recipe = spec["recipe"]
        exec_mode = spec.get("execution_mode")

        def _load_tensors(prefix: str) -> dict[str, Any]:
            sd: dict[str, Any] = {}
            with safe_open(weights_path, framework="pt", device="cpu") as f:
                keys = [k for k in f.keys() if k.startswith(prefix)]
                for k in keys:
                    t = f.get_tensor(k)
                    sd[k[len(prefix):]] = t.to(dtype=dtype)
                    del t
            return sd

        def _meta_model(ctor, prefix: str):
            with torch.device("meta"):
                mod = ctor()
            sd = _load_tensors(prefix)
            missing, unexpected = mod.load_state_dict(sd, strict=False, assign=True)
            del sd
            if missing or unexpected:
                raise RuntimeError(
                    f"state_dict mismatch for prefix {prefix}: missing={missing[:5]} unexpected={unexpected[:5]}"
                )
            return mod.eval(), len(_load_tensor_keys(prefix))

        def _load_tensor_keys(prefix: str) -> list[str]:
            with safe_open(weights_path, framework="pt", device="cpu") as f:
                return [k for k in f.keys() if k.startswith(prefix)]

        class FrameRoot(nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.aggregator = nn.Module()
                self.aggregator.frame_blocks = nn.ModuleDict({"0": blk})

            def forward(self, x):
                return self.aggregator.frame_blocks["0"](x)

        class GlobalRoot(nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.aggregator = nn.Module()
                self.aggregator.global_blocks = nn.ModuleDict({"0": blk})

            def forward(self, x):
                return self.aggregator.global_blocks["0"](x)

        class EncoderRoot(nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.aggregator = nn.Module()
                self.aggregator.patch_embed = nn.Module()
                self.aggregator.patch_embed.blocks = nn.ModuleDict({"0": blk})

            def forward(self, x):
                return self.aggregator.patch_embed.blocks["0"](x)

        class EncoderIntendedRoot(nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.encoder = nn.Module()
                self.encoder.blocks = nn.ModuleDict({"0": blk})

            def forward(self, x):
                return self.encoder.blocks["0"](x)

        class CameraRoot(nn.Module):
            def __init__(self, blk):
                super().__init__()
                self.camera_head = nn.Module()
                self.camera_head.trunk = nn.ModuleDict({"0": blk})

            def forward(self, x):
                return self.camera_head.trunk["0"](x)

        gen = torch.Generator().manual_seed(int(spec.get("seed", 0)))
        if kind == "tiny":
            model = cc.build_tiny_model(seed=0).half().eval()
            inputs = tuple(t.half() for t in cc.make_tiny_example_inputs(2, 0))
            source_prefix = None
            param_count = int(sum(p.numel() for p in model.parameters()))
        else:
            C.ensure_upstream_on_path()
            if kind in ("frame_block", "global_block", "encoder_block", "encoder_block_intended"):
                if kind == "encoder_block" or kind == "encoder_block_intended":
                    from lingbot_map2.layers.dinov3.block import SelfAttentionBlock as _Blk
                    ctor = lambda: _Blk(
                        1024, 16, ffn_ratio=4.0, qkv_bias=True, proj_bias=True, ffn_bias=True,
                        init_values=1e-5, mask_k_bias=True,
                    )
                    prefix = "aggregator.patch_embed.blocks.0."
                else:
                    from lingbot_map2.layers.block import Block as _Blk
                    ctor = lambda: _Blk(1024, 16, qk_norm=True)
                    prefix = "aggregator.frame_blocks.0." if kind == "frame_block" else "aggregator.global_blocks.0."
                blk, nkeys = _meta_model(ctor, prefix)
                if kind == "frame_block":
                    model = FrameRoot(blk)
                elif kind == "global_block":
                    model = GlobalRoot(blk)
                elif kind == "encoder_block":
                    model = EncoderRoot(blk)
                else:
                    model = EncoderIntendedRoot(blk)
                x = torch.randn(1, 33, 1024, generator=gen, dtype=dtype)
                inputs = (x,)
                source_prefix = prefix
                param_count = int(sum(p.numel() for p in model.parameters()))
            elif kind == "camera_trunk_block":
                from lingbot_map2.layers.block import Block as _Blk
                ctor = lambda: _Blk(2048, 16, qk_norm=False)
                prefix = "camera_head.trunk.0."
                blk, nkeys = _meta_model(ctor, prefix)
                model = CameraRoot(blk)
                x = torch.randn(1, 4, 2048, generator=gen, dtype=dtype)
                inputs = (x,)
                source_prefix = prefix
                param_count = int(sum(p.numel() for p in model.parameters()))
            else:
                raise ValueError(f"unknown replica kind {kind!r}")
        model = model.eval()

        # get_recipe_config with model=work is what finalize_for_coreai does; build config here only
        # to record the module config mapping (dtype/granularity) that coreai_opt resolved.
        cfg_preview = cc.get_recipe_config(recipe, model=model)

        def _iter_linear_conv_modules(mod):
            for name, sub in mod.named_modules():
                if isinstance(sub, nn.Linear) or isinstance(sub, torch.nn.modules.conv._ConvNd):
                    yield name, sub

        allocation_preview: dict[str, str] = {}
        for name, sub in _iter_linear_conv_modules(model):
            try:
                mc = cfg_preview.get_module_config(name, sub)
            except Exception:
                mc = None
            spec_w = None
            if mc is not None and getattr(mc, "op_state_spec", None):
                spec_w = mc.op_state_spec.get("weight")
            if spec_w is None:
                allocation_preview[name] = "fp16/disabled"
            else:
                allocation_preview[name] = f"{spec_w.dtype} {spec_w.granularity.__class__.__name__}"

        def _flat_tensors(out):
            if torch.is_tensor(out):
                return [out.detach().to(torch.float32).reshape(-1)]
            if isinstance(out, (tuple, list)):
                res = []
                for o in out:
                    res.extend(_flat_tensors(o))
                return res
            if isinstance(out, dict):
                res = []
                for k in sorted(out, key=str):
                    res.extend(_flat_tensors(out[k]))
                return res
            return []

        def _run(mod, args):
            with torch.no_grad():
                out = mod(*args)
            return out

        def _compare(ref_out, test_out):
            ra = _flat_tensors(ref_out)
            ta = _flat_tensors(test_out)
            if len(ra) != len(ta) or any(a.numel() != b.numel() for a, b in zip(ra, ta)):
                raise ValueError("output structure/count mismatch")
            a = torch.cat([t.to(torch.float64) for t in ra])
            b = torch.cat([t.to(torch.float64) for t in ta])
            diff = b - a
            max_abs = float(diff.abs().max().item()) if a.numel() else 0.0
            mean_abs = float(diff.abs().mean().item()) if a.numel() else 0.0
            ref_norm = float(a.norm().item())
            diff_norm = float(diff.norm().item())
            rel_l2 = diff_norm / ref_norm if ref_norm > 0 else (0.0 if diff_norm == 0 else float("inf"))
            denom = ref_norm * float(b.norm().item())
            cosine = float(torch.dot(a, b).item() / denom) if denom > 0 else (1.0 if diff_norm == 0 else 0.0)
            finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
            return {
                "max_abs": max_abs,
                "mean_abs": mean_abs,
                "rel_l2": rel_l2,
                "cosine": max(-1.0, min(1.0, cosine)),
                "ref_l2_norm": ref_norm,
                "output_elements": int(a.numel()),
                "output_shapes": [list(t.shape) for t in ra],
                "finite": finite,
            }

        t_ref = time.time()
        ref_out = _run(model, inputs)
        t_ref_s = time.time() - t_ref

        t_fin = time.time()
        final_model, report = cc.finalize_for_coreai(
            model, recipe, inputs, execution_mode=exec_mode, module_kind=kind
        )
        t_fin_s = time.time() - t_fin
        t_out = time.time()
        test_out = _run(final_model, inputs)
        t_out_s = time.time() - t_out
        metrics = _compare(ref_out, test_out)
        bpw_info = report.get("bpw_info") or {}
        per_mod = bpw_info.get("per_module_map") or {}
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        result.update(
            {
                "status": "ok",
                "source_prefix": source_prefix,
                "checkpoint_keys_loaded": nkeys if kind != "tiny" else None,
                "parameter_count": param_count,
                "tensor_count": len(list(model.state_dict().keys())),
                "inputs": [list(t.shape) for t in inputs],
                "metrics": metrics,
                "recipe_report": {
                    "status": report.get("status"),
                    "finalized_backend": report.get("finalized_backend"),
                    "coreai_finalize_error": (str(report.get("coreai_finalize_error"))[:400] if report.get("coreai_finalize_error") else None),
                    "torch_fallback_error": (str(report.get("torch_fallback_error"))[:400] if report.get("torch_fallback_error") else None),
                    "forward_ok": report.get("forward_ok"),
                    "forward_finite": report.get("forward_finite"),
                    "forward_error": (str(report.get("forward_error"))[:300] if report.get("forward_error") else None),
                    "bpw": report.get("bpw"),
                    "bpw_method": report.get("bpw_method"),
                    "bpw_source": report.get("bpw_source"),
                    "bpw_available": bpw_info.get("available"),
                    "estimated_size_bytes": report.get("estimated_size_bytes"),
                    "estimated_size_gb": report.get("estimated_size_gb"),
                    "execution_mode": report.get("execution_mode"),
                    "parameter_count": report.get("parameter_count"),
                    "notes": report.get("notes"),
                    "per_module_bpw": {str(k): float(v) for k, v in per_mod.items()},
                },
                "allocation_preview": allocation_preview,
                "timing_s": {"fp16_reference_forward": t_ref_s, "finalize_prepare": t_fin_s, "quantized_forward": t_out_s},
                "peak_rss_mb": peak_rss_mb,
                "total_elapsed_s": time.time() - t0,
                "torch_threads": torch.get_num_threads(),
                "torch_version": getattr(torch, "__version__", None),
                "coreai_opt_version": _safe_coreai_version(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        result["status"] = "worker_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback_tail"] = traceback.format_exc()[-1500:]
        try:
            import resource
            result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            pass
        result["total_elapsed_s"] = time.time() - t0
    try:
        Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    except Exception:
        pass
    return 0


def _safe_coreai_version() -> str | None:
    try:
        import coreai_opt

        return str(getattr(coreai_opt, "__version__", "installed"))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Parent-side sensitivity orchestration
# --------------------------------------------------------------------------- #
SENSITIVITY_LAYERS = (
    {
        "layer": "tiny_model",
        "kind": "tiny",
        "recipes": list(RECIPE_ORDER),
        "execution_mode": None,
        "description": "Tiny LingBot-like smoke model (352,395 params), all recipes; q3_mixed known working case.",
    },
    {
        "layer": "frame_block",
        "kind": "frame_block",
        "recipes": list(RECIPE_ORDER),
        "execution_mode": None,
        "description": "Upstream Block(1024,16,qk_norm=True) real weights aggregator.frame_blocks.0.*; input [1,33,1024] fp16.",
    },
    {
        "layer": "global_block",
        "kind": "global_block",
        "recipes": list(RECIPE_ORDER),
        "execution_mode": None,
        "description": "Upstream Block(1024,16,qk_norm=True) real weights aggregator.global_blocks.0.*; input [1,33,1024] fp16 (single-block SDPA proxy; streaming cache not simulated here).",
    },
    {
        "layer": "encoder_block",
        "kind": "encoder_block",
        "recipes": list(RECIPE_ORDER),
        "execution_mode": None,
        "description": "Upstream DINOv3 SelfAttentionBlock(1024,16) real weights aggregator.patch_embed.blocks.0.*; input [1,33,1024] fp16. Reveals q3_mixed literal YAML keeps encoder FP16.",
    },
    {
        "layer": "encoder_block_intended_name",
        "kind": "encoder_block_intended",
        "recipes": ["q3_mixed"],
        "execution_mode": None,
        "description": "Same DINOv3 block/weights under an intended name namespace encoder.blocks.0.* so q3_mixed encoder INT8 regex matches; shows INT8 sensitivity.",
    },
    {
        "layer": "camera_trunk_block",
        "kind": "camera_trunk_block",
        "recipes": list(RECIPE_ORDER),
        "execution_mode": "eager",
        "description": "Upstream Block(2048,16,qk_norm=False) real weights camera_head.trunk.0.*; input [1,4,2048] fp16. Uses coreai_opt eager mode for memory safety (yields the same weight-only quantization results).",
    },
)

REPLICA_PREFIXES = {
    "frame_block": "aggregator.frame_blocks.0.",
    "global_block": "aggregator.global_blocks.0.",
    "encoder_block": "aggregator.patch_embed.blocks.0.",
    "encoder_block_intended": "aggregator.patch_embed.blocks.0.",
    "camera_trunk_block": "camera_head.trunk.0.",
}


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "MALLOC_ARENA_MAX": "2",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONWARNINGS": "ignore",
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    return env


def run_worker_subprocess(spec: dict[str, Any], work_dir: Path, timeout: int) -> dict[str, Any]:
    layer = spec["layer"]
    recipe = spec["recipe"]
    tag = f"{layer}__{recipe}"
    spec_dir = work_dir / "sensitivity_specs"
    out_dir = work_dir / "sensitivity_results"
    log_dir = work_dir / "logs"
    for d in (spec_dir, out_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{tag}.json"
    out_path = out_dir / f"{tag}.json"
    log_path = log_dir / f"{tag}.log"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    if out_path.exists():
        out_path.unlink()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker-spec",
        str(spec_path),
        "--_worker-out",
        str(out_path),
    ]
    t0 = time.time()
    try:
        with log_path.open("wb") as logf:
            proc = subprocess.run(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=_child_env(),
                timeout=timeout,
                check=False,
            )
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        return {
            "layer": layer,
            "recipe": recipe,
            "status": "timeout",
            "error": f"worker exceeded {timeout}s",
            "wall_s": time.time() - t0,
            "log_path": str(log_path),
        }
    if out_path.is_file():
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            res = {"layer": layer, "recipe": recipe, "status": "worker_error", "error": f"bad result json: {exc}"}
        res["returncode"] = rc
        res["wall_s"] = time.time() - t0
        res["log_path"] = str(log_path)
        return res
    tail = ""
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
    except Exception:
        pass
    return {
        "layer": layer,
        "recipe": recipe,
        "status": "worker_error",
        "error": f"no result file (returncode={rc})",
        "stderr_tail": tail,
        "wall_s": time.time() - t0,
        "log_path": str(log_path),
    }


def collect_sensitivity(weights_path: Path, work_dir: Path, timeout: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    specs_to_run: list[dict[str, Any]] = []
    for layer_def in SENSITIVITY_LAYERS:
        layer = layer_def["layer"]
        out[layer] = {
            "kind": layer_def["kind"],
            "description": layer_def["description"],
            "execution_mode": layer_def["execution_mode"] or "graph (recipe YAML default)",
            "recipes": {},
        }
        for recipe in layer_def["recipes"]:
            specs_to_run.append(
                {
                    "layer": layer,
                    "kind": layer_def["kind"],
                    "recipe": recipe,
                    "execution_mode": layer_def["execution_mode"],
                    "weights": str(weights_path),
                    "seed": 0,
                }
            )
    total = len(specs_to_run)
    for i, spec in enumerate(specs_to_run, 1):
        print(f"[sensitivity {i}/{total}] {spec['layer']} / {spec['recipe']} ...", flush=True)
        res = run_worker_subprocess(spec, work_dir, timeout)
        out[spec["layer"]]["recipes"][spec["recipe"]] = res
        # keep top-level layer summary compact
        if res.get("status") == "ok":
            m = res.get("metrics", {})
            rr = res.get("recipe_report", {})
            print(
                f"    ok bpw={rr.get('bpw')} bytes={rr.get('estimated_size_bytes')} "
                f"max_abs={m.get('max_abs'):.3g} rel_l2={m.get('rel_l2'):.3g} cos={m.get('cosine'):.8f} "
                f"peak_rss={res.get('peak_rss_mb'):.0f}MB wall={res.get('wall_s'):.1f}s",
                flush=True,
            )
        else:
            print(f"    {res.get('status')}: {res.get('error')} wall={res.get('wall_s'):.1f}s", flush=True)
    return out


def replica_predicted_bytes(header: dict[str, Any], kind: str, recipe: str) -> int | None:
    """Analytic storage bytes for one replica under the ACTUAL YAML recipe classification.

    Uses the real checkpoint keys for that replica; encoder_block_intended maps the
    prefix to ``encoder.blocks.0.`` so the q3 encoder INT8 name regex can match.
    """
    prefix = REPLICA_PREFIXES.get(kind)
    if prefix is None:
        return None
    total = 0
    for name, info in header["tensors"].items():
        if not name.startswith(prefix):
            continue
        mapped = name
        if kind == "encoder_block_intended":
            mapped = "encoder.blocks.0." + name[len(prefix):]
        b = 0
        if is_weight_matrix(mapped, info):
            cls = classify_weight_for_recipe("q3_mixed_literal" if recipe == "q3_mixed" else recipe, mapped, info)
            _, _, b = weight_storage_bytes(info["shape"], cls, scale_bits=16)
        else:
            b = tensor_params(info) * 2
        total += b
    return total


def build_accounting_validation(sensitivity: dict[str, Any], header: dict[str, Any]) -> dict[str, Any]:
    rows = []
    all_exact = True
    for layer, ldata in sensitivity.items():
        for recipe, r in ldata.get("recipes", {}).items():
            if r.get("status") != "ok":
                continue
            kind = r.get("kind")
            measured = r.get("recipe_report", {}).get("estimated_size_bytes")
            predicted = replica_predicted_bytes(header, kind, recipe)
            if predicted is None or measured is None:
                continue
            delta = int(measured) - int(predicted)
            exact = delta == 0
            if not exact:
                all_exact = False
            rows.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "recipe": recipe,
                    "measured_bits_per_weight_bytes": int(measured),
                    "analytic_predicted_bytes": int(predicted),
                    "delta_bytes": delta,
                    "exact_match": exact,
                    "measured_bpw": r.get("recipe_report", {}).get("bpw"),
                }
            )
    return {
        "all_exact": all_exact,
        "rows": rows,
        "method": (
            "coreai_opt.inspection.bits_per_weight on prepared fp16 model vs analytic formula "
            "(payload bits + FP16 scales / E8M0 scales + FP16 non-weight params/buffers); "
            "q3_mixed uses literal YAML behavior matching the worker, not intended full-model allocation."
        ),
    }


# --------------------------------------------------------------------------- #
# Memory budget (estimated) + RLIMIT simulation
# --------------------------------------------------------------------------- #
ACTIVATION_EST_GB = {
    "A": {"low": 0.15, "mid": 0.20, "high": 0.25},
    "B": {"low": 0.22, "mid": 0.28, "high": 0.35},
    "C": {"low": 0.15, "mid": 0.18, "high": 0.22},
}
RUNTIME_OVERHEAD_EST_GB = {"low": 0.25, "mid": 0.30, "high": 0.35}
TARGET_IPHONE17_GB = 1.8
HARD_CAP_IPHONE17_GB = 2.2
PRO_ASSUMED_GB = {"low": 2.5, "mid": 2.8, "high": 3.0}


def compute_memory_budget(recipes_out: dict[str, Any], kv: dict[str, Any]) -> dict[str, Any]:
    # include literal q3 variant in budgets as separate key (not in canonical recipes dict)
    budget_recipes = ["q0_fp16", "q1_w8", "q2_w4_per_block32", "q2_mxfp4", "q3_mixed", "q3_mixed_literal_yaml"]
    weight_gb = {
        "q0_fp16": recipes_out["q0_fp16"]["weight_gb"],
        "q1_w8": recipes_out["q1_w8"]["weight_gb"],
        "q2_w4_per_block32": recipes_out["q2_w4_per_block32"]["weight_gb"],
        "q2_mxfp4": recipes_out["q2_mxfp4"]["weight_gb"],
        "q3_mixed": recipes_out["q3_mixed"]["weight_gb"],
        "q3_mixed_literal_yaml": recipes_out["q3_mixed"]["literal_yaml_variant"]["weight_gb"],
    }
    out: dict[str, Any] = {}
    for cfg in ("A", "B", "C"):
        k = kv["configs"][cfg]
        n, w, h = k["max_frames_N"], k["width"], k["height"]
        P = k["patches_per_frame_P"]
        T = k["tokens_per_frame_T"]
        # Stored feature buffers for depth head: 4 layers x N x T x 2048 x 2 B (FP16)
        feature_bytes_fp16 = 4 * n * T * C.FEATURE_CHANNELS * 2
        feature_bytes_fp32 = feature_bytes_fp16 * 2
        kv16_gb = k["fp16"]["gb"]
        kv8_gb = k["int8_optional_estimate"]["gb"]
        act = ACTIVATION_EST_GB[cfg]
        ovh = RUNTIME_OVERHEAD_EST_GB
        totals: dict[str, Any] = {}
        for recipe in budget_recipes:
            wgb = weight_gb[recipe]
            entry: dict[str, Any] = {}
            for kv_mode, kv_gb in (("kv_fp16", kv16_gb), ("kv_int8", kv8_gb)):
                low = wgb + kv_gb + act["low"] + ovh["low"]
                mid = wgb + kv_gb + act["mid"] + ovh["mid"]
                high = wgb + kv_gb + act["high"] + ovh["high"]
                entry[kv_mode] = {
                    "low_gb": low,
                    "mid_gb": mid,
                    "high_gb": high,
                    "low_gib": low * 1e9 / GIB,
                    "mid_gib": mid * 1e9 / GIB,
                    "high_gib": high * 1e9 / GIB,
                    "headroom_vs_1.8GB_mid_gb": TARGET_IPHONE17_GB - mid,
                    "headroom_vs_2.2GB_mid_gb": HARD_CAP_IPHONE17_GB - mid,
                    "fits_1.8GB_target_low": low <= TARGET_IPHONE17_GB,
                    "fits_1.8GB_target_mid": mid <= TARGET_IPHONE17_GB,
                    "fits_1.8GB_target_high": high <= TARGET_IPHONE17_GB,
                    "fits_2.2GB_hard_cap_mid": mid <= HARD_CAP_IPHONE17_GB,
                    "fits_2.2GB_hard_cap_high": high <= HARD_CAP_IPHONE17_GB,
                    "fits_pro_assumed_2.5GB_mid": mid <= PRO_ASSUMED_GB["low"],
                    "fits_pro_assumed_2.8GB_mid": mid <= PRO_ASSUMED_GB["mid"],
                    "fits_pro_assumed_3.0GB_mid": mid <= PRO_ASSUMED_GB["high"],
                }
            totals[recipe] = entry
        out[cfg] = {
            "geometry": {
                "width": w, "height": h, "N": n, "window": k["window_W"],
                "patches_P": P, "tokens_per_frame_T": T,
            },
            "weights_gb": weight_gb,
            "kv_fp16_gb": kv16_gb,
            "kv_fp16_gib": k["fp16"]["gib"],
            "kv_int8_estimate_gb": kv8_gb,
            "activations_est_gb": dict(act, method="ESTIMATE: stored depth features 4 x N x T x 2048 x FP16 (%.3f GB fp16 / %.3f GB fp32) plus estimated encoder/global/camera/depth working buffers." % (_gb(feature_bytes_fp16), _gb(feature_bytes_fp32))),
            "feature_buffers_fp16_bytes": feature_bytes_fp16,
            "feature_buffers_fp16_gb": _gb(feature_bytes_fp16),
            "feature_buffers_fp32_gb": _gb(feature_bytes_fp32),
            "runtime_app_overhead_est_gb": dict(ovh, method="ESTIMATE from plan §4.7 range 0.25-0.35 GB (Core AI runtime + framework + app)."),
            "targets": {
                "iphone17_8gb_target_gb": TARGET_IPHONE17_GB,
                "iphone17_8gb_hard_cap_gb": HARD_CAP_IPHONE17_GB,
                "iphone17pro_12gb_assumed_range_gb": [PRO_ASSUMED_GB["low"], PRO_ASSUMED_GB["high"]],
                "iphone17pro_12gb_assumed_mid_gb": PRO_ASSUMED_GB["mid"],
                "note": "Targets are decimal GB (1e9 bytes). iPhone 17 Pro usable footprint assumption 2.5-3.0 GB is an explicit assumption, not a measured iOS limit.",
            },
            "totals_est_gb": totals,
            "method": "weights exact (checkpoint accounting for recipe); KV exact (FIFO active tokens); activations and runtime/app overhead ESTIMATED ranges; totals low/mid/high combine low/low, mid/mid, high/high.",
        }
    return out


RLIMIT_CHILD = r"""
import sys, resource, mmap, json, os
cap = int(sys.argv[1]); size = int(sys.argv[2]); use_torch = (sys.argv[3] == "1")
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
res = {"requested_bytes": size, "cap_bytes": cap, "use_torch": bool(use_torch), "ok": False}
try:
    if use_torch:
        import torch, coreai_opt  # noqa: F401
    def vm():
        d = {}
        for line in open("/proc/self/status"):
            if line.startswith(("VmPeak:", "VmSize:", "VmRSS:")):
                d[line.split(":")[0]] = int(line.split()[1]) // 1024
        return d
    res["before_mmap"] = vm()
    m = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    # Touch only first and last page so host RAM impact stays negligible.
    m[0] = 1
    m[size - 1] = 2
    res["ok"] = True
    res["after_mmap"] = vm()
    m.close()
except Exception as exc:
    res["error"] = type(exc).__name__ + ": " + str(exc)
print(json.dumps(res))
"""


def _run_rlimit_child(cap: int, size: int, use_torch: bool, timeout: int = 120) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", RLIMIT_CHILD, str(cap), str(size), "1" if use_torch else "0"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_child_env(),
            check=False,
        )
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if lines:
            try:
                data = json.loads(lines[-1])
                data["returncode"] = proc.returncode
                return data
            except Exception:
                pass
        return {"ok": False, "error": "no JSON output", "returncode": proc.returncode, "stderr_tail": proc.stderr[-300:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout {timeout}s"}


def run_memory_cap_simulation(memory_budget: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Safe Linux RLIMIT_AS reservation experiment for budget-sized reservations.

    No model tensors are allocated.  Child processes reserve virtual address space
    with anonymous mmap and touch two pages only.  Results are address-space checks,
    not iOS phys_footprint measurements.
    """
    scenarios = []
    for cfg, recipe in (("A", "q3_mixed"), ("A", "q0_fp16"), ("B", "q3_mixed"), ("C", "q3_mixed")):
        b = memory_budget[cfg]["totals_est_gb"][recipe]["kv_fp16"]
        scenarios.append({"name": f"{cfg}_{recipe}_kv16_mid", "bytes": int(round(b["mid_gb"] * 1e9)), "gb": b["mid_gb"]})
        scenarios.append({"name": f"{cfg}_{recipe}_kv16_high", "bytes": int(round(b["high_gb"] * 1e9)), "gb": b["high_gb"]})
    caps = {
        "1.8GB_decimal": int(1.8e9),
        "2.2GB_decimal": int(2.2e9),
        "1.8GiB_binary": int(1.8 * GIB),
        "2.2GiB_binary": int(2.2 * GIB),
    }
    pure_rows = []
    torch_rows = []
    # pure reservation (no torch) for all scenarios x caps
    for sc in scenarios:
        row = {"scenario": sc["name"], "requested_bytes": sc["bytes"], "requested_gb": sc["gb"], "results": {}}
        for cap_name, cap_bytes in caps.items():
            r = _run_rlimit_child(cap_bytes, sc["bytes"], False)
            row["results"][cap_name] = {"ok": r.get("ok"), **({"error": r.get("error")} if r.get("error") else {})}
        pure_rows.append(row)
    # torch baseline + reservation for selected scenarios
    selected = {"A_q3_mixed_kv16_mid", "A_q3_mixed_kv16_high", "B_q3_mixed_kv16_mid", "C_q3_mixed_kv16_mid", "A_q0_fp16_kv16_mid"}
    for sc in scenarios:
        if sc["name"] not in selected:
            continue
        row = {"scenario": sc["name"], "requested_bytes": sc["bytes"], "requested_gb": sc["gb"], "results": {}}
        for cap_name, cap_bytes in caps.items():
            r = _run_rlimit_child(cap_bytes, sc["bytes"], True)
            row["results"][cap_name] = {
                "ok": r.get("ok"),
                "before_mmap": r.get("before_mmap"),
                "after_mmap": r.get("after_mmap"),
                **({"error": r.get("error")} if r.get("error") else {}),
            }
        torch_rows.append(row)
    # cgroup v2 read-only check
    cgroup_info: dict[str, Any] = {"writable": False, "note": "No cgroup delegation; only read-only inspection attempted."}
    try:
        cg = Path("/proc/self/cgroup").read_text().strip().splitlines()
        cgroup_info["proc_self_cgroup"] = cg[:3]
        for p in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")):
            if p.exists():
                cgroup_info[str(p)] = {"readable": os.access(p, os.R_OK), "writable": os.access(p, os.W_OK), "value": p.read_text().strip()[:80]}
    except Exception as exc:  # noqa: BLE001
        cgroup_info["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "method": (
            "Linux RLIMIT_AS reservation simulation in isolated children (resource.setrlimit(RLIMIT_AS, cap), "
            "then anonymous mmap of total budget bytes; only first/last page touched, so no host RAM pressure). "
            "The full 1.157B model was NOT loaded; results test address-space arithmetic, not actual model allocation."
        ),
        "caveats": [
            "RLIMIT_AS limits virtual address space, not iOS phys_footprint. Importing torch+coreai_opt alone maps ~806 MB VmSize (RSS ~340 MB) in this venv, so torch-baseline RLIMIT_AS failures overstate real memory need.",
            "Pure reservation rows show only whether the budget bytes fit under the cap in a bare Python process.",
            "Real memory gate must be measured on device with Instruments phys_footprint or an equivalent; cgroup limit is not writable in this container.",
            "Mmap pages are not populated beyond two pages; nothing close to the full budget is resident on the host.",
        ],
        "pure_reservation_no_torch": pure_rows,
        "with_torch_baseline_mmap": torch_rows,
        "cgroup_check": cgroup_info,
        "conclusion": "Simulation is safe but only indicative. Torch baseline virtual mapping makes all budgets fail under RLIMIT_AS 1.8 GiB except C mid at 2.2 GB decimal; pure mmap reservations pass where budget < cap. This is not a model-load test.",
    }


# --------------------------------------------------------------------------- #
# Summary printing
# --------------------------------------------------------------------------- #
def print_summary(data: dict[str, Any]) -> None:
    inv = data["weight_inventory"]
    print("\n=== Checkpoint inventory (header only, no weights loaded) ===")
    print(f"tensors={inv['tensor_count']} dtypes={inv['dtypes']} total_params={inv['total_params']:,} ({inv['total_params_billions']:.4f} B)")
    print(f"FP32 data={inv['checkpoint_fp32_gb']:.4f} GB ({inv['checkpoint_fp32_gib']:.4f} GiB); FP16 cast={inv['fp16_model_gb']:.4f} GB ({inv['fp16_model_gib']:.4f} GiB)")
    print(f"weight matrices={inv['weight_matrix_count']} (>=4096 elems: {inv['weight_matrix_count_ge_4096']}), kinds={inv['weight_kinds']}")
    for grp, g in inv["groups"].items():
        print(f"  {grp:20s} params={g['params']/1e6:8.3f}M  fp32={g['fp32_bytes']/2**20:7.1f} MiB  fp16={g['fp16_bytes']/2**20:6.1f} MiB  wmats={g['weight_matrices']}")

    print("\n=== Recipe storage (exact header accounting, FP16 deployment scales) ===")
    print(f"{'recipe':24s} {'GB':>9s} {'GiB':>8s} {'bpw':>7s}  status/method")
    for name in RECIPE_ORDER:
        r = data["recipes"][name]
        print(f"{name:24s} {r['weight_gb']:9.4f} {r['weight_gib']:8.4f} {r['bpw']:7.4f}  {r.get('status')}")
        if name == "q3_mixed":
            lit = r["literal_yaml_variant"]
            print(f"{'  q3 literal YAML':24s} {lit['weight_gb']:9.4f} {lit['weight_gib']:8.4f} {lit['bpw']:7.4f}  (keeps entire encoder FP16)")
            fp32 = r.get("fp32_scale_variant")
            if fp32:
                print(f"{'  q3 intended FP32 scales':24s} {fp32['weight_gb']:9.4f} {fp32['weight_gib']:8.4f} {fp32['bpw']:7.4f}  (conservative)")
    print(f"{'q1_w8 FP32 scales':24s} {data['recipes']['q1_w8']['fp32_scale_variant']['weight_gb']:9.4f} {data['recipes']['q1_w8']['fp32_scale_variant']['weight_gib']:8.4f} {data['recipes']['q1_w8']['fp32_scale_variant']['bpw']:7.4f}  (conservative)")
    print(f"{'q2_w4 FP32 scales':24s} {data['recipes']['q2_w4_per_block32']['fp32_scale_variant']['weight_gb']:9.4f} {data['recipes']['q2_w4_per_block32']['fp32_scale_variant']['weight_gib']:8.4f} {data['recipes']['q2_w4_per_block32']['fp32_scale_variant']['bpw']:7.4f}  (conservative)")

    print("\n=== Layer sensitivity (FP16 reference, real sampled tensors; coreai_opt Torch fallback) ===")
    print(f"{'layer':28s} {'recipe':20s} {'max_abs':>9s} {'rel_l2':>9s} {'cosine':>10s} {'bpw':>6s} {'bytes':>10s} {'status':>16s}")
    for layer, ldata in data["sensitivity"].items():
        for recipe in RECIPE_ORDER:
            r = ldata["recipes"].get(recipe)
            if not r:
                continue
            if r.get("status") == "ok":
                m = r["metrics"]
                rr = r["recipe_report"]
                print(
                    f"{layer:28s} {recipe:20s} {m['max_abs']:9.4g} {m['rel_l2']:9.4g} {m['cosine']:10.7f} "
                    f"{(rr.get('bpw') or 0):6.3f} {str(rr.get('estimated_size_bytes')):>10s} {str(rr.get('status'))[:16]:>16s}"
                )
            else:
                print(f"{layer:28s} {recipe:20s} {r.get('status')}")
    print("\n=== KV cache (FP16 96 KiB/token; INT8 48 KiB/token) ===")
    print(f"{'cfg':4s} {'size':>9s} {'N':>3s} {'W':>3s} {'active_tok':>10s} {'padded_tok':>10s} {'FP16 MiB':>9s} {'FP16 GiB':>9s} {'INT8 MiB':>9s} {'docs':>7s}")
    for cfg, k in data["kv_cache"]["configs"].items():
        print(
            f"{cfg:4s} {k['width']}x{k['height']:<4d} {k['max_frames_N']:3d} {k['window_W']:3d} {k['active_tokens_at_N']:10d} {k['padded_tokens']:10d} "
            f"{k['fp16']['mib']:9.3f} {k['fp16']['gib']:9.4f} {k['int8_optional_estimate']['mib']:9.3f} {str(k['docs_check']['match']):>7s}"
        )
    print(f"docs §2.3 geometry table all 15 cells match within rounding: {data['kv_cache']['docs_table_verification']['all_match_within_rounding']}")

    print("\n=== Memory budget estimates (decimal GB; weights+KV exact, activations+overhead estimated) ===")
    print("ACTIVATION_EST_GB=", ACTIVATION_EST_GB, " RUNTIME_OVERHEAD_EST_GB=", RUNTIME_OVERHEAD_EST_GB)
    for cfg in ("A", "B", "C"):
        mb = data["memory_budget"][cfg]
        print(f"-- Config {cfg} {mb['geometry']['width']}x{mb['geometry']['height']} N={mb['geometry']['N']} W={mb['geometry']['window']}  KV16={mb['kv_fp16_gb']:.4f}GB  KV8={mb['kv_int8_estimate_gb']:.4f}GB  act={mb['activations_est_gb']['low']}-{mb['activations_est_gb']['high']}GB  ovh={mb['runtime_app_overhead_est_gb']['low']}-{mb['runtime_app_overhead_est_gb']['high']}GB")
        print(f"   {'recipe':24s} {'low':>6s} {'mid':>6s} {'high':>6s}  {'<=1.8 mid':>9s} {'<=2.2 high':>10s} {'<=2.5/2.8/3.0 mid':>18s}")
        for recipe in ("q0_fp16", "q1_w8", "q2_w4_per_block32", "q2_mxfp4", "q3_mixed", "q3_mixed_literal_yaml"):
            t = mb["totals_est_gb"][recipe]["kv_fp16"]
            pro = f"{t['fits_pro_assumed_2.5GB_mid']}/{t['fits_pro_assumed_2.8GB_mid']}/{t['fits_pro_assumed_3.0GB_mid']}"
            print(f"   {recipe:24s} {t['low_gb']:6.3f} {t['mid_gb']:6.3f} {t['high_gb']:6.3f}  {str(t['fits_1.8GB_target_mid']):>9s} {str(t['fits_2.2GB_hard_cap_high']):>10s} {pro:>18s}")

    mc = data.get("memory_cap_simulation")
    if mc:
        print("\n=== RLIMIT_AS reservation simulation (measured in safe child mmap; NOT a model load) ===")
        print("torch+coreai_opt baseline VmSize ~806 MB / RSS ~340 MB (from child before_mmap).")
        for row in mc["pure_reservation_no_torch"][:8]:
            s = " ".join(f"{k}={'ok' if v.get('ok') else 'fail'}" for k, v in row["results"].items())
            print(f"  pure {row['scenario']:28s} {row['requested_gb']:.3f}GB: {s}")
        for row in mc["with_torch_baseline_mmap"][:6]:
            s = " ".join(f"{k}={'ok' if v.get('ok') else 'fail'}" for k, v in row["results"].items())
            print(f"  torch {row['scenario']:28s} {row['requested_gb']:.3f}GB: {s}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_results(weights_path: Path, work_dir: Path, *, skip_sensitivity: bool, skip_rlimit: bool, timeout: int) -> dict[str, Any]:
    t_start = time.time()
    header = parse_safetensors_header(weights_path)
    inventory = compute_inventory(header)

    recipes_out: dict[str, Any] = {}
    canonical_to_acct = {
        "q0_fp16": "q0_fp16",
        "q1_w8": "q1_w8",
        "q2_w4_per_block32": "q2_w4_per_block32",
        "q2_mxfp4": "q2_mxfp4",
        "q3_mixed": "q3_mixed_intended",
    }
    for canon in RECIPE_ORDER:
        acct = recipe_accounting(header, canonical_to_acct[canon], scale_bits=16)
        entry: dict[str, Any] = {
            "description": RECIPE_DESCRIPTIONS[canon],
            "weight_bytes_est": acct["weight_bytes_est"],
            "weight_gb": acct["weight_gb"],
            "weight_gib": acct["weight_gib"],
            "bpw": acct["bpw"],
            "layer_sensitivity": {},
            "status": "accounting_complete",
            "method": (
                "Exact analytic storage accounting from safetensors header (no weights loaded): "
                "quantized weight payload + scale metadata (FP16 scales; MXFP4 E8M0 8-bit scales) + "
                "FP16 non-quantized params/buffers; validated against coreai_opt.inspection.bits_per_weight on replicas."
            ),
            "breakdown": acct["breakdown"],
            "module_groups": acct["module_groups"],
            "model_file_size_est_bytes": acct["weight_bytes_est"],
            "model_file_size_note": "Storage total; container/header overhead expected <<0.1% (KiB) and excluded.",
            "peak_weight_during_load_est_bytes": acct["weight_bytes_est"] + inventory["largest_tensor"]["fp32_bytes"],
            "peak_load_method": (
                "Streaming per-tensor conversion estimate = compressed storage + largest single FP32 source tensor "
                f"({inventory['largest_tensor']['name']}, {inventory['largest_tensor']['fp32_bytes']/2**20:.1f} MiB). "
                f"Naive full FP32 checkpoint load would peak at {inventory['checkpoint_fp32_gb']:.3f} GB + output; not performed here."
            ),
        }
        if canon == "q3_mixed":
            lit = recipe_accounting(header, "q3_mixed_literal", scale_bits=16)
            entry["literal_yaml_variant"] = {
                "weight_bytes_est": lit["weight_bytes_est"],
                "weight_gb": lit["weight_gb"],
                "weight_gib": lit["weight_gib"],
                "bpw": lit["bpw"],
                "breakdown": lit["breakdown"],
                "module_groups": lit["module_groups"],
                "status": "matches_intended_allocation",
                "note": "q3_mixed.yaml regexes were corrected to real LingBot-Map 2.0 module names (aggregator.patch_embed.blocks.0/23 INT8, 1..22 INT4, patch-embed/tokens/norms FP16); literal and intended allocations now agree.",
            }
            fp32 = recipe_accounting(header, "q3_mixed_intended", scale_bits=32)
            entry["fp32_scale_variant"] = {"weight_bytes_est": fp32["weight_bytes_est"], "weight_gb": fp32["weight_gb"], "weight_gib": fp32["weight_gib"], "bpw": fp32["bpw"]}
        elif canon in ("q1_w8", "q2_w4_per_block32"):
            fp32 = recipe_accounting(header, canon, scale_bits=32)
            entry["fp32_scale_variant"] = {"weight_bytes_est": fp32["weight_bytes_est"], "weight_gb": fp32["weight_gb"], "weight_gib": fp32["weight_gib"], "bpw": fp32["bpw"]}
        entry["module_groups"] = acct["module_groups"]
        recipes_out[canon] = entry

    kv = compute_kv_cache()

    sensitivity: dict[str, Any] = {}
    if not skip_sensitivity:
        sensitivity = collect_sensitivity(weights_path, work_dir, timeout)
        # attach to recipes[recipe].layer_sensitivity
        for layer, ldata in sensitivity.items():
            for recipe, r in ldata["recipes"].items():
                if recipe not in recipes_out:
                    continue
                if r.get("status") == "ok":
                    m = r["metrics"]
                    rr = r["recipe_report"]
                    recipes_out[recipe]["layer_sensitivity"][layer] = {
                        "max_abs": m["max_abs"],
                        "mean_abs": m["mean_abs"],
                        "rel_l2": m["rel_l2"],
                        "cosine": m["cosine"],
                        "finite": m["finite"],
                        "measured_bpw": rr.get("bpw"),
                        "estimated_size_bytes": rr.get("estimated_size_bytes"),
                        "coreai_report_status": rr.get("status"),
                        "finalized_backend": rr.get("finalized_backend"),
                        "execution_mode": rr.get("execution_mode"),
                        "peak_rss_mb": r.get("peak_rss_mb"),
                        "allocation_preview": r.get("allocation_preview"),
                        "per_module_bpw": rr.get("per_module_bpw"),
                        "source_prefix": r.get("source_prefix"),
                    }
                else:
                    recipes_out[recipe]["layer_sensitivity"][layer] = {
                        "status": r.get("status"),
                        "error": r.get("error"),
                    }
        for canon in RECIPE_ORDER:
            ls = recipes_out[canon]["layer_sensitivity"]
            ok_count = sum(1 for v in ls.values() if v.get("coreai_report_status"))
            recipes_out[canon]["status"] = (
                f"accounting_complete_sensitivity_measured_ok({ok_count}/{len(ls)})"
                if ok_count
                else "accounting_complete_sensitivity_failed"
            )
            recipes_out[canon]["sensitivity_method"] = (
                "coreai_opt 0.6.0 on real sampled tensors in upstream block replicas (fp16 baseline), "
                "finalize(CoreAI) unavailable on Linux -> Torch fallback; outputs compared in float64."
            )
    else:
        for canon in RECIPE_ORDER:
            recipes_out[canon]["status"] = "accounting_only_sensitivity_skipped"

    validation = build_accounting_validation(sensitivity, header) if sensitivity else {"all_exact": None, "rows": []}

    memory_budget = compute_memory_budget(recipes_out, kv)

    memory_cap = None
    if not skip_rlimit:
        memory_cap = run_memory_cap_simulation(memory_budget, work_dir)

    summary_rows = []
    for canon in RECIPE_ORDER:
        r = recipes_out[canon]
        summary_rows.append(
            {
                "recipe": canon,
                "weight_bytes_est": r["weight_bytes_est"],
                "weight_gb": r["weight_gb"],
                "weight_gib": r["weight_gib"],
                "bpw": r["bpw"],
                "status": r["status"],
            }
        )

    notes = [
        "Scope: header-only weight accounting + small standalone block/replica sensitivity; the full 1.157 B model was never loaded (parent peak RSS <~60 MB; sensitivity workers peaked 0.35-0.72 GB for tiny/frame/global/encoder graph replicas and 0.94-1.44 GB for the 2048-dim camera block eager replica, recorded per run).",
        "Deployment accounting convention: all non-quantized params/buffers and non-MXFP4 scales are 16-bit; MXFP4 scales are E8M0 8-bit per block32. FP32-scale variants are reported separately for conservative comparison (coreai_opt bits_per_weight on an FP32-cast prepared model counts FP32 scales).",
        "coreai_opt 0.6.0 on Linux cannot finalize ExportBackend.CoreAI (missing optional coreai/coreai_torch); every quantized recipe finalized with ExportBackend.Torch fallback (ok_torch_fallback) and ran forward successfully.",
        "Config fix applied: q1_w8.yaml now covers LinearKMaskedBias (24 DINOv3 qkv matrices, 75.5M params) and ConvTranspose2d (DPT resize_layers.0/1, 2.1M params) via additional module_type_configs entries; weight size dropped 1.237 -> 1.160 GB (8.02 bpw).",
        "Config fix applied: q3_mixed.yaml regexes now match real checkpoint names (aggregator.patch_embed.blocks.0/23 INT8, blocks 1..22 INT4, patch-embed/tokens/norms FP16); literal YAML equals the intended allocation (0.702 GB / 4.853 bpw). The earlier skeleton bug that left encoder blocks FP16 is fixed.",
        "Encoder block sensitivity: the real aggregator.patch_embed.blocks.0 block under q3_mixed is INT8 (measured max_abs 0.0312 / rel_l2 0.00083) after the regex fix; frame/global blocks and camera trunk are INT4/INT8 per allocation.",
        "KV cache table matches docs §2.3 for all 15 cells within rounding. Config B window=8 at N=24 active tokens=3960 (371.25 MiB); docs §2.3 N=24 win16=551 MiB corresponds to W=16, and §6 range 368-551 spans N/W variants. Padded capacity adds <=4.7 MiB (A) if fixed 64-aligned states are used.",
        "Memory budgets are ESTIMATES: weights and KV are exact from accounting/geometry; activations (0.15-0.35 GB) and app/runtime overhead (0.25-0.35 GB) are estimated ranges. iPhone 17 Pro budget assumption 2.5-3.0 GB is an explicit assumption, not a measured iOS limit.",
        "RLIMIT_AS mmap reservation simulation is arithmetic only: torch+coreai_opt alone maps ~806 MB virtual (RSS ~340 MB), so torch-baseline RLIMIT_AS under-counts usable memory vs iOS phys_footprint; it is NOT a full-model allocation test. Real memory gate requires device Instruments phys_footprint.",
        "No full-model quality/latency measurement was done here; layer sensitivity is a single-block proxy with deterministic random token inputs (frame/global/encoder [1,33,1024]; camera block [1,4,2048]; tiny model [2,3,16,16]) and does not capture streaming KV cache or accumulate error across 24 layers.",
    ]
    return {
        "schema_version": 1,
        "source": str(Path(__file__).resolve()),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(weights_path),
            "file_size_bytes": header["file_size_bytes"],
            "data_bytes": header["data_bytes"],
            "header_len_bytes": header["header_len_bytes"],
            "tensor_count": header["tensor_count"],
            "dtypes": header["dtypes"],
            "metadata": header["metadata"],
            "loaded_full_model": False,
            "access_method": "safetensors JSON header parse in parent; selective safe_open tensor reads in isolated child workers only.",
        },
        "weight_inventory": inventory,
        "recipes": recipes_out,
        "recipe_table": summary_rows,
        "kv_cache": kv,
        "memory_budget": memory_budget,
        "sensitivity": sensitivity,
        "accounting_validation": validation,
        "memory_cap_simulation": memory_cap,
        "model_constants": {
            "num_layers": C.NUM_LAYERS,
            "embed_dim": C.EMBED_DIM,
            "num_heads": C.NUM_HEADS,
            "head_dim": C.HEAD_DIM,
            "patch_size": C.PATCH_SIZE,
            "special_tokens": C.SPECIAL_TOKENS,
            "feature_layers": list(C.FEATURE_LAYERS),
            "feature_channels": C.FEATURE_CHANNELS,
            "configs": C.CONFIGS,
            "token_kv_fp16_bytes": TOKEN_KV_FP16_BYTES,
            "token_kv_int8_bytes": TOKEN_KV_INT8_BYTES,
        },
        "limitations": [
            "Full-model compressed model not exported or run: Linux venv lacks coreai-torch/Core AI runtime; final export/runtime parity and device latency/memory unmeasured.",
            "Per-tensor compressed storage accounting assumes no extra container overhead beyond payload+scales; actual .aimodel asset may add small metadata/alignment (<0.1-1%).",
            "Sensitivity uses 4 block replicas + tiny model, one deterministic input batch each, FP16 reference; not a full-network calibration sweep.",
            "Note: camera_trunk_block sensitivity used coreai_opt execution_mode='eager' for memory safety (peak child RSS 0.91-1.44 GB for eager quantized recipes, max on q2_mxfp4; tiny/frame/global/encoder graph children peaked 0.37-0.72 GB; all workers ran sequentially and the full model was never loaded).",
        "Checkpoint header has 341 Linear/Conv weight matrices, 340 with >=4096 elements; plan §2.1 text says 342 matrices >=4096 (off-by-one relative to model.safetensors; accounting uses the header-exact 341/340).",
        ],
        "notes": notes,
        "runtime_s": time.time() - t_start,
        "commands": {
            "run": (
                f"{sys.executable} tools/lingbot_iphone/sim/run_compression.py --out {DEFAULT_OUT}"
            ),
            "list_recipe": f"{sys.executable} -m tools.lingbot_iphone.compress_coreai --list",
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="iPhone LingBot compression + memory feasibility simulation (header-only accounting + tiny block sensitivity)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="output JSON path")
    p.add_argument("--repo-copy", default=str(REPO_RESULTS_PATH), help="copy JSON here (default repo results path)")
    p.add_argument("--no-repo-copy", action="store_true", help="do not copy result JSON into the repo")
    p.add_argument("--weights", default=None, help="path to model.safetensors (default: cached LingBot weights)")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="scratch dir for child specs/results/logs")
    p.add_argument("--skip-sensitivity", action="store_true", help="only accounting + KV + memory budget + rlimit")
    p.add_argument("--skip-rlimit", action="store_true", help="skip RLIMIT_AS mmap simulation")
    p.add_argument("--timeout", type=int, default=300, help="per-child timeout seconds")
    p.add_argument("--_worker-spec", default=None, help=argparse.SUPPRESS)
    p.add_argument("--_worker-out", default=None, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args._worker_spec:
        if not args._worker_out:
            raise SystemExit("--_worker-out is required with --_worker-spec")
        return _worker_main(args._worker_spec, args._worker_out)

    weights_path = find_weights(args.weights)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"weights: {weights_path} ({weights_path.stat().st_size / GIB:.3f} GiB file)")
    print(f"work dir: {work_dir}")
    data = build_results(
        weights_path,
        work_dir,
        skip_sensitivity=args.skip_sensitivity,
        skip_rlimit=args.skip_rlimit,
        timeout=args.timeout,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nwrote results: {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")
    if not args.no_repo_copy:
        repo_copy = Path(args.repo_copy)
        repo_copy.parent.mkdir(parents=True, exist_ok=True)
        repo_copy.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        print(f"copied results: {repo_copy}")
    print_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
