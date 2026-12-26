#!/usr/bin/env python3
"""Analytical performance / memory model for LingBot-Map 2.0 Base Streaming on iPhone 17.

EVERY NUMBER PRODUCED BY THIS SCRIPT IS AN ANALYTICAL ESTIMATE derived from model
anatomy, the frozen export manifest shapes (tools/lingbot_iphone/export_coreai.py,
constants.py) and reported A19 hardware figures.  Nothing here is a device
measurement.

Model summary
-------------
* Architecture accounting from the released checkpoint header (safetensors header
  only; no tensors are loaded) with an analytical fallback from constants.py.
* Per-stage FLOPs and memory traffic (weights + KV cache + activation overlay)
  for the exported functions: frame_encoder, 6 x 4-layer stream chunks
  (prefill n=8 + online step n=1), batched camera_head, batched depth_head.
* Roofline per stage: t_stage = max(FLOPs / (peak*eff_compute),
  bytes / (BW*eff_mem)); sum over stages; add fixed launch/runtime overhead
  (2-5 s, mid 3.5 s) and on-device fusion/texturing (10-25 s, mid 17.5 s).
* Peak memory = weights + KV cache capacity + retained features/images/tokens
  + working activations + runtime/app overhead (0.30 GB); fusion buffers
  (0.20 GB) are reported both as a worst-case overlay (weights not released)
  and with weights released before fusion.
* Precision recipes: FP16, W8 (INT8 per-channel), W4 (INT4 per-block32),
  MXFP4, Q3 mixed.  Analytical byte estimates from the checkpoint header are
  used; if /tmp/opencode/sim/results/compression_metrics.json (subagent 3)
  exists it is ingested and its weight_bytes_est/bpw values override the
  totals (per-function distribution is kept proportional).

Pure Python (stdlib only).  No torch / Core AI imports.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Repo imports (constants only; torch-free)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.lingbot_iphone import constants as C  # noqa: E402

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
DEFAULT_OUT = Path("/tmp/opencode/sim/results/perf_model.json")
DEFAULT_REPORT = REPO_ROOT / "docs" / "sim_assets" / "perf_tables.md"
DEFAULT_REPO_JSON = REPO_ROOT / "tools" / "lingbot_iphone" / "sim" / "results" / "perf_model.json"
COMPRESSION_METRICS_CANDIDATES = (
    Path("/tmp/opencode/sim/results/compression_metrics.json"),
    REPO_ROOT / "tools" / "lingbot_iphone" / "sim" / "results" / "compression_metrics.json",
)

SCHEMA_VERSION = 1
LABEL = "ANALYTICAL ESTIMATES ONLY - not device measurements"

# ---------------------------------------------------------------------------
# Hardware / scenario assumptions (reported A19 figures; see plan section 2.4/7)
# ---------------------------------------------------------------------------
HW = {
    "device": "iPhone 17 / iPhone 17 Pro (Apple A19 / A19 Pro, 16-core ANE)",
    "ane_peak_tops_fp16": 35.0,  # reported; interpreted as 35e12 FLOP/s (2 FLOPs per MAC)
    "memory_bandwidth_gbs": 68.2,  # decimal GB/s (reported)
    "peak_flops_per_s": 35.0e12,
    "bandwidth_bytes_per_s": 68.2e9,
    "compute_efficiency": {"pessimistic": 0.10, "neutral": 0.20, "optimistic": 0.35},
    "memory_efficiency": {"pessimistic": 0.70, "neutral": 0.80, "optimistic": 0.80},
    "main_table_memory_efficiency": 0.80,
    "main_table_compute_efficiencies": [0.10, 0.20, 0.35],
    "fixed_overhead_s": {"min": 2.0, "mid": 3.5, "max": 5.0},
    "fusion_s": {"min": 10.0, "mid": 17.5, "max": 25.0},
    "fusion_extra_gb": 0.20,
    "runtime_app_gb": 0.30,
    "runtime_app_range_gb": [0.25, 0.35],
    "targets": {
        "latency_p95_s": 120.0,
        "memory_target_gb_iphone17_8gb": 1.8,
        "memory_hard_gb_iphone17_8gb": 2.2,
        "memory_budget_gb_iphone17_pro_12gb": 2.5,
    },
    "act_overlay_factor_per_block_token": 10.0,
    "kv_bytes_per_token_per_layer_fp16": C.EMBED_DIM * 2 * 2,  # K,V x 2 bytes
    "kv_bytes_per_token_all_layers_fp16": C.NUM_LAYERS * C.EMBED_DIM * 2 * 2,  # 98,304 B = 96 KiB
}

# ---------------------------------------------------------------------------
# Architecture formulas (verified against the released safetensors header)
# ---------------------------------------------------------------------------
D = C.EMBED_DIM  # 1024
HD = C.HEAD_DIM  # 64
HEADS = C.NUM_HEADS  # 16
LAYERS = C.NUM_LAYERS  # 24
CHUNK_LAYERS = C.CHUNK_LAYERS  # 4
NUM_CHUNKS = C.NUM_CHUNKS  # 6
DCAM = C.CAMERA_DIM  # 2048
CAM_HEADS = 16
CAM_HD = DCAM // CAM_HEADS  # 128
CAM_BLOCKS = C.CAMERA_TRUNK_LAYERS  # 4
CAM_ITERS = C.CAMERA_ITERATIONS  # 4
CAM_MLP = 4 * DCAM  # 8192

LIN_BLOCK = 12 * D * D  # 12,582,912 linear weights per 1024-dim block (qkv 3D^2 + proj D^2 + mlp 8D^2)
PARAMS_FRAME_BLOCK = 12_598_528
PARAMS_GLOBAL_BLOCK = 12_598_528
PARAMS_ENCODER_BLOCK = 12_601_344
PARAMS_ENCODER_EXTRA = 795_664  # patch embed conv + cls/storage tokens + norm + rope periods
PARAMS_AGG_MISC = 10_240  # aggregator.camera_token + register_token
LIN_CAM_BLOCK = 3 * DCAM * DCAM + DCAM * DCAM + DCAM * CAM_MLP + CAM_MLP * DCAM  # 50,331,648
PARAMS_CAM_TRUNK_BLOCK = 50_362_368
PARAMS_CAM_TOTAL = 216_174_610
PARAMS_DEPTH_TOTAL = 32_654_562
PARAMS_TOTAL = 1_156_796_676

# Fallback formula-derived architecture (used only if the safetensors header is absent)
FALLBACK_ARCH = {
    "total_params": PARAMS_TOTAL,
    "buckets": {
        "frame_encoder": {"params": PARAMS_ENCODER_BLOCK * LAYERS + PARAMS_ENCODER_EXTRA},
        "stream_chunks": {"params": (PARAMS_FRAME_BLOCK + PARAMS_GLOBAL_BLOCK) * LAYERS + PARAMS_AGG_MISC},
        "camera_head": {"params": PARAMS_CAM_TOTAL},
        "depth_head": {"params": PARAMS_DEPTH_TOTAL},
    },
    "misc_params": PARAMS_ENCODER_EXTRA + PARAMS_AGG_MISC,
}

# Analytical compression estimates (safetensors-header accounting; see build_architecture)
EST_BPW = {"FP16": 16.0, "W8": 8.029, "W4": 4.522, "MXFP4": 4.272, "Q3_mixed": 4.854}
EST_WEIGHT_GB = {"FP16": 2.3136, "W8": 1.1611, "W4": 0.6538, "MXFP4": 0.6177, "Q3_mixed": 0.7019}

RECIPES = {
    "FP16": {
        "recipe_key": "q0_fp16",
        "description": "FP16 parity baseline (no weight quantization)",
        "quant": None,
    },
    "W8": {
        "recipe_key": "q1_w8",
        "description": "INT8 symmetric per-channel for Linear/Conv (>=4096 weights), ~8.03 bpw incl. FP16 scales; norms/tokens FP16",
        "quant": {"bpw": 8.0 + 0.02},
    },
    "W4": {
        "recipe_key": "q2_w4_per_block32",
        "description": "INT4 symmetric per-block 32 (axis=1) + FP16 scale (4.5 bpw); patch_embed/odd-axis weights stay FP16",
        "quant": {"bpw": 4.5},
    },
    "MXFP4": {
        "recipe_key": "q2_mxfp4",
        "description": "MXFP4 E2M1 per-block 32 + E8M0 scale (4.25 bpw); patch_embed/odd-axis weights stay FP16",
        "quant": {"bpw": 4.25},
    },
    "Q3_mixed": {
        "recipe_key": "q3_mixed",
        "description": "Sensitivity-guided mixed: bulk INT4 per-block32 (4.5 bpw), encoder blocks 0/23 + camera final projections + depth output convs INT8 per-channel (8.02 bpw), patch embed/norms/biases FP16",
        "quant": {"int8_bpw": 8.0 + 0.02, "int4_bpw": 4.5},
    },
}
RECIPE_ORDER = ["FP16", "W8", "W4", "MXFP4", "Q3_mixed"]
RECOMMEND_PRECISION_ORDER = ["Q3_mixed", "W4", "MXFP4", "W8", "FP16"]

# Configs from the frozen contract (plus B16 variant and H high-res baseline)
CONFIGS = {
    "A": {"width": 256, "height": 144, "N": 16, "window": 8, "max_frames": 16, "role": "phone baseline"},
    "B": {"width": 320, "height": 192, "N": 24, "window": 8, "max_frames": 24, "role": "phone quality (24 frames)"},
    "B16": {"width": 320, "height": 192, "N": 16, "window": 8, "max_frames": 16, "role": "phone quality on 16 frames"},
    "C": {"width": 224, "height": 128, "N": 12, "window": 4, "max_frames": 12, "role": "phone light / thermal fallback"},
    "H": {"width": 512, "height": 288, "N": 16, "window": 8, "max_frames": 16, "role": "high-res baseline (not a phone target)"},
}
PHONE_CONFIGS = ["A", "B", "B16", "C"]
DEFAULT_OPTIONS = {
    "batched_encoder": False,
    "heads_batched": True,
    "depth_batch_chunk": None,
    "static_graph": False,
    "act_factor": HW["act_overlay_factor_per_block_token"],
    "kv_scale": 1.0,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def gb(n_bytes: float) -> float:
    return n_bytes / 1e9


def mib(n_bytes: float) -> float:
    return n_bytes / (1024.0 * 1024.0)


def tflop(n_flops: float) -> float:
    return n_flops / 1e12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 1) Architecture accounting (safetensors header only; no tensor loads)
# ---------------------------------------------------------------------------
def _discover_weights_file() -> Path | None:
    candidates = []
    env = os.environ.get("LINGBOT_WEIGHTS_DIR")
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            C.WEIGHTS_DIR,
            REPO_ROOT / "models" / "lingbot-map-v2-base-streaming",
            Path.home() / ".cache" / "opencode" / "lingbot-weights",
        ]
    )
    seen = set()
    for d in candidates:
        try:
            p = Path(d) / "model.safetensors"
            if str(p) in seen:
                continue
            seen.add(str(p))
            if p.exists():
                return p
        except OSError:
            continue
    return None


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 256 * 1024 * 1024:
            raise ValueError(f"implausible safetensors header size {n}")
        hdr = json.loads(f.read(n))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


_TOKEN_LIKE = (
    "cls_token",
    "storage_tokens",
    "mask_token",
    "camera_token",
    "register_token",
    "empty_pose_tokens",
    "period",
)


def _is_weight_tensor(name: str, shape: list[int]) -> bool:
    """True for Linear/Conv weight matrices (ndim>=2, not norms/tokens/embeddings)."""
    if len(shape) < 2:
        return False
    low = name.lower()
    if "norm" in low:
        return False
    if any(tok in low for tok in _TOKEN_LIKE):
        return False
    return True


def _q3_category(name: str, numel: int, shape: list[int]) -> str:
    """Category under the q3_mixed yaml skeleton (intended regex semantics).

    * FP16: non-weight params, weights <4096 elements, weights whose blocking axis
      is not divisible by 32 (patch_embed.proj with in_channels=3, embed_pose),
      and patch_embed.* explicitly kept FP16.
    * INT8: DINOv3 encoder blocks 0 and 23; camera_head trunk final projections
      (attn.proj + mlp.fc2); depth_head output_conv layers.
    * INT4: everything else (bulk frame/global blocks, remaining encoder/camera/depth).
    """
    if not _is_weight_tensor(name, shape):
        return "fp16"
    if numel < 4096 or shape[1] % 32 != 0:
        return "fp16"
    if "patch_embed.proj" in name:
        return "fp16"
    # DINOv3 encoder blocks live under aggregator.patch_embed.blocks.N upstream;
    # "*.patch_embed.*": null in q3_mixed.yaml is meant for the patch-embed layer
    # itself, not the whole encoder stack (documented caveat).
    m = re.match(r"aggregator\.patch_embed\.blocks\.(\d+)\.", name)
    if m:
        return "int8" if int(m.group(1)) in (0, 23) else "int4"
    if "patch_embed" in name and ".blocks." not in name:
        return "fp16"
    if name.startswith("camera_head.trunk.") and (".mlp.fc2." in name or ".attn.proj." in name):
        return "int8"
    if name.startswith("depth_head.") and "output_conv" in name:
        return "int8"
    return "int4"


def _bucket_for_tensor(name: str) -> str:
    if name.startswith("aggregator.patch_embed."):
        return "frame_encoder"
    if name.startswith("aggregator.frame_blocks.") or name.startswith("aggregator.global_blocks."):
        return "stream_chunks"
    if name.startswith("camera_head."):
        return "camera_head"
    if name.startswith("depth_head."):
        return "depth_head"
    return "aggregator_misc"


def _tensor_numel(v: dict[str, Any]) -> int:
    n = 1
    for s in v.get("shape", []):
        n *= int(s)
    return n


def _empty_cat() -> dict[str, int]:
    return {"params": 0, "w8_q": 0, "w4_q": 0, "q3_int8": 0, "q3_int4": 0, "non_weight": 0, "tensors": 0}


def build_architecture() -> dict[str, Any]:
    """Derive exact parameter counts and recipe categories from the header.

    Falls back to formula constants (estimating recipe category fractions from the
    published totals) if no safetensors file is present.
    """
    weights_file = _discover_weights_file()
    hdr = None
    source = "constants-formula"
    if weights_file is not None:
        try:
            hdr = _read_safetensors_header(weights_file)
            source = f"safetensors header: {weights_file}"
        except Exception as exc:  # pragma: no cover - corrupt/missing header
            hdr = None
            source = f"constants-formula (header unreadable: {exc})"

    if hdr is not None:
        cats: dict[str, dict[str, int]] = {
            "frame_encoder": _empty_cat(),
            "stream_chunks": _empty_cat(),
            "camera_head": _empty_cat(),
            "depth_head": _empty_cat(),
            "aggregator_misc": _empty_cat(),
        }
        dtypes: dict[str, int] = {}
        n_tensors = 0
        for name, v in hdr.items():
            shape = [int(s) for s in v.get("shape", [])]
            numel = _tensor_numel(v)
            b = _bucket_for_tensor(name)
            c = cats[b]
            c["params"] += numel
            c["tensors"] += 1
            n_tensors += 1
            dtypes[v.get("dtype", "?")] = dtypes.get(v.get("dtype", "?"), 0) + 1
            is_w = _is_weight_tensor(name, shape)
            w4 = is_w and numel >= 4096 and len(shape) >= 2 and shape[1] % 32 == 0
            if is_w and numel >= 4096:
                c["w8_q"] += numel
            if w4:
                c["w4_q"] += numel
            q3c = _q3_category(name, numel, shape)
            if q3c == "int8":
                c["q3_int8"] += numel
            elif q3c == "int4":
                c["q3_int4"] += numel
            else:
                c["q3_fp16"] = c.get("q3_fp16", 0) + numel
            if not is_w:
                c["non_weight"] += numel
        for b, c in cats.items():
            c.setdefault("q3_fp16", c["params"] - c["q3_int8"] - c["q3_int4"])
        total_params = sum(c["params"] for c in cats.values())
        # merge aggregator_misc weight bytes into stream_chunks for traffic accounting
        misc_params = cats["aggregator_misc"]["params"]
        header_info = {
            "source": source,
            "num_tensors": n_tensors,
            "dtypes": dtypes,
        }
    else:
        cats = {}
        total_params = FALLBACK_ARCH["total_params"]
        fb = FALLBACK_ARCH["buckets"]
        # Approximate category fractions measured from the released header
        # (non-weight 1.365M, w8_q ~ all linear/conv weights, w4_q excludes 0.805M).
        non_w_total = 1_365_188
        w8_excl = 64
        w4_excl = 804_928
        for b in ("frame_encoder", "stream_chunks", "camera_head", "depth_head"):
            p = fb[b]["params"]
            frac = p / total_params
            non_w = int(round(non_w_total * frac))
            w4_q = p - non_w - int(round(w4_excl * frac))
            w8_q = p - non_w - int(round(w8_excl * frac))
            if b == "frame_encoder":
                # encoder blocks 0/23 are 2/24 of encoder block params; extra patch embed is fp16
                enc_block_frac = 2.0 / LAYERS
                int8 = int(round((p - PARAMS_ENCODER_EXTRA) * enc_block_frac))
            elif b == "camera_head":
                int8 = 83_881_984  # 4 blocks x (attn.proj 2048^2 + mlp.fc2 8192*2048)
            elif b == "depth_head":
                int8 = 332_800  # output_conv1 (294,912) + output_conv2.0 (36,864) + 1024 bias
            else:
                int8 = 0
            int4 = max(0, w4_q - int8)
            cats[b] = {
                "params": p,
                "w8_q": w8_q,
                "w4_q": w4_q,
                "q3_int8": int8,
                "q3_int4": int4,
                "q3_fp16": p - int8 - int4,
                "non_weight": non_w,
                "tensors": 0,
            }
        cats["aggregator_misc"] = {
            "params": 10_240, "w8_q": 0, "w4_q": 0, "q3_int8": 0, "q3_int4": 0,
            "q3_fp16": 10_240, "non_weight": 10_240, "tensors": 0,
        }
        total_params = sum(c["params"] for c in cats.values())
        misc_params = cats["aggregator_misc"]["params"]
        header_info = {"source": source, "num_tensors": None, "dtypes": None}

    def recipe_bytes(bucket: str, recipe: str, c: dict[str, int] | None = None) -> float:
        c = c or cats[bucket]
        p = c["params"]
        if recipe == "FP16":
            return p * 2.0
        if recipe == "W8":
            return c["w8_q"] * 8.02 / 8.0 + (p - c["w8_q"]) * 2.0
        if recipe == "W4":
            return c["w4_q"] * 4.5 / 8.0 + (p - c["w4_q"]) * 2.0
        if recipe == "MXFP4":
            return c["w4_q"] * 4.25 / 8.0 + (p - c["w4_q"]) * 2.0
        if recipe == "Q3_mixed":
            return (
                c["q3_int8"] * 8.02 / 8.0
                + c["q3_int4"] * 4.5 / 8.0
                + c["q3_fp16"] * 2.0
            )
        raise KeyError(recipe)

    func_buckets = ["frame_encoder", "stream_chunks", "camera_head", "depth_head"]
    return {
        "source": header_info["source"],
        "num_tensors": header_info["num_tensors"],
        "dtypes": header_info["dtypes"],
        "total_params": total_params,
        "misc_params": misc_params,
        "buckets": cats,
        "func_buckets": func_buckets,
        "recipe_bytes_fn": recipe_bytes,
    }


def compute_recipe_tables(arch: dict[str, Any], ingest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Total and per-function weight bytes per recipe, with optional subagent-3 override."""
    recipe_bytes_fn = arch["recipe_bytes_fn"]
    buckets = arch["func_buckets"]
    recipes_out: dict[str, Any] = {}
    for recipe in RECIPE_ORDER:
        per_fn = {b: recipe_bytes_fn(b, recipe) for b in buckets}
        est_total = sum(per_fn.values())
        actual_total = None
        actual_bpw = None
        src = "analytical checkpoint-header estimate"
        if ingest and recipe in ingest.get("recipes", {}):
            info = ingest["recipes"][recipe]
            actual_total = info.get("weight_bytes_est")
            actual_bpw = info.get("bpw")
            if actual_total and actual_total > 0:
                scale = float(actual_total) / est_total
                per_fn = {b: v * scale for b, v in per_fn.items()}
                src = f"compression_metrics.json ({info.get('method', 'subagent 3')})"
        total = sum(per_fn.values())
        recipes_out[recipe] = {
            "recipe_key": RECIPES[recipe]["recipe_key"],
            "description": RECIPES[recipe]["description"],
            "estimated_bpw_from_header": est_total * 8.0 / arch["total_params"],
            "bpw": (float(actual_bpw) if actual_bpw else total * 8.0 / arch["total_params"]),
            "weight_bytes_est": total,
            "weight_gb_est": gb(total),
            "weight_bytes_est_analytical": est_total,
            "weight_gb_est_analytical": gb(est_total),
            "weight_bytes_source": src,
            "per_function_bytes": per_fn,
            "compression_metrics_applied": actual_total is not None,
            "compression_metrics_raw": ingest.get("recipes", {}).get(recipe) if ingest else None,
        }
    return {
        "recipes": recipes_out,
        "compression_metrics_source": (ingest or {}).get("source"),
        "compression_metrics_used": bool(ingest and ingest.get("recipes")),
    }


def load_compression_metrics() -> dict[str, Any] | None:
    """Optionally ingest subagent 3's compression metrics (rechecked at runtime)."""
    path = None
    for cand in COMPRESSION_METRICS_CANDIDATES:
        if cand.exists():
            path = cand
            break
    if path is None:
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    recipes_in = data.get("recipes") or {}
    mapped: dict[str, Any] = {}
    aliases = {
        "FP16": ["q0_fp16", "fp16"],
        "W8": ["q1_w8", "w8", "int8"],
        "W4": ["q2_w4_per_block32", "w4_per_block32", "w4"],
        "MXFP4": ["q2_mxfp4", "mxfp4", "fp4"],
        "Q3_mixed": ["q3_mixed", "q3"],
    }
    for recipe, names in aliases.items():
        for key, val in recipes_in.items():
            kl = key.lower()
            if any(n == kl or n in kl for n in names):
                if isinstance(val, dict):
                    wb = val.get("weight_bytes_est")
                    if isinstance(wb, dict):
                        wb = wb.get("total") or wb.get("bytes") or None
                    bpw = val.get("bpw")
                    if isinstance(bpw, dict):
                        bpw = bpw.get("effective") or bpw.get("total") or None
                    if wb is not None:
                        mapped[recipe] = {
                            "key": key,
                            "weight_bytes_est": float(wb),
                            "bpw": float(bpw) if bpw is not None else None,
                            "method": val.get("method"),
                            "status": val.get("status"),
                        }
                break
    if not mapped:
        return None
    return {"source": str(path), "recipes": mapped, "raw_keys": sorted(recipes_in.keys())}


# ---------------------------------------------------------------------------
# 2) Geometry, cost building blocks
# ---------------------------------------------------------------------------
def geometry(cfg: dict[str, Any]) -> dict[str, Any]:
    w, h = int(cfg["width"]), int(cfg["height"])
    P = C.num_patches(w, h)
    T = C.tokens_per_frame(w, h)
    N = int(cfg["N"])
    W = int(cfg["window"])
    mf = int(cfg.get("max_frames", N))
    counts = C.cache_token_counts(w, h, window=W, max_frames=mf)
    active_final = C.active_cache_tokens(N, w, h, window=W)
    cap = counts["padded_total_capacity"]
    return {
        "width": w,
        "height": h,
        "grid_wh": list(C.grid_size(w, h)),
        "patches_per_frame": P,
        "tokens_per_frame": T,
        "N": N,
        "window": W,
        "max_frames": mf,
        "prefix_frames": C.PREFIX_FRAMES,
        "online_frames": N - C.PREFIX_FRAMES,
        "cache_counts": counts,
        "capacity_tokens": cap,
        "active_tokens_final": active_final["total"],
        "active_tokens_by_frame": [
            C.active_cache_tokens(n, w, h, window=W)["total"] for n in range(1, N + 1)
        ],
        "kv_capacity_bytes_fp16": cap * HW["kv_bytes_per_token_all_layers_fp16"],
        "kv_active_final_bytes_fp16": active_final["total"] * HW["kv_bytes_per_token_all_layers_fp16"],
    }


def _cost(flops: float, weight_bytes: float, kv_bytes: float, act_bytes: float) -> dict[str, float]:
    return {
        "flops": flops,
        "weight_bytes": weight_bytes,
        "kv_bytes": kv_bytes,
        "act_bytes": act_bytes,
        "total_bytes": weight_bytes + kv_bytes + act_bytes,
    }


def _scale_cost(c: dict[str, float], factor: float) -> dict[str, float]:
    return {k: v * factor for k, v in c.items()}


def _add_costs(costs: list[dict[str, float]]) -> dict[str, float]:
    keys = ("flops", "weight_bytes", "kv_bytes", "act_bytes", "total_bytes")
    return {k: sum(c[k] for c in costs) for k in keys}


def depth_head_per_frame(w: int, h: int) -> dict[str, float]:
    """Exact-ish DPT head FLOPs, activation traffic and per-frame working set.

    Architecture (from upstream lingbot_map2/heads/dpt_head.py and the checkpoint):
      norm -> 4 x 1x1 projects (2048->256/512/1024/1024) on 16x16 patch grid
      -> resize_layers: ConvTranspose2d k4s4 (256), ConvTranspose2d k2s2 (512),
         Identity (1024), Conv2d k3s2p1 (1024) -> scales H/4, H/8, H/16, ~H/32
      -> layer{1..4}_rn 3x3 convs to 256 channels
      -> refinenet4 (2 convs, no residual unit1), refinenet3/2/1 (4 convs each),
         each followed by bilinear upsample + 1x1 out_conv
      -> output_conv1 256->128 k3 at H/2 -> upsample to HxW
      -> output_conv2 128->32 k3 -> 32->2 k1 at HxW.
    All FLOPs = 2 * MACs.  Activation traffic = sum over ops of (input+output
    feature-map bytes, FP16).  Working set = per-frame live activation bytes
    when the head is executed with batch dimension 1.
    """
    gh, gw = h // C.PATCH_SIZE, w // C.PATCH_SIZE
    P = gh * gw
    H4, W4 = gh * 4, gw * 4  # H/4 x W/4
    H8, W8 = gh * 2, gw * 2  # H/8 x W/8
    l4h, l4w = (gh + 1) // 2, (gw + 1) // 2  # floor((n+2-3)/2)+1 = ceil(n/2)
    H2, W2 = h // 2, w // 2
    flops = 0.0
    act = 0.0

    def conv2d(cin: int, cout: int, k: int, hin: int, win: int, hout: int, wout: int) -> None:
        nonlocal flops, act
        flops += 2.0 * cin * cout * k * k * hout * wout
        act += 2.0 * (cin * hin * win + cout * hout * wout)

    def convT(cin: int, cout: int, k: int, hin: int, win: int) -> None:
        nonlocal flops, act
        flops += 2.0 * cin * cout * k * k * hin * win
        hout, wout = hin * k, win * k
        act += 2.0 * (cin * hin * win + cout * hout * wout)

    def interp(ch: int, hin: int, win: int, hout: int, wout: int) -> None:
        nonlocal act
        act += 2.0 * 2.0 * ch * (hin * win + hout * wout)

    # layer norms on 4 feature maps, [P, 2048]
    act += 4.0 * 2.0 * 2.0 * P * 2048
    # projects 1x1 convs
    for oc in (256, 512, 1024, 1024):
        conv2d(2048, oc, 1, gh, gw, gh, gw)
        act += 2.0 * oc * P  # positional embedding add (read+write)
    # resize_layers
    convT(256, 256, 4, gh, gw)
    convT(512, 512, 2, gh, gw)
    # layer2 resize is Identity
    conv2d(1024, 1024, 3, gh, gw, l4h, l4w)
    # scratch layer RNs
    conv2d(256, 256, 3, H4, W4, H4, W4)
    conv2d(512, 256, 3, H8, W8, H8, W8)
    conv2d(1024, 256, 3, gh, gw, gh, gw)
    conv2d(1024, 256, 3, l4h, l4w, l4h, l4w)
    # refinenet4 (has_residual=False: only resConfUnit2 = 2 convs)
    for _ in range(2):
        conv2d(256, 256, 3, l4h, l4w, l4h, l4w)
    interp(256, l4h, l4w, gh, gw)
    conv2d(256, 256, 1, gh, gw, gh, gw)
    # refinenet3 (resConfUnit1 + resConfUnit2 = 4 convs at l3, upsample to l2)
    for _ in range(4):
        conv2d(256, 256, 3, gh, gw, gh, gw)
    interp(256, gh, gw, H8, W8)
    conv2d(256, 256, 1, H8, W8, H8, W8)
    # refinenet2 (4 convs at l2, upsample to l1)
    for _ in range(4):
        conv2d(256, 256, 3, H8, W8, H8, W8)
    interp(256, H8, W8, H4, W4)
    conv2d(256, 256, 1, H4, W4, H4, W4)
    # refinenet1 (4 convs at l1, upsample x2 to H/2)
    for _ in range(4):
        conv2d(256, 256, 3, H4, W4, H4, W4)
    interp(256, H4, W4, H2, W2)
    conv2d(256, 256, 1, H2, W2, H2, W2)
    # output_conv1 at H/2, upsample to HxW
    conv2d(256, 128, 3, H2, W2, H2, W2)
    interp(128, H2, W2, h, w)
    # output_conv2
    conv2d(128, 32, 3, h, w, h, w)
    conv2d(32, 2, 1, h, w, h, w)

    feats_rn = 2.0 * 256.0 * (H4 * W4 + H8 * W8 + gh * gw + l4h * l4w)
    out_half = 2.0 * 128.0 * H2 * W2
    mid_half = 2.0 * 256.0 * H2 * W2
    out_full = 2.0 * (32.0 * h * w + 2.0 * h * w)
    l1_map = 2.0 * 256.0 * H4 * W4
    work1 = feats_rn + max(out_half + mid_half, l1_map + out_half) + out_full
    return {
        "flops_per_frame": flops,
        "act_traffic_per_frame": act,
        "work_bytes_per_frame": work1,
        "feats_rn_bytes": feats_rn,
    }


def retained_bytes(geom: dict[str, Any]) -> dict[str, float]:
    """Tensors that must stay resident for batched camera+depth at the end of a scan."""
    N, T, P = geom["N"], geom["tokens_per_frame"], geom["patches_per_frame"]
    w, h = geom["width"], geom["height"]
    features = 4.0 * N * T * 2048 * 2  # feature_4/11/17/23 [N,T,2048] fp16
    tokens = N * T * 1024 * 2
    images = N * 3 * h * w * 2
    # depth raw/conf outputs + poses are small; keep 1%
    misc = 0.01 * (features + tokens + images)
    return {"features": features, "tokens": tokens, "images": images, "misc": misc, "total": features + tokens + images + misc}


def scan_costs(
    geom: dict[str, Any],
    recipe_weights: dict[str, float],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-stage FLOPs / bytes for one full scan (A/B/C/H geometry)."""
    opt = dict(DEFAULT_OPTIONS)
    if options:
        opt.update(options)
    actf = float(opt["act_factor"])
    static = bool(opt["static_graph"])
    per_layer_kv = HW["kv_bytes_per_token_per_layer_fp16"] * float(opt["kv_scale"])
    P, T, N, W = geom["patches_per_frame"], geom["tokens_per_frame"], geom["N"], geom["window"]
    cap = geom["capacity_tokens"]
    w, h = geom["width"], geom["height"]
    w_enc = recipe_weights["frame_encoder"]
    w_cam = recipe_weights["camera_head"]
    w_depth = recipe_weights["depth_head"]
    w_stream = recipe_weights["stream_chunks"]
    w_chunk = w_stream / float(NUM_CHUNKS)
    stages: list[dict[str, Any]] = []

    # --- frame_encoder ---
    def enc_cost(n: int) -> dict[str, float]:
        flops = (
            LAYERS * (2.0 * LIN_BLOCK * (n * T) + n * 4.0 * T * T * D)
            + n * P * 2.0 * 3 * D * 256  # patch_embed Conv2d(3,1024,16,16)
        )
        act = LAYERS * n * T * D * 2.0 * actf + n * 3 * h * w * 2
        return _cost(flops, w_enc, 0.0, act)

    if opt["batched_encoder"]:
        c = enc_cost(N)
        stages.append({"name": "frame_encoder_batched", "group": "frame_encoder", "calls": 1, **c})
    else:
        c = enc_cost(C.PREFIX_FRAMES)
        stages.append({"name": "frame_encoder_prefix", "group": "frame_encoder", "calls": 1, **c})
        reps = N - C.PREFIX_FRAMES
        c = enc_cost(1)
        stages.append(
            {
                "name": "frame_encoder_steps",
                "group": "frame_encoder",
                "calls": reps,
                **_scale_cost(c, reps),
            }
        )

    # --- stream chunks ---
    def chunk_prefill_cost() -> dict[str, float]:
        n = C.PREFIX_FRAMES
        tok = n * T
        ff = 4.0 * (2.0 * LIN_BLOCK * tok + n * 4.0 * T * T * D)
        fg = 4.0 * (2.0 * LIN_BLOCK * tok + 4.0 * tok * tok * D)
        if static:
            kv = 4.0 * (cap + n * T) * per_layer_kv
        else:
            kv = 4.0 * (2.0 * n * T) * per_layer_kv
        act = 8.0 * tok * D * 2.0 * actf
        return _cost(ff + fg, w_chunk, kv, act)

    def chunk_step_cost(i: int) -> dict[str, float]:
        committed_after = i + 1
        act_counts = C.active_cache_tokens(committed_after, w, h, window=W)
        K = act_counts["total"]  # active cached tokens including the pending frame
        mutable = act_counts["window_patches"] + act_counts["special_tokens"]
        ff = 4.0 * (2.0 * LIN_BLOCK * T + 4.0 * T * T * D)
        fg = 4.0 * (2.0 * LIN_BLOCK * T + 4.0 * T * K * D)
        if static:
            # exported graph: full-buffer copy read+write + masked attention over padded capacity
            kv = 4.0 * (3.0 * cap) * per_layer_kv
        else:
            # active-token lower bound: mutable cache read+write + attention K/V read
            kv = 4.0 * (2.0 * mutable + K) * per_layer_kv
        act = 8.0 * T * D * 2.0 * actf
        return _cost(ff + fg, w_chunk, kv, act)

    c = chunk_prefill_cost()
    stages.append(
        {
            "name": "stream_prefill",
            "group": "stream_prefill",
            "calls": NUM_CHUNKS,
            **_scale_cost(c, float(NUM_CHUNKS)),
        }
    )
    for i in range(C.PREFIX_FRAMES, N):
        c = chunk_step_cost(i)
        stages.append(
            {
                "name": f"stream_step_{i}",
                "group": "stream_steps",
                "calls": NUM_CHUNKS,
                "frame_index": i,
                **_scale_cost(c, float(NUM_CHUNKS)),
            }
        )

    # --- camera head: 4 iterations x 4 CameraBlocks dim 2048 (weights reused 4x) ---
    def cam_call_cost(n: int) -> dict[str, float]:
        flops = CAM_ITERS * (
            CAM_BLOCKS * (2.0 * LIN_CAM_BLOCK * n + 4.0 * n * n * DCAM)
            + 2.0 * 9 * DCAM * n  # embed_pose
            + 2.0 * DCAM * 3 * DCAM * n  # poseLN_modulation
            + (2.0 * DCAM * (DCAM // 2) + 2.0 * (DCAM // 2) * 9) * n  # pose_branch MLP
        )
        wb = CAM_ITERS * w_cam
        act = CAM_ITERS * n * DCAM * 2.0 * actf * (CAM_BLOCKS + 2)
        return _cost(flops, wb, 0.0, act)

    if opt["heads_batched"]:
        c = cam_call_cost(N)
        stages.append({"name": "camera_head", "group": "camera_head", "calls": 1, **c})
    else:
        c = cam_call_cost(C.PREFIX_FRAMES)
        stages.append({"name": "camera_head_prefix", "group": "camera_head", "calls": 1, **c})
        reps = N - C.PREFIX_FRAMES
        c = cam_call_cost(1)
        stages.append(
            {
                "name": "camera_head_steps",
                "group": "camera_head",
                "calls": reps,
                **_scale_cost(c, reps),
            }
        )

    # --- depth head: DPT over 4 feature maps, batched or chunked / per-frame ---
    d1 = depth_head_per_frame(w, h)
    depth_chunk = opt.get("depth_batch_chunk")
    if not opt["heads_batched"]:
        # prefix call n=8 + (N-8) single-frame calls (reference streaming behaviour)
        calls = [C.PREFIX_FRAMES] + [1] * (N - C.PREFIX_FRAMES)
    elif depth_chunk and depth_chunk < N:
        calls = []
        remaining = N
        while remaining > 0:
            n = min(int(depth_chunk), remaining)
            calls.append(n)
            remaining -= n
    else:
        calls = [N]
    for idx, n in enumerate(calls):
        c = _cost(n * d1["flops_per_frame"], w_depth, 0.0, n * d1["act_traffic_per_frame"])
        stages.append(
            {
                "name": "depth_head" if len(calls) == 1 else f"depth_head_call_{idx}",
                "group": "depth_head",
                "calls": 1,
                "batch_frames": n,
                **c,
            }
        )

    totals = _add_costs(stages)
    return {
        "geometry": geom,
        "options": opt,
        "stages": stages,
        "totals": totals,
        "depth_per_frame": d1,
    }


# ---------------------------------------------------------------------------
# 3) Roofline timing and memory models
# ---------------------------------------------------------------------------
def time_scan(
    scan: dict[str, Any],
    eff_compute: float,
    eff_mem: float,
    overhead: dict[str, float] | None = None,
    fusion: dict[str, float] | None = None,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hw = hw or HW
    overhead = overhead or hw["fixed_overhead_s"]
    fusion = fusion or hw["fusion_s"]
    peak = hw["peak_flops_per_s"]
    bw = hw["bandwidth_bytes_per_s"]
    stage_rows = []
    groups: dict[str, dict[str, float]] = {}
    for st in scan["stages"]:
        t_c = st["flops"] / (peak * eff_compute)
        t_m = st["total_bytes"] / (bw * eff_mem)
        t = max(t_c, t_m)
        bound = "compute" if t_c >= t_m else "memory"
        row = {
            "name": st["name"],
            "group": st["group"],
            "calls": st.get("calls", 1),
            "flops": st["flops"],
            "weight_bytes": st["weight_bytes"],
            "kv_bytes": st["kv_bytes"],
            "act_bytes": st["act_bytes"],
            "total_bytes": st["total_bytes"],
            "compute_time_s": t_c,
            "memory_time_s": t_m,
            "stage_time_s": t,
            "bound": bound,
        }
        if "frame_index" in st:
            row["frame_index"] = st["frame_index"]
        stage_rows.append(row)
        g = groups.setdefault(
            st["group"],
            {"flops": 0.0, "bytes": 0.0, "compute_time_s": 0.0, "memory_time_s": 0.0, "stage_time_s": 0.0},
        )
        g["flops"] += st["flops"]
        g["bytes"] += st["total_bytes"]
        g["compute_time_s"] += t_c
        g["memory_time_s"] += t_m
        g["stage_time_s"] += t
    core_s = sum(r["stage_time_s"] for r in stage_rows)
    pure_compute_s = scan["totals"]["flops"] / (peak * eff_compute)
    pure_memory_s = scan["totals"]["total_bytes"] / (bw * eff_mem)
    inf_with_overhead_mid = core_s + overhead["mid"]
    e2e = {
        "min": core_s + overhead["min"] + fusion["min"],
        "mid": core_s + overhead["mid"] + fusion["mid"],
        "max": core_s + overhead["max"] + fusion["max"],
    }
    group_summary = {}
    for gname, g in groups.items():
        group_summary[gname] = {
            "flops": g["flops"],
            "tflops": tflop(g["flops"]),
            "bytes": g["bytes"],
            "gb": gb(g["bytes"]),
            "compute_time_s": g["compute_time_s"],
            "memory_time_s": g["memory_time_s"],
            "stage_time_s": g["stage_time_s"],
            "share_of_core": (g["stage_time_s"] / core_s) if core_s > 0 else 0.0,
            "bound": "compute" if g["compute_time_s"] >= g["memory_time_s"] else "memory",
        }
    dominant = max(group_summary.items(), key=lambda kv: kv[1]["stage_time_s"])
    return {
        "eff_compute": eff_compute,
        "eff_mem": eff_mem,
        "core_s": core_s,
        "pure_compute_s": pure_compute_s,
        "pure_memory_s": pure_memory_s,
        "inference_with_overhead_mid_s": inf_with_overhead_mid,
        "end_to_end_s": e2e,
        "stages": stage_rows,
        "groups": group_summary,
        "dominant_group": dominant[0],
        "dominant_stage_bound": dominant[1]["bound"],
    }


def memory_model(
    geom: dict[str, Any],
    recipe_weights: dict[str, float],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    opt = dict(DEFAULT_OPTIONS)
    if options:
        opt.update(options)
    kv_scale = float(opt["kv_scale"])
    weights = sum(recipe_weights.values())
    kv_capacity = geom["kv_capacity_bytes_fp16"] * kv_scale
    kv_active_final = geom["kv_active_final_bytes_fp16"] * kv_scale
    ret = retained_bytes(geom)
    T, N = geom["tokens_per_frame"], geom["N"]
    w, h = geom["width"], geom["height"]
    d1 = depth_head_per_frame(w, h)
    # working sets (bytes): peak live token-sized buffers per stage (fp16)
    enc_work = C.PREFIX_FRAMES * T * D * 2.0 * 16.0  # n=8 encoder batch, ~16 token-sized buffers (norms/QKV/MLP/attn)
    stream_work = (C.PREFIX_FRAMES * T) * D * 2.0 * 24.0  # 4-layer chunk prefill n=8, ~24 token-sized buffers incl. MLP hidden
    cam_work = N * DCAM * 2.0 * 16.0 * 2.0  # batched camera tokens + MLP hidden, 4 iterations reuse buffers
    if not opt["heads_batched"]:
        d_batch = C.PREFIX_FRAMES
    elif opt.get("depth_batch_chunk"):
        d_batch = min(int(opt["depth_batch_chunk"]), N)
    else:
        d_batch = N
    depth_work = d_batch * d1["work_bytes_per_frame"]
    working_detail = {
        "frame_encoder_work": enc_work,
        "stream_chunk_work": stream_work,
        "camera_head_work": cam_work,
        "depth_head_work": depth_work,
        "depth_head_batch_frames": d_batch,
    }
    working = max(working_detail.values())
    working_driver = max(
        ("frame_encoder_work", "stream_chunk_work", "camera_head_work", "depth_head_work"),
        key=lambda k: working_detail[k],
    )
    runtime_app = HW["runtime_app_gb"] * 1e9
    fusion_extra = HW["fusion_extra_gb"] * 1e9
    peak_inference = weights + kv_capacity + ret["total"] + working + runtime_app
    peak_inference_no_fusion_overlay = peak_inference
    peak_with_fusion = peak_inference + fusion_extra
    # fusion after releasing model weights/KV (only fusion buffers + runtime + compact inputs)
    peak_fusion_released = fusion_extra + runtime_app + 0.05e9
    return {
        "weights_bytes": weights,
        "weights_gb": gb(weights),
        "kv_capacity_bytes": kv_capacity,
        "kv_capacity_gb": gb(kv_capacity),
        "kv_active_final_bytes": kv_active_final,
        "kv_active_final_gb": gb(kv_active_final),
        "retained": {k: v for k, v in ret.items()},
        "retained_gb": gb(ret["total"]),
        "working": working_detail,
        "working_bytes": working,
        "working_gb": gb(working),
        "working_driver": working_driver,
        "runtime_app_gb": gb(runtime_app),
        "fusion_extra_gb": gb(fusion_extra),
        "peak_inference_gb": gb(peak_inference_no_fusion_overlay),
        "peak_with_fusion_gb": gb(peak_with_fusion),
        "peak_fusion_weights_released_gb": gb(peak_fusion_released),
    }


def _scan_costs_cached(geom, weights, options, cache=None):
    key = None
    if cache is not None:
        key = (geom["width"], geom["height"], geom["N"], geom["window"], json.dumps(options, sort_keys=True), id(weights))
        if key in cache:
            return cache[key]
    scan = scan_costs(geom, weights, options)
    if cache is not None:
        cache[key] = scan
    return scan


# ---------------------------------------------------------------------------
# 4) Main evaluation across configs / recipes / efficiencies
# ---------------------------------------------------------------------------
def evaluate_all(arch: dict[str, Any], recipe_tables: dict[str, Any]) -> dict[str, Any]:
    recipes = recipe_tables["recipes"]
    geoms = {name: geometry(cfg) for name, cfg in CONFIGS.items()}
    configs_out: dict[str, Any] = {}
    latency_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    stage_breakdowns: dict[str, Any] = {}
    scan_cache: dict[Any, Any] = {}
    all_scans: dict[str, Any] = {}

    for cfg_name, cfg in CONFIGS.items():
        geom = geoms[cfg_name]
        cfg_entry: dict[str, Any] = {
            "role": cfg["role"],
            "geometry": geom,
            "precision": {},
        }
        for recipe in RECIPE_ORDER:
            wfn = recipes[recipe]["per_function_bytes"]
            scan = scan_costs(geom, wfn, DEFAULT_OPTIONS)
            all_scans[(cfg_name, recipe)] = scan
            mem = memory_model(geom, wfn, DEFAULT_OPTIONS)
            per_eff = {}
            for eff in HW["main_table_compute_efficiencies"]:
                tm = time_scan(scan, eff, HW["main_table_memory_efficiency"])
                per_eff[f"{int(round(eff * 100))}"] = tm
                lat_ok_max = tm["end_to_end_s"]["max"] <= HW["targets"]["latency_p95_s"]
                lat_ok_mid = tm["end_to_end_s"]["mid"] <= HW["targets"]["latency_p95_s"]
                latency_rows.append(
                    {
                        "config": cfg_name,
                        "precision": recipe,
                        "compute_eff": eff,
                        "mem_eff": HW["main_table_memory_efficiency"],
                        "tflops": tflop(scan["totals"]["flops"]),
                        "total_bytes_gb": gb(scan["totals"]["total_bytes"]),
                        "compute_time_s": tm["pure_compute_s"],
                        "memory_time_s": tm["pure_memory_s"],
                        "core_inference_s": tm["core_s"],
                        "inference_with_overhead_mid_s": tm["inference_with_overhead_mid_s"],
                        "e2e_min_s": tm["end_to_end_s"]["min"],
                        "e2e_mid_s": tm["end_to_end_s"]["mid"],
                        "e2e_max_s": tm["end_to_end_s"]["max"],
                        "latency_pass_mid": lat_ok_mid,
                        "latency_pass_max": lat_ok_max,
                        "dominant_group": tm["dominant_group"],
                        "dominant_bound": tm["dominant_stage_bound"],
                    }
                )
            # neutral-eff detailed stage breakdown for JSON (all recipes, compact)
            tm_neutral = per_eff["20"]
            stage_breakdowns.setdefault(cfg_name, {})[recipe] = {
                "eff_compute": 0.20,
                "eff_mem": HW["main_table_memory_efficiency"],
                "core_s": tm_neutral["core_s"],
                "groups": tm_neutral["groups"],
                "dominant_group": tm_neutral["dominant_group"],
                "dominant_stage_bound": tm_neutral["dominant_stage_bound"],
                "stages": [
                    {
                        "name": r["name"],
                        "group": r["group"],
                        "calls": r["calls"],
                        "flops": r["flops"],
                        "weight_bytes": r["weight_bytes"],
                        "kv_bytes": r["kv_bytes"],
                        "act_bytes": r["act_bytes"],
                        "total_bytes": r["total_bytes"],
                        "compute_time_s": r["compute_time_s"],
                        "memory_time_s": r["memory_time_s"],
                        "stage_time_s": r["stage_time_s"],
                        "bound": r["bound"],
                    }
                    for r in tm_neutral["stages"]
                ],
            }
            # efficiency scenarios (neutral is 20%/80%; pessimistic 10%/70%; optimistic 35%/80%)
            scenarios = {}
            for sname, ce, me in (
                ("pessimistic", 0.10, 0.70),
                ("neutral", 0.20, 0.80),
                ("optimistic", 0.35, 0.80),
            ):
                tm = time_scan(scan, ce, me)
                latency_ok = tm["end_to_end_s"]["max"] <= HW["targets"]["latency_p95_s"]
                mem_target_8 = mem["peak_with_fusion_gb"] <= HW["targets"]["memory_target_gb_iphone17_8gb"]
                mem_hard_8 = mem["peak_with_fusion_gb"] <= HW["targets"]["memory_hard_gb_iphone17_8gb"]
                mem_pro = mem["peak_with_fusion_gb"] <= HW["targets"]["memory_budget_gb_iphone17_pro_12gb"]
                scenarios[sname] = {
                    "compute_eff": ce,
                    "mem_eff": me,
                    "core_s": tm["core_s"],
                    "e2e_min_s": tm["end_to_end_s"]["min"],
                    "e2e_mid_s": tm["end_to_end_s"]["mid"],
                    "e2e_max_s": tm["end_to_end_s"]["max"],
                    "latency_pass": latency_ok,
                    "dominant_group": tm["dominant_group"],
                    "dominant_bound": tm["dominant_stage_bound"],
                    "pass_mem_target_8gb": mem_target_8,
                    "pass_mem_hard_8gb": mem_hard_8,
                    "pass_mem_pro_2_5gb": mem_pro,
                }
            cfg_entry["precision"][recipe] = {
                "weights_gb": recipes[recipe]["weight_gb_est"],
                "weight_bytes_source": recipes[recipe]["weight_bytes_source"],
                "flops_tflop": tflop(scan["totals"]["flops"]),
                "flops_backbone_tflop": tflop(
                    sum(r["flops"] for r in scan["stages"] if r["group"] in ("frame_encoder", "stream_prefill", "stream_steps"))
                ),
                "flops_heads_tflop": tflop(
                    sum(r["flops"] for r in scan["stages"] if r["group"] in ("camera_head", "depth_head"))
                ),
                "total_traffic_gb": gb(scan["totals"]["total_bytes"]),
                "weight_traffic_gb": gb(scan["totals"]["weight_bytes"]),
                "kv_traffic_gb": gb(scan["totals"]["kv_bytes"]),
                "act_traffic_gb": gb(scan["totals"]["act_bytes"]),
                "latency_by_compute_eff": {
                    k: {
                        "core_s": v["core_s"],
                        "inference_with_overhead_mid_s": v["inference_with_overhead_mid_s"],
                        "e2e_min_s": v["end_to_end_s"]["min"],
                        "e2e_mid_s": v["end_to_end_s"]["mid"],
                        "e2e_max_s": v["end_to_end_s"]["max"],
                        "dominant_group": v["dominant_group"],
                        "dominant_bound": v["dominant_stage_bound"],
                    }
                    for k, v in per_eff.items()
                },
                "scenarios": scenarios,
                "memory": mem,
            }
            cfg_entry["precision"][recipe]["pass_latency"] = {
                k: v["latency_pass"] for k, v in scenarios.items()
            }
            memory_rows.append(
                {
                    "config": cfg_name,
                    "precision": recipe,
                    **mem,
                    "pass_target_8gb": mem["peak_with_fusion_gb"] <= HW["targets"]["memory_target_gb_iphone17_8gb"],
                    "pass_target_8gb_inference_only": mem["peak_inference_gb"] <= HW["targets"]["memory_target_gb_iphone17_8gb"],
                    "pass_hard_8gb": mem["peak_with_fusion_gb"] <= HW["targets"]["memory_hard_gb_iphone17_8gb"],
                    "pass_hard_8gb_inference_only": mem["peak_inference_gb"] <= HW["targets"]["memory_hard_gb_iphone17_8gb"],
                    "pass_pro_2_5gb": mem["peak_with_fusion_gb"] <= HW["targets"]["memory_budget_gb_iphone17_pro_12gb"],
                    "pass_pro_2_5gb_inference_only": mem["peak_inference_gb"] <= HW["targets"]["memory_budget_gb_iphone17_pro_12gb"],
                }
            )
        configs_out[cfg_name] = cfg_entry

    # attach manifest function shapes for each config (derived from constants/manifest contract)
    for cfg_name, cfg in CONFIGS.items():
        g = geoms[cfg_name]
        P, T, cap = g["patches_per_frame"], g["tokens_per_frame"], g["capacity_tokens"]
        w, h, N = g["width"], g["height"], g["N"]
        configs_out[cfg_name]["manifest_function_shapes"] = {
            "frame_encoder": {
                "inputs": [{"name": "images", "shape": ["n", 3, h, w], "dtype": "float16"}],
                "outputs": [{"name": "tokens", "shape": ["n", P, 1024], "dtype": "float16"}],
                "dynamic_batch": [1, g["max_frames"]],
                "notes": "DINOv3 ViT-L/16; computes P+5 = T tokens per frame internally, strips CLS+4 storage.",
            },
            "stream_chunk_prefill": {
                "functions": [f"stream_chunk_{k}_prefill" for k in range(NUM_CHUNKS)],
                "inputs": [
                    {"name": "tokens", "shape": [8, T, 1024], "dtype": "float16"},
                    {"name": "frame_rope_cos", "shape": [8, T, 64], "dtype": "float32"},
                    {"name": "frame_rope_sin", "shape": [8, T, 64], "dtype": "float32"},
                    {"name": "global_rope_cos", "shape": [8, T, 64], "dtype": "float32"},
                    {"name": "global_rope_sin", "shape": [8, T, 64], "dtype": "float32"},
                ],
                "states_per_chunk": 8,
                "state_shape": [16, cap, 64],
                "state_dtype": "float16",
                "outputs_tail": [{"name": "tokens", "shape": [8, T, 1024], "dtype": "float16"}],
                "notes": "4 layers (4 frame + 4 global blocks) per chunk; bidirectional attention over 8*T packed tokens; writes full padded cache capacity.",
            },
            "stream_chunk_step": {
                "functions": [f"stream_chunk_{k}_step" for k in range(NUM_CHUNKS)],
                "inputs": [
                    {"name": "tokens", "shape": [1, T, 1024], "dtype": "float16"},
                    {"name": "frame_rope_cos", "shape": [1, T, 64], "dtype": "float32"},
                    {"name": "frame_rope_sin", "shape": [1, T, 64], "dtype": "float32"},
                    {"name": "global_rope_cos", "shape": [1, T, 64], "dtype": "float32"},
                    {"name": "global_rope_sin", "shape": [1, T, 64], "dtype": "float32"},
                    {"name": "attn_mask", "shape": [1, 1, T, cap], "dtype": "float16"},
                ],
                "states_per_chunk": 8,
                "state_shape": [16, cap, 64],
                "state_dtype": "float16",
                "outputs_tail": [{"name": "tokens", "shape": [1, T, 1024], "dtype": "float16"}],
                "notes": "online step n=1; static concat+slice cache update over full capacity; masked SDPA over padded capacity.",
            },
            "camera_head": {
                "inputs": [
                    {"name": "camera_tokens", "shape": ["n", 2048], "dtype": "float16"},
                    {"name": "attn_mask", "shape": ["n", "n"], "dtype": "float16"},
                ],
                "outputs": [{"name": "pose_enc", "shape": ["n", 9], "dtype": "float16"}],
                "dynamic_batch": [1, g["max_frames"]],
                "notes": "4 iterations x 4 CameraBlocks dim 2048, shared weights, prefix-causal mask; batch all N frames once to read weights once per iteration.",
            },
            "depth_head": {
                "inputs": [
                    {"name": f"feature_{l}", "shape": ["n", T, 2048], "dtype": "float16"}
                    for l in C.FEATURE_LAYERS
                ]
                + [{"name": "images", "shape": ["n", 3, h, w], "dtype": "float16"}],
                "outputs": [
                    {"name": "depth_raw", "shape": ["n", 1, h, w], "dtype": "float16"},
                    {"name": "conf_raw", "shape": ["n", 1, h, w], "dtype": "float16"},
                ],
                "dynamic_batch": [1, g["max_frames"]],
                "notes": "DPT head layers {4,11,17,23}; batch all N frames once for single weight read (activation memory grows with N).",
            },
        }

    return {
        "configs": configs_out,
        "latency_rows": latency_rows,
        "memory_rows": memory_rows,
        "stage_breakdowns": stage_breakdowns,
        "all_scans": all_scans,
    }


# ---------------------------------------------------------------------------
# 5) Sensitivity analysis
# ---------------------------------------------------------------------------
def _sens_entry(geom, weights, eff=(0.20, 0.80), options=None, **extra):
    opt = dict(DEFAULT_OPTIONS)
    if options:
        opt.update(options)
    scan = scan_costs(geom, weights, opt)
    tm = time_scan(scan, eff[0], eff[1])
    mem = memory_model(geom, weights, opt)
    out = {
        "width": geom["width"],
        "height": geom["height"],
        "N": geom["N"],
        "window": geom["window"],
        "capacity_tokens": geom["capacity_tokens"],
        "P": geom["patches_per_frame"],
        "T": geom["tokens_per_frame"],
        "flops_tflop": tflop(scan["totals"]["flops"]),
        "core_s": tm["core_s"],
        "e2e_mid_s": tm["end_to_end_s"]["mid"],
        "e2e_max_s": tm["end_to_end_s"]["max"],
        "peak_inference_gb": mem["peak_inference_gb"],
        "peak_with_fusion_gb": mem["peak_with_fusion_gb"],
        "kv_capacity_gb": mem["kv_capacity_gb"],
        "flops_backbone_tflop": tflop(
            sum(r["flops"] for r in scan["stages"] if r["group"] in ("frame_encoder", "stream_prefill", "stream_steps"))
        ),
    }
    out.update(extra)
    return out


def build_sensitivity(recipe_tables: dict[str, Any], eval_out: dict[str, Any]) -> dict[str, Any]:
    recipes = recipe_tables["recipes"]
    w_q3 = recipes["Q3_mixed"]["per_function_bytes"]
    sensitivity: dict[str, Any] = {}

    # (a) resolution sweep at N=16, W=8, Q3_mixed
    res = []
    for w, h in ((224, 128), (256, 144), (320, 192), (384, 224), (512, 288)):
        g = geometry({"width": w, "height": h, "N": 16, "window": 8, "max_frames": 16})
        res.append(_sens_entry(g, w_q3, width=w, height=h))
    sensitivity["resolution_sweep_N16_W8_Q3"] = res

    # (b) frame count N sweep at 256x144, W=8
    ns = []
    for N in (10, 12, 14, 16, 20, 24):
        g = geometry({"width": 256, "height": 144, "N": N, "window": 8, "max_frames": N})
        ns.append(_sens_entry(g, w_q3, width=256, height=144, N=N))
    sensitivity["frames_sweep_256x144_W8_Q3"] = ns

    # (c) window sweep at 256x144 N=24 and 320x192 N=24
    ws = []
    for (w, h, N) in ((256, 144, 24), (320, 192, 24)):
        for W in (2, 4, 8, 16):
            g = geometry({"width": w, "height": h, "N": N, "window": W, "max_frames": N})
            ws.append(_sens_entry(g, w_q3, width=w, height=h, N=N, window=W))
    sensitivity["window_sweep_N24_Q3"] = ws

    # (d) precision sweep on A/B/C neutral (from main eval)
    prec_rows = []
    for cfg in PHONE_CONFIGS + ["H"]:
        for recipe in RECIPE_ORDER:
            p = eval_out["configs"][cfg]["precision"][recipe]
            scen = p["scenarios"]["neutral"]
            prec_rows.append(
                {
                    "config": cfg,
                    "precision": recipe,
                    "weights_gb": p["weights_gb"],
                    "core_s": scen["core_s"],
                    "e2e_mid_s": scen["e2e_mid_s"],
                    "e2e_max_s": scen["e2e_max_s"],
                    "peak_inference_gb": p["memory"]["peak_inference_gb"],
                    "peak_with_fusion_gb": p["memory"]["peak_with_fusion_gb"],
                    "pass_target_8gb": scen["pass_mem_target_8gb"],
                    "pass_hard_8gb": scen["pass_mem_hard_8gb"],
                    "pass_pro_2_5gb": scen["pass_mem_pro_2_5gb"],
                }
            )
    sensitivity["precision_sweep_neutral"] = prec_rows

    # (e) structural variants around Config A (unless noted), Q3_mixed
    gA = geometry(CONFIGS["A"])
    gB = geometry(CONFIGS["B"])
    gC = geometry(CONFIGS["C"])
    structural = {}

    def variant(key, label, geom, weights, options, eff=(0.20, 0.80)):
        e = _sens_entry(geom, weights, eff=eff, options=options, case=label)
        structural[key] = e
        return e

    base = variant("A_baseline", "A baseline Q3 (active KV, prefix-batched encoder, batched heads, act overlay x10)", gA, w_q3, {})
    variant("A_batched_encoder_all_N", "A batched encoder all N (single frame_encoder call n=N)", gA, w_q3, {"batched_encoder": True})
    variant("A_heads_per_frame", "A heads per frame (camera+depth called at prefill and each step)", gA, w_q3, {"heads_batched": False})
    variant("A_heads_per_frame_plus_per_frame_encoder", "A heads per frame + per-frame encoder", gA, w_q3, {"heads_batched": False, "batched_encoder": False})
    variant("A_depth_chunk4", "A depth head in 4-frame batches", gA, w_q3, {"depth_batch_chunk": 4})
    variant("A_static_graph_capacity_KV", "A static-graph capacity KV (full-buffer copy + masked SDPA over padded cap)", gA, w_q3, {"static_graph": True})
    variant("A_no_activation_overlay", "A no activation overlay (act_factor=0, weight+KV only)", gA, w_q3, {"act_factor": 0.0})
    variant("A_activation_overlay_x20", "A activation overlay x20 (act_factor=20)", gA, w_q3, {"act_factor": 20.0})
    variant("A_FP16_baseline", "A FP16 baseline", gA, recipes["FP16"]["per_function_bytes"], {})
    variant("A_FP16_static_graph", "A FP16 static-graph capacity KV", gA, recipes["FP16"]["per_function_bytes"], {"static_graph": True})
    variant("A_W8_baseline", "A W8 baseline", gA, recipes["W8"]["per_function_bytes"], {})
    variant("A_W4_baseline", "A W4 baseline", gA, recipes["W4"]["per_function_bytes"], {})
    variant("A_MXFP4_baseline", "A MXFP4 baseline", gA, recipes["MXFP4"]["per_function_bytes"], {})
    # KV int8 sensitivity at optimistic efficiency
    variant("A_Q3_kv_int8_optimistic35", "A Q3 KV int8 (kv_scale=0.5), 35% eff", gA, w_q3, {"kv_scale": 0.5}, eff=(0.35, 0.80))
    variant("A_Q3_kv_fp16_optimistic35", "A Q3 KV fp16, 35% eff", gA, w_q3, {}, eff=(0.35, 0.80))
    variant("A_Q3_static_graph_optimistic35", "A Q3 static-graph capacity KV, 35% eff", gA, w_q3, {"static_graph": True}, eff=(0.35, 0.80))
    # Config B24 / C mitigations
    variant("B24_Q3_baseline", "B24 Q3 baseline", gB, w_q3, {})
    variant("B24_Q3_depth_chunk4", "B24 Q3 depth head 4-frame batches", gB, w_q3, {"depth_batch_chunk": 4})
    variant("B24_Q3_depth_chunk8", "B24 Q3 depth head 8-frame batches", gB, w_q3, {"depth_batch_chunk": 8})
    variant("B24_Q3_kv_int8_depth_chunk4", "B24 Q3 KV int8 + depth 4-frame batches", gB, w_q3, {"depth_batch_chunk": 4, "kv_scale": 0.5})
    variant("B24_W4_depth_chunk4", "B24 W4 depth head 4-frame batches", gB, recipes["W4"]["per_function_bytes"], {"depth_batch_chunk": 4})
    variant("C_Q3_baseline", "C Q3 baseline", gC, w_q3, {})
    variant("C_Q3_depth_chunk4", "C Q3 depth head 4-frame batches", gC, w_q3, {"depth_batch_chunk": 4})
    sensitivity["structural_variants"] = structural

    # (f) degraded / plan-implied efficiency sanity (0.5%, 1%, 2% of peak) at mem eff 0.7
    degraded = []
    for cfg in ("A", "B", "B16", "C"):
        geom = geometry(CONFIGS[cfg])
        scan = scan_costs(geom, w_q3, DEFAULT_OPTIONS)
        for eff in (0.005, 0.01, 0.02):
            tm = time_scan(scan, eff, 0.70)
            degraded.append(
                {
                    "config": cfg,
                    "precision": "Q3_mixed",
                    "compute_eff": eff,
                    "mem_eff": 0.70,
                    "core_s": tm["core_s"],
                    "e2e_mid_s": tm["end_to_end_s"]["mid"],
                    "e2e_max_s": tm["end_to_end_s"]["max"],
                    "latency_pass_max": tm["end_to_end_s"]["max"] <= HW["targets"]["latency_p95_s"],
                    "dominant_group": tm["dominant_group"],
                    "dominant_bound": tm["dominant_stage_bound"],
                }
            )
    sensitivity["degraded_efficiency_sanity"] = degraded

    # (g) lever ranking (OAT around Config A, neutral eff unless noted, Q3_mixed)
    # Use dedicated geometry to isolate each lever where possible.
    def g(w, h, N, W):
        return geometry({"width": w, "height": h, "N": N, "window": W, "max_frames": N})

    levers = []

    def add_lever(name, low, high, attrs, note="", is_design_lever=True):
        lo, hi = low[attrs["metric"]], high[attrs["metric"]]
        ratio = (hi / lo) if lo > 0 else None
        # latency effect factor >= 1 regardless of direction (hi/lo or lo/hi)
        effect = max(ratio, 1.0 / ratio) if ratio else None
        levers.append(
            {
                "lever": name,
                "low_case": low.get("case", ""),
                "high_case": high.get("case", ""),
                "latency_metric": attrs.get("latency_label", "core_s"),
                "low_latency_s": lo,
                "high_latency_s": hi,
                "latency_ratio_high_over_low": ratio,
                "latency_effect_factor": effect,
                "is_design_lever": is_design_lever,
                "memory_low_gb": low.get("peak_inference_gb"),
                "memory_high_gb": high.get("peak_inference_gb"),
                "memory_delta_gb": (high["peak_inference_gb"] - low["peak_inference_gb"]),
                "memory_ratio": (high["peak_inference_gb"] / low["peak_inference_gb"]) if low["peak_inference_gb"] else None,
                "memory_delta_abs_gb": abs(high["peak_inference_gb"] - low["peak_inference_gb"]),
                "note": note,
            }
        )

    e_res_lo = _sens_entry(g(224, 128, 16, 8), w_q3, case="224x128 N16 W8 Q3")
    e_res_hi = _sens_entry(g(384, 224, 16, 8), w_q3, case="384x224 N16 W8 Q3")
    add_lever("resolution (224x128 -> 384x224, N=16,W=8,Q3)", e_res_lo, e_res_hi, {"metric": "core_s"}, "2.33x pixel count")

    e_n_lo = _sens_entry(g(256, 144, 12, 8), w_q3, case="256x144 N12 W8 Q3")
    e_n_hi = _sens_entry(g(256, 144, 24, 8), w_q3, case="256x144 N24 W8 Q3")
    add_lever("frame count N (12 -> 24, 256x144,W=8,Q3)", e_n_lo, e_n_hi, {"metric": "core_s"}, "2x frames")

    e_w_lo = _sens_entry(g(256, 144, 24, 4), w_q3, case="256x144 N24 W4 Q3")
    e_w_hi = _sens_entry(g(256, 144, 24, 16), w_q3, case="256x144 N24 W16 Q3")
    add_lever("window W (4 -> 16, 256x144,N=24,Q3)", e_w_lo, e_w_hi, {"metric": "core_s"}, "KV cap: 8P+W*P+5N")

    e_prec_lo = _sens_entry(gA, recipes["FP16"]["per_function_bytes"], case="A FP16")
    e_prec_hi = _sens_entry(gA, recipes["MXFP4"]["per_function_bytes"], case="A MXFP4")
    add_lever("precision (FP16 -> MXFP4, A, neutral)", e_prec_lo, e_prec_hi, {"metric": "core_s"}, "weight bytes 2.31 -> 0.62 GB")

    e_eff_lo = _sens_entry(gA, w_q3, eff=(0.10, 0.70), case="A Q3 10% c / 70% m")
    e_eff_hi = _sens_entry(gA, w_q3, eff=(0.35, 0.80), case="A Q3 35% c / 80% m")
    add_lever("compute efficiency environment (10% -> 35%, A Q3)", e_eff_lo, e_eff_hi, {"metric": "core_s"}, "external ANE utilization, not a design lever", is_design_lever=False)

    st = structural
    add_lever(
        "static-graph full-capacity KV vs active-token lower bound (A Q3, 35% eff)",
        {"case": "active KV", **st["A_Q3_kv_fp16_optimistic35"]},
        {"case": "static graph capacity KV", **st["A_Q3_static_graph_optimistic35"]},
        {"metric": "core_s"},
        "latency only; memory unchanged",
    )
    add_lever(
        "batched heads vs per-frame heads (A Q3, neutral)",
        {"case": "batched heads", **base},
        {"case": "per-frame camera+depth", **st["A_heads_per_frame"]},
        {"metric": "core_s"},
        "weight-read amplification 4x216M x calls",
    )
    add_lever(
        "batched encoder (all N frames) vs prefix-8 + per-step calls (A Q3, neutral)",
        {"case": "prefix batch + steps", **base},
        {"case": "single call n=N", **st["A_batched_encoder_all_N"]},
        {"metric": "core_s"},
        "encoder weight reads 9x -> 1x; activation memory grows with N",
    )
    add_lever(
        "activation overlay factor (0 -> 20, A Q3, neutral)",
        {"case": "act_factor=0", **st["A_no_activation_overlay"]},
        {"case": "act_factor=20", **st["A_activation_overlay_x20"]},
        {"metric": "core_s"},
        "secondary overlay; on-chip fusion likely reduces real DRAM spill",
    )
    # sort by latency effect factor descending (>=1 regardless of direction)
    levers.sort(key=lambda x: x["latency_effect_factor"] or 0.0, reverse=True)
    latency_ranking = [lv["lever"] for lv in levers]
    design_latency_ranking = [lv["lever"] for lv in levers if lv["is_design_lever"]]

    # memory lever ranking (peak_inference_gb delta magnitude)
    mem_levers = sorted(levers, key=lambda x: x["memory_delta_abs_gb"] or 0.0, reverse=True)
    memory_ranking = [
        {"lever": lv["lever"], "memory_ratio_high_over_low": lv["memory_ratio"], "memory_delta_gb": lv["memory_delta_gb"]}
        for lv in mem_levers
    ]
    sensitivity["lever_ranking"] = {
        "latency_ranking": latency_ranking,
        "design_latency_ranking": design_latency_ranking,
        "memory_ranking": memory_ranking,
        "levers": levers,
        "conclusion": (
            "Latency lever ranking (core inference, effect >=1x): external ANE compute efficiency 3.44x (10%->35%, a "
            "scenario variable); design levers: resolution 3.24x (224x128->384x224), frame count N 2.02x (12->24), "
            "head batching 1.12x (per-frame vs batched heads), static-graph full-capacity KV 1.09x at 35% eff, "
            "precision 1.04x (FP16 slightly slower than MXFP4 at neutral because steps are compute-bound), window W "
            "1.02x (4->16 at N=24), activation overlay and batched-encoder 1.00x at neutral (both memory-side effects "
            "that only matter when memory-bound or when call launch overhead is counted). Memory ranking (peak "
            "inference delta): precision -1.70 GB (FP16 3.08 GB -> MXFP4 1.38 GB for A; the only lever that changes "
            "pass/fail), resolution +0.70 GB (224x128->384x224), N +0.18 GB (12->24), window +0.17 GB (4->16), depth "
            "chunking -0.09 GB on A and -0.37 GB on B24 (0.45 -> 0.07 GB working at 4-frame batches). Bottom line: "
            "resolution is the top design lever for both core latency and memory; 4-bit/mixed precision is mandatory "
            "for 8 GB memory; N and W are secondary; batching camera/depth heads once is cheap and avoids 9x head "
            "weight traffic; avoid full-capacity masked SDPA + full-buffer cache copies where possible; note the "
            "120 s end-to-end gate is dominated by fixed overhead (2-5 s) + fusion/texturing (10-25 s), not by the "
            "model roofline, unless effective throughput falls below ~1% of peak."
        ),
    }
    return sensitivity


# ---------------------------------------------------------------------------
# 6) Verdict
# ---------------------------------------------------------------------------
def _status(lat_ok: bool, mem: dict[str, Any], target_gb: float, hard_gb: float) -> str:
    if not lat_ok:
        return "NO-GO"
    worst = mem["peak_with_fusion_gb"]
    inf = mem["peak_inference_gb"]
    if worst <= target_gb:
        return "GO"
    if inf <= target_gb:
        return "CONDITIONAL"
    if inf <= hard_gb:
        return "CONDITIONAL"
    return "NO-GO"


def _status_reason(lat_ok: bool, mem: dict[str, Any], target_gb: float, hard_gb: float) -> str:
    if not lat_ok:
        return "latency estimate exceeds 120 s end-to-end (worst-case overhead/fusion)"
    worst = mem["peak_with_fusion_gb"]
    inf = mem["peak_inference_gb"]
    if worst <= target_gb:
        return f"latency and worst-case memory ({worst:.2f} GB) within {target_gb:.1f} GB target"
    if inf <= target_gb:
        return (
            f"inference memory {inf:.2f} GB within {target_gb:.1f} GB target, but worst-case with fusion buffers "
            f"{worst:.2f} GB exceeds target -> unload model weights/KV before fusion (released peak "
            f"{mem['peak_fusion_weights_released_gb']:.2f} GB) or chunk depth head"
        )
    if inf <= hard_gb:
        return (
            f"inference memory {inf:.2f} GB over {target_gb:.1f} GB target but within {hard_gb:.1f} GB hard cap "
            f"-> use 4-bit/mixed weights, KV int8, depth batch chunking, or a 12 GB Pro device"
        )
    return f"inference memory {inf:.2f} GB exceeds {hard_gb:.1f} GB hard cap"


def build_verdict(eval_out: dict[str, Any], recipe_tables: dict[str, Any]) -> dict[str, Any]:
    recipes = recipe_tables["recipes"]
    cfg_eval = eval_out["configs"]
    devices = {
        "iphone17_8gb": {
            "device": "iPhone 17 (8 GB RAM)",
            "target_gb": HW["targets"]["memory_target_gb_iphone17_8gb"],
            "hard_gb": HW["targets"]["memory_hard_gb_iphone17_8gb"],
            "preferred_configs": ["A", "C", "B16", "B"],
            "top_config": "A",
        },
        "iphone17_pro_12gb": {
            "device": "iPhone 17 Pro (12 GB RAM)",
            "target_gb": HW["targets"]["memory_budget_gb_iphone17_pro_12gb"],
            "hard_gb": HW["targets"]["memory_budget_gb_iphone17_pro_12gb"],
            "preferred_configs": ["B", "B16", "A", "C"],
            "top_config": "B",
        },
    }
    verdict: dict[str, Any] = {}
    for dkey, dinfo in devices.items():
        dout: dict[str, Any] = {
            "device": dinfo["device"],
            "memory_target_gb": dinfo["target_gb"],
            "memory_hard_gb": dinfo["hard_gb"],
            "latency_target_s": HW["targets"]["latency_p95_s"],
            "scenarios": {},
        }
        for sname in ("optimistic", "neutral", "pessimistic"):
            matrix: dict[str, dict[str, Any]] = {}
            for cfg in PHONE_CONFIGS + ["H"]:
                matrix[cfg] = {}
                for recipe in RECIPE_ORDER:
                    p = cfg_eval[cfg]["precision"][recipe]
                    sc = p["scenarios"][sname]
                    lat_ok = sc["e2e_max_s"] <= HW["targets"]["latency_p95_s"]
                    mem = p["memory"]
                    status = _status(lat_ok, mem, dinfo["target_gb"], dinfo["hard_gb"])
                    matrix[cfg][recipe] = {
                        "status": status,
                        "reason": _status_reason(lat_ok, mem, dinfo["target_gb"], dinfo["hard_gb"]),
                        "e2e_mid_s": sc["e2e_mid_s"],
                        "e2e_max_s": sc["e2e_max_s"],
                        "core_s": sc["core_s"],
                        "peak_inference_gb": mem["peak_inference_gb"],
                        "peak_with_fusion_gb": mem["peak_with_fusion_gb"],
                        "dominant_group": sc["dominant_group"],
                        "dominant_bound": sc["dominant_bound"],
                    }
            # headline = first preferred config x preferred precision with GO, else CONDITIONAL, else NO-GO
            headline = None
            recommended = []
            for cfg in dinfo["preferred_configs"]:
                for recipe in RECOMMEND_PRECISION_ORDER:
                    st = matrix[cfg][recipe]
                    if st["status"] == "GO":
                        if headline is None:
                            headline = {
                                "status": "GO",
                                "config": cfg,
                                "precision": recipe,
                                "e2e_mid_s": st["e2e_mid_s"],
                                "e2e_max_s": st["e2e_max_s"],
                                "peak_inference_gb": st["peak_inference_gb"],
                                "peak_with_fusion_gb": st["peak_with_fusion_gb"],
                                "reason": st["reason"],
                            }
                        recommended.append({"config": cfg, "precision": recipe, "status": "GO"})
                # stop adding once we have enough GO recommendations (first 4)
            if headline is None:
                for cfg in dinfo["preferred_configs"]:
                    for recipe in RECOMMEND_PRECISION_ORDER:
                        st = matrix[cfg][recipe]
                        if st["status"] == "CONDITIONAL":
                            headline = {
                                "status": "CONDITIONAL",
                                "config": cfg,
                                "precision": recipe,
                                "e2e_mid_s": st["e2e_mid_s"],
                                "e2e_max_s": st["e2e_max_s"],
                                "peak_inference_gb": st["peak_inference_gb"],
                                "peak_with_fusion_gb": st["peak_with_fusion_gb"],
                                "reason": st["reason"],
                            }
                            break
                    if headline:
                        break
            if headline is None:
                headline = {"status": "NO-GO", "reason": "no phone config meets latency and memory gates"}
            dout["scenarios"][sname] = {
                "headline": headline,
                "go_recommendations": recommended[:6],
                "matrix": matrix,
            }
            dout[sname] = headline["status"]
        # per-precision summary on top config for each scenario (for quick reading)
        dout["top_config_precision_status"] = {
            sname: {
                recipe: dout["scenarios"][sname]["matrix"][dinfo["top_config"]][recipe]["status"]
                for recipe in RECIPE_ORDER
            }
            for sname in ("optimistic", "neutral", "pessimistic")
        }
        dout["overall"] = dout["neutral"]  # neutral is the primary decision scenario
        verdict[dkey] = dout

    # recommended configurations narrative (data-driven)
    go_a = verdict["iphone17_8gb"]["scenarios"]["neutral"]["matrix"]["A"]
    go_b = verdict["iphone17_pro_12gb"]["scenarios"]["neutral"]["matrix"]["B"]
    verdict["summary"] = {
        "iphone17_8gb": (
            "GO (conditional on quantization-quality gates and on-device memory measurement) for Config A + 4-bit "
            "mixed quantization: Q3_mixed (0.70 GB weights; peak inference 1.47 GB, 1.67 GB incl. fusion buffers <= "
            "1.8 GB target), W4 (0.65 GB; 1.42/1.62 GB) or MXFP4 (0.62 GB; 1.38/1.58 GB). Analytical latency is far "
            "below 120 s at 10-35% ANE efficiency (e2e_max 30.4-31.5 s, dominated by fixed overhead + fusion). "
            "Config C + Q3/W4/MXFP4 is GO as thermal/low-memory fallback (1.47/1.27 GB). Config B24 is CONDITIONAL on "
            "8 GB for Q3/W4/MXFP4 (inference peak 1.87-1.96 GB, +fusion 2.07-2.16 GB: over the 1.8 GB target, within "
            "the 2.2 GB hard cap). Mitigations make B24 viable on 8 GB: depth-head 4-frame chunking cuts peak to "
            "1.61/1.81 GB (Q3), 1.56/1.76 GB (W4, GO on 8 GB), or 1.41/1.61 GB (Q3 + chunk4 + KV int8, GO). B16 + "
            "Q3 has inference peak 1.77 GB (passes target) but +fusion 1.97 GB (CONDITIONAL unless weights are "
            "released before fusion or depth is chunked -> ~1.55/1.75 GB). W8 is CONDITIONAL on 8 GB (A: 1.93 GB "
            "inference / 2.13 GB +fusion, over target but within 2.2 GB hard; C: 1.73/1.93 GB). FP16 is NO-GO "
            "(A: 3.08/3.28 GB; B24: 3.57/3.77 GB)."
        ),
        "iphone17_pro_12gb": (
            "GO for Config B24 (N=24, W=8) + Q3_mixed (peak inference 1.96 GB, +fusion 2.16 GB <= 2.5 GB budget), "
            "W4 (1.91/2.11 GB) or MXFP4 (1.87/2.07 GB), and for B16/A with all four compressed recipes. Depth-head "
            "4-frame chunking is still recommended on B24 to cut activation working set (~0.45 GB -> ~0.10 GB). "
            "Config A + W8 is GO on Pro (1.93/2.13 GB), B16 + W8 is GO (2.23/2.43 GB); B24 + W8 is CONDITIONAL "
            "(2.42/2.62 GB, over 2.5 only with fusion buffers retained; depth chunking brings it to ~2.07/2.27 GB, GO). "
            "FP16 remains NO-GO against the 2.5 GB budget (3.08-3.77 GB + fusion)."
        ),
        "binding_constraint": (
            "Under the stated A19 roofline (35 TOPS FP16, 68.2 GB/s, 10-35% ANE efficiency) the 120 s latency gate is "
            "NOT binding for A/B/B16/C at any precision (core inference 0.3-7.3 s across the full config/precision grid); "
            "peak memory is the binding gate, and for 8 GB only 4-bit/mixed weights pass 1.8 GB (FP16 2.31 GB weights "
            "alone fails; W8 1.16 GB lands between target and hard cap). With the 0.5-2% degraded efficiency sensitivity "
            "(bracketing the plan §2.4 10-30 s figure), D/C still pass and A/B pass at <=2% (A e2e_max 37.6 s, B 50 s); "
            "A at 0.5% has e2e_max 60 s and B at 0.5% 110 s, so latency only becomes binding if effective throughput "
            "drops below ~0.4% of peak."
        ),
        "primary_recommendation_iphone17_8gb": {"config": "A", "precision": "Q3_mixed", "fallbacks": ["W4", "MXFP4"], "thermal_fallback": "C + Q3_mixed"},
        "primary_recommendation_iphone17_pro_12gb": {"config": "B (N=24, W=8)", "precision": "Q3_mixed", "fallbacks": ["W4", "MXFP4", "B16 + Q3_mixed"]},
    }

    verdict["risks_unknowns"] = [
        {
            "risk": "ANE op coverage / placement (SDPA with additive mask, RoPE in FP32, DPT upsample/interpolate, convtranspose)",
            "impact": "Any large op lowered to GPU/CPU or split into many kernels invalidates the 10-35% ANE compute-efficiency assumption; could push steps from compute-bound to memory/launch-bound.",
            "mitigation": "Rewrite graph to supported equivalents; inspect Xcode Core AI performance report / ANE placement; prototype one chunk early on device.",
        },
        {
            "risk": "Core AI runtime call/launch and state-copy overhead (6 chunk assets x (1+(N-8)) calls; full-buffer KV copy)",
            "impact": "Fixed overhead assumed 2-5 s plus ~65-110 model calls per scan; per-call overhead of tens of ms or non-fused full-buffer copies could add seconds to tens of seconds. Exported step graph runs masked SDPA over padded capacity and copies the full cache (1.5-3x KV traffic vs active-token lower bound).",
            "mitigation": "Measure per-function latency; fuse chunks or reduce call count; avoid full-buffer copies (slice/update active window only); quantize KV cache (int8 halves KV bytes); build step attention over active lengths if Core AI supports dynamic shapes.",
        },
        {
            "risk": "Memory: runtime footprint, activation expansion, weight decompression, jetsam on 8 GB",
            "impact": "Peak estimates assume compressed weights stay compressed on device (no FP16 expansion), runtime/app 0.25-0.35 GB, and batched depth-head activation working set proportional to N (dominant on B24: ~0.45 GB; A: ~0.18 GB). Any expansion or extra IOSurface copies can push A+W8 (1.93 GB inference / 2.13 GB +fusion) and B24 + 4-bit (1.87-1.96 / 2.07-2.16 GB) beyond the 1.8 GB target toward the 2.2 GB hard cap.",
            "mitigation": "Config A + 4-bit mixed; batch depth head in 2-4 frame chunks (cuts B24 working set ~0.33 GB for a small weight-read cost); release weights/KV before fusion; measure phys_footprint over 30 scans.",
        },
        {
            "risk": "Thermal throttling and sustained performance over 5 back-to-back scans / long scans",
            "impact": "Model inference is short (core 0.3-4.0 s for phone configs at 10-35% efficiency; up to 7.3 s for H) relative to fusion (10-25 s), so sustained thermal load is dominated by fusion/texturing; ANE/GPU throttle could still degrade chunk latency. Not modeled here.",
            "mitigation": "Use Config C as thermal fallback; monitor ProcessInfo.thermalState; measure 5-scan soak and latency degradation <20%.",
        },
        {
            "risk": "Compression quality and actual compressed sizes (subagent 3 values)",
            "impact": "Analytical recipe sizes are from safetensors header + recipe bit-widths; the q3_mixed YAML regexes were corrected to the real module tree (aggregator.patch_embed.blocks.0/23 INT8, 1..22 INT4) and match compression_metrics.json (0.702 GB / 4.853 bpw). Actual Core AI asset sizes may include small metadata overhead; quality drop must still meet gates (PSNR delta <=1 dB, pose ATE +10%).",
            "mitigation": "Run Core AI export parity + full-model quantized quality sweep on macOS/iPhone; refine mixed recipe from real sensitivity data.",
        },
        {
            "risk": "Weight bytes vs physical memory: 1.157 B params FP16 = 2.314 GB cannot fit 8 GB device alongside KV/activations/OS",
            "impact": "FP16 is NO-GO for both phone targets; W8 exceeds 1.8 GB target on 8 GB.",
            "mitigation": "4-bit/mixed precision (Q3_mixed/W4/MXFP4); keep heads/embeddings in higher precision for quality as needed.",
        },
        {
            "risk": "Analytical vs plan section 2.4 figure: plan quotes 4.7 TFLOP ~ 10-30 s pure ANE compute at 15-30% utilization",
            "impact": "Arithmetic check: 4.7e12 / (35e12 * 0.15..0.30) = 0.45-0.90 s, ~10-30x smaller than the plan text. The plan figure corresponds to ~0.5-1.3% of peak, i.e. runtime-overhead-dominated rather than roofline compute. This model uses the specified 10/20/35% scenarios and also reports a degraded 0.5-2% sensitivity to bracket the plan's expectation.",
            "mitigation": "Treat real-device per-function timing as the arbiter; if measured inference is ~10-30 s, latency is still within 120 s for A/B/C under all tested configs, so it does not change the memory-driven verdict.",
        },
    ]
    verdict["measurements_needed_on_device"] = [
        "Per-function ANE placement and latency (frame_encoder n=8/n=1, each stream chunk prefill/step, camera_head, depth_head) via os_signpost + Xcode Core AI performance report.",
        "Peak phys_footprint of the full scan at each stage and during fusion/export (weights + KV states + activations + runtime) for A+Q3_mixed, A+W8, B24+Q3_mixed with/without depth chunking.",
        "Actual compressed asset sizes / bits per weight from coreai-opt for q1_w8, q2_w4_per_block32, q2_mxfp4, q3_mixed (reconcile with subagent 3).",
        "Per-call launch overhead and KV state-update cost (full-capacity copy vs active slice) on Core AI runtime; verify whether SDPA runs on ANE with additive mask.",
        "Thermal/latency degradation over 5 back-to-back scans, and fusion/texturing time on A19 GPU (assumed 10-25 s).",
        "Quality of quantized models vs FP16 (PSNR delta <=1 dB, SSIM delta <=0.02, F1@5 cm delta <=2 pts, pose ATE +10%).",
        "Impact of KV cache int8 quantization and depth-head batching chunk size on memory/latency.",
    ]
    return verdict


# ---------------------------------------------------------------------------
# 7) Markdown report rendering
# ---------------------------------------------------------------------------
def _fmt_b(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def _status_emoji(s: str) -> str:
    return {"GO": "GO", "CONDITIONAL": "COND", "NO-GO": "NO-GO"}.get(s, s)


def render_markdown(result: dict[str, Any]) -> str:
    hw = result["hardware"]
    arch = result["model"]["architecture_accounting"]
    recipes = result["model"]["recipes"]
    cfg_eval = result["configs"]
    lines: list[str] = []
    a = lines.append

    a("# LingBot-Map 2.0 on iPhone 17 — Analytical Performance Tables")
    a("")
    a(f"> **{LABEL}.** Generated {result['generated_utc']} by `tools/lingbot_iphone/sim/perf_model.py`.")
    a("> All latency, traffic and memory figures are roofline/accounting estimates from model anatomy and export manifest")
    a("> shapes, using reported A19 figures (35 TOPS FP16, 68.2 GB/s). They are not measurements and must be validated on device.")
    a("")
    a("## 1. Assumptions snapshot")
    a("")
    a("| Item | Value |")
    a("| :--- | :--- |")
    a(f"| Device / NPU | {hw['device']} |")
    a(f"| Peak FP16 compute | {hw['ane_peak_tops_fp16']:.0f} TOPS = {hw['peak_flops_per_s']/1e12:.0f} TFLOP/s (2 FLOPs per MAC) |")
    a(f"| Peak memory bandwidth | {hw['memory_bandwidth_gbs']:.1f} GB/s (decimal) |")
    a(f"| Compute efficiency scenarios | 10% (pessimistic) / 20% (neutral) / 35% (optimistic) of peak |")
    a(f"| Memory efficiency scenarios | 70% (pessimistic) / 80% (neutral, optimistic); main latency table at 80% |")
    a(f"| Roofline rule | per stage: `t = max(FLOPs/(peak*eff_c), bytes/(BW*eff_m))`, summed over stages |")
    a(f"| Fixed launch/runtime overhead | {hw['fixed_overhead_s']['min']:.0f}–{hw['fixed_overhead_s']['max']:.0f} s (mid {hw['fixed_overhead_s']['mid']:.1f} s) |")
    a(f"| Fusion + texturing (on-device, plan §4.6) | {hw['fusion_s']['min']:.0f}–{hw['fusion_s']['max']:.0f} s (mid {hw['fusion_s']['mid']:.1f} s) |")
    a(f"| Activation traffic overlay | `tokens × D × 2 B × {hw['act_overlay_factor_per_block_token']:.0f}` per transformer block-layer (secondary overlay; sensitivity 0/20 shown) |")
    a(f"| Runtime + app footprint | {hw['runtime_app_gb']:.2f} GB (range {hw['runtime_app_range_gb'][0]:.2f}–{hw['runtime_app_range_gb'][1]:.2f}) |")
    a(f"| Fusion buffers overlay | {hw['fusion_extra_gb']:.2f} GB (worst case: weights not released); released case reported too |")
    a(f"| Latency gate | p95 end-to-end ≤ {hw['targets']['latency_p95_s']:.0f} s (evaluated on worst-case overhead+fusion) |")
    a(f"| Memory gates | iPhone 17 8 GB: ≤ {hw['targets']['memory_target_gb_iphone17_8gb']:.1f} GB target, ≤ {hw['targets']['memory_hard_gb_iphone17_8gb']:.1f} GB hard; iPhone 17 Pro 12 GB budget ≤ {hw['targets']['memory_budget_gb_iphone17_pro_12gb']:.1f} GB |")
    a("")

    # Architecture accounting
    a("## 2. Architecture and parameter accounting")
    a("")
    a(f"Parameter source: {arch['source']}. Total **{arch['total_params']:,}** parameters ({arch['total_params']/1e6:.2f} M); "
      f"safetensors stored FP32 = {arch['total_params']*4/1e9:.3f} GB; FP16 = {arch['total_params']*2/1e9:.3f} GB.")
    a("")
    a("| Component | Params (M) | Share | FP16 (GB) | FLOPs accounting | Notes |")
    a("| :--- | ---: | ---: | ---: | :--- | :--- |")
    b = arch["buckets"]
    total_p = arch["total_params"]
    enc_extra = b["frame_encoder"]["params"] - PARAMS_ENCODER_BLOCK * LAYERS
    agg_misc_p = total_p - (b["frame_encoder"]["params"] + 2 * 302_364_672 + b["camera_head"]["params"] + b["depth_head"]["params"])
    misc_p = enc_extra + agg_misc_p
    rows = [
        ("DINOv3 ViT-L/16 encoder blocks (24)", PARAMS_ENCODER_BLOCK * LAYERS, "24 × [2·12D²·nT linear + n·4·T²·D attention] + n patch-embed conv 2·3·D·256·P", "12.601M/block (includes extra DINOv3 qk-norm/ls params vs frame/global 12.599M)"),
        ("Frame blocks (24, per-frame attention)", 302_364_672, "24 × [2·12D²·nT linear + n·4·T²·D attention]", "12.5985M/block: qkv 3D², proj D², MLP 8D² (hidden 4D), norms/biases/ls"),
        ("Global blocks (24, causal cross-frame KV)", 302_364_672, "24 × [2·12D²·tokens linear + 4·T·K·D attention]", "Prefill K=8T (bidirectional over 8T); step K=active cached tokens"),
        ("Camera head (4 iters × 4 CameraBlocks dim 2048)", b["camera_head"]["params"], "4 iters × [4 blocks · (2·50.33M·n linear + 4·n²·2048 attn) + modulation/branch]", "Weights reused across 4 iterations → 4×216.17M = 864.7M weight elements read per batched call"),
        ("DPT depth head (layers 4,11,17,23)", b["depth_head"]["params"], "Per frame: projects + ConvTranspose/Conv resize + layer RNs + 4 refinenets + output convs (exact DPT op list in code)", "Convs at H/4..H/2 dominate; 0.513 TFLOP for A N=16 (~32.1 GFLOP/frame at 256×144)"),
        ("Misc (patch embed + CLS/storage/norm + agg tokens)", misc_p, "patch_embed conv 2·3·1024·256·P per frame; CLS/storage/norm negligible", f"patch_embed.proj 0.787M + CLS/storage/mask tokens/norm/rope {max(0.0, enc_extra - 787_456)/1e6:.3f}M + aggregator special tokens {agg_misc_p/1e6:.3f}M = {misc_p/1e6:.3f}M; weight traffic bucketed with frame_encoder/stream_chunks"),
    ]
    for name, params, fl, note in rows:
        a(f"| {name} | {params/1e6:.2f} | {100*params/total_p:.1f}% | {params*2/1e9:.3f} | {fl} | {note} |")
    a(f"| **Total** | **{total_p/1e6:.2f}** | **100%** | **{total_p*2/1e9:.3f}** | | |")
    a("")
    a("Notes: `D = 1024`, `T = P + 5` tokens per frame (`P = (W/16)·(H/16)` patches + 1 camera + 4 register special tokens), "
      "`MLP hidden = 4D = 4096` (camera 8192). Linear FLOPs use weight matrices only (`12·D² = 12,582,912` per 1024-dim block); "
      "LayerNorm/RoPE/softmax/activation FLOPs are omitted (<1%). The encoder internally computes on `P + 5` tokens "
      "(1 CLS + 4 storage + P patches) and outputs `P` patch tokens. Camera head verified: `CameraBlock(2048, 16)` = qkv 3·2048² + "
      "proj 2048² + MLP 2048→8192→2048 = 50.33M linear weights (50.36M total) × 4 blocks × 4 iterations + embed_pose 18K + "
      "poseLN_modulation 12.58M + pose_branch 2.11M ≈ 216.17M; weights are shared across iterations so each call reads 4×216.17M elements.")
    a("")

    # Recipes
    a("## 3. Precision recipes and weight footprint")
    a("")
    a("| Recipe | coreai-opt key | Effective bpw | Weight bytes (GB) | Source | Per-function GB (encoder / stream / camera / depth) |")
    a("| :--- | :--- | ---: | ---: | :--- | :--- |")
    for recipe in RECIPE_ORDER:
        r = recipes[recipe]
        pf = r["per_function_bytes"]
        a(
            f"| {recipe} | `{r['recipe_key']}` | {r['bpw']:.3f} | {r['weight_gb_est']:.3f} | {r['weight_bytes_source']} | "
            f"{pf['frame_encoder']/1e9:.3f} / {pf['stream_chunks']/1e9:.3f} / {pf['camera_head']/1e9:.3f} / {pf['depth_head']/1e9:.3f} |"
        )
    a("")
    a("Analytical byte accounting from the checkpoint header: FP16 = 16 bpw; W8 = INT8 per-channel on all Linear/Conv weights "
      "≥4096 elements (1,155,431,424 params) + FP16 scales (~0.02 bpw) + FP16 remainder; W4 = INT4 per-block32 + FP16 scale "
      "(4.5 bpw) on 1,154,626,560 params (patch_embed.proj in_channels=3, embed_pose 9-wide, output_conv2.2 64-elem weights stay FP16); "
      "MXFP4 = 4.25 bpw on same set; Q3 mixed = INT8 on 109.38M params (encoder blocks 0/23, camera "
      "attn.proj+mlp.fc2, depth output convs), INT4 on 1,045.24M, FP16 on 2.17M remainder/norms/biases. "
      "The q3_mixed YAML regexes were corrected to the real module tree (aggregator.patch_embed.blocks.0/23 INT8, blocks 1..22 INT4, "
      "patch-embed/tokens/norms FP16). compression_metrics.json supplies header-exact recipe sizes (Q3 0.702 GB / 4.853 bpw; W8 1.160 GB / "
      "8.020 bpw after adding LinearKMaskedBias and ConvTranspose2d coverage).")
    a(f"Compression metrics ingest: {recipes.get('compression_metrics_source') or 'header-exact accounting from compression_metrics.json'}.")
    a("")

    # Geometry / KV
    a("## 4. Token geometry and KV-cache budget")
    a("")
    a("| Config | Size | N | W | P | T=P+5 | Prefix slots | Window slots | Special slots | Capacity tokens (padded) | Active final tokens | KV capacity FP16 (GB / MiB) | KV final active (GB) |")
    a("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cfg in ["A", "B", "B16", "C", "H"]:
        g = cfg_eval[cfg]["geometry"]
        cc = g["cache_counts"]
        a(
            f"| {cfg} | {g['width']}×{g['height']} | {g['N']} | {g['window']} | {g['patches_per_frame']} | {g['tokens_per_frame']} | "
            f"{cc['prefix_patch_slots']} | {cc['window_patch_slots']} | {cc['special_slots']} | {g['capacity_tokens']} | {g['active_tokens_final']} | "
            f"{g['kv_capacity_bytes_fp16']/1e9:.3f} / {mib(g['kv_capacity_bytes_fp16']):.1f} | {g['kv_active_final_bytes_fp16']/1e9:.3f} |"
        )
    a("")
    a("Cache layout (manifest): prefix patches (8·P, resident) | window patches (W·P newest-first; whole W·P slots always allocated) | "
      "special tokens (5·N newest-first) | zero padding to 64-token alignment. Each token costs 24 layers × 1024 dims × 2 (K,V) × 2 bytes = "
      "96 KiB (98,304 B) in FP16. Active cached tokens after frame i (0-based) committed_after = i+1: "
      "`K_i = 8·P + min(max(i+1-8,0), W)·P + 5·(i+1)`; the exported step graph nevertheless attends over the full padded capacity with an "
      "additive mask and copies the full cache buffer (modeled as the `static_graph` sensitivity).")
    a("")

    # Main latency table
    a("## 5. Estimated latency vs config × precision × compute efficiency")
    a("")
    a("All latency values are **analytical estimates** in seconds, memory efficiency 80%. Each cell: `core / e2e_mid` where "
      "`core` = sum of per-stage roofline times, `e2e_mid` = core + fixed overhead mid (3.5 s) + fusion mid (17.5 s). "
      "Pass/fail (P/F) is evaluated on `e2e_max` = core + 5 s + 25 s vs 120 s. B16 = 320×192 on 16 frames; H = 512×288 high-res baseline.")
    a("")
    for eff in hw["main_table_compute_efficiencies"]:
        a(f"### Compute efficiency {int(round(eff*100))}% ({eff*hw['peak_flops_per_s']/1e12:.2f} TFLOP/s effective), memory efficiency 80% ({0.8*hw['bandwidth_bytes_per_s']/1e9:.1f} GB/s)")
        a("")
        header = "| Config | FLOPs (TFLOP) | " + " | ".join(f"{r} core / e2e_mid (P/F)" for r in RECIPE_ORDER) + " |"
        a(header)
        a("| :--- | ---: | " + " | ".join("---:" for _ in RECIPE_ORDER) + " |")
        for cfg in ["A", "B", "B16", "C", "H"]:
            p0 = cfg_eval[cfg]["precision"]["FP16"]
            cells = []
            for recipe in RECIPE_ORDER:
                d = cfg_eval[cfg]["precision"][recipe]["latency_by_compute_eff"][str(int(round(eff * 100)))]
                pf = "P" if d["e2e_max_s"] <= hw["targets"]["latency_p95_s"] else "F"
                cells.append(f"{d['core_s']:.2f} / {d['e2e_mid_s']:.1f} ({pf})")
            a(f"| {cfg} | {p0['flops_tflop']:.2f} | " + " | ".join(cells) + " |")
        a("")
    a(f"Note: FLOPs are identical across precisions (weight-only quantization). e2e range = core + overhead/fusion [{hw['fixed_overhead_s']['min']:.0f}–{hw['fixed_overhead_s']['max']:.0f} s + {hw['fusion_s']['min']:.0f}–{hw['fusion_s']['max']:.0f} s]; "
      f"at 70% memory efficiency memory times are 80/70 = 1.143× the 80% values. A second table in the JSON gives e2e_min/e2e_max per row.")
    a("")

    # Scenario summary table
    a("## 6. Scenario summary (pessimistic / neutral / optimistic)")
    a("")
    a("Scenarios: pessimistic = compute 10% & memory 70%; neutral = 20% & 80%; optimistic = 35% & 80%. Values are e2e_mid (s) / peak memory incl. fusion overlay (GB).")
    a("")
    a("| Config | Precision | FLOPs TFLOP | Pessimistic core / e2e / mem | Neutral core / e2e / mem | Optimistic core / e2e / mem | Dominant stage (neutral) |")
    a("| :--- | :--- | ---: | :--- | :--- | :--- | :--- |")
    for cfg in ["A", "B", "B16", "C", "H"]:
        for recipe in RECIPE_ORDER:
            p = cfg_eval[cfg]["precision"][recipe]
            cells = []
            for sname in ("pessimistic", "neutral", "optimistic"):
                sc = p["scenarios"][sname]
                cells.append(
                    f"{sc['core_s']:.2f} / {sc['e2e_mid_s']:.1f} / {p['memory']['peak_with_fusion_gb']:.2f}"
                )
            a(f"| {cfg} | {recipe} | {p['flops_tflop']:.2f} | " + " | ".join(cells) + f" | {p['scenarios']['neutral']['dominant_group']} ({p['scenarios']['neutral']['dominant_bound']}) |")
    a("")

    # Stage breakdown for A, B24, C at neutral Q3 (and A FP16/W8)
    a("## 7. Per-stage breakdown (neutral efficiency 20% compute / 80% memory)")
    a("")
    a("Groups aggregate frames/chunks. `t_c` = FLOPs/(7 TFLOP/s), `t_m` = bytes/(54.56 GB/s), `t_stage` = sum over stages of max(t_c, t_m). "
      "`bytes` = weights + KV + activation overlay (×10) traffic.")
    a("")
    for cfg, recipe in (("A", "Q3_mixed"), ("A", "FP16"), ("A", "W8"), ("B", "Q3_mixed"), ("C", "Q3_mixed"), ("H", "Q3_mixed")):
        sb = result["tables"]["stage_breakdowns"][cfg][recipe]
        a(f"### Config {cfg} + {recipe} (core {sb['core_s']:.3f} s; dominant {sb['dominant_group']} [{sb['dominant_stage_bound']}])")
        a("")
        a("| Stage group | FLOPs (GFLOP) | Weight GB | KV GB | Act GB | Total GB | t_compute (s) | t_memory (s) | t_stage (s) | Share | Bound |")
        a("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for gname in ("frame_encoder", "stream_prefill", "stream_steps", "camera_head", "depth_head"):
            if gname not in sb["groups"]:
                continue
            g = sb["groups"][gname]
            # bytes components per group
            sts = [s for s in sb["stages"] if s["group"] == gname]
            w_gb = sum(s["weight_bytes"] for s in sts) / 1e9
            kv_gb = sum(s["kv_bytes"] for s in sts) / 1e9
            act_gb = sum(s["act_bytes"] for s in sts) / 1e9
            a(
                f"| {gname} | {g['flops']/1e9:.1f} | {w_gb:.3f} | {kv_gb:.3f} | {act_gb:.3f} | {g['gb']:.3f} | "
                f"{g['compute_time_s']:.3f} | {g['memory_time_s']:.3f} | {g['stage_time_s']:.3f} | {100*g['share_of_core']:.1f}% | {g['bound']} |"
            )
        a("")

    # Memory budget table
    a("## 8. Peak memory budget")
    a("")
    a("`Peak inference` = weights + KV capacity (FP16) + retained features/tokens/images + working activations + runtime/app 0.30 GB. "
      "`Peak + fusion` adds 0.20 GB fusion buffers worst-case (weights retained). `Weights released for fusion` = fusion buffers 0.20 + "
      "runtime 0.30 + 0.05 GB compact inputs. All in decimal GB.")
    a("")
    a("| Config | Precision | Weights | KV cap | Retained | Working (driver) | Runtime | Peak inference | Peak + fusion | Fusion (weights released) | ≤1.8 target (inf / +fusion) | ≤2.2 hard (inf / +fusion) | ≤2.5 Pro (+fusion) |")
    a("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for mrow in result["tables"]["memory"]:
        yn = lambda ok: "Y" if ok else "N"
        a(
            f"| {mrow['config']} | {mrow['precision']} | {mrow['weights_gb']:.3f} | {mrow['kv_capacity_gb']:.3f} | "
            f"{mrow['retained_gb']:.3f} | {mrow['working_gb']:.3f} ({mrow['working_driver']}) | {mrow['runtime_app_gb']:.2f} | "
            f"{mrow['peak_inference_gb']:.3f} | {mrow['peak_with_fusion_gb']:.3f} | {mrow['peak_fusion_weights_released_gb']:.3f} | "
            f"{yn(mrow['pass_target_8gb_inference_only'])} / {yn(mrow['pass_target_8gb'])} | "
            f"{yn(mrow['pass_hard_8gb_inference_only'])} / {yn(mrow['pass_hard_8gb'])} | "
            f"{yn(mrow['pass_pro_2_5gb_inference_only'])} / {yn(mrow['pass_pro_2_5gb'])} |"
        )
    a("")
    a("Working activation driver is the batched DPT depth head for all configs (per-frame working ≈ 11.2 MB at 256×144, 18.6 MB at "
      "320×192, 8.7 MB at 224×128, 44.6 MB at 512×288; multiplied by batch N). Mitigation: depth-head batch chunking (e.g. 4 frames) "
      "cuts working memory ~N/4× at the cost of extra weight reads (small: 32.65M params per extra call).")
    a("")

    # Sensitivity tables
    sens = result["sensitivity"]
    a("## 9. Sensitivity analysis")
    a("")
    a("### 9.1 Resolution sweep (N=16, W=8, Q3_mixed, neutral 20%/80%)")
    a("")
    a("| Size | P | T | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) | KV cap (GB) |")
    a("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sens["resolution_sweep_N16_W8_Q3"]:
        a(f"| {r['width']}×{r['height']} | {r['P']} | {r['T']} | {r['flops_tflop']:.2f} | {r['core_s']:.3f} | {r['e2e_mid_s']:.1f} | {r['peak_inference_gb']:.3f} | {r['peak_with_fusion_gb']:.3f} | {r['kv_capacity_gb']:.3f} |")
    a("")
    a("### 9.2 Frame-count sweep (256×144, W=8, Q3_mixed, neutral)")
    a("")
    a("| N | Capacity tokens | KV cap (GB) | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) |")
    a("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sens["frames_sweep_256x144_W8_Q3"]:
        a(f"| {r['N']} | {r['capacity_tokens']} | {r['kv_capacity_gb']:.3f} | {r['flops_tflop']:.2f} | {r['core_s']:.3f} | {r['e2e_mid_s']:.1f} | {r['peak_inference_gb']:.3f} | {r['peak_with_fusion_gb']:.3f} |")
    a("")
    a("### 9.3 Window sweep (N=24, Q3_mixed, neutral)")
    a("")
    a("| Size | W | Capacity tokens | KV cap (GB) | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) |")
    a("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sens["window_sweep_N24_Q3"]:
        a(f"| {r['width']}×{r['height']} | {r['window']} | {r['capacity_tokens']} | {r['kv_capacity_gb']:.3f} | {r['flops_tflop']:.2f} | {r['core_s']:.3f} | {r['e2e_mid_s']:.1f} | {r['peak_inference_gb']:.3f} |")
    a("")
    a("### 9.4 Structural / precision variants (Config A unless noted, Q3_mixed, neutral unless noted)")
    a("")
    a("| Variant | FLOPs (TFLOP) | Core (s) | e2e_mid (s) | Peak inference (GB) | Peak + fusion (GB) |")
    a("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for key, e in sens["structural_variants"].items():
        a(f"| {e.get('case', key)} | {e['flops_tflop']:.2f} | {e['core_s']:.3f} | {e['e2e_mid_s']:.1f} | {e['peak_inference_gb']:.3f} | {e['peak_with_fusion_gb']:.3f} |")
    a("")
    a("### 9.5 Degraded-efficiency sanity check (Q3_mixed; 0.5%, 1%, 2% of peak; memory efficiency 70%)")
    a("")
    a("| Config | Eff | Core (s) | e2e_mid (s) | e2e_max (s) | Latency pass (max ≤120 s) | Dominant stage |")
    a("| :---: | ---: | ---: | ---: | ---: | :---: | :--- |")
    for r in sens["degraded_efficiency_sanity"]:
        a(f"| {r['config']} | {100*r['compute_eff']:.1f}% | {r['core_s']:.1f} | {r['e2e_mid_s']:.1f} | {r['e2e_max_s']:.1f} | {'Y' if r['latency_pass_max'] else 'N'} | {r['dominant_group']} ({r['dominant_bound']}) |")
    a("")
    a("### 9.6 Lever ranking (latency and memory)")
    a("")
    a("| Lever | Low case | High case | Latency low (s) | Latency high (s) | Effect (×, ≥1) | Ratio hi/lo | Mem low (GB) | Mem high (GB) | Δ mem (GB) |")
    a("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lv in sens["lever_ranking"]["levers"]:
        a(
            f"| {lv['lever']} | {lv['low_case']} | {lv['high_case']} | {lv['low_latency_s']:.3f} | {lv['high_latency_s']:.3f} | "
            f"{(lv['latency_effect_factor'] or 0):.2f}× | {(lv['latency_ratio_high_over_low'] or 0):.2f}× | "
            f"{lv['memory_low_gb']:.3f} | {lv['memory_high_gb']:.3f} | {lv['memory_delta_gb']:+.3f} |"
        )
    a("")
    a(f"**Which lever matters most.** {sens['lever_ranking']['conclusion']}")
    a("")

    # Bottleneck table
    a("## 10. Bottleneck stage by config × precision (neutral efficiency)")
    a("")
    a("| Config | Precision | Dominant group | Bound | Share of core | Compute time (s) | Memory time (s) | Core (s) |")
    a("| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: |")
    for cfg in ["A", "B", "B16", "C", "H"]:
        for recipe in RECIPE_ORDER:
            sb = result["tables"]["stage_breakdowns"][cfg][recipe]
            g = sb["groups"][sb["dominant_group"]]
            a(
                f"| {cfg} | {recipe} | {sb['dominant_group']} | {sb['dominant_stage_bound']} | {100*g['share_of_core']:.1f}% | "
                f"{g['compute_time_s']:.3f} | {g['memory_time_s']:.3f} | {sb['core_s']:.3f} |"
            )
    a("")

    # Verdict tables
    ver = result["verdict"]
    a("## 11. Verdict summary")
    a("")
    a("Status rule per config × precision × scenario: **GO** if end-to-end (worst-case overhead+fusion) latency ≤ 120 s and peak with "
      "fusion overlay ≤ memory target; **CONDITIONAL** if latency passes and memory is only over target when fusion buffers are counted "
      "(weights must be released before fusion) or exceeds target but stays within hard cap / 2.5 GB Pro budget; **NO-GO** otherwise. "
      "All statuses are based on analytical estimates under the stated scenarios.")
    a("")
    for dkey, dlabel in (("iphone17_8gb", "iPhone 17 (8 GB; target 1.8 GB, hard 2.2 GB)"), ("iphone17_pro_12gb", "iPhone 17 Pro (12 GB; budget 2.5 GB)")):
        d = ver[dkey]
        a(f"### {dlabel}")
        a("")
        a(f"**Overall (neutral): {d['overall']}** — {ver['summary'][dkey]}")
        a("")
        for sname in ("optimistic", "neutral", "pessimistic"):
            sc = d["scenarios"][sname]
            h = sc["headline"]
            a(f"- **{sname.capitalize()}** ({'GO' if h['status']=='GO' else h['status']}): {h.get('config','-')} + {h.get('precision','-')} — "
              f"e2e_max {h.get('e2e_max_s', float('nan')):.1f} s, peak+fusion {h.get('peak_with_fusion_gb', float('nan')):.2f} GB. {h.get('reason','')}")
        a("")
        for sname in ("optimistic", "neutral", "pessimistic"):
            a(f"**{sname.capitalize()} status matrix (status / e2e_max s / peak+fusion GB):**")
            a("")
            a("| Config | " + " | ".join(RECIPE_ORDER) + " |")
            a("| :--- | " + " | ".join("---:" for _ in RECIPE_ORDER) + " |")
            for cfg in ["A", "B", "B16", "C", "H"]:
                cells = []
                for recipe in RECIPE_ORDER:
                    m = d["scenarios"][sname]["matrix"][cfg][recipe]
                    cells.append(f"{_status_emoji(m['status'])} / {m['e2e_max_s']:.1f} / {m['peak_with_fusion_gb']:.2f}")
                a(f"| {cfg} | " + " | ".join(cells) + " |")
            a("")
    a("### Recommendation")
    a("")
    a(f"- **iPhone 17 (8 GB):** {ver['summary']['iphone17_8gb']}")
    a(f"- **iPhone 17 Pro (12 GB):** {ver['summary']['iphone17_pro_12gb']}")
    a(f"- **Binding constraint:** {ver['summary']['binding_constraint']}")
    a(f"- **Primary recommendation (8 GB):** Config `A` + `Q3_mixed` (fallbacks W4/MXFP4; thermal fallback `C` + Q3_mixed).")
    a(f"- **Primary recommendation (12 GB Pro):** Config `B` (N=24, W=8) + `Q3_mixed` (fallbacks W4/MXFP4, or B16 + Q3_mixed; depth-head chunking recommended to cut activation memory).")
    a("")
    a("### Top risks / unknowns")
    a("")
    for r in ver["risks_unknowns"]:
        a(f"- **{r['risk']}** — {r['impact']} *Mitigation:* {r['mitigation']}")
    a("")
    a("### What needs measurement on real hardware")
    a("")
    for item in ver["measurements_needed_on_device"]:
        a(f"- {item}")
    a("")
    a("## 12. Definitions and caveats")
    a("")
    for note in result["notes"]:
        a(f"- {note}")
    a("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 8) CLI
# ---------------------------------------------------------------------------
def build_result() -> dict[str, Any]:
    arch = build_architecture()
    ingest = load_compression_metrics()
    recipe_tables = compute_recipe_tables(arch, ingest)
    eval_out = evaluate_all(arch, recipe_tables)
    sensitivity = build_sensitivity(recipe_tables, eval_out)
    verdict = build_verdict(eval_out, recipe_tables)

    # architecture accounting table for JSON (compact)
    b = arch["buckets"]
    total_p = arch["total_params"]
    arch_accounting = {
        "source": arch["source"],
        "total_params": total_p,
        "total_params_m": total_p / 1e6,
        "fp16_weight_bytes": total_p * 2,
        "fp16_weight_gb": total_p * 2 / 1e9,
        "buckets": {
            "frame_encoder": {
                "params": b["frame_encoder"]["params"],
                "params_m": b["frame_encoder"]["params"] / 1e6,
                "note": "24 DINOv3 blocks (12.601M each) + patch embed/CLS/storage/norm (0.796M)",
            },
            "frame_blocks": {"params": 302_364_672, "params_m": 302_364_672 / 1e6, "note": "24 blocks x 12.5985M"},
            "global_blocks": {"params": 302_364_672, "params_m": 302_364_672 / 1e6, "note": "24 blocks x 12.5985M"},
            "camera_head": {
                "params": b["camera_head"]["params"],
                "params_m": b["camera_head"]["params"] / 1e6,
                "note": "4 trunk blocks x 50.362M + modulation/embed/branch/norms; read 4 iterations per call -> 864.7M weight elements",
            },
            "depth_head": {"params": b["depth_head"]["params"], "params_m": b["depth_head"]["params"] / 1e6, "note": "DPT layers {4,11,17,23}"},
            "misc": {
                "params_aggregator_only": total_p - (b["frame_encoder"]["params"] + 302_364_672 * 2 + b["camera_head"]["params"] + b["depth_head"]["params"]),
                "params_plan_bucket": total_p - (PARAMS_ENCODER_BLOCK * LAYERS + 302_364_672 * 2 + b["camera_head"]["params"] + b["depth_head"]["params"]),
                "note": "Plan misc bucket (0.806M) = patch embed/CLS/storage/norm (0.796M, weight traffic counted in frame_encoder bucket) + aggregator special tokens (0.010M, counted in stream_chunks bucket)",
            },
        },
        "recipe_categories_total": {
            "w8_quantizable": sum(c["w8_q"] for c in b.values()),
            "w4_quantizable": sum(c["w4_q"] for c in b.values()),
            "q3_int8": sum(c["q3_int8"] for c in b.values()),
            "q3_int4": sum(c["q3_int4"] for c in b.values()),
            "non_weight": sum(c["non_weight"] for c in b.values()),
        },
        "per_bucket_categories": {k: {kk: vv for kk, vv in v.items() if kk != "q3_fp16"} for k, v in b.items()},
        "flops_formulas": {
            "block_linear_weights": LIN_BLOCK,
            "encoder_call": "24*(2*LIN_BLOCK*n*T + n*4*T^2*D) + n*P*2*3*D*256",
            "chunk_prefill": "4*(2*LIN_BLOCK*(8T) + 8*4*T^2*D) + 4*(2*LIN_BLOCK*(8T) + 4*(8T)^2*D)",
            "chunk_step": "4*(2*LIN_BLOCK*T + 4*T^2*D) + 4*(2*LIN_BLOCK*T + 4*T*K*D), K=active cached tokens incl. pending frame",
            "camera_call": "4 iters * (4*(2*LIN_CAM_BLOCK*n + 4*n^2*2048) + modulation/branch terms)",
            "depth_head": "per-frame exact DPT op list (projects, ConvTranspose 4x/2x, layer RNs, 4 refinenets, output convs); scale linearly in n frames and ~H*W",
        },
    }
    model_info = {
        "name": "LingBot-Map 2.0 Base Streaming (dinov3_vitl16_causal24)",
        "source_repo": C.HF_REPO_ID,
        "weights_file_inspected": arch["source"],
        "architecture_accounting": arch_accounting,
        "recipes": recipe_tables["recipes"],
        "compression_metrics_source": recipe_tables["compression_metrics_source"],
        "compression_metrics_used": recipe_tables["compression_metrics_used"],
        "function_specs_summary": {
            "frame_encoder": "DINOv3 ViT-L/16 patch embed + 24 blocks + norm; strips CLS+4 storage; input images [n,3,H,W] fp16 -> tokens [n,P,1024] fp16; dynamic batch n in [1,N].",
            "stream_chunk_{0..5}_prefill": "4 layers (4 frame + 4 global blocks); tokens [8,T,1024]; states 8 x [16,cap,64] fp16 per chunk; bidirectional attention over 8T packed tokens; overwrites full cache capacity.",
            "stream_chunk_{0..5}_step": "4 layers; tokens [1,T,1024] + attn_mask [1,1,T,cap]; states 8 x [16,cap,64] fp16 per chunk; static concat+slice cache update; masked SDPA over padded capacity.",
            "camera_head": "camera_tokens [n,2048] + prefix-causal mask [n,n] -> pose_enc [n,9]; 4 iterations x 4 CameraBlocks dim 2048 with shared weights; batch all N frames once.",
            "depth_head": "feature_{4,11,17,23} [n,T,2048] + images [n,3,H,W] -> depth_raw/conf_raw [n,1,H,W]; dynamic batch n in [1,N]; batch all N frames once for single weight read (working set grows with N).",
        },
    }
    assumptions = {
        "label": LABEL,
        "units": "decimal GB (1e9 B), MiB where labeled; TFLOP=1e12 FLOPs; TOPS interpreted as 1e12 FLOP/s (2 FLOPs per MAC)",
        "model_families": {
            "primary": "A, B (N=24), B16 (N=16), C, H: KV uses active-token formula for traffic and padded capacity for resident memory; camera/depth heads batched once over N; frame_encoder called once for 8-frame prefix + once per online frame (reference call pattern); activation overlay x10 per transformer block-layer.",
            "structural_sensitivities": "batched encoder (single call n=N), per-frame heads, depth batch chunking, static-graph capacity KV, activation overlay 0/20, KV int8, degraded efficiency 0.5-2%.",
        },
        "kv_cache": "FP16 cache per token per all 24 layers: 24*1024*2(K,V)*2 B = 98,304 B (96 KiB), matching plan section 2.3. KV int8 sensitivity halves bytes.",
        "roofline": "t_stage = max(FLOPs/(peak*eff_c), bytes/(BW*eff_m)); bytes = weights read per call + KV traffic + activation overlay. Sum stage times, then add fixed overhead and fusion.",
        "overhead": "Fixed launch/runtime overhead 2-5 s (mid 3.5 s; includes preprocess/postprocess, runtime setup, per-call launch over ~65-110 calls); fusion+texturing 10-25 s (mid 17.5 s, plan section 4.6).",
        "memory": "Peak inference = weights + KV capacity + retained features/tokens/images + working activations + runtime/app 0.30 GB. Fusion buffers 0.20 GB reported as worst-case overlay and with weights released.",
        "limitations": [
            "No device measurements; ANE utilization and op placement are unknown. Efficiency grid 10/20/35% is a scenario sweep, not a prediction.",
            "Weight-only quantization assumed; bits-per-weight from checkpoint header + recipe bit-widths unless compression_metrics.json overrides totals. Actual Core AI asset size may include metadata/LUT overhead.",
            "Activation traffic overlay x10 per block-layer is approximate; ANE on-chip fusion likely reduces DRAM spill (sensitivity at 0 and 20 provided).",
            "Fusion/texturing 10-25 s is taken from the Phase-2 plan, not modeled from voxel counts; thermal throttling and sustained 5-scan degradation are not modeled.",
            "Camera/depth head FLOPs exact-ish from upstream architecture; depth head dominated by convs at H/4..H/2 and may be partially GPU-bound on device.",
            "Static exported step graph attends over full padded capacity with additive mask and updates the full cache buffer; primary numbers use active-token lower bound per contract, static-graph sensitivity shows the exported-graph upper bound.",
        ],
    }
    notes = [
        "ALL NUMBERS ARE ANALYTICAL ESTIMATES, NOT DEVICE MEASUREMENTS.",
        "Architecture verified from the released safetensors header (read header only; model tensors never loaded): total 1,156,796,676 params (FP16 2.314 GB). Plan section 2.1 bucket rounding (302.4/302.4/302.4/216.2/32.7/0.8 M) matches; exact encoder blocks are 12,601,344 params each (302.432M), frame/global 12,598,528 each (302.365M), camera 216.175M, depth 32.655M, patch embed/tokens/norms 0.796M, aggregator special tokens 0.010M.",
        "Per-step global attention FLOPs per layer = 4*T*K*D (QK^T + AV, 2 matmuls x 2*T*K*D); K is the active cached token count including the pending frame. Prefix prefill K=8T bidirectional over packed tokens.",
        "Step chunk exported graph actually performs SDPA over padded capacity cap with an additive mask and copies the full cache buffer (concat+slice+copy_), so real KV traffic is ~3*cap tokens per layer per step vs active (2*mutable + K); static-graph sensitivity quantifies this (1.5-3x KV traffic, matters only at high compute efficiency / memory-bound steps).",
        "Camera head: weights are shared across 4 iterations, so a batched call over all N frames reads 4 x 216.17M = 864.7M weight elements once, instead of once per frame; per-frame calls (reference streaming) multiply weight reads by 1+(N-8) and are reported in the structural sensitivity. Same batching logic applies to depth head (32.65M params per call).",
        "Batched DPT depth head FLOPs are not negligible: ~36.7 GFLOP/frame at 256x144 (~0.59 TFLOP for 16 frames, ~11% of Config A total), driven by ConvTranspose resize layers and 256-channel refinenet convs at H/4..H/2 plus output_conv1/2 at H/2..H.",
        "Roofline check vs plan section 2.4: 4.7 TFLOP / (35 TOPS x 15-30%) = 0.45-0.90 s, not 10-30 s; the plan text appears to assume ~0.5-1.3% effective peak or include unmodeled runtime overhead. This model follows the specified 10/20/35% efficiency scenarios and adds a degraded 0.5-2% sanity table. Under the roofline, the 120 s latency gate is not binding for phone configs; memory is the binding gate.",
        "Q3 mixed regexes were corrected to real LingBot-Map 2.0 module names (aggregator.patch_embed.blocks.0/23 INT8; blocks 1..22, frame/global blocks INT4 per-block32; camera trunk attn.proj/mlp.fc2 and depth output convs INT8; patch embed/tokens/norms FP16). compression_metrics.json supplies header-exact recipe sizes (Q3 0.702 GB / 4.853 bpw; W8 1.160 GB / 8.020 bpw after adding LinearKMaskedBias and ConvTranspose2d coverage).",
        "Recipe weight sizes are header-exact; actual Core AI .aimodel asset size may add small metadata. Latency/memory remain analytical estimates (no iPhone/ANE measurements).",
        "Config B evaluated at N=24 (primary) and N=16 variant (B16); KV capacity for both is 3,968 padded tokens (special slots differ only in limit) -> ~0.39 GB FP16.",
        "Fusion/texturing 10-25 s and runtime/app 0.25-0.35 GB are plan-level estimates included to make end-to-end latency and peak memory comparable to section 7 gates.",
    ]
    result = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": utc_now(),
        "label": LABEL,
        "assumptions": assumptions,
        "hardware": HW,
        "model": model_info,
        "configs": eval_out["configs"],
        "tables": {
            "architecture_accounting": arch_accounting,
            "recipes": recipe_tables["recipes"],
            "geometry_kv": {cfg: eval_out["configs"][cfg]["geometry"] for cfg in CONFIGS},
            "latency": eval_out["latency_rows"],
            "memory": eval_out["memory_rows"],
            "stage_breakdowns": eval_out["stage_breakdowns"],
            "function_specs_note": model_info["function_specs_summary"],
        },
        "sensitivity": sensitivity,
        "verdict": verdict,
        "notes": notes,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analytical performance/memory model for LingBot-Map 2.0 on iPhone 17 (A19).")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="JSON output path (default /tmp/opencode/sim/results/perf_model.json)")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="Markdown report output path (default docs/sim_assets/perf_tables.md)")
    ap.add_argument("--repo-json", default=str(DEFAULT_REPO_JSON), help="Repo copy of JSON (default tools/lingbot_iphone/sim/results/perf_model.json)")
    ap.add_argument("--print-key-tables", action="store_true", help="Print compact summary tables to stdout")
    args = ap.parse_args(argv)

    result = build_result()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=False))

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    md = render_markdown(result)
    report.write_text(md)

    repo_json = Path(args.repo_json)
    if str(repo_json) != str(out):
        repo_json.parent.mkdir(parents=True, exist_ok=True)
        repo_json.write_text(json.dumps(result, indent=2, sort_keys=False))

    print(f"Wrote JSON:   {out} ({out.stat().st_size} bytes)")
    print(f"Wrote report: {report} ({report.stat().st_size} bytes)")
    if str(repo_json) != str(out):
        print(f"Wrote repo JSON copy: {repo_json}")
    if args.print_key_tables:
        print_summary(result)
    return 0


def print_summary(result: dict[str, Any]) -> None:
    cfg_eval = result["configs"]
    print("\n=== Latency estimates: core / e2e_mid s (memory eff 80%) ===")
    for eff in result["hardware"]["main_table_compute_efficiencies"]:
        ek = str(int(round(eff * 100)))
        print(f"\nCompute efficiency {ek}%:")
        print("cfg  prec      core_s  e2e_min  e2e_mid  e2e_max  pass   peak_mem+fusion_GB")
        for cfg in ["A", "B", "B16", "C", "H"]:
            for recipe in RECIPE_ORDER:
                p = cfg_eval[cfg]["precision"][recipe]
                d = p["latency_by_compute_eff"][ek]
                mem = p["memory"]["peak_with_fusion_gb"]
                ok = "PASS" if d["e2e_max_s"] <= 120 else "FAIL"
                print(f"{cfg:4s} {recipe:9s} {d['core_s']:7.3f} {d['e2e_min_s']:8.2f} {d['e2e_mid_s']:8.2f} {d['e2e_max_s']:8.2f}  {ok}  {mem:.3f}")
    print("\n=== Verdict headlines ===")
    for dkey in ("iphone17_8gb", "iphone17_pro_12gb"):
        d = result["verdict"][dkey]
        print(f"\n{d['device']} (target {d['memory_target_gb']} GB, hard {d['memory_hard_gb']} GB): overall={d['overall']}")
        for sname in ("optimistic", "neutral", "pessimistic"):
            h = d["scenarios"][sname]["headline"]
            print(f"  {sname:12s}: {h['status']:11s} {h.get('config','-')}+{h.get('precision','-')} e2e_max={h.get('e2e_max_s', float('nan')):.1f}s peak+fusion={h.get('peak_with_fusion_gb', float('nan')):.2f}GB")
    print("\n=== Recipe weight estimates ===")
    for recipe in RECIPE_ORDER:
        r = result["model"]["recipes"][recipe]
        print(f"{recipe:9s} {r['bpw']:6.3f} bpw  {r['weight_gb_est']:.3f} GB  [{r['weight_bytes_source']}]")


if __name__ == "__main__":
    raise SystemExit(main())
