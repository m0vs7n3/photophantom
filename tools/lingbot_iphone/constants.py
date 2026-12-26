"""Shared geometry, sequence and path constants for the iPhone LingBot-Map 2.0 pipeline.

This module is imported by every tool in ``tools/lingbot_iphone``. Keep it free of
torch / Core AI imports so unit tests can import it anywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]

# Upstream source (git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2)
UPSTREAM_DIR = Path(os.environ.get("LINGBOT_MAP2_SRC", REPO_ROOT / "third_party" / "lingbot-map-v2"))
HF_REPO_ID = "robbyant/lingbot-map-v2-base-streaming"
HF_FILENAMES = ("config.json", "model.safetensors")
# Local weights directory containing config.json + model.safetensors (or .pt)
WEIGHTS_DIR = Path(os.environ.get("LINGBOT_WEIGHTS_DIR", REPO_ROOT / "models" / "lingbot-map-v2-base-streaming"))
# Exported iPhone assets live here (gitignored via models/)
IPHONE_MODELS_DIR = Path(os.environ.get("LINGBOT_IPHONE_MODELS_DIR", REPO_ROOT / "models" / "iphone_lingbot2"))

# ---- Architecture (LingBot-Map 2.0 Base Streaming, dinov3_vitl16_causal24) ----
PATCH_SIZE = 16
EMBED_DIM = 1024
NUM_HEADS = 16
HEAD_DIM = EMBED_DIM // NUM_HEADS  # 64
NUM_LAYERS = 24
SPECIAL_TOKENS = 5          # 1 camera token + 4 register tokens per frame
CAMERA_TOKEN_INDEX = 0
DINO_CLS_TOKENS = 5         # 1 CLS + 4 storage tokens inside the DINOv3 encoder
DINO_STORAGE_TOKENS = 4
PREFIX_FRAMES = 8           # config.scale_frames: mandatory initialization prefix
DEFAULT_WINDOW = 8          # phone window; upstream default 64 is too large
DEFAULT_MAX_FRAMES = 16
FEATURE_LAYERS = (4, 11, 17, 23)
FEATURE_CHANNELS = 2 * EMBED_DIM  # 2048 = cat(frame_tokens, global_tokens)
CAMERA_DIM = FEATURE_CHANNELS      # 2048
CAMERA_ITERATIONS = 4
CAMERA_TRUNK_LAYERS = 4
DEPTH_FEATURES = 4
CHUNK_LAYERS = 4
NUM_CHUNKS = NUM_LAYERS // CHUNK_LAYERS  # 6
CACHE_ALIGN = 64

# Phone configs from docs/IPHONE_LINGBOT2_PLAN.md section 6
CONFIGS = {
    "A": {"width": 256, "height": 144, "max_frames": 16, "window": 8},
    "B": {"width": 320, "height": 192, "max_frames": 24, "window": 8},
    "C": {"width": 224, "height": 128, "max_frames": 12, "window": 4},
}

# Canonical function names in the exported manifest
EXPECTED_FUNCTIONS = (
    ["frame_encoder"]
    + [f"stream_chunk_{k}_prefill" for k in range(NUM_CHUNKS)]
    + [f"stream_chunk_{k}_step" for k in range(NUM_CHUNKS)]
    + ["camera_head", "depth_head"]
)


def validate_size(width: int, height: int) -> None:
    """Raise ValueError unless width/height are positive multiples of 16."""
    for name, value in (("width", width), ("height", height)):
        if not isinstance(value, int) or value <= 0 or value % PATCH_SIZE != 0:
            raise ValueError(f"{name} must be a positive multiple of {PATCH_SIZE}, got {value!r}")


def grid_size(width: int, height: int) -> tuple[int, int]:
    validate_size(width, height)
    return width // PATCH_SIZE, height // PATCH_SIZE  # (grid_w, grid_h)


def num_patches(width: int, height: int) -> int:
    gw, gh = grid_size(width, height)
    return gw * gh


def tokens_per_frame(width: int, height: int) -> int:
    """T = P + 5: 1 camera + 4 register special tokens followed by P patch tokens."""
    return num_patches(width, height) + SPECIAL_TOKENS


def round_up(value: int, multiple: int = CACHE_ALIGN) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def cache_token_counts(width: int, height: int, *, window: int = DEFAULT_WINDOW, max_frames: int = DEFAULT_MAX_FRAMES) -> dict:
    """Static KV-cache slot counts per layer for the phone cache layout.

    Layout: prefix patches (8 frames, always resident) | sliding-window patch tokens
    (up to ``window`` post-prefix frames) | special tokens for all committed frames.
    """
    if window < 0 or max_frames < PREFIX_FRAMES:
        raise ValueError(f"invalid sequence geometry: window={window}, max_frames={max_frames}")
    p = num_patches(width, height)
    prefix_patches = PREFIX_FRAMES * p
    window_patches = window * p
    special_tokens = SPECIAL_TOKENS * max_frames
    return {
        "patches_per_frame": p,
        "tokens_per_frame": p + SPECIAL_TOKENS,
        "prefix_patch_slots": prefix_patches,
        "window_patch_slots": window_patches,
        "special_slots": special_tokens,
        "active_total_capacity": prefix_patches + window_patches + special_tokens,
        "padded_total_capacity": round_up(prefix_patches + window_patches + special_tokens),
    }


def active_cache_tokens(committed_frames: int, width: int, height: int, *, window: int) -> dict:
    """Exact active token counts after ``committed_frames`` frames have been committed."""
    p = num_patches(width, height)
    n = int(committed_frames)
    prefix_active = min(n, PREFIX_FRAMES)
    window_active = min(max(n - PREFIX_FRAMES, 0), window)
    return {
        "prefix_patches": prefix_active * p,
        "window_patches": window_active * p,
        "special_tokens": n * SPECIAL_TOKENS,
        "total": prefix_active * p + window_active * p + n * SPECIAL_TOKENS,
    }


def chunk_layer_indices(chunk_index: int) -> list[int]:
    if not 0 <= chunk_index < NUM_CHUNKS:
        raise ValueError(f"chunk_index must be in [0, {NUM_CHUNKS - 1}], got {chunk_index}")
    start = chunk_index * CHUNK_LAYERS
    return list(range(start, start + CHUNK_LAYERS))


def chunk_feature_layers(chunk_index: int) -> list[int]:
    """Layer numbers (0-based global-block layer indices) whose features this chunk emits."""
    layers = set(chunk_layer_indices(chunk_index))
    return [layer for layer in FEATURE_LAYERS if layer in layers]


def ensure_upstream_on_path() -> Path:
    """Add the upstream lingbot-map-v2 repo to sys.path and return its path."""
    import sys

    path = UPSTREAM_DIR
    if not (path / "lingbot_map2").is_dir():
        raise FileNotFoundError(
            f"Upstream lingbot-map-v2 not found at {path}. Run:\n"
            "  git clone https://github.com/Robbyant/lingbot-map-v2.git third_party/lingbot-map-v2\n"
            "or set LINGBOT_MAP2_SRC to an existing checkout."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def func_name_for_chunk(chunk_index: int, phase: str) -> str:
    if phase not in ("prefill", "step"):
        raise ValueError(f"phase must be 'prefill' or 'step', got {phase!r}")
    if not 0 <= chunk_index < NUM_CHUNKS:
        raise ValueError(f"chunk_index must be in [0, {NUM_CHUNKS - 1}]")
    return f"stream_chunk_{chunk_index}_{phase}"
