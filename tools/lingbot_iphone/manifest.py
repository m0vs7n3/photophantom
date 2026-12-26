"""Asset manifest for the iPhone LingBot-Map 2.0 Core AI package (schema v1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_spec(name: str, shape: list | tuple, dtype: str = "float16") -> dict[str, Any]:
    """A named tensor spec: shape entries are ints or symbolic strings (e.g. 'n')."""
    return {"name": str(name), "shape": [s if isinstance(s, str) else int(s) for s in shape], "dtype": str(dtype)}


def build_manifest(
    *,
    functions: list[dict[str, Any]],
    assets: list[dict[str, Any]],
    width: int,
    height: int,
    max_frames: int,
    window: int,
    precision: str = "fp16",
    source_repo: str = "robbyant/lingbot-map-v2-base-streaming",
    source_sha256: str | None = None,
    upstream_commit: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-v1 manifest dict. Call ``validate_manifest`` before saving."""
    from tools.lingbot_iphone import constants as C

    man: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model": {
            "name": "lingbot-map-v2-base-streaming",
            "source_repo": source_repo,
            "source_sha256": source_sha256,
            "upstream_commit": upstream_commit,
        },
        "precision": precision,
        "geometry": {
            "width": int(width),
            "height": int(height),
            "patches_per_frame": C.num_patches(width, height),
            "tokens_per_frame": C.tokens_per_frame(width, height),
        },
        "sequence": {
            "prefix_frames": C.PREFIX_FRAMES,
            "window": int(window),
            "max_frames": int(max_frames),
            "capacity": C.cache_token_counts(width, height, window=window, max_frames=max_frames),
        },
        "partition": {
            "num_chunks": C.NUM_CHUNKS,
            "chunk_layers": C.CHUNK_LAYERS,
            "feature_layers": list(C.FEATURE_LAYERS),
            "state_layout": "prefix_patches | window_patches | special_tokens",
        },
        "functions": functions,
        "assets": assets,
    }
    if extra:
        man["extra"] = extra
    return man


def validate_manifest(manifest: dict[str, Any], asset_root: str | Path | None = None) -> None:
    """Raise ValueError if the manifest is malformed. Optionally verify assets on disk."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported manifest schema_version: {manifest.get('schema_version')!r}")
    for key in ("model", "precision", "geometry", "sequence", "partition", "functions", "assets"):
        if key not in manifest:
            raise ValueError(f"manifest missing required key: {key}")
    names = [f.get("name") for f in manifest["functions"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate function names in manifest")
    for fn in manifest["functions"]:
        for key in ("name", "entrypoint", "asset", "inputs", "states", "outputs"):
            if key not in fn:
                raise ValueError(f"function {fn.get('name')!r} missing key {key!r}")
        for group in ("inputs", "states", "outputs"):
            for spec in fn[group]:
                for k in ("name", "shape", "dtype"):
                    if k not in spec:
                        raise ValueError(f"{fn['name']}.{group} entry missing {k!r}: {spec}")
    if asset_root is not None:
        root = Path(asset_root)
        for asset in manifest["assets"]:
            p = root / asset["path"]
            if not (p.is_file() or p.is_dir()):
                raise FileNotFoundError(f"manifest asset missing on disk: {p}")
            try:
                actual_bytes = path_bytes(p)
            except FileNotFoundError:
                raise FileNotFoundError(f"manifest asset missing on disk: {p}") from None
            if "bytes" in asset and actual_bytes != asset["bytes"]:
                raise ValueError(f"asset size mismatch for {p}: {actual_bytes} != {asset['bytes']}")
            if asset.get("sha256") and sha256_path(p) != asset["sha256"]:
                raise ValueError(f"asset sha256 mismatch for {p}")


def save_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    validate_manifest(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return path


def load_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    data = json.loads(path.read_text())
    validate_manifest(data)
    return data


def path_bytes(path: str | Path) -> int:
    """Size of a file, or total size of regular files inside a directory (e.g. .aimodel)."""
    p = Path(path)
    if p.is_file():
        return p.stat().st_size
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    raise FileNotFoundError(f"asset path does not exist: {p}")


def sha256_path(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, or a deterministic content+name hash for a directory bundle.

    File hashes are identical to ``sha256_file``. Directory bundles (Core AI
    ``.aimodel`` assets) are hashed over sorted relative paths plus each file's
    own SHA-256, so renaming files or adding files changes the digest.
    """
    p = Path(path)
    if p.is_file():
        return sha256_file(p, chunk_size=chunk_size)
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted((f for f in p.rglob("*") if f.is_file()), key=lambda q: q.relative_to(p).as_posix()):
            rel = f.relative_to(p).as_posix().encode("utf-8")
            digest = sha256_file(f, chunk_size=chunk_size).encode("ascii")
            h.update(len(rel).to_bytes(8, "little"))
            h.update(rel)
            h.update(digest)
        return h.hexdigest()
    raise FileNotFoundError(f"asset path does not exist: {p}")


def file_asset(path: str | Path, asset_root: str | Path) -> dict[str, Any]:
    """Describe a file or directory asset relative to ``asset_root`` (path, bytes, sha256)."""
    p = Path(path)
    root = Path(asset_root)
    rel = p.resolve().relative_to(root.resolve()).as_posix() if p.is_absolute() else p.as_posix()
    return {"path": rel, "bytes": path_bytes(p), "sha256": sha256_path(p)}


def resolve_asset(manifest: dict[str, Any], asset_root: str | Path, rel_path: str) -> Path:
    out = (Path(asset_root) / rel_path).resolve()
    root = Path(asset_root).resolve()
    if root not in out.parents and out != root:
        raise ValueError(f"asset path escapes manifest root: {rel_path}")
    return out
