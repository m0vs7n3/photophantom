"""Download and verify the LingBot-Map 2.0 Base Streaming checkpoint.

Usage (from the repository root)::

    python -m tools.lingbot_iphone.fetch_weights \
        --out models/lingbot-map-v2-base-streaming --verify

The checkpoint is large (~4.6 GB, all FP32 safetensors) and is NOT committed.
This module is safe to import without Hugging Face credentials; the
``huggingface_hub`` import happens lazily inside the download function.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from tools.lingbot_iphone import constants as C

# Upstream `lingbot_map2.utils.checkpoint._RELEASE_SAFETENSORS`: config.json's
# `sha256` identifies the original PyTorch export (`model_weights.pt`), while
# the published safetensors file has this pinned digest. When SHA256SUMS is not
# present beside the download we use the upstream pin so `--verify` works for
# the safetensors artifact requested by constants.HF_FILENAMES.
_SAFETENSORS_RELEASE_MAP = {
    "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27":
        "9dcd47971f8915e731f19ff50cc42bbdbca97ffd50e3fa138d1e98f707732aeb",
}

WEIGHTS_FILENAMES = ("model.safetensors", "model_weights.pt")


def _sha256_file(path: str | Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_weights(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "config.json").is_file()
        and any((path / name).is_file() for name in WEIGHTS_FILENAMES)
    )


def find_weights_dir(explicit: str | Path | None = None) -> Path:
    """Locate a local weights directory containing config.json + weights.

    Search order: ``explicit`` (if given), ``$LINGBOT_WEIGHTS_DIR``, then
    ``constants.WEIGHTS_DIR`` (``models/lingbot-map-v2-base-streaming`` by default).
    Raises FileNotFoundError with the exact fetch command when missing.
    """
    fetch_cmd = (
        "python -m tools.lingbot_iphone.fetch_weights "
        "--out models/lingbot-map-v2-base-streaming --verify"
    )
    if explicit is not None:
        p = Path(explicit).expanduser()
        if _has_weights(p):
            return p.resolve()
        raise FileNotFoundError(
            f"LingBot-Map weights not found in explicit directory {p}: expected "
            f"config.json and one of {list(WEIGHTS_FILENAMES)}. Download them with:\n  {fetch_cmd}"
        )
    candidates: list[Path] = []
    env_dir = os.environ.get("LINGBOT_WEIGHTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    default_dir = Path(C.WEIGHTS_DIR).expanduser()
    if default_dir not in candidates:
        candidates.append(default_dir)
    for candidate in candidates:
        if _has_weights(candidate):
            return candidate.resolve()
    checked = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"LingBot-Map weights not found (checked: {checked}). Expected config.json "
        f"and one of {list(WEIGHTS_FILENAMES)}. Download them with:\n  {fetch_cmd}\n"
        "or set LINGBOT_WEIGHTS_DIR to an existing checkpoint directory."
    )


def _parse_sha256sums(path: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest, name = parts[0], parts[1].lstrip("*")
        hashes[name] = digest.lower()
    return hashes


def verify_checkpoint(
    weights_dir: str | Path,
    *,
    filename: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify a checkpoint file's SHA-256 and return a JSON-friendly report.

    Resolution of the expected digest for ``model.safetensors``:

    1. an explicit ``expected_sha256`` argument;
    2. ``SHA256SUMS`` beside the weights (the upstream release manifest);
    3. the upstream pinned safetensors digest for config.json's ``sha256``;
    4. config.json's ``sha256`` itself.

    For ``model_weights.pt`` the config.json ``sha256`` is the expected digest.
    Raises RuntimeError on mismatch.
    """
    root = Path(weights_dir).expanduser()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing {config_path}; run fetch_weights first")
    config = json.loads(config_path.read_text())
    config_sha = str(config.get("sha256", "")).lower()

    if filename is None:
        for candidate in WEIGHTS_FILENAMES:
            if (root / candidate).is_file():
                filename = candidate
                break
        if filename is None:
            raise FileNotFoundError(
                f"no weights file ({list(WEIGHTS_FILENAMES)}) in {root}; "
                "run: python -m tools.lingbot_iphone.fetch_weights --out "
                "models/lingbot-map-v2-base-streaming --verify"
            )
    target = root / filename
    if not target.is_file():
        raise FileNotFoundError(f"weights file missing: {target}")

    expected = expected_sha256.lower() if expected_sha256 else None
    source = "explicit"
    sums_path = root / "SHA256SUMS"
    sums = _parse_sha256sums(sums_path) if sums_path.is_file() else {}
    if expected is None and filename in sums:
        expected = sums[filename]
        source = "SHA256SUMS"
    if expected is None and filename == "model.safetensors" and config_sha in _SAFETENSORS_RELEASE_MAP:
        expected = _SAFETENSORS_RELEASE_MAP[config_sha]
        source = "upstream pinned safetensors digest for config.sha256"
    if expected is None:
        expected = config_sha
        source = "config.json sha256"

    actual = _sha256_file(target)
    report: dict[str, Any] = {
        "weights_dir": str(root.resolve()),
        "filename": filename,
        "path": str(target.resolve()),
        "bytes": target.stat().st_size,
        "sha256": actual,
        "config_sha256": config_sha,
        "expected_sha256": expected,
        "expected_source": source,
        "matches_config_sha256": actual == config_sha,
        "verified": actual == expected,
    }
    if sums:
        report["sha256sums_entries"] = sums
        if "model_weights.pt" in sums and config_sha:
            report["config_matches_sums_model_weights"] = sums["model_weights.pt"] == config_sha
    if not expected or actual != expected:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch for {target}: computed {actual}, "
            f"expected {expected} (source: {source}). Do not load these weights; "
            "delete the file and re-download with fetch_weights."
        )
    return report


def download_checkpoint(
    out_dir: str | Path,
    *,
    repo_id: str = C.HF_REPO_ID,
    revision: str | None = None,
    verify: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download config.json + model.safetensors from Hugging Face into ``out_dir``."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency is installed in the venv
        raise ImportError(
            "huggingface_hub is required to download weights: pip install huggingface_hub"
        ) from exc

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    options: dict[str, Any] = {"revision": revision, "local_dir": str(out)}
    if cache_dir is not None:
        options["cache_dir"] = str(cache_dir)

    filenames = list(C.HF_FILENAMES)
    # SHA256SUMS is small and lets us verify the safetensors digest directly when present.
    for extra in ("SHA256SUMS",):
        try:
            hf_hub_download(repo_id=repo_id, filename=extra, **options)
            filenames.append(extra)
        except Exception:
            pass

    for filename in filenames:
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=filename, **options))
        dest = out / filename
        if downloaded.resolve() != dest.resolve():
            shutil.copy2(downloaded, dest)
        files[filename] = {"path": str(dest.resolve()), "bytes": dest.stat().st_size}

    report: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "out_dir": str(out.resolve()),
        "files": files,
    }
    if verify:
        report["verification"] = verify_checkpoint(out, filename="model.safetensors")
    return report


def _print_report(report: dict[str, Any]) -> None:
    print(f"repo: {report['repo_id']} revision: {report['revision']}")
    for name, info in report["files"].items():
        mb = info["bytes"] / (1024.0 * 1024.0)
        print(f"  {name}: {info['bytes']:,} bytes ({mb:.2f} MiB) -> {info['path']}")
    verification = report.get("verification")
    if verification:
        print(f"verified: {verification['filename']} sha256={verification['sha256']}")
        print(f"  expected ({verification['expected_source']}): {verification['expected_sha256']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download LingBot-Map 2.0 Base Streaming checkpoint (config.json + model.safetensors)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/lingbot-map-v2-base-streaming"),
        help="destination directory (default: models/lingbot-map-v2-base-streaming)",
    )
    parser.add_argument("--repo", default=C.HF_REPO_ID, help=f"Hugging Face repo id (default: {C.HF_REPO_ID})")
    parser.add_argument("--revision", default=None, help="optional git revision / commit hash")
    parser.add_argument("--cache-dir", type=Path, default=None, help="optional HF cache directory")
    parser.add_argument("--verify", action="store_true", help="verify SHA-256 of model.safetensors after download")
    args = parser.parse_args(argv)
    report = download_checkpoint(
        args.out,
        repo_id=args.repo,
        revision=args.revision,
        verify=args.verify,
        cache_dir=args.cache_dir,
    )
    _print_report(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
