"""Phase 2 macOS 27 validation driver for the iPhone LingBot-Map 2.0 Core AI bundle.

This CLI orchestrates the full Phase 2 export + validation flow on an Apple
silicon Mac running macOS 27:

1. preflight checks (darwin/arm64, macOS >= 27, Xcode/Metal toolchain hints,
   ``coreai_torch`` / ``coreai.runtime`` imports, ``coreai-opt`` version,
   weights directory, output directory);
2. per config (``A``/``B``/``C``): ``export_coreai.export_all`` to
   ``<out_dir>/<config>/<precision>/`` (``manifest.json`` + ``specials.bin`` +
   ``*.aimodel``);
3. manifest verification via ``manifest.load_manifest`` / ``validate_manifest``
   (asset sizes + SHA-256);
4. optional AOT compilation of each ``.aimodel`` via
   ``xcrun coreai-build compile <asset> --platform iOS --preferred-compute neural-engine``;
5. parity: ``eval_parity golden`` -> ``check`` -> ``exported`` subprocesses.

It writes a combined ``phase2_report.json`` (schema below) and exits:

* ``0`` on full success or in ``--plan`` mode;
* ``2`` when the host is blocked (non-macOS, missing Core AI, missing weights);
* ``1`` when validation ran on macOS but an export/manifest/parity check failed.

On Linux / non-macOS (or without Core AI) use ``--plan`` (alias
``--dry-run-plan``): it performs only non-macOS-safe checks, never imports
``coreai``/``coreai_torch``, writes a plan report, and exits ``0``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone.fetch_weights import find_weights_dir

SCHEMA_VERSION = 1
REQUIRED_MACOS_MAJOR = 27
DEFAULT_OUT_DIR = "models/iphone_lingbot2"
AOT_COMMAND_TEMPLATE = (
    "xcrun coreai-build compile <asset>.aimodel --platform iOS "
    "--preferred-compute neural-engine"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    return path


def _tail(text: str | None, limit: int = 4000) -> str:
    if not text:
        return ""
    text = str(text)
    return text if len(text) <= limit else text[-limit:]


def _run_cmd(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = 60.0,
) -> dict[str, Any]:
    """Run a subprocess and return a JSON-friendly capture (never raises)."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "command": list(cmd),
            "returncode": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    except FileNotFoundError as exc:
        return {
            "command": list(cmd),
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "error": f"command not found: {cmd[0]}",
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": list(cmd),
            "returncode": 124,
            "stdout": _tail(exc.stdout if isinstance(exc.stdout, str) else ""),
            "stderr": _tail(exc.stderr if isinstance(exc.stderr, str) else ""),
            "error": f"timeout after {timeout}s",
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "command": list(cmd),
            "returncode": 1,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }


def _parse_configs(raw: str) -> list[str]:
    configs: list[str] = []
    for part in str(raw).split(","):
        name = part.strip().upper()
        if not name:
            continue
        if name not in C.CONFIGS:
            raise ValueError(
                f"unknown config {name!r}; expected comma-separated subset of {sorted(C.CONFIGS)}"
            )
        if name not in configs:
            configs.append(name)
    if not configs:
        raise ValueError("at least one config is required (e.g. --configs A or A,B,C)")
    return configs


def _resolve_out_dir(out_dir: str | Path | None) -> Path:
    if out_dir is None:
        return Path(DEFAULT_OUT_DIR).expanduser()
    return Path(out_dir).expanduser()


def _parse_macos_major(version: str | None) -> int | None:
    if not version:
        return None
    head = str(version).strip().split(".")[0]
    try:
        return int(head)
    except ValueError:
        return None


def _python_metadata_version(names: tuple[str, ...]) -> str | None:
    try:
        from importlib import metadata
    except Exception:  # pragma: no cover
        return None
    for name in names:
        try:
            return metadata.version(name)
        except Exception:
            continue
    return None


def _module_spec_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _weights_display(args: argparse.Namespace) -> str:
    if args.weights_dir is not None:
        return str(args.weights_dir)
    return "models/lingbot-map-v2-base-streaming"


def _build_macos_commands(
    configs: list[str],
    out_dir: Path,
    precision: str,
    weights_display: str,
    *,
    compile_aot: bool,
    seed: int,
    skip_export: bool = False,
    skip_parity: bool = False,
) -> list[str]:
    flags = f"--configs {','.join(configs)} --out-dir {out_dir} --precision {precision}"
    if compile_aot:
        flags += " --compile-aot"
    if skip_export:
        flags += " --skip-export"
    if skip_parity:
        flags += " --skip-parity"
    cmds = [
        "python3 -m pip install -U coreai-torch coreai-opt",
        f"python -m tools.lingbot_iphone.fetch_weights --out {weights_display} --verify",
        f"python -m tools.lingbot_iphone.phase2_validate {flags}",
    ]
    for cfg in configs:
        assets_dir = out_dir / cfg / precision
        report_dir = out_dir / "reports" / cfg / precision
        golden_dir = report_dir / "golden"
        preset = C.CONFIGS[cfg]
        cmds.append(
            "python -m tools.lingbot_iphone.export_coreai "
            f"--config {cfg} --precision {precision} --out-dir {assets_dir} "
            f"--weights-dir {weights_display} "
            f"--width {preset['width']} --height {preset['height']} "
            f"--max-frames {preset['max_frames']} --window {preset['window']}"
        )
        cmds.append(
            "python -m tools.lingbot_iphone.eval_parity golden "
            f"--out {golden_dir} --config {cfg} --weights-dir {weights_display} --seed {seed}"
        )
        cmds.append(
            "python -m tools.lingbot_iphone.eval_parity check "
            f"--golden {golden_dir} --weights-dir {weights_display}"
        )
        cmds.append(
            "python -m tools.lingbot_iphone.eval_parity exported "
            f"--asset-dir {assets_dir} --golden {golden_dir}"
        )
    if compile_aot:
        cmds.append(AOT_COMMAND_TEMPLATE)
    return cmds


def _platform_info(macos_version: str | None = None) -> dict[str, Any]:
    return {
        "system": sys.platform,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "macos_version": macos_version if macos_version is not None else (
            platform.mac_ver()[0] or None
        ),
        "python": platform.python_version(),
        "python_executable": sys.executable,
    }


def _probe_weights(weights_dir: str | Path | None) -> tuple[dict[str, Any], Path | None]:
    try:
        wd = find_weights_dir(weights_dir)
    except Exception as exc:
        return {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "error": str(exc),
        }, None
    files: dict[str, Any] = {}
    for name in ("config.json", "model.safetensors", "model_weights.pt"):
        p = wd / name
        if p.is_file():
            files[name] = {"path": str(p), "bytes": p.stat().st_size}
    return {"ok": True, "detail": str(wd), "path": str(wd), "files": files}, wd


def _probe_out_dir(out_dir: Path) -> dict[str, Any]:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        writable = os.access(out_dir, os.W_OK)
        return {
            "ok": bool(writable),
            "detail": str(out_dir),
            "path": str(out_dir),
            "writable": bool(writable),
        }
    except Exception as exc:
        return {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "path": str(out_dir),
            "error": str(exc),
        }


def _plan_checks(
    args: argparse.Namespace,
    out_dir: Path,
    configs: list[str],
) -> tuple[dict[str, Any], list[str], list[str], Path | None]:
    """Non-macOS-safe checks for plan mode (does not import coreai/coreai_torch/torch)."""
    checks: dict[str, Any] = {}
    blockers: list[str] = []
    warnings: list[str] = []
    is_darwin = sys.platform == "darwin"
    machine = platform.machine()
    mac_ver = platform.mac_ver()[0] if is_darwin else None
    if is_darwin:
        sw = _run_cmd(["sw_vers", "-productVersion"], timeout=10)
        if sw.get("returncode") == 0 and str(sw.get("stdout", "")).strip():
            mac_ver = str(sw["stdout"]).strip()
    mac_major = _parse_macos_major(mac_ver)

    checks["platform"] = {
        "ok": bool(is_darwin and machine == "arm64"),
        "detail": f"{sys.platform}/{machine}",
        "required": f"macOS {REQUIRED_MACOS_MAJOR}+ on Apple silicon (arm64)",
    }
    if not checks["platform"]["ok"]:
        blockers.append(
            f"platform: real export/parity requires macOS {REQUIRED_MACOS_MAJOR}+ on Apple silicon; "
            f"this host is {sys.platform}/{machine} (plan mode only)"
        )

    checks["macos_version"] = {
        "ok": bool(mac_major is not None and mac_major >= REQUIRED_MACOS_MAJOR),
        "detail": mac_ver or f"not macOS ({sys.platform})",
        "required": f">= {REQUIRED_MACOS_MAJOR}",
    }
    if not checks["macos_version"]["ok"]:
        blockers.append(
            f"macos_version: macOS {REQUIRED_MACOS_MAJOR}+ required for Core AI; "
            f"detected {checks['macos_version']['detail']}"
        )

    py_ok = sys.version_info >= (3, 11)
    checks["python"] = {
        "ok": bool(py_ok),
        "detail": platform.python_version(),
        "required": ">= 3.11",
    }
    if not py_ok:
        blockers.append(f"python: Python 3.11+ required, got {platform.python_version()}")

    torch_ver = _python_metadata_version(("torch",))
    torch_available = _module_spec_available("torch")
    checks["torch"] = {
        "ok": bool(torch_available),
        "detail": torch_ver or ("installed" if torch_available else "not installed"),
        "required": True,
    }
    if not torch_available:
        blockers.append("torch: PyTorch is not installed (pip install torch)")

    ctorch_ver = _python_metadata_version(("coreai-torch", "coreai_torch"))
    ctorch_available = _module_spec_available("coreai_torch")
    checks["coreai_torch"] = {
        "ok": bool(ctorch_available),
        "detail": ctorch_ver or ("installed" if ctorch_available else "not installed"),
        "note": "coreai-torch is only available on macOS 27 / Apple silicon",
    }
    if not ctorch_available:
        blockers.append(
            "coreai_torch: not installed on this host; on macOS 27 run "
            "`python3 -m pip install -U coreai-torch coreai-opt`"
        )

    coreai_available = _module_spec_available("coreai")
    coreai_ver = _python_metadata_version(("coreai", "coreai-core"))
    checks["coreai_runtime"] = {
        "ok": bool(coreai_available),
        "detail": coreai_ver or ("installed" if coreai_available else "not installed"),
        "note": "ships with coreai-torch (coreai.runtime / coreai.authoring)",
    }
    if not coreai_available:
        blockers.append("coreai_runtime: `coreai` package/runtime is not available on this host")

    opt_ver = _python_metadata_version(("coreai-opt", "coreai_opt"))
    opt_available = _module_spec_available("coreai_opt")
    checks["coreai_opt"] = {
        "ok": bool(opt_available),
        "detail": opt_ver or ("installed" if opt_available else "not installed"),
        "required": True,
    }
    if not opt_available:
        blockers.append("coreai_opt: not installed (pip install -U coreai-opt)")

    xcrun_path = shutil.which("xcrun")
    coreai_build_path = None
    coreai_build_detail = "not checked outside macOS"
    if is_darwin and xcrun_path:
        res = _run_cmd(["xcrun", "--find", "coreai-build"], timeout=15)
        if res.get("returncode") == 0:
            coreai_build_path = str(res.get("stdout", "")).strip() or None
            coreai_build_detail = coreai_build_path or "found"
        else:
            coreai_build_detail = (res.get("stderr") or res.get("stdout") or "not found").strip()
    elif is_darwin:
        coreai_build_detail = "xcrun not found"
    checks["xcrun"] = {
        "ok": bool(xcrun_path),
        "detail": xcrun_path or "not available on this host",
        "note": "Xcode command-line tools required on macOS",
    }
    checks["coreai_build"] = {
        "ok": bool(coreai_build_path),
        "available": bool(coreai_build_path),
        "detail": coreai_build_detail,
        "path": coreai_build_path,
        "optional": True,
        "note": f"optional AOT compile: {AOT_COMMAND_TEMPLATE}",
    }
    if not xcrun_path:
        warnings.append("xcrun: not available on this host (needed on macOS for AOT compile)")

    weights_check, wd = _probe_weights(args.weights_dir)
    checks["weights_dir"] = weights_check
    if not weights_check["ok"]:
        blockers.append(f"weights_dir: {weights_check['detail']}")

    out_check = _probe_out_dir(out_dir)
    checks["out_dir"] = out_check
    if not out_check["ok"]:
        blockers.append(f"out_dir: {out_check['detail']}")

    return checks, blockers, warnings, wd


def _import_probe(module_name: str, version_names: tuple[str, ...] = ()) -> dict[str, Any]:
    try:
        mod = __import__(module_name)
    except Exception as exc:
        return {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "error": str(exc),
        }
    version = getattr(mod, "__version__", None) or _python_metadata_version(version_names)
    return {
        "ok": True,
        "detail": version or "imported",
        "version": version,
        "module_path": getattr(mod, "__file__", None),
    }


def _metadata_probe(module_name: str, version_names: tuple[str, ...] = ()) -> dict[str, Any]:
    """Check a package via metadata/find_spec without importing it."""
    available = _module_spec_available(module_name)
    version = _python_metadata_version(version_names or (module_name,))
    return {
        "ok": bool(available or version),
        "detail": version or ("installed" if available else "not installed"),
        "version": version,
    }


def _probe_coreai_runtime() -> dict[str, Any]:
    try:
        from coreai.authoring import AIModelAsset  # type: ignore  # noqa: F401
        from coreai.runtime import NDArray  # type: ignore  # noqa: F401
    except Exception as exc:
        return {
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "error": str(exc),
        }
    try:
        import coreai  # type: ignore

        version = getattr(coreai, "__version__", None) or _python_metadata_version(("coreai", "coreai-core"))
        mod_path = getattr(coreai, "__file__", None)
    except Exception:  # pragma: no cover
        version = None
        mod_path = None
    return {
        "ok": True,
        "detail": version or "imported coreai.runtime + coreai.authoring",
        "version": version,
        "module_path": mod_path,
    }


def _real_preflight(
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[dict[str, Any], list[str], list[str], Path | None]:
    """Full macOS preflight. Safe to call on any OS; records blockers instead of raising."""
    checks: dict[str, Any] = {}
    blockers: list[str] = []
    warnings: list[str] = []

    is_darwin = sys.platform == "darwin"
    machine = platform.machine()
    mac_ver = platform.mac_ver()[0] if is_darwin else None
    sw_ver_cmd: dict[str, Any] | None = None
    if is_darwin:
        sw_ver_cmd = _run_cmd(["sw_vers", "-productVersion"], timeout=10)
        if sw_ver_cmd.get("returncode") == 0 and str(sw_ver_cmd.get("stdout", "")).strip():
            mac_ver = str(sw_ver_cmd["stdout"]).strip()
    mac_major = _parse_macos_major(mac_ver)

    checks["platform"] = {
        "ok": bool(is_darwin and machine == "arm64"),
        "system": sys.platform,
        "machine": machine,
        "detail": f"{sys.platform}/{machine}",
        "required": f"macOS {REQUIRED_MACOS_MAJOR}+ on Apple silicon (arm64)",
    }
    if not checks["platform"]["ok"]:
        blockers.append(
            f"platform: requires macOS {REQUIRED_MACOS_MAJOR}+ on Apple silicon (arm64); "
            f"current host is {sys.platform}/{machine}"
        )

    checks["macos_version"] = {
        "ok": bool(mac_major is not None and mac_major >= REQUIRED_MACOS_MAJOR),
        "version": mac_ver,
        "major": mac_major,
        "required": f">= {REQUIRED_MACOS_MAJOR}",
        "detail": mac_ver or f"not macOS ({sys.platform})",
        "source": "sw_vers -productVersion" if sw_ver_cmd and sw_ver_cmd.get("returncode") == 0 else "platform.mac_ver()",
    }
    if not checks["macos_version"]["ok"]:
        blockers.append(
            f"macos_version: macOS {REQUIRED_MACOS_MAJOR}+ required for Core AI; "
            f"detected {checks['macos_version']['detail']}"
        )

    if is_darwin:
        xcode = _run_cmd(["xcode-select", "-p"], timeout=10)
        xcode_path = str(xcode.get("stdout", "")).strip()
        xcode_ok = xcode.get("returncode") == 0 and bool(xcode_path)
        checks["xcode"] = {
            "ok": xcode_ok,
            "detail": xcode_path or (xcode.get("stderr") or "").strip() or "xcode-select failed",
            "command": xcode,
        }
        if not xcode_ok:
            blockers.append(
                "xcode: Xcode command-line tools not selected; run "
                "`sudo xcode-select -s /Applications/Xcode.app/Contents/Developer`"
            )
        metal = _run_cmd(["xcrun", "--find", "metal"], timeout=15)
        metal_path = str(metal.get("stdout", "")).strip()
        metal_ok = metal.get("returncode") == 0 and bool(metal_path)
        checks["metal_toolchain"] = {
            "ok": metal_ok,
            "detail": metal_path or (metal.get("stderr") or "").strip() or "metal tool not found",
            "hint": "xcodebuild -downloadComponent MetalToolchain",
        }
        if not metal_ok:
            blockers.append(
                "metal_toolchain: Metal toolchain not found; install it with "
                "`xcodebuild -downloadComponent MetalToolchain` (Xcode 27 required)"
            )
        cb = _run_cmd(["xcrun", "--find", "coreai-build"], timeout=15)
        cb_path = str(cb.get("stdout", "")).strip() or None
        cb_ok = cb.get("returncode") == 0 and bool(cb_path)
        checks["coreai_build"] = {
            "ok": cb_ok,
            "available": cb_ok,
            "path": cb_path,
            "detail": cb_path or (cb.get("stderr") or "").strip() or "not found",
            "optional": True,
            "command": cb,
            "note": f"optional AOT compile: {AOT_COMMAND_TEMPLATE}",
        }
        if not cb_ok:
            warnings.append("coreai_build: xcrun coreai-build not available (AOT compile unavailable)")
    else:
        checks["xcode"] = {
            "ok": False,
            "detail": "not checked: not macOS",
            "required_on": "macOS 27",
        }
        checks["metal_toolchain"] = {
            "ok": False,
            "detail": "not checked: not macOS",
            "hint": "xcodebuild -downloadComponent MetalToolchain",
        }
        checks["coreai_build"] = {
            "ok": False,
            "available": False,
            "path": None,
            "detail": "not checked: not macOS",
            "optional": True,
            "note": f"optional AOT compile: {AOT_COMMAND_TEMPLATE}",
        }

    checks["coreai_torch"] = _import_probe("coreai_torch", ("coreai-torch", "coreai_torch"))
    if not checks["coreai_torch"]["ok"]:
        blockers.append(
            "coreai_torch: import failed on this host; on macOS 27 install with "
            "`python3 -m pip install -U coreai-torch coreai-opt` "
            f"({checks['coreai_torch']['detail']})"
        )
    checks["coreai_runtime"] = _probe_coreai_runtime()
    if not checks["coreai_runtime"]["ok"]:
        blockers.append(
            "coreai_runtime: `coreai.runtime` / `coreai.authoring` import failed "
            f"({checks['coreai_runtime']['detail']}); it ships with coreai-torch on macOS 27"
        )
    checks["coreai_opt"] = _metadata_probe("coreai_opt", ("coreai-opt", "coreai_opt"))
    if not checks["coreai_opt"]["ok"]:
        blockers.append(
            "coreai_opt: not installed; install with `python3 -m pip install -U coreai-opt` "
            f"({checks['coreai_opt']['detail']})"
        )

    weights_check, wd = _probe_weights(args.weights_dir)
    checks["weights_dir"] = weights_check
    if not weights_check["ok"]:
        blockers.append(
            f"weights_dir: {weights_check['detail']} (or run "
            "`python -m tools.lingbot_iphone.fetch_weights --out models/lingbot-map-v2-base-streaming --verify`)"
        )

    out_check = _probe_out_dir(out_dir)
    checks["out_dir"] = out_check
    if not out_check["ok"]:
        blockers.append(f"out_dir: {out_check['detail']}")

    return checks, blockers, warnings, wd


def _plan_config_entry(
    cfg: str,
    args: argparse.Namespace,
    out_dir: Path,
    weights_display: str,
) -> dict[str, Any]:
    preset = dict(C.CONFIGS[cfg])
    assets_dir = out_dir / cfg / args.precision
    report_dir = out_dir / "reports" / cfg / args.precision
    golden_dir = report_dir / "golden"
    export_cmd = [
        sys.executable,
        "-m",
        "tools.lingbot_iphone.export_coreai",
        "--config",
        cfg,
        "--precision",
        args.precision,
        "--out-dir",
        str(assets_dir),
        "--weights-dir",
        weights_display,
        "--width",
        str(preset["width"]),
        "--height",
        str(preset["height"]),
        "--max-frames",
        str(preset["max_frames"]),
        "--window",
        str(preset["window"]),
    ]
    golden_cmd = [
        sys.executable,
        "-m",
        "tools.lingbot_iphone.eval_parity",
        "golden",
        "--out",
        str(golden_dir),
        "--config",
        cfg,
        "--weights-dir",
        weights_display,
        "--seed",
        str(args.seed),
    ]
    check_cmd = [
        sys.executable,
        "-m",
        "tools.lingbot_iphone.eval_parity",
        "check",
        "--golden",
        str(golden_dir),
        "--weights-dir",
        weights_display,
    ]
    exported_cmd = [
        sys.executable,
        "-m",
        "tools.lingbot_iphone.eval_parity",
        "exported",
        "--asset-dir",
        str(assets_dir),
        "--golden",
        str(golden_dir),
    ]
    manifest_path = assets_dir / "manifest.json"
    existing = {
        "manifest_exists": manifest_path.is_file(),
        "specials_exists": (assets_dir / "specials.bin").is_file(),
        "aimodel_count": len(list(assets_dir.glob("*.aimodel"))) if assets_dir.is_dir() else 0,
    }
    return {
        "geometry": preset,
        "precision": args.precision,
        "assets_dir": str(assets_dir),
        "bundle_files": ["manifest.json", "specials.bin", "*.aimodel"],
        "export": {
            "status": "skipped" if args.skip_export else "planned",
            "skipped": bool(args.skip_export),
            "out_dir": str(assets_dir),
            "command": export_cmd,
        },
        "manifest": {
            "status": "planned",
            "manifest_path": str(manifest_path),
            "existing": existing,
            "verify": "manifest.load_manifest + validate_manifest(asset_root=assets_dir) + specials.bin layout",
        },
        "aot": {
            "status": "planned" if args.compile_aot else "disabled",
            "requested": bool(args.compile_aot),
            "available": False,
            "command_template": AOT_COMMAND_TEMPLATE,
            "assets": {},
        },
        "parity": {
            "status": "skipped" if args.skip_parity else "planned",
            "skipped": bool(args.skip_parity),
            "report_dir": str(report_dir),
            "golden_dir": str(golden_dir),
            "commands": {
                "golden": golden_cmd,
                "check": check_cmd,
                "exported": exported_cmd,
            },
        },
    }


def _validate_manifest_and_assets(
    assets_dir: Path,
    cfg: str,
) -> dict[str, Any]:
    """Verify manifest.json + all assets (including specials.bin) on disk."""
    from tools.lingbot_iphone import manifest as M

    manifest_path = assets_dir / "manifest.json"
    errors: list[str] = []
    info: dict[str, Any] = {
        "status": "failed",
        "manifest_path": str(manifest_path),
        "errors": errors,
    }
    if not manifest_path.is_file():
        errors.append(f"manifest.json not found at {manifest_path}")
        return info
    try:
        man = M.load_manifest(manifest_path)
    except Exception as exc:
        errors.append(f"load_manifest failed: {type(exc).__name__}: {exc}")
        return info
    try:
        M.validate_manifest(man, asset_root=assets_dir)
    except Exception as exc:
        errors.append(f"validate_manifest failed: {type(exc).__name__}: {exc}")
    info.update({
        "precision": man.get("precision"),
        "geometry": man.get("geometry"),
        "sequence": man.get("sequence"),
        "function_count": len(man.get("functions", [])),
        "functions": [f.get("name") for f in man.get("functions", [])],
        "asset_count": len(man.get("assets", [])),
        "assets": [a.get("path") for a in man.get("assets", [])],
        "pending": bool(man.get("extra", {}).get("pending", False)),
    })
    missing_functions = [name for name in C.EXPECTED_FUNCTIONS if name not in info["functions"]]
    if missing_functions:
        errors.append(f"manifest missing functions: {missing_functions}")
    expected_geom = C.CONFIGS.get(cfg)
    geom = man.get("geometry", {})
    if expected_geom and (
        geom.get("width") != expected_geom["width"] or geom.get("height") != expected_geom["height"]
    ):
        errors.append(
            f"manifest geometry {geom.get('width')}x{geom.get('height')} != config {cfg} "
            f"{expected_geom['width']}x{expected_geom['height']}"
        )
    extra_specials = man.get("extra", {}).get("specials")
    specials_path = assets_dir / "specials.bin"
    if not isinstance(extra_specials, dict):
        errors.append("manifest extra.specials missing")
    else:
        info["specials"] = extra_specials
        if extra_specials.get("path") != "specials.bin":
            errors.append(f"extra.specials.path is {extra_specials.get('path')!r}, expected 'specials.bin'")
        if extra_specials.get("dtype") != "float32" or extra_specials.get("rows") != 10 or extra_specials.get("dim") != 1024:
            errors.append(f"extra.specials metadata invalid: {extra_specials}")
    if not specials_path.is_file():
        errors.append(f"specials.bin not found at {specials_path}")
    else:
        size = specials_path.stat().st_size
        info["specials_bytes"] = size
        if size != 10 * 1024 * 4:
            errors.append(f"specials.bin is {size} bytes, expected 40960")
    specials_assets = [
        a for a in man.get("assets", []) if a.get("path") == "specials.bin" or a.get("function") == "specials"
    ]
    if not specials_assets:
        errors.append("manifest assets missing specials.bin entry")
    elif specials_assets[0].get("function") != "specials":
        errors.append("specials asset entry missing function='specials'")
    if not errors:
        info["status"] = "ok"
    return info


def _run_aot_compile(
    assets_dir: Path,
    manifest: dict[str, Any] | None,
    checks: dict[str, Any],
) -> dict[str, Any]:
    cb = checks.get("coreai_build", {})
    available = bool(cb.get("available") and cb.get("path"))
    xcrun_path = shutil.which("xcrun")
    result: dict[str, Any] = {
        "status": "ok" if available else "unavailable",
        "requested": True,
        "available": available,
        "command_template": AOT_COMMAND_TEMPLATE,
        "assets": {},
        "errors": [],
    }
    if not available or not xcrun_path:
        result["status"] = "unavailable"
        result["error"] = "xcrun coreai-build not available"
        return result
    asset_paths: list[Path] = []
    if manifest is not None:
        for a in manifest.get("assets", []):
            rel = a.get("path")
            if rel and str(rel).endswith(".aimodel"):
                asset_paths.append(assets_dir / rel)
    if not asset_paths and assets_dir.is_dir():
        asset_paths = sorted(assets_dir.glob("*.aimodel"))
    if not asset_paths:
        result["status"] = "failed"
        result["errors"].append("no .aimodel assets found to compile")
        return result
    all_ok = True
    for asset_path in asset_paths:
        cmd = [
            "xcrun",
            "coreai-build",
            "compile",
            str(asset_path),
            "--platform",
            "iOS",
            "--preferred-compute",
            "neural-engine",
        ]
        run = _run_cmd(cmd, cwd=C.REPO_ROOT, timeout=1800)
        ok = run.get("returncode") == 0
        all_ok = all_ok and ok
        result["assets"][asset_path.name] = {
            "status": "ok" if ok else "failed",
            "returncode": run.get("returncode"),
            "elapsed_s": run.get("elapsed_s"),
            "command": cmd,
            "stdout_tail": _tail(run.get("stdout")),
            "stderr_tail": _tail(run.get("stderr")),
            "error": run.get("error"),
        }
        if not ok:
            result["errors"].append(f"{asset_path.name}: coreai-build compile failed (rc={run.get('returncode')})")
    result["status"] = "ok" if all_ok else "failed"
    return result


def _run_parity(
    cfg: str,
    args: argparse.Namespace,
    out_dir: Path,
    assets_dir: Path,
    wd: Path | None,
    weights_display: str,
) -> dict[str, Any]:
    report_dir = out_dir / "reports" / cfg / args.precision
    golden_dir = report_dir / "golden"
    report_dir.mkdir(parents=True, exist_ok=True)
    weights_arg = str(wd) if wd is not None else weights_display
    env = dict(os.environ)
    if wd is not None:
        env["LINGBOT_WEIGHTS_DIR"] = str(wd)
    py = sys.executable

    steps_spec: list[tuple[str, list[str], Path]] = [
        (
            "golden",
            [
                py, "-m", "tools.lingbot_iphone.eval_parity", "golden",
                "--out", str(golden_dir),
                "--config", cfg,
                "--weights-dir", weights_arg,
                "--seed", str(args.seed),
                "--report", str(report_dir / "golden_report.json"),
            ],
            report_dir / "golden_report.json",
        ),
        (
            "check",
            [
                py, "-m", "tools.lingbot_iphone.eval_parity", "check",
                "--golden", str(golden_dir),
                "--weights-dir", weights_arg,
                "--report", str(report_dir / "check_report.json"),
            ],
            report_dir / "check_report.json",
        ),
        (
            "exported",
            [
                py, "-m", "tools.lingbot_iphone.eval_parity", "exported",
                "--asset-dir", str(assets_dir),
                "--golden", str(golden_dir),
                "--json-out", str(report_dir / "exported_parity_report.json"),
            ],
            report_dir / "exported_parity_report.json",
        ),
    ]
    steps: dict[str, Any] = {}
    all_pass = True
    prior_ok = True
    for name, cmd, report_path in steps_spec:
        if not prior_ok:
            steps[name] = {
                "status": "skipped",
                "skipped": True,
                "command": cmd,
                "report_path": str(report_path),
                "reason": "previous parity step failed",
            }
            all_pass = False
            continue
        run = _run_cmd(cmd, cwd=C.REPO_ROOT, env=env, timeout=7200)
        rc = int(run.get("returncode", 1))
        loaded: Any = None
        if report_path.is_file():
            try:
                loaded = json.loads(report_path.read_text())
            except Exception as exc:
                loaded = {"_load_error": f"{type(exc).__name__}: {exc}"}
        step_pass = rc == 0
        if isinstance(loaded, dict):
            if isinstance(loaded.get("pass"), bool) and not loaded["pass"]:
                step_pass = False
            if name == "golden" and loaded.get("status") not in (None, "ok"):
                step_pass = False
        step = {
            "status": "ok" if step_pass else "failed",
            "pass": bool(step_pass),
            "command": cmd,
            "returncode": rc,
            "elapsed_s": run.get("elapsed_s"),
            "stdout": run.get("stdout", ""),
            "stderr": run.get("stderr", ""),
            "report_path": str(report_path),
            "report_json": loaded,
        }
        if run.get("error"):
            step["error"] = run["error"]
        steps[name] = step
        if not step_pass:
            all_pass = False
            prior_ok = False

    return {
        "status": "ok" if all_pass else "failed",
        "pass": bool(all_pass),
        "skipped": False,
        "report_dir": str(report_dir),
        "golden_dir": str(golden_dir),
        "steps": steps,
    }


def _skipped_entry(status: str = "skipped", **extra: Any) -> dict[str, Any]:
    out = {"status": status, "skipped": status == "skipped"}
    out.update(extra)
    return out


def run_validation(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Run plan or real validation and return ``(report, exit_code)``."""
    configs = _parse_configs(args.configs)
    out_dir = _resolve_out_dir(args.out_dir)
    report_path = Path(args.report).expanduser() if args.report is not None else (
        out_dir / "phase2_report.json"
    )
    weights_display = _weights_display(args)
    commands = _build_macos_commands(
        configs,
        out_dir,
        args.precision,
        weights_display,
        compile_aot=args.compile_aot,
        seed=args.seed,
        skip_export=args.skip_export,
        skip_parity=args.skip_parity,
    )
    created = _utc_now()
    options = {
        "weights_dir": args.weights_dir,
        "out_dir": str(out_dir),
        "configs": configs,
        "precision": args.precision,
        "skip_export": bool(args.skip_export),
        "skip_parity": bool(args.skip_parity),
        "compile_aot": bool(args.compile_aot),
        "seed": int(args.seed),
        "plan": bool(args.plan),
        "report": str(report_path),
    }

    if args.plan:
        checks, blockers, warnings, wd = _plan_checks(args, out_dir, configs)
        if wd is not None:
            checks["weights_dir"]["path"] = str(wd)
        configs_report = {
            cfg: _plan_config_entry(cfg, args, out_dir, weights_display) for cfg in configs
        }
        report: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "mode": "plan",
            "status": "planned",
            "created_utc": created,
            "platform": _platform_info(checks.get("macos_version", {}).get("version") if sys.platform == "darwin" else None),
            "options": options,
            "checks": checks,
            "configs": configs_report,
            "pass": len(blockers) == 0,
            "blockers": blockers,
            "warnings": warnings,
            "macos_commands": commands,
            "next_commands": commands,
            "report_path": str(report_path),
        }
        _write_json(report_path, report)
        print(f"[phase2_validate] plan report written: {report_path}")
        print(f"[phase2_validate] mode=plan status=planned blockers={len(blockers)} pass={report['pass']}")
        for blocker in blockers:
            print(f"  blocker: {blocker}")
        print("[phase2_validate] run these exact commands on macOS 27 / Apple silicon:")
        for cmd in commands:
            print(f"  {cmd}")
        return report, 0

    checks, blockers, warnings, wd = _real_preflight(args, out_dir)
    platform_info = _platform_info(checks.get("macos_version", {}).get("version"))

    if blockers:
        configs_report = {}
        for cfg in configs:
            preset = dict(C.CONFIGS[cfg])
            assets_dir = out_dir / cfg / args.precision
            configs_report[cfg] = {
                "geometry": preset,
                "precision": args.precision,
                "assets_dir": str(assets_dir),
                "export": _skipped_entry("blocked"),
                "manifest": _skipped_entry("blocked"),
                "aot": {"status": "blocked", "requested": bool(args.compile_aot), "available": False, "assets": {}},
                "parity": _skipped_entry("blocked"),
            }
        report = {
            "schema_version": SCHEMA_VERSION,
            "mode": "macos",
            "status": "blocked",
            "created_utc": created,
            "platform": platform_info,
            "options": options,
            "checks": checks,
            "configs": configs_report,
            "pass": False,
            "blockers": blockers,
            "warnings": warnings,
            "macos_commands": commands,
            "next_commands": commands,
            "report_path": str(report_path),
        }
        _write_json(report_path, report)
        print(f"[phase2_validate] status=blocked; report written: {report_path}", file=sys.stderr)
        for blocker in blockers:
            print(f"  blocker: {blocker}", file=sys.stderr)
        print("[phase2_validate] run these exact commands on macOS 27 / Apple silicon:", file=sys.stderr)
        for cmd in commands:
            print(f"  {cmd}", file=sys.stderr)
        return report, 2

    # Real macOS flow.
    from tools.lingbot_iphone import export_coreai as E
    from tools.lingbot_iphone import manifest as M

    configs_report = {}
    all_configs_ok = True
    extra_warnings = list(warnings)
    for cfg in configs:
        preset = dict(C.CONFIGS[cfg])
        assets_dir = out_dir / cfg / args.precision
        configs_report[cfg] = {
            "geometry": preset,
            "precision": args.precision,
            "assets_dir": str(assets_dir),
            "export": _skipped_entry("skipped"),
            "manifest": _skipped_entry("skipped"),
            "aot": {"status": "disabled", "requested": bool(args.compile_aot), "available": False, "assets": {}},
            "parity": _skipped_entry("skipped"),
            "pass": False,
        }
        cfg_entry = configs_report[cfg]

        # 1) Export (or reuse existing bundle).
        if not args.skip_export:
            t0 = time.perf_counter()
            try:
                manifest_path = E.export_all(
                    weights_dir=wd,
                    out_dir=assets_dir,
                    precision=args.precision,
                    width=preset["width"],
                    height=preset["height"],
                    max_frames=preset["max_frames"],
                    window=preset["window"],
                    device="cpu",
                    formats=("torch", "coreai"),
                    do_export=True,
                    config=cfg,
                    dry_run=False,
                )
                export_report: Any = None
                er_path = assets_dir / "export_report.json"
                if er_path.is_file():
                    try:
                        export_report = json.loads(er_path.read_text())
                    except Exception as exc:
                        export_report = {"_load_error": f"{type(exc).__name__}: {exc}"}
                er_status = export_report.get("status") if isinstance(export_report, dict) else None
                export_ok = Path(manifest_path).is_file() and er_status in (None, "ok")
                cfg_entry["export"] = {
                    "status": "ok" if export_ok else ("partial" if er_status == "partial" else "failed"),
                    "pass": bool(export_ok),
                    "manifest_path": str(manifest_path),
                    "export_report_status": er_status,
                    "export_report_path": str(er_path),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }
            except Exception as exc:
                cfg_entry["export"] = {
                    "status": "error",
                    "pass": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                }

        # 2) Manifest + assets verification.
        manifest_info = _validate_manifest_and_assets(assets_dir, cfg)
        cfg_entry["manifest"] = manifest_info
        loaded_manifest: dict[str, Any] | None = None
        if manifest_info.get("status") == "ok":
            try:
                loaded_manifest = M.load_manifest(assets_dir / "manifest.json")
            except Exception:
                loaded_manifest = None

        # 3) Optional AOT compile.
        if args.compile_aot:
            aot_info = _run_aot_compile(assets_dir, loaded_manifest, checks)
            cfg_entry["aot"] = aot_info
            if aot_info.get("status") == "failed":
                extra_warnings.append(
                    f"config {cfg}: AOT compilation failed for some assets (see configs.{cfg}.aot)"
                )
        else:
            cfg_entry["aot"] = {
                "status": "disabled",
                "requested": False,
                "available": bool(checks.get("coreai_build", {}).get("available")),
                "command_template": AOT_COMMAND_TEMPLATE,
                "assets": {},
            }

        # 4) Parity: golden -> check -> exported.
        if args.skip_parity:
            cfg_entry["parity"] = _skipped_entry("skipped")
        elif manifest_info.get("status") != "ok":
            cfg_entry["parity"] = _skipped_entry(
                "skipped", reason="manifest verification failed; parity not run"
            )
        else:
            cfg_entry["parity"] = _run_parity(cfg, args, out_dir, assets_dir, wd, weights_display)

        export_st = cfg_entry["export"].get("status")
        manifest_st = cfg_entry["manifest"].get("status")
        parity_st = cfg_entry["parity"].get("status")
        cfg_pass = (
            export_st in ("ok", "skipped")
            and manifest_st == "ok"
            and parity_st in ("ok", "skipped")
        )
        if export_st in ("failed", "partial", "error"):
            blockers.append(f"config {cfg}: export status={export_st}")
        if manifest_st != "ok":
            blockers.append(f"config {cfg}: manifest status={manifest_st}: {cfg_entry['manifest'].get('errors')}")
        if parity_st == "failed":
            blockers.append(f"config {cfg}: parity failed (see configs.{cfg}.parity)")
        cfg_entry["pass"] = bool(cfg_pass)
        all_configs_ok = all_configs_ok and cfg_pass

    passed = bool(all_configs_ok and not blockers)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "macos",
        "status": "ok" if passed else "failed",
        "created_utc": created,
        "platform": platform_info,
        "options": options,
        "checks": checks,
        "configs": configs_report,
        "pass": passed,
        "blockers": blockers,
        "warnings": extra_warnings,
        "macos_commands": commands,
        "next_commands": commands,
        "report_path": str(report_path),
    }
    _write_json(report_path, report)
    print(
        f"[phase2_validate] status={report['status']} pass={passed} "
        f"report={report_path}"
    )
    if blockers:
        for blocker in blockers:
            print(f"  blocker: {blocker}", file=sys.stderr)
    return report, 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.lingbot_iphone.phase2_validate",
        description=(
            "Phase 2 validation driver for the iPhone LingBot-Map 2.0 Core AI bundle: "
            "preflight -> export_all (FP16) -> manifest verification -> optional AOT compile "
            "-> golden/check/exported parity. Use --plan on Linux/non-macOS hosts."
        ),
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="LingBot-Map weights dir (default: $LINGBOT_WEIGHTS_DIR or models/lingbot-map-v2-base-streaming)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=f"output root directory (default: {DEFAULT_OUT_DIR}); bundles go to <out-dir>/<config>/<precision>",
    )
    parser.add_argument(
        "--configs",
        default="A",
        help="comma-separated phone geometry configs (A, B, C; default: A)",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "fp32"],
        default="fp16",
        help="export precision (default: fp16)",
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="skip export_all; verify/parity existing bundles under <out-dir>/<config>/<precision>",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="skip golden/check/exported parity subprocesses",
    )
    parser.add_argument(
        "--dry-run-plan",
        "--plan",
        dest="plan",
        action="store_true",
        help="non-macOS-safe plan mode: checks only, no coreai import, writes plan report, exits 0",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="combined report path (default: <out-dir>/phase2_report.json)",
    )
    parser.add_argument(
        "--compile-aot",
        action="store_true",
        help="optionally run `xcrun coreai-build compile <asset> --platform iOS --preferred-compute neural-engine` per .aimodel",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="fixture seed for eval_parity golden (default: 0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="also print the combined report JSON to stdout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report, code = run_validation(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
