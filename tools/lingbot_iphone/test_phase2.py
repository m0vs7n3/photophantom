"""Phase 2 tests: specials.bin export/roundtrip and phase2_validate CLI.

Runs on Linux with torch CPU only (no ``coreai_torch`` / Core AI runtime).
Real-weight specials tests are skipped when the checkpoint is absent; all
other tests use tiny stand-in modules or mocked weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone import export_coreai as E
from tools.lingbot_iphone import manifest as M

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_module(args: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _specials_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    cam = torch.arange(2 * 1024, dtype=torch.float32).view(2, 1, 1024) / 7.0
    reg = (torch.arange(2 * 4 * 1024, dtype=torch.float32).view(2, 4, 1024) - 4096.0) / 13.0
    return cam, reg


# ---------------------------------------------------------------------------
# specials.bin layout / roundtrip
# ---------------------------------------------------------------------------

def test_write_specials_bin_mocked_layout_and_little_endian(tmp_path: Path, monkeypatch):
    cam, reg = _specials_tensors()
    calls: list[tuple] = []

    def fake_load(weights_dir=None, dtype=torch.float32):
        calls.append((weights_dir, dtype))
        return cam.clone().to(dtype=dtype), reg.clone().to(dtype=dtype)

    monkeypatch.setattr(E, "load_special_tokens", fake_load)
    out = tmp_path / "specials.bin"
    info = E.write_specials_bin("/fake/weights", out)

    assert calls == [("/fake/weights", torch.float32)]
    assert out.is_file()
    raw = out.read_bytes()
    assert len(raw) == 40960 == 10 * 1024 * 4
    assert info["bytes"] == 40960
    assert info["rows"] == 10 and info["dim"] == 1024
    assert info["dtype"] == "float32"
    assert info["camera_shape"] == [2, 1, 1024]
    assert info["register_shape"] == [2, 4, 1024]
    assert info["sha256"] == hashlib.sha256(raw).hexdigest()

    # Explicit little-endian float32 decode.
    arr = np.frombuffer(raw, dtype="<f4").reshape(10, 1024)
    rows = torch.from_numpy(arr.astype(np.float32))
    assert torch.equal(rows[0], cam[0, 0])
    assert torch.equal(rows[1], cam[1, 0])
    for r in range(4):
        assert torch.equal(rows[2 + r], reg[0, r])
    for r in range(4):
        assert torch.equal(rows[6 + r], reg[1, r])
    # spot-check raw byte order on row 0, col 1
    assert raw[4:8] == struct.pack("<f", float(cam[0, 0, 1]))

    with pytest.raises(ValueError):
        monkeypatch.setattr(E, "load_special_tokens", lambda *a, **k: (cam[:, :, :16].clone(), reg[:, :, :16].clone()))
        E.write_specials_bin("/fake/weights", tmp_path / "bad.bin")


def test_write_specials_bin_real_weights_roundtrip(tmp_path: Path):
    try:
        wd = E.find_weights_dir(None)
    except FileNotFoundError:
        pytest.skip("LingBot weights not available")
    cam, reg = E.load_special_tokens(wd, dtype=torch.float32)
    assert tuple(cam.shape) == (2, 1, 1024)
    assert tuple(reg.shape) == (2, 4, 1024)
    out = tmp_path / "specials.bin"
    info = E.write_specials_bin(wd, out, dtype=torch.float32)
    assert out.stat().st_size == 40960 and info["bytes"] == 40960
    arr = np.frombuffer(out.read_bytes(), dtype="<f4").reshape(10, 1024)
    rows = torch.from_numpy(arr.astype(np.float32))
    expected = torch.cat([cam.reshape(2, 1024), reg.reshape(8, 1024)], dim=0)
    assert torch.equal(rows, expected)
    assert torch.equal(rows[0], cam[0, 0])
    assert torch.equal(rows[5], reg[0, 3])
    assert torch.equal(rows[9], reg[1, 3])


# ---------------------------------------------------------------------------
# export_all writes specials.bin + manifest entries (dry-run and real path)
# ---------------------------------------------------------------------------

def _mock_weights_setup(tmp_path: Path, monkeypatch):
    from tools.lingbot_iphone.test_export import _tiny_native

    wd = tmp_path / "weights"
    wd.mkdir(exist_ok=True)
    (wd / "config.json").write_text(json.dumps({"sha256": "c" * 64}))
    tiny_native = _tiny_native(dim=128, heads=2)
    cfg = SimpleNamespace(scale_frames=8, width=32, height=16)
    cam, reg = _specials_tensors()
    monkeypatch.setattr(E, "find_weights_dir", lambda explicit=None: wd)
    monkeypatch.setattr(E, "load_native_model", lambda *a, **k: (tiny_native, cfg))
    monkeypatch.setattr(E, "load_special_tokens", lambda *a, **k: (cam.clone(), reg.clone()))
    return wd, cam, reg


def test_export_all_dry_run_writes_specials_and_manifest(tmp_path: Path, monkeypatch):
    wd, cam, reg = _mock_weights_setup(tmp_path, monkeypatch)
    out_dir = tmp_path / "dry"
    pending_path = E.export_all(
        weights_dir=wd, out_dir=out_dir, precision="fp32", width=32, height=16,
        max_frames=11, window=2, device="cpu", dry_run=True, do_export=False, config="A",
    )
    assert pending_path == out_dir / "manifest.pending.json"
    pending = M.load_manifest(pending_path)
    assert pending["extra"]["pending"] is True
    assert pending["extra"]["specials"] == {
        "path": "specials.bin",
        "dtype": "float32",
        "rows": 10,
        "dim": 1024,
        "camera_shape": [2, 1, 1024],
        "register_shape": [2, 4, 1024],
    }
    assert len(pending["assets"]) == 1
    asset = pending["assets"][0]
    assert asset["path"] == "specials.bin"
    assert asset["function"] == "specials"
    assert asset["bytes"] == 40960
    specials = out_dir / "specials.bin"
    raw = specials.read_bytes()
    assert len(raw) == 40960
    assert hashlib.sha256(raw).hexdigest() == asset["sha256"]
    rows = torch.from_numpy(np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(10, 1024))
    expected = torch.cat([cam.reshape(2, 1024), reg.reshape(8, 1024)], dim=0)
    assert torch.equal(rows, expected)
    M.validate_manifest(pending, asset_root=out_dir)
    report = json.loads((out_dir / "export_report.json").read_text())
    assert report["specials"]["path"] == "specials.bin"
    assert report["specials"]["bytes"] == 40960
    assert report["torch"]["ok"] is True


def test_export_all_real_path_manifest_includes_specials_asset(tmp_path: Path, monkeypatch):
    wd, cam, reg = _mock_weights_setup(tmp_path, monkeypatch)

    monkeypatch.setattr(E, "_import_coreai_torch", lambda: object())

    def fake_export_one(coreai_torch, name, module, args, dynamic_shapes,
                        input_names, output_names, state_names_expected, asset_path):
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_path.write_bytes(f"fake-aimodel:{name}".encode())
        return {
            "export_io": {
                "input_names": list(input_names),
                "output_names": list(output_names),
                "state_names": [],
                "num_graph_nodes": 1,
                "aten_op_targets": [],
            },
            "asset": asset_path,
            "elapsed_s": 0.0,
        }

    monkeypatch.setattr(E, "_export_one_coreai", fake_export_one)
    out_dir = tmp_path / "real"
    manifest_path = E.export_all(
        weights_dir=wd, out_dir=out_dir, precision="fp32", width=32, height=16,
        max_frames=11, window=2, device="cpu", do_export=True, config="A",
    )
    assert manifest_path == out_dir / "manifest.json"
    man = M.load_manifest(manifest_path)
    assert man["extra"]["pending"] is False
    assert man["extra"]["specials"]["path"] == "specials.bin"
    assert man["extra"]["specials"]["rows"] == 10
    assert [f["name"] for f in man["functions"]] == list(C.EXPECTED_FUNCTIONS)
    by_path = {a["path"]: a for a in man["assets"]}
    assert "specials.bin" in by_path
    sp_asset = by_path["specials.bin"]
    assert sp_asset["function"] == "specials" and sp_asset["bytes"] == 40960
    raw = (out_dir / "specials.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sp_asset["sha256"]
    rows = torch.from_numpy(np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(10, 1024))
    expected = torch.cat([cam.reshape(2, 1024), reg.reshape(8, 1024)], dim=0)
    assert torch.equal(rows, expected)
    aimodel_assets = [a for a in man["assets"] if a["path"].endswith(".aimodel")]
    assert len(aimodel_assets) == len(C.EXPECTED_FUNCTIONS)
    M.validate_manifest(man, asset_root=out_dir)


# ---------------------------------------------------------------------------
# phase2_validate CLI
# ---------------------------------------------------------------------------

def test_phase2_validate_help():
    proc = _run_module(["-m", "tools.lingbot_iphone.phase2_validate", "--help"])
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout + proc.stderr
    for flag in (
        "--weights-dir", "--out-dir", "--configs", "--precision", "--skip-export",
        "--skip-parity", "--plan", "--dry-run-plan", "--report", "--compile-aot", "--seed",
    ):
        assert flag in text, flag


def test_phase2_validate_plan_report_schema(tmp_path: Path):
    out_dir = tmp_path / "plan_out"
    report_path = tmp_path / "custom_report.json"
    proc = _run_module([
        "-m", "tools.lingbot_iphone.phase2_validate",
        "--plan", "--out-dir", str(out_dir), "--configs", "A,B",
        "--compile-aot", "--report", str(report_path),
    ])
    assert proc.returncode == 0, proc.stderr
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    for key in (
        "schema_version", "mode", "created_utc", "platform", "checks",
        "configs", "pass", "blockers", "macos_commands",
    ):
        assert key in report, key
    assert report["schema_version"] == 1
    assert report["mode"] == "plan"
    assert isinstance(report["pass"], bool)
    assert isinstance(report["blockers"], list)
    assert set(report["configs"]) == {"A", "B"}
    for cfg in ("A", "B"):
        entry = report["configs"][cfg]
        for key in ("export", "manifest", "aot", "parity"):
            assert key in entry, (cfg, key)
        assert entry["geometry"] == C.CONFIGS[cfg]
        assert entry["assets_dir"].endswith(f"/{cfg}/fp16")
        golden_cmd = entry["parity"]["commands"]["golden"]
        assert golden_cmd[:4] == [sys.executable, "-m", "tools.lingbot_iphone.eval_parity", "golden"]
        assert "--config" in golden_cmd and cfg in golden_cmd
        assert entry["export"]["status"] == "planned"
        assert entry["aot"]["status"] == "planned"
        assert entry["parity"]["status"] == "planned"
    checks = report["checks"]
    for key in ("platform", "macos_version", "coreai_torch", "weights_dir", "out_dir", "coreai_opt"):
        assert key in checks, key
    assert isinstance(checks["weights_dir"]["ok"], bool)
    assert isinstance(checks["coreai_opt"]["ok"], bool)
    # plan mode must not create per-config asset bundles
    assert not (out_dir / "A" / "fp16").exists()
    if sys.platform != "darwin":
        assert report["blockers"]
        assert any("macOS 27" in b for b in report["blockers"])
    commands_text = "\n".join(report["macos_commands"])
    assert "tools.lingbot_iphone.phase2_validate" in commands_text
    assert "tools.lingbot_iphone.export_coreai" in commands_text
    assert "tools.lingbot_iphone.eval_parity" in commands_text
    assert "coreai-build compile" in commands_text


def test_phase2_validate_real_mode_blocked_on_non_macos(tmp_path: Path):
    if sys.platform == "darwin":
        pytest.skip("non-macOS blocked-path test")
    out_dir = tmp_path / "real_out"
    proc = _run_module([
        "-m", "tools.lingbot_iphone.phase2_validate",
        "--out-dir", str(out_dir), "--configs", "C",
        "--skip-export", "--skip-parity",
    ])
    assert proc.returncode == 2
    report_path = out_dir / "phase2_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["schema_version"] == 1
    assert report["mode"] == "macos"
    assert report["status"] == "blocked"
    assert report["pass"] is False
    assert report["blockers"]
    assert set(report["configs"]) == {"C"}
    for key in ("export", "manifest", "aot", "parity"):
        assert key in report["configs"]["C"]
    text = proc.stdout + proc.stderr
    assert "blocked" in text
    assert "macOS 27" in text
    assert "tools.lingbot_iphone.phase2_validate" in text
    assert report["macos_commands"]


def test_phase2_validate_plan_invalid_config_errors(tmp_path: Path):
    proc = _run_module([
        "-m", "tools.lingbot_iphone.phase2_validate",
        "--plan", "--out-dir", str(tmp_path / "bad"), "--configs", "Z",
    ])
    assert proc.returncode == 2
    assert "unknown config" in (proc.stdout + proc.stderr)


def test_phase2_validate_manifest_verification_detects_specials(tmp_path: Path):
    """_validate_manifest_and_assets accepts a good tiny bundle and flags missing specials."""
    from tools.lingbot_iphone import phase2_validate as P
    from tools.lingbot_iphone.test_export import _tiny_native

    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "config.json").write_text(json.dumps({"sha256": "d" * 64}))
    tiny_native = _tiny_native(dim=128, heads=2)
    cfg = SimpleNamespace(scale_frames=8, width=32, height=16)
    cam, reg = _specials_tensors()
    from unittest import mock

    with mock.patch.object(E, "find_weights_dir", lambda explicit=None: wd), \
         mock.patch.object(E, "load_native_model", lambda *a, **k: (tiny_native, cfg)), \
         mock.patch.object(E, "load_special_tokens", lambda *a, **k: (cam.clone(), reg.clone())):
        out_dir = tmp_path / "bundle"
        # build a manifest-only bundle using the real manifest builder (pending dry-run)
        pending_path = E.export_all(
            weights_dir=wd, out_dir=out_dir, precision="fp32", width=32, height=16,
            max_frames=11, window=2, device="cpu", dry_run=True, do_export=False, config="A",
        )
        pending = json.loads(pending_path.read_text())
        pending["extra"]["pending"] = False
        pending["extra"]["config"] = "A"
        # config A geometry is 256x144; rebuild check with mismatched geometry detection
        M.save_manifest(pending, out_dir / "manifest.json")
        result = P._validate_manifest_and_assets(out_dir, "A")
        assert result["status"] == "failed"
        assert any("geometry" in e for e in result["errors"])
        assert result["specials_bytes"] == 40960
        (out_dir / "specials.bin").unlink()
        result2 = P._validate_manifest_and_assets(out_dir, "A")
        assert any("specials.bin" in e for e in result2["errors"])
