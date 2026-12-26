"""Unit tests for tools/lingbot_iphone/eval_parity.py.

All tests run without model weights or the Core AI runtime (Linux-friendly).
Run from the repository root:

    pytest tools/lingbot_iphone/test_eval_parity.py -q
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.lingbot_iphone import constants as C
from tools.lingbot_iphone import eval_parity as ep
from tools.lingbot_iphone import manifest as manifest_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "tools.lingbot_iphone.eval_parity", *map(str, args)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _rot_z(deg: float) -> np.ndarray:
    r = np.deg2rad(deg)
    return np.array(
        [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _toy_outputs(seed: int = 0, n_frames: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t_len, dim = 7, 16
    h, w = 16, 16
    tokens = rng.normal(size=(t_len, dim)).astype(np.float32)
    depth = rng.uniform(1.0, 5.0, size=(n_frames, h, w)).astype(np.float32)
    depth_raw = np.log(depth)[:, None, :, :].astype(np.float32)
    conf_raw = rng.normal(0.0, 1.0, size=(n_frames, 1, h, w)).astype(np.float32)
    depth_conf = (1.0 + np.exp(conf_raw))[:, 0].astype(np.float32)
    poses = np.tile(np.eye(4, dtype=np.float64), (n_frames, 1, 1))
    pose_enc = np.zeros((n_frames, 9), dtype=np.float32)
    for i in range(n_frames):
        deg = 5.0 * i
        poses[i, :3, :3] = _rot_z(deg)
        poses[i, :3, 3] = [0.1 * i, 0.02 * i, -0.05 * i]
        th = np.deg2rad(deg)
        pose_enc[i, :3] = poses[i, :3, 3]
        pose_enc[i, 3:7] = [0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]  # XYZW
        pose_enc[i, 7:9] = [1.1, 1.4]
    intr = np.tile(np.eye(3, dtype=np.float32), (n_frames, 1, 1))
    intr[:, 0, 0] = 120.0
    intr[:, 1, 1] = 120.0
    intr[:, 0, 2] = w / 2.0
    intr[:, 1, 2] = h / 2.0
    camera_token = rng.normal(size=(n_frames, 8)).astype(np.float32)
    return {
        "tokens": tokens,
        "token_stats": ep._tensor_stats(tokens[None]),
        "pose_enc": pose_enc,
        "poses_c2w": poses.astype(np.float32),
        "intrinsics": intr,
        "depth": depth,
        "depth_raw": depth_raw,
        "conf_raw": conf_raw,
        "depth_conf": depth_conf,
        "camera_token": camera_token,
    }


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["object", "room"])
def test_synthetic_shape_dtype_range_and_motion(kind: str) -> None:
    arr = ep.generate_synthetic_sequence(64, 48, 4, kind=kind, seed=123)
    assert arr.shape == (4, 3, 48, 64)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    assert float(arr.min()) >= 0.0
    assert float(arr.max()) <= 1.0
    # not a constant image, and frames differ (temporal motion)
    assert float(arr.std()) > 0.05
    assert float(np.abs(np.diff(arr, axis=0)).mean()) > 1e-3
    for i in range(arr.shape[0]):
        assert float(arr[i].std()) > 0.03


def test_synthetic_determinism_and_kind_separation() -> None:
    a = ep.generate_synthetic_sequence(256, 144, 6, "object", seed=11)
    b = ep.generate_synthetic_sequence(256, 144, 6, "object", seed=11)
    assert np.array_equal(a, b)
    c = ep.generate_synthetic_sequence(256, 144, 6, "object", seed=12)
    assert not np.array_equal(a, c)
    room = ep.generate_synthetic_sequence(256, 144, 6, "room", seed=11)
    object_same_seed = ep.generate_synthetic_sequence(256, 144, 6, "object", seed=11)
    assert not np.array_equal(object_same_seed, room)
    assert float(np.abs(object_same_seed - room).mean()) > 0.05
    # channel structure differs (object: warm tabletop under cool wall;
    # room: warmer wall / bright cool windows / brown checker floor)
    obj_means = object_same_seed.mean(axis=(0, 2, 3))
    room_means = room.mean(axis=(0, 2, 3))
    assert not np.allclose(obj_means, room_means, atol=1e-3)
    obj_top = object_same_seed[:, :, : 144 // 3].mean(axis=(0, 2, 3))
    room_top = room[:, :, : 144 // 3].mean(axis=(0, 2, 3))
    assert obj_top[2] > obj_top[0] + 0.03  # cool wall behind object
    assert room_top[0] > 0.55  # lighter warm ceiling/wall in room


def test_synthetic_default_geometry_size_and_errors() -> None:
    arr = ep.generate_synthetic_sequence(320, 192, 2, "room", seed=3)
    assert arr.shape == (2, 3, 192, 320)
    with pytest.raises(ValueError):
        ep.generate_synthetic_sequence(250, 144, 2, "object", seed=1)  # not multiple of 16
    with pytest.raises(ValueError):
        ep.generate_synthetic_sequence(64, 48, 2, "invalid", seed=1)
    with pytest.raises(ValueError):
        ep.generate_synthetic_sequence(64, 48, 0, "object", seed=1)


def test_load_fixture_sequence_roundtrip(tmp_path: Path) -> None:
    arr = ep.generate_synthetic_sequence(64, 48, 3, "object", seed=5)
    npz_path = tmp_path / "fixture.npz"
    np.savez_compressed(npz_path, images=arr)
    loaded = ep.load_fixture_sequence(npz_path)
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, arr)

    npy_path = tmp_path / "fixture.npy"
    np.save(npy_path, arr)
    np.testing.assert_array_equal(ep.load_fixture_sequence(npy_path), arr)

    single_key = tmp_path / "single.npz"
    np.savez_compressed(single_key, frames=arr)
    np.testing.assert_array_equal(ep.load_fixture_sequence(single_key), arr)

    sub = tmp_path / "dirfix"
    sub.mkdir()
    np.savez_compressed(sub / "fixtures.npz", images=arr)
    np.testing.assert_array_equal(ep.load_fixture_sequence(sub), arr)

    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, images=np.zeros((3, 64, 48), dtype=np.float32))
    with pytest.raises(ValueError):
        ep.load_fixture_sequence(bad)

    multi = tmp_path / "multi.npz"
    np.savez_compressed(multi, object=arr, room=arr)
    with pytest.raises(ValueError):
        ep.load_fixture_sequence(multi)


# ---------------------------------------------------------------------------
# Geometry / pose helpers
# ---------------------------------------------------------------------------


def test_rot_angle_deg_correctness() -> None:
    eye = np.eye(3)
    rz90 = _rot_z(90.0)
    rz180 = _rot_z(180.0)
    rx180 = np.diag([1.0, -1.0, -1.0])
    assert ep.rot_angle_deg(eye, eye) == pytest.approx(0.0, abs=1e-6)
    assert ep.rot_angle_deg(eye, rz90) == pytest.approx(90.0, abs=1e-5)
    assert ep.rot_angle_deg(rz90, eye) == pytest.approx(90.0, abs=1e-5)
    assert ep.rot_angle_deg(eye, rz180) == pytest.approx(180.0, abs=1e-4)
    assert ep.rot_angle_deg(eye, rx180) == pytest.approx(180.0, abs=1e-4)
    assert ep.rot_angle_deg(rz90, _rot_z(100.0)) == pytest.approx(10.0, abs=1e-5)
    # batched / broadcast
    a = np.stack([eye, rz90])
    b = np.stack([eye, _rot_z(100.0)])
    out = ep.rot_angle_deg(a, b)
    assert isinstance(out, np.ndarray)
    np.testing.assert_allclose(out, [0.0, 10.0], atol=1e-5)
    out_single = ep.rot_angle_deg(eye, a)
    np.testing.assert_allclose(out_single, [0.0, 90.0], atol=1e-5)
    with pytest.raises(ValueError):
        ep.rot_angle_deg(np.eye(4), np.eye(4))


def test_pose_error_translation_and_rotation() -> None:
    poses = np.tile(np.eye(4), (4, 1, 1))
    for i in range(4):
        poses[i, :3, :3] = _rot_z(10.0 * i)
        poses[i, :3, 3] = [0.1 * i, 0.0, 0.0]
    same = ep.pose_error(poses, poses)
    assert same.translation_m == pytest.approx(0.0, abs=1e-9)
    assert same.rotation_deg == pytest.approx(0.0, abs=1e-6)
    t, r = tuple(same)
    assert t == pytest.approx(0.0, abs=1e-9) and r == pytest.approx(0.0, abs=1e-6)

    shifted = poses.copy()
    shifted[2, :3, 3] += np.array([0.03, 0.04, 0.0])
    pe = ep.pose_error(poses, shifted)
    assert pe.translation_m == pytest.approx(0.05, abs=1e-6)
    assert pe.rotation_deg == pytest.approx(0.0, abs=1e-5)
    assert pe == pytest.approx((0.05, 0.0), abs=1e-5)

    rotated = poses.copy()
    rotated[1, :3, :3] = _rot_z(2.0) @ poses[1, :3, :3]
    pe2 = ep.pose_error(poses, rotated)
    assert pe2.translation_m == pytest.approx(0.0, abs=1e-6)
    assert pe2.rotation_deg == pytest.approx(2.0, abs=1e-4)

    detailed = ep.pose_error_detailed(poses, shifted)
    assert detailed["num_frames"] == 4
    assert detailed["translation_max_m"] == pytest.approx(0.05, abs=1e-6)
    assert detailed["translation_mean_m"] == pytest.approx(0.05 / 4.0, abs=1e-6)
    assert detailed["finite"] is True

    single = ep.pose_error(poses[0], poses)  # broadcasts single pose
    assert single.translation_m == pytest.approx(0.3, abs=1e-6)


def test_decode_pose_enc_and_depth_helpers() -> None:
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[0, :3, :3] = _rot_z(90.0)
    poses[1, :3, :3] = _rot_z(30.0)
    poses[0, :3, 3] = [1.0, 2.0, 3.0]
    poses[1, :3, 3] = [-0.5, 0.25, 0.75]
    enc = np.zeros((2, 9), dtype=np.float32)
    for i, deg in enumerate((90.0, 30.0)):
        th = np.deg2rad(deg)
        enc[i, :3] = poses[i, :3, 3]
        enc[i, 3:7] = [0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]
        enc[i, 7:9] = [1.0, 1.2]
    dec_poses, intr = ep.decode_pose_enc(enc, width=256, height=144)
    np.testing.assert_allclose(dec_poses, poses, atol=1e-5)
    assert intr is not None and intr.shape == (2, 3, 3)
    assert intr[0, 0, 2] == pytest.approx(128.0)
    assert intr[0, 1, 2] == pytest.approx(72.0)
    assert intr[0, 1, 1] == pytest.approx((144 / 2.0) / math.tan(0.5))

    raw = np.log(np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32))
    np.testing.assert_allclose(
        ep.decode_depth(raw), [[[1.0, 2.0], [3.0, 4.0]]], rtol=1e-6
    )
    np.testing.assert_allclose(
        ep.decode_depth(raw[0, 0]), [[1.0, 2.0], [3.0, 4.0]], rtol=1e-6
    )
    conf = ep.decode_depth_conf(np.zeros((1, 1, 2, 2), dtype=np.float32))
    np.testing.assert_allclose(conf, np.full((1, 2, 2), 2.0), rtol=1e-6)


def test_tolerances_match_plan_section7() -> None:
    assert ep.TOLERANCES["tokens_max_abs"] == pytest.approx(2e-2)
    assert ep.TOLERANCES["depth_rel_median"] == pytest.approx(1e-2)
    assert ep.TOLERANCES["pose_translation_m"] == pytest.approx(5e-3)
    assert ep.TOLERANCES["pose_rotation_deg"] == pytest.approx(0.5)
    assert ep.TOLERANCES["mesh_psnr_delta_db"] == pytest.approx(0.2)


def test_resolve_geometry_configs_and_validation() -> None:
    a = ep.resolve_geometry("A")
    assert (a["width"], a["height"], a["max_frames"], a["window"]) == (256, 144, 16, 8)
    assert a["tokens_per_frame"] == C.tokens_per_frame(256, 144)
    b = ep.resolve_geometry("B")
    assert (b["width"], b["height"], b["max_frames"], b["window"]) == (320, 192, 24, 8)
    c = ep.resolve_geometry("C")
    assert (c["width"], c["height"], c["max_frames"], c["window"]) == (224, 128, 12, 4)
    over = ep.resolve_geometry("A", width=320, height=192, max_frames=12, window=4)
    assert (over["width"], over["height"], over["max_frames"], over["window"]) == (320, 192, 12, 4)
    with pytest.raises(ValueError):
        ep.resolve_geometry("A", max_frames=8)
    with pytest.raises(ValueError):
        ep.resolve_geometry("A", width=250)
    with pytest.raises(ValueError):
        ep.resolve_geometry("Z")


# ---------------------------------------------------------------------------
# compare_outputs
# ---------------------------------------------------------------------------


def test_compare_outputs_identical_passes() -> None:
    out = _toy_outputs()
    res = ep.compare_outputs(out, {k: v.copy() for k, v in out.items()})
    assert res["pass"] is True, res["failures"]
    assert res["failures"] == []
    assert res["metrics"]["tokens_max_abs"] == pytest.approx(0.0)
    assert res["metrics"]["depth_rel_median"] == pytest.approx(0.0)
    assert res["metrics"]["pose_translation_max_m"] == pytest.approx(0.0, abs=1e-7)
    # float32-rounded rotation matrices contribute ~0.02 deg of numerical noise
    assert res["metrics"]["pose_rotation_max_deg"] == pytest.approx(0.0, abs=0.05)
    for key in ep.GATED_CHECKS:
        assert res["checks"][key]["pass"] is True
    assert res["checks"]["tokens"]["tolerance"] == pytest.approx(2e-2)
    assert res["checks"]["depth"]["tolerance"] == pytest.approx(1e-2)
    assert res["checks"]["pose_translation"]["tolerance"] == pytest.approx(5e-3)
    assert res["checks"]["pose_rotation"]["tolerance"] == pytest.approx(0.5)
    # result is JSON-safe
    json.dumps(ep._json_safe(res))


def test_compare_outputs_token_perturbation_threshold() -> None:
    gold = _toy_outputs()
    small = {k: v.copy() for k, v in gold.items()}
    small["tokens"][0, 0] += 0.01
    res_small = ep.compare_outputs(gold, small)
    assert res_small["pass"] is True
    assert res_small["metrics"]["tokens_max_abs"] == pytest.approx(0.01, abs=1e-6)

    big = {k: v.copy() for k, v in gold.items()}
    big["tokens"][0, 0] += 0.05
    res_big = ep.compare_outputs(gold, big)
    assert res_big["pass"] is False
    assert res_big["checks"]["tokens"]["pass"] is False
    assert res_big["metrics"]["tokens_max_abs"] == pytest.approx(0.05, abs=1e-6)
    assert any("tokens" in f for f in res_big["failures"])

    # custom tolerance override relaxes the gate
    res_loose = ep.compare_outputs(gold, big, tolerances={"tokens_max_abs": 0.1})
    assert res_loose["checks"]["tokens"]["pass"] is True


def test_compare_outputs_token_batching_alignment() -> None:
    gold = _toy_outputs(n_frames=3)
    cand = {k: v.copy() for k, v in gold.items()}
    # candidate returns all 3 frames of tokens [N,T,D] while golden stores final frame [T,D]
    tokens_all = np.stack([gold["tokens"] * 0.5, gold["tokens"] * 0.8, gold["tokens"]], axis=0)
    cand["tokens"] = tokens_all
    res = ep.compare_outputs(gold, cand)
    assert res["pass"] is True
    assert res["metrics"]["tokens_max_abs"] == pytest.approx(0.0)


def test_compare_outputs_depth_perturbation_threshold() -> None:
    gold = _toy_outputs()
    small = {k: v.copy() for k, v in gold.items()}
    small["depth"] = gold["depth"] * 1.005
    res_small = ep.compare_outputs(gold, small)
    assert res_small["pass"] is True
    assert res_small["metrics"]["depth_rel_median"] == pytest.approx(0.005, rel=1e-3)

    big = {k: v.copy() for k, v in gold.items()}
    big["depth"] = gold["depth"] * 1.02
    res_big = ep.compare_outputs(gold, big)
    assert res_big["pass"] is False
    assert res_big["checks"]["depth"]["pass"] is False
    assert res_big["metrics"]["depth_rel_median"] == pytest.approx(0.02, abs=1e-4)
    assert any("depth" in f for f in res_big["failures"])


def test_compare_outputs_depth_decode_fallback() -> None:
    gold_full = _toy_outputs()
    gold = {"tokens": gold_full["tokens"], "depth": gold_full["depth"], "poses_c2w": gold_full["poses_c2w"]}
    cand = {
        "tokens": gold_full["tokens"],
        "depth_raw": np.log(gold_full["depth"])[:, None, :, :].astype(np.float32),
        "pose_enc": gold_full["pose_enc"],
    }
    res = ep.compare_outputs(gold, cand)
    assert res["pass"] is True, res["failures"]
    assert res["metrics"]["depth_rel_median"] < 1e-5
    assert res["metrics"]["pose_rotation_max_deg"] == pytest.approx(0.0, abs=0.05)

    bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cand.items()}
    bad["depth_raw"] = bad["depth_raw"] + np.log(1.05).astype(np.float32)
    res_bad = ep.compare_outputs(gold, bad)
    assert res_bad["pass"] is False
    assert res_bad["checks"]["depth"]["pass"] is False


def test_compare_outputs_pose_translation_threshold() -> None:
    gold = _toy_outputs()
    ok = {k: v.copy() for k, v in gold.items()}
    ok["poses_c2w"][0, :3, 3] += np.array([0.003, 0.0, 0.0], dtype=np.float32)
    res_ok = ep.compare_outputs(gold, ok)
    assert res_ok["checks"]["pose_translation"]["pass"] is True
    assert res_ok["pass"] is True
    assert res_ok["metrics"]["pose_translation_max_m"] == pytest.approx(0.003, abs=1e-5)

    bad = {k: v.copy() for k, v in gold.items()}
    bad["poses_c2w"][0, :3, 3] += np.array([0.006, 0.0, 0.0], dtype=np.float32)
    res_bad = ep.compare_outputs(gold, bad)
    assert res_bad["pass"] is False
    assert res_bad["checks"]["pose_translation"]["pass"] is False
    assert res_bad["checks"]["pose_rotation"]["pass"] is True
    assert res_bad["metrics"]["pose_translation_max_m"] == pytest.approx(0.006, abs=1e-5)


def test_compare_outputs_pose_rotation_threshold() -> None:
    gold = _toy_outputs()
    ok = {k: v.copy() for k, v in gold.items()}
    ok["poses_c2w"][1, :3, :3] = (_rot_z(0.25) @ gold["poses_c2w"][1, :3, :3].astype(np.float64)).astype(np.float32)
    res_ok = ep.compare_outputs(gold, ok)
    assert res_ok["checks"]["pose_rotation"]["pass"] is True
    assert res_ok["pass"] is True
    assert res_ok["metrics"]["pose_rotation_max_deg"] == pytest.approx(0.25, abs=0.05)

    bad = {k: v.copy() for k, v in gold.items()}
    bad["poses_c2w"][1, :3, :3] = (_rot_z(1.0) @ gold["poses_c2w"][1, :3, :3].astype(np.float64)).astype(np.float32)
    res_bad = ep.compare_outputs(gold, bad)
    assert res_bad["pass"] is False
    assert res_bad["checks"]["pose_rotation"]["pass"] is False
    assert res_bad["checks"]["pose_translation"]["pass"] is True
    assert res_bad["metrics"]["pose_rotation_max_deg"] == pytest.approx(1.0, abs=1e-3)


def test_compare_outputs_missing_field_fails() -> None:
    gold = _toy_outputs()
    cand = {k: v.copy() for k, v in gold.items() if k != "tokens"}
    res = ep.compare_outputs(gold, cand)
    assert res["pass"] is False
    assert res["checks"]["tokens"]["pass"] is False
    assert any("tokens" in f for f in res["failures"])

    empty = ep.compare_outputs({"tokens": gold["tokens"]}, {"tokens": gold["tokens"], "depth": gold["depth"]})
    # only tokens comparable -> passes (other checks skipped)
    assert empty["checks"]["tokens"]["pass"] is True
    assert empty["checks"]["depth"]["pass"] is None
    no_fields = ep.compare_outputs({"token_stats": gold["token_stats"]}, {"token_stats": gold["token_stats"]})
    assert no_fields["pass"] is False


# ---------------------------------------------------------------------------
# CLI + manifest tests (no weights / no Core AI)
# ---------------------------------------------------------------------------


def test_cli_help_works() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0, proc.stderr
    for word in ("golden", "check", "exported"):
        assert word in proc.stdout
    for sub in ("golden", "check", "exported"):
        sp = _run_cli(sub, "--help")
        assert sp.returncode == 0, sp.stderr
        assert sub in sp.stdout


def test_cli_golden_synthetic_only_and_placeholder_check(tmp_path: Path) -> None:
    out = tmp_path / "golden"
    proc = _run_cli(
        "golden",
        "--out",
        out,
        "--synthetic-only",
        "--width",
        "64",
        "--height",
        "48",
        "--max-frames",
        "12",
        "--window",
        "4",
        "--seed",
        "7",
    )
    assert proc.returncode == 0, proc.stderr
    meta_path = out / "golden_meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["status"] == "synthetic_only"
    assert meta["synthetic_only"] is True
    assert meta["config"]["width"] == 64 and meta["config"]["height"] == 48
    assert meta["sequence"]["max_frames"] == 12
    assert meta["config"]["window"] == 4
    assert meta["seed"] == 7
    assert set(meta["scenes"]) == {"object", "room"}
    assert meta["golden_npz"] is None
    assert not (out / "golden.npz").exists()
    for scene in ("object", "room"):
        rel = meta["fixtures"][scene]["path"]
        arr = ep.load_fixture_sequence(out / rel)
        assert arr.shape == (12, 3, 48, 64)
        assert arr.dtype == np.float32
        assert meta["coverage"][scene]["outputs"] is None
        assert meta["coverage"][scene]["fixture"]["shape"] == [12, 3, 48, 64]

    # check on a placeholder golden must fail with a clear message (no weights needed)
    proc_check = _run_cli("check", "--golden", out)
    assert proc_check.returncode != 0
    combined = proc_check.stdout + proc_check.stderr
    assert "synthetic-only" in combined or "placeholder" in combined


def test_golden_without_weights_fails_with_setup_instructions(tmp_path: Path) -> None:
    out = tmp_path / "would_be_golden"
    proc = _run_cli(
        "golden",
        "--out",
        out,
        "--weights-dir",
        tmp_path / "missing_weights",
        "--width",
        "64",
        "--height",
        "48",
        "--max-frames",
        "12",
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "ERROR:" in combined
    assert "Setup commands" in combined
    assert "fetch_weights" in combined
    assert "Traceback" not in combined
    # fail-fast: no fixture/golden files written when setup is missing
    assert not out.exists()


def test_exported_guard_without_coreai_reports_clear_message(tmp_path: Path) -> None:
    if sys.platform != "darwin":
        with pytest.raises(ep.CoreAIRuntimeUnavailable) as excinfo:
            ep._ensure_coreai_runtime()
        assert isinstance(excinfo.value, RuntimeError)
        assert "macOS 27" in str(excinfo.value)
        assert "Core AI" in str(excinfo.value)
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    man = manifest_mod.build_manifest(
        functions=[],
        assets=[],
        width=256,
        height=144,
        max_frames=16,
        window=8,
        precision="fp16",
    )
    manifest_mod.save_manifest(man, asset_dir / "manifest.json")
    report_path = tmp_path / "exported_report.json"

    proc = _run_cli("exported", "--asset-dir", asset_dir, "--json-out", report_path)
    combined = proc.stdout + proc.stderr
    # On non-macOS (Linux CI) the Core AI runtime guard must fire with guidance.
    if sys.platform != "darwin":
        assert proc.returncode != 0
        assert ("macOS 27" in combined) or ("Core AI" in combined), combined
        assert "Traceback" not in combined
        assert report_path.is_file()
        report = json.loads(report_path.read_text())
        assert report["command"] == "exported"
        assert report["runtime"]["available"] is False
        assert report["skipped"] is True
        assert report["pass"] is False
    else:  # pragma: no cover - macOS dev machine without coreai may still skip
        if proc.returncode != 0:
            assert ("macOS 27" in combined) or ("Core AI" in combined) or ("coreai" in combined)


def test_manifest_linked_asset_size_check(tmp_path: Path) -> None:
    root = tmp_path / "pkg"
    (root / "fp16").mkdir(parents=True)
    asset_file = root / "fp16" / "frame_encoder.aimodel"
    payload = b"fake-aimodel-bytes" * 16
    asset_file.write_bytes(payload)
    assets = [manifest_mod.file_asset(asset_file, root)]
    fn = {
        "name": "frame_encoder",
        "entrypoint": "main",
        "asset": "fp16/frame_encoder.aimodel",
        "inputs": [manifest_mod.tensor_spec("images", ["n", 3, 144, 256])],
        "states": [],
        "outputs": [manifest_mod.tensor_spec("tokens", ["n", 149, 1024])],
    }
    man = manifest_mod.build_manifest(
        functions=[fn],
        assets=assets,
        width=256,
        height=144,
        max_frames=16,
        window=8,
        precision="fp16",
    )
    manifest_mod.save_manifest(man, root / "manifest.json")

    summary = ep.summarize_manifest_assets(man, root, root)
    assert summary["ok"] is True
    assert summary["asset_count"] == 1
    assert summary["total_actual_bytes"] == len(payload)
    assert summary["total_mib"] == pytest.approx(len(payload) / (1024 * 1024), rel=1e-3)
    assert summary["assets"][0]["exists"] is True
    assert summary["assets"][0]["size_ok"] is True
    assert summary["assets"][0]["sha256_ok"] is True
    assert summary["files_on_disk"][0]["path"] == "fp16/frame_encoder.aimodel"

    fn_rep = ep._function_asset_report(man, root, root)
    assert fn_rep["frame_encoder"]["bytes"] == len(payload)
    assert fn_rep["frame_encoder"]["error"] is None

    # Corrupting the file size/sha must be reported per asset and per function.
    asset_file.write_bytes(payload + b"extra")
    summary_bad = ep.summarize_manifest_assets(man, root, root)
    assert summary_bad["ok"] is False
    assert summary_bad["assets"][0]["size_ok"] is False
    assert summary_bad["assets"][0]["error"]
    fn_bad = ep._function_asset_report(man, root, root)
    assert fn_bad["frame_encoder"]["error"] is not None

    # Missing asset is flagged too.
    asset_file.unlink()
    summary_missing = ep.summarize_manifest_assets(man, root, root)
    assert summary_missing["ok"] is False
    assert summary_missing["assets"][0]["exists"] is False
    fn_missing = ep._function_asset_report(man, root, root)
    assert fn_missing["frame_encoder"]["exists"] is False
    assert "not found" in fn_missing["frame_encoder"]["error"]


def test_check_missing_reference_clear_error(tmp_path: Path) -> None:
    out = tmp_path / "golden_placeholder"
    proc = _run_cli(
        "golden", "--out", out, "--synthetic-only", "--width", "64", "--height", "48", "--max-frames", "12"
    )
    assert proc.returncode == 0, proc.stderr
    # check fails on placeholder before touching weights / reference; message is actionable
    proc2 = _run_cli("check", "--golden", out)
    assert proc2.returncode == 2
    combined = proc2.stdout + proc2.stderr
    assert "ERROR:" in combined
    assert "Traceback" not in combined
