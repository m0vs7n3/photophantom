"""Resumable Apple Silicon M5 batch runner for PhotoPhantom conference experiments.

Runs:
  1. LingBot-Map 2.0 inference (mac_heavy FP16, mac_lite INT8, mac_int4 INT4 g64)
  2. Upgraded mesh & texture reconstruction (320^3 Tier C, 3x3 MVS r=1, windowed VIO anchor)
  3. All 3 Mac controlled ablations (global Sim(3), 1-px MVS filter, naive texture blend)
"""

from __future__ import annotations

import gc
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mac_engine.lingbot_mps import compute_anchored_depths_for_cache, run_lingbot_session  # noqa: E402
from mac_engine.mesh_and_texture import reconstruct_textured_mesh  # noqa: E402

SESS_ROOT = ROOT / "eval" / "real_360" / "sessions"
LB_ROOT = ROOT / "eval" / "real_360" / "lingbot_conf"
LB_OLD = ROOT / "eval" / "real_360" / "lingbot"
MESH_ROOT = ROOT / "eval" / "real_360" / "meshes_conf"
ABL_ROOT = ROOT / "eval" / "real_360" / "ablations"

CORE_6 = ["tat_horse", "tat_family", "tat_truck", "tat_meetingroom", "real_05_small_room", "real_06_multi_room"]
NEW_5 = ["ns_kitchen", "real_01_dark_mug", "real_02_white_bottle", "real_03_smooth_bowl", "real_04_patterned_box"]
TAT_EXTRA = ["tat_barn", "tat_caterpillar"]


def get_lb_dir(scene: str, tier: str) -> Path:
    old = LB_OLD / scene / tier
    if (old / "pred_poses_c2w_cv.npy").exists():
        return old
    return LB_ROOT / scene / tier


def ensure_inference(scene: str, tier: str) -> Path | None:
    sdir = SESS_ROOT / f"{scene}.formline"
    if not (sdir / "manifest.json").exists():
        print(f"[SKIP] {scene} session missing", flush=True)
        return None
    lb = get_lb_dir(scene, tier)
    if (lb / "pred_poses_c2w_cv.npy").exists():
        if not (lb / "pred_depths_anchored.npy").exists():
            print(f"[ANCHOR] {scene} ({tier})", flush=True)
            compute_anchored_depths_for_cache(sdir, lb, half_window=4)
        return lb
    print(f"\n=== INFERENCE {scene} [{tier}] ===", flush=True)
    run_lingbot_session(sdir, lb, tier=tier)
    gc.collect()
    return lb


def ensure_mesh(
    scene: str,
    tier: str,
    out_dir: Path,
    *,
    use_anchored_depths: bool = True,
    patch_radius: int = 1,
    naive_texture_blend: bool = False,
) -> bool:
    if (out_dir / "mesh_stats.json").exists() and (out_dir / "mesh.glb").exists():
        return True
    sdir = SESS_ROOT / f"{scene}.formline"
    lb = get_lb_dir(scene, tier)
    if not (lb / "pred_poses_c2w_cv.npy").exists():
        return False
    try:
        print(f"--- MESH {scene} [{tier}] -> {out_dir.name} (anc={use_anchored_depths} r={patch_radius} naive={naive_texture_blend}) ---", flush=True)
        reconstruct_textured_mesh(
            sdir, lb, out_dir,
            tier=tier,
            use_session_poses_for_fusion=True,
            use_anchored_depths=use_anchored_depths,
            patch_radius=patch_radius,
            naive_texture_blend=naive_texture_blend,
        )
        gc.collect()
        return True
    except Exception as exc:
        print(f"[FAIL MESH] {scene} [{tier}] -> {out_dir}: {exc}", flush=True)
        traceback.print_exc()
        (out_dir / "FAILED.txt").write_text(str(exc))
        return False


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("all", "core_and_new"):
        scenes_now = CORE_6 + NEW_5 + [s for s in TAT_EXTRA if (SESS_ROOT / f"{s}.formline" / "manifest.json").exists()]
        for scene in scenes_now:
            for tier in ("mac_lite", "mac_heavy"):
                lb = ensure_inference(scene, tier)
                if lb is not None:
                    ensure_mesh(scene, tier, MESH_ROOT / scene / tier)

    if mode in ("all", "int4"):
        for scene in CORE_6:
            lb = ensure_inference(scene, "mac_int4")
            if lb is not None:
                ensure_mesh(scene, "mac_int4", MESH_ROOT / scene / "mac_int4")

    if mode in ("all", "ablations"):
        # Ablation 3: Global Sim(3) vs Sliding-Window VIO-Anchored Local Sim(3)
        for scene in ("real_05_small_room", "real_06_multi_room"):
            for tier in ("mac_lite", "mac_heavy"):
                ensure_mesh(
                    scene, tier, ABL_ROOT / "global_sim3" / scene / tier,
                    use_anchored_depths=False, patch_radius=1, naive_texture_blend=False,
                )
        # Ablation 4a: Rigid 1-px vs 3x3 patch-tolerant MVS depth filter
        for scene in ("tat_horse", "tat_meetingroom"):
            ensure_mesh(
                scene, "mac_heavy", ABL_ROOT / "filter_1px" / scene / "mac_heavy",
                use_anchored_depths=True, patch_radius=0, naive_texture_blend=False,
            )
        # Ablation 4b: Naive uniform average texture (no BVH, no dilation)
        for scene in ("tat_family", "tat_truck"):
            ensure_mesh(
                scene, "mac_heavy", ABL_ROOT / "naive_texture" / scene / "mac_heavy",
                use_anchored_depths=True, patch_radius=1, naive_texture_blend=True,
            )

    if mode == "int4_extra":
        for scene in ("tat_barn", "tat_caterpillar", "real_04_patterned_box"):
            lb = ensure_inference(scene, "mac_int4")
            if lb is not None:
                ensure_mesh(scene, "mac_int4", MESH_ROOT / scene / "mac_int4")

    if mode == "extra_only":
        for scene in TAT_EXTRA:
            if (SESS_ROOT / f"{scene}.formline" / "manifest.json").exists():
                for tier in ("mac_lite", "mac_heavy"):
                    lb = ensure_inference(scene, tier)
                    if lb is not None:
                        ensure_mesh(scene, tier, MESH_ROOT / scene / tier)

    print("\n[CONF_MAC] COMPLETE mode=" + mode, flush=True)


if __name__ == "__main__":
    main()
