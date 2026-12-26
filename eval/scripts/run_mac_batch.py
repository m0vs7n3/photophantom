"""Batch runner for LingBot-Map 2.0 (Heavy & INT8 Lite) + textured mesh reconstruction on real scenes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mac_engine.lingbot_mps import run_lingbot_session
from mac_engine.mesh_and_texture import reconstruct_textured_mesh

SCENES = [
    ("tat_horse", "object"),
    ("tat_family", "object"),
    ("tat_truck", "object"),
    ("tat_meetingroom", "room"),
    ("real_05_small_room", "room"),
    ("real_06_multi_room", "room"),
]


def main():
    mode_arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    for scene, _ in SCENES:
        sdir = ROOT / "eval" / "real_360" / "sessions" / f"{scene}.formline"
        if not sdir.exists():
            print(f"[batch] skip missing {scene}", flush=True)
            continue
        for tier in ("mac_heavy", "mac_lite"):
            ldir = ROOT / "eval" / "real_360" / "lingbot" / scene / tier
            mdir = ROOT / "eval" / "real_360" / "meshes" / scene / tier
            if mode_arg in ("all", "lingbot") and not (ldir / "model_stats.json").exists():
                run_lingbot_session(sdir, ldir, tier=tier)
            if mode_arg in ("all", "mesh") and (ldir / "model_stats.json").exists() and not (mdir / "mesh_stats.json").exists():
                reconstruct_textured_mesh(sdir, ldir, mdir, tier=tier, use_session_poses_for_fusion=True)


if __name__ == "__main__":
    main()
