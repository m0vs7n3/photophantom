"""Expand PhotoPhantom real benchmark suite to 13 scenes across 4 public datasets:
  1. Rotate ns_kitchen.formline 90 deg CW so photos & camera poses are upright.
  2. Download & convert Tanks & Temples barn_2down and caterpillar_2down (36 frames each).
  3. Verify all 13 session bundles exist under eval/real_360/sessions/.
"""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "scripts"))
from convert_real_360 import SESS_DIR, RAW_DIR, EXTRACT_DIR, convert_colmap_scene  # noqa: E402

R_NEW_TO_OLD_90CW = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.0],
    [0.0,  0.0, 0.0, 1.0],
], dtype=np.float64)


def fix_ns_kitchen_upright() -> None:
    sdir = SESS_DIR / "ns_kitchen.formline"
    manifest_path = sdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("rotated90CW"):
        print("[ns_kitchen] already rotated 90 CW, skipping", flush=True)
        return

    log_path = sdir / "frames.jsonl"
    recs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    new_recs = []
    for rec in recs:
        fp = sdir / rec["filename"]
        img = Image.open(fp).convert("RGB")
        old_w, old_h = img.size
        # PIL transpose ROTATE_270 rotates 90 degrees clockwise
        rot = img.transpose(Image.Transpose.ROTATE_270)
        rot.save(fp, quality=93)

        k = np.array(rec["intrinsics"], dtype=np.float64)
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        k_new = [
            [fy, 0.0, (old_h - 1.0) - cy],
            [0.0, fx, cx],
            [0.0, 0.0, 1.0],
        ]
        c2w_old = np.array(rec["cameraToWorld"], dtype=np.float64)
        c2w_new = c2w_old @ R_NEW_TO_OLD_90CW

        rec["width"] = rot.size[0]
        rec["height"] = rot.size[1]
        rec["intrinsics"] = k_new
        rec["cameraToWorld"] = c2w_new.tolist()
        new_recs.append(rec)

    log_path.write_text("\n".join(json.dumps(r) for r in new_recs) + "\n")
    manifest["title"] = "Nerfstudio: Desk Study (Real 360)"
    manifest["sourceDetail"] = "Nerfstudio real desk sequence (rotated 90 CW upright with exact K/pose transform)"
    manifest["rotated90CW"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[ns_kitchen] rotated {len(new_recs)} frames 90 CW -> {new_recs[0]['width']}x{new_recs[0]['height']}", flush=True)


def download_and_convert_tat(scene_key: str, out_name: str, title: str, mode: str = "object", max_frames: int = 36) -> None:
    out_bundle = SESS_DIR / f"{out_name}.formline"
    if (out_bundle / "manifest.json").exists() and (out_bundle / "frames" / "frame_000000.jpg").exists():
        print(f"[{out_name}] already converted, skipping", flush=True)
        return

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    repo_file = f"tanksandtemples/{scene_key}_2down.tar.gz"
    print(f"[{out_name}] downloading {repo_file} ...", flush=True)
    arc_path = Path(hf_hub_download(
        repo_id="nerfbaselines/nerfbaselines-data",
        repo_type="dataset",
        filename=repo_file,
        local_dir=str(RAW_DIR),
    ))
    ext_dir = EXTRACT_DIR / f"tat_{scene_key}"
    if not ext_dir.exists() or not any(ext_dir.rglob("images.bin")) and not any(ext_dir.rglob("images.txt")):
        ext_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{out_name}] extracting {arc_path.name} ...", flush=True)
        with tarfile.open(arc_path, "r:gz") as tf:
            tf.extractall(ext_dir)

    bundle = convert_colmap_scene(
        ext_dir,
        out_name=out_name,
        title=title,
        mode=mode,
        source_detail=f"Tanks & Temples {scene_key}_2down (nerfbaselines/nerfbaselines-data, RGB+COLMAP poses)",
        max_frames=max_frames,
        max_image_dim=1280,
    )
    print(f"[{out_name}] converted -> {bundle}", flush=True)


def main() -> None:
    fix_ns_kitchen_upright()
    download_and_convert_tat("barn", "tat_barn", "Tanks & Temples: Barn", mode="object", max_frames=36)
    download_and_convert_tat("caterpillar", "tat_caterpillar", "Tanks & Temples: Caterpillar", mode="object", max_frames=36)

    expected = [
        "tat_family", "tat_horse", "tat_truck", "tat_meetingroom",
        "tat_barn", "tat_caterpillar", "ns_kitchen",
        "real_01_dark_mug", "real_02_white_bottle", "real_03_smooth_bowl", "real_04_patterned_box",
        "real_05_small_room", "real_06_multi_room",
    ]
    missing = [s for s in expected if not (SESS_DIR / f"{s}.formline" / "manifest.json").exists()]
    print(f"\n[SUMMARY] {len(expected) - len(missing)}/{len(expected)} real scenes ready. Missing: {missing}", flush=True)


if __name__ == "__main__":
    main()
