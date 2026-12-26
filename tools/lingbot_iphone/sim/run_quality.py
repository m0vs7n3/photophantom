"""Run LingBot-Map 2.0 streaming reference inference for the iPhone 17 feasibility simulation.

Subagent 2 (PIPELINE+QUALITY).  Loads the released checkpoint once per config in
this process via ``LingBotReference.from_weights(...)``, processes each available
``.formline`` sequence from ``/tmp/opencode/sim/dataset_manifest.json`` at the
config resolution, and saves per-frame depth/confidence/pose outputs as float16
NPZ under ``/tmp/opencode/sim/results/quality/<seq>/<cfg>/``.

Configs (from tools/lingbot_iphone/sim/INTERFACES.md):
  A 256x144, max_frames 16, window 8 (phone baseline)
  B 320x192, max_frames 24, window 8 (phone quality; N capped to available frames)
  C 224x128, max_frames 12, window 4 (phone light)
  H 512x288, max_frames 16, window 8 (high-res reference, subset)

Usage:
  python tools/lingbot_iphone/sim/run_quality.py --configs A,B,C,H
  python tools/lingbot_iphone/sim/run_quality.py --configs A --sequences courthouse,university
  python tools/lingbot_iphone/sim/run_quality.py --eval-only

Only one full-model process should run at a time (memory ~3.8 GB RSS fp16).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import metrics as M  # noqa: E402
from tools.lingbot_iphone import reference as R  # noqa: E402

QUALITY_DIR = M.QUALITY_DIR
LOG_JSONL = QUALITY_DIR / "run_log.jsonl"


def _status_kb() -> tuple[float, float]:
    """Return (VmRSS, VmHWM) in MiB from /proc/self/status."""
    rss = hwm = float("nan")
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return rss, hwm


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_log(rec: dict[str, Any]) -> None:
    LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _images_to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    """uint8 [N,H,W,3] RGB -> float32 [N,3,H,W] in [0,1]."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(torch.float32).div_(255.0)
    x = x.permute(0, 3, 1, 2).contiguous()
    return x


def _pure_output(o) -> tuple[np.ndarray, ...]:
    depth = o.depth.detach().float().cpu().numpy()  # [n,H,W]
    conf = o.depth_conf.detach().float().cpu().numpy()
    pose_enc = o.pose_enc.detach().float().cpu().numpy()  # [n,9]
    poses = o.poses_c2w.detach().float().cpu().numpy()  # [n,4,4]
    intr = o.intrinsics.detach().float().cpu().numpy()  # [n,3,3]
    for name, arr in (("depth", depth), ("conf", conf), ("pose_enc", pose_enc), ("poses", poses), ("intrinsics", intr)):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite {name} output")
    return depth, conf, pose_enc, poses, intr


def infer_sequence(
    ref: R.LingBotReference,
    entry: dict[str, Any],
    cfg: str,
    cfg_def: dict[str, int],
    dtype: torch.dtype,
    threads: int,
    n_override: int | None = None,
    force: bool = False,
) -> dict[str, Any] | None:
    seq_id = entry["id"]
    width, height = int(cfg_def["width"]), int(cfg_def["height"])
    target_n = int(n_override or cfg_def["max_frames"])
    out_dir = QUALITY_DIR / seq_id / cfg
    meta_path = out_dir / "meta.json"
    if meta_path.is_file() and (out_dir / "outputs.npz").is_file() and not force:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("status") == "done":
                print(f"[skip] {seq_id}/{cfg} already done (runtime {meta.get('runtime_s')}s)", flush=True)
                return meta
        except Exception:
            pass

    bundle = Path(entry["_bundle"])
    frame_paths = sorted((bundle / "frames").glob("*.jpg"))
    avail = len(frame_paths)
    if avail < 8:
        print(f"[skip] {seq_id}: only {avail} frames (<8) at {bundle}", flush=True)
        return None
    target_n = min(target_n, avail)
    n = min(target_n, int(cfg_def["max_frames"]))
    if n < 8:
        print(f"[skip] {seq_id}: fewer than 8 frames ({n})", flush=True)
        return None
    capped_to_16 = False
    # Public contract: A/B/C target 16/24/12; if fewer frames exist use all available.
    rgb = M.load_bundle_frames(entry, width, height, n)
    if rgb.shape[0] != n:
        n = int(rgb.shape[0])
    imgs = _images_to_tensor(rgb)  # [n,3,H,W]

    ref.reset()
    t_start = time.time()
    t0 = time.time()
    o_pre = ref.prefill(imgs[:8])
    prefill_s = time.time() - t0
    depth_list, conf_list, enc_list, pose_list, intr_list = [], [], [], [], []
    d, c, pe, po, it = _pure_output(o_pre)
    depth_list.append(d); conf_list.append(c); enc_list.append(pe); pose_list.append(po); intr_list.append(it)
    steps_s: list[float] = []
    for i in range(8, n):
        t0 = time.time()
        o = ref.step(imgs[i : i + 1])
        steps_s.append(time.time() - t0)
        d, c, pe, po, it = _pure_output(o)
        depth_list.append(d); conf_list.append(c); enc_list.append(pe); pose_list.append(po); intr_list.append(it)
        print(f"  [{seq_id}/{cfg}] frame {i + 1}/{n} step {steps_s[-1]:.2f}s", flush=True)
    runtime_s = time.time() - t_start

    depth = np.concatenate(depth_list, axis=0)  # [n,H,W]
    conf = np.concatenate(conf_list, axis=0)
    pose_enc = np.concatenate(enc_list, axis=0)
    poses = np.concatenate(pose_list, axis=0)
    intr = np.concatenate(intr_list, axis=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_dir / "outputs.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        depth=depth.astype(np.float16),
        depth_conf=conf.astype(np.float16),
        pose_enc=pose_enc.astype(np.float16),
        poses_c2w=poses.astype(np.float32),  # small; float32 preserves step geometry
        intrinsics=intr.astype(np.float32),
    )
    os.replace(tmp_npz, out_dir / "outputs.npz")
    tmp_rgb = out_dir / "input_rgb.tmp.npz"
    np.savez_compressed(tmp_rgb, rgb=rgb.astype(np.uint8))
    os.replace(tmp_rgb, out_dir / "input_rgb.npz")

    rss, hwm = _status_kb()
    meta = {
        "status": "done",
        "seq_id": seq_id,
        "config": cfg,
        "width": width,
        "height": height,
        "window": int(cfg_def["window"]),
        "max_frames": int(cfg_def["max_frames"]),
        "N": n,
        "N_target": target_n,
        "N_available": avail,
        "N_truncated": bool(n < int(cfg_def["max_frames"])),
        "N_capped_to_16": capped_to_16,
        "dtype": str(dtype).replace("torch.", ""),
        "threads": threads,
        "runtime_s": round(runtime_s, 3),
        "prefill_s": round(prefill_s, 3),
        "steps_s": [round(x, 3) for x in steps_s],
        "step_s_mean": round(float(np.mean(steps_s)), 3) if steps_s else None,
        "rss_mb_after_run": round(rss, 1),
        "peak_rss_mb": round(hwm, 1),
        "bundle_path": str(bundle),
        "kind": entry.get("kind"),
        "generated_utc": _utc(),
        "outputs_npz_bytes": (out_dir / "outputs.npz").stat().st_size,
        "input_rgb_bytes": (out_dir / "input_rgb.npz").stat().st_size,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    _append_log(meta)
    print(
        f"[done] {seq_id}/{cfg} N={n} runtime={runtime_s:.1f}s "
        f"(prefill {prefill_s:.1f}s, step mean {meta['step_s_mean']}s) peak_rss={hwm:.0f}MB",
        flush=True,
    )
    return meta


def load_reference(cfg: str, cfg_def: dict[str, int], dtype: torch.dtype, threads: int):
    t0 = time.time()
    ref = R.LingBotReference.from_weights(
        device="cpu",
        dtype=dtype,
        window=int(cfg_def["window"]),
        max_frames=max(int(cfg_def["max_frames"]), 16 if cfg == "B" else int(cfg_def["max_frames"])),
    )
    rss, hwm = _status_kb()
    print(
        f"[model] loaded for config {cfg} dtype={dtype} window={cfg_def['window']} "
        f"max_frames={ref.max_frames} in {time.time() - t0:.1f}s rss={rss:.0f}MB hwm={hwm:.0f}MB",
        flush=True,
    )
    return ref


def run_inference(
    configs: list[str],
    seq_filter: list[str] | None = None,
    dtype_name: str = "fp16",
    threads: int = 10,
    n_override: int | None = None,
    time_budget_s: float | None = None,
    force: bool = False,
    h_subset: list[str] | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(int(threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    manifest_path = M.MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} not found yet; dataset curation (subagent 1) must write it first"
        )
    manifest = M.load_manifest(manifest_path)
    entries = M.list_sequences(manifest)
    if seq_filter:
        entries = [e for e in entries if e["id"] in set(seq_filter)]
    if not entries:
        raise RuntimeError("no usable sequences found in manifest")
    print(f"[manifest] {len(entries)} sequences: " + ", ".join(f"{e['id']}({e.get('kind')},{e['_n_frames']})" for e in entries), flush=True)

    dtype = torch.float16 if dtype_name in ("fp16", "float16") else torch.float32
    t_all = time.time()
    summary: dict[str, Any] = {}
    for cfg in configs:
        if cfg not in M.CONFIGS:
            raise ValueError(f"unknown config {cfg}")
        cfg_def = M.CONFIGS[cfg]
        cur_entries = entries
        if cfg == "H" and h_subset:
            cur_entries = [e for e in entries if e["id"] in set(h_subset)]
        elif cfg == "H" and h_subset is not None and len(h_subset) == 0:
            cur_entries = []
        if not cur_entries:
            print(f"[cfg {cfg}] no sequences selected", flush=True)
            continue
        ref = load_reference(cfg, cfg_def, dtype, threads)
        summary[cfg] = []
        try:
            for entry in cur_entries:
                if time_budget_s is not None and (time.time() - t_all) > time_budget_s:
                    print(f"[timebox] elapsed {time.time() - t_all:.0f}s > {time_budget_s:.0f}s; stopping", flush=True)
                    return summary
                try:
                    meta = infer_sequence(
                        ref, entry, cfg, cfg_def, dtype, threads,
                        n_override=n_override, force=force,
                    )
                    if meta:
                        summary[cfg].append(meta)
                except RuntimeError as exc:
                    # fp16 numerical failure fallback: reload in fp32 and retry once
                    if dtype == torch.float16 and "non-finite" in str(exc):
                        print(f"[warn] fp16 non-finite on {entry['id']}/{cfg}: {exc}; falling back to fp32 for this config", flush=True)
                        del ref
                        gc.collect()
                        dtype = torch.float32
                        ref = load_reference(cfg, cfg_def, dtype, threads)
                        meta = infer_sequence(
                            ref, entry, cfg, cfg_def, dtype, threads,
                            n_override=n_override, force=True,
                        )
                        if meta:
                            summary[cfg].append(meta)
                    else:
                        raise
        finally:
            del ref
            gc.collect()
            print(f"[cfg {cfg}] released model; elapsed {time.time() - t_all:.0f}s", flush=True)
    print(f"[all] inference finished in {time.time() - t_all:.1f}s", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run LingBot reference inference for sim configs")
    ap.add_argument("--configs", default="A,B,C,H", help="comma separated subset of A,B,C,H")
    ap.add_argument("--sequences", default=None, help="comma separated sequence ids")
    ap.add_argument("--h-subset", default=None, help="comma separated sequence ids for H config subset ('' = none)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=None, help="override N target for all configs")
    ap.add_argument("--time-budget-s", type=float, default=None)
    ap.add_argument("--force", action="store_true", help="rerun even if saved outputs exist")
    ap.add_argument("--eval-only", action="store_true", help="skip inference; run metrics/fusion/aggregation")
    ap.add_argument("--no-eval", action="store_true", help="skip evaluation after inference")
    args = ap.parse_args(argv)

    if not args.eval_only:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        seq_filter = [s.strip() for s in args.sequences.split(",") if s.strip()] if args.sequences else None
        h_subset = [s.strip() for s in args.h_subset.split(",") if s.strip()] if args.h_subset is not None else None
        run_inference(
            configs=configs, seq_filter=seq_filter, dtype_name=args.dtype,
            threads=args.threads, n_override=args.max_frames,
            time_budget_s=args.time_budget_s, force=args.force, h_subset=h_subset,
        )
    if not args.no_eval:
        res = M.aggregate()
        M.print_summary(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
