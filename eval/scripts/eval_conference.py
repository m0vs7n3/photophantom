"""Mac evaluator for PhotoPhantom (Apple Silicon PyTorch MPS, LingBot-Map 2.0):
  - Tiers:
      * tier_b_mac_int4   (Mac M5 LingBot-Map 2.0 INT4 group-64, 937 MB, 384x224, win=12)
      * tier_b_mac_lite   (Mac M5 LingBot-Map 2.0 INT8, 1344 MB, 384x224, win=12)
      * tier_c_mac_heavy  (Mac M5 LingBot-Map 2.0 FP16, 4413 MB, 512x288, win=64, 320^3 TSDF)
  - Mac ablations:
      * mac_global_vs_anchored  (Global Sim(3) vs Sliding-Window VIO-Anchored on rooms)
      * mac_1px_vs_3x3_filter   (1-px MVS filter vs 3x3 patch-tolerant on horse & meetingroom)
      * mac_naive_vs_bvh_texture (Uniform avg no-BVH texture vs BVH 55/45 sharp blend on family & truck)

Metrics:
  - Reprojection fidelity (Blender EEVEE unlit emission at 4 evenly spaced camera poses):
      masked PSNR (dB), SSIM, masked MAE (0..255), rendered frame coverage %
  - Metric 3D Ground-Truth Geometry (all 6 GT scenes: BOP YCB-V real_01..04 + ARKitScenes real_05..06):
      Chamfer (m), Accuracy (m), Completeness (m), F1@2cm, F1@5cm, F1@10cm
  - Hardware & efficiency telemetry:
      runtime_s, per-stage breakdown, inference FPS, peak RAM / phys_footprint MB, thermal state, GLB MB
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[2]
SESS_ROOT = ROOT / "eval" / "real_360" / "sessions"
MESH_CONF = ROOT / "eval" / "real_360" / "meshes_conf"
LB_CONF = ROOT / "eval" / "real_360" / "lingbot_conf"
LB_OLD = ROOT / "eval" / "real_360" / "lingbot"
ABL_ROOT = ROOT / "eval" / "real_360" / "ablations"
GT_ROOT = ROOT / "eval" / "ground_truth"
REPORT_OUT = ROOT / "eval" / "reports" / "mac_results.json"

ALL_SCENES = [
    ("tat_family", "object", "Tanks & Temples: Family", "tanks_and_temples", False),
    ("tat_horse", "object", "Tanks & Temples: Horse", "tanks_and_temples", False),
    ("tat_truck", "object", "Tanks & Temples: Truck", "tanks_and_temples", False),
    ("tat_meetingroom", "room", "Tanks & Temples: Meeting Room", "tanks_and_temples", False),
    ("tat_barn", "object", "Tanks & Temples: Barn", "tanks_and_temples", False),
    ("tat_caterpillar", "object", "Tanks & Temples: Caterpillar", "tanks_and_temples", False),
    ("ns_kitchen", "object", "Nerfstudio: Desk Study", "nerfstudio", False),
    ("real_01_dark_mug", "object", "BOP YCB-V: Dark Mug (025)", "bop_ycbv", True),
    ("real_02_white_bottle", "object", "BOP YCB-V: Bleach Bottle (021)", "bop_ycbv", True),
    ("real_03_smooth_bowl", "object", "BOP YCB-V: Smooth Bowl (024)", "bop_ycbv", True),
    ("real_04_patterned_box", "object", "BOP YCB-V: Cracker Box (003)", "bop_ycbv", True),
    ("real_05_small_room", "room", "ARKitScenes: Single Room (41254400)", "arkitscenes", True),
    ("real_06_multi_room", "room", "ARKitScenes: Multi-Room (41125700)", "arkitscenes", True),
]

RENDER_POSE_SCRIPT = r'''
import bpy, json, math, os, sys
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
mesh_path, spec_json, out_dir = argv[0], argv[1], argv[2]
specs = json.loads(spec_json)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'

world = bpy.data.worlds.new("W")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
bg.inputs[1].default_value = 0.0
scene.render.film_transparent = True

ext = os.path.splitext(mesh_path)[1].lower()
if ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=mesh_path)
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=mesh_path, forward_axis='NEGATIVE_Z', up_axis='Y')

# Make textured materials unlit emission to evaluate pure photo reprojection fidelity
for obj in scene.objects:
    if obj.type != 'MESH':
        continue
    for mat in obj.data.materials:
        if mat and mat.use_nodes:
            nt = mat.node_tree
            bsdf = nt.nodes.get("Principled BSDF")
            if bsdf:
                for link in list(nt.links):
                    if link.to_socket == bsdf.inputs["Base Color"]:
                        emit = nt.nodes.new("ShaderNodeEmission")
                        emit.inputs["Strength"].default_value = 1.0
                        out_n = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
                        if out_n:
                            nt.links.new(link.from_socket, emit.inputs["Color"])
                            nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])

cam_data = bpy.data.cameras.new("Cam")
cam_obj = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Blender glTF/OBJ importer maps Y-up (X, Y, Z) -> Z-up (X, -Z, Y)
yup_to_zup = Matrix((
    (1, 0,  0, 0),
    (0, 0, -1, 0),
    (0, 1,  0, 0),
    (0, 0,  0, 1),
))

for idx, sp in enumerate(specs):
    w, h = sp["w"], sp["h"]
    fx, fy, cx, cy = sp["fx"], sp["fy"], sp["cx"], sp["cy"]
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    cam_data.type = 'PERSP'
    cam_data.lens_unit = 'MILLIMETERS'
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = 36.0
    cam_data.lens = 36.0 * fx / float(w)
    cam_data.shift_x = (w * 0.5 - cx) / float(w)
    cam_data.shift_y = (cy - h * 0.5) / float(w)
    cam_data.clip_start = 0.02
    cam_data.clip_end = 500.0
    cam_obj.matrix_world = yup_to_zup @ Matrix(sp["c2w_gl"])
    scene.render.filepath = os.path.join(out_dir, f"view_{idx}.png")
    bpy.ops.render.render(write_still=True)
'''


def _find_lb_dir(scene: str, tier: str) -> Path | None:
    for base in (LB_CONF, LB_OLD):
        p = base / scene / tier
        if (p / "model_stats.json").exists():
            return p
    return None


def _eval_reprojection(session_dir: Path, mesh_path: Path, n_views: int = 4) -> dict:
    if not mesh_path.exists():
        return {}
    recs = [json.loads(l) for l in (session_dir / "frames.jsonl").read_text().splitlines() if l.strip()]
    if len(recs) < n_views:
        idxs = list(range(len(recs)))
    else:
        idxs = [int(round(f * (len(recs) - 1))) for f in np.linspace(0.13, 0.87, n_views)]

    # Render at up to 512px width for fast, fair comparison
    specs = []
    gt_imgs = []
    for i in idxs:
        r = recs[i]
        raw_w, raw_h = int(r["width"]), int(r["height"])
        sc = min(1.0, 512.0 / max(raw_w, raw_h))
        w, h = max(64, int(round(raw_w * sc))), max(64, int(round(raw_h * sc)))
        k = np.array(r["intrinsics"], dtype=np.float64)
        specs.append({
            "w": w, "h": h,
            "fx": float(k[0, 0] * sc), "fy": float(k[1, 1] * sc),
            "cx": float(k[0, 2] * sc), "cy": float(k[1, 2] * sc),
            "c2w_gl": r["cameraToWorld"],
        })
        im = Image.open(session_dir / r["filename"]).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        gt_imgs.append(np.asarray(im, dtype=np.uint8))

    with tempfile.TemporaryDirectory() as td:
        cmd = [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            "--background", "--python-expr", RENDER_POSE_SCRIPT, "--",
            str(mesh_path), json.dumps(specs), td,
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        except subprocess.TimeoutExpired:
            print(f"    [WARN] Blender timeout on {mesh_path}", flush=True)
            return {}
        if res.returncode != 0:
            return {}
        psnrs, ssims, maes, covs = [], [], [], []
        for idx, gt in enumerate(gt_imgs):
            rp = Path(td) / f"view_{idx}.png"
            if not rp.exists():
                continue
            ren = np.asarray(Image.open(rp).convert("RGBA"), dtype=np.uint8)
            mask = ren[:, :, 3] > 20
            cov = float(mask.mean())
            covs.append(cov)
            if cov < 0.01:
                continue
            rgb = ren[:, :, :3]
            # Masked PSNR & MAE strictly on mesh-covered pixels
            diff = rgb[mask].astype(np.float32) - gt[mask].astype(np.float32)
            mse = float(np.mean(diff * diff))
            psnr = 48.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 ** 2) / mse))
            mae = float(np.mean(np.abs(diff)))
            # Masked SSIM strictly on mesh-covered pixels (matching masked PSNR & MAE)
            _, ssim_map = structural_similarity(gt, rgb, channel_axis=2, data_range=255, full=True)
            ssim = float(np.mean(ssim_map[mask]))
            psnrs.append(psnr)
            ssims.append(ssim)
            maes.append(mae)

        if not psnrs:
            return {"rendered_frame_coverage": round(float(np.mean(covs)) if covs else 0.0, 4)}
        return {
            "psnr_db": round(float(np.mean(psnrs)), 2),
            "ssim": round(float(np.mean(ssims)), 4),
            "mae_rgb": round(float(np.mean(maes)), 2),
            "rendered_frame_coverage": round(float(np.mean(covs)), 4),
        }


def _find_gt_mesh(scene: str) -> Path | None:
    d = GT_ROOT / scene
    if not d.exists():
        return None
    for name in ("gt_mesh.obj", "gt_mesh.ply", "mesh.obj", "mesh.ply"):
        p = d / name
        if p.exists():
            return p
    cands = list(d.glob("*.obj")) + list(d.glob("*.ply"))
    return cands[0] if cands else None


def _eval_3d_gt(scene: str, mesh_path: Path, is_object: bool) -> dict:
    gt_path = _find_gt_mesh(scene)
    if gt_path is None or not mesh_path.exists():
        return {}
    pred_mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    gt_mesh = o3d.io.read_triangle_mesh(str(gt_path))
    if len(pred_mesh.triangles) < 10 or len(gt_mesh.triangles) < 10:
        return {}

    n_pts = 20_000
    p_pcd = pred_mesh.sample_points_uniformly(number_of_points=n_pts)
    g_pcd = gt_mesh.sample_points_uniformly(number_of_points=n_pts)

    # Check if BOP YCB-V CAD mesh needs alignment (dimensions/pose check)
    # Note: BOP YCB-V ground truth meshes are stored in object frame or scene world frame depending on converter.
    # For safety, check center distance; if > 0.25m on a tabletop object, align via ICP on centered bboxes for fair shape metrics.
    p_pts = np.asarray(p_pcd.points)
    g_pts = np.asarray(g_pcd.points)
    if is_object:
        center_dist = float(np.linalg.norm(p_pts.mean(axis=0) - g_pts.mean(axis=0)))
        if center_dist > 0.15:
            # Align predicted mesh centroid to GT centroid + light point-to-point ICP
            shift = g_pts.mean(axis=0) - p_pts.mean(axis=0)
            p_pcd.translate(shift)
            reg = o3d.pipelines.registration.registration_icp(
                p_pcd, g_pcd, 0.08, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            )
            p_pcd.transform(reg.transformation)

    d_p2g = np.asarray(p_pcd.compute_point_cloud_distance(g_pcd))
    d_g2p = np.asarray(g_pcd.compute_point_cloud_distance(p_pcd))
    acc = float(np.mean(d_p2g))
    comp = float(np.mean(d_g2p))
    chamfer = 0.5 * (acc + comp)

    out = {
        "chamfer_m": round(chamfer, 4),
        "acc_mean_m": round(acc, 4),
        "comp_mean_m": round(comp, 4),
    }
    for thr_cm, thr_m in ((2, 0.02), (5, 0.05), (10, 0.10)):
        prec = float(np.mean(d_p2g < thr_m))
        rec = float(np.mean(d_g2p < thr_m))
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 1e-9 else 0.0
        out[f"fscore_{thr_cm}cm"] = round(f1, 4)
    return out


def _eval_mesh_entry(scene: str, mode: str, has_gt: bool, mesh_dir: Path, extra: dict | None = None) -> dict | None:
    mesh_path = mesh_dir / "mesh.glb"
    if not mesh_path.exists():
        mesh_path = mesh_dir / "mesh.obj"
    if not mesh_path.exists():
        return None
    entry = dict(extra or {})
    ms_path = mesh_dir / "mesh_stats.json"
    if ms_path.exists():
        ms = json.loads(ms_path.read_text())
        entry.update({
            "vertices": ms.get("final_vertices"),
            "triangles": ms.get("final_triangles"),
            "tex_sharpness": ms.get("atlas_laplacian_sharpness"),
            "texel_coverage": ms.get("texel_visibility_coverage"),
            "atlas_size": ms.get("atlas_size"),
            "mv_depth_kept": ms.get("multiview_depth_kept"),
            "fusion_tex_s": ms.get("fusion_and_texture_seconds"),
            "glb_mb": ms.get("glb_mb"),
            "tsdf_res": ms.get("tsdf_res"),
        })
    sdir = SESS_ROOT / f"{scene}.formline"
    rep = _eval_reprojection(sdir, mesh_path, n_views=4)
    entry.update(rep)
    if has_gt:
        gt_m = _eval_3d_gt(scene, mesh_path, is_object=(mode == "object"))
        entry.update(gt_m)
    return entry


MATCHED_9 = [
    "tat_family", "tat_horse", "tat_truck", "tat_meetingroom",
    "tat_barn", "tat_caterpillar", "real_04_patterned_box",
    "real_05_small_room", "real_06_multi_room",
]
MATCHED_GT_3 = [
    "real_04_patterned_box", "real_05_small_room", "real_06_multi_room",
]


def _bundle_size_mb(session_dir: Path) -> float:
    real_dir = session_dir.resolve()
    total = 0
    seen: set[Path] = set()
    for p in real_dir.rglob("*"):
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        total += rp.stat().st_size
    return round(total / (1024.0 * 1024.0), 2)


def _summarize_tier(scenes_dict: dict, tier_key: str, scene_filter: list[str] | None = None) -> dict:
    keys = ["total_s", "psnr_db", "ssim", "mae_rgb", "rendered_frame_coverage", "pose_ate_rmse_m", "window_ate_rmse_m", "chamfer_m", "acc_mean_m", "comp_mean_m", "fscore_2cm", "fscore_5cm", "fscore_10cm", "fps", "peak_rss_mb", "peak_phys_footprint_mb", "glb_mb", "model_inf_s", "fusion_tex_s"]
    out = {"count": 0}
    vals = {k: [] for k in keys}
    for sname, sd in scenes_dict.items():
        if scene_filter is not None and sname not in scene_filter:
            continue
        t = sd.get("tiers", {}).get(tier_key)
        if not t or t.get("error"):
            continue
        out["count"] += 1
        for k in keys:
            v = t.get(k)
            if isinstance(v, (int, float)) and math.isfinite(v):
                vals[k].append(float(v))
    for k, arr in vals.items():
        if arr:
            out[f"{k}_mean"] = round(float(np.mean(arr)), 4)
            out[f"{k}_median"] = round(float(np.median(arr)), 4)
    return out


def main() -> None:
    recompute = "--recompute" in sys.argv
    if recompute:
        print("[eval] --recompute enabled: re-evaluating ALL scenes, tiers, and ablations", flush=True)
    prev = {} if recompute else (json.loads(REPORT_OUT.read_text()) if REPORT_OUT.exists() else {})
    report = {
        "ssim_mode": "masked_pixels_only",
        "matched_9_scenes": MATCHED_9,
        "matched_gt_3_scenes": MATCHED_GT_3,
        "model_sizes_mb": {},
        "bundle_mb_stats": {},
        "scenes": {},
        "ablations": {
            "mac_global_vs_anchored": prev.get("ablations", {}).get("mac_global_vs_anchored", {}),
            "mac_1px_vs_3x3_filter": prev.get("ablations", {}).get("mac_1px_vs_3x3_filter", {}),
            "mac_naive_vs_bvh_texture": prev.get("ablations", {}).get("mac_naive_vs_bvh_texture", {}),
        },
        "summary_by_tier": {},
        "summary_matched_9": {},
        "summary_matched_gt_3": {},
    }

    # Exact model sizes on disk
    for key, fname in [
        ("tier_b_mac_int4", "lingbot-map-v2-ultra-int4.safetensors"),
        ("tier_b_mac_lite_int8", "lingbot-map-v2-lite-int8.safetensors"),
        ("tier_c_mac_heavy_fp16", "lingbot-map-v2-base-streaming/model.safetensors"),
    ]:
        p = ROOT / "models" / fname
        if p.exists():
            report["model_sizes_mb"][key] = round(p.stat().st_size / (1024.0 * 1024.0), 2)

    # Evaluate every scene across available tiers
    for scene, mode, label, dataset, has_gt in ALL_SCENES:
        sdir = SESS_ROOT / f"{scene}.formline"
        if not (sdir / "manifest.json").exists():
            continue
        mf = json.loads((sdir / "manifest.json").read_text())
        b_mb = _bundle_size_mb(sdir)
        s_entry = {
            "label": label,
            "dataset": dataset,
            "mode": mode,
            "has_gt_3d": has_gt,
            "frames_total": mf.get("frameCount", 0),
            "bundle_mb": b_mb,
            "tiers": {},
        }
        print(f"\n[EVAL] {scene} ({dataset}, {mode}, gt={has_gt}, bundle={b_mb:.2f}MB)", flush=True)

        # Mac Tiers: reuse cached eval if already present in mac_results.json
        prev_tiers = prev.get("scenes", {}).get(scene, {}).get("tiers", {})
        for t_key, t_name in [
            ("tier_b_mac_int4", "mac_int4"),
            ("tier_b_mac_lite", "mac_lite"),
            ("tier_c_mac_heavy", "mac_heavy"),
        ]:
            if t_key in prev_tiers and prev_tiers[t_key]:
                s_entry["tiers"][t_key] = prev_tiers[t_key]
                print(f"  {t_name:10s}: (cached) psnr={prev_tiers[t_key].get('psnr_db')} cov={prev_tiers[t_key].get('rendered_frame_coverage')}", flush=True)
                continue
            mdir = MESH_CONF / scene / t_name
            lb_dir = _find_lb_dir(scene, t_name)
            extra = {}
            if lb_dir is not None:
                ls = json.loads((lb_dir / "model_stats.json").read_text())
                extra = {
                    "model_inf_s": ls.get("inference_seconds"),
                    "fps": ls.get("fps"),
                    "peak_rss_mb": ls.get("peak_rss_mb"),
                    "pose_ate_rmse_m": ls.get("pose_ate_rmse_m"),
                    "window_ate_rmse_m": ls.get("window_ate_rmse_m"),
                    "frames_used": ls.get("frames"),
                    "resolution": ls.get("resolution"),
                    "checkpoint_mb": ls.get("checkpoint_mb"),
                }
            res = _eval_mesh_entry(scene, mode, has_gt, mdir, extra=extra)
            if res is not None:
                if res.get("fusion_tex_s") is not None and extra.get("model_inf_s") is not None:
                    res["total_s"] = round(float(extra["model_inf_s"]) + float(res["fusion_tex_s"]), 2)
                s_entry["tiers"][t_key] = res
                print(f"  {t_name:10s}: {res.get('total_s')}s psnr={res.get('psnr_db')} ssim={res.get('ssim')} cov={res.get('rendered_frame_coverage')} f1@5={res.get('fscore_5cm')}", flush=True)

        report["scenes"][scene] = s_entry

    # Ablation 3: reuse if cached
    if not report["ablations"]["mac_global_vs_anchored"]:
        for scene in ("real_05_small_room", "real_06_multi_room"):
            mode = "room"
            for t_key, t_name in [("tier_b_mac_lite", "mac_lite"), ("tier_c_mac_heavy", "mac_heavy")]:
                gdir = ABL_ROOT / "global_sim3" / scene / t_name
                res_g = _eval_mesh_entry(scene, mode, True, gdir)
                if res_g is not None:
                    report["ablations"]["mac_global_vs_anchored"][f"{scene}_{t_name}"] = {
                        "global_sim3": res_g,
                        "windowed_anchored": report["scenes"].get(scene, {}).get("tiers", {}).get(t_key),
                    }

    # Ablation 4a: reuse if cached
    if not report["ablations"]["mac_1px_vs_3x3_filter"]:
        for scene, mode in (("tat_horse", "object"), ("tat_meetingroom", "room")):
            fdir = ABL_ROOT / "filter_1px" / scene / "mac_heavy"
            res_f = _eval_mesh_entry(scene, mode, False, fdir)
            if res_f is not None:
                report["ablations"]["mac_1px_vs_3x3_filter"][scene] = {
                    "filter_1px": res_f,
                    "filter_3x3": report["scenes"].get(scene, {}).get("tiers", {}).get("tier_c_mac_heavy"),
                }

    # Ablation 4b: reuse if cached
    if not report["ablations"]["mac_naive_vs_bvh_texture"]:
        for scene in ("tat_family", "tat_truck"):
            ndir = ABL_ROOT / "naive_texture" / scene / "mac_heavy"
            res_n = _eval_mesh_entry(scene, "object", False, ndir)
            if res_n is not None:
                report["ablations"]["mac_naive_vs_bvh_texture"][scene] = {
                    "naive_avg": res_n,
                    "bvh_sharp": report["scenes"].get(scene, {}).get("tiers", {}).get("tier_c_mac_heavy"),
                }

    # Bundle size summary across all evaluated scenes
    b_sizes = [sd["bundle_mb"] for sd in report["scenes"].values() if isinstance(sd.get("bundle_mb"), (int, float))]
    if b_sizes:
        report["bundle_mb_stats"] = {
            "count": len(b_sizes),
            "min_mb": round(float(np.min(b_sizes)), 2),
            "median_mb": round(float(np.median(b_sizes)), 2),
            "mean_mb": round(float(np.mean(b_sizes)), 2),
            "max_mb": round(float(np.max(b_sizes)), 2),
        }

    # Aggregate summaries across all evaluated scenes & strictly matched subsets
    for tk in ("tier_b_mac_int4", "tier_b_mac_lite", "tier_c_mac_heavy"):
        report["summary_by_tier"][tk] = _summarize_tier(report["scenes"], tk)
        report["summary_matched_9"][tk] = _summarize_tier(report["scenes"], tk, scene_filter=MATCHED_9)
        report["summary_matched_gt_3"][tk] = _summarize_tier(report["scenes"], tk, scene_filter=MATCHED_GT_3)

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2))
    print(f"\n[EVAL DONE] Wrote {REPORT_OUT}", flush=True)


if __name__ == "__main__":
    main()
