"""Multi-view depth filtering, Open3D ScalableTSDF fusion, xatlas UV unwrapping,
and BVH visibility-checked full-resolution photo texture baking.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh
import xatlas
from PIL import Image

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _load_session_frames(session_dir: Path, selected_indices: list[int]) -> tuple[dict, list[dict]]:
    manifest = json.loads((session_dir / "manifest.json").read_text())
    all_recs = [json.loads(line) for line in (session_dir / "frames.jsonl").read_text().splitlines() if line.strip()]
    return manifest, [all_recs[i] for i in selected_indices]


def _raw_intrinsics_to_crop_k(raw_k: np.ndarray, crop_meta: dict) -> np.ndarray:
    """Map raw photo 3x3 intrinsics K through cover_resize + center crop."""
    s = crop_meta["scale"]
    left = crop_meta["left"]
    top = crop_meta["top"]
    k = raw_k.astype(np.float64).copy()
    k[0, 0] *= s
    k[1, 1] *= s
    k[0, 2] = k[0, 2] * s - left
    k[1, 2] = k[1, 2] * s - top
    return k


def _filter_multiview_depths(
    depths: np.ndarray,
    confs: np.ndarray,
    poses_c2w_cv: np.ndarray,
    intrinsics: np.ndarray,
    *,
    is_object: bool,
    conf_quantile: float = 0.20,
    rel_tol: float = 0.06,
    min_consistent: int = 2,
    patch_radius: int = 1,
) -> tuple[np.ndarray, float]:
    """Keep depth pixels consistent across >= min_consistent neighbor views.

    When patch_radius > 0 (default 1 = 3x3 patch), compares against the closest
    observed depth in the (2r+1)x(2r+1) neighborhood around the reprojected pixel
    so thin 2-3 px structures (legs, handles, mullions) are not falsely pruned.
    """
    n, h, w = depths.shape
    w2cs = np.linalg.inv(poses_c2w_cv)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out_depths = depths.copy()
    kept_ratios = []

    # Dynamic confidence floor (suppresses sky / flying edges)
    conf_thr = float(np.quantile(confs, conf_quantile))
    d_pos = depths[depths > 1e-4]
    d_hi = float(np.quantile(d_pos, 0.96)) if len(d_pos) else 10.0
    d_lo = float(np.quantile(d_pos, 0.01)) if len(d_pos) else 0.05

    for i in range(n):
        z = depths[i]
        c = confs[i]
        k = intrinsics[i]
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        valid = (z > max(1e-3, d_lo * 0.4)) & (z < d_hi * 2.0) & (c >= conf_thr)

        # Backproject to world
        xc = (uu - cx) * z / fx
        yc = (vv - cy) * z / fy
        pts_cam = np.stack([xc, yc, z], axis=-1).reshape(-1, 3)
        r_i = poses_c2w_cv[i, :3, :3]
        t_i = poses_c2w_cv[i, :3, 3]
        pts_w = pts_cam @ r_i.T + t_i

        # Check neighbor consistency
        votes = np.zeros(h * w, dtype=np.uint8)
        neighbors = [i + d for d in (-3, -2, -1, 1, 2, 3) if 0 <= i + d < n]
        for j in neighbors:
            rj = w2cs[j, :3, :3]
            tj = w2cs[j, :3, 3]
            pj = pts_w @ rj.T + tj
            zj = pj[:, 2]
            in_front = zj > 0.05
            kj = intrinsics[j]
            uj = np.round(kj[0, 0] * pj[:, 0] / np.where(in_front, zj, 1.0) + kj[0, 2]).astype(np.int32)
            vj = np.round(kj[1, 1] * pj[:, 1] / np.where(in_front, zj, 1.0) + kj[1, 2]).astype(np.int32)
            ok = in_front & (uj >= 0) & (uj < w) & (vj >= 0) & (vj < h)
            idx_ok = np.nonzero(ok)[0]
            if idx_ok.size == 0:
                continue
            z_prj = zj[idx_ok]
            u_ok = uj[idx_ok]
            v_ok = vj[idx_ok]
            if patch_radius <= 0:
                z_obs = depths[j, v_ok, u_ok]
                rel_err = np.abs(z_obs - z_prj) / np.maximum(z_prj, 1e-4)
                agree = (z_obs > 0.05) & (rel_err < rel_tol)
            else:
                best_err = np.full(idx_ok.size, np.inf, dtype=np.float32)
                any_pos = np.zeros(idx_ok.size, dtype=bool)
                for dv in range(-patch_radius, patch_radius + 1):
                    vv_p = np.clip(v_ok + dv, 0, h - 1)
                    for du in range(-patch_radius, patch_radius + 1):
                        uu_p = np.clip(u_ok + du, 0, w - 1)
                        zp = depths[j, vv_p, uu_p]
                        pos_p = zp > 0.05
                        err_p = np.where(pos_p, np.abs(zp - z_prj) / np.maximum(z_prj, 1e-4), np.inf)
                        best_err = np.minimum(best_err, err_p)
                        any_pos |= pos_p
                agree = any_pos & (best_err < rel_tol)
            votes[idx_ok[agree]] += 1

        req = min(min_consistent, max(1, len(neighbors) - 1))
        keep = valid.reshape(-1) & (votes >= req)
        out_depths[i] = np.where(keep.reshape(h, w), z, 0.0)
        kept_ratios.append(float(keep.mean()))

    return out_depths, float(np.mean(kept_ratios))


def _auto_focus_crop(
    mesh: o3d.geometry.TriangleMesh,
    poses_c2w_cv: np.ndarray,
    is_object: bool,
) -> o3d.geometry.TriangleMesh:
    """For 360 object scans, crop distant background ring beyond camera orbit radius."""
    if not is_object or len(mesh.triangles) < 200:
        return mesh
    cam_pos = poses_c2w_cv[:, :3, 3]
    # Center of orbit approximated by median camera position projected to scene focus
    orbit_center = cam_pos.mean(axis=0)
    radii = np.linalg.norm(cam_pos - orbit_center, axis=1)
    orbit_r = float(np.median(radii))
    if orbit_r < 0.05:
        return mesh
    verts = np.asarray(mesh.vertices)
    # Keep central core around median vertex inside camera ring
    dists = np.linalg.norm(verts - orbit_center, axis=1)
    keep_mask = dists < orbit_r * 1.15
    if keep_mask.sum() < 500:
        return mesh
    # Actually use bounding box from the densest inner cluster so we keep the whole subject + pedestal
    core_pts = verts[dists < orbit_r * 0.95]
    if len(core_pts) < 500:
        return mesh
    lo = np.quantile(core_pts, 0.02, axis=0) - orbit_r * 0.25
    hi = np.quantile(core_pts, 0.98, axis=0) + orbit_r * 0.25
    bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=lo, max_bound=hi)
    cropped = mesh.crop(bbox)
    if len(cropped.triangles) >= 500:
        return cropped
    return mesh


def _clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    target_tris: int = 120000,
    smooth_iters: int = 2,
) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    # Keep dominant connected components (drop tiny isolated floaters < 2% of largest)
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 1:
        max_c = int(cluster_n_tris.max())
        min_keep = max(250, int(max_c * 0.008))
        remove_mask = cluster_n_tris[tri_clusters] < min_keep
        mesh.remove_triangles_by_mask(remove_mask)
        mesh.remove_unreferenced_vertices()

    if smooth_iters > 0 and len(mesh.triangles) > 100:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=smooth_iters)

    if len(mesh.triangles) > target_tris:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()

    # Prune tiny isolated shards left after decimation so xatlas stays fast & clean
    tri_clusters2, cluster_n2, _ = mesh.cluster_connected_triangles()
    tri_clusters2 = np.asarray(tri_clusters2)
    cluster_n2 = np.asarray(cluster_n2)
    if len(cluster_n2) > 1:
        min_keep2 = max(250, int(cluster_n2.max() * 0.015))
        mesh.remove_triangles_by_mask(cluster_n2[tri_clusters2] < min_keep2)
        mesh.remove_unreferenced_vertices()

    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


def _rasterize_uv_buffers(
    verts: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    atlas_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world position & normal per UV atlas texel (vectorized bbox loop)."""
    pos_buf = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    nrm_buf = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    valid_buf = np.zeros((atlas_size, atlas_size), dtype=bool)

    uv_px = uvs * (atlas_size - 1)
    # Fast loop over triangles (Open3D/NumPy stays brisk even at 120k tris)
    for t in range(faces.shape[0]):
        i0, i1, i2 = faces[t]
        x0, y0 = uv_px[i0]
        x1, y1 = uv_px[i1]
        x2, y2 = uv_px[i2]
        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(atlas_size - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(atlas_size - 1, int(np.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue
        w0i = w0[inside][:, None]
        w1i = w1[inside][:, None]
        w2i = w2[inside][:, None]
        yy, xx = np.nonzero(inside)
        yy += min_y
        xx += min_x
        pos_buf[yy, xx] = w0i * verts[i0] + w1i * verts[i1] + w2i * verts[i2]
        n_interp = w0i * normals[i0] + w1i * normals[i1] + w2i * normals[i2]
        n_len = np.linalg.norm(n_interp, axis=1, keepdims=True)
        nrm_buf[yy, xx] = n_interp / np.maximum(n_len, 1e-6)
        valid_buf[yy, xx] = True

    return pos_buf, nrm_buf, valid_buf


def _bake_photo_atlas_bvh(
    mesh_o3d: o3d.geometry.TriangleMesh,
    session_dir: Path,
    records: list[dict],
    poses_c2w_cv: np.ndarray,
    atlas_size: int = 2048,
    max_photo_dim: int = 1600,
    naive_texture_blend: bool = False,
) -> tuple[trimesh.Trimesh, np.ndarray, dict]:
    """Unwrap mesh via xatlas and bake real photo-projected texture with BVH visibility."""
    t0 = time.perf_counter()
    verts = np.asarray(mesh_o3d.vertices, dtype=np.float32)
    faces = np.asarray(mesh_o3d.triangles, dtype=np.int32)
    normals = np.asarray(mesh_o3d.vertex_normals, dtype=np.float32)

    # Fast reliable chart options: skip expensive iterative seam smoothing
    atlas = xatlas.Atlas()
    atlas.add_mesh(verts, faces, normals)
    chart_opts = xatlas.ChartOptions()
    chart_opts.max_iterations = 1
    chart_opts.max_cost = 4.0
    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = atlas_size
    pack_opts.padding = 4 if atlas_size >= 2048 else 2
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    vmapping, new_faces, new_uvs = atlas[0]
    new_verts = verts[vmapping]
    new_normals = normals[vmapping]
    new_uvs = np.clip(new_uvs.astype(np.float32), 0.0, 1.0)
    t_uv = time.perf_counter() - t0
    print(f"  [texture] xatlas unwrapped {len(new_faces)} tris -> {len(new_verts)} UV verts in {t_uv:.2f}s", flush=True)

    # Rasterize world positions & normals into UV atlas
    t_rast0 = time.perf_counter()
    pos_buf, nrm_buf, valid_buf = _rasterize_uv_buffers(new_verts, new_normals, new_uvs, new_faces, atlas_size)
    vy, vx = np.nonzero(valid_buf)
    pts = pos_buf[vy, vx]  # (M, 3)
    nrms = nrm_buf[vy, vx]  # (M, 3)
    m_texels = len(pts)
    print(f"  [texture] rasterized {m_texels} active texels ({100.0 * m_texels / (atlas_size ** 2):.1f}% fill) in {time.perf_counter() - t_rast0:.2f}s", flush=True)

    # Build Open3D BVH RaycastingScene for exact visibility checking
    t_bvh0 = time.perf_counter()
    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_o3d)
    rc_scene = o3d.t.geometry.RaycastingScene()
    _ = rc_scene.add_triangles(tmesh)

    # Adaptive ray tolerance based on scene diagonal
    bbox_diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    vis_tol = max(0.012, bbox_diag * 0.015)

    # Accumulate top-weighted photo colors (sharpened weight preserves crisp real detail!)
    col_acc = np.zeros((m_texels, 3), dtype=np.float32)
    w_acc = np.zeros(m_texels, dtype=np.float32)
    best_score = np.zeros(m_texels, dtype=np.float32)
    best_col = np.zeros((m_texels, 3), dtype=np.float32)

    w2cs = np.linalg.inv(poses_c2w_cv)
    chunk_size = 350_000

    for fi, rec in enumerate(records):
        img_path = session_dir / rec["filename"]
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        raw_h, raw_w = img_bgr.shape[:2]
        scale = min(1.0, max_photo_dim / max(raw_w, raw_h))
        if scale < 1.0:
            pw, ph = int(round(raw_w * scale)), int(round(raw_h * scale))
            img_bgr = cv2.resize(img_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            pw, ph = raw_w, raw_h
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

        k_raw = np.array(rec["intrinsics"], dtype=np.float64)
        fx = k_raw[0, 0] * (pw / raw_w)
        fy = k_raw[1, 1] * (ph / raw_h)
        cx = k_raw[0, 2] * (pw / raw_w)
        cy = k_raw[1, 2] * (ph / raw_h)

        cam_c = poses_c2w_cv[fi, :3, 3].astype(np.float32)
        r_w2c = w2cs[fi, :3, :3].astype(np.float32)
        t_w2c = w2cs[fi, :3, 3].astype(np.float32)

        # Project all active texels
        p_cam = pts @ r_w2c.T + t_w2c
        z = p_cam[:, 2]
        in_front = z > 0.05
        u = fx * p_cam[:, 0] / np.where(in_front, z, 1.0) + cx
        v = fy * p_cam[:, 1] / np.where(in_front, z, 1.0) + cy
        in_img = in_front & (u >= 2.0) & (u < pw - 2.0) & (v >= 2.0) & (v < ph - 2.0)
        cand = np.nonzero(in_img)[0]
        if cand.size == 0:
            continue

        # Normal-facing filter
        vec_to_cam = cam_c - pts[cand]
        dist = np.linalg.norm(vec_to_cam, axis=1)
        dir_to_cam = vec_to_cam / np.maximum(dist[:, None], 1e-6)
        ndv = np.sum(nrms[cand] * dir_to_cam, axis=1)
        face_ok = ndv > 0.14
        cand = cand[face_ok]
        if cand.size == 0:
            continue
        ndv = ndv[face_ok]
        dist = dist[face_ok]
        vec_dir = -dir_to_cam[face_ok]

        # BVH visibility raycast in memory-bounded chunks (skipped in naive ablation mode)
        if not naive_texture_blend:
            vis_ok = np.zeros(cand.size, dtype=bool)
            for s0 in range(0, cand.size, chunk_size):
                s1 = min(cand.size, s0 + chunk_size)
                n_c = s1 - s0
                origins = np.broadcast_to(cam_c[None, :], (n_c, 3)).astype(np.float32)
                rays_np = np.concatenate([origins, vec_dir[s0:s1].astype(np.float32)], axis=1)
                ans = rc_scene.cast_rays(o3d.core.Tensor(rays_np, dtype=o3d.core.Dtype.Float32))
                t_hit = ans["t_hit"].numpy()
                vis_ok[s0:s1] = np.isfinite(t_hit) & (t_hit >= dist[s0:s1] - vis_tol)

            cand = cand[vis_ok]
            if cand.size == 0:
                continue
            ndv = ndv[vis_ok]
            dist = dist[vis_ok]

        # Score favors frontal, close, centered views (gentle feathering away from image edges)
        uc = u[cand].astype(np.float32)
        vc = v[cand].astype(np.float32)
        edge_x = np.minimum(uc, (pw - 1) - uc) / (0.12 * pw)
        edge_y = np.minimum(vc, (ph - 1) - vc) / (0.12 * ph)
        edge_w = np.clip(np.minimum(edge_x, edge_y), 0.1, 1.0)
        score = (ndv ** 3) * edge_w / (dist ** 2 + 0.05)

        # Fast vectorized bilinear photo sampling (no OpenCV SHRT_MAX row limit!)
        u0 = np.clip(np.floor(uc).astype(np.int32), 0, pw - 2)
        v0 = np.clip(np.floor(vc).astype(np.int32), 0, ph - 2)
        fu = (uc - u0)[:, None]
        fv = (vc - v0)[:, None]
        sampled = (
            img_rgb[v0, u0] * (1.0 - fu) * (1.0 - fv)
            + img_rgb[v0, u0 + 1] * fu * (1.0 - fv)
            + img_rgb[v0 + 1, u0] * (1.0 - fu) * fv
            + img_rgb[v0 + 1, u0 + 1] * fu * fv
        )

        # Sharp weighted blend vs uniform average (ablation)
        w_blend = np.ones(cand.size, dtype=np.float32) if naive_texture_blend else (score ** 2).astype(np.float32)
        col_acc[cand] += sampled * w_blend[:, None]
        w_acc[cand] += w_blend

        better = score > best_score[cand]
        if np.any(better):
            idx_b = cand[better]
            best_score[idx_b] = score[better]
            best_col[idx_b] = sampled[better]

    print(f"  [texture] {'NAIVE' if naive_texture_blend else 'BVH'} projected {len(records)} full-res photos in {time.perf_counter() - t_bvh0:.2f}s", flush=True)

    # Combine: weighted average for smooth tone + 45% sharp best view (or pure avg in naive mode)
    has_w = w_acc > 0
    atlas_rgb = np.zeros((atlas_size, atlas_size, 3), dtype=np.uint8)
    blended = np.zeros((m_texels, 3), dtype=np.float32)
    if naive_texture_blend:
        blended[has_w] = col_acc[has_w] / w_acc[has_w, None]
    else:
        blended[has_w] = 0.55 * (col_acc[has_w] / w_acc[has_w, None]) + 0.45 * best_col[has_w]
    atlas_rgb[vy[has_w], vx[has_w]] = np.clip(blended[has_w], 0, 255).astype(np.uint8)
    filled_mask = np.zeros((atlas_size, atlas_size), dtype=bool)
    filled_mask[vy[has_w], vx[has_w]] = True

    # Gutter dilation (skipped in naive ablation)
    cur = atlas_rgb.astype(np.float32)
    cur_m = filled_mask.astype(np.float32)
    if not naive_texture_blend:
        k3 = np.ones((3, 3), dtype=np.float32)
        for _ in range(10):
            unfilled = cur_m < 0.5
            if not np.any(unfilled):
                break
            num = cv2.filter2D(cur * cur_m[:, :, None], -1, k3, borderType=cv2.BORDER_REPLICATE)
            den = cv2.filter2D(cur_m, -1, k3, borderType=cv2.BORDER_REPLICATE)
            fill_now = unfilled & (den > 0.5)
            if not np.any(fill_now):
                break
            cur[fill_now] = num[fill_now] / den[fill_now, None]
            cur_m[fill_now] = 1.0

    # Neutral fallback for completely occluded/unseen triangles
    still_empty = cur_m < 0.5
    cur[still_empty] = np.array([150.0, 148.0, 144.0], dtype=np.float32)
    final_atlas = np.clip(cur, 0, 255).astype(np.uint8)

    # Note: glTF UV origin is top-left (matches our atlas row 0 = v=0)
    # PIL Image stores top row first; trimesh flips V during GLB/OBJ conventions automatically if needed.
    # To be 100% explicit & exact across Blender, SceneKit, glTF, and OBJ:
    # We keep atlas top-down and set tex_v_gl = 1 - v in trimesh (standard bottom-up UV).
    uvs_bottom_up = new_uvs.copy()
    uvs_bottom_up[:, 1] = 1.0 - uvs_bottom_up[:, 1]
    tex_img = Image.fromarray(final_atlas, mode="RGB")
    mat = trimesh.visual.material.PBRMaterial(
        name="FormlinePhotoMat",
        baseColorTexture=tex_img,
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    tm = trimesh.Trimesh(
        vertices=new_verts,
        faces=new_faces,
        vertex_normals=new_normals,
        visual=trimesh.visual.TextureVisuals(uv=uvs_bottom_up, material=mat),
        process=False,
    )

    tex_cov = float(filled_mask[vy, vx].mean()) if m_texels > 0 else 0.0
    gray_a = cv2.cvtColor(final_atlas, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray_a[filled_mask], cv2.CV_64F).var()) if np.any(filled_mask) else 0.0
    tex_stats = {
        "atlas_size": atlas_size,
        "uv_vertices": int(len(new_verts)),
        "uv_triangles": int(len(new_faces)),
        "texel_visibility_coverage": round(tex_cov, 4),
        "atlas_laplacian_sharpness": round(lap_var, 2),
        "total_texture_seconds": round(time.perf_counter() - t0, 2),
    }
    return tm, final_atlas, tex_stats


def reconstruct_textured_mesh(
    session_dir: Path,
    lingbot_out_dir: Path,
    output_dir: Path,
    *,
    tier: str = "mac_heavy",
    use_session_poses_for_fusion: bool = True,
    max_photo_dim: int = 1600,
    use_anchored_depths: bool = True,
    patch_radius: int = 1,
    naive_texture_blend: bool = False,
    tsdf_res_override: int | None = None,
) -> dict:
    """Fuse LingBot-Map 2.0 multi-view depth into a clean, photo-textured 3D mesh."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    sel_indices = json.loads((lingbot_out_dir / "selected_indices.json").read_text())
    crop_metas = json.loads((lingbot_out_dir / "crop_metas.json").read_text())
    manifest, records = _load_session_frames(session_dir, sel_indices)
    is_object = manifest.get("mode", "object") == "object"

    anchored_path = lingbot_out_dir / "pred_depths_anchored.npy"
    if use_anchored_depths and anchored_path.exists():
        depths = np.load(anchored_path)
        depth_source = "windowed_vio_anchored_sim3"
    else:
        depths = np.load(lingbot_out_dir / "pred_depths_metric.npy")
        depth_source = "global_sim3"
    confs = np.load(lingbot_out_dir / "pred_conf.npy")
    aligned_poses = np.load(lingbot_out_dir / "aligned_poses_c2w_cv.npy")
    pred_k = np.load(lingbot_out_dir / "pred_intrinsics.npy")

    # Use GT/COLMAP poses for controlled fusion quality, OR aligned LingBot predicted poses
    if use_session_poses_for_fusion:
        poses_cv = np.array([r["cameraToWorld"] for r in records], dtype=np.float64) @ GL_TO_CV
        intrinsics = np.stack([
            _raw_intrinsics_to_crop_k(np.array(r["intrinsics"], dtype=np.float64), crop_metas[i])
            for i, r in enumerate(records)
        ], axis=0)
        pose_source = "session_colmap_or_arkit"
    else:
        poses_cv = aligned_poses
        intrinsics = pred_k
        pose_source = "lingbot_predicted_sim3_aligned"

    n, h, w = depths.shape
    print(f"[mesh_tex] scene={session_dir.name} tier={tier} mode={'object' if is_object else 'room'} frames={n} ({w}x{h}) poses={pose_source}", flush=True)

    # Multi-view geometric depth consistency filtering
    filt_depths, kept_frac = _filter_multiview_depths(
        depths,
        confs,
        poses_cv,
        intrinsics,
        is_object=is_object,
        conf_quantile=0.06 if is_object else 0.08,
        rel_tol=0.11 if is_object else 0.10,
        min_consistent=2,
        patch_radius=patch_radius,
    )
    print(f"  [mesh_tex] multiview filter (r={patch_radius}, {depth_source}) kept {kept_frac * 100:.1f}% depth pixels", flush=True)

    # Rescale metric depth scale relative to scene radius for adaptive TSDF voxel sizing
    cam_pos = poses_cv[:, :3, 3]
    scene_span = float(np.linalg.norm(cam_pos.max(axis=0) - cam_pos.min(axis=0)))
    # Estimate valid median depth
    valid_d = filt_depths[filt_depths > 0.05]
    med_d = float(np.median(valid_d)) if valid_d.size else max(1.0, scene_span * 0.5)

    # Adaptive voxel sizing so both small tabletop objects and full rooms are razor sharp!
    base_res = 220.0 if tier == "mac_heavy" else 140.0
    voxel_len = max(0.003, (med_d * (1.8 if is_object else 2.6)) / base_res)
    sdf_trunc = voxel_len * 4.5
    depth_trunc = float(np.quantile(valid_d, 0.98) * 1.15) if valid_d.size else med_d * 3.0

    # For object scenes, keep depth truncation snug to the orbit radius so background sky/trees stay out
    if is_object:
        orbit_r = float(np.median(np.linalg.norm(cam_pos - cam_pos.mean(axis=0), axis=1)))
        depth_trunc = min(depth_trunc, max(med_d * 1.6, orbit_r * 1.85))

    # Estimate tight metric bounds from multiview-consistent points so UniformTSDFVolume packs full resolution on the subject
    sample_pts = []
    uu, vv = np.meshgrid(np.arange(0, w, 4, dtype=np.float32), np.arange(0, h, 4, dtype=np.float32))
    cam_center = poses_cv[:, :3, 3].mean(axis=0)
    orbit_r = float(np.median(np.linalg.norm(poses_cv[:, :3, 3] - cam_center, axis=1)))
    for i in range(n):
        z = filt_depths[i, ::4, ::4]
        if is_object:
            ok = (z > 0.05) & (z < min(depth_trunc, orbit_r * 1.9))
        else:
            ok = (z > 0.05) & (z < depth_trunc)
        if not np.any(ok):
            continue
        k = intrinsics[i]
        xc = (uu[ok] - k[0, 2]) * z[ok] / k[0, 0]
        yc = (vv[ok] - k[1, 2]) * z[ok] / k[1, 1]
        pc = np.stack([xc, yc, z[ok]], axis=-1)
        pw = pc @ poses_cv[i, :3, :3].T + poses_cv[i, :3, 3]
        sample_pts.append(pw)
    all_pts = np.concatenate(sample_pts, axis=0)
    if is_object:
        # Keep points strictly inside camera orbit ring (discards far buildings/trees/sky!)
        dists = np.linalg.norm(all_pts - cam_center, axis=1)
        inner = all_pts[dists < orbit_r * 0.92]
        if len(inner) >= 500:
            all_pts = inner
    lo = np.quantile(all_pts, 0.01, axis=0)
    hi = np.quantile(all_pts, 0.99, axis=0)
    span = float(np.max(hi - lo))
    pad = max(0.05, span * 0.08)
    cube_len = span + 2.0 * pad
    center_bb = (lo + hi) * 0.5
    origin = center_bb - cube_len * 0.5

    tsdf_res = tsdf_res_override if tsdf_res_override is not None else (320 if tier == "mac_heavy" else 192)
    voxel_len = cube_len / float(tsdf_res)
    sdf_trunc = voxel_len * 4.5
    print(f"  [mesh_tex] UniformTSDF res={tsdf_res}^3 len={cube_len:.2f} vox={voxel_len:.4f} trunc={sdf_trunc:.4f} depth_trunc={depth_trunc:.2f}", flush=True)

    vol = o3d.pipelines.integration.UniformTSDFVolume(
        length=cube_len,
        resolution=tsdf_res,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )

    for i, rec in enumerate(records):
        img = np.asarray(Image.open(session_dir / rec["filename"]).convert("RGB"), dtype=np.uint8)
        cm = crop_metas[i]
        res_w, res_h = round(cm["raw_w"] * cm["scale"]), round(cm["raw_h"] * cm["scale"])
        resized = cv2.resize(img, (res_w, res_h), interpolation=cv2.INTER_AREA)
        cropped = resized[cm["top"] : cm["top"] + h, cm["left"] : cm["left"] + w].copy()

        d_f32 = np.ascontiguousarray(filt_depths[i].astype(np.float32))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(cropped)),
            o3d.geometry.Image(d_f32),
            depth_scale=1.0,
            depth_trunc=float(depth_trunc),
            convert_rgb_to_intensity=False,
        )
        k = intrinsics[i]
        o3d_k = o3d.camera.PinholeCameraIntrinsic(w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
        extr_w2c = np.linalg.inv(poses_cv[i])
        vol.integrate(rgbd, o3d_k, extr_w2c)

    mesh_o3d = vol.extract_triangle_mesh()
    raw_tris = len(mesh_o3d.triangles)
    if raw_tris < 100:
        raise RuntimeError(f"TSDF produced too few triangles ({raw_tris})")

    # Crop far background shell on 360 object orbits
    mesh_o3d = _auto_focus_crop(mesh_o3d, poses_cv, is_object=is_object)

    target_tris = 85_000 if tier == "mac_heavy" else 42_000
    mesh_o3d = _clean_mesh(mesh_o3d, target_tris=target_tris, smooth_iters=2)
    print(f"  [mesh_tex] cleaned mesh: {raw_tris} -> {len(mesh_o3d.triangles)} tris, {len(mesh_o3d.vertices)} verts", flush=True)

    # Save clay mesh (PLY with vertex colors as quick reference)
    o3d.io.write_triangle_mesh(str(output_dir / "clay.ply"), mesh_o3d)

    # Unwrap UVs & bake crisp full-resolution real photo texture atlas!
    atlas_size = 2048 if tier == "mac_heavy" else 1024
    # Keep 4096 optional when explicitly requested; 2048 already holds 4M texels cleanly & fast
    tm, atlas_rgb, tex_stats = _bake_photo_atlas_bvh(
        mesh_o3d,
        session_dir,
        records,
        poses_cv,
        atlas_size=atlas_size,
        max_photo_dim=max_photo_dim if tier == "mac_heavy" else 1024,
        naive_texture_blend=naive_texture_blend,
    )

    # Flip Y-up / OpenCV convention -> standard Y-up GLB/OBJ (glTF & SceneKit expect Y-up!)
    # Our session poses are stored in OpenGL world coordinates (Y-up); poses_cv = poses_gl @ GL_TO_CV
    # means world points produced by extr_w2c = inv(poses_cv) are ALREADY in OpenGL Y-up world space!
    obj_path = output_dir / "mesh.obj"
    glb_path = output_dir / "mesh.glb"
    tex_path = output_dir / "texture.png"
    Image.fromarray(atlas_rgb, mode="RGB").save(tex_path)
    tm.export(str(glb_path))
    tm.export(str(obj_path))

    # Fix OBJ texture filename cleanly if trimesh generated material_0.png
    mtl_path = output_dir / "material.mtl"
    for p in output_dir.glob("material*.png"):
        if p != tex_path:
            p.unlink(missing_ok=True)
    if mtl_path.exists():
        mtl_txt = mtl_path.read_text()
        import re
        mtl_txt = re.sub(r"map_Kd\s+\S+", "map_Kd texture.png", mtl_txt)
        mtl_path.write_text(mtl_txt)

    stats = {
        "scene": session_dir.name,
        "tier": tier,
        "pose_source": pose_source,
        "depth_source": depth_source,
        "patch_radius": int(patch_radius),
        "naive_texture_blend": bool(naive_texture_blend),
        "tsdf_res": int(tsdf_res),
        "voxel_length_m": round(voxel_len, 5),
        "raw_triangles": int(raw_tris),
        "final_triangles": int(len(tm.faces)),
        "final_vertices": int(len(tm.vertices)),
        "multiview_depth_kept": round(kept_frac, 4),
        "glb_mb": round(glb_path.stat().st_size / (1024.0 * 1024.0), 2),
        "fusion_and_texture_seconds": round(time.perf_counter() - t0, 2),
        **tex_stats,
    }
    (output_dir / "mesh_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[mesh_tex] DONE {session_dir.name} ({tier}): {stats['final_triangles']} tris, {stats['glb_mb']} MB GLB, lap={stats['atlas_laplacian_sharpness']}, {stats['fusion_and_texture_seconds']}s", flush=True)
    return stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--lingbot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", choices=["mac_heavy", "mac_lite", "mac_int4"], default="mac_heavy")
    ap.add_argument("--pred-poses", action="store_true")
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--patch-radius", type=int, default=1)
    ap.add_argument("--naive-texture", action="store_true")
    args = ap.parse_args()
    reconstruct_textured_mesh(
        Path(args.session),
        Path(args.lingbot),
        Path(args.out),
        tier=args.tier,
        use_session_poses_for_fusion=not args.pred_poses,
        use_anchored_depths=not args.no_anchor,
        patch_radius=args.patch_radius,
        naive_texture_blend=args.naive_texture,
    )
