"""Headless Blender 5.3.1 pipeline: fit fuller, lower-set CC0 3D strand eyebrows to ICT-FaceKit.

Fits 4 distinct MakeHuman CC0 eyebrow packs (mindfront) onto ICT-FaceKit's supraorbital rim:
  - eyebrow_female  <- mindfront_eyebrows_12 (lush natural softly arched female brow)
  - eyebrow_male    <- mindfront_eyebrows_07 (fuller, straighter, lower-set masculine brow)
  - eyebrow_child   <- mindfront_eyebrows_03 (soft, gentle youth brow)
  - eyebrow_elderly <- mindfront_eyebrows_13 (naturally sparser, laterally thinning elderly brow)

Also rasterizes matching 2K UV soft brow-bed shadow masks and upper lashline tightline mask:
  - assets/ict/skin/masks/brow_bed_{female,male,child,elderly}.png (2048x2048 L)
  - assets/ict/skin/masks/upper_lashline_face.png (2048x2048 L)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/fit_ict_eyebrows.py
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Dict, List, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
UV_LOOKUP_PATH = BASE_DIR / "assets" / "ict" / "skin" / "uv_pos_lookup.npz"
MH_BROWS_DIR = BASE_DIR / "assets" / "third_party" / "makehuman_cc0" / "eyebrows01" / "eyebrows"

OUT_ATT_DIR = BASE_DIR / "assets" / "ict" / "attachments"
OUT_MASKS_DIR = BASE_DIR / "assets" / "ict" / "skin" / "masks"

MASK_SIZE = 2048


# ---------------------------------------------------------------------------
# Pure-NumPy image helpers
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


def _convolve_1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    r = len(kernel) // 2
    if r == 0:
        return arr.astype(np.float32, copy=True)
    pad = ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r))
    padded = np.pad(arr.astype(np.float32), pad, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    for i, w in enumerate(kernel):
        if w != 0.0:
            out += padded[i : i + n] * w if axis == 0 else padded[:, i : i + n] * w
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = float(sigma)
    if s <= 0.15:
        return arr.astype(np.float32, copy=True)
    if s > 8.0 and min(arr.shape[0], arr.shape[1]) >= 256 and arr.shape[0] % 2 == 0 and arr.shape[1] % 2 == 0:
        down = 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
        up = np.repeat(np.repeat(_gaussian_blur(down, s * 0.5), 2, axis=0), 2, axis=1)
        k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        return _convolve_1d_axis(_convolve_1d_axis(up, k, axis=0), k, axis=1)
    k = _gaussian_kernel_1d(s)
    return _convolve_1d_axis(_convolve_1d_axis(arr, k, axis=0), k, axis=1)


def _save_mask_png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape
    data = np.flipud(np.clip(arr, 0.0, 1.0))
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = data
    rgba[..., 1] = data
    rgba[..., 2] = data

    img = bpy.data.images.new(name=f"mask_{path.stem}", width=w, height=h, alpha=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        scene = bpy.context.scene
        prev_fmt = scene.render.image_settings.file_format
        prev_cm = scene.render.image_settings.color_mode
        prev_depth = scene.render.image_settings.color_depth
        prev_vt = scene.view_settings.view_transform
        prev_look = scene.view_settings.look
        try:
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "BW"
            scene.render.image_settings.color_depth = "8"
            scene.view_settings.view_transform = "Raw"
            scene.view_settings.look = "None"
            img.save_render(str(path), scene=scene)
        finally:
            scene.render.image_settings.file_format = prev_fmt
            scene.render.image_settings.color_mode = prev_cm
            scene.render.image_settings.color_depth = prev_depth
            scene.view_settings.view_transform = prev_vt
            scene.view_settings.look = prev_look
    finally:
        bpy.data.images.remove(img)


# ---------------------------------------------------------------------------
# Geometry & binding helpers
# ---------------------------------------------------------------------------


def _build_bvh(verts: np.ndarray, tris: np.ndarray) -> BVHTree:
    return BVHTree.FromPolygons(
        [tuple(float(c) for c in row) for row in verts],
        [tuple(int(i) for i in row) for row in tris],
        all_triangles=True,
    )


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float64)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-9, vn / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0]))


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, np.array([1.0, 0.0, 0.0])
    bp = p - b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-12)
        return a + v * ab, np.array([1.0 - v, v, 0.0])
    cp = p - c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, np.array([0.0, 0.0, 1.0])
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-12)
        return a + w * ac, np.array([1.0 - w, 0.0, w])
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
        return b + w * (c - b), np.array([0.0, 1.0 - w, w])
    denom = 1.0 / max(va + vb + vc, 1e-12)
    v = vb * denom
    w = vc * denom
    return (1.0 - v - w) * a + v * b + w * c, np.array([1.0 - v - w, v, w])


def _bind_to_canonical_triangles(
    points: np.ndarray,
    v_neutral: np.ndarray,
    cand_tris: np.ndarray,
    cand_bvh: BVHTree,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(points)
    tri_verts = np.empty((n, 3), dtype=np.int32)
    bary = np.empty((n, 3), dtype=np.float32)
    local_offset = np.empty((n, 3), dtype=np.float32)
    ref_edge_len = np.empty(n, dtype=np.float32)

    for i in range(n):
        p = points[i]
        _, _, fi, _ = cand_bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
        tv = cand_tris[int(fi if fi is not None else 0)]
        a, b, c = v_neutral[tv[0]], v_neutral[tv[1]], v_neutral[tv[2]]
        q, bw = _closest_point_on_triangle(p, a, b, c)
        e1 = b - a
        e2 = c - a
        el = max(float(np.linalg.norm(e1)), 1e-9)
        T = e1 / el
        n_raw = np.cross(e1, e2)
        N = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
        B = np.cross(N, T)
        diff = p - q
        tri_verts[i] = tv
        bary[i] = bw.astype(np.float32)
        local_offset[i] = (float(np.dot(diff, T)), float(np.dot(diff, B)), float(np.dot(diff, N)))
        ref_edge_len[i] = np.float32(el)
    return tri_verts, bary, local_offset, ref_edge_len


def _evaluate_binding(
    tri_verts: np.ndarray,
    bary: np.ndarray,
    local_offset: np.ndarray,
    ref_edge_len: np.ndarray,
    verts: np.ndarray,
) -> np.ndarray:
    v0, v1, v2 = verts[tri_verts[:, 0]], verts[tri_verts[:, 1]], verts[tri_verts[:, 2]]
    base = bary[:, 0:1] * v0 + bary[:, 1:2] * v1 + bary[:, 2:3] * v2
    e1, e2 = v1 - v0, v2 - v0
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    T = e1 / np.maximum(e1_len, 1e-9)
    n_raw = np.cross(e1, e2)
    N = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
    B = np.cross(N, T)
    scale_ratio = np.clip(e1_len[:, 0] / np.maximum(ref_edge_len, 1e-9), 0.70, 1.35)[:, None]
    offset = (local_offset[:, 0:1] * T + local_offset[:, 1:2] * B + local_offset[:, 2:3] * N) * scale_ratio
    return base + offset


def _import_and_extract_mesh(obj_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"No mesh imported from {obj_path}")
    obj = objs[0]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        verts = np.asarray([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
        faces = np.asarray([[l.vert.index for l in f.loops] for f in bm.faces], dtype=np.int32)
    finally:
        bm.free()
    return verts, faces


def _connected_components(n_verts: int, faces: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split mesh into connected individual hair-strand components."""
    adj: List[List[int]] = [[] for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].extend((ib, ic))
        adj[ib].extend((ia, ic))
        adj[ic].extend((ia, ib))

    comp_id = np.full(n_verts, -1, dtype=np.int32)
    comps_v: List[List[int]] = []
    for start in range(n_verts):
        if comp_id[start] != -1 or not adj[start]:
            continue
        cid = len(comps_v)
        q = deque([start])
        comp_id[start] = cid
        members = []
        while q:
            u = q.popleft()
            members.append(u)
            for nb in adj[u]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    q.append(nb)
        comps_v.append(members)

    comps_f: List[List[int]] = [[] for _ in range(len(comps_v))]
    for fi, tri in enumerate(faces):
        cid = int(comp_id[int(tri[0])])
        if cid >= 0:
            comps_f[cid].append(fi)

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for vlist, flist in zip(comps_v, comps_f):
        if not flist:
            continue
        out.append((np.asarray(vlist, dtype=np.int32), np.asarray(flist, dtype=np.int32)))
    return out


# ---------------------------------------------------------------------------
# UV mask projection helpers (brow-bed shadows & upper lashline tightline)
# ---------------------------------------------------------------------------


def _load_uv_lookup() -> Tuple[np.ndarray, np.ndarray]:
    with np.load(UV_LOOKUP_PATH, allow_pickle=False) as d:
        xyz_lo = np.asarray(d["xyz"], dtype=np.float32)
        valid_lo = np.asarray(d["skin_valid"], dtype=np.float32)
    return xyz_lo, valid_lo


def _project_points_to_face_uv_mask(
    points_cm: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
    *,
    radius_cm: float,
    blur_sigma_lo: float,
    out_size: int = MASK_SIZE,
) -> np.ndarray:
    """Fast splat of 3D facial points onto M_Face UV using nearest UV-grid pixels + Gaussian feather."""
    h, w, _ = xyz_lo.shape
    mask_lo = np.zeros((h, w), dtype=np.float32)
    valid_bool = (valid_lo > 0.5) & (xyz_lo[..., 2] > 5.0) & (xyz_lo[..., 1] > 2.2)

    # Bound search box in 3D for ultra-fast vectorized splat
    p_min = points_cm.min(axis=0) - radius_cm
    p_max = points_cm.max(axis=0) + radius_cm
    cand_bool = (
        valid_bool
        & (xyz_lo[..., 0] >= p_min[0]) & (xyz_lo[..., 0] <= p_max[0])
        & (xyz_lo[..., 1] >= p_min[1]) & (xyz_lo[..., 1] <= p_max[1])
        & (xyz_lo[..., 2] >= p_min[2]) & (xyz_lo[..., 2] <= p_max[2])
    )
    ys, xs = np.nonzero(cand_bool)
    if len(ys) == 0:
        return np.zeros((out_size, out_size), dtype=np.float32)

    cand_xyz = xyz_lo[ys, xs]  # (M, 3)
    # Process in chunks to keep memory tiny
    r2 = float(radius_cm ** 2)
    best_d2 = np.full(len(cand_xyz), 1e9, dtype=np.float32)
    sub_pts = points_cm[:: max(1, len(points_cm) // 1800)].astype(np.float32)
    chunk = 256
    for start in range(0, len(sub_pts), chunk):
        bp = sub_pts[start : start + chunk]
        diff = cand_xyz[:, None, :] - bp[None, :, :]
        d2 = np.sum(diff * diff, axis=2).min(axis=1)
        best_d2 = np.minimum(best_d2, d2)

    val = np.clip(1.0 - np.sqrt(best_d2) / max(radius_cm, 1e-4), 0.0, 1.0)
    mask_lo[ys, xs] = val
    mask_lo = _gaussian_blur(mask_lo, blur_sigma_lo)
    # Upsample 1024 -> 2048 cleanly
    if out_size == 2 * h:
        mask_hi = np.repeat(np.repeat(mask_lo, 2, axis=0), 2, axis=1)
        mask_hi = _gaussian_blur(mask_hi, 1.2)
    else:
        mask_hi = mask_lo
    return np.clip(mask_hi, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Main eyebrow fitting routine
# ---------------------------------------------------------------------------


def _fit_eyebrow_variant(
    variant_name: str,
    folder: str,
    obj_name: str,
    v_neutral: np.ndarray,
    face_tris: np.ndarray,
    face_normals: np.ndarray,
    face_bvh: BVHTree,
    brow_tris: np.ndarray,
    brow_bvh: BVHTree,
    lm_pts: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
    *,
    y_offset_cm: float,
    x_inner_cm: float,
    x_outer_cm: float,
    height_scale: float,
    max_verts_total: int = 9600,
    strand_lift_cm: float = 0.09,
    brow_bed_radius_cm: float = 0.24,
) -> None:
    t0 = time.perf_counter()
    v_raw, f_raw = _import_and_extract_mesh(MH_BROWS_DIR / folder / obj_name)

    # Split into individual connected hair strands
    comps = _connected_components(len(v_raw), f_raw)
    left_comps = []
    right_comps = []
    for vidx, fidx in comps:
        cx = float(v_raw[vidx, 0].mean())
        if cx >= 0.0:
            left_comps.append((cx, vidx, fidx))
        else:
            right_comps.append((cx, vidx, fidx))

    # Deterministic spatial pruning per side so brow stays rich, even, and 60-FPS lightweight
    max_v_side = max_verts_total // 2
    def _prune_side(side_list: List[Tuple[float, np.ndarray, np.ndarray]]) -> List[Tuple[np.ndarray, np.ndarray]]:
        side_list.sort(key=lambda t: t[0])
        total_v = sum(len(t[1]) for t in side_list)
        if total_v <= max_v_side:
            return [(t[1], t[2]) for t in side_list]
        keep_frac = max_v_side / max(total_v, 1)
        n_keep = max(12, int(round(len(side_list) * keep_frac)))
        idxs = np.linspace(0, len(side_list) - 1, n_keep).round().astype(int)
        seen = set()
        kept = []
        for idx in idxs:
            if int(idx) not in seen:
                seen.add(int(idx))
                kept.append((side_list[int(idx)][1], side_list[int(idx)][2]))
        return kept

    pruned_sides = [(1.0, _prune_side(left_comps), lm_pts[22:27]), (-1.0, _prune_side(right_comps), lm_pts[17:22])]

    all_verts_out: List[np.ndarray] = []
    all_faces_out: List[np.ndarray] = []
    v_cursor = 0

    for side_sign, side_comps, side_lm in pruned_sides:
        if not side_comps:
            continue
        # Gather raw side vertex bounds
        raw_side_idx = np.concatenate([c[0] for c in side_comps])
        pts_side = v_raw[raw_side_idx]
        raw_abs_x = np.abs(pts_side[:, 0])
        rx_min, rx_max = float(np.percentile(raw_abs_x, 1)), float(np.percentile(raw_abs_x, 99))
        rx_span = max(rx_max - rx_min, 1e-4)

        # Target ICT supraorbital brow curve (5 landmarks sorted inner -> outer |x|)
        lm_abs_x = np.abs(side_lm[:, 0])
        order = np.argsort(lm_abs_x)
        lm_sorted = side_lm[order]
        lm_x_target = np.linspace(x_inner_cm, x_outer_cm, len(lm_sorted))
        lm_y_curve = lm_sorted[:, 1] + y_offset_cm

        raw_y_mid_curve = []
        sample_ts = np.linspace(0.0, 1.0, 5)
        for st in sample_ts:
            tx = rx_min + st * rx_span
            band = np.abs(raw_abs_x - tx) < (0.14 * rx_span)
            raw_y_mid_curve.append(float(np.median(pts_side[band, 1])) if np.any(band) else float(np.median(pts_side[:, 1])))
        raw_y_mid_arr = np.asarray(raw_y_mid_curve, dtype=np.float64)

        # Scale raw brow vertical thickness from decimeters (~0.12 dm) to cm (~1.2 cm)
        s_y = (10.0 * height_scale)

        for vidx, fidx in side_comps:
            p = v_raw[vidx].copy()
            # Parameter t in [0, 1] from inner brow to outer tail
            t_param = np.clip((np.abs(p[:, 0]) - rx_min) / rx_span, 0.0, 1.0)
            target_ax = np.interp(t_param, sample_ts, lm_x_target)
            target_yc = np.interp(t_param, sample_ts, lm_y_curve)
            raw_yc = np.interp(t_param, sample_ts, raw_y_mid_arr)

            # Initial X, Y mapped cleanly onto ICT brow landmark arch
            px_new = side_sign * target_ax
            py_new = target_yc + (p[:, 1] - raw_yc) * s_y
            # Approximate Z from nearest front skin landmark Z so BVH snaps to forehead front (never inside head)
            pz_approx = np.interp(t_param, sample_ts, lm_sorted[:, 2]) + 1.0

            # Project each vertex onto ICT M_Face front surface along local normal:
            # embed root slightly (-0.015 cm) and lift tip smoothly (+strand_lift_cm)
            n_sv = len(p)
            dist_from_root = np.linalg.norm(p - p[0], axis=1)
            max_d = max(float(dist_from_root.max()), 1e-6)
            t_strand = np.clip(dist_from_root / max_d, 0.0, 1.0)

            p_snapped = np.empty((n_sv, 3), dtype=np.float64)
            # Snap strand root anchor first to keep strand cohesive
            r_loc, r_fn, r_fi, _ = face_bvh.find_nearest(Vector((float(px_new[0]), float(py_new[0]), float(pz_approx[0]))))
            if r_loc is None or r_fi is None:
                continue
            r_q = np.array([float(r_loc.x), float(r_loc.y), float(r_loc.z)])
            r_n = face_normals[face_tris[int(r_fi)]].mean(axis=0)
            r_n /= max(float(np.linalg.norm(r_n)), 1e-9)

            for k in range(n_sv):
                q_loc, q_fn, q_fi, _ = face_bvh.find_nearest(Vector((float(px_new[k]), float(py_new[k]), float(pz_approx[k]))))
                if q_loc is None or q_fi is None:
                    p_snapped[k] = r_q + r_n * 0.05
                    continue
                q = np.array([float(q_loc.x), float(q_loc.y), float(q_loc.z)])
                n_s = face_normals[face_tris[int(q_fi)]].mean(axis=0)
                n_s /= max(float(np.linalg.norm(n_s)), 1e-9)
                # Ensure normal faces outward (+Z on front forehead)
                if n_s[2] < 0.0:
                    n_s = -n_s
                # Slight embed at root -> smooth lift toward tip so strands read full & feathery
                lift = -0.012 + (strand_lift_cm + 0.012) * (t_strand[k] ** 0.78)
                p_snapped[k] = q + n_s * lift

            # Remap local triangle indices
            remap = {int(old): k for k, old in enumerate(vidx.tolist())}
            local_f = np.asarray([[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in f_raw[fidx]], dtype=np.int32)
            all_verts_out.append(p_snapped)
            all_faces_out.append(local_f + v_cursor)
            v_cursor += len(p_snapped)

    verts_fit = np.concatenate(all_verts_out, axis=0)
    faces_fit = np.concatenate(all_faces_out, axis=0)

    # Bind strictly to M_Face supraorbital/forehead triangles so brows follow browInnerUp/OuterUp/Down
    tri_verts, bary, local_offset, ref_edge_len = _bind_to_canonical_triangles(
        verts_fit, v_neutral, brow_tris, brow_bvh
    )
    recon = _evaluate_binding(tri_verts, bary, local_offset, ref_edge_len, v_neutral)
    max_err = float(np.max(np.linalg.norm(recon - verts_fit, axis=1)))
    if max_err > 1e-4:
        raise RuntimeError(f"{variant_name} binding error too high: {max_err:.6e}")

    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_ATT_DIR / f"{variant_name}.npz",
        name=np.array(variant_name),
        part_type=np.array("eyebrows"),
        tri_verts=tri_verts,
        bary=bary,
        local_offset=local_offset,
        ref_edge_len=ref_edge_len,
        faces=faces_fit.astype(np.int32),
    )

    # Rasterize matching soft feathered 2K brow-bed shadow mask onto M_Face UV
    bed_key = variant_name.replace("eyebrow_", "brow_bed_")
    brow_bed = _project_points_to_face_uv_mask(
        verts_fit,
        xyz_lo,
        valid_lo,
        radius_cm=brow_bed_radius_cm,
        blur_sigma_lo=3.8,
        out_size=MASK_SIZE,
    )
    _save_mask_png(OUT_MASKS_DIR / f"{bed_key}.png", brow_bed)

    dt = time.perf_counter() - t0
    print(
        f"  [{variant_name:16s}] V={len(verts_fit):5d} F={len(faces_fit):5d} "
        f"Y=[{verts_fit[:,1].min():.2f},{verts_fit[:,1].max():.2f}] "
        f"|X|=[{np.abs(verts_fit[:,0]).min():.2f},{np.abs(verts_fit[:,0]).max():.2f}] "
        f"err={max_err:.2e}cm bed_max={brow_bed.max():.2f} ({dt:.1f}s)"
    )


def _generate_upper_lashline_mask(
    v_neutral: np.ndarray,
    lash_orig_v: np.ndarray,
    lash_uv: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
) -> None:
    """Project native M_EyeLashes upper-lid root vertices (bands 3-5, high V) onto M_Face UV."""
    pts = v_neutral[lash_orig_v]
    uv = lash_uv
    upper_root = np.zeros(len(pts), dtype=bool)
    for v0, v1 in ((0.516, 0.656), (0.682, 0.822), (0.848, 0.988)):
        # Root edge sits at top of each band (v > v1 - 0.032)
        upper_root |= (uv[:, 1] >= v1 - 0.032) & (uv[:, 1] <= v1 + 0.005)
    root_pts = pts[upper_root]
    tightline = _project_points_to_face_uv_mask(
        root_pts,
        xyz_lo,
        valid_lo,
        radius_cm=0.22,
        blur_sigma_lo=1.5,
        out_size=MASK_SIZE,
    )
    _save_mask_png(OUT_MASKS_DIR / "upper_lashline_face.png", tightline)
    print(f"  saved upper_lashline_face.png (n_roots={len(root_pts)}, max={tightline.max():.2f})")


def main() -> None:
    t_start = time.perf_counter()
    print("=== Blender 5.3 Fuller Lower Eyebrows & Tightline Pipeline ===")
    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float64)
        f_orig = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        lm_idx = np.asarray(d["mask_landmarks_68"], dtype=np.int32)
        lash_orig = np.asarray(d["sub_M_EyeLashes_orig_v"], dtype=np.int32)
        lash_uv = np.asarray(d["sub_M_EyeLashes_uv"], dtype=np.float32)

    face_tris = f_orig[f_faces].astype(np.int32)
    face_normals = _compute_vertex_normals(v_neutral, face_tris)
    face_bvh = _build_bvh(v_neutral, face_tris)

    # Candidate triangles on supraorbital/forehead skin (strictly above upper eyelids)
    tri_cent = v_neutral[face_tris].mean(axis=1)
    brow_tri_mask = (tri_cent[:, 1] > 4.25) & (tri_cent[:, 1] < 8.4) & (tri_cent[:, 2] > 5.8) & (np.abs(tri_cent[:, 0]) < 7.2)
    brow_tris = face_tris[brow_tri_mask]
    brow_bvh = _build_bvh(v_neutral, brow_tris)
    lm_pts = v_neutral[lm_idx]
    xyz_lo, valid_lo = _load_uv_lookup()

    variants = [
        dict(
            variant_name="eyebrow_female",
            folder="mindfront_eyebrows_12",
            obj_name="mind_eyebrows_12.obj",
            y_offset_cm=-0.22,
            x_inner_cm=1.08,
            x_outer_cm=5.62,
            height_scale=1.02,
            max_verts_total=9600,
            strand_lift_cm=0.09,
            brow_bed_radius_cm=0.23,
        ),
        dict(
            variant_name="eyebrow_male",
            folder="mindfront_eyebrows_07",
            obj_name="mind_eyebrows_07.obj",
            y_offset_cm=-0.42,
            x_inner_cm=0.98,
            x_outer_cm=5.72,
            height_scale=1.10,
            max_verts_total=9600,
            strand_lift_cm=0.10,
            brow_bed_radius_cm=0.26,
        ),
        dict(
            variant_name="eyebrow_child",
            folder="mindfront_eyebrows_03",
            obj_name="mind_eyebrows_03.obj",
            y_offset_cm=-0.30,
            x_inner_cm=1.15,
            x_outer_cm=5.38,
            height_scale=0.96,
            max_verts_total=8400,
            strand_lift_cm=0.08,
            brow_bed_radius_cm=0.21,
        ),
        dict(
            variant_name="eyebrow_elderly",
            folder="mindfront_eyebrows_13",
            obj_name="mind_eyebrows_13.obj",
            y_offset_cm=-0.34,
            x_inner_cm=1.12,
            x_outer_cm=5.55,
            height_scale=0.98,
            max_verts_total=6400,
            strand_lift_cm=0.09,
            brow_bed_radius_cm=0.22,
        ),
    ]

    for cfg in variants:
        _fit_eyebrow_variant(
            v_neutral=v_neutral,
            face_tris=face_tris,
            face_normals=face_normals,
            face_bvh=face_bvh,
            brow_tris=brow_tris,
            brow_bvh=brow_bvh,
            lm_pts=lm_pts,
            xyz_lo=xyz_lo,
            valid_lo=valid_lo,
            **cfg,
        )

    _generate_upper_lashline_mask(v_neutral, lash_orig, lash_uv, xyz_lo, valid_lo)
    print(f"Done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
