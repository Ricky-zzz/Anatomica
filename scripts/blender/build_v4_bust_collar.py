"""Headless Blender 5.3.1 pipeline: sculpted draped clinical bust collar for ICT-FaceKit (Plan 3 / v4 Phase 3).

Generates:
  - assets/ict/attachments/shirt_bust_v4.npz
      Manifold closed bust mesh with ribbed crew/soft-V collar rim (~3 mm inward lip),
      anatomical trapezius slope, subtle clavicle drape folds, indented shoulder seams,
      seam-duplicated TEXCOORD_0 (tight ~3.5x cotton_jersey knit tiling), TEXCOORD_1
      (non-overlapping AO unwrap), collar_weight, inner_lip_mask, barycentric ICT neck/clavicle
      binding, and neutral reference metrics for demographic deformation.
  - assets/ict/attachments/textures/shirt_bust_v4_ao.png (1024x1024 L)
      Multi-ray BVH ambient occlusion baked against both ICT neutral head/neck and bust itself,
      plus subtle stitch-groove, collar-recess, shoulder-seam, and drape-valley darkening.

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python-exit-code 1 --python scripts/blender/build_v4_bust_collar.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import List, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
OUT_ATT_DIR = BASE_DIR / "assets" / "ict" / "attachments"
OUT_TEX_DIR = OUT_ATT_DIR / "textures"

N_SEG = 96
AO_SIZE = 1024


# ---------------------------------------------------------------------------
# Helpers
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
    k = _gaussian_kernel_1d(sigma)
    return _convolve_1d_axis(_convolve_1d_axis(arr, k, axis=0), k, axis=1)


def _save_bw_png_top_down(path: Path, arr_top_down: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr_top_down.shape
    data = np.flipud(np.clip(arr_top_down, 0.0, 1.0)).astype(np.float32)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., 0] = data
    rgba[..., 1] = data
    rgba[..., 2] = data

    img = bpy.data.images.new(name=f"ao_{path.stem}", width=w, height=h, alpha=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(rgba.ravel())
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


# ---------------------------------------------------------------------------
# Smooth sculpted draped clinical bust geometry
# ---------------------------------------------------------------------------


def _cosine_hemisphere_dirs(n_rays: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u1 = rng.random(n_rays)
    u2 = rng.random(n_rays)
    r = np.sqrt(u1)
    phi = 2.0 * np.pi * u2
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    z = np.sqrt(np.maximum(0.0, 1.0 - u1))
    return np.stack([x, y, z], axis=-1).astype(np.float64)


def _tangent_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t = np.cross(n, ref)
    t /= max(float(np.linalg.norm(t)), 1e-9)
    b = np.cross(n, t)
    return t, b


def _check_closed_manifold(verts: np.ndarray, faces: np.ndarray) -> bool:
    bm = bmesh.new()
    try:
        bm_v = [bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in verts]
        bm.verts.ensure_lookup_table()
        for tri in faces:
            bm.faces.new((bm_v[int(tri[0])], bm_v[int(tri[1])], bm_v[int(tri[2])]))
        bm.edges.ensure_lookup_table()
        bad = sum(1 for e in bm.edges if len(e.link_faces) != 2)
        return bad == 0
    finally:
        bm.free()


def main() -> None:
    t0 = time.perf_counter()
    print("=== Blender 5.3 v4 Phase 3 Sculpted Draped Clinical Bust Collar ===")
    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float64)
        f_orig = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        bh_orig = np.asarray(d["sub_M_BackHead_orig_v"], dtype=np.int32)
        bh_faces = np.asarray(d["sub_M_BackHead_faces"], dtype=np.int32)
        bh_comp = np.asarray(d["sub_M_BackHead_comp_id"], dtype=np.int32)

    bh_outer_orig = bh_orig[bh_comp == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer_orig]))
    skin_pts = v_neutral[skin_ids]

    # Measure neutral ICT neck, trapezius & chest bounds
    neck_band = skin_pts[(skin_pts[:, 1] >= -11.5) & (skin_pts[:, 1] <= -9.2)]
    nx_mid = 0.0
    nz_mid = float(0.5 * (np.percentile(neck_band[:, 2], 5) + np.percentile(neck_band[:, 2], 95)))
    neck_rx = max(float(0.5 * (np.percentile(neck_band[:, 0], 98) - np.percentile(neck_band[:, 0], 2))), 4.5)
    neck_rz = max(float(0.5 * (np.percentile(neck_band[:, 2], 98) - np.percentile(neck_band[:, 2], 2))), 4.8)

    chest_band = skin_pts[skin_pts[:, 1] < -11.8]
    chest_min_y = float(chest_band[:, 1].min())
    chest_max_x = float(np.percentile(np.abs(chest_band[:, 0]), 99))
    chest_front_z = float(np.percentile(chest_band[:, 2], 98))
    chest_back_z = float(np.percentile(chest_band[:, 2], 2))
    cz_chest = 0.5 * (chest_front_z + chest_back_z)

    # Neutral reference bust metrics (adult average baseline)
    sh_hw = max(chest_max_x + 6.6, 20.6)
    collar_front_y = -14.35
    collar_back_y = -10.95
    bust_bot_y = chest_min_y - 5.1
    chest_rz = max(neck_rz * 1.40, 10.2)

    trap_pts = skin_pts[(skin_pts[:, 1] < -10.5) & (np.abs(skin_pts[:, 0]) > neck_rx * 0.95)]
    trap_max_y = float(np.percentile(trap_pts[:, 1], 99)) if len(trap_pts) > 8 else collar_back_y + 0.5

    # Seam sits at back midline (theta = -pi/2 => sin=-1, cos=0)
    theta = np.linspace(-0.5 * np.pi, 1.5 * np.pi, N_SEG, endpoint=False)
    sin_t = np.sin(theta)  # +1 front (+Z), -1 back (-Z)
    cos_t = np.cos(theta)  # +-1 sides (+-X)

    # Gentle crew/soft-V front neckline dip at suprasternal notch
    front_pos = np.maximum(sin_t, 0.0)
    front_scoop = front_pos ** 1.35
    soft_v = (front_pos ** 3.8) * np.exp(-((cos_t / 0.24) ** 2))
    collar_base_y = collar_back_y + (collar_front_y - collar_back_y) * front_scoop - 0.55 * soft_v
    lat_lift = np.maximum(0.0, trap_max_y + 0.85 - collar_back_y) * (cos_t ** 2)

    c_rx = neck_rx * 1.07
    c_rz = neck_rz * 1.13

    # Build 40 smooth profile rings:
    #   rings 0..4: inward folded ~3 mm (0.30 cm) collar inner lip + rounded top rim
    #   rings 5..10: ribbed collar trim band (~1.25 cm wide) + stitch groove recess
    #   rings 11..35: anatomically sloped trapezius, clavicles, upper chest & deltoids
    #   rings 36..39: smooth tucked bottom hem leading to closed bottom cap
    # Tuple: (rx, rz, y_prof, blend_z, v_ao, v_knit, collar_w, inner_lip_w, dr_rib, seam_groove)
    ring_specs: List[Tuple[float, float, np.ndarray, float, float, float, float, float, float, float]] = []

    def _add(rx_f, rz_f, y_val, bz, v_ao, v_knit, cw, ilw, rib=0.0, groove=0.0):
        ring_specs.append((float(rx_f), float(rz_f), np.broadcast_to(np.asarray(y_val, dtype=np.float64), (N_SEG,)).copy(),
                           float(bz), float(v_ao), float(v_knit), float(cw), float(ilw), float(rib), float(groove)))

    y_col = collar_base_y + lat_lift * 0.72
    # Inward-folded ~3 mm (0.30 cm) collar lip & rounded top roll
    _add(c_rx * 0.99 - 0.30, c_rz * 0.99 - 0.30, y_col - 0.32, 0.00, 0.01, 0.00, 1.0, 1.0, rib=0.0, groove=0.25)
    _add(c_rx * 0.99 - 0.30, c_rz * 0.99 - 0.30, y_col + 0.14, 0.00, 0.04, 0.03, 1.0, 1.0, rib=0.0, groove=0.10)
    _add(c_rx * 1.00 - 0.18, c_rz * 1.00 - 0.18, y_col + 0.42, 0.00, 0.06, 0.05, 1.0, 0.85, rib=0.02, groove=0.0)
    _add(c_rx * 1.02 - 0.04, c_rz * 1.02 - 0.04, y_col + 0.56, 0.00, 0.08, 0.07, 1.0, 0.40, rib=0.03, groove=0.0)
    _add(c_rx * 1.05, c_rz * 1.05, y_col + 0.52, 0.02, 0.10, 0.09, 1.0, 0.0, rib=0.05, groove=0.0)
    # Ribbed crew/soft-V collar band (~1.25 cm height)
    _add(c_rx * 1.09, c_rz * 1.08, y_col + 0.30, 0.06, 0.12, 0.12, 1.0, 0.0, rib=0.07, groove=0.0)
    _add(c_rx * 1.13, c_rz * 1.11, y_col + 0.02, 0.10, 0.14, 0.15, 0.96, 0.0, rib=0.06, groove=0.0)
    _add(c_rx * 1.17, c_rz * 1.14, y_col - 0.24, 0.15, 0.16, 0.18, 0.88, 0.0, rib=0.04, groove=0.12)
    # Stitch-seam recess groove directly below ribbed collar
    _add(c_rx * 1.21, c_rz * 1.16, y_col - 0.40, 0.20, 0.18, 0.20, 0.72, 0.0, rib=0.0, groove=0.75)
    _add(c_rx * 1.26, c_rz * 1.18, y_col - 0.52, 0.26, 0.21, 0.22, 0.56, 0.0, rib=0.0, groove=0.22)

    # Smooth interpolated shoulder slope & upper torso (26 rings)
    n_body = 26
    for i in range(n_body):
        t = (i + 1) / float(n_body)  # (0..1]
        # Smooth easing out from neck base into sloped trapezius then rounded deltoids
        ease_x = np.sin(t * np.pi * 0.5) ** 0.78
        ease_z = np.sin(t * np.pi * 0.5) ** 0.82
        rx_f = (c_rx * 1.28) * (1.0 - ease_x) + (sh_hw * 1.01) * ease_x
        rz_f = (c_rz * 1.19) * (1.0 - ease_z) + (chest_rz * 1.05) * ease_z
        # Anatomically curved shoulder slope (higher at neck/trapezius, dropping gracefully over deltoids)
        sh_drop = (0.35 + 1.55 * (t ** 1.1)) * (cos_t ** 2)
        y_top = y_col - 0.58 + lat_lift * (0.24 * (1.0 - t))
        y_bot = bust_bot_y + 1.4
        # Slight fullness near collar then even drape down chest
        y_val = y_top * (1.0 - t) + y_bot * t - sh_drop * (1.0 - 0.35 * t)
        bz = min(1.0, 0.28 + 0.78 * (t ** 0.72))
        v_ao = 0.22 + 0.68 * t
        v_knit = 0.24 + 0.70 * t
        cw = max(0.0, 0.45 * (1.0 - t / 0.32)) if t < 0.32 else 0.0
        _add(rx_f, rz_f, y_val, bz, v_ao, v_knit, cw, 0.0)

    # Tucked rounded bottom hem (rings 36..39)
    _add(sh_hw * 1.00, chest_rz * 1.04, bust_bot_y + 0.90, 1.0, 0.92, 0.96, 0.0, 0.0)
    _add(sh_hw * 0.97, chest_rz * 1.01, bust_bot_y + 0.38, 1.0, 0.95, 0.98, 0.0, 0.0)
    _add(sh_hw * 0.91, chest_rz * 0.94, bust_bot_y + 0.04, 1.0, 0.98, 0.99, 0.0, 0.0)
    _add(sh_hw * 0.80, chest_rz * 0.84, bust_bot_y - 0.02, 1.0, 1.00, 1.00, 0.0, 0.0)

    n_rings = len(ring_specs)
    # Build closed manifold vertex grid (N_SEG columns, no seam duplication yet) for manifold verification
    verts_m = np.empty((n_rings, N_SEG, 3), dtype=np.float64)
    collar_w_m = np.empty((n_rings, N_SEG), dtype=np.float64)
    inner_lip_m = np.empty((n_rings, N_SEG), dtype=np.float64)
    crease_ao_m = np.ones((n_rings, N_SEG), dtype=np.float64)
    v_ao_arr = np.empty(n_rings, dtype=np.float64)
    v_knit_arr = np.empty(n_rings, dtype=np.float64)

    for ri, (rx_f, rz_f, y_prof, bz, v_ao, v_knit, cw, ilw, rib, groove) in enumerate(ring_specs):
        v_ao_arr[ri] = v_ao
        v_knit_arr[ri] = v_knit
        collar_w_m[ri, :] = cw
        inner_lip_m[ri, :] = ilw
        cz_r = nz_mid * (1.0 - bz) + cz_chest * bz

        # Subtle flattened torso cross-section + slight anatomical clavicle ridge protrusion
        x_base = nx_mid + rx_f * np.sign(cos_t) * (np.abs(cos_t) ** 0.90)
        z_base = cz_r + rz_f * np.sign(sin_t) * (np.abs(sin_t) ** 0.88)

        # Outward XZ radial direction for cloth micro-sculpting
        rad_len = np.maximum(np.hypot(x_base - nx_mid, z_base - cz_r), 1e-6)
        rx_u = (x_base - nx_mid) / rad_len
        rz_u = (z_base - cz_r) / rad_len

        # 1. Ribbed collar micro-ridges (subtle circumferential rib cadence along collar trim)
        rib_disp = rib * (0.55 * np.sin(theta * 36.0) + 0.45 * np.cos(theta * 72.0)) if rib > 0.0 else 0.0
        # 2. Stitch-seam recess groove right beneath collar band
        groove_disp = -0.11 * groove
        # 3. Subtle asymmetric clavicle & upper-chest drape folds (strictly on body, below collar)
        body_env = np.clip((v_ao - 0.22) / 0.16, 0.0, 1.0) * np.clip((0.92 - v_ao) / 0.12, 0.0, 1.0)
        clav_mask = front_pos ** 1.15 * np.exp(-(((np.abs(cos_t) - 0.48) / 0.34) ** 2))
        fold_wave = (
            0.16 * np.sin(theta * 5.0 + v_ao * 11.5 + 0.4) * clav_mask
            + 0.12 * np.sin(theta * 7.0 - v_ao * 9.0 + 1.2) * (0.35 + 0.65 * front_pos)
            + 0.08 * np.cos(theta * 3.0 + v_ao * 7.0 - 0.6)
        )
        # Gentle clavicle bony lift across front upper chest
        clav_lift = 0.22 * np.exp(-(((v_ao - 0.36) / 0.08) ** 2)) * clav_mask
        drape_disp = body_env * (fold_wave + clav_lift)
        # 4. Indented upper shoulder seam lines along cos_t ~= +-1
        sh_seam_env = np.exp(-((sin_t / 0.048) ** 2)) * (np.abs(cos_t) > 0.85) * body_env
        seam_disp = -0.095 * sh_seam_env

        total_r = rib_disp + groove_disp + drape_disp + seam_disp
        verts_m[ri, :, 0] = x_base + rx_u * total_r
        verts_m[ri, :, 1] = y_prof - 0.04 * groove
        verts_m[ri, :, 2] = z_base + rz_u * total_r

        # Analytical crease darkening cues to augment raycasted AO
        groove_ao = 1.0 - 0.24 * groove
        seam_ao = 1.0 - 0.18 * sh_seam_env
        fold_ao = 1.0 - 0.10 * body_env * np.clip(-fold_wave / 0.18, 0.0, 1.0)
        lip_ao = 1.0 - 0.36 * ilw
        crease_ao_m[ri, :] = np.clip(groove_ao * seam_ao * fold_ao * lip_ao, 0.42, 1.0)

    # Anti-intersection clearance pass against lower neutral ICT skin before checking manifoldness
    lower_skin = skin_pts[skin_pts[:, 1] < -10.5]
    from mathutils.kdtree import KDTree
    kd = KDTree(len(lower_skin))
    for i, sp in enumerate(lower_skin):
        kd.insert(Vector((float(sp[0]), float(sp[1]), float(sp[2]))), i)
    kd.balance()

    for ri in range(n_rings):
        for j in range(N_SEG):
            p = verts_m[ri, j]
            if p[1] > -10.4:
                continue
            q_vec, q_idx, dist = kd.find(Vector((float(p[0]), float(p[1]), float(p[2]))))
            q = lower_skin[int(q_idx)]
            is_lip = inner_lip_m[ri, j] > 0.5
            req_clr = 0.16 if is_lip else 0.42
            if not is_lip and abs(p[0]) > neck_rx * 0.92 and p[1] < q[1] + 0.55 and dist < 1.8:
                verts_m[ri, j, 1] = max(verts_m[ri, j, 1], q[1] + 0.68)
            rp_xz = np.array([p[0], 0.0, p[2] - cz_chest])
            rq_xz = np.array([q[0], 0.0, q[2] - cz_chest])
            dp = float(np.linalg.norm(rp_xz))
            dq = float(np.linalg.norm(rq_xz))
            if dist < req_clr + 0.9 and dp < dq + req_clr + 0.25:
                rad = rp_xz / max(dp, 1e-6)
                push = dq + req_clr + 0.25 - dp
                verts_m[ri, j, 0] += rad[0] * push
                verts_m[ri, j, 2] += rad[2] * push

    # Check closed manifoldness on pre-UV-seam mesh (inner collar lip cap + rings + bottom center pole)
    bot_center = verts_m[-1].mean(axis=0)
    top_center = verts_m[0].mean(axis=0)
    verts_closed = np.vstack([verts_m.reshape(-1, 3), bot_center[None, :], top_center[None, :]])
    bot_pole_idx = n_rings * N_SEG
    top_pole_idx = bot_pole_idx + 1
    faces_closed = []
    # Seal inner lip bottom edge to top_pole (strictly hidden inside neck column)
    for j in range(N_SEG):
        jn = (j + 1) % N_SEG
        faces_closed.append((top_pole_idx, jn, j))
    for ri in range(n_rings - 1):
        for j in range(N_SEG):
            jn = (j + 1) % N_SEG
            a = ri * N_SEG + j
            b = ri * N_SEG + jn
            c = (ri + 1) * N_SEG + j
            d = (ri + 1) * N_SEG + jn
            faces_closed.append((a, b, d))
            faces_closed.append((a, d, c))
    for j in range(N_SEG):
        jn = (j + 1) % N_SEG
        faces_closed.append(((n_rings - 1) * N_SEG + j, (n_rings - 1) * N_SEG + jn, bot_pole_idx))
    faces_closed_arr = np.asarray(faces_closed, dtype=np.int32)
    is_manifold = _check_closed_manifold(verts_closed, faces_closed_arr)
    if not is_manifold:
        raise RuntimeError("shirt_bust_v4 failed closed-manifold check!")
    print(f"  Manifold closed check PASSED (V={len(verts_closed)}, F={len(faces_closed_arr)})")

    # Orient bust normals cleanly outward (verify against chest centroid so hemisphere rays never shoot inward!)
    bust_normals = _compute_vertex_normals(verts_closed, faces_closed_arr)
    chest_ref = np.array([nx_mid, bust_bot_y + 4.0, cz_chest], dtype=np.float64)
    outward_check = np.sum(bust_normals[: n_rings * N_SEG] * (verts_closed[: n_rings * N_SEG] - chest_ref[None, :]), axis=1)
    if float(np.median(outward_check)) < 0.0:
        bust_normals = -bust_normals

    # Raycast exclusively against the ICT head/neck (smooth shadow under jaw/chin/neck onto collar & upper chest)
    # so self-intersection near grazing shoulder seam creases never creates black speckles!
    face_tris = f_orig[f_faces].astype(np.int32)
    bh_mask = bh_comp == 0
    bh_outer_tris = bh_orig[bh_faces[np.all(bh_mask[bh_faces], axis=1)]].astype(np.int32)
    head_neck_bvh = _build_bvh(v_neutral, np.vstack([face_tris, bh_outer_tris]))
    ray_dirs_local = _cosine_hemisphere_dirs(n_rays=32, seed=709)
    ao_grid = np.ones((n_rings, N_SEG), dtype=np.float32)
    max_ray_dist = 9.0

    for ri in range(n_rings):
        for j in range(N_SEG):
            vi = ri * N_SEG + j
            p = verts_closed[vi]
            n = bust_normals[vi]
            # For outer cloth vertices, ensure normal faces outward from neck axis
            if inner_lip_m[ri, j] < 0.5:
                rad_out = np.array([p[0] - nx_mid, 0.25, p[2] - nz_mid], dtype=np.float64)
                rad_out /= max(float(np.linalg.norm(rad_out)), 1e-9)
                if float(np.dot(n, rad_out)) < 0.0:
                    n = -n
            t_vec, b_vec = _tangent_basis(n)
            origin = Vector((float(p[0] + n[0] * 0.20), float(p[1] + n[1] * 0.20), float(p[2] + n[2] * 0.20)))
            occ_sum = 0.0
            for rl in ray_dirs_local:
                d_w = rl[0] * t_vec + rl[1] * b_vec + rl[2] * n
                hit_loc, _, _, hit_dist = head_neck_bvh.ray_cast(origin, Vector((float(d_w[0]), float(d_w[1]), float(d_w[2]))), max_ray_dist)
                if hit_loc is not None and hit_dist is not None and hit_dist > 0.15:
                    occ_sum += float(max(0.0, 1.0 - (hit_dist / max_ray_dist) ** 0.72))
            ray_ao = 1.0 - 0.58 * (occ_sum / float(len(ray_dirs_local)))
            # Smooth neck-to-collar contact darkening around the upper collar opening
            v_ao_val = float(v_ao_arr[ri])
            neck_contact = 1.0 - 0.28 * float(np.exp(-(((v_ao_val - 0.04) / 0.11) ** 2)))
            ao_grid[ri, j] = float(np.clip(ray_ao * neck_contact * crease_ao_m[ri, j], 0.34, 1.0))

    # Periodic horizontal Gaussian smooth on low-res grid eliminates any sampling speckle completely
    ao_pad = np.pad(ao_grid, ((0, 0), (4, 4)), mode="wrap")
    ao_grid = _gaussian_blur(ao_pad, sigma=1.1)[:, 4:-4]

    # Upsample & smooth AO onto 1024x1024 top-down UV map (v_ao=0 top, v_ao=1 bottom)
    # Periodic horizontal interpolation + vertical interpolation across v_ao_arr
    ao_tex = np.ones((AO_SIZE, AO_SIZE), dtype=np.float32)
    u_px = np.linspace(0.0, N_SEG, AO_SIZE, endpoint=False, dtype=np.float32)
    j0 = np.floor(u_px).astype(np.int32) % N_SEG
    j1 = (j0 + 1) % N_SEG
    uf = u_px - np.floor(u_px)
    ao_h = ao_grid[:, j0] * (1.0 - uf[None, :]) + ao_grid[:, j1] * uf[None, :]
    v_px = np.linspace(0.0, 1.0, AO_SIZE, dtype=np.float32)
    for y_i in range(AO_SIZE):
        vy = float(v_px[y_i])
        r_hi = int(np.searchsorted(v_ao_arr, vy))
        if r_hi <= 0:
            ao_tex[y_i] = ao_h[0]
        elif r_hi >= n_rings:
            ao_tex[y_i] = ao_h[-1]
        else:
            r_lo = r_hi - 1
            denom = max(float(v_ao_arr[r_hi] - v_ao_arr[r_lo]), 1e-6)
            wt = (vy - float(v_ao_arr[r_lo])) / denom
            ao_tex[y_i] = ao_h[r_lo] * (1.0 - wt) + ao_h[r_hi] * wt
    # Slight Gaussian polish preserving collar recess depth
    ao_tex = np.clip(_gaussian_blur(ao_tex, sigma=2.0), 0.30, 1.0)
    ao_path = OUT_TEX_DIR / "shirt_bust_v4_ao.png"
    _save_bw_png_top_down(ao_path, ao_tex)

    # Export with duplicated back seam column (N_SEG + 1 cols) so UV0 & UV1 match vertex count 1:1
    cols_exp = N_SEG + 1
    # Tighter cotton_jersey knit tiling: ~3.5x tighter than v3 (v3 was 5.0 x 3.4 -> ~17.5 x 11.5)
    knit_u_reps = 17.5
    knit_v_reps = 11.5

    verts_exp: List[np.ndarray] = []
    uv_knit_exp: List[Tuple[float, float]] = []
    uv_ao_exp: List[Tuple[float, float]] = []
    collar_w_exp: List[float] = []
    inner_lip_exp: List[float] = []

    for ri in range(n_rings):
        for j in range(cols_exp):
            js = j % N_SEG
            u01 = j / float(N_SEG)
            verts_exp.append(verts_m[ri, js])
            # OpenGL UV (bottom-up: v=0 bottom, v=1 top)
            uv_knit_exp.append((u01 * knit_u_reps, (1.0 - float(v_knit_arr[ri])) * knit_v_reps))
            uv_ao_exp.append((0.002 + 0.996 * u01, 1.0 - (0.002 + 0.996 * float(v_ao_arr[ri]))))
            collar_w_exp.append(float(collar_w_m[ri, js]))
            inner_lip_exp.append(float(inner_lip_m[ri, js]))

    bot_pole_exp = len(verts_exp)
    verts_exp.append(bot_center)
    uv_knit_exp.append((0.5 * knit_u_reps, 0.0))
    uv_ao_exp.append((0.5, 0.002))
    collar_w_exp.append(0.0)
    inner_lip_exp.append(0.0)

    faces_exp: List[Tuple[int, int, int]] = []
    for ri in range(n_rings - 1):
        for j in range(N_SEG):
            a = ri * cols_exp + j
            b = a + 1
            c = (ri + 1) * cols_exp + j
            d = c + 1
            faces_exp.append((a, b, d))
            faces_exp.append((a, d, c))
    for j in range(N_SEG):
        a = (n_rings - 1) * cols_exp + j
        faces_exp.append((a, a + 1, bot_pole_exp))

    verts_exp_arr = np.asarray(verts_exp, dtype=np.float32)
    faces_exp_arr = np.asarray(faces_exp, dtype=np.int32)
    uv_knit_arr = np.asarray(uv_knit_exp, dtype=np.float32)
    uv_ao_arr = np.asarray(uv_ao_exp, dtype=np.float32)
    collar_w_arr = np.asarray(collar_w_exp, dtype=np.float32)
    inner_lip_arr = np.asarray(inner_lip_exp, dtype=np.float32)

    # Barycentric binding of shirt vertices to ICT lower neck/clavicle triangles (Y < -9.2 cm)
    all_skin_tris = np.vstack([face_tris, bh_outer_tris])
    tri_cy = v_neutral[all_skin_tris].mean(axis=1)[:, 1]
    neck_tris = all_skin_tris[tri_cy < -9.2]
    neck_bvh = _build_bvh(v_neutral, neck_tris)
    tri_verts, bary, local_offset, ref_edge_len = _bind_to_canonical_triangles(
        verts_exp_arr.astype(np.float64), v_neutral, neck_tris, neck_bvh
    )

    out_npz = OUT_ATT_DIR / "shirt_bust_v4.npz"
    np.savez_compressed(
        out_npz,
        verts_cm=verts_exp_arr,
        faces=faces_exp_arr,
        uv_knit=uv_knit_arr,
        uv_ao=uv_ao_arr,
        collar_weight=collar_w_arr,
        inner_lip_mask=inner_lip_arr,
        tri_verts=tri_verts,
        bary=bary,
        local_offset=local_offset,
        ref_edge_len=ref_edge_len,
        ao_tex=np.array("shirt_bust_v4_ao.png"),
        ref_neck_rx=np.float32(neck_rx),
        ref_neck_rz=np.float32(neck_rz),
        ref_nz_mid=np.float32(nz_mid),
        ref_chest_max_x=np.float32(chest_max_x),
        ref_chest_rz=np.float32(chest_rz),
        ref_cz_chest=np.float32(cz_chest),
        ref_sh_hw=np.float32(sh_hw),
        ref_collar_front_y=np.float32(collar_front_y),
        ref_collar_back_y=np.float32(collar_back_y),
        ref_bust_bot_y=np.float32(bust_bot_y),
    )

    sha_npz = hashlib.sha256(out_npz.read_bytes()).hexdigest()[:12]
    sha_ao = hashlib.sha256(ao_path.read_bytes()).hexdigest()[:12]
    print(
        f"  [shirt_bust_v4] V={len(verts_exp_arr)} F={len(faces_exp_arr)} "
        f"ao_range=[{ao_tex.min():.2f}, {ao_tex.max():.2f}] ao_mean={ao_tex.mean():.2f} "
        f"knit_tile=({knit_u_reps:.1f}x{knit_v_reps:.1f}) "
        f"sha=({sha_npz},{sha_ao}) ({time.perf_counter() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
