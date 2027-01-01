"""Headless Blender 5.3.1 pipeline: layered feathered-alpha eyebrow cards for ICT-FaceKit (Plan 3 / v4 Phase 3).

Replaces sparse untextured 3D triangle eyebrows with smooth double-layer anatomically contoured
brow ribbons hugging ICT-FaceKit's supraorbital brow ridge + directional 1024x512 RGBA hair-strand
diffuse & OpenGL tangent normal maps:
  - assets/ict/attachments/eyebrow_{female,male,child,elderly}.npz
  - assets/ict/attachments/textures/eyebrow_{female,male,child,elderly}_{diffuse,normal}.png
  - assets/ict/skin/masks/brow_bed_{female,male,child,elderly}.png (regenerated 2048x2048 L, cheek_ref clean)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python-exit-code 1 --python scripts/blender/upgrade_v4_eyebrows.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Dict, List, Tuple

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
UV_LOOKUP_PATH = BASE_DIR / "assets" / "ict" / "skin" / "uv_pos_lookup.npz"
CHEEK_REF_PATH = BASE_DIR / "assets" / "ict" / "skin" / "masks" / "cheek_ref.png"

OUT_ATT_DIR = BASE_DIR / "assets" / "ict" / "attachments"
OUT_TEX_DIR = OUT_ATT_DIR / "textures"
OUT_MASKS_DIR = BASE_DIR / "assets" / "ict" / "skin" / "masks"

TEX_W = 1024
TEX_H = 512
MASK_SIZE = 2048
GRID_COLS = 52
GRID_ROWS = 22


# ---------------------------------------------------------------------------
# Image save / filter helpers (Blender-native, zero PIL dependency)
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


def _save_image_png(path: Path, pixels_bottom_up: np.ndarray, color_mode: str = "RGBA") -> None:
    """Save a linear [0..1] bottom-up numpy image array using Blender's raw PNG writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = pixels_bottom_up.shape[:2]
    has_alpha = color_mode == "RGBA"
    if pixels_bottom_up.ndim == 2:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., 0] = np.clip(pixels_bottom_up, 0.0, 1.0)
        rgba[..., 1] = rgba[..., 0]
        rgba[..., 2] = rgba[..., 0]
    elif pixels_bottom_up.shape[2] == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = np.clip(pixels_bottom_up, 0.0, 1.0)
    else:
        rgba = np.clip(pixels_bottom_up, 0.0, 1.0).astype(np.float32)

    img = bpy.data.images.new(name=f"v4_{path.stem}", width=w, height=h, alpha=has_alpha)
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
            scene.render.image_settings.color_mode = color_mode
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


def _load_gray_top_down(path: Path, size: int) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape(h, w, 4)[..., 0]
        # Convert bottom-up -> top-down to match uv_pos_lookup.npz
        arr = np.flipud(arr)
        if arr.shape != (size, size):
            # Nearest/simple stride resize if needed
            ys = np.linspace(0, h - 1, size).astype(np.int32)
            xs = np.linspace(0, w - 1, size).astype(np.int32)
            arr = arr[np.ix_(ys, xs)]
        return arr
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


# ---------------------------------------------------------------------------
# Procedural directional 1024x512 eyebrow hair-strand RGBA + Normal generator
# ---------------------------------------------------------------------------


def _draw_hair_strand(
    alpha_buf: np.ndarray,
    luma_buf: np.ndarray,
    height_buf: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    thickness_root: float,
    thickness_tip: float,
    opacity: float,
    luma_root: float,
    luma_tip: float,
    y_min_px: int,
    y_max_px: int,
    w: int,
    steps: int = 76,
) -> None:
    """Stamp a smooth continuous tapered quadratic-Bezier hair strand into bottom-up buffers."""
    ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    omt = 1.0 - ts
    xs = omt * omt * p0[0] + 2.0 * omt * ts * p1[0] + ts * ts * p2[0]
    ys = omt * omt * p0[1] + 2.0 * omt * ts * p1[1] + ts * ts * p2[1]

    for k in range(steps):
        tk = float(ts[k])
        cx = float(xs[k])
        cy = float(ys[k])
        # Soft root fade-in & fine needle taper at tip
        rad = thickness_root * (1.0 - tk) + thickness_tip * tk
        if rad < 0.35:
            rad = 0.35
        root_env = min(1.0, tk / 0.14)
        tip_env = max(0.0, 1.0 - tk ** 2.4)
        op_k = opacity * (0.28 + 0.72 * root_env) * (0.15 + 0.85 * tip_env)
        lum_k = luma_root * (1.0 - tk) + luma_tip * tk

        x0 = max(0, int(np.floor(cx - rad - 1.5)))
        x1 = min(w - 1, int(np.ceil(cx + rad + 1.5)))
        y0 = max(y_min_px, int(np.floor(cy - rad - 1.5)))
        y1 = min(y_max_px, int(np.ceil(cy + rad + 1.5)))
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
        dist = np.hypot(xx - cx, yy - cy)
        prof = np.clip(1.0 - dist / max(rad + 0.8, 1e-4), 0.0, 1.0)
        cov = prof * prof * (3.0 - 2.0 * prof)
        a_stamp = cov * op_k
        h_stamp = cov * (0.45 + 0.55 * op_k)

        sub_a = alpha_buf[y0 : y1 + 1, x0 : x1 + 1]
        sub_l = luma_buf[y0 : y1 + 1, x0 : x1 + 1]
        sub_h = height_buf[y0 : y1 + 1, x0 : x1 + 1]

        # Over blending favoring crisp top strands with natural layered depth
        better = a_stamp > sub_a * 0.65
        new_a = 1.0 - (1.0 - sub_a) * (1.0 - a_stamp)
        sub_l[:] = np.where(better, sub_l * (1.0 - a_stamp * 0.78) + lum_k * (a_stamp * 0.78), sub_l)
        sub_a[:] = np.clip(new_a, 0.0, 1.0)
        sub_h[:] = np.maximum(sub_h, h_stamp)


def _generate_eyebrow_textures(
    variant_name: str,
    seed: int,
    *,
    strand_count_base: int,
    strand_count_top: int,
    thickness_scale: float,
    tail_density: float,
    base_bed_alpha: float,
    stray_hairs: int,
    luma_center: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate crisp 1024x512 RGBA diffuse + OpenGL tangent normal maps (bottom-up).

    Layout:
      - Layer 0 (base skin-hugging): V in [0.02..0.48] -> rows [10..245]
      - Layer 1 (volumetric flow):   V in [0.52..0.98] -> rows [266..501]
      - Medial head sits at U=0.05, arch peak near U=0.62-0.68, fine tail tapers to U=0.95.
    """
    rng = np.random.default_rng(seed)
    alpha = np.zeros((TEX_H, TEX_W), dtype=np.float32)
    luma = np.full((TEX_H, TEX_W), luma_center, dtype=np.float32)
    height = np.zeros((TEX_H, TEX_W), dtype=np.float32)

    uu = np.linspace(0.0, 1.0, TEX_W, dtype=np.float32)[None, :]

    for layer_idx, (v0_f, v1_f, n_strands, bed_mul, thick_mul) in enumerate(
        (
            (0.02, 0.48, strand_count_base, 1.0, 1.05),
            (0.52, 0.98, strand_count_top, 0.45, 0.92),
        )
    ):
        y_lo = int(round(v0_f * TEX_H))
        y_hi = int(round(v1_f * TEX_H))
        band_h = float(y_hi - y_lo)
        vv_local = (np.arange(y_lo, y_hi, dtype=np.float32)[:, None] - y_lo) / max(band_h, 1.0)

        # Soft underlying feathered hair-volume shadow bed (strictly vanishes at all borders!)
        u_env = np.clip((uu - 0.03) / 0.14, 0.0, 1.0) ** 1.15 * np.clip((0.96 - uu) / 0.24, 0.0, 1.0) ** 1.25
        # Slight vertical envelope narrowing smoothly toward the tail
        y_center = 0.50 + 0.06 * np.sin(uu * np.pi)
        half_w = np.where(
            uu < 0.60,
            0.31 - 0.03 * (uu / 0.60),
            0.28 * np.clip(1.0 - ((uu - 0.60) / 0.36) * 0.72, 0.20, 1.0),
        )
        v_env = np.exp(-(((vv_local - y_center) / np.maximum(half_w, 0.08)) ** 2) * 1.45)
        edge_v = np.clip(vv_local / 0.12, 0.0, 1.0) * np.clip((1.0 - vv_local) / 0.12, 0.0, 1.0)
        edge_u = np.clip((uu - 0.02) / 0.06, 0.0, 1.0) * np.clip((0.98 - uu) / 0.06, 0.0, 1.0)

        bed = u_env * v_env * edge_v * edge_u * base_bed_alpha * bed_mul
        alpha[y_lo:y_hi, :] = np.maximum(alpha[y_lo:y_hi, :], bed)
        luma[y_lo:y_hi, :] = luma_center * 0.76
        height[y_lo:y_hi, :] = bed * 0.28

        # Draw individual curved directional brow hair strands
        for _ in range(n_strands):
            # Sample medial -> lateral with variant tail density falloff
            u_r = float(rng.uniform(0.055, 0.90))
            if u_r > 0.62 and rng.random() > tail_density * (1.0 - 0.52 * (u_r - 0.62) / 0.30):
                continue

            # Vertical span tapers from lush head/body to sleek tail
            hw_u = 0.28 if u_r < 0.58 else max(0.08, 0.28 * (1.0 - 0.72 * (u_r - 0.58) / 0.34))
            # Lower hairs sweep slightly upward; upper hairs sweep softly outward/downward along the arch spine
            v_r = float(np.clip(0.50 + rng.normal(0.0, hw_u * 0.62), 0.14, 0.86))
            spine_offset = (v_r - 0.50) / max(hw_u, 0.08)  # -1 bottom .. +1 top

            if u_r < 0.34:
                # Smooth transition from medial upward fan (~72 deg) into body flow (~18 deg)
                t_m = np.clip((u_r - 0.055) / 0.285, 0.0, 1.0)
                t_smooth = t_m * t_m * (3.0 - 2.0 * t_m)
                ang_up = 72.0 + rng.uniform(-8.0, 8.0)
                ang_body = 20.0 - 24.0 * np.clip(spine_offset * 0.5 + 0.35, 0.0, 1.0) + rng.uniform(-7.0, 7.0)
                ang_deg = ang_up * (1.0 - t_smooth) + ang_body * t_smooth
                length_u = rng.uniform(0.036, 0.062) * (1.0 - t_smooth) + rng.uniform(0.058, 0.095) * t_smooth
            elif u_r < 0.64:
                # Body to arch: lower hairs angle upward, upper hairs angle gently down toward central ridge
                ang_deg = 22.0 - 26.0 * np.clip(spine_offset * 0.5 + 0.35, 0.0, 1.0) + rng.uniform(-7.0, 7.0)
                length_u = rng.uniform(0.058, 0.096)
            else:
                # Tail: converging sleek lateral/slightly downward flow
                ang_deg = -5.0 - 18.0 * np.clip(spine_offset * 0.45 + 0.3, 0.0, 1.0) + rng.uniform(-6.0, 6.0)
                length_u = rng.uniform(0.050, 0.088)

            ang = np.radians(ang_deg)
            x0_px = u_r * TEX_W
            y0_px = y_lo + v_r * band_h
            # Aspect ratio compensation (TEX_W=1024 vs band_h~235)
            dx_px = np.cos(ang) * length_u * TEX_W
            dy_px = np.sin(ang) * length_u * TEX_W * 0.42
            # Natural gentle downward arch curve on mid/tail strands
            curve_y = rng.uniform(-5.5, 4.0) if u_r < 0.22 else rng.uniform(-8.0, -0.5)
            p0 = (x0_px, y0_px)
            p1 = (x0_px + dx_px * 0.52, y0_px + dy_px * 0.55 - curve_y * 0.6)
            p2 = (x0_px + dx_px, y0_px + dy_px + curve_y * 0.45)

            thick_r = float(rng.uniform(1.35, 2.35) * thickness_scale * thick_mul)
            thick_t = float(rng.uniform(0.35, 0.72) * thickness_scale)
            op = float(rng.uniform(0.68, 0.98) * (0.94 if layer_idx == 1 else 0.88))
            lum_r = float(np.clip(luma_center * rng.uniform(0.66, 0.92), 0.24, 0.64))
            lum_t = float(np.clip(luma_center * rng.uniform(0.95, 1.32), 0.36, 0.84))

            _draw_hair_strand(
                alpha,
                luma,
                height,
                p0,
                p1,
                p2,
                thickness_root=thick_r,
                thickness_tip=thick_t,
                opacity=op,
                luma_root=lum_r,
                luma_tip=lum_t,
                y_min_px=y_lo + 4,
                y_max_px=y_hi - 5,
                w=TEX_W,
            )

        # Occasional organic wispy stray hairs around edges (stronger on male/elderly)
        for _ in range(stray_hairs):
            u_r = float(rng.uniform(0.08, 0.86))
            v_r = float(rng.choice([rng.uniform(0.14, 0.28), rng.uniform(0.72, 0.86)]))
            ang = np.radians(rng.uniform(-28.0, 38.0))
            dx_px = np.cos(ang) * rng.uniform(0.04, 0.085) * TEX_W
            dy_px = np.sin(ang) * rng.uniform(0.04, 0.085) * TEX_W * 0.42
            x0_px = u_r * TEX_W
            y0_px = y_lo + v_r * band_h
            _draw_hair_strand(
                alpha,
                luma,
                height,
                (x0_px, y0_px),
                (x0_px + dx_px * 0.5, y0_px + dy_px * 0.6 + rng.uniform(-5.0, 5.0)),
                (x0_px + dx_px, y0_px + dy_px),
                thickness_root=1.25 * thickness_scale,
                thickness_tip=0.35 * thickness_scale,
                opacity=float(rng.uniform(0.45, 0.78)),
                luma_root=float(np.clip(luma_center * 0.82, 0.26, 0.68)),
                luma_tip=float(np.clip(luma_center * 1.18, 0.40, 0.86)),
                y_min_px=y_lo + 4,
                y_max_px=y_hi - 5,
                w=TEX_W,
            )

        # Strict soft border feather to zero so card edges are NEVER visible
        fade_v = np.clip(vv_local / 0.08, 0.0, 1.0) * np.clip((1.0 - vv_local) / 0.08, 0.0, 1.0)
        fade_u = np.clip((uu - 0.015) / 0.045, 0.0, 1.0) * np.clip((0.985 - uu) / 0.045, 0.0, 1.0)
        alpha[y_lo:y_hi, :] *= fade_v * fade_u

    # Compose neutral RGBA diffuse (tinted cleanly at runtime in _load_tinted_hair_maps)
    diff_rgba = np.zeros((TEX_H, TEX_W, 4), dtype=np.float32)
    diff_rgba[..., 0] = np.clip(luma, 0.0, 1.0)
    diff_rgba[..., 1] = np.clip(luma, 0.0, 1.0)
    diff_rgba[..., 2] = np.clip(luma, 0.0, 1.0)
    diff_rgba[..., 3] = np.clip(alpha, 0.0, 1.0)

    # OpenGL tangent-space cylindrical strand normal map (bottom-up: row+1 is +Y)
    h_smooth = _gaussian_blur(height, sigma=0.7)
    gx = 0.5 * (np.roll(h_smooth, -1, axis=1) - np.roll(h_smooth, 1, axis=1))
    gy = 0.5 * (np.roll(h_smooth, -1, axis=0) - np.roll(h_smooth, 1, axis=0))
    strength = 4.0
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(nx)
    inv_n = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    norm_rgb = np.stack([nx * inv_n, ny * inv_n, nz * inv_n], axis=-1) * 0.5 + 0.5
    return diff_rgba, norm_rgb


# ---------------------------------------------------------------------------
# UV brow-bed shadow mask projection
# ---------------------------------------------------------------------------


def _load_uv_lookup() -> Tuple[np.ndarray, np.ndarray]:
    with np.load(UV_LOOKUP_PATH, allow_pickle=False) as d:
        return np.asarray(d["xyz"], dtype=np.float32), np.asarray(d["skin_valid"], dtype=np.float32)


def _project_points_to_face_uv_mask(
    points_cm: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
    cheek_ref_2k: np.ndarray,
    *,
    radius_cm: float,
    blur_sigma_lo: float,
    out_size: int = MASK_SIZE,
) -> np.ndarray:
    h, w, _ = xyz_lo.shape
    mask_lo = np.zeros((h, w), dtype=np.float32)
    valid_bool = (valid_lo > 0.5) & (xyz_lo[..., 2] > 5.0) & (xyz_lo[..., 1] > 2.2)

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

    cand_xyz = xyz_lo[ys, xs]
    best_d2 = np.full(len(cand_xyz), 1e9, dtype=np.float32)
    sub_pts = points_cm[:: max(1, len(points_cm) // 1600)].astype(np.float32)
    for start in range(0, len(sub_pts), 256):
        bp = sub_pts[start : start + 256]
        diff = cand_xyz[:, None, :] - bp[None, :, :]
        d2 = np.sum(diff * diff, axis=2).min(axis=1)
        best_d2 = np.minimum(best_d2, d2)

    mask_lo[ys, xs] = np.clip(1.0 - np.sqrt(best_d2) / max(radius_cm, 1e-4), 0.0, 1.0)
    mask_lo = _gaussian_blur(mask_lo, blur_sigma_lo)
    if out_size == 2 * h:
        mask_hi = np.repeat(np.repeat(mask_lo, 2, axis=0), 2, axis=1)
        mask_hi = _gaussian_blur(mask_hi, 1.2)
    else:
        mask_hi = mask_lo
    # Strict cheek_ref guard
    mask_hi *= (1.0 - np.clip(cheek_ref_2k, 0.0, 1.0))
    return np.clip(mask_hi, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Double-layer anatomically contoured brow ribbon builder
# ---------------------------------------------------------------------------


def _build_double_layer_brow_variant(
    variant_name: str,
    seed: int,
    v_neutral: np.ndarray,
    face_tris: np.ndarray,
    face_normals: np.ndarray,
    face_bvh: BVHTree,
    brow_tris: np.ndarray,
    brow_bvh: BVHTree,
    lm_pts: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
    cheek_ref_2k: np.ndarray,
    *,
    y_offset_cm: float,
    x_inner_cm: float,
    x_outer_cm: float,
    arch_peak_u: float,
    arch_lift_cm: float,
    body_height_cm: float,
    head_height_scale: float,
    tail_height_cm: float,
    brow_bed_radius_cm: float,
    tex_cfg: Dict,
) -> None:
    t0 = time.perf_counter()
    us = np.linspace(0.0, 1.0, GRID_COLS, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, GRID_ROWS, dtype=np.float64)

    all_verts: List[np.ndarray] = []
    all_uvs: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    v_cursor = 0

    sides = ((1.0, lm_pts[22:27]), (-1.0, lm_pts[17:22]))
    for side_sign, side_lm in sides:
        # Sort landmarks inner -> outer |X|
        order = np.argsort(np.abs(side_lm[:, 0]))
        lm_s = side_lm[order]
        lm_t = np.linspace(0.0, 1.0, len(lm_s))
        lm_y = lm_s[:, 1] + y_offset_cm
        lm_z = lm_s[:, 2] + 1.1

        # Smooth anatomical centerline spine along brow U in [0..1]
        ax_curve = x_inner_cm + (x_outer_cm - x_inner_cm) * us
        # Combine ICT landmark ridge curve with subtle variant arch shaping
        arch_bump = arch_lift_cm * np.exp(-(((us - arch_peak_u) / 0.24) ** 2))
        tail_drop = -0.18 * np.clip((us - arch_peak_u) / max(1.0 - arch_peak_u, 0.2), 0.0, 1.0) ** 1.4
        spine_y = np.interp(us, lm_t, lm_y) + arch_bump + tail_drop
        spine_z = np.interp(us, lm_t, lm_z)

        # Height profile: soft head -> lush body -> graceful tapered tail
        head_blend = 1.0 - np.clip(us / 0.18, 0.0, 1.0)
        tail_t = np.clip((us - arch_peak_u) / max(1.0 - arch_peak_u, 0.18), 0.0, 1.0)
        half_h = 0.5 * (
            body_height_cm * (1.0 - tail_t ** 1.25)
            + tail_height_cm * (tail_t ** 1.25)
        ) * (1.0 - head_blend * (1.0 - head_height_scale))

        for layer_idx, (lift_core, lift_edge, uv_v0, uv_v1) in enumerate(
            (
                (0.018, 0.012, 0.02, 0.48),  # Layer 0: skin-hugging base
                (0.055, 0.024, 0.52, 0.98),  # Layer 1: volumetric top hair flow
            )
        ):
            grid_pts = np.empty((GRID_ROWS, GRID_COLS, 3), dtype=np.float64)
            grid_uv = np.empty((GRID_ROWS, GRID_COLS, 2), dtype=np.float32)

            for ci in range(GRID_COLS):
                u_val = float(us[ci])
                px_c = side_sign * float(ax_curve[ci])
                py_c = float(spine_y[ci])
                pz_c = float(spine_z[ci])
                hh = float(half_h[ci])
                edge_u = float(np.sin(np.pi * u_val) ** 0.55)

                for ri in range(GRID_ROWS):
                    v_val = float(vs[ri])
                    # Local height offset around centerline (-hh..+hh)
                    dy = (v_val - 0.5) * 2.0 * hh
                    # Keep slight padding outside brow Y envelope [4.25..6.65] strictly clamped
                    px = px_c
                    py = float(np.clip(py_c + dy, 4.30, 6.55))
                    pz = pz_c

                    q_loc, _, q_fi, _ = face_bvh.find_nearest(Vector((px, py, pz)))
                    if q_loc is None or q_fi is None:
                        grid_pts[ri, ci] = (px, py, pz - 1.0)
                    else:
                        q = np.array([float(q_loc.x), float(q_loc.y), float(q_loc.z)])
                        n_s = face_normals[face_tris[int(q_fi)]].mean(axis=0)
                        n_s /= max(float(np.linalg.norm(n_s)), 1e-9)
                        if n_s[2] < 0.0:
                            n_s = -n_s
                        edge_v = float(np.sin(np.pi * v_val) ** 0.65)
                        dom = edge_u * edge_v
                        lift = lift_edge + (lift_core - lift_edge) * dom
                        grid_pts[ri, ci] = q + n_s * lift

                    # Consistent UV orientation: U=0.02 medial head -> U=0.98 lateral tail on BOTH eyes
                    grid_uv[ri, ci, 0] = 0.02 + 0.96 * u_val
                    grid_uv[ri, ci, 1] = uv_v0 + (uv_v1 - uv_v0) * v_val

            pts_flat = grid_pts.reshape(-1, 3)
            uv_flat = grid_uv.reshape(-1, 2)
            # Build outward-facing (+Z) triangles (note side_sign flips X progression -> flip winding)
            f_list = []
            for ri in range(GRID_ROWS - 1):
                for ci in range(GRID_COLS - 1):
                    a = v_cursor + ri * GRID_COLS + ci
                    b = a + 1
                    c = a + GRID_COLS
                    d = c + 1
                    if side_sign > 0.0:
                        f_list.append((a, b, d))
                        f_list.append((a, d, c))
                    else:
                        f_list.append((a, d, b))
                        f_list.append((a, c, d))

            all_verts.append(pts_flat)
            all_uvs.append(uv_flat)
            all_faces.append(np.asarray(f_list, dtype=np.int32))
            v_cursor += len(pts_flat)

    verts_fit = np.concatenate(all_verts, axis=0)
    uv_fit = np.concatenate(all_uvs, axis=0).astype(np.float32)
    faces_fit = np.concatenate(all_faces, axis=0).astype(np.int32)

    tri_verts, bary, local_offset, ref_edge_len = _bind_to_canonical_triangles(
        verts_fit, v_neutral, brow_tris, brow_bvh
    )
    recon = _evaluate_binding(tri_verts, bary, local_offset, ref_edge_len, v_neutral)
    max_err = float(np.max(np.linalg.norm(recon - verts_fit, axis=1)))
    if max_err > 1e-4:
        raise RuntimeError(f"{variant_name} binding error too high: {max_err:.6e}")

    diff_fn = f"{variant_name}_diffuse.png"
    norm_fn = f"{variant_name}_normal.png"
    diff_rgba, norm_rgb = _generate_eyebrow_textures(variant_name, seed=seed, **tex_cfg)
    _save_image_png(OUT_TEX_DIR / diff_fn, diff_rgba, color_mode="RGBA")
    _save_image_png(OUT_TEX_DIR / norm_fn, norm_rgb, color_mode="RGB")

    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_ATT_DIR / f"{variant_name}.npz",
        name=np.array(variant_name),
        part_type=np.array("eyebrows"),
        tri_verts=tri_verts,
        bary=bary,
        local_offset=local_offset,
        ref_edge_len=ref_edge_len,
        faces=faces_fit,
        uv=uv_fit,
        diffuse_tex=np.array(diff_fn),
        normal_tex=np.array(norm_fn),
    )

    bed_key = variant_name.replace("eyebrow_", "brow_bed_")
    brow_bed = _project_points_to_face_uv_mask(
        verts_fit,
        xyz_lo,
        valid_lo,
        cheek_ref_2k,
        radius_cm=brow_bed_radius_cm,
        blur_sigma_lo=3.8,
        out_size=MASK_SIZE,
    )
    _save_image_png(OUT_MASKS_DIR / f"{bed_key}.png", np.flipud(brow_bed), color_mode="BW")

    dt = time.perf_counter() - t0
    sha_d = hashlib.sha256((OUT_TEX_DIR / diff_fn).read_bytes()).hexdigest()[:12]
    sha_n = hashlib.sha256((OUT_TEX_DIR / norm_fn).read_bytes()).hexdigest()[:12]
    print(
        f"  [{variant_name:16s}] V={len(verts_fit):5d} F={len(faces_fit):5d} "
        f"Y=[{verts_fit[:,1].min():.2f},{verts_fit[:,1].max():.2f}] "
        f"|X|=[{np.abs(verts_fit[:,0]).min():.2f},{np.abs(verts_fit[:,0]).max():.2f}] "
        f"err={max_err:.2e}cm alpha_mean={diff_rgba[...,3].mean():.2f} "
        f"luma_vis={diff_rgba[...,0][diff_rgba[...,3]>0.4].mean():.2f} "
        f"bed_max={brow_bed.max():.2f} sha=({sha_d},{sha_n}) ({dt:.1f}s)"
    )


def main() -> None:
    t_start = time.perf_counter()
    print("=== Blender 5.3 v4 Phase 3 Feathered Double-Layer Eyebrow Cards ===")
    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float64)
        f_orig = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        lm_idx = np.asarray(d["mask_landmarks_68"], dtype=np.int32)

    face_tris = f_orig[f_faces].astype(np.int32)
    face_normals = _compute_vertex_normals(v_neutral, face_tris)
    face_bvh = _build_bvh(v_neutral, face_tris)

    tri_cent = v_neutral[face_tris].mean(axis=1)
    brow_tri_mask = (tri_cent[:, 1] > 4.25) & (tri_cent[:, 1] < 8.4) & (tri_cent[:, 2] > 5.8) & (np.abs(tri_cent[:, 0]) < 7.2)
    brow_tris = face_tris[brow_tri_mask]
    brow_bvh = _build_bvh(v_neutral, brow_tris)
    lm_pts = v_neutral[lm_idx]
    xyz_lo, valid_lo = _load_uv_lookup()
    cheek_ref_2k = _load_gray_top_down(CHEEK_REF_PATH, MASK_SIZE)

    variants = [
        dict(
            variant_name="eyebrow_female",
            seed=301,
            y_offset_cm=-0.52,
            x_inner_cm=1.08,
            x_outer_cm=5.62,
            arch_peak_u=0.66,
            arch_lift_cm=0.18,
            body_height_cm=1.02,
            head_height_scale=0.92,
            tail_height_cm=0.52,
            brow_bed_radius_cm=0.22,
            tex_cfg=dict(
                strand_count_base=680,
                strand_count_top=520,
                thickness_scale=1.02,
                tail_density=0.92,
                base_bed_alpha=0.26,
                stray_hairs=12,
                luma_center=0.54,
            ),
        ),
        dict(
            variant_name="eyebrow_male",
            seed=302,
            y_offset_cm=-0.68,
            x_inner_cm=0.96,
            x_outer_cm=5.74,
            arch_peak_u=0.60,
            arch_lift_cm=0.07,
            body_height_cm=1.22,
            head_height_scale=0.98,
            tail_height_cm=0.72,
            brow_bed_radius_cm=0.25,
            tex_cfg=dict(
                strand_count_base=860,
                strand_count_top=680,
                thickness_scale=1.18,
                tail_density=0.95,
                base_bed_alpha=0.32,
                stray_hairs=26,
                luma_center=0.52,
            ),
        ),
        dict(
            variant_name="eyebrow_child",
            seed=303,
            y_offset_cm=-0.58,
            x_inner_cm=1.14,
            x_outer_cm=5.36,
            arch_peak_u=0.58,
            arch_lift_cm=0.09,
            body_height_cm=0.92,
            head_height_scale=0.92,
            tail_height_cm=0.56,
            brow_bed_radius_cm=0.20,
            tex_cfg=dict(
                strand_count_base=590,
                strand_count_top=450,
                thickness_scale=0.90,
                tail_density=0.84,
                base_bed_alpha=0.20,
                stray_hairs=10,
                luma_center=0.56,
            ),
        ),
        dict(
            variant_name="eyebrow_elderly",
            seed=304,
            y_offset_cm=-0.62,
            x_inner_cm=1.10,
            x_outer_cm=5.56,
            arch_peak_u=0.62,
            arch_lift_cm=0.08,
            body_height_cm=1.08,
            head_height_scale=0.96,
            tail_height_cm=0.58,
            brow_bed_radius_cm=0.21,
            tex_cfg=dict(
                strand_count_base=520,
                strand_count_top=400,
                thickness_scale=1.06,
                tail_density=0.56,
                base_bed_alpha=0.18,
                stray_hairs=34,
                luma_center=0.55,
            ),
        ),
    ]

    for cfg in variants:
        _build_double_layer_brow_variant(
            v_neutral=v_neutral,
            face_tris=face_tris,
            face_normals=face_normals,
            face_bvh=face_bvh,
            brow_tris=brow_tris,
            brow_bvh=brow_bvh,
            lm_pts=lm_pts,
            xyz_lo=xyz_lo,
            valid_lo=valid_lo,
            cheek_ref_2k=cheek_ref_2k,
            **cfg,
        )

    print(f"Done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
