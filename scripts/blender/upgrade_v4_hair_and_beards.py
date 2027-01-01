"""Headless Blender 5.3 pipeline: Plan 3 (v4) Phase 2 Hair Cards, Forehead AO & Facial Hair Pack.

Deterministic, idempotent generator (rebuilds legacy styles fresh from CC0 MakeHuman OBJs):
  1. 1024x1024 procedural multi-strand atlases:
     - assets/ict/attachments/textures/hair_card_v4_{diffuse,normal,roughness}.png
     - assets/ict/attachments/textures/beard_v4_{diffuse,normal,roughness}.png
     - 3-channel RGB roughness (R=strand_var, G=roughness, B=Kajiya-Kay shift jitter)
       for all 9 hairstyles & beard atlas.
  2. Upgraded 7 legacy hairstyles (scalp-hug shrink-fit/overhang clamp + outer wisp cards):
     - hair_{long,bob,ponytail,short,curly,receding,infant_wispy}.npz
  3. 2 new flagship portrait hairstyles (3-tier layered arched cards on ICT skull curvature):
     - hair_wavy_layered.npz, hair_swept_medium.npz
     - hair_wavy_layered_{diffuse,normal,roughness}.png, hair_swept_medium_{diffuse,normal,roughness}.png
  4. Per-style 2048x2048 forehead/temple hair-on-skin AO shadow masks (zero spill on cheek_ref):
     - assets/ict/skin/masks/hair_ao_{style}.png (9 styles)
  5. 4 male facial hair / beard packs:
     - assets/ict/skin/masks/stubble_{light,full,goatee}.png (2048x2048 L, zero spill on cheek_ref/lips)
     - assets/ict/attachments/beard_{short,goatee,full}.npz (domain-split upper-lip vs mandible binding)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/upgrade_v4_hair_and_beards.py
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
UV_LOOKUP_PATH = BASE_DIR / "assets" / "ict" / "skin" / "uv_pos_lookup.npz"
MH_HAIR_DIR = BASE_DIR / "assets" / "third_party" / "makehuman_cc0" / "system" / "hair"

OUT_ATT_DIR = BASE_DIR / "assets" / "ict" / "attachments"
OUT_TEX_DIR = OUT_ATT_DIR / "textures"
OUT_MASKS_DIR = BASE_DIR / "assets" / "ict" / "skin" / "masks"

TEX_SIZE = 1024
FACE_MASK_SIZE = 2048
AO_BAKE_RES = 512  # fast raycast/distance grid, smoothly upsampled to 2048x2048


# ---------------------------------------------------------------------------
# Pure-NumPy image & math helpers (no PIL/scipy in Blender Python)
# ---------------------------------------------------------------------------


def _smoothstep(edge0, edge1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
    if arr.ndim == 3:
        pad = pad + ((0, 0),)
    padded = np.pad(arr.astype(np.float32), pad, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    for i, w in enumerate(kernel):
        if w != 0.0:
            if axis == 0:
                out += padded[i : i + n] * w
            else:
                out += padded[:, i : i + n] * w
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = float(sigma)
    if s <= 0.15:
        return arr.astype(np.float32, copy=True)
    if s > 8.0 and min(arr.shape[0], arr.shape[1]) >= 256 and arr.shape[0] % 2 == 0 and arr.shape[1] % 2 == 0:
        if arr.ndim == 2:
            down = 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
        else:
            down = 0.25 * (arr[0::2, 0::2, :] + arr[1::2, 0::2, :] + arr[0::2, 1::2, :] + arr[1::2, 1::2, :])
        up = np.repeat(np.repeat(_gaussian_blur(down, s * 0.5), 2, axis=0), 2, axis=1)
        k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        return _convolve_1d_axis(_convolve_1d_axis(up, k, axis=0), k, axis=1)
    k = _gaussian_kernel_1d(s)
    return _convolve_1d_axis(_convolve_1d_axis(arr, k, axis=0), k, axis=1)


def _resize_bilinear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for 2D (H, W) or 3D (H, W, C) float32 arrays."""
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return arr.astype(np.float32, copy=True)
    y = np.linspace(0.0, in_h - 1.0, out_h, dtype=np.float32)
    x = np.linspace(0.0, in_w - 1.0, out_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]
    if arr.ndim == 3:
        wy = wy[..., None]
        wx = wx[..., None]
    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _load_rgba_resized(path: Path, size: int) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.scale(size, size)
        px = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape((size, size, 4))
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def _load_gray_resized(path: Path, size: int) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        img.scale(size, size)
        px = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape((size, size, 4))
        return np.flipud(arr[..., 0]).copy()
    finally:
        bpy.data.images.remove(img)


def _save_png(path: Path, arr: np.ndarray, mode: str = "RGBA") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape[:2]
    data = np.flipud(np.clip(arr, 0.0, 1.0))
    if mode == "L":
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., 0] = data
        rgba[..., 1] = data
        rgba[..., 2] = data
        color_mode = "BW"
    elif mode == "RGB":
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = data[..., :3]
        color_mode = "RGB"
    else:
        rgba = data.astype(np.float32)
        color_mode = "RGBA"

    img = bpy.data.images.new(name=f"save_{path.stem}", width=w, height=h, alpha=(mode == "RGBA"))
    try:
        # Always save raw [0..1] pixel values verbatim (avoids Blender's sRGB->linear double-gamma crush!)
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


# ---------------------------------------------------------------------------
# 1. Procedural 1024x1024 multi-strand hair & beard atlases (V=1 root -> V=0 tip)
# ---------------------------------------------------------------------------


def _build_shift_jitter_rgb(
    luma_detail: np.ndarray,
    rough_g: np.ndarray,
    size: int,
    seed: int = 1337,
    vertical_freq: float = 96.0,
) -> np.ndarray:
    """Pack 3-channel RGB roughness map: R=strand_var, G=roughness, B=Kajiya-Kay shift jitter."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Per-strand 1D variation along U + smooth multi-octave drift along V
    n_u = rng.uniform(-1.0, 1.0, size=size).astype(np.float32)
    n_u_smooth = _convolve_1d_axis(np.repeat(n_u[None, :], 8, axis=0), _gaussian_kernel_1d(1.8), axis=1)[0]
    n_u_smooth /= max(float(np.std(n_u_smooth)), 1e-4)

    n_uv = _gaussian_blur(rng.standard_normal((size // 4, size // 4)).astype(np.float32), 2.5)
    n_uv = _resize_bilinear(n_uv, size, size)
    n_uv /= max(float(np.std(n_uv)), 1e-4)

    # Combine fine strand IDs with subtle axial wave so highlights sparkle organically
    fine_id = 0.55 * n_u_smooth[None, :] + 0.25 * np.sin(u * 2.0 * np.pi * vertical_freq + 1.1 * n_uv) + 0.20 * n_uv
    shift_b = np.clip(0.50 + 0.26 * fine_id, 0.06, 0.94).astype(np.float32)
    var_r = np.clip(0.32 + 0.62 * luma_detail, 0.25, 0.96).astype(np.float32)
    return np.stack([var_r, np.clip(rough_g, 0.28, 0.92), shift_b], axis=-1).astype(np.float32)


def _generate_procedural_strand_atlas(
    out_prefix: Path,
    *,
    is_beard: bool = False,
    size: int = TEX_SIZE,
    seed: int = 202702,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate 4-strip 1024x1024 multi-strand atlas (PNG top row 0 -> V=1 root, bottom -> V=0 tip)."""
    rng = np.random.default_rng(seed)
    alpha = np.zeros((size, size), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)
    luma_acc = np.zeros((size, size), dtype=np.float32)
    strand_id = np.full((size, size), 0.5, dtype=np.float32)
    macro_nx = np.zeros((size, size), dtype=np.float32)
    weight_acc = np.zeros((size, size), dtype=np.float32)

    # 4 vertical strips cleanly separated by empty gutters so UVs never bleed
    # beard_v4 uses base_fill=0.0 on ALL 4 strips so natural skin shows softly through fine directional whiskers!
    if is_beard:
        strip_defs = [
            # (u0, u1, n_strands, base_fill, min_len, max_len, core_alpha, taper_pow, width_px_lo, width_px_hi, wave_amp)
            (0.012, 0.238, 420, 0.0,  0.74, 0.98, 0.64, 1.55, 1.0, 2.0, 0.016),
            (0.262, 0.488, 260, 0.0,  0.72, 0.99, 0.86, 1.50, 1.1, 2.2, 0.022),
            (0.512, 0.738, 170, 0.0,  0.64, 0.96, 0.74, 1.60, 0.9, 1.8, 0.026),
            (0.762, 0.988, 95,  0.0,  0.54, 0.94, 0.58, 1.75, 0.75, 1.5, 0.032),
        ]
    else:
        strip_defs = [
            (0.012, 0.238, 138, 0.80, 0.84, 1.00, 0.99, 1.15, 2.0, 3.8, 0.016),
            (0.262, 0.488, 112, 0.34, 0.70, 0.99, 0.96, 1.38, 1.6, 3.2, 0.026),
            (0.512, 0.738, 66,  0.10, 0.56, 0.98, 0.92, 1.65, 1.3, 2.6, 0.035),
            (0.762, 0.988, 26,  0.0,  0.42, 0.96, 0.84, 1.85, 1.0, 2.0, 0.044),
        ]

    t_rows = np.linspace(0.0, 1.0, size, dtype=np.float32)  # 0=root (top, V=1), 1=tip (bottom, V=0)

    for si, (u0, u1, n_strands, base_fill, min_len, max_len, core_a, taper_pow, w_lo, w_hi, wave_amp) in enumerate(strip_defs):
        x0 = int(round(u0 * (size - 1)))
        x1 = int(round(u1 * (size - 1)))
        sw = max(x1 - x0 + 1, 16)
        u_local = np.linspace(-1.0, 1.0, sw, dtype=np.float32)[None, :]  # -1..1 across strip
        t_col = t_rows[:, None]

        s_alpha = np.zeros((size, sw), dtype=np.float32)
        s_height = np.zeros((size, sw), dtype=np.float32)
        s_luma = np.full((size, sw), 0.50, dtype=np.float32)
        s_id = np.full((size, sw), 0.50, dtype=np.float32)
        s_wsum = np.zeros((size, sw), dtype=np.float32)

        # Cylindrical macro normal across strip width (subtle card roundness)
        macro_nx[:, x0 : x1 + 1] = np.clip(u_local * 0.42, -0.5, 0.5)

        # Optional dense under-fill inside core strips so hair crowns/under-beards never look patchy
        if base_fill > 0.0:
            if is_beard and si == 0:
                # Seamless feathered fur sheet for conforming beard shell: alpha=0 at V->0 & V->1!
                edge_env = 1.0 - _smoothstep(0.68, 0.98, np.abs(u_local))
                top_env = _smoothstep(0.04, 0.28, t_col)
                bot_env = 1.0 - _smoothstep(0.70, 0.96, t_col)
                fill_a = edge_env * top_env * bot_env * base_fill
            else:
                edge_env = (1.0 - _smoothstep(0.58 if si == 0 else 0.42, 0.98, np.abs(u_local))) ** 1.15
                root_env = _smoothstep(0.0, 0.045, t_col) if si > 0 else _smoothstep(0.0, 0.02, t_col)
                tip_edge = (0.79 if si == 0 else 0.66) + 0.09 * np.sin(u_local * 9.5 + si * 2.1) + 0.05 * np.cos(u_local * 19.0)
                tip_env = 1.0 - _smoothstep(tip_edge - 0.14, tip_edge + 0.10, t_col)
                fill_a = edge_env * root_env * tip_env * base_fill
            s_alpha = np.maximum(s_alpha, fill_a)
            s_height = np.maximum(s_height, fill_a * 0.35)
            s_luma = np.where(fill_a > 0.01, 0.46, s_luma)
            s_wsum = np.where(fill_a > 0.01, 0.35, s_wsum)

        # Individual curved tapered hair strands
        for k in range(n_strands):
            if si == 2:
                # Tapered face-framing lock: wider at root, converges smoothly to point
                u_root = rng.normal(0.0, 0.34)
                u_root = float(np.clip(u_root, -0.78, 0.78))
                converge = 0.58
            elif si == 3:
                u_root = float(rng.uniform(-0.76, 0.76))
                converge = 0.15
            else:
                u_root = float(rng.uniform(-0.84, 0.84))
                converge = 0.22 if si == 1 else 0.08

            length = float(rng.uniform(min_len, max_len))
            start_t = float(rng.uniform(0.0, 0.03 if si <= 1 else 0.08))
            phase1 = float(rng.uniform(0.0, 2.0 * np.pi))
            freq1 = float(rng.uniform(0.9, 2.4))
            phase2 = float(rng.uniform(0.0, 2.0 * np.pi))
            freq2 = float(rng.uniform(2.2, 4.6))
            amp = float(rng.uniform(0.35, 1.0)) * wave_amp * (1.0 + 0.65 * abs(u_root))

            # Centerline trajectory in strip-normalized U (-1..1)
            t_rel = np.clip((t_rows - start_t) / max(length - start_t, 0.15), 0.0, 1.2)
            # Beard strands are slightly crisper & less wavy than scalp hair
            w_mult = 0.65 if is_beard else 1.0
            cx_u = (
                u_root * (1.0 - converge * (t_rel ** 1.3))
                + w_mult * amp * np.sin(t_rel * freq1 * 2.0 * np.pi + phase1) * (0.25 + 0.75 * t_rel)
                + w_mult * amp * 0.38 * np.sin(t_rel * freq2 * 2.0 * np.pi + phase2) * t_rel
            )
            cx_px = (cx_u * 0.5 + 0.5) * (sw - 1.0)

            # Thickness tapers sharply near tip & feathers smoothly at root (soft beard roots, zero rung gaps!)
            w_px = float(rng.uniform(w_lo, w_hi))
            tip_taper = np.clip(1.0 - np.clip(t_rel, 0.0, 1.0) ** taper_pow, 0.0, 1.0)
            root_span = (0.16 if si == 0 else 0.11) if is_beard else (0.045 if si >= 2 else 0.018)
            root_fade = np.clip((t_rows - start_t) / root_span, 0.0, 1.0)
            half_w = np.maximum(w_px * (0.25 + 0.75 * tip_taper), 0.45)

            # Per-strand optical attributes (wide contrast range so top strands stay silky & distinct!)
            st_luma = float(rng.uniform(0.24, 0.88))
            st_id = float(rng.uniform(0.06, 0.94))
            st_peak_a = core_a * float(rng.uniform(0.76, 1.00))

            # Evaluate 1D cross-section across columns near cx_px (vectorized per row span)
            x_idx = np.arange(sw, dtype=np.float32)[None, :]
            dist_px = np.abs(x_idx - cx_px[:, None])
            active_rows = (t_rows >= start_t) & (t_rows <= length)
            if not np.any(active_rows):
                continue

            prof = np.zeros((size, sw), dtype=np.float32)
            st_luma_px = np.full((size, sw), st_luma, dtype=np.float32)
            d_sub = dist_px[active_rows]
            hw_sub = half_w[active_rows, None]
            u_norm = np.clip(d_sub / hw_sub, 0.0, 1.0)
            # Smooth rounded strand cross-section (soft alpha tail for dual-pass alphaToCoverage!)
            cyl = np.sqrt(np.maximum(1.0 - u_norm * u_norm, 0.0))
            cov = (cyl ** 0.72) * (root_fade[active_rows, None] ** 0.8) * np.clip(tip_taper[active_rows, None] * 1.45, 0.0, 1.0) * st_peak_a
            prof[active_rows] = cov
            st_luma_px[active_rows] = np.clip(st_luma + (cyl ** 2.4) * 0.20, 0.16, 0.96)

            # Foreground alpha-over compositing (preserves crisp individual strand highlights instead of averaging to flat gray!)
            ov = np.clip(prof * 1.15, 0.0, 0.92)
            s_alpha = np.maximum(s_alpha, prof)
            s_height = np.maximum(s_height, prof * (0.45 + 0.55 * float(rng.uniform(0.65, 1.0))))
            s_luma = s_luma * (1.0 - ov) + st_luma_px * ov
            s_id = s_id * (1.0 - ov) + st_id * ov
            s_wsum = np.maximum(s_wsum, prof)

        # Fade strip outer horizontal margins strictly to zero (zero gutter seam)
        margin_env = 1.0 - _smoothstep(0.92, 1.00, np.abs(u_local))
        s_alpha *= margin_env
        if is_beard and si == 0:
            # Guarantee perimeter V->0 (bottom row) & V->1 (top row) fade smoothly to alpha=0 on beard shell
            s_alpha *= _smoothstep(0.0, 0.18, t_col) * (1.0 - _smoothstep(0.84, 1.0, t_col))
        alpha[:, x0 : x1 + 1] = np.clip(s_alpha, 0.0, 1.0)
        height[:, x0 : x1 + 1] = np.clip(s_height * margin_env, 0.0, 1.0)
        luma_acc[:, x0 : x1 + 1] = s_luma
        strand_id[:, x0 : x1 + 1] = s_id
        weight_acc[:, x0 : x1 + 1] = s_wsum

    # Subtle axial root-to-tip shading (dark roots -> sunlit mid-shaft -> gently shaded tips)
    t_v = t_rows[:, None]
    axial_gain = 0.80 + 0.28 * np.exp(-(((t_v - 0.38) / 0.32) ** 2)) - 0.08 * (t_v ** 1.8)
    luma_detail = np.clip(luma_acc * axial_gain, 0.16, 0.96)
    # Preserve rich strand dynamic range on visible pixels (p50 -> 0.56, p95 -> ~0.88)
    vis = alpha > 0.25
    if np.any(vis):
        p50 = float(np.percentile(luma_detail[vis], 50))
        p95 = float(np.percentile(luma_detail[vis], 95))
        span = max(p95 - p50, 0.08)
        luma_detail = np.clip(0.56 + (luma_detail - p50) * (0.32 / span), 0.16, 0.96)

    # Smooth micro-relief + macro cylindrical normal (OpenGL +Y up)
    h_sm = _gaussian_blur(height, 0.7)
    gx = np.zeros_like(h_sm)
    gy = np.zeros_like(h_sm)
    gx[:, 1:-1] = (h_sm[:, 2:] - h_sm[:, :-2]) * 0.5
    gy[1:-1, :] = (h_sm[2:, :] - h_sm[:-2, :]) * 0.5
    n_gain = 10.5 if is_beard else 9.0
    nx = -gx * n_gain + macro_nx * 0.55
    ny = gy * n_gain  # OpenGL +Y up
    nz = np.ones_like(h_sm)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_rgb = np.stack([nx / n_len * 0.5 + 0.5, ny / n_len * 0.5 + 0.5, nz / n_len * 0.5 + 0.5], axis=-1)

    # 3-channel RGB roughness: R=strand_var, G=roughness, B=per-strand Kajiya-Kay shift jitter
    if is_beard:
        rough_g = np.clip(0.66 - 0.16 * (luma_detail - 0.54), 0.48, 0.78)
    else:
        rough_g = np.clip(0.50 - 0.18 * (luma_detail - 0.54), 0.34, 0.68)
    shift_b = np.clip(0.50 + (strand_id - 0.50) * 0.85, 0.08, 0.92)
    # Add gentle axial wave inside shift_b so shift varies subtly per strand & length
    shift_jit = _build_shift_jitter_rgb(luma_detail, rough_g, size, seed=seed + 71, vertical_freq=78.0 if is_beard else 110.0)
    rough_rgb = np.stack(
        [
            shift_jit[..., 0],
            rough_g,
            np.clip(0.32 * shift_b + 0.68 * shift_jit[..., 2], 0.05, 0.95),
        ],
        axis=-1,
    ).astype(np.float32)

    diffuse_rgba = np.stack([luma_detail, luma_detail, luma_detail, alpha], axis=-1).astype(np.float32)
    _save_png(out_prefix.with_name(f"{out_prefix.name}_diffuse.png"), diffuse_rgba, mode="RGBA")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_normal.png"), normal_rgb, mode="RGB")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_roughness.png"), rough_rgb, mode="RGB")
    return diffuse_rgba, normal_rgb, rough_rgb


def _generate_legacy_strand_textures(
    src_tex_path: Path,
    out_prefix: Path,
    *,
    is_infant_wispy: bool = False,
    is_curly: bool = False,
    size: int = TEX_SIZE,
    seed: int = 42,
) -> None:
    """Create legacy hair diffuse RGBA, normal RGB, and upgraded 3-channel RGB roughness map."""
    rgba = _load_rgba_resized(src_tex_path, size)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]

    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    vis = alpha > 0.12
    if np.any(vis):
        p50 = float(np.percentile(luma[vis], 50))
        p95 = float(np.percentile(luma[vis], 95))
        span = max(p95 - p50, 0.08)
        luma_norm = np.clip(0.56 + (luma - p50) * (0.34 / span), 0.18, 0.96)
    else:
        luma_norm = np.full((size, size), 0.55, dtype=np.float32)

    hp = luma - _gaussian_blur(luma, 3.0)
    luma_detail = np.clip(luma_norm + hp * 1.45, 0.14, 0.98)
    neutral_rgb = np.stack([luma_detail, luma_detail, luma_detail], axis=-1)

    if is_infant_wispy:
        rng = np.random.default_rng(42)
        u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
        wisp_n = _gaussian_blur(rng.standard_normal((size, size)).astype(np.float32), 9.0)
        strand_wave = 0.5 + 0.5 * np.sin(u * 2.0 * np.pi * 28.0 + 2.2 * wisp_n)
        alpha_out = np.clip((alpha ** 1.7) * (0.14 + 0.18 * strand_wave), 0.0, 0.22)
    elif is_curly:
        alpha_fill = _gaussian_blur(alpha, 2.2)
        alpha_out = np.clip(np.maximum(alpha, np.where(alpha_fill > 0.22, 0.92, alpha_fill * 2.2)), 0.0, 1.0)
        luma_detail = np.clip(0.32 + 0.68 * luma_detail, 0.26, 0.94)
        neutral_rgb = np.stack([luma_detail, luma_detail, luma_detail], axis=-1)
    else:
        alpha_out = np.clip(alpha, 0.0, 1.0)

    height = _gaussian_blur(luma_detail * np.clip(alpha_out * 1.8, 0.15, 1.0), 0.8 if not is_curly else 1.2)
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    n_gain = 14.0 if is_curly else 11.5
    nx = -gx * n_gain
    ny = gy * n_gain
    nz = np.ones_like(height)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_rgb = np.stack([nx / n_len * 0.5 + 0.5, ny / n_len * 0.5 + 0.5, nz / n_len * 0.5 + 0.5], axis=-1)

    if is_curly:
        rough_g = np.clip(0.76 - 0.18 * (luma_detail - 0.5), 0.58, 0.90)
    elif is_infant_wispy:
        rough_g = np.clip(0.56 - 0.14 * (luma_detail - 0.5), 0.42, 0.72)
    else:
        rough_g = np.clip(0.52 - 0.18 * (luma_detail - 0.5), 0.34, 0.74)

    rough_rgb = _build_shift_jitter_rgb(luma_detail, rough_g, size, seed=seed, vertical_freq=88.0 if not is_curly else 52.0)

    diff_rgba = np.concatenate([neutral_rgb, alpha_out[..., None]], axis=-1)
    _save_png(out_prefix.with_name(f"{out_prefix.name}_diffuse.png"), diff_rgba, mode="RGBA")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_normal.png"), normal_rgb, mode="RGB")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_roughness.png"), rough_rgb, mode="RGB")


# ---------------------------------------------------------------------------
# 2. ICT Geometry, BVH, Barycentric Binding & Scalp-Hug Helpers
# ---------------------------------------------------------------------------


def _load_ict_data() -> Dict[str, np.ndarray]:
    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float64)
        f_orig = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        bh_orig = np.asarray(d["sub_M_BackHead_orig_v"], dtype=np.int32)
        bh_faces = np.asarray(d["sub_M_BackHead_faces"], dtype=np.int32)
        bh_uv = np.asarray(d["sub_M_BackHead_uv"], dtype=np.float32)
        bh_comp = np.asarray(d["sub_M_BackHead_comp_id"], dtype=np.int8)
        expr_names = [str(x) for x in d["expression_names"].tolist()]
        jaw_idx = expr_names.index("jawOpen")
        jaw_open_delta = np.asarray(d["expression_deltas"][jaw_idx], dtype=np.float64)
        lips_mask = np.asarray(d["mask_lips"], dtype=np.int32) if "mask_lips" in d.files else np.array([], dtype=np.int32)
        upper_lip_mask = np.asarray(d["mask_upper_lip"], dtype=np.int32) if "mask_upper_lip" in d.files else np.array([], dtype=np.int32)
        lower_lip_mask = np.asarray(d["mask_lower_lip"], dtype=np.int32) if "mask_lower_lip" in d.files else np.array([], dtype=np.int32)

    bh_outer_f_mask = np.all(bh_comp[bh_faces] == 0, axis=1)
    face_tris = f_orig[f_faces].astype(np.int32)
    bh_outer_tris = bh_orig[bh_faces[bh_outer_f_mask]].astype(np.int32)
    all_outer_tris = np.concatenate([face_tris, bh_outer_tris], axis=0)

    bh_tri_y = v_neutral[bh_outer_tris, 1].mean(axis=1)
    f_tri_y = v_neutral[face_tris, 1].mean(axis=1)
    cranium_tris = np.concatenate(
        [
            bh_outer_tris[bh_tri_y > -3.5],
            face_tris[f_tri_y > 6.5],
        ],
        axis=0,
    ).astype(np.int32)

    # Domain-split facial hair binding triangles on M_Face (excludes lip opening!)
    f_tc = v_neutral[face_tris].mean(axis=1)
    lip_set = set(int(i) for i in lips_mask.tolist())
    upper_lip_set = set(int(i) for i in upper_lip_mask.tolist())
    lower_lip_set = set(int(i) for i in lower_lip_mask.tolist())

    tri_has_lip = np.array([any(int(vi) in lip_set for vi in t) for t in face_tris], dtype=bool)
    tri_has_ulip = np.array([any(int(vi) in upper_lip_set for vi in t) for t in face_tris], dtype=bool)
    tri_has_llip = np.array([any(int(vi) in lower_lip_set for vi in t) for t in face_tris], dtype=bool)

    # Upper lip / maxilla mustache binding (moves rigidly with philtrum, NOT mandible!)
    upper_beard_mask = (
        (f_tc[:, 1] > -2.85)
        & (f_tc[:, 1] < 0.1)
        & (np.abs(f_tc[:, 0]) < 4.5)
        & (f_tc[:, 2] > 7.5)
        & (~tri_has_llip)
        & (~tri_has_lip)
    )
    # Lower jaw / chin / lower-lip-below-vermilion / sideburn cheek-fade binding
    lower_beard_mask = (
        (f_tc[:, 1] > -10.5)
        & (f_tc[:, 1] < 2.2)
        & (np.abs(f_tc[:, 0]) < 8.4)
        & (f_tc[:, 2] > 0.2)
        & (~tri_has_ulip)
        & (~tri_has_lip)
        & (
            (f_tc[:, 1] < -4.2)  # below lower lip opening -> chin, jaw, neck-line
            | (np.abs(f_tc[:, 0]) > 2.95)  # lateral cheek / sideburn zone outside mouth
        )
    )

    return {
        "v_neutral": v_neutral,
        "all_outer_tris": all_outer_tris,
        "cranium_tris": cranium_tris,
        "face_tris": face_tris,
        "bh_outer_tris": bh_outer_tris,
        "bh_orig": bh_orig,
        "bh_faces": bh_faces,
        "bh_uv": bh_uv,
        "bh_comp": bh_comp,
        "jaw_open_delta": jaw_open_delta,
        "upper_beard_tris": face_tris[upper_beard_mask].astype(np.int32),
        "lower_beard_tris": face_tris[lower_beard_mask].astype(np.int32),
    }


def _build_bvh(verts: np.ndarray, tris: np.ndarray) -> BVHTree:
    pts = [tuple(float(c) for c in row) for row in verts]
    polys = [tuple(int(i) for i in row) for row in tris]
    return BVHTree.FromPolygons(pts, polys, all_triangles=True)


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
        if fi is None:
            fi = 0
        tv = cand_tris[int(fi)]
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
    v0 = verts[tri_verts[:, 0]]
    v1 = verts[tri_verts[:, 1]]
    v2 = verts[tri_verts[:, 2]]
    base = bary[:, 0:1] * v0 + bary[:, 1:2] * v1 + bary[:, 2:3] * v2
    e1 = v1 - v0
    e2 = v2 - v0
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    T = e1 / np.maximum(e1_len, 1e-9)
    n_raw = np.cross(e1, e2)
    N = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
    B = np.cross(N, T)
    scale_ratio = np.clip(e1_len[:, 0] / np.maximum(ref_edge_len, 1e-9), 0.70, 1.35)[:, None]
    offset = (local_offset[:, 0:1] * T + local_offset[:, 1:2] * B + local_offset[:, 2:3] * N) * scale_ratio
    return base + offset


def _anti_clipping_clearance(
    verts: np.ndarray,
    skin_tris: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: BVHTree,
    *,
    min_clearance_cm: float = 0.22,
    head_center: Tuple[float, float, float] = (0.0, 5.2, 0.8),
) -> np.ndarray:
    out = verts.copy()
    hc = np.asarray(head_center, dtype=np.float64)
    for i in range(len(out)):
        p = out[i]
        loc, fn, fi, dist = skin_bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
        if loc is None or fi is None or dist > 2.2:
            continue
        tv = skin_tris[int(fi)]
        n_avg = skin_normals[tv].mean(axis=0)
        n_len = float(np.linalg.norm(n_avg))
        n_avg = np.array([float(fn.x), float(fn.y), float(fn.z)]) if n_len < 1e-8 else (n_avg / n_len)
        q = np.array([float(loc.x), float(loc.y), float(loc.z)])
        signed_d = float(np.dot(p - q, n_avg))
        if signed_d < min_clearance_cm:
            rad_dir = p - hc
            r_len = float(np.linalg.norm(rad_dir))
            if r_len > 1e-6:
                push_dir = 0.65 * n_avg + 0.35 * (rad_dir / r_len)
                push_dir /= max(float(np.linalg.norm(push_dir)), 1e-9)
            else:
                push_dir = n_avg
            out[i] = p + push_dir * (min_clearance_cm - signed_d)
    return out


def _laplacian_smooth_masked(verts: np.ndarray, faces: np.ndarray, weights: np.ndarray, iters: int = 2, lam: float = 0.32) -> np.ndarray:
    """Gentle tangential Laplacian smoothing weighted by per-vertex mask."""
    out = verts.copy()
    n = len(out)
    if iters <= 0 or not np.any(weights > 0.01):
        return out
    adj_sum = np.zeros_like(out)
    adj_cnt = np.zeros(n, dtype=np.float64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    for _ in range(iters):
        adj_sum.fill(0.0)
        adj_cnt.fill(0.0)
        np.add.at(adj_sum, edges[:, 0], out[edges[:, 1]])
        np.add.at(adj_sum, edges[:, 1], out[edges[:, 0]])
        np.add.at(adj_cnt, edges[:, 0], 1.0)
        np.add.at(adj_cnt, edges[:, 1], 1.0)
        valid = adj_cnt > 0.5
        avg = np.where(valid[:, None], adj_sum / np.maximum(adj_cnt[:, None], 1.0), out)
        out += (avg - out) * (weights[:, None] * float(lam))
    return out


def _scalp_hug_forehead_and_temples(
    verts: np.ndarray,
    faces: np.ndarray,
    skin_tris: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: BVHTree,
    *,
    target_lo: float = 0.20,
    max_gap_fh: float = 0.48,
    max_gap_tmp: float = 0.48,
    restrict_upper_roots: bool = False,
    curly_rim_clamp: Optional[float] = None,
    min_clearance_cm: float = 0.20,
    smooth_iters: int = 2,
) -> np.ndarray:
    """Explicit forehead & temple scalp-hug shrink-fit / overhang clamp pass.

    Eliminates floating cap/visor gaps (e.g. legacy MakeHuman ponytail/short) while
    preserving smooth card layering order via monotonic tanh compression.
    """
    out = verts.copy()
    n = len(out)
    pull_w = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p = out[i]
        loc, fn, fi, dist = skin_bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
        if loc is None or fi is None or dist > 6.0:
            continue
        q = np.array([float(loc.x), float(loc.y), float(loc.z)])
        tv = skin_tris[int(fi)]
        n_avg = skin_normals[tv].mean(axis=0)
        n_len = float(np.linalg.norm(n_avg))
        n_avg = np.array([float(fn.x), float(fn.y), float(fn.z)]) if n_len < 1e-8 else (n_avg / n_len)

        qx, qy, qz = float(q[0]), float(q[1]), float(q[2])
        # Ignore hanging long hair below jaw/neck
        if qy < 2.0 and dist > 1.8:
            continue

        w_fh = float(_smoothstep(3.6, 6.8, np.array(qz)) * _smoothstep(4.6, 6.8, np.array(qy)))
        w_tmp = float(
            _smoothstep(4.8, 6.6, np.array(abs(qx)))
            * _smoothstep(0.4, 4.2, np.array(qz))
            * _smoothstep(2.2, 5.2, np.array(qy))
            * _smoothstep(12.8, 10.6, np.array(qy))
        )
        # Also pull overly lifted crown front cap slightly snug if it towers > max_gap_fh
        w_crown_f = float(_smoothstep(10.0, 12.2, np.array(qy)) * _smoothstep(1.5, 5.0, np.array(qz)))
        w_hug = max(w_fh, 0.92 * w_tmp, 0.72 * w_crown_f)

        if restrict_upper_roots:
            # Keep lower flowing long/bob side locks natural while locking upper roots snug
            w_hug *= float(_smoothstep(5.0, 7.2, np.array(qy)))

        if w_hug <= 0.01:
            continue

        rel = p - q
        sd = float(np.dot(rel, n_avg))
        if sd <= target_lo:
            continue

        max_gap = max_gap_fh if w_fh >= w_tmp else max_gap_tmp
        if curly_rim_clamp is not None and qy < 9.8 and qz > 7.2:
            rim_w = float(_smoothstep(9.8, 7.8, np.array(qy)) * _smoothstep(7.2, 8.6, np.array(qz)))
            max_gap = max_gap * (1.0 - rim_w) + curly_rim_clamp * rim_w

        span = max(max_gap - target_lo, 0.12)
        sd_new = target_lo + span * math.tanh((sd - target_lo) / (span * 1.35))
        pull_amt = (sd - sd_new) * w_hug
        if pull_amt > 1e-4:
            rel_len = float(np.linalg.norm(rel))
            if rel_len > 1e-6:
                pull_dir = 0.65 * n_avg + 0.35 * (rel / rel_len)
                pull_dir /= max(float(np.linalg.norm(pull_dir)), 1e-9)
            else:
                pull_dir = n_avg
            out[i] = p - pull_dir * pull_amt
            pull_w[i] = min(1.0, w_hug)

    if smooth_iters > 0 and len(faces) > 0:
        out = _laplacian_smooth_masked(out, faces, pull_w * 0.65, iters=smooth_iters, lam=0.30)

    out = _anti_clipping_clearance(out, skin_tris, skin_normals, skin_bvh, min_clearance_cm=min_clearance_cm)
    return out


# ---------------------------------------------------------------------------
# 3. Arched 3-Vertex-Wide Curved Hair/Beard Ribbon Card Builder
# ---------------------------------------------------------------------------


def _build_ribbon_card(
    centerline: np.ndarray,
    normals: np.ndarray,
    widths: np.ndarray,
    u_range: Tuple[float, float],
    v_range: Tuple[float, float] = (1.0, 0.0),  # V=1 root -> V=0 tip!
    arch_cm: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth arched 3-vertex-wide curved card along `centerline` (S, 3)."""
    s = len(centerline)
    u0, u1 = float(u_range[0]), float(u_range[1])
    um = 0.5 * (u0 + u1)
    v_root, v_tip = float(v_range[0]), float(v_range[1])

    verts = np.empty((s * 3, 3), dtype=np.float64)
    uvs = np.empty((s * 3, 2), dtype=np.float32)

    for i in range(s):
        if i == 0:
            tang = centerline[1] - centerline[0]
        elif i == s - 1:
            tang = centerline[-1] - centerline[-2]
        else:
            tang = centerline[i + 1] - centerline[i - 1]
        t_len = float(np.linalg.norm(tang))
        tang = np.array([0.0, -1.0, 0.0]) if t_len < 1e-8 else (tang / t_len)
        n = normals[i]
        n_len = float(np.linalg.norm(n))
        n = np.array([0.0, 0.0, 1.0]) if n_len < 1e-8 else (n / n_len)
        side = np.cross(n, tang)
        sd_len = float(np.linalg.norm(side))
        if sd_len < 1e-6:
            side = np.cross(np.array([1.0, 0.0, 0.0]), tang)
            sd_len = max(float(np.linalg.norm(side)), 1e-8)
        side /= sd_len

        hw = 0.5 * float(widths[i])
        t_frac = i / max(s - 1, 1)
        v_coord = v_root + (v_tip - v_root) * t_frac
        # Subtle curved cross-section so card looks full from oblique angles
        arch = arch_cm * (1.0 - 0.5 * t_frac)
        c = centerline[i]
        verts[i * 3 + 0] = c - side * hw - n * (arch * 0.45)
        verts[i * 3 + 1] = c + n * (arch * 0.55)
        verts[i * 3 + 2] = c + side * hw - n * (arch * 0.45)
        uvs[i * 3 + 0] = (u0, v_coord)
        uvs[i * 3 + 1] = (um, v_coord)
        uvs[i * 3 + 2] = (u1, v_coord)

    faces = []
    for i in range(s - 1):
        r0 = i * 3
        r1 = (i + 1) * 3
        faces.append([r0 + 0, r0 + 1, r1 + 1])
        faces.append([r0 + 0, r1 + 1, r1 + 0])
        faces.append([r0 + 1, r0 + 2, r1 + 2])
        faces.append([r0 + 1, r1 + 2, r1 + 1])
    return verts, np.asarray(faces, dtype=np.int32), uvs


def _merge_meshes(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not parts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)
    vs, fs, us = [], [], []
    offset = 0
    for v, f, u in parts:
        vs.append(v)
        fs.append(f + offset)
        us.append(u)
        offset += len(v)
    return np.vstack(vs), np.vstack(fs).astype(np.int32), np.vstack(us).astype(np.float32)


def _project_to_skin(
    pt: np.ndarray,
    skin_bvh: BVHTree,
    skin_tris: np.ndarray,
    skin_normals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    loc, fn, fi, dist = skin_bvh.find_nearest(Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
    if loc is None or fi is None:
        return pt.copy(), np.array([0.0, 0.0, 1.0]), 0.0
    tv = skin_tris[int(fi)]
    n = skin_normals[tv].mean(axis=0)
    nl = float(np.linalg.norm(n))
    n = np.array([float(fn.x), float(fn.y), float(fn.z)]) if nl < 1e-8 else (n / nl)
    return np.array([float(loc.x), float(loc.y), float(loc.z)]), n, float(dist)


def _build_snug_scalp_undercap(
    v_neutral: np.ndarray,
    all_outer_tris: np.ndarray,
    skin_normals: np.ndarray,
    *,
    offset_cm: float = 0.24,
    hairline_fn=None,
    u_range: Tuple[float, float] = (0.025, 0.225),
    recess_border: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a snug recessed cranial under-cap from ICT outer skin (zero sawtooth forehead edges!)."""
    if hairline_fn is None:
        hairline_fn = lambda x, y, z: y > (10.9 - 0.042 * (x * x)) or (z < 1.8 and y > 2.2) or (abs(x) > 7.0 and z < 4.5 and y > 4.6)

    tri_pts = v_neutral[all_outer_tris].mean(axis=1)
    keep = np.array([bool(hairline_fn(float(p[0]), float(p[1]), float(p[2]))) for p in tri_pts], dtype=bool)
    ear_excl = (np.abs(tri_pts[:, 0]) > 7.8) & (tri_pts[:, 1] < 5.8) & (tri_pts[:, 2] > -3.5) & (tri_pts[:, 2] < 2.8)
    keep &= ~ear_excl

    kept_tris = all_outer_tris[keep]
    uniq_v, inv = np.unique(kept_tris.ravel(), return_inverse=True)
    cap_faces = inv.reshape(-1, 3).astype(np.int32)
    base_pts = v_neutral[uniq_v]
    base_n = skin_normals[uniq_v]

    # Identify boundary vertices so the perimeter tucks inward cleanly under hair cards
    is_border = np.zeros(len(uniq_v), dtype=bool)
    if recess_border and len(cap_faces) > 0:
        edge_cnt: Dict[Tuple[int, int], int] = {}
        for tri in cap_faces:
            for e0, e1 in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                ek = (e0, e1) if e0 < e1 else (e1, e0)
                edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
        for (e0, e1), cnt in edge_cnt.items():
            if cnt == 1:
                is_border[e0] = True
                is_border[e1] = True

    vert_off = np.where(is_border, 0.08, float(offset_cm))[:, None]
    cap_pts = base_pts + base_n * vert_off

    # Map monotonically into Strip 0's solid dense core (zero sin(az) UV folding or holes!)
    u0, u1 = u_range
    az_norm = (np.arctan2(base_pts[:, 0], np.maximum(np.abs(base_pts[:, 2]), 0.25) * np.sign(base_pts[:, 2] + 1e-6)) / np.pi) * 0.5 + 0.5
    u = np.clip(u0 + (u1 - u0) * (0.18 + 0.64 * az_norm), u0 + 0.015, u1 - 0.015)
    y_norm = np.clip((base_pts[:, 1] - 0.5) / 14.0, 0.0, 1.0)
    v = np.where(is_border, 0.05, 0.42 + 0.52 * y_norm)
    uv = np.stack([u, v], axis=-1).astype(np.float32)
    return cap_pts, cap_faces, uv


# ---------------------------------------------------------------------------
# 4. Outer Wispy Flyaway & Face-Framing Card Layer for Legacy Styles
# ---------------------------------------------------------------------------


def _build_legacy_wisp_layer(
    style_name: str,
    skin_bvh: BVHTree,
    skin_tris: np.ndarray,
    skin_normals: np.ndarray,
    *,
    seed: int = 700,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ~30-42 snug curved flyaway/face-framing wispy cards on Strip 2 & 3."""
    if style_name == "hair_infant_wispy":
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)

    rng = np.random.default_rng(seed)
    cards: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    strip_pool = ((0.515, 0.735), (0.765, 0.985))

    is_longish = style_name in ("hair_long", "hair_bob")
    is_receding = style_name == "hair_receding"
    is_curly = style_name == "hair_curly"
    is_ponytail = style_name == "hair_ponytail"

    # A. Hairline wispy baby-hairs / forehead contour wisps (strictly above eyebrows Y > 6.8!)
    n_fh = 10 if is_receding else (14 if is_longish else 16)
    xs = np.linspace(-6.4, 6.4, n_fh)
    for idx, x0 in enumerate(xs):
        if is_receding and abs(x0) > 2.2 and abs(x0) < 5.6:
            continue
        side_s = 1.0 if x0 >= 0 else -1.0
        y_root = (10.5 if is_receding else 9.7) - 0.042 * (x0 * x0) + float(rng.uniform(-0.22, 0.28))
        z_root = 10.6 - 0.08 * (x0 * x0)
        q0, n0, _ = _project_to_skin(np.array([x0, y_root, z_root]), skin_bvh, skin_tris, skin_normals)

        length = float(rng.uniform(1.6, 2.8)) if (is_ponytail or style_name == "hair_short") else float(rng.uniform(2.2, 4.4))
        if is_receding:
            length *= 0.65
        steps = 7
        cl = np.empty((steps, 3), dtype=np.float64)
        ns = np.empty((steps, 3), dtype=np.float64)
        ws = np.empty(steps, dtype=np.float64)
        w_base = float(rng.uniform(0.75, 1.35)) if not is_curly else float(rng.uniform(1.1, 1.7))

        for s in range(steps):
            t = s / (steps - 1)
            # Sweep gently outward away from center toward temples so eyes/brows stay 100% clear
            dx = side_s * (0.45 + 1.15 * t) * (1.0 if abs(x0) > 1.2 else 0.55)
            dy = -length * (0.28 * t if is_ponytail else 0.58 * t) + (0.35 * t if is_receding else 0.0)
            pt_raw = q0 + np.array([dx, dy, -0.35 * t])
            qs, n_s, _ = _project_to_skin(pt_raw, skin_bvh, skin_tris, skin_normals)
            # Snug hug off forehead: 0.22 -> 0.42 cm (ZERO visor hover!)
            lift = (0.22 if not is_curly else 0.30) + (0.16 + 0.10 * float(rng.random())) * (t ** 1.1)
            cl[s] = qs + n_s * lift
            ns[s] = n_s
            ws[s] = w_base * (1.0 - 0.55 * (t ** 1.3))

        u_rng = strip_pool[1] if (idx % 2 == 0 or is_ponytail) else strip_pool[0]
        cards.append(_build_ribbon_card(cl, ns, ws, u_rng, arch_cm=0.05))

    # B. Face-framing temple & outer side wisps (outside cheekbones |X| >= 7.2)
    n_side = 10 if is_longish else 6
    for side_s in (-1.0, 1.0):
        for k in range(n_side):
            frac = k / max(n_side - 1, 1)
            y_r = 8.4 - frac * 3.8
            z_r = 4.6 - frac * 3.4
            x_r = side_s * (7.6 + 0.3 * float(rng.random()))
            q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, skin_tris, skin_normals)
            length = float(rng.uniform(7.5, 16.5)) if is_longish else float(rng.uniform(2.6, 5.2))
            if style_name == "hair_bob":
                length = min(length, 10.5)
            steps = 9 if is_longish else 7
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(1.05, 1.75))
            wave_p = float(rng.uniform(0.0, 2.0 * np.pi))

            for s in range(steps):
                t = s / (steps - 1)
                if is_longish:
                    p_try = np.array([
                        q0[0] + side_s * (0.55 + 0.65 * t + 0.25 * math.sin(t * 5.0 + wave_p)),
                        q0[1] - length * t,
                        q0[2] - 0.8 * t + 0.45 * math.cos(t * 4.0 + wave_p),
                    ])
                    qs, n_s, d_s = _project_to_skin(p_try, skin_bvh, skin_tris, skin_normals)
                    if d_s < 0.38:
                        cl[s] = qs + n_s * (0.38 + 0.14 * t)
                        ns[s] = n_s
                    else:
                        cl[s] = p_try
                        ns[s] = n_s
                else:
                    p_try = np.array([
                        q0[0] + side_s * (0.20 + 0.25 * t),
                        q0[1] - length * t * 0.72,
                        q0[2] - (0.95 if is_ponytail else 0.55) * t,
                    ])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, skin_tris, skin_normals)
                    cl[s] = qs + n_s * (0.24 + 0.18 * t)
                    ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.50 * (t ** 1.4))

            cards.append(_build_ribbon_card(cl, ns, ws, strip_pool[k % 2], arch_cm=0.07))

    return _merge_meshes(cards)


# ---------------------------------------------------------------------------
# 5. Two New Flagship Portrait Hairstyles: wavy_layered & swept_medium
# ---------------------------------------------------------------------------


def _build_wavy_layered_hair(
    ict: Dict[str, np.ndarray],
    skin_bvh: BVHTree,
    skin_normals: np.ndarray,
    cranium_bvh: BVHTree,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flagship female/teen portrait style: soft off-center part, crown lift, wavy layered cards."""
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    cranium_tris = ict["cranium_tris"]
    rng = np.random.default_rng(4201)

    # Tier 0: Recessed snug scalp under-cap (1.3 cm behind visible hairline so zero sawtooth triangles show!)
    def _wl_hl(x: float, y: float, z: float) -> bool:
        hl_y = 10.90 - 0.044 * (x * x)
        return (y > hl_y) or (z < 1.8 and y > 1.8) or (abs(x) > 7.0 and z < 4.5 and y > 4.4)

    cap_v, cap_f, cap_uv = _build_snug_scalp_undercap(v_neutral, all_outer_tris, skin_normals, offset_cm=0.25, hairline_fn=_wl_hl)
    main_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(cap_v, cap_f, cap_uv)]
    wisp_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    part_x = 0.55  # soft natural slightly off-center part
    strip_dense = (0.015, 0.235)
    strip_mid = (0.265, 0.485)
    strip_frame = (0.515, 0.735)
    strip_wisp = (0.765, 0.985)

    # Tier 1: ~168 lush wide overlapping arched wavy shoulder-length cards radiating around full head
    n_az = 56
    az_vals = np.linspace(-math.pi, math.pi, n_az, endpoint=False)
    for tier in range(3):
        is_outer = tier == 2
        tier_lift = 0.26 + tier * 0.22
        for ai, az in enumerate(az_vals):
            frontness = math.cos(az)
            side_s = 1.0 if math.sin(az) >= 0 else -1.0

            # Leave an organic forehead/face opening so eyes, brows & cheek_ref are 100% clear
            if abs(az) < 0.36 and tier < 2:
                continue
            if abs(az) < 0.28 and tier == 2:
                continue

            # Root sits smoothly along crown/part hugging ICT's skull
            y_r = 13.0 - 0.85 * tier - 1.45 * max(frontness, 0.0) + float(rng.uniform(-0.30, 0.30))
            r_x = 4.9 + 1.4 * (1.0 - max(frontness, 0.0) * 0.45)
            r_z = 5.9
            p_root_guess = np.array([part_x * (1.0 - abs(math.sin(az))) + math.sin(az) * r_x, y_r, math.cos(az) * r_z])
            if abs(az) < 0.78:
                y_hl = 9.95 - 0.044 * ((p_root_guess[0] - part_x) ** 2) + 0.48 * tier
                p_root_guess[1] = min(y_hl + 2.3, 13.6)
                p_root_guess[2] = max(p_root_guess[2], 6.4)
            q_root, n_root, _ = _project_to_skin(p_root_guess, skin_bvh, all_outer_tris, skin_normals)

            # Lush shoulder-length portrait silhouette (longer & fuller so ends never look stubby!)
            base_len = 28.5 - 5.5 * max(frontness, 0.0) - (3.0 if tier == 2 else (1.0 if tier == 1 else 0.0))
            if abs(az) < 0.72:
                base_len = 21.5 + 2.5 * tier
            length = base_len + float(rng.uniform(-1.6, 2.2))

            steps = 14
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = (4.4 if tier == 0 else (3.6 if tier == 1 else 2.4)) * float(rng.uniform(0.90, 1.12))
            wave_phase = float(rng.uniform(0.0, 2.0 * math.pi)) + ai * 0.35
            wave_amp = (0.34 + 0.24 * tier) * (1.0 - 0.32 * max(frontness, 0.0))
            crown_lift = (0.48 if abs(az) < 1.2 else 0.34) * (1.0 + 0.22 * tier)

            for s in range(steps):
                t = s / (steps - 1)
                lat_sweep = math.sin(az)
                wave_lat = wave_amp * math.sin(t * 2.2 * math.pi + wave_phase) * (t ** 0.8)
                wave_fb = wave_amp * 0.65 * math.cos(t * 1.9 * math.pi + wave_phase + 0.6) * (t ** 0.9)

                if abs(az) < 1.15:
                    spread_x = side_s * (1.35 * (t ** 0.68) + 1.15 * max(0.0, 1.0 - abs(az) / 1.15) * (t ** 0.5))
                else:
                    spread_x = lat_sweep * (1.1 + 1.4 * t)

                p_try = np.array([
                    q_root[0] + spread_x + wave_lat * 0.72,
                    q_root[1] - length * (t ** 1.02),
                    q_root[2] - (1.8 * max(frontness, 0.0) * (t ** 0.85)) + wave_fb,
                ])
                if p_try[1] < -11.0:
                    sh_t = (-11.0 - p_try[1]) / 6.0
                    p_try[0] += side_s * 1.25 * sh_t
                    p_try[2] -= 1.3 * sh_t

                qs, n_s, d_s = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                if p_try[1] > 4.8:
                    hug_lift = min(tier_lift + 0.14 * (1.0 - t), 0.56 if frontness > 0.35 else 0.74)
                    if s == 0:
                        hug_lift = min(hug_lift, 0.30 + 0.10 * tier)
                    cl[s] = qs + n_s * max(hug_lift, 0.24)
                    ns[s] = n_s
                elif p_try[1] > -10.5 and abs(az) < 1.15:
                    min_x = 7.9 + 0.42 * tier
                    if abs(p_try[0]) < min_x and p_try[2] > 1.0:
                        p_try[0] = side_s * min_x
                    if d_s < 0.42:
                        qs2, n_s2, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                        cl[s] = qs2 + n_s2 * (0.42 + 0.20 * tier)
                        ns[s] = n_s2
                    else:
                        cl[s] = p_try
                        ns[s] = n_s
                else:
                    min_d = 0.34 + 0.20 * tier
                    if d_s < min_d or float(np.dot(p_try - qs, n_s)) < min_d:
                        cl[s] = qs + n_s * min_d
                    else:
                        cl[s] = p_try
                    ns[s] = n_s

                if s <= 1 and abs(az) >= 0.36:
                    cl[s, 1] += crown_lift * 0.24 * (1.0 - s * 0.5)
                ws[s] = w_base * (1.0 - 0.28 * (t ** 1.7))

            if tier == 0:
                main_parts.append(_build_ribbon_card(cl, ns, ws, strip_dense, arch_cm=0.16))
            elif tier == 1:
                main_parts.append(_build_ribbon_card(cl, ns, ws, strip_mid if ai % 3 != 0 else strip_dense, arch_cm=0.14))
            else:
                wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_frame if ai % 2 == 0 else strip_wisp, arch_cm=0.09))

    # Tier 2: Extra delicate crown flyaways & front face-framing wisps
    for side_s in (-1.0, 1.0):
        for k in range(8):
            frac = k / 7.0
            x_r = side_s * (2.5 + frac * 4.4)
            y_r = 9.95 - 0.045 * (x_r * x_r) + float(rng.uniform(-0.15, 0.25))
            z_r = 10.6 - 0.08 * (x_r * x_r)
            q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
            steps = 8
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(0.95, 1.50))
            len_w = float(rng.uniform(4.2, 8.5))
            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([
                    q0[0] + side_s * (1.2 + 2.4 * frac) * t,
                    q0[1] - len_w * (0.42 * t + 0.58 * t * t),
                    q0[2] - 1.9 * t,
                ])
                if p_try[1] < 5.0 and abs(p_try[0]) < 7.6:
                    p_try[0] = side_s * 7.6
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                cl[s] = qs + n_s * (0.24 + 0.18 * t)
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.58 * (t ** 1.4))
            wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_wisp if k % 2 == 0 else strip_frame, arch_cm=0.05))

    main_v, main_f, main_uv = _merge_meshes(main_parts)
    wisp_v, wisp_f, wisp_uv = _merge_meshes(wisp_parts)

    main_v = _scalp_hug_forehead_and_temples(
        main_v, main_f, all_outer_tris, skin_normals, skin_bvh,
        target_lo=0.22, max_gap_fh=0.50, max_gap_tmp=0.55, restrict_upper_roots=True, min_clearance_cm=0.22,
    )
    wisp_v = _scalp_hug_forehead_and_temples(
        wisp_v, wisp_f, all_outer_tris, skin_normals, skin_bvh,
        target_lo=0.24, max_gap_fh=0.58, max_gap_tmp=0.62, restrict_upper_roots=True, min_clearance_cm=0.24,
    )
    return main_v, main_f, main_uv, wisp_v, wisp_f, wisp_uv


def _build_swept_medium_hair(
    ict: Dict[str, np.ndarray],
    skin_bvh: BVHTree,
    skin_normals: np.ndarray,
    cranium_bvh: BVHTree,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flagship male portrait style: side-parted swept-back medium layered volume, hugging forehead."""
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    rng = np.random.default_rng(4301)

    # Tier 0: Recessed masculine scalp under-cap (~1.4 cm behind visible hairline -> zero zigzag teeth!)
    def _sm_hl(x: float, y: float, z: float) -> bool:
        hl_y = 11.40 - 0.040 * (x * x)
        return (y > hl_y) or (z < 1.4 and y > 2.2) or (abs(x) > 7.1 and z < 4.2 and y > 4.4)

    cap_v, cap_f, cap_uv = _build_snug_scalp_undercap(v_neutral, all_outer_tris, skin_normals, offset_cm=0.22, hairline_fn=_sm_hl)
    main_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(cap_v, cap_f, cap_uv)]
    wisp_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    part_x = -3.1  # natural masculine left-of-viewer side part
    strip_dense = (0.015, 0.235)
    strip_mid = (0.265, 0.485)
    strip_frame = (0.515, 0.735)
    strip_wisp = (0.765, 0.985)

    # Tier 1A: Lush dense overlapping swept-back / side-swept crown volume (128 wide arched cards)
    n_top_rows = 8
    n_top_cols = 16
    for ri in range(n_top_rows):
        rf = ri / max(n_top_rows - 1, 1)  # 0=front hairline -> 1=crown/rear
        z_row = 8.8 - rf * 12.2
        for ci in range(n_top_cols):
            cf = ci / max(n_top_cols - 1, 1)  # 0=right side (-X) -> 1=left side (+X)
            x_r = -6.8 + cf * 13.6 + float(rng.uniform(-0.28, 0.28))
            y_r = 14.5 - 0.055 * (x_r * x_r) - 0.045 * (z_row * z_row)
            q_root, n_root, _ = _project_to_skin(np.array([x_r, y_r, z_row]), skin_bvh, all_outer_tris, skin_normals)

            sweep_dir = 1.0 if x_r >= part_x else -1.0
            length = float(rng.uniform(6.4, 9.2)) * (0.90 if ri == 0 else 1.0)
            steps = 9
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(2.8, 3.8))
            # Soft rounded masculine volume on crown vault (snug hairline ri==0, fuller mid-crown!)
            lift_peak = (0.48 + 0.34 * (1.0 - rf * 0.45) * (1.0 - 0.50 * abs(cf - 0.52))) if (1 <= ri <= 4) else (0.38 + 0.26 * (1.0 - rf * 0.45) * (1.0 - 0.55 * abs(cf - 0.52)))

            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([
                    q_root[0] + sweep_dir * (1.5 + 1.9 * (1.0 - rf)) * t + 0.20 * math.sin(t * 3.5 + ci),
                    q_root[1] + 0.52 * math.sin(t * math.pi * 0.9) * (1.0 - rf * 0.5) - length * 0.40 * (t ** 1.35),
                    q_root[2] - length * 0.88 * t,
                ])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                lift = 0.24 + lift_peak * (0.38 + 0.62 * math.sin(t * math.pi * 0.82))
                if ri == 0 and s <= 2:
                    lift = min(lift, 0.34 + 0.04 * s)
                cl[s] = qs + n_s * lift
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.26 * (t ** 1.5))

            if ri % 2 == 0 or ci % 3 == 0:
                main_parts.append(_build_ribbon_card(cl, ns, ws, strip_dense, arch_cm=0.14))
            else:
                main_parts.append(_build_ribbon_card(cl, ns, ws, strip_mid, arch_cm=0.12))

    # Tier 1B: Tapered dense sides & back nape cards (84 arched cards)
    n_side_az = 42
    for row in range(2):
        for ai in range(n_side_az):
            az = math.radians(46.0) + (2.0 * math.pi - math.radians(92.0)) * (ai / max(n_side_az - 1, 1))
            side_x = math.sin(az)
            fb_z = math.cos(az)
            y_r = 9.4 - row * 2.9 + float(rng.uniform(-0.25, 0.25))
            p_guess = np.array([side_x * 7.8, y_r, fb_z * 8.2 - 0.4])
            q_root, n_root, _ = _project_to_skin(p_guess, skin_bvh, all_outer_tris, skin_normals)
            length = (7.2 - row * 1.4) + (2.0 if fb_z < -0.2 else 0.0) + float(rng.uniform(-0.6, 0.8))
            steps = 7
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(2.5, 3.4))

            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([
                    q_root[0] - (0.30 * side_x if y_r < 5.0 else 0.0) * t,
                    q_root[1] - length * t * 0.92,
                    q_root[2] - (1.8 if fb_z > 0.0 else 0.8) * t,
                ])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                lift = (0.24 + 0.18 * (1.0 - t) + 0.12 * row)
                if p_try[1] < 0.0:
                    lift = max(0.18, lift * 0.82)
                cl[s] = qs + n_s * lift
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.36 * (t ** 1.4))

            main_parts.append(_build_ribbon_card(cl, ns, ws, strip_dense if row == 0 else strip_mid, arch_cm=0.11))

    # Tier 2: Smooth dense overlapping hairline & temple card row (eliminates ALL sawtooth edges!)
    n_hl_row = 34
    for k in range(n_hl_row):
        kf = k / max(n_hl_row - 1, 1)
        az = math.radians(-82.0 + kf * 164.0)  # wraps right temple -> center forehead -> left temple
        x_r = math.sin(az) * 7.1
        y_r = 10.45 - 0.038 * (x_r * x_r) + 0.14 * math.sin(k * 1.3)
        z_r = math.cos(az) * 8.0 + 2.4
        q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
        sweep = 1.0 if x_r >= part_x else -1.0
        len_w = float(rng.uniform(2.6, 4.0))
        steps = 7
        cl = np.empty((steps, 3), dtype=np.float64)
        ns = np.empty((steps, 3), dtype=np.float64)
        ws = np.empty(steps, dtype=np.float64)
        w_base = float(rng.uniform(1.6, 2.3))
        for s in range(steps):
            t = s / (steps - 1)
            # Sweeps smoothly back/up along hairline contour while lower temple side tapers to meet sideburns
            if abs(az) > 1.05:
                temp_drop = len_w * 0.72 + max(0.0, (abs(az) - 1.05) / 0.38) * 3.1
                p_try = np.array([q0[0], max(2.8, q0[1] - temp_drop * t), q0[2] - 1.6 * t])
            else:
                p_try = np.array([
                    q0[0] + sweep * (1.5 * t + 0.35 * t * t),
                    q0[1] + 0.65 * t - 0.15 * (t * t),
                    q0[2] - 1.65 * t,
                ])
            qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
            cl[s] = qs + n_s * (0.22 + 0.20 * math.sin(t * math.pi * 0.85))
            ns[s] = n_s
            ws[s] = w_base * (1.0 - 0.38 * (t ** 1.4))
        main_parts.append(_build_ribbon_card(cl, ns, ws, strip_mid if k % 2 == 0 else strip_dense, arch_cm=0.07))

    # Tier 2C: Tapered preauricular temple sideburn wisps reaching down to Y=+2.8cm to meet beard sideburns
    for side_s in (-1.0, 1.0):
        for sb_i in range(4):
            y_r = 6.2 - sb_i * 0.55
            z_r = 4.6 + sb_i * 0.12
            x_r = side_s * 7.05
            q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
            steps = 5
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(0.95, 1.35))
            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([q0[0], max(2.8, q0[1] - (2.6 + 0.4 * sb_i) * t), q0[2] - 0.55 * t])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                cl[s] = qs + n_s * (0.14 + 0.10 * (1.0 - t))
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.55 * (t ** 1.3))
            wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_frame if sb_i % 2 == 0 else strip_wisp, arch_cm=0.04))

    # Tier 2B: Loose diagonal swept forehead locks (18 soft tapered wisps breaking up hairline!)
    for k in range(18):
        kf = k / 17.0
        x_r = -5.4 + kf * 10.8
        y_r = 10.65 - 0.032 * (x_r * x_r) + 0.18 * math.sin(k * 1.9)
        z_r = 10.1 - 0.08 * (x_r * x_r)
        q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
        sweep = 1.0 if x_r >= part_x else -1.0
        len_w = float(rng.uniform(3.2, 5.2))
        steps = 8
        cl = np.empty((steps, 3), dtype=np.float64)
        ns = np.empty((steps, 3), dtype=np.float64)
        ws = np.empty(steps, dtype=np.float64)
        w_base = float(rng.uniform(1.4, 2.2))
        for s in range(steps):
            t = s / (steps - 1)
            p_try = np.array([
                q0[0] + sweep * (2.2 * t + 0.6 * t * t),
                q0[1] - len_w * (0.54 * t - 0.06 * t * t),
                q0[2] - 0.65 * t,
            ])
            p_try[1] = max(p_try[1], 7.15)
            qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
            cl[s] = qs + n_s * (0.24 + 0.22 * math.sin(t * math.pi * 0.85))
            ns[s] = n_s
            ws[s] = w_base * (1.0 - 0.48 * (t ** 1.3))
        wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_frame if k % 2 == 0 else strip_mid, arch_cm=0.06))

    # Outer crown & temple flyaways
    for k in range(24):
        az = math.radians(-165.0 + k * (330.0 / 23.0))
        y_r = 11.4 + 1.8 * math.cos(az * 0.8) + float(rng.uniform(-0.8, 0.8))
        p_g = np.array([math.sin(az) * 7.2, y_r, math.cos(az) * 7.6 - 0.2])
        q0, n0, _ = _project_to_skin(p_g, skin_bvh, all_outer_tris, skin_normals)
        steps = 6
        cl = np.empty((steps, 3), dtype=np.float64)
        ns = np.empty((steps, 3), dtype=np.float64)
        ws = np.empty(steps, dtype=np.float64)
        w_base = float(rng.uniform(0.9, 1.4))
        for s in range(steps):
            t = s / (steps - 1)
            sw_x = 1.0 if q0[0] >= part_x else -1.0
            p_try = np.array([q0[0] + sw_x * 0.9 * t, max(q0[1] - 2.6 * t, 7.2 if q0[2] > 5.0 else -3.0), q0[2] - 2.8 * t])
            qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
            cl[s] = qs + n_s * (0.28 + 0.28 * t)
            ns[s] = n_s
            ws[s] = w_base * (1.0 - 0.62 * (t ** 1.3))
        wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_wisp, arch_cm=0.05))

    main_v, main_f, main_uv = _merge_meshes(main_parts)
    wisp_v, wisp_f, wisp_uv = _merge_meshes(wisp_parts)

    main_v = _scalp_hug_forehead_and_temples(
        main_v, main_f, all_outer_tris, skin_normals, skin_bvh,
        target_lo=0.22, max_gap_fh=0.58, max_gap_tmp=0.52, min_clearance_cm=0.22,
    )
    wisp_v = _scalp_hug_forehead_and_temples(
        wisp_v, wisp_f, all_outer_tris, skin_normals, skin_bvh,
        target_lo=0.24, max_gap_fh=0.62, max_gap_tmp=0.56, min_clearance_cm=0.24,
    )
    return main_v, main_f, main_uv, wisp_v, wisp_f, wisp_uv


# ---------------------------------------------------------------------------
# 6. Legacy MakeHuman Style Rebuilder (with Cranial Z-Fit + Scalp-Hug + Wisps)
# ---------------------------------------------------------------------------


def _clear_blender_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_obj_clean(obj_path: Path) -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"Failed to import mesh from {obj_path}")
    if len(objs) > 1:
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def _extract_triangulated_mesh_with_uv(obj: bpy.types.Object) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.active
        v_map: Dict[Tuple[int, int, int], int] = {}
        verts_out: List[List[float]] = []
        uvs_out: List[List[float]] = []
        faces_out: List[List[int]] = []
        for f in bm.faces:
            tri_idx = []
            for loop in f.loops:
                vi = loop.vert.index
                u, v = (float(loop[uv_layer].uv.x), float(loop[uv_layer].uv.y)) if uv_layer is not None else (0.0, 0.0)
                key = (vi, int(round(u * 100000)), int(round(v * 100000)))
                idx = v_map.get(key)
                if idx is None:
                    idx = len(verts_out)
                    v_map[key] = idx
                    co = loop.vert.co
                    verts_out.append([float(co.x), float(co.y), float(co.z)])
                    uvs_out.append([u, v])
                tri_idx.append(idx)
            faces_out.append(tri_idx)
        return (
            np.asarray(verts_out, dtype=np.float64),
            np.asarray(faces_out, dtype=np.int32),
            np.asarray(uvs_out, dtype=np.float32),
        )
    finally:
        bm.free()


def _drop_stray_islands(v: np.ndarray, f: np.ndarray, uv: np.ndarray, min_faces: int = 18) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_to_f: Dict[Tuple[int, int, int], List[int]] = {}
    for fi_idx, tri in enumerate(f):
        for vi in tri:
            co = v[int(vi)]
            vk = (int(round(co[0] * 1000)), int(round(co[1] * 1000)), int(round(co[2] * 1000)))
            v_to_f.setdefault(vk, []).append(fi_idx)
    parent = list(range(len(f)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for flist in v_to_f.values():
        if len(flist) > 1:
            r0 = _find(flist[0])
            for fi_other in flist[1:]:
                r1 = _find(fi_other)
                if r0 != r1:
                    parent[r1] = r0
    comp_sizes: Dict[int, int] = {}
    for fi_idx in range(len(f)):
        r = _find(fi_idx)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    keep_comp = np.array([comp_sizes[_find(fi_idx)] >= min_faces for fi_idx in range(len(f))], dtype=bool)
    if np.any(~keep_comp) and int(keep_comp.sum()) > 100:
        f = f[keep_comp]
        used_v, inv = np.unique(f.ravel(), return_inverse=True)
        return v[used_v], inv.reshape(-1, 3).astype(np.int32), uv[used_v]
    return v, f, uv


def _save_hair_npz(
    style_name: str,
    main_v: np.ndarray,
    main_f: np.ndarray,
    main_uv: np.ndarray,
    wisp_v: np.ndarray,
    wisp_f: np.ndarray,
    wisp_uv: np.ndarray,
    v_neutral: np.ndarray,
    cranium_tris: np.ndarray,
    cranium_bvh: BVHTree,
    *,
    is_wispy: bool = False,
    diffuse_tex: Optional[str] = None,
    normal_tex: Optional[str] = None,
    roughness_tex: Optional[str] = None,
) -> float:
    tv, bw, lo, rel = _bind_to_canonical_triangles(main_v, v_neutral, cranium_tris, cranium_bvh)
    recon = _evaluate_binding(tv, bw, lo, rel, v_neutral)
    max_err = float(np.max(np.linalg.norm(recon - main_v, axis=1)))
    if max_err > 1e-4:
        raise RuntimeError(f"{style_name} binding error too high: {max_err:.6e} cm")

    payload: Dict[str, np.ndarray] = {
        "name": np.array(style_name),
        "part_type": np.array("hair"),
        "tri_verts": tv,
        "bary": bw,
        "local_offset": lo,
        "ref_edge_len": rel,
        "faces": main_f.astype(np.int32),
        "uv": main_uv.astype(np.float32),
        "diffuse_tex": np.array(diffuse_tex or f"{style_name}_diffuse.png"),
        "normal_tex": np.array(normal_tex or f"{style_name}_normal.png"),
        "roughness_tex": np.array(roughness_tex or f"{style_name}_roughness.png"),
        "is_wispy": np.array(bool(is_wispy)),
    }

    if len(wisp_v) > 0 and len(wisp_f) > 0:
        wtv, wbw, wlo, wrel = _bind_to_canonical_triangles(wisp_v, v_neutral, cranium_tris, cranium_bvh)
        wrecon = _evaluate_binding(wtv, wbw, wlo, wrel, v_neutral)
        w_err = float(np.max(np.linalg.norm(wrecon - wisp_v, axis=1)))
        if w_err > 1e-4:
            raise RuntimeError(f"{style_name} wisp binding error too high: {w_err:.6e} cm")
        payload.update(
            {
                "wisp_tri_verts": wtv,
                "wisp_bary": wbw,
                "wisp_local_offset": wlo,
                "wisp_ref_edge_len": wrel,
                "wisp_faces": wisp_f.astype(np.int32),
                "wisp_uv": wisp_uv.astype(np.float32),
                "wisp_diffuse_tex": np.array("hair_card_v4_diffuse.png"),
                "wisp_normal_tex": np.array("hair_card_v4_normal.png"),
                "wisp_roughness_tex": np.array("hair_card_v4_roughness.png"),
            }
        )

    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_ATT_DIR / f"{style_name}.npz", **payload)
    return max_err


def _print_gap_stats(label: str, pts: np.ndarray, skin_bvh: BVHTree, skin_tris: np.ndarray, skin_normals: np.ndarray) -> None:
    sds = []
    for p in pts:
        if p[2] > 4.2 and p[1] > 5.8:
            q, n, d = _project_to_skin(p, skin_bvh, skin_tris, skin_normals)
            if d < 5.0:
                sds.append(float(np.dot(p - q, n)))
    if sds:
        arr = np.asarray(sds, dtype=np.float32)
        print(f"    fh_gap(n={len(arr):4d}): p50={np.percentile(arr,50):.2f} p95={np.percentile(arr,95):.2f} max={arr.max():.2f} cm")


def _rebuild_legacy_style(
    style_name: str,
    folder: str,
    obj_name: str,
    tex_name: str,
    ict: Dict[str, np.ndarray],
    skin_bvh: BVHTree,
    skin_normals: np.ndarray,
    cranium_bvh: BVHTree,
    *,
    subsurf_levels: int = 1,
    lap_iters: int = 4,
    lap_lambda: float = 0.38,
    crown_lift_cm: float = 0.38,
    z_shift_cm: float = 0.0,
    width_mult: float = 1.05,
    min_clearance_cm: float = 0.22,
    max_gap_fh: float = 0.48,
    max_gap_tmp: float = 0.48,
    restrict_upper_roots: bool = False,
    curly_rim_clamp: Optional[float] = None,
    trim_bob_y_cm: Optional[float] = None,
    recede_temples: bool = False,
    infant_wispy: bool = False,
    is_curly: bool = False,
    seed: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    cranium_tris = ict["cranium_tris"]

    bh_outer_v = np.unique(ict["bh_orig"][ict["bh_faces"][np.all(ict["bh_comp"][ict["bh_faces"]] == 0, axis=1)]])
    scalp_pts = v_neutral[bh_outer_v[v_neutral[bh_outer_v, 1] > 4.0]]
    ict_crown_y = float(scalp_pts[:, 1].max())
    ict_scalp_w = float(np.percentile(scalp_pts[:, 0], 99) - np.percentile(scalp_pts[:, 0], 1))
    ict_scalp_z_min = float(np.percentile(scalp_pts[:, 2], 1))
    fh_top_pts = v_neutral[ict["face_tris"].ravel()]
    fh_top_pts = fh_top_pts[(fh_top_pts[:, 1] > 9.0) & (np.abs(fh_top_pts[:, 0]) < 3.5)]
    ict_fh_top_z = float(np.percentile(fh_top_pts[:, 2], 98))
    ict_skull_z_depth = ict_fh_top_z - ict_scalp_z_min

    _clear_blender_scene()
    obj = _import_obj_clean(MH_HAIR_DIR / folder / obj_name)

    if subsurf_levels > 0:
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.subdivision_type = "CATMULL_CLARK"
        sub.levels = subsurf_levels
        sub.render_levels = subsurf_levels
        sub.uv_smooth = "PRESERVE_BOUNDARIES"
        sub.boundary_smooth = "PRESERVE_CORNERS"
        bpy.ops.object.modifier_apply(modifier=sub.name)

    if lap_iters > 0:
        sm = obj.modifiers.new(name="SmoothFair", type="SMOOTH")
        sm.factor = float(min(max(lap_lambda, 0.15), 0.55))
        sm.iterations = int(lap_iters)
        bpy.ops.object.modifier_apply(modifier=sm.name)

    bpy.ops.object.shade_smooth()
    v_raw, f_raw, uv_raw = _extract_triangulated_mesh_with_uv(obj)

    y_max_raw = float(v_raw[:, 1].max())
    cap_mask = v_raw[:, 1] > (y_max_raw - 1.25)
    cap_pts = v_raw[cap_mask]
    cap_w = max(float(np.percentile(cap_pts[:, 0], 98) - np.percentile(cap_pts[:, 0], 2)), 1e-4)
    s_h = (ict_scalp_w * width_mult) / cap_w
    v_fit = v_raw * s_h

    # Cranial vault mask (excludes rear hanging ponytail tail when measuring skull Z bounds!)
    v_fit[:, 1] += (ict_crown_y + crown_lift_cm) - float(v_fit[:, 1].max())
    vault_mask = v_fit[:, 1] > (ict_crown_y - 3.6)
    vault_z = v_fit[vault_mask, 2]
    vault_z_med = float(np.median(vault_z))
    if style_name == "hair_ponytail":
        # Exclude rearward hanging tail strands from cranial vault depth calculation
        vault_mask = vault_mask & (v_fit[:, 2] > (vault_z_med - 6.0))
        vault_z = v_fit[vault_mask, 2]
    vz_min = float(np.percentile(vault_z, 2))
    vz_max = float(np.percentile(vault_z, 98))
    vz_depth = max(vz_max - vz_min, 1e-4)

    # Gently match front-to-back cranial depth to ICT's skull so cap does not jut out like a visor
    z_scale = float(np.clip((ict_skull_z_depth * 0.96) / vz_depth, 0.80, 1.02))
    z_pivot = 0.5 * (vz_min + vz_max)
    if style_name == "hair_ponytail":
        # Scale mainly cranial vertices forward of tail tie
        cw = _smoothstep(vz_min - 2.0, vz_min + 2.5, v_fit[:, 2])
        v_fit[:, 2] = v_fit[:, 2] * (1.0 - cw) + (z_pivot + (v_fit[:, 2] - z_pivot) * z_scale) * cw
    else:
        v_fit[:, 2] = z_pivot + (v_fit[:, 2] - z_pivot) * z_scale

    vault_z_after = v_fit[vault_mask, 2]
    target_z_mid = 0.5 * (ict_scalp_z_min + ict_fh_top_z) + z_shift_cm
    v_fit[:, 2] += target_z_mid - 0.5 * (float(np.percentile(vault_z_after, 2)) + float(np.percentile(vault_z_after, 98)))

    if trim_bob_y_cm is not None:
        y_hinge = -1.5
        span = max(y_hinge - float(trim_bob_y_cm), 1.0)
        below = v_fit[:, 1] < y_hinge
        if np.any(below):
            dy = y_hinge - v_fit[below, 1]
            y_new = y_hinge - span * np.tanh(dy / 14.0)
            t_hem = np.clip((y_hinge - y_new) / span, 0.0, 1.0)
            v_fit[below, 1] = y_new
            v_fit[below, 0] *= 1.0 - 0.08 * t_hem
            v_fit[below, 2] += 0.55 * t_hem

    if recede_temples:
        rec_zone = (np.abs(v_fit[:, 0]) > 2.6) & (v_fit[:, 2] > 4.2) & (v_fit[:, 1] > 6.8)
        if np.any(rec_zone):
            p_x = np.abs(v_fit[rec_zone, 0])
            p_y = v_fit[rec_zone, 1]
            p_z = v_fit[rec_zone, 2]
            tw = (
                np.clip((p_x - 2.6) / 2.2, 0.0, 1.0)
                * np.clip((p_z - 4.2) / 3.5, 0.0, 1.0)
                * np.clip((12.5 - p_y) / 3.0, 0.0, 1.0)
            )
            v_fit[rec_zone, 2] = p_z - tw * 2.65
            v_fit[rec_zone, 1] = p_y + tw * 0.65

    if infant_wispy:
        low_side = v_fit[:, 1] < 6.0
        if np.any(low_side):
            w_l = np.clip((6.0 - v_fit[low_side, 1]) / 4.0, 0.0, 1.0)
            v_fit[low_side, 1] += w_l * 1.15
        crown_c = np.array([0.0, 6.2, 0.6])
        v_fit = crown_c + (v_fit - crown_c) * np.array([0.93, 0.93, 0.94])

    v_fit, f_raw, uv_raw = _drop_stray_islands(v_fit, f_raw, uv_raw, min_faces=18)

    if style_name == "hair_short":
        ear_side = (np.abs(v_fit[:, 0]) > 7.6) & (v_fit[:, 1] < 6.5)
        if np.any(ear_side):
            ew = np.clip((np.abs(v_fit[ear_side, 0]) - 7.6) / 2.2, 0.0, 1.0) * np.clip((6.5 - v_fit[ear_side, 1]) / 3.0, 0.0, 1.0)
            v_fit[ear_side, 0] -= np.sign(v_fit[ear_side, 0]) * ew * 0.72

    # Critical Phase 2 Fix: Forehead & temple scalp-hug shrink-fit / overhang clamp!
    v_fit = _scalp_hug_forehead_and_temples(
        v_fit,
        f_raw,
        all_outer_tris,
        skin_normals,
        skin_bvh,
        target_lo=0.08 if infant_wispy else (0.26 if is_curly else 0.20),
        max_gap_fh=max_gap_fh,
        max_gap_tmp=max_gap_tmp,
        restrict_upper_roots=restrict_upper_roots,
        curly_rim_clamp=curly_rim_clamp,
        min_clearance_cm=min_clearance_cm,
        smooth_iters=2 if not infant_wispy else 1,
    )

    # Outer wispy flyaway & face-framing card layer
    wisp_v, wisp_f, wisp_uv = _build_legacy_wisp_layer(style_name, skin_bvh, all_outer_tris, skin_normals, seed=seed)
    if len(wisp_v) > 0:
        wisp_v = _scalp_hug_forehead_and_temples(
            wisp_v, wisp_f, all_outer_tris, skin_normals, skin_bvh,
            target_lo=0.22, max_gap_fh=max_gap_fh + 0.08, max_gap_tmp=max_gap_tmp + 0.08,
            restrict_upper_roots=restrict_upper_roots, min_clearance_cm=min_clearance_cm, smooth_iters=1,
        )

    max_err = _save_hair_npz(
        style_name, v_fit, f_raw, uv_raw, wisp_v, wisp_f, wisp_uv,
        v_neutral, cranium_tris, cranium_bvh, is_wispy=infant_wispy,
    )
    _generate_legacy_strand_textures(
        MH_HAIR_DIR / folder / tex_name,
        OUT_TEX_DIR / style_name,
        is_infant_wispy=infant_wispy,
        is_curly=is_curly,
        size=TEX_SIZE,
        seed=seed + 19,
    )

    print(f"  [{style_name:18s}] V={len(v_fit):5d}+{len(wisp_v):4d}w F={len(f_raw):5d}+{len(wisp_f):4d}w z_sc={z_scale:.2f} err={max_err:.1e} ({time.perf_counter()-t0:.1f}s)")
    _print_gap_stats(style_name, v_fit, skin_bvh, all_outer_tris, skin_normals)

    if len(wisp_v) > 0:
        ao_v, ao_f, _ = _merge_meshes([(v_fit, f_raw, uv_raw), (wisp_v, wisp_f, wisp_uv)])
    else:
        ao_v, ao_f = v_fit, f_raw
    return ao_v, ao_f


# ---------------------------------------------------------------------------
# 7. Per-Style 2048x2048 Forehead/Temple Hair AO Masks (strictly zero on cheek_ref)
# ---------------------------------------------------------------------------


def _bake_hair_ao_mask(
    style_key: str,
    hair_v: np.ndarray,
    hair_f: np.ndarray,
    xyz_lo: np.ndarray,
    valid_lo: np.ndarray,
    cheek_guard_lo: np.ndarray,
    *,
    strength: float = 1.0,
) -> None:
    hair_bvh = _build_bvh(hair_v, hair_f)
    res = xyz_lo.shape[0]
    ao = np.zeros((res, res), dtype=np.float32)

    rays = (
        Vector((0.35, 0.75, 0.55)).normalized(),
        Vector((0.0, 0.85, 0.52)).normalized(),
        Vector((-0.35, 0.75, 0.55)).normalized(),
    )

    ys, xs = np.nonzero((valid_lo > 0.5) & (xyz_lo[..., 1] > 1.9) & (xyz_lo[..., 2] > -1.0) & (cheek_guard_lo > 0.01))
    for y_i, x_i in zip(ys.tolist(), xs.tolist()):
        px, py, pz = float(xyz_lo[y_i, x_i, 0]), float(xyz_lo[y_i, x_i, 1]), float(xyz_lo[y_i, x_i, 2])
        p = Vector((px, py, pz))
        _, _, _, dist = hair_bvh.find_nearest(p, 2.4)
        occ_prox = math.exp(-((float(dist) / 0.90) ** 2)) if dist is not None else 0.0
        ray_hits = 0.0
        for rd in rays:
            origin = p + rd * 0.06
            loc, _, _, rdist = hair_bvh.ray_cast(origin, rd, 3.5)
            if loc is not None and rdist is not None:
                ray_hits += math.exp(-((float(rdist) / 2.2) ** 2))
        occ_ray = ray_hits / len(rays)
        val = max(occ_prox, 0.85 * occ_ray)
        # Soft vertical gate keeps AO concentrated on forehead/temples/upper cheeks
        val *= float(_smoothstep(2.0, 3.8, np.array(py)))
        ao[y_i, x_i] = val * float(strength)

    # Upsample cleanly to 2048x2048, blur softly, and apply full-res zero-spill cheek_ref guard
    ao_sm = _gaussian_blur(ao, 3.2)
    ao_2k = _resize_bilinear(ao_sm, FACE_MASK_SIZE, FACE_MASK_SIZE)
    cheek_2k = _load_gray_resized(OUT_MASKS_DIR / "cheek_ref.png", FACE_MASK_SIZE)
    # Dilated guard guarantees STRICTLY 0.0 inside cheek_ref!
    cheek_guard_2k = 1.0 - np.clip(_gaussian_blur(cheek_2k, 10.0) * 4.0, 0.0, 1.0)
    cheek_guard_2k[cheek_2k > 0.004] = 0.0
    ao_2k = np.clip(ao_2k * cheek_guard_2k, 0.0, 1.0)
    _save_png(OUT_MASKS_DIR / f"hair_ao_{style_key}.png", ao_2k, mode="L")
    leak = float(ao_2k[cheek_2k > 0.5].max()) if np.any(cheek_2k > 0.5) else 0.0
    print(f"    hair_ao_{style_key}.png: max={ao_2k.max():.2f}, cheek_ref_max={leak:.5f}")


# ---------------------------------------------------------------------------
# 8. Four Male Facial Hair / Beard Packs (Concave J-Curve + Two-Layer Groom)
# ---------------------------------------------------------------------------


def _beard_density_field(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mode: str = "full",
    edge_noise: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared anatomical facial-hair growth density returning `(mustache_env, lower_env)`.

    Follows exact ICT mandible border (zero vertical neck bib!), carves natural lower-lip
    side indentations around the soul patch, clears `cheek_ref` via a concave J-curve,
    and bridges softly into temple hair in front of the ear tragus.
    """
    ax = np.abs(x)
    nz = 0.0 if edge_noise is None else edge_noise

    # Shared mandibular neckline hugging jawbone underside (eliminates neck/throat bib!)
    jaw_bot_y = -8.35 + 0.115 * (ax ** 2)
    jaw_back_z = 6.50 - 0.56 * ax
    neck_y_fade = _smoothstep(jaw_bot_y - 0.55, jaw_bot_y + 0.65, y)
    neck_z_fade = _smoothstep(jaw_back_z - 0.85, jaw_back_z + 0.65, z)
    mandible_clip = neck_y_fade * neck_z_fade

    # Natural bare-skin lower-lip side indentations flanking the central soul patch
    lip_dip = 1.0 - 0.86 * np.exp(-((((ax - 1.72) / 0.72) ** 2) + (((y + 4.95) / 0.58) ** 2)))

    # Ear tragus mask so beard & sideburns stay cleanly preauricular
    not_ear = 1.0 - _smoothstep(6.95, 7.55, ax) * (1.0 - _smoothstep(3.2, 4.8, z))

    # 1. Refined arched mustache hugging upper lip contour (zero flat bar across philtrum)
    y_must_top = -1.66 - 0.13 * (ax ** 1.65) + 0.10 * nz
    y_must_bot = -2.36 - 0.15 * (ax ** 1.60)
    must_lat = 1.0 - _smoothstep(2.05, 3.35, ax)
    must_y = _smoothstep(y_must_bot - 0.24, y_must_bot + 0.18, y) * (
        1.0 - _smoothstep(y_must_top - 0.30, y_must_top + 0.34, y)
    )
    phil_dip = 1.0 - 0.24 * np.exp(-((x / 0.52) ** 2))
    mustache_env = np.clip(must_lat * must_y * _smoothstep(8.2, 9.8, z) * phil_dip, 0.0, 1.0)

    if mode == "goatee":
        # Rounded chin contour + feathered soul patch + narrow curved mouth-corner connectors
        chin_r = np.hypot(x / 2.25, (y + 6.35) / 1.75)
        chin_env = 1.0 - _smoothstep(0.62, 1.06, chin_r + 0.06 * nz)
        soul_env = np.exp(-(((x / 0.82) ** 2) + (((y + 4.95) / 0.65) ** 2)))
        conn_x = 2.84 + 0.24 * np.exp(-(((y + 3.55) / 1.35) ** 2))
        conn_env = (
            0.72
            * np.exp(-(((ax - conn_x) / 0.38) ** 2))
            * _smoothstep(-5.85, -4.65, y)
            * (1.0 - _smoothstep(-2.50, -1.85, y))
        )
        lower_env = np.clip(
            np.maximum(chin_env, np.maximum(soul_env * 0.90, conn_env))
            * lip_dip
            * mandible_clip
            * _smoothstep(6.2, 8.2, z),
            0.0,
            1.0,
        )
        return mustache_env, lower_env

    # 2. Concave J-curve cheek-line clearing cheek_ref (wide smooth feathered fade, zero vertical cliff!)
    cheek_y_lim = (
        -3.35
        + 1.15 * _smoothstep(3.6, 5.7, ax)
        + 4.10 * _smoothstep(5.3, 7.2, ax)
        + 0.30 * nz
    )
    cheek_fade = 1.0 - _smoothstep(cheek_y_lim - 1.50, cheek_y_lim + 0.55, y)

    # Tapered preauricular sideburn bridge extending softly up to Y = +3.4 cm to meet temple hair
    sideburn_bridge = (
        _smoothstep(5.65, 6.45, ax)
        * (1.0 - _smoothstep(6.85, 7.35, ax))
        * _smoothstep(2.1, 3.4, z)
        * (1.0 - _smoothstep(4.6, 5.9, z))
        * _smoothstep(-2.4, -0.1, y)
        * (1.0 - _smoothstep(1.9, 3.5, y))
        * 0.62
    )

    # Keep mouth opening clean while allowing soul patch right under lower lip
    mouth_excl = 1.0 - (
        (1.0 - _smoothstep(2.40, 3.25, ax))
        * _smoothstep(-4.85, -4.25, y)
        * (1.0 - _smoothstep(-2.30, -1.65, y))
    )
    side_fade = 1.0 - _smoothstep(6.95, 7.65, ax)
    base_jaw = cheek_fade * mouth_excl * mandible_clip * side_fade
    lower_env = np.clip(np.maximum(base_jaw, sideburn_bridge) * lip_dip * not_ear, 0.0, 1.0)
    return mustache_env, lower_env


def _generate_stubble_underlays() -> None:
    with np.load(UV_LOOKUP_PATH, allow_pickle=False) as d:
        xyz_1k = np.asarray(d["xyz"], dtype=np.float32)
        valid_1k = np.asarray(d["skin_valid"], dtype=np.float32)
    xyz = _resize_bilinear(xyz_1k, FACE_MASK_SIZE, FACE_MASK_SIZE)
    valid = _resize_bilinear(valid_1k, FACE_MASK_SIZE, FACE_MASK_SIZE)
    lips_2k = _load_gray_resized(OUT_MASKS_DIR / "lips.png", FACE_MASK_SIZE)
    cheek_2k = _load_gray_resized(OUT_MASKS_DIR / "cheek_ref.png", FACE_MASK_SIZE)

    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]

    # Strict zero-spill guards off lip vermilion & cheek_ref (J-curve already clears cheek_ref!)
    lip_guard = 1.0 - np.clip(_gaussian_blur(lips_2k, 3.2) * 2.2, 0.0, 1.0)
    cheek_guard = 1.0 - np.clip(_gaussian_blur(cheek_2k, 8.0) * 4.0, 0.0, 1.0)
    cheek_guard[cheek_2k > 0.004] = 0.0

    # Organic 2D edge breakup noise (eliminates smooth geometric lines)
    rng = np.random.default_rng(8801)
    n_edge = _gaussian_blur(rng.standard_normal((FACE_MASK_SIZE // 8, FACE_MASK_SIZE // 8)).astype(np.float32), 2.5)
    n_edge = _resize_bilinear(n_edge, FACE_MASK_SIZE, FACE_MASK_SIZE)
    n_edge = np.clip(n_edge / max(float(n_edge.std()), 1e-4), -2.0, 2.0) * 0.5

    # Crisp 2K anisotropic directional micro-whisker strokes (vertical follicle dashes, NOT flat gray blur!)
    raw_dash = rng.random((FACE_MASK_SIZE, FACE_MASK_SIZE), dtype=np.float32)
    dots = np.clip((raw_dash - 0.72) * 3.8, 0.0, 1.0)
    dashes = _convolve_1d_axis(dots, _gaussian_kernel_1d(1.4), axis=0)
    dashes = _convolve_1d_axis(dashes, _gaussian_kernel_1d(0.35), axis=1)
    dashes = np.clip(dashes * 2.1, 0.0, 1.0)

    fol_dots = np.clip((rng.random((FACE_MASK_SIZE, FACE_MASK_SIZE), dtype=np.float32) - 0.62) * 2.8, 0.0, 1.0)
    fol_med = _gaussian_blur(rng.random((FACE_MASK_SIZE // 4, FACE_MASK_SIZE // 4)).astype(np.float32), 1.6)
    fol_med = _resize_bilinear(fol_med, FACE_MASK_SIZE, FACE_MASK_SIZE)

    whisker_light = np.clip(0.18 * fol_med + 0.52 * dashes + 0.30 * fol_dots, 0.0, 1.0)
    whisker_dense = np.clip(0.56 + 0.30 * dashes + 0.14 * fol_dots, 0.0, 1.0)

    must_full, low_full = _beard_density_field(x, y, z, "full", edge_noise=n_edge)
    must_goa, low_goa = _beard_density_field(x, y, z, "goatee", edge_noise=n_edge)
    full_env = np.maximum(must_full, low_full)
    goatee_env = np.maximum(must_goa, low_goa)

    # Extra smooth organic feathering along cheek-line & neck fades
    stubble_light = np.clip(_gaussian_blur(full_env, 5.0) * whisker_light * valid * lip_guard * cheek_guard * 0.96, 0.0, 1.0)
    stubble_full = np.clip(_gaussian_blur(full_env, 5.0) * whisker_dense * valid * lip_guard * cheek_guard, 0.0, 1.0)
    stubble_goatee = np.clip(_gaussian_blur(goatee_env, 4.5) * whisker_dense * valid * lip_guard * cheek_guard, 0.0, 1.0)

    for fn, arr in (
        ("stubble_light.png", stubble_light),
        ("stubble_full.png", stubble_full),
        ("stubble_goatee.png", stubble_goatee),
    ):
        _save_png(OUT_MASKS_DIR / fn, arr, mode="L")
        leak = float(arr[cheek_2k > 0.5].max()) if np.any(cheek_2k > 0.5) else 0.0
        print(f"    {fn}: max={arr.max():.2f}, cheek_ref_max={leak:.5f}")


def _extract_subdivided_beard_shell(
    v_neutral: np.ndarray,
    skin_normals: np.ndarray,
    domain_tris: np.ndarray,
    density_vals: np.ndarray,
    *,
    min_density: float = 0.06,
    base_off_cm: float = 0.03,
    peak_off_cm: float = 0.11,
    is_full: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract & 1-level subdivide a continuous conforming beard shell with feathered Strip-0 UVs."""
    tri_d = density_vals[domain_tris].mean(axis=1)
    kept = domain_tris[tri_d > min_density]
    if len(kept) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)

    uniq_v, inv = np.unique(kept.ravel(), return_inverse=True)
    local_f = inv.reshape(-1, 3).astype(np.int32)
    local_v = v_neutral[uniq_v].copy()
    local_n = skin_normals[uniq_v].copy()
    local_d = np.clip(density_vals[uniq_v], 0.0, 1.0).astype(np.float64)

    # 1-level midpoint triangle subdivision (pure NumPy, smooths contours & preserves exact boundaries!)
    edge_mid: Dict[Tuple[int, int], int] = {}
    new_v = local_v.tolist()
    new_n = local_n.tolist()
    new_d = local_d.tolist()

    def _get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        mi = edge_mid.get(key)
        if mi is not None:
            return mi
        mi = len(new_v)
        edge_mid[key] = mi
        new_v.append(((local_v[a] + local_v[b]) * 0.5).tolist())
        nm = local_n[a] + local_n[b]
        nml = float(np.linalg.norm(nm))
        new_n.append((nm / max(nml, 1e-8)).tolist())
        new_d.append(float(0.5 * (local_d[a] + local_d[b])))
        return mi

    sub_f = []
    for tri in local_f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ab, bc, ca = _get_mid(a, b), _get_mid(b, c), _get_mid(c, a)
        sub_f.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])

    sv = np.asarray(new_v, dtype=np.float64)
    sn = np.asarray(new_n, dtype=np.float64)
    sd = np.asarray(new_d, dtype=np.float64)
    sf = np.asarray(sub_f, dtype=np.int32)

    # Sculpted thickness: outer perimeter hugs tight (base_off_cm), interior lifts smoothly
    chin_full = 1.0
    if is_full:
        chin_full = 0.65 + 0.55 * _smoothstep(-4.8, -7.8, sv[:, 1]) * (1.0 - _smoothstep(1.8, 4.6, np.abs(sv[:, 0])))
    off = base_off_cm + (peak_off_cm - base_off_cm) * (sd ** 0.9) * chin_full
    sv_out = sv + sn * off[:, None]

    # Map U smoothly across jaw width & V=0.02..0.64 (short/goatee) or 0.78 (full) proportional to d_edge
    u = 0.038 + 0.175 * (0.5 + 0.46 * np.sin(sv[:, 0] * 0.92 + sv[:, 1] * 0.10))
    v_span = 0.76 if is_full else 0.62
    v = 0.02 + v_span * (np.clip(sd, 0.0, 1.0) ** 0.78)
    uv = np.stack([u, v], axis=-1).astype(np.float32)
    return sv_out, sf, uv


def _build_beard_cards_style(
    style_name: str,
    ict: Dict[str, np.ndarray],
    skin_bvh: BVHTree,
    skin_normals: np.ndarray,
    upper_bvh: BVHTree,
    lower_bvh: BVHTree,
    *,
    seed: int = 9001,
) -> None:
    """Two-layer domain-split beard: skin-showing feathered Strip-0 shell + fine flowing whisker cards."""
    t0 = time.perf_counter()
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    upper_tris = ict["upper_beard_tris"]
    lower_tris = ict["lower_beard_tris"]
    jaw_delta = ict["jaw_open_delta"]
    rng = np.random.default_rng(seed)

    strip_full = (0.265, 0.485)
    strip_fine = (0.515, 0.735)
    strip_fade = (0.765, 0.985)

    is_short = style_name == "beard_short"
    is_goatee = style_name == "beard_goatee"
    is_full = style_name == "beard_full"
    mode = "goatee" if is_goatee else "full"

    # Evaluate shared anatomical mandible + J-curve + lip-dip density field
    must_d, low_d = _beard_density_field(v_neutral[:, 0], v_neutral[:, 1], v_neutral[:, 2], mode)

    # --- Sub-layer A: Translucent skin-showing subdivided conforming shell (NO neck bib, NO solid patch!) ---
    if is_full:
        u_sh_v, u_sh_f, u_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, upper_tris, must_d, min_density=0.09, base_off_cm=0.022, peak_off_cm=0.14, is_full=False
        )
        l_sh_v, l_sh_f, l_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, lower_tris, low_d, min_density=0.09, base_off_cm=0.025, peak_off_cm=0.34, is_full=True
        )
    elif is_goatee:
        u_sh_v, u_sh_f, u_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, upper_tris, must_d, min_density=0.10, base_off_cm=0.018, peak_off_cm=0.070, is_full=False
        )
        l_sh_v, l_sh_f, l_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, lower_tris, low_d, min_density=0.10, base_off_cm=0.018, peak_off_cm=0.075, is_full=False
        )
    else:
        u_sh_v, u_sh_f, u_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, upper_tris, must_d, min_density=0.10, base_off_cm=0.018, peak_off_cm=0.065, is_full=False
        )
        l_sh_v, l_sh_f, l_sh_uv = _extract_subdivided_beard_shell(
            v_neutral, skin_normals, lower_tris, low_d, min_density=0.10, base_off_cm=0.018, peak_off_cm=0.065, is_full=False
        )

    upper_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(u_sh_v, u_sh_f, u_sh_uv)] if len(u_sh_v) > 0 else []
    lower_parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [(l_sh_v, l_sh_f, l_sh_uv)] if len(l_sh_v) > 0 else []

    def _keep_lower_point(pt: np.ndarray) -> bool:
        m_env, l_env = _beard_density_field(
            np.array([pt[0]]), np.array([pt[1]]), np.array([pt[2]]), mode
        )
        return float(l_env[0]) >= (0.20 if is_full else 0.24)

    # --- Sub-layer B: Fine directional shingle whisker cards ---
    # 1. Mustache: 2 neat curved arched rows strictly bound to upper_beard_tris
    must_rows = (
        (0.0, 26, 0.48, 0.72, 0.14 if not is_full else 0.20),
        (-0.28, 24, 0.42, 0.62, 0.16 if not is_full else 0.24),
    )
    for row_i, (y_shift, cols, l_lo, l_hi, lift_tip) in enumerate(must_rows):
        for ci in range(cols):
            frac = ((ci + 0.5 * (row_i % 2)) / cols) * 2.0 - 1.0
            x0 = frac * 2.85 + float(rng.uniform(-0.04, 0.04))
            y0 = -1.78 - 0.13 * (abs(x0) ** 1.65) + y_shift + float(rng.uniform(-0.03, 0.03))
            z0 = 12.1 - 0.42 * (abs(frac) ** 1.3)
            q0, n0, _ = _project_to_skin(np.array([x0, y0, z0]), upper_bvh, upper_tris, skin_normals)
            if q0[1] > -1.60 or q0[1] < -2.48:
                continue
            side_s = 1.0 if x0 >= 0 else -1.0
            length = float(rng.uniform(l_lo, l_hi)) * (1.20 if is_full else 0.92)
            steps = 5
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(0.46, 0.66)) if is_full else float(rng.uniform(0.32, 0.48))
            for s in range(steps):
                t = s / (steps - 1)
                p_try = q0 + np.array([side_s * (0.26 + 0.30 * abs(frac)) * t, -length * 0.72 * t, -0.08 * t])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                cl[s] = qs + n_s * (0.035 + (lift_tip - 0.035) * t)
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.48 * (t ** 1.3))
            u_rng = strip_fine if abs(frac) < 0.72 else strip_fade
            upper_parts.append(_build_ribbon_card(cl, ns, ws, u_rng, arch_cm=0.025))

    # 2. Lower beard / goatee distinct anatomical profiles
    if is_goatee:
        # ~240 organic vertically-jittered overlapping whisker cards (eliminates horizontal ladder stripes!)
        row_ys = (-4.95, -5.55, -6.15, -6.75, -7.35)
        for ri, yr in enumerate(row_ys):
            half_w = 1.45 if ri == 0 else (2.05 if ri in (1, 2) else 1.75)
            cols = 34 if ri in (1, 2, 3) else 24
            for ci in range(cols):
                frac = ((ci + 0.5 * (ri % 2)) / cols) * 2.0 - 1.0
                x0 = frac * half_w + float(rng.uniform(-0.10, 0.10))
                y0 = yr + float(rng.uniform(-0.34, 0.34))
                q0, n0, _ = _project_to_skin(np.array([x0, y0, 11.2]), lower_bvh, lower_tris, skin_normals)
                if not _keep_lower_point(q0) or q0[1] > -4.68:
                    continue
                length = float(rng.uniform(0.75, 1.22))
                steps = 5
                cl = np.empty((steps, 3), dtype=np.float64)
                ns = np.empty((steps, 3), dtype=np.float64)
                ws = np.empty(steps, dtype=np.float64)
                w_base = float(rng.uniform(0.32, 0.54))
                for s in range(steps):
                    t = s / (steps - 1)
                    jaw_y_lim = -8.35 + 0.115 * (q0[0] ** 2)
                    y_next = max(q0[1] - length * t, jaw_y_lim - 0.10)
                    p_try = np.array([q0[0] + 0.04 * x0 * t, y_next, q0[2] - 0.14 * (t * t if ri >= 3 else 0.0)])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                    cl[s] = qs + n_s * (0.024 + 0.075 * t)
                    ns[s] = n_s
                    ws[s] = w_base * (1.0 - 0.48 * (t ** 1.3))
                lower_parts.append(_build_ribbon_card(cl, ns, ws, strip_fine if abs(frac) < 0.70 else strip_fade, arch_cm=0.02))
        for side_s in (-1.0, 1.0):
            for k in range(20):
                frac = k / 19.0
                y0 = -2.55 - frac * 2.95 + float(rng.uniform(-0.18, 0.18))
                x0 = side_s * (2.84 + 0.24 * math.exp(-(((y0 + 3.55) / 1.35) ** 2))) + float(rng.uniform(-0.08, 0.08))
                q0, n0, _ = _project_to_skin(np.array([x0, y0, 10.6]), lower_bvh, lower_tris, skin_normals)
                if not _keep_lower_point(q0):
                    continue
                steps = 4
                cl = np.empty((steps, 3), dtype=np.float64)
                ns = np.empty((steps, 3), dtype=np.float64)
                ws = np.empty(steps, dtype=np.float64)
                w_base = float(rng.uniform(0.30, 0.46))
                for s in range(steps):
                    t = s / (steps - 1)
                    p_try = q0 + np.array([-side_s * 0.08 * t, -0.68 * t, -0.04 * t])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                    cl[s] = qs + n_s * (0.024 + 0.055 * t)
                    ns[s] = n_s
                    ws[s] = w_base * (1.0 - 0.46 * t)
                lower_parts.append(_build_ribbon_card(cl, ns, ws, strip_fade, arch_cm=0.015))
    elif is_short:
        # ~450 vertically-jittered overlapping fine whisker cards (zero horizontal stripes, zero neck bib!)
        n_rows = 6
        for ri in range(n_rows):
            rf = ri / max(n_rows - 1, 1)
            cols = 78
            for ci in range(cols):
                ang = (((ci + 0.5 * (ri % 2)) / cols) * 2.0 - 1.0) * 1.38 + float(rng.uniform(-0.018, 0.018))
                side_s = 1.0 if ang >= 0 else -1.0
                ax_norm = abs(ang) / 1.38
                x_est = math.sin(ang) * 7.0
                ax_est = abs(x_est)
                y_top = float(-3.35 + 1.15 * _smoothstep(3.6, 5.7, np.array(ax_est)) + 4.10 * _smoothstep(5.3, 7.2, np.array(ax_est)))
                y_bot = -8.35 + 0.115 * (ax_est ** 2)
                y0 = y_top - 0.25 - rf * max(y_top - 0.25 - y_bot, 0.8) + float(rng.uniform(-0.32, 0.32))
                z_est = math.cos(ang) * 9.8 + 1.2 * (1.0 - ax_norm)
                q0, n0, _ = _project_to_skin(np.array([x_est, y0, z_est]), lower_bvh, lower_tris, skin_normals)
                if not _keep_lower_point(q0):
                    continue
                if abs(q0[0]) > 2.45 and abs(q0[0]) < 5.30 and q0[1] > -1.95:
                    continue
                if abs(q0[0]) < 2.85 and q0[1] > -4.68:
                    continue

                is_fade_row = ri == 0 or (abs(q0[0]) < 2.3 and q0[1] > -5.5)
                length = float(rng.uniform(0.76, 1.18)) * (0.78 if is_fade_row else 1.0)
                w_base = float(rng.uniform(0.42, 0.72))
                steps = 4
                cl = np.empty((steps, 3), dtype=np.float64)
                ns = np.empty((steps, 3), dtype=np.float64)
                ws = np.empty(steps, dtype=np.float64)
                for s in range(steps):
                    t = s / (steps - 1)
                    jaw_y_lim = -8.35 + 0.115 * (q0[0] ** 2)
                    y_next = max(q0[1] - length * t, jaw_y_lim - 0.12)
                    p_try = np.array([q0[0] + side_s * 0.05 * t, y_next, q0[2] - 0.08 * t])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                    cl[s] = qs + n_s * (0.024 + 0.068 * t)
                    ns[s] = n_s
                    ws[s] = w_base * (1.0 - 0.46 * (t ** 1.35))
                u_rng = strip_fade if is_fade_row else (strip_fine if (ci + ri) % 3 != 0 else strip_fade)
                lower_parts.append(_build_ribbon_card(cl, ns, ws, u_rng, arch_cm=0.022))

        # Soft sideburn bridge cards up to Y=+3.4cm meeting swept_medium temple wisps
        for side_s in (-1.0, 1.0):
            for ri in range(4):
                for ci in range(4):
                    x_e = side_s * (6.15 + ci * 0.24 + float(rng.uniform(-0.08, 0.08)))
                    y_e = 0.8 + ri * 0.72 + float(rng.uniform(-0.22, 0.22))
                    q0, n0, _ = _project_to_skin(np.array([x_e, y_e, 4.4]), lower_bvh, lower_tris, skin_normals)
                    if not _keep_lower_point(q0):
                        continue
                    steps = 4
                    cl = np.empty((steps, 3), dtype=np.float64)
                    ns = np.empty((steps, 3), dtype=np.float64)
                    ws = np.empty(steps, dtype=np.float64)
                    for s in range(steps):
                        t = s / (steps - 1)
                        p_try = q0 + np.array([0.0, -0.78 * t, -0.06 * t])
                        qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                        cl[s] = qs + n_s * (0.022 + 0.042 * t)
                        ns[s] = n_s
                        ws[s] = 0.44 * (1.0 - 0.45 * t)
                    lower_parts.append(_build_ribbon_card(cl, ns, ws, strip_fade, arch_cm=0.015))
    else:
        # beard_full: ~500 vertically-jittered flowing multi-tier shingle cards sculpting full jaw & chin
        n_rows = 8
        for ri in range(n_rows):
            rf = ri / max(n_rows - 1, 1)
            cols = 72
            for ci in range(cols):
                ang = (((ci + 0.5 * (ri % 2)) / cols) * 2.0 - 1.0) * 1.38 + float(rng.uniform(-0.018, 0.018))
                side_s = 1.0 if ang >= 0 else -1.0
                ax_norm = abs(ang) / 1.38
                x_est = math.sin(ang) * 7.0
                ax_est = abs(x_est)
                y_top = float(-3.35 + 1.15 * _smoothstep(3.6, 5.7, np.array(ax_est)) + 4.10 * _smoothstep(5.3, 7.2, np.array(ax_est)))
                y_bot = -8.35 + 0.115 * (ax_est ** 2)
                y0 = y_top - 0.25 - rf * max(y_top - 0.25 - y_bot, 0.9) + float(rng.uniform(-0.34, 0.34))
                z_est = math.cos(ang) * 9.8 + 1.2 * (1.0 - ax_norm)
                q0, n0, _ = _project_to_skin(np.array([x_est, y0, z_est]), lower_bvh, lower_tris, skin_normals)
                if not _keep_lower_point(q0):
                    continue
                if abs(q0[0]) > 2.45 and abs(q0[0]) < 5.30 and q0[1] > -1.95:
                    continue
                if abs(q0[0]) < 2.85 and q0[1] > -4.68:
                    continue

                is_fade_row = ri == 0 or (abs(q0[0]) < 2.4 and q0[1] > -5.5)
                is_deep_jaw = rf >= 0.42 and abs(q0[0]) < 4.8
                chin_boost = 1.0 + 0.36 * (1.0 - ax_norm) * float(_smoothstep(-5.2, -7.8, np.array(y0)))
                length = float(rng.uniform(1.15, 2.05)) * chin_boost * (0.62 if is_fade_row else 1.0)
                lift_b = 0.05 + 0.10 * rf
                lift_t = 0.14 if is_fade_row else (0.20 + 0.18 * rf)
                w_base = float(rng.uniform(0.70, 1.20))
                steps = 6
                cl = np.empty((steps, 3), dtype=np.float64)
                ns = np.empty((steps, 3), dtype=np.float64)
                ws = np.empty(steps, dtype=np.float64)
                for s in range(steps):
                    t = s / (steps - 1)
                    jaw_y_lim = -8.35 + 0.115 * (q0[0] ** 2)
                    # Gently tuck lower jaw tips under the chin contour rather than hanging onto vertical throat
                    under_pull = -0.34 * (t * t) if q0[1] < -6.4 else -0.06 * t
                    y_next = max(q0[1] - length * t, jaw_y_lim - 0.55)
                    p_try = np.array([q0[0] + side_s * 0.08 * t, y_next, q0[2] + under_pull])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                    cl[s] = qs + n_s * (lift_b + (lift_t - lift_b) * t)
                    ns[s] = n_s
                    ws[s] = w_base * (1.0 - 0.44 * (t ** 1.35))
                if is_fade_row:
                    u_rng = strip_fade
                elif is_deep_jaw and (ci + ri) % 2 == 0:
                    u_rng = strip_full
                else:
                    u_rng = strip_fine if (ci + ri) % 2 == 0 else strip_fade
                lower_parts.append(_build_ribbon_card(cl, ns, ws, u_rng, arch_cm=0.055))

        # Soft sideburn bridge cards up to Y=+3.4cm meeting swept_medium temple wisps
        for side_s in (-1.0, 1.0):
            for ri in range(4):
                for ci in range(4):
                    x_e = side_s * (6.15 + ci * 0.24 + float(rng.uniform(-0.08, 0.08)))
                    y_e = 0.8 + ri * 0.72 + float(rng.uniform(-0.22, 0.22))
                    q0, n0, _ = _project_to_skin(np.array([x_e, y_e, 4.4]), lower_bvh, lower_tris, skin_normals)
                    if not _keep_lower_point(q0):
                        continue
                    steps = 4
                    cl = np.empty((steps, 3), dtype=np.float64)
                    ns = np.empty((steps, 3), dtype=np.float64)
                    ws = np.empty(steps, dtype=np.float64)
                    for s in range(steps):
                        t = s / (steps - 1)
                        p_try = q0 + np.array([0.0, -0.92 * t, -0.08 * t])
                        qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                        cl[s] = qs + n_s * (0.04 + 0.08 * t)
                        ns[s] = n_s
                        ws[s] = 0.60 * (1.0 - 0.42 * t)
                    lower_parts.append(_build_ribbon_card(cl, ns, ws, strip_fine if ri < 2 else strip_fade, arch_cm=0.025))

    uv_all_u, uf_all_u, uuv_u = _merge_meshes(upper_parts)
    uv_all_l, uf_all_l, uuv_l = _merge_meshes(lower_parts)

    tv_u, bw_u, lo_u, rel_u = _bind_to_canonical_triangles(uv_all_u, v_neutral, upper_tris, upper_bvh)
    tv_l, bw_l, lo_l, rel_l = _bind_to_canonical_triangles(uv_all_l, v_neutral, lower_tris, lower_bvh)

    beard_v, beard_f, beard_uv = _merge_meshes([(uv_all_u, uf_all_u, uuv_u), (uv_all_l, uf_all_l, uuv_l)])
    tv = np.vstack([tv_u, tv_l]).astype(np.int32)
    bw = np.vstack([bw_u, bw_l]).astype(np.float32)
    lo = np.vstack([lo_u, lo_l]).astype(np.float32)
    rel = np.concatenate([rel_u, rel_l]).astype(np.float32)

    recon = _evaluate_binding(tv, bw, lo, rel, v_neutral)
    max_err = float(np.max(np.linalg.norm(recon - beard_v, axis=1)))
    if max_err > 1e-4:
        raise RuntimeError(f"{style_name} binding error too high: {max_err:.6e} cm")

    v_open = v_neutral + jaw_delta
    recon_open = _evaluate_binding(tv, bw, lo, rel, v_open)
    dy_all = recon_open[:, 1] - recon[:, 1]
    n_u = len(uv_all_u)
    must_dy = float(dy_all[:n_u].mean())
    chin_mask = recon[n_u:, 1] < -5.2
    chin_dy = float(dy_all[n_u:][chin_mask].mean()) if np.any(chin_mask) else 0.0

    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_ATT_DIR / f"{style_name}.npz",
        name=np.array(style_name),
        part_type=np.array("beard"),
        tri_verts=tv,
        bary=bw,
        local_offset=lo,
        ref_edge_len=rel,
        faces=beard_f.astype(np.int32),
        uv=beard_uv.astype(np.float32),
        diffuse_tex=np.array("beard_v4_diffuse.png"),
        normal_tex=np.array("beard_v4_normal.png"),
        roughness_tex=np.array("beard_v4_roughness.png"),
        is_wispy=np.array(False),
    )
    print(
        f"  [{style_name:18s}] V={len(beard_v):5d} F={len(beard_f):5d} err={max_err:.1e} "
        f"jawOpen: must_dy={must_dy:+.2f}cm chin_dy={chin_dy:+.2f}cm  ({time.perf_counter()-t0:.1f}s)"
    )


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    t_all = time.perf_counter()
    print("=== Blender 5.3 Plan 3 (v4) Phase 2 Hair Cards, Forehead AO & Facial Hair ===")
    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Procedural 1024x1024 multi-strand atlases (hair_card_v4 & beard_v4)
    print("\n[1/5] Generating 1024x1024 multi-strand hair & beard atlases...")
    h_diff, h_norm, h_rough = _generate_procedural_strand_atlas(OUT_TEX_DIR / "hair_card_v4", is_beard=False, size=TEX_SIZE, seed=202702)
    _generate_procedural_strand_atlas(OUT_TEX_DIR / "beard_v4", is_beard=True, size=TEX_SIZE, seed=202799)
    # Also save style-matched texture packs for the 2 new flagship portrait styles
    for new_st in ("hair_wavy_layered", "hair_swept_medium"):
        _save_png(OUT_TEX_DIR / f"{new_st}_diffuse.png", h_diff, mode="RGBA")
        _save_png(OUT_TEX_DIR / f"{new_st}_normal.png", h_norm, mode="RGB")
        _save_png(OUT_TEX_DIR / f"{new_st}_roughness.png", h_rough, mode="RGB")
    print("  saved hair_card_v4_*, beard_v4_*, hair_wavy_layered_*, hair_swept_medium_*")

    # 2. Load ICT canonical geometry & build BVHs
    ict = _load_ict_data()
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    cranium_tris = ict["cranium_tris"]
    skin_normals = _compute_vertex_normals(v_neutral, all_outer_tris)
    skin_bvh = _build_bvh(v_neutral, all_outer_tris)
    cranium_bvh = _build_bvh(v_neutral, cranium_tris)
    upper_bvh = _build_bvh(v_neutral, ict["upper_beard_tris"])
    lower_bvh = _build_bvh(v_neutral, ict["lower_beard_tris"])

    ao_meshes: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}

    # 3. Rebuild & scalp-hug all 7 legacy styles + outer wispy flyaways
    print("\n[2/5] Rebuilding 7 legacy hairstyles with forehead/temple scalp-hug + wisp cards...")
    legacy_cfgs = [
        dict(
            style_name="hair_long", folder="long01", obj_name="long01.obj", tex_name="long01_diffuse.png",
            subsurf_levels=1, lap_iters=4, lap_lambda=0.35, crown_lift_cm=0.40, z_shift_cm=0.05,
            width_mult=1.06, min_clearance_cm=0.24, max_gap_fh=0.50, max_gap_tmp=0.54,
            restrict_upper_roots=True, seed=101,
        ),
        dict(
            style_name="hair_bob", folder="long01", obj_name="long01.obj", tex_name="long01_diffuse.png",
            subsurf_levels=1, lap_iters=4, lap_lambda=0.36, crown_lift_cm=0.40, z_shift_cm=0.05,
            width_mult=1.06, min_clearance_cm=0.24, max_gap_fh=0.50, max_gap_tmp=0.54,
            restrict_upper_roots=True, trim_bob_y_cm=-8.2, seed=102,
        ),
        dict(
            style_name="hair_ponytail", folder="ponytail01", obj_name="ponytail01.obj", tex_name="ponytail01_diffuse.png",
            subsurf_levels=1, lap_iters=5, lap_lambda=0.38, crown_lift_cm=0.20, z_shift_cm=-0.10,
            width_mult=1.03, min_clearance_cm=0.20, max_gap_fh=0.42, max_gap_tmp=0.45, seed=103,
        ),
        dict(
            style_name="hair_short", folder="short01", obj_name="short01.obj", tex_name="short01_diffuse.png",
            subsurf_levels=1, lap_iters=7, lap_lambda=0.45, crown_lift_cm=0.30, z_shift_cm=-0.15,
            width_mult=1.02, min_clearance_cm=0.20, max_gap_fh=0.54, max_gap_tmp=0.48, seed=104,
        ),
        dict(
            style_name="hair_curly", folder="afro01", obj_name="afro01.obj", tex_name="afro_diffuse.png",
            subsurf_levels=2, lap_iters=6, lap_lambda=0.55, crown_lift_cm=0.55, z_shift_cm=0.0,
            width_mult=1.07, min_clearance_cm=0.26, max_gap_fh=0.90, max_gap_tmp=0.80,
            curly_rim_clamp=0.58, is_curly=True, seed=105,
        ),
        dict(
            style_name="hair_receding", folder="short04", obj_name="short04.obj", tex_name="short04_diffuse.png",
            subsurf_levels=2, lap_iters=5, lap_lambda=0.44, crown_lift_cm=0.32, z_shift_cm=-0.35,
            width_mult=1.04, min_clearance_cm=0.20, max_gap_fh=0.44, max_gap_tmp=0.44,
            recede_temples=True, seed=106,
        ),
        dict(
            style_name="hair_infant_wispy", folder="short04", obj_name="short04.obj", tex_name="short04_diffuse.png",
            subsurf_levels=2, lap_iters=7, lap_lambda=0.48, crown_lift_cm=0.06, z_shift_cm=0.02,
            width_mult=1.00, min_clearance_cm=0.08, max_gap_fh=0.28, max_gap_tmp=0.28,
            infant_wispy=True, seed=107,
        ),
    ]
    for cfg in legacy_cfgs:
        ao_v, ao_f = _rebuild_legacy_style(ict=ict, skin_bvh=skin_bvh, skin_normals=skin_normals, cranium_bvh=cranium_bvh, **cfg)
        key = cfg["style_name"].replace("hair_", "")
        ao_meshes[key] = (ao_v, ao_f, 0.35 if key == "infant_wispy" else 1.0)

    # 4. Build 2 new flagship portrait styles
    print("\n[3/5] Building 2 flagship portrait hairstyles (wavy_layered, swept_medium)...")
    for style_key, builder in (
        ("wavy_layered", _build_wavy_layered_hair),
        ("swept_medium", _build_swept_medium_hair),
    ):
        t0 = time.perf_counter()
        mv, mf, muv, wv, wf, wuv = builder(ict, skin_bvh, skin_normals, cranium_bvh)
        err = _save_hair_npz(
            f"hair_{style_key}", mv, mf, muv, wv, wf, wuv,
            v_neutral, cranium_tris, cranium_bvh,
            is_wispy=False,
            diffuse_tex="hair_card_v4_diffuse.png",
            normal_tex="hair_card_v4_normal.png",
            roughness_tex="hair_card_v4_roughness.png",
        )
        print(f"  [hair_{style_key:13s}] V={len(mv):5d}+{len(wv):4d}w F={len(mf):5d}+{len(wf):4d}w err={err:.1e} ({time.perf_counter()-t0:.1f}s)")
        _print_gap_stats(f"hair_{style_key}", mv, skin_bvh, all_outer_tris, skin_normals)
        av, af, _ = _merge_meshes([(mv, mf, muv), (wv, wf, wuv)])
        ao_meshes[style_key] = (av, af, 1.0)

    # 5. Bake per-style 2048x2048 forehead/temple AO shadow masks
    print("\n[4/5] Baking 9 per-style 2048x2048 forehead/temple AO masks...")
    with np.load(UV_LOOKUP_PATH, allow_pickle=False) as d:
        xyz_1k = np.asarray(d["xyz"], dtype=np.float32)
        valid_1k = np.asarray(d["skin_valid"], dtype=np.float32)
    xyz_lo = _resize_bilinear(xyz_1k, AO_BAKE_RES, AO_BAKE_RES)
    valid_lo = _resize_bilinear(valid_1k, AO_BAKE_RES, AO_BAKE_RES)
    cheek_lo = _load_gray_resized(OUT_MASKS_DIR / "cheek_ref.png", AO_BAKE_RES)
    cheek_guard_lo = 1.0 - np.clip(_gaussian_blur(cheek_lo, 4.0) * 3.0, 0.0, 1.0)

    for style_key, (av, af, strength) in ao_meshes.items():
        _bake_hair_ao_mask(style_key, av, af, xyz_lo, valid_lo, cheek_guard_lo, strength=strength)

    # 6. Build 4 male facial hair / beard packs (stubble underlays + 3 domain-split beard meshes)
    print("\n[5/5] Generating 3 stubble underlays & 3 domain-split beard card meshes...")
    _generate_stubble_underlays()
    for b_name, seed in (("beard_short", 9101), ("beard_goatee", 9202), ("beard_full", 9303)):
        _build_beard_cards_style(b_name, ict, skin_bvh, skin_normals, upper_bvh, lower_bvh, seed=seed)

    print(f"\nDone in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
