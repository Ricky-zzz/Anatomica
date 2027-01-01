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
    # Matte natural hair roughness prevents plastic bowling-ball specular on dark crowns!
    if is_beard:
        rough_g = np.clip(0.76 - 0.12 * (luma_detail - 0.54), 0.64, 0.88)
    else:
        rough_g = np.clip(0.68 - 0.14 * (luma_detail - 0.54), 0.56, 0.82)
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


def _dilate_masked(arr: np.ndarray, valid_mask: np.ndarray, iters: int = 6) -> np.ndarray:
    """Pure-NumPy 8-neighbor dilation filling invalid pixels from nearest valid neighbors."""
    out = arr.astype(np.float32, copy=True)
    vm = valid_mask.astype(bool, copy=True)
    h, w = vm.shape
    for _ in range(int(iters)):
        if np.all(vm):
            break
        pad_v = np.pad(out, ((1, 1), (1, 1)), mode="edge")
        pad_m = np.pad(vm, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        acc = np.zeros_like(out)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                m_s = pad_m[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                acc += np.where(m_s, pad_v[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w], 0.0)
                cnt += m_s.astype(np.float32)
        fill = (~vm) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill]
        vm[fill] = True
    return out


def _generate_legacy_strand_textures(
    src_tex_path: Path,
    out_prefix: Path,
    *,
    is_infant_wispy: bool = False,
    is_curly: bool = False,
    seam_uv_pts: Optional[np.ndarray] = None,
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
    # Dilate hair luminance outward into transparent background so mip/bilinear filtering never pulls white
    luma_detail = _dilate_masked(luma_detail, alpha > 0.12, iters=6)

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
    else:
        alpha_out = np.clip(alpha, 0.0, 1.0)

    # Pad strictly interior UV-seam borders (e.g. short02 crown split) with dilated strand luma & solid alpha
    if seam_uv_pts is not None and len(seam_uv_pts) > 0:
        seam_mask = np.zeros((size, size), dtype=np.float32)
        rad = 5
        oy, ox = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        disk = (ox * ox + oy * oy) <= (rad * rad)
        cx_arr = np.clip(np.rint(seam_uv_pts[:, 0] * (size - 1)).astype(np.int32), 0, size - 1)
        cy_arr = np.clip(np.rint((1.0 - seam_uv_pts[:, 1]) * (size - 1)).astype(np.int32), 0, size - 1)
        uniq_px = np.unique(np.stack([cy_arr, cx_arr], axis=-1), axis=0)
        for cy, cx in uniq_px.tolist():
            y0 = max(0, cy - rad)
            y1 = min(size, cy + rad + 1)
            x0 = max(0, cx - rad)
            x1 = min(size, cx + rad + 1)
            d_sub = disk[y0 - (cy - rad) : y1 - (cy - rad), x0 - (cx - rad) : x1 - (cx - rad)]
            seam_mask[y0:y1, x0:x1] = np.where(d_sub, 1.0, seam_mask[y0:y1, x0:x1])
        near_opaque = (_gaussian_blur((alpha_out > 0.65).astype(np.float32), 3.0) > 0.25).astype(np.float32)
        seam_mask *= near_opaque
        luma_detail = _dilate_masked(luma_detail, alpha_out > 0.55, iters=6)
        seam_soft = _gaussian_blur(seam_mask, 1.0)
        alpha_out = np.maximum(alpha_out, seam_soft)
        alpha_out[seam_mask > 0.5] = 1.0

    neutral_rgb = np.stack([luma_detail, luma_detail, luma_detail], axis=-1)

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
        rough_g = np.clip(0.84 - 0.14 * (luma_detail - 0.5), 0.70, 0.94)
    elif is_infant_wispy:
        rough_g = np.clip(0.72 - 0.12 * (luma_detail - 0.5), 0.58, 0.86)
    else:
        rough_g = np.clip(0.70 - 0.14 * (luma_detail - 0.5), 0.56, 0.86)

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
    # Lower jaw / chin / sub-labial lower-lip border / sideburn cheek-fade binding
    lower_beard_mask = (
        (f_tc[:, 1] > -10.5)
        & (f_tc[:, 1] < 2.2)
        & (np.abs(f_tc[:, 0]) < 8.4)
        & (f_tc[:, 2] > 0.2)
        & (~tri_has_ulip)
        & (
            (f_tc[:, 1] < -4.05)  # includes sub-labial lower-lip border (moves with mandible!)
            | ((np.abs(f_tc[:, 0]) > 2.95) & (~tri_has_lip))  # lateral cheek / sideburn outside mouth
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
    """Gentle tangential Laplacian smoothing welding coincident UV-split 3D vertices first."""
    out = verts.copy()
    if iters <= 0 or not np.any(weights > 0.01):
        return out
    keys = np.round(out * 1000.0).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    w_out = out[first_idx].copy()
    w_faces = inv[faces]
    w_weights = np.zeros(len(w_out), dtype=np.float64)
    np.maximum.at(w_weights, inv, weights)
    n_w = len(w_out)
    adj_sum = np.zeros_like(w_out)
    adj_cnt = np.zeros(n_w, dtype=np.float64)
    edges = np.concatenate([w_faces[:, [0, 1]], w_faces[:, [1, 2]], w_faces[:, [2, 0]]], axis=0)
    for _ in range(iters):
        adj_sum.fill(0.0)
        adj_cnt.fill(0.0)
        np.add.at(adj_sum, edges[:, 0], w_out[edges[:, 1]])
        np.add.at(adj_sum, edges[:, 1], w_out[edges[:, 0]])
        np.add.at(adj_cnt, edges[:, 0], 1.0)
        np.add.at(adj_cnt, edges[:, 1], 1.0)
        valid = adj_cnt > 0.5
        avg = np.where(valid[:, None], adj_sum / np.maximum(adj_cnt[:, None], 1.0), w_out)
        w_out += (avg - w_out) * (w_weights[:, None] * float(lam))
    return w_out[inv]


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
    #    Skip for ponytail: ponytail01's pulled-back silver hairline is already clean & feathered.
    if not is_ponytail:
        n_fh = 10 if is_receding else (14 if is_longish else 16)
        xs = np.linspace(-6.4, 6.4, n_fh)
        for idx, x0 in enumerate(xs):
            if is_receding and abs(x0) > 2.2 and abs(x0) < 5.6:
                continue
            side_s = 1.0 if x0 >= 0 else -1.0
            y_root = (10.5 if is_receding else 9.7) - 0.042 * (x0 * x0) + float(rng.uniform(-0.22, 0.28))
            z_root = 10.6 - 0.08 * (x0 * x0)
            q0, n0, _ = _project_to_skin(np.array([x0, y_root, z_root]), skin_bvh, skin_tris, skin_normals)

            length = float(rng.uniform(1.6, 2.8)) if style_name == "hair_short" else float(rng.uniform(2.2, 4.4))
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
                dy = -length * 0.58 * t + (0.35 * t if is_receding else 0.0)
                pt_raw = q0 + np.array([dx, dy, -0.35 * t])
                qs, n_s, _ = _project_to_skin(pt_raw, skin_bvh, skin_tris, skin_normals)
                # Snug hug off forehead: 0.22 -> 0.42 cm (ZERO visor hover!)
                lift = (0.22 if not is_curly else 0.30) + (0.16 + 0.10 * float(rng.random())) * (t ** 1.1)
                cl[s] = qs + n_s * lift
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.55 * (t ** 1.3))

            u_rng = strip_pool[1] if idx % 2 == 0 else strip_pool[0]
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

    # Tier 1A-Crown: Dense continuous crown canopy (~64 wide overlapping arched cards) rooted along the part
    # sweeping gracefully left & right across the top vault so zero bare scalp or white glare ever shows!
    n_crown_z = 16
    for zi in range(n_crown_z):
        zf = zi / max(n_crown_z - 1, 1)
        z_r = 8.6 - zf * 13.8  # covers front hairline (+8.6) all the way over rear crown (-5.2)
        for side_s in (-1.0, 1.0):
            for layer_i in range(2):
                x_r = part_x - side_s * (0.35 + 0.25 * layer_i)  # slight cross-part overlap hides seam!
                y_r = 14.5 - 0.042 * (z_r * z_r) - 0.03 * (x_r * x_r)
                q_root, n_root, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
                steps = 10
                cl = np.empty((steps, 3), dtype=np.float64)
                ns = np.empty((steps, 3), dtype=np.float64)
                ws = np.empty(steps, dtype=np.float64)
                w_base = float(rng.uniform(3.6, 4.6))
                span_x = 8.2 + 1.4 * math.sin(zf * math.pi)
                # Front rows sweep gently sideways past temples (keeping eyes/brows/forehead 100% clear)
                drop_y = (6.8 if z_r > 5.0 else 9.8) + 2.4 * layer_i
                z_drift = (-2.6 if z_r > 4.5 else -1.8) * (1.0 - 0.35 * zf)
                for s in range(steps):
                    t = s / (steps - 1)
                    p_try = np.array([
                        q_root[0] + side_s * span_x * (t ** 0.78),
                        q_root[1] - drop_y * (t ** 1.25),
                        q_root[2] + z_drift * (t ** 1.05),
                    ])
                    qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                    # Rounded crown volume hugging forehead rim tightly
                    base_lift = 0.26 + 0.14 * layer_i
                    arch_lift = (0.34 if z_r > 5.5 else 0.44) * math.sin(t * math.pi * 0.85)
                    if z_r > 6.5 and s <= 2:
                        arch_lift *= 0.42
                    cl[s] = qs + n_s * (base_lift + arch_lift)
                    ns[s] = n_s
                    ws[s] = w_base * (1.0 - 0.18 * (t ** 1.8))
                main_parts.append(_build_ribbon_card(cl, ns, ws, strip_dense if layer_i == 0 else strip_mid, arch_cm=0.14))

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

    # Tier 2: Soft lush curtain-framing locks rooted strictly INSIDE the upper crown/hairline (Y >= 10.6 cm)
    # sweeping smoothly sideways & down past the temples (NO thin diagonal scratches on bare forehead!).
    for side_s in (-1.0, 1.0):
        for k in range(10):
            frac = k / 9.0
            x_r = part_x + side_s * (0.45 + frac * 4.1)
            y_r = 12.1 - 0.045 * ((x_r - part_x) ** 2) + float(rng.uniform(-0.15, 0.22))
            z_r = 9.2 - 0.11 * (x_r * x_r)
            q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
            steps = 10
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(2.1, 3.0))
            len_w = float(rng.uniform(9.5, 14.5))
            for s in range(steps):
                t = s / (steps - 1)
                # Sweep decisively laterally past the temples before draping down outside cheekbones
                lat_x = part_x + side_s * (0.45 + frac * 4.1 + (6.8 - frac * 2.2) * (t ** 0.65))
                p_try = np.array([
                    lat_x,
                    q0[1] - len_w * (0.18 * t + 0.82 * (t ** 1.35)),
                    q0[2] - (3.6 + 1.4 * frac) * (t ** 0.85),
                ])
                if p_try[1] < 6.8 and abs(p_try[0]) < 7.5:
                    p_try[0] = side_s * 7.5
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                cl[s] = qs + n_s * (0.28 + 0.20 * math.sin(t * math.pi * 0.82))
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.44 * (t ** 1.6))
            main_parts.append(_build_ribbon_card(cl, ns, ws, strip_mid if k % 2 == 0 else strip_dense, arch_cm=0.10))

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

    # Tier 1A-CrossPart: Overlapping canopy sweeping right-and-back straight across part_x so zero
    # white bald V-gap or exposed scalp shows anywhere on top of the head!
    for ri in range(10):
        rf = ri / 9.0
        z_row = 9.0 - rf * 12.2
        for ci in range(8):
            cf = ci / 7.0
            x_r = -5.8 + cf * 11.6
            y_r = 14.5 - 0.052 * (x_r * x_r) - 0.044 * (z_row * z_row)
            q_root, n_root, _ = _project_to_skin(np.array([x_r, y_r, z_row]), skin_bvh, all_outer_tris, skin_normals)
            steps = 8
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(3.6, 4.6))
            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([
                    q_root[0] + (2.4 + 0.8 * (1.0 - rf)) * t,
                    q_root[1] + 0.24 * math.sin(t * math.pi) - 3.0 * (t ** 1.35),
                    q_root[2] - 6.6 * t,
                ])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                lift = 0.24 + 0.22 * math.sin(t * math.pi * 0.85)
                if ri == 0 and s <= 2:
                    lift = min(lift, 0.30 + 0.04 * s)
                cl[s] = qs + n_s * lift
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.22 * (t ** 1.6))
            main_parts.append(_build_ribbon_card(cl, ns, ws, strip_dense, arch_cm=0.14))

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

    # Tier 2C: Fine feathered preauricular temple sideburn wisps tapering organically toward Y=+2.8cm
    for side_s in (-1.0, 1.0):
        for sb_i in range(6):
            frac_sb = sb_i / 5.0
            y_r = 6.6 - frac_sb * 2.8
            z_r = 4.4 + frac_sb * 0.45
            x_r = side_s * 7.05
            q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
            steps = 5
            cl = np.empty((steps, 3), dtype=np.float64)
            ns = np.empty((steps, 3), dtype=np.float64)
            ws = np.empty(steps, dtype=np.float64)
            w_base = float(rng.uniform(0.75, 1.15))
            for s in range(steps):
                t = s / (steps - 1)
                p_try = np.array([q0[0], max(2.8, q0[1] - (2.4 + 0.3 * sb_i) * t), q0[2] - 0.55 * t])
                qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
                cl[s] = qs + n_s * (0.12 + 0.08 * (1.0 - t))
                ns[s] = n_s
                ws[s] = w_base * (1.0 - 0.62 * (t ** 1.3))
            wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_wisp, arch_cm=0.03))

    # Tier 2B: 30 densely overlapping, smoothly tapered side-swept hairline locks (zero choppy bangs!)
    for k in range(30):
        kf = k / 29.0
        x_r = -6.0 + kf * 12.0
        y_r = 10.75 - 0.030 * (x_r * x_r) + 0.10 * math.sin(k * 1.1)
        z_r = 10.2 - 0.075 * (x_r * x_r)
        q0, n0, _ = _project_to_skin(np.array([x_r, y_r, z_r]), skin_bvh, all_outer_tris, skin_normals)
        # Smooth unified side-sweep toward viewer's left/patient's left (+X) across forehead
        sweep = 1.0 if x_r >= -4.8 else -1.0
        len_w = float(rng.uniform(2.8, 4.1))
        steps = 8
        cl = np.empty((steps, 3), dtype=np.float64)
        ns = np.empty((steps, 3), dtype=np.float64)
        ws = np.empty(steps, dtype=np.float64)
        w_base = float(rng.uniform(1.9, 2.7))
        for s in range(steps):
            t = s / (steps - 1)
            p_try = np.array([
                q0[0] + sweep * (2.6 * t + 0.5 * t * t),
                q0[1] - len_w * (0.28 * t + 0.08 * t * t),
                q0[2] - 1.10 * t,
            ])
            p_try[1] = max(p_try[1], 7.85)
            qs, n_s, _ = _project_to_skin(p_try, skin_bvh, all_outer_tris, skin_normals)
            cl[s] = qs + n_s * (0.22 + 0.18 * math.sin(t * math.pi * 0.85))
            ns[s] = n_s
            ws[s] = w_base * (1.0 - 0.42 * (t ** 1.4))
        wisp_parts.append(_build_ribbon_card(cl, ns, ws, strip_mid if k % 3 != 0 else strip_frame, arch_cm=0.06))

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

    seam_uv_pts: Optional[np.ndarray] = None
    if style_name == "hair_swept_medium":
        keys = np.round(v_fit * 1000.0).astype(np.int64)
        _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        w_v = v_fit[first_idx]
        w_f = inv[f_raw]
        # Open boundary welded vertices (hairline, bangs, temples, sideburns)
        edge_cnt: Dict[Tuple[int, int], int] = {}
        for tri in w_f:
            for e0, e1 in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                ek = (e0, e1) if e0 < e1 else (e1, e0)
                edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
        b_verts = sorted({vi for (a, b), c in edge_cnt.items() if c == 1 for vi in (a, b)})
        if b_verts:
            b_pts = w_v[b_verts]
            d_bound = np.min(np.linalg.norm(w_v[:, None, :] - b_pts[None, :, :], axis=-1), axis=1)
        else:
            d_bound = np.full(len(w_v), 999.0, dtype=np.float64)
        # True UV-seam welded vertices (>=2 split indices whose UVs differ by > 0.05) AND strictly interior
        w_to_orig: Dict[int, List[int]] = {}
        for oi, wi in enumerate(inv.tolist()):
            w_to_orig.setdefault(wi, []).append(oi)
        interior_seam_w = np.zeros(len(w_v), dtype=bool)
        for wi, olist in w_to_orig.items():
            if len(olist) >= 2 and d_bound[wi] > 1.80:
                uv_g = uv_raw[olist]
                max_uv_diff = float(np.max(np.linalg.norm(uv_g[:, None, :] - uv_g[None, :, :], axis=-1)))
                if max_uv_diff > 0.05:
                    interior_seam_w[wi] = True
        interior_seam_v = interior_seam_w[inv]
        if np.any(interior_seam_v):
            uv_samples: List[np.ndarray] = [uv_raw[interior_seam_v]]
            t_interp = np.linspace(0.0, 1.0, 5, dtype=np.float32)[:, None]
            edge_pts: List[np.ndarray] = []
            seen_e = set()
            for tri in f_raw:
                for e0, e1 in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
                    ek = (e0, e1) if e0 < e1 else (e1, e0)
                    if ek in seen_e:
                        continue
                    seen_e.add(ek)
                    if interior_seam_v[e0] and interior_seam_v[e1]:
                        uv0, uv1 = uv_raw[e0], uv_raw[e1]
                        if float(np.linalg.norm(uv0 - uv1)) < 0.15:
                            edge_pts.append((1.0 - t_interp) * uv0[None, :] + t_interp * uv1[None, :])
            if edge_pts:
                uv_samples.extend(edge_pts)
            seam_uv_pts = np.vstack(uv_samples).astype(np.float32)

    max_err = _save_hair_npz(
        style_name, v_fit, f_raw, uv_raw, wisp_v, wisp_f, wisp_uv,
        v_neutral, cranium_tris, cranium_bvh, is_wispy=infant_wispy,
    )
    _generate_legacy_strand_textures(
        MH_HAIR_DIR / folder / tex_name,
        OUT_TEX_DIR / style_name,
        is_infant_wispy=infant_wispy,
        is_curly=is_curly,
        seam_uv_pts=seam_uv_pts,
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

    # Natural soft lower-lip side fading flanking the central soul patch (no harsh square bare cutout!)
    lip_dip = 1.0 - 0.48 * np.exp(-((((ax - 1.65) / 0.88) ** 2) + (((y + 4.85) / 0.68) ** 2)))

    # Ear tragus mask so beard & sideburns stay cleanly preauricular
    not_ear = 1.0 - _smoothstep(6.95, 7.55, ax) * (1.0 - _smoothstep(3.2, 4.8, z))

    # 1. Refined arched mustache hugging upper lip contour smoothly down to vermilion border
    y_must_top = -1.66 - 0.13 * (ax ** 1.65) + 0.10 * nz
    y_must_bot = -2.48 - 0.15 * (ax ** 1.60)
    must_lat = 1.0 - _smoothstep(2.15, 3.45, ax)
    must_y = _smoothstep(y_must_bot - 0.26, y_must_bot + 0.18, y) * (
        1.0 - _smoothstep(y_must_top - 0.32, y_must_top + 0.36, y)
    )
    phil_dip = 1.0 - 0.18 * np.exp(-((x / 0.52) ** 2))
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

    # Curved lower-lip clearance arc following ICT's real lower vermilion + feathered soul patch
    y_llip_clear = -4.64 + 0.17 * (ax ** 2)
    llip_excl = 1.0 - (
        (1.0 - _smoothstep(2.25, 3.15, ax))
        * _smoothstep(y_llip_clear - 0.34, y_llip_clear - 0.02, y)
        * (1.0 - _smoothstep(-2.45, -1.85, y))
    )
    soul_patch = (
        0.88
        * np.exp(-(((x / 0.72) ** 2) + (((y + 5.06) / 0.56) ** 2)))
        * (1.0 - _smoothstep(-4.84, -4.58, y))
    )
    side_fade = 1.0 - _smoothstep(6.95, 7.65, ax)
    base_lower = np.maximum(cheek_fade * llip_excl * mandible_clip * side_fade, sideburn_bridge) * lip_dip
    lower_env = np.clip(np.maximum(base_lower, soul_patch * mandible_clip) * not_ear, 0.0, 1.0)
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

    # Soft feathered zero-spill guards off lip vermilion & cheek_ref (no crisp pale lower-lip collar!)
    lip_guard = 1.0 - np.clip(_gaussian_blur(lips_2k, 11.0) * 1.55, 0.0, 1.0)
    lip_guard[lips_2k > 0.35] = 0.0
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

    # Extra smooth organic feathering along cheek-line & neck fades (silky even beard shadow)
    stubble_light = np.clip(_gaussian_blur(full_env, 8.5) * whisker_light * valid * lip_guard * cheek_guard * 0.92, 0.0, 1.0)
    stubble_full = np.clip(_gaussian_blur(full_env, 8.5) * whisker_dense * valid * lip_guard * cheek_guard, 0.0, 1.0)
    stubble_goatee = np.clip(_gaussian_blur(goatee_env, 7.5) * whisker_dense * valid * lip_guard * cheek_guard, 0.0, 1.0)

    for fn, arr in (
        ("stubble_light.png", stubble_light),
        ("stubble_full.png", stubble_full),
        ("stubble_goatee.png", stubble_goatee),
    ):
        _save_png(OUT_MASKS_DIR / fn, arr, mode="L")
        leak = float(arr[cheek_2k > 0.5].max()) if np.any(cheek_2k > 0.5) else 0.0
        print(f"    {fn}: max={arr.max():.2f}, cheek_ref_max={leak:.5f}")


def _rasterize_patch_xyz_uv(
    verts_3d: np.ndarray,
    faces: np.ndarray,
    uv_01: np.ndarray,
    res: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast pure-NumPy barycentric rasterizer of patch 3D coords onto a UV grid (bottom-up V=0..1)."""
    xyz_map = np.zeros((res, res, 3), dtype=np.float32)
    valid_map = np.zeros((res, res), dtype=np.float32)
    px = uv_01[:, 0] * (res - 1)
    py = uv_01[:, 1] * (res - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        ax, ay = float(px[i0]), float(py[i0])
        bx, by = float(px[i1]), float(py[i1])
        cx, cy = float(px[i2]), float(py[i2])
        x0 = max(0, int(math.floor(min(ax, bx, cx))))
        x1 = min(res - 1, int(math.ceil(max(ax, bx, cx))))
        y0 = max(0, int(math.floor(min(ay, by, cy))))
        y1 = min(res - 1, int(math.ceil(max(ay, by, cy))))
        if x1 < x0 or y1 < y0:
            continue
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
        l1 = ((by - cy) * (xx - cx) + (cx - bx) * (yy - cy)) / denom
        l2 = ((cy - ay) * (xx - cx) + (ax - cx) * (yy - cy)) / denom
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
        if not np.any(inside):
            continue
        l1c = np.clip(l1[inside], 0.0, 1.0)
        l2c = np.clip(l2[inside], 0.0, 1.0)
        l3c = np.clip(l3[inside], 0.0, 1.0)
        s = np.maximum(l1c + l2c + l3c, 1e-6)
        p = (
            (l1c / s)[:, None] * verts_3d[i0]
            + (l2c / s)[:, None] * verts_3d[i1]
            + (l3c / s)[:, None] * verts_3d[i2]
        )
        xyz_map[y0 : y1 + 1, x0 : x1 + 1][inside] = p.astype(np.float32)
        valid_map[y0 : y1 + 1, x0 : x1 + 1][inside] = 1.0
    return xyz_map, valid_map


def _stamp_vectorized_bezier_hairs(
    alpha: np.ndarray,
    luma: np.ndarray,
    height: np.ndarray,
    strand_id: np.ndarray,
    x0: np.ndarray,
    y0: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    r_root: np.ndarray,
    r_tip: np.ndarray,
    opacity: np.ndarray,
    lum_r: np.ndarray,
    lum_t: np.ndarray,
    s_id: np.ndarray,
    y_min: int,
    y_max: int,
    *,
    steps: int = 16,
) -> None:
    """Stamp thousands of crisp curved tapered individual beard hairs in bottom-up buffers."""
    h_buf, w_buf = alpha.shape
    ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    n = len(x0)
    if n == 0:
        return
    # Fast pixel-offset stamp kernel (-2..+2 => 5x5 subpixel anti-aliased dot)
    offs = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
    oy_g, ox_g = np.meshgrid(offs, offs, indexing="ij")
    ox_f = ox_g.ravel().astype(np.float32)
    oy_f = oy_g.ravel().astype(np.float32)

    for k in range(steps):
        tk = float(ts[k])
        omt = 1.0 - tk
        cx = omt * omt * x0 + 2.0 * omt * tk * x1 + tk * tk * x2
        cy = omt * omt * y0 + 2.0 * omt * tk * y1 + tk * tk * y2
        rad = np.maximum(r_root * (1.0 - tk) + r_tip * tk, 0.45)
        root_env = min(1.0, tk / 0.14)
        tip_env = max(0.0, 1.0 - tk ** 2.3)
        op_k = opacity * (0.28 + 0.72 * root_env) * (0.14 + 0.86 * tip_env)
        lum_k = lum_r * (1.0 - tk) + lum_t * tk

        ix = np.rint(cx).astype(np.int32)
        iy = np.rint(cy).astype(np.int32)
        for oi in range(len(ox_f)):
            dx_i = int(ox_f[oi])
            dy_i = int(oy_f[oi])
            px = ix + dx_i
            py = iy + dy_i
            valid = (px >= 1) & (px < w_buf - 1) & (py >= y_min) & (py <= y_max)
            if not np.any(valid):
                continue
            pxv = px[valid]
            pyv = py[valid]
            dist = np.hypot(pxv.astype(np.float32) - cx[valid], pyv.astype(np.float32) - cy[valid])
            prof = np.clip(1.0 - dist / (rad[valid] + 0.65), 0.0, 1.0)
            cov = prof * prof * (3.0 - 2.0 * prof)
            a_st = cov * op_k[valid]
            keep = a_st > 0.015
            if not np.any(keep):
                continue
            pxk = pxv[keep]
            pyk = pyv[keep]
            ak = a_st[keep]
            lk = lum_k[valid][keep]
            idk = s_id[valid][keep]
            hk = cov[keep] * (0.45 + 0.55 * op_k[valid][keep])

            old_a = alpha[pyk, pxk]
            new_a = 1.0 - (1.0 - old_a) * (1.0 - ak)
            alpha[pyk, pxk] = new_a
            better = ak >= old_a * 0.55
            l_blend = luma[pyk, pxk] * (1.0 - ak * 0.76) + lk * (ak * 0.76)
            luma[pyk, pxk] = np.where(better, l_blend, luma[pyk, pxk])
            height[pyk, pxk] = np.maximum(height[pyk, pxk], hk)
            strand_id[pyk, pxk] = np.where(better, idk, strand_id[pyk, pxk])


def _extract_subdivided_patch(
    v_neutral: np.ndarray,
    skin_normals: np.ndarray,
    tris: np.ndarray,
    *,
    levels: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract & midpoint-subdivide a smooth conforming facial skin patch."""
    uniq_v, inv = np.unique(tris.ravel(), return_inverse=True)
    cur_f = inv.reshape(-1, 3).astype(np.int32)
    cur_v = v_neutral[uniq_v].tolist()
    cur_n = skin_normals[uniq_v].tolist()

    for _ in range(levels):
        edge_mid: Dict[Tuple[int, int], int] = {}

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            mi = edge_mid.get(key)
            if mi is not None:
                return mi
            mi = len(cur_v)
            edge_mid[key] = mi
            cur_v.append([
                0.5 * (cur_v[a][0] + cur_v[b][0]),
                0.5 * (cur_v[a][1] + cur_v[b][1]),
                0.5 * (cur_v[a][2] + cur_v[b][2]),
            ])
            nx_m = cur_n[a][0] + cur_n[b][0]
            ny_m = cur_n[a][1] + cur_n[b][1]
            nz_m = cur_n[a][2] + cur_n[b][2]
            inv_n = 1.0 / max(math.sqrt(nx_m * nx_m + ny_m * ny_m + nz_m * nz_m), 1e-8)
            cur_n.append([nx_m * inv_n, ny_m * inv_n, nz_m * inv_n])
            return mi

        next_f = []
        for tri in cur_f:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
            next_f.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
        cur_f = np.asarray(next_f, dtype=np.int32)

    return (
        np.asarray(cur_v, dtype=np.float64),
        np.asarray(cur_n, dtype=np.float64),
        cur_f,
    )


def _mustache_and_lower_beard_density(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    mode: str,
    edge_noise: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth high-resolution anatomical beard growth density for individual-hair placement.

    Mustache fills naturally below the nostrils/philtrum and tapers softly around mouth corners
    (zero thin pencil bar, zero Cupid's-bow black triangles). Lower lip & cheek fade smoothly.
    """
    ax = np.abs(x)
    nz = 0.0 if edge_noise is None else edge_noise

    # Mandibular neckline hugging jaw underside (no vertical throat bib!)
    jaw_bot_y = -8.45 + 0.115 * (ax ** 2)
    jaw_back_z = 6.45 - 0.56 * ax
    mandible_clip = _smoothstep(jaw_bot_y - 0.60, jaw_bot_y + 0.70, y) * _smoothstep(jaw_back_z - 0.90, jaw_back_z + 0.70, z)
    not_ear = 1.0 - _smoothstep(6.95, 7.55, ax) * (1.0 - _smoothstep(3.2, 4.8, z))

    # Full soft natural mustache hugging from just under nose/philtrum down to upper lip border
    y_up_lip = -2.46 - 0.16 * (ax ** 1.65)
    y_m_top = -1.42 - 0.16 * (ax ** 1.50) + 0.08 * nz
    must_lat = 1.0 - _smoothstep(2.25, 3.60, ax)
    must_y = _smoothstep(y_up_lip - 0.08, y_up_lip + 0.34, y) * (1.0 - _smoothstep(y_m_top - 0.42, y_m_top + 0.28, y))
    # Gentle natural dip in philtrum center (never hard cutout!)
    phil_soft = 1.0 - 0.22 * np.exp(-((x / 0.46) ** 2))
    must_env = np.clip(must_lat * must_y * _smoothstep(8.2, 9.7, z) * phil_soft, 0.0, 1.0)

    if mode == "goatee":
        chin_r = np.hypot(x / 2.25, (y + 6.45) / 1.75)
        chin_env = 1.0 - _smoothstep(0.58, 1.08, chin_r + 0.06 * nz)
        soul_env = np.exp(-(((x / 0.90) ** 2) + (((y + 4.92) / 0.68) ** 2))) * _smoothstep(-4.48, -4.80, y)
        conn_x = 2.86 + 0.26 * np.exp(-(((y + 3.55) / 1.35) ** 2))
        conn_env = (
            0.78
            * np.exp(-(((ax - conn_x) / 0.40) ** 2))
            * _smoothstep(-5.85, -4.65, y)
            * (1.0 - _smoothstep(-2.40, -1.80, y))
        )
        low_env = np.clip(
            np.maximum(chin_env, np.maximum(soul_env * 0.92, conn_env))
            * mandible_clip
            * _smoothstep(6.2, 8.2, z),
            0.0,
            1.0,
        )
        return must_env, low_env

    # Full / short beard: smooth concave J-curve clearing cheek_ref, natural soft soul patch
    cheek_y_lim = (
        -3.20
        + 1.15 * _smoothstep(3.5, 5.6, ax)
        + 4.20 * _smoothstep(5.2, 7.2, ax)
        + 0.28 * nz
    )
    cheek_fade = 1.0 - _smoothstep(cheek_y_lim - 1.65, cheek_y_lim + 0.55, y)
    # Soft bare-skin dip flanking soul patch (gentle gradient, zero square cutout!)
    lip_dip = 1.0 - 0.48 * np.exp(-((((ax - 1.65) / 0.88) ** 2) + (((y + 4.85) / 0.68) ** 2)))
    # Sideburn bridge smoothly rising toward preauricular temple hair
    sideburn = (
        _smoothstep(5.60, 6.45, ax)
        * (1.0 - _smoothstep(6.85, 7.40, ax))
        * _smoothstep(2.0, 3.4, z)
        * (1.0 - _smoothstep(4.6, 5.9, z))
        * _smoothstep(-2.4, -0.1, y)
        * (1.0 - _smoothstep(1.9, 3.5, y))
        * 0.72
    )
    # Curved lower-lip clearance arc following ICT's real lower vermilion + feathered soul patch
    y_llip_clear = -4.64 + 0.17 * (ax ** 2)
    llip_excl = 1.0 - (
        (1.0 - _smoothstep(2.25, 3.15, ax))
        * _smoothstep(y_llip_clear - 0.34, y_llip_clear - 0.02, y)
        * (1.0 - _smoothstep(-2.45, -1.85, y))
    )
    soul_patch = (
        0.88
        * np.exp(-(((x / 0.72) ** 2) + (((y + 5.06) / 0.56) ** 2)))
        * (1.0 - _smoothstep(-4.84, -4.58, y))
    )
    side_fade = 1.0 - _smoothstep(6.95, 7.65, ax)
    base_lower = np.maximum(cheek_fade * llip_excl * mandible_clip * side_fade, sideburn) * lip_dip
    low_env = np.clip(np.maximum(base_lower, soul_patch * mandible_clip) * not_ear, 0.0, 1.0)
    return must_env, low_env


def _generate_style_beard_textures(
    style_name: str,
    low_xyz_uv: Tuple[np.ndarray, np.ndarray, np.ndarray],
    up_xyz_uv: Tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    seed: int = 9101,
    size: int = TEX_SIZE,
) -> None:
    """Paint 6,000-11,000 crisp curved individual beard hairs onto 1024x1024 bottom-up RGBA atlas.

    Island Layout (bottom-up V in [0..1], zero overlap):
      - Lower jaw Layer 0: U in [0.02..0.98], V in [0.02..0.38]
      - Lower jaw Layer 1: U in [0.02..0.98], V in [0.40..0.76]
      - Upper lip Layer 0: U in [0.04..0.48], V in [0.79..0.98]
      - Upper lip Layer 1: U in [0.52..0.96], V in [0.79..0.98]
    """
    rng = np.random.default_rng(seed)
    mode = "goatee" if style_name == "beard_goatee" else "full"
    is_full = style_name == "beard_full"
    is_goatee = style_name == "beard_goatee"

    low_v, low_f, low_uv_l0 = low_xyz_uv
    up_v, up_f, up_uv_l0 = up_xyz_uv

    # Rasterize patch 3D coordinates directly into 256x256 UV maps for pixel-exact lip/cheek alignment!
    r_lo = 256
    low_xyz_256, low_val_256 = _rasterize_patch_xyz_uv(low_v, low_f, low_uv_l0, res=r_lo)
    up_xyz_256, up_val_256 = _rasterize_patch_xyz_uv(up_v, up_f, up_uv_l0, res=r_lo)

    # Organic breakup noise for natural growth edges
    n_e = _gaussian_blur(rng.standard_normal((r_lo // 4, r_lo // 4)).astype(np.float32), 2.0)
    n_e = _resize_bilinear(n_e, r_lo, r_lo)
    n_e = np.clip(n_e / max(float(n_e.std()), 1e-4), -2.0, 2.0) * 0.45

    _, low_d_256 = _mustache_and_lower_beard_density(
        low_xyz_256[..., 0], low_xyz_256[..., 1], low_xyz_256[..., 2], mode, edge_noise=n_e
    )
    low_interior = _smoothstep(0.55, 0.96, _gaussian_blur(low_val_256, 2.2))
    low_d_256 *= low_interior
    low_d_256 = _gaussian_blur(low_d_256, 1.5)

    up_d_256, _ = _mustache_and_lower_beard_density(
        up_xyz_256[..., 0], up_xyz_256[..., 1], up_xyz_256[..., 2], mode, edge_noise=n_e
    )
    up_interior = _smoothstep(0.50, 0.95, _gaussian_blur(up_val_256, 1.6))
    up_d_256 *= up_interior
    up_d_256 = _gaussian_blur(up_d_256, 1.2)

    alpha = np.zeros((size, size), dtype=np.float32)
    luma = np.full((size, size), 0.52, dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)
    strand_id = np.full((size, size), 0.50, dtype=np.float32)

    # Upsample density masks to full 1024x1024 for subtle root shadow under individual whiskers
    low_d_hi = _resize_bilinear(low_d_256, size, size)
    up_d_hi = _resize_bilinear(up_d_256, size, size)

    def _paint_island_hairs(
        d_hi: np.ndarray,
        xyz_256: np.ndarray,
        src_u0: float,
        src_u1: float,
        src_v0: float,
        src_v1: float,
        dst_u0: float,
        dst_u1: float,
        dst_v0: float,
        dst_v1: float,
        n_hairs: int,
        len_px_lo: float,
        len_px_hi: float,
        r_root_lo: float,
        r_root_hi: float,
        op_lo: float,
        op_hi: float,
        is_mustache: bool,
        is_top_layer: bool,
        bed_alpha: float,
    ) -> None:
        # Ultra-subtle feathered root bed (only inside high-density core, fades softly to 0 at margins)
        y_dst0 = int(round(dst_v0 * (size - 1)))
        y_dst1 = int(round(dst_v1 * (size - 1)))
        x_dst0 = int(round(dst_u0 * (size - 1)))
        x_dst1 = int(round(dst_u1 * (size - 1)))
        y_src0 = int(round(src_v0 * (size - 1)))
        y_src1 = int(round(src_v1 * (size - 1)))
        x_src0 = int(round(src_u0 * (size - 1)))
        x_src1 = int(round(src_u1 * (size - 1)))

        d_crop = d_hi[y_src0 : y_src1 + 1, x_src0 : x_src1 + 1]
        dh, dw = y_dst1 - y_dst0 + 1, x_dst1 - x_dst0 + 1
        d_res = _resize_bilinear(d_crop, dh, dw) if d_crop.shape != (dh, dw) else d_crop
        if bed_alpha > 0.0:
            bed = np.clip((d_res - 0.18) / 0.82, 0.0, 1.0) ** 1.35 * bed_alpha
            alpha[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1] = np.maximum(
                alpha[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1], bed
            )
            luma[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1] = np.where(bed > 0.01, 0.44, luma[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1])
            height[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1] = np.maximum(height[y_dst0 : y_dst1 + 1, x_dst0 : x_dst1 + 1], bed * 0.22)

        # Rejection-sample hair roots proportional to local density
        cand_n = int(n_hairs * 4.2)
        ru = rng.uniform(0.01, 0.99, size=cand_n).astype(np.float32)
        rv = rng.uniform(0.01, 0.99, size=cand_n).astype(np.float32)
        di = np.clip((rv * (dh - 1)).astype(np.int32), 0, dh - 1)
        dj = np.clip((ru * (dw - 1)).astype(np.int32), 0, dw - 1)
        d_at = d_res[di, dj]
        prob = np.clip(d_at ** 0.85, 0.0, 1.0)
        accept = rng.random(size=cand_n) < prob
        idx = np.nonzero(accept)[0][:n_hairs]
        if len(idx) == 0:
            return

        ru_a = ru[idx]
        rv_a = rv[idx]
        da = d_at[idx]
        x0 = x_dst0 + ru_a * (dw - 1)
        y0 = y_dst0 + rv_a * (dh - 1)

        # Look up exact 3D X coordinate to drive natural outward mustache / jaw sweep!
        xs_256 = np.clip(((src_u0 + ru_a * (src_u1 - src_u0)) * (r_lo - 1)).astype(np.int32), 0, r_lo - 1)
        ys_256 = np.clip(((src_v0 + rv_a * (src_v1 - src_v0)) * (r_lo - 1)).astype(np.int32), 0, r_lo - 1)
        wx = xyz_256[ys_256, xs_256, 0]

        nh = len(idx)
        # Hair grows shorter & finer along fade edge (da small) and lush/longer in jaw/chin core
        h_len = rng.uniform(len_px_lo, len_px_hi, size=nh).astype(np.float32) * (0.50 + 0.50 * da)
        jitter_ang = rng.uniform(-0.22, 0.22, size=nh).astype(np.float32)
        if is_mustache:
            # Mustache sweeps outward & downward smoothly from philtrum toward mouth corners
            sgn = np.where(wx >= 0.0, 1.0, -1.0).astype(np.float32)
            out_w = np.clip(np.abs(wx) / 2.2, 0.0, 1.0)
            dx = sgn * h_len * (0.28 + 0.48 * out_w) + rng.uniform(-2.0, 2.0, size=nh).astype(np.float32)
            dy = -h_len * (0.85 - 0.14 * out_w)
            curl_x = sgn * rng.uniform(0.5, 2.4, size=nh).astype(np.float32)
            curl_y = rng.uniform(-1.5, 1.2, size=nh).astype(np.float32)
        else:
            # Beard hairs flow downward and subtly rearward/outward along jaw contour
            sgn = np.where(wx >= 0.0, 1.0, -1.0).astype(np.float32)
            lat_f = np.clip((np.abs(wx) - 2.0) / 5.0, 0.0, 1.0)
            dx = sgn * h_len * (0.14 * lat_f) + np.sin(jitter_ang) * h_len * 0.45
            dy = -h_len * (0.94 - 0.08 * lat_f)
            curl_x = rng.uniform(-3.0, 3.0, size=nh).astype(np.float32) + sgn * lat_f * 1.4
            curl_y = rng.uniform(-2.0, 2.0, size=nh).astype(np.float32)

        x1 = x0 + dx * 0.52 + curl_x * 0.65
        y1 = y0 + dy * 0.48 + curl_y * 0.50
        x2 = x0 + dx + curl_x * 0.25
        y2 = y0 + dy + curl_y * 0.25

        r_root = rng.uniform(r_root_lo, r_root_hi, size=nh).astype(np.float32) * (0.72 + 0.28 * da)
        r_tip = r_root * rng.uniform(0.28, 0.48, size=nh).astype(np.float32)
        op = rng.uniform(op_lo, op_hi, size=nh).astype(np.float32) * (0.58 + 0.42 * da) * (0.96 if is_top_layer else 0.88)
        lum_r = rng.uniform(0.30, 0.56, size=nh).astype(np.float32)
        lum_t = np.clip(lum_r + rng.uniform(0.08, 0.26, size=nh).astype(np.float32), 0.34, 0.88)
        sid = rng.uniform(0.05, 0.95, size=nh).astype(np.float32)

        _stamp_vectorized_bezier_hairs(
            alpha, luma, height, strand_id,
            x0, y0, x1, y1, x2, y2,
            r_root, r_tip, op, lum_r, lum_t, sid,
            y_min=y_dst0 + 2, y_max=y_dst1 - 2,
            steps=14,
        )

    if is_goatee:
        n_low_0, n_low_1, n_up_0, n_up_1 = 2800, 2200, 950, 750
        l_lo, l_hi, r_lo_w, r_hi_w, bed_a = 10.0, 22.0, 0.72, 1.15, 0.16
    elif is_full:
        n_low_0, n_low_1, n_up_0, n_up_1 = 5600, 4400, 1450, 1150
        l_lo, l_hi, r_lo_w, r_hi_w, bed_a = 16.0, 34.0, 0.82, 1.32, 0.32
    else:  # beard_short
        n_low_0, n_low_1, n_up_0, n_up_1 = 4400, 3400, 1150, 900
        l_lo, l_hi, r_lo_w, r_hi_w, bed_a = 8.0, 18.0, 0.68, 1.10, 0.15

    # Paint Lower Jaw Layer 0 & Layer 1
    _paint_island_hairs(low_d_hi, low_xyz_256, 0.02, 0.98, 0.02, 0.38, 0.02, 0.98, 0.02, 0.38,
                        n_low_0, l_lo, l_hi, r_lo_w, r_hi_w, 0.56, 0.92, False, False, bed_a)
    _paint_island_hairs(low_d_hi, low_xyz_256, 0.02, 0.98, 0.02, 0.38, 0.02, 0.98, 0.40, 0.76,
                        n_low_1, l_lo * 1.12, l_hi * 1.15, r_lo_w * 0.90, r_hi_w * 0.95, 0.58, 0.94, False, True, bed_a * 0.55)
    # Paint Upper Lip Mustache Layer 0 & Layer 1
    _paint_island_hairs(up_d_hi, up_xyz_256, 0.04, 0.48, 0.79, 0.98, 0.04, 0.48, 0.79, 0.98,
                        n_up_0, 9.0 if not is_full else 13.0, 19.0 if not is_full else 26.0, 0.65, 1.05, 0.56, 0.92, True, False, bed_a * 0.75)
    _paint_island_hairs(up_d_hi, up_xyz_256, 0.04, 0.48, 0.79, 0.98, 0.52, 0.96, 0.79, 0.98,
                        n_up_1, 10.0 if not is_full else 14.0, 20.0 if not is_full else 28.0, 0.60, 0.98, 0.58, 0.94, True, True, bed_a * 0.38)

    # Normal map (bottom-up: row+1 is +Y OpenGL!)
    h_sm = _gaussian_blur(height, 0.65)
    gx = np.zeros_like(h_sm)
    gy = np.zeros_like(h_sm)
    gx[:, 1:-1] = (h_sm[:, 2:] - h_sm[:, :-2]) * 0.5
    gy[1:-1, :] = (h_sm[2:, :] - h_sm[:-2, :]) * 0.5
    nx = -gx * 8.0
    ny = -gy * 8.0
    nz = np.ones_like(h_sm)
    inv_l = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    norm_rgb = np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1) * 0.5 + 0.5

    # Matte 3-channel RGB roughness (R=strand_var, G=roughness, B=shift jitter std > 18)
    rough_g = np.clip(0.78 - 0.10 * (luma - 0.52), 0.66, 0.88)
    shift_jit = _build_shift_jitter_rgb(luma, rough_g, size, seed=seed + 53, vertical_freq=92.0)
    shift_b = np.clip(0.35 * (0.50 + (strand_id - 0.50) * 0.80) + 0.65 * shift_jit[..., 2], 0.05, 0.95)
    rough_rgb = np.stack([shift_jit[..., 0], rough_g, shift_b], axis=-1).astype(np.float32)

    # Convert bottom-up arrays -> top-down for _save_png (which flips once internally!)
    diff_rgba = np.stack([luma, luma, luma, alpha], axis=-1).astype(np.float32)
    _save_png(OUT_TEX_DIR / f"{style_name}_diffuse.png", np.flipud(diff_rgba), mode="RGBA")
    _save_png(OUT_TEX_DIR / f"{style_name}_normal.png", np.flipud(norm_rgb), mode="RGB")
    _save_png(OUT_TEX_DIR / f"{style_name}_roughness.png", np.flipud(rough_rgb), mode="RGB")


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
    """Oversized smooth double-layer (triple on full) domain-split beard mesh + individual-hair RGBA atlas."""
    t0 = time.perf_counter()
    v_neutral = ict["v_neutral"]
    upper_tris = ict["upper_beard_tris"]
    lower_tris = ict["lower_beard_tris"]
    jaw_delta = ict["jaw_open_delta"]
    is_full = style_name == "beard_full"

    # Extract smooth 1-level-subdivided oversized patches (NO visible mesh border touches any hair!)
    up_v, up_n, up_f = _extract_subdivided_patch(v_neutral, skin_normals, upper_tris, levels=1)
    low_v, low_n, low_f = _extract_subdivided_patch(v_neutral, skin_normals, lower_tris, levels=1)

    # Deterministic continuous UV mapping (OpenGL bottom-up V in [0..1]):
    #  Lower jaw L0: U [0.02..0.98], V [0.02..0.38] | L1(+L2): V [0.40..0.76]
    #  Upper lip L0: U [0.04..0.48], V [0.79..0.98] | L1: U [0.52..0.96], V [0.79..0.98]
    def _low_uv(pts: np.ndarray, v0: float, v1: float) -> np.ndarray:
        az = np.arctan2(pts[:, 0], np.maximum(pts[:, 2] - 2.0, 0.25))
        u = np.clip(0.02 + 0.96 * ((az / 1.48) * 0.5 + 0.5), 0.02, 0.98)
        v = np.clip(v0 + (v1 - v0) * ((pts[:, 1] - (-10.2)) / (2.6 - (-10.2))), v0, v1)
        return np.stack([u, v], axis=-1).astype(np.float32)

    def _up_uv(pts: np.ndarray, u0: float, u1: float) -> np.ndarray:
        u = np.clip(u0 + (u1 - u0) * ((pts[:, 0] + 4.4) / 8.8), u0, u1)
        v = np.clip(0.79 + 0.19 * ((pts[:, 1] - (-2.95)) / (0.15 - (-2.95))), 0.79, 0.98)
        return np.stack([u, v], axis=-1).astype(np.float32)

    up_uv_l0 = _up_uv(up_v, 0.04, 0.48)
    up_uv_l1 = _up_uv(up_v, 0.52, 0.96)
    low_uv_l0 = _low_uv(low_v, 0.02, 0.38)
    low_uv_l1 = _low_uv(low_v, 0.40, 0.76)

    # Generate dedicated 1024x1024 individual-hair-strand textures aligned 1:1 with patch UVs!
    _generate_style_beard_textures(
        style_name,
        (low_v, low_f, low_uv_l0),
        (up_v, up_f, up_uv_l0),
        seed=seed,
        size=TEX_SIZE,
    )

    # Build stacked conforming layers (subtle parallax depth on close-up orbits!)
    chin_vol = _smoothstep(-4.2, -7.8, low_v[:, 1]) * (1.0 - _smoothstep(2.8, 6.2, np.abs(low_v[:, 0])))
    if is_full:
        up_layers = [
            (up_v + up_n * 0.018, up_f, up_uv_l0),
            (up_v + up_n * 0.085, up_f, up_uv_l1),
        ]
        low_layers = [
            (low_v + low_n * 0.018, low_f, low_uv_l0),
            (low_v + low_n * (0.042 + 0.13 * chin_vol)[:, None], low_f, low_uv_l1),
            (low_v + low_n * (0.068 + 0.25 * chin_vol)[:, None], low_f, low_uv_l1),
        ]
    else:
        up_layers = [
            (up_v + up_n * 0.016, up_f, up_uv_l0),
            (up_v + up_n * 0.048, up_f, up_uv_l1),
        ]
        low_layers = [
            (low_v + low_n * 0.016, low_f, low_uv_l0),
            (low_v + low_n * 0.052, low_f, low_uv_l1),
        ]

    uv_all_u, uf_all_u, uuv_u = _merge_meshes(up_layers)
    uv_all_l, uf_all_l, uuv_l = _merge_meshes(low_layers)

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
        diffuse_tex=np.array(f"{style_name}_diffuse.png"),
        normal_tex=np.array(f"{style_name}_normal.png"),
        roughness_tex=np.array(f"{style_name}_roughness.png"),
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
    # Also save style-matched texture packs for wavy_layered (swept_medium uses CC0 short02 textures!)
    _save_png(OUT_TEX_DIR / "hair_wavy_layered_diffuse.png", h_diff, mode="RGBA")
    _save_png(OUT_TEX_DIR / "hair_wavy_layered_normal.png", h_norm, mode="RGB")
    _save_png(OUT_TEX_DIR / "hair_wavy_layered_roughness.png", h_rough, mode="RGB")
    print("  saved hair_card_v4_*, beard_v4_*, hair_wavy_layered_*")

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

    # 4. Build wavy_layered portrait style + CC0 short02-based swept_medium (artist-painted strands & hairline!)
    print("\n[3/5] Building flagship portrait hairstyles (wavy_layered + CC0 short02 swept_medium)...")
    t0 = time.perf_counter()
    mv, mf, muv, wv, wf, wuv = _build_wavy_layered_hair(ict, skin_bvh, skin_normals, cranium_bvh)
    err = _save_hair_npz(
        "hair_wavy_layered", mv, mf, muv, wv, wf, wuv,
        v_neutral, cranium_tris, cranium_bvh,
        is_wispy=False,
        diffuse_tex="hair_card_v4_diffuse.png",
        normal_tex="hair_card_v4_normal.png",
        roughness_tex="hair_card_v4_roughness.png",
    )
    print(f"  [hair_wavy_layered ] V={len(mv):5d}+{len(wv):4d}w F={len(mf):5d}+{len(wf):4d}w err={err:.1e} ({time.perf_counter()-t0:.1f}s)")
    _print_gap_stats("hair_wavy_layered", mv, skin_bvh, all_outer_tris, skin_normals)
    av, af, _ = _merge_meshes([(mv, mf, muv), (wv, wf, wuv)])
    ao_meshes["wavy_layered"] = (av, af, 1.0)

    ao_v_sm, ao_f_sm = _rebuild_legacy_style(
        ict=ict,
        skin_bvh=skin_bvh,
        skin_normals=skin_normals,
        cranium_bvh=cranium_bvh,
        style_name="hair_swept_medium",
        folder="short02",
        obj_name="short02.obj",
        tex_name="short02_diffuse.png",
        subsurf_levels=1,
        lap_iters=4,
        lap_lambda=0.38,
        crown_lift_cm=0.36,
        z_shift_cm=-0.08,
        width_mult=1.03,
        min_clearance_cm=0.20,
        max_gap_fh=0.58,
        max_gap_tmp=0.52,
        seed=108,
    )
    ao_meshes["swept_medium"] = (ao_v_sm, ao_f_sm, 1.0)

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
