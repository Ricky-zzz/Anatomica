"""Build deterministic 2K UV-space skin source layers, region masks, and wrinkle normals.

Reads:
  - assets/flame/flame2023_Open.pkl
  - assets/flame/FLAME_masks.pkl
  - assets/flame/loop_subdiv_L1.npz

Writes:
  - assets/skin/micro_albedo.png (2048x2048 delighted neutral skin micro-detail)
  - assets/skin/pore_normal.png (2048x2048 tangent-space skin pore normal map)
  - assets/skin/uv_pos_lookup.npz (1024x1024 canonical 3D XYZ lookup for runtime overlays)
  - assets/skin/masks/*.png (2048x2048 anatomical grayscale region masks)
  - assets/skin/wrinkles/*.png (2048x2048 tangent-space wrinkle normal maps)

Usage:
    .venv\\Scripts\\python.exe scripts/build_skin_layers.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame.model import load_flame_masks, load_flame_model, load_loop_subdiv

FLAME_DIR = BASE_DIR / "assets" / "flame"
SKIN_DIR = BASE_DIR / "assets" / "skin"
MASKS_DIR = SKIN_DIR / "masks"
WRINKLES_DIR = SKIN_DIR / "wrinkles"

SIZE = 2048


def _rasterize_uv_attributes(
    uv: np.ndarray,
    faces: np.ndarray,
    v_attrs: np.ndarray,
    size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize per-vertex float attributes into a (size, size, C) UV image + valid bool mask."""
    n_ch = v_attrs.shape[1]
    out = np.zeros((size, size, n_ch), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    px = uv[:, 0] * (size - 1)
    py = (1.0 - uv[:, 1]) * (size - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        x0, y0 = float(px[i0]), float(py[i0])
        x1, y1 = float(px[i1]), float(py[i1])
        x2, y2 = float(px[i2]), float(py[i2])

        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if maxx < minx or maxy < miny:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue

        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        a0, a1, a2 = v_attrs[i0], v_attrs[i1], v_attrs[i2]
        interp = w0[..., None] * a0 + w1[..., None] * a1 + w2[..., None] * a2
        sub_out = out[miny : maxy + 1, minx : maxx + 1]
        sub_val = valid[miny : maxy + 1, minx : maxx + 1]
        sub_out[inside] = interp[inside]
        sub_val[inside] = True

    return out, valid


def _dilate_uv_border(img: np.ndarray, valid: np.ndarray, max_dist: int = 16) -> np.ndarray:
    """Nearest-neighbor bleed across UV island borders so bilinear sampling never hits black."""
    dist, indices = distance_transform_edt(~valid, return_indices=True)
    filled = img[indices[0], indices[1]]
    out = np.where((dist <= max_dist)[..., None] if img.ndim == 3 else (dist <= max_dist), filled, img)
    return out


def _height_to_normal_u8(height: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Convert a 2D heightfield into an OpenGL tangent-space normal map (uint8 RGB)."""
    gy, gx = np.gradient(height.astype(np.float32))
    # OpenGL tangent space: +X right, +Y up (image row decreases upward), +Z out
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= norm
    ny /= norm
    nz /= norm
    rgb = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _save_gray(arr01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr01 * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def _save_rgb(arr_u8: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8, mode="RGB").save(path)


def _hash_noise_2d(shape: Tuple[int, int], seed: int, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(shape).astype(np.float32)
    if sigma > 0:
        n = gaussian_filter(n, sigma=sigma)
    std = float(np.std(n)) + 1e-6
    return n / std


def main() -> None:
    t0 = time.perf_counter()
    flame_data = load_flame_model(FLAME_DIR / "flame2023_Open.pkl")
    masks_5k = load_flame_masks(FLAME_DIR)
    subdiv = load_loop_subdiv(FLAME_DIR)
    if subdiv is None:
        raise RuntimeError("Missing assets/flame/loop_subdiv_L1.npz. Run scripts/build_subdiv.py first.")

    # Normalize neutral template to canonical post-scale FLAME coordinates
    v0 = flame_data["v_template"].copy()
    scale = 2.25 / max(float(np.ptp(v0[:, 1])), 1e-6)
    v0 *= scale
    core = np.unique(np.concatenate([masks_5k["face"], masks_5k["scalp"]]))
    ctr = v0[core].mean(axis=0)
    ctr[1] -= 0.04
    ctr[2] -= 0.12
    v0 -= ctr

    v_hi = subdiv.subdivide_vertices(v0)
    v_exp = v_hi[subdiv.split_v_idx]

    # Build eroded lip vermilion weight on 5k then subdivide (crisp vermilion border)
    lips_5k = set(int(i) for i in masks_5k["lips"].tolist())
    faces_5k = flame_data["f"]
    ring1 = set()
    for tri in faces_5k:
        in_l = [int(i) in lips_5k for i in tri]
        if any(in_l) and not all(in_l):
            for idx, fl in zip(tri, in_l):
                if fl:
                    ring1.add(int(idx))
    ring2 = set()
    inner_l = lips_5k - ring1
    for tri in faces_5k:
        in_i = [int(i) in inner_l for i in tri]
        if any(in_i) and not all(in_i):
            for idx, fl in zip(tri, in_i):
                if fl:
                    ring2.add(int(idx))
    lip_w_5k = np.zeros(len(v0), dtype=np.float32)
    for vid in lips_5k:
        lip_w_5k[vid] = 0.0 if vid in ring1 else (0.55 if vid in ring2 else 1.0)
    lip_w_hi = np.asarray(subdiv.S @ lip_w_5k, dtype=np.float32)

    mask_keys = [
        "face", "nose", "forehead", "left_eye_region", "right_eye_region",
        "left_eyeball", "right_eyeball", "left_ear", "right_ear", "scalp", "neck",
    ]
    n_hi = len(v_hi)
    m_hi_cols = []
    for k in mask_keys:
        col = np.zeros(n_hi, dtype=np.float32)
        col[subdiv.masks_hi[k]] = 1.0
        m_hi_cols.append(col)

    v_attrs_hi = np.column_stack([v_hi.astype(np.float32), lip_w_hi[:, None], *m_hi_cols])
    v_attrs_exp = v_attrs_hi[subdiv.split_v_idx]

    print(f"Rasterizing 39,904 subdivided UV triangles at {SIZE}x{SIZE}...")
    uv_grid, valid = _rasterize_uv_attributes(subdiv.split_uv, subdiv.split_faces, v_attrs_exp, SIZE)
    uv_grid = _dilate_uv_border(uv_grid, valid, max_dist=16)

    X = uv_grid[:, :, 0]
    Y = uv_grid[:, :, 1]
    Z = uv_grid[:, :, 2]
    lip_m = np.clip(uv_grid[:, :, 3], 0.0, 1.0)
    m_map: Dict[str, np.ndarray] = {
        k: np.clip(uv_grid[:, :, 4 + i], 0.0, 1.0) for i, k in enumerate(mask_keys)
    }

    eb_l = m_map["left_eyeball"] > 0.5
    eb_r = m_map["right_eyeball"] > 0.5
    eyeballs = eb_l | eb_r
    skin_valid = valid & (~eyeballs)

    # Save 1024x1024 canonical 3D XYZ lookup for fast runtime UV cue projection
    pos_1k = np.stack([
        np.asarray(Image.fromarray(X).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float16),
        np.asarray(Image.fromarray(Y).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float16),
        np.asarray(Image.fromarray(Z).resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.float16),
    ], axis=-1)
    valid_1k = np.asarray(
        Image.fromarray((skin_valid.astype(np.uint8) * 255)).resize((1024, 1024), Image.Resampling.NEAREST)
    ) > 127
    SKIN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SKIN_DIR / "uv_pos_lookup.npz", xyz=pos_1k, skin_valid=valid_1k)

    # ---- 1. Anatomical 2K Grayscale Masks ----
    eye_l_c = v_hi[subdiv.masks_hi["left_eyeball"]].mean(axis=0)
    eye_r_c = v_hi[subdiv.masks_hi["right_eyeball"]].mean(axis=0)
    eye_y = 0.5 * float(eye_l_c[1] + eye_r_c[1])
    eye_x = 0.5 * float(abs(eye_l_c[0]) + abs(eye_r_c[0]))

    lips_soft = gaussian_filter(lip_m, sigma=3.0) * (~eyeballs)
    lips_dil = gaussian_filter(lip_m, sigma=22.0) * (~eyeballs)
    vermilion_border = np.clip((gaussian_filter(lip_m, sigma=6.0) - gaussian_filter(lip_m, sigma=1.5)) * 3.0, 0.0, 1.0)
    perioral = np.clip((lips_dil - lips_soft) * 2.2, 0.0, 1.0)

    cheeks = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        cheeks += np.exp(-(((X - sx * (eye_x + 0.07)) / 0.16) ** 2 + ((Y - (eye_y - 0.21)) / 0.14) ** 2))
    cheeks = np.clip(cheeks, 0.0, 1.0) * (Z > 0.02) * (~eyeballs) * (1.0 - lips_soft)

    t_zone = np.clip(
        np.exp(-((X / 0.14) ** 2 + ((Y - 0.44) / 0.16) ** 2)) * 0.85
        + np.exp(-((X / 0.08) ** 2 + ((Y - 0.02) / 0.18) ** 2)) * 1.0
        + np.exp(-((X / 0.10) ** 2 + ((Y + 0.50) / 0.10) ** 2)) * 0.65,
        0.0, 1.0,
    ) * (Z > 0.10) * (~eyeballs)

    eyelids = gaussian_filter(np.clip(m_map["left_eye_region"] + m_map["right_eye_region"], 0.0, 1.0), sigma=4.0) * (~eyeballs)
    under_eye = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        under_eye += np.exp(-(((X - sx * eye_x) / 0.11) ** 2 + ((Y - (eye_y - 0.095)) / 0.048) ** 2))
    under_eye = np.clip(under_eye, 0.0, 1.0) * (Z > 0.05) * (~eyeballs)

    forehead = gaussian_filter(m_map["forehead"], sigma=6.0) * (~eyeballs)
    nose = gaussian_filter(m_map["nose"], sigma=4.0) * (~eyeballs)
    face = gaussian_filter(m_map["face"], sigma=6.0) * (~eyeballs)

    # Clean frontal mid-cheek reference patch for CIELAB Monk locking
    cheek_ref = (
        (np.abs(X) > 0.16) & (np.abs(X) < 0.32) & (Y > -0.14) & (Y < 0.02) & (Z > 0.12) & skin_valid
    ).astype(np.float32)

    masks_out = {
        "skin_valid": skin_valid.astype(np.float32),
        "face": face,
        "lips": lips_soft,
        "vermilion_border": vermilion_border,
        "cheeks": cheeks,
        "t_zone": t_zone,
        "nose": nose,
        "eyelids": eyelids,
        "perioral": perioral,
        "forehead": forehead,
        "under_eye": under_eye,
        "left_eyeball": eb_l.astype(np.float32),
        "right_eyeball": eb_r.astype(np.float32),
        "cheek_ref": cheek_ref,
    }
    for name, arr in masks_out.items():
        _save_gray(arr, MASKS_DIR / f"{name}.png")

    # ---- 2. Delighted Skin Micro-Albedo & Multi-Scale Pore Normal (2K) ----
    # Multi-scale deterministic fBm in UV space (zero-mean, delighted)
    n_macro = _hash_noise_2d((SIZE, SIZE), seed=101, sigma=28.0)
    n_mid = _hash_noise_2d((SIZE, SIZE), seed=202, sigma=7.5)
    n_fine = _hash_noise_2d((SIZE, SIZE), seed=303, sigma=1.8)
    n_pore = _hash_noise_2d((SIZE, SIZE), seed=404, sigma=0.9)

    # Subtle mottled dermal variation (R/G/B slightly offset for natural hemoglobin/melanin grain)
    n_r = _hash_noise_2d((SIZE, SIZE), seed=501, sigma=18.0)
    n_b = _hash_noise_2d((SIZE, SIZE), seed=502, sigma=18.0)
    micro_r = 0.45 * n_macro + 0.30 * n_mid + 0.15 * n_fine + 0.25 * n_r
    micro_g = 0.45 * n_macro + 0.30 * n_mid + 0.15 * n_fine
    micro_b = 0.45 * n_macro + 0.30 * n_mid + 0.15 * n_fine + 0.20 * n_b

    # Enforce strict zero mean inside cheek_ref so Monk CIELAB tone stays exact
    ref_bool = cheek_ref > 0.5
    micro_rgb = np.stack([micro_r, micro_g, micro_b], axis=-1)
    for ch in range(3):
        micro_rgb[:, :, ch] -= float(micro_rgb[:, :, ch][ref_bool].mean())
    micro_albedo_u8 = np.clip(128.0 + micro_rgb * 9.0, 0, 255).astype(np.uint8)
    micro_albedo_u8[eyeballs] = 128
    _save_rgb(micro_albedo_u8, SKIN_DIR / "micro_albedo.png")

    # Pore heightfield: deeper pores on nose/T-zone/medial cheeks, subtle micro-grain elsewhere, vertical lines on lips
    pore_pits = -np.maximum(0.0, n_pore - 0.55) ** 1.35
    pore_weight = (0.35 + 0.65 * np.clip(t_zone + 0.6 * nose + 0.45 * cheeks, 0.0, 1.0)) * (1.0 - 0.7 * eyelids)
    lip_lines = np.sin(X * 260.0 + n_mid * 1.2) * 0.25 * lips_soft
    pore_height = (pore_pits * 0.65 * pore_weight + n_fine * 0.12 + lip_lines) * (~eyeballs)
    pore_normal_u8 = _height_to_normal_u8(pore_height, strength=1.15)
    pore_normal_u8[eyeballs] = np.array([128, 128, 255], dtype=np.uint8)
    _save_rgb(pore_normal_u8, SKIN_DIR / "pore_normal.png")

    # ---- 3. Six 2K Wrinkle Tangent-Space Normal Layers ----
    front = (Z > -0.05).astype(np.float32) * (~eyeballs)

    # 3a. Forehead furrows (3 gently curved horizontal grooves)
    fh_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for fy in (0.385, 0.455, 0.525):
        arch = fy - 0.18 * (X ** 2)
        fh_h -= np.exp(-(((Y - arch) / 0.011) ** 2)) * np.exp(-((X / 0.24) ** 4))
    fh_h *= forehead * front
    _save_rgb(_height_to_normal_u8(fh_h, strength=2.6), WRINKLES_DIR / "forehead_furrows.png")

    # 3b. Glabellar "11" lines
    glab_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        glab_h -= np.exp(-(((X - sx * 0.036) / 0.009) ** 2 + ((Y - 0.295) / 0.048) ** 2))
    glab_h *= front
    _save_rgb(_height_to_normal_u8(glab_h, strength=2.4), WRINKLES_DIR / "glabellar.png")

    # 3c. Crow's feet (3 radiating lateral canthal lines per eye)
    crows_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        ox = sx * (eye_x + 0.115)
        oy = eye_y - 0.005
        dx = (X - ox) * sx
        dy = Y - oy
        radial_env = np.clip(dx / 0.02, 0.0, 1.0) * np.exp(-((dx - 0.065) / 0.065) ** 2)
        for slope in (-0.38, 0.0, 0.36):
            line_dist = dy - slope * dx
            crows_h -= np.exp(-((line_dist / 0.0085) ** 2)) * radial_env
    crows_h *= front
    _save_rgb(_height_to_normal_u8(crows_h, strength=2.2), WRINKLES_DIR / "crows_feet.png")

    # 3d. Nasolabial folds (alar wing -> mouth corner)
    nl_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        # Curve x(y) from ~0.11 at y=-0.06 to ~0.23 at y=-0.30
        t_y = np.clip((-0.05 - Y) / 0.27, 0.0, 1.0)
        x_curve = sx * (0.105 + 0.135 * (t_y ** 0.85))
        y_env = np.exp(-(((Y + 0.185) / 0.115) ** 2)) * (Y < -0.02) * (Y > -0.36)
        nl_h -= np.exp(-(((X - x_curve) / 0.014) ** 2)) * y_env
    nl_h *= front * (1.0 - lips_soft)
    _save_rgb(_height_to_normal_u8(nl_h, strength=3.0), WRINKLES_DIR / "nasolabial.png")

    # 3e. Marionette lines (mouth corner -> chin)
    mar_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        t_y = np.clip((-0.30 - Y) / 0.22, 0.0, 1.0)
        x_curve = sx * (0.205 + 0.030 * t_y)
        y_env = np.exp(-(((Y + 0.425) / 0.095) ** 2)) * (Y < -0.29) * (Y > -0.56)
        mar_h -= np.exp(-(((X - x_curve) / 0.013) ** 2)) * y_env
    mar_h *= front * (1.0 - lips_soft)
    _save_rgb(_height_to_normal_u8(mar_h, strength=2.6), WRINKLES_DIR / "marionette.png")

    # 3f. Tear trough (infraorbital curve)
    tt_h = np.zeros((SIZE, SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        cx = sx * (eye_x - 0.015)
        y_curve = (eye_y - 0.092) + 0.35 * ((X - cx) ** 2)
        x_env = np.exp(-(((X - cx) / 0.085) ** 2))
        tt_h -= np.exp(-(((Y - y_curve) / 0.011) ** 2)) * x_env
    tt_h *= front
    _save_rgb(_height_to_normal_u8(tt_h, strength=2.2), WRINKLES_DIR / "tear_trough.png")

    elapsed = time.perf_counter() - t0
    print(f"Built all 2K skin layers, {len(masks_out)} masks, and 6 wrinkle normals in {elapsed:.2f}s -> {SKIN_DIR}")


if __name__ == "__main__":
    main()
