"""Deterministic CPU Skin PBR Compositor (1K/2K) with exact CIELAB Monk 1-10 calibration.

Zero-drift guarantee: produces only UV texture maps (albedo, tangent normal,
metallicRoughness, occlusion) and never modifies mesh vertices.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from config.settings import BASE_DIR, settings
from src.renderers.flame.model import MONK_PALETTE, iris_radius_factor
from src.schema.trait_schema import TraitSchema

SKIN_ASSETS_DIR = BASE_DIR / "assets" / "skin"
CACHE_ROOT = settings.results_dir / "cache" / "textures"
COMPOSITOR_VERSION = "v2.1"

WRINKLE_KEYS = (
    "forehead_furrows",
    "glabellar",
    "crows_feet",
    "nasolabial",
    "marionette",
    "tear_trough",
)

MASK_KEYS = (
    "skin_valid",
    "face",
    "lips",
    "vermilion_border",
    "cheeks",
    "t_zone",
    "nose",
    "eyelids",
    "perioral",
    "forehead",
    "under_eye",
    "left_eyeball",
    "right_eyeball",
    "cheek_ref",
)

_ASSET_CACHE: Dict[int, Dict[str, Any]] = {}


@dataclass
class SkinPBRResult:
    albedo: Image.Image
    normal: Image.Image
    metallic_roughness: Image.Image
    ao: Image.Image
    cache_hit: bool
    build_ms: float
    cache_key: str
    resolution: int


# ---------------------------------------------------------------------------
# Pure-NumPy IEC 61966-2-1 sRGB <-> CIELAB (D65) & CIEDE2000 (Delta E00)
# ---------------------------------------------------------------------------
def srgb_to_linear(rgb01: np.ndarray) -> np.ndarray:
    c = np.clip(rgb01, 0.0, 1.0).astype(np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0).astype(np.float32)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def srgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 1] (..., 3) to CIE L*a*b* (D65)."""
    lin = srgb_to_linear(rgb01)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) (..., 3) to sRGB in [0, 1]."""
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + (a / 500.0)
    fz = fy - (b_ch / 200.0)

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    x = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa) * 1.00000
    z = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return np.clip(linear_to_srgb(np.stack([r, g, b], axis=-1)), 0.0, 1.0).astype(np.float32)


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Exact CIEDE2000 color difference (Sharma, Wu, Dalal 2005) on (..., 3) float arrays."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    C_prod = C1p * C2p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(C_prod == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(np.maximum(C_prod, 0.0)) * np.sin(np.radians(dhp * 0.5))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)

    h_sum = h1p + h2p
    h_diff = np.abs(h1p - h2p)
    h_bar_p = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L_term = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    return np.sqrt(
        (dLp / S_L) ** 2
        + (dCp / S_C) ** 2
        + (dHp / S_H) ** 2
        + R_T * (dCp / S_C) * (dHp / S_H)
    )


def skin_assets_available(skin_dir: Path = SKIN_ASSETS_DIR) -> bool:
    return (
        (skin_dir / "ao.png").exists()
        and (skin_dir / "micro_albedo.png").exists()
        and (skin_dir / "pore_normal.png").exists()
        and (skin_dir / "uv_pos_lookup.npz").exists()
    )


def _load_source_assets(resolution: int, skin_dir: Path = SKIN_ASSETS_DIR) -> Dict[str, Any]:
    cached = _ASSET_CACHE.get(resolution)
    if cached is not None:
        return cached

    def _load_gray(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            g = im.convert("L")
            if g.size != (resolution, resolution):
                g = g.resize((resolution, resolution), Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.float32) / 255.0

    def _load_rgb(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (resolution, resolution):
                rgb = rgb.resize((resolution, resolution), Image.Resampling.BILINEAR)
            return np.asarray(rgb, dtype=np.float32) / 255.0

    masks = {k: _load_gray(skin_dir / "masks" / f"{k}.png") for k in MASK_KEYS}
    wrinkles = {k: _load_rgb(skin_dir / "wrinkles" / f"{k}.png") * 2.0 - 1.0 for k in WRINKLE_KEYS}
    ao = _load_gray(skin_dir / "ao.png")
    micro = _load_rgb(skin_dir / "micro_albedo.png") - 0.5
    pore_n = _load_rgb(skin_dir / "pore_normal.png") * 2.0 - 1.0

    with np.load(skin_dir / "uv_pos_lookup.npz", allow_pickle=False) as d:
        xyz_1k = np.asarray(d["xyz"], dtype=np.float32)
    if xyz_1k.shape[0] != resolution:
        xyz_ch = [
            np.asarray(
                Image.fromarray(xyz_1k[:, :, c]).resize((resolution, resolution), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            for c in range(3)
        ]
        xyz = np.stack(xyz_ch, axis=-1)
    else:
        xyz = xyz_1k

    # Clamp eyeball AO so interior socket shadows never turn eyeballs dark
    eb_any = np.clip(masks["left_eyeball"] + masks["right_eyeball"], 0.0, 1.0)
    ao = np.where(eb_any > 0.5, np.maximum(ao, 0.90), np.clip(ao, 0.25, 1.0))

    bundle = {
        "masks": masks,
        "wrinkles": wrinkles,
        "ao": ao,
        "micro": micro,
        "pore_n": pore_n,
        "xyz": xyz,
    }
    _ASSET_CACHE[resolution] = bundle
    return bundle


def _blend_normals_whiteout(base_n: np.ndarray, detail_n: np.ndarray, weight: float) -> np.ndarray:
    """Whiteout tangent-space normal blending preserving unit length."""
    if weight <= 1e-4:
        return base_n
    nx = base_n[..., 0] + detail_n[..., 0] * weight
    ny = base_n[..., 1] + detail_n[..., 1] * weight
    nz = base_n[..., 2]
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1)


def _compute_cache_key(
    schema: TraitSchema,
    params: Dict[str, Any],
    geriatric_strength: float,
    resolution: int,
) -> str:
    payload = {
        "v": COMPOSITOR_VERSION,
        "res": int(resolution),
        "sex": schema.sex.value,
        "age": schema.age.value,
        "age_years": round(float(params.get("age_years", 35.0)), 2),
        "skin_tone": schema.skin_tone.value,
        "skin_tone_shift": round(float(params.get("skin_tone_shift", 0.0)), 3),
        "geriatric_strength": round(float(geriatric_strength), 3),
        "tints": {k: round(float(v), 4) for k, v in sorted(params["material_tints"].items())},
        "custom": params.get("custom_3d_effects") or [],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _paint_uv_eyeballs(
    albedo: np.ndarray,
    xyz: np.ndarray,
    masks: Dict[str, np.ndarray],
    schema: TraitSchema,
    tints: Dict[str, float],
    age_years: float,
) -> None:
    """Paint high-res fibrous iris, limbal ring, round pupil, and sclera onto eyeball UV islands."""
    sclera = np.array([0.96, 0.955, 0.945], dtype=np.float32)
    jaund = float(tints.get("sclera_tint_yellow", 0.0))
    if jaund > 0:
        sclera = (1.0 - 0.85 * jaund) * sclera + (0.85 * jaund) * np.array([0.92, 0.81, 0.22], dtype=np.float32)
    glassy = float(tints.get("glassy_eyes_level", 0.0))
    if glassy > 0:
        sclera = (1.0 - 0.25 * glassy) * sclera + (0.25 * glassy) * np.array([0.88, 0.95, 1.0], dtype=np.float32)

    iris_r = iris_radius_factor(schema.age.value, age_years)
    for eb_key in ("left_eyeball", "right_eyeball"):
        m = masks[eb_key] > 0.5
        if not np.any(m):
            continue
        pts = xyz[m]
        p05, p95 = np.percentile(pts, [5, 95], axis=0)
        center = 0.5 * (p05 + p95)
        radius = max(float(p95[0] - p05[0]) * 0.5, 1e-4)
        dx = (pts[:, 0] - center[0]) / radius
        dy = (pts[:, 1] - center[1]) / radius
        dz = (pts[:, 2] - center[2]) / radius
        radial = np.hypot(dx, dy)
        angle = np.arctan2(dy, dx)
        front = dz > 0.12

        # Peripheral sclera warmth/capillaries near outer rim
        periph = np.clip((radial - iris_r * 1.15) / 0.55, 0.0, 1.0)
        col = np.tile(sclera, (len(pts), 1))
        col = col * (1.0 - 0.08 * periph[:, None]) + np.array([0.92, 0.78, 0.76], dtype=np.float32) * (0.08 * periph[:, None])

        # Iris with radial fiber texture + dark limbal ring + soft inner pupil
        in_iris = front & (radial < iris_r)
        if np.any(in_iris):
            r_norm = radial[in_iris] / max(iris_r, 1e-4)
            ang_i = angle[in_iris]
            fibers = 0.5 + 0.35 * np.sin(ang_i * 26.0 + r_norm * 4.0) + 0.15 * np.cos(ang_i * 53.0)
            limbal = np.clip((r_norm - 0.80) / 0.20, 0.0, 1.0) ** 1.6
            base_iris = np.array([0.27, 0.17, 0.11], dtype=np.float32)
            light_iris = np.array([0.38, 0.25, 0.16], dtype=np.float32)
            iris_col = base_iris * (1.0 - 0.45 * fibers[:, None]) + light_iris * (0.45 * fibers[:, None])
            iris_col = iris_col * (1.0 - 0.65 * limbal[:, None]) + np.array([0.07, 0.05, 0.04], dtype=np.float32) * (0.65 * limbal[:, None])
            col[in_iris] = iris_col

        in_pupil = front & (radial < iris_r * 0.46)
        col[in_pupil] = np.array([0.04, 0.04, 0.05], dtype=np.float32)
        albedo[m] = col


def _apply_custom_cues_uv(
    albedo: np.ndarray,
    normal: np.ndarray,
    xyz: np.ndarray,
    skin_valid: np.ndarray,
    effects: List[Dict[str, Any]],
) -> np.ndarray:
    """Apply crisp 1K/2K UV overlays (bruise, rash, scar + normal ridge, bleeding, swelling blush)."""
    if not effects:
        return normal

    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    front = (Z > -0.15).astype(np.float32) * skin_valid

    region_anchors = {
        "cheek": (0.33, -0.07, 0.16, 0.15),
        "under_eye": (0.22, 0.03, 0.10, 0.07),
        "eye": (0.22, 0.16, 0.11, 0.08),
        "jaw": (0.34, -0.35, 0.15, 0.14),
        "temple": (0.38, 0.26, 0.11, 0.11),
        "forehead": (0.14, 0.42, 0.15, 0.10),
        "nose": (0.04, 0.02, 0.07, 0.10),
        "lips": (0.08, -0.30, 0.11, 0.07),
        "chin": (0.05, -0.49, 0.12, 0.10),
        "neck": (0.11, -0.72, 0.15, 0.15),
        "face": (0.24, -0.06, 0.18, 0.18),
    }
    paired = {"cheek", "under_eye", "eye", "jaw", "temple"}

    for eff in effects:
        cat = eff.get("category", "other")
        region = eff.get("region", "face")
        lat = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        orientation = eff.get("orientation") or ("vertical" if region == "under_eye" else "diagonal")
        bx, by, rx, ry = region_anchors.get(region, region_anchors["face"])

        if lat == "left":
            sides = [1.0]
        elif lat == "right":
            sides = [-1.0]
        elif lat == "bilateral" or region in paired:
            sides = [1.0, -1.0]
        else:
            sides = [0.0]

        for s in sides:
            cx = s * bx if s != 0.0 else 0.0
            if s > 0:
                side_gate = np.clip((X - 0.02) / 0.07, 0.0, 1.0)
            elif s < 0:
                side_gate = np.clip((-X - 0.02) / 0.07, 0.0, 1.0)
            else:
                side_gate = np.ones_like(X)

            gauss = np.exp(-(((X - cx) / rx) ** 2 + ((Y - by) / ry) ** 2)) * side_gate * front

            if cat == "bruise":
                core = np.exp(-(((X - cx) / (rx * 0.65)) ** 2 + ((Y - by) / (ry * 0.65)) ** 2)) * side_gate * front
                halo = np.exp(-(((X - cx) / (rx * 1.15)) ** 2 + ((Y - by) / (ry * 1.15)) ** 2)) * side_gate * front
                ha = np.clip(halo * min(0.32 * intensity, 0.42), 0.0, 0.5)[..., None]
                albedo[:] = (1.0 - ha) * albedo + ha * np.array([0.54, 0.50, 0.30], dtype=np.float32)
                ca = np.clip(core * min(0.66 * intensity, 0.78), 0.0, 0.8)[..., None]
                albedo[:] = (1.0 - ca) * albedo + ca * np.array([0.30, 0.20, 0.44], dtype=np.float32)

            elif cat == "rash":
                n1 = 0.5 + 0.5 * np.sin(X * 68.0 + np.cos(Y * 54.0)) * np.cos(Y * 72.0 - np.sin(X * 48.0))
                n2 = 0.5 + 0.5 * np.sin(X * 145.0) * np.sin(Y * 138.0)
                spots = np.clip((0.65 * n1 + 0.35 * n2 - 0.25) * 1.6, 0.0, 1.0)
                ra = np.clip(gauss * spots * min(0.65 * intensity, 0.78), 0.0, 0.85)[..., None]
                albedo[:] = (1.0 - ra) * albedo + ra * np.array([0.84, 0.24, 0.26], dtype=np.float32)

            elif cat in ("scar", "bleeding"):
                dx = X - cx
                dy = Y - by
                if orientation == "horizontal":
                    u_along, u_perp = dx, dy
                elif orientation == "diagonal":
                    slope = s if s != 0.0 else 1.0
                    u_along = 0.65 * slope * dx - 0.75 * dy
                    u_perp = 0.75 * dx + 0.65 * slope * dy
                else:
                    u_along, u_perp = dy, dx

                line_len = 0.095 * (0.85 + 0.22 * min(intensity, 1.3))
                ridge = np.exp(-((u_perp / 0.009) ** 2)) * np.exp(-((u_along / line_len) ** 4)) * side_gate * front
                peri = np.exp(-((u_perp / 0.028) ** 2)) * np.exp(-((u_along / (line_len * 1.15)) ** 4)) * side_gate * front

                p_col = np.array([0.74, 0.22, 0.22], dtype=np.float32) if cat == "bleeding" else np.array([0.78, 0.48, 0.46], dtype=np.float32)
                pa = np.clip(peri * min((0.35 if cat == "bleeding" else 0.18) * intensity, 0.45), 0.0, 0.5)[..., None]
                albedo[:] = (1.0 - pa) * albedo + pa * p_col

                r_col = np.array([0.52, 0.05, 0.07], dtype=np.float32) if cat == "bleeding" else np.array([0.74, 0.52, 0.50], dtype=np.float32)
                ra = np.clip(ridge * min(0.85 * intensity, 0.92), 0.0, 0.95)[..., None]
                albedo[:] = (1.0 - ra) * albedo + ra * r_col

                # Add tangent-space scar ridge normal
                gy, gx = np.gradient(ridge)
                snx, sny = -gx * 2.5, gy * 2.5
                snz = np.ones_like(snx)
                snorm = np.sqrt(snx * snx + sny * sny + snz * snz) + 1e-8
                scar_n = np.stack([snx / snorm, sny / snorm, snz / snorm], axis=-1)
                normal = _blend_normals_whiteout(normal, scar_n, weight=min(intensity, 1.2))

            elif cat == "swelling":
                ba = np.clip(gauss * min(0.22 * intensity, 0.30), 0.0, 0.35)[..., None]
                albedo[:] = (1.0 - ba) * albedo + ba * np.array([0.85, 0.42, 0.40], dtype=np.float32)

    return normal


def compose_skin_pbr(
    schema: TraitSchema,
    params: Dict[str, Any],
    geriatric_strength: float,
    resolution: Optional[int] = None,
    use_cache: bool = True,
    skin_dir: Path = SKIN_ASSETS_DIR,
    cache_dir: Path = CACHE_ROOT,
) -> SkinPBRResult:
    """Build or load cached 1K/2K deterministic PBR skin maps for a clinical patient state."""
    res = int(resolution or settings.skin_texture_size or 1024)
    cache_key = _compute_cache_key(schema, params, geriatric_strength, res)
    entry_dir = cache_dir / cache_key

    t0 = time.perf_counter()
    if use_cache and (entry_dir / "albedo.png").exists() and (entry_dir / "normal.png").exists() and (entry_dir / "mr.png").exists() and (entry_dir / "ao.png").exists():
        albedo_im = Image.open(entry_dir / "albedo.png").convert("RGB")
        normal_im = Image.open(entry_dir / "normal.png").convert("RGB")
        mr_im = Image.open(entry_dir / "mr.png").convert("RGB")
        ao_im = Image.open(entry_dir / "ao.png").convert("L")
        albedo_im.load(); normal_im.load(); mr_im.load(); ao_im.load()
        return SkinPBRResult(
            albedo=albedo_im,
            normal=normal_im,
            metallic_roughness=mr_im,
            ao=ao_im,
            cache_hit=True,
            build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cache_key=cache_key,
            resolution=res,
        )

    assets = _load_source_assets(res, skin_dir=skin_dir)
    masks = assets["masks"]
    wrinkles = assets["wrinkles"]
    ao = assets["ao"]
    micro = assets["micro"]
    pore_n = assets["pore_n"]
    xyz = assets["xyz"]

    tints = params["material_tints"]
    age_years = float(params.get("age_years", 35.0))
    skin_valid = masks["skin_valid"]
    skin_bool = skin_valid > 0.5
    cheek_ref_bool = masks["cheek_ref"] > 0.5

    # 1. Target Monk sRGB -> CIELAB
    monk_rgb_u8 = MONK_PALETTE.get(schema.skin_tone.value, (228, 184, 144))
    target_rgb01 = np.array(monk_rgb_u8, dtype=np.float32) / 255.0
    target_lab = srgb_to_lab(target_rgb01[None, :])[0]
    tone_shift = float(params.get("skin_tone_shift", 0.0))
    if tone_shift != 0.0:
        # Positive shift = darker (higher Monk tier)
        target_lab = target_lab.copy()
        target_lab[0] = float(np.clip(target_lab[0] - tone_shift * 4.5, 8.0, 96.0))

    # 2. Neutral base + delighted micro-albedo + subtle anatomical warmth zones
    albedo = np.broadcast_to(target_rgb01, (res, res, 3)).copy()
    albedo += micro * 0.22  # subtle natural pore/mottling detail

    # Subtle physiological color zones (warm cheeks/nose, slight under-eye cool shadow)
    cheek_warm = np.array([0.86, 0.44, 0.40], dtype=np.float32)
    nose_warm = np.array([0.82, 0.48, 0.44], dtype=np.float32)
    under_eye_cool = np.array([0.46, 0.40, 0.48], dtype=np.float32)

    albedo = albedo * (1.0 - 0.045 * masks["cheeks"][..., None]) + cheek_warm * (0.045 * masks["cheeks"][..., None])
    albedo = albedo * (1.0 - 0.035 * masks["nose"][..., None]) + nose_warm * (0.035 * masks["nose"][..., None])
    albedo = albedo * (1.0 - 0.050 * masks["under_eye"][..., None]) + under_eye_cool * (0.050 * masks["under_eye"][..., None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # 3. Exact CIELAB Monk cheek reference patch lock (Delta E00 < 0.5 on unlit cheek)
    lab = srgb_to_lab(albedo)
    cur_cheek_lab = lab[cheek_ref_bool].mean(axis=0)
    delta_lab = target_lab - cur_cheek_lab
    lab[skin_bool] += delta_lab
    lab[..., 0] = np.clip(lab[..., 0], 1.0, 99.0)

    # 4. Clinical skin color signs in CIELAB / sRGB (applied AFTER Monk lock)
    jaund_skin = float(tints.get("skin_tint_yellow", 0.0))
    if jaund_skin > 0:
        # Monk-aware bilirubin shift: strong +b* yellow undertone across all 10 skin tones
        darkness = float(np.clip((75.0 - target_lab[0]) / 55.0, 0.0, 1.0))
        lab[skin_bool, 2] += (18.0 + 6.0 * darkness) * jaund_skin
        lab[skin_bool, 1] -= 2.5 * jaund_skin
        lab[skin_bool, 0] += (1.5 * (1.0 - darkness)) * jaund_skin

    pallor = float(tints.get("lips_pallor_level", 0.0))
    if pallor > 0:
        lab[skin_bool, 1] -= 4.5 * pallor
        lab[skin_bool, 2] -= 2.0 * pallor
        lab[skin_bool, 0] = np.clip(lab[skin_bool, 0] + 3.0 * pallor, 1.0, 99.0)

    albedo = lab_to_srgb(lab)

    # Flushing (febrile cheeks + forehead + nose)
    flush = float(tints.get("cheeks_flush_red", 0.0))
    if flush > 0:
        flush_zone = np.clip(masks["cheeks"] * 1.0 + masks["forehead"] * 0.35 + masks["nose"] * 0.45, 0.0, 1.0)
        fa = (flush_zone * min(0.55 * flush, 0.68))[..., None]
        albedo = (1.0 - fa) * albedo + fa * np.array([0.86, 0.24, 0.26], dtype=np.float32)

    # Rhinorrhea nostril redness
    rhino = float(tints.get("rhinorrhea_level", 0.0))
    if rhino > 0:
        Y_map = xyz[..., 1]
        nostril_zone = masks["nose"] * np.exp(-(((Y_map + 0.09) / 0.075) ** 2))
        ra = (nostril_zone * min(0.45 * rhino, 0.55))[..., None]
        albedo = (1.0 - ra) * albedo + ra * np.array([0.84, 0.32, 0.32], dtype=np.float32)

    # Epiphora lower eyelid rim redness (unilateral/bilateral)
    X_map, Y_map = xyz[..., 0], xyz[..., 1]
    for side_sign, key in ((1.0, "epiphora_left"), (-1.0, "epiphora_right")):
        ep_w = float(tints.get(key, 0.0))
        if ep_w > 0:
            side_m = (X_map > 0.02) if side_sign > 0 else (X_map < -0.02)
            rim = masks["under_eye"] * side_m.astype(np.float32)
            ea = (rim * min(0.28 * ep_w, 0.36))[..., None]
            albedo = (1.0 - ea) * albedo + ea * np.array([0.84, 0.56, 0.58], dtype=np.float32)

    # 5. Vermilion lips (Monk-adaptive natural tone + pallor + cyanosis + perioral halo)
    lip_m = masks["lips"]
    melanin = float(np.clip((80.0 - target_lab[0]) / 60.0, 0.0, 1.0))
    natural_lip = (1.0 - melanin) * np.array([0.70, 0.36, 0.38], dtype=np.float32) + melanin * np.array([0.36, 0.20, 0.20], dtype=np.float32)
    lip_strength = 0.62 if schema.sex.value == "female" else 0.50
    lip_col = (1.0 - lip_strength) * target_rgb01 + lip_strength * natural_lip

    if pallor > 0:
        pa = min(0.78 * pallor, 0.85)
        lip_col = (1.0 - pa) * lip_col + pa * (0.72 * target_rgb01 + 0.28 * np.array([0.88, 0.82, 0.80], dtype=np.float32))

    cyanosis = float(tints.get("lips_cyanosis_level", 0.0))
    if cyanosis > 0:
        ca = min(0.84 * cyanosis, 0.90)
        lip_col = (1.0 - ca) * lip_col + ca * np.array([0.30, 0.32, 0.68], dtype=np.float32)
        peri_a = (masks["perioral"] * min(0.32 * cyanosis, 0.42))[..., None]
        albedo = (1.0 - peri_a) * albedo + peri_a * np.array([0.34, 0.36, 0.64], dtype=np.float32)

    albedo = albedo * (1.0 - lip_m[..., None]) + lip_col * lip_m[..., None]

    # Subtle geriatric lip/crease shading (only slight AO reinforcement, crispness comes from normal map)
    g = float(np.clip(geriatric_strength, 0.0, 1.4))

    # 6. Normal map: micro-pores (subtle) + age-weighted wrinkle layers (0.0 mm vertex drift)
    flat_n = np.zeros_like(pore_n)
    flat_n[..., 2] = 1.0
    normal = _blend_normals_whiteout(flat_n, pore_n, weight=0.58)
    if g > 0.02:
        wrinkle_weights = {
            "forehead_furrows": 0.90 * g,
            "glabellar": 0.75 * g,
            "crows_feet": 0.85 * g,
            "nasolabial": 1.00 * g,
            "marionette": 0.85 * g,
            "tear_trough": 0.70 * g,
        }
        for wkey, wval in wrinkle_weights.items():
            normal = _blend_normals_whiteout(normal, wrinkles[wkey], weight=wval)

    # 7. Custom UV clinical cues (bruise, rash, scar + normal ridge, bleeding, swelling blush)
    normal = _apply_custom_cues_uv(albedo, normal, xyz, skin_valid, params.get("custom_3d_effects") or [])

    # 8. Crisp UV eyeballs (iris, limbal ring, pupil, sclera + icterus/glassy)
    _paint_uv_eyeballs(albedo, xyz, masks, schema, tints, age_years)

    # 9. Anatomical roughness + dynamic clinical wetness (diaphoresis, rhinorrhea, epiphora)
    rough = np.full((res, res), 0.66, dtype=np.float32)
    rough = rough * (1.0 - 0.28 * masks["t_zone"]) + 0.50 * (0.28 * masks["t_zone"])
    rough = rough * (1.0 - 0.35 * masks["nose"]) + 0.48 * (0.35 * masks["nose"])
    rough = rough * (1.0 - 0.70 * lip_m) + 0.34 * (0.70 * lip_m)
    rough = rough * (1.0 - 0.35 * masks["eyelids"]) + 0.44 * (0.35 * masks["eyelids"])

    # Diaphoresis glossy forehead + T-zone sheen
    diaph = float(tints.get("diaphoresis_level", 0.0))
    if diaph > 0:
        wet_d = np.clip((masks["forehead"] * 0.95 + masks["t_zone"] * 0.65) * min(diaph, 1.0), 0.0, 1.0)
        rough = rough * (1.0 - wet_d * 0.78) + 0.11 * (wet_d * 0.78)

    # Rhinorrhea wet philtrum/nostril trail
    if rhino > 0:
        philtrum = np.exp(-((X_map / 0.045) ** 2 + ((Y_map + 0.17) / 0.09) ** 2)) * (xyz[..., 2] > 0.15)
        wet_r = np.clip(philtrum * min(rhino, 1.0), 0.0, 1.0)
        rough = rough * (1.0 - wet_r * 0.85) + 0.08 * (wet_r * 0.85)

    # Epiphora unilateral/bilateral wet cheek tear track
    for side_sign, key in ((1.0, "epiphora_left"), (-1.0, "epiphora_right")):
        ep_w = float(tints.get(key, 0.0))
        if ep_w > 0:
            track_x = side_sign * 0.20
            tear_track = (
                np.exp(-(((X_map - track_x) / 0.032) ** 2))
                * np.clip((0.12 - Y_map) / 0.04, 0.0, 1.0)
                * np.clip((Y_map + 0.24) / 0.06, 0.0, 1.0)
                * (xyz[..., 2] > 0.10)
            )
            wet_e = np.clip(tear_track * min(ep_w, 1.0), 0.0, 1.0)
            rough = rough * (1.0 - wet_e * 0.86) + 0.08 * (wet_e * 0.86)

    # Glossy eyeballs (0.18 roughness gives bright sclera + crisp catchlight without IBL)
    eb_any = np.clip(masks["left_eyeball"] + masks["right_eyeball"], 0.0, 1.0)
    rough = np.where(eb_any > 0.5, 0.18, rough)

    # Pack images
    albedo_u8 = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)
    normal_u8 = np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    ao_u8 = np.clip(ao * 255.0, 0, 255).astype(np.uint8)
    rough_u8 = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    metal_u8 = np.zeros((res, res), dtype=np.uint8)
    mr_u8 = np.stack([ao_u8, rough_u8, metal_u8], axis=-1)

    albedo_im = Image.fromarray(albedo_u8, mode="RGB")
    normal_im = Image.fromarray(normal_u8, mode="RGB")
    mr_im = Image.fromarray(mr_u8, mode="RGB")
    ao_im = Image.fromarray(ao_u8, mode="L")

    if use_cache:
        entry_dir.mkdir(parents=True, exist_ok=True)
        albedo_im.save(entry_dir / "albedo.png", compress_level=1)
        normal_im.save(entry_dir / "normal.png", compress_level=1)
        mr_im.save(entry_dir / "mr.png", compress_level=1)
        ao_im.save(entry_dir / "ao.png", compress_level=1)

    return SkinPBRResult(
        albedo=albedo_im,
        normal=normal_im,
        metallic_roughness=mr_im,
        ao=ao_im,
        cache_hit=False,
        build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        cache_key=cache_key,
        resolution=res,
    )
