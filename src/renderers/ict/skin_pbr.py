"""Anatomica Plan 2 (Phase 3) — ICT-FaceKit 2K Skin PBR Compositor & SSS-ready GLB exporter.

Produces:
  - Dedicated 2K M_Face PBR maps (albedo, tangent normal, metallicRoughness, ao_sss)
  - Dedicated 1K M_BackHead PBR maps (albedo, tangent normal, metallicRoughness, ao_sss)
  - Exact 2-pass CIELAB Monk 1-10 calibration (texture ΔE00 < 0.25 on cheek_ref)
  - Strict age-gated normal strength (silky-smooth 0.04-0.12 for Infant/Child/Teen)
  - Dual-zone roughness (T-zone natural oil sheen vs matte velour cheeks)
  - Packed ao_sss occlusionTexture: (R=AO, G=curvature, B=thickness/translucency) for WebGL2 SSS shader
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from config.settings import BASE_DIR, settings
from src.renderers.flame.export import export_glb_with_extras
from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import (
    _blend_normals_whiteout,
    ciede2000,
    lab_to_srgb,
    srgb_to_lab,
)
from src.renderers.ict.model import (
    ICTModel,
    _make_eyelash_strand_texture,
    _make_iris_texture,
    _make_sclera_cornea_texture,
    load_ict_model,
)
from src.renderers.ict.sculpt import geriatric_strength_for_age, resolve_ict_age_years
from src.renderers.ict.signs_geometry import has_active_clinical_effects, resolve_ict_cue_anchors
from src.schema.trait_schema import TraitSchema

ICT_SKIN_ASSETS_DIR = BASE_DIR / "assets" / "ict" / "skin"
ICT_SKIN_CACHE_ROOT = settings.results_dir / "cache" / "ict_textures"
ICT_COMPOSITOR_VERSION = "v4.4"

ICT_FACE_MASK_KEYS: Tuple[str, ...] = (
    "skin_valid",
    "lips",
    "vermilion_border",
    "perioral",
    "cheeks",
    "cheek_ref",
    "t_zone",
    "nose",
    "ears",
    "eyelids",
    "under_eye",
    "forehead",
    "chin",
    "neck",
    "seam_fade",
)

ICT_WRINKLE_KEYS: Tuple[str, ...] = (
    "forehead_furrows",
    "glabellar",
    "crows_feet",
    "nasolabial",
    "marionette",
    "tear_trough",
)

_ICT_ASSET_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


@dataclass
class ICTSkinPBRResult:
    """Compiled 2K M_Face + 1K M_BackHead PBR texture bundle & SSS shader parameters."""

    face_albedo: Image.Image
    face_normal: Image.Image
    face_metallic_roughness: Image.Image
    face_ao_sss: Image.Image
    backhead_albedo: Image.Image
    backhead_normal: Image.Image
    backhead_metallic_roughness: Image.Image
    backhead_ao_sss: Image.Image
    normal_scale: float
    micro_detail_strength: float
    sss_strength: float
    sss_tint_rgb: Tuple[float, float, float]
    clearcoat_strength: float
    ao_intensity: float
    cache_hit: bool
    build_ms: float
    cache_key: str
    face_resolution: int
    backhead_resolution: int
    cheek_ref_lab: Tuple[float, float, float]
    target_lab: Tuple[float, float, float]
    texture_de00: float


def ict_skin_assets_available(skin_dir: Path = ICT_SKIN_ASSETS_DIR) -> bool:
    """Return True when all required Blender-baked ICT 2K/1K skin layers are present."""
    required = (
        skin_dir / "ao_face.png",
        skin_dir / "ao_backhead.png",
        skin_dir / "thickness_face.png",
        skin_dir / "thickness_backhead.png",
        skin_dir / "curvature_face.png",
        skin_dir / "curvature_backhead.png",
        skin_dir / "chromophore_young_face.png",
        skin_dir / "chromophore_middle_face.png",
        skin_dir / "chromophore_old_face.png",
        skin_dir / "chromophore_backhead.png",
        skin_dir / "pore_normal_fine.png",
        skin_dir / "pore_normal_adult.png",
        skin_dir / "pore_normal_backhead.png",
        skin_dir / "uv_pos_lookup.npz",
        skin_dir / "masks" / "cheek_ref.png",
        skin_dir / "masks" / "backhead_inner.png",
        skin_dir / "wrinkles" / "nasolabial.png",
    )
    return all(p.exists() and p.stat().st_size > 0 for p in required)


def clear_ict_skin_asset_cache() -> None:
    _ICT_ASSET_CACHE.clear()


def skin_normal_scale_for_age(age_years: float, age_label: str) -> float:
    """Strict age-gated tangent normal scale.

    Guarantees:
      - Infant (<=2 yrs): 0.04
      - Child (7 yrs):    0.06
      - Teen (15.5 yrs):  0.10 (ultra-smooth 0.04-0.12 range, zero orange-peel bumps)
      - Adult (28 yrs):   0.24 (0.20-0.30 range)
      - Middle (50 yrs):  0.44
      - Elderly (76+):    0.62
    """
    eff = float(age_years)
    if age_label == "infant":
        eff = min(eff, 2.0)
    elif age_label == "child":
        eff = min(eff, 12.0)
    elif age_label == "adolescent":
        eff = min(eff, 18.0)
    elif age_label == "geriatric":
        eff = max(eff, 68.0)

    anchors = (
        (0.8, 0.04),
        (2.0, 0.04),
        (7.0, 0.06),
        (15.5, 0.10),
        (18.0, 0.12),
        (28.0, 0.24),
        (50.0, 0.44),
        (76.0, 0.62),
        (90.0, 0.66),
    )
    if eff <= anchors[0][0]:
        return float(anchors[0][1])
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if eff <= x1:
            t = (eff - x0) / max(x1 - x0, 1e-6)
            return round(float(y0 + t * (y1 - y0)), 4)
    return float(anchors[-1][1])


def skin_micro_detail_strength_for_age(age_years: float, age_label: str) -> float:
    """Age-gated micro-pore / vertical-lip normal blending weight for WebGL2 skin shader.

    Anchors (plan3.md Phase 3):
      - Infant (<=2 yrs): 0.06
      - Child (7 yrs):    0.10
      - Teen (15.5 yrs):  0.16
      - Adult (28 yrs):   0.28
      - Middle (50 yrs):  0.38
      - Elderly (76+):    0.44
    """
    eff = float(age_years)
    if age_label == "infant":
        eff = min(eff, 2.0)
    elif age_label == "child":
        eff = min(eff, 12.0)
    elif age_label == "adolescent":
        eff = min(eff, 18.0)
    elif age_label == "geriatric":
        eff = max(eff, 68.0)

    anchors = (
        (0.8, 0.06),
        (2.0, 0.06),
        (7.0, 0.10),
        (15.5, 0.16),
        (18.0, 0.18),
        (28.0, 0.28),
        (50.0, 0.38),
        (76.0, 0.44),
        (90.0, 0.44),
    )
    if eff <= anchors[0][0]:
        return float(anchors[0][1])
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if eff <= x1:
            t = (eff - x0) / max(x1 - x0, 1e-6)
            return round(float(y0 + t * (y1 - y0)), 4)
    return float(anchors[-1][1])


def _load_gray(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        g = im.convert("L")
        if g.size != (size, size):
            g = g.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(g, dtype=np.float32) / 255.0


def _load_rgb(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def _load_ict_source_assets(
    face_res: int,
    bh_res: int,
    skin_dir: Path = ICT_SKIN_ASSETS_DIR,
) -> Dict[str, Any]:
    key = (str(Path(skin_dir).resolve()), int(face_res), int(bh_res))
    cached = _ICT_ASSET_CACHE.get(key)
    if cached is not None:
        return cached

    face_masks = {k: _load_gray(skin_dir / "masks" / f"{k}.png", face_res) for k in ICT_FACE_MASK_KEYS}
    bh_outer = _load_gray(skin_dir / "masks" / "backhead_outer.png", bh_res)
    bh_inner = _load_gray(skin_dir / "masks" / "backhead_inner.png", bh_res)

    ao_face = np.clip(_load_gray(skin_dir / "ao_face.png", face_res), 0.22, 1.0)
    ao_bh = np.clip(_load_gray(skin_dir / "ao_backhead.png", bh_res), 0.10, 1.0)
    thick_face = _load_gray(skin_dir / "thickness_face.png", face_res)
    thick_bh = _load_gray(skin_dir / "thickness_backhead.png", bh_res)
    curv_face = _load_gray(skin_dir / "curvature_face.png", face_res)
    curv_bh = _load_gray(skin_dir / "curvature_backhead.png", bh_res)

    chroma_young = _load_rgb(skin_dir / "chromophore_young_face.png", face_res) - 0.5
    chroma_mid = _load_rgb(skin_dir / "chromophore_middle_face.png", face_res) - 0.5
    chroma_old = _load_rgb(skin_dir / "chromophore_old_face.png", face_res) - 0.5
    chroma_bh = _load_rgb(skin_dir / "chromophore_backhead.png", bh_res) - 0.5

    pore_fine = _load_rgb(skin_dir / "pore_normal_fine.png", face_res) * 2.0 - 1.0
    pore_adult = _load_rgb(skin_dir / "pore_normal_adult.png", face_res) * 2.0 - 1.0
    pore_bh = _load_rgb(skin_dir / "pore_normal_backhead.png", bh_res) * 2.0 - 1.0
    wrinkles = {k: _load_rgb(skin_dir / "wrinkles" / f"{k}.png", face_res) * 2.0 - 1.0 for k in ICT_WRINKLE_KEYS}

    with np.load(skin_dir / "uv_pos_lookup.npz", allow_pickle=False) as d:
        xyz_1k = np.asarray(d["xyz"], dtype=np.float32)
    if xyz_1k.shape[0] != face_res:
        xyz_ch = [
            np.asarray(
                Image.fromarray(xyz_1k[:, :, c]).resize((face_res, face_res), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            for c in range(3)
        ]
        face_xyz = np.stack(xyz_ch, axis=-1)
    else:
        face_xyz = xyz_1k

    bundle = {
        "face_masks": face_masks,
        "bh_outer": bh_outer,
        "bh_inner": bh_inner,
        "ao_face": ao_face,
        "ao_bh": ao_bh,
        "thick_face": thick_face,
        "thick_bh": thick_bh,
        "curv_face": curv_face,
        "curv_bh": curv_bh,
        "chroma_young": chroma_young,
        "chroma_mid": chroma_mid,
        "chroma_old": chroma_old,
        "chroma_bh": chroma_bh,
        "pore_fine": pore_fine,
        "pore_adult": pore_adult,
        "pore_bh": pore_bh,
        "wrinkles": wrinkles,
        "face_xyz": face_xyz,
    }
    _ICT_ASSET_CACHE[key] = bundle
    return bundle


def _blend_chromophore_for_age(
    chroma_young: np.ndarray,
    chroma_mid: np.ndarray,
    chroma_old: np.ndarray,
    age_years: float,
) -> np.ndarray:
    a = float(age_years)
    if a <= 22.0:
        return chroma_young
    if a < 50.0:
        t = (a - 22.0) / 28.0
        return chroma_young * (1.0 - t) + chroma_mid * t
    if a < 75.0:
        t = (a - 50.0) / 25.0
        return chroma_mid * (1.0 - t) + chroma_old * t
    return chroma_old


def _compute_cache_key(
    schema: TraitSchema,
    eff_age_years: float,
    eff_geriatric: float,
    skin_tone_shift: float,
    face_res: int,
    bh_res: int,
    *,
    hair_style: Optional[str] = None,
    hair_color_rgb: Optional[Tuple[int, int, int]] = None,
    hairline_style: str = "none",
    beard_style: str = "none",
    beard_color_rgb: Optional[Tuple[int, int, int]] = None,
    brow_variant: Optional[str] = None,
    brow_color_rgb: Optional[Tuple[int, int, int]] = None,
    brow_shadow_strength: float = 0.0,
    lashline_strength: float = 0.0,
    lash_color_rgb: Optional[Tuple[int, int, int]] = None,
    clinical_params: Optional[Mapping[str, Any]] = None,
) -> str:
    payload: Dict[str, Any] = {
        "v": ICT_COMPOSITOR_VERSION,
        "fres": int(face_res),
        "bhres": int(bh_res),
        "sex": schema.sex.value,
        "age": schema.age.value,
        "age_years": round(float(eff_age_years), 2),
        "skin_tone": schema.skin_tone.value,
        "skin_tone_shift": round(float(skin_tone_shift), 4),
        "geriatric": round(float(eff_geriatric), 4),
    }
    # Only include Phase 4 grooming keys when active so cache keys stay tight
    if hairline_style != "none" and hair_color_rgb is not None:
        payload["hl_style"] = str(hairline_style)
        payload["hl_rgb"] = [int(c) for c in hair_color_rgb]
    if hair_style and hair_style != "none":
        payload["h_ao"] = str(hair_style)
    if beard_style and beard_style != "none":
        payload["bd_style"] = str(beard_style)
        if beard_color_rgb is not None:
            payload["bd_rgb"] = [int(c) for c in beard_color_rgb]
    if brow_variant is not None and brow_shadow_strength > 1e-4 and brow_color_rgb is not None:
        payload["br_var"] = str(brow_variant)
        payload["br_str"] = round(float(brow_shadow_strength), 3)
        payload["br_rgb"] = [int(c) for c in brow_color_rgb]
    if lashline_strength > 1e-4:
        payload["ll_str"] = round(float(lashline_strength), 3)
        if lash_color_rgb is not None:
            payload["ll_rgb"] = [int(c) for c in lash_color_rgb]
    # Only include Phase 5 clinical keys when active so Phase 3 & 4 cache keys remain byte-identical
    if has_active_clinical_effects(clinical_params):
        payload["clin_v"] = 4
        tints = (clinical_params or {}).get("material_tints") or {}
        payload["tints"] = {k: round(float(v), 4) for k, v in sorted(tints.items()) if abs(float(v)) > 1e-6}
        b_weights = (clinical_params or {}).get("blendshape_weights") or {}
        edema_ck = float(b_weights.get("periorbital_edema", 0.0))
        if edema_ck > 1e-6:
            payload["edema"] = round(edema_ck, 4)
        effects = (clinical_params or {}).get("custom_3d_effects") or []
        if effects:
            payload["custom"] = effects
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _sss_params_for_tone_and_age(
    target_lab_L: float,
    eff_age_years: float,
) -> Tuple[float, Tuple[float, float, float], float, float]:
    """Return `(sss_strength, sss_tint_rgb, clearcoat_strength, ao_intensity)`."""
    darkness = float(np.clip((76.0 - target_lab_L) / 56.0, 0.0, 1.0))
    youth = float(np.clip((40.0 - eff_age_years) / 30.0, 0.0, 1.0))

    # Deeper melanin needs subtle specular sheen to separate facial contours (cheekbones, nose, jaw)
    # without altering diffuse Monk CIELAB calibration.
    sss_strength = round(float(0.54 - 0.18 * darkness + 0.05 * youth), 4)
    sss_tint = (
        round(float(1.0), 4),
        round(float(0.36 + 0.06 * darkness), 4),
        round(float(0.24 + 0.05 * darkness), 4),
    )
    # Dual-Lobe GGX replaces single plastic clearcoat on dry skin (clearcoat stays reserved for wet clinical signs).
    clearcoat = 0.0
    ao_intensity = 0.30
    return sss_strength, sss_tint, clearcoat, ao_intensity


def _height_field_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert a 2D height field into a tangent-space unit normal map."""
    gy, gx = np.gradient(height.astype(np.float32))
    nx = -gx * float(strength)
    ny = gy * float(strength)
    nz = np.ones_like(nx)
    inv_n = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    return np.stack([nx * inv_n, ny * inv_n, nz * inv_n], axis=-1).astype(np.float32)


def _organic_fbm_noise(shape: Tuple[int, int], seed: int = 42, grids: Tuple[int, ...] = (24, 56, 128)) -> np.ndarray:
    """Deterministic isotropic multi-octave value noise (zero trig plaid/checkerboard artifacts)."""
    h, w = shape
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    w_sum = 0.0
    for oct_i, g in enumerate(grids):
        wt = 0.55 ** oct_i
        small = rng.random((g, g), dtype=np.float32)
        up = np.asarray(
            Image.fromarray(np.clip(small * 255.0, 0, 255).astype(np.uint8), mode="L").resize(
                (w, h), Image.Resampling.BICUBIC
            ),
            dtype=np.float32,
        ) / 255.0
        acc += up * wt
        w_sum += wt
    return np.clip(acc / max(w_sum, 1e-6), 0.0, 1.0)


def _apply_ict_custom_cues_uv(
    face_albedo: np.ndarray,
    face_normal: np.ndarray,
    face_rough: np.ndarray,
    face_xyz: np.ndarray,
    skin_valid: np.ndarray,
    effects: Sequence[Mapping[str, Any]],
    darkness: float,
    normal_boost: float,
) -> np.ndarray:
    """Paint all 5 open-ended custom_cues onto 2K M_Face UV (neutral canonical cm coords)."""
    if not effects:
        return face_normal

    ict = load_ict_model()
    v_ref = ict.v_neutral
    X, Y, Z = face_xyz[..., 0], face_xyz[..., 1], face_xyz[..., 2]
    front = np.clip((Z - 3.5) / 2.5, 0.0, 1.0) * skin_valid
    fbm_bruise = _organic_fbm_noise(X.shape, seed=101, grids=(24, 52, 108))
    fbm_rash = _organic_fbm_noise(X.shape, seed=202, grids=(54, 118, 224))

    for eff in effects:
        cat = str(eff.get("category", "other")).lower()
        region = str(eff.get("region", "face")).lower()
        lat = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        orientation = eff.get("orientation") or ("vertical" if region == "under_eye" else "diagonal")
        anchors = resolve_ict_cue_anchors(v_ref, ict, region, lat)

        for cx, cy, rx, ry, side_sign in anchors:
            if side_sign != 0.0:
                side_gate = np.clip((side_sign * X - 0.18) / 0.65, 0.0, 1.0)
            else:
                side_gate = np.ones_like(X)
            gate = side_gate * front
            gauss = np.exp(-(((X - cx) / max(rx, 0.2)) ** 2 + ((Y - cy) / max(ry, 0.2)) ** 2)) * gate

            if cat == "bruise":
                core = np.exp(-(((X - cx) / max(rx * 0.66, 0.15)) ** 2 + ((Y - cy) / max(ry * 0.66, 0.15)) ** 2)) * gate
                halo = np.exp(-(((X - cx) / max(rx * 1.18, 0.25)) ** 2 + ((Y - cy) / max(ry * 1.18, 0.25)) ** 2)) * gate
                mottle = 0.64 + 0.56 * fbm_bruise
                halo_col = (1.0 - 0.45 * darkness) * np.array([0.56, 0.52, 0.28], dtype=np.float32) + (0.45 * darkness) * np.array([0.24, 0.22, 0.12], dtype=np.float32)
                core_col = (1.0 - 0.50 * darkness) * np.array([0.28, 0.16, 0.42], dtype=np.float32) + (0.50 * darkness) * np.array([0.11, 0.06, 0.18], dtype=np.float32)
                ha = np.clip(halo * mottle * min(0.36 * intensity, 0.46), 0.0, 0.52)[..., None]
                face_albedo[:] = (1.0 - ha) * face_albedo + ha * halo_col
                ca = np.clip(core * mottle * min(0.68 * intensity, 0.80), 0.0, 0.82)[..., None]
                face_albedo[:] = (1.0 - ca) * face_albedo + ca * core_col

            elif cat == "rash":
                spots = np.clip((fbm_rash - 0.36) * 3.1, 0.0, 1.0)
                rash_m = np.clip(gauss * (0.24 + 0.76 * spots), 0.0, 1.0)
                rash_col = (1.0 - 0.40 * darkness) * np.array([0.82, 0.23, 0.25], dtype=np.float32) + (0.40 * darkness) * np.array([0.46, 0.11, 0.12], dtype=np.float32)
                ra = np.clip(rash_m * min(0.68 * intensity, 0.80), 0.0, 0.82)[..., None]
                face_albedo[:] = (1.0 - ra) * face_albedo + ra * rash_col
                pap_n = _height_field_to_normal(gauss * spots, strength=2.6 * normal_boost)
                face_normal = _blend_normals_whiteout(face_normal, pap_n, weight=min(0.65 * intensity, 0.85))

            elif cat in ("scar", "bleeding"):
                dx = X - cx
                dy = Y - cy
                if orientation == "horizontal":
                    u_along, u_perp = dx, dy
                elif orientation == "diagonal":
                    slope = side_sign if side_sign != 0.0 else 1.0
                    u_along = 0.64 * slope * dx - 0.77 * dy
                    u_perp = 0.77 * dx + 0.64 * slope * dy
                else:
                    u_along, u_perp = dy, dx

                line_half = (1.02 if region not in ("lips", "nose") else 0.74) * (0.85 + 0.20 * min(intensity, 1.25))
                if region in ("forehead", "cheek"):
                    line_half *= 1.12
                w_core = 0.115 if cat == "bleeding" else 0.125
                ridge = np.exp(-((u_perp / w_core) ** 2)) * np.exp(-((u_along / max(line_half, 0.3)) ** 4)) * gate
                peri = np.exp(-((u_perp / 0.34) ** 2)) * np.exp(-((u_along / max(line_half * 1.15, 0.35)) ** 4)) * gate

                if cat == "bleeding":
                    p_col = (1.0 - 0.35 * darkness) * np.array([0.74, 0.18, 0.18], dtype=np.float32) + (0.35 * darkness) * np.array([0.36, 0.08, 0.08], dtype=np.float32)
                    r_col = np.array([0.48, 0.04, 0.06], dtype=np.float32)
                    pa = np.clip(peri * min(0.42 * intensity, 0.52), 0.0, 0.55)[..., None]
                    face_albedo[:] = (1.0 - pa) * face_albedo + pa * p_col
                    ra = np.clip(ridge * min(0.90 * intensity, 0.96), 0.0, 0.96)[..., None]
                    face_albedo[:] = (1.0 - ra) * face_albedo + ra * r_col

                    # Downward gravity crimson drip track below lower end of wound
                    drip_top_y = cy - line_half * (0.0 if orientation == "horizontal" else 0.72)
                    drip_x0 = cx + (0.0 if orientation != "diagonal" else (side_sign if side_sign != 0.0 else 1.0) * line_half * 0.60)
                    drip_len = 0.95 + 0.75 * min(intensity, 1.2)
                    drip_x_curve = drip_x0 + 0.06 * np.sin((Y - drip_top_y) * 3.0)
                    drip = (
                        np.exp(-(((X - drip_x_curve) / 0.10) ** 2))
                        * np.clip((drip_top_y - Y) / 0.12, 0.0, 1.0)
                        * np.clip((Y - (drip_top_y - drip_len)) / 0.25, 0.0, 1.0)
                        * gate
                    )
                    da = np.clip(drip * min(0.84 * intensity, 0.92), 0.0, 0.92)[..., None]
                    face_albedo[:] = (1.0 - da) * face_albedo + da * np.array([0.52, 0.05, 0.07], dtype=np.float32)
                    wet_b = np.clip(np.maximum(ridge, drip), 0.0, 1.0)
                    face_rough[:] = face_rough * (1.0 - wet_b * 0.88) + 0.08 * (wet_b * 0.88)
                    b_nrm = _height_field_to_normal(wet_b, strength=4.5 * normal_boost)
                    face_normal = _blend_normals_whiteout(face_normal, b_nrm, weight=min(0.95 * intensity, 1.15))
                else:
                    # Monk-adaptive fibrotic scar: slightly lighter/pinkish-tan center, subtle border
                    p_col = (1.0 - 0.40 * darkness) * np.array([0.78, 0.46, 0.44], dtype=np.float32) + (0.40 * darkness) * np.array([0.36, 0.20, 0.18], dtype=np.float32)
                    r_col = (1.0 - 0.45 * darkness) * np.array([0.84, 0.64, 0.60], dtype=np.float32) + (0.45 * darkness) * np.array([0.52, 0.36, 0.32], dtype=np.float32)
                    pa = np.clip(peri * min(0.28 * intensity, 0.36), 0.0, 0.38)[..., None]
                    face_albedo[:] = (1.0 - pa) * face_albedo + pa * p_col
                    ra = np.clip(ridge * min(0.82 * intensity, 0.90), 0.0, 0.90)[..., None]
                    face_albedo[:] = (1.0 - ra) * face_albedo + ra * r_col
                    face_rough[:] = face_rough * (1.0 - ridge * 0.52) + 0.38 * (ridge * 0.52)
                    s_nrm = _height_field_to_normal(ridge, strength=5.0 * normal_boost)
                    face_normal = _blend_normals_whiteout(face_normal, s_nrm, weight=min(1.0 * intensity, 1.25))

            elif cat == "swelling":
                blush_col = (1.0 - 0.38 * darkness) * np.array([0.86, 0.38, 0.36], dtype=np.float32) + (0.38 * darkness) * np.array([0.48, 0.18, 0.16], dtype=np.float32)
                ba = np.clip(gauss * min(0.24 * intensity, 0.30), 0.0, 0.32)[..., None]
                face_albedo[:] = (1.0 - ba) * face_albedo + ba * blush_col
                face_rough[:] = np.clip(face_rough - gauss * 0.08 * min(intensity, 1.2), 0.24, 0.94)

    return face_normal


def compose_ict_skin_pbr(
    schema: TraitSchema,
    *,
    age_years: Optional[float] = None,
    geriatric_strength: Optional[float] = None,
    skin_tone_shift: float = 0.0,
    face_resolution: int = 2048,
    backhead_resolution: int = 1024,
    use_cache: bool = True,
    skin_dir: Path = ICT_SKIN_ASSETS_DIR,
    cache_dir: Path = ICT_SKIN_CACHE_ROOT,
    hair_style: Optional[str] = None,
    hair_color_rgb: Optional[Tuple[int, int, int]] = None,
    hairline_style: str = "none",
    beard_style: str = "none",
    beard_color_rgb: Optional[Tuple[int, int, int]] = None,
    brow_variant: Optional[str] = None,
    brow_color_rgb: Optional[Tuple[int, int, int]] = None,
    brow_shadow_strength: float = 0.0,
    lashline_strength: float = 0.0,
    lash_color_rgb: Optional[Tuple[int, int, int]] = None,
    clinical_params: Optional[Mapping[str, Any]] = None,
) -> ICTSkinPBRResult:
    """Compose deterministic 2K M_Face + 1K M_BackHead PBR maps calibrated to CIELAB Monk 1-10."""
    eff_age = resolve_ict_age_years(schema) if age_years is None else float(np.clip(age_years, 0.0, 100.0))
    eff_ger = (
        geriatric_strength_for_age(eff_age, schema.age.value)
        if geriatric_strength is None
        else float(np.clip(geriatric_strength, 0.0, 1.3))
    )
    fres = int(face_resolution)
    bhres = int(backhead_resolution)
    cache_key = _compute_cache_key(
        schema,
        eff_age,
        eff_ger,
        skin_tone_shift,
        fres,
        bhres,
        hair_style=hair_style,
        hair_color_rgb=hair_color_rgb,
        hairline_style=hairline_style,
        beard_style=beard_style,
        beard_color_rgb=beard_color_rgb,
        brow_variant=brow_variant,
        brow_color_rgb=brow_color_rgb,
        brow_shadow_strength=brow_shadow_strength,
        lashline_strength=lashline_strength,
        lash_color_rgb=lash_color_rgb,
        clinical_params=clinical_params,
    )
    entry_dir = cache_dir / cache_key
    meta_file = entry_dir / "meta.json"
    cache_npz = entry_dir / "cache.npz"
    arr_names = (
        "face_albedo",
        "face_normal",
        "face_mr",
        "face_ao_sss",
        "bh_albedo",
        "bh_normal",
        "bh_mr",
        "bh_ao_sss",
    )

    t0 = time.perf_counter()
    if use_cache and meta_file.exists() and cache_npz.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        with np.load(cache_npz, allow_pickle=False) as cached:
            imgs = {k: Image.fromarray(cached[k], mode="RGB") for k in arr_names}
        return ICTSkinPBRResult(
            face_albedo=imgs["face_albedo"],
            face_normal=imgs["face_normal"],
            face_metallic_roughness=imgs["face_mr"],
            face_ao_sss=imgs["face_ao_sss"],
            backhead_albedo=imgs["bh_albedo"],
            backhead_normal=imgs["bh_normal"],
            backhead_metallic_roughness=imgs["bh_mr"],
            backhead_ao_sss=imgs["bh_ao_sss"],
            normal_scale=float(meta["normal_scale"]),
            micro_detail_strength=float(meta.get("micro_detail_strength", skin_micro_detail_strength_for_age(eff_age, schema.age.value))),
            sss_strength=float(meta["sss_strength"]),
            sss_tint_rgb=tuple(float(x) for x in meta["sss_tint_rgb"]),
            clearcoat_strength=float(meta["clearcoat_strength"]),
            ao_intensity=float(meta["ao_intensity"]),
            cache_hit=True,
            build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cache_key=cache_key,
            face_resolution=fres,
            backhead_resolution=bhres,
            cheek_ref_lab=tuple(float(x) for x in meta["cheek_ref_lab"]),
            target_lab=tuple(float(x) for x in meta["target_lab"]),
            texture_de00=float(meta["texture_de00"]),
        )

    assets = _load_ict_source_assets(fres, bhres, skin_dir=skin_dir)
    fm = assets["face_masks"]
    bh_outer = assets["bh_outer"]
    bh_inner = assets["bh_inner"]
    bh_outer_bool = bh_outer > 0.5
    bh_inner_bool = bh_inner > 0.5
    skin_bool = fm["skin_valid"] > 0.5
    cheek_ref_bool = fm["cheek_ref"] > 0.5

    # 1. Target CIELAB Monk tone
    monk_rgb_u8 = MONK_PALETTE.get(schema.skin_tone.value, (228, 184, 144))
    target_rgb01 = np.array(monk_rgb_u8, dtype=np.float32) / 255.0
    target_lab = srgb_to_lab(target_rgb01[None, :])[0]
    if abs(float(skin_tone_shift)) > 1e-6:
        target_lab = target_lab.copy()
        target_lab[0] = float(np.clip(target_lab[0] - float(skin_tone_shift) * 4.5, 8.0, 96.0))
        target_rgb01 = lab_to_srgb(target_lab[None, :])[0]

    darkness = float(np.clip((76.0 - float(target_lab[0])) / 56.0, 0.0, 1.0))
    chroma_scale = float(1.0 - 0.35 * darkness)

    # 2. Age-blended pure delighted MakeHuman chromophores (softened slightly on nose bridge so it never reads sunburned)
    face_chroma = _blend_chromophore_for_age(
        assets["chroma_young"], assets["chroma_mid"], assets["chroma_old"], eff_age
    )
    nose_atten = 1.0 - 0.36 * fm["nose"]
    face_albedo = np.clip(
        target_rgb01[None, None, :] + face_chroma * (chroma_scale * nose_atten[..., None]), 0.0, 1.0
    ).astype(np.float32)
    # Keep very fair tones (Monk 1-2, L* > 86) warm and human outside cheek_ref so they don't blow out chalk-white
    if float(target_lab[0]) > 86.0:
        fair_t = float(np.clip((float(target_lab[0]) - 86.0) / 9.0, 0.0, 1.0))
        blush_zone = np.clip(0.55 * fm["cheeks"] + 0.72 * fm["ears"] + 0.45 * fm["nose"], 0.0, 1.0) * (1.0 - fm["cheek_ref"])
        fair_warm = np.array([0.022, -0.016, -0.022], dtype=np.float32)
        face_albedo = np.clip(face_albedo + (blush_zone * fair_t)[..., None] * fair_warm, 0.0, 1.0)
    bh_albedo = np.clip(
        target_rgb01[None, None, :] + assets["chroma_bh"] * (chroma_scale * 0.85), 0.0, 1.0
    ).astype(np.float32)

    # 3. Exact 2-step CIELAB Monk 1-10 calibration solved on cheek_ref (~15k px),
    #    then applied in ONE single full-frame Lab round-trip (folded with jaundice/pallor).
    cheek_lab_1 = srgb_to_lab(face_albedo[cheek_ref_bool])
    shift1 = target_lab - cheek_lab_1.mean(axis=0)
    cheek_lab_1_shifted = cheek_lab_1 + shift1
    cheek_lab_1_shifted[..., 0] = np.clip(cheek_lab_1_shifted[..., 0], 1.0, 99.0)
    cheek_rgb_pass1 = lab_to_srgb(cheek_lab_1_shifted)
    cheek_lab_2 = srgb_to_lab(cheek_rgb_pass1)
    shift2 = target_lab - cheek_lab_2.mean(axis=0)
    shift_total = shift1 + shift2

    # 3b. Phase 5 clinical chromatic signs read before single Lab->sRGB pass
    active_clinical = has_active_clinical_effects(clinical_params)
    tints = ((clinical_params or {}).get("material_tints") or {}) if active_clinical else {}
    b_weights = ((clinical_params or {}).get("blendshape_weights") or {}) if active_clinical else {}
    custom_effects = list(((clinical_params or {}).get("custom_3d_effects") or [])) if active_clinical else []
    jaund_skin = float(tints.get("skin_tint_yellow", 0.0))
    pallor = float(tints.get("lips_pallor_level", 0.0))
    cyanosis = float(tints.get("lips_cyanosis_level", 0.0))
    flush = float(tints.get("cheeks_flush_red", 0.0))
    diaph = float(tints.get("diaphoresis_level", 0.0))
    rhino = float(tints.get("rhinorrhea_level", 0.0))
    ep_l = float(tints.get("epiphora_left", 0.0))
    ep_r = float(tints.get("epiphora_right", 0.0))
    edema_w = float(b_weights.get("periorbital_edema", 0.0))

    # Single full-frame Lab pass for M_Face
    lab_f = srgb_to_lab(face_albedo)
    lab_f[skin_bool] += shift_total
    lab_f[..., 0] = np.clip(lab_f[..., 0], 1.0, 99.0)

    # Measure healthy quantized cheek_ref CIELAB ΔE00 directly from the locked slice
    healthy_cheek_rgb = lab_to_srgb(lab_f[cheek_ref_bool])
    healthy_cheek_lab_q = srgb_to_lab(
        np.clip(np.round(healthy_cheek_rgb * 255.0), 0, 255).astype(np.float32) / 255.0
    ).mean(axis=0)
    de00_q = float(ciede2000(target_lab, healthy_cheek_lab_q))

    # Fold jaundice/pallor directly into lab_f before the single lab_to_srgb conversion
    if jaund_skin > 0.0:
        lab_f[skin_bool, 2] += (18.0 + 6.0 * darkness) * jaund_skin
        lab_f[skin_bool, 1] -= 2.5 * jaund_skin
        lab_f[skin_bool, 0] = np.clip(lab_f[skin_bool, 0] + 1.5 * (1.0 - darkness) * jaund_skin, 1.0, 99.0)
    if pallor > 0.0:
        lab_f[skin_bool, 1] -= 4.5 * pallor
        lab_f[skin_bool, 2] -= 2.0 * pallor
        lab_f[skin_bool, 0] = np.clip(lab_f[skin_bool, 0] + 3.0 * pallor, 1.0, 99.0)
    face_albedo = lab_to_srgb(lab_f)

    # Single full-frame Lab pass for M_BackHead (seam alignment computed on healthy pre-clinical tone)
    lab_bh = srgb_to_lab(bh_albedo)
    lab_bh[bh_outer_bool] += shift_total
    lab_bh[..., 0] = np.clip(lab_bh[..., 0], 1.0, 99.0)
    if jaund_skin > 0.0:
        lab_bh[bh_outer_bool, 2] += (18.0 + 6.0 * darkness) * jaund_skin
        lab_bh[bh_outer_bool, 1] -= 2.5 * jaund_skin
        lab_bh[bh_outer_bool, 0] = np.clip(lab_bh[bh_outer_bool, 0] + 1.5 * (1.0 - darkness) * jaund_skin, 1.0, 99.0)
    if pallor > 0.0:
        lab_bh[bh_outer_bool, 1] -= 4.5 * pallor
        lab_bh[bh_outer_bool, 2] -= 2.0 * pallor
        lab_bh[bh_outer_bool, 0] = np.clip(lab_bh[bh_outer_bool, 0] + 3.0 * pallor, 1.0, 99.0)
    bh_albedo = lab_to_srgb(lab_bh)

    # Align outer M_BackHead mean seamlessly to M_Face seam-neutral base
    seam_bool = (fm["seam_fade"] < 0.12) & skin_bool
    if np.any(seam_bool) and np.any(bh_outer_bool):
        face_seam_mean = face_albedo[seam_bool].mean(axis=0)
        bh_outer_mean = bh_albedo[bh_outer_bool].mean(axis=0)
        bh_albedo[bh_outer_bool] = np.clip(bh_albedo[bh_outer_bool] + (face_seam_mean - bh_outer_mean), 0.0, 1.0)

    # Paint inner M_BackHead oral/eye pouches deep shadow
    bh_cavity = np.array([16.0 / 255.0, 6.0 / 255.0, 8.0 / 255.0], dtype=np.float32)
    bh_albedo = bh_albedo * (1.0 - bh_inner[..., None]) + bh_cavity[None, None, :] * bh_inner[..., None]

    if flush > 0.0:
        flush_zone = np.clip(fm["cheeks"] * 1.0 + fm["forehead"] * 0.28 + fm["nose"] * 0.24, 0.0, 1.0)
        fa = (flush_zone * min(0.46 * flush, 0.58))[..., None]
        flush_col = (1.0 - 0.35 * darkness) * np.array([0.82, 0.28, 0.28], dtype=np.float32) + (0.35 * darkness) * np.array(
            [0.52, 0.15, 0.15], dtype=np.float32
        )
        face_albedo = (1.0 - fa) * face_albedo + fa * flush_col

    # 4. Monk-adaptive natural multi-tone bare lips (inner-to-outer gradient, preserves micro-chroma)
    lip_m = fm["lips"]
    face_xyz_all = assets["face_xyz"]
    ly_all = face_xyz_all[..., 1]
    lx_all = face_xyz_all[..., 0]
    lip_bool_m = lip_m > 0.35
    lip_y_mid = float(np.median(ly_all[lip_bool_m])) if np.any(lip_bool_m) else -3.0
    # Richer rosy tone near inner lip seam & Cupid's bow, tapering smoothly at outer vermilion border
    lip_inner = np.exp(-(((ly_all - lip_y_mid) / 0.58) ** 2))
    lip_center_x = np.exp(-((lx_all / 2.2) ** 2))
    natural_lip = (1.0 - darkness) * np.array([0.68, 0.35, 0.35], dtype=np.float32) + darkness * np.array(
        [0.32, 0.16, 0.18], dtype=np.float32
    )
    is_youth = eff_age < 13.0 or schema.age.value in ("infant", "child")
    base_lip = 0.28 if is_youth else (0.44 if schema.sex.value == "female" else 0.33)
    lip_strength = float(np.clip(base_lip - 0.06 * min(eff_ger, 1.0), 0.22, 0.46))
    lip_base_rgb = (1.0 - lip_strength) * target_rgb01 + lip_strength * natural_lip
    # Preserve organic chromophore variation + subtle inner-lip rosy depth gradient
    lip_tex = np.clip(
        lip_base_rgb[None, None, :]
        + face_chroma * (0.42 * chroma_scale)
        - (0.045 * (1.0 - lip_inner))[..., None] * np.array([-0.08, 0.04, 0.04], dtype=np.float32)
        + (0.045 * lip_inner * (0.65 + 0.35 * lip_center_x))[..., None] * np.array([0.05, -0.05, -0.04], dtype=np.float32),
        0.0,
        1.0,
    ).astype(np.float32)
    if pallor > 0.0:
        pa = min(0.78 * pallor, 0.86)
        pale_lip = 0.72 * target_rgb01 + 0.28 * np.array([0.88, 0.82, 0.80], dtype=np.float32)
        lip_tex = (1.0 - pa) * lip_tex + pa * pale_lip[None, None, :]
    if cyanosis > 0.0:
        # Dusky slate-blue/gray-violet concentrated at inner wet lip line & commissures (no sharp lipstick border!)
        commissure = np.exp(-(((np.abs(lx_all) - 2.35) / 0.85) ** 2 + ((ly_all - lip_y_mid) / 0.65) ** 2))
        cya_lip_mask = np.clip(0.32 + 0.68 * lip_inner + 0.25 * commissure, 0.0, 1.0)
        ca = (cya_lip_mask * min(0.64 * cyanosis, 0.72))[..., None]
        cya_lip = (1.0 - 0.30 * darkness) * np.array([0.26, 0.29, 0.46], dtype=np.float32) + (0.30 * darkness) * np.array(
            [0.13, 0.14, 0.27], dtype=np.float32
        )
        lip_tex = (1.0 - ca) * lip_tex + ca * cya_lip[None, None, :]
        peri_a = (fm["perioral"] * min(0.30 * cyanosis, 0.40))[..., None]
        face_albedo = (1.0 - peri_a) * face_albedo + peri_a * cya_lip[None, None, :]
    # Subtle soft feathered blend at lip outer rim (prevents blotchy hard edge on male/fair tones)
    lip_blend = np.clip(lip_m ** 1.15, 0.0, 1.0)
    vb = fm["vermilion_border"] * 0.035
    face_albedo = face_albedo * (1.0 - lip_blend[..., None]) + lip_tex * lip_blend[..., None]
    face_albedo = np.clip(face_albedo * (1.0 - vb[..., None] * 0.22), 0.0, 1.0)

    # 5. Age-gated normal composition (zero coarse pores/wrinkles on infant/child/teen)
    normal_scale = skin_normal_scale_for_age(eff_age, schema.age.value)
    micro_detail_strength = skin_micro_detail_strength_for_age(eff_age, schema.age.value)
    flat_f = np.zeros((fres, fres, 3), dtype=np.float32)
    flat_f[..., 2] = 1.0

    if eff_age <= 15.5 or schema.age.value in ("infant", "child"):
        w_fine = 0.25 if eff_age <= 2.5 else (0.34 if eff_age <= 10.0 else 0.42)
        w_adult = 0.0
        w_wrinkle_gain = 0.0
    elif eff_age <= 18.5:
        t = (eff_age - 15.5) / 3.0
        w_fine = 0.42
        w_adult = 0.06 * t
        w_wrinkle_gain = 0.0
    elif eff_age < 38.0:
        t = (eff_age - 18.5) / 19.5
        w_fine = 0.46
        w_adult = 0.36 + 0.36 * t
        w_wrinkle_gain = 0.06 * t
    else:
        w_fine = 0.36
        w_adult = float(np.clip(0.72 + 0.16 * eff_ger, 0.72, 0.88))
        w_wrinkle_gain = eff_ger

    face_n = _blend_normals_whiteout(flat_f, assets["pore_fine"], weight=w_fine)
    if w_adult > 1e-4:
        face_n = _blend_normals_whiteout(face_n, assets["pore_adult"], weight=w_adult)
    ao_face_eff = assets["ao_face"].copy()
    if w_wrinkle_gain > 0.01:
        wrinkle_weights = {
            "forehead_furrows": 1.35 * w_wrinkle_gain,
            "glabellar": 1.25 * w_wrinkle_gain,
            "crows_feet": 1.30 * w_wrinkle_gain,
            "nasolabial": 1.45 * w_wrinkle_gain,
            "marionette": 1.25 * w_wrinkle_gain,
            "tear_trough": 1.15 * w_wrinkle_gain,
        }
        wrinkle_ao_energy = np.zeros((fres, fres), dtype=np.float32)
        for wkey, wval in wrinkle_weights.items():
            wn = assets["wrinkles"][wkey]
            face_n = _blend_normals_whiteout(face_n, wn, weight=wval)
            if w_wrinkle_gain > 0.12:
                wrinkle_ao_energy += np.hypot(wn[..., 0], wn[..., 1]) * wval
        # Subtle micro-AO darkening strictly inside elderly wrinkle valleys (never touches cheek_ref)
        if w_wrinkle_gain > 0.12:
            ao_dip = np.clip(wrinkle_ao_energy * 0.16, 0.0, 0.18) * (1.0 - fm["cheek_ref"])
            ao_face_eff = np.clip(ao_face_eff * (1.0 - ao_dip), 0.22, 1.0)
            face_albedo = np.clip(face_albedo * (1.0 - ao_dip[..., None] * 0.45), 0.0, 1.0)

    flat_b = np.zeros((bhres, bhres, 3), dtype=np.float32)
    flat_b[..., 2] = 1.0
    bh_n = _blend_normals_whiteout(flat_b, assets["pore_bh"], weight=0.22 if eff_age <= 18.0 else 0.36)

    # 6. Dual-zone skin roughness (soft natural velour cheeks vs gentle T-zone sheen; satin bare lips)
    if eff_age <= 18.0 or schema.age.value in ("infant", "child"):
        base_rough = 0.66
    elif eff_age <= 40.0:
        base_rough = 0.66 + ((eff_age - 18.0) / 22.0) * 0.04
    else:
        base_rough = float(np.clip(0.70 + ((eff_age - 40.0) / 36.0) * 0.04, 0.70, 0.74))

    face_rough = np.full((fres, fres), base_rough, dtype=np.float32)
    # Subtle natural oil sheen on T-zone (forehead, nose, cheekbone highlight, chin)
    face_rough = face_rough * (1.0 - 0.55 * fm["t_zone"]) + 0.56 * (0.55 * fm["t_zone"])
    face_rough = face_rough * (1.0 - 0.60 * fm["nose"]) + 0.53 * (0.60 * fm["nose"])
    face_rough = face_rough * (1.0 - 0.45 * fm["eyelids"]) + 0.54 * (0.45 * fm["eyelids"])
    face_rough = face_rough * (1.0 - 0.85 * lip_m) + 0.42 * (0.85 * lip_m)
    face_rough = np.clip(face_rough, 0.34, 0.94)

    bh_rough = np.full((bhres, bhres), min(base_rough + 0.04, 0.78), dtype=np.float32)
    bh_rough = bh_rough * bh_outer + 0.94 * bh_inner

    # 6b. Phase 5 clinical wet secretions (diaphoresis, epiphora, rhinorrhea) & 5 custom_cues UV overlays
    sss_strength, sss_tint, clearcoat_strength, ao_intensity = _sss_params_for_tone_and_age(
        float(target_lab[0]), eff_age
    )
    if active_clinical:
        face_xyz = assets["face_xyz"]
        X_cm, Y_cm, Z_cm = face_xyz[..., 0], face_xyz[..., 1], face_xyz[..., 2]
        # Boost clinical micro-normal relief on silky youth skin without disturbing cheek pore normal_scale
        clin_n_boost = float(np.clip(0.32 / max(normal_scale, 0.09), 1.0, 3.5))

        if diaph > 0.0:
            wet_d = np.clip(
                (fm["forehead"] * 1.00 + fm["t_zone"] * 0.76 + fm["nose"] * 0.65 + fm["cheeks"] * 0.28) * min(diaph, 1.0),
                0.0,
                1.0,
            )
            face_rough = face_rough * (1.0 - wet_d * 0.86) + 0.08 * (wet_d * 0.86)
            # Subtle procedural forehead sweat micro-bead normal dimples
            b1 = np.clip(np.sin(X_cm * 5.8 + np.cos(Y_cm * 4.4)) * np.cos(Y_cm * 6.2 + np.sin(X_cm * 3.7)) - 0.68, 0.0, 1.0)
            b2 = np.clip(np.sin(X_cm * 10.5 - 1.1) * np.sin(Y_cm * 9.8 + 0.7) - 0.74, 0.0, 1.0)
            sweat_h = (b1 * 1.0 + b2 * 0.65) * fm["forehead"] * min(diaph, 1.0)
            sw_n = _height_field_to_normal(sweat_h, strength=4.6 * clin_n_boost)
            face_n = _blend_normals_whiteout(face_n, sw_n, weight=min(0.95 * diaph, 1.15))
            clearcoat_strength = round(min(clearcoat_strength + 0.34 * min(diaph, 1.0), 0.56), 4)

        if edema_w > 0.0:
            ew = float(np.clip(edema_w, 0.0, 1.25))
            front_ed = (Z_cm > 8.4) & skin_bool
            ax_ed = np.abs(X_cm)
            # Smooth anatomically curved orbital envelope centered under eye (~|X|=3.1 cm)
            horiz_ed = np.exp(-(((ax_ed - 3.10) / 1.48) ** 2))
            y_bag_low = 2.42 + 0.085 * ((ax_ed - 3.10) ** 2)
            y_bag_up = 4.30 - 0.065 * ((ax_ed - 3.10) ** 2)
            y_cres = 1.78 + 0.135 * ((ax_ed - 3.10) ** 2)
            bag_low = np.exp(-(((Y_cm - y_bag_low) / 0.56) ** 2)) * horiz_ed * front_ed.astype(np.float32)
            bag_up = np.exp(-(((Y_cm - y_bag_up) / 0.44) ** 2)) * horiz_ed * front_ed.astype(np.float32)
            bag_all = np.clip(bag_low + 0.72 * bag_up, 0.0, 1.0)
            # Curved infraorbital crescent shadow directly beneath the swollen lower lid bag
            crescent = np.exp(-(((Y_cm - y_cres) / 0.36) ** 2)) * horiz_ed * front_ed.astype(np.float32)
            ed_tint = (1.0 - 0.42 * darkness) * np.array([0.74, 0.54, 0.58], dtype=np.float32) + (0.42 * darkness) * np.array(
                [0.34, 0.24, 0.28], dtype=np.float32
            )
            ed_a = (bag_all * min(0.28 * ew, 0.34))[..., None]
            face_albedo = (1.0 - ed_a) * face_albedo + ed_a * ed_tint
            sh_a = np.clip(crescent * min(0.28 * ew, 0.34), 0.0, 0.36)[..., None]
            face_albedo = np.clip(face_albedo * (1.0 - sh_a), 0.0, 1.0)
            ao_face_eff = np.clip(ao_face_eff * (1.0 - sh_a[..., 0] * 0.45), 0.22, 1.0)
            # Taut smooth edematous sheen over puffy lids
            face_rough = face_rough * (1.0 - bag_all * min(0.45 * ew, 0.50)) + 0.36 * (bag_all * min(0.45 * ew, 0.50))
            ed_n = _height_field_to_normal(bag_low * 0.9 - crescent * 0.45, strength=3.2 * clin_n_boost)
            face_n = _blend_normals_whiteout(face_n, ed_n, weight=min(0.85 * ew, 1.0))

        ep_max = max(ep_l, ep_r)
        if ep_max > 0.0:
            for side_sign, ep_w, phase, len_mult in (
                (1.0, ep_l, 0.0, 1.00),
                (-1.0, ep_r, 1.7, 0.84),
            ):
                if ep_w <= 0.0:
                    continue
                eff_ep = float(np.clip(0.45 + 0.62 * ep_w, 0.0, 1.15))
                side_m = (X_cm > 0.15) if side_sign > 0 else (X_cm < -0.15)
                front_eye = (Z_cm > 8.6) & side_m & skin_bool
                ax = np.abs(X_cm)

                # Both lower & upper eyelid margin irritation + soft medial canthus tear-puff blush
                horiz_lid = np.clip((ax - 1.50) / 0.35, 0.0, 1.0) * np.clip((4.50 - ax) / 0.35, 0.0, 1.0)
                lower_rim = np.exp(-(((Y_cm - 2.82) / 0.42) ** 2)) * horiz_lid * front_eye.astype(np.float32)
                upper_rim = 0.72 * np.exp(-(((Y_cm - 4.05) / 0.36) ** 2)) * horiz_lid * front_eye.astype(np.float32)
                medial_blush = 0.65 * np.exp(-(((ax - 1.85) / 0.65) ** 2 + ((Y_cm - 3.15) / 0.65) ** 2)) * front_eye.astype(np.float32)
                lid_irr = np.clip(lower_rim + upper_rim + medial_blush, 0.0, 1.0)
                ea = (lid_irr * min(0.24 * eff_ep, 0.30))[..., None]
                lid_pink = (1.0 - 0.35 * darkness) * np.array([0.84, 0.34, 0.36], dtype=np.float32) + (0.35 * darkness) * np.array(
                    [0.46, 0.16, 0.16], dtype=np.float32
                )
                face_albedo = (1.0 - ea) * face_albedo + ea * lid_pink
                face_rough = face_rough * (1.0 - lower_rim * min(0.95 * eff_ep, 0.97)) + 0.03 * (lower_rim * min(0.95 * eff_ep, 0.97))

                # Asymmetric organic tear rivulet matching ict_epiphora_{side}_film + refractive under-shadow
                y_top = 3.04
                y_len = (0.72 + 2.35 * min(ep_w, 1.05)) * len_mult
                y_bot = y_top - y_len
                x_path = side_sign * (2.60 + 0.20 * np.sin((Y_cm - y_top) * 1.35 + phase) + 0.12 * (y_top - Y_cm))
                dist_x = np.abs(X_cm - x_path)
                y_env = np.clip((y_top - Y_cm) / 0.20, 0.0, 1.0) * np.clip((Y_cm - y_bot) / 0.30, 0.0, 1.0)
                riv_core = np.exp(-((dist_x / 0.16) ** 2)) * y_env * front_eye.astype(np.float32)
                riv_damp = np.exp(-((dist_x / 0.34) ** 2)) * y_env * front_eye.astype(np.float32)
                # Tiny directional lower-left refractive shadow (key light sits upper-right)
                x_sh = side_sign * (2.60 + 0.20 * np.sin(((Y_cm + 0.08) - y_top) * 1.35 + phase) + 0.12 * (y_top - (Y_cm + 0.08))) - 0.08
                riv_shadow = (
                    np.exp(-(((X_cm - x_sh) / 0.19) ** 2))
                    * np.clip((y_top - (Y_cm + 0.08)) / 0.20, 0.0, 1.0)
                    * np.clip(((Y_cm + 0.08) - y_bot) / 0.30, 0.0, 1.0)
                    * front_eye.astype(np.float32)
                )
                riv_wet = np.clip((0.82 * riv_core + 0.36 * riv_damp) * min(eff_ep, 1.0), 0.0, 1.0)
                face_rough = face_rough * (1.0 - riv_wet * 0.96) + 0.03 * (riv_wet * 0.96)
                face_albedo = np.clip(face_albedo * (1.0 - 0.11 * riv_core[..., None] * min(eff_ep, 1.0)), 0.0, 1.0)
                face_albedo = np.clip(face_albedo * (1.0 - 0.10 * riv_shadow[..., None] * min(eff_ep, 1.0)), 0.0, 1.0)
                riv_n = _height_field_to_normal(riv_core, strength=4.2 * clin_n_boost)
                face_n = _blend_normals_whiteout(face_n, riv_n, weight=min(0.95 * eff_ep, 1.15))
            clearcoat_strength = round(max(clearcoat_strength, min(0.06 + 0.20 * min(ep_max + 0.25, 1.0), 0.38)), 4)

        if rhino > 0.0:
            eff_rhino = float(np.clip(0.48 + 0.60 * rhino, 0.0, 1.15))
            front_r = np.clip((Z_cm - 10.1) / 0.6, 0.0, 1.0) * fm["skin_valid"]
            # Expanded agitated raw nose erythema: nostril rims & alar wings + nasal tip/lower bridge + upper philtrum
            alar_zone = (
                np.clip((1.85 - np.abs(X_cm)) / 0.55, 0.0, 1.0)
                * np.exp(-(((Y_cm + 0.90) / 0.62) ** 2))
                * front_r
            )
            tip_zone = (
                0.55
                * np.clip((1.20 - np.abs(X_cm)) / 0.45, 0.0, 1.0)
                * np.exp(-(((Y_cm + 0.05) / 0.72) ** 2))
                * np.clip((Z_cm - 11.4) / 0.6, 0.0, 1.0)
                * fm["skin_valid"]
            )
            phil_irr = (
                0.60
                * np.clip((0.95 - np.abs(X_cm)) / 0.35, 0.0, 1.0)
                * np.exp(-(((Y_cm + 1.62) / 0.55) ** 2))
                * np.clip((Z_cm - 10.7) / 0.5, 0.0, 1.0)
                * fm["skin_valid"]
            )
            rim_zone = np.clip(alar_zone + tip_zone + phil_irr, 0.0, 1.0)
            ra = (rim_zone * min(0.32 * eff_rhino, 0.38))[..., None]
            rhino_red = (1.0 - 0.35 * darkness) * np.array([0.84, 0.30, 0.30], dtype=np.float32) + (0.35 * darkness) * np.array(
                [0.46, 0.14, 0.14], dtype=np.float32
            )
            face_albedo = (1.0 - ra) * face_albedo + ra * rhino_red

            # High-gloss wet nostril sills + asymmetric wet philtrum trickle + refractive under-shadow
            sill_l = np.exp(-(((X_cm - 0.48) / 0.28) ** 2 + ((Y_cm + 1.18) / 0.20) ** 2))
            sill_r = 0.42 * np.exp(-(((X_cm + 0.48) / 0.26) ** 2 + ((Y_cm + 1.18) / 0.19) ** 2))
            trail_len = 0.48 + 0.68 * min(rhino, 1.15)
            y_phil_bot = -1.00 - trail_len
            x_phil = 0.46 - 0.18 * np.clip((-1.00 - Y_cm) / max(trail_len, 0.3), 0.0, 1.0)
            phil_env = np.clip((-0.98 - Y_cm) / 0.14, 0.0, 1.0) * np.clip((Y_cm - y_phil_bot) / 0.22, 0.0, 1.0)
            phil_trail = np.exp(-(((X_cm - x_phil) / 0.18) ** 2)) * phil_env
            phil_sh = (
                np.exp(-(((X_cm - (x_phil - 0.07)) / 0.20) ** 2))
                * np.clip((-0.98 - (Y_cm + 0.07)) / 0.14, 0.0, 1.0)
                * np.clip(((Y_cm + 0.07) - y_phil_bot) / 0.22, 0.0, 1.0)
            )
            front_nose = np.clip((Z_cm - 10.6) / 0.45, 0.0, 1.0) * fm["skin_valid"]
            rhino_core = np.clip((sill_l + phil_trail) * front_nose, 0.0, 1.0)
            rhino_wet = np.clip((sill_l + sill_r + 0.95 * phil_trail) * front_nose * min(eff_rhino, 1.0), 0.0, 1.0)
            face_rough = face_rough * (1.0 - rhino_wet * 0.96) + 0.03 * (rhino_wet * 0.96)
            face_albedo = np.clip(face_albedo * (1.0 - 0.11 * rhino_core[..., None] * min(eff_rhino, 1.0)), 0.0, 1.0)
            face_albedo = np.clip(face_albedo * (1.0 - 0.09 * phil_sh[..., None] * front_nose[..., None] * min(eff_rhino, 1.0)), 0.0, 1.0)
            phil_n = _height_field_to_normal(rhino_core, strength=4.2 * clin_n_boost)
            face_n = _blend_normals_whiteout(face_n, phil_n, weight=min(0.95 * eff_rhino, 1.15))
            clearcoat_strength = round(max(clearcoat_strength, min(0.06 + 0.20 * min(rhino + 0.25, 1.0), 0.38)), 4)

        if custom_effects:
            face_n = _apply_ict_custom_cues_uv(
                face_albedo,
                face_n,
                face_rough,
                face_xyz,
                fm["skin_valid"],
                custom_effects,
                darkness,
                clin_n_boost,
            )

    # 7. Optional Phase 4 grooming compositing (strictly AFTER CIELAB Monk lock & guarded off cheek_ref)
    cheek_guard = 1.0 - np.clip(fm["cheek_ref"], 0.0, 1.0)
    masks_dir = Path(skin_dir) / "masks"

    # 7a. Plan 3 (v4) Phase 3 selective crevice AO deepening (12-18%) strictly outside cheek_ref
    #     Targets: alar nostril grooves, supratarsal eyelid folds, medial canthus, oral commissures, philtrum groove.
    _xyz_crev = assets["face_xyz"]
    _cx = np.abs(_xyz_crev[..., 0])
    _cy = _xyz_crev[..., 1]
    _cz = _xyz_crev[..., 2]
    _sv = fm["skin_valid"] * cheek_guard
    _concav = np.clip((0.56 - assets["curv_face"]) * 2.2 + (0.94 - assets["ao_face"]) * 1.6, 0.25, 1.0)

    # 1) Alar nostril grooves (|X| in [1.05..2.05], Y in [-1.45..-0.25], Z > 9.3) -> ~17%
    _crev_alar = (
        np.exp(-(((_cx - 1.48) / 0.36) ** 2 + ((_cy + 0.96) / 0.42) ** 2))
        * np.clip((_cz - 9.3) / 0.9, 0.0, 1.0)
        * _concav
    )
    # 2) Supratarsal eyelid folds (curved band above upper lid margin) -> ~15%
    _supra_y = 4.05 + 0.18 * (1.0 - ((_cx - 3.05) / 1.35) ** 2)
    _crev_supra = (
        np.clip((_cx - 1.75) / 0.35, 0.0, 1.0)
        * np.clip((4.45 - _cx) / 0.35, 0.0, 1.0)
        * np.exp(-(((_cy - _supra_y) / 0.24) ** 2))
        * np.clip((_cz - 8.6) / 0.6, 0.0, 1.0)
    )
    # 3) Medial canthus pocket (|X| in [1.50..2.10], Y in [3.00..3.52], Z > 8.6) -> ~16%
    _crev_canthus = (
        np.exp(-(((_cx - 1.80) / 0.24) ** 2 + ((_cy - 3.26) / 0.22) ** 2))
        * np.clip((_cz - 8.6) / 0.5, 0.0, 1.0)
    )
    # 4) Oral commissures (|X| in [2.20..2.95], Y in [-3.72..-3.15], Z > 9.5) -> ~16%
    _crev_comm = (
        np.exp(-(((_cx - 2.55) / 0.28) ** 2 + ((_cy + 3.46) / 0.22) ** 2))
        * np.clip((_cz - 9.5) / 0.6, 0.0, 1.0)
    )
    # 5) Philtrum groove (|X| < 0.48, Y in [-2.48..-1.18], Z > 10.8) -> ~13%
    _crev_phil = (
        np.exp(-((_cx / 0.26) ** 2))
        * np.clip((_cy + 2.48) / 0.28, 0.0, 1.0)
        * np.clip((-1.18 - _cy) / 0.28, 0.0, 1.0)
        * np.clip((_cz - 10.8) / 0.5, 0.0, 1.0)
    )

    _crev_dip = np.clip(
        (0.17 * _crev_alar + 0.15 * _crev_supra + 0.16 * _crev_canthus + 0.16 * _crev_comm + 0.13 * _crev_phil) * _sv,
        0.0,
        0.22,
    )
    ao_face_eff = np.clip(ao_face_eff * (1.0 - _crev_dip), 0.22, 1.0)
    # Subtle warm-shadow albedo accent strictly inside deep creases (never touches cheek_ref)
    _crev_alb_w = np.clip(_crev_dip * 0.42, 0.0, 0.085)[..., None]
    _crev_tint = face_albedo * np.array([0.42, 0.28, 0.24], dtype=np.float32)[None, None, :]
    face_albedo = np.clip(face_albedo * (1.0 - _crev_alb_w) + _crev_tint * _crev_alb_w, 0.0, 1.0)

    if lashline_strength > 1e-4:
        ll_path = masks_dir / "upper_lashline_face.png"
        if ll_path.exists():
            ll_m = _load_gray(ll_path, fres) * cheek_guard * fm["skin_valid"]
            ll_rgb = np.asarray(lash_color_rgb if lash_color_rgb is not None else (20, 15, 14), dtype=np.float32) / 255.0
            ll_w = np.clip(ll_m * float(lashline_strength), 0.0, 0.85)[..., None]
            face_albedo = face_albedo * (1.0 - ll_w) + ll_rgb[None, None, :] * ll_w
            ao_face_eff = np.clip(ao_face_eff * (1.0 - ll_w[..., 0] * 0.25), 0.22, 1.0)

    if brow_variant is not None and brow_shadow_strength > 1e-4 and brow_color_rgb is not None:
        bb_path = masks_dir / f"brow_bed_{brow_variant}.png"
        if bb_path.exists():
            bb_m = _load_gray(bb_path, fres) * cheek_guard * fm["skin_valid"]
            br_rgb = np.asarray(brow_color_rgb, dtype=np.float32) / 255.0
            br_w = np.clip(bb_m * float(brow_shadow_strength), 0.0, 0.55)[..., None]
            face_albedo = face_albedo * (1.0 - br_w) + br_rgb[None, None, :] * br_w
            face_rough = np.clip(face_rough + bb_m * 0.08, 0.34, 0.94)

    if hairline_style != "none" and hair_color_rgb is not None:
        hl_col = np.asarray(hair_color_rgb, dtype=np.float32) / 255.0
        # For gray/silver hair, blend a slightly deeper cool-root shadow onto skin so hairlines stay natural
        hl_luma = float(0.299 * hl_col[0] + 0.587 * hl_col[1] + 0.114 * hl_col[2])
        if hl_luma > 0.42:
            hl_col = hl_col * 0.62
        hl_face_path = masks_dir / f"hairline_{hairline_style}_face.png"
        if hl_face_path.exists():
            hl_m = _load_gray(hl_face_path, fres) * cheek_guard * fm["skin_valid"]
            # Attenuate lower temple/sideburn corners so hairline never paints a grey marker block on cheek skin
            sideburn_fade = np.clip((assets["face_xyz"][..., 1] - 7.0) / 1.8, 0.0, 1.0)
            hl_m = hl_m * sideburn_fade
            hl_gain = 0.36 if hairline_style == "full" else (0.28 if hairline_style == "receding" else 0.18)
            hl_w = np.clip(hl_m * hl_gain, 0.0, 0.42)[..., None]
            face_albedo = face_albedo * (1.0 - hl_w) + hl_col[None, None, :] * hl_w
            # Force painted hairline scalp strictly matte (prevents bowling-ball skin specular!)
            face_rough = np.clip(np.maximum(face_rough, 0.92 * hl_m), 0.34, 0.96)
        scalp_bh_path = masks_dir / "scalp_backhead.png"
        if scalp_bh_path.exists():
            sc_m = _load_gray(scalp_bh_path, bhres) * bh_outer
            sc_gain = 0.24 if hairline_style == "infant" else (0.58 if hairline_style == "receding" else 0.72)
            sc_w = np.clip(sc_m * sc_gain, 0.0, 0.78)[..., None]
            bh_albedo = bh_albedo * (1.0 - sc_w) + hl_col[None, None, :] * sc_w
            # Force back/top painted scalp strictly matte
            bh_rough = np.clip(np.maximum(bh_rough, 0.94 * sc_m), 0.34, 0.96)

    # 7b. Plan 3 (v4) Phase 2 per-style forehead/temple hair AO shadow (strictly zero on cheek_ref)
    if hair_style and hair_style != "none":
        hao_path = masks_dir / f"hair_ao_{hair_style}.png"
        if hao_path.exists():
            hao_m = _load_gray(hao_path, fres) * cheek_guard * fm["skin_valid"]
            ao_gain = 0.09 if hair_style == "infant_wispy" else 0.20
            ao_w = np.clip(hao_m * ao_gain, 0.0, 0.26)[..., None]
            # Warm brownish-neutral forehead shadow tint matching natural skin AO bounce
            ao_tint = face_albedo * np.array([0.36, 0.26, 0.22], dtype=np.float32)[None, None, :]
            face_albedo = face_albedo * (1.0 - ao_w) + ao_tint * ao_w
            ao_face_eff = np.clip(ao_face_eff * (1.0 - hao_m * (0.08 if hair_style == "infant_wispy" else 0.16)), 0.22, 1.0)

    # 7c. Plan 3 (v4) Phase 2 facial hair stubble/follicle underlay (strictly zero on cheek_ref & lips)
    if beard_style and beard_style != "none":
        stub_map = {
            "stubble": ("stubble_light.png", 0.28, 0.08),
            "short": ("stubble_full.png", 0.24, 0.08),
            "goatee": ("stubble_goatee.png", 0.26, 0.08),
            "full": ("stubble_full.png", 0.34, 0.10),
        }
        entry = stub_map.get(str(beard_style))
        if entry is not None:
            stub_fn, stub_gain, rough_add = entry
            stub_path = masks_dir / stub_fn
            if stub_path.exists():
                lip_guard = 1.0 - np.clip(fm["lips"], 0.0, 1.0)
                st_m = _load_gray(stub_path, fres) * cheek_guard * lip_guard * fm["skin_valid"]
                bd_rgb = np.asarray(
                    beard_color_rgb if beard_color_rgb is not None else (hair_color_rgb if hair_color_rgb is not None else (36, 28, 24)),
                    dtype=np.float32,
                ) / 255.0
                bd_luma = float(0.299 * bd_rgb[0] + 0.587 * bd_rgb[1] + 0.114 * bd_rgb[2])
                if bd_luma > 0.42:
                    bd_rgb = bd_rgb * 0.68
                st_w = np.clip(st_m * stub_gain, 0.0, 0.72)[..., None]
                face_albedo = face_albedo * (1.0 - st_w) + bd_rgb[None, None, :] * st_w
                face_rough = np.clip(face_rough + st_m * rough_add, 0.34, 0.96)
                ao_face_eff = np.clip(ao_face_eff * (1.0 - st_m * 0.14), 0.22, 1.0)
                # Subtle 2K follicle micro-normal relief so stubble catches light cleanly without blotchiness
                fol_n = _height_field_to_normal(st_m, strength=1.2)
                face_n = _blend_normals_whiteout(face_n, fol_n, weight=0.22)

    # Pack metallicRoughness = (R=ao, G=roughness, B=0) and ao_sss = (R=ao, G=curvature, B=thickness)
    ao_face_u8 = np.clip(np.round(ao_face_eff * 255.0), 0, 255).astype(np.uint8)
    curv_face_u8 = np.clip(np.round(assets["curv_face"] * 255.0), 0, 255).astype(np.uint8)
    thick_face_u8 = np.clip(np.round(assets["thick_face"] * 255.0), 0, 255).astype(np.uint8)
    rough_face_u8 = np.clip(np.round(face_rough * 255.0), 0, 255).astype(np.uint8)

    ao_bh_u8 = np.clip(np.round(assets["ao_bh"] * 255.0), 0, 255).astype(np.uint8)
    curv_bh_u8 = np.clip(np.round(assets["curv_bh"] * 255.0), 0, 255).astype(np.uint8)
    thick_bh_u8 = np.clip(np.round(assets["thick_bh"] * 255.0), 0, 255).astype(np.uint8)
    rough_bh_u8 = np.clip(np.round(bh_rough * 255.0), 0, 255).astype(np.uint8)

    face_albedo_u8 = np.clip(np.round(face_albedo * 255.0), 0, 255).astype(np.uint8)
    bh_albedo_u8 = np.clip(np.round(bh_albedo * 255.0), 0, 255).astype(np.uint8)
    face_norm_u8 = np.clip(np.round((face_n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    bh_norm_u8 = np.clip(np.round((bh_n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    face_mr_u8 = np.stack([ao_face_u8, rough_face_u8, np.zeros_like(ao_face_u8)], axis=-1)
    face_ao_sss_u8 = np.stack([ao_face_u8, curv_face_u8, thick_face_u8], axis=-1)
    bh_mr_u8 = np.stack([ao_bh_u8, rough_bh_u8, np.zeros_like(ao_bh_u8)], axis=-1)
    bh_ao_sss_u8 = np.stack([ao_bh_u8, curv_bh_u8, thick_bh_u8], axis=-1)

    # Measure quantized cheek_ref CIELAB ΔE00 (healthy calibrated lock when clinical signs alter complexion)
    if active_clinical:
        cheek_lab_q = healthy_cheek_lab_q
    else:
        cheek_lab_q = srgb_to_lab(face_albedo_u8[cheek_ref_bool].astype(np.float32) / 255.0).mean(axis=0)
        de00_q = float(ciede2000(target_lab, cheek_lab_q))

    face_albedo_im = Image.fromarray(face_albedo_u8, mode="RGB")
    face_normal_im = Image.fromarray(face_norm_u8, mode="RGB")
    face_mr_im = Image.fromarray(face_mr_u8, mode="RGB")
    face_ao_sss_im = Image.fromarray(face_ao_sss_u8, mode="RGB")
    bh_albedo_im = Image.fromarray(bh_albedo_u8, mode="RGB")
    bh_normal_im = Image.fromarray(bh_norm_u8, mode="RGB")
    bh_mr_im = Image.fromarray(bh_mr_u8, mode="RGB")
    bh_ao_sss_im = Image.fromarray(bh_ao_sss_u8, mode="RGB")

    meta_out = {
        "normal_scale": normal_scale,
        "micro_detail_strength": micro_detail_strength,
        "sss_strength": sss_strength,
        "sss_tint_rgb": list(sss_tint),
        "clearcoat_strength": clearcoat_strength,
        "ao_intensity": ao_intensity,
        "cheek_ref_lab": [round(float(x), 4) for x in cheek_lab_q],
        "target_lab": [round(float(x), 4) for x in target_lab],
        "texture_de00": round(de00_q, 4),
    }

    if use_cache:
        entry_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_npz,
            face_albedo=face_albedo_u8,
            face_normal=face_norm_u8,
            face_mr=face_mr_u8,
            face_ao_sss=face_ao_sss_u8,
            bh_albedo=bh_albedo_u8,
            bh_normal=bh_norm_u8,
            bh_mr=bh_mr_u8,
            bh_ao_sss=bh_ao_sss_u8,
        )
        meta_file.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    return ICTSkinPBRResult(
        face_albedo=face_albedo_im,
        face_normal=face_normal_im,
        face_metallic_roughness=face_mr_im,
        face_ao_sss=face_ao_sss_im,
        backhead_albedo=bh_albedo_im,
        backhead_normal=bh_normal_im,
        backhead_metallic_roughness=bh_mr_im,
        backhead_ao_sss=bh_ao_sss_im,
        normal_scale=normal_scale,
        micro_detail_strength=micro_detail_strength,
        sss_strength=sss_strength,
        sss_tint_rgb=sss_tint,
        clearcoat_strength=clearcoat_strength,
        ao_intensity=ao_intensity,
        cache_hit=False,
        build_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        cache_key=cache_key,
        face_resolution=fres,
        backhead_resolution=bhres,
        cheek_ref_lab=tuple(float(x) for x in cheek_lab_q),
        target_lab=tuple(float(x) for x in target_lab),
        texture_de00=round(de00_q, 4),
    )


def export_ict_skin_preview_glb(
    out_glb_path: Path,
    skin_pbr: ICTSkinPBRResult,
    *,
    model: Optional[ICTModel] = None,
    identity_weights: Optional[Union[Mapping[Union[int, str], float], Sequence[float]]] = None,
    base_expression_weights: Optional[Mapping[str, float]] = None,
    verts_cm: Optional[np.ndarray] = None,
    iris_scale: float = 1.0,
    sss_enabled: bool = True,
    include_morphs: bool = False,
) -> Path:
    """Export an ICT-FaceKit bust `.glb` carrying Phase 3 2K skin PBR + SSS metadata."""
    ict = model if model is not None else load_ict_model()
    if verts_cm is None:
        verts_cm = ict.deform_canonical(
            identity_weights=identity_weights,
            expression_weights=base_expression_weights,
        )
    else:
        verts_cm = np.asarray(verts_cm, dtype=np.float32)
    welded_normals = ict.compute_welded_skin_normals(verts_cm)

    canonical_morphs_cm: Dict[str, np.ndarray] = {}
    if include_morphs:
        canonical_morphs_cm = {
            "jaw_open": ict.get_expression_delta("jawOpen", 1.0),
            "smile_left": ict.combine_expression_deltas({"mouthSmile_L": 1.0, "cheekSquint_L": 0.28, "mouthDimple_L": 0.18}),
            "smile_right": ict.combine_expression_deltas({"mouthSmile_R": 1.0, "cheekSquint_R": 0.28, "mouthDimple_R": 0.18}),
            "brow_left": ict.combine_expression_deltas({"browInnerUp_L": 0.85, "browOuterUp_L": 0.75}),
            "brow_right": ict.combine_expression_deltas({"browInnerUp_R": 0.85, "browOuterUp_R": 0.75}),
            "blink_left": ict.get_expression_delta("eyeBlink_L", 1.0),
            "blink_right": ict.get_expression_delta("eyeBlink_R", 1.0),
        }

    skin_params_meta = {
        "normal_scale": float(skin_pbr.normal_scale),
        "micro_detail_strength": float(skin_pbr.micro_detail_strength),
        "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
        "sss_tint": list(skin_pbr.sss_tint_rgb),
        "sss_aux_in_ao": True,
        "ao_intensity": float(skin_pbr.ao_intensity),
        "clearcoat": float(skin_pbr.clearcoat_strength),
    }

    scene = trimesh.Scene()
    morph_targets_by_node: Dict[str, Dict[str, np.ndarray]] = {}

    sclera_tex = _make_sclera_cornea_texture(iris_scale=iris_scale)
    iris_tex = _make_iris_texture(iris_scale=iris_scale)
    lash_tex = _make_eyelash_strand_texture()

    for mat_name in ict.material_names:
        pos, faces, uv, v_normals = ict.extract_submesh(
            mat_name,
            verts_cm=verts_cm,
            viewer_space=True,
            welded_skin_normals=welded_normals,
        )
        meta: Dict[str, Any] = {"ict_submesh": mat_name}

        if mat_name == "M_Face":
            pbr = PBRMaterial(
                name="mat_M_Face",
                baseColorTexture=skin_pbr.face_albedo,
                normalTexture=skin_pbr.face_normal,
                metallicRoughnessTexture=skin_pbr.face_metallic_roughness,
                occlusionTexture=skin_pbr.face_ao_sss,
                metallicFactor=0.0,
                roughnessFactor=1.0,
            )
            meta["anatomica_material"] = "skin"
            meta["anatomica_skin_params"] = dict(skin_params_meta)
        elif mat_name == "M_BackHead":
            pbr = PBRMaterial(
                name="mat_M_BackHead",
                baseColorTexture=skin_pbr.backhead_albedo,
                normalTexture=skin_pbr.backhead_normal,
                metallicRoughnessTexture=skin_pbr.backhead_metallic_roughness,
                occlusionTexture=skin_pbr.backhead_ao_sss,
                metallicFactor=0.0,
                roughnessFactor=1.0,
                doubleSided=True,
            )
            meta["anatomica_material"] = "skin"
            meta["anatomica_skin_params"] = dict(skin_params_meta)
        elif mat_name == "M_Teeth":
            pbr = PBRMaterial(
                name="mat_M_Teeth",
                baseColorFactor=[238, 230, 212, 255],
                metallicFactor=0.0,
                roughnessFactor=0.26,
            )
            meta["anatomica_material"] = "teeth"
        elif mat_name == "M_GumsTongue":
            pbr = PBRMaterial(
                name="mat_M_GumsTongue",
                baseColorFactor=[168, 72, 82, 255],
                metallicFactor=0.0,
                roughnessFactor=0.34,
                doubleSided=True,
            )
            meta["anatomica_material"] = "mucosa"
        elif mat_name in ("M_ScleraLeft", "M_ScleraRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=sclera_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.08,
            )
        elif mat_name in ("M_IrisLeft", "M_IrisRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=iris_tex,
                metallicFactor=0.0,
                roughnessFactor=0.35,
            )
        elif mat_name == "M_LacrimalFluid":
            pbr = PBRMaterial(
                name="mat_M_LacrimalFluid",
                baseColorFactor=[245, 248, 255, 86],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.04,
            )
            meta["anatomica_material"] = "lacrimal_meniscus"
        elif mat_name == "M_EyeBlend":
            pbr = PBRMaterial(
                name="mat_M_EyeBlend",
                baseColorFactor=[188, 102, 104, 105],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.22,
            )
        elif mat_name == "M_EyeOcclusion":
            pbr = PBRMaterial(
                name="mat_M_EyeOcclusion",
                baseColorFactor=[18, 12, 12, 24],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.92,
            )
            meta["anatomica_material"] = "eye_occlusion"
        elif mat_name == "M_EyeLashes":
            pbr = PBRMaterial(
                name="mat_M_EyeLashes",
                baseColorTexture=lash_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.58,
                doubleSided=True,
            )
        else:
            pbr = PBRMaterial(name=f"mat_{mat_name}", metallicFactor=0.0, roughnessFactor=0.7)

        tm = trimesh.Trimesh(
            vertices=pos,
            faces=faces,
            vertex_normals=v_normals,
            visual=TextureVisuals(uv=uv, material=pbr),
            process=False,
        )
        tm.metadata.update(meta)
        scene.add_geometry(tm, node_name=mat_name, geom_name=mat_name)

        if canonical_morphs_cm:
            node_morphs: Dict[str, np.ndarray] = {}
            for t_name, d_cm in canonical_morphs_cm.items():
                sub_d = ict.project_delta_to_submesh(mat_name, d_cm, viewer_space=True)
                if float(np.max(np.abs(sub_d))) > 1e-6:
                    node_morphs[t_name] = sub_d
            if node_morphs:
                morph_targets_by_node[mat_name] = node_morphs

    cap_pos, cap_faces, cap_uv = ict.evaluate_oral_cavity_shell(
        verts_cm=verts_cm,
        viewer_space=True,
        pharyngeal_cap_only=True,
    )
    cap_pbr = PBRMaterial(
        name="mat_M_OralCavity",
        baseColorFactor=[14, 5, 7, 255],
        metallicFactor=0.0,
        roughnessFactor=0.98,
        doubleSided=True,
    )
    cap_tm = trimesh.Trimesh(
        vertices=cap_pos,
        faces=cap_faces,
        visual=TextureVisuals(uv=cap_uv, material=cap_pbr),
        process=False,
    )
    cap_tm.metadata["ict_submesh"] = "M_OralCavity"
    scene.add_geometry(cap_tm, node_name="M_OralCavity", geom_name="M_OralCavity")

    asset_extras = {
        "pipeline": "anatomica_v3_ict_phase3",
        "license": ict.license_name,
        "canonical_vertices": ict.canonical_vertex_count,
        "pbr_applied": True,
        "sss_enabled": bool(sss_enabled),
        "anatomica_skin": {
            "normal_scale": float(skin_pbr.normal_scale),
            "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
            "texture_de00": float(skin_pbr.texture_de00),
            "face_resolution": int(skin_pbr.face_resolution),
            "backhead_resolution": int(skin_pbr.backhead_resolution),
        },
        "anatomica_rig": {
            "target_names": list(canonical_morphs_cm.keys()),
            "smile_left_gain": 1.0,
            "smile_right_gain": 1.0,
            "brow_left_gain": 1.0,
            "brow_right_gain": 1.0,
            "blink_left_gain": 1.0,
            "blink_right_gain": 1.0,
            "has_severity_deltas": False,
            "signs_summary": [],
        },
    }
    export_glb_with_extras(
        trimesh_scene=scene,
        glb_path=out_glb_path,
        asset_extras=asset_extras,
        morph_targets_by_node=morph_targets_by_node if morph_targets_by_node else None,
    )
    return out_glb_path
