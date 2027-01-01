"""Anatomica Plan 2 (Phase 4) — Game-grade ocular stack & natural oral cavity textures for ICT-FaceKit.

Provides:
  - Natural eye/hair color palettes and prompt/demographic inference helpers
  - Warm off-white vascular sclera texture with crystal-clear corneal aperture (`make_ict_sclera_texture`)
  - Deep radial iris fiber texture with collarette, crypts, limbal ring, caustic glow & pitch-black pupil island
  - Native convex corneal specular dome extraction (`extract_cornea_cap_submesh`)
  - Soft upper-eyelid shadow gradient (`make_ict_eye_occlusion_texture`)
  - Feathered wet pink medial caruncle (`make_ict_eye_blend_texture`)
  - Subtle wet lower-lid tear meniscus (`make_ict_lacrimal_texture`)
  - Multi-layered feathered eyelashes (`make_ict_eyelash_texture`)
  - Natural warm ivory enamel teeth & moist satin gingiva/tongue textures with posterior throat AO
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from src.renderers.ict.model import ICTModel
from src.renderers.ict.sculpt import infer_ethnicity_from_schema, resolve_ict_age_years
from src.schema.trait_schema import AgeGroup, Sex, TraitSchema

# ---------------------------------------------------------------------------
# Natural palettes
# ---------------------------------------------------------------------------

EYE_COLOR_PALETTES: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {
    # name -> (outer_stroma_rgb, inner_collarette_rgb, limbal_ring_rgb)
    "dark_brown": ((78.0, 44.0, 26.0), (118.0, 72.0, 40.0), (18.0, 12.0, 10.0)),
    "warm_brown": ((108.0, 62.0, 32.0), (154.0, 98.0, 50.0), (24.0, 15.0, 11.0)),
    "hazel": ((112.0, 96.0, 52.0), (156.0, 118.0, 60.0), (28.0, 26.0, 18.0)),
    "amber": ((156.0, 98.0, 38.0), (194.0, 136.0, 58.0), (38.0, 24.0, 14.0)),
    "blue": ((68.0, 114.0, 158.0), (118.0, 156.0, 182.0), (24.0, 40.0, 62.0)),
    "green": ((72.0, 112.0, 78.0), (138.0, 142.0, 78.0), (22.0, 38.0, 26.0)),
    "gray": ((104.0, 114.0, 122.0), (144.0, 146.0, 142.0), (32.0, 36.0, 40.0)),
}

HAIR_COLOR_PALETTES: Dict[str, Tuple[int, int, int]] = {
    "jet_black": (24, 22, 22),
    "dark_espresso": (36, 28, 24),
    "warm_brown": (68, 46, 33),
    "light_brown": (106, 76, 52),
    "auburn": (118, 52, 34),
    "blonde": (176, 144, 98),
    "salt_pepper": (86, 86, 92),
    "silver_gray": (132, 136, 144),
    "soft_infant_brown": (92, 72, 58),
}

_EYE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("blue", re.compile(r"\bblue eyes?\b", re.IGNORECASE)),
    ("green", re.compile(r"\bgreen eyes?\b", re.IGNORECASE)),
    ("hazel", re.compile(r"\bhazel eyes?\b", re.IGNORECASE)),
    ("amber", re.compile(r"\bamber eyes?\b", re.IGNORECASE)),
    ("gray", re.compile(r"\bgr[ae]y eyes?\b", re.IGNORECASE)),
    ("warm_brown", re.compile(r"\blight brown eyes?\b", re.IGNORECASE)),
    ("dark_brown", re.compile(r"\bdark brown eyes?|brown eyes?|black eyes?\b", re.IGNORECASE)),
)

_HAIR_COLOR_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("silver_gray", re.compile(r"\b(white|silver|gr[ae]y)[- ]haired|\b(white|silver|gr[ae]y) hair\b", re.IGNORECASE)),
    ("salt_pepper", re.compile(r"\bsalt[- ]and[- ]pepper\b", re.IGNORECASE)),
    ("blonde", re.compile(r"\bblond[e]?\b", re.IGNORECASE)),
    ("auburn", re.compile(r"\b(auburn|redhead|ginger|red hair)\b", re.IGNORECASE)),
    ("light_brown", re.compile(r"\blight brown hair\b", re.IGNORECASE)),
    ("warm_brown", re.compile(r"\bbrown hair|brunette|chestnut hair\b", re.IGNORECASE)),
    ("jet_black", re.compile(r"\b(jet[- ]black|black) hair\b", re.IGNORECASE)),
)

_HAIR_STYLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("wavy_layered", re.compile(r"\b(wavy[- ]layered|wavy hair|layered hair|soft waves)\b", re.IGNORECASE)),
    ("swept_medium", re.compile(r"\b(swept[- ]back|swept[- ]medium|side[- ]parted|medium swept|quiff|textured medium)\b", re.IGNORECASE)),
    ("ponytail", re.compile(r"\b(ponytail|tied[- ]back|hair tied|bun)\b", re.IGNORECASE)),
    ("bob", re.compile(r"\b(bob|shoulder[- ]length|medium hair)\b", re.IGNORECASE)),
    ("curly", re.compile(r"\b(afro|curly|coily|kinky|textured hair)\b", re.IGNORECASE)),
    ("receding", re.compile(r"\b(receding|balding|thinning hair)\b", re.IGNORECASE)),
    ("long", re.compile(r"\b(long hair|long straight|flowing hair)\b", re.IGNORECASE)),
    ("short", re.compile(r"\b(short hair|cropped|buzz)\b", re.IGNORECASE)),
)

_BEARD_STYLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("none", re.compile(r"\b(clean[- ]shaven|no beard|no facial hair|without beard)\b", re.IGNORECASE)),
    ("goatee", re.compile(r"\b(goatee|van dyke)\b", re.IGNORECASE)),
    ("stubble", re.compile(r"\b(stubble|unshaven|five[- ]o['’]?clock shadow|scruff(?:y)?)\b", re.IGNORECASE)),
    ("short", re.compile(r"\b(short beard|trimmed beard|neat beard|light beard|boxed beard)\b", re.IGNORECASE)),
    ("full", re.compile(r"\b(full beard|thick beard|heavy beard|long beard|bushy beard|bearded|beard|mustache|moustache|facial hair)\b", re.IGNORECASE)),
)

_TEX_CACHE: Dict[Tuple, Image.Image] = {}


def clear_eye_oral_cache() -> None:
    _TEX_CACHE.clear()


def infer_eye_color(schema: TraitSchema) -> str:
    """Resolve natural iris palette key from prompt text, `parametric_overrides`, or demographic default."""
    ov = schema.parametric_overrides or {}
    ov_eye = ov.get("eye_color")
    if isinstance(ov_eye, str) and ov_eye in EYE_COLOR_PALETTES:
        return ov_eye
    raw = str(schema.raw_input or "")
    for key, pat in _EYE_PATTERNS:
        if pat.search(raw):
            return key
    eth = infer_ethnicity_from_schema(schema)
    if eth == "caucasian":
        return "hazel"
    return "dark_brown"


def infer_hair_appearance(
    schema: TraitSchema,
    age_years: Optional[float] = None,
    *,
    style_override: Optional[str] = None,
    color_override: Optional[str] = None,
    beard_style_override: Optional[str] = None,
    beard_color_override: Optional[str] = None,
) -> Dict[str, object]:
    """Infer cohesive hair, beard, brow & lash appearance respecting `parametric_overrides`."""
    eff_age = resolve_ict_age_years(schema) if age_years is None else float(age_years)
    ov = schema.parametric_overrides or {}
    raw = str(schema.raw_input or "")
    eth = infer_ethnicity_from_schema(schema)
    is_female = schema.sex == Sex.FEMALE
    is_infant = schema.age == AgeGroup.INFANT or eff_age < 2.0
    is_child = (schema.age == AgeGroup.CHILD or 2.0 <= eff_age < 12.0) and not is_infant
    is_geriatric = schema.age == AgeGroup.GERIATRIC or eff_age >= 65.0
    is_middle = 45.0 <= eff_age < 65.0 and not is_geriatric

    # Style (explicit arg > parametric_overrides > prompt regex > v4 portrait defaults)
    ov_style = style_override if style_override is not None else ov.get("hair_style")
    if isinstance(ov_style, str) and ov_style:
        hair_style = ov_style
    else:
        matched_style = None
        for st_key, pat in _HAIR_STYLE_PATTERNS:
            if pat.search(raw):
                matched_style = st_key
                break
        if is_infant:
            hair_style = "infant_wispy"
        elif matched_style is not None:
            hair_style = matched_style
        elif eth == "african" and not is_geriatric:
            hair_style = "curly"
        elif is_female:
            if eff_age < 40.0:
                hair_style = "wavy_layered"
            else:
                hair_style = "ponytail"
        else:
            hair_style = "receding" if is_geriatric else ("swept_medium" if eff_age >= 12.0 else "short")

    if hair_style == "receding":
        hairline_style = "receding"
    elif hair_style == "infant_wispy":
        hairline_style = "infant"
    elif hair_style == "none":
        hairline_style = "none"
    else:
        hairline_style = "full"

    # Color (explicit arg > parametric_overrides > prompt regex > demographic default)
    ov_col = color_override if color_override is not None else ov.get("hair_color")
    if isinstance(ov_col, str) and ov_col in HAIR_COLOR_PALETTES:
        color_key = ov_col
    else:
        matched_col = None
        for c_key, pat in _HAIR_COLOR_PATTERNS:
            if pat.search(raw):
                matched_col = c_key
                break
        if matched_col is not None:
            color_key = matched_col
        elif is_geriatric:
            color_key = "silver_gray"
        elif is_middle:
            color_key = "salt_pepper" if not is_female else "dark_espresso"
        elif is_infant:
            color_key = "soft_infant_brown"
        elif eth == "caucasian":
            color_key = "warm_brown"
        elif eth in ("southeast_east_asian", "african"):
            color_key = "dark_espresso" if not is_child else "jet_black"
        else:
            color_key = "dark_espresso"

    hair_rgb = HAIR_COLOR_PALETTES[color_key]

    # Beard / facial hair (explicit arg > parametric_overrides > prompt regex; default "none")
    ov_beard = beard_style_override if beard_style_override is not None else ov.get("beard_style")
    if isinstance(ov_beard, str) and ov_beard in ("none", "stubble", "short", "goatee", "full"):
        beard_style = ov_beard
    else:
        beard_style = "none"
        if not is_infant and not is_child:
            for bd_key, pat in _BEARD_STYLE_PATTERNS:
                if pat.search(raw):
                    beard_style = bd_key
                    break

    ov_beard_col = beard_color_override if beard_color_override is not None else ov.get("beard_color")
    if isinstance(ov_beard_col, str) and ov_beard_col in HAIR_COLOR_PALETTES:
        beard_color_key = ov_beard_col
    else:
        beard_color_key = color_key
    beard_rgb = HAIR_COLOR_PALETTES[beard_color_key]

    # Eyebrow variant & color (honors parametric_overrides.eyebrow_variant)
    ov_brow = ov.get("eyebrow_variant")
    if isinstance(ov_brow, str) and ov_brow in ("female", "male", "child", "elderly"):
        brow_variant = ov_brow
    elif is_infant or is_child:
        brow_variant = "child"
    elif is_geriatric:
        brow_variant = "elderly"
    elif is_female:
        brow_variant = "female"
    else:
        brow_variant = "male"

    if is_geriatric:
        brow_rgb = (96, 96, 102)
        lash_rgb = (40, 34, 32)
        brow_shadow_strength = 0.34
        lashline_strength = 0.48
    elif is_infant:
        brow_rgb = (138, 114, 96)
        lash_rgb = (48, 36, 30)
        brow_shadow_strength = 0.14
        lashline_strength = 0.34
    elif is_child:
        brow_rgb = tuple(max(14, int(c * 0.78)) for c in hair_rgb)
        lash_rgb = (20, 15, 14)
        brow_shadow_strength = 0.38
        lashline_strength = 0.60
    else:
        brow_rgb = tuple(max(14, min(118, int(c * (0.70 if color_key == "blonde" else 0.80)))) for c in hair_rgb)
        lash_rgb = (16, 12, 12)
        brow_shadow_strength = 0.46 if is_female else 0.50
        lashline_strength = 0.70 if is_female else 0.58

    return {
        "hair_style": hair_style,
        "hairline_style": hairline_style,
        "hair_color_key": color_key,
        "hair_color_rgb": hair_rgb,
        "beard_style": beard_style,
        "beard_color_key": beard_color_key,
        "beard_color_rgb": beard_rgb,
        "brow_variant": brow_variant,
        "brow_color_rgb": brow_rgb,
        "brow_shadow_strength": brow_shadow_strength,
        "lash_color_rgb": lash_rgb,
        "lashline_strength": lashline_strength,
    }


# ---------------------------------------------------------------------------
# 1. Warm vascular off-white sclera (512x512 RGBA, clear corneal aperture)
# ---------------------------------------------------------------------------


def make_ict_sclera_texture(
    size: int = 512,
    iris_scale: float = 1.0,
    age_years: float = 28.0,
    conjunctival_redness: float = 0.0,
    jaundice_level: float = 0.0,
    glassy_level: float = 0.0,
) -> Image.Image:
    """Off-white vascular sclera with crystal-clear transparent aperture over M_Iris."""
    eff_jaund = float(np.clip(jaundice_level, 0.0, 1.5))
    eff_glassy = float(np.clip(glassy_level, 0.0, 1.5))
    eff_red = float(np.clip(conjunctival_redness + 0.20 * eff_glassy, 0.0, 1.0))
    key = (
        "sclera",
        int(size),
        round(float(iris_scale), 3),
        round(float(age_years) / 10.0),
        round(eff_red, 2),
        round(eff_jaund, 2),
        round(eff_glassy, 2),
    )
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)
    dx = u - 0.495
    dy = v - 0.503
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    scale = float(np.clip(iris_scale, 0.85, 1.28))
    r_clear = 0.120 * scale
    r_edge = 0.146 * scale
    t_ap = np.clip((r - r_clear) / max(r_edge - r_clear, 1e-4), 0.0, 1.0)
    # Smooth cosine feather (zero milky halo over pupil/iris!)
    alpha = 0.5 - 0.5 * np.cos(t_ap * np.pi)

    # Warm ivory base (not flat glowing 255 white) with spherical peripheral orbital darkening
    periph = np.clip((r - (r_edge + 0.02)) / 0.28, 0.0, 1.0)
    age_warm = float(np.clip((age_years - 25.0) / 55.0, 0.0, 1.0))
    base_r = 236.0 - 14.0 * periph - 2.0 * age_warm
    base_g = 231.0 - 26.0 * periph - 6.0 * age_warm
    base_b = 224.0 - 30.0 * periph - 10.0 * age_warm

    if eff_jaund > 0.0:
        jw = min(0.84 * eff_jaund, 0.90)
        base_r = base_r * (1.0 - jw) + 236.0 * jw
        base_g = base_g * (1.0 - jw) + 206.0 * jw
        base_b = base_b * (1.0 - jw) + 56.0 * jw

    if eff_glassy > 0.0:
        gw = min(0.22 * eff_glassy, 0.28)
        base_r = base_r * (1.0 - gw) + 228.0 * gw
        base_g = base_g * (1.0 - gw) + 240.0 * gw
        base_b = base_b * (1.0 - gw) + 252.0 * gw

    # Faint medial/lateral pinkish conjunctival blush (stronger bloodshot suffusion when epiphora/irritated)
    horiz_band = np.exp(-((dy / 0.105) ** 2))
    corner_mask = np.clip((r - (r_edge + 0.008)) / 0.085, 0.0, 1.0) * np.clip((0.42 - r) / 0.13, 0.0, 1.0)
    pink_w = np.clip(horiz_band * corner_mask * (0.14 + 0.10 * age_warm + 0.62 * eff_red), 0.0, 0.55)

    # Organic branching peripheral capillaries (delicate wavy radial vessels)
    w1 = np.sin(theta * 14.0 + 1.8 * np.sin(r * 28.0 + 0.4))
    w2 = np.sin(theta * 29.0 - 2.2 * np.sin(r * 44.0 + 1.7))
    w3 = np.sin(theta * 47.0 + 1.4 * np.cos(r * 52.0 - 0.9))
    vein1 = np.clip(1.0 - np.abs(w1) * 9.0, 0.0, 1.0) ** 1.9
    vein2 = np.clip(1.0 - np.abs(w2) * 10.5, 0.0, 1.0) ** 2.1 * 0.72
    vein3 = np.clip(1.0 - np.abs(w3) * 12.0, 0.0, 1.0) ** 2.3 * 0.45
    vein_env = corner_mask * (0.40 + 0.60 * horiz_band) * np.clip((r - (r_edge + 0.012)) / 0.048, 0.0, 1.0)
    vein_gain = (0.14 + 0.16 * age_warm + 0.72 * eff_red)
    veins = np.clip((vein1 + vein2 + vein3) * vein_env * vein_gain, 0.0, 0.78)

    # Very slight cool-gray limbal transition shadow right outside iris border
    limbal_halo = np.exp(-(((r - (r_edge - 0.004)) / 0.014) ** 2)) * 0.18

    red = base_r * (1.0 - pink_w * 0.14) + pink_w * 218.0 * 0.14
    grn = base_g * (1.0 - pink_w * 0.62) + pink_w * 92.0 * 0.62
    blu = base_b * (1.0 - pink_w * 0.64) + pink_w * 94.0 * 0.64

    red = red * (1.0 - veins * 0.42) + 186.0 * (veins * 0.42)
    grn = grn * (1.0 - veins * 0.84) + 42.0 * (veins * 0.84)
    blu = blu * (1.0 - veins * 0.84) + 48.0 * (veins * 0.84)

    red *= 1.0 - limbal_halo
    grn *= 1.0 - limbal_halo * 0.95
    blu *= 1.0 - limbal_halo * 0.85

    rgba = np.stack([red, grn, blu, alpha * 255.0], axis=-1).clip(0, 255).astype(np.uint8)
    # Paint M_Sclera's small rear-pole UV island (u<0.18, v>0.80) dark so dilated pupils never see white behind
    rear_pole = (u < 0.18) & (v > 0.80)
    rgba[rear_pole, 0] = 6
    rgba[rear_pole, 1] = 5
    rgba[rear_pole, 2] = 6
    im = Image.fromarray(rgba, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 2. Deep radial iris fiber texture (512x512 RGB)
# ---------------------------------------------------------------------------


def make_ict_iris_texture(
    size: int = 512,
    eye_color: str = "dark_brown",
    iris_scale: float = 1.0,
    age_years: float = 28.0,
) -> Image.Image:
    """High-detail radial iris texture matching ICT-FaceKit's exact M_Iris UV layout."""
    pal_key = eye_color if eye_color in EYE_COLOR_PALETTES else "dark_brown"
    key = ("iris", int(size), pal_key, round(float(iris_scale), 3), round(float(age_years) / 15.0))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    outer_rgb, inner_rgb, limbus_rgb = EYE_COLOR_PALETTES[pal_key]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)

    dx = u - 0.50
    dy = v - 0.50
    scale = float(np.clip(iris_scale, 0.85, 1.28))
    r = np.sqrt(dx * dx + dy * dy) / scale
    theta = np.arctan2(dy, dx)

    # Organic wavy collarette ring (~r=0.23) & pupillary ruff
    col_r = 0.23 + 0.016 * np.sin(theta * 9.0 + 0.7) + 0.009 * np.sin(theta * 17.0 - 1.1)
    inner_zone = 1.0 - np.clip((r - (col_r - 0.025)) / 0.065, 0.0, 1.0)
    col_ridge = np.exp(-(((r - col_r) / 0.022) ** 2))

    # Multi-frequency radial stroma fibers (enriched contrast for parallax eye close-ups)
    fib_lo = 0.5 + 0.5 * np.sin(theta * 24.0 + 1.8 * np.sin(theta * 5.0) + 2.5 * r)
    fib_md = 0.5 + 0.5 * np.sin(theta * 60.0 - 2.4 * np.cos(theta * 11.0 + 1.3) + 6.5 * r)
    fib_hi = 0.5 + 0.5 * np.sin(theta * 124.0 + 1.7 * np.sin(theta * 23.0) + 3.0 * r)
    fibers = 0.30 * fib_lo + 0.40 * fib_md + 0.30 * fib_hi

    # Deeper dark radial crypts in mid-stroma
    crypt_ang = 0.5 + 0.5 * np.sin(theta * 15.0 + 1.3 * np.sin(theta * 4.0))
    crypt_ang2 = 0.5 + 0.5 * np.sin(theta * 27.0 - 0.9 * np.cos(theta * 6.0) + 1.1)
    crypt_r = np.exp(-(((r - 0.29) / 0.088) ** 2))
    crypts = ((crypt_ang ** 3.2) * 0.72 + (crypt_ang2 ** 4.0) * 0.48) * crypt_r * 0.54

    # Delicate concentric contraction furrows
    furrows = (0.5 + 0.5 * np.sin(r * 102.0 + 0.8 * np.sin(theta * 7.0))) * np.clip((r - 0.27) / 0.08, 0.0, 1.0) * (1.0 - np.clip((r - 0.42) / 0.04, 0.0, 1.0)) * 0.16

    # Crisp dark limbal ring with subtle organic angular feathering
    age_soft = float(np.clip((age_years - 45.0) / 40.0, 0.0, 1.0))
    limbus_wobble = 0.008 * np.sin(theta * 11.0 + 0.5) + 0.005 * np.cos(theta * 23.0 - 0.8)
    limbus_start = 0.382 + 0.02 * age_soft + limbus_wobble
    limbus = np.clip((r - limbus_start) / 0.072, 0.0, 1.0) ** 1.25

    # Inner dark pupillary ruff border
    ruff = np.exp(-(((r - 0.105) / 0.032) ** 2)) * 0.58
    pupil_hole = 1.0 - np.clip((r - 0.095) / 0.025, 0.0, 1.0)

    # Reduced static caustic so dynamic light-driven shader caustic scatter leads naturally
    caustic_ang = np.cos(theta + 2.35)
    caustic = np.clip(caustic_ang, 0.0, 1.0) ** 2.2 * np.exp(-(((r - 0.28) / 0.11) ** 2)) * 0.10

    # Top eyelid ambient drop shadow baked gently onto upper iris arc
    upper_shade = np.clip((dy - 0.04) / 0.24, 0.0, 1.0) * 0.30

    # Compose stroma color with crisp collarette trabeculae highlight
    trabec = np.clip(0.5 + 0.5 * np.sin(theta * 34.0 + 2.0 * np.sin(theta * 7.0)), 0.0, 1.0)
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    for ch in range(3):
        base_c = outer_rgb[ch] * (1.0 - inner_zone) + inner_rgb[ch] * inner_zone
        c_val = base_c * (0.52 + 0.90 * fibers)
        c_val += col_ridge * (inner_rgb[ch] * (0.28 + 0.18 * trabec) + 18.0)
        c_val *= np.clip(1.0 - crypts - furrows - ruff, 0.08, 1.0)
        c_val *= 1.0 + caustic
        c_val = c_val * (1.0 - limbus) + limbus_rgb[ch] * limbus
        c_val *= 1.0 - upper_shade
        # Deep black center inside pupil hole
        c_val = c_val * (1.0 - pupil_hole) + (5.0 if ch != 1 else 4.0) * pupil_hole
        rgb[..., ch] = c_val

    # Verified ICT M_Iris UV islands:
    #  - Bottom-left pupil-backing disc & strips (u < 0.22, v < 0.30): pitch-black (5, 4, 5)
    #  - Top-left back-hemisphere interior behind pupil (u < 0.22, v > 0.78): MUST be pitch-black
    #    so PupilDilate=1.0 reveals a deep black dilated pupil instead of white!
    pupil_island = (u < 0.22) & (v < 0.30)
    back_island = (u < 0.22) & (v > 0.78)
    rgb[pupil_island] = np.array([5.0, 4.0, 5.0], dtype=np.float32)
    rgb[back_island] = np.array([5.0, 4.0, 5.0], dtype=np.float32)

    im = Image.fromarray(rgb.clip(0, 255).astype(np.uint8), mode="RGB")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 3. Native convex corneal specular dome (zero milky haze!)
# ---------------------------------------------------------------------------


def extract_cornea_cap_submesh(
    model: ICTModel,
    side: str,
    verts_cm: np.ndarray,
    *,
    uv_radius_cutoff: float = 0.168,
    offset_cm: float = 0.009,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract the front convex corneal dome directly from native M_ScleraLeft/Right.

    Returns `(viewer_pos, local_faces, uv, local_orig_v)` where `local_orig_v` indexes
    canonical ICT vertices so `eyeLook*` / `eyeBlink*` morph targets map identically.
    """
    sub_name = "M_ScleraLeft" if side == "left" else "M_ScleraRight"
    sub = model.submeshes[sub_name]
    uv = sub.uv
    uv_r = np.hypot(uv[:, 0] - 0.495, uv[:, 1] - 0.503)
    f_mask = np.all(uv_r[sub.faces] < float(uv_radius_cutoff), axis=1)
    kept_faces = sub.faces[f_mask]
    uniq_local, inv = np.unique(kept_faces.ravel(), return_inverse=True)
    local_faces = inv.reshape(-1, 3).astype(np.int32)
    orig_v = sub.orig_v[uniq_local].astype(np.int32)
    cap_uv = uv[uniq_local].astype(np.float32)

    eye_key = "left_eye" if side == "left" else "right_eye"
    center = model.joint_pivots[eye_key].astype(np.float32)
    pts_cm = verts_cm[orig_v].astype(np.float32)
    rad = pts_cm - center[None, :]
    r_len = np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
    pts_out_cm = pts_cm + (rad / r_len) * np.float32(offset_cm)
    return model.to_viewer_space(pts_out_cm), local_faces, cap_uv, orig_v


# ---------------------------------------------------------------------------
# 4. Upper-eyelid shadow gradient (M_EyeOcclusion)
# ---------------------------------------------------------------------------


def make_ict_eye_occlusion_texture(size: int = 256, skin_darkness: float = 0.25) -> Image.Image:
    """Upper-eyelid shadow band (peak opacity 0.48 feathering across top 28%) + dark canthi corners."""
    key = ("eye_occ", int(size), round(float(skin_darkness), 2))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)  # V=1 upper lid, V=0 lower lid; U=0 lateral, U=1 medial

    # Warm shadow RGB (deep reddish-espresso, slightly deeper on darker Monk tiers)
    d = float(np.clip(skin_darkness, 0.0, 1.0))
    rgb = np.array([26.0 - 11.0 * d, 14.0 - 6.0 * d, 12.0 - 5.0 * d], dtype=np.float32)

    # Focused upper-eyelid drop shadow across top 28% (V in [0.72..1.00], peak opacity 0.48)
    # plus gentle penumbra down to V=0.62 so there is zero hard transition line
    t_up = np.clip((v - 0.72) / 0.28, 0.0, 1.0)
    upper_core = (0.5 - 0.5 * np.cos(t_up * np.pi)) ** 0.90 * 0.48
    upper_pen = np.clip((v - 0.62) / 0.16, 0.0, 1.0) ** 1.6 * 0.06
    upper_a = np.maximum(upper_core, upper_pen)
    # Subtle lower-lid lash-crease shadow
    lower_a = np.clip((0.18 - v) / 0.18, 0.0, 1.0) ** 1.7 * 0.14
    # Deeper dark inner/outer canthus ambient occlusion corners
    lat_a = np.clip((0.20 - u) / 0.20, 0.0, 1.0) ** 1.45 * 0.28
    med_a = np.clip((u - 0.80) / 0.20, 0.0, 1.0) ** 1.45 * 0.30
    alpha = np.clip(upper_a + lower_a + lat_a + med_a - upper_a * (lat_a + med_a) * 0.28, 0.0, 0.68)

    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., 0] = int(rgb[0])
    out[..., 1] = int(rgb[1])
    out[..., 2] = int(rgb[2])
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(out, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 5. Feathered wet pink medial caruncle (M_EyeBlend)
# ---------------------------------------------------------------------------


def make_ict_eye_blend_texture(
    size: int = 256,
    skin_darkness: float = 0.25,
    irritation_level: float = 0.0,
) -> Image.Image:
    """Soft pink wet medial tear caruncle gradient matched to ICT M_EyeBlend UV."""
    eff_irr = float(np.clip(irritation_level, 0.0, 1.0))
    key = ("eye_blend", int(size), round(float(skin_darkness), 2), round(eff_irr, 2))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)

    d = float(np.clip(skin_darkness, 0.0, 1.0))
    # Moist rosy mucosal tint adapted subtly to Monk tone; redder & wetter when irritated
    c_r = (196.0 + 18.0 * eff_irr) * (1.0 - 0.34 * d)
    c_g = (112.0 - 44.0 * eff_irr) * (1.0 - 0.42 * d)
    c_b = (110.0 - 42.0 * eff_irr) * (1.0 - 0.38 * d)

    # M_EyeBlend UV occupies U in [0.25..0.74], V in [0.02..0.98]; medial pocket near U~0.66, V~0.48
    du = (u - 0.64) / 0.20
    dv = (v - 0.48) / 0.30
    alpha = np.exp(-(du * du + dv * dv)) * (0.64 + 0.20 * eff_irr)
    # Strictly fade to zero before mesh edges (U < 0.32 or V < 0.08 or V > 0.90)
    edge_u = np.clip((u - 0.30) / 0.14, 0.0, 1.0)
    edge_v = np.clip((v - 0.06) / 0.16, 0.0, 1.0) * np.clip((0.92 - v) / 0.16, 0.0, 1.0)
    alpha *= edge_u * edge_v

    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., 0] = int(np.clip(c_r, 0, 255))
    out[..., 1] = int(np.clip(c_g, 0, 255))
    out[..., 2] = int(np.clip(c_b, 0, 255))
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(out, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 6. Subtle wet lower-lid tear meniscus (M_LacrimalFluid)
# ---------------------------------------------------------------------------


def make_ict_lacrimal_texture(size: int = 256, tear_boost: float = 0.0) -> Image.Image:
    """Delicate translucent watery film along lower-lid margin & medial tear lake."""
    key = ("lacrimal", int(size), round(float(tear_boost), 2))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)

    # Lower-lid crescent sits near low V / medial tear lake near high U, low V
    lower_w = np.clip((0.55 - v) / 0.45, 0.0, 1.0)
    medial_lake = np.exp(-(((u - 0.88) / 0.18) ** 2 + ((v - 0.16) / 0.22) ** 2))
    tb = float(np.clip(tear_boost, 0.0, 1.0))
    if tb <= 1e-4:
        alpha = np.clip(0.05 + 0.14 * lower_w + 0.10 * medial_lake, 0.0, 0.48)
        rgb = (236, 241, 248)
    else:
        alpha = np.clip(
            0.05 + (0.12 + 0.24 * tb) * lower_w + (0.08 + 0.20 * tb) * medial_lake + 0.08 * tb,
            0.0,
            0.52,
        )
        rgb = (242, 248, 255)

    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., 0] = rgb[0]
    out[..., 1] = rgb[1]
    out[..., 2] = rgb[2]
    out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(out, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 7. Multi-layered feathered eyelashes (M_EyeLashes, 512x512 RGBA)
# ---------------------------------------------------------------------------


def make_ict_eyelash_texture(
    size: int = 512,
    lash_color_rgb: Tuple[int, int, int] = (20, 15, 14),
    age_years: float = 28.0,
) -> Image.Image:
    """Crisp organic multi-strand eyelashes aligned to ICT's 6 horizontal UV ribbon bands.

    Verified ICT UV layout:
      - Lower lid bands: 0 [0.014..0.154], 1 [0.180..0.320], 2 [0.346..0.486]
      - Upper lid bands: 3 [0.516..0.656], 4 [0.682..0.822], 5 [0.848..0.988]
      - Root sits at high V (v1), tip at low V (v0)
      - Right eye: U in [0.012..0.490] | Left eye: U in [0.510..0.988]
    """
    key = ("eyelash", int(size), tuple(int(c) for c in lash_color_rgb), round(float(age_years) / 15.0))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)

    bands = (
        (0.014, 0.154),
        (0.180, 0.320),
        (0.346, 0.486),
        (0.516, 0.656),
        (0.682, 0.822),
        (0.848, 0.988),
    )
    # Upper bands dense & curved; lower bands delicate & sparse
    band_gain = (0.14, 0.32, 0.08, 0.72, 0.94, 0.88)
    age_thin = 1.0 - 0.18 * float(np.clip((age_years - 55.0) / 30.0, 0.0, 1.0))

    # Normalized position across each eye half: 0 = right/left edge, 1 = other edge
    # Left eye half U in [0.510..0.988] has corr(U, X)=+0.99 (0=medial inner, 1=lateral outer)
    # Right eye half U in [0.012..0.490] has corr(U, X)=+0.99 (0=lateral outer, 1=medial inner)
    is_left_half = u >= 0.50
    u_half = np.where(is_left_half, (u - 0.510) / 0.478, (u - 0.012) / 0.478)
    u_half_c = np.clip(u_half, 0.0, 1.0)
    # 0 at medial inner corner, 1 at lateral outer corner
    u_lat = np.where(is_left_half, u_half_c, 1.0 - u_half_c)
    # Eyelash arch envelope: tapers delicately at inner canthus, fullest slightly lateral of center
    arch_env = (np.maximum(np.sin(u_half_c * np.pi), 0.0) ** 0.42) * (0.62 + 0.48 * np.sin(u_lat * np.pi * 0.72))

    alpha = np.zeros((size, size), dtype=np.float32)
    for bi, (v0, v1) in enumerate(bands):
        in_band = (v >= v0) & (v <= v1)
        t_len = np.clip((v1 - v) / max(v1 - v0, 1e-4), 0.0, 1.0)  # 0=root, 1=tip
        is_upper = bi >= 3
        # Slight outward curl along strand length
        curl_u = u_half_c - (0.012 if is_upper else 0.006) * (t_len ** 1.6) * (0.5 + u_lat)

        if is_upper:
            f1 = 52.0 + bi * 3.0
            f2 = 89.0 + bi * 5.0
            s1 = np.maximum(0.0, np.sin(curl_u * f1 * np.pi + bi * 1.37)) ** 2.6
            s2 = np.maximum(0.0, np.sin(curl_u * f2 * np.pi + bi * 2.91)) ** 3.1
            strands = np.clip(0.75 * s1 + 0.65 * s2, 0.0, 1.0)
            root_band = np.exp(-((t_len / 0.14) ** 2)) * 0.78
            # Varying strand lengths so tips never look cut with scissors
            len_mod = 0.74 + 0.26 * (0.5 + 0.5 * np.sin(u_half_c * 31.0 * np.pi + bi * 1.7))
            tip_taper = np.clip(1.0 - (t_len / np.maximum(len_mod, 0.35)) ** 1.45, 0.0, 1.0)
        else:
            f1 = 44.0 + bi * 4.0
            s1 = np.maximum(0.0, np.sin(curl_u * f1 * np.pi + bi * 1.85)) ** 4.2
            strands = s1
            root_band = np.exp(-((t_len / 0.10) ** 2)) * 0.32
            len_mod = 0.60 + 0.30 * (0.5 + 0.5 * np.sin(u_half_c * 23.0 * np.pi + bi))
            tip_taper = np.clip(1.0 - (t_len / np.maximum(len_mod, 0.35)) ** 1.65, 0.0, 1.0)

        ba = band_gain[bi] * age_thin * arch_env * np.clip(root_band + strands * tip_taper, 0.0, 1.0)
        alpha = np.where(in_band, ba, alpha)

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = int(lash_color_rgb[0])
    rgba[..., 1] = int(lash_color_rgb[1])
    rgba[..., 2] = int(lash_color_rgb[2])
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgba, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


# ---------------------------------------------------------------------------
# 8. Natural warm ivory teeth & moist satin oral mucosa (512x512 RGB)
# ---------------------------------------------------------------------------


def _rasterize_uv_rgb(
    uv: np.ndarray,
    faces: np.ndarray,
    vert_rgb: np.ndarray,
    bg_rgb: Tuple[float, float, float],
    size: int = 512,
    dilate_passes: int = 6,
) -> np.ndarray:
    """Fast barycentric vertex-color rasterization onto a UV tile with border bleed."""
    img = np.full((size, size, 3), np.asarray(bg_rgb, dtype=np.float32), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)
    px = uv[:, 0] * (size - 1)
    py = (1.0 - uv[:, 1]) * (size - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        x0 = max(0, int(np.floor(min(px[i0], px[i1], px[i2]))))
        x1 = min(size - 1, int(np.ceil(max(px[i0], px[i1], px[i2]))))
        y0 = max(0, int(np.floor(min(py[i0], py[i1], py[i2]))))
        y1 = min(size - 1, int(np.ceil(max(py[i0], py[i1], py[i2]))))
        if x1 < x0 or y1 < y0:
            continue
        ax, ay = px[i0], py[i0]
        bx, by = px[i1], py[i1]
        cx, cy = px[i2], py[i2]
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
        col = (
            (l1c / s)[:, None] * vert_rgb[i0]
            + (l2c / s)[:, None] * vert_rgb[i1]
            + (l3c / s)[:, None] * vert_rgb[i2]
        )
        sub = img[y0 : y1 + 1, x0 : x1 + 1]
        sub[inside] = col
        valid[y0 : y1 + 1, x0 : x1 + 1][inside] = True

    # UV gutter dilation so mipmapping never pulls background bleed
    for _ in range(dilate_passes):
        if np.all(valid):
            break
        acc = np.zeros_like(img)
        cnt = np.zeros((size, size), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys0, ys1 = max(0, -dy), min(size, size - dy)
            xs0, xs1 = max(0, -dx), min(size, size - dx)
            yd0, yd1 = max(0, dy), min(size, size + dy)
            xd0, xd1 = max(0, dx), min(size, size + dx)
            m = valid[ys0:ys1, xs0:xs1]
            acc[yd0:yd1, xd0:xd1] += img[ys0:ys1, xs0:xs1] * m[..., None]
            cnt[yd0:yd1, xd0:xd1] += m.astype(np.float32)
        fill = (~valid) & (cnt > 0.5)
        if not np.any(fill):
            break
        img[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return img


def make_ict_teeth_texture(
    model: ICTModel,
    size: int = 512,
    age_years: float = 28.0,
) -> Image.Image:
    """Warm natural ivory enamel with cervical gumline warmth & strong posterior oral-cavity AO."""
    key = ("teeth", int(size), round(float(age_years) / 15.0))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    sub = model.submeshes["M_Teeth"]
    pts = model.v_neutral[sub.orig_v].astype(np.float32)
    is_upper = np.isin(sub.orig_v, model.masks["teeth_upper"])

    # Anterior-to-posterior oral depth AO (front incisors Z~10.7 -> rear molars Z~5.5)
    z_norm = np.clip((pts[:, 2] - 5.4) / (10.7 - 5.4), 0.0, 1.0)
    lat_ao = np.clip(1.0 - 0.36 * (np.abs(pts[:, 0]) / 3.3) ** 1.6, 0.52, 1.0)
    depth_ao = (0.30 + 0.70 * (z_norm ** 1.35)) * lat_ao

    # Crown vertical gradient: gumline (cervical) warmer/darker, incisal edge slightly cooler ivory
    y = pts[:, 1]
    t_crown = np.zeros(len(pts), dtype=np.float32)
    if np.any(is_upper):
        yu = y[is_upper]
        # Upper teeth: root/gum high Y, biting edge low Y
        t_crown[is_upper] = np.clip((float(np.percentile(yu, 92)) - yu) / max(float(np.ptp(yu)) * 0.75, 0.4), 0.0, 1.0)
    if np.any(~is_upper):
        yl = y[~is_upper]
        # Lower teeth: root/gum low Y, biting edge high Y
        t_crown[~is_upper] = np.clip((yl - float(np.percentile(yl, 8))) / max(float(np.ptp(yl)) * 0.75, 0.4), 0.0, 1.0)

    age_yellow = float(np.clip((age_years - 22.0) / 55.0, 0.0, 1.0))
    cervical_rgb = np.array([212.0 - 10.0 * age_yellow, 186.0 - 16.0 * age_yellow, 152.0 - 20.0 * age_yellow], dtype=np.float32)
    mid_rgb = np.array([232.0 - 8.0 * age_yellow, 222.0 - 14.0 * age_yellow, 198.0 - 22.0 * age_yellow], dtype=np.float32)
    incisal_rgb = np.array([222.0 - 8.0 * age_yellow, 218.0 - 12.0 * age_yellow, 206.0 - 18.0 * age_yellow], dtype=np.float32)

    w_mid = np.clip(t_crown / 0.55, 0.0, 1.0)
    w_inc = np.clip((t_crown - 0.55) / 0.45, 0.0, 1.0)
    vert_rgb = (
        cervical_rgb[None, :] * (1.0 - w_mid[:, None])
        + mid_rgb[None, :] * w_mid[:, None]
    )
    vert_rgb = vert_rgb * (1.0 - w_inc[:, None] * 0.65) + incisal_rgb[None, :] * (w_inc[:, None] * 0.65)
    vert_rgb *= depth_ao[:, None]

    # Subtle interproximal contact darkening along X tooth ridges
    img_arr = _rasterize_uv_rgb(sub.uv, sub.faces, vert_rgb, bg_rgb=(110.0, 92.0, 78.0), size=size, dilate_passes=6)
    im = Image.fromarray(img_arr.clip(0, 255).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.5))
    _TEX_CACHE[key] = im
    return im


def make_ict_gums_tongue_texture(
    model: ICTModel,
    size: int = 512,
    skin_darkness: float = 0.25,
    pallor_level: float = 0.0,
    cyanosis_level: float = 0.0,
) -> Image.Image:
    """Moist coral-pink gingiva and textured dorsal tongue receding into dark oral throat AO."""
    eff_pal = float(np.clip(pallor_level, 0.0, 1.5))
    eff_cya = float(np.clip(cyanosis_level, 0.0, 1.5))
    key = ("gums_tongue", int(size), round(float(skin_darkness), 2), round(eff_pal, 2), round(eff_cya, 2))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]

    sub = model.submeshes["M_GumsTongue"]
    pts = model.v_neutral[sub.orig_v].astype(np.float32)
    d = float(np.clip(skin_darkness, 0.0, 1.0))

    # Deep oral throat AO (Z=1.0 throat back -> Z=10.6 front gingiva)
    z_norm = np.clip((pts[:, 2] - 2.6) / (10.5 - 2.6), 0.0, 1.0)
    depth_ao = 0.20 + 0.80 * (z_norm ** 1.15)

    gum_rgb = np.array([172.0 - 28.0 * d, 84.0 - 18.0 * d, 88.0 - 16.0 * d], dtype=np.float32)
    tongue_rgb = np.array([162.0 - 18.0 * d, 78.0 - 12.0 * d, 84.0 - 10.0 * d], dtype=np.float32)
    if eff_pal > 0.0:
        pw = min(0.55 * eff_pal, 0.65)
        pale_muc = np.array([214.0, 174.0, 174.0], dtype=np.float32)
        gum_rgb = gum_rgb * (1.0 - pw) + pale_muc * pw
        tongue_rgb = tongue_rgb * (1.0 - pw) + pale_muc * pw
    if eff_cya > 0.0:
        cw = min(0.62 * eff_cya, 0.72)
        cya_muc = np.array([92.0, 86.0, 152.0], dtype=np.float32)
        gum_rgb = gum_rgb * (1.0 - cw) + cya_muc * cw
        tongue_rgb = tongue_rgb * (1.0 - cw) + cya_muc * cw
    throat_rgb = np.array([34.0, 10.0, 14.0], dtype=np.float32)

    # Identify dorsal tongue region heuristically (lower central medial region behind lower incisors)
    is_tongue = (pts[:, 1] < -2.65) & (np.abs(pts[:, 0]) < 2.25) & (pts[:, 2] < 9.5)
    t_tongue = is_tongue.astype(np.float32)
    mid_sulcus = np.exp(-((pts[:, 0] / 0.25) ** 2)) * t_tongue * 0.22

    base = gum_rgb[None, :] * (1.0 - t_tongue[:, None]) + tongue_rgb[None, :] * t_tongue[:, None]
    base *= 1.0 - mid_sulcus[:, None]
    vert_rgb = throat_rgb[None, :] * (1.0 - depth_ao[:, None]) + base * depth_ao[:, None]

    img_arr = _rasterize_uv_rgb(sub.uv, sub.faces, vert_rgb, bg_rgb=(42.0, 14.0, 18.0), size=size, dilate_passes=6)
    # Add delicate micro-papillae variation
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 2.8, size=(size, size, 1)).astype(np.float32)
    img_arr = np.clip(img_arr + noise, 0.0, 255.0)
    im = Image.fromarray(img_arr.astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.45))
    _TEX_CACHE[key] = im
    return im
