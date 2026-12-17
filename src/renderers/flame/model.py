"""FLAME 2023 Open model, masks, canonical UV, and Loop subdivision loaders & schema mapping."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.renderers.flame.subdiv import LoopSubdivOperator
from src.schema.trait_schema import TraitSchema

logger = logging.getLogger(__name__)

_FLAME_CACHE: Dict[str, Dict[str, Any]] = {}
_MASK_CACHE: Dict[str, Dict[str, np.ndarray]] = {}
_UV_CACHE: Dict[str, Dict[str, np.ndarray]] = {}
_SUBDIV_CACHE: Dict[str, LoopSubdivOperator] = {}

MONK_PALETTE = {
    "monk_1": (246, 237, 228),
    "monk_2": (243, 231, 219),
    "monk_3": (244, 216, 186),
    "monk_4": (228, 184, 144),
    "monk_5": (198, 146, 104),
    "monk_6": (160, 114, 78),
    "monk_7": (128, 86, 58),
    "monk_8": (94, 62, 44),
    "monk_9": (64, 44, 34),
    "monk_10": (42, 32, 27),
}

AGE_DEFAULT_YEARS = {
    "infant": 0.8,
    "child": 7.0,
    "adolescent": 15.0,
    "adult": 35.0,
    "geriatric": 76.0,
}


def resolve_flame_path(model_path: Path) -> Optional[Path]:
    """Return existing FLAME pickle path, falling back to flame2023_Open.pkl."""
    if model_path.exists():
        return model_path
    alt_open = model_path.parent / "flame2023_Open.pkl"
    if alt_open.exists():
        return alt_open
    return None


def load_flame_model(flame_file: Path) -> Dict[str, Any]:
    """Load and cache FLAME 2023 Open arrays (template, faces, shape/pose/rig)."""
    cache_key = str(flame_file.resolve())
    cached = _FLAME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with open(flame_file, "rb") as f:
        raw_flame = pickle.load(f, encoding="latin1")

    v_template = np.asarray(raw_flame["v_template"], dtype=np.float64)
    neutral_scale = float(2.25 / max(float(np.ptp(v_template[:, 1])), 1e-6))
    parsed: Dict[str, Any] = {
        "v_template": v_template,
        "f": np.asarray(raw_flame["f"], dtype=np.int64),
        "shapedirs": np.asarray(raw_flame["shapedirs"], dtype=np.float64),
        "neutral_scale": neutral_scale,
    }
    for optional_key in ("J_regressor", "weights", "kintree_table", "posedirs", "J"):
        if optional_key in raw_flame:
            val = raw_flame[optional_key]
            if hasattr(val, "toarray"):
                parsed[optional_key] = np.asarray(val.toarray(), dtype=np.float64)
            elif optional_key == "kintree_table":
                parsed[optional_key] = np.asarray(val, dtype=np.int64)
            else:
                parsed[optional_key] = np.asarray(val, dtype=np.float64)
    _FLAME_CACHE[cache_key] = parsed
    return parsed


def load_flame_masks(flame_dir: Path) -> Dict[str, np.ndarray]:
    """Load and cache FLAME_masks.pkl vertex region indices."""
    masks_path = flame_dir / "FLAME_masks.pkl"
    if not masks_path.exists():
        return {}
    cache_key = str(masks_path.resolve())
    cached = _MASK_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        with open(masks_path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")
        parsed = {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}
        _MASK_CACHE[cache_key] = parsed
        return parsed
    except Exception as exc:
        logger.warning(f"Could not load FLAME_masks.pkl: {exc}")
        return {}


def load_flame_uv(flame_dir: Path) -> Optional[Dict[str, np.ndarray]]:
    """Load and cache canonical CC-BY-4.0 UV coordinates (vt, ft) from flame_uv.npz."""
    uv_path = flame_dir / "flame_uv.npz"
    if not uv_path.exists():
        return None
    cache_key = str(uv_path.resolve())
    cached = _UV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        with np.load(uv_path, allow_pickle=False) as data:
            parsed = {
                "vt": np.asarray(data["vt"], dtype=np.float64),
                "ft": np.asarray(data["ft"], dtype=np.int64),
            }
        _UV_CACHE[cache_key] = parsed
        return parsed
    except Exception as exc:
        logger.warning(f"Could not load flame_uv.npz: {exc}")
        return None


def load_loop_subdiv(flame_dir: Path) -> Optional[LoopSubdivOperator]:
    """Load and cache precomputed L1 sparse Loop subdivision operator."""
    subdiv_path = flame_dir / "loop_subdiv_L1.npz"
    if not subdiv_path.exists():
        return None
    cache_key = str(subdiv_path.resolve())
    cached = _SUBDIV_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        op = LoopSubdivOperator.load_npz(subdiv_path)
        _SUBDIV_CACHE[cache_key] = op
        return op
    except Exception as exc:
        logger.warning(f"Could not load loop_subdiv_L1.npz: {exc}")
        return None


def resolve_age_years(schema: TraitSchema) -> float:
    try:
        v = getattr(schema, "age_years", None)
        if v is not None:
            return float(np.clip(float(v), 0.0, 100.0))
    except Exception:
        pass
    return float(AGE_DEFAULT_YEARS.get(schema.age.value, 35.0))


def maturity_factor(age_years: float) -> float:
    """Anatomical sexual-dimorphism maturity 0..1 (babies show almost no adult bone traits)."""
    anchors = [
        (0.0, 0.05), (1.0, 0.08), (2.0, 0.12), (6.0, 0.25),
        (10.0, 0.42), (12.0, 0.55), (15.0, 0.75), (18.0, 0.95),
        (25.0, 1.0), (60.0, 1.0), (75.0, 0.90), (90.0, 0.80),
    ]
    a = float(age_years)
    if a <= anchors[0][0]:
        return anchors[0][1]
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if a <= x1:
            t = (a - x0) / max(x1 - x0, 1e-6)
            return float(y0 + t * (y1 - y0))
    return anchors[-1][1]


def geriatric_factor(age_years: float, age_label: str) -> float:
    """Structural-aging strength: 0 below ~45y, ramps to ~1 at 75y, up to ~1.4 at 90y."""
    if age_label == "geriatric" and age_years < 50.0:
        base = 1.0
    else:
        a = float(age_years)
        if a < 45.0:
            base = 0.0
        elif a < 60.0:
            base = (a - 45.0) / 15.0 * 0.45
        elif a < 75.0:
            base = 0.45 + (a - 60.0) / 15.0 * 0.55
        else:
            base = 1.0 + min((a - 75.0) / 15.0, 1.0) * 0.4
        if age_label == "geriatric":
            base = max(base, 1.0)
    return float(base)


def iris_radius_factor(age_label: str, age_years: float) -> float:
    """Neotenous eyes: infants read clearly larger relative to the eye opening."""
    table = {"infant": 0.54, "child": 0.49, "adolescent": 0.46, "adult": 0.44, "geriatric": 0.42}
    base = table.get(age_label, 0.44)
    if age_years < 2.0:
        base = 0.54
    elif age_years < 6.0:
        base = 0.51
    return float(base)


def map_schema_to_parameters(schema: TraitSchema) -> Dict[str, Any]:
    """Translate clinical traits deterministically into geometry and material values."""
    base_albedo = MONK_PALETTE.get(schema.skin_tone.value, (214, 163, 124))

    overrides = dict(getattr(schema, "parametric_overrides", None) or {})
    sign_gains: Dict[str, float] = dict(overrides.get("sign_gains") or {})
    skin_tone_shift = float(np.clip(float(overrides.get("skin_tone_shift", 0.0)), -3.0, 3.0))
    aging_boost = float(np.clip(float(overrides.get("aging_boost", 1.0)), 0.5, 2.0))
    dimorphism_boost = float(np.clip(float(overrides.get("dimorphism_boost", 1.0)), 0.5, 2.0))

    if skin_tone_shift != 0.0:
        base_albedo = tuple(
            int(np.clip(c - skin_tone_shift * 14.0, 0, 255)) for c in base_albedo
        )

    def _gain(sign_id: str) -> float:
        try:
            return float(np.clip(float(sign_gains.get(sign_id, 1.0)), 0.2, 2.5))
        except Exception:
            return 1.0

    material_tints = {
        "sclera_tint_yellow": 0.0,
        "skin_tint_yellow": 0.0,
        "lips_pallor_level": 0.0,
        "lips_cyanosis_level": 0.0,
        "cheeks_flush_red": 0.0,
        "diaphoresis_level": 0.0,
        "rhinorrhea_level": 0.0,
        "glassy_eyes_level": 0.0,
        "epiphora_left": 0.0,
        "epiphora_right": 0.0,
    }

    blendshape_weights = {
        "ptosis_left": 0.0,
        "ptosis_right": 0.0,
        "facial_droop_left": 0.0,
        "facial_droop_right": 0.0,
        "periorbital_edema": 0.0,
    }

    for s in schema.signs:
        base_intensity = 0.35 if s.severity.value == "mild" else (0.65 if s.severity.value == "moderate" else 0.95)
        intensity = float(np.clip(base_intensity * _gain(s.sign), 0.0, 1.5))

        if s.sign == "jaundice":
            material_tints["sclera_tint_yellow"] = max(material_tints["sclera_tint_yellow"], intensity)
            material_tints["skin_tint_yellow"] = max(material_tints["skin_tint_yellow"], intensity * 0.65)
        elif s.sign == "pallor":
            material_tints["lips_pallor_level"] = max(material_tints["lips_pallor_level"], intensity)
        elif s.sign == "cyanosis":
            material_tints["lips_cyanosis_level"] = max(material_tints["lips_cyanosis_level"], intensity)
        elif s.sign == "flushing":
            material_tints["cheeks_flush_red"] = max(material_tints["cheeks_flush_red"], intensity)
        elif s.sign == "diaphoresis":
            material_tints["diaphoresis_level"] = max(material_tints["diaphoresis_level"], intensity)
        elif s.sign == "rhinorrhea":
            material_tints["rhinorrhea_level"] = max(material_tints["rhinorrhea_level"], intensity)
        elif s.sign == "glassy_eyes":
            material_tints["glassy_eyes_level"] = max(material_tints["glassy_eyes_level"], intensity)
        elif s.sign == "epiphora":
            if s.laterality and s.laterality.value == "left":
                material_tints["epiphora_left"] = intensity
            elif s.laterality and s.laterality.value == "right":
                material_tints["epiphora_right"] = intensity
            else:
                material_tints["epiphora_left"] = intensity
                material_tints["epiphora_right"] = intensity
        elif s.sign == "ptosis":
            if s.laterality and s.laterality.value == "left":
                blendshape_weights["ptosis_left"] = intensity
            elif s.laterality and s.laterality.value == "right":
                blendshape_weights["ptosis_right"] = intensity
            else:
                blendshape_weights["ptosis_left"] = intensity
                blendshape_weights["ptosis_right"] = intensity
        elif s.sign == "facial_droop":
            if s.laterality and s.laterality.value == "left":
                blendshape_weights["facial_droop_left"] = intensity
            elif s.laterality and s.laterality.value == "right":
                blendshape_weights["facial_droop_right"] = intensity
            else:
                blendshape_weights["facial_droop_left"] = intensity
                blendshape_weights["facial_droop_right"] = intensity
        elif s.sign == "periorbital_edema":
            blendshape_weights["periorbital_edema"] = intensity

    age_years = resolve_age_years(schema)

    supported_custom_categories = {"swelling", "scar", "bleeding", "bruise", "rash"}
    custom_3d_effects: List[Dict[str, Any]] = []
    unsupported_custom_cues: List[Dict[str, Any]] = []
    for cue in getattr(schema, "custom_cues", []) or []:
        cat = (cue.category or "other").strip().lower()
        base_int = 0.45 if cue.severity.value == "mild" else (0.78 if cue.severity.value == "moderate" else 1.12)
        eff_int = float(np.clip(base_int * _gain(cue.id), 0.15, 1.8))
        entry = {
            "id": cue.id,
            "description": cue.description,
            "category": cat,
            "region": (cue.region or "face").strip().lower(),
            "laterality": cue.laterality.value if cue.laterality else None,
            "orientation": cue.orientation,
            "intensity": eff_int,
        }
        if cat in supported_custom_categories:
            custom_3d_effects.append(entry)
        else:
            unsupported_custom_cues.append(entry)

    return {
        "base_albedo_rgb": base_albedo,
        "material_tints": material_tints,
        "blendshape_weights": blendshape_weights,
        "custom_3d_effects": custom_3d_effects,
        "unsupported_custom_cues": unsupported_custom_cues,
        "shape_identity_dim": 100,
        "expression_dim": 50,
        "demographic": {"sex": schema.sex.value, "age": schema.age.value},
        "age_years": age_years,
        "aging_boost": aging_boost,
        "dimorphism_boost": dimorphism_boost,
        "skin_tone_shift": skin_tone_shift,
        "sign_gains": sign_gains,
    }
