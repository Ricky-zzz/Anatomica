"""Anatomica Plan 2 (Phase 2) — Natural human demographics, Light-Stage identity curation, and age/BMI sculpts for ICT-FaceKit.

All deformations run deterministically in ICT-FaceKit canonical centimeter space (26,719 vertices)
while preserving spherical eyeball geometry, seamless M_Face/M_BackHead borders, and native
FACS expression compatibility (jawOpen, mouthSmile, eyeBlink).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.renderers.flame.model import AGE_DEFAULT_YEARS, resolve_age_years
from src.renderers.ict.model import ICTModel, load_ict_model
from src.schema.trait_schema import AgeGroup, Sex, TraitSchema

# Midline smooth lateral ramp width in canonical cm (prevents sharp X=0 creases)
_MIDLINE_TANH_CM = 0.75

# Six continuous life-stage age anchors (years):
# infant (0.8), child (7.0), teen (15.5), young adult (28.0), middle-aged (50.0), elderly (76.0).
_ICT_AGE_ANCHORS: Tuple[float, ...] = (0.8, 7.0, 15.5, 28.0, 50.0, 76.0)

# Curated symmetric Light-Stage PCA weights (derived from automated geometric analysis
# + visual verification of USC-ICT/ICT-FaceKit symmetric modes; strictly excludes
# antisymmetric modes like id09, id20, id25, id28).
#
# Mode semantics verified on ICT-FaceKit neutral:
#   id00 (+): gracile/smaller skull & delicate proportions | (-): larger broader male skull
#   id01 (+): softer brow, fuller cheeks, gentler bridge   | (-): angular cheeks, higher bridge
#   id02 (-): youthful fuller lips, dainty nose/jaw        | (+): mature gravity, thinner lips, stronger brow/chin
#   id03 (-): slender neck & tapered lower jaw             | (+): stout muscular neck & heavy jaw (high BMI)
#   id04 (-): smooth feminine supraorbital & soft chin     | (+): prominent male brow ridge & square chin
#   id05 (+): V-taper heart-shaped feminine chin/jaw       | (-): broad square masculine gonial angle
#   id06 (-): fuller rounder buccal/malar soft tissue      | (+): leaner gaunt cheeks & narrower face
#   id07 (+): higher cheekbones, fuller lips, gentle chin  | (-): longer chin, narrower midface
#   id08 (-): softer chin, fuller lips                     | (+): square jaw, prominent chin
#   id10 (-): shorter pediatric lower face, rounder cheeks | (+): longer adult/elderly lower face
#   id12 (+): softer lower nasal bridge, fuller lips       | (-): narrower projecting nose
#   id13 (+): East/SE Asian high cheekbones & soft bridge  | (-): narrow midface, high bridge
#   id14 (+): higher sharper nasal bridge, leaner buccal   | (-): shorter fuller lower face
#   id16 (-): slightly wider nasal alae & fuller lips      | (+): narrower alae & flatter cheeks
#   id17 (+): delicate tapered female jaw, fuller lips     | (-): heavier lower jaw
_FEMALE_IDENTITY_ANCHORS: Tuple[Dict[int, float], ...] = (
    # 0.8 yrs — Infant (pediatric allometry layered on top in apply_pediatric_sculpt)
    {0: 1.55, 1: 0.75, 2: -1.15, 3: -0.95, 4: -1.05, 5: 0.65, 6: -1.05, 7: 0.60, 10: -0.95},
    # 7.0 yrs — Child
    {0: 1.40, 1: 0.55, 2: -1.10, 3: -0.90, 4: -0.95, 5: 0.75, 6: -0.55, 7: 0.55, 10: -0.65, 17: 0.40},
    # 15.5 yrs — Teenage Girl (clearly youthful, soft cheeks, smooth brow, full lips, slender neck)
    {0: 1.30, 1: 0.45, 2: -1.15, 3: -0.90, 4: -0.90, 5: 0.85, 6: -0.35, 7: 0.55, 10: -0.30, 17: 0.55},
    # 28.0 yrs — Young Adult Female (refined sculpted cheekbones, poised feminine jawline, natural lips)
    {0: 0.80, 1: 0.05, 2: -0.65, 3: -0.75, 4: -0.80, 5: 0.85, 6: 0.25, 7: 0.55, 17: 0.50},
    # 50.0 yrs — Middle-Aged Female (subtle facial maturation, slight midface/lower-face weight)
    {0: 0.55, 1: 0.10, 2: 0.25, 3: -0.45, 4: -0.60, 5: 0.55, 6: 0.25, 7: 0.30, 10: 0.25, 17: 0.25},
    # 76.0 yrs — Elderly Female (mature structural thinning + Light-Stage aging mode id02+)
    {0: 0.45, 1: -0.05, 2: 1.10, 3: -0.55, 4: -0.45, 5: 0.45, 6: 0.70, 7: 0.05, 10: 0.55},
)

_MALE_IDENTITY_ANCHORS: Tuple[Dict[int, float], ...] = (
    # 0.8 yrs — Infant (minimal pre-pubertal dimorphism)
    {0: 1.50, 1: 0.75, 2: -1.10, 3: -0.90, 4: -1.00, 5: 0.60, 6: -1.05, 7: 0.55, 10: -0.95},
    # 7.0 yrs — Child (subtle pre-pubertal boy chin/jaw structure)
    {0: 1.25, 1: 0.50, 2: -0.95, 3: -0.70, 4: -0.65, 5: 0.45, 6: -0.50, 7: 0.40, 10: -0.55},
    # 15.5 yrs — Teenage Boy (emergent brow/jaw definition, youthful cheeks, medium-lean neck)
    {0: -0.15, 1: 0.10, 2: -0.35, 3: -0.05, 4: 0.45, 5: -0.35, 6: 0.15, 7: 0.15, 8: 0.30},
    # 28.0 yrs — Young Adult Male (unmistakably masculine brow, square jaw, strong chin, sturdy neck)
    {0: -0.85, 1: -0.25, 2: 0.20, 3: 0.55, 4: 1.15, 5: -0.90, 6: 0.10, 8: 0.75, 10: 0.25},
    # 50.0 yrs — Middle-Aged Male (heavier mature jawline, deeper brow, slightly broader build)
    {0: -0.95, 1: -0.20, 2: 0.90, 3: 0.70, 4: 1.20, 5: -0.95, 6: 0.15, 8: 0.75, 10: 0.45},
    # 76.0 yrs — Elderly Male (mature cranium, stronger aging id02+, gaunt buccal hollowing id06+)
    {0: -0.90, 1: -0.30, 2: 1.55, 3: 0.35, 4: 1.20, 5: -0.80, 6: 0.75, 8: 0.65, 10: 0.65},
)

# Subtle, respectful ethnic craniofacial variation offsets (strictly symmetric modes, no stereotyping)
ETHNICITY_IDENTITY_BASES: Dict[str, Dict[int, float]] = {
    "neutral": {},
    "southeast_east_asian": {
        1: 0.55,
        6: -0.20,
        7: 0.25,
        12: 0.25,
        13: 0.85,
        14: -0.35,
    },
    "caucasian": {
        1: -0.45,
        2: 0.20,
        6: 0.25,
        13: -0.45,
        14: 0.65,
        16: 0.35,
    },
    "african": {
        1: 0.25,
        2: -0.45,
        7: 0.40,
        12: 0.65,
        13: 0.35,
        16: -0.70,
    },
    "hispanic_south_asian": {
        1: 0.25,
        2: -0.20,
        6: -0.15,
        7: 0.30,
        12: 0.20,
        14: 0.20,
    },
}

# Continuous BMI / soft-tissue fullness Light-Stage PCA basis (scaled by bmi_offset in [-1, +1])
BMI_IDENTITY_BASIS: Dict[int, float] = {
    1: 0.35,
    3: 0.95,
    6: -0.95,
    11: 0.40,
}

# Canonical prompt keyword cues for optional ethnicity & BMI parsing
_ETHNICITY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "southeast_east_asian",
        re.compile(
            r"\b(filipin[oa]|pinoy|pinay|asian|east asian|southeast asian|chinese|japanese|korean|vietnamese|thai|indonesian|malay|cambodian|burmese|taiwanese|singaporean)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "african",
        re.compile(
            r"\b(african|black|afro|nigerian|kenyan|ethiopian|ghanaian|somali|caribbean|jamaican)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hispanic_south_asian",
        re.compile(
            r"\b(hispanic|latin[oa]x?|mexican|colombian|puerto rican|brazilian|indian|south asian|pakistani|bangladeshi|sri lankan|nepali|middle eastern|arab)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "caucasian",
        re.compile(
            r"\b(caucasian|european|white|nordic|irish|scottish|german|french|italian|polish|russian|british)\b",
            re.IGNORECASE,
        ),
    ),
)

_BMI_LOW_PATTERN = re.compile(
    r"\b(underweight|cachectic|emaciated|gaunt|skeletal|very thin|malnourished|frail|slender|lean|thin)\b",
    re.IGNORECASE,
)
_BMI_HIGH_PATTERN = re.compile(
    r"\b(obese|morbidly obese|overweight|heavy|chubby|plump|stocky|full[- ]figured|heavyset)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DemographicSculptResult:
    """Deformed canonical ICT-FaceKit vertices and diagnostic metadata."""

    verts_cm: np.ndarray                 # (26719, 3) float32 canonical positions in cm
    identity_weights: np.ndarray         # (100,) float32 applied PCA weights
    expression_offsets: Dict[str, float] # subtle resting FACS offsets (e.g. eyeWide for infant, mild brow/lid age)
    age_years: float
    sex: str
    ethnicity: str
    bmi_offset: float                    # [-1.0 underweight .. 0.0 healthy .. +1.0 high BMI]
    pediatric_strength: float            # [0.0 .. 1.0]
    geriatric_strength: float            # [0.0 .. 1.2]
    iris_scale_factor: float             # relative apparent iris-to-sclera proportion (1.18 infant -> 0.96 elderly)
    ocular_scale_factor: float           # uniform isotropic ocular scale applied around eye sphere pivots


def analyze_identity_modes(model: Optional[ICTModel] = None) -> Dict[str, Any]:
    """Automated geometric & symmetry audit of all 100 Light-Stage identity000-099 modes.

    Measures each mode's sensitivity on jaw width/taper, supraorbital prominence,
    cheekbone breadth & projection, nasal bridge height & alar width, lip fullness,
    facial length, neck thickness, buccal width, and bilateral L/R symmetry.
    """
    ict = model if model is not None else load_ict_model()
    v0 = ict.v_neutral.astype(np.float64)
    lm = ict.masks["landmarks_68"]
    lc_idx = ict.masks["left_cheek"]
    rc_idx = ict.masks["right_cheek"]
    neck_idx = ict.masks["neck"]
    deltas = ict.identity_deltas.astype(np.float64)

    def _measure(v: np.ndarray) -> Dict[str, float]:
        pts = v[lm]
        gonial_w = float(abs(pts[12, 0] - pts[4, 0]))
        bizygo_w = float(abs(pts[15, 0] - pts[1, 0]))
        eye_z = float(pts[36:48, 2].mean())
        l_ch = v[lc_idx]
        r_ch = v[rc_idx]
        mid_neck = v[neck_idx]
        mid_neck = mid_neck[(mid_neck[:, 1] > -12.5) & (mid_neck[:, 1] < -8.5)]
        return {
            "jaw_width_cm": gonial_w,
            "jaw_taper": gonial_w / max(bizygo_w, 1e-6),
            "supraorbital_prominence_cm": float(pts[17:27, 2].mean() - eye_z),
            "cheekbone_breadth_cm": float(np.percentile(l_ch[:, 0], 90) - np.percentile(r_ch[:, 0], 10)),
            "cheekbone_projection_cm": float(
                0.5 * (np.percentile(l_ch[:, 2], 85) + np.percentile(r_ch[:, 2], 85)) - eye_z
            ),
            "nasal_bridge_height_cm": float(pts[27:31, 2].mean() - eye_z),
            "nasal_alar_width_cm": float(abs(pts[35, 0] - pts[31, 0])),
            "lip_fullness_cm": float(pts[51, 1] - pts[57, 1]),
            "facial_length_cm": float(pts[27, 1] - pts[8, 1]),
            "neck_width_cm": float(np.percentile(mid_neck[:, 0], 95) - np.percentile(mid_neck[:, 0], 5)),
        }

    neutral_metrics = _measure(v0)
    metric_keys = list(neutral_metrics.keys())
    per_mode: List[Dict[str, Any]] = []
    symmetric_ids: List[int] = []
    antisymmetric_ids: List[int] = []

    for i in range(len(ict.identity_names)):
        d = deltas[i]
        asym_score = float(
            abs(d[lc_idx, 1].mean() - d[rc_idx, 1].mean())
            + abs(d[lc_idx, 2].mean() - d[rc_idx, 2].mean())
            + abs(d[lc_idx, 0].mean() + d[rc_idx, 0].mean())
        )
        is_sym = asym_score < 0.005
        if is_sym:
            symmetric_ids.append(i)
        else:
            antisymmetric_ids.append(i)

        m_plus = _measure(v0 + d)
        m_minus = _measure(v0 - d)
        sens = {k: round(0.5 * (m_plus[k] - m_minus[k]), 5) for k in metric_keys}
        per_mode.append(
            {
                "index": i,
                "name": ict.identity_names[i],
                "singular_norm": float(ict.identity_singular_norms[i]),
                "asymmetry_score": round(asym_score, 5),
                "is_symmetric": is_sym,
                "sensitivity": sens,
            }
        )

    return {
        "neutral_metrics": neutral_metrics,
        "symmetric_mode_indices": symmetric_ids,
        "antisymmetric_mode_indices": antisymmetric_ids,
        "modes": per_mode,
    }


def _interp_identity_anchors(
    anchors: Tuple[Dict[int, float], ...],
    age_years: float,
    n_modes: int = 100,
) -> np.ndarray:
    vec = np.zeros(n_modes, dtype=np.float32)
    a = float(age_years)
    if a <= _ICT_AGE_ANCHORS[0]:
        for k, w in anchors[0].items():
            if k < n_modes:
                vec[k] = float(w)
        return vec
    if a >= _ICT_AGE_ANCHORS[-1]:
        for k, w in anchors[-1].items():
            if k < n_modes:
                vec[k] = float(w)
        return vec

    for i in range(len(_ICT_AGE_ANCHORS) - 1):
        a0, a1 = _ICT_AGE_ANCHORS[i], _ICT_AGE_ANCHORS[i + 1]
        if a <= a1:
            t = (a - a0) / max(a1 - a0, 1e-6)
            for k in set(anchors[i].keys()) | set(anchors[i + 1].keys()):
                if k < n_modes:
                    vec[k] = float((1.0 - t) * anchors[i].get(k, 0.0) + t * anchors[i + 1].get(k, 0.0))
            return vec
    return vec


def pediatric_strength_for_age(age_years: float, age_label: str) -> float:
    """Continuous pediatric allometry strength: 1.00 infant -> 0.50 child -> 0.08 teen -> 0.0 adult."""
    eff = float(age_years)
    if age_label == "infant":
        eff = min(eff, 1.2)
    elif age_label == "child" and eff > 12.0:
        eff = 7.0
    elif age_label == "adolescent" and eff > 18.5:
        eff = 15.5

    anchors = ((0.8, 1.00), (2.0, 0.85), (7.0, 0.48), (11.5, 0.22), (15.5, 0.06), (19.0, 0.0))
    if eff <= anchors[0][0]:
        return float(anchors[0][1])
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if eff <= x1:
            t = (eff - x0) / max(x1 - x0, 1e-6)
            return float(y0 + t * (y1 - y0))
    return 0.0


def geriatric_strength_for_age(age_years: float, age_label: str) -> float:
    """Continuous structural aging descent strength: 0.0 <=36 yrs -> 0.28 at 50 -> 0.72 at 68 -> 1.05 at 82+."""
    eff = float(age_years)
    if age_label == "geriatric":
        eff = max(eff, 68.0)

    anchors = ((36.0, 0.0), (45.0, 0.16), (52.0, 0.30), (65.0, 0.65), (76.0, 0.95), (86.0, 1.12))
    if eff <= anchors[0][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if eff <= x1:
            t = (eff - x0) / max(x1 - x0, 1e-6)
            return float(y0 + t * (y1 - y0))
    return float(anchors[-1][1])


def iris_proportion_for_age(age_years: float, age_label: str) -> float:
    """Apparent iris-to-sclera proportion multiplier (infants/children have larger relative irises)."""
    p = pediatric_strength_for_age(age_years, age_label)
    g = geriatric_strength_for_age(age_years, age_label)
    return float(np.clip(1.0 + 0.18 * p - 0.04 * min(g, 1.0), 0.94, 1.20))


def resolve_ict_age_years(schema: TraitSchema) -> float:
    """Resolve effective numeric age in years from TraitSchema."""
    if schema.age_years is not None:
        return float(np.clip(float(schema.age_years), 0.0, 100.0))
    return float(AGE_DEFAULT_YEARS.get(schema.age.value, resolve_age_years(schema)))


def infer_ethnicity_from_schema(schema: TraitSchema) -> str:
    """Resolve subtle ethnic structural basis key from parametric_overrides or raw_input."""
    overrides = schema.parametric_overrides or {}
    explicit = overrides.get("ethnicity")
    if isinstance(explicit, str):
        key = explicit.strip().lower().replace("-", "_").replace(" ", "_")
        if key in ETHNICITY_IDENTITY_BASES:
            return key
        aliases = {
            "asian": "southeast_east_asian",
            "east_asian": "southeast_east_asian",
            "southeast_asian": "southeast_east_asian",
            "filipino": "southeast_east_asian",
            "white": "caucasian",
            "european": "caucasian",
            "black": "african",
            "hispanic": "hispanic_south_asian",
            "latino": "hispanic_south_asian",
            "south_asian": "hispanic_south_asian",
            "indian": "hispanic_south_asian",
        }
        if key in aliases:
            return aliases[key]

    raw = schema.raw_input or ""
    if raw:
        for eth_key, pat in _ETHNICITY_PATTERNS:
            if pat.search(raw):
                return eth_key
    return "neutral"


def infer_bmi_from_schema(schema: TraitSchema) -> float:
    """Resolve continuous BMI / soft-tissue fullness offset in [-1.0, +1.0] (0.0 = healthy)."""
    overrides = schema.parametric_overrides or {}
    for k in ("bmi_offset", "bmi", "body_habitus"):
        val = overrides.get(k)
        if isinstance(val, (int, float)):
            # Accept either [-1, 1] offset or raw BMI [14..42]
            fv = float(val)
            if abs(fv) <= 1.5:
                return float(np.clip(fv, -1.0, 1.0))
            return float(np.clip((fv - 22.5) / 11.0, -1.0, 1.0))
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("underweight", "thin", "lean", "gaunt", "cachectic"):
                return -0.80
            if low in ("overweight", "full", "plump", "chubby"):
                return 0.60
            if low in ("obese", "heavy", "heavyset"):
                return 0.95
            if low in ("healthy", "normal", "average"):
                return 0.0

    raw = schema.raw_input or ""
    if raw:
        if _BMI_LOW_PATTERN.search(raw):
            return -0.75
        if _BMI_HIGH_PATTERN.search(raw):
            return 0.80
    return 0.0


def build_identity_weights(
    age_years: float,
    age_label: str,
    sex: str,
    ethnicity: str = "neutral",
    bmi_offset: float = 0.0,
    dimorphism_boost: float = 1.0,
    n_modes: int = 100,
) -> np.ndarray:
    """Combine curated Sex×Age, Ethnicity, and BMI symmetric Light-Stage PCA weights."""
    eff_age = float(age_years)
    if age_label == "geriatric" and eff_age < 65.0:
        eff_age = 76.0
    elif age_label == "infant" and eff_age > 2.0:
        eff_age = 0.8

    female_w = _interp_identity_anchors(_FEMALE_IDENTITY_ANCHORS, eff_age, n_modes=n_modes)
    male_w = _interp_identity_anchors(_MALE_IDENTITY_ANCHORS, eff_age, n_modes=n_modes)
    neutral_w = 0.5 * (female_w + male_w)

    if sex == "female":
        target_w = female_w
    elif sex == "male":
        target_w = male_w
    else:
        target_w = neutral_w

    sex_scale = float(np.clip(dimorphism_boost, 0.5, 1.45))
    weights = neutral_w + (target_w - neutral_w) * sex_scale

    # Layer subtle ethnic structural variation (attenuated slightly for infants)
    ped = pediatric_strength_for_age(eff_age, age_label)
    eth_gain = float(1.0 - 0.45 * ped)
    for k, w in ETHNICITY_IDENTITY_BASES.get(ethnicity, {}).items():
        if k < n_modes:
            weights[k] += float(w) * eth_gain

    # Layer continuous BMI / soft-tissue fullness
    bmi = float(np.clip(bmi_offset, -1.0, 1.0))
    if abs(bmi) > 1e-4:
        for k, w in BMI_IDENTITY_BASIS.items():
            if k < n_modes:
                weights[k] += float(w) * bmi

    # Safety clamp so combined PCA stays cleanly inside human manifold
    return np.clip(weights, -2.5, 2.5).astype(np.float32)


def _ocular_vertex_clusters(model: ICTModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical vertex index sets for left ocular unit, right ocular unit, and their union."""
    left_parts = [
        model.submeshes["M_ScleraLeft"].orig_v,
        model.submeshes["M_IrisLeft"].orig_v,
    ]
    right_parts = [
        model.submeshes["M_ScleraRight"].orig_v,
        model.submeshes["M_IrisRight"].orig_v,
    ]
    # Include eyelid-attached ocular submeshes split by X >= 0 (left) vs X < 0 (right)
    v0 = model.v_neutral
    for m_name in ("M_LacrimalFluid", "M_EyeBlend", "M_EyeOcclusion", "M_EyeLashes"):
        ov = np.unique(model.submeshes[m_name].orig_v)
        left_parts.append(ov[v0[ov, 0] >= 0.0])
        right_parts.append(ov[v0[ov, 0] < 0.0])

    left_all = np.unique(np.concatenate(left_parts)).astype(np.int32)
    right_all = np.unique(np.concatenate(right_parts)).astype(np.int32)
    both = np.unique(np.concatenate([left_all, right_all])).astype(np.int32)
    return left_all, right_all, both


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-smooth Hermite ramp supporting both increasing (edge0 < edge1) and decreasing (edge0 > edge1) transitions."""
    span = float(edge1) - float(edge0)
    if abs(span) < 1e-8:
        return np.zeros_like(x, dtype=np.float64)
    t = np.clip((np.asarray(x, dtype=np.float64) - float(edge0)) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_pediatric_sculpt(
    verts_cm: np.ndarray,
    model: ICTModel,
    age_years: float,
    age_label: str,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    """Apply smooth pediatric craniofacial allometry for Infant (0-2 yrs) and Child (3-11 yrs).

    Key geometric invariants:
      - Zero discontinuity anywhere on skin, eye sockets, or neck.
      - Eye orbit (eyeball + lashes + occlusion + lacrimal + inner eyelid rim within r <= 1.85 cm)
        transforms via a flat-top isotropic scale (`orb_w == 1.0`) so sclera/iris stay 100% spherical
        and eyelid margins follow the eyeball with zero pop-out or dark socket gaps.
      - Lower-face compression & jaw/mouth narrowing apply uniformly across M_Face, M_BackHead,
        M_Teeth, and M_GumsTongue so oral topology stays watertight and clip-free.
    """
    s = pediatric_strength_for_age(age_years, age_label)
    if s <= 0.005:
        return verts_cm, {}, 1.0

    v = verts_cm.astype(np.float64, copy=True)
    left_oc, right_oc, both_oc = _ocular_vertex_clusters(model)

    # Measure exact current eyeball sphere centers BEFORE warping
    eye_l_c = v[model.masks["left_eyeball"]].mean(axis=0)
    eye_r_c = v[model.masks["right_eyeball"]].mean(axis=0)
    eye_y = float(0.5 * (eye_l_c[1] + eye_r_c[1]))  # ~3.5-3.6 cm

    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    lat = np.tanh(x / _MIDLINE_TANH_CM)

    # Build a single smooth eye-protection weight (0 inside eye sockets/eyelids, 1 outside)
    # so macro cranium/cheek warps NEVER shear the spherical eyeball or eyelid aperture
    d_eye_l = np.linalg.norm(v - eye_l_c, axis=1)
    d_eye_r = np.linalg.norm(v - eye_r_c, axis=1)
    d_eye_min = np.minimum(d_eye_l, d_eye_r)
    eye_free = _smoothstep(1.90, 3.35, d_eye_min)
    eye_free[both_oc] = 0.0

    dx = np.zeros_like(x)
    dy = np.zeros_like(y)
    dz = np.zeros_like(z)

    # 1. Rounder, fuller pediatric neurocranium dome above brow line (broad & rounded, NOT tall/conical)
    cran_w = _smoothstep(eye_y + 1.1, eye_y + 7.2, y)
    # Broaden neurocranium laterally & front-to-back more than vertically so baby skull is round
    dx += s * 0.135 * x * cran_w
    dy += s * 0.55 * cran_w
    # Soft rounded frontal forehead bossing (smooth vertical dome peaking around y=8.5 cm)
    forehead_boss = (
        np.exp(-((x / 5.2) ** 2 + ((y - 8.4) / 3.4) ** 2))
        * _smoothstep(3.0, 8.8, z)
    )
    dz += s * 0.78 * forehead_boss + s * 0.55 * cran_w * _smoothstep(2.0, -7.0, z)

    # 2. Softer supraorbital brow ridge (infants/children lack bony adult brow bossing)
    brow_ridge = (
        np.exp(-(((np.abs(x) - 2.6) / 2.2) ** 2 + ((y - (eye_y + 2.0)) / 1.1) ** 2))
        * _smoothstep(7.2, 9.6, z)
        * eye_free
    )
    dz -= s * 0.24 * brow_ridge

    # 3. Continuous lower-face vertical shortening (monotonically moves lower face + chin + neck UP
    #    toward the eye line so eyes sit lower in overall head height, with ZERO neck step!)
    #    Uses a smooth C1 integral of compression factor below y = eye_y - 1.5 cm:
    #    dy = +k * smooth_ramp(eye_y - 1.5 - y), saturating smoothly into the neck below chin!
    below_mid = np.maximum((eye_y - 1.5) - y, 0.0)
    # Smoothly compress face between y = +2.0 and y = -7.8 (menton), then carry constant upward shift down the neck!
    comp_face = 9.5 * (1.0 - np.exp(-below_mid / 9.5))
    dy += s * 0.165 * comp_face  # ~0 at eyes, +0.95 cm at mouth, +1.25 cm at chin, smooth +1.45 cm along neck

    # Soft mandibular / jaw taper inward (keeps chin dainty & round rather than long/square)
    jaw_taper_w = _smoothstep(0.6, -6.4, y) * _smoothstep(-1.5, 4.5, z)
    dx -= s * 0.075 * x * jaw_taper_w

    # Gentle chin softening & mild retraction (harmonious orthognathic baby profile)
    chin_w = np.exp(-((x / 2.7) ** 2 + ((y + 6.4) / 2.1) ** 2)) * _smoothstep(5.5, 9.5, z)
    dz -= s * 0.28 * chin_w
    dy += s * 0.26 * chin_w

    # 4. Soft, naturally rounded pediatric buccal fat pads (wrapping gently into lower cheeks)
    buccal = (
        np.exp(-(((np.abs(x) - 3.7) / 2.45) ** 2 + ((y + 2.35) / 2.45) ** 2))
        * _smoothstep(2.6, 7.6, z)
        * eye_free
    )
    dx += s * 0.48 * buccal * lat
    dz += s * 0.42 * buccal

    # 5. Petite, delicate pediatric button nose (gentle narrowing of alae + mild bridge/tip softening)
    nose_tip_w = np.exp(-((x / 1.65) ** 2 + ((y + 0.55) / 1.30) ** 2)) * _smoothstep(9.5, 11.8, z) * eye_free
    nose_bridge_w = np.exp(-((x / 1.25) ** 2 + ((y - 1.75) / 1.45) ** 2)) * _smoothstep(9.2, 11.4, z) * eye_free
    nose_ala_w = np.exp(-((x / 2.10) ** 2 + ((y + 0.70) / 1.25) ** 2)) * _smoothstep(9.2, 11.6, z) * eye_free
    dy += s * 0.16 * nose_tip_w
    dz -= s * 0.30 * nose_tip_w + s * 0.32 * nose_bridge_w
    dx -= s * 0.15 * x * nose_ala_w

    # 6. Dainty rosebud pediatric mouth width & gentle profile retraction (matches soft nose/chin)
    mouth_env = np.exp(-((x / 3.4) ** 2 + ((y + 3.25) / 1.85) ** 2)) * _smoothstep(5.5, 9.6, z)
    dx -= s * 0.14 * x * mouth_env
    dz -= s * 0.24 * mouth_env

    # 7. Soft, short pediatric neck & gentle baby submental roundness (avoid overly thin/hollow neck)
    neck_w = _smoothstep(-6.8, -13.5, y)
    dx -= s * 0.08 * x * neck_w
    dz -= s * 0.04 * (z - 1.8) * neck_w
    baby_submental = np.exp(-((x / 3.6) ** 2 + ((y + 7.4) / 1.7) ** 2)) * _smoothstep(4.0, 8.2, z)
    dz += s * 0.24 * baby_submental
    dy -= s * 0.12 * baby_submental

    # Apply smooth macro warp uniformly to all non-ocular vertices (skin, backhead, oral pouch, teeth, gums)
    # Note: eye_free ensures vertices near eye centers aren't sheared, while the vertical compression
    # `comp_face` is 0.0 at eye level anyway!
    non_oc_mask = np.ones(len(v), dtype=bool)
    non_oc_mask[both_oc] = False
    v[non_oc_mask, 0] += dx[non_oc_mask]
    v[non_oc_mask, 1] += dy[non_oc_mask]
    v[non_oc_mask, 2] += dz[non_oc_mask]

    # 8. Flat-top isotropic eye scaling around exact sphere centers:
    #    Inside r <= 1.88 cm (ALL of M_Sclera, M_Iris, M_EyeLashes, M_LacrimalFluid, M_EyeBlend,
    #    M_EyeOcclusion, AND inner eyelid margins of M_Face/M_BackHead), scale is identically `ocular_scale`,
    #    tapering smoothly C1 to 1.0 by r = 3.30 cm! Guarantees zero eyeball pop-out or socket gap!
    ocular_scale = float(1.0 + 0.055 * s)
    for side_sign, oc_idx, eye_c in ((1.0, left_oc, eye_l_c), (-1.0, right_oc, eye_r_c)):
        shift = np.array([side_sign * 0.05 * s, -0.06 * s, 0.0], dtype=np.float64)
        # Apply identically to the ocular submeshes
        v[oc_idx] = (v[oc_idx] - eye_c) * ocular_scale + eye_c + shift
        # Apply flat-top C1 blend to surrounding facial/socket skin around the same eye center
        d_c = np.linalg.norm(verts_cm[non_oc_mask] - eye_c, axis=1)
        flat_w = _smoothstep(3.30, 1.88, d_c)  # 1.0 for d_c <= 1.88 cm, smoothly 0.0 for d_c >= 3.30 cm
        radial = verts_cm[non_oc_mask] - eye_c
        v[non_oc_mask] += ((ocular_scale - 1.0) * radial + shift) * flat_w[:, None]

    # Gentle resting FACS expression offsets so infant/child eyes read open & alert
    expr_offsets: Dict[str, float] = {}
    if s > 0.12:
        w_wide = round(float(0.14 * s), 4)
        expr_offsets["eyeWide_L"] = w_wide
        expr_offsets["eyeWide_R"] = w_wide

    return v.astype(np.float32), expr_offsets, ocular_scale


def apply_geriatric_sculpt(
    verts_cm: np.ndarray,
    model: ICTModel,
    age_years: float,
    age_label: str,
    aging_boost: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Apply smooth macro geriatric soft-tissue descent & volume loss for Middle-Aged/Elderly (45-85+ yrs).

    Focuses on clean anatomical volume geometry (jowls, temporal/buccal hollowing, nasolabial
    fat-pad shelf, infraorbital tear trough, vermilion lip thinning, nasal tip droop, mild submental
    neck laxity). Fine surface wrinkles are deferred to Phase 3's 2K age-stratified normal maps.
    """
    g = float(np.clip(geriatric_strength_for_age(age_years, age_label) * float(aging_boost), 0.0, 1.3))
    if g <= 0.02:
        return verts_cm, {}

    v = verts_cm.astype(np.float64, copy=True)
    _, _, both_oc = _ocular_vertex_clusters(model)
    # Restrict macro soft-tissue descent to exterior face & neck skin (leave teeth/eyeballs untouched!)
    skin_mask = np.zeros(len(v), dtype=bool)
    skin_mask[model.masks["face"]] = True
    skin_mask[model.masks["backhead_outer"]] = True
    skin_mask[both_oc] = False

    sx, sy, sz = v[skin_mask, 0], v[skin_mask, 1], v[skin_mask, 2]
    lat = np.tanh(sx / _MIDLINE_TANH_CM)
    dx = np.zeros_like(sx)
    dy = np.zeros_like(sy)
    dz = np.zeros_like(sz)

    # 1. Mandibular jowl volume descent (lateral to chin along lower jaw border)
    jowl = (
        np.exp(-(((np.abs(sx) - 4.35) / 1.65) ** 2 + ((sy + 5.15) / 1.55) ** 2))
        * _smoothstep(4.2, 7.6, sz)
    )
    dy -= g * 0.44 * jowl
    dx += g * 0.24 * jowl * lat
    dz += g * 0.16 * jowl

    # Subtle pre-jowl sulcus indentation between chin and jowl
    prejowl = (
        np.exp(-(((np.abs(sx) - 2.35) / 0.85) ** 2 + ((sy + 5.95) / 1.15) ** 2))
        * _smoothstep(6.5, 9.2, sz)
    )
    dz -= g * 0.16 * prejowl

    # 2. Temporal & sub-malar buccal volume loss (soft concave aging of upper temples & hollow cheeks)
    temple = (
        np.exp(-(((np.abs(sx) - 6.35) / 1.45) ** 2 + ((sy - 4.8) / 2.1) ** 2))
        * _smoothstep(2.0, 6.2, sz)
    )
    dx -= g * 0.24 * temple * lat
    dz -= g * 0.12 * temple

    buccal_hollow = (
        np.exp(-(((np.abs(sx) - 4.65) / 1.40) ** 2 + ((sy + 1.85) / 1.60) ** 2))
        * _smoothstep(4.5, 8.2, sz)
    )
    dx -= g * 0.22 * buccal_hollow * lat
    dz -= g * 0.26 * buccal_hollow

    # 3. Malar fat-pad descent & soft nasolabial/marionette shelf (broad C2 contour, no sharp pinch)
    # Softly recessed groove running diagonally from alar base (|x|=1.8, y=-0.9) to oral commissure (|x|=3.0, y=-3.6)
    nl_diag_y = -0.9 - 1.95 * (np.abs(sx) - 1.75)
    nl_groove = (
        np.exp(-(((sy - nl_diag_y) / 0.72) ** 2))
        * _smoothstep(1.15, 1.75, np.abs(sx))
        * _smoothstep(3.65, 2.85, np.abs(sx))
        * _smoothstep(-4.1, -3.1, sy)
        * _smoothstep(0.1, -0.7, sy)
        * _smoothstep(8.2, 10.2, sz)
    )
    dz -= g * 0.19 * nl_groove

    # Slight overhanging nasolabial cheek mound just lateral/superior to the groove
    nl_mound = (
        np.exp(-(((np.abs(sx) - 3.05) / 1.15) ** 2 + ((sy + 1.45) / 1.25) ** 2))
        * _smoothstep(8.0, 10.2, sz)
    )
    dy -= g * 0.18 * nl_mound
    dz += g * 0.14 * nl_mound

    # Soft marionette line descending from mouth corners (|x| ~ 2.75, y in [-5.6, -3.5])
    marionette = (
        np.exp(-(((np.abs(sx) - 2.75) / 0.65) ** 2 + ((sy + 4.55) / 1.05) ** 2))
        * _smoothstep(8.2, 10.0, sz)
    )
    dz -= g * 0.15 * marionette

    # 4. Infraorbital tear-trough hollowing (below lower orbital rim, well clear of sclera)
    trough = (
        np.exp(-(((np.abs(sx) - 2.85) / 1.35) ** 2 + ((sy - 2.15) / 0.58) ** 2))
        * _smoothstep(8.2, 9.6, sz)
    )
    dz -= g * 0.15 * trough

    # 5. Mild vermilion lip thinning (age-related collagen loss in upper/lower lips)
    lip_ctr_y = -3.38
    lip_env = np.exp(-((sx / 2.85) ** 2 + ((sy - lip_ctr_y) / 1.15) ** 2)) * _smoothstep(9.4, 10.8, sz)
    dy -= g * 0.14 * (sy - lip_ctr_y) * lip_env
    dz -= g * 0.12 * lip_env

    # 6. Gentle nasal tip descent & slight alar cartilage broadening
    nose_tip = np.exp(-((sx / 1.65) ** 2 + ((sy + 0.55) / 1.15) ** 2)) * _smoothstep(10.5, 12.2, sz)
    dy -= g * 0.18 * nose_tip
    dx += g * 0.09 * nose_tip * lat

    # 7. Submental / upper cervical laxity (gentle fullness & softening under chin)
    submental = (
        np.exp(-((sx / 3.4) ** 2 + ((sy + 7.75) / 1.55) ** 2))
        * _smoothstep(4.2, 8.6, sz)
    )
    dy -= g * 0.34 * submental
    dz += g * 0.24 * submental

    v[skin_mask, 0] += dx
    v[skin_mask, 1] += dy
    v[skin_mask, 2] += dz

    # Subtle native FACS upper-lid dermatochalasis hooding & lateral brow relaxation
    expr_offsets: Dict[str, float] = {}
    if g > 0.25:
        lid_hood = round(float(0.09 * min(g, 1.0)), 4)
        brow_relax = round(float(0.11 * min(g, 1.0)), 4)
        frown_hint = round(float(0.07 * min(g, 1.0)), 4)
        expr_offsets["eyeBlink_L"] = lid_hood
        expr_offsets["eyeBlink_R"] = lid_hood
        expr_offsets["browDown_L"] = brow_relax
        expr_offsets["browDown_R"] = brow_relax
        expr_offsets["mouthFrown_L"] = frown_hint
        expr_offsets["mouthFrown_R"] = frown_hint

    return v.astype(np.float32), expr_offsets


def apply_bmi_soft_tissue_sculpt(
    verts_cm: np.ndarray,
    model: ICTModel,
    bmi_offset: float,
) -> np.ndarray:
    """Supplement BMI Light-Stage PCA basis with smooth buccal cheek & submental soft-tissue fullness/hollowing."""
    bmi = float(np.clip(bmi_offset, -1.0, 1.0))
    if abs(bmi) <= 0.03:
        return verts_cm

    v = verts_cm.astype(np.float64, copy=True)
    _, _, both_oc = _ocular_vertex_clusters(model)
    skin_mask = np.zeros(len(v), dtype=bool)
    skin_mask[model.masks["face"]] = True
    skin_mask[model.masks["backhead_outer"]] = True
    skin_mask[both_oc] = False

    sx, sy, sz = v[skin_mask, 0], v[skin_mask, 1], v[skin_mask, 2]
    lat = np.tanh(sx / _MIDLINE_TANH_CM)

    # Buccal / lower cheek fullness (+) or lean hollowing (-)
    buccal = (
        np.exp(-(((np.abs(sx) - 4.45) / 1.95) ** 2 + ((sy + 2.35) / 2.25) ** 2))
        * _smoothstep(3.0, 7.6, sz)
    )
    v[skin_mask, 0] += bmi * 0.45 * buccal * lat
    v[skin_mask, 2] += bmi * 0.34 * buccal

    # Submental / jawline softness (primarily when bmi > 0; subtle crisp jawline when bmi < 0)
    submental = (
        np.exp(-((sx / 4.2) ** 2 + ((sy + 7.55) / 1.85) ** 2))
        * _smoothstep(3.2, 8.8, sz)
    )
    if bmi > 0.0:
        v[skin_mask, 1] -= bmi * 0.58 * submental
        v[skin_mask, 2] += bmi * 0.55 * submental
    else:
        v[skin_mask, 1] -= bmi * 0.16 * submental
        v[skin_mask, 2] += bmi * 0.18 * submental

    return v.astype(np.float32)


def evaluate_demographic_shape(
    model: ICTModel,
    schema: Optional[TraitSchema] = None,
    *,
    sex: Optional[str] = None,
    age_group: Optional[str] = None,
    age_years: Optional[float] = None,
    ethnicity: Optional[str] = None,
    bmi_offset: Optional[float] = None,
    dimorphism_boost: Optional[float] = None,
    aging_boost: Optional[float] = None,
) -> DemographicSculptResult:
    """Evaluate a complete, naturally proportioned human demographic head shape on ICT-FaceKit.

    Accepts either a `TraitSchema` or explicit keyword overrides (useful for archetype presets & tests).
    """
    overrides = (schema.parametric_overrides or {}) if schema is not None else {}

    eff_sex = (sex if sex is not None else (schema.sex.value if schema is not None else Sex.FEMALE.value)).lower()
    eff_age_group = (
        age_group if age_group is not None else (schema.age.value if schema is not None else AgeGroup.ADULT.value)
    ).lower()
    if age_years is not None:
        eff_age_years = float(np.clip(float(age_years), 0.0, 100.0))
    elif schema is not None:
        eff_age_years = resolve_ict_age_years(schema)
    else:
        eff_age_years = float(AGE_DEFAULT_YEARS.get(eff_age_group, 30.0))

    eff_eth = ethnicity if ethnicity is not None else (
        infer_ethnicity_from_schema(schema) if schema is not None else "neutral"
    )
    eff_bmi = float(
        np.clip(
            bmi_offset if bmi_offset is not None else (infer_bmi_from_schema(schema) if schema is not None else 0.0),
            -1.0,
            1.0,
        )
    )
    eff_dimorph = float(
        dimorphism_boost if dimorphism_boost is not None else float(overrides.get("dimorphism_boost", 1.0))
    )
    eff_aging = float(
        aging_boost if aging_boost is not None else float(overrides.get("aging_boost", 1.0))
    )

    # 1. Evaluate Light-Stage symmetric identity PCA manifold
    id_weights = build_identity_weights(
        age_years=eff_age_years,
        age_label=eff_age_group,
        sex=eff_sex,
        ethnicity=eff_eth,
        bmi_offset=eff_bmi,
        dimorphism_boost=eff_dimorph,
        n_modes=len(model.identity_names),
    )
    verts_cm = model.deform_canonical(identity_weights=id_weights)

    # 2. Layer pediatric craniofacial allometry (Infant / Child / mild Teen transition)
    verts_cm, ped_expr, ocular_scale = apply_pediatric_sculpt(
        verts_cm=verts_cm,
        model=model,
        age_years=eff_age_years,
        age_label=eff_age_group,
    )

    # 3. Layer geriatric soft-tissue descent & volume loss (Middle-Aged / Elderly)
    verts_cm, ger_expr = apply_geriatric_sculpt(
        verts_cm=verts_cm,
        model=model,
        age_years=eff_age_years,
        age_label=eff_age_group,
        aging_boost=eff_aging,
    )

    # 4. Layer smooth BMI buccal & submental soft-tissue refinement
    verts_cm = apply_bmi_soft_tissue_sculpt(
        verts_cm=verts_cm,
        model=model,
        bmi_offset=eff_bmi,
    )

    # 5. Apply subtle resting FACS expression offsets (native ICT blendshapes so eyes/lashes stay coherent)
    expr_offsets: Dict[str, float] = {}
    for d_map in (ped_expr, ger_expr):
        for k, val in d_map.items():
            expr_offsets[k] = expr_offsets.get(k, 0.0) + float(val)
    # Gently seal resting lips so neutral faces don't show a thin white sliver of upper incisors
    if "mouthClose" not in expr_offsets and "jawOpen" not in expr_offsets and "mouthClose" in model.expression_index:
        expr_offsets["mouthClose"] = 0.07
    if expr_offsets:
        verts_cm = (verts_cm + model.combine_expression_deltas(expr_offsets)).astype(np.float32)

    return DemographicSculptResult(
        verts_cm=verts_cm,
        identity_weights=id_weights,
        expression_offsets=expr_offsets,
        age_years=eff_age_years,
        sex=eff_sex,
        ethnicity=eff_eth,
        bmi_offset=eff_bmi,
        pediatric_strength=pediatric_strength_for_age(eff_age_years, eff_age_group),
        geriatric_strength=float(
            np.clip(geriatric_strength_for_age(eff_age_years, eff_age_group) * eff_aging, 0.0, 1.3)
        ),
        iris_scale_factor=iris_proportion_for_age(eff_age_years, eff_age_group),
        ocular_scale_factor=ocular_scale,
    )
