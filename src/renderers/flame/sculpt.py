"""Demographic base betas (FLAME PCA curves), normalization, and anatomical sculpts."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.renderers.flame.model import geriatric_factor, maturity_factor, resolve_age_years
from src.schema.trait_schema import TraitSchema

# Smooth lateral falloff width (post-scale units) replacing discontinuous np.sign(x).
_MIDLINE_TANH_SCALE = 0.045

# Real human-scan FLAME PCA anchors across 5 life-stage ages (years):
# infant (0.8), child (7.0), adolescent (15.0), adult (35.0), geriatric (76.0).
_PCA_AGE_POINTS = (0.8, 7.0, 15.0, 35.0, 76.0)

_FEMALE_PCA_ANCHORS: Tuple[Dict[int, float], ...] = (
    {0: -2.60, 1: -2.10, 2: -0.60, 3: -1.00, 4: 0.40, 7: -1.60, 8: -2.10, 9: 1.10},
    {0: -2.30, 1: -1.20, 2: -0.40, 3: -0.90, 5: -0.60, 7: -1.20, 8: -1.50, 9: 0.90, 13: 0.50},
    {0: -1.85, 1: -0.45, 2: -0.20, 3: -0.80, 5: -0.90, 7: -0.50, 8: -0.90, 12: 0.70, 13: 1.00},
    {0: -1.65, 1: -0.15, 3: -0.75, 5: -0.95, 8: -0.55, 12: 0.65, 13: 1.05},
    {0: -1.45, 1: 0.35, 2: 0.85, 3: -0.65, 5: -0.75, 8: -0.35, 12: 0.55, 13: 0.65},
)

_MALE_PCA_ANCHORS: Tuple[Dict[int, float], ...] = (
    {0: -2.55, 1: -2.05, 2: -0.60, 3: -0.95, 4: 0.40, 7: -1.60, 8: -2.10, 9: 1.10},
    {0: -1.90, 1: -1.00, 2: -0.30, 3: -0.50, 4: 0.20, 7: -1.10, 8: -1.40, 9: 0.80},
    {0: 0.15, 1: -0.20, 2: -0.10, 3: 0.10, 5: -0.10, 7: -0.40, 8: -0.60},
    {0: 1.05, 1: 0.25, 3: 0.55, 4: 0.40, 5: 0.35, 12: -0.35},
    {0: 1.10, 1: 0.35, 2: 1.10, 3: 0.55, 4: 0.30, 5: 0.40},
)


def _interp_anchor_curve(anchors: Tuple[Dict[int, float], ...], age_years: float, n_betas: int) -> np.ndarray:
    """Piecewise-linear interpolation of FLAME shape PCA betas across age anchors."""
    vec = np.zeros(n_betas, dtype=np.float64)
    a = float(age_years)
    if a <= _PCA_AGE_POINTS[0]:
        for k, w in anchors[0].items():
            if k < n_betas:
                vec[k] = w
        return vec
    if a >= _PCA_AGE_POINTS[-1]:
        for k, w in anchors[-1].items():
            if k < n_betas:
                vec[k] = w
        return vec

    for i in range(len(_PCA_AGE_POINTS) - 1):
        a0, a1 = _PCA_AGE_POINTS[i], _PCA_AGE_POINTS[i + 1]
        if a <= a1:
            t = (a - a0) / max(a1 - a0, 1e-6)
            keys = set(anchors[i].keys()) | set(anchors[i + 1].keys())
            for k in keys:
                if k < n_betas:
                    v0 = anchors[i].get(k, 0.0)
                    v1 = anchors[i + 1].get(k, 0.0)
                    vec[k] = (1.0 - t) * v0 + t * v1
            return vec
    return vec


def _pediatric_neoteny_strength(age_years: float, age_label: str) -> float:
    """Continuous pediatric neoteny factor: 0.85 infant -> 0.36 child -> 0.06 teen -> 0 adult."""
    eff_age = float(age_years)
    if age_label == "infant":
        eff_age = min(eff_age, 1.0)
    elif age_label == "child" and eff_age > 12.0:
        eff_age = 7.0
    elif age_label == "adolescent" and eff_age > 18.0:
        eff_age = 15.0

    anchors = ((1.0, 0.85), (7.0, 0.36), (15.0, 0.06), (19.0, 0.0))
    if eff_age <= anchors[0][0]:
        return anchors[0][1]
    for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
        if eff_age <= x1:
            t = (eff_age - x0) / max(x1 - x0, 1e-6)
            return float(y0 + t * (y1 - y0))
    return 0.0


def apply_base_betas_and_normalize(
    flame_data: Dict[str, Any],
    masks: Dict[str, np.ndarray],
    schema: TraitSchema,
    params: Dict[str, Any],
) -> Tuple[np.ndarray, float, float, float]:
    """Compute normalized 5k FLAME vertices from continuous human-scan PCA betas."""
    v_template = flame_data["v_template"]
    shapedirs = flame_data["shapedirs"]
    verts = v_template.copy()

    age_years = float(params.get("age_years", resolve_age_years(schema)))
    dimorphism_boost = float(params.get("dimorphism_boost", 1.0))
    maturity = float(np.clip(maturity_factor(age_years) * dimorphism_boost, 0.0, 1.2))
    geriatric_strength = float(geriatric_factor(age_years, schema.age.value) * float(params.get("aging_boost", 1.0)))

    pca_age = age_years
    if schema.age.value == "geriatric" and pca_age < 65.0:
        pca_age = 76.0
    elif schema.age.value == "infant" and pca_age > 2.0:
        pca_age = 0.8

    n_betas = min(shapedirs.shape[-1], 300)
    female_b = _interp_anchor_curve(_FEMALE_PCA_ANCHORS, pca_age, n_betas)
    male_b = _interp_anchor_curve(_MALE_PCA_ANCHORS, pca_age, n_betas)
    neutral_age_b = 0.5 * (female_b + male_b)

    if schema.sex.value == "female":
        target_b = female_b
    elif schema.sex.value == "male":
        target_b = male_b
    else:
        target_b = neutral_age_b

    sex_scale = float(np.clip(dimorphism_boost, 0.5, 1.5))
    betas = neutral_age_b + (target_b - neutral_age_b) * sex_scale

    verts += np.tensordot(shapedirs[:, :, :n_betas], betas, axes=([2], [0]))

    neutral_scale = 2.25 / max(float(np.ptp(v_template[:, 1])), 1e-6)
    verts *= neutral_scale
    if "face" in masks and "scalp" in masks:
        core_idx = np.unique(np.concatenate([masks["face"], masks["scalp"]]))
        center = verts[core_idx].mean(axis=0)
        center[1] -= 0.04
        center[2] -= 0.12
    else:
        center = verts.mean(axis=0)
    verts -= center
    return verts, age_years, maturity, geriatric_strength


def apply_dimorphic_sculpt(
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    sex: str,
    maturity: float,
    dimorphism_boost: float,
) -> np.ndarray:
    """Subtle bone refinement on top of FLAME PCA betas (midline-pinch-free via tanh)."""
    strength = float(np.clip(maturity * dimorphism_boost, 0.0, 1.2))
    if strength <= 0.01:
        return verts
    direction = 1.0 if sex == "male" else (-1.0 if sex == "female" else 0.0)
    if direction == 0.0:
        return verts

    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    neck_idx = masks.get("neck", np.array([], dtype=np.int64))

    lat_all = np.tanh(verts[:, 0] / _MIDLINE_TANH_SCALE)

    # Subtle jaw width / gonial refinement
    jaw_w = np.exp(-(((np.abs(verts[:, 0]) - 0.350) / 0.140) ** 2 + ((verts[:, 1] + 0.220) / 0.180) ** 2))
    jaw_w *= (verts[:, 2] > -0.60).astype(np.float64)
    verts[:, 0] += direction * strength * 0.020 * jaw_w * lat_all

    # Subtle chin height / squareness
    chin_w = np.exp(-((verts[:, 0] / 0.120) ** 2 + ((verts[:, 1] + 0.550) / 0.150) ** 2))
    verts[:, 1] -= direction * strength * 0.012 * chin_w
    verts[:, 2] += direction * strength * 0.008 * chin_w

    # Subtle brow bossing
    brow_w = np.exp(-(((np.abs(verts[:, 0]) - 0.220) / 0.120) ** 2 + ((verts[:, 1] - 0.280) / 0.070) ** 2))
    verts[:, 2] += direction * strength * 0.012 * brow_w

    # Subtle cheekbone fullness/width
    cheek_w = np.exp(-(((np.abs(verts[:, 0]) - 0.330) / 0.100) ** 2 + ((verts[:, 1] - 0.020) / 0.120) ** 2))
    verts[:, 0] += direction * strength * 0.006 * cheek_w * lat_all
    verts[:, 2] += direction * strength * 0.004 * cheek_w

    # Subtle nasal bridge breadth
    if len(nose_idx) > 0:
        nw = np.exp(-((verts[nose_idx, 1] - 0.04) / 0.14) ** 2)
        lat_nose = np.tanh(verts[nose_idx, 0] / _MIDLINE_TANH_SCALE)
        verts[nose_idx, 0] += direction * strength * 0.006 * nw * lat_nose
        verts[nose_idx, 2] += direction * strength * 0.004 * nw

    # Lip fullness (female fuller)
    if len(lips_idx) > 0:
        verts[lips_idx, 2] -= direction * strength * 0.008

    # Neck refinement
    if len(neck_idx) > 0:
        lat_neck = np.tanh(verts[neck_idx, 0] / _MIDLINE_TANH_SCALE)
        verts[neck_idx, 0] += direction * strength * 0.010 * lat_neck
        verts[neck_idx, 2] += direction * strength * 0.006

    return verts


def apply_neoteny_sculpt(
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    age_years: float,
    age_label: str,
) -> np.ndarray:
    """Natural pediatric anthropometry on top of pediatric FLAME PCA betas."""
    s = _pediatric_neoteny_strength(age_years, age_label)
    if s <= 0.005:
        return verts

    # 1. Larger softer cranium dome above eyes
    upper_w = np.clip((verts[:, 1] - 0.12) / 0.55, 0.0, 1.0) ** 1.4
    verts[:, 1] += s * 0.050 * upper_w
    verts[:, 0] *= (1.0 + s * 0.060 * upper_w)
    verts[:, 2] += s * 0.022 * upper_w

    # 2. Shorter lower face (continuous compression below eye line)
    lower_w = np.clip((-0.05 - verts[:, 1]) / 0.60, 0.0, 1.0)
    verts[:, 1] += s * 0.085 * lower_w

    # 3. Round buccal cheek fullness
    cheek_w = np.exp(-(((np.abs(verts[:, 0]) - 0.240) / 0.150) ** 2 + ((verts[:, 1] + 0.100) / 0.150) ** 2))
    cheek_w *= (verts[:, 2] > -0.10).astype(np.float64)
    verts[:, 2] += s * 0.030 * cheek_w
    verts[:, 0] += s * 0.020 * cheek_w * np.tanh(verts[:, 0] / _MIDLINE_TANH_SCALE)

    # 4. Gentle button nose (shorter vertically, softer bridge/tip projection)
    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    if len(nose_idx) > 0:
        ny_mean = float(verts[nose_idx, 1].mean())
        verts[nose_idx, 1] = ny_mean + (verts[nose_idx, 1] - ny_mean) * (1.0 - 0.11 * s) + 0.008 * s
        tip_w = np.clip((0.12 - verts[nose_idx, 1]) / 0.22, 0.0, 1.0)
        verts[nose_idx, 2] -= s * 0.020 * tip_w

    # 5. Dainty pediatric mouth width
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    if len(lips_idx) > 0:
        verts[lips_idx, 0] *= (1.0 - 0.11 * s)

    # 6. Slightly wider palpebral fissure so infant/child eyes read open and expressive
    for eb_k, er_k in (("left_eyeball", "left_eye_region"), ("right_eyeball", "right_eye_region")):
        eb_idx = masks.get(eb_k, np.array([], dtype=np.int64))
        er_idx = masks.get(er_k, np.array([], dtype=np.int64))
        if len(eb_idx) > 0 and len(er_idx) > 0:
            eb_c = verts[eb_idx].mean(axis=0)
            er_v = verts[er_idx]
            horiz = np.exp(-((er_v[:, 0] - eb_c[0]) / 0.11) ** 2)
            up = np.clip((er_v[:, 1] - eb_c[1]) / 0.08, 0.0, 1.0) * horiz
            dn = np.clip((eb_c[1] - er_v[:, 1]) / 0.08, 0.0, 1.0) * horiz
            verts[er_idx, 1] += s * 0.014 * up
            verts[er_idx, 1] -= s * 0.010 * dn

    return verts


def apply_geriatric_sculpt(
    verts: np.ndarray,
    v_colors: Optional[np.ndarray],
    masks: Dict[str, np.ndarray],
    geriatric_strength: float,
) -> np.ndarray:
    """Structural aging: jowls, hollowing, nasolabial/marionette grooves, tear troughs, furrows."""
    g = float(np.clip(geriatric_strength, 0.0, 1.4))
    if g <= 0.02:
        return verts

    jowl_w = np.exp(-(((np.abs(verts[:, 0]) - 0.330) / 0.120) ** 2 + ((verts[:, 1] + 0.420) / 0.120) ** 2))
    verts[:, 1] -= g * 0.040 * jowl_w
    verts[:, 2] -= g * 0.015 * jowl_w
    if v_colors is not None:
        v_colors[:, :3] -= (g * 10.0 * jowl_w)[:, None] * np.array([1.0, 0.9, 0.85])

    hollow_w = np.exp(-(((np.abs(verts[:, 0]) - 0.300) / 0.100) ** 2 + ((verts[:, 1] + 0.150) / 0.100) ** 2))
    verts[:, 2] -= g * 0.018 * hollow_w
    if v_colors is not None:
        v_colors[:, :3] -= (g * 8.0 * hollow_w)[:, None] * np.array([1.0, 0.9, 0.85])

    for side in (1.0, -1.0):
        nl = np.exp(-(((verts[:, 0] - side * 0.150) / 0.060) ** 2 + ((verts[:, 1] + 0.200 - (np.abs(verts[:, 0]) - 0.150) * 0.6) / 0.110) ** 2))
        nl *= ((np.abs(verts[:, 0]) > 0.060) & (np.abs(verts[:, 0]) < 0.300) & (verts[:, 1] > -0.360) & (verts[:, 1] < 0.020)).astype(np.float64)
        verts[:, 2] -= g * 0.022 * nl
        mar = np.exp(-(((verts[:, 0] - side * 0.220) / 0.045) ** 2 + ((verts[:, 1] + 0.450) / 0.100) ** 2))
        verts[:, 2] -= g * 0.017 * mar
        if v_colors is not None:
            v_colors[:, :3] -= (g * 32.0 * nl)[:, None] * np.array([1.0, 0.9, 0.85])
            v_colors[:, :3] -= (g * 28.0 * mar)[:, None] * np.array([1.0, 0.9, 0.85])

    eye_l = masks.get("left_eye_region", np.array([], dtype=np.int64))
    eye_r = masks.get("right_eye_region", np.array([], dtype=np.int64))
    for er_idx in (eye_l, eye_r):
        if len(er_idx) == 0:
            continue
        ev = verts[er_idx]
        cy = float(ev[:, 1].mean())
        cx = float(ev[:, 0].mean())
        trough = np.exp(-(((ev[:, 1] - (cy - 0.065)) / 0.035) ** 2))
        verts[er_idx, 2] -= g * 0.010 * trough
        if v_colors is not None:
            v_colors[er_idx, :3] -= (g * 20.0 * trough)[:, None] * np.array([1.0, 0.85, 0.8])
            crows = np.exp(-(((np.abs(ev[:, 0]) - (abs(cx) + 0.110)) / 0.045) ** 2 + ((ev[:, 1] - cy) / 0.050) ** 2))
            v_colors[er_idx, :3] -= (g * 16.0 * crows)[:, None] * np.array([1.0, 0.9, 0.85])

    fh_idx = masks.get("forehead", np.array([], dtype=np.int64))
    if len(fh_idx) > 0:
        fh = verts[fh_idx]
        furrow = np.zeros(len(fh_idx))
        for fy in (0.400, 0.470, 0.540):
            furrow += np.exp(-((fh[:, 1] - fy) / 0.022) ** 2) * (np.abs(fh[:, 0]) < 0.260)
        glabella = np.exp(-((np.abs(fh[:, 0]) - 0.060) / 0.035) ** 2 - ((fh[:, 1] - 0.300) / 0.060) ** 2)
        combined = np.clip(furrow + 0.8 * glabella, 0.0, 1.5)
        verts[fh_idx, 2] -= g * 0.008 * combined
        if v_colors is not None:
            v_colors[fh_idx, :3] -= (g * 22.0 * combined)[:, None] * np.array([1.0, 0.92, 0.88])

    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    if len(lips_idx) > 0:
        verts[lips_idx, 1] *= (1.0 - g * 0.06)
        verts[lips_idx, 2] -= g * 0.003

    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    if len(nose_idx) > 0:
        tip = np.clip((0.0 - verts[nose_idx, 1]) / 0.08, 0.0, 1.0)
        verts[nose_idx, 0] += g * 0.005 * tip * np.tanh(verts[nose_idx, 0] / _MIDLINE_TANH_SCALE)

    return verts
