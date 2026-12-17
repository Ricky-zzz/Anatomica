"""SUPR expression morph targets, LBS clinical gaze/jaw poses, and palsy/ptosis animation rules."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.renderers.flame.lbs import (
    JOINT_JAW,
    JOINT_LEFT_EYE,
    JOINT_NECK,
    JOINT_RIGHT_EYE,
    apply_flame_lbs,
    compute_joints,
    rotate_points_about_joint,
)
from src.renderers.flame.signs_geometry import apply_clinical_deformations
from src.schema.trait_schema import TraitSchema

MORPH_TARGET_NAMES: Tuple[str, ...] = (
    "blink_left",
    "blink_right",
    "smile_left",
    "smile_right",
    "brow_left",
    "brow_right",
    "jaw_open",
    "gaze_left",
    "gaze_right",
    "gaze_up",
    "gaze_down",
    "severity_mild",
    "severity_severe",
)

_JAW_OPEN_POSE: Tuple[float, float, float] = (0.18, 0.0, 0.0)
_GAZE_POSES: Dict[str, Tuple[float, float, float]] = {
    "gaze_left": (0.0, 0.26, 0.0),
    "gaze_right": (0.0, -0.26, 0.0),
    "gaze_up": (-0.17, 0.0, 0.0),
    "gaze_down": (0.19, 0.0, 0.0),
}


def _zero_eyeball_deltas(delta: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    for eb_key in ("left_eyeball", "right_eyeball"):
        idx = masks.get(eb_key)
        if idx is not None and len(idx) > 0:
            delta[idx] = 0.0
    return delta


def build_head_expression_deltas_5k(
    verts_5k: np.ndarray,
    verts_pre_clinical_5k: np.ndarray,
    flame_data: Dict[str, Any],
    masks: Dict[str, np.ndarray],
    params: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Build all 13 clinical & anatomical morph deltas on the 5,023-vertex FLAME mesh."""
    v = np.asarray(verts_5k, dtype=np.float64)
    n_verts = len(v)
    neutral_scale = float(flame_data.get("neutral_scale", 1.0))
    shapedirs = np.asarray(flame_data["shapedirs"], dtype=np.float64)
    expr = shapedirs[:, :, 300:400] * neutral_scale if shapedirs.shape[-1] >= 400 else None

    eb_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eb_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    er_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
    er_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    face_idx = masks.get("face", np.array([], dtype=np.int64))
    forehead_idx = masks.get("forehead", np.array([], dtype=np.int64))

    eb_l_c = v[eb_l_idx].mean(axis=0) if len(eb_l_idx) > 0 else np.array([0.22, 0.16, 0.18])
    eb_r_c = v[eb_r_idx].mean(axis=0) if len(eb_r_idx) > 0 else np.array([-0.22, 0.16, 0.18])
    eb_l_r = max(float(np.ptp(v[eb_l_idx, 0]) * 0.5), 0.08) if len(eb_l_idx) > 0 else 0.09
    eb_r_r = max(float(np.ptp(v[eb_r_idx, 0]) * 0.5), 0.08) if len(eb_r_idx) > 0 else 0.09
    eye_y_mid = 0.5 * (float(eb_l_c[1]) + float(eb_r_c[1]))
    eye_r_mid = 0.5 * (eb_l_r + eb_r_r)

    lips_y = float(v[lips_idx, 1].mean()) if len(lips_idx) > 0 else -0.30
    weights_clinical = params.get("blendshape_weights") or {}

    # Smooth lateral split: +X is patient anatomical LEFT, -X is patient anatomical RIGHT
    left_lat = 0.5 * (1.0 + np.tanh(v[:, 0] / 0.042))
    right_lat = 1.0 - left_lat

    deltas: Dict[str, np.ndarray] = {}

    # 1. Unilateral Blinks (SUPR expr[3] crease + anatomical upper-lid wrap over eyeball)
    for side_key, pt_key, er_idx, eb_c, eb_r in (
        ("blink_left", "ptosis_left", er_l_idx, eb_l_c, eb_l_r),
        ("blink_right", "ptosis_right", er_r_idx, eb_r_c, eb_r_r),
    ):
        d_blink = np.zeros((n_verts, 3), dtype=np.float64)
        if len(er_idx) > 0:
            er_v = v[er_idx]
            pt_w = float(weights_clinical.get(pt_key, 0.0))
            open_scale = float(np.clip(1.0 - 0.35 * pt_w, 0.40, 1.0))

            upper_w = np.clip((er_v[:, 1] - (eb_c[1] - 0.05 * eb_r)) / (0.62 * eb_r), 0.0, 1.0)
            upper_taper = np.exp(-(((er_v[:, 1] - (eb_c[1] + 0.42 * eb_r)) / (0.75 * eb_r)) ** 2))
            lower_w = np.clip((eb_c[1] - er_v[:, 1]) / (0.55 * eb_r), 0.0, 1.0)
            lower_taper = np.exp(-(((er_v[:, 1] - (eb_c[1] - 0.45 * eb_r)) / (0.55 * eb_r)) ** 2))
            horiz_w = np.exp(-(((er_v[:, 0] - eb_c[0]) / (1.42 * eb_r)) ** 2))
            front_w = (er_v[:, 2] > eb_c[2] - 0.15 * eb_r).astype(np.float64)

            d_blink[er_idx, 1] -= 0.068 * open_scale * upper_w * upper_taper * horiz_w * front_w
            d_blink[er_idx, 2] += 0.018 * open_scale * upper_w * upper_taper * horiz_w * front_w
            d_blink[er_idx, 1] += 0.012 * lower_w * lower_taper * horiz_w * front_w

            if expr is not None:
                supr_blink = -expr[er_idx, :, 3]
                d_blink[er_idx] += 0.65 * open_scale * (horiz_w * front_w)[:, None] * supr_blink
        deltas[side_key] = _zero_eyeball_deltas(d_blink, masks)

    # 2. Unilateral Smiles (SUPR expr[0] + expr[7] masked to lower face/cheeks/lips)
    nose_protect = np.ones(n_verts, dtype=bool)
    if len(nose_idx) > 0:
        nose_protect[nose_idx] = False
        # Allow minor lateral alar flare outside nose bridge
        nose_protect[nose_idx] = np.abs(v[nose_idx, 0]) > 0.07

    smile_mask = np.zeros(n_verts, dtype=np.float64)
    if len(face_idx) > 0:
        smile_mask[face_idx] = 1.0
    if len(lips_idx) > 0:
        smile_mask[lips_idx] = 1.0
    # Smoothly roll off above mid-cheek so smile doesn't pull eyelids
    smile_mask *= np.clip((eye_y_mid - 0.04 - v[:, 1]) / 0.14, 0.0, 1.0)
    smile_mask *= (v[:, 2] > -0.10).astype(np.float64)
    smile_mask *= nose_protect.astype(np.float64)

    if expr is not None:
        raw_smile = 2.60 * expr[:, :, 0] + 0.35 * expr[:, :, 7]
        # Reinforce slight upward + outward corner curl if SUPR basis rotates lips downward globally
        corner_prox = np.exp(
            -(((np.abs(v[:, 0]) - 0.19) / 0.11) ** 2 + ((v[:, 1] - lips_y) / 0.12) ** 2)
        )
        raw_smile[:, 1] += 0.012 * corner_prox
    else:
        corner_prox = np.exp(
            -(((np.abs(v[:, 0]) - 0.19) / 0.11) ** 2 + ((v[:, 1] - lips_y) / 0.12) ** 2)
        )
        raw_smile = np.zeros((n_verts, 3), dtype=np.float64)
        raw_smile[:, 0] = np.sign(v[:, 0]) * 0.025 * corner_prox
        raw_smile[:, 1] = 0.032 * corner_prox

    deltas["smile_left"] = _zero_eyeball_deltas(raw_smile * (smile_mask * left_lat)[:, None], masks)
    deltas["smile_right"] = _zero_eyeball_deltas(raw_smile * (smile_mask * right_lat)[:, None], masks)

    # 3. Unilateral Brow Raises (SUPR expr[7] - expr[6] + expr[4] masked to brow & forehead)
    brow_region = np.zeros(n_verts, dtype=np.float64)
    if len(face_idx) > 0:
        brow_region[face_idx] = 1.0
    if len(forehead_idx) > 0:
        brow_region[forehead_idx] = 1.0
    if len(er_l_idx) > 0:
        brow_region[er_l_idx] = 1.0
    if len(er_r_idx) > 0:
        brow_region[er_r_idx] = 1.0
    # Smooth band starting strictly above the eyeball mid-upper lid up through forehead
    brow_band = (
        np.clip((v[:, 1] - (eye_y_mid + 0.45 * eye_r_mid)) / (0.55 * eye_r_mid), 0.0, 1.0)
        * np.exp(-(((v[:, 1] - (eye_y_mid + 1.55 * eye_r_mid)) / (1.85 * eye_r_mid)) ** 2))
        * (v[:, 2] > 0.0).astype(np.float64)
    )
    brow_mask = brow_region * brow_band

    if expr is not None:
        raw_brow = 1.60 * expr[:, :, 7] - 1.10 * expr[:, :, 6] + 0.55 * expr[:, :, 4]
        raw_brow[:, 1] = np.maximum(raw_brow[:, 1], 0.0) + 0.022 * brow_band
    else:
        raw_brow = np.zeros((n_verts, 3), dtype=np.float64)
        raw_brow[:, 1] = 0.030 * brow_band

    deltas["brow_left"] = _zero_eyeball_deltas(raw_brow * (brow_mask * left_lat)[:, None], masks)
    deltas["brow_right"] = _zero_eyeball_deltas(raw_brow * (brow_mask * right_lat)[:, None], masks)

    # 4. Jaw Open via FLAME LBS + subtle SUPR lip parting
    v_jaw = apply_flame_lbs(v, flame_data, jaw_pose=_JAW_OPEN_POSE)
    d_jaw = v_jaw - v
    if expr is not None:
        lip_band = np.zeros(n_verts, dtype=np.float64)
        if len(lips_idx) > 0:
            lip_band[lips_idx] = 1.0
        d_jaw += 0.28 * lip_band[:, None] * expr[:, :, 2]
    deltas["jaw_open"] = _zero_eyeball_deltas(d_jaw, masks)

    # 5. Eye Gaze via FLAME LBS eye joints + subtle eyelid follow on vertical gaze
    for gaze_key, eye_pose in _GAZE_POSES.items():
        v_gaze = apply_flame_lbs(v, flame_data, left_eye_pose=eye_pose, right_eye_pose=eye_pose)
        d_gaze = v_gaze - v
        if gaze_key in ("gaze_up", "gaze_down"):
            lid_sign = 1.0 if gaze_key == "gaze_up" else -1.0
            for er_idx, eb_c, eb_r in ((er_l_idx, eb_l_c, eb_l_r), (er_r_idx, eb_r_c, eb_r_r)):
                if len(er_idx) == 0:
                    continue
                er_v = v[er_idx]
                up_w = np.clip((er_v[:, 1] - eb_c[1]) / (0.65 * eb_r), 0.0, 1.0)
                hw = np.exp(-(((er_v[:, 0] - eb_c[0]) / (1.4 * eb_r)) ** 2)) * (er_v[:, 2] > eb_c[2]).astype(np.float64)
                d_gaze[er_idx, 1] += (0.012 if lid_sign > 0 else -0.016) * up_w * hw
        deltas[gaze_key] = d_gaze

    # 6. Severity Mild / Severe Morphs (clinical sign scale slider deltas around current pose)
    has_geom_sign = any(float(val) > 0.0 for val in weights_clinical.values())
    if has_geom_sign:
        w_mild = {k: float(val) * 0.35 for k, val in weights_clinical.items()}
        w_severe = {k: min(float(val) * 1.45, 1.60) for k, val in weights_clinical.items()}
        v_mild, _ = apply_clinical_deformations(verts_pre_clinical_5k.copy(), masks, w_mild)
        v_severe, _ = apply_clinical_deformations(verts_pre_clinical_5k.copy(), masks, w_severe)
        deltas["severity_mild"] = _zero_eyeball_deltas(v_mild - v, masks)
        deltas["severity_severe"] = _zero_eyeball_deltas(v_severe - v, masks)
    else:
        deltas["severity_mild"] = np.zeros((n_verts, 3), dtype=np.float64)
        deltas["severity_severe"] = np.zeros((n_verts, 3), dtype=np.float64)

    return deltas


def build_clinical_animation_profile(
    schema: TraitSchema,
    params: Dict[str, Any],
    verts_5k: np.ndarray,
    flame_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute sign-aware CN VII palsy / ptosis gains and joint metadata for viewer animation."""
    w = params.get("blendshape_weights") or {}
    droop_l = float(w.get("facial_droop_left", 0.0))
    droop_r = float(w.get("facial_droop_right", 0.0))
    ptosis_l = float(w.get("ptosis_left", 0.0))
    ptosis_r = float(w.get("ptosis_right", 0.0))

    smile_left_gain = float(np.clip(1.0 - 1.35 * droop_l, 0.0, 1.0))
    smile_right_gain = float(np.clip(1.0 - 1.35 * droop_r, 0.0, 1.0))
    brow_left_gain = float(np.clip(1.0 - 1.20 * droop_l, 0.0, 1.0))
    brow_right_gain = float(np.clip(1.0 - 1.20 * droop_r, 0.0, 1.0))

    blink_left_gain = float(min(np.clip(1.0 - 0.50 * droop_l, 0.45, 1.0), np.clip(1.0 - 0.60 * ptosis_l, 0.30, 1.0)))
    blink_right_gain = float(min(np.clip(1.0 - 0.50 * droop_r, 0.45, 1.0), np.clip(1.0 - 0.60 * ptosis_r, 0.30, 1.0)))

    J = compute_joints(verts_5k, flame_data["J_regressor"])
    return {
        "target_names": list(MORPH_TARGET_NAMES),
        "smile_left_gain": round(smile_left_gain, 4),
        "smile_right_gain": round(smile_right_gain, 4),
        "brow_left_gain": round(brow_left_gain, 4),
        "brow_right_gain": round(brow_right_gain, 4),
        "blink_left_gain": round(blink_left_gain, 4),
        "blink_right_gain": round(blink_right_gain, 4),
        "has_severity_deltas": bool(any(float(v) > 0.0 for v in w.values())),
        "signs_summary": [
            {
                "sign": sg.sign,
                "severity": sg.severity.value,
                "laterality": sg.laterality.value if sg.laterality else None,
            }
            for sg in (schema.signs or [])
        ],
        "joints": {
            "neck": [round(float(x), 5) for x in J[JOINT_NECK]],
            "jaw": [round(float(x), 5) for x in J[JOINT_JAW]],
            "left_eye": [round(float(x), 5) for x in J[JOINT_LEFT_EYE]],
            "right_eye": [round(float(x), 5) for x in J[JOINT_RIGHT_EYE]],
        },
    }


def compute_scene_morph_targets(
    verts_5k: np.ndarray,
    verts_pre_clinical_5k: np.ndarray,
    verts_hi: np.ndarray,
    masks: Dict[str, np.ndarray],
    flame_data: Dict[str, Any],
    subdiv_op: Any,
    params: Dict[str, Any],
    scene: Any,
    active_attachments: Dict[str, Any],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute ordered glTF morph target deltas for flame_head and attached accessories."""
    deltas_5k = build_head_expression_deltas_5k(
        verts_5k=verts_5k,
        verts_pre_clinical_5k=verts_pre_clinical_5k,
        flame_data=flame_data,
        masks=masks,
        params=params,
    )

    deltas_hi: Dict[str, np.ndarray] = {}
    head_targets: Dict[str, np.ndarray] = {}
    for name in MORPH_TARGET_NAMES:
        d_hi = subdiv_op.subdivide_vertices(deltas_5k[name])
        deltas_hi[name] = d_hi
        head_targets[name] = d_hi[subdiv_op.split_v_idx]

    morphs_by_node: Dict[str, Dict[str, np.ndarray]] = {"flame_head": head_targets}

    faces_hi = subdiv_op.faces_hi
    J = compute_joints(verts_5k, flame_data["J_regressor"])
    jaw_center = J[JOINT_JAW]
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    lips_y = float(verts_5k[lips_idx, 1].mean()) if len(lips_idx) > 0 else -0.30

    # Surface-bound attachments deform via identical barycentric local frames
    att_target_map: Dict[str, Tuple[str, ...]] = {
        "eyelashes": ("blink_left", "blink_right", "gaze_up", "gaze_down", "severity_mild", "severity_severe"),
        "eye_occlusion": ("blink_left", "blink_right", "gaze_up", "gaze_down", "severity_mild", "severity_severe"),
        "lacrimal_meniscus": ("blink_left", "blink_right", "gaze_up", "gaze_down", "severity_mild", "severity_severe"),
        "eyebrow_cards": ("brow_left", "brow_right", "severity_mild", "severity_severe"),
        "teeth": ("jaw_open", "severity_mild", "severity_severe"),
        "gums_tongue": ("jaw_open", "severity_mild", "severity_severe"),
    }

    for part_name, target_keys in att_target_map.items():
        att = active_attachments.get(part_name)
        geom = scene.geometry.get(part_name) if hasattr(scene, "geometry") else None
        if att is None or geom is None:
            continue
        base_pts = np.asarray(geom.vertices, dtype=np.float64)
        part_targets: Dict[str, np.ndarray] = {}
        for t_key in target_keys:
            if t_key == "jaw_open" and part_name in ("teeth", "gums_tongue"):
                # Upper maxillary arch stays fixed while mandible teeth/lower tongue follow jaw rotation
                rotated = rotate_points_about_joint(base_pts, jaw_center, _JAW_OPEN_POSE)
                if part_name == "teeth":
                    jaw_mask = (base_pts[:, 1] < (lips_y - 0.005)).astype(np.float64)
                else:
                    jaw_mask = np.clip((lips_y + 0.015 - base_pts[:, 1]) / 0.055, 0.0, 1.0)
                delta_pts = (rotated - base_pts) * jaw_mask[:, None]
            else:
                pts_def = att.evaluate(verts_hi + deltas_hi[t_key], faces_hi)
                delta_pts = pts_def - base_pts
            if float(np.max(np.abs(delta_pts))) >= 1e-6:
                part_targets[t_key] = delta_pts
        if part_targets:
            morphs_by_node[part_name] = part_targets

    # Cornea shells rotate rigidly around their anatomical FLAME eye joint centers
    for cornea_name, joint_idx in (("eye_cornea_left", JOINT_LEFT_EYE), ("eye_cornea_right", JOINT_RIGHT_EYE)):
        geom = scene.geometry.get(cornea_name) if hasattr(scene, "geometry") else None
        if geom is None:
            continue
        base_pts = np.asarray(geom.vertices, dtype=np.float64)
        eye_center = J[joint_idx]
        c_targets: Dict[str, np.ndarray] = {}
        for gaze_key, eye_pose in _GAZE_POSES.items():
            rot_pts = rotate_points_about_joint(base_pts, eye_center, eye_pose)
            c_targets[gaze_key] = rot_pts - base_pts
        morphs_by_node[cornea_name] = c_targets

    return morphs_by_node
