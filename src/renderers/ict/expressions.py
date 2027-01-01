"""Anatomica Plan 2 (Phase 6) — Native ICT-FaceKit FACS exam morph targets & CN VII animation rig.

Builds compact, clip-free glTF morph targets directly from MIT USC-ICT/ICT-FaceKit's
hand-sculpted FACS blendshapes plus exact rigid eyeball/cornea joint rotations:
  - `blink_left` / `blink_right`: native `eyeBlink_L/R` (lids, lashes, occlusion, lacrimal fluid)
  - `smile_left` / `smile_right`: native `mouthSmile_L/R` + Duchenne `cheekSquint_L/R` + `mouthDimple_L/R`
  - `brow_left` / `brow_right`: native `browInnerUp_L/R` + `browOuterUp_L/R`
  - `jaw_open`: native `jawOpen` (skin, mandible teeth, gums, tongue & oral cavity move as one unit)
  - `gaze_left` / `gaze_right` / `gaze_up` / `gaze_down`: native `eyeLook*` eyelid tracking +
    rigid Rodrigues eyeball/iris/cornea rotation around deformed eye sphere pivots
  - `severity_mild` / `severity_severe`: live clinical intensity interpolation deltas
  - `pupil_dilate_left` / `pupil_dilate_right`: native `PupilDilate_L/R` for neuro/drug exams
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.renderers.ict.model import ICTModel
from src.renderers.ict.signs_geometry import (
    apply_ict_clinical_deformations,
    compute_ict_cn7_rig_gains,
)
from src.schema.trait_schema import TraitSchema

# 13 standard Anatomica exam targets (matching anatomica_viewer.js) + 2 bonus pupil targets
ICT_MORPH_TARGET_NAMES: Tuple[str, ...] = (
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
    "pupil_dilate_left",
    "pupil_dilate_right",
)

# Eyeball rigid rotation angles (radians, axis-angle (rx, ry, rz)) in ICT canonical space:
# +X = patient anatomical LEFT (viewer right), +Y = up, +Z = forward toward camera.
# Rotating (0, 0, +r) about +Y by +theta moves cornea toward +X (patient LEFT -> gaze_left).
# Rotating (0, 0, +r) about +X by -theta moves cornea toward +Y (UP -> gaze_up).
_ICT_GAZE_ROTATIONS: Dict[str, Tuple[float, float, float]] = {
    "gaze_left": (0.0, 0.27, 0.0),
    "gaze_right": (0.0, -0.27, 0.0),
    "gaze_up": (-0.19, 0.0, 0.0),
    "gaze_down": (0.21, 0.0, 0.0),
}

_ICT_GAZE_EYELID_FACS: Dict[str, Dict[str, float]] = {
    "gaze_left": {"eyeLookOut_L": 0.85, "eyeLookIn_R": 0.85},
    "gaze_right": {"eyeLookIn_L": 0.85, "eyeLookOut_R": 0.85},
    "gaze_up": {"eyeLookUp_L": 0.90, "eyeLookUp_R": 0.90},
    "gaze_down": {"eyeLookDown_L": 0.90, "eyeLookDown_R": 0.90},
}


def _rodrigues_matrix(rotvec: Tuple[float, float, float]) -> np.ndarray:
    """Convert a 3D axis-angle rotation vector (radians) to a 3x3 rotation matrix."""
    v = np.asarray(rotvec, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / theta
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rotate_points_about_pivot(
    points: np.ndarray,
    pivot: np.ndarray,
    rotvec: Tuple[float, float, float],
) -> np.ndarray:
    """Rigidly rotate `(N, 3)` points around `pivot` using Rodrigues rotation."""
    R = _rodrigues_matrix(rotvec)
    p = np.asarray(points, dtype=np.float64)
    c = np.asarray(pivot, dtype=np.float64).reshape(1, 3)
    return ((p - c) @ R.T + c).astype(np.float64)


def _zero_eyeballs_cm(delta_cm: np.ndarray, model: ICTModel) -> np.ndarray:
    """Zero out eyeball sphere vertices on facial/severity morphs to guarantee spherical integrity."""
    for key in ("left_eyeball", "right_eyeball"):
        idx = model.masks.get(key)
        if idx is not None and len(idx) > 0:
            delta_cm[idx] = 0.0
    return delta_cm


def _has_geometric_clinical_signs(params: Mapping[str, Any]) -> bool:
    weights = params.get("blendshape_weights") or {}
    if any(float(v) > 1e-6 for v in weights.values()):
        return True
    for eff in params.get("custom_3d_effects") or []:
        if str(eff.get("category", "")).lower() == "swelling":
            return True
    return False


def _scale_clinical_params(params: Mapping[str, Any], factor: float, max_w: float = 1.55) -> Dict[str, Any]:
    """Return a deep-copied clinical params dict with geometric sign weights scaled by `factor`."""
    scaled: Dict[str, Any] = {
        "material_tints": dict(params.get("material_tints") or {}),
        "blendshape_weights": {
            k: min(float(v) * factor, max_w)
            for k, v in (params.get("blendshape_weights") or {}).items()
        },
        "custom_3d_effects": [],
    }
    for eff in params.get("custom_3d_effects") or []:
        e_copy = copy.deepcopy(dict(eff))
        if str(e_copy.get("category", "")).lower() == "swelling":
            e_copy["intensity"] = min(float(e_copy.get("intensity", 0.78)) * factor, max_w)
        scaled["custom_3d_effects"].append(e_copy)
    return scaled


def build_ict_canonical_morphs_cm(
    model: ICTModel,
    verts_cm: np.ndarray,
    verts_pre_clinical_cm: np.ndarray,
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Compute all 15 ordered `(26719, 3)` float32 morph target deltas in physical cm."""
    v_cur = np.asarray(verts_cm, dtype=np.float64)
    v_pre = np.asarray(verts_pre_clinical_cm, dtype=np.float64)
    n_verts = model.canonical_vertex_count
    p_map: Mapping[str, Any] = params or {}
    clin_w = p_map.get("blendshape_weights") or {}

    deltas: Dict[str, np.ndarray] = {}

    # 1. Native unilateral blinks (prevent eyelid over-closure if severe ptosis already lowered lid)
    for side_key, facs_key, pt_key in (
        ("blink_left", "eyeBlink_L", "ptosis_left"),
        ("blink_right", "eyeBlink_R", "ptosis_right"),
    ):
        pt_w = float(clin_w.get(pt_key, 0.0))
        existing_blink = min(0.58 * pt_w, 0.72) if pt_w > 0.0 else 0.0
        rem_gain = float(np.clip(1.0 - existing_blink, 0.30, 1.0))
        d_blink = model.get_expression_delta(facs_key, rem_gain).astype(np.float64)
        deltas[side_key] = _zero_eyeballs_cm(d_blink, model).astype(np.float32)

    # 2. Native unilateral Duchenne smiles (mouthSmile + subtle cheekSquint + mouthDimple + cheekRaiser)
    for side_key, suf in (("smile_left", "L"), ("smile_right", "R")):
        smile_spec: Dict[str, float] = {
            f"mouthSmile_{suf}": 1.0,
            f"cheekSquint_{suf}": 0.30,
            f"mouthDimple_{suf}": 0.20,
        }
        if f"cheekRaiser_{suf}" in model.expression_index:
            smile_spec[f"cheekRaiser_{suf}"] = 0.14
        d_smile = model.combine_expression_deltas(smile_spec).astype(np.float64)
        deltas[side_key] = _zero_eyeballs_cm(d_smile, model).astype(np.float32)

    # 3. Native unilateral brow raises (browInnerUp + browOuterUp)
    for side_key, suf in (("brow_left", "L"), ("brow_right", "R")):
        d_brow = model.combine_expression_deltas(
            {
                f"browInnerUp_{suf}": 0.85,
                f"browOuterUp_{suf}": 0.80,
            }
        ).astype(np.float64)
        deltas[side_key] = _zero_eyeballs_cm(d_brow, model).astype(np.float32)

    # 4. Native jaw_open (skin, mandible teeth, gums/tongue & oral cavity deform coherently)
    d_jaw = model.get_expression_delta("jawOpen", 1.0).astype(np.float64)
    deltas["jaw_open"] = _zero_eyeballs_cm(d_jaw, model).astype(np.float32)

    # 5. Gaze left/right/up/down: native eyeLook* eyelid tracking + rigid Rodrigues eyeball rotation
    eb_l_idx = model.masks["left_eyeball"]
    eb_r_idx = model.masks["right_eyeball"]
    eye_l_pivot = v_cur[eb_l_idx].mean(axis=0)
    eye_r_pivot = v_cur[eb_r_idx].mean(axis=0)

    for gaze_key, rotvec in _ICT_GAZE_ROTATIONS.items():
        d_gaze = model.combine_expression_deltas(_ICT_GAZE_EYELID_FACS[gaze_key]).astype(np.float64)
        # Replace any residual eyeball delta with exact rigid rotation around deformed eye centers
        d_gaze[eb_l_idx] = rotate_points_about_pivot(v_cur[eb_l_idx], eye_l_pivot, rotvec) - v_cur[eb_l_idx]
        d_gaze[eb_r_idx] = rotate_points_about_pivot(v_cur[eb_r_idx], eye_r_pivot, rotvec) - v_cur[eb_r_idx]
        deltas[gaze_key] = d_gaze.astype(np.float32)

    # 6. Severity Mild / Severe live clinical intensity morphs
    if _has_geometric_clinical_signs(p_map):
        v_mild, _ = apply_ict_clinical_deformations(v_pre, model, _scale_clinical_params(p_map, 0.35))
        v_severe, _ = apply_ict_clinical_deformations(v_pre, model, _scale_clinical_params(p_map, 1.45))
        d_mild = v_mild.astype(np.float64) - v_cur
        d_severe = v_severe.astype(np.float64) - v_cur
        deltas["severity_mild"] = _zero_eyeballs_cm(d_mild, model).astype(np.float32)
        deltas["severity_severe"] = _zero_eyeballs_cm(d_severe, model).astype(np.float32)
    else:
        deltas["severity_mild"] = np.zeros((n_verts, 3), dtype=np.float32)
        deltas["severity_severe"] = np.zeros((n_verts, 3), dtype=np.float32)

    # 7. Bonus neurological pupil dilation targets (PupilDilate_L/R)
    for side_key, facs_key in (
        ("pupil_dilate_left", "PupilDilate_L"),
        ("pupil_dilate_right", "PupilDilate_R"),
    ):
        if facs_key in model.expression_index:
            deltas[side_key] = model.get_expression_delta(facs_key, 1.0).astype(np.float32)
        else:
            deltas[side_key] = np.zeros((n_verts, 3), dtype=np.float32)

    # Return strictly in canonical ICT_MORPH_TARGET_NAMES order
    return {name: deltas[name] for name in ICT_MORPH_TARGET_NAMES}


def compute_ict_scene_morph_targets(
    model: ICTModel,
    canonical_morphs_cm: Mapping[str, np.ndarray],
    *,
    cornea_orig_by_node: Optional[Mapping[str, np.ndarray]] = None,
    lacrimal_orig_by_node: Optional[Mapping[str, np.ndarray]] = None,
    eyebrow_attachment: Optional[Any] = None,
    beard_attachment: Optional[Any] = None,
    verts_cm: Optional[np.ndarray] = None,
    clinical_bindings_by_node: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray]]] = None,
    include_oral_cavity: bool = True,
    target_order: Sequence[str] = ICT_MORPH_TARGET_NAMES,
    nonzero_eps: float = 5e-4,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Project canonical `(26719, 3)` FACS deltas onto every animated node in the ICT scene.

    Invariants:
      - `M_Face` always carries the full ordered `ICT_MORPH_TARGET_NAMES` list (15 targets)
        for deterministic glTF `targetNames` indexing and zero-drift inspection.
      - `hair_cards` and `shirt_bust` are strictly omitted (0.0 cm jaw/smile movement).
      - Cornea caps, split lacrimal halves, oral pharyngeal cap, eyebrows, and skin-conforming
        wet secretion / bleeding films receive exact co-registered morph deltas.
    """
    morphs_by_node: Dict[str, Dict[str, np.ndarray]] = {}
    ordered_names = [name for name in target_order if name in canonical_morphs_cm]

    # 1. Native ICT submeshes
    for mat_name in model.material_names:
        if mat_name == "M_LacrimalFluid" and lacrimal_orig_by_node:
            # Split unilateral lacrimal nodes handled in step 2
            continue
        node_targets: Dict[str, np.ndarray] = {}
        keep_all = mat_name == "M_Face"
        for t_name in ordered_names:
            sub_d = model.project_delta_to_submesh(mat_name, canonical_morphs_cm[t_name], viewer_space=True)
            if keep_all or float(np.max(np.abs(sub_d))) > nonzero_eps:
                node_targets[t_name] = sub_d
        if node_targets:
            morphs_by_node[mat_name] = node_targets

    # 2. Split unilateral M_LacrimalFluidLeft / M_LacrimalFluidRight nodes
    if lacrimal_orig_by_node:
        for lac_node, s_orig in lacrimal_orig_by_node.items():
            node_targets = {}
            for t_name in ordered_names:
                sd = model.delta_to_viewer_space(canonical_morphs_cm[t_name][s_orig])
                if float(np.max(np.abs(sd))) > nonzero_eps:
                    node_targets[t_name] = sd
            if node_targets:
                morphs_by_node[lac_node] = node_targets

    # 3. Convex corneal specular domes (rigidly rotate with eye gaze morphs!)
    if cornea_orig_by_node:
        for c_node, c_orig in cornea_orig_by_node.items():
            c_targets: Dict[str, np.ndarray] = {}
            for t_name in ordered_names:
                cd = model.delta_to_viewer_space(canonical_morphs_cm[t_name][c_orig])
                if float(np.max(np.abs(cd))) > nonzero_eps:
                    c_targets[t_name] = cd
            if c_targets:
                morphs_by_node[c_node] = c_targets

    # 4. Sealed dark pharyngeal throat cap behind M_GumsTongue
    if include_oral_cavity:
        cap_targets: Dict[str, np.ndarray] = {}
        for t_name in ordered_names:
            cap_d = model.project_delta_to_oral_cavity_shell(
                canonical_morphs_cm[t_name], viewer_space=True, pharyngeal_cap_only=True
            )
            if float(np.max(np.abs(cap_d))) > nonzero_eps:
                cap_targets[t_name] = cap_d
        if cap_targets:
            morphs_by_node["M_OralCavity"] = cap_targets

    # 5. Fitted fuller 3D eyebrows (track brow raises + clinical severity shifts)
    if eyebrow_attachment is not None:
        brow_targets: Dict[str, np.ndarray] = {}
        for t_name in ("brow_left", "brow_right", "severity_mild", "severity_severe"):
            if t_name in canonical_morphs_cm:
                bd = model.delta_to_viewer_space(eyebrow_attachment.project_delta(canonical_morphs_cm[t_name]))
                if float(np.max(np.abs(bd))) > nonzero_eps:
                    brow_targets[t_name] = bd
        if brow_targets:
            morphs_by_node["eyebrow_cards"] = brow_targets

    # 5b. Fitted domain-split facial hair / beard cards (track jaw_open, smile_left/right, severity)
    if beard_attachment is not None:
        beard_targets: Dict[str, np.ndarray] = {}
        base_beard_cm = (
            beard_attachment.evaluate(verts_cm) if verts_cm is not None else None
        )
        for t_name in ordered_names:
            d_cm = canonical_morphs_cm[t_name]
            if base_beard_cm is not None and verts_cm is not None:
                bd_cm = beard_attachment.evaluate(verts_cm + d_cm) - base_beard_cm
            else:
                bd_cm = beard_attachment.project_delta(d_cm)
            bd_vw = model.delta_to_viewer_space(bd_cm)
            if float(np.max(np.abs(bd_vw))) > nonzero_eps:
                beard_targets[t_name] = bd_vw
        if beard_targets:
            morphs_by_node["beard_cards"] = beard_targets

    # 6. Skin-conforming wet secretion films & glossy bleeding laceration meshes
    if clinical_bindings_by_node:
        for cm_name, (b_ids, b_ws) in clinical_bindings_by_node.items():
            cm_targets: Dict[str, np.ndarray] = {}
            for t_name in ordered_names:
                d_cm = canonical_morphs_cm[t_name]
                d_bind = np.sum(d_cm[b_ids] * b_ws[:, :, None], axis=1)
                d_vw = model.delta_to_viewer_space(d_bind)
                if float(np.max(np.abs(d_vw))) > nonzero_eps:
                    cm_targets[t_name] = d_vw
            if cm_targets:
                morphs_by_node[cm_name] = cm_targets

    return morphs_by_node


def build_ict_clinical_animation_profile(
    schema: TraitSchema,
    params: Mapping[str, Any],
    verts_cm: np.ndarray,
    model: ICTModel,
) -> Dict[str, Any]:
    """Compute sign-aware CN VII palsy / ptosis gains and viewer-space joint pivots for Three.js."""
    cn7 = compute_ict_cn7_rig_gains(params)
    v_cur = np.asarray(verts_cm, dtype=np.float32)

    # Compute accurate deformed viewer-space pivots for future Phase 7 Nursing animations & gaze checks
    eye_l_cm = v_cur[model.masks["left_eyeball"]].mean(axis=0)
    eye_r_cm = v_cur[model.masks["right_eyeball"]].mean(axis=0)

    def _to_vw_list(pt_cm: np.ndarray) -> list[float]:
        vw = model.to_viewer_space(pt_cm)
        return [round(float(x), 5) for x in vw]

    joints_vw: Dict[str, list[float]] = {
        "neck": _to_vw_list(model.joint_pivots["neck"]),
        "head": _to_vw_list(model.joint_pivots["head"]),
        "jaw": _to_vw_list(model.joint_pivots["jaw"]),
        "left_eye": _to_vw_list(eye_l_cm),
        "right_eye": _to_vw_list(eye_r_cm),
    }

    return {
        "target_names": list(ICT_MORPH_TARGET_NAMES),
        **cn7,
        "has_severity_deltas": bool(_has_geometric_clinical_signs(params)),
        "signs_summary": [
            {
                "sign": sg.sign,
                "severity": sg.severity.value,
                "laterality": sg.laterality.value if sg.laterality else None,
            }
            for sg in (schema.signs or [])
        ],
        "joints": joints_vw,
    }
