"""Anatomica Plan 2 (Phase 5) — Clinical signs geometry, CN VII gains, wet secretions & custom cues for ICT-FaceKit.

Maps all 11 standardized clinical signs (`config/signs.json`) and 5 open-ended `custom_cues`
categories (`swelling`, `scar`, `bleeding`, `bruise`, `rash`) onto ICT-FaceKit's unified 26,719-vertex
studio mesh with:
  - Native FACS blendshape driving for `ptosis` (`eyeBlink_L/R`), `facial_droop` (`mouthFrown_L/R`,
    `mouthLowerDown_L/R`, `browDown_L/R`), and `periorbital_edema` (`eyeSquint_L/R`).
  - Zero eyeball distortion (strict ocular cluster exclusion for direct skin sculpts).
  - Skin-conforming translucent wet secretion films for `epiphora`, `rhinorrhea`, and `diaphoresis`
    (completely replacing symmetric floating "nose-ring" spheres under the septum).
  - Strict anatomical laterality (`+X` = patient LEFT, `-X` = patient RIGHT).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from src.renderers.flame.model import map_schema_to_parameters
from src.renderers.ict.model import ICTModel
from src.renderers.ict.sculpt import _ocular_vertex_clusters, _smoothstep
from src.schema.trait_schema import TraitSchema

# Type alias for `(node_name, trimesh_obj, optional_(bind_orig_v, bind_weights))`
ICTClinicalMeshEntry = Tuple[str, trimesh.Trimesh, Optional[Tuple[np.ndarray, np.ndarray]]]


def map_ict_clinical_parameters(schema: TraitSchema) -> Dict[str, Any]:
    """Translate TraitSchema into deterministic clinical sign tints, weights, and custom cues."""
    return map_schema_to_parameters(schema)


def has_active_clinical_effects(params: Optional[Mapping[str, Any]]) -> bool:
    """Return True if any standardized clinical sign or supported custom cue is active."""
    if not params:
        return False
    tints = params.get("material_tints") or {}
    if any(float(v) > 1e-6 for v in tints.values()):
        return True
    weights = params.get("blendshape_weights") or {}
    if any(float(v) > 1e-6 for v in weights.values()):
        return True
    if params.get("custom_3d_effects"):
        return True
    return False


def compute_ict_cn7_rig_gains(params: Mapping[str, Any]) -> Dict[str, float]:
    """Compute sign-aware CN VII palsy / ptosis animation attenuation gains."""
    w = params.get("blendshape_weights") or {}
    droop_l = float(w.get("facial_droop_left", 0.0))
    droop_r = float(w.get("facial_droop_right", 0.0))
    ptosis_l = float(w.get("ptosis_left", 0.0))
    ptosis_r = float(w.get("ptosis_right", 0.0))

    return {
        "smile_left_gain": round(float(np.clip(1.0 - 1.35 * droop_l, 0.0, 1.0)), 4),
        "smile_right_gain": round(float(np.clip(1.0 - 1.35 * droop_r, 0.0, 1.0)), 4),
        "brow_left_gain": round(float(np.clip(1.0 - 1.20 * droop_l, 0.0, 1.0)), 4),
        "brow_right_gain": round(float(np.clip(1.0 - 1.20 * droop_r, 0.0, 1.0)), 4),
        "blink_left_gain": round(
            float(min(np.clip(1.0 - 0.50 * droop_l, 0.45, 1.0), np.clip(1.0 - 0.60 * ptosis_l, 0.30, 1.0))), 4
        ),
        "blink_right_gain": round(
            float(min(np.clip(1.0 - 0.50 * droop_r, 0.45, 1.0), np.clip(1.0 - 0.60 * ptosis_r, 0.30, 1.0))), 4
        ),
    }


def resolve_ict_cue_anchors(
    verts_cm: np.ndarray,
    model: ICTModel,
    region: str,
    laterality: Optional[str],
) -> List[Tuple[float, float, float, float, float]]:
    """Return `[(cx, cy, rx, ry, side_sign), ...]` anchors in ICT canonical cm space.

    Convention: `+X` is patient anatomical LEFT, `-X` is patient anatomical RIGHT.
    """
    lm = model.masks["landmarks_68"]
    eye_l = verts_cm[model.masks["left_eyeball"]].mean(axis=0)
    eye_r = verts_cm[model.masks["right_eyeball"]].mean(axis=0)
    eye_x = float(0.5 * (abs(eye_l[0]) + abs(eye_r[0])))
    eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
    lip_y = float(verts_cm[model.masks["lips"], 1].mean())
    chin_y = float(verts_cm[lm[8], 1])
    nose_tip_y = float(verts_cm[lm[30], 1])
    scale = float(np.clip(eye_x / 3.12, 0.65, 1.35))

    paired_regions = {"cheek", "under_eye", "eye", "jaw", "temple"}
    if laterality == "left":
        sides = [1.0]
    elif laterality == "right":
        sides = [-1.0]
    elif laterality == "bilateral" or region in paired_regions:
        sides = [1.0, -1.0]
    else:
        sides = [0.0]

    anchors: List[Tuple[float, float, float, float, float]] = []
    for s in sides:
        if region == "cheek":
            anchors.append((s * (eye_x + 1.05 * scale), 0.5 * (eye_y + lip_y) - 0.55 * scale, 2.25 * scale, 2.05 * scale, s))
        elif region == "under_eye":
            anchors.append((s * eye_x, eye_y - 1.75 * scale, 1.55 * scale, 0.95 * scale, s))
        elif region == "eye":
            anchors.append((s * eye_x, eye_y - 0.10 * scale, 1.65 * scale, 1.20 * scale, s))
        elif region == "jaw":
            anchors.append((s * (eye_x + 1.60 * scale), lip_y - 1.05 * scale, 2.15 * scale, 1.95 * scale, s))
        elif region == "temple":
            anchors.append((s * (eye_x + 2.65 * scale), eye_y + 1.25 * scale, 1.65 * scale, 1.65 * scale, s))
        elif region == "forehead":
            cx = s * 2.15 * scale if s != 0.0 else 0.0
            anchors.append((cx, eye_y + 4.05 * scale, (2.45 if s == 0.0 else 1.85) * scale, 1.55 * scale, s))
        elif region == "nose":
            anchors.append((s * 0.55 * scale, nose_tip_y + 0.15 * scale, 1.05 * scale, 1.45 * scale, s))
        elif region == "lips":
            cx = s * 1.15 * scale if s != 0.0 else 0.0
            anchors.append((cx, lip_y, (1.75 if s == 0.0 else 1.15) * scale, 0.95 * scale, s))
        elif region == "chin":
            anchors.append((s * 0.75 * scale, chin_y + 1.05 * scale, 1.85 * scale, 1.45 * scale, s))
        elif region == "neck":
            anchors.append((s * 1.85 * scale, chin_y - 3.25 * scale, 2.25 * scale, 2.25 * scale, s))
        else:
            cx = s * (eye_x + 0.25 * scale) if s != 0.0 else 0.0
            anchors.append((cx, 0.5 * (eye_y + lip_y) - 0.50 * scale, 2.65 * scale, 2.65 * scale, s))
    return anchors


def apply_ict_clinical_deformations(
    verts_cm: np.ndarray,
    model: ICTModel,
    params: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply native FACS clinical signs and localized C1-smooth skin sculpts in canonical cm space.

    Returns `(deformed_verts_cm_float32, diagnostics_dict)` without mutating `verts_cm`.
    """
    if not has_active_clinical_effects(params):
        return np.asarray(verts_cm, dtype=np.float32).copy(), {"facs_weights": {}, "applied": False}

    v = np.asarray(verts_cm, dtype=np.float64).copy()
    weights = params.get("blendshape_weights") or {}
    effects = list(params.get("custom_3d_effects") or [])

    # 1. Native FACS blendshapes (deform eyelids, lashes, lacrimal fluid & occlusion coherently)
    facs_weights: Dict[str, float] = {}
    ptosis_l = float(weights.get("ptosis_left", 0.0))
    ptosis_r = float(weights.get("ptosis_right", 0.0))
    droop_l = float(weights.get("facial_droop_left", 0.0))
    droop_r = float(weights.get("facial_droop_right", 0.0))
    edema_w = float(weights.get("periorbital_edema", 0.0))

    if ptosis_l > 0.0:
        facs_weights["eyeBlink_L"] = min(0.58 * ptosis_l, 0.72)
    if ptosis_r > 0.0:
        facs_weights["eyeBlink_R"] = min(0.58 * ptosis_r, 0.72)

    if droop_l > 0.0:
        dl = min(droop_l, 1.3)
        facs_weights["mouthFrown_L"] = 0.62 * dl
        facs_weights["mouthLowerDown_L"] = 0.32 * dl
        facs_weights["browDown_L"] = 0.36 * dl
    if droop_r > 0.0:
        dr = min(droop_r, 1.3)
        facs_weights["mouthFrown_R"] = 0.62 * dr
        facs_weights["mouthLowerDown_R"] = 0.32 * dr
        facs_weights["browDown_R"] = 0.36 * dr

    if edema_w > 0.0:
        ew = min(edema_w, 1.2)
        facs_weights["eyeSquint_L"] = 0.38 * ew
        facs_weights["eyeSquint_R"] = 0.38 * ew
        facs_weights["eyeBlink_L"] = min(max(facs_weights.get("eyeBlink_L", 0.0), 0.16 * ew), 0.72)
        facs_weights["eyeBlink_R"] = min(max(facs_weights.get("eyeBlink_R", 0.0), 0.16 * ew), 0.72)

    if facs_weights:
        v += model.combine_expression_deltas(facs_weights).astype(np.float64)

    # 2. Build outer-skin mask strictly excluding ocular/eyeball/teeth/gums clusters
    _, _, both_oc = _ocular_vertex_clusters(model)
    skin_mask = np.zeros(len(v), dtype=bool)
    skin_mask[model.masks["face"]] = True
    skin_mask[model.masks["backhead_outer"]] = True
    skin_mask[both_oc] = False
    for oral_key in ("M_Teeth", "M_GumsTongue"):
        if oral_key in model.submeshes:
            skin_mask[model.submeshes[oral_key].orig_v] = False

    nose_protect = np.ones(len(v), dtype=np.float64)
    if "nose" in model.masks:
        nose_protect[model.masks["nose"]] = 0.0

    lip_bool = np.zeros(len(v), dtype=bool)
    lips_idx = model.masks.get("lips", np.array([], dtype=np.int32))
    if len(lips_idx) > 0:
        lip_bool[lips_idx] = True

    eye_l_c = v[model.masks["left_eyeball"]].mean(axis=0)
    eye_r_c = v[model.masks["right_eyeball"]].mean(axis=0)
    lm = model.masks["landmarks_68"]

    # 3. Facial droop localized lower-face / commissure sag + mild lower-lid laxity
    for side_sign, dw, corner_lm, lid_key, eye_c in (
        (1.0, droop_l, lm[54], "left_eyelid", eye_l_c),
        (-1.0, droop_r, lm[48], "right_eyelid", eye_r_c),
    ):
        if dw <= 0.0:
            continue
        corner = v[corner_lm]
        cx = float(corner[0]) + side_sign * 0.55
        cy = float(corner[1]) - 0.25
        side_gate = _smoothstep(0.15, 1.35, side_sign * v[:, 0])
        front_gate = _smoothstep(5.5, 7.2, v[:, 2])
        gauss = np.exp(-(((v[:, 0] - cx) / 2.55) ** 2 + ((v[:, 1] - cy) / 2.20) ** 2))
        env = gauss * side_gate * front_gate * nose_protect * skin_mask.astype(np.float64)
        v[:, 1] -= 0.54 * dw * env
        v[:, 2] -= 0.10 * dw * env

        lid_idx = model.masks.get(lid_key, np.array([], dtype=np.int32))
        if len(lid_idx) > 0:
            lv = v[lid_idx]
            low_w = _smoothstep(eye_c[1] - 0.10, eye_c[1] - 0.70, lv[:, 1]) * _smoothstep(eye_c[2] + 0.3, eye_c[2] + 1.2, lv[:, 2])
            lid_safe = ~np.isin(lid_idx, both_oc)
            v[lid_idx[lid_safe], 1] -= 0.14 * dw * low_w[lid_safe]

    # 4. Periorbital edema localized upper/lower orbital puffiness (zero eyeball distortion)
    if edema_w > 0.0:
        for eye_c in (eye_l_c, eye_r_c):
            sx = v[:, 0] - eye_c[0]
            sy = v[:, 1] - eye_c[1]
            front_e = _smoothstep(eye_c[2] - 0.2, eye_c[2] + 1.0, v[:, 2]) * skin_mask.astype(np.float64)
            lower_puff = np.exp(-(((sx) / 1.95) ** 2 + ((sy + 1.15) / 0.78) ** 2)) * front_e
            upper_puff = np.exp(-(((sx) / 1.80) ** 2 + ((sy - 0.95) / 0.65) ** 2)) * front_e
            v[:, 2] += 0.52 * edema_w * lower_puff + 0.38 * edema_w * upper_puff
            v[:, 1] -= 0.14 * edema_w * lower_puff + 0.09 * edema_w * upper_puff

    # 5. Open-ended custom_cues: `swelling` smooth volume expansion
    for eff in effects:
        if eff.get("category") != "swelling":
            continue
        region = str(eff.get("region", "face")).lower()
        laterality = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        anchors = resolve_ict_cue_anchors(v, model, region, laterality)

        allow = skin_mask.astype(np.float64)
        if region == "lips":
            allow = allow * lip_bool.astype(np.float64)
        else:
            if len(lips_idx) > 0:
                lv = v[lips_idx]
                lx_span = max(float(np.max(np.abs(lv[:, 0]))), 2.3)
                ly_mid = float(lv[:, 1].mean())
                ly_half = max(float(np.ptp(lv[:, 1]) * 0.5), 0.9)
                dx_lip = np.maximum(0.0, np.abs(v[:, 0]) - (lx_span + 0.25))
                dy_lip = np.maximum(0.0, np.abs(v[:, 1] - ly_mid) - (ly_half + 0.25))
                allow = allow * _smoothstep(0.0, 1.35, np.hypot(dx_lip, dy_lip))
            if region != "nose":
                allow = allow * nose_protect

        front_g = _smoothstep(2.8, 5.2, v[:, 2])
        for cx, cy, rx, ry, side_sign in anchors:
            if side_sign != 0.0:
                side_g = _smoothstep(0.18, 1.10, side_sign * v[:, 0])
            else:
                side_g = np.ones(len(v), dtype=np.float64)
            # Slightly broader vertical envelope for cheek/jaw swelling avoids horizontal crease shadow
            eff_ry = ry * (1.18 if region in ("cheek", "jaw") else 1.0)
            gauss = np.exp(-(((v[:, 0] - cx) / max(rx, 0.2)) ** 2 + ((v[:, 1] - cy) / max(eff_ry, 0.2)) ** 2))
            puff_w = gauss * side_g * front_g * allow
            if region in ("cheek", "jaw", "temple", "face") and side_sign != 0.0:
                v[:, 0] += side_sign * 0.88 * intensity * puff_w
                v[:, 2] += 0.72 * intensity * puff_w
            elif region == "lips":
                v[:, 2] += 0.58 * intensity * puff_w
                v[:, 1] += 0.14 * intensity * puff_w * np.tanh((v[:, 1] - cy) / 0.35)
            else:
                v[:, 2] += 0.72 * intensity * puff_w
                if side_sign != 0.0:
                    v[:, 0] += side_sign * 0.38 * intensity * puff_w

    return v.astype(np.float32), {"facs_weights": facs_weights, "applied": True}


# ---------------------------------------------------------------------------
# Skin-conforming translucent wet films & glossy laceration geometry
# ---------------------------------------------------------------------------


def _build_face_surface_kdtree(
    model: ICTModel,
    verts_cm: np.ndarray,
    welded_normals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, cKDTree]:
    f_orig = model.submeshes["M_Face"].orig_v
    f_pts = verts_cm[f_orig].astype(np.float32)
    f_nrm = welded_normals[f_orig].astype(np.float32)
    # Keep front-facing hemisphere so rear scalp never captures front projections
    front = f_pts[:, 2] > 2.0
    f_orig_f = f_orig[front]
    f_pts_f = f_pts[front]
    f_nrm_f = f_nrm[front]
    return f_orig_f, f_pts_f, f_nrm_f, cKDTree(f_pts_f[:, :2])


def _project_xy_idw(
    px: float,
    py: float,
    f_pts: np.ndarray,
    f_nrm: np.ndarray,
    f_orig: np.ndarray,
    tree_xy: cKDTree,
    k: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project `(px, py)` onto front M_Face surface returning `(pos, nrm, orig_v_k, weights_k)`."""
    dists, idx = tree_xy.query([px, py], k=k)
    dists = np.atleast_1d(np.asarray(dists, dtype=np.float32))
    idx = np.atleast_1d(np.asarray(idx, dtype=np.int32))
    w = 1.0 / np.maximum(dists, 1e-3)
    w /= np.sum(w)
    pos = np.sum(f_pts[idx] * w[:, None], axis=0)
    nrm = np.sum(f_nrm[idx] * w[:, None], axis=0)
    n_len = float(np.linalg.norm(nrm))
    nrm = nrm / n_len if n_len > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    # Guard against deep nasal concavity behind bridge
    if nrm[2] < 0.05:
        nrm = np.array([nrm[0] * 0.4, nrm[1] * 0.4, 0.9], dtype=np.float32)
        nrm /= float(np.linalg.norm(nrm))
    return pos.astype(np.float32), nrm.astype(np.float32), f_orig[idx].astype(np.int32), w.astype(np.float32)


def _compute_mesh_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float32)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-9, vn / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(
        np.float32
    )


def _create_conforming_patch_mesh(
    centerline_xy: np.ndarray,
    half_widths_cm: np.ndarray,
    peak_thickness_cm: float,
    f_pts: np.ndarray,
    f_nrm: np.ndarray,
    f_orig: np.ndarray,
    tree_xy: cKDTree,
    model: ICTModel,
    material: PBRMaterial,
    material_tag: str,
    *,
    n_across: int = 9,
    edge_clearance_cm: float = 0.004,
    bulbous_tip: bool = False,
) -> Tuple[trimesh.Trimesh, Tuple[np.ndarray, np.ndarray]]:
    """Create a smooth convex semicircular liquid dome mesh with morph-target bindings."""
    n_along = len(centerline_xy)
    verts_cm: List[np.ndarray] = []
    uvs: List[List[float]] = []
    bind_ids: List[np.ndarray] = []
    bind_ws: List[np.ndarray] = []

    across_u = np.linspace(-1.0, 1.0, n_across)
    for i in range(n_along):
        t = i / max(n_along - 1, 1)
        if i == 0:
            tan = centerline_xy[1] - centerline_xy[0]
        elif i == n_along - 1:
            tan = centerline_xy[-1] - centerline_xy[-2]
        else:
            tan = centerline_xy[i + 1] - centerline_xy[i - 1]
        t_len = float(np.hypot(tan[0], tan[1]))
        perp = np.array([-tan[1] / t_len, tan[0] / t_len], dtype=np.float32) if t_len > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)

        hw = float(half_widths_cm[i])
        long_env = float(np.sin(np.pi * np.clip(t, 0.0, 1.0)) ** 0.50)
        thick_mult = 1.0
        if bulbous_tip and t >= 0.72:
            # Realistic teardrop bead bulge peaking near t=0.88 then rounding smoothly to 0 at t=1.0
            bulge = float(np.exp(-(((t - 0.88) / 0.085) ** 2)))
            hw *= 1.0 + 0.45 * bulge
            thick_mult = 1.0 + 0.35 * bulge
            # Keep smooth rounded closure at final tip
            end_fade = float(np.clip((1.0 - t) / 0.12, 0.0, 1.0) ** 0.65)
            long_env = max(long_env, 0.88 * bulge * end_fade)

        for j, u in enumerate(across_u):
            xy = centerline_xy[i] + perp * (u * hw)
            p_surf, n_surf, ids_k, ws_k = _project_xy_idw(float(xy[0]), float(xy[1]), f_pts, f_nrm, f_orig, tree_xy)
            # Semicircular convex dome fans normals +/-65 deg so pure-specular highlights gleam cleanly
            cross_env = float(np.sqrt(max(0.0, 1.0 - float(u * u))))
            thick = float(edge_clearance_cm) + float(peak_thickness_cm) * thick_mult * long_env * cross_env
            verts_cm.append(p_surf + n_surf * thick)
            uvs.append([j / max(n_across - 1, 1), t])
            bind_ids.append(ids_k)
            bind_ws.append(ws_k)

    faces: List[List[int]] = []
    for i in range(n_along - 1):
        for j in range(n_across - 1):
            a = i * n_across + j
            b = a + 1
            c = a + n_across
            d = c + 1
            faces.append([a, c, d])
            faces.append([a, d, b])

    v_vw = model.to_viewer_space(np.asarray(verts_cm, dtype=np.float32))
    f_arr = np.asarray(faces, dtype=np.int32)
    v_nrm = _compute_mesh_vertex_normals(v_vw, f_arr)
    tm = trimesh.Trimesh(
        vertices=v_vw,
        faces=f_arr,
        vertex_normals=v_nrm,
        visual=TextureVisuals(uv=np.asarray(uvs, dtype=np.float32), material=material),
        process=False,
    )
    tm.metadata["anatomica_material"] = material_tag
    return tm, (np.asarray(bind_ids, dtype=np.int32), np.asarray(bind_ws, dtype=np.float32))


def _create_flattened_bead_mesh(
    px: float,
    py: float,
    radius_cm: float,
    flatten_n: float,
    f_pts: np.ndarray,
    f_nrm: np.ndarray,
    f_orig: np.ndarray,
    tree_xy: cKDTree,
    model: ICTModel,
    material: PBRMaterial,
    material_tag: str,
    *,
    elongation_y: float = 1.18,
) -> Tuple[trimesh.Trimesh, Tuple[np.ndarray, np.ndarray]]:
    """Create a tiny flattened skin-hugging bead oriented strictly along local outward skin normal."""
    p_surf, n_surf, ids_k, ws_k = _project_xy_idw(px, py, f_pts, f_nrm, f_orig, tree_xy)
    ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    tangent = np.cross(ref_up, n_surf)
    t_norm = float(np.linalg.norm(tangent))
    if t_norm < 1e-4:
        tangent = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        tangent /= t_norm
    bitan = np.cross(n_surf, tangent)

    sph = trimesh.creation.icosphere(subdivisions=2, radius=float(radius_cm))
    lv = sph.vertices.astype(np.float32)
    # Transform local ellipse (tangent, elongated bitangent, flattened outward normal)
    pts_cm = (
        p_surf[None, :]
        + n_surf[None, :] * (float(radius_cm) * float(flatten_n) * 0.45)
        + lv[:, 0:1] * tangent[None, :] * 0.88
        + lv[:, 1:2] * bitan[None, :] * float(elongation_y)
        + lv[:, 2:3] * n_surf[None, :] * float(flatten_n)
    )
    v_vw = model.to_viewer_space(pts_cm.astype(np.float32))
    tm = trimesh.Trimesh(
        vertices=v_vw,
        faces=sph.faces.astype(np.int32),
        visual=TextureVisuals(uv=np.zeros((len(v_vw), 2), dtype=np.float32), material=material),
        process=False,
    )
    tm.metadata["anatomica_material"] = material_tag
    n_v = len(v_vw)
    bind_ids = np.repeat(ids_k[None, :], n_v, axis=0)
    bind_ws = np.repeat(ws_k[None, :], n_v, axis=0)
    return tm, (bind_ids, bind_ws)


def _make_feathered_wet_film_texture(size: int = 128) -> "Image.Image":
    """Soft alpha-feathered crystal-clear water meniscus texture (zero chalky white tape edges)."""
    from PIL import Image

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1) * 2.0 - 1.0  # -1..+1 across ribbon
    v = yy / max(size - 1, 1)              # 0 (top) .. 1 (bottom tip)
    # Cross-section softly vanishes at edges; faint bright rim catches specular light
    cross = np.clip(1.0 - u * u, 0.0, 1.0) ** 1.35
    long_env = np.clip(np.sin(v * np.pi), 0.0, 1.0) ** 0.75
    rim_glint = np.exp(-(((np.abs(u) - 0.58) / 0.18) ** 2)) * 0.35
    drop_pool = np.exp(-(((v - 0.82) / 0.16) ** 2)) * 0.30
    alpha = np.clip((0.10 + rim_glint * 0.16 + drop_pool * 0.14) * cross * long_env, 0.0, 0.24)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = 242
    rgba[..., 1] = 248
    rgba[..., 2] = 255
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def build_ict_wet_secretion_meshes(
    model: ICTModel,
    verts_cm: np.ndarray,
    welded_normals: np.ndarray,
    params: Mapping[str, Any],
) -> List[ICTClinicalMeshEntry]:
    """Build pure-specular, zero-chalk skin-conforming clear liquid films (ZERO symmetric nose-ring beads)."""
    tints = params.get("material_tints") or {}
    ep_l = float(tints.get("epiphora_left", 0.0))
    ep_r = float(tints.get("epiphora_right", 0.0))
    rhino = float(tints.get("rhinorrhea_level", 0.0))
    diaph = float(tints.get("diaphoresis_level", 0.0))

    if ep_l < 0.25 and ep_r < 0.25 and rhino < 0.25 and diaph < 0.45:
        return []

    f_orig, f_pts, f_nrm, tree_xy = _build_face_surface_kdtree(model, verts_cm, welded_normals)
    lm = model.masks["landmarks_68"]
    eye_l = verts_cm[model.masks["left_eyeball"]].mean(axis=0)
    eye_r = verts_cm[model.masks["right_eyeball"]].mean(axis=0)
    scale = float(np.clip(0.5 * (abs(eye_l[0]) + abs(eye_r[0])) / 3.12, 0.65, 1.35))

    # Pure-specular clear liquid (black diffuse + AdditiveBlending in Three.js -> ZERO milky chalk!)
    wet_mat = PBRMaterial(
        name="mat_wet_film",
        baseColorFactor=[0, 0, 0, 235],
        alphaMode="BLEND",
        metallicFactor=0.0,
        roughnessFactor=0.015,
    )

    entries: List[ICTClinicalMeshEntry] = []

    # 1. Epiphora (active at mild >= 0.25, moderate, and severe):
    #    (a) Glistening curved lower-lid pooled tear meniscus rim
    #    (b) Asymmetric glistening cheek tear rivulet with rounded teardrop tip
    for side_name, side_sign, ep_w, phase, len_mult in (
        ("left", 1.0, ep_l, 0.0, 1.00),
        ("right", -1.0, ep_r, 1.7, 0.84),
    ):
        if ep_w < 0.25:
            continue
        eye_c = eye_l if side_sign > 0 else eye_r

        # (a) Lower-lid pooled tear meniscus hugging eyelid rim
        s_u = np.linspace(-0.55, 0.85, 12, dtype=np.float32)  # medial-biased pool
        rx_vals = eye_c[0] + side_sign * s_u * 1.15 * scale
        ry_vals = eye_c[1] - (0.60 - 0.14 * (s_u ** 2)) * scale
        rim_line = np.stack([rx_vals, ry_vals], axis=1).astype(np.float32)
        rim_hw = np.full(len(s_u), (0.095 + 0.032 * min(ep_w, 1.0)) * scale, dtype=np.float32)
        rim_peak = min((0.042 + 0.018 * min(ep_w, 1.0)) * scale, 0.064 * scale)
        rim_tm, rim_bind = _create_conforming_patch_mesh(
            rim_line,
            rim_hw,
            rim_peak,
            f_pts,
            f_nrm,
            f_orig,
            tree_xy,
            model,
            wet_mat,
            "wet_film",
            n_across=9,
            edge_clearance_cm=0.004,
            bulbous_tip=False,
        )
        entries.append((f"ict_epiphora_{side_name}_rim", rim_tm, rim_bind))

        # (b) Asymmetric overflowing tear rivulet with convex rounded teardrop tip
        if ep_w >= 0.30:
            y_top = float(eye_c[1]) - 0.56 * scale
            # Short brimming drop at mild (0.35), meandering cheek rivulet at moderate/severe
            y_len = (0.72 + 2.35 * min(ep_w, 1.05)) * len_mult * scale
            ys = np.linspace(y_top, y_top - y_len, 16, dtype=np.float32)
            xs = side_sign * (
                abs(float(eye_c[0])) - 0.52 * scale
                + 0.20 * scale * np.sin((ys - y_top) * 1.35 / max(scale, 0.5) + phase)
                + 0.12 * (y_top - ys)
            )
            t_arr = np.linspace(0.0, 1.0, len(ys), dtype=np.float32)
            hw = (0.095 + 0.050 * (t_arr ** 1.15)) * (0.86 + 0.22 * min(ep_w, 1.1)) * scale
            centerline = np.stack([xs, ys], axis=1).astype(np.float32)
            peak_t = min((0.044 + 0.018 * min(ep_w, 1.0)) * scale, 0.056 * scale)
            tm, bind = _create_conforming_patch_mesh(
                centerline,
                hw,
                peak_t,
                f_pts,
                f_nrm,
                f_orig,
                tree_xy,
                model,
                wet_mat,
                "wet_film",
                n_across=9,
                edge_clearance_cm=0.004,
                bulbous_tip=True,
            )
            entries.append((f"ict_epiphora_{side_name}_film", tm, bind))

    # 2. Rhinorrhea (active at mild >= 0.25): ONE single asymmetric clear mucosal meniscus
    #    flowing out of the left nostril opening (NO second symmetric hanging sphere!)
    if rhino >= 0.25:
        left_sill = verts_cm[lm[34]]
        nx0 = float(left_sill[0]) * 0.78
        ny0 = float(left_sill[1]) + 0.16 * scale
        trail_len = (0.48 + 0.68 * min(rhino, 1.15)) * scale
        ys = np.linspace(ny0, ny0 - trail_len, 12, dtype=np.float32)
        t_arr = np.linspace(0.0, 1.0, len(ys), dtype=np.float32)
        xs = nx0 - 0.18 * scale * (t_arr ** 1.15)
        hw = (0.105 + 0.036 * np.sin(t_arr * np.pi)) * (0.84 + 0.24 * min(rhino, 1.1)) * scale
        centerline = np.stack([xs, ys], axis=1).astype(np.float32)
        peak_t = min((0.042 + 0.018 * min(rhino, 1.0)) * scale, 0.056 * scale)
        tm, bind = _create_conforming_patch_mesh(
            centerline,
            hw,
            peak_t,
            f_pts,
            f_nrm,
            f_orig,
            tree_xy,
            model,
            wet_mat,
            "wet_film",
            n_across=9,
            edge_clearance_cm=0.004,
            bulbous_tip=True,
        )
        entries.append(("ict_rhinorrhea_meniscus", tm, bind))

    # 3. Diaphoresis: 3-5 tiny flattened asymmetric forehead/temple sweat micro-beads
    if diaph >= 0.45:
        fh_y = float(0.5 * (eye_l[1] + eye_r[1])) + 3.85 * scale
        bead_specs = (
            (-2.35 * scale, fh_y + 0.15 * scale, 0.125 * scale),
            (1.15 * scale, fh_y + 0.85 * scale, 0.105 * scale),
            (2.85 * scale, fh_y - 0.35 * scale, 0.115 * scale),
            (-0.65 * scale, fh_y + 1.15 * scale, 0.098 * scale),
            (3.75 * scale, fh_y - 0.95 * scale, 0.108 * scale),
        )
        count = 5 if diaph >= 0.78 else (4 if diaph >= 0.60 else 3)
        for bi, (bx, by, br) in enumerate(bead_specs[:count]):
            tm, bind = _create_flattened_bead_mesh(
                bx, by, br, flatten_n=0.40, f_pts=f_pts, f_nrm=f_nrm, f_orig=f_orig, tree_xy=tree_xy,
                model=model, material=wet_mat, material_tag="wet_film", elongation_y=1.22,
            )
            entries.append((f"ict_sweat_bead_{bi}", tm, bind))

    return entries


def build_ict_custom_cue_meshes(
    model: ICTModel,
    verts_cm: np.ndarray,
    welded_normals: np.ndarray,
    params: Mapping[str, Any],
    skin_rgb: Optional[Tuple[int, int, int]] = None,
) -> List[ICTClinicalMeshEntry]:
    """Build flush glossy skin-conforming laceration & drip geometry for `bleeding` custom cues."""
    del skin_rgb  # Reserved for future scar tint parity; scars are rendered crisply in 2K UV normal+albedo
    effects = [e for e in (params.get("custom_3d_effects") or []) if str(e.get("category", "")).lower() == "bleeding"]
    if not effects:
        return []

    f_orig, f_pts, f_nrm, tree_xy = _build_face_surface_kdtree(model, verts_cm, welded_normals)
    eye_l = verts_cm[model.masks["left_eyeball"]].mean(axis=0)
    eye_r = verts_cm[model.masks["right_eyeball"]].mean(axis=0)
    scale = float(np.clip(0.5 * (abs(eye_l[0]) + abs(eye_r[0])) / 3.12, 0.65, 1.35))

    blood_mat = PBRMaterial(
        name="mat_wet_blood",
        baseColorFactor=[132, 14, 18, 255],
        metallicFactor=0.0,
        roughnessFactor=0.14,
    )

    entries: List[ICTClinicalMeshEntry] = []
    for ei, eff in enumerate(effects):
        region = str(eff.get("region", "face")).lower()
        laterality = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        orientation = eff.get("orientation") or ("vertical" if region == "under_eye" else "diagonal")
        anchors = resolve_ict_cue_anchors(verts_cm, model, region, laterality)

        length = 2.05 * scale * (0.85 + 0.20 * min(intensity, 1.25))
        if region in ("forehead", "cheek"):
            length *= 1.12
        elif region in ("lips", "nose"):
            length *= 0.72

        for ai, (cx, cy, _rx, _ry, side_sign) in enumerate(anchors):
            ts = np.linspace(-0.5, 0.5, 12, dtype=np.float32)
            if orientation == "horizontal":
                xs = cx + ts * length
                ys = np.full_like(ts, cy)
            elif orientation == "diagonal":
                slope = side_sign if side_sign != 0.0 else 1.0
                xs = cx + ts * length * 0.64 * slope
                ys = cy - ts * length * 0.77
            else:
                xs = np.full_like(ts, cx)
                ys = cy - ts * length
            centerline = np.stack([xs, ys], axis=1).astype(np.float32)
            hw = np.full(len(ts), (0.105 + 0.03 * min(intensity, 1.2)) * scale, dtype=np.float32)
            tm, bind = _create_conforming_patch_mesh(
                centerline,
                hw,
                0.032 * scale,
                f_pts,
                f_nrm,
                f_orig,
                tree_xy,
                model,
                blood_mat,
                "wet_blood",
                n_across=7,
                edge_clearance_cm=0.008,
            )
            entries.append((f"ict_custom_bleeding_{ei}_{ai}", tm, bind))

            # 1-2 tiny flattened glossy gravity blood drops below wound
            bot_x, bot_y = float(xs[-1]), float(ys[-1])
            drop_specs = [
                (bot_x, bot_y - 0.28 * scale, 0.115 * scale),
                (bot_x - 0.06 * (side_sign or 1.0) * scale, bot_y - 0.78 * scale, 0.095 * scale),
            ]
            n_drops = 2 if intensity >= 0.62 else 1
            for di, (dx, dy, dr) in enumerate(drop_specs[:n_drops]):
                dtm, dbind = _create_flattened_bead_mesh(
                    dx, dy, dr, flatten_n=0.40, f_pts=f_pts, f_nrm=f_nrm, f_orig=f_orig, tree_xy=tree_xy,
                    model=model, material=blood_mat, material_tag="wet_blood", elongation_y=1.42,
                )
                entries.append((f"ict_custom_blood_drop_{ei}_{ai}_{di}", dtm, dbind))

    return entries
