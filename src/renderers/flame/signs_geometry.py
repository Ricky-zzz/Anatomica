"""Clinical geometry deformations (5k mesh) and transitional sign vertex colors."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.renderers.flame.model import iris_radius_factor
from src.schema.trait_schema import TraitSchema


def apply_clinical_deformations(
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply unilateral/bilateral ptosis, periorbital edema, and facial droop on 5k FLAME verts."""
    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    eye_reg_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
    eye_reg_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    nose_idx = masks.get("nose", np.array([], dtype=np.int64))

    for eb_idx, er_idx, ptosis_w in [
        (eyeball_l_idx, eye_reg_l_idx, float(weights.get("ptosis_left", 0.0))),
        (eyeball_r_idx, eye_reg_r_idx, float(weights.get("ptosis_right", 0.0))),
    ]:
        if len(eb_idx) == 0:
            continue
        eb_verts = verts[eb_idx]
        eb_center = eb_verts.mean(axis=0)
        eb_radius = max(np.ptp(eb_verts[:, 0]) * 0.5, 1e-4)

        if ptosis_w > 0 and len(er_idx) > 0:
            er_verts = verts[er_idx]
            upper_w = np.clip((er_verts[:, 1] - eb_center[1]) / (0.65 * eb_radius), 0.0, 1.0)
            horiz_w = np.exp(-(((er_verts[:, 0] - eb_center[0]) / (1.55 * eb_radius)) ** 2))
            front_w = (er_verts[:, 2] > eb_center[2] - 0.2 * eb_radius).astype(np.float64)
            lid_drop = upper_w * horiz_w * front_w
            verts[er_idx, 1] -= 0.068 * ptosis_w * lid_drop
            verts[er_idx, 2] += 0.016 * ptosis_w * lid_drop

        edema_w = float(weights.get("periorbital_edema", 0.0))
        if edema_w > 0 and len(er_idx) > 0:
            er_verts = verts[er_idx]
            puff = np.exp(
                -(
                    ((er_verts[:, 0] - eb_center[0]) / (1.8 * eb_radius)) ** 2
                    + ((er_verts[:, 1] - eb_center[1]) / (1.1 * eb_radius)) ** 2
                )
            )
            verts[er_idx, 2] += 0.022 * edema_w * puff

    lip_corner_x = np.max(np.abs(verts[lips_idx, 0])) if len(lips_idx) > 0 else 0.19
    lip_y = verts[lips_idx, 1].mean() if len(lips_idx) > 0 else -0.34
    front_z = (verts[lips_idx, 2].min() - 0.12) if len(lips_idx) > 0 else 0.10
    nose_protect = np.ones(len(verts), dtype=bool)
    if len(nose_idx) > 0:
        nose_protect[nose_idx] = False

    for side_sign, key, eb_idx, er_idx in [
        (1.0, "facial_droop_left", eyeball_l_idx, eye_reg_l_idx),
        (-1.0, "facial_droop_right", eyeball_r_idx, eye_reg_r_idx),
    ]:
        w = float(weights.get(key, 0.0))
        if w > 0:
            cx = side_sign * (lip_corner_x + 0.05)
            cy = lip_y - 0.02
            droop_w = (
                np.exp(-(((verts[:, 0] - cx) / 0.16) ** 2 + ((verts[:, 1] - cy) / 0.14) ** 2))
                * (verts[:, 2] > front_z)
                * nose_protect
            )
            verts[:, 1] -= 0.082 * w * droop_w
            verts[:, 2] -= 0.015 * w * droop_w

            if len(er_idx) > 0 and len(eb_idx) > 0:
                eb_c = verts[eb_idx].mean(axis=0)
                lower_lid = np.clip((eb_c[1] - verts[er_idx, 1]) / 0.08, 0.0, 1.0) * (verts[er_idx, 2] > eb_c[2])
                verts[er_idx, 1] -= 0.015 * w * lower_lid

    return verts, nose_protect


def resolve_flame_cue_anchors(
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    eyeball_l_idx: np.ndarray,
    eyeball_r_idx: np.ndarray,
    lips_idx: np.ndarray,
    region: str,
    laterality: Optional[str],
) -> List[Tuple[float, float, float, float, float]]:
    """Return list of (cx, cy, rx, ry, side_sign) anchors in post-scale FLAME coordinates."""
    eb_l = verts[eyeball_l_idx].mean(axis=0) if len(eyeball_l_idx) > 0 else np.array([0.22, 0.17, 0.20])
    eb_r = verts[eyeball_r_idx].mean(axis=0) if len(eyeball_r_idx) > 0 else np.array([-0.22, 0.17, 0.20])
    eye_y = 0.5 * (float(eb_l[1]) + float(eb_r[1]))
    eye_x = 0.5 * (abs(float(eb_l[0])) + abs(float(eb_r[0])))
    lip_y = float(verts[lips_idx, 1].mean()) if len(lips_idx) > 0 else -0.30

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
            anchors.append((s * (eye_x + 0.12), 0.5 * (eye_y + lip_y) - 0.015, 0.175, 0.175, s))
        elif region == "under_eye":
            anchors.append((s * eye_x, eye_y - 0.145, 0.11, 0.08, s))
        elif region == "eye":
            anchors.append((s * eye_x, eye_y, 0.12, 0.09, s))
        elif region == "jaw":
            anchors.append((s * (eye_x + 0.13), lip_y - 0.06, 0.16, 0.16, s))
        elif region == "temple":
            anchors.append((s * (eye_x + 0.18), eye_y + 0.10, 0.12, 0.12, s))
        elif region == "forehead":
            cx = s * 0.16 if s != 0.0 else 0.0
            anchors.append((cx, eye_y + 0.25, 0.18 if s == 0.0 else 0.13, 0.11, s))
        elif region == "nose":
            anchors.append((s * 0.04, 0.5 * (eye_y + lip_y) + 0.07, 0.08, 0.11, s))
        elif region == "lips":
            cx = s * 0.09 if s != 0.0 else 0.0
            anchors.append((cx, lip_y, 0.13 if s == 0.0 else 0.09, 0.08, s))
        elif region == "chin":
            anchors.append((s * 0.06, lip_y - 0.20, 0.13, 0.11, s))
        elif region == "neck":
            anchors.append((s * 0.12, lip_y - 0.42, 0.16, 0.16, s))
        else:
            cx = s * 0.24 if s != 0.0 else 0.0
            anchors.append((cx, 0.5 * (eye_y + lip_y), 0.20, 0.20, s))
    return anchors


def apply_custom_cues_surface(
    verts: np.ndarray,
    v_colors: Optional[np.ndarray],
    masks: Dict[str, np.ndarray],
    skin_mask: np.ndarray,
    nose_protect: np.ndarray,
    lips_idx: np.ndarray,
    eyeball_l_idx: np.ndarray,
    eyeball_r_idx: np.ndarray,
    effects: List[Dict[str, Any]],
) -> None:
    """Apply vertex displacements (swelling) and transitional skin-color effects for custom cues."""
    if not effects:
        return

    no_eye_mask = np.ones(len(verts), dtype=bool)
    for idx_arr in (eyeball_l_idx, eyeball_r_idx):
        if len(idx_arr) > 0:
            no_eye_mask[idx_arr] = False
    lip_mask = np.zeros(len(verts), dtype=bool)
    if len(lips_idx) > 0:
        lip_mask[lips_idx] = True

    for eff in effects:
        cat = eff.get("category", "other")
        region = eff.get("region", "face")
        laterality = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        anchors = resolve_flame_cue_anchors(
            verts, masks, eyeball_l_idx, eyeball_r_idx, lips_idx, region, laterality
        )

        for cx, cy, rx, ry, side_sign in anchors:
            if side_sign > 0:
                side_gate = np.clip((verts[:, 0] - 0.02) / 0.08, 0.0, 1.0)
            elif side_sign < 0:
                side_gate = np.clip((-verts[:, 0] - 0.02) / 0.08, 0.0, 1.0)
            else:
                side_gate = np.ones(len(verts), dtype=np.float64)

            front_gate = (verts[:, 2] > -0.26).astype(np.float64)
            gauss = np.exp(-(((verts[:, 0] - cx) / rx) ** 2 + ((verts[:, 1] - cy) / ry) ** 2))

            if cat == "swelling":
                allow_mask = no_eye_mask.astype(np.float64)
                if region == "lips":
                    allow_mask = allow_mask * lip_mask.astype(np.float64)
                else:
                    if len(lips_idx) > 0:
                        lv = verts[lips_idx]
                        lx_span = max(float(np.max(np.abs(lv[:, 0]))), 0.16)
                        ly_mid = float(lv[:, 1].mean())
                        ly_half = max(float(np.ptp(lv[:, 1]) * 0.5), 0.07)
                        dx_lip = np.maximum(0.0, np.abs(verts[:, 0]) - (lx_span + 0.02))
                        dy_lip = np.maximum(0.0, np.abs(verts[:, 1] - ly_mid) - (ly_half + 0.02))
                        lip_dist = np.hypot(dx_lip, dy_lip)
                        allow_mask = allow_mask * np.clip(lip_dist / 0.11, 0.0, 1.0)
                    if region not in ("nose",):
                        allow_mask = allow_mask * nose_protect.astype(np.float64)
                puff_w = gauss * side_gate * front_gate * allow_mask
                if region in ("cheek", "jaw", "temple", "face") and side_sign != 0.0:
                    verts[:, 0] += side_sign * 0.112 * intensity * puff_w
                    verts[:, 2] += 0.098 * intensity * puff_w
                    verts[:, 1] -= 0.014 * intensity * puff_w
                elif region == "lips":
                    verts[:, 2] += 0.075 * intensity * puff_w
                    verts[:, 1] += 0.015 * intensity * puff_w * np.tanh((verts[:, 1] - cy) / 0.02)
                else:
                    verts[:, 2] += 0.090 * intensity * puff_w
                    if side_sign != 0.0:
                        verts[:, 0] += side_sign * 0.050 * intensity * puff_w
                if v_colors is not None:
                    blush_alpha = np.clip(puff_w, 0.0, 1.0) * min(0.24 * intensity, 0.34) * skin_mask
                    v_colors[:, :3] = (1.0 - blush_alpha[:, None]) * v_colors[:, :3] + blush_alpha[:, None] * np.array(
                        [218.0, 108.0, 102.0]
                    )

            elif cat == "bruise" and v_colors is not None:
                core = np.exp(-(((verts[:, 0] - cx) / (rx * 0.72)) ** 2 + ((verts[:, 1] - cy) / (ry * 0.72)) ** 2))
                halo = np.exp(-(((verts[:, 0] - cx) / (rx * 1.15)) ** 2 + ((verts[:, 1] - cy) / (ry * 1.15)) ** 2))
                h_alpha = np.clip(halo * side_gate * front_gate, 0.0, 1.0) * min(0.28 * intensity, 0.38) * skin_mask
                v_colors[:, :3] = (1.0 - h_alpha[:, None]) * v_colors[:, :3] + h_alpha[:, None] * np.array(
                    [138.0, 126.0, 84.0]
                )
                c_alpha = np.clip(core * side_gate * front_gate, 0.0, 1.0) * min(0.62 * intensity, 0.75) * skin_mask
                v_colors[:, :3] = (1.0 - c_alpha[:, None]) * v_colors[:, :3] + c_alpha[:, None] * np.array(
                    [86.0, 62.0, 118.0]
                )

            elif cat == "rash" and v_colors is not None:
                patch = 0.55 + 0.45 * np.sin(verts[:, 0] * 48.0) * np.cos(verts[:, 1] * 52.0)
                r_alpha = (
                    np.clip(gauss * patch * side_gate * front_gate, 0.0, 1.0)
                    * min(0.58 * intensity, 0.72)
                    * skin_mask
                )
                v_colors[:, :3] = (1.0 - r_alpha[:, None]) * v_colors[:, :3] + r_alpha[:, None] * np.array(
                    [216.0, 72.0, 78.0]
                )

            elif cat in ("bleeding", "scar") and v_colors is not None:
                peri = np.exp(-(((verts[:, 0] - cx) / (rx * 0.65)) ** 2 + ((verts[:, 1] - cy) / (ry * 1.05)) ** 2))
                tint_rgb = np.array([186.0, 62.0, 64.0]) if cat == "bleeding" else np.array([196.0, 128.0, 126.0])
                p_alpha = (
                    np.clip(peri * side_gate * front_gate, 0.0, 1.0)
                    * min((0.30 if cat == "bleeding" else 0.16) * intensity, 0.40)
                    * skin_mask
                )
                v_colors[:, :3] = (1.0 - p_alpha[:, None]) * v_colors[:, :3] + p_alpha[:, None] * tint_rgb


def compute_base_skin_rgb(params: Dict[str, Any]) -> np.ndarray:
    tints = params["material_tints"]
    skin_rgb = np.array(params["base_albedo_rgb"], dtype=np.float64)
    if tints["skin_tint_yellow"] > 0:
        skin_rgb = (1.0 - 0.36 * tints["skin_tint_yellow"]) * skin_rgb + (
            0.36 * tints["skin_tint_yellow"]
        ) * np.array([232.0, 198.0, 78.0])
    if tints["lips_pallor_level"] > 0:
        skin_rgb = (1.0 - 0.18 * tints["lips_pallor_level"]) * skin_rgb + (
            0.18 * tints["lips_pallor_level"]
        ) * np.array([226.0, 214.0, 206.0])
    return skin_rgb


def apply_skin_and_sign_vertex_colors(
    verts: np.ndarray,
    faces: np.ndarray,
    v_colors: np.ndarray,
    masks: Dict[str, np.ndarray],
    schema: TraitSchema,
    params: Dict[str, Any],
    skin_rgb: np.ndarray,
) -> np.ndarray:
    """Apply transitional 5k vertex-color clinical tints (flush, rhinorrhea, lips, epiphora rim)."""
    tints = params["material_tints"]
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    eye_reg_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
    eye_reg_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))

    exclude_parts = [idx for idx in (lips_idx, eyeball_l_idx, eyeball_r_idx) if len(idx) > 0]
    exclude_skin = np.unique(np.concatenate(exclude_parts)) if exclude_parts else np.array([], dtype=np.int64)
    skin_mask = np.ones(len(verts), dtype=bool)
    if len(exclude_skin) > 0:
        skin_mask[exclude_skin] = False

    if tints["cheeks_flush_red"] > 0:
        cheek_centers = (
            [verts[eyeball_r_idx].mean(axis=0), verts[eyeball_l_idx].mean(axis=0)]
            if len(eyeball_l_idx) > 0 and len(eyeball_r_idx) > 0
            else [np.array([-0.24, 0.0, 0.25]), np.array([0.24, 0.0, 0.25])]
        )
        flush_w = np.zeros(len(verts), dtype=np.float64)
        for sign, ec in [(-1.0, cheek_centers[0]), (1.0, cheek_centers[1])]:
            cx, cy = ec[0] + sign * 0.04, ec[1] - 0.20
            flush_w += np.exp(-(((verts[:, 0] - cx) / 0.16) ** 2 + ((verts[:, 1] - cy) / 0.13) ** 2)) * (
                verts[:, 2] > ec[2] - 0.05
            )
        flush_alpha = np.clip(flush_w, 0.0, 1.0) * (0.58 * tints["cheeks_flush_red"]) * skin_mask
        v_colors[:, :3] = (1.0 - flush_alpha[:, None]) * v_colors[:, :3] + flush_alpha[:, None] * np.array(
            [224.0, 68.0, 72.0]
        )

    if tints["rhinorrhea_level"] > 0 and len(nose_idx) > 0:
        nose_verts = verts[nose_idx]
        nose_tip_y = nose_verts[:, 1].min() + 0.08
        nose_w = np.exp(-(((nose_verts[:, 1] - nose_tip_y) / 0.09) ** 2)) * (0.45 * tints["rhinorrhea_level"])
        v_colors[nose_idx, :3] = (1.0 - nose_w[:, None]) * v_colors[nose_idx, :3] + nose_w[:, None] * np.array(
            [215.0, 92.0, 92.0]
        )

    if len(lips_idx) > 0:
        lip_tint_strength = 0.62 if schema.sex.value == "female" else 0.52
        lip_rgb = (1.0 - lip_tint_strength) * skin_rgb + lip_tint_strength * np.array([174.0, 82.0, 92.0])
        if tints["lips_pallor_level"] > 0:
            a = 0.78 * tints["lips_pallor_level"]
            lip_rgb = (1.0 - a) * lip_rgb + a * np.array([224.0, 204.0, 198.0])
        if tints["lips_cyanosis_level"] > 0:
            a = 0.84 * tints["lips_cyanosis_level"]
            lip_rgb = (1.0 - a) * lip_rgb + a * np.array([82.0, 86.0, 174.0])

        lip_set = set(lips_idx.tolist())
        ring1_outer = set()
        for tri in faces:
            in_l = [int(idx) in lip_set for idx in tri]
            if any(in_l) and not all(in_l):
                for idx, flag in zip(tri, in_l):
                    if flag:
                        ring1_outer.add(int(idx))
        ring2_mid = set()
        inner_only = lip_set - ring1_outer
        for tri in faces:
            in_i = [int(idx) in inner_only for idx in tri]
            if any(in_i) and not all(in_i):
                for idx, flag in zip(tri, in_i):
                    if flag:
                        ring2_mid.add(int(idx))

        for v_id in lips_idx:
            vid = int(v_id)
            w = 0.0 if vid in ring1_outer else (0.55 if vid in ring2_mid else 1.0)
            if w > 0:
                v_colors[vid, :3] = (1.0 - w) * v_colors[vid, :3] + w * lip_rgb

    # Lower eyelid moisture tint for epiphora
    for eb_idx, er_idx, tint_key in [
        (eyeball_l_idx, eye_reg_l_idx, "epiphora_left"),
        (eyeball_r_idx, eye_reg_r_idx, "epiphora_right"),
    ]:
        ep_w = tints.get(tint_key, 0.0)
        if ep_w > 0 and len(eb_idx) > 0 and len(er_idx) > 0:
            eb_center = verts[eb_idx].mean(axis=0)
            eb_radius = max(np.ptp(verts[eb_idx][:, 0]) * 0.5, 1e-4)
            er_v = verts[er_idx]
            lower_lid = (
                (er_v[:, 1] < eb_center[1] - 0.12 * eb_radius)
                & (er_v[:, 1] > eb_center[1] - 1.15 * eb_radius)
                & (er_v[:, 2] > eb_center[2] - 0.15 * eb_radius)
            )
            if np.any(lower_lid):
                lid_ids = er_idx[lower_lid]
                wet_alpha = 0.28 * ep_w
                v_colors[lid_ids, :3] = (1.0 - wet_alpha) * v_colors[lid_ids, :3] + wet_alpha * np.array([218.0, 168.0, 172.0])

    return skin_mask


def paint_eyeball_vertex_colors(
    verts: np.ndarray,
    v_colors: np.ndarray,
    masks: Dict[str, np.ndarray],
    schema: TraitSchema,
    tints: Dict[str, float],
    age_years: float,
) -> None:
    """Paint sclera, iris, and pupil onto eyeball vertices (sharper on 20k subdivided masks)."""
    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))

    sclera_rgb = (1.0 - 0.90 * tints["sclera_tint_yellow"]) * np.array([248.0, 248.0, 246.0]) + (
        0.90 * tints["sclera_tint_yellow"]
    ) * np.array([235.0, 206.0, 48.0])
    if tints["glassy_eyes_level"] > 0:
        sclera_rgb = (1.0 - 0.30 * tints["glassy_eyes_level"]) * sclera_rgb + (
            0.30 * tints["glassy_eyes_level"]
        ) * np.array([226.0, 244.0, 255.0])

    iris_r = iris_radius_factor(schema.age.value, age_years)
    for eb_idx in (eyeball_l_idx, eyeball_r_idx):
        if len(eb_idx) == 0:
            continue
        eb_verts = verts[eb_idx]
        eb_center = eb_verts.mean(axis=0)
        eb_radius = max(np.ptp(eb_verts[:, 0]) * 0.5, 1e-4)
        front = eb_verts[:, 2] > eb_center[2] + 0.15 * eb_radius
        radial = np.sqrt((eb_verts[:, 0] - eb_center[0]) ** 2 + (eb_verts[:, 1] - eb_center[1]) ** 2) / eb_radius

        eb_rgb = np.tile(sclera_rgb, (len(eb_verts), 1))
        iris_mask = front & (radial < iris_r)
        pupil_mask = front & (radial < iris_r * 0.48)
        eb_rgb[iris_mask] = np.array([72.0, 46.0, 32.0])
        eb_rgb[pupil_mask] = np.array([14.0, 14.0, 16.0])
        v_colors[eb_idx, :3] = eb_rgb
