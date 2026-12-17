"""Transitional procedural hair, eyebrows, secretions, custom cue geometry, and non-FLAME fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.renderers.flame.signs_geometry import resolve_flame_cue_anchors
from src.schema.trait_schema import TraitSchema


def color_mesh(mesh: Any, rgba: np.ndarray) -> Any:
    mesh.visual.vertex_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
    return mesh


def blend_rgb(base: Tuple[int, int, int], target: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
    a = float(np.clip(alpha, 0.0, 1.0))
    return tuple(int(round((1.0 - a) * b + a * t)) for b, t in zip(base, target))


def create_smooth_eyelid(radius: float, y_min: float, y_max: float, z_min_deg: float = -15.0) -> Any:
    """Build a smooth UV spherical shell so eyelid margins have no jagged icosphere edges."""
    import trimesh

    n_lat, n_lon = 14, 28
    phis = np.linspace(np.arcsin(np.clip(y_min, -0.99, 0.99)), np.arcsin(np.clip(y_max, -0.99, 0.99)), n_lat)
    thetas = np.linspace(np.radians(-78.0), np.radians(78.0), n_lon)
    verts: List[List[float]] = []
    for phi in phis:
        for theta in thetas:
            x = radius * np.cos(phi) * np.sin(theta)
            y = radius * np.sin(phi)
            z = radius * np.cos(phi) * np.cos(theta)
            verts.append([x, y, z])

    faces: List[List[int]] = []
    for i in range(n_lat - 1):
        for j in range(n_lon - 1):
            a = i * n_lon + j
            b = a + 1
            c = a + n_lon
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])

    return trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=False)


def build_flame_hair(
    verts: np.ndarray,
    faces: np.ndarray,
    masks: Dict[str, np.ndarray],
    schema: TraitSchema,
    age_years: float = 35.0,
) -> List[Tuple[str, Any]]:
    """Frontal-visible hair archetypes (transitional until Step 3 hair cards)."""
    import trimesh

    if "scalp" not in masks:
        return []
    age_label = schema.age.value
    if age_label == "infant" and age_years < 1.5:
        return []
    is_female = schema.sex.value == "female"
    is_other = schema.sex.value == "other"
    is_geriatric = age_label == "geriatric" or age_years >= 65.0

    exclude = set()
    for key in ("face", "forehead", "left_ear", "right_ear", "neck"):
        if key in masks:
            exclude.update(masks[key].tolist())
    scalp_ids = masks["scalp"]
    keep_mask = np.ones(len(scalp_ids), dtype=bool)
    # Geriatric male: clean continuous receding horseshoe hairline (no detached forehead strip)
    if (not is_female and not is_other) and is_geriatric:
        for i, vid in enumerate(scalp_ids):
            x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
            if z > -0.04 and y > 0.36:
                if abs(x) < 0.34 or z > 0.02:
                    keep_mask[i] = False
            if z > -0.10 and y > 0.62 and abs(x) < 0.24:
                keep_mask[i] = False
    elif is_female and is_geriatric:
        for i, vid in enumerate(scalp_ids):
            x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
            if z > 0.0 and 0.44 < y < 0.68 and abs(x) > 0.36:
                keep_mask[i] = False
    elif not is_female and not is_other:
        for i, vid in enumerate(scalp_ids):
            x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
            if z > 0.0 and 0.38 < y < 0.64 and abs(x) > 0.30:
                keep_mask[i] = False

    kept_scalp = set(scalp_ids[keep_mask].tolist()) - exclude
    hair_faces = np.array(
        [tri for tri in faces if all(int(idx) in kept_scalp for idx in tri)],
        dtype=np.int64,
    )
    if len(hair_faces) == 0:
        return []

    unique_v, inverse = np.unique(hair_faces.ravel(), return_inverse=True)
    local_faces = inverse.reshape(-1, 3)
    hv = verts[unique_v].copy()

    tmp = trimesh.Trimesh(vertices=hv, faces=local_faces, process=False)
    b_rows = trimesh.grouping.group_rows(tmp.edges_sorted, require_count=1)
    boundary_local = set(tmp.edges_sorted[b_rows].ravel().tolist()) if len(b_rows) > 0 else set()
    ring1_local = set()
    for tri in local_faces:
        t_list = [int(x) for x in tri]
        if any(x in boundary_local for x in t_list):
            ring1_local.update(t_list)
    ring1_local -= boundary_local

    head_center = np.array([0.0, 0.25, -0.25], dtype=np.float64)
    dirs = hv - head_center
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
    unit_dirs = dirs / norms

    if age_label == "infant":
        max_offset = 0.006
    elif is_geriatric and not is_female:
        max_offset = 0.014
    elif is_female:
        max_offset = 0.034
    elif is_other:
        max_offset = 0.026
    else:
        max_offset = 0.022
    offsets = np.full(len(hv), max_offset, dtype=np.float64)
    for idx in boundary_local:
        offsets[idx] = 0.002
    for idx in ring1_local:
        offsets[idx] = max_offset * 0.55
    hv += unit_dirs * offsets[:, None]
    hair_rgb = (130, 134, 142) if is_geriatric else ((58, 44, 36) if is_female or is_other else (46, 34, 28))

    parts: List[Tuple[str, Any]] = []
    cap_mesh = trimesh.Trimesh(vertices=hv, faces=local_faces, process=False)
    color_mesh(cap_mesh, (*hair_rgb, 255))
    parts.append(("flame_hair_cap", cap_mesh))

    if is_female and age_label in ("child", "adolescent", "adult", "geriatric"):
        bun = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        bv = bun.vertices.copy()
        bv[:, 0] *= 0.27
        bv[:, 1] *= 0.17
        bv[:, 2] *= 0.22
        crown_top_y = float(hv[:, 1].max())
        bv[:, 1] += crown_top_y + 0.015
        bv[:, 2] -= 0.24
        bun.vertices = bv
        color_mesh(bun, (*hair_rgb, 255))
        parts.append(("flame_hair_bun", bun))
    return parts


def create_smooth_brow_arch(
    verts: np.ndarray,
    eb_center: np.ndarray,
    eb_radius: float,
    er_top_y: float,
    droop_w: float,
    is_female: bool,
    thin_factor: float = 1.0,
    lift_boost: float = 0.0,
) -> Any:
    """Sweep a smooth tapered brow arch fitted onto FLAME's brow ridge."""
    import trimesh

    n_pts = 11
    n_ring = 10
    xs = np.linspace(eb_center[0] - 1.28 * eb_radius, eb_center[0] + 1.28 * eb_radius, n_pts)
    arch_lift = (0.022 if is_female else 0.010) + float(lift_boost)
    thick_x = (0.011 if is_female else 0.015) * float(thin_factor)
    thick_y = (0.012 if is_female else 0.017) * float(thin_factor)

    front_mask = verts[:, 2] > (eb_center[2] - 0.02)
    front_verts = verts[front_mask] if np.any(front_mask) else verts

    z_samples: List[float] = []
    y_vals: List[float] = []
    for idx, x_pos in enumerate(xs):
        u = (2.0 * idx / (n_pts - 1)) - 1.0
        y_pos = er_top_y + 0.036 + arch_lift * (1.0 - u * u) - 0.014 * droop_w
        band = (np.abs(front_verts[:, 0] - x_pos) < 0.055) & (np.abs(front_verts[:, 1] - y_pos) < 0.055)
        z_surf = float(front_verts[band, 2].max()) if np.any(band) else float(
            front_verts[np.argmin((front_verts[:, 0] - x_pos) ** 2 + (front_verts[:, 1] - y_pos) ** 2), 2]
        )
        y_vals.append(y_pos)
        z_samples.append(z_surf + 0.018)

    c_arr = np.zeros((n_pts, 3), dtype=np.float64)
    c_arr[:, 0] = xs
    c_arr[:, 1] = y_vals
    for idx in range(n_pts):
        lo, hi = max(0, idx - 1), min(n_pts, idx + 2)
        c_arr[idx, 2] = max(z_samples[idx], float(np.mean(z_samples[lo:hi])))

    ring_angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    tube_verts: List[List[float]] = []
    for idx, pt in enumerate(c_arr):
        u = (2.0 * idx / (n_pts - 1)) - 1.0
        taper = max(0.30, 1.0 - 0.68 * (u * u))
        rx = thick_x * taper
        ry = thick_y * taper
        for ang in ring_angles:
            tube_verts.append([pt[0], pt[1] + ry * np.sin(ang), pt[2] + rx * np.cos(ang)])

    tube_faces: List[List[int]] = []
    for i in range(n_pts - 1):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            a = i * n_ring + j
            b = i * n_ring + jn
            c = (i + 1) * n_ring + j
            d = (i + 1) * n_ring + jn
            tube_faces.append([a, c, d])
            tube_faces.append([a, d, b])

    start_c_idx = len(tube_verts)
    tube_verts.append(c_arr[0].tolist())
    end_c_idx = len(tube_verts)
    tube_verts.append(c_arr[-1].tolist())
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        tube_faces.append([start_c_idx, jn, j])
        base = (n_pts - 1) * n_ring
        tube_faces.append([end_c_idx, base + j, base + jn])

    return trimesh.Trimesh(vertices=np.array(tube_verts), faces=np.array(tube_faces), process=False)


def add_flame_eyebrows(
    scene: Any,
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    weights: Dict[str, float],
    schema: TraitSchema,
    age_years: float = 35.0,
) -> None:
    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    eye_reg_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
    eye_reg_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))

    is_female = schema.sex.value == "female"
    is_infant = schema.age.value == "infant" or age_years < 3.0
    is_geriatric = schema.age.value == "geriatric" or age_years >= 65.0
    if is_infant:
        brow_rgb = (150, 120, 105)
    elif is_geriatric:
        brow_rgb = (124, 126, 132)
    else:
        brow_rgb = (52, 36, 30) if is_female else (40, 29, 24)

    for side_name, eb_idx, er_idx, droop_key in [
        ("left", eyeball_l_idx, eye_reg_l_idx, "facial_droop_left"),
        ("right", eyeball_r_idx, eye_reg_r_idx, "facial_droop_right"),
    ]:
        if len(eb_idx) == 0 or len(er_idx) == 0:
            continue
        eb_center = verts[eb_idx].mean(axis=0)
        eb_radius = max(np.ptp(verts[eb_idx][:, 0]) * 0.5, 1e-4)
        er_top_y = float(verts[er_idx][:, 1].max())
        droop_w = weights.get(droop_key, 0.0)

        brow = create_smooth_brow_arch(
            verts,
            eb_center,
            eb_radius,
            er_top_y,
            droop_w,
            is_female,
            thin_factor=0.45 if is_infant else (0.7 if is_geriatric else 1.0),
            lift_boost=-0.008 if is_infant else (0.004 if is_geriatric else 0.0),
        )
        color_mesh(brow, (*brow_rgb, 255))
        scene.add_geometry(brow, node_name=f"brow_{side_name}")


def add_flame_epiphora_drops(
    scene: Any,
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    tints: Dict[str, float],
) -> None:
    """Add transitional epiphora meniscus and tear drops (replaced by PBR fluid in Step 3)."""
    import trimesh

    face_idx = masks.get("face", np.arange(len(verts), dtype=np.int64))
    face_verts = verts[face_idx]
    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    eye_reg_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
    eye_reg_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))

    for side_name, side_sign, eb_idx, er_idx, tint_key in [
        ("left", 1.0, eyeball_l_idx, eye_reg_l_idx, "epiphora_left"),
        ("right", -1.0, eyeball_r_idx, eye_reg_r_idx, "epiphora_right"),
    ]:
        ep_w = tints.get(tint_key, 0.0)
        if ep_w <= 0 or len(eb_idx) == 0:
            continue

        eb_center = verts[eb_idx].mean(axis=0)
        eb_radius = max(np.ptp(verts[eb_idx][:, 0]) * 0.5, 1e-4)

        if len(er_idx) > 0:
            er_v = verts[er_idx]
            meniscus_x = eb_center[0] - 0.20 * side_sign * eb_radius
            meniscus_y = eb_center[1] - 0.62 * eb_radius
            m_idx = int(np.argmin((er_v[:, 0] - meniscus_x) ** 2 + (er_v[:, 1] - meniscus_y) ** 2))
            meniscus_pos = er_v[m_idx] + np.array([0.0, 0.002, 0.011])
        else:
            meniscus_pos = eb_center + np.array([0.0, -0.05, eb_radius + 0.012])

        meniscus = trimesh.creation.icosphere(subdivisions=2, radius=0.014 * (0.85 + 0.35 * ep_w))
        meniscus.apply_scale([1.45, 0.72, 0.85])
        meniscus.apply_translation(meniscus_pos)
        color_mesh(meniscus, (192, 234, 255, 255))
        scene.add_geometry(meniscus, node_name=f"epiphora_{side_name}_meniscus")

        drop_offsets = [(-0.02 * side_sign, -0.095), (-0.01 * side_sign, -0.175)]
        count = 2 if ep_w >= 0.5 else 1
        for d_i, (dx, dy) in enumerate(drop_offsets[:count]):
            tx = eb_center[0] + dx
            ty = eb_center[1] + dy
            nearest = int(np.argmin((face_verts[:, 0] - tx) ** 2 + (face_verts[:, 1] - ty) ** 2))
            drop_pos = face_verts[nearest] + np.array([0.0, 0.0, 0.011])
            drop = trimesh.creation.icosphere(subdivisions=2, radius=0.015 * (0.85 + 0.25 * ep_w))
            drop.apply_scale([0.78, 1.48, 0.75])
            drop.apply_translation(drop_pos)
            color_mesh(drop, (186, 232, 255, 255))
            scene.add_geometry(drop, node_name=f"epiphora_{side_name}_drop_{d_i}")


def project_xy_to_flame_surface(front_verts: np.ndarray, px: float, py: float, z_offset: float = 0.008) -> np.ndarray:
    d2 = (front_verts[:, 0] - px) ** 2 + (front_verts[:, 1] - py) ** 2
    k = min(4, len(front_verts))
    idx = np.argpartition(d2, k - 1)[:k]
    weights = 1.0 / (np.sqrt(d2[idx]) + 1e-4)
    weights /= weights.sum()
    z_interp = float(np.dot(weights, front_verts[idx, 2]))
    z_max_near = float(front_verts[idx[np.argmin(d2[idx])], 2])
    z_pos = max(z_interp, z_max_near - 0.003) + z_offset
    return np.array([px, py, z_pos], dtype=np.float64)


def create_surface_strip_mesh(
    points: np.ndarray,
    width_r: float = 0.010,
    depth_r: float = 0.007,
    n_ring: int = 10,
) -> Any:
    import trimesh

    n_pts = len(points)
    ring_angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    tube_verts: List[List[float]] = []

    for idx, pt in enumerate(points):
        if idx == 0:
            tangent = points[1] - points[0]
        elif idx == n_pts - 1:
            tangent = points[-1] - points[-2]
        else:
            tangent = points[idx + 1] - points[idx - 1]
        tx, ty = float(tangent[0]), float(tangent[1])
        norm = float(np.hypot(tx, ty))
        nx, ny = (1.0, 0.0) if norm < 1e-6 else (-ty / norm, tx / norm)

        u = (2.0 * idx / max(n_pts - 1, 1)) - 1.0
        taper = max(0.24, 1.0 - 0.76 * (u * u))
        rw = width_r * taper
        rd = depth_r * taper
        for ang in ring_angles:
            ca = float(np.cos(ang))
            sa = float(np.sin(ang))
            tube_verts.append([
                float(pt[0]) + nx * rw * ca,
                float(pt[1]) + ny * rw * ca,
                float(pt[2]) + rd * sa,
            ])

    tube_faces: List[List[int]] = []
    for i in range(n_pts - 1):
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            a = i * n_ring + j
            b = i * n_ring + jn
            c = (i + 1) * n_ring + j
            d = (i + 1) * n_ring + jn
            tube_faces.append([a, c, d])
            tube_faces.append([a, d, b])

    start_c_idx = len(tube_verts)
    tube_verts.append(points[0].tolist())
    end_c_idx = len(tube_verts)
    tube_verts.append(points[-1].tolist())
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        tube_faces.append([start_c_idx, jn, j])
        base = (n_pts - 1) * n_ring
        tube_faces.append([end_c_idx, base + j, base + jn])

    return trimesh.Trimesh(vertices=np.array(tube_verts), faces=np.array(tube_faces), process=False)


def add_flame_custom_cue_geometry(
    scene: Any,
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    effects: List[Dict[str, Any]],
    skin_rgb: np.ndarray,
) -> None:
    """Add surface-hugging 3D geometry for scars, lacerations, and active bleeding droplets."""
    import trimesh

    if not effects:
        return

    eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
    lips_idx = masks.get("lips", np.array([], dtype=np.int64))
    face_idx = masks.get("face", np.arange(len(verts), dtype=np.int64))
    face_verts = verts[face_idx]
    front_verts = face_verts[face_verts[:, 2] > 0.02]
    if len(front_verts) < 8:
        front_verts = face_verts

    for eff_idx, eff in enumerate(effects):
        cat = eff.get("category", "other")
        if cat not in ("scar", "bleeding"):
            continue

        region = eff.get("region", "face")
        laterality = eff.get("laterality")
        intensity = float(eff.get("intensity", 0.78))
        orientation = eff.get("orientation") or ("vertical" if region == "under_eye" else "diagonal")
        anchors = resolve_flame_cue_anchors(
            verts, masks, eyeball_l_idx, eyeball_r_idx, lips_idx, region, laterality
        )

        length = 0.165 * (0.82 + 0.25 * min(intensity, 1.3))
        if region in ("forehead", "cheek"):
            length *= 1.15
        elif region in ("lips", "nose"):
            length *= 0.75

        for a_idx, (cx, cy, _rx, _ry, side_sign) in enumerate(anchors):
            n_pts = 14
            ts = np.linspace(-0.5, 0.5, n_pts)
            pts = np.zeros((n_pts, 3), dtype=np.float64)
            for i, t in enumerate(ts):
                if orientation == "horizontal":
                    px = cx + t * length
                    py = cy
                elif orientation == "diagonal":
                    slope = side_sign if side_sign != 0.0 else 1.0
                    px = cx + t * length * 0.65 * slope
                    py = cy - t * length * 0.75
                else:
                    px = cx
                    py = cy - t * length
                pts[i] = project_xy_to_flame_surface(front_verts, px, py, z_offset=0.010)

            z_smooth = pts[:, 2].copy()
            for i in range(n_pts):
                lo, hi = max(0, i - 1), min(n_pts, i + 2)
                z_smooth[i] = max(pts[i, 2], float(np.mean(pts[lo:hi, 2])))
            pts[:, 2] = z_smooth

            if cat == "bleeding":
                strip = create_surface_strip_mesh(
                    pts,
                    width_r=0.0105 * (0.88 + 0.18 * min(intensity, 1.3)),
                    depth_r=0.008,
                )
                color_mesh(strip, (142, 16, 22, 255))
                scene.add_geometry(strip, node_name=f"custom_bleeding_{eff_idx}_{a_idx}")

                bottom_pt = pts[-1]
                mid_pt = pts[int(n_pts * 0.65)]
                drop_specs = [
                    (mid_pt[0] + 0.006 * (side_sign or 1.0), mid_pt[1] - 0.022, 0.012),
                    (bottom_pt[0], bottom_pt[1] - 0.024, 0.014),
                    (bottom_pt[0] - 0.004 * (side_sign or 1.0), bottom_pt[1] - 0.078, 0.013),
                ]
                drop_count = 3 if intensity >= 0.6 else 2
                for d_i, (dx, dy, rad) in enumerate(drop_specs[:drop_count]):
                    d_pos = project_xy_to_flame_surface(front_verts, dx, dy, z_offset=0.011)
                    drop = trimesh.creation.icosphere(subdivisions=2, radius=rad)
                    drop.apply_scale([0.75, 1.48, 0.72])
                    drop.apply_translation(d_pos)
                    color_mesh(drop, (168, 18, 24, 255))
                    scene.add_geometry(drop, node_name=f"custom_blood_drop_{eff_idx}_{a_idx}_{d_i}")
            else:
                luma = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])
                scar_rgb = (188, 122, 120, 255) if luma > 130.0 else (152, 108, 96, 255)
                strip = create_surface_strip_mesh(
                    pts,
                    width_r=0.0095 * (0.88 + 0.18 * min(intensity, 1.3)),
                    depth_r=0.0065,
                )
                color_mesh(strip, scar_rgb)
                scene.add_geometry(strip, node_name=f"custom_scar_{eff_idx}_{a_idx}")


def add_secretion_beads(
    scene: Any,
    verts: np.ndarray,
    masks: Dict[str, np.ndarray],
    tints: Dict[str, float],
) -> None:
    """Add transitional rhinorrhea and diaphoresis beads (replaced by PBR droplets in Step 3)."""
    import trimesh

    nose_idx = masks.get("nose", np.array([], dtype=np.int64))
    if tints["rhinorrhea_level"] > 0 and len(nose_idx) > 0:
        nose_v = verts[nose_idx]
        ny, nz = nose_v[:, 1].min(), nose_v[:, 2].max() - 0.045
        for side_name, nx in [("left", 0.032), ("right", -0.032)]:
            drop = trimesh.creation.icosphere(subdivisions=2, radius=0.016)
            drop.apply_scale([0.75, 1.35, 0.75])
            drop.apply_translation([nx, ny - 0.012, nz])
            color_mesh(drop, (195, 232, 255, 255))
            scene.add_geometry(drop, node_name=f"rhinorrhea_{side_name}")

    if tints["diaphoresis_level"] > 0 and "forehead" in masks:
        fh_v = verts[masks["forehead"]]
        fh_y_mid = fh_v[:, 1].mean()
        fh_x_span = max(np.ptp(fh_v[:, 0]) * 0.5, 0.1)
        fh_y_span = max(np.ptp(fh_v[:, 1]) * 0.5, 0.1)
        targets = [(-0.42, 0.08), (-0.15, 0.36), (0.18, 0.24), (0.44, 0.02)]
        count = 4 if tints["diaphoresis_level"] >= 0.6 else 2
        for idx, (tx, ty) in enumerate(targets[:count]):
            px, py = tx * fh_x_span, fh_y_mid + ty * fh_y_span
            nearest = int(np.argmin((fh_v[:, 0] - px) ** 2 + (fh_v[:, 1] - py) ** 2))
            bead = trimesh.creation.icosphere(subdivisions=2, radius=0.014)
            bead.apply_translation(fh_v[nearest] + np.array([0.0, 0.0, 0.010]))
            color_mesh(bead, (220, 240, 255, 255))
            scene.add_geometry(bead, node_name=f"sweat_{idx}")


def build_fallback_parametric_head_scene(schema: TraitSchema, params: Dict[str, Any]) -> Any:
    """Fallback anatomical head mesh when FLAME pickle is not present on disk."""
    import trimesh

    weights = params["blendshape_weights"]
    tints = params["material_tints"]
    base_rgb = params["base_albedo_rgb"]

    skin_rgb = base_rgb
    if tints["skin_tint_yellow"] > 0:
        skin_rgb = blend_rgb(skin_rgb, (230, 198, 78), 0.36 * tints["skin_tint_yellow"])
    if tints["lips_pallor_level"] > 0:
        skin_rgb = blend_rgb(skin_rgb, (226, 214, 206), 0.22 * tints["lips_pallor_level"])

    jaw_taper = 0.94 if schema.sex.value == "female" else 1.03
    head_scale_y = 0.90 if schema.age.value == "child" else 1.0

    scene = trimesh.Scene()

    head = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    v = head.vertices.copy()
    v[:, 0] *= 0.78
    v[:, 1] *= 1.04 * head_scale_y
    v[:, 2] *= 0.88

    lower = v[:, 1] < 0.0
    v[lower, 0] *= (1.0 + 0.18 * v[lower, 1]) * jaw_taper
    chin = np.exp(-((v[:, 0] / 0.22) ** 2 + ((v[:, 1] + 0.72) / 0.20) ** 2)) * (v[:, 2] > 0.2)
    v[:, 2] += 0.10 * chin

    for ex in (-0.27, 0.27):
        socket = np.exp(-(((v[:, 0] - ex) / 0.17) ** 2 + ((v[:, 1] - 0.16) / 0.12) ** 2)) * (v[:, 2] > 0.25)
        v[:, 2] -= 0.17 * socket
        brow = np.exp(-(((v[:, 0] - ex) / 0.18) ** 2 + ((v[:, 1] - 0.32) / 0.06) ** 2)) * (v[:, 2] > 0.25)
        v[:, 2] += 0.045 * brow

    for ex in (-0.36, 0.36):
        cheekbone = np.exp(-(((v[:, 0] - ex) / 0.20) ** 2 + ((v[:, 1] + 0.05) / 0.14) ** 2)) * (v[:, 2] > 0.2)
        v[:, 2] += 0.05 * cheekbone

    for side_sign, key in [(1.0, "facial_droop_left"), (-1.0, "facial_droop_right")]:
        w = weights[key]
        if w > 0:
            droop_zone = np.exp(
                -(((v[:, 0] - side_sign * 0.24) / 0.22) ** 2 + ((v[:, 1] + 0.30) / 0.20) ** 2)
            ) * (v[:, 2] > 0.2)
            v[:, 1] -= 0.13 * w * droop_zone
            v[:, 2] -= 0.025 * w * droop_zone

    v_rgb = np.tile(np.array(skin_rgb, dtype=np.float64), (len(v), 1))
    if tints["cheeks_flush_red"] > 0:
        flush_mask = np.zeros(len(v))
        for ex in (-0.34, 0.34):
            flush_mask += np.exp(-(((v[:, 0] - ex) / 0.21) ** 2 + ((v[:, 1] + 0.06) / 0.15) ** 2)) * (v[:, 2] > 0.25)
        flush_mask = np.clip(flush_mask, 0.0, 1.0) * (0.60 * tints["cheeks_flush_red"])
        v_rgb = (1.0 - flush_mask[:, None]) * v_rgb + flush_mask[:, None] * np.array([224.0, 68.0, 72.0])

    if schema.age.value == "geriatric":
        crease = np.exp(-((v[:, 1] - 0.52) / 0.028) ** 2) * (np.abs(v[:, 0]) < 0.32) * (v[:, 2] > 0.45)
        v_rgb -= 22.0 * crease[:, None]

    head.vertices = v
    head.visual.vertex_colors = np.hstack([np.clip(v_rgb, 0, 255), np.full((len(v), 1), 255.0)]).astype(np.uint8)
    scene.add_geometry(head, node_name="head_skin")

    neck = trimesh.creation.cylinder(radius=0.33, height=0.75, sections=28)
    neck.apply_translation([0.0, -1.08, -0.08])
    color_mesh(neck, (*skin_rgb, 255))
    scene.add_geometry(neck, node_name="neck")

    for label, sx in [("ear_right", -0.77), ("ear_left", 0.77)]:
        ear = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        ear.apply_scale([0.085, 0.21, 0.12])
        ear.apply_translation([sx, 0.02, -0.02])
        color_mesh(ear, (*blend_rgb(skin_rgb, (160, 100, 90), 0.14), 255))
        scene.add_geometry(ear, node_name=label)

    nose_color = blend_rgb(skin_rgb, (165, 115, 100), 0.12)
    if tints["rhinorrhea_level"] > 0:
        nose_color = blend_rgb(skin_rgb, (215, 95, 95), 0.42 * tints["rhinorrhea_level"])
    nose = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    nv = nose.vertices.copy()
    nv[:, 0] *= 0.072 * (1.0 - 0.25 * nv[:, 1])
    nv[:, 1] *= 0.155
    nv[:, 2] *= 0.095
    nose.vertices = nv
    nose.apply_translation([0.0, -0.02, 0.88])
    color_mesh(nose, (*nose_color, 255))
    scene.add_geometry(nose, node_name="nose")

    for wing_name, wx in [("nostril_right", -0.068), ("nostril_left", 0.068)]:
        wing = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        wing.apply_scale([0.045, 0.042, 0.05])
        wing.apply_translation([wx, -0.145, 0.865])
        color_mesh(wing, (*nose_color, 255))
        scene.add_geometry(wing, node_name=wing_name)

    if tints["rhinorrhea_level"] > 0:
        for nx in (-0.042, 0.042):
            drop = trimesh.creation.icosphere(subdivisions=2, radius=0.024 * (0.75 + 0.5 * tints["rhinorrhea_level"]))
            drop.apply_scale([0.75, 1.35, 0.75])
            drop.apply_translation([nx, -0.21, 0.89])
            color_mesh(drop, (195, 232, 255, 255))
            scene.add_geometry(drop, node_name=f"rhinorrhea_{nx}")

    sclera_rgb = blend_rgb((248, 248, 246), (235, 206, 48), 0.90 * tints["sclera_tint_yellow"])
    if tints["glassy_eyes_level"] > 0:
        sclera_rgb = blend_rgb(sclera_rgb, (230, 245, 255), 0.32 * tints["glassy_eyes_level"])

    eye_specs = [
        ("right", -0.27, weights["ptosis_right"], tints["epiphora_right"]),
        ("left", 0.27, weights["ptosis_left"], tints["epiphora_left"]),
    ]
    for side_name, ex, ptosis_w, epiphora_w in eye_specs:
        eyeball_center = np.array([ex, 0.16, 0.70])
        eyeball = trimesh.creation.icosphere(subdivisions=3, radius=0.125)
        eyeball.apply_translation(eyeball_center)
        color_mesh(eyeball, (*sclera_rgb, 255))
        scene.add_geometry(eyeball, node_name=f"sclera_{side_name}")

        iris = trimesh.creation.cylinder(radius=0.056, height=0.018, sections=32)
        iris.apply_translation(eyeball_center + np.array([0.0, 0.0, 0.114]))
        color_mesh(iris, (74, 48, 34, 255))
        scene.add_geometry(iris, node_name=f"iris_{side_name}")

        pupil = trimesh.creation.cylinder(radius=0.026, height=0.022, sections=28)
        pupil.apply_translation(eyeball_center + np.array([0.0, 0.0, 0.117]))
        color_mesh(pupil, (14, 14, 16, 255))
        scene.add_geometry(pupil, node_name=f"pupil_{side_name}")

        lid_color = blend_rgb(skin_rgb, (145, 95, 95), 0.22 + 0.28 * weights["periorbital_edema"])
        edema_puff = 1.0 + 0.13 * weights["periorbital_edema"]

        upper_lid = create_smooth_eyelid(radius=0.136 * edema_puff, y_min=0.05, y_max=0.98)
        tilt_angle = -0.62 + 0.92 * ptosis_w
        upper_lid.apply_transform(trimesh.transformations.rotation_matrix(tilt_angle, [1, 0, 0]))
        upper_lid.apply_translation(eyeball_center + np.array([0.0, 0.012 - 0.020 * ptosis_w, 0.008]))
        color_mesh(upper_lid, (*lid_color, 255))
        scene.add_geometry(upper_lid, node_name=f"upper_eyelid_{side_name}")

        lower_lid = create_smooth_eyelid(radius=0.134 * edema_puff, y_min=-0.92, y_max=-0.42)
        lower_lid.apply_translation(eyeball_center + np.array([0.0, -0.012, 0.010 * edema_puff]))
        color_mesh(lower_lid, (*lid_color, 255))
        scene.add_geometry(lower_lid, node_name=f"lower_eyelid_{side_name}")

        brow_bar = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        brow_bar.apply_scale([0.16, 0.022, 0.035])
        droop_side = weights["facial_droop_left"] if side_name == "left" else weights["facial_droop_right"]
        brow_bar.apply_translation([ex, 0.35 - 0.038 * droop_side, 0.78])
        color_mesh(brow_bar, (42, 31, 25, 255))
        scene.add_geometry(brow_bar, node_name=f"brow_{side_name}")

        if epiphora_w > 0:
            tear = trimesh.creation.icosphere(subdivisions=2, radius=0.024)
            tear.apply_scale([0.7, 1.4, 0.7])
            tear.apply_translation([ex, 0.02, 0.82])
            color_mesh(tear, (180, 225, 255, 255))
            scene.add_geometry(tear, node_name=f"epiphora_{side_name}")

    healthy_lip = blend_rgb(skin_rgb, (176, 84, 92), 0.62)
    lip_rgb = healthy_lip
    if tints["lips_pallor_level"] > 0:
        lip_rgb = blend_rgb(lip_rgb, (224, 204, 198), 0.78 * tints["lips_pallor_level"])
    if tints["lips_cyanosis_level"] > 0:
        lip_rgb = blend_rgb(lip_rgb, (84, 88, 172), 0.82 * tints["lips_cyanosis_level"])

    mouth_parts = [
        ("mouth_seam", -0.360, 0.011, 0.042, 0.848, (58, 32, 34)),
        ("upper_lip", -0.340, 0.026, 0.056, 0.850, lip_rgb),
        ("lower_lip", -0.382, 0.030, 0.058, 0.846, lip_rgb),
    ]
    for part_name, y_off, y_scale, z_scale, z_pos, col in mouth_parts:
        part = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        lv = part.vertices.copy()
        lv[:, 0] *= 0.195
        lv[:, 1] *= y_scale
        lv[:, 2] *= z_scale
        lv[:, 2] -= 0.42 * (lv[:, 0] ** 2)
        left_pull = np.clip(lv[:, 0] / 0.195, 0.0, 1.0)
        right_pull = np.clip(-lv[:, 0] / 0.195, 0.0, 1.0)
        lv[:, 1] -= 0.095 * weights["facial_droop_left"] * (left_pull ** 1.3)
        lv[:, 1] -= 0.095 * weights["facial_droop_right"] * (right_pull ** 1.3)

        part.vertices = lv
        part.apply_translation([0.0, y_off, z_pos])
        color_mesh(part, (*col, 255))
        scene.add_geometry(part, node_name=part_name)

    if tints["diaphoresis_level"] > 0:
        bead_coords = [(-0.22, 0.52, 0.74), (-0.08, 0.58, 0.75), (0.11, 0.55, 0.76), (0.24, 0.49, 0.73)]
        count = 4 if tints["diaphoresis_level"] >= 0.6 else 2
        for idx, (bx, by, bz) in enumerate(bead_coords[:count]):
            bead = trimesh.creation.icosphere(subdivisions=2, radius=0.018)
            bead.apply_translation([bx, by, bz])
            color_mesh(bead, (220, 240, 255, 255))
            scene.add_geometry(bead, node_name=f"sweat_{idx}")

    return scene
