"""Compile MIT USC-ICT/ICT-FaceKit raw .obj files into compact assets/ict/ict_model.npz.

Reads verified assets from assets/third_party/ict_facekit/:
  - generic_neutral_mesh.obj (26,719 canonical vertices, 28,911 UVs, 12 materials)
  - vertex_indices.json (53 FACS expression list, 68 landmarks, fitting/rigid sets)
  - 53 FACS expression .obj files + 4 auxiliary morphs (PupilDilate_L/R, cheekRaiser_L/R)
  - 100 Light-Stage PCA identity .obj files (identity000.obj - identity099.obj)

Writes assets/ict/ict_model.npz (~27 MB uncompressed float16/float32 for <50 ms load):
  - Canonical neutral vertices (26719, 3) in physical cm + Anatomica Three.js viewer transform
  - Split sub-mesh topology & normalized [0,1] UVs per material enforcing process=False indexing
  - M_BackHead connected-component tags (outer skin vs inner oral cavity pouch vs eye sockets)
  - Closed dark inner oral cavity pharyngeal shell behind M_GumsTongue
  - float16 delta tensors for all 53 FACS + 4 auxiliary expressions and 100 identity modes
  - Anatomical region masks (face, cheeks, eyelids, lips, nose, forehead, neck, jaw, scalp, oral_cavity, ...)
  - Anatomical pivot joints (neck, head, jaw, left_eye, right_eye)

Usage:
    .venv\\Scripts\\python.exe scripts/build_ict_model.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
ICT_RAW_DIR = BASE_DIR / "assets" / "third_party" / "ict_facekit"
DEFAULT_OUT_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"

EXPECTED_CANONICAL_VERTS = 26719
MATERIAL_ORDER: Tuple[str, ...] = (
    "M_Face",
    "M_BackHead",
    "M_Teeth",
    "M_GumsTongue",
    "M_ScleraLeft",
    "M_ScleraRight",
    "M_IrisLeft",
    "M_IrisRight",
    "M_LacrimalFluid",
    "M_EyeBlend",
    "M_EyeOcclusion",
    "M_EyeLashes",
)
EXTRA_EXPRESSION_NAMES: Tuple[str, ...] = (
    "PupilDilate_L",
    "PupilDilate_R",
    "cheekRaiser_L",
    "cheekRaiser_R",
)
JOINT_NAMES: Tuple[str, ...] = ("neck", "head", "jaw", "left_eye", "right_eye")


def fast_read_obj_vertices(obj_path: Path) -> np.ndarray:
    """Fast deterministic parser for canonical `v x y z` lines (no vertex reordering)."""
    raw = obj_path.read_bytes()
    v_lines = [ln[2:] for ln in raw.splitlines() if ln.startswith(b"v ")]
    verts = np.fromstring(b" ".join(v_lines), dtype=np.float32, sep=" ").reshape(-1, 3)
    if verts.shape != (EXPECTED_CANONICAL_VERTS, 3):
        raise ValueError(
            f"{obj_path.name}: expected ({EXPECTED_CANONICAL_VERTS}, 3) vertices, got {verts.shape}"
        )
    if np.isnan(verts).any() or np.isinf(verts).any():
        raise ValueError(f"{obj_path.name}: contains NaN/Inf vertices")
    return verts


def parse_neutral_obj_full(
    obj_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Parse canonical `v`, `vt`, and per-material triangulated `(v_idx, vt_idx)` faces."""
    verts_list: List[List[float]] = []
    uvs_list: List[List[float]] = []
    mat_tris: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]]] = {
        m: [] for m in MATERIAL_ORDER
    }
    cur_mat: str | None = None

    for raw_ln in obj_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("v "):
            parts = ln.split()
            verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif ln.startswith("vt "):
            parts = ln.split()
            uvs_list.append([float(parts[1]), float(parts[2])])
        elif ln.startswith("usemtl "):
            cur_mat = ln.split()[1]
            if cur_mat not in mat_tris:
                raise ValueError(f"Unexpected material {cur_mat!r} in {obj_path.name}")
        elif ln.startswith("f "):
            if cur_mat is None:
                raise ValueError(f"Face declared before usemtl in {obj_path.name}")
            toks = ln.split()[1:]
            corners: List[Tuple[int, int]] = []
            for tok in toks:
                sp = tok.split("/")
                v_idx = int(sp[0]) - 1
                vt_idx = int(sp[1]) - 1 if len(sp) > 1 and sp[1] else -1
                if vt_idx < 0:
                    raise ValueError(f"Missing UV index on face token {tok!r} in {obj_path.name}")
                corners.append((v_idx, vt_idx))
            for k in range(1, len(corners) - 1):
                mat_tris[cur_mat].append((corners[0], corners[k], corners[k + 1]))

    v_neutral = np.asarray(verts_list, dtype=np.float32)
    vt_all = np.asarray(uvs_list, dtype=np.float32)
    if v_neutral.shape != (EXPECTED_CANONICAL_VERTS, 3):
        raise ValueError(f"Neutral vertex shape mismatch: {v_neutral.shape}")

    mat_tri_arrays: Dict[str, np.ndarray] = {}
    for m in MATERIAL_ORDER:
        arr = np.asarray(mat_tris[m], dtype=np.int32)
        if arr.ndim != 3 or arr.shape[1:] != (3, 2) or len(arr) == 0:
            raise ValueError(f"Material {m} produced invalid triangle array shape {arr.shape}")
        mat_tri_arrays[m] = arr
    return v_neutral, vt_all, mat_tri_arrays


def split_submesh_preserve_order(
    tri_v_vt: np.ndarray,
    vt_all: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic process=False sub-mesh buffers from `(F, 3, 2)` `(v_idx, vt_idx)` triangles.

    Returns:
      - orig_v: (V_sub,) int32 canonical vertex indices into [0, 26719)
      - faces: (F_sub, 3) int32 local triangle vertex indices into [0, V_sub)
      - uv_tile: (V_sub, 2) float32 normalized [0, 1] UVs (UDIM tile wrapped cleanly)
      - uv_udim: (V_sub, 2) float32 raw UDIM UVs from generic_neutral_mesh.obj
    """
    pair_to_local: Dict[Tuple[int, int], int] = {}
    orig_v_list: List[int] = []
    orig_vt_list: List[int] = []
    faces = np.empty((len(tri_v_vt), 3), dtype=np.int32)

    for fi in range(len(tri_v_vt)):
        for ci in range(3):
            v_i = int(tri_v_vt[fi, ci, 0])
            vt_i = int(tri_v_vt[fi, ci, 1])
            key = (v_i, vt_i)
            loc = pair_to_local.get(key)
            if loc is None:
                loc = len(orig_v_list)
                pair_to_local[key] = loc
                orig_v_list.append(v_i)
                orig_vt_list.append(vt_i)
            faces[fi, ci] = loc

    orig_v = np.asarray(orig_v_list, dtype=np.int32)
    orig_vt = np.asarray(orig_vt_list, dtype=np.int32)
    uv_udim = vt_all[orig_vt].astype(np.float32, copy=True)

    # Convert UDIM horizontal tiles [k, k+1] -> [0, 1] while keeping exact 1.0 inside [0, 1]
    uv_tile = uv_udim.copy()
    u_floor = np.floor(uv_tile[:, 0])
    # Guard exact integer right borders if any exist
    u_floor = np.where((uv_tile[:, 0] > 0.0) & (uv_tile[:, 0] == u_floor), u_floor - 1.0, u_floor)
    uv_tile[:, 0] = np.clip(uv_tile[:, 0] - u_floor, 0.0, 1.0)
    uv_tile[:, 1] = np.clip(uv_tile[:, 1], 0.0, 1.0)

    return orig_v, faces, uv_tile, uv_udim


def classify_backhead_components(
    v_neutral: np.ndarray,
    bh_orig_v: np.ndarray,
    bh_faces: np.ndarray,
) -> np.ndarray:
    """Classify M_BackHead local vertices into connected components:
      0 = outer back-of-head & posterior neck skin
      1 = inner oral cavity & pharyngeal wall pouch
      2 = left inner eye socket pouch (+X)
      3 = right inner eye socket pouch (-X)
    """
    canon_verts = np.unique(bh_orig_v)
    parent = {int(v): int(v) for v in canon_verts}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tri in bh_faces:
        a, b, c = int(bh_orig_v[tri[0]]), int(bh_orig_v[tri[1]]), int(bh_orig_v[tri[2]])
        parent[find(b)] = find(a)
        parent[find(c)] = find(a)

    comps: Dict[int, List[int]] = {}
    for v in canon_verts:
        r = find(int(v))
        comps.setdefault(r, []).append(int(v))

    canon_tag: Dict[int, int] = {}
    for comp_verts in comps.values():
        pts = v_neutral[np.asarray(comp_verts, dtype=np.int32)]
        x_span = float(pts[:, 0].max() - pts[:, 0].min())
        y_mean = float(pts[:, 1].mean())
        x_mean = float(pts[:, 0].mean())
        if x_span > 15.0:
            tag = 0  # Outer cranium + posterior neck skin (width ~24.8 cm)
        elif y_mean < 0.0:
            tag = 1  # Native closed inner oral cavity pouch (y in [-5.8, -0.5])
        elif x_mean > 0.0:
            tag = 2  # Left eye socket (+X)
        else:
            tag = 3  # Right eye socket (-X)
        for cv in comp_verts:
            canon_tag[cv] = tag

    local_tags = np.array([canon_tag[int(ov)] for ov in bh_orig_v], dtype=np.int8)
    if set(local_tags.tolist()) != {0, 1, 2, 3}:
        raise RuntimeError(f"Expected all 4 M_BackHead component classes {{0,1,2,3}}, got {set(local_tags.tolist())}")
    return local_tags


def build_oral_cavity_shell(
    v_neutral: np.ndarray,
    gt_orig_v: np.ndarray,
    gt_faces: np.ndarray,
    bh_orig_v: np.ndarray,
    bh_faces: np.ndarray,
    bh_comp_id: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Build a closed dark inner oral cavity shell behind M_GumsTongue.

    Combines:
      1. The native inward-facing closed oral cavity pouch from M_BackHead (comp_id == 1,
         4,164 triangles extending from the inner lip seam back to z = 0.86 cm).
      2. A sealed posterior pharyngeal cap closing M_GumsTongue's 36-vertex pharyngeal
         throat ring via sparse canonical vertex weights + posterior recessed offset,
         ensuring zero open holes behind the tongue at any jawOpen angle.

    Every shell vertex `i` is parameterized deterministically by canonical vertices:
        pos[i] = sum_k weight[i, k] * V_canonical[bind_v[i, k]] + rest_offset[i]
    so canonical morph deltas propagate cleanly with `d_pos[i] = sum_k weight[i, k] * dV[bind_v[i, k]]`.
    """
    MAX_K = 4

    # Part A: Native closed inner oral cavity wall (M_BackHead comp_id == 1)
    pouch_face_mask = np.all(bh_comp_id[bh_faces] == 1, axis=1)
    pouch_tris_bh = bh_faces[pouch_face_mask]
    pouch_canon_tris = bh_orig_v[pouch_tris_bh]

    # Deduplicate canonical vertices used by the pouch
    pouch_unique_v, pouch_inv = np.unique(pouch_canon_tris.reshape(-1), return_inverse=True)
    n_pouch = len(pouch_unique_v)
    pouch_faces_local = pouch_inv.reshape(-1, 3).astype(np.int32)

    # Slight inward offset (-0.015 cm outward from skin? No: 0.0 cm offset so lip seam stays watertight,
    # and polygonOffset / matte dark shader prevents any z-fighting!)
    bind_v_list: List[List[int]] = [[int(v), 0, 0, 0] for v in pouch_unique_v]
    bind_w_list: List[List[float]] = [[1.0, 0.0, 0.0, 0.0] for _ in pouch_unique_v]
    offset_list: List[List[float]] = [[0.0, 0.0, 0.0] for _ in pouch_unique_v]
    faces_list: List[Tuple[int, int, int]] = [
        (int(t[0]), int(t[1]), int(t[2])) for t in pouch_faces_local
    ]

    # Part B: Extract M_GumsTongue's posterior pharyngeal throat boundary loop (len == 36)
    gt_canon_tris = gt_orig_v[gt_faces]
    edge_counts: Counter[Tuple[int, int]] = Counter()
    directed_edges: List[Tuple[int, int]] = []
    for a, b, c in gt_canon_tris.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edge_counts[key] += 1
            directed_edges.append((u, v))

    b_next: Dict[int, int] = {
        u: v for u, v in directed_edges if edge_counts[(min(u, v), max(u, v))] == 1
    }
    visited: set[int] = set()
    loops: List[List[int]] = []
    for start in b_next:
        if start in visited:
            continue
        lp: List[int] = []
        cur = start
        while cur not in visited and cur in b_next:
            visited.add(cur)
            lp.append(cur)
            cur = b_next[cur]
        if len(lp) >= 3:
            loops.append(lp)

    if not loops:
        raise RuntimeError("Expected pharyngeal boundary loop on M_GumsTongue, found none")
    # Pharyngeal throat ring is the posterior-most boundary loop (lowest mean Z)
    throat_loop = min(loops, key=lambda lp: float(v_neutral[np.asarray(lp, dtype=np.int32), 2].mean()))
    n_ring = len(throat_loop)

    # Ring vertices (exact 1-to-1 binding to M_GumsTongue throat boundary)
    ring0_start = len(bind_v_list)
    for cv in throat_loop:
        bind_v_list.append([int(cv), 0, 0, 0])
        bind_w_list.append([1.0, 0.0, 0.0, 0.0])
        offset_list.append([0.0, 0.0, 0.0])

    # Mid-recessed ring (blended toward ring centroid + recessed -0.35 cm in Z, -0.15 cm in Y)
    # Construct 4 evenly spaced anchor vertices around the throat ring for the centroid proxy
    q_idx = [throat_loop[(k * n_ring) // MAX_K] for k in range(MAX_K)]
    anchor_pos = v_neutral[np.asarray(q_idx, dtype=np.int32)].mean(axis=0)

    ring1_start = len(bind_v_list)
    for cv in throat_loop:
        p_v = v_neutral[int(cv)]
        # Move 45% toward anchor in XY and -0.35 cm deeper into pharynx (staying > z=0.90 inside pouch)
        target = 0.55 * p_v + 0.45 * anchor_pos + np.array([0.0, -0.12, -0.32], dtype=np.float32)
        blended_base = 0.55 * p_v + 0.45 * anchor_pos
        off = (target - blended_base).tolist()
        # Bind 0.55 to cv and 0.45/3 to 3 opposing anchor verts (total 4 weights summing to 1.0)
        tri_anchors = [q_idx[0], q_idx[1], q_idx[2]] if int(cv) != q_idx[0] else [q_idx[1], q_idx[2], q_idx[3]]
        tri_anchor_mean = v_neutral[np.asarray(tri_anchors, dtype=np.int32)].mean(axis=0)
        exact_off = (target - (0.55 * p_v + 0.45 * tri_anchor_mean)).tolist()
        bind_v_list.append([int(cv), int(tri_anchors[0]), int(tri_anchors[1]), int(tri_anchors[2])])
        bind_w_list.append([0.55, 0.15, 0.15, 0.15])
        offset_list.append([float(exact_off[0]), float(exact_off[1]), float(exact_off[2])])

    # Closed pharyngeal apex vertex behind throat ring
    apex_idx = len(bind_v_list)
    bind_v_list.append([int(q_idx[0]), int(q_idx[1]), int(q_idx[2]), int(q_idx[3])])
    bind_w_list.append([0.25, 0.25, 0.25, 0.25])
    offset_list.append([0.0, -0.25, -0.55])

    # Determine winding so pharyngeal cap normals face +Z (forward into mouth cavity)
    bind_v_arr = np.asarray(bind_v_list, dtype=np.int32)
    bind_w_arr = np.asarray(bind_w_list, dtype=np.float32)
    offset_arr = np.asarray(offset_list, dtype=np.float32)
    shell_v0 = np.sum(v_neutral[bind_v_arr] * bind_w_arr[:, :, None], axis=1) + offset_arr

    test_a = shell_v0[ring0_start + 1] - shell_v0[ring0_start + 0]
    test_b = shell_v0[apex_idx] - shell_v0[ring0_start + 0]
    flip_cap = float(np.cross(test_a, test_b)[2]) < 0.0

    for k in range(n_ring):
        kn = (k + 1) % n_ring
        r0_a, r0_b = ring0_start + k, ring0_start + kn
        r1_a, r1_b = ring1_start + k, ring1_start + kn
        if not flip_cap:
            faces_list.append((r0_a, r0_b, r1_b))
            faces_list.append((r0_a, r1_b, r1_a))
            faces_list.append((r1_a, r1_b, apex_idx))
        else:
            faces_list.append((r0_b, r0_a, r1_b))
            faces_list.append((r1_b, r0_a, r1_a))
            faces_list.append((r1_b, r1_a, apex_idx))

    faces_arr = np.asarray(faces_list, dtype=np.int32)
    uv_arr = np.zeros((len(bind_v_arr), 2), dtype=np.float32)
    # Normalize planar XY into [0, 1] UVs for valid glTF TEXCOORD_0
    xy_min = shell_v0[:, :2].min(axis=0)
    xy_span = np.maximum(shell_v0[:, :2].max(axis=0) - xy_min, 1e-5)
    uv_arr[:, 0] = (shell_v0[:, 0] - xy_min[0]) / xy_span[0]
    uv_arr[:, 1] = (shell_v0[:, 1] - xy_min[1]) / xy_span[1]

    return {
        "oral_shell_bind_v": bind_v_arr,
        "oral_shell_bind_w": bind_w_arr,
        "oral_shell_rest_offset": offset_arr,
        "oral_shell_faces": faces_arr,
        "oral_shell_uv": uv_arr,
        "oral_shell_pouch_vert_count": np.int32(n_pouch),
    }


def _fit_sphere_center(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    pts64 = np.asarray(pts, dtype=np.float64)
    a_mat = np.column_stack([2.0 * pts64, np.ones(len(pts64), dtype=np.float64)])
    b_vec = np.sum(pts64**2, axis=1)
    sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    center = sol[:3]
    radius = float(np.sqrt(max(sol[3] + float(np.sum(center**2)), 1e-8)))
    return center.astype(np.float32), radius


def compute_anatomical_pivots(
    v_neutral: np.ndarray,
    sub_orig_v: Dict[str, np.ndarray],
    jaw_open_delta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact anatomical pivots (neck, head, jaw, left_eye, right_eye) in canonical cm."""
    left_eye_c, left_eye_r = _fit_sphere_center(v_neutral[np.unique(sub_orig_v["M_ScleraLeft"])])
    right_eye_c, right_eye_r = _fit_sphere_center(v_neutral[np.unique(sub_orig_v["M_ScleraRight"])])
    # Symmetrize X/Y/Z within numeric precision
    eye_x = 0.5 * (abs(float(left_eye_c[0])) + abs(float(right_eye_c[0])))
    eye_y = 0.5 * (float(left_eye_c[1]) + float(right_eye_c[1]))
    eye_z = 0.5 * (float(left_eye_c[2]) + float(right_eye_c[2]))
    left_eye_pivot = np.array([eye_x, eye_y, eye_z], dtype=np.float32)
    right_eye_pivot = np.array([-eye_x, eye_y, eye_z], dtype=np.float32)

    # Jaw TMJ hinge axis via Kabsch rigid-body fit on lower mandibular teeth in jawOpen
    teeth_v = np.unique(sub_orig_v["M_Teeth"])
    dy = jaw_open_delta[teeth_v, 1]
    lower_teeth = teeth_v[dy < -0.5]
    p0 = v_neutral[lower_teeth].astype(np.float64)
    p1 = p0 + jaw_open_delta[lower_teeth].astype(np.float64)
    pc0, pc1 = p0.mean(axis=0), p1.mean(axis=0)
    u_mat, _, vt_mat = np.linalg.svd((p0 - pc0).T @ (p1 - pc1))
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1] *= -1.0
        rot = vt_mat.T @ u_mat.T
    trans = pc1 - rot @ pc0
    yz_pivot = np.linalg.solve(np.eye(2) - rot[1:3, 1:3], trans[1:3])
    jaw_pivot = np.array([0.0, float(yz_pivot[0]), float(yz_pivot[1])], dtype=np.float32)

    # Head (atlanto-occipital skull base) and Neck (lower cervical C6/C7) pivots
    skin_v = np.unique(np.concatenate([sub_orig_v["M_Face"], sub_orig_v["M_BackHead"]]))
    low_neck_pts = v_neutral[skin_v[v_neutral[skin_v, 1] < -14.0]]
    mid_neck_pts = v_neutral[skin_v[(v_neutral[skin_v, 1] > -10.5) & (v_neutral[skin_v, 1] < -8.5)]]
    neck_pivot = np.array([0.0, float(low_neck_pts[:, 1].mean()), float(low_neck_pts[:, 2].mean())], dtype=np.float32)
    head_pivot = np.array([0.0, -5.80, float(mid_neck_pts[:, 2].mean())], dtype=np.float32)

    pivots = np.stack([neck_pivot, head_pivot, jaw_pivot, left_eye_pivot, right_eye_pivot], axis=0).astype(np.float32)
    eye_radii = np.array([left_eye_r, right_eye_r], dtype=np.float32)
    return pivots, eye_radii


def build_anatomical_masks(
    v_neutral: np.ndarray,
    vi_config: Dict[str, object],
    sub_orig_v: Dict[str, np.ndarray],
    bh_comp_id: np.ndarray,
    expr_names: Sequence[str],
    expr_deltas: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Derive clean canonical vertex masks from vertex_indices.json, materials, FACS shapes, and 3D coords."""
    face_v = np.unique(sub_orig_v["M_Face"]).astype(np.int32)
    bh_outer_v = np.unique(sub_orig_v["M_BackHead"][bh_comp_id == 0]).astype(np.int32)
    bh_oral_v = np.unique(sub_orig_v["M_BackHead"][bh_comp_id == 1]).astype(np.int32)
    bh_sockets_v = np.unique(sub_orig_v["M_BackHead"][(bh_comp_id == 2) | (bh_comp_id == 3)]).astype(np.int32)
    teeth_v = np.unique(sub_orig_v["M_Teeth"]).astype(np.int32)
    gums_v = np.unique(sub_orig_v["M_GumsTongue"]).astype(np.int32)

    landmarks_68 = np.asarray(vi_config["idx_to_landmark_verts"], dtype=np.int32)
    fitting_verts = np.unique(np.asarray(vi_config["idx_to_fitting_verts"], dtype=np.int32))
    rigid_verts = np.unique(np.asarray(vi_config["idx_to_rigid_verts"], dtype=np.int32))
    lap_rigid_verts = np.unique(np.asarray(vi_config["idx_to_lap_rigid_verts"], dtype=np.int32))

    ex_idx = {name: i for i, name in enumerate(expr_names)}
    jaw_delta = expr_deltas[ex_idx["jawOpen"]].astype(np.float32)
    blink_l_mag = np.linalg.norm(expr_deltas[ex_idx["eyeBlink_L"]].astype(np.float32), axis=1)
    blink_r_mag = np.linalg.norm(expr_deltas[ex_idx["eyeBlink_R"]].astype(np.float32), axis=1)
    wide_l_mag = np.linalg.norm(expr_deltas[ex_idx["eyeWide_L"]].astype(np.float32), axis=1)
    wide_r_mag = np.linalg.norm(expr_deltas[ex_idx["eyeWide_R"]].astype(np.float32), axis=1)

    pts_face = v_neutral[face_v]
    fx, fy, fz = pts_face[:, 0], pts_face[:, 1], pts_face[:, 2]

    # Landmark reference coordinates
    lm_pts = v_neutral[landmarks_68]
    brow_y = float(lm_pts[17:27, 1].mean())       # ~ +5.91 cm
    nose_pts = lm_pts[27:36]
    lip_pts = lm_pts[48:68]
    lip_ctr = lip_pts.mean(axis=0)                # ~ [0.0, -3.40, 11.05]
    eye_l_ctr = lm_pts[42:48].mean(axis=0)        # ~ [+3.26, +3.44, +9.22]
    eye_r_ctr = lm_pts[36:42].mean(axis=0)        # ~ [-3.26, +3.44, +9.22]

    # 1. Eyelids: M_Face vertices activated by eyeBlink/eyeWide inside orbital envelope
    lid_l_mask = (
        ((blink_l_mag[face_v] > 0.045) | (wide_l_mag[face_v] > 0.045))
        & (fx > 1.1)
        & (fx < 5.4)
        & (fy > 2.0)
        & (fy < 5.1)
        & (fz > 7.6)
    )
    lid_r_mask = (
        ((blink_r_mag[face_v] > 0.045) | (wide_r_mag[face_v] > 0.045))
        & (fx < -1.1)
        & (fx > -5.4)
        & (fy > 2.0)
        & (fy < 5.1)
        & (fz > 7.6)
    )
    left_eyelid = face_v[lid_l_mask]
    right_eyelid = face_v[lid_r_mask]
    eyelids = np.unique(np.concatenate([left_eyelid, right_eyelid]))

    # 2. Lips (vermilion + immediate perioral margin on M_Face)
    lip_ellip = (
        ((fx - lip_ctr[0]) / 3.05) ** 2
        + ((fy - lip_ctr[1]) / 1.42) ** 2
        + ((fz - (lip_ctr[2] - 0.35)) / 1.95) ** 2
    )
    lips_mask = (lip_ellip <= 1.0) & (fz > 9.35)
    lips = face_v[lips_mask]
    # Split upper vs lower lip cleanly using jawOpen vertical displacement
    jaw_dy_lips = jaw_delta[lips, 1]
    lower_lip = lips[jaw_dy_lips < -0.95]
    upper_lip = lips[jaw_dy_lips >= -0.95]

    # 3. Nose (bridge, dorsum, tip, alar wings, nostril sill)
    nose_top_y = float(nose_pts[:, 1].max()) + 0.55
    nose_bot_y = float(nose_pts[:, 1].min()) - 0.35
    # Tapered width from narrow nasal bridge (top) to wider alar base (bottom)
    t_nose = np.clip((nose_top_y - fy) / max(nose_top_y - nose_bot_y, 1e-4), 0.0, 1.0)
    nose_half_w = 1.05 + 1.15 * (t_nose**1.2)
    nose_mask = (
        (fy >= nose_bot_y)
        & (fy <= nose_top_y)
        & (np.abs(fx) <= nose_half_w)
        & (fz >= 9.35)
        & (~lips_mask)
        & (~lid_l_mask)
        & (~lid_r_mask)
    )
    nose = face_v[nose_mask]

    # 4. Forehead (frontal & supraorbital region above brows on M_Face)
    forehead_mask = (fy >= brow_y - 0.35) & (fy <= 11.6) & (fz >= 4.2) & (np.abs(fx) <= 7.4)
    forehead = face_v[forehead_mask]

    # 5. Neck (anterior + posterior cervical skin below submental/mandibular curve)
    skin_all = np.unique(np.concatenate([face_v, bh_outer_v]))
    sx, sy, sz = v_neutral[skin_all, 0], v_neutral[skin_all, 1], v_neutral[skin_all, 2]
    # Submental cutoff slopes from y = -7.6 under chin (z ~ 8) up to y = -5.8 at posterior occiput (z ~ -5)
    neck_y_cut = -6.2 - 0.16 * np.clip(sz, -6.0, 9.5)
    neck = skin_all[sy < neck_y_cut]

    # 6. Jaw (mandibular lower face, chin, and jawline on M_Face excluding lips and neck)
    jaw_disp_mag = np.linalg.norm(jaw_delta[face_v], axis=1)
    neck_set = set(neck.tolist())
    in_neck_face = np.array([int(v) in neck_set for v in face_v], dtype=bool)
    jaw_mask = (
        (~in_neck_face)
        & (~lips_mask)
        & (fy < -1.2)
        & ((jaw_disp_mag > 0.35) | (fy < -4.2))
        & (fz > 1.5)
    )
    jaw = face_v[jaw_mask]

    # 7. Cheeks (malar & buccal cheeks on M_Face, bilaterally split)
    cheek_base = (
        (np.abs(fx) >= 1.35)
        & (np.abs(fx) <= 7.4)
        & (fy >= -4.2)
        & (fy <= 3.35)
        & (fz >= 4.2)
        & (~lips_mask)
        & (~nose_mask)
        & (~lid_l_mask)
        & (~lid_r_mask)
        & (~in_neck_face)
    )
    cheeks = face_v[cheek_base]
    left_cheek = face_v[cheek_base & (fx > 0.0)]
    right_cheek = face_v[cheek_base & (fx < 0.0)]

    # 8. Scalp (cranial hair-bearing vault across M_BackHead outer skin + upper cranial crown of M_Face)
    bho_pts = v_neutral[bh_outer_v]
    scalp_bh = bh_outer_v[(bho_pts[:, 1] > -3.2) & ~np.isin(bh_outer_v, neck)]
    scalp_face = face_v[(fy > 10.2) | ((fy > 5.5) & (fz < 4.2))]
    scalp = np.unique(np.concatenate([scalp_bh, scalp_face]))

    # 9. Oral cavity & upper/lower dental arch sub-masks
    oral_cavity = np.unique(np.concatenate([bh_oral_v, teeth_v, gums_v]))
    teeth_lower = teeth_v[jaw_delta[teeth_v, 1] < -0.5]
    teeth_upper = teeth_v[jaw_delta[teeth_v, 1] >= -0.5]
    gums_lower_tongue = gums_v[jaw_delta[gums_v, 1] < -0.5]
    gums_upper = gums_v[jaw_delta[gums_v, 1] >= -0.5]

    left_eyeball = np.unique(np.concatenate([sub_orig_v["M_ScleraLeft"], sub_orig_v["M_IrisLeft"]]))
    right_eyeball = np.unique(np.concatenate([sub_orig_v["M_ScleraRight"], sub_orig_v["M_IrisRight"]]))

    masks: Dict[str, np.ndarray] = {
        "face": face_v,
        "cheeks": cheeks,
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
        "eyelids": eyelids,
        "left_eyelid": left_eyelid,
        "right_eyelid": right_eyelid,
        "lips": lips,
        "upper_lip": upper_lip,
        "lower_lip": lower_lip,
        "nose": nose,
        "forehead": forehead,
        "neck": neck,
        "jaw": jaw,
        "scalp": scalp,
        "oral_cavity": oral_cavity,
        "oral_pouch": bh_oral_v,
        "eye_sockets": bh_sockets_v,
        "backhead_outer": bh_outer_v,
        "teeth_upper": teeth_upper,
        "teeth_lower": teeth_lower,
        "gums_upper": gums_upper,
        "gums_lower_tongue": gums_lower_tongue,
        "left_eyeball": left_eyeball,
        "right_eyeball": right_eyeball,
        "eyelashes": np.unique(sub_orig_v["M_EyeLashes"]),
        "lacrimal_fluid": np.unique(sub_orig_v["M_LacrimalFluid"]),
        "eye_occlusion": np.unique(sub_orig_v["M_EyeOcclusion"]),
        "eye_blend": np.unique(sub_orig_v["M_EyeBlend"]),
        "fitting_verts": fitting_verts,
        "rigid_verts": rigid_verts,
        "lap_rigid_verts": lap_rigid_verts,
        "landmarks_68": landmarks_68,
    }

    for k, arr in masks.items():
        arr_i32 = np.asarray(arr, dtype=np.int32)
        if len(arr_i32) == 0:
            raise RuntimeError(f"Anatomical mask {k!r} is empty!")
        if int(arr_i32.min()) < 0 or int(arr_i32.max()) >= EXPECTED_CANONICAL_VERTS:
            raise RuntimeError(f"Anatomical mask {k!r} out of canonical range [0, {EXPECTED_CANONICAL_VERTS})")
        masks[k] = arr_i32
    return masks


def compute_viewer_transform(v_neutral: np.ndarray, pivots: np.ndarray) -> Tuple[np.float32, np.ndarray]:
    """Compute fixed similarity transform `(V_cm - viewer_offset) * viewer_scale` into Three.js viewer space.

    Matches Anatomica viewer camera presets (`y_ptp = 2.25`, eyes at `y ~ +0.20, z ~ +0.20`,
    mouth at `y ~ -0.22`) with zero per-identity drift.
    """
    y_ptp_cm = float(np.ptp(v_neutral[:, 1]))
    viewer_scale = np.float32(2.25 / max(y_ptp_cm, 1e-6))
    # Eye midpoint in canonical cm: pivots[3] (left_eye) and pivots[4] (right_eye)
    eye_mid = 0.5 * (pivots[3] + pivots[4])
    # Place eye midpoint at y = +0.20, z = +0.20 in viewer units (x = 0.0)
    offset_x = 0.0
    offset_y = float(eye_mid[1]) - (0.20 / float(viewer_scale))
    offset_z = float(eye_mid[2]) - (0.20 / float(viewer_scale))
    viewer_offset = np.array([offset_x, offset_y, offset_z], dtype=np.float32)
    return viewer_scale, viewer_offset


def build_ict_model(raw_dir: Path = ICT_RAW_DIR, out_path: Path = DEFAULT_OUT_PATH) -> Path:
    t0 = time.perf_counter()
    neutral_path = raw_dir / "generic_neutral_mesh.obj"
    vi_path = raw_dir / "vertex_indices.json"
    if not neutral_path.exists() or not vi_path.exists():
        raise FileNotFoundError(
            f"Missing ICT-FaceKit files in {raw_dir}. Run scripts/fetch_third_party_assets.py first."
        )

    vi_config = json.loads(vi_path.read_text(encoding="utf-8"))
    facs_names: List[str] = [str(x) for x in vi_config["expressions"]]
    if len(facs_names) != 53:
        raise ValueError(f"Expected 53 FACS expressions in vertex_indices.json, got {len(facs_names)}")

    expr_names: List[str] = facs_names + [n for n in EXTRA_EXPRESSION_NAMES if (raw_dir / f"{n}.obj").exists()]
    identity_names: List[str] = [f"identity{i:03d}" for i in range(100)]

    print(f"[build_ict_model] Parsing {neutral_path.name} ...")
    v_neutral, vt_all, mat_tri_arrays = parse_neutral_obj_full(neutral_path)

    sub_orig_v: Dict[str, np.ndarray] = {}
    sub_faces: Dict[str, np.ndarray] = {}
    sub_uv: Dict[str, np.ndarray] = {}
    sub_uv_udim: Dict[str, np.ndarray] = {}
    for mat_name in MATERIAL_ORDER:
        orig_v, faces, uv_tile, uv_udim = split_submesh_preserve_order(mat_tri_arrays[mat_name], vt_all)
        sub_orig_v[mat_name] = orig_v
        sub_faces[mat_name] = faces
        sub_uv[mat_name] = uv_tile
        sub_uv_udim[mat_name] = uv_udim

    bh_comp_id = classify_backhead_components(
        v_neutral,
        sub_orig_v["M_BackHead"],
        sub_faces["M_BackHead"],
    )

    oral_shell = build_oral_cavity_shell(
        v_neutral,
        sub_orig_v["M_GumsTongue"],
        sub_faces["M_GumsTongue"],
        sub_orig_v["M_BackHead"],
        sub_faces["M_BackHead"],
        bh_comp_id,
    )

    print(f"[build_ict_model] Compiling {len(expr_names)} expression deltas ...")
    expr_deltas_f32 = np.empty((len(expr_names), EXPECTED_CANONICAL_VERTS, 3), dtype=np.float32)
    for idx, ex_name in enumerate(expr_names):
        ve = fast_read_obj_vertices(raw_dir / f"{ex_name}.obj")
        expr_deltas_f32[idx] = ve - v_neutral

    print(f"[build_ict_model] Compiling {len(identity_names)} Light-Stage identity deltas ...")
    id_deltas_f32 = np.empty((len(identity_names), EXPECTED_CANONICAL_VERTS, 3), dtype=np.float32)
    for idx, id_name in enumerate(identity_names):
        vid = fast_read_obj_vertices(raw_dir / f"{id_name}.obj")
        id_deltas_f32[idx] = vid - v_neutral

    id_norms = np.linalg.norm(id_deltas_f32.reshape(len(identity_names), -1), axis=1).astype(np.float32)

    jaw_open_idx = expr_names.index("jawOpen")
    pivots, eye_radii = compute_anatomical_pivots(v_neutral, sub_orig_v, expr_deltas_f32[jaw_open_idx])
    viewer_scale, viewer_offset = compute_viewer_transform(v_neutral, pivots)

    masks = build_anatomical_masks(
        v_neutral=v_neutral,
        vi_config=vi_config,
        sub_orig_v=sub_orig_v,
        bh_comp_id=bh_comp_id,
        expr_names=expr_names,
        expr_deltas=expr_deltas_f32,
    )

    # Pack into fast-loading uncompressed float16/float32 .npz (< 50 ms load latency)
    payload: Dict[str, np.ndarray] = {
        "format_version": np.array("anatomica_ict_v3_phase1", dtype="<U32"),
        "license": np.array("MIT (USC-ICT/ICT-FaceKit)", dtype="<U32"),
        "v_neutral": v_neutral.astype(np.float32),
        "viewer_scale": np.array(viewer_scale, dtype=np.float32),
        "viewer_offset": viewer_offset.astype(np.float32),
        "material_names": np.array(MATERIAL_ORDER, dtype="<U24"),
        "facs_count": np.int32(len(facs_names)),
        "expression_names": np.array(expr_names, dtype="<U24"),
        "expression_deltas": expr_deltas_f32.astype(np.float16),
        "identity_names": np.array(identity_names, dtype="<U16"),
        "identity_deltas": id_deltas_f32.astype(np.float16),
        "identity_singular_norms": id_norms,
        "joint_names": np.array(JOINT_NAMES, dtype="<U16"),
        "joint_pivots": pivots.astype(np.float32),
        "eye_radii_cm": eye_radii.astype(np.float32),
        "sub_M_BackHead_comp_id": bh_comp_id,
        **oral_shell,
    }

    for mat_name in MATERIAL_ORDER:
        payload[f"sub_{mat_name}_orig_v"] = sub_orig_v[mat_name]
        payload[f"sub_{mat_name}_faces"] = sub_faces[mat_name]
        payload[f"sub_{mat_name}_uv"] = sub_uv[mat_name]
        payload[f"sub_{mat_name}_uv_udim"] = sub_uv_udim[mat_name]

    mask_names = tuple(sorted(masks.keys()))
    payload["mask_names"] = np.array(mask_names, dtype="<U24")
    for m_name in mask_names:
        payload[f"mask_{m_name}"] = masks[m_name]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use uncompressed np.savez so runtime loading avoids zlib CPU overhead (< 50 ms load)
    np.savez(out_path, **payload)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    elapsed_s = time.perf_counter() - t0
    print(
        f"[build_ict_model] Wrote {out_path} ({size_mb:.2f} MB) in {elapsed_s:.2f}s | "
        f"canonical_verts={len(v_neutral)}, materials={len(MATERIAL_ORDER)}, "
        f"expressions={len(expr_names)} (53 FACS + {len(expr_names)-53} extra), "
        f"identities={len(identity_names)}, masks={len(mask_names)}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile ICT-FaceKit into assets/ict/ict_model.npz.")
    parser.add_argument("--raw-dir", type=Path, default=ICT_RAW_DIR, help="Path to raw ICT-FaceKit directory.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output .npz path.")
    args = parser.parse_args()
    build_ict_model(raw_dir=args.raw_dir, out_path=args.out)


if __name__ == "__main__":
    main()
