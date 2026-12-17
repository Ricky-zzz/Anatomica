"""Headless Blender script: CC-BY-4.0 seam-at-back UV unwrap of FLAME 2023 Open.

Produces assets/flame/flame_uv.npz containing:
  - vt: (M, 2) float64 UV coordinates in [0, 1]
  - ft: (9976, 3) int64 per-face UV corner indices matching FLAME faces
  - seam_edges: (K, 2) int64 vertex-index pairs marked as seams
  - face_island_ids: (9976,) int64 UV island index per face

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/unwrap_flame.py
"""

from __future__ import annotations

from collections import defaultdict
import heapq
import io
from pathlib import Path
import pickle
from typing import Dict, List, Set, Tuple

import bmesh
import bpy
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
FLAME_PATH = BASE_DIR / "assets" / "flame" / "flame2023_Open.pkl"
MASKS_PATH = BASE_DIR / "assets" / "flame" / "FLAME_masks.pkl"
OUT_UV_PATH = BASE_DIR / "assets" / "flame" / "flame_uv.npz"


def _dijkstra_back_seam(
    verts: np.ndarray,
    faces: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> Set[Tuple[int, int]]:
    """Find a 1-edge-wide posterior midline seam from neck bottom to crown."""
    eb_l = set(int(i) for i in masks.get("left_eyeball", []))
    eb_r = set(int(i) for i in masks.get("right_eyeball", []))
    face_set = set(int(i) for i in masks.get("face", []))
    excluded = eb_l | eb_r

    # Find boundary vertices (edges incident to 1 face)
    edge_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    adj: Dict[int, List[int]] = defaultdict(list)
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (min(u, w), max(u, w))
            edge_counts[key] += 1
    for (u, w), _cnt in edge_counts.items():
        if u in excluded or w in excluded:
            continue
        mid = 0.5 * (verts[u] + verts[w])
        if mid[2] >= 0.005:
            continue
        if u in face_set or w in face_set:
            continue
        adj[u].append(w)
        adj[w].append(u)

    neck_boundary = [
        v
        for (u, w), cnt in edge_counts.items()
        if cnt == 1
        for v in (u, w)
        if v not in excluded and verts[v, 1] < -0.10 and verts[v, 2] < -0.08
    ]
    if not neck_boundary:
        raise RuntimeError("Could not find posterior neck boundary vertices for seam.")
    start_v = min(neck_boundary, key=lambda v: (abs(float(verts[v, 0])), float(verts[v, 1])))

    # Target crown vertex near top-middle behind forehead
    crown_candidates = [
        v for v in adj.keys() if verts[v, 1] > 0.120 and -0.050 <= verts[v, 2] <= -0.012
    ]
    if not crown_candidates:
        raise RuntimeError("Could not find upper crown anchor vertex for back seam.")
    end_v = min(
        crown_candidates,
        key=lambda v: (abs(float(verts[v, 0])), -float(verts[v, 1])),
    )

    dist: Dict[int, float] = {start_v: 0.0}
    prev: Dict[int, int] = {}
    pq: List[Tuple[float, int]] = [(0.0, start_v)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if u == end_v:
            break
        if d_u > dist.get(u, float("inf")):
            continue
        for w in adj[u]:
            edge_len = float(np.linalg.norm(verts[w] - verts[u]))
            mid_x = 0.5 * float(verts[u, 0] + verts[w, 0])
            cost = edge_len * (1.0 + 40.0 * abs(mid_x))
            nd = d_u + cost
            if nd < dist.get(w, float("inf")):
                dist[w] = nd
                prev[w] = u
                heapq.heappush(pq, (nd, w))

    if end_v not in prev:
        raise RuntimeError(f"Dijkstra back seam failed to connect {start_v} -> {end_v}.")

    seam_edges: Set[Tuple[int, int]] = set()
    cur = end_v
    while cur != start_v:
        p = prev[cur]
        seam_edges.add((min(p, cur), max(p, cur)))
        cur = p
    return seam_edges


def _ear_boundary_seams(
    faces: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> Set[Tuple[int, int]]:
    seam_edges: Set[Tuple[int, int]] = set()
    for ear_key in ("left_ear", "right_ear"):
        ear_set = set(int(i) for i in masks.get(ear_key, []))
        for tri in faces:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for u, w in ((a, b), (b, c), (c, a)):
                if (u in ear_set) != (w in ear_set):
                    seam_edges.add((min(u, w), max(u, w)))
    return seam_edges


def _eyeball_coronal_seams(
    verts: np.ndarray,
    faces: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> Set[Tuple[int, int]]:
    seam_edges: Set[Tuple[int, int]] = set()
    for eb_key in ("left_eyeball", "right_eyeball"):
        eb_idx = np.asarray(masks.get(eb_key, []), dtype=np.int64)
        if len(eb_idx) == 0:
            continue
        eb_set = set(int(i) for i in eb_idx.tolist())
        z_cut = float(verts[eb_idx, 2].mean()) - 0.003
        for tri in faces:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            if a not in eb_set:
                continue
            for u, w in ((a, b), (b, c), (c, a)):
                if (verts[u, 2] >= z_cut) != (verts[w, 2] >= z_cut):
                    seam_edges.add((min(u, w), max(u, w)))
    return seam_edges


def _collect_uv_islands(
    faces: np.ndarray,
    seam_edges: Set[Tuple[int, int]],
) -> List[List[int]]:
    """Group face indices into UV islands (faces connected across non-seam shared edges)."""
    edge_to_faces: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for fi, tri in enumerate(faces):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (min(u, w), max(u, w))
            if key not in seam_edges:
                edge_to_faces[key].append(fi)

    f_adj: List[List[int]] = [[] for _ in range(len(faces))]
    for adj_faces in edge_to_faces.values():
        if len(adj_faces) == 2:
            f0, f1 = adj_faces[0], adj_faces[1]
            f_adj[f0].append(f1)
            f_adj[f1].append(f0)

    visited = [False] * len(faces)
    islands: List[List[int]] = []
    for fi in range(len(faces)):
        if visited[fi]:
            continue
        stack = [fi]
        visited[fi] = True
        comp: List[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in f_adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        islands.append(comp)
    islands.sort(key=len, reverse=True)
    return islands


def _orient_and_pack_islands(
    face_uvs: np.ndarray,
    faces: np.ndarray,
    islands: List[List[int]],
    masks: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Orient hero head island upright + viewer-consistent and pack auxiliary islands cleanly."""
    out = face_uvs.copy()
    face_island_ids = np.zeros(len(faces), dtype=np.int64)
    for isl_id, f_list in enumerate(islands):
        face_island_ids[f_list] = isl_id

    # Hero island is islands[0] (largest, contains face)
    hero_faces = np.asarray(islands[0], dtype=np.int64)

    def _mask_uv_centroid(mask_key: str) -> np.ndarray:
        m_set = set(int(i) for i in masks.get(mask_key, []))
        pts = []
        for fi in hero_faces:
            for ci in range(3):
                if int(faces[fi, ci]) in m_set:
                    pts.append(out[fi, ci])
        return np.mean(pts, axis=0)

    uv_lips = _mask_uv_centroid("lips")
    uv_forehead = _mask_uv_centroid("forehead")
    uv_l_eye = _mask_uv_centroid("left_eye_region")
    uv_r_eye = _mask_uv_centroid("right_eye_region")

    up_vec = uv_forehead - uv_lips
    up_angle = float(np.arctan2(up_vec[1], up_vec[0]))
    rot = (0.5 * np.pi) - up_angle
    c, s = float(np.cos(rot)), float(np.sin(rot))
    R = np.array([[c, -s], [s, c]], dtype=np.float64)

    hero_pts = out[hero_faces].reshape(-1, 2)
    centroid = hero_pts.mean(axis=0)
    out[hero_faces] = ((hero_pts - centroid) @ R.T + centroid).reshape(-1, 3, 2)

    # Ensure patient left (+X) sits at higher U than patient right (-X) (portrait orientation)
    uv_l_eye_rot = _mask_uv_centroid("left_eye_region")
    uv_r_eye_rot = _mask_uv_centroid("right_eye_region")
    if uv_l_eye_rot[0] < uv_r_eye_rot[0]:
        hero_pts = out[hero_faces].reshape(-1, 2)
        hero_pts[:, 0] = 2.0 * centroid[0] - hero_pts[:, 0]
        out[hero_faces] = hero_pts.reshape(-1, 3, 2)

    # Scale hero island aspect-preservingly into u in [0.02, 0.98], v in [0.02, 0.77]
    hero_pts = out[hero_faces].reshape(-1, 2)
    h_min = hero_pts.min(axis=0)
    h_max = hero_pts.max(axis=0)
    h_span = np.maximum(h_max - h_min, 1e-8)
    box_w, box_h = 0.96, 0.75
    scale = min(box_w / float(h_span[0]), box_h / float(h_span[1]))
    scaled_w = float(h_span[0]) * scale
    u_offset = 0.02 + 0.5 * (box_w - scaled_w)
    v_offset = 0.02
    hero_norm = (hero_pts - h_min) * scale + np.array([u_offset, v_offset])
    out[hero_faces] = hero_norm.reshape(-1, 3, 2)

    # Pack auxiliary islands (ears + eyeball halves) cleanly into top strip v in [0.80, 0.98]
    aux_islands = islands[1:]
    if aux_islands:
        n_aux = len(aux_islands)
        slot_margin = 0.015
        total_w = 0.96 - slot_margin * max(n_aux - 1, 0)
        slot_w = total_w / n_aux
        slot_h = 0.18
        for idx, f_list in enumerate(aux_islands):
            fi_arr = np.asarray(f_list, dtype=np.int64)
            pts = out[fi_arr].reshape(-1, 2)
            p_min = pts.min(axis=0)
            p_max = pts.max(axis=0)
            p_span = np.maximum(p_max - p_min, 1e-8)
            s_aux = min(slot_w / float(p_span[0]), slot_h / float(p_span[1]))
            sx_w = float(p_span[0]) * s_aux
            sy_h = float(p_span[1]) * s_aux
            x0 = 0.02 + idx * (slot_w + slot_margin) + 0.5 * (slot_w - sx_w)
            y0 = 0.80 + 0.5 * (slot_h - sy_h)
            out[fi_arr] = ((pts - p_min) * s_aux + np.array([x0, y0])).reshape(-1, 3, 2)

    return out, face_island_ids


def _deduplicate_uvs(face_uvs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate (F, 3, 2) corner UVs into compact (vt, ft)."""
    flat = np.round(face_uvs.reshape(-1, 2), decimals=7)
    uv_map: Dict[Tuple[float, float], int] = {}
    vt_list: List[np.ndarray] = []
    ft_flat = np.empty(len(flat), dtype=np.int64)
    for i, uv in enumerate(flat):
        key = (float(uv[0]), float(uv[1]))
        idx = uv_map.get(key)
        if idx is None:
            idx = len(vt_list)
            uv_map[key] = idx
            vt_list.append(face_uvs.reshape(-1, 2)[i])
        ft_flat[i] = idx
    return np.asarray(vt_list, dtype=np.float64), ft_flat.reshape(-1, 3)


def _load_flame_template_only(pkl_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load v_template and f from FLAME pickle without requiring scipy inside Blender."""

    class _DummySparse:
        def __init__(self, *args, **kwargs):
            pass

        def __setstate__(self, state):
            pass

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.startswith("scipy"):
                return _DummySparse
            return super().find_class(module, name)

    raw = pkl_path.read_bytes()
    data = _Unpickler(io.BytesIO(raw), encoding="latin1").load()
    return np.asarray(data["v_template"], dtype=np.float64), np.asarray(data["f"], dtype=np.int64)


def main() -> None:
    verts, faces = _load_flame_template_only(FLAME_PATH)
    with open(MASKS_PATH, "rb") as f:
        masks_raw = pickle.load(f, encoding="latin1")
    masks = {k: np.asarray(v, dtype=np.int64) for k, v in masks_raw.items()}

    back_seams = _dijkstra_back_seam(verts, faces, masks)
    ear_seams = _ear_boundary_seams(faces, masks)
    eye_seams = _eyeball_coronal_seams(verts, faces, masks)
    all_seams = back_seams | ear_seams | eye_seams

    # Reset scene and build mesh preserving exact vertex/face order
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh_data = bpy.data.meshes.new("FLAME_Canonical")
    mesh_data.from_pydata(verts.tolist(), [], faces.tolist())
    mesh_data.update()

    obj = bpy.data.objects.new("FLAME_Canonical", mesh_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Mark seams via bmesh without altering topology
    bm = bmesh.new()
    bm.from_mesh(mesh_data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.new("UVMap")
    seam_count = 0
    for edge in bm.edges:
        key = (min(edge.verts[0].index, edge.verts[1].index), max(edge.verts[0].index, edge.verts[1].index))
        if key in all_seams:
            edge.seam = True
            seam_count += 1
    bm.to_mesh(mesh_data)
    bm.free()

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Read per-face corner UVs in exact face order
    uv_attr = mesh_data.uv_layers.active.data
    face_uvs = np.empty((len(faces), 3, 2), dtype=np.float64)
    for fi, poly in enumerate(mesh_data.polygons):
        assert poly.loop_total == 3, f"Expected triangle face, got {poly.loop_total}"
        for ci, loop_idx in enumerate(poly.loop_indices):
            face_uvs[fi, ci] = (uv_attr[loop_idx].uv[0], uv_attr[loop_idx].uv[1])

    islands = _collect_uv_islands(faces, all_seams)
    packed_uvs, face_island_ids = _orient_and_pack_islands(face_uvs, faces, islands, masks)
    vt, ft = _deduplicate_uvs(packed_uvs)

    if np.isnan(vt).any() or vt.min() < 0.0 or vt.max() > 1.0:
        raise RuntimeError(f"Invalid UV range: min={vt.min()}, max={vt.max()}")

    seam_arr = np.asarray(sorted(all_seams), dtype=np.int64)
    OUT_UV_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_UV_PATH,
        vt=vt,
        ft=ft,
        seam_edges=seam_arr,
        face_island_ids=face_island_ids,
    )
    print(
        f"Unwrapped FLAME -> {OUT_UV_PATH} | "
        f"vt={vt.shape}, ft={ft.shape}, seams={seam_count} "
        f"(back={len(back_seams)}, ears={len(ear_seams)}, eyes={len(eye_seams)}), "
        f"islands={len(islands)}"
    )


if __name__ == "__main__":
    main()
