"""Sparse Loop subdivision operator (L1) for FLAME 2023 Open + UV & mask propagation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from src.renderers.flame.export import split_mesh_on_uv_seams_indices


@dataclass
class LoopSubdivOperator:
    """Precomputed sparse Loop subdivision operator and static topology tables."""

    S: sparse.csr_matrix
    faces_hi: np.ndarray
    vt_hi: np.ndarray
    ft_hi: np.ndarray
    masks_hi: Dict[str, np.ndarray]
    split_v_idx: np.ndarray
    split_uv: np.ndarray
    split_faces: np.ndarray

    def subdivide_vertices(self, verts_5k: np.ndarray) -> np.ndarray:
        """Apply sparse Loop subdivision S @ V_5k in < 5 ms CPU."""
        return np.asarray(self.S @ verts_5k, dtype=np.float64)

    def subdivide_colors(self, colors_5k: np.ndarray) -> np.ndarray:
        """Interpolate per-vertex RGBA colors across the Loop subdivision operator."""
        return np.asarray(self.S @ colors_5k, dtype=np.float64)

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "S_data": self.S.data.astype(np.float64),
            "S_indices": self.S.indices.astype(np.int32),
            "S_indptr": self.S.indptr.astype(np.int32),
            "S_shape": np.asarray(self.S.shape, dtype=np.int64),
            "faces_hi": self.faces_hi.astype(np.int64),
            "vt_hi": self.vt_hi.astype(np.float64),
            "ft_hi": self.ft_hi.astype(np.int64),
            "split_v_idx": self.split_v_idx.astype(np.int64),
            "split_uv": self.split_uv.astype(np.float64),
            "split_faces": self.split_faces.astype(np.int64),
        }
        for name, idx in self.masks_hi.items():
            payload[f"mask_{name}"] = np.asarray(idx, dtype=np.int64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: Path) -> "LoopSubdivOperator":
        with np.load(path, allow_pickle=False) as data:
            shape = tuple(int(x) for x in data["S_shape"])
            S = sparse.csr_matrix(
                (
                    np.asarray(data["S_data"], dtype=np.float64),
                    np.asarray(data["S_indices"], dtype=np.int32),
                    np.asarray(data["S_indptr"], dtype=np.int32),
                ),
                shape=shape,
            )
            masks_hi = {
                k[len("mask_"):]: np.asarray(data[k], dtype=np.int64)
                for k in data.files
                if k.startswith("mask_")
            }
            return cls(
                S=S,
                faces_hi=np.asarray(data["faces_hi"], dtype=np.int64),
                vt_hi=np.asarray(data["vt_hi"], dtype=np.float64),
                ft_hi=np.asarray(data["ft_hi"], dtype=np.int64),
                masks_hi=masks_hi,
                split_v_idx=np.asarray(data["split_v_idx"], dtype=np.int64),
                split_uv=np.asarray(data["split_uv"], dtype=np.float64),
                split_faces=np.asarray(data["split_faces"], dtype=np.int64),
            )


def build_loop_subdivision_operator(
    num_verts: int,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    masks: Optional[Dict[str, np.ndarray]] = None,
) -> LoopSubdivOperator:
    """Build exact 1-level Loop subdivision matrix S, subdivided faces, UVs, masks, and seam splits."""
    faces = np.asarray(faces, dtype=np.int64)
    vt = np.asarray(vt, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.int64)
    masks = masks or {}

    # 1. Edge -> incident face opposite vertices & vertex adjacency
    edge_opposites: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    vert_neighbors: List[set] = [set() for _ in range(num_verts)]
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        vert_neighbors[a].update((b, c))
        vert_neighbors[b].update((a, c))
        vert_neighbors[c].update((a, b))
        edge_opposites[(min(a, b), max(a, b))].append(c)
        edge_opposites[(min(b, c), max(b, c))].append(a)
        edge_opposites[(min(c, a), max(c, a))].append(b)

    sorted_edges = sorted(edge_opposites.keys())
    edge_to_odd_idx: Dict[Tuple[int, int], int] = {
        edge: num_verts + idx for idx, edge in enumerate(sorted_edges)
    }

    boundary_neighbors: List[List[int]] = [[] for _ in range(num_verts)]
    for (u, w), opp in edge_opposites.items():
        if len(opp) == 1:
            boundary_neighbors[u].append(w)
            boundary_neighbors[w].append(u)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []

    # 2. Even (original) vertex weights using Warren's Loop rule
    for v_idx in range(num_verts):
        b_nbrs = boundary_neighbors[v_idx]
        if len(b_nbrs) == 2:
            rows.extend((v_idx, v_idx, v_idx))
            cols.extend((v_idx, b_nbrs[0], b_nbrs[1]))
            vals.extend((0.75, 0.125, 0.125))
        elif len(b_nbrs) > 0:
            rows.append(v_idx)
            cols.append(v_idx)
            vals.append(1.0)
        else:
            nbrs = sorted(vert_neighbors[v_idx])
            k = len(nbrs)
            if k == 0:
                rows.append(v_idx)
                cols.append(v_idx)
                vals.append(1.0)
            else:
                beta = (3.0 / 16.0) if k == 3 else (3.0 / (8.0 * k))
                rows.append(v_idx)
                cols.append(v_idx)
                vals.append(1.0 - k * beta)
                for nb in nbrs:
                    rows.append(v_idx)
                    cols.append(nb)
                    vals.append(beta)

    # 3. Odd (edge midpoint) vertex weights
    for edge in sorted_edges:
        odd_idx = edge_to_odd_idx[edge]
        u, w = edge
        opp = edge_opposites[edge]
        if len(opp) == 2:
            o1, o2 = opp[0], opp[1]
            rows.extend((odd_idx, odd_idx, odd_idx, odd_idx))
            cols.extend((u, w, o1, o2))
            vals.extend((0.375, 0.375, 0.125, 0.125))
        else:
            rows.extend((odd_idx, odd_idx))
            cols.extend((u, w))
            vals.extend((0.5, 0.5))

    n_hi = num_verts + len(sorted_edges)
    S = sparse.coo_matrix(
        (np.asarray(vals, dtype=np.float64), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_hi, num_verts),
    ).tocsr()

    # 4. 4-way triangle subdivision preserving winding
    faces_hi = np.empty((len(faces) * 4, 3), dtype=np.int64)
    for fi, tri in enumerate(faces):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ab = edge_to_odd_idx[(min(a, b), max(a, b))]
        bc = edge_to_odd_idx[(min(b, c), max(b, c))]
        ca = edge_to_odd_idx[(min(c, a), max(c, a))]
        base = fi * 4
        faces_hi[base] = (a, ab, ca)
        faces_hi[base + 1] = (ab, b, bc)
        faces_hi[base + 2] = (ca, bc, c)
        faces_hi[base + 3] = (ab, bc, ca)

    # 5. Subdivide UV coordinates along UV edges in matching 4-triangle order (keeps seams crisp)
    uv_edge_to_idx: Dict[Tuple[int, int], int] = {}
    uv_list: List[np.ndarray] = [vt[i] for i in range(len(vt))]

    def _get_uv_mid(ta: int, tb: int) -> int:
        key = (min(ta, tb), max(ta, tb))
        existing = uv_edge_to_idx.get(key)
        if existing is not None:
            return existing
        new_idx = len(uv_list)
        uv_list.append(0.5 * (vt[ta] + vt[tb]))
        uv_edge_to_idx[key] = new_idx
        return new_idx

    ft_hi = np.empty((len(ft) * 4, 3), dtype=np.int64)
    for fi, tri in enumerate(ft):
        ta, tb, tc = int(tri[0]), int(tri[1]), int(tri[2])
        tab = _get_uv_mid(ta, tb)
        tbc = _get_uv_mid(tb, tc)
        tca = _get_uv_mid(tc, ta)
        base = fi * 4
        ft_hi[base] = (ta, tab, tca)
        ft_hi[base + 1] = (tab, tb, tbc)
        ft_hi[base + 2] = (tca, tbc, tc)
        ft_hi[base + 3] = (tab, tbc, tca)

    vt_hi = np.vstack(uv_list).astype(np.float64)

    # 6. Propagate masks: odd vertex inherits mask iff both endpoints belong to mask
    masks_hi: Dict[str, np.ndarray] = {}
    for mask_name, raw_ids in masks.items():
        orig_set = set(int(i) for i in np.asarray(raw_ids, dtype=np.int64).tolist())
        hi_ids = sorted(orig_set)
        for edge in sorted_edges:
            if edge[0] in orig_set and edge[1] in orig_set:
                hi_ids.append(edge_to_odd_idx[edge])
        masks_hi[mask_name] = np.asarray(hi_ids, dtype=np.int64)

    # 7. Precompute UV-seam split index tables once
    split_v_idx, split_uv, split_faces = split_mesh_on_uv_seams_indices(faces_hi, vt_hi, ft_hi)

    return LoopSubdivOperator(
        S=S,
        faces_hi=faces_hi,
        vt_hi=vt_hi,
        ft_hi=ft_hi,
        masks_hi=masks_hi,
        split_v_idx=split_v_idx,
        split_uv=split_uv,
        split_faces=split_faces,
    )
