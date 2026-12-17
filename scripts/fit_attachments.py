"""Fit MIT ICT-FaceKit sub-meshes and CC0 MakeHuman hair/eyebrow assets onto neutral FLAME 20k.

Reads:
  - assets/flame/flame2023_Open.pkl, FLAME_masks.pkl, loop_subdiv_L1.npz
  - assets/third_party/ict_facekit/generic_neutral_mesh.obj
  - assets/third_party/makehuman_cc0/system/{hair,eyebrows}/...

Writes:
  - assets/flame/attachments/{eyelashes,eye_occlusion,lacrimal_meniscus,teeth,gums_tongue}.npz
  - assets/flame/attachments/{eyebrow_female,eyebrow_male}.npz
  - assets/flame/attachments/{hair_bob01,hair_ponytail01,hair_short02,hair_short04}.npz
  - assets/flame/attachments/textures/*.png

Usage:
    .venv\\Scripts\\python.exe scripts/fit_attachments.py
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame.attachments import (
    ATTACHMENTS_DIR,
    ATTACHMENTS_TEX_DIR,
    SurfaceAttachment,
    bind_points_to_surface,
)
from src.renderers.flame.model import load_flame_masks, load_flame_model, load_loop_subdiv

FLAME_DIR = BASE_DIR / "assets" / "flame"
ICT_OBJ_PATH = BASE_DIR / "assets" / "third_party" / "ict_facekit" / "generic_neutral_mesh.obj"
MH_SYS_DIR = BASE_DIR / "assets" / "third_party" / "makehuman_cc0" / "system"


def _canonical_flame_20k() -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    fd = load_flame_model(FLAME_DIR / "flame2023_Open.pkl")
    masks_5k = load_flame_masks(FLAME_DIR)
    subdiv = load_loop_subdiv(FLAME_DIR)
    if subdiv is None:
        raise RuntimeError("Missing assets/flame/loop_subdiv_L1.npz. Run scripts/build_subdiv.py first.")

    v0 = fd["v_template"].copy()
    scale = 2.25 / max(float(np.ptp(v0[:, 1])), 1e-6)
    v0 *= scale
    core = np.unique(np.concatenate([masks_5k["face"], masks_5k["scalp"]]))
    ctr = v0[core].mean(axis=0)
    ctr[1] -= 0.04
    ctr[2] -= 0.12
    v0 -= ctr

    v_hi = subdiv.subdivide_vertices(v0)
    return v_hi, subdiv.faces_hi, subdiv.masks_hi


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float64)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    return vn


def _faces_for_mask(faces_hi: np.ndarray, vert_indices: np.ndarray, require_all: bool = False) -> np.ndarray:
    v_set = set(int(i) for i in np.asarray(vert_indices, dtype=np.int64).tolist())
    if require_all:
        mask = [all(int(v) in v_set for v in tri) for tri in faces_hi]
    else:
        mask = [any(int(v) in v_set for v in tri) for tri in faces_hi]
    return np.nonzero(np.asarray(mask, dtype=bool))[0].astype(np.int64)


def _save_and_verify(
    att: SurfaceAttachment,
    ref_points: np.ndarray,
    verts_hi: np.ndarray,
    faces_hi: np.ndarray,
) -> None:
    out_path = ATTACHMENTS_DIR / f"{att.name}.npz"
    att.save_npz(out_path)
    loaded = SurfaceAttachment.load_npz(out_path)
    recon = loaded.evaluate(verts_hi, faces_hi)
    err = float(np.max(np.linalg.norm(recon - ref_points, axis=1)))
    assert err < 1e-9, f"Attachment {att.name} reconstruction error too high: {err}"
    print(f"  saved {att.name:18s}: verts={len(ref_points):5d}, faces={len(att.faces):5d}, max_err={err:.2e}")


def _fit_ict_facekit(verts_hi: np.ndarray, faces_hi: np.ndarray, masks_hi: Dict[str, np.ndarray]) -> None:
    print("Fitting MIT ICT-FaceKit sub-meshes...")
    ict = trimesh.load(ICT_OBJ_PATH, process=False)

    ict_sl = np.asarray(ict.geometry["M_ScleraLeft"].vertices, dtype=np.float64).mean(axis=0)
    ict_sr = np.asarray(ict.geometry["M_ScleraRight"].vertices, dtype=np.float64).mean(axis=0)
    ict_ipd = float(np.linalg.norm(ict_sl - ict_sr))

    fl_l_c = verts_hi[masks_hi["left_eyeball"]].mean(axis=0)
    fl_r_c = verts_hi[masks_hi["right_eyeball"]].mean(axis=0)
    fl_ipd = float(np.linalg.norm(fl_l_c - fl_r_c))
    s_ict = fl_ipd / max(ict_ipd, 1e-6)

    # Eye-region faces EXCLUDING eyeball faces so lashes/occlusion deform with eyelids (ptosis)
    eb_all = set(masks_hi["left_eyeball"].tolist()) | set(masks_hi["right_eyeball"].tolist())
    er_l_faces = np.array([
        fi for fi in _faces_for_mask(faces_hi, masks_hi["left_eye_region"])
        if all(int(v) not in eb_all for v in faces_hi[fi])
    ], dtype=np.int64)
    er_r_faces = np.array([
        fi for fi in _faces_for_mask(faces_hi, masks_hi["right_eye_region"])
        if all(int(v) not in eb_all for v in faces_hi[fi])
    ], dtype=np.int64)

    ocular_specs = [
        ("eyelashes", "ocular", "M_EyeLashes", np.array([0.0, 0.011, 0.008])),
        ("eye_occlusion", "ocular", "M_EyeOcclusion", np.array([0.0, 0.010, 0.004])),
        ("lacrimal_meniscus", "ocular", "M_LacrimalFluid", np.array([0.0, 0.011, 0.005])),
    ]

    for att_name, part_type, geom_name, nudge in ocular_specs:
        geom = ict.geometry[geom_name]
        # For M_EyeLashes, keep only 1 crisp upper lash strip + 1 delicate lower strip per eye
        # (ICT packs 3 overlapping strips per lid which look like thick eyeliner when stacked)
        if geom_name == "M_EyeLashes":
            sub_parts = geom.split(only_watertight=False)
            kept = [(float(np.asarray(comp.vertices)[:, 1].mean()), comp) for comp in sub_parts]
            kept.sort(key=lambda t: t[0], reverse=True)
            upper_l = next(c for cy, c in kept if cy > 3.5 and c.vertices[:, 0].mean() > 0)
            upper_r = next(c for cy, c in kept if cy > 3.5 and c.vertices[:, 0].mean() < 0)
            for c_part in (upper_l, upper_r):
                uv_p = np.asarray(c_part.visual.uv, dtype=np.float64).copy()
                u_min, u_max = uv_p[:, 0].min(), uv_p[:, 0].max()
                v_min, v_max = uv_p[:, 1].min(), uv_p[:, 1].max()
                uv_p[:, 0] = (uv_p[:, 0] - u_min) / max(u_max - u_min, 1e-6)
                # Flip V so v=0 is eyelid root (high Z_raw? no, high uv[:,1]) and v=1 is lash tip
                uv_p[:, 1] = 1.0 - (uv_p[:, 1] - v_min) / max(v_max - v_min, 1e-6)
                c_part.visual.uv = uv_p
            comb = trimesh.util.concatenate([upper_l, upper_r])
            v_raw = np.asarray(comb.vertices, dtype=np.float64)
            f_raw = np.asarray(comb.faces, dtype=np.int64)
            uv_raw = np.asarray(comb.visual.uv, dtype=np.float64)
        else:
            v_raw = np.asarray(geom.vertices, dtype=np.float64)
            f_raw = np.asarray(geom.faces, dtype=np.int64)
            uv_raw = np.asarray(geom.visual.uv, dtype=np.float64) if getattr(geom.visual, "uv", None) is not None else None

        is_left = v_raw[:, 0] >= 0.0
        v_fit = np.empty_like(v_raw)
        v_fit[is_left] = (v_raw[is_left] - ict_sl) * s_ict + fl_l_c + nudge
        v_fit[~is_left] = (v_raw[~is_left] - ict_sr) * s_ict + fl_r_c + nudge * np.array([-1.0, 1.0, 1.0])

        # Bind left side strictly to left_eye_region and right side strictly to right_eye_region
        n_v = len(v_fit)
        tri_ids = np.empty(n_v, dtype=np.int64)
        bary = np.empty((n_v, 3), dtype=np.float64)
        local_off = np.empty((n_v, 3), dtype=np.float64)
        ref_el = np.empty(n_v, dtype=np.float64)

        for mask_side, cand_faces in ((is_left, er_l_faces), (~is_left, er_r_faces)):
            if not np.any(mask_side):
                continue
            t_id, b_w, l_off, r_el = bind_points_to_surface(v_fit[mask_side], verts_hi, faces_hi, cand_faces)
            tri_ids[mask_side] = t_id
            bary[mask_side] = b_w
            local_off[mask_side] = l_off
            ref_el[mask_side] = r_el

        att = SurfaceAttachment(
            name=att_name,
            part_type=part_type,
            tri_ids=tri_ids,
            bary=bary,
            local_offset=local_off,
            ref_edge_len=ref_el,
            faces=f_raw,
            uv=uv_raw,
        )
        _save_and_verify(att, v_fit, verts_hi, faces_hi)

    # Oral sub-meshes: M_Teeth & M_GumsTongue recessed cleanly inside closed FLAME oral cavity
    fl_lips = verts_hi[masks_hi["lips"]]
    fl_lip_c = fl_lips.mean(axis=0)
    lip_y = float(fl_lip_c[1])
    fl_lip_back_z = float(fl_lips[:, 2].min())
    ict_teeth_v = np.asarray(ict.geometry["M_Teeth"].vertices, dtype=np.float64)
    ict_teeth_c = ict_teeth_v.mean(axis=0)
    ict_teeth_front_z = float(ict_teeth_v[:, 2].max())
    s_oral = s_ict * 0.72
    # Guarantee teeth & gums sit strictly behind the inner lip seam (never poking through closed lips)
    oral_z_shift = (fl_lip_back_z - 0.025) - ((ict_teeth_front_z - ict_teeth_c[2]) * s_oral + fl_lip_c[2])

    oral_cand_faces = np.array([
        fi for fi in _faces_for_mask(faces_hi, masks_hi["lips"])
        if all(int(v) not in eb_all for v in faces_hi[fi])
    ], dtype=np.int64)
    upper_oral = np.array([fi for fi in oral_cand_faces if verts_hi[faces_hi[fi], 1].mean() >= lip_y], dtype=np.int64)
    lower_oral = np.array([fi for fi in oral_cand_faces if verts_hi[faces_hi[fi], 1].mean() < lip_y], dtype=np.int64)

    for att_name, geom_name in (("teeth", "M_Teeth"), ("gums_tongue", "M_GumsTongue")):
        geom = ict.geometry[geom_name]
        v_raw = np.asarray(geom.vertices, dtype=np.float64)
        f_raw = np.asarray(geom.faces, dtype=np.int64)
        uv_raw = np.asarray(geom.visual.uv, dtype=np.float64) if getattr(geom.visual, "uv", None) is not None else None

        v_fit = (v_raw - ict_teeth_c) * s_oral + fl_lip_c + np.array([0.0, -0.004, oral_z_shift])
        is_up = v_fit[:, 1] >= lip_y
        tri_ids = np.empty(len(v_fit), dtype=np.int64)
        bary = np.empty((len(v_fit), 3), dtype=np.float64)
        local_off = np.empty((len(v_fit), 3), dtype=np.float64)
        ref_el = np.empty(len(v_fit), dtype=np.float64)
        for m_up, cand in ((is_up, upper_oral), (~is_up, lower_oral)):
            if not np.any(m_up):
                continue
            t_id, b_w, l_off, r_el = bind_points_to_surface(v_fit[m_up], verts_hi, faces_hi, cand)
            tri_ids[m_up] = t_id
            bary[m_up] = b_w
            local_off[m_up] = l_off
            ref_el[m_up] = r_el

        att = SurfaceAttachment(
            name=att_name,
            part_type="oral",
            tri_ids=tri_ids,
            bary=bary,
            local_offset=local_off,
            ref_edge_len=ref_el,
            faces=f_raw,
            uv=uv_raw,
        )
        _save_and_verify(att, v_fit, verts_hi, faces_hi)


def _load_single_obj(obj_path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    loaded = trimesh.load(obj_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        geom = next(iter(loaded.geometry.values()))
    else:
        geom = loaded
    v = np.asarray(geom.vertices, dtype=np.float64)
    f = np.asarray(geom.faces, dtype=np.int64)
    uv = np.asarray(geom.visual.uv, dtype=np.float64) if getattr(geom.visual, "uv", None) is not None else None
    return v, f, uv


def _copy_texture(src_path: Path, dst_name: str, max_size: int) -> str:
    ATTACHMENTS_TEX_DIR.mkdir(parents=True, exist_ok=True)
    dst_path = ATTACHMENTS_TEX_DIR / dst_name
    with Image.open(src_path) as im:
        if max(im.size) > max_size:
            im = im.resize((max_size, max_size), Image.Resampling.LANCZOS)
        im.save(dst_path)
    return dst_name


def _fit_makehuman_eyebrows(verts_hi: np.ndarray, faces_hi: np.ndarray, masks_hi: Dict[str, np.ndarray]) -> None:
    print("Fitting CC0 MakeHuman feathered eyebrows...")
    eb_l_c = verts_hi[masks_hi["left_eyeball"]].mean(axis=0)
    eb_r_c = verts_hi[masks_hi["right_eyeball"]].mean(axis=0)
    er_l_top_y = float(verts_hi[masks_hi["left_eye_region"], 1].max())
    er_r_top_y = float(verts_hi[masks_hi["right_eye_region"], 1].max())

    # Candidate skin vertices/faces on front forehead + upper face (excluding eyeballs)
    eb_all = set(masks_hi["left_eyeball"].tolist()) | set(masks_hi["right_eyeball"].tolist())
    skin_ids = np.unique(np.concatenate([masks_hi["forehead"], masks_hi["face"]]))
    skin_front = np.array([vi for vi in skin_ids if int(vi) not in eb_all and verts_hi[vi, 2] > 0.05], dtype=np.int64)
    skin_normals = _compute_vertex_normals(verts_hi, faces_hi)
    skin_tree = cKDTree(verts_hi[skin_front])

    brow_cand_faces = np.array([
        fi for fi in _faces_for_mask(faces_hi, skin_front)
        if all(int(v) not in eb_all for v in faces_hi[fi])
    ], dtype=np.int64)

    brow_specs = [
        ("eyebrow_female", "eyebrow004", "eyebrow004.obj", "eyebrow004.png", 0.044, 0.96),
        ("eyebrow_male", "eyebrow001", "eyebrow001.obj", "eyebrow001.png", 0.036, 1.04),
    ]

    for att_name, folder, obj_name, tex_name, y_above_er, width_mult in brow_specs:
        v_raw, f_raw, uv_raw = _load_single_obj(MH_SYS_DIR / "eyebrows" / folder / obj_name)
        tex_saved = _copy_texture(MH_SYS_DIR / "eyebrows" / folder / tex_name, f"{att_name}.png", max_size=512)

        v_fit = np.empty_like(v_raw)
        is_left = v_raw[:, 0] >= 0.0
        for mask_side, eb_c, er_top in ((is_left, eb_l_c, er_l_top_y), (~is_left, eb_r_c, er_r_top_y)):
            pts = v_raw[mask_side].copy()
            # Target brow span ~0.27 in FLAME coords centered slightly lateral to eyeball center
            cur_w = max(float(np.ptp(pts[:, 0])), 1e-4)
            s_b = (0.275 * width_mult) / cur_w
            pts_c = pts.mean(axis=0)
            pts_scaled = (pts - pts_c) * s_b
            side_sign = 1.0 if np.any(mask_side & is_left) else -1.0
            target_cx = float(eb_c[0]) + side_sign * 0.015
            target_cy = float(er_top) + y_above_er
            pts_scaled[:, 0] += target_cx
            pts_scaled[:, 1] += target_cy
            pts_scaled[:, 2] += float(eb_c[2]) + 0.11

            # Snap cleanly onto FLAME skin surface + 0.009 outward normal offset
            for idx_local, p in enumerate(pts_scaled):
                _, nn = skin_tree.query([p[0], p[1], p[2] + 0.04], k=1)
                sv = int(skin_front[int(nn)])
                p_surf = verts_hi[sv] + skin_normals[sv] * 0.009
                # Blend XY toward target p while locking Z strictly proud of skin surface
                pts_scaled[idx_local, 2] = max(float(p_surf[2]), float(verts_hi[sv, 2]) + 0.008)
            v_fit[mask_side] = pts_scaled

        tri_ids, bary, local_off, ref_el = bind_points_to_surface(v_fit, verts_hi, faces_hi, brow_cand_faces)
        att = SurfaceAttachment(
            name=att_name,
            part_type="eyebrows",
            tri_ids=tri_ids,
            bary=bary,
            local_offset=local_off,
            ref_edge_len=ref_el,
            faces=f_raw,
            uv=uv_raw,
            texture_name=tex_saved,
        )
        _save_and_verify(att, v_fit, verts_hi, faces_hi)


def _fit_makehuman_hair(verts_hi: np.ndarray, faces_hi: np.ndarray, masks_hi: Dict[str, np.ndarray]) -> None:
    print("Fitting CC0 MakeHuman hair card meshes...")
    scalp_pts = verts_hi[masks_hi["scalp"]]
    fl_crown_y = float(scalp_pts[:, 1].max())
    fl_scalp_w = float(np.ptp(scalp_pts[:, 0]))
    fl_scalp_z_min = float(scalp_pts[:, 2].min())
    fl_fh_top_z = float(verts_hi[masks_hi["forehead"][verts_hi[masks_hi["forehead"], 1] > 0.55], 2].max())

    # Head surface clearance tree (main head component excluding eyeballs)
    eb_all = set(masks_hi["left_eyeball"].tolist()) | set(masks_hi["right_eyeball"].tolist())
    head_verts_idx = np.array([i for i in range(len(verts_hi)) if i not in eb_all], dtype=np.int64)
    head_normals = _compute_vertex_normals(verts_hi, faces_hi)
    head_tree = cKDTree(verts_hi[head_verts_idx])
    head_center = np.array([0.0, 0.25, -0.25], dtype=np.float64)

    # Bind hair to cranium triangles (scalp + upper forehead y > 0.32)
    cranium_verts = np.unique(np.concatenate([
        masks_hi["scalp"],
        masks_hi["forehead"][verts_hi[masks_hi["forehead"], 1] > 0.32],
    ]))
    cranium_faces = _faces_for_mask(faces_hi, cranium_verts)

    hair_specs = [
        # (att_name, folder, obj, diff_tex, norm_tex, crown_lift, z_shift, width_mult)
        # Clinical-friendly symmetric hairstyles keeping forehead & eyes clear
        ("hair_long01", "long01", "long01.obj", "long01_diffuse.png", None, 0.036, 0.015, 1.07),
        ("hair_ponytail01", "ponytail01", "ponytail01.obj", "ponytail01_diffuse.png", None, 0.040, 0.015, 1.05),
        ("hair_short01", "short01", "short01.obj", "short01_diffuse.png", None, 0.048, 0.008, 1.05),
        ("hair_short04", "short04", "short04.obj", "short04_diffuse.png", None, 0.036, 0.015, 1.04),
    ]

    for att_name, folder, obj_name, diff_name, norm_name, crown_lift, z_shift, w_mult in hair_specs:
        v_raw, f_raw, uv_raw = _load_single_obj(MH_SYS_DIR / "hair" / folder / obj_name)
        tex_saved = _copy_texture(MH_SYS_DIR / "hair" / folder / diff_name, f"{att_name}.png", max_size=1024)
        ntex_saved = (
            _copy_texture(MH_SYS_DIR / "hair" / folder / norm_name, f"{att_name}_normal.png", max_size=1024)
            if norm_name
            else None
        )

        # Measure upper skull cap (top 1.2 dm of hair mesh) to ignore long hanging strands
        y_max_raw = float(v_raw[:, 1].max())
        cap_mask = v_raw[:, 1] > (y_max_raw - 1.20)
        cap_pts = v_raw[cap_mask]
        cap_w = max(float(np.percentile(cap_pts[:, 0], 98) - np.percentile(cap_pts[:, 0], 2)), 1e-4)
        s_h = (fl_scalp_w * w_mult) / cap_w

        # Preserve MakeHuman exact X=0 symmetry (never recenter X by asymmetrical strand median)
        v_fit = v_raw.copy() * s_h

        # Align crown top & cranial Z midpoint
        v_fit[:, 1] += (fl_crown_y + crown_lift) - float(v_fit[:, 1].max())
        cap_z_min = float(np.percentile(v_fit[cap_mask, 2], 2))
        cap_z_max = float(np.percentile(v_fit[cap_mask, 2], 98))
        target_z_mid = 0.5 * (fl_scalp_z_min + fl_fh_top_z) + z_shift
        v_fit[:, 2] += target_z_mid - 0.5 * (cap_z_min + cap_z_max)

        # Anti-clipping clearance pass against FLAME head surface (+0.015 min clearance)
        dists, nn_local = head_tree.query(v_fit, k=1)
        for i in range(len(v_fit)):
            hv_idx = int(head_verts_idx[int(nn_local[i])])
            p_head = verts_hi[hv_idx]
            n_head = head_normals[hv_idx]
            rel = v_fit[i] - p_head
            signed_d = float(np.dot(rel, n_head))
            if signed_d < 0.015 and dists[i] < 0.14:
                # Push outward along radial/surface normal so zero scalp/forehead skin pokes through
                out_dir = v_fit[i] - head_center
                out_dir /= max(float(np.linalg.norm(out_dir)), 1e-9)
                push_dir = 0.65 * n_head + 0.35 * out_dir
                push_dir /= max(float(np.linalg.norm(push_dir)), 1e-9)
                v_fit[i] += push_dir * (0.015 - signed_d)

        tri_ids, bary, local_off, ref_el = bind_points_to_surface(v_fit, verts_hi, faces_hi, cranium_faces)
        att = SurfaceAttachment(
            name=att_name,
            part_type="hair",
            tri_ids=tri_ids,
            bary=bary,
            local_offset=local_off,
            ref_edge_len=ref_el,
            faces=f_raw,
            uv=uv_raw,
            texture_name=tex_saved,
            normal_texture_name=ntex_saved,
        )
        _save_and_verify(att, v_fit, verts_hi, faces_hi)


def main() -> None:
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    verts_hi, faces_hi, masks_hi = _canonical_flame_20k()
    _fit_ict_facekit(verts_hi, faces_hi, masks_hi)
    _fit_makehuman_eyebrows(verts_hi, faces_hi, masks_hi)
    _fit_makehuman_hair(verts_hi, faces_hi, masks_hi)
    print(f"Finished fitting all Step 3 attachments -> {ATTACHMENTS_DIR}")


if __name__ == "__main__":
    main()
