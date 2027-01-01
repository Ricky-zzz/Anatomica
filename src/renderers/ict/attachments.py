"""Anatomica Plan 2 (Phase 4) — Runtime ICT attachments, fitted clinical shirt bust & character GLB exporter.

Provides:
  - `ICTSurfaceAttachment` loader/evaluator for canonical-ICT barycentric attachments
    (7 smoothed CC0 strand-textured hair styles + 4 fuller lower-set CC0 3D strand eyebrows)
  - Runtime anti-clipping scalp/forehead clearance pass across sculpted demographics
  - Runtime natural hair color tinting preserving strand luminance, root depth & feathered alpha
  - `build_ict_shirt_bust` wrapping deformed ICT neck/clavicle/shoulders with Poly Haven CC0 cotton_jersey PBR
  - `export_ict_character_preview_glb` assembling the complete cohesive Phase 4 character bust
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from config.settings import BASE_DIR
from src.renderers.flame.export import export_glb_with_extras
from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import srgb_to_lab
from src.renderers.ict.eyes_oral import (
    extract_cornea_cap_submesh,
    infer_eye_color,
    infer_hair_appearance,
    make_ict_eye_blend_texture,
    make_ict_eye_occlusion_texture,
    make_ict_eyelash_texture,
    make_ict_gums_tongue_texture,
    make_ict_iris_texture,
    make_ict_lacrimal_texture,
    make_ict_sclera_texture,
    make_ict_teeth_texture,
)
from src.renderers.ict.model import ICTModel, load_ict_model
from src.renderers.ict.sculpt import (
    evaluate_demographic_shape,
    infer_bmi_from_schema,
    resolve_ict_age_years,
)
from src.renderers.ict.skin_pbr import (
    ICTSkinPBRResult,
    compose_ict_skin_pbr,
)
from src.renderers.ict.signs_geometry import (
    apply_ict_clinical_deformations,
    build_ict_custom_cue_meshes,
    build_ict_wet_secretion_meshes,
    compute_ict_cn7_rig_gains,
    has_active_clinical_effects,
    map_ict_clinical_parameters,
)
from src.schema.trait_schema import AgeGroup, Sex, TraitSchema

logger = logging.getLogger(__name__)

ICT_ATTACHMENTS_DIR = BASE_DIR / "assets" / "ict" / "attachments"
ICT_ATTACHMENTS_TEX_DIR = ICT_ATTACHMENTS_DIR / "textures"
COTTON_JERSEY_DIR = BASE_DIR / "assets" / "third_party" / "polyhaven" / "cotton_jersey"

ICT_HAIR_STYLES: Tuple[str, ...] = (
    "long",
    "bob",
    "ponytail",
    "short",
    "curly",
    "receding",
    "infant_wispy",
    "wavy_layered",
    "swept_medium",
)

ICT_BEARD_STYLES: Tuple[str, ...] = (
    "none",
    "stubble",
    "short",
    "goatee",
    "full",
)

ICT_BEARD_MESH_STYLES: Tuple[str, ...] = (
    "short",
    "goatee",
    "full",
)

ICT_EYEBROW_VARIANTS: Tuple[str, ...] = (
    "female",
    "male",
    "child",
    "elderly",
)

_ATT_CACHE: Dict[str, "ICTSurfaceAttachment"] = {}
_TEX_CACHE: Dict[Tuple, Any] = {}


def clear_ict_attachments_cache() -> None:
    _ATT_CACHE.clear()
    _TEX_CACHE.clear()


def ict_attachments_available(att_dir: Path = ICT_ATTACHMENTS_DIR) -> bool:
    """Return True when all 9 hair styles, 4 fitted eyebrow packs & 3 beard meshes exist."""
    needed = (
        [f"hair_{s}.npz" for s in ICT_HAIR_STYLES]
        + [f"eyebrow_{b}.npz" for b in ICT_EYEBROW_VARIANTS]
        + [f"beard_{bd}.npz" for bd in ICT_BEARD_MESH_STYLES]
    )
    return all((att_dir / fn).exists() and (att_dir / fn).stat().st_size > 0 for fn in needed)


@dataclass(frozen=True)
class ICTSurfaceAttachment:
    """Canonical ICT-FaceKit surface-bound mesh (`tri_verts` indexes `[0..26719)` directly)."""

    name: str
    part_type: str
    tri_verts: np.ndarray        # (V_att, 3) int32
    bary: np.ndarray             # (V_att, 3) float32
    local_offset: np.ndarray     # (V_att, 3) float32 cm in (T, B, N) frame
    ref_edge_len: np.ndarray     # (V_att,) float32 cm
    faces: np.ndarray            # (F_att, 3) int32
    uv: Optional[np.ndarray] = None
    diffuse_tex: Optional[str] = None
    normal_tex: Optional[str] = None
    roughness_tex: Optional[str] = None
    is_wispy: bool = False
    wisp_layer: Optional["ICTSurfaceAttachment"] = None

    def evaluate(self, verts_cm: np.ndarray) -> np.ndarray:
        """Evaluate attachment vertex positions in physical cm on any deformed ICT mesh."""
        v = np.asarray(verts_cm, dtype=np.float32)
        v0 = v[self.tri_verts[:, 0]]
        v1 = v[self.tri_verts[:, 1]]
        v2 = v[self.tri_verts[:, 2]]
        base = self.bary[:, 0:1] * v0 + self.bary[:, 1:2] * v1 + self.bary[:, 2:3] * v2
        e1 = v1 - v0
        e2 = v2 - v0
        e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
        T = e1 / np.maximum(e1_len, 1e-8)
        n_raw = np.cross(e1, e2)
        N = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-8)
        B = np.cross(N, T)
        scale_ratio = np.clip(e1_len[:, 0] / np.maximum(self.ref_edge_len, 1e-8), 0.72, 1.32)[:, None]
        offset = (self.local_offset[:, 0:1] * T + self.local_offset[:, 1:2] * B + self.local_offset[:, 2:3] * N) * scale_ratio
        return (base + offset).astype(np.float32)

    def project_delta(self, delta_cm: np.ndarray) -> np.ndarray:
        """Propagate canonical `(26719, 3)` FACS morph deltas onto attachment vertices via barycentrics."""
        d = np.asarray(delta_cm, dtype=np.float32)
        return (
            self.bary[:, 0:1] * d[self.tri_verts[:, 0]]
            + self.bary[:, 1:2] * d[self.tri_verts[:, 1]]
            + self.bary[:, 2:3] * d[self.tri_verts[:, 2]]
        ).astype(np.float32)


def load_ict_attachment(name: str, att_dir: Path = ICT_ATTACHMENTS_DIR) -> ICTSurfaceAttachment:
    """Load and cache a compiled ICT attachment `.npz`."""
    resolved = Path(att_dir).resolve()
    key = f"{resolved}::{name}"
    if key in _ATT_CACHE:
        return _ATT_CACHE[key]
    path = resolved / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"ICT attachment not found: {path}")
    with np.load(path, allow_pickle=False) as d:
        diff = str(d["diffuse_tex"].item()) if "diffuse_tex" in d.files else ""
        norm = str(d["normal_tex"].item()) if "normal_tex" in d.files else ""
        rough = str(d["roughness_tex"].item()) if "roughness_tex" in d.files else ""
        wispy = bool(d["is_wispy"].item()) if "is_wispy" in d.files else False
        wisp_layer: Optional[ICTSurfaceAttachment] = None
        if "wisp_tri_verts" in d.files and len(d["wisp_tri_verts"]) > 0:
            w_diff = str(d["wisp_diffuse_tex"].item()) if "wisp_diffuse_tex" in d.files else ""
            w_norm = str(d["wisp_normal_tex"].item()) if "wisp_normal_tex" in d.files else ""
            w_rough = str(d["wisp_roughness_tex"].item()) if "wisp_roughness_tex" in d.files else ""
            wisp_layer = ICTSurfaceAttachment(
                name=f"{str(d['name'].item())}_wisps",
                part_type=str(d["part_type"].item()),
                tri_verts=np.asarray(d["wisp_tri_verts"], dtype=np.int32),
                bary=np.asarray(d["wisp_bary"], dtype=np.float32),
                local_offset=np.asarray(d["wisp_local_offset"], dtype=np.float32),
                ref_edge_len=np.asarray(d["wisp_ref_edge_len"], dtype=np.float32),
                faces=np.asarray(d["wisp_faces"], dtype=np.int32),
                uv=np.asarray(d["wisp_uv"], dtype=np.float32) if "wisp_uv" in d.files else None,
                diffuse_tex=w_diff or None,
                normal_tex=w_norm or None,
                roughness_tex=w_rough or None,
                is_wispy=False,
            )
        att = ICTSurfaceAttachment(
            name=str(d["name"].item()),
            part_type=str(d["part_type"].item()),
            tri_verts=np.asarray(d["tri_verts"], dtype=np.int32),
            bary=np.asarray(d["bary"], dtype=np.float32),
            local_offset=np.asarray(d["local_offset"], dtype=np.float32),
            ref_edge_len=np.asarray(d["ref_edge_len"], dtype=np.float32),
            faces=np.asarray(d["faces"], dtype=np.int32),
            uv=np.asarray(d["uv"], dtype=np.float32) if "uv" in d.files else None,
            diffuse_tex=diff or None,
            normal_tex=norm or None,
            roughness_tex=rough or None,
            is_wispy=wispy,
            wisp_layer=wisp_layer,
        )
    _ATT_CACHE[key] = att
    return att


def _compute_smooth_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float32)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-8, vn / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)


def _compute_groom_blended_normals(
    groom_pos_cm: np.ndarray,
    groom_faces: np.ndarray,
    model: ICTModel,
    skin_verts_cm: np.ndarray,
    skin_normals: np.ndarray,
    *,
    skin_blend: float = 0.55,
) -> np.ndarray:
    """Blend local ribbon normals toward nearest ICT outer skin normal for cohesive volume shading.

    Eliminates flat polygonal crown highlights (e.g. swept_medium) and harsh card seams on beards.
    """
    local_n = _compute_smooth_normals(groom_pos_cm, groom_faces)
    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    skin_pts = skin_verts_cm[skin_ids]
    skin_n = skin_normals[skin_ids]
    tree = cKDTree(skin_pts)
    _, nn = tree.query(groom_pos_cm, k=1)
    ref_n = skin_n[nn]
    # Keep ribbon normal hemisphere consistent with scalp/face normal so DoubleSide cards shade smoothly
    flip = np.sum(local_n * ref_n, axis=1, keepdims=True) < 0.0
    local_aligned = np.where(flip, -local_n, local_n)
    w = float(np.clip(skin_blend, 0.0, 1.0))
    blended = (1.0 - w) * local_aligned + w * ref_n
    norms = np.linalg.norm(blended, axis=1, keepdims=True)
    return np.where(norms > 1e-8, blended / np.maximum(norms, 1e-8), ref_n).astype(np.float32)


def _apply_hair_clearance_cm(
    hair_verts_cm: np.ndarray,
    model: ICTModel,
    skin_verts_cm: np.ndarray,
    skin_normals: np.ndarray,
    *,
    min_clearance_cm: float = 0.22,
    max_forehead_clearance_cm: Optional[float] = None,
) -> np.ndarray:
    """Vectorized runtime clearance + optional forehead/temple overhang clamp."""
    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    skin_pts = skin_verts_cm[skin_ids]
    skin_n = skin_normals[skin_ids]
    tree = cKDTree(skin_pts)
    dists, nn = tree.query(hair_verts_cm, k=1)

    out = hair_verts_cm.copy()
    head_c = np.array([0.0, 5.2, 0.8], dtype=np.float32)

    # 1. Optional forehead/temple overhang clamp (prevents floating visor hover on any demographic)
    if max_forehead_clearance_cm is not None:
        max_fh = float(max_forehead_clearance_cm)
        q_all = skin_pts[nn]
        n_all = skin_n[nn]
        rel_all = out - q_all
        sd_all = np.sum(rel_all * n_all, axis=1)
        fh_mask = (
            (dists < 4.5)
            & (q_all[:, 2] > 4.6)
            & (q_all[:, 1] > 6.2)
            & (sd_all > max_fh)
        )
        if np.any(fh_mask):
            idx_h = np.nonzero(fh_mask)[0]
            sd_h = sd_all[idx_h]
            lo = max(float(min_clearance_cm), 0.12)
            span = max(max_fh - lo, 0.12)
            sd_new = lo + span * np.tanh((sd_h - lo) / (span * 1.35))
            rel_h = rel_all[idx_h]
            rel_h_unit = rel_h / np.maximum(np.linalg.norm(rel_h, axis=1, keepdims=True), 1e-6)
            pull_dir = 0.65 * n_all[idx_h] + 0.35 * rel_h_unit
            pull_dir /= np.maximum(np.linalg.norm(pull_dir, axis=1, keepdims=True), 1e-6)
            out[idx_h] = out[idx_h] - pull_dir * (sd_h - sd_new)[:, None]
            # Refresh closest point stats before outward anti-clipping push
            dists, nn = tree.query(out, k=1)

    # 2. Outward anti-clipping push so skin never pokes through hair
    close_mask = dists < 1.65
    if np.any(close_mask):
        idx_c = np.nonzero(close_mask)[0]
        p = out[idx_c]
        q = skin_pts[nn[idx_c]]
        n = skin_n[nn[idx_c]]
        signed_d = np.sum((p - q) * n, axis=1)
        pen = signed_d < float(min_clearance_cm)
        if np.any(pen):
            ip = idx_c[pen]
            p_p = p[pen]
            n_p = n[pen]
            rad = p_p - head_c[None, :]
            rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-6)
            push = 0.65 * n_p + 0.35 * rad
            push /= np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-6)
            out[ip] = p_p + push * (float(min_clearance_cm) - signed_d[pen])[:, None]
    return out


def _apply_beard_clearance_cm(
    beard_verts_cm: np.ndarray,
    model: ICTModel,
    skin_verts_cm: np.ndarray,
    skin_normals: np.ndarray,
    *,
    min_clearance_cm: float = 0.06,
) -> np.ndarray:
    """Ensure facial hair cards stay strictly outside deformed M_Face skin."""
    f_orig = model.submeshes["M_Face"].orig_v
    skin_pts = skin_verts_cm[f_orig]
    skin_n = skin_normals[f_orig]
    tree = cKDTree(skin_pts)
    dists, nn = tree.query(beard_verts_cm, k=1)
    out = beard_verts_cm.copy()
    close_mask = dists < 1.2
    if np.any(close_mask):
        idx_c = np.nonzero(close_mask)[0]
        p = out[idx_c]
        q = skin_pts[nn[idx_c]]
        n = skin_n[nn[idx_c]]
        signed_d = np.sum((p - q) * n, axis=1)
        pen = signed_d < float(min_clearance_cm)
        if np.any(pen):
            ip = idx_c[pen]
            out[ip] = p[pen] + n[pen] * (float(min_clearance_cm) - signed_d[pen])[:, None]
    return out


def _load_tinted_hair_maps(
    att: ICTSurfaceAttachment,
    hair_color_rgb: Tuple[int, int, int],
    tex_dir: Path = ICT_ATTACHMENTS_TEX_DIR,
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[Image.Image]]:
    """Load neutral hair strand maps and tint diffuse luminance cleanly to `hair_color_rgb`."""
    rgb_key = tuple(int(c) for c in hair_color_rgb)
    diff_im: Optional[Image.Image] = None
    norm_im: Optional[Image.Image] = None
    mr_im: Optional[Image.Image] = None

    if att.diffuse_tex:
        dk = ("hair_diff", att.diffuse_tex, rgb_key)
        if dk in _TEX_CACHE:
            diff_im = _TEX_CACHE[dk]
        else:
            dp = tex_dir / att.diffuse_tex
            if dp.exists():
                with Image.open(dp) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.float32)
                # Normalized luminance sits near 0.56 -> preserve strand contrast & depth
                luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
                if att.part_type == "beard":
                    gain = np.clip(luma / 0.48, 0.35, 1.85)
                else:
                    gain = np.clip(luma / 0.54, 0.32, 1.58)
                out = arr.copy()
                for ch in range(3):
                    out[..., ch] = np.clip(gain * float(rgb_key[ch]), 0.0, 255.0)
                diff_im = Image.fromarray(out.astype(np.uint8), mode="RGBA")
                _TEX_CACHE[dk] = diff_im

    if att.normal_tex:
        nk = ("hair_norm", att.normal_tex)
        if nk in _TEX_CACHE:
            norm_im = _TEX_CACHE[nk]
        else:
            np_path = tex_dir / att.normal_tex
            if np_path.exists():
                with Image.open(np_path) as im:
                    norm_im = im.convert("RGB")
                    norm_im.load()
                _TEX_CACHE[nk] = norm_im

    if att.roughness_tex:
        rk = ("hair_mr", att.roughness_tex)
        if rk in _TEX_CACHE:
            mr_im = _TEX_CACHE[rk]
        else:
            rp = tex_dir / att.roughness_tex
            if rp.exists():
                with Image.open(rp) as im:
                    if im.mode in ("RGB", "RGBA"):
                        # Preserve v4 3-channel packing: R=strand_var, G=roughness, B=Kajiya-Kay shift jitter
                        mr_im = im.convert("RGB")
                        mr_im.load()
                    else:
                        r_arr = np.asarray(im.convert("L"), dtype=np.uint8)
                        ao_arr = np.full_like(r_arr, 255)
                        b_arr = np.full_like(r_arr, 128)
                        mr_im = Image.fromarray(np.stack([ao_arr, r_arr, b_arr], axis=-1), mode="RGB")
                _TEX_CACHE[rk] = mr_im

    return diff_im, norm_im, mr_im


# ---------------------------------------------------------------------------
# Fitted CC0 cotton_jersey clinical shirt bust for ICT-FaceKit
# ---------------------------------------------------------------------------


def _load_cotton_jersey_pbr(
    res: int = 1024,
    tint_rgb: Tuple[int, int, int] = (146, 154, 165),
) -> Optional[Dict[str, Image.Image]]:
    key = ("ict_cotton_jersey", int(res), tuple(int(c) for c in tint_rgb))
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]
    diff_p = COTTON_JERSEY_DIR / "cotton_jersey_diff_2k.png"
    nor_p = COTTON_JERSEY_DIR / "cotton_jersey_nor_gl_2k.png"
    rough_p = COTTON_JERSEY_DIR / "cotton_jersey_rough_2k.png"
    ao_p = COTTON_JERSEY_DIR / "cotton_jersey_ao_2k.png"
    if not (diff_p.exists() and nor_p.exists() and rough_p.exists() and ao_p.exists()):
        return None

    with Image.open(diff_p) as im:
        d_arr = np.asarray(im.convert("RGB").resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32)
    luma = (0.299 * d_arr[..., 0] + 0.587 * d_arr[..., 1] + 0.114 * d_arr[..., 2]) / 255.0
    luma_norm = np.clip(luma / max(float(luma.mean()), 0.2), 0.72, 1.28)
    tint = np.asarray(tint_rgb, dtype=np.float32)
    diff_im = Image.fromarray(np.clip(luma_norm[..., None] * tint[None, None, :], 0, 255).astype(np.uint8), mode="RGB")

    with Image.open(nor_p) as im:
        nor_im = im.convert("RGB").resize((res, res), Image.Resampling.BILINEAR)
    with Image.open(rough_p) as im:
        r_arr = np.asarray(im.convert("I").resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32)
        if r_arr.max() > 255.0:
            r_arr /= 257.0
        r_u8 = np.clip(208.0 + (r_arr - r_arr.mean()) * 0.35, 190.0, 244.0).astype(np.uint8)
    with Image.open(ao_p) as im:
        a_arr = np.asarray(im.convert("I").resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32)
        if a_arr.max() > 255.0:
            a_arr /= 257.0
        a_u8 = np.clip(a_arr, 155.0, 255.0).astype(np.uint8)

    mr_im = Image.fromarray(np.stack([a_u8, r_u8, np.zeros_like(a_u8)], axis=-1), mode="RGB")
    ao_im = Image.fromarray(a_u8, mode="L")
    bundle = {"diff": diff_im, "normal": nor_im, "mr": mr_im, "ao": ao_im}
    _TEX_CACHE[key] = bundle
    return bundle


def build_ict_shirt_bust(
    model: ICTModel,
    verts_cm: np.ndarray,
    schema: TraitSchema,
    age_years: Optional[float] = None,
    *,
    bmi_offset: Optional[float] = None,
    fabric_tint_rgb: Tuple[int, int, int] = (146, 154, 165),
    min_clearance_cm: float = 0.42,
) -> trimesh.Trimesh:
    """Build a sculpted crew-neck clinical t-shirt / patient scrub top fitted cleanly to ICT clavicles."""
    eff_age = resolve_ict_age_years(schema) if age_years is None else float(age_years)
    eff_bmi = infer_bmi_from_schema(schema) if bmi_offset is None else float(np.clip(bmi_offset, -1.0, 1.0))
    is_male = schema.sex == Sex.MALE
    is_infant = schema.age == AgeGroup.INFANT or eff_age < 2.0
    is_child = (schema.age == AgeGroup.CHILD or 2.0 <= eff_age < 12.0) and not is_infant

    # Measure actual deformed ICT neck & shoulder/clavicle cross-sections
    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    skin_pts = verts_cm[skin_ids].astype(np.float64)

    # Neck column cross-section near Y in [-11.5, -9.2]
    neck_band = skin_pts[(skin_pts[:, 1] >= -11.5) & (skin_pts[:, 1] <= -9.2)]
    if len(neck_band) < 12:
        neck_band = skin_pts[skin_pts[:, 1] < -8.0]
    nx_mid = 0.0
    nz_mid = float(0.5 * (np.percentile(neck_band[:, 2], 5) + np.percentile(neck_band[:, 2], 95)))
    neck_rx = max(float(0.5 * (np.percentile(neck_band[:, 0], 98) - np.percentile(neck_band[:, 0], 2))), 4.5)
    neck_rz = max(float(0.5 * (np.percentile(neck_band[:, 2], 98) - np.percentile(neck_band[:, 2], 2))), 4.8)

    # Clavicle/sternum bottom envelope (below Y=-11.8)
    chest_band = skin_pts[skin_pts[:, 1] < -11.8]
    chest_min_y = float(chest_band[:, 1].min()) if len(chest_band) > 0 else -19.3
    chest_max_x = float(np.percentile(np.abs(chest_band[:, 0]), 99)) if len(chest_band) > 0 else 12.4
    chest_front_z = float(np.percentile(chest_band[:, 2], 98)) if len(chest_band) > 0 else 5.8
    chest_back_z = float(np.percentile(chest_band[:, 2], 2)) if len(chest_band) > 0 else -9.0
    cz_chest = 0.5 * (chest_front_z + chest_back_z)

    # Proportions adapted smoothly to Infant / Child / Female / Male / BMI
    # Keep shoulders slightly wider & higher along trapezius so zero clavicle skin ever pokes out
    if is_infant:
        sh_hw = max(chest_max_x + 4.8, 14.8)
        collar_y_front = -13.0
        collar_y_back = -10.5
        bust_bot_y = chest_min_y - 4.0
        chest_rz = max(neck_rz * 1.38, 7.8)
    elif is_child:
        sh_hw = max(chest_max_x + 5.6, 17.2)
        collar_y_front = -13.7
        collar_y_back = -11.0
        bust_bot_y = chest_min_y - 4.6
        chest_rz = max(neck_rz * 1.40, 8.6)
    elif is_male:
        sh_hw = max(chest_max_x + 7.2 + 1.1 * eff_bmi, 21.8 + 1.1 * eff_bmi)
        collar_y_front = -14.7
        collar_y_back = -11.2
        bust_bot_y = chest_min_y - 5.2
        chest_rz = max(neck_rz * 1.44, 10.8 + 0.6 * eff_bmi)
    else:
        sh_hw = max(chest_max_x + 6.0 + 0.9 * eff_bmi, 19.4 + 0.9 * eff_bmi)
        collar_y_front = -14.1
        collar_y_back = -11.0
        bust_bot_y = chest_min_y - 5.0
        chest_rz = max(neck_rz * 1.38, 9.6 + 0.5 * eff_bmi)

    # Loft smooth crew-neck clinical top around 64 angular segments
    n_seg = 64
    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    sin_t = np.sin(theta)  # +1 = front (+Z), -1 = back (-Z)
    cos_t = np.cos(theta)  # +-1 = sides (+-X)

    # Measure actual trapezius upper-ridge Y per angle so the collar/shoulder cleanly encloses all skin
    trap_pts = skin_pts[(skin_pts[:, 1] < -10.5) & (np.abs(skin_pts[:, 0]) > neck_rx * 0.95)]
    if len(trap_pts) > 8:
        trap_max_y = float(np.percentile(trap_pts[:, 1], 99))
    else:
        trap_max_y = collar_y_back + 0.5

    # Subtle crew-neck scoop dipping lower on front sternum (+Z) and sitting snug along trapezius/nape
    front_scoop = np.maximum(sin_t, 0.0) ** 1.35
    collar_base_y = collar_y_back + (collar_y_front - collar_y_back) * front_scoop
    # Gently lift lateral shoulder edge above trapezius ridge (prevents flesh triangles peeking through!)
    lat_lift = np.maximum(0.0, trap_max_y + 0.85 - collar_y_back) * (cos_t ** 2)

    # Ring profile: (rx, rz, y_prof, blend_z, v_coord)
    # Rings 0-1 form a crisp rolled crew-neck rib hem; intermediate shoulder-slope rings
    # avoid sharp trapezoid shoulder corners; final ring tucks inward so bottom cap stays hidden.
    c_rx = neck_rx * 1.06
    c_rz = neck_rz * 1.12
    ring_defs = [
        (c_rx * 0.94, c_rz * 0.94, collar_base_y - 0.15 + lat_lift * 0.45, 0.0, 0.00),
        (c_rx * 1.04, c_rz * 1.04, collar_base_y + 0.55 + lat_lift * 0.70, 0.0, 0.04),
        (c_rx * 1.14, c_rz * 1.12, collar_base_y + 0.25 + lat_lift * 0.85, 0.18, 0.09),
        (max(c_rx * 1.36, chest_max_x * 0.92), c_rz * 1.20, collar_base_y - 0.25 + lat_lift * 0.95, 0.48, 0.18),
        (max(chest_max_x * 1.10, sh_hw * 0.66), max(c_rz * 1.25, chest_rz * 0.90), collar_base_y - 0.88 + lat_lift * 0.80 - 0.35 * (cos_t ** 2), 0.68, 0.28),
        (max(chest_max_x * 1.22, sh_hw * 0.82), max(c_rz * 1.30, chest_rz * 0.96), collar_base_y - 1.72 + lat_lift * 0.58 - 0.72 * (cos_t ** 2), 0.86, 0.42),
        (sh_hw * 0.93, chest_rz * 1.01, -16.1 - 1.15 * (cos_t ** 2), 0.96, 0.58),
        (sh_hw * 0.99, chest_rz * 1.04, -18.3 - 1.30 * (cos_t ** 2), 1.00, 0.74),
        (sh_hw * 1.01, chest_rz * 1.05, -20.2 - 1.35 * (cos_t ** 2), 1.00, 0.86),
        (sh_hw * 0.97, chest_rz * 1.01, bust_bot_y + 1.0, 1.00, 0.94),
        (sh_hw * 0.90, chest_rz * 0.92, bust_bot_y, 1.00, 1.00),
    ]

    rings = []
    uvs = []
    for rx_r, rz_r, y_prof, blend_z, v_coord in ring_defs:
        cz_r = nz_mid * (1.0 - blend_z) + cz_chest * blend_z
        # Slightly flatten front/back torso compared to pure ellipse for natural shoulder silhouette
        x_p = nx_mid + rx_r * np.sign(cos_t) * (np.abs(cos_t) ** 0.92)
        z_p = cz_r + rz_r * np.sign(sin_t) * (np.abs(sin_t) ** 0.90)
        y_p = np.broadcast_to(np.asarray(y_prof, dtype=np.float64), (n_seg,))
        rings.append(np.stack([x_p, y_p, z_p], axis=1))
        for j in range(n_seg):
            uvs.append([5.0 * (j / n_seg), 3.4 * v_coord])

    # Duplicate seam column so UV wraps seamlessly from U=0 to U=3.6
    # Actually use simple ring closure; U tiling seam sits at rear right (-X/0)
    verts_cm_list = np.vstack(rings)
    faces_list = []
    n_rings = len(rings)
    for ri in range(n_rings - 1):
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            a = ri * n_seg + j
            b = ri * n_seg + jn
            c = (ri + 1) * n_seg + j
            d = (ri + 1) * n_seg + jn
            faces_list.append([a, b, d])
            faces_list.append([a, d, c])

    # Deterministic outward clearance pass against ALL lower ICT skin (clavicles, sternum, nape)
    lower_skin = skin_pts[skin_pts[:, 1] < -10.5]
    if len(lower_skin) > 0:
        skin_tree = cKDTree(lower_skin)
        dists, nn = skin_tree.query(verts_cm_list, k=1)
        chest_center = np.array([0.0, -17.0, cz_chest], dtype=np.float64)
        for i in range(n_seg * 2, len(verts_cm_list)):
            p = verts_cm_list[i]
            if p[1] > -10.6:
                continue
            q = lower_skin[int(nn[i])]
            # Lift shirt slightly above any protruding lateral clavicle/trapezius vertex
            if abs(p[0]) > neck_rx * 0.92 and p[1] < q[1] + 0.55 and dists[i] < 1.8:
                verts_cm_list[i, 1] = max(verts_cm_list[i, 1], q[1] + 0.65)
            rp_xz = np.array([p[0], 0.0, p[2] - cz_chest])
            rq_xz = np.array([q[0], 0.0, q[2] - cz_chest])
            d_p = float(np.linalg.norm(rp_xz))
            d_q = float(np.linalg.norm(rq_xz))
            if dists[i] < (min_clearance_cm + 0.9) and d_p < d_q + min_clearance_cm + 0.35:
                radial = rp_xz / max(d_p, 1e-6)
                push = (d_q + min_clearance_cm + 0.35 - d_p)
                verts_cm_list[i, 0] += radial[0] * push
                verts_cm_list[i, 2] += radial[2] * push

    # Sealed dark bottom cap so orbiting from underneath never looks hollow
    bot_start = (n_rings - 1) * n_seg
    bot_center = verts_cm_list[bot_start : bot_start + n_seg].mean(axis=0)
    bot_idx = len(verts_cm_list)
    verts_cm_list = np.vstack([verts_cm_list, bot_center[None, :]])
    uvs.append([0.5, 1.0])
    cap_faces = [[bot_start + j, bot_idx, bot_start + ((j + 1) % n_seg)] for j in range(n_seg)]
    faces_arr = np.vstack([np.asarray(faces_list, dtype=np.int32), np.asarray(cap_faces, dtype=np.int32)])

    cj = _load_cotton_jersey_pbr(res=1024, tint_rgb=fabric_tint_rgb)
    if cj is not None:
        mat = PBRMaterial(
            name="mat_shirt_bust",
            baseColorTexture=cj["diff"],
            normalTexture=cj["normal"],
            metallicRoughnessTexture=cj["mr"],
            occlusionTexture=cj["ao"],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        )
    else:
        mat = PBRMaterial(
            name="mat_shirt_bust",
            baseColorFactor=[fabric_tint_rgb[0], fabric_tint_rgb[1], fabric_tint_rgb[2], 255],
            metallicFactor=0.0,
            roughnessFactor=0.88,
            doubleSided=True,
        )

    pos_vw = model.to_viewer_space(verts_cm_list.astype(np.float32))
    v_norm = _compute_smooth_normals(pos_vw, faces_arr)
    mesh = trimesh.Trimesh(
        vertices=pos_vw,
        faces=faces_arr,
        vertex_normals=v_norm,
        visual=TextureVisuals(uv=np.asarray(uvs, dtype=np.float32), material=mat),
        process=False,
    )
    mesh.metadata["anatomica_material"] = "cloth"
    return mesh


# ---------------------------------------------------------------------------
# Phase 4 complete character bust GLB exporter
# ---------------------------------------------------------------------------


def export_ict_character_preview_glb(
    out_glb_path: Path,
    schema: TraitSchema,
    *,
    model: Optional[ICTModel] = None,
    verts_cm: Optional[np.ndarray] = None,
    iris_scale: Optional[float] = None,
    age_years: Optional[float] = None,
    hair_style: Optional[str] = None,
    hair_color: Optional[str] = None,
    beard_style: Optional[str] = None,
    beard_color: Optional[str] = None,
    eye_color: Optional[str] = None,
    include_shirt: bool = True,
    include_morphs: bool = True,
    sss_enabled: bool = True,
    use_skin_cache: bool = True,
    apply_clinical_signs: bool = True,
    face_resolution: int = 2048,
    backhead_resolution: int = 1024,
) -> Dict[str, Any]:
    """Thin compatibility wrapper delegating to production `build_ict_scene` + `export_ict_glb`."""
    from src.renderers.ict.export import build_ict_scene, export_ict_glb

    clinical_params = (
        map_ict_clinical_parameters(schema)
        if apply_clinical_signs
        else {
            "material_tints": {},
            "blendshape_weights": {},
            "custom_3d_effects": [],
            "unsupported_custom_cues": [],
        }
    )
    eff_schema = (
        schema.model_copy(update={"age_years": float(age_years)})
        if age_years is not None and schema.age_years != age_years
        else schema
    )
    scene, meta = build_ict_scene(
        schema=eff_schema,
        params=clinical_params,
        model=model,
        enable_pbr=True,
        enable_attachments=True,
        enable_morphs=bool(include_morphs),
        sss_enabled=bool(sss_enabled),
        face_resolution=int(face_resolution),
        backhead_resolution=int(backhead_resolution),
        use_skin_cache=bool(use_skin_cache),
        hair_style=hair_style,
        hair_color=hair_color,
        beard_style=beard_style,
        beard_color=beard_color,
        eye_color=eye_color,
        include_shirt=bool(include_shirt),
    )
    meta["pipeline"] = "anatomica_v3_ict_phase4"
    export_ict_glb(scene, Path(out_glb_path), meta)
    char = meta.get("anatomica_character") or {}
    rig = meta.get("clinical_rig") or {}
    cn7_keys = (
        "smile_left_gain",
        "smile_right_gain",
        "brow_left_gain",
        "brow_right_gain",
        "blink_left_gain",
        "blink_right_gain",
    )
    return {
        "glb_path": str(out_glb_path),
        "hair_style": str(char.get("hair_style", "none")),
        "hair_color": str(char.get("hair_color", "dark_espresso")),
        "beard_style": str(char.get("beard_style", "none")),
        "beard_color": str(char.get("beard_color", "dark_espresso")),
        "eyebrow_variant": str(char.get("eyebrow_variant", "female")),
        "eye_color": str(char.get("eye_color", "dark_brown")),
        "texture_de00": float(meta.get("texture_de00", 0.0)),
        "normal_scale": float(meta.get("normal_scale", 0.0)),
        "sss_strength": float(meta.get("sss_strength", 0.0)),
        "has_shirt": bool(char.get("has_shirt", include_shirt)),
        "clinical_signs": list(rig.get("signs_summary") or []),
        "custom_3d_effects": list(clinical_params.get("custom_3d_effects") or []),
        "unsupported_custom_cues": list(meta.get("unsupported_custom_cues") or []),
        "cn7_rig_gains": {k: float(rig[k]) for k in cn7_keys if k in rig},
        "wet_secretion_nodes": list(meta.get("wet_secretion_nodes") or []),
    }
