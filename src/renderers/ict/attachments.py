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
    """Return True when all 7 smoothed hair styles & 4 fitted eyebrow packs exist."""
    needed = [f"hair_{s}.npz" for s in ICT_HAIR_STYLES] + [f"eyebrow_{b}.npz" for b in ICT_EYEBROW_VARIANTS]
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


def _apply_hair_clearance_cm(
    hair_verts_cm: np.ndarray,
    model: ICTModel,
    skin_verts_cm: np.ndarray,
    skin_normals: np.ndarray,
    *,
    min_clearance_cm: float = 0.22,
) -> np.ndarray:
    """Fast vectorized runtime clearance pass preventing scalp/forehead skin poking through hair."""
    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    # Restrict to head/neck outer vertices
    skin_pts = skin_verts_cm[skin_ids]
    skin_n = skin_normals[skin_ids]
    tree = cKDTree(skin_pts)
    dists, nn = tree.query(hair_verts_cm, k=1)

    out = hair_verts_cm.copy()
    head_c = np.array([0.0, 5.2, 0.8], dtype=np.float32)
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
                    r_arr = np.asarray(im.convert("L"), dtype=np.uint8)
                ao_arr = np.full_like(r_arr, 255)
                b_arr = np.zeros_like(r_arr)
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
    luma_norm = np.clip(luma / max(float(luma.mean()), 0.2), 0.78, 1.22)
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
    # Rings 0-1 form a crisp rolled crew-neck rib hem tucked close around the neck column
    c_rx = neck_rx * 1.06
    c_rz = neck_rz * 1.12
    ring_defs = [
        (c_rx * 0.94, c_rz * 0.94, collar_base_y - 0.15 + lat_lift * 0.45, 0.0, 0.00),
        (c_rx * 1.04, c_rz * 1.04, collar_base_y + 0.55 + lat_lift * 0.70, 0.0, 0.04),
        (c_rx * 1.14, c_rz * 1.12, collar_base_y + 0.25 + lat_lift * 0.85, 0.18, 0.09),
        (max(c_rx * 1.36, chest_max_x * 0.92), c_rz * 1.20, collar_base_y - 0.25 + lat_lift * 0.95, 0.48, 0.18),
        (max(chest_max_x * 1.18, sh_hw * 0.76), max(c_rz * 1.28, chest_rz * 0.94), collar_base_y - 1.35 + lat_lift * 0.70 - 0.55 * (cos_t ** 2), 0.78, 0.36),
        (sh_hw * 0.94, chest_rz * 1.02, -16.6 - 1.25 * (cos_t ** 2), 0.96, 0.58),
        (sh_hw * 1.02, chest_rz * 1.06, -19.2 - 1.35 * (cos_t ** 2), 1.00, 0.78),
        (sh_hw * 1.00, chest_rz * 1.02, bust_bot_y + 1.2, 1.00, 0.92),
        (sh_hw * 0.95, chest_rz * 0.97, bust_bot_y, 1.00, 1.00),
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
            uvs.append([3.6 * (j / n_seg), 2.4 * v_coord])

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
    eye_color: Optional[str] = None,
    include_shirt: bool = True,
    include_morphs: bool = True,
    sss_enabled: bool = True,
    use_skin_cache: bool = True,
    apply_clinical_signs: bool = True,
    face_resolution: int = 2048,
    backhead_resolution: int = 1024,
) -> Dict[str, Any]:
    """Assemble and export a complete cohesive Phase 4/5 ICT-FaceKit character bust `.glb`.

    Combines:
      - Phase 2 demographic shape + craniofacial proportions
      - Phase 3 2K Skin PBR + real-time SSS + Phase 4 hairline/brow-bed/lashline compositing
      - Phase 4 alive game eyes (vascular sclera, radial iris, additive cornea dome,
        upper-lid shadow `M_EyeOcclusion`, wet pink caruncle `M_EyeBlend`, subtle tear meniscus,
        feathered multi-layered eyelashes)
      - Phase 4 natural warm ivory teeth & moist satin oral mucosa with throat AO
      - Phase 4 fuller lower-set 3D strand eyebrows (with brow morph target propagation)
      - Phase 4 smoothed strand-textured hair (strictly cranium-bound: 0.0 cm jaw/smile movement)
      - Phase 4 fitted CC0 `cotton_jersey` clinical shirt bust
      - Phase 5 clinical signs (11 standardized signs + 5 `custom_cues` + skin-conforming wet films)
    """
    ict = model if model is not None else load_ict_model()
    eff_age = resolve_ict_age_years(schema) if age_years is None else float(age_years)

    if verts_cm is None or iris_scale is None:
        shape = evaluate_demographic_shape(ict, sex=schema.sex.value, age_group=schema.age.value, age_years=eff_age)
        v_cm = shape.verts_cm if verts_cm is None else np.asarray(verts_cm, dtype=np.float32)
        eff_iris_scale = shape.iris_scale_factor if iris_scale is None else float(iris_scale)
        eff_bmi = shape.bmi_offset
    else:
        v_cm = np.asarray(verts_cm, dtype=np.float32)
        eff_iris_scale = float(iris_scale)
        eff_bmi = infer_bmi_from_schema(schema)

    # Phase 5 clinical parameter mapping & structural deformations (0.0 mm drift when healthy)
    clinical_params = map_ict_clinical_parameters(schema) if apply_clinical_signs else {
        "material_tints": {},
        "blendshape_weights": {},
        "custom_3d_effects": [],
        "unsupported_custom_cues": [],
    }
    unsupported_cues = list(clinical_params.get("unsupported_custom_cues") or [])
    if unsupported_cues:
        logger.warning(
            "ICT clinical export: unsupported 'other' custom_cues skipped in 3D: %s",
            [c.get("id") or c.get("description") for c in unsupported_cues],
        )

    clinical_active = has_active_clinical_effects(clinical_params)
    tints = clinical_params.get("material_tints") or {}
    if clinical_active:
        v_cm, _clin_diag = apply_ict_clinical_deformations(v_cm, ict, clinical_params)

    welded_normals = ict.compute_welded_skin_normals(v_cm)

    # Resolve skin darkness for ocular/oral harmony
    monk_rgb_u8 = MONK_PALETTE.get(schema.skin_tone.value, (228, 184, 144))
    monk_rgb = np.array(monk_rgb_u8, dtype=np.float32) / 255.0
    target_lab = srgb_to_lab(monk_rgb[None, :])[0]
    skin_darkness = float(np.clip((76.0 - float(target_lab[0])) / 56.0, 0.0, 1.0))

    # Resolve grooming appearance
    groom = infer_hair_appearance(schema, eff_age, style_override=hair_style, color_override=hair_color)
    eff_hair_style = str(groom["hair_style"])
    eff_hairline_style = str(groom["hairline_style"])
    eff_hair_rgb: Tuple[int, int, int] = groom["hair_color_rgb"]  # type: ignore[assignment]
    eff_brow_var = str(groom["brow_variant"])
    eff_brow_rgb: Tuple[int, int, int] = groom["brow_color_rgb"]  # type: ignore[assignment]
    eff_brow_shadow = float(groom["brow_shadow_strength"])
    eff_lash_rgb: Tuple[int, int, int] = groom["lash_color_rgb"]  # type: ignore[assignment]
    eff_lashline_str = float(groom["lashline_strength"])
    eff_eye_color = eye_color if eye_color is not None else infer_eye_color(schema)

    # Compose 2K skin PBR + Phase 4 grooming + Phase 5 clinical chromatic signs & wetness
    skin_pbr: ICTSkinPBRResult = compose_ict_skin_pbr(
        schema,
        age_years=eff_age,
        face_resolution=face_resolution,
        backhead_resolution=backhead_resolution,
        use_cache=use_skin_cache,
        hair_color_rgb=eff_hair_rgb if eff_hairline_style != "none" else None,
        hairline_style=eff_hairline_style,
        brow_variant=eff_brow_var,
        brow_color_rgb=eff_brow_rgb,
        brow_shadow_strength=eff_brow_shadow,
        lashline_strength=eff_lashline_str,
        lash_color_rgb=eff_lash_rgb,
        clinical_params=clinical_params if clinical_active else None,
    )

    # Canonical FACS morph targets in cm
    canonical_morphs_cm: Dict[str, np.ndarray] = {}
    if include_morphs:
        canonical_morphs_cm = {
            "jaw_open": ict.get_expression_delta("jawOpen", 1.0),
            "smile_left": ict.combine_expression_deltas({"mouthSmile_L": 1.0, "cheekSquint_L": 0.28, "mouthDimple_L": 0.18}),
            "smile_right": ict.combine_expression_deltas({"mouthSmile_R": 1.0, "cheekSquint_R": 0.28, "mouthDimple_R": 0.18}),
            "brow_left": ict.combine_expression_deltas({"browInnerUp_L": 0.85, "browOuterUp_L": 0.75}),
            "brow_right": ict.combine_expression_deltas({"browInnerUp_R": 0.85, "browOuterUp_R": 0.75}),
            "blink_left": ict.get_expression_delta("eyeBlink_L", 1.0),
            "blink_right": ict.get_expression_delta("eyeBlink_R", 1.0),
        }
        if "PupilDilate_L" in ict.expression_index and "PupilDilate_R" in ict.expression_index:
            canonical_morphs_cm["pupil_dilate_left"] = ict.get_expression_delta("PupilDilate_L", 1.0)
            canonical_morphs_cm["pupil_dilate_right"] = ict.get_expression_delta("PupilDilate_R", 1.0)

    skin_params_meta = {
        "normal_scale": float(skin_pbr.normal_scale),
        "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
        "sss_tint": list(skin_pbr.sss_tint_rgb),
        "sss_aux_in_ao": True,
        "ao_intensity": float(skin_pbr.ao_intensity),
        "clearcoat": float(skin_pbr.clearcoat_strength),
    }

    # Build Phase 4/5 ocular & oral textures
    jaund_sclera = float(tints.get("sclera_tint_yellow", 0.0))
    glassy_lvl = float(tints.get("glassy_eyes_level", 0.0))
    ep_l = float(tints.get("epiphora_left", 0.0))
    ep_r = float(tints.get("epiphora_right", 0.0))
    tear_boost_l = float(np.clip(max(ep_l, 0.55 * glassy_lvl), 0.0, 1.0))
    tear_boost_r = float(np.clip(max(ep_r, 0.55 * glassy_lvl), 0.0, 1.0))
    split_lacrimal = abs(tear_boost_l - tear_boost_r) >= 1e-4

    ep_red_l = float(np.clip(0.45 + 0.55 * ep_l, 0.0, 1.0)) if ep_l > 0.0 else 0.0
    ep_red_r = float(np.clip(0.45 + 0.55 * ep_r, 0.0, 1.0)) if ep_r > 0.0 else 0.0

    sclera_tex_l = make_ict_sclera_texture(
        size=512,
        iris_scale=eff_iris_scale,
        age_years=eff_age,
        conjunctival_redness=ep_red_l,
        jaundice_level=jaund_sclera,
        glassy_level=max(glassy_lvl, 0.50 * ep_l),
    )
    sclera_tex_r = sclera_tex_l if abs(ep_l - ep_r) < 1e-4 else make_ict_sclera_texture(
        size=512,
        iris_scale=eff_iris_scale,
        age_years=eff_age,
        conjunctival_redness=ep_red_r,
        jaundice_level=jaund_sclera,
        glassy_level=max(glassy_lvl, 0.50 * ep_r),
    )
    iris_tex = make_ict_iris_texture(size=512, eye_color=eff_eye_color, iris_scale=eff_iris_scale, age_years=eff_age)
    occ_tex = make_ict_eye_occlusion_texture(size=256, skin_darkness=skin_darkness)
    blend_tex = make_ict_eye_blend_texture(size=256, skin_darkness=skin_darkness, irritation_level=max(ep_red_l, ep_red_r))
    lac_tex = make_ict_lacrimal_texture(size=256, tear_boost=tear_boost_l)
    lash_tex = make_ict_eyelash_texture(size=512, lash_color_rgb=eff_lash_rgb, age_years=eff_age)
    teeth_tex = make_ict_teeth_texture(ict, size=512, age_years=eff_age)
    gums_tex = make_ict_gums_tongue_texture(
        ict,
        size=512,
        skin_darkness=skin_darkness,
        pallor_level=float(tints.get("lips_pallor_level", 0.0)),
        cyanosis_level=float(tints.get("lips_cyanosis_level", 0.0)),
    )

    scene = trimesh.Scene()
    morph_targets_by_node: Dict[str, Dict[str, np.ndarray]] = {}

    for mat_name in ict.material_names:
        # Unilateral epiphora splits M_LacrimalFluid into Left (+X) & Right (-X) nodes
        if mat_name == "M_LacrimalFluid" and split_lacrimal:
            lac_sub = ict.submeshes["M_LacrimalFluid"]
            lac_x = ict.v_neutral[lac_sub.orig_v, 0]
            for side_tag, side_cond, tb_val in (
                ("M_LacrimalFluidLeft", lac_x > 0.0, tear_boost_l),
                ("M_LacrimalFluidRight", lac_x < 0.0, tear_boost_r),
            ):
                f_mask = np.all(side_cond[lac_sub.faces], axis=1)
                kept_f = lac_sub.faces[f_mask]
                if len(kept_f) == 0:
                    continue
                uniq_l, inv = np.unique(kept_f.ravel(), return_inverse=True)
                s_faces = inv.reshape(-1, 3).astype(np.int32)
                s_orig = lac_sub.orig_v[uniq_l].astype(np.int32)
                s_uv = lac_sub.uv[uniq_l].astype(np.float32)
                s_pos = ict.to_viewer_space(v_cm[s_orig])
                s_pbr = PBRMaterial(
                    name=f"mat_{side_tag}",
                    baseColorTexture=make_ict_lacrimal_texture(size=256, tear_boost=tb_val),
                    alphaMode="BLEND",
                    metallicFactor=0.0,
                    roughnessFactor=0.03,
                )
                s_tm = trimesh.Trimesh(
                    vertices=s_pos,
                    faces=s_faces,
                    visual=TextureVisuals(uv=s_uv, material=s_pbr),
                    process=False,
                )
                s_tm.metadata["ict_submesh"] = side_tag
                s_tm.metadata["anatomica_material"] = "lacrimal_meniscus"
                scene.add_geometry(s_tm, node_name=side_tag, geom_name=side_tag)
                if canonical_morphs_cm:
                    s_morphs: Dict[str, np.ndarray] = {}
                    for t_name, d_cm in canonical_morphs_cm.items():
                        sd = ict.delta_to_viewer_space(d_cm[s_orig])
                        if float(np.max(np.abs(sd))) > 1e-6:
                            s_morphs[t_name] = sd
                    if s_morphs:
                        morph_targets_by_node[side_tag] = s_morphs
            continue

        pos, faces, uv, v_normals = ict.extract_submesh(
            mat_name,
            verts_cm=v_cm,
            viewer_space=True,
            welded_skin_normals=welded_normals,
        )
        meta: Dict[str, Any] = {"ict_submesh": mat_name}

        if mat_name == "M_Face":
            pbr = PBRMaterial(
                name="mat_M_Face",
                baseColorTexture=skin_pbr.face_albedo,
                normalTexture=skin_pbr.face_normal,
                metallicRoughnessTexture=skin_pbr.face_metallic_roughness,
                occlusionTexture=skin_pbr.face_ao_sss,
                metallicFactor=0.0,
                roughnessFactor=1.0,
            )
            meta["anatomica_material"] = "skin"
            meta["anatomica_skin_params"] = dict(skin_params_meta)
        elif mat_name == "M_BackHead":
            pbr = PBRMaterial(
                name="mat_M_BackHead",
                baseColorTexture=skin_pbr.backhead_albedo,
                normalTexture=skin_pbr.backhead_normal,
                metallicRoughnessTexture=skin_pbr.backhead_metallic_roughness,
                occlusionTexture=skin_pbr.backhead_ao_sss,
                metallicFactor=0.0,
                roughnessFactor=1.0,
                doubleSided=True,
            )
            meta["anatomica_material"] = "skin"
            meta["anatomica_skin_params"] = dict(skin_params_meta)
        elif mat_name == "M_Teeth":
            pbr = PBRMaterial(
                name="mat_M_Teeth",
                baseColorTexture=teeth_tex,
                metallicFactor=0.0,
                roughnessFactor=0.28,
            )
            meta["anatomica_material"] = "teeth"
        elif mat_name == "M_GumsTongue":
            pbr = PBRMaterial(
                name="mat_M_GumsTongue",
                baseColorTexture=gums_tex,
                metallicFactor=0.0,
                roughnessFactor=0.34,
                doubleSided=True,
            )
            meta["anatomica_material"] = "mucosa"
        elif mat_name in ("M_ScleraLeft", "M_ScleraRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=sclera_tex_l if mat_name == "M_ScleraLeft" else sclera_tex_r,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.08,
            )
            meta["anatomica_material"] = "eye_sclera"
        elif mat_name in ("M_IrisLeft", "M_IrisRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=iris_tex,
                metallicFactor=0.0,
                roughnessFactor=0.44,
            )
            meta["anatomica_material"] = "eye_iris"
        elif mat_name == "M_LacrimalFluid":
            pbr = PBRMaterial(
                name="mat_M_LacrimalFluid",
                baseColorTexture=lac_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.03,
            )
            meta["anatomica_material"] = "lacrimal_meniscus"
        elif mat_name == "M_EyeBlend":
            pbr = PBRMaterial(
                name="mat_M_EyeBlend",
                baseColorTexture=blend_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.20,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eye_blend"
        elif mat_name == "M_EyeOcclusion":
            pbr = PBRMaterial(
                name="mat_M_EyeOcclusion",
                baseColorTexture=occ_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.95,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eye_occlusion"
        elif mat_name == "M_EyeLashes":
            pbr = PBRMaterial(
                name="mat_M_EyeLashes",
                baseColorTexture=lash_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.56,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eyelashes"
        else:
            pbr = PBRMaterial(name=f"mat_{mat_name}", metallicFactor=0.0, roughnessFactor=0.7)

        tm = trimesh.Trimesh(
            vertices=pos,
            faces=faces,
            vertex_normals=v_normals,
            visual=TextureVisuals(uv=uv, material=pbr),
            process=False,
        )
        tm.metadata.update(meta)
        scene.add_geometry(tm, node_name=mat_name, geom_name=mat_name)

        if canonical_morphs_cm:
            node_morphs: Dict[str, np.ndarray] = {}
            for t_name, d_cm in canonical_morphs_cm.items():
                sub_d = ict.project_delta_to_submesh(mat_name, d_cm, viewer_space=True)
                if float(np.max(np.abs(sub_d))) > 1e-6:
                    node_morphs[t_name] = sub_d
            if node_morphs:
                morph_targets_by_node[mat_name] = node_morphs

    # Native convex corneal specular dome (additive clearcoat catchlight, zero milky haze!)
    for side in ("left", "right"):
        c_pos, c_faces, c_uv, c_orig = extract_cornea_cap_submesh(ict, side, v_cm)
        c_pbr = PBRMaterial(
            name=f"mat_eye_cornea_{side}",
            baseColorFactor=[0, 0, 0, 210],
            alphaMode="BLEND",
            metallicFactor=0.0,
            roughnessFactor=0.03,
        )
        c_node = f"eye_cornea_{side}"
        c_tm = trimesh.Trimesh(
            vertices=c_pos,
            faces=c_faces,
            visual=TextureVisuals(uv=c_uv, material=c_pbr),
            process=False,
        )
        c_tm.metadata["anatomica_material"] = "eye_cornea_additive"
        ep_side = ep_l if side == "left" else ep_r
        side_glassy = max(glassy_lvl, 0.55 * ep_side)
        if side_glassy > 0.0:
            c_tm.metadata["anatomica_glassy_boost"] = float(side_glassy)
        scene.add_geometry(c_tm, node_name=c_node, geom_name=c_node)
        if canonical_morphs_cm:
            c_morphs: Dict[str, np.ndarray] = {}
            for t_name, d_cm in canonical_morphs_cm.items():
                cd = ict.delta_to_viewer_space(d_cm[c_orig])
                if float(np.max(np.abs(cd))) > 1e-6:
                    c_morphs[t_name] = cd
            if c_morphs:
                morph_targets_by_node[c_node] = c_morphs

    # Sealed dark pharyngeal throat cap behind M_GumsTongue
    cap_pos, cap_faces, cap_uv = ict.evaluate_oral_cavity_shell(
        verts_cm=v_cm,
        viewer_space=True,
        pharyngeal_cap_only=True,
    )
    cap_pbr = PBRMaterial(
        name="mat_M_OralCavity",
        baseColorFactor=[12, 4, 6, 255],
        metallicFactor=0.0,
        roughnessFactor=0.98,
        doubleSided=True,
    )
    cap_tm = trimesh.Trimesh(
        vertices=cap_pos,
        faces=cap_faces,
        visual=TextureVisuals(uv=cap_uv, material=cap_pbr),
        process=False,
    )
    cap_tm.metadata["ict_submesh"] = "M_OralCavity"
    scene.add_geometry(cap_tm, node_name="M_OralCavity", geom_name="M_OralCavity")
    if canonical_morphs_cm:
        cap_morphs: Dict[str, np.ndarray] = {}
        for t_name, d_cm in canonical_morphs_cm.items():
            cap_d = ict.project_delta_to_oral_cavity_shell(d_cm, viewer_space=True, pharyngeal_cap_only=True)
            if float(np.max(np.abs(cap_d))) > 1e-6:
                cap_morphs[t_name] = cap_d
        if cap_morphs:
            morph_targets_by_node["M_OralCavity"] = cap_morphs

    # Phase 4 fitted fuller lower-set 3D strand eyebrows (move naturally with brow morphs!)
    brow_att = load_ict_attachment(f"eyebrow_{eff_brow_var}")
    brow_pos_cm = brow_att.evaluate(v_cm)
    brow_pos_vw = ict.to_viewer_space(brow_pos_cm)
    brow_pbr = PBRMaterial(
        name="mat_eyebrow_cards",
        baseColorFactor=[eff_brow_rgb[0], eff_brow_rgb[1], eff_brow_rgb[2], 255],
        metallicFactor=0.0,
        roughnessFactor=0.68,
        doubleSided=True,
    )
    brow_tm = trimesh.Trimesh(
        vertices=brow_pos_vw,
        faces=brow_att.faces,
        visual=TextureVisuals(uv=np.zeros((len(brow_pos_vw), 2), dtype=np.float32), material=brow_pbr),
        process=False,
    )
    brow_tm.metadata["anatomica_material"] = "eyebrows"
    scene.add_geometry(brow_tm, node_name="eyebrow_cards", geom_name="eyebrow_cards")
    if canonical_morphs_cm:
        b_morphs: Dict[str, np.ndarray] = {}
        for t_name in ("brow_left", "brow_right"):
            if t_name in canonical_morphs_cm:
                bd = ict.delta_to_viewer_space(brow_att.project_delta(canonical_morphs_cm[t_name]))
                if float(np.max(np.abs(bd))) > 1e-6:
                    b_morphs[t_name] = bd
        if b_morphs:
            morph_targets_by_node["eyebrow_cards"] = b_morphs

    # Phase 4 smoothed strand-textured hair (strictly cranium-bound -> 0.0 cm jaw/smile morphs)
    if eff_hair_style != "none":
        hair_att = load_ict_attachment(f"hair_{eff_hair_style}")
        hair_pos_cm = hair_att.evaluate(v_cm)
        hair_pos_cm = _apply_hair_clearance_cm(
            hair_pos_cm,
            ict,
            v_cm,
            welded_normals,
            min_clearance_cm=0.18 if hair_att.is_wispy else 0.24,
        )
        hair_pos_vw = ict.to_viewer_space(hair_pos_cm)
        hair_n = _compute_smooth_normals(hair_pos_vw, hair_att.faces)
        h_diff, h_norm, h_mr = _load_tinted_hair_maps(hair_att, eff_hair_rgb)
        h_pbr = PBRMaterial(
            name="mat_hair_cards",
            baseColorTexture=h_diff,
            normalTexture=h_norm,
            metallicRoughnessTexture=h_mr,
            alphaMode="BLEND" if hair_att.is_wispy else "MASK",
            alphaCutoff=None if hair_att.is_wispy else (0.16 if eff_hair_style == "curly" else 0.28),
            metallicFactor=0.0,
            roughnessFactor=1.0 if h_mr is not None else 0.58,
            doubleSided=True,
        )
        h_tm = trimesh.Trimesh(
            vertices=hair_pos_vw,
            faces=hair_att.faces,
            vertex_normals=hair_n,
            visual=TextureVisuals(uv=hair_att.uv if hair_att.uv is not None else np.zeros((len(hair_pos_vw), 2), dtype=np.float32), material=h_pbr),
            process=False,
        )
        h_tm.metadata["anatomica_material"] = "hair"
        scene.add_geometry(h_tm, node_name="hair_cards", geom_name="hair_cards")

    # Phase 4 fitted clinical shirt bust (Poly Haven CC0 cotton_jersey PBR)
    if include_shirt:
        shirt_tm = build_ict_shirt_bust(ict, v_cm, schema, age_years=eff_age, bmi_offset=eff_bmi)
        scene.add_geometry(shirt_tm, node_name="shirt_bust", geom_name="shirt_bust")

    # Phase 5 skin-conforming wet secretion films & glossy bleeding laceration details
    wet_secretion_nodes: List[str] = []
    if clinical_active:
        clinical_meshes = list(build_ict_wet_secretion_meshes(ict, v_cm, welded_normals, clinical_params))
        clinical_meshes.extend(build_ict_custom_cue_meshes(ict, v_cm, welded_normals, clinical_params, skin_rgb=monk_rgb_u8))
        for cm_name, cm_tm, cm_bind in clinical_meshes:
            scene.add_geometry(cm_tm, node_name=cm_name, geom_name=cm_name)
            wet_secretion_nodes.append(cm_name)
            if canonical_morphs_cm and cm_bind is not None:
                b_ids, b_ws = cm_bind
                cm_morphs: Dict[str, np.ndarray] = {}
                for t_name, d_cm in canonical_morphs_cm.items():
                    d_bind = np.sum(d_cm[b_ids] * b_ws[:, :, None], axis=1)
                    d_vw = ict.delta_to_viewer_space(d_bind)
                    if float(np.max(np.abs(d_vw))) > 1e-6:
                        cm_morphs[t_name] = d_vw
                if cm_morphs:
                    morph_targets_by_node[cm_name] = cm_morphs

    cn7_gains = compute_ict_cn7_rig_gains(clinical_params)
    signs_summary = [
        {
            "sign": sg.sign,
            "severity": sg.severity.value,
            "laterality": sg.laterality.value if sg.laterality else None,
        }
        for sg in (schema.signs or [])
    ] if apply_clinical_signs else []
    custom_3d_effects = list(clinical_params.get("custom_3d_effects") or [])

    asset_extras = {
        "pipeline": "anatomica_v3_ict_phase4",
        "license": ict.license_name,
        "canonical_vertices": ict.canonical_vertex_count,
        "pbr_applied": True,
        "sss_enabled": bool(sss_enabled),
        "anatomica_skin": {
            "normal_scale": float(skin_pbr.normal_scale),
            "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
            "texture_de00": float(skin_pbr.texture_de00),
            "face_resolution": int(skin_pbr.face_resolution),
            "backhead_resolution": int(skin_pbr.backhead_resolution),
        },
        "anatomica_character": {
            "hair_style": eff_hair_style,
            "hair_color": str(groom["hair_color_key"]),
            "eyebrow_variant": eff_brow_var,
            "eye_color": eff_eye_color,
            "has_shirt": bool(include_shirt),
        },
        "anatomica_clinical": {
            "active_signs": signs_summary,
            "custom_3d_effects": custom_3d_effects,
            "unsupported_custom_cues": unsupported_cues,
            "wet_secretion_nodes": wet_secretion_nodes,
        },
        "anatomica_rig": {
            "target_names": list(canonical_morphs_cm.keys()),
            **cn7_gains,
            "has_severity_deltas": False,
            "signs_summary": signs_summary,
        },
    }
    export_glb_with_extras(
        trimesh_scene=scene,
        glb_path=out_glb_path,
        asset_extras=asset_extras,
        morph_targets_by_node=morph_targets_by_node if morph_targets_by_node else None,
    )
    return {
        "glb_path": str(out_glb_path),
        "hair_style": eff_hair_style,
        "hair_color": str(groom["hair_color_key"]),
        "eyebrow_variant": eff_brow_var,
        "eye_color": eff_eye_color,
        "texture_de00": float(skin_pbr.texture_de00),
        "normal_scale": float(skin_pbr.normal_scale),
        "sss_strength": float(skin_pbr.sss_strength),
        "has_shirt": bool(include_shirt),
        "clinical_signs": signs_summary,
        "custom_3d_effects": custom_3d_effects,
        "unsupported_custom_cues": unsupported_cues,
        "cn7_rig_gains": cn7_gains,
        "wet_secretion_nodes": wet_secretion_nodes,
    }
