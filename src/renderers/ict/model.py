"""MIT USC-ICT/ICT-FaceKit compact binary model loader, canonical evaluator, and Phase 1 preview builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from src.renderers.flame.export import export_glb_with_extras

BASE_DIR = Path(__file__).resolve().parents[3]
DEFAULT_ICT_MODEL_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"

ICT_CANONICAL_VERTEX_COUNT = 26719
ICT_MATERIAL_ORDER: Tuple[str, ...] = (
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

_ICT_MODEL_CACHE: Dict[str, "ICTModel"] = {}


@dataclass(frozen=True)
class ICTSubmesh:
    """Split per-material sub-mesh with deterministic process=False canonical vertex mapping."""

    name: str
    orig_v: np.ndarray        # (V_sub,) int32 -> canonical [0, 26719)
    faces: np.ndarray         # (F_sub, 3) int32 -> local [0, V_sub)
    uv: np.ndarray            # (V_sub, 2) float32 normalized [0, 1] tile UV
    uv_udim: np.ndarray       # (V_sub, 2) float32 raw UDIM UV
    comp_id: Optional[np.ndarray] = None  # (V_sub,) int8 for M_BackHead (0=outer,1=oral,2=sockL,3=sockR)

    @property
    def vertex_count(self) -> int:
        return int(self.orig_v.shape[0])

    @property
    def face_count(self) -> int:
        return int(self.faces.shape[0])


@dataclass
class ICTModel:
    """Compiled runtime representation of MIT USC-ICT/ICT-FaceKit (`assets/ict/ict_model.npz`)."""

    format_version: str
    license_name: str
    v_neutral: np.ndarray                   # (26719, 3) float32 in physical cm
    viewer_scale: float                     # cm -> Three.js viewer scale (~0.066542)
    viewer_offset: np.ndarray               # (3,) float32 canonical cm origin shift
    material_names: Tuple[str, ...]
    submeshes: Dict[str, ICTSubmesh]
    facs_count: int                         # 53 core FACS shapes
    expression_names: Tuple[str, ...]       # 53 FACS + 4 extra (PupilDilate_L/R, cheekRaiser_L/R)
    expression_index: Dict[str, int]
    expression_deltas: np.ndarray           # (57, 26719, 3) float16 in cm
    identity_names: Tuple[str, ...]         # identity000 .. identity099
    identity_index: Dict[str, int]
    identity_deltas: np.ndarray             # (100, 26719, 3) float16 in cm
    identity_singular_norms: np.ndarray     # (100,) float32 L2 norms
    joint_names: Tuple[str, ...]            # ('neck', 'head', 'jaw', 'left_eye', 'right_eye')
    joint_pivots: Dict[str, np.ndarray]     # name -> (3,) float32 in cm
    eye_radii_cm: Tuple[float, float]
    masks: Dict[str, np.ndarray]            # region_name -> sorted int32 canonical indices
    oral_shell_bind_v: np.ndarray           # (V_oral, 4) int32 canonical indices
    oral_shell_bind_w: np.ndarray           # (V_oral, 4) float32 convex weights
    oral_shell_rest_offset: np.ndarray      # (V_oral, 3) float32 cm offset
    oral_shell_faces: np.ndarray            # (F_oral, 3) int32
    oral_shell_uv: np.ndarray               # (V_oral, 2) float32
    oral_shell_pouch_vert_count: int
    _welded_skin_tris: np.ndarray           # cached canonical triangles for seamless skin normals

    @property
    def canonical_vertex_count(self) -> int:
        return int(self.v_neutral.shape[0])

    def to_viewer_space(self, verts_cm: np.ndarray) -> np.ndarray:
        """Transform canonical/submesh positions from physical cm into Anatomica Three.js viewer space."""
        return ((np.asarray(verts_cm, dtype=np.float32) - self.viewer_offset) * np.float32(self.viewer_scale)).astype(
            np.float32
        )

    def delta_to_viewer_space(self, delta_cm: np.ndarray) -> np.ndarray:
        """Scale displacement vectors from physical cm into Anatomica Three.js viewer units."""
        return (np.asarray(delta_cm, dtype=np.float32) * np.float32(self.viewer_scale)).astype(np.float32)

    def get_expression_delta(self, name: str, weight: float = 1.0) -> np.ndarray:
        """Return `(26719, 3)` float32 displacement in cm for a named FACS/extra expression."""
        idx = self.expression_index.get(name)
        if idx is None:
            raise KeyError(f"Unknown ICT expression {name!r}. Available: {len(self.expression_names)}")
        return self.expression_deltas[idx].astype(np.float32) * np.float32(weight)

    def combine_expression_deltas(self, weights: Mapping[str, float]) -> np.ndarray:
        """Combine multiple named expression blendshapes into one `(26719, 3)` float32 delta in cm."""
        acc = np.zeros_like(self.v_neutral, dtype=np.float32)
        for name, w in weights.items():
            wf = float(w)
            if abs(wf) < 1e-8:
                continue
            idx = self.expression_index.get(name)
            if idx is None:
                raise KeyError(f"Unknown ICT expression {name!r}")
            acc += self.expression_deltas[idx].astype(np.float32) * np.float32(wf)
        return acc

    def get_identity_delta(self, key: Union[int, str], weight: float = 1.0) -> np.ndarray:
        """Return `(26719, 3)` float32 displacement in cm for identity index `0..99` or `'identity000'`."""
        if isinstance(key, int):
            if not (0 <= key < len(self.identity_names)):
                raise IndexError(f"Identity index {key} out of range [0, {len(self.identity_names)})")
            idx = key
        else:
            idx_opt = self.identity_index.get(key)
            if idx_opt is None:
                raise KeyError(f"Unknown ICT identity {key!r}")
            idx = idx_opt
        return self.identity_deltas[idx].astype(np.float32) * np.float32(weight)

    def deform_canonical(
        self,
        identity_weights: Optional[Union[Mapping[Union[int, str], float], Sequence[float], np.ndarray]] = None,
        expression_weights: Optional[Union[Mapping[str, float], Sequence[float], np.ndarray]] = None,
    ) -> np.ndarray:
        """Evaluate deformed `(26719, 3)` canonical vertices in physical cm."""
        verts = self.v_neutral.astype(np.float32, copy=True)

        if identity_weights is not None:
            if isinstance(identity_weights, Mapping):
                for k, w in identity_weights.items():
                    wf = float(w)
                    if abs(wf) > 1e-8:
                        verts += self.get_identity_delta(k, wf)
            else:
                w_arr = np.asarray(identity_weights, dtype=np.float32).reshape(-1)
                n_modes = min(len(w_arr), len(self.identity_names))
                nz = np.nonzero(np.abs(w_arr[:n_modes]) > 1e-8)[0]
                if len(nz) > 0:
                    modes_f32 = self.identity_deltas[nz].astype(np.float32)
                    verts += np.tensordot(w_arr[nz], modes_f32, axes=([0], [0]))

        if expression_weights is not None:
            if isinstance(expression_weights, Mapping):
                verts += self.combine_expression_deltas(expression_weights)
            else:
                w_arr = np.asarray(expression_weights, dtype=np.float32).reshape(-1)
                n_ex = min(len(w_arr), len(self.expression_names))
                nz = np.nonzero(np.abs(w_arr[:n_ex]) > 1e-8)[0]
                if len(nz) > 0:
                    ex_f32 = self.expression_deltas[nz].astype(np.float32)
                    verts += np.tensordot(w_arr[nz], ex_f32, axes=([0], [0]))

        return verts

    def compute_welded_skin_normals(self, verts_cm: np.ndarray) -> np.ndarray:
        """Compute smooth canonical vertex normals welded across M_Face + M_BackHead outer skin."""
        vn = np.zeros((self.canonical_vertex_count, 3), dtype=np.float32)
        tris = self._welded_skin_tris
        v0 = verts_cm[tris[:, 0]]
        v1 = verts_cm[tris[:, 1]]
        v2 = verts_cm[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for k in range(3):
            np.add.at(vn, tris[:, k], fn)
        norms = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(norms > 1e-9, vn / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        return vn.astype(np.float32)

    def extract_submesh(
        self,
        material_name: str,
        verts_cm: Optional[np.ndarray] = None,
        viewer_space: bool = True,
        welded_skin_normals: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Extract `(positions, faces, uv, normals)` for a native material enforcing process=False order."""
        sub = self.submeshes[material_name]
        v_src = self.v_neutral if verts_cm is None else verts_cm
        pos = v_src[sub.orig_v]
        if viewer_space:
            pos = self.to_viewer_space(pos)

        normals: Optional[np.ndarray] = None
        if welded_skin_normals is not None and material_name in ("M_Face", "M_BackHead"):
            if material_name == "M_Face":
                normals = welded_skin_normals[sub.orig_v].copy()
            elif sub.comp_id is not None:
                # Use welded skin normals on outer skin (comp_id == 0); compute local inward normals on inner pouches
                local_vn = _compute_local_normals(pos, sub.faces)
                outer_mask = sub.comp_id == 0
                local_vn[outer_mask] = welded_skin_normals[sub.orig_v[outer_mask]]
                normals = local_vn
        return pos.astype(np.float32), sub.faces, sub.uv, normals

    def project_delta_to_submesh(
        self,
        material_name: str,
        delta_cm: np.ndarray,
        viewer_space: bool = True,
    ) -> np.ndarray:
        """Map a canonical `(26719, 3)` displacement vector onto a split submesh's local vertex order."""
        sub = self.submeshes[material_name]
        sub_delta = np.asarray(delta_cm, dtype=np.float32)[sub.orig_v]
        return self.delta_to_viewer_space(sub_delta) if viewer_space else sub_delta.astype(np.float32)

    def evaluate_oral_cavity_shell(
        self,
        verts_cm: Optional[np.ndarray] = None,
        viewer_space: bool = True,
        pharyngeal_cap_only: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the closed dark inner oral cavity shell behind M_GumsTongue."""
        v_src = self.v_neutral if verts_cm is None else verts_cm
        pos = (
            np.sum(v_src[self.oral_shell_bind_v] * self.oral_shell_bind_w[:, :, None], axis=1)
            + self.oral_shell_rest_offset
        ).astype(np.float32)
        if viewer_space:
            pos = self.to_viewer_space(pos)

        if pharyngeal_cap_only:
            p_cnt = self.oral_shell_pouch_vert_count
            cap_pos = pos[p_cnt:]
            cap_uv = self.oral_shell_uv[p_cnt:]
            cap_face_mask = np.all(self.oral_shell_faces >= p_cnt, axis=1)
            cap_faces = (self.oral_shell_faces[cap_face_mask] - p_cnt).astype(np.int32)
            return cap_pos, cap_faces, cap_uv

        return pos, self.oral_shell_faces, self.oral_shell_uv

    def project_delta_to_oral_cavity_shell(
        self,
        delta_cm: np.ndarray,
        viewer_space: bool = True,
        pharyngeal_cap_only: bool = False,
    ) -> np.ndarray:
        """Propagate canonical `(26719, 3)` morph deltas onto the closed oral cavity shell."""
        d_src = np.asarray(delta_cm, dtype=np.float32)
        shell_delta = np.sum(d_src[self.oral_shell_bind_v] * self.oral_shell_bind_w[:, :, None], axis=1).astype(
            np.float32
        )
        if pharyngeal_cap_only:
            shell_delta = shell_delta[self.oral_shell_pouch_vert_count :]
        return self.delta_to_viewer_space(shell_delta) if viewer_space else shell_delta


def _compute_local_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-9, vn / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(
        np.float32
    )


def ict_model_available(model_path: Optional[Path] = None) -> bool:
    target = Path(model_path) if model_path is not None else DEFAULT_ICT_MODEL_PATH
    return target.exists() and target.stat().st_size > 0


def clear_ict_model_cache() -> None:
    _ICT_MODEL_CACHE.clear()


def load_ict_model(
    model_path: Optional[Path] = None,
    use_cache: bool = True,
) -> ICTModel:
    """Load `assets/ict/ict_model.npz` into an `ICTModel` instance (< 250 ms cold load)."""
    resolved = (Path(model_path) if model_path is not None else DEFAULT_ICT_MODEL_PATH).resolve()
    cache_key = str(resolved)
    if use_cache and cache_key in _ICT_MODEL_CACHE:
        return _ICT_MODEL_CACHE[cache_key]

    if not resolved.exists():
        raise FileNotFoundError(
            f"Compiled ICT model not found at {resolved}. Run scripts/build_ict_model.py first."
        )

    with np.load(resolved, allow_pickle=False) as data:
        format_version = str(data["format_version"].item())
        license_name = str(data["license"].item())
        v_neutral = np.asarray(data["v_neutral"], dtype=np.float32)
        viewer_scale = float(data["viewer_scale"].item())
        viewer_offset = np.asarray(data["viewer_offset"], dtype=np.float32)
        material_names = tuple(str(x) for x in data["material_names"].tolist())
        facs_count = int(data["facs_count"].item())
        expression_names = tuple(str(x) for x in data["expression_names"].tolist())
        expression_deltas = np.asarray(data["expression_deltas"], dtype=np.float16)
        identity_names = tuple(str(x) for x in data["identity_names"].tolist())
        identity_deltas = np.asarray(data["identity_deltas"], dtype=np.float16)
        identity_singular_norms = np.asarray(data["identity_singular_norms"], dtype=np.float32)
        joint_names = tuple(str(x) for x in data["joint_names"].tolist())
        pivots_arr = np.asarray(data["joint_pivots"], dtype=np.float32)
        eye_radii_arr = np.asarray(data["eye_radii_cm"], dtype=np.float32)
        bh_comp_id = np.asarray(data["sub_M_BackHead_comp_id"], dtype=np.int8)

        submeshes: Dict[str, ICTSubmesh] = {}
        for m_name in material_names:
            submeshes[m_name] = ICTSubmesh(
                name=m_name,
                orig_v=np.asarray(data[f"sub_{m_name}_orig_v"], dtype=np.int32),
                faces=np.asarray(data[f"sub_{m_name}_faces"], dtype=np.int32),
                uv=np.asarray(data[f"sub_{m_name}_uv"], dtype=np.float32),
                uv_udim=np.asarray(data[f"sub_{m_name}_uv_udim"], dtype=np.float32),
                comp_id=bh_comp_id if m_name == "M_BackHead" else None,
            )

        mask_names = tuple(str(x) for x in data["mask_names"].tolist())
        masks = {m_name: np.asarray(data[f"mask_{m_name}"], dtype=np.int32) for m_name in mask_names}

        oral_shell_bind_v = np.asarray(data["oral_shell_bind_v"], dtype=np.int32)
        oral_shell_bind_w = np.asarray(data["oral_shell_bind_w"], dtype=np.float32)
        oral_shell_rest_offset = np.asarray(data["oral_shell_rest_offset"], dtype=np.float32)
        oral_shell_faces = np.asarray(data["oral_shell_faces"], dtype=np.int32)
        oral_shell_uv = np.asarray(data["oral_shell_uv"], dtype=np.float32)
        oral_shell_pouch_vert_count = int(data["oral_shell_pouch_vert_count"].item())

    face_sub = submeshes["M_Face"]
    bh_sub = submeshes["M_BackHead"]
    bh_outer_face_mask = np.all(bh_comp_id[bh_sub.faces] == 0, axis=1)
    welded_skin_tris = np.concatenate(
        [
            face_sub.orig_v[face_sub.faces],
            bh_sub.orig_v[bh_sub.faces[bh_outer_face_mask]],
        ],
        axis=0,
    ).astype(np.int32)

    joint_pivots = {j_name: pivots_arr[idx].copy() for idx, j_name in enumerate(joint_names)}

    model = ICTModel(
        format_version=format_version,
        license_name=license_name,
        v_neutral=v_neutral,
        viewer_scale=viewer_scale,
        viewer_offset=viewer_offset,
        material_names=material_names,
        submeshes=submeshes,
        facs_count=facs_count,
        expression_names=expression_names,
        expression_index={name: i for i, name in enumerate(expression_names)},
        expression_deltas=expression_deltas,
        identity_names=identity_names,
        identity_index={name: i for i, name in enumerate(identity_names)},
        identity_deltas=identity_deltas,
        identity_singular_norms=identity_singular_norms,
        joint_names=joint_names,
        joint_pivots=joint_pivots,
        eye_radii_cm=(float(eye_radii_arr[0]), float(eye_radii_arr[1])),
        masks=masks,
        oral_shell_bind_v=oral_shell_bind_v,
        oral_shell_bind_w=oral_shell_bind_w,
        oral_shell_rest_offset=oral_shell_rest_offset,
        oral_shell_faces=oral_shell_faces,
        oral_shell_uv=oral_shell_uv,
        oral_shell_pouch_vert_count=oral_shell_pouch_vert_count,
        _welded_skin_tris=welded_skin_tris,
    )
    if use_cache:
        _ICT_MODEL_CACHE[cache_key] = model
    return model


# ---------------------------------------------------------------------------
# Phase 1 neutral preview .glb builder (Three.js exit-gate verification)
# ---------------------------------------------------------------------------


def _make_solid_skin_image(rgb: Tuple[int, int, int], size: int = 64) -> Image.Image:
    return Image.new("RGBA", (size, size), (rgb[0], rgb[1], rgb[2], 255))


def _make_backhead_skin_with_dark_cavities(
    bh_sub: ICTSubmesh,
    skin_rgb: Tuple[int, int, int],
    cavity_rgb: Tuple[int, int, int] = (18, 6, 8),
    size: int = 256,
) -> Image.Image:
    """Paint M_BackHead albedo so outer skin matches M_Face while inner oral/eye pouches are deep shadow."""
    img = Image.new("RGBA", (size, size), (skin_rgb[0], skin_rgb[1], skin_rgb[2], 255))
    if bh_sub.comp_id is None:
        return img
    draw = ImageDraw.Draw(img)
    uv = bh_sub.uv
    # Flip V for image space (y_img = (1 - v) * (size - 1))
    px = np.clip(uv[:, 0] * (size - 1), 0.0, size - 1)
    py = np.clip((1.0 - uv[:, 1]) * (size - 1), 0.0, size - 1)
    inner_face_mask = np.any(bh_sub.comp_id[bh_sub.faces] != 0, axis=1)
    for tri in bh_sub.faces[inner_face_mask]:
        poly = [(float(px[tri[0]]), float(py[tri[0]])), (float(px[tri[1]]), float(py[tri[1]])), (float(px[tri[2]]), float(py[tri[2]]))]
        draw.polygon(poly, fill=(cavity_rgb[0], cavity_rgb[1], cavity_rgb[2], 255), outline=(cavity_rgb[0], cavity_rgb[1], cavity_rgb[2], 255))
    return img


def _make_sclera_cornea_texture(size: int = 256, iris_scale: float = 1.0) -> Image.Image:
    """Warm off-white sclera with an alpha-feathered transparent corneal window over M_Iris."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)
    r = np.sqrt((u - 0.495) ** 2 + (v - 0.498) ** 2)

    scale = float(np.clip(iris_scale, 0.85, 1.28))
    r_inner = 0.130 * scale
    # Transparent corneal window inside r < r_inner, smoothly feathering into opaque sclera
    alpha = np.clip((r - r_inner) / 0.022, 0.08, 1.0)
    # Subtle warm off-white sclera shading toward periphery
    periph = np.clip((r - (r_inner + 0.02)) / 0.35, 0.0, 1.0)
    red = 244.0 - 12.0 * periph
    grn = 240.0 - 24.0 * periph
    blu = 236.0 - 28.0 * periph

    rgba = np.stack([red, grn, blu, alpha * 255.0], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _make_iris_texture(size: int = 256, iris_scale: float = 1.0) -> Image.Image:
    """Clean radial warm-brown iris with dark limbal ring and crisp central pupil."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)
    dx = u - 0.48
    dy = v - 0.49
    scale = float(np.clip(iris_scale, 0.85, 1.28))
    r = np.sqrt(dx**2 + dy**2) / scale
    theta = np.arctan2(dy, dx)

    fibers = 0.5 + 0.5 * np.sin(theta * 34.0 + 3.0 * np.sin(theta * 7.0))
    pupil = 1.0 - np.clip((r - 0.11) / 0.03, 0.0, 1.0)
    limbus = np.clip((r - 0.34) / 0.07, 0.0, 1.0)

    ir_r = (76.0 + 46.0 * fibers) * (1.0 - 0.72 * limbus) * (1.0 - pupil) + 10.0 * pupil
    ir_g = (46.0 + 28.0 * fibers) * (1.0 - 0.75 * limbus) * (1.0 - pupil) + 8.0 * pupil
    ir_b = (26.0 + 16.0 * fibers) * (1.0 - 0.75 * limbus) * (1.0 - pupil) + 8.0 * pupil
    alpha = np.full_like(ir_r, 255.0)
    rgba = np.stack([ir_r, ir_g, ir_b, alpha], axis=-1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _make_eyelash_strand_texture(size: int = 256) -> Image.Image:
    """Feathered eyelash strand alpha map aligned to ICT's 6 horizontal UV ribbon bands."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = 1.0 - yy / max(size - 1, 1)

    bands = (
        (0.014, 0.154),
        (0.180, 0.320),
        (0.346, 0.486),
        (0.516, 0.656),
        (0.682, 0.822),
        (0.848, 0.988),
    )
    alpha = np.zeros((size, size), dtype=np.float32)
    for idx, (v0, v1) in enumerate(bands):
        in_band = (v >= v0) & (v <= v1)
        t_len = np.clip((v1 - v) / max(v1 - v0, 1e-4), 0.0, 1.0)  # 0 at root (v1), 1 at tip (v0)
        # Upper lash strips (bands 3,4,5) denser than delicate lower strips (bands 0,1,2)
        freq = 92.0 if idx >= 3 else 68.0
        density_gain = 0.92 if idx >= 3 else 0.62
        # Lateral taper near inner/outer eye corners of left [0.51..0.99] and right [0.01..0.49] halves
        u_half = np.where(u >= 0.5, (u - 0.51) / 0.478, (u - 0.012) / 0.478)
        arch_env = np.maximum(np.sin(np.clip(u_half, 0.0, 1.0) * np.pi), 0.0) ** 0.45
        strand = np.clip(0.55 + 0.45 * np.sin(u * freq * 2.0 * np.pi + idx * 1.1), 0.0, 1.0) ** 1.6
        root_base = np.exp(-((t_len / 0.18) ** 2)) * 0.65
        tip_taper = (1.0 - t_len**1.35)
        band_a = density_gain * arch_env * np.clip(root_base + strand * tip_taper, 0.0, 1.0)
        alpha = np.where(in_band, band_a, alpha)

    rgb_v = np.full((size, size), 22, dtype=np.uint8)
    rgba = np.stack([rgb_v, np.full_like(rgb_v, 18), np.full_like(rgb_v, 16), (alpha * 255.0).clip(0, 255).astype(np.uint8)], axis=-1)
    return Image.fromarray(rgba, mode="RGBA")


def export_phase1_preview_glb(
    out_glb_path: Path,
    model: Optional[ICTModel] = None,
    skin_rgb: Tuple[int, int, int] = (218, 174, 142),
    identity_weights: Optional[Union[Mapping[Union[int, str], float], Sequence[float]]] = None,
    base_expression_weights: Optional[Mapping[str, float]] = None,
    verts_cm: Optional[np.ndarray] = None,
    iris_scale: float = 1.0,
) -> Path:
    """Export an ICT-FaceKit bust `.glb` with native FACS morph targets for Three.js verification."""
    ict = model if model is not None else load_ict_model()
    if verts_cm is None:
        verts_cm = ict.deform_canonical(
            identity_weights=identity_weights,
            expression_weights=base_expression_weights,
        )
    else:
        verts_cm = np.asarray(verts_cm, dtype=np.float32)
    welded_normals = ict.compute_welded_skin_normals(verts_cm)

    # Canonical FACS morph targets in cm for Phase 1 exit-gate verification (jawOpen, mouthSmile, brows, blinks, pupils)
    canonical_morphs_cm: Dict[str, np.ndarray] = {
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

    scene = trimesh.Scene()
    morph_targets_by_node: Dict[str, Dict[str, np.ndarray]] = {}

    face_tex = _make_solid_skin_image(skin_rgb)
    bh_tex = _make_backhead_skin_with_dark_cavities(ict.submeshes["M_BackHead"], skin_rgb)
    sclera_tex = _make_sclera_cornea_texture(iris_scale=iris_scale)
    iris_tex = _make_iris_texture(iris_scale=iris_scale)
    lash_tex = _make_eyelash_strand_texture()

    for mat_name in ict.material_names:
        pos, faces, uv, v_normals = ict.extract_submesh(
            mat_name,
            verts_cm=verts_cm,
            viewer_space=True,
            welded_skin_normals=welded_normals,
        )
        meta: Dict[str, Any] = {"ict_submesh": mat_name}

        if mat_name == "M_Face":
            pbr = PBRMaterial(name="mat_M_Face", baseColorTexture=face_tex, metallicFactor=0.0, roughnessFactor=0.62)
            meta["anatomica_material"] = "skin"
        elif mat_name == "M_BackHead":
            pbr = PBRMaterial(
                name="mat_M_BackHead",
                baseColorTexture=bh_tex,
                metallicFactor=0.0,
                roughnessFactor=0.66,
                doubleSided=True,
            )
            meta["anatomica_material"] = "skin"
        elif mat_name == "M_Teeth":
            pbr = PBRMaterial(
                name="mat_M_Teeth",
                baseColorFactor=[238, 230, 212, 255],
                metallicFactor=0.0,
                roughnessFactor=0.26,
            )
            meta["anatomica_material"] = "teeth"
        elif mat_name == "M_GumsTongue":
            pbr = PBRMaterial(
                name="mat_M_GumsTongue",
                baseColorFactor=[168, 72, 82, 255],
                metallicFactor=0.0,
                roughnessFactor=0.34,
                doubleSided=True,
            )
            meta["anatomica_material"] = "mucosa"
        elif mat_name in ("M_ScleraLeft", "M_ScleraRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=sclera_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.08,
            )
        elif mat_name in ("M_IrisLeft", "M_IrisRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=iris_tex,
                metallicFactor=0.0,
                roughnessFactor=0.35,
            )
        elif mat_name == "M_LacrimalFluid":
            pbr = PBRMaterial(
                name="mat_M_LacrimalFluid",
                baseColorFactor=[245, 248, 255, 86],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.04,
            )
            meta["anatomica_material"] = "lacrimal_meniscus"
        elif mat_name == "M_EyeBlend":
            pbr = PBRMaterial(
                name="mat_M_EyeBlend",
                baseColorFactor=[188, 102, 104, 105],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.22,
            )
        elif mat_name == "M_EyeOcclusion":
            pbr = PBRMaterial(
                name="mat_M_EyeOcclusion",
                baseColorFactor=[18, 12, 12, 24],
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.92,
            )
            meta["anatomica_material"] = "eye_occlusion"
        elif mat_name == "M_EyeLashes":
            pbr = PBRMaterial(
                name="mat_M_EyeLashes",
                baseColorTexture=lash_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.58,
                doubleSided=True,
            )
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

        node_morphs: Dict[str, np.ndarray] = {}
        for t_name, d_cm in canonical_morphs_cm.items():
            sub_d = ict.project_delta_to_submesh(mat_name, d_cm, viewer_space=True)
            if float(np.max(np.abs(sub_d))) > 1e-6:
                node_morphs[t_name] = sub_d
        if node_morphs:
            morph_targets_by_node[mat_name] = node_morphs

    # Add the sealed dark pharyngeal throat cap behind M_GumsTongue (pouch walls are already on M_BackHead)
    cap_pos, cap_faces, cap_uv = ict.evaluate_oral_cavity_shell(
        verts_cm=verts_cm,
        viewer_space=True,
        pharyngeal_cap_only=True,
    )
    cap_pbr = PBRMaterial(
        name="mat_M_OralCavity",
        baseColorFactor=[14, 5, 7, 255],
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

    cap_morphs: Dict[str, np.ndarray] = {}
    for t_name, d_cm in canonical_morphs_cm.items():
        cap_d = ict.project_delta_to_oral_cavity_shell(d_cm, viewer_space=True, pharyngeal_cap_only=True)
        if float(np.max(np.abs(cap_d))) > 1e-6:
            cap_morphs[t_name] = cap_d
    if cap_morphs:
        morph_targets_by_node["M_OralCavity"] = cap_morphs

    asset_extras = {
        "pipeline": "anatomica_v3_ict_phase1",
        "license": ict.license_name,
        "canonical_vertices": ict.canonical_vertex_count,
        "anatomica_rig": {
            "target_names": list(canonical_morphs_cm.keys()),
            "smile_left_gain": 1.0,
            "smile_right_gain": 1.0,
            "brow_left_gain": 1.0,
            "brow_right_gain": 1.0,
            "blink_left_gain": 1.0,
            "blink_right_gain": 1.0,
            "has_severity_deltas": False,
            "signs_summary": [],
        },
    }
    export_glb_with_extras(
        trimesh_scene=scene,
        glb_path=out_glb_path,
        asset_extras=asset_extras,
        morph_targets_by_node=morph_targets_by_node,
    )
    return out_glb_path
