"""Runtime surface-bound anatomical attachments (ICT-FaceKit, CC0 hair/brows, cornea, shirt bust, wet fluids)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from config.settings import BASE_DIR
from src.schema.trait_schema import TraitSchema

ATTACHMENTS_DIR = BASE_DIR / "assets" / "flame" / "attachments"
ATTACHMENTS_TEX_DIR = ATTACHMENTS_DIR / "textures"
COTTON_JERSEY_DIR = BASE_DIR / "assets" / "third_party" / "polyhaven" / "cotton_jersey"

_ATTACHMENT_CACHE: Dict[str, "SurfaceAttachment"] = {}
_TEX_CACHE: Dict[str, Any] = {}


@dataclass
class SurfaceAttachment:
    """Mesh bound to FLAME's subdivided 20k surface via (tri_id, bary, local_offset)."""

    name: str
    part_type: str
    tri_ids: np.ndarray
    bary: np.ndarray
    local_offset: np.ndarray
    ref_edge_len: np.ndarray
    faces: np.ndarray
    uv: Optional[np.ndarray] = None
    texture_name: Optional[str] = None
    normal_texture_name: Optional[str] = None

    def evaluate(self, verts_hi: np.ndarray, faces_hi: np.ndarray) -> np.ndarray:
        """Deform attachment vertices to follow any deformed + subdivided FLAME mesh (< 0.5 ms)."""
        tri = faces_hi[self.tri_ids]
        v0 = verts_hi[tri[:, 0]]
        v1 = verts_hi[tri[:, 1]]
        v2 = verts_hi[tri[:, 2]]
        base = (
            self.bary[:, 0:1] * v0
            + self.bary[:, 1:2] * v1
            + self.bary[:, 2:3] * v2
        )
        e1 = v1 - v0
        e2 = v2 - v0
        e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
        T = e1 / np.maximum(e1_len, 1e-9)
        n_raw = np.cross(e1, e2)
        N = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
        B = np.cross(N, T)

        scale_ratio = np.clip(
            e1_len[:, 0] / np.maximum(self.ref_edge_len, 1e-9),
            0.70,
            1.35,
        )[:, None]
        offset = (
            self.local_offset[:, 0:1] * T
            + self.local_offset[:, 1:2] * B
            + self.local_offset[:, 2:3] * N
        ) * scale_ratio
        return base + offset

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "name": np.array(self.name),
            "part_type": np.array(self.part_type),
            "tri_ids": self.tri_ids.astype(np.int64),
            "bary": self.bary.astype(np.float64),
            "local_offset": self.local_offset.astype(np.float64),
            "ref_edge_len": self.ref_edge_len.astype(np.float64),
            "faces": self.faces.astype(np.int64),
            "texture_name": np.array(self.texture_name or ""),
            "normal_texture_name": np.array(self.normal_texture_name or ""),
        }
        if self.uv is not None:
            payload["uv"] = self.uv.astype(np.float64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: Path) -> "SurfaceAttachment":
        with np.load(path, allow_pickle=False) as d:
            tex = str(d["texture_name"].item()) if "texture_name" in d.files else ""
            ntex = str(d["normal_texture_name"].item()) if "normal_texture_name" in d.files else ""
            return cls(
                name=str(d["name"].item()),
                part_type=str(d["part_type"].item()),
                tri_ids=np.asarray(d["tri_ids"], dtype=np.int64),
                bary=np.asarray(d["bary"], dtype=np.float64),
                local_offset=np.asarray(d["local_offset"], dtype=np.float64),
                ref_edge_len=np.asarray(d["ref_edge_len"], dtype=np.float64),
                faces=np.asarray(d["faces"], dtype=np.int64),
                uv=np.asarray(d["uv"], dtype=np.float64) if "uv" in d.files else None,
                texture_name=tex or None,
                normal_texture_name=ntex or None,
            )


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact closest point & barycentric coords on triangle (a, b, c) (Ericson algorithm)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, np.array([1.0, 0.0, 0.0])

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0])

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-12)
        return a + v * ab, np.array([1.0 - v, v, 0.0])

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, np.array([0.0, 0.0, 1.0])

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1e-12)
        return a + w * ac, np.array([1.0 - w, 0.0, w])

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12)
        return b + w * (c - b), np.array([0.0, 1.0 - w, w])

    denom = 1.0 / max(va + vb + vc, 1e-12)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    return u * a + v * b + w * c, np.array([u, v, w])


def bind_points_to_surface(
    points: np.ndarray,
    ref_verts_hi: np.ndarray,
    faces_hi: np.ndarray,
    allowed_face_indices: np.ndarray,
    k_candidates: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bind arbitrary 3D points to the closest triangles among allowed_face_indices."""
    allowed_face_indices = np.asarray(allowed_face_indices, dtype=np.int64)
    cand_tris = faces_hi[allowed_face_indices]
    centroids = (
        ref_verts_hi[cand_tris[:, 0]]
        + ref_verts_hi[cand_tris[:, 1]]
        + ref_verts_hi[cand_tris[:, 2]]
    ) / 3.0
    tree = cKDTree(centroids)
    k = min(k_candidates, len(allowed_face_indices))
    _, nn_local = tree.query(points, k=k)
    if k == 1:
        nn_local = nn_local[:, None]

    n_pts = len(points)
    tri_ids = np.empty(n_pts, dtype=np.int64)
    bary = np.empty((n_pts, 3), dtype=np.float64)
    local_offset = np.empty((n_pts, 3), dtype=np.float64)
    ref_edge_len = np.empty(n_pts, dtype=np.float64)

    for i in range(n_pts):
        p = points[i]
        best_d2 = float("inf")
        best_fi = int(allowed_face_indices[nn_local[i, 0]])
        best_bary = np.array([1.0, 0.0, 0.0])
        best_q = p

        for loc_idx in nn_local[i]:
            fi = int(allowed_face_indices[int(loc_idx)])
            a, b, c = ref_verts_hi[faces_hi[fi, 0]], ref_verts_hi[faces_hi[fi, 1]], ref_verts_hi[faces_hi[fi, 2]]
            q, bw = _closest_point_on_triangle(p, a, b, c)
            d2 = float(np.dot(p - q, p - q))
            if d2 < best_d2:
                best_d2 = d2
                best_fi = fi
                best_bary = bw
                best_q = q

        a, b, c = ref_verts_hi[faces_hi[best_fi, 0]], ref_verts_hi[faces_hi[best_fi, 1]], ref_verts_hi[faces_hi[best_fi, 2]]
        e1 = b - a
        e2 = c - a
        el = max(float(np.linalg.norm(e1)), 1e-9)
        T = e1 / el
        n_raw = np.cross(e1, e2)
        N = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
        B = np.cross(N, T)
        diff = p - best_q

        tri_ids[i] = best_fi
        bary[i] = best_bary
        local_offset[i] = (float(np.dot(diff, T)), float(np.dot(diff, B)), float(np.dot(diff, N)))
        ref_edge_len[i] = el

    return tri_ids, bary, local_offset, ref_edge_len


def attachments_available(att_dir: Path = ATTACHMENTS_DIR) -> bool:
    return (att_dir / "eyelashes.npz").exists() and (att_dir / "teeth.npz").exists()


def load_attachment(name: str, att_dir: Path = ATTACHMENTS_DIR) -> Optional[SurfaceAttachment]:
    key = f"{att_dir.resolve()}::{name}"
    if key in _ATTACHMENT_CACHE:
        return _ATTACHMENT_CACHE[key]
    p = att_dir / f"{name}.npz"
    if not p.exists():
        return None
    att = SurfaceAttachment.load_npz(p)
    _ATTACHMENT_CACHE[key] = att
    return att


def _load_texture(filename: str, tint_rgb: Optional[Tuple[float, float, float]] = None) -> Optional[Image.Image]:
    cache_key = f"{filename}::{tint_rgb}"
    if cache_key in _TEX_CACHE:
        return _TEX_CACHE[cache_key]
    p = ATTACHMENTS_TEX_DIR / filename
    if not p.exists():
        return None
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)
    if tint_rgb is not None:
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]) / 255.0
        mean_l = float(luma[arr[..., 3] > 32].mean()) if np.any(arr[..., 3] > 32) else 0.45
        gain = np.clip(luma / max(mean_l, 0.15), 0.35, 1.55)
        for ch in range(3):
            arr[..., ch] = np.clip(gain * tint_rgb[ch], 0.0, 255.0)
    out = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    _TEX_CACHE[cache_key] = out
    return out


def _load_cotton_jersey_maps(res: int = 512) -> Optional[Dict[str, Image.Image]]:
    key = f"cotton_jersey_{res}"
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
    luma_norm = np.clip(luma / max(float(luma.mean()), 0.2), 0.75, 1.25)
    base_gray = np.array([136.0, 142.0, 150.0], dtype=np.float32)
    diff_im = Image.fromarray(np.clip(luma_norm[..., None] * base_gray, 0, 255).astype(np.uint8), mode="RGB")

    with Image.open(nor_p) as im:
        nor_im = im.convert("RGB").resize((res, res), Image.Resampling.BILINEAR)
    with Image.open(rough_p) as im:
        r_arr = np.asarray(im.convert("I").resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32)
        if r_arr.max() > 255.0:
            r_arr = r_arr / 257.0
        r_u8 = np.clip(185.0 + (r_arr - r_arr.mean()) * 0.4, 175.0, 240.0).astype(np.uint8)
    with Image.open(ao_p) as im:
        a_arr = np.asarray(im.convert("I").resize((res, res), Image.Resampling.BILINEAR), dtype=np.float32)
        if a_arr.max() > 255.0:
            a_arr = a_arr / 257.0
        a_u8 = np.clip(a_arr, 140.0, 255.0).astype(np.uint8)

    mr_im = Image.fromarray(np.stack([a_u8, r_u8, np.zeros_like(a_u8)], axis=-1), mode="RGB")
    ao_im = Image.fromarray(a_u8, mode="L")
    bundle = {"diff": diff_im, "normal": nor_im, "mr": mr_im, "ao": ao_im}
    _TEX_CACHE[key] = bundle
    return bundle


def build_cornea_meshes(verts_hi: np.ndarray, masks_hi: Dict[str, np.ndarray]) -> List[Tuple[str, Any]]:
    """Step 3.1: Separate glossy clearcoat cornea dome shell per eyeball."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    parts: List[Tuple[str, Any]] = []
    for side_name, eb_key in (("left", "left_eyeball"), ("right", "right_eyeball")):
        eb_idx = masks_hi.get(eb_key)
        if eb_idx is None or len(eb_idx) == 0:
            continue
        eb_v = verts_hi[eb_idx]
        center = eb_v.mean(axis=0)
        radius = max(float(np.ptp(eb_v[:, 0]) * 0.5), 1e-4) * 1.028

        n_lat, n_lon = 12, 24
        thetas = np.linspace(0.0, np.radians(58.0), n_lat)
        phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        verts_c = []
        uvs_c = []
        for ti, th in enumerate(thetas):
            r_ring = radius * np.sin(th)
            z_ring = radius * np.cos(th) + (0.004 * radius * np.cos(th) ** 4)
            for pi, ph in enumerate(phis):
                verts_c.append([center[0] + r_ring * np.cos(ph), center[1] + r_ring * np.sin(ph), center[2] + z_ring])
                uvs_c.append([pi / max(n_lon - 1, 1), ti / max(n_lat - 1, 1)])
        faces_c = []
        for ti in range(n_lat - 1):
            for pi in range(n_lon):
                pn = (pi + 1) % n_lon
                a = ti * n_lon + pi
                b = ti * n_lon + pn
                c = (ti + 1) * n_lon + pi
                d = (ti + 1) * n_lon + pn
                faces_c.append([a, c, d])
                faces_c.append([a, d, b])

        mat = PBRMaterial(
            baseColorFactor=[1.0, 1.0, 1.0, 0.08],
            metallicFactor=0.0,
            roughnessFactor=0.03,
            alphaMode="BLEND",
            doubleSided=False,
        )
        mesh = trimesh.Trimesh(
            vertices=np.asarray(verts_c, dtype=np.float64),
            faces=np.asarray(faces_c, dtype=np.int64),
            visual=TextureVisuals(uv=np.asarray(uvs_c, dtype=np.float64), material=mat),
            process=False,
        )
        mesh.metadata["anatomica_material"] = "cornea"
        parts.append((f"eye_cornea_{side_name}", mesh))
    return parts


def build_shirt_bust_meshes(
    verts_hi: np.ndarray,
    faces_hi: np.ndarray,
    skin_rgb: np.ndarray,
    schema: TraitSchema,
    age_years: float,
) -> List[Tuple[str, Any]]:
    """Step 3.5: Seamless shoulders + plain gray crew-neck cotton-jersey clinical t-shirt bust."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    tmp = trimesh.Trimesh(vertices=verts_hi, faces=faces_hi, process=False)
    single_rows = trimesh.grouping.group_rows(tmp.edges_sorted, require_count=1)
    if len(single_rows) == 0:
        return []
    b_edges = tmp.edges_sorted[single_rows]
    neck_edges = [e for e in b_edges if verts_hi[e[0], 1] < -0.5 and verts_hi[e[1], 1] < -0.5]
    if len(neck_edges) < 6:
        return []

    loop_ids = np.unique(np.asarray(neck_edges).ravel())
    loop_pts = verts_hi[loop_ids]
    neck_c = loop_pts.mean(axis=0)
    angles = np.arctan2(loop_pts[:, 2] - neck_c[2], loop_pts[:, 0] - neck_c[0])
    order = np.argsort(angles)
    ring0 = loop_pts[order]
    n_ring = len(ring0)

    is_male = schema.sex.value == "male"
    if schema.age.value == "infant" or age_years < 2.0:
        sh_w, sh_drop = 0.88, 0.42
    elif schema.age.value == "child" or age_years < 12.0:
        sh_w, sh_drop = 1.05, 0.50
    elif is_male:
        sh_w, sh_drop = 1.38, 0.62
    else:
        sh_w, sh_drop = 1.18, 0.56

    # Wrap the crew-neck collar directly around the neck base ABOVE FLAME's lateral clavicle flare
    # using per-angle FLAME boundary heights ring0[:, 1] so zero clavicle skin ever pokes out.
    base_rx = max(float(np.ptp(ring0[:, 0]) * 0.5), 0.25)
    base_rz = max(float(np.ptp(ring0[:, 2]) * 0.5), 0.22)
    base_y_per = ring0[:, 1]
    base_y = float(base_y_per.mean())
    cx, cz = float(neck_c[0]), float(neck_c[2])
    theta = np.arctan2(ring0[:, 2] - cz, ring0[:, 0] - cx)

    skin_rings = [ring0]
    r1 = ring0.copy()
    r1[:, 0] = cx + (ring0[:, 0] - cx) * 0.85
    r1[:, 1] -= 0.16
    r1[:, 2] = cz + (ring0[:, 2] - cz) * 0.85
    skin_rings.append(r1)

    neck_rx = base_rx * 0.58
    neck_rz = base_rz * 0.64
    collar_scoop = -0.045 * np.maximum(0.0, np.sin(theta)) ** 1.4
    ring_specs = [
        (neck_rx * 0.94, neck_rz * 0.94, +0.115, 1.0, 0.00, 0.0),
        (neck_rx * 1.02, neck_rz * 1.02, +0.145, 1.0, 0.05, 0.0),
        (base_rx * 0.90, base_rz * 0.92, +0.105, 0.70, 0.14, 0.35),
        (base_rx * 1.16, base_rz * 1.12, +0.065, 0.25, 0.28, 0.95),
        (max(base_rx * 1.44, sh_w * 0.80), base_rz * 1.16, -0.075, 0.05, 0.48, 0.40),
        (max(base_rx * 1.72, sh_w * 0.98), base_rz * 1.18, -0.245, 0.00, 0.72, 0.0),
        (max(base_rx * 1.78, sh_w * 1.04), base_rz * 1.16, -sh_drop, 0.00, 0.92, 0.0),
        (max(base_rx * 1.68, sh_w * 0.94), base_rz * 1.06, -sh_drop - 0.14, 0.00, 1.00, 0.0),
    ]

    shirt_rings = []
    shirt_uvs = []
    for rx_t, rz_t, dy, sc_w, v_coord, follow_rim in ring_specs:
        ring = np.zeros((n_ring, 3), dtype=np.float64)
        ring[:, 0] = cx + rx_t * np.cos(theta)
        ring[:, 2] = cz + rz_t * np.sin(theta)
        ref_y = (1.0 - follow_rim) * base_y + follow_rim * base_y_per
        shoulder_slope = -0.045 * (np.cos(theta) ** 2) * (1.0 - sc_w)
        ring[:, 1] = ref_y + dy + collar_scoop * sc_w + shoulder_slope
        shirt_rings.append(ring)
        for j in range(n_ring):
            shirt_uvs.append([3.0 * (j / n_ring), 2.0 * v_coord])

    def _loft_faces(n_rings_cnt: int, n_seg: int) -> np.ndarray:
        f_list = []
        for ri in range(n_rings_cnt - 1):
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                a = ri * n_seg + j
                b = ri * n_seg + jn
                c = (ri + 1) * n_seg + j
                d = (ri + 1) * n_seg + jn
                f_list.append([a, b, d])
                f_list.append([a, d, c])
        return np.asarray(f_list, dtype=np.int64)

    skin_v = np.vstack(skin_rings)
    skin_f = _loft_faces(len(skin_rings), n_ring)
    skin_bridge = trimesh.Trimesh(vertices=skin_v, faces=skin_f, process=False)
    bridge_col = np.clip(np.append(skin_rgb * 0.92, 255.0), 0, 255).astype(np.uint8)
    skin_bridge.visual.vertex_colors = np.tile(bridge_col, (len(skin_v), 1))
    skin_bridge.metadata["anatomica_material"] = "skin_neck"

    shirt_v = np.vstack(shirt_rings)
    shirt_f = _loft_faces(len(shirt_rings), n_ring)
    bot_start = (len(shirt_rings) - 1) * n_ring
    bot_center = shirt_rings[-1].mean(axis=0)
    bot_idx = len(shirt_v)
    shirt_v = np.vstack([shirt_v, bot_center[None, :]])
    shirt_uvs.append([0.5, 1.0])
    cap_f = [[bot_start + j, bot_idx, bot_start + ((j + 1) % n_ring)] for j in range(n_ring)]
    shirt_f = np.vstack([shirt_f, np.asarray(cap_f, dtype=np.int64)])

    cj = _load_cotton_jersey_maps(512)
    if cj is not None:
        shirt_mat = PBRMaterial(
            baseColorTexture=cj["diff"],
            normalTexture=cj["normal"],
            metallicRoughnessTexture=cj["mr"],
            occlusionTexture=cj["ao"],
            metallicFactor=0.0,
            roughnessFactor=1.0,
            doubleSided=True,
        )
    else:
        shirt_mat = PBRMaterial(
            baseColorFactor=[0.52, 0.54, 0.57, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.88,
            doubleSided=True,
        )

    shirt_mesh = trimesh.Trimesh(
        vertices=shirt_v,
        faces=shirt_f,
        visual=TextureVisuals(uv=np.asarray(shirt_uvs, dtype=np.float64), material=shirt_mat),
        process=False,
    )
    shirt_mesh.metadata["anatomica_material"] = "cloth"
    return [("neck_skin_bridge", skin_bridge), ("shirt_bust", shirt_mesh)]


def _make_clear_water_droplet(radius: float, scale_xyz: Tuple[float, float, float], pos: np.ndarray) -> Any:
    """Build a translucent clear water droplet mesh (Step 3.6 replacing opaque blue spheres)."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    drop = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    drop.apply_scale(list(scale_xyz))
    drop.apply_translation(pos)
    mat = PBRMaterial(
        baseColorFactor=[0.94, 0.97, 1.0, 0.34],
        metallicFactor=0.0,
        roughnessFactor=0.04,
        alphaMode="BLEND",
        doubleSided=False,
    )
    uv = np.zeros((len(drop.vertices), 2), dtype=np.float64)
    mesh = trimesh.Trimesh(
        vertices=drop.vertices,
        faces=drop.faces,
        visual=TextureVisuals(uv=uv, material=mat),
        process=False,
    )
    mesh.metadata["anatomica_material"] = "tear"
    return mesh


def build_wet_secretion_meshes(
    verts_hi: np.ndarray,
    masks_hi: Dict[str, np.ndarray],
    tints: Dict[str, float],
) -> List[Tuple[str, Any]]:
    """Step 3.6: Clear water droplets for epiphora, rhinorrhea, and diaphoresis."""
    parts: List[Tuple[str, Any]] = []
    face_idx = masks_hi.get("face", np.arange(len(verts_hi), dtype=np.int64))
    face_verts = verts_hi[face_idx]
    eyeball_l = masks_hi.get("left_eyeball", np.array([], dtype=np.int64))
    eyeball_r = masks_hi.get("right_eyeball", np.array([], dtype=np.int64))
    nose_idx = masks_hi.get("nose", np.array([], dtype=np.int64))
    fh_idx = masks_hi.get("forehead", np.array([], dtype=np.int64))

    for side_name, side_sign, eb_idx, tint_key in (
        ("left", 1.0, eyeball_l, "epiphora_left"),
        ("right", -1.0, eyeball_r, "epiphora_right"),
    ):
        ep_w = float(tints.get(tint_key, 0.0))
        if ep_w <= 0 or len(eb_idx) == 0:
            continue
        eb_c = verts_hi[eb_idx].mean(axis=0)
        offsets = [(-0.018 * side_sign, -0.095), (-0.010 * side_sign, -0.175)]
        for di, (dx, dy) in enumerate(offsets[: (2 if ep_w >= 0.5 else 1)]):
            tx, ty = eb_c[0] + dx, eb_c[1] + dy
            nearest = int(np.argmin((face_verts[:, 0] - tx) ** 2 + (face_verts[:, 1] - ty) ** 2))
            pos = face_verts[nearest] + np.array([0.0, 0.0, 0.008])
            drop = _make_clear_water_droplet(0.013 * (0.85 + 0.25 * ep_w), (0.76, 1.48, 0.72), pos)
            parts.append((f"epiphora_{side_name}_drop_{di}", drop))

    if float(tints.get("rhinorrhea_level", 0.0)) > 0 and len(nose_idx) > 0:
        nose_v = verts_hi[nose_idx]
        ny, nz = float(nose_v[:, 1].min()), float(nose_v[:, 2].max()) - 0.042
        for side_name, nx in (("left", 0.030), ("right", -0.030)):
            drop = _make_clear_water_droplet(0.014, (0.72, 1.42, 0.72), np.array([nx, ny - 0.010, nz]))
            parts.append((f"rhinorrhea_{side_name}", drop))

    diaph = float(tints.get("diaphoresis_level", 0.0))
    if diaph > 0 and len(fh_idx) > 0:
        fh_v = verts_hi[fh_idx]
        fh_y_mid = float(fh_v[:, 1].mean())
        fh_x_span = max(float(np.ptp(fh_v[:, 0]) * 0.5), 0.1)
        fh_y_span = max(float(np.ptp(fh_v[:, 1]) * 0.5), 0.1)
        targets = [(-0.42, 0.08), (-0.15, 0.34), (0.18, 0.22), (0.44, 0.02)]
        for idx, (tx, ty) in enumerate(targets[: (4 if diaph >= 0.6 else 2)]):
            px, py = tx * fh_x_span, fh_y_mid + ty * fh_y_span
            nearest = int(np.argmin((fh_v[:, 0] - px) ** 2 + (fh_v[:, 1] - py) ** 2))
            pos = fh_v[nearest] + np.array([0.0, 0.0, 0.007])
            bead = _make_clear_water_droplet(0.011, (0.85, 1.15, 0.65), pos)
            parts.append((f"sweat_{idx}", bead))

    return parts


def _get_eyelash_alpha_texture(color_rgb: Tuple[float, float, float]) -> Image.Image:
    """Procedural feathered eyelash-strand RGBA texture mapped to normalized lash UVs [0..1]."""
    key = f"lash_tex_v3::{color_rgb}"
    if key in _TEX_CACHE:
        return _TEX_CACHE[key]
    w, h = 256, 128
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    # Crisp fine lash strands (taper cleanly past alphaCutoff=0.45 so no solid block renders)
    strands = np.maximum(0.0, np.sin(u * 2.0 * np.pi * 34.0 + 0.35 * np.sin(v * 3.0))) ** 3.2
    strands2 = np.maximum(0.0, np.sin(u * 2.0 * np.pi * 53.0 + 1.4)) ** 3.4
    hair_mask = np.clip((0.70 * strands + 0.50 * strands2) * (1.0 - v * 0.90), 0.0, 1.0)
    root_band = np.exp(-((v / 0.055) ** 2)) * 0.85
    # Fade outer horizontal ends (u near 0 and 1) so inner/outer canthus tapers naturally
    horiz_taper = np.maximum(np.sin(u * np.pi), 0.0) ** 0.35
    alpha = np.clip(np.maximum(hair_mask * 0.95, root_band) * horiz_taper, 0.0, 1.0)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = int(color_rgb[0])
    rgba[..., 1] = int(color_rgb[1])
    rgba[..., 2] = int(color_rgb[2])
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgba, mode="RGBA")
    _TEX_CACHE[key] = im
    return im


def get_active_surface_attachments(
    schema: TraitSchema,
    age_years: float,
) -> Dict[str, SurfaceAttachment]:
    """Return the SurfaceAttachment objects corresponding to active sub-meshes for a case."""
    age_label = schema.age.value
    is_female = schema.sex.value == "female"
    is_infant = age_label == "infant" or age_years < 1.8
    is_geriatric = age_label == "geriatric" or age_years >= 65.0

    mapping: Dict[str, SurfaceAttachment] = {}
    for part_name, att_name in (
        ("eyelashes", "eyelashes"),
        ("eye_occlusion", "eye_occlusion"),
        ("lacrimal_meniscus", "lacrimal_meniscus"),
        ("teeth", "teeth"),
        ("gums_tongue", "gums_tongue"),
        ("eyebrow_cards", "eyebrow_female" if (is_female or is_infant) else "eyebrow_male"),
    ):
        att = load_attachment(att_name)
        if att is not None:
            mapping[part_name] = att

    if not is_infant:
        if is_female:
            hair_name = "hair_ponytail01" if (is_geriatric or age_label == "child") else "hair_long01"
        else:
            hair_name = "hair_short04" if (is_geriatric or age_label == "child") else "hair_short01"
        att_h = load_attachment(hair_name)
        if att_h is not None:
            mapping["hair_cards"] = att_h
    return mapping


def build_anatomical_attachments(
    verts_hi: np.ndarray,
    faces_hi: np.ndarray,
    masks_hi: Dict[str, np.ndarray],
    schema: TraitSchema,
    params: Dict[str, Any],
    age_years: float,
) -> List[Tuple[str, Any]]:
    """Evaluate all fitted MIT ICT-FaceKit + CC0 hair/eyebrow attachments onto deformed FLAME."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    tints = params["material_tints"]
    age_label = schema.age.value
    is_female = schema.sex.value == "female"
    is_infant = age_label == "infant" or age_years < 1.8
    is_geriatric = age_label == "geriatric" or age_years >= 65.0

    parts: List[Tuple[str, Any]] = []

    att_lashes = load_attachment("eyelashes")
    if att_lashes is not None:
        v_l = att_lashes.evaluate(verts_hi, faces_hi)
        lash_rgb = (56.0, 44.0, 38.0) if is_geriatric else ((50.0, 38.0, 30.0) if is_infant else (24.0, 18.0, 16.0))
        lash_tex = _get_eyelash_alpha_texture(lash_rgb)
        lash_uv = att_lashes.uv.copy() if att_lashes.uv is not None else np.zeros((len(v_l), 2))
        mat = PBRMaterial(
            baseColorTexture=lash_tex,
            metallicFactor=0.0,
            roughnessFactor=0.60,
            alphaMode="MASK",
            alphaCutoff=0.45,
            doubleSided=True,
        )
        m = trimesh.Trimesh(
            vertices=v_l, faces=att_lashes.faces,
            visual=TextureVisuals(uv=lash_uv, material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "eyelashes"
        parts.append(("eyelashes", m))

    att_occ = load_attachment("eye_occlusion")
    if att_occ is not None:
        v_o = att_occ.evaluate(verts_hi, faces_hi)
        mat = PBRMaterial(
            baseColorFactor=[0.08, 0.05, 0.05, 0.05],
            metallicFactor=0.0,
            roughnessFactor=0.95,
            alphaMode="BLEND",
            doubleSided=True,
        )
        m = trimesh.Trimesh(
            vertices=v_o, faces=att_occ.faces,
            visual=TextureVisuals(uv=att_occ.uv if att_occ.uv is not None else np.zeros((len(v_o), 2)), material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "eye_occlusion"
        parts.append(("eye_occlusion", m))

    att_lac = load_attachment("lacrimal_meniscus")
    if att_lac is not None:
        v_lac = att_lac.evaluate(verts_hi, faces_hi)
        ep_boost = max(float(tints.get("epiphora_left", 0.0)), float(tints.get("epiphora_right", 0.0)))
        mat = PBRMaterial(
            baseColorFactor=[0.95, 0.97, 1.0, min(0.28 + 0.22 * ep_boost, 0.55)],
            metallicFactor=0.0,
            roughnessFactor=0.04,
            alphaMode="BLEND",
            doubleSided=False,
        )
        m = trimesh.Trimesh(
            vertices=v_lac, faces=att_lac.faces,
            visual=TextureVisuals(uv=att_lac.uv if att_lac.uv is not None else np.zeros((len(v_lac), 2)), material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "tear"
        parts.append(("lacrimal_meniscus", m))

    att_teeth = load_attachment("teeth")
    if att_teeth is not None:
        v_t = att_teeth.evaluate(verts_hi, faces_hi)
        mat = PBRMaterial(baseColorFactor=[0.93, 0.90, 0.84, 1.0], metallicFactor=0.0, roughnessFactor=0.18)
        m = trimesh.Trimesh(
            vertices=v_t, faces=att_teeth.faces,
            visual=TextureVisuals(uv=att_teeth.uv if att_teeth.uv is not None else np.zeros((len(v_t), 2)), material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "teeth"
        parts.append(("teeth", m))

    att_gums = load_attachment("gums_tongue")
    if att_gums is not None:
        v_g = att_gums.evaluate(verts_hi, faces_hi)
        mat = PBRMaterial(baseColorFactor=[0.68, 0.34, 0.36, 1.0], metallicFactor=0.0, roughnessFactor=0.32)
        m = trimesh.Trimesh(
            vertices=v_g, faces=att_gums.faces,
            visual=TextureVisuals(uv=att_gums.uv if att_gums.uv is not None else np.zeros((len(v_g), 2)), material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "mucosa"
        parts.append(("gums_tongue", m))

    parts.extend(build_cornea_meshes(verts_hi, masks_hi))

    brow_name = "eyebrow_female" if (is_female or is_infant) else "eyebrow_male"
    att_brow = load_attachment(brow_name)
    if att_brow is not None:
        v_b = att_brow.evaluate(verts_hi, faces_hi)
        if is_infant:
            brow_tint = (128.0, 102.0, 86.0)
            brow_alpha_cut = 0.25
        elif is_geriatric:
            brow_tint = (142.0, 144.0, 150.0)
            brow_alpha_cut = 0.22
        else:
            brow_tint = (46.0, 34.0, 28.0) if is_female else (36.0, 27.0, 22.0)
            brow_alpha_cut = 0.20
        tex = _load_texture(att_brow.texture_name, tint_rgb=brow_tint) if att_brow.texture_name else None
        mat = PBRMaterial(
            baseColorTexture=tex,
            baseColorFactor=[1.0, 1.0, 1.0, 0.68 if is_infant else 0.92],
            metallicFactor=0.0,
            roughnessFactor=0.78,
            alphaMode="BLEND",
            doubleSided=True,
        )
        m = trimesh.Trimesh(
            vertices=v_b, faces=att_brow.faces,
            visual=TextureVisuals(uv=att_brow.uv, material=mat),
            process=False,
        )
        m.metadata["anatomica_material"] = "eyebrows"
        parts.append(("eyebrow_cards", m))

    if not is_infant:
        if is_female:
            hair_name = "hair_ponytail01" if (is_geriatric or age_label == "child") else "hair_long01"
        else:
            hair_name = "hair_short04" if (is_geriatric or age_label == "child") else "hair_short01"

        att_hair = load_attachment(hair_name)
        if att_hair is not None:
            v_h = att_hair.evaluate(verts_hi, faces_hi)
            if is_geriatric:
                hair_tint = (162.0, 165.0, 172.0)
            elif is_female:
                hair_tint = (54.0, 40.0, 32.0)
            else:
                hair_tint = (42.0, 31.0, 25.0)
            tex = _load_texture(att_hair.texture_name, tint_rgb=hair_tint) if att_hair.texture_name else None
            ntex = _load_texture(att_hair.normal_texture_name) if att_hair.normal_texture_name else None
            mat = PBRMaterial(
                baseColorTexture=tex,
                normalTexture=ntex.convert("RGB") if ntex is not None else None,
                metallicFactor=0.0,
                roughnessFactor=0.62,
                alphaMode="MASK",
                alphaCutoff=0.32,
                doubleSided=True,
            )
            m = trimesh.Trimesh(
                vertices=v_h, faces=att_hair.faces,
                visual=TextureVisuals(uv=att_hair.uv, material=mat),
                process=False,
            )
            m.metadata["anatomica_material"] = "hair"
            parts.append(("hair_cards", m))

    return parts
