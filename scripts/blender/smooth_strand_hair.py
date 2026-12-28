"""Headless Blender 5.3.1 pipeline: smooth, refit, and bind CC0 MakeHuman strand hair to ICT-FaceKit.

Processes 7 strand-textured CC0 hairstyles:
  - hair_long         <- long01
  - hair_bob          <- bob02 (parted outward so forehead/eyes remain clinically clear)
  - hair_ponytail     <- ponytail01
  - hair_short        <- short01
  - hair_curly        <- afro01 (Catmull-Clark L2 + Laplacian fairing to eliminate ridges)
  - hair_receding     <- short04 (Catmull-Clark L2 + fronto-temporal recession)
  - hair_infant_wispy <- short04 (snug, shortened, wispy alpha-feathered diffuse)

Writes:
  - assets/ict/attachments/hair_{style}.npz
  - assets/ict/attachments/textures/hair_{style}_{diffuse,normal,roughness}.png
  - assets/ict/skin/masks/hairline_{full,receding,infant}_face.png (2048x2048 L)
  - assets/ict/skin/masks/scalp_backhead.png (1024x1024 L)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/smooth_strand_hair.py
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
UV_LOOKUP_PATH = BASE_DIR / "assets" / "ict" / "skin" / "uv_pos_lookup.npz"
MH_HAIR_DIR = BASE_DIR / "assets" / "third_party" / "makehuman_cc0" / "system" / "hair"

OUT_ATT_DIR = BASE_DIR / "assets" / "ict" / "attachments"
OUT_TEX_DIR = OUT_ATT_DIR / "textures"
OUT_MASKS_DIR = BASE_DIR / "assets" / "ict" / "skin" / "masks"

TEX_SIZE = 1024
FACE_MASK_SIZE = 2048
BH_MASK_SIZE = 1024


# ---------------------------------------------------------------------------
# Pure-NumPy image helpers (no PIL/scipy required inside Blender Python)
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


def _convolve_1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    r = len(kernel) // 2
    if r == 0:
        return arr.astype(np.float32, copy=True)
    pad = ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r))
    if arr.ndim == 3:
        pad = pad + ((0, 0),)
    padded = np.pad(arr.astype(np.float32), pad, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    n = arr.shape[axis]
    for i, w in enumerate(kernel):
        if w != 0.0:
            if axis == 0:
                out += padded[i : i + n] * w
            else:
                out += padded[:, i : i + n] * w
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    s = float(sigma)
    if s <= 0.15:
        return arr.astype(np.float32, copy=True)
    if s > 8.0 and min(arr.shape[0], arr.shape[1]) >= 256 and arr.shape[0] % 2 == 0 and arr.shape[1] % 2 == 0:
        if arr.ndim == 2:
            down = 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
        else:
            down = 0.25 * (arr[0::2, 0::2, :] + arr[1::2, 0::2, :] + arr[0::2, 1::2, :] + arr[1::2, 1::2, :])
        up = np.repeat(np.repeat(_gaussian_blur(down, s * 0.5), 2, axis=0), 2, axis=1)
        k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        return _convolve_1d_axis(_convolve_1d_axis(up, k, axis=0), k, axis=1)
    k = _gaussian_kernel_1d(s)
    return _convolve_1d_axis(_convolve_1d_axis(arr, k, axis=0), k, axis=1)


def _load_rgba_resized(path: Path, size: int) -> np.ndarray:
    """Load PNG via Blender Image API into top-down float32 [0,1] (H, W, 4)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.scale(size, size)
        px = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape((size, size, 4))
        # Flip vertically so row 0 is top (matching standard PNG convention)
        return np.flipud(arr).copy()
    finally:
        bpy.data.images.remove(img)


def _save_png(path: Path, arr: np.ndarray, mode: str = "RGBA") -> None:
    """Save top-down float32 [0,1] array to PNG via Blender Image API."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr.shape[:2]
    data = np.flipud(np.clip(arr, 0.0, 1.0))
    if mode == "L":
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., 0] = data
        rgba[..., 1] = data
        rgba[..., 2] = data
        color_mode = "BW"
    elif mode == "RGB":
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = data[..., :3]
        color_mode = "RGB"
    else:
        rgba = data.astype(np.float32)
        color_mode = "RGBA"

    img = bpy.data.images.new(name=f"save_{path.stem}", width=w, height=h, alpha=(mode == "RGBA"))
    try:
        img.colorspace_settings.name = "Non-Color" if mode in ("L", "RGB") else "sRGB"
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        # Ensure sRGB/Non-Color PNG saves cleanly
        scene = bpy.context.scene
        prev_fmt = scene.render.image_settings.file_format
        prev_cm = scene.render.image_settings.color_mode
        prev_depth = scene.render.image_settings.color_depth
        prev_vt = scene.view_settings.view_transform
        prev_look = scene.view_settings.look
        try:
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = color_mode
            scene.render.image_settings.color_depth = "8"
            scene.view_settings.view_transform = "Raw"
            scene.view_settings.look = "None"
            img.save_render(str(path), scene=scene)
        finally:
            scene.render.image_settings.file_format = prev_fmt
            scene.render.image_settings.color_mode = prev_cm
            scene.render.image_settings.color_depth = prev_depth
            scene.view_settings.view_transform = prev_vt
            scene.view_settings.look = prev_look
    finally:
        bpy.data.images.remove(img)


def _generate_strand_textures(
    src_tex_path: Path,
    out_prefix: Path,
    *,
    is_infant_wispy: bool = False,
    is_curly: bool = False,
    size: int = TEX_SIZE,
) -> None:
    """Create normalized neutral strand diffuse RGBA, Sobel normal RGB, and roughness L maps."""
    rgba = _load_rgba_resized(src_tex_path, size)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]

    # Strand luminance normalized around ~0.55 on visible texels so runtime tinting spans black -> silver
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    vis = alpha > 0.12
    if np.any(vis):
        p50 = float(np.percentile(luma[vis], 50))
        p95 = float(np.percentile(luma[vis], 95))
        span = max(p95 - p50, 0.08)
        # Preserve rich strand-to-strand variation without crushing darks or clipping highlights
        luma_norm = np.clip(0.56 + (luma - p50) * (0.34 / span), 0.18, 0.96)
    else:
        luma_norm = np.full((size, size), 0.55, dtype=np.float32)

    # Subtle micro-strand directional boost (high-pass detail along fibers)
    hp = luma - _gaussian_blur(luma, 3.0)
    luma_detail = np.clip(luma_norm + hp * 1.45, 0.14, 0.98)

    # Very subtle root-depth warmth/contrast preserved in neutral RGB
    neutral_rgb = np.stack([luma_detail, luma_detail, luma_detail], axis=-1)

    if is_infant_wispy:
        # Ultra-soft wispy translucent newborn hair alpha hugging the scalp (no harsh slick stripes)
        rng = np.random.default_rng(42)
        u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
        wisp_n = _gaussian_blur(rng.standard_normal((size, size)).astype(np.float32), 9.0)
        strand_wave = 0.5 + 0.5 * np.sin(u * 2.0 * np.pi * 28.0 + 2.2 * wisp_n)
        alpha_out = np.clip((alpha ** 1.7) * (0.14 + 0.18 * strand_wave), 0.0, 0.22)
    elif is_curly:
        # Fill tiny horizontal UV strip border seams so afro curls look lush and seamless
        alpha_fill = _gaussian_blur(alpha, 2.2)
        alpha_out = np.clip(np.maximum(alpha, np.where(alpha_fill > 0.22, 0.92, alpha_fill * 2.2)), 0.0, 1.0)
        luma_detail = np.clip(0.32 + 0.68 * luma_detail, 0.26, 0.94)
        neutral_rgb = np.stack([luma_detail, luma_detail, luma_detail], axis=-1)
    else:
        # Preserve crisp feathered strand tips while keeping dense scalp crown coverage
        alpha_out = np.clip(alpha, 0.0, 1.0)

    # Tangent-space Sobel normal map (OpenGL +Y up)
    height = _gaussian_blur(luma_detail * np.clip(alpha_out * 1.8, 0.15, 1.0), 0.8 if not is_curly else 1.2)
    gx = np.zeros_like(height)
    gy = np.zeros_like(height)
    gx[:, 1:-1] = (height[:, 2:] - height[:, :-2]) * 0.5
    gy[1:-1, :] = (height[2:, :] - height[:-2, :]) * 0.5
    n_gain = 14.0 if is_curly else 11.5
    nx = -gx * n_gain
    ny = gy * n_gain  # flip Y for OpenGL tangent normal
    nz = np.ones_like(height)
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal_rgb = np.stack([nx / n_len * 0.5 + 0.5, ny / n_len * 0.5 + 0.5, nz / n_len * 0.5 + 0.5], axis=-1)

    # Roughness: slightly glossier along raised bright strand ridges, matte in dark recesses
    if is_curly:
        rough = np.clip(0.76 - 0.18 * (luma_detail - 0.5), 0.58, 0.90)
    elif is_infant_wispy:
        rough = np.clip(0.56 - 0.14 * (luma_detail - 0.5), 0.42, 0.72)
    else:
        rough = np.clip(0.52 - 0.18 * (luma_detail - 0.5), 0.34, 0.74)

    diff_rgba = np.concatenate([neutral_rgb, alpha_out[..., None]], axis=-1)
    _save_png(out_prefix.with_name(f"{out_prefix.name}_diffuse.png"), diff_rgba, mode="RGBA")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_normal.png"), normal_rgb, mode="RGB")
    _save_png(out_prefix.with_name(f"{out_prefix.name}_roughness.png"), rough, mode="L")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _load_ict_data() -> Dict[str, np.ndarray]:
    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float64)
        f_orig = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        bh_orig = np.asarray(d["sub_M_BackHead_orig_v"], dtype=np.int32)
        bh_faces = np.asarray(d["sub_M_BackHead_faces"], dtype=np.int32)
        bh_uv = np.asarray(d["sub_M_BackHead_uv"], dtype=np.float32)
        bh_comp = np.asarray(d["sub_M_BackHead_comp_id"], dtype=np.int8)

    bh_outer_f_mask = np.all(bh_comp[bh_faces] == 0, axis=1)
    face_tris = f_orig[f_faces].astype(np.int32)
    bh_outer_tris = bh_orig[bh_faces[bh_outer_f_mask]].astype(np.int32)
    all_outer_tris = np.concatenate([face_tris, bh_outer_tris], axis=0)

    # Rigid cranium binding triangles: M_BackHead outer scalp (y > -3.5) + M_Face upper forehead/temples (y > 6.5)
    bh_tri_y = v_neutral[bh_outer_tris, 1].mean(axis=1)
    f_tri_y = v_neutral[face_tris, 1].mean(axis=1)
    cranium_tris = np.concatenate(
        [
            bh_outer_tris[bh_tri_y > -3.5],
            face_tris[f_tri_y > 6.5],
        ],
        axis=0,
    ).astype(np.int32)

    return {
        "v_neutral": v_neutral,
        "all_outer_tris": all_outer_tris,
        "cranium_tris": cranium_tris,
        "face_tris": face_tris,
        "bh_orig": bh_orig,
        "bh_faces": bh_faces,
        "bh_uv": bh_uv,
        "bh_comp": bh_comp,
    }


def _build_bvh(verts: np.ndarray, tris: np.ndarray) -> BVHTree:
    pts = [tuple(float(c) for c in row) for row in verts]
    polys = [tuple(int(i) for i in row) for row in tris]
    return BVHTree.FromPolygons(pts, polys, all_triangles=True)


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float64)
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return np.where(norms > 1e-9, vn / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0]))


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, np.array([1.0, 0.0, 0.0])
    bp = p - b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0])
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1e-12)
        return a + v * ab, np.array([1.0 - v, v, 0.0])
    cp = p - c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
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
    return (1.0 - v - w) * a + v * b + w * c, np.array([1.0 - v - w, v, w])


def _bind_to_canonical_triangles(
    points: np.ndarray,
    v_neutral: np.ndarray,
    cand_tris: np.ndarray,
    cand_bvh: BVHTree,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bind points to canonical ICT triangle vertex triples via exact BVH + Ericson barycentrics."""
    n = len(points)
    tri_verts = np.empty((n, 3), dtype=np.int32)
    bary = np.empty((n, 3), dtype=np.float32)
    local_offset = np.empty((n, 3), dtype=np.float32)
    ref_edge_len = np.empty(n, dtype=np.float32)

    for i in range(n):
        p = points[i]
        loc, _, fi, _ = cand_bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
        if fi is None:
            fi = 0
        tv = cand_tris[int(fi)]
        a, b, c = v_neutral[tv[0]], v_neutral[tv[1]], v_neutral[tv[2]]
        q, bw = _closest_point_on_triangle(p, a, b, c)
        e1 = b - a
        e2 = c - a
        el = max(float(np.linalg.norm(e1)), 1e-9)
        T = e1 / el
        n_raw = np.cross(e1, e2)
        N = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
        B = np.cross(N, T)
        diff = p - q

        tri_verts[i] = tv
        bary[i] = bw.astype(np.float32)
        local_offset[i] = (float(np.dot(diff, T)), float(np.dot(diff, B)), float(np.dot(diff, N)))
        ref_edge_len[i] = np.float32(el)

    return tri_verts, bary, local_offset, ref_edge_len


def _evaluate_binding(
    tri_verts: np.ndarray,
    bary: np.ndarray,
    local_offset: np.ndarray,
    ref_edge_len: np.ndarray,
    verts: np.ndarray,
) -> np.ndarray:
    v0 = verts[tri_verts[:, 0]]
    v1 = verts[tri_verts[:, 1]]
    v2 = verts[tri_verts[:, 2]]
    base = bary[:, 0:1] * v0 + bary[:, 1:2] * v1 + bary[:, 2:3] * v2
    e1 = v1 - v0
    e2 = v2 - v0
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    T = e1 / np.maximum(e1_len, 1e-9)
    n_raw = np.cross(e1, e2)
    N = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
    B = np.cross(N, T)
    scale_ratio = np.clip(e1_len[:, 0] / np.maximum(ref_edge_len, 1e-9), 0.70, 1.35)[:, None]
    offset = (local_offset[:, 0:1] * T + local_offset[:, 1:2] * B + local_offset[:, 2:3] * N) * scale_ratio
    return base + offset


def _import_obj_clean(obj_path: Path) -> bpy.types.Object:
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
    objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    if not objs:
        raise RuntimeError(f"Failed to import mesh from {obj_path}")
    if len(objs) > 1:
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def _extract_triangulated_mesh_with_uv(obj: bpy.types.Object) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (verts, faces, uv) in canonical UV-split vertex space so UV seams stay crisp."""
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        uv_layer = bm.loops.layers.uv.active
        # Deduplicate (vertex_index, quantized_uv) pairs
        v_map: Dict[Tuple[int, int, int], int] = {}
        verts_out: List[List[float]] = []
        uvs_out: List[List[float]] = []
        faces_out: List[List[int]] = []

        for f in bm.faces:
            tri_idx = []
            for loop in f.loops:
                vi = loop.vert.index
                if uv_layer is not None:
                    u, v = float(loop[uv_layer].uv.x), float(loop[uv_layer].uv.y)
                else:
                    u, v = 0.0, 0.0
                key = (vi, int(round(u * 100000)), int(round(v * 100000)))
                idx = v_map.get(key)
                if idx is None:
                    idx = len(verts_out)
                    v_map[key] = idx
                    co = loop.vert.co
                    verts_out.append([float(co.x), float(co.y), float(co.z)])
                    uvs_out.append([u, v])
                tri_idx.append(idx)
            faces_out.append(tri_idx)
        return (
            np.asarray(verts_out, dtype=np.float64),
            np.asarray(faces_out, dtype=np.int32),
            np.asarray(uvs_out, dtype=np.float32),
        )
    finally:
        bm.free()


def _anti_clipping_clearance(
    verts: np.ndarray,
    skin_verts: np.ndarray,
    skin_tris: np.ndarray,
    skin_normals: np.ndarray,
    skin_bvh: BVHTree,
    *,
    min_clearance_cm: float = 0.22,
    head_center: Tuple[float, float, float] = (0.0, 5.2, 0.8),
) -> np.ndarray:
    """Push any vertex closer than min_clearance_cm to ICT outer skin smoothly outward."""
    out = verts.copy()
    hc = np.asarray(head_center, dtype=np.float64)
    for i in range(len(out)):
        p = out[i]
        loc, fn, fi, dist = skin_bvh.find_nearest(Vector((float(p[0]), float(p[1]), float(p[2]))))
        if loc is None or fi is None:
            continue
        if dist > 1.9:
            continue
        # Signed distance relative to outer skin triangle normal
        tv = skin_tris[int(fi)]
        n_avg = skin_normals[tv].mean(axis=0)
        n_len = float(np.linalg.norm(n_avg))
        if n_len < 1e-8:
            n_avg = np.array([float(fn.x), float(fn.y), float(fn.z)])
        else:
            n_avg /= n_len
        q = np.array([float(loc.x), float(loc.y), float(loc.z)])
        rel = p - q
        signed_d = float(np.dot(rel, n_avg))
        if signed_d < min_clearance_cm:
            rad_dir = p - hc
            r_len = float(np.linalg.norm(rad_dir))
            if r_len > 1e-6:
                rad_dir /= r_len
                push_dir = 0.65 * n_avg + 0.35 * rad_dir
                push_dir /= max(float(np.linalg.norm(push_dir)), 1e-9)
            else:
                push_dir = n_avg
            out[i] = p + push_dir * (min_clearance_cm - signed_d)
    return out


# ---------------------------------------------------------------------------
# UV hairline & scalp mask generation
# ---------------------------------------------------------------------------


def _rasterize_backhead_scalp_mask(ict: Dict[str, np.ndarray], size: int = BH_MASK_SIZE) -> np.ndarray:
    """Rasterize smooth scalp coverage mask on 1K M_BackHead outer skin (y > -2.5 cm, behind ears)."""
    v = ict["v_neutral"]
    bh_orig = ict["bh_orig"]
    bh_faces = ict["bh_faces"]
    bh_uv = ict["bh_uv"]
    bh_comp = ict["bh_comp"]

    mask = np.zeros((size, size), dtype=np.float32)
    outer_f = bh_faces[np.all(bh_comp[bh_faces] == 0, axis=1)]
    px = bh_uv[:, 0] * (size - 1)
    py = (1.0 - bh_uv[:, 1]) * (size - 1)

    for tri in outer_f:
        pts3 = v[bh_orig[tri]]
        # Vertex scalp weight: smoothly cover back/top cranium above nape (y > -2.5 cm) and behind cheeks
        y_m = pts3[:, 1]
        z_m = pts3[:, 2]
        x_m = np.abs(pts3[:, 0])
        wy = np.clip((y_m - (-2.8)) / 3.8, 0.0, 1.0)
        # Keep ears skin-colored (ears protrude |x| > 7.6 and y in [-0.5, 5.2], z in [-3.5, 2.5])
        ear_suppress = (
            np.clip((x_m - 7.3) / 1.4, 0.0, 1.0)
            * np.clip((5.2 - y_m) / 1.6, 0.0, 1.0)
            * np.clip((y_m - (-1.2)) / 1.4, 0.0, 1.0)
            * np.clip((z_m - (-3.8)) / 1.8, 0.0, 1.0)
        )
        wv = float(np.mean(wy * (1.0 - 0.90 * ear_suppress)))
        if wv <= 0.01:
            continue

        x0, x1 = max(0, int(np.floor(px[tri].min()))), min(size - 1, int(np.ceil(px[tri].max())))
        y0, y1 = max(0, int(np.floor(py[tri].min()))), min(size - 1, int(np.ceil(py[tri].max())))
        if x1 < x0 or y1 < y0:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float32)
        ax, ay = px[tri[0]], py[tri[0]]
        bx, by = px[tri[1]], py[tri[1]]
        cx, cy = px[tri[2]], py[tri[2]]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        l1 = ((by - cy) * (xx - cx) + (cx - bx) * (yy - cy)) / denom
        l2 = ((cy - ay) * (xx - cx) + (ax - cx) * (yy - cy)) / denom
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
        sub = mask[y0 : y1 + 1, x0 : x1 + 1]
        sub[inside] = np.maximum(sub[inside], wv)

    # Smooth feather + bleed across gutters
    return np.clip(_gaussian_blur(mask, 8.0), 0.0, 1.0)


def _generate_face_hairline_masks(size: int = FACE_MASK_SIZE) -> None:
    """Create organic 2D wispy baby-hair hairline transition masks on 2K M_Face UV (no periodic comb stripes)."""
    with np.load(UV_LOOKUP_PATH, allow_pickle=False) as d:
        xyz_lo = np.asarray(d["xyz"], dtype=np.float32)
        valid_lo = np.asarray(d["skin_valid"], dtype=np.float32)

    if xyz_lo.shape[0] != size:
        xyz = np.repeat(np.repeat(xyz_lo, 2, axis=0), 2, axis=1)
        valid = np.repeat(np.repeat(valid_lo, 2, axis=0), 2, axis=1)
    else:
        xyz = xyz_lo
        valid = valid_lo

    x = xyz[..., 0]
    y = xyz[..., 1]
    z = xyz[..., 2]
    abs_x = np.abs(x)

    # Multi-octave 2D organic noise (eliminates 1D periodic vertical barcode stripes!)
    rng = np.random.default_rng(202612)
    n_coarse = _gaussian_blur(rng.standard_normal((size // 8, size // 8)).astype(np.float32), 2.5)
    n_coarse = np.repeat(np.repeat(n_coarse, 8, axis=0), 8, axis=1)
    n_med = _gaussian_blur(rng.standard_normal((size // 4, size // 4)).astype(np.float32), 1.8)
    n_med = np.repeat(np.repeat(n_med, 4, axis=0), 4, axis=1)
    n_fine = _gaussian_blur(rng.standard_normal((size // 2, size // 2)).astype(np.float32), 1.2)
    n_fine = np.repeat(np.repeat(n_fine, 2, axis=0), 2, axis=1)
    n_coarse = _gaussian_blur(n_coarse, 4.0)
    n_med = _gaussian_blur(n_med, 2.5)
    n_fine = _gaussian_blur(n_fine, 1.5)
    wisp_2d = (0.55 * n_coarse + 0.30 * n_med + 0.15 * n_fine).astype(np.float32)
    wisp_std = max(float(wisp_2d.std()), 1e-4)
    wisp_cm = np.clip(wisp_2d / wisp_std, -2.5, 2.5) * 0.24

    # Keep strictly clear of cheeks & brow zone (cheek_ref sits at Y < 3.0)
    upper_guard = np.clip((y - 4.0) / 1.5, 0.0, 1.0)

    # 1. Full hairline: soft organic arc starting ~Y=9.8 at center dipping to temples Y=8.0
    full_y_edge = 9.75 - 0.042 * (abs_x ** 2) + wisp_cm
    full_fh = np.clip((y - full_y_edge) / 1.55, 0.0, 1.0)
    side_temple = (
        np.clip((abs_x - 6.9 + wisp_cm * 0.4) / 1.2, 0.0, 1.0)
        * np.clip((y - 4.8) / 2.2, 0.0, 1.0)
        * np.clip((5.8 - z) / 2.5, 0.0, 1.0)
    )
    not_ear = 1.0 - np.clip((abs_x - 7.5) / 0.8, 0.0, 1.0) * np.clip((5.8 - y) / 1.4, 0.0, 1.0)
    m_full = np.maximum(full_fh, side_temple * 0.82) * upper_guard * not_ear * valid
    m_full = np.clip(_gaussian_blur(m_full, 7.0), 0.0, 1.0)

    # 2. Receding hairline: fronto-temporal M-shaped recession keeping temples bare
    temple_recess = 1.65 * np.exp(-(((abs_x - 4.2) / 1.65) ** 2))
    rec_y_edge = 10.65 + temple_recess - 0.025 * (abs_x ** 2) + wisp_cm * 1.15
    rec_fh = np.clip((y - rec_y_edge) / 1.75, 0.0, 1.0)
    m_rec = np.maximum(rec_fh, side_temple * 0.65) * upper_guard * not_ear * valid
    m_rec = np.clip(_gaussian_blur(m_rec, 8.0), 0.0, 1.0)

    # 3. Infant wispy hairline: ultra-soft downy transition high on crown
    inf_y_edge = 10.35 - 0.030 * (abs_x ** 2) + wisp_cm * 1.35
    inf_fh = np.clip((y - inf_y_edge) / 2.4, 0.0, 1.0) * 0.30
    m_inf = inf_fh * upper_guard * not_ear * valid
    m_inf = np.clip(_gaussian_blur(m_inf, 10.0), 0.0, 1.0)

    _save_png(OUT_MASKS_DIR / "hairline_full_face.png", m_full, mode="L")
    _save_png(OUT_MASKS_DIR / "hairline_receding_face.png", m_rec, mode="L")
    _save_png(OUT_MASKS_DIR / "hairline_infant_face.png", m_inf, mode="L")
    print(f"  saved hairline masks (max full={m_full.max():.2f}, rec={m_rec.max():.2f}, inf={m_inf.max():.2f})")


# ---------------------------------------------------------------------------
# Main hair fitting & smoothing routine
# ---------------------------------------------------------------------------


def _clear_blender_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _process_hair_style(
    style_name: str,
    folder: str,
    obj_name: str,
    tex_name: str,
    ict: Dict[str, np.ndarray],
    skin_bvh: BVHTree,
    skin_normals: np.ndarray,
    cranium_bvh: BVHTree,
    *,
    subsurf_levels: int = 1,
    lap_iters: int = 4,
    lap_lambda: float = 0.38,
    crown_lift_cm: float = 0.42,
    z_shift_cm: float = 0.12,
    width_mult: float = 1.06,
    min_clearance_cm: float = 0.24,
    part_bangs: bool = False,
    trim_bob_y_cm: Optional[float] = None,
    recede_temples: bool = False,
    infant_wispy: bool = False,
    is_curly: bool = False,
) -> None:
    t0 = time.perf_counter()
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    cranium_tris = ict["cranium_tris"]

    # ICT cranial measurements (outer skin Y > 4.0 cm)
    bh_outer_v = np.unique(ict["bh_orig"][ict["bh_faces"][np.all(ict["bh_comp"][ict["bh_faces"]] == 0, axis=1)]])
    scalp_pts = v_neutral[bh_outer_v[v_neutral[bh_outer_v, 1] > 4.0]]
    ict_crown_y = float(scalp_pts[:, 1].max())
    ict_scalp_w = float(np.percentile(scalp_pts[:, 0], 99) - np.percentile(scalp_pts[:, 0], 1))
    ict_scalp_z_min = float(np.percentile(scalp_pts[:, 2], 1))
    fh_top_pts = v_neutral[ict["face_tris"].ravel()]
    fh_top_pts = fh_top_pts[(fh_top_pts[:, 1] > 9.0) & (np.abs(fh_top_pts[:, 0]) < 3.5)]
    ict_fh_top_z = float(np.percentile(fh_top_pts[:, 2], 98))

    _clear_blender_scene()
    obj_path = MH_HAIR_DIR / folder / obj_name
    obj = _import_obj_clean(obj_path)

    # Apply Catmull-Clark subdivision + Laplacian fairing inside Blender 5.3
    if subsurf_levels > 0:
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.subdivision_type = "CATMULL_CLARK"
        sub.levels = subsurf_levels
        sub.render_levels = subsurf_levels
        sub.uv_smooth = "PRESERVE_BOUNDARIES"
        sub.boundary_smooth = "PRESERVE_CORNERS"
        bpy.ops.object.modifier_apply(modifier=sub.name)

    if lap_iters > 0:
        # Use Blender's unconditional-stable SMOOTH modifier (never explodes open non-manifold hair cards)
        sm = obj.modifiers.new(name="SmoothFair", type="SMOOTH")
        sm.factor = float(min(max(lap_lambda, 0.15), 0.55))
        sm.iterations = int(lap_iters)
        bpy.ops.object.modifier_apply(modifier=sm.name)

    # Smooth shading on normals
    bpy.ops.object.shade_smooth()

    v_raw, f_raw, uv_raw = _extract_triangulated_mesh_with_uv(obj)

    # Verify hair top is along +Y and front bangs face +Z (check cap centroid vs hanging strands)
    y_max_raw = float(v_raw[:, 1].max())
    cap_mask = v_raw[:, 1] > (y_max_raw - 1.25)
    cap_pts = v_raw[cap_mask]
    cap_w = max(float(np.percentile(cap_pts[:, 0], 98) - np.percentile(cap_pts[:, 0], 2)), 1e-4)
    s_h = (ict_scalp_w * width_mult) / cap_w

    # Preserve exact X=0 symmetry
    v_fit = v_raw * s_h

    # Align crown height & cranial Z midpoint onto ICT cranium
    v_fit[:, 1] += (ict_crown_y + crown_lift_cm) - float(v_fit[:, 1].max())
    cap_z_min = float(np.percentile(v_fit[cap_mask, 2], 2))
    cap_z_max = float(np.percentile(v_fit[cap_mask, 2], 98))
    target_z_mid = 0.5 * (ict_scalp_z_min + ict_fh_top_z) + z_shift_cm
    v_fit[:, 2] += target_z_mid - 0.5 * (cap_z_min + cap_z_max)

    # Guard against any hair smoothing blow-up
    if float(np.ptp(v_fit[:, 0])) > 34.0 or float(np.ptp(v_fit[:, 2])) > 36.0:
        raise RuntimeError(
            f"{style_name} bounds out of anatomical range: "
            f"X_ptp={np.ptp(v_fit[:,0]):.2f} Z_ptp={np.ptp(v_fit[:,2]):.2f}"
        )

    # Optional style-specific sculpting on ICT coordinates
    if part_bangs:
        # Cleanly open an organic oval face frame on bob02 (exposing eyes, brows & cheeks smoothly)
        tri_c = v_fit[f_raw].mean(axis=1)
        # Oval centered on the eyes/nose bridge: wider across cheekbones, gently rounded at forehead
        ov_x = tri_c[:, 0] / 5.75
        ov_y = (tri_c[:, 1] - 4.1) / 6.35
        in_oval = (ov_x * ov_x + ov_y * ov_y) < 1.0
        keep_f = ~((tri_c[:, 2] > 4.6) & in_oval)
        # Smoothly flare border vertices near the cut rim slightly outward for soft natural volume
        f_raw = f_raw[keep_f]
        used_v, inv = np.unique(f_raw.ravel(), return_inverse=True)
        v_fit = v_fit[used_v]
        uv_raw = uv_raw[used_v]
        f_raw = inv.reshape(-1, 3).astype(np.int32)
        # Soft lateral tuck of temple strands so hair sweeps gently behind cheekbones
        near_face = (v_fit[:, 2] > 4.0) & (v_fit[:, 1] > 0.0) & (v_fit[:, 1] < 10.5) & (np.abs(v_fit[:, 0]) < 7.2)
        if np.any(near_face):
            px = v_fit[near_face, 0]
            pw = np.clip((v_fit[near_face, 2] - 4.0) / 4.5, 0.0, 1.0) * np.clip((7.2 - np.abs(px)) / 3.0, 0.0, 1.0)
            v_fit[near_face, 0] = px + np.sign(px) * pw * 0.75

    if trim_bob_y_cm is not None:
        # Smoothly reshape long01 into a sleek chin-length bob with gentle inward curl
        # (preserves 100% of smooth UV-feathered tips and open face, zero sawtooth cut edges)
        y_hinge = -1.5
        span = max(y_hinge - float(trim_bob_y_cm), 1.0)
        below = v_fit[:, 1] < y_hinge
        if np.any(below):
            dy = y_hinge - v_fit[below, 1]
            y_new = y_hinge - span * np.tanh(dy / 14.0)
            t_hem = np.clip((y_hinge - y_new) / span, 0.0, 1.0)
            v_fit[below, 1] = y_new
            v_fit[below, 0] *= 1.0 - 0.08 * t_hem
            v_fit[below, 2] += 0.55 * t_hem

    if recede_temples:
        # Mature fronto-temporal recession pushback onto scalp/temples
        rec_zone = (np.abs(v_fit[:, 0]) > 2.6) & (v_fit[:, 2] > 4.2) & (v_fit[:, 1] > 6.8)
        if np.any(rec_zone):
            p_x = np.abs(v_fit[rec_zone, 0])
            p_y = v_fit[rec_zone, 1]
            p_z = v_fit[rec_zone, 2]
            tw = (
                np.clip((p_x - 2.6) / 2.2, 0.0, 1.0)
                * np.clip((p_z - 4.2) / 3.5, 0.0, 1.0)
                * np.clip((12.5 - p_y) / 3.0, 0.0, 1.0)
            )
            v_fit[rec_zone, 2] = p_z - tw * 2.65
            v_fit[rec_zone, 1] = p_y + tw * 0.65

    if infant_wispy:
        # Trim lower nape/side fullness gently inward so it reads as delicate short newborn hair
        low_side = v_fit[:, 1] < 6.0
        if np.any(low_side):
            w_l = np.clip((6.0 - v_fit[low_side, 1]) / 4.0, 0.0, 1.0)
            v_fit[low_side, 1] += w_l * 1.15
        # Soft snug pull directly onto the infant cranium (no floating shower cap silhouette)
        crown_c = np.array([0.0, 6.2, 0.6])
        v_fit = crown_c + (v_fit - crown_c) * np.array([0.93, 0.93, 0.94])

    # Drop tiny disconnected stray floating hair card islands (< 18 faces) that create ear/neck shards
    adj: List[List[int]] = [[] for _ in range(len(f_raw))]
    v_to_f: Dict[Tuple[int, int, int], List[int]] = {}
    for fi_idx, tri in enumerate(f_raw):
        for vi in tri:
            co = v_fit[int(vi)]
            vk = (int(round(co[0] * 1000)), int(round(co[1] * 1000)), int(round(co[2] * 1000)))
            v_to_f.setdefault(vk, []).append(fi_idx)
    parent = list(range(len(f_raw)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for flist in v_to_f.values():
        if len(flist) > 1:
            r0 = _find(flist[0])
            for fi_other in flist[1:]:
                r1 = _find(fi_other)
                if r0 != r1:
                    parent[r1] = r0
    comp_sizes: Dict[int, int] = {}
    for fi_idx in range(len(f_raw)):
        r = _find(fi_idx)
        comp_sizes[r] = comp_sizes.get(r, 0) + 1
    keep_comp = np.array([comp_sizes[_find(fi_idx)] >= 18 for fi_idx in range(len(f_raw))], dtype=bool)
    if np.any(~keep_comp) and int(keep_comp.sum()) > 100:
        f_raw = f_raw[keep_comp]
        used_v, inv = np.unique(f_raw.ravel(), return_inverse=True)
        v_fit = v_fit[used_v]
        uv_raw = uv_raw[used_v]
        f_raw = inv.reshape(-1, 3).astype(np.int32)

    if style_name == "hair_short":
        # Tighten lateral ear-side strands slightly inward so no shards hang off ears
        ear_side = (np.abs(v_fit[:, 0]) > 7.8) & (v_fit[:, 1] < 6.5)
        if np.any(ear_side):
            ew = np.clip((np.abs(v_fit[ear_side, 0]) - 7.8) / 2.2, 0.0, 1.0) * np.clip((6.5 - v_fit[ear_side, 1]) / 3.0, 0.0, 1.0)
            v_fit[ear_side, 0] -= np.sign(v_fit[ear_side, 0]) * ew * 0.65

    # Anti-clipping clearance pass against full ICT outer skin
    v_fit = _anti_clipping_clearance(
        v_fit,
        v_neutral,
        all_outer_tris,
        skin_normals,
        skin_bvh,
        min_clearance_cm=min_clearance_cm,
    )

    # Bind strictly to rigid cranium triangles (0.0 cm movement under jaw/smile/brow/blink morphs)
    tri_verts, bary, local_offset, ref_edge_len = _bind_to_canonical_triangles(
        v_fit, v_neutral, cranium_tris, cranium_bvh
    )
    recon = _evaluate_binding(tri_verts, bary, local_offset, ref_edge_len, v_neutral)
    max_err = float(np.max(np.linalg.norm(recon - v_fit, axis=1)))
    if max_err > 1e-4:
        raise RuntimeError(f"{style_name} binding error too high: {max_err:.6e} cm")

    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_ATT_DIR / f"{style_name}.npz",
        name=np.array(style_name),
        part_type=np.array("hair"),
        tri_verts=tri_verts,
        bary=bary,
        local_offset=local_offset,
        ref_edge_len=ref_edge_len,
        faces=f_raw.astype(np.int32),
        uv=uv_raw.astype(np.float32),
        diffuse_tex=np.array(f"{style_name}_diffuse.png"),
        normal_tex=np.array(f"{style_name}_normal.png"),
        roughness_tex=np.array(f"{style_name}_roughness.png"),
        is_wispy=np.array(bool(infant_wispy)),
    )

    # Build neutral tintable strand PBR textures
    _generate_strand_textures(
        MH_HAIR_DIR / folder / tex_name,
        OUT_TEX_DIR / style_name,
        is_infant_wispy=infant_wispy,
        is_curly=is_curly,
        size=TEX_SIZE,
    )

    dt = time.perf_counter() - t0
    print(
        f"  [{style_name:18s}] V={len(v_fit):5d} F={len(f_raw):5d} "
        f"err={max_err:.2e}cm  bounds Y=[{v_fit[:,1].min():.2f},{v_fit[:,1].max():.2f}] "
        f"Z=[{v_fit[:,2].min():.2f},{v_fit[:,2].max():.2f}]  ({dt:.1f}s)"
    )


def main() -> None:
    t_start = time.perf_counter()
    print("=== Blender 5.3 Smoothed Strand-Textured Hair Pipeline ===")
    OUT_ATT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASKS_DIR.mkdir(parents=True, exist_ok=True)

    ict = _load_ict_data()
    v_neutral = ict["v_neutral"]
    all_outer_tris = ict["all_outer_tris"]
    cranium_tris = ict["cranium_tris"]
    skin_normals = _compute_vertex_normals(v_neutral, all_outer_tris)
    skin_bvh = _build_bvh(v_neutral, all_outer_tris)
    cranium_bvh = _build_bvh(v_neutral, cranium_tris)

    styles = [
        dict(
            style_name="hair_long",
            folder="long01",
            obj_name="long01.obj",
            tex_name="long01_diffuse.png",
            subsurf_levels=1,
            lap_iters=4,
            lap_lambda=0.35,
            crown_lift_cm=0.42,
            z_shift_cm=0.10,
            width_mult=1.08,
            min_clearance_cm=0.25,
        ),
        dict(
            style_name="hair_bob",
            folder="long01",
            obj_name="long01.obj",
            tex_name="long01_diffuse.png",
            subsurf_levels=1,
            lap_iters=4,
            lap_lambda=0.36,
            crown_lift_cm=0.42,
            z_shift_cm=0.10,
            width_mult=1.08,
            min_clearance_cm=0.25,
            trim_bob_y_cm=-8.2,
        ),
        dict(
            style_name="hair_ponytail",
            folder="ponytail01",
            obj_name="ponytail01.obj",
            tex_name="ponytail01_diffuse.png",
            subsurf_levels=1,
            lap_iters=4,
            lap_lambda=0.36,
            crown_lift_cm=0.22,
            z_shift_cm=0.45,
            width_mult=1.05,
            min_clearance_cm=0.20,
        ),
        dict(
            style_name="hair_short",
            folder="short01",
            obj_name="short01.obj",
            tex_name="short01_diffuse.png",
            subsurf_levels=1,
            lap_iters=7,
            lap_lambda=0.45,
            crown_lift_cm=0.34,
            z_shift_cm=0.10,
            width_mult=1.03,
            min_clearance_cm=0.20,
        ),
        dict(
            style_name="hair_curly",
            folder="afro01",
            obj_name="afro01.obj",
            tex_name="afro_diffuse.png",
            subsurf_levels=2,
            lap_iters=6,
            lap_lambda=0.55,
            crown_lift_cm=0.65,
            z_shift_cm=0.12,
            width_mult=1.10,
            min_clearance_cm=0.26,
            is_curly=True,
        ),
        dict(
            style_name="hair_receding",
            folder="short04",
            obj_name="short04.obj",
            tex_name="short04_diffuse.png",
            subsurf_levels=2,
            lap_iters=5,
            lap_lambda=0.44,
            crown_lift_cm=0.38,
            z_shift_cm=-0.35,
            width_mult=1.05,
            min_clearance_cm=0.22,
            recede_temples=True,
        ),
        dict(
            style_name="hair_infant_wispy",
            folder="short04",
            obj_name="short04.obj",
            tex_name="short04_diffuse.png",
            subsurf_levels=2,
            lap_iters=7,
            lap_lambda=0.48,
            crown_lift_cm=0.06,
            z_shift_cm=0.02,
            width_mult=1.00,
            min_clearance_cm=0.08,
            infant_wispy=True,
        ),
    ]

    for cfg in styles:
        _process_hair_style(ict=ict, skin_bvh=skin_bvh, skin_normals=skin_normals, cranium_bvh=cranium_bvh, **cfg)

    print("Generating hairline & scalp transition masks...")
    _generate_face_hairline_masks(FACE_MASK_SIZE)
    scalp_bh = _rasterize_backhead_scalp_mask(ict, BH_MASK_SIZE)
    _save_png(OUT_MASKS_DIR / "scalp_backhead.png", scalp_bh, mode="L")
    print(f"  saved scalp_backhead.png (max={scalp_bh.max():.2f})")

    print(f"Done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
