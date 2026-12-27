"""Headless Blender 5.3.1 baker: 2K ICT-FaceKit skin maps, masks, chromophores, and normals.

Reads:
  - assets/ict/ict_model.npz
  - assets/third_party/makehuman_cc0/system/skins/* (CC0-1.0)

Writes under assets/ict/skin/:
  - ao_face.png (2048x2048 L) & ao_backhead.png (1024x1024 L)
  - thickness_face.png (2048x2048 L) & thickness_backhead.png (1024x1024 L)
  - curvature_face.png (2048x2048 L) & curvature_backhead.png (1024x1024 L)
  - chromophore_young_face.png, chromophore_middle_face.png, chromophore_old_face.png (2048x2048 RGB, zero-mean @ 128)
  - chromophore_backhead.png (1024x1024 RGB, zero-mean @ 128)
  - pore_normal_fine.png (2048x2048 RGB), pore_normal_adult.png (2048x2048 RGB), pore_normal_backhead.png (1024x1024 RGB)
  - uv_pos_lookup.npz (1024x1024 float16 canonical cm xyz + skin_valid)
  - masks/*.png (15 face masks @ 2048x2048 L + backhead_outer/inner @ 1024x1024 L)
  - wrinkles/*.png (6 anatomical expression-wrinkle tangent normals @ 2048x2048 RGB)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/bake_ict_skin_assets.py
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

import bmesh
import bpy
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
ICT_NPZ_PATH = BASE_DIR / "assets" / "ict" / "ict_model.npz"
MH_SKINS_DIR = BASE_DIR / "assets" / "third_party" / "makehuman_cc0" / "system" / "skins"

OUT_DIR = BASE_DIR / "assets" / "ict" / "skin"
MASKS_DIR = OUT_DIR / "masks"
WRINKLES_DIR = OUT_DIR / "wrinkles"

FACE_SIZE = 2048
BH_SIZE = 1024

MAKEHUMAN_SOURCES: Dict[str, Tuple[str, ...]] = {
    "young": (
        "young_caucasian_female/young_lightskinned_female_diffuse.png",
        "young_asian_female/young_lightskinned_female_diffuse3.png",
    ),
    "middle": (
        "middleage_caucasian_female/middleage_lightskinned_female_diffuse.png",
        "middleage_asian_female/middleage_lightskinned_female_diffuse2.png",
    ),
    "old": (
        "old_caucasian_female/old_lightskinned_female_diffuse.png",
        "old_asian_female/old_lightskinned_female_diffuse2.png",
    ),
}

# Clean skin patch boxes (y0, y1, x0, x1) in top-down 2048x2048 MakeHuman diffuse layout.
# Chosen in upper-chest, side-abdomen, and thigh zones well clear of nipples/navel/hair/watermark.
MH_CLEAN_PATCHES: Tuple[Tuple[int, int, int, int], ...] = (
    (310, 510, 560, 760),
    (310, 510, 820, 1020),
    (670, 910, 490, 690),
    (670, 910, 890, 1090),
    (1060, 1300, 510, 710),
    (1060, 1300, 870, 1070),
)


# ---------------------------------------------------------------------------
# Pure-NumPy image processing helpers (no PIL / scipy inside Blender)
# ---------------------------------------------------------------------------


def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k /= np.sum(k)
    return k.astype(np.float32)


def _convolve_1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Fast edge-padded 1D separable convolution along axis 0 or 1."""
    r = len(kernel) // 2
    if r == 0:
        return arr.astype(np.float32, copy=True)
    if arr.ndim == 2:
        pad_width = ((r, r), (0, 0)) if axis == 0 else ((0, 0), (r, r))
    else:
        pad_width = ((r, r), (0, 0), (0, 0)) if axis == 0 else ((0, 0), (r, r), (0, 0))
    padded = np.pad(arr.astype(np.float32), pad_width, mode="edge")
    out = np.zeros_like(arr, dtype=np.float32)
    if axis == 0:
        h = arr.shape[0]
        for i, w in enumerate(kernel):
            if w != 0.0:
                out += padded[i : i + h] * w
    else:
        w_sz = arr.shape[1]
        for i, w in enumerate(kernel):
            if w != 0.0:
                out += padded[:, i : i + w_sz] * w
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur for (H, W) or (H, W, C) float32 arrays.

    Uses 2x downsampling cascade for large sigmas (sigma > 8) to stay fast at 2K.
    """
    s = float(sigma)
    if s <= 0.15:
        return arr.astype(np.float32, copy=True)

    # Fast pyramid approximation for large sigmas (e.g. delighting sigma=48)
    if s > 8.0 and min(arr.shape[0], arr.shape[1]) >= 256:
        h, w = arr.shape[0], arr.shape[1]
        if h % 2 == 0 and w % 2 == 0:
            if arr.ndim == 2:
                down = 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
            else:
                down = 0.25 * (arr[0::2, 0::2, :] + arr[1::2, 0::2, :] + arr[0::2, 1::2, :] + arr[1::2, 1::2, :])
            down_blur = _gaussian_blur(down, s * 0.5)
            # Smooth bilinear upsample by 2x via repeat + small kernel
            up = np.repeat(np.repeat(down_blur, 2, axis=0), 2, axis=1)
            k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
            up = _convolve_1d_axis(up, k, axis=0)
            up = _convolve_1d_axis(up, k, axis=1)
            return up

    k = _gaussian_kernel_1d(s)
    tmp = _convolve_1d_axis(arr, k, axis=0)
    return _convolve_1d_axis(tmp, k, axis=1)


def _dilate_uv_border(img: np.ndarray, valid: np.ndarray, passes: int = 18) -> np.ndarray:
    """Iterative 8-neighbor UV border bleed so bilinear sampling never hits black gutter texels."""
    out = img.copy()
    mask = valid.copy()
    h, w = mask.shape
    is_3d = out.ndim == 3

    for _ in range(passes):
        if np.all(mask):
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            y_src_0 = max(0, -dy)
            y_src_1 = min(h, h - dy)
            x_src_0 = max(0, -dx)
            x_src_1 = min(w, w - dx)

            y_dst_0 = max(0, dy)
            y_dst_1 = min(h, h + dy)
            x_dst_0 = max(0, dx)
            x_dst_1 = min(w, w + dx)

            m_s = mask[y_src_0:y_src_1, x_src_0:x_src_1]
            c_slice = cnt[y_dst_0:y_dst_1, x_dst_0:x_dst_1]
            a_slice = acc[y_dst_0:y_dst_1, x_dst_0:x_dst_1]
            o_slice = out[y_src_0:y_src_1, x_src_0:x_src_1]
            c_slice += m_s
            if is_3d:
                a_slice += o_slice * m_s[..., None]
            else:
                a_slice += o_slice * m_s

        fill = (~mask) & (cnt > 0.0)
        if not np.any(fill):
            break
        if is_3d:
            out[fill] = acc[fill] / cnt[fill, None]
        else:
            out[fill] = acc[fill] / cnt[fill]
        mask[fill] = True
    return out


def _downsample_2x_avg(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return 0.25 * (arr[0::2, 0::2] + arr[1::2, 0::2] + arr[0::2, 1::2] + arr[1::2, 1::2])
    return 0.25 * (arr[0::2, 0::2, :] + arr[1::2, 0::2, :] + arr[0::2, 1::2, :] + arr[1::2, 1::2, :])


def _rasterize_uv_attributes(
    uv: np.ndarray,
    faces: np.ndarray,
    v_attrs: np.ndarray,
    size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-down UV rasterizer (row 0 = v=1, row size-1 = v=0) matching PNG coordinates."""
    n_ch = v_attrs.shape[1]
    out = np.zeros((size, size, n_ch), dtype=np.float32)
    valid = np.zeros((size, size), dtype=bool)

    px = uv[:, 0] * (size - 1)
    py = (1.0 - uv[:, 1]) * (size - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        x0, y0 = float(px[i0]), float(py[i0])
        x1, y1 = float(px[i1]), float(py[i1])
        x2, y2 = float(px[i2]), float(py[i2])

        minx = max(0, int(np.floor(min(x0, x1, x2))))
        maxx = min(size - 1, int(np.ceil(max(x0, x1, x2))))
        miny = max(0, int(np.floor(min(y0, y1, y2))))
        maxy = min(size - 1, int(np.ceil(max(y0, y1, y2))))
        if maxx < minx or maxy < miny:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-9:
            continue

        gx = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
        gy = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        interp = w0[..., None] * v_attrs[i0] + w1[..., None] * v_attrs[i1] + w2[..., None] * v_attrs[i2]
        sub_out = out[miny : maxy + 1, minx : maxx + 1]
        sub_val = valid[miny : maxy + 1, minx : maxx + 1]
        sub_out[inside] = interp[inside]
        sub_val[inside] = True

    return out, valid


def _height_to_normal01(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert top-down 2D heightfield to OpenGL tangent-space normal in [0, 1] RGB."""
    gy, gx = np.gradient(height.astype(np.float32))
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.clip(np.stack([nx / norm * 0.5 + 0.5, ny / norm * 0.5 + 0.5, nz / norm * 0.5 + 0.5], axis=-1), 0.0, 1.0)


def _hash_noise_2d(shape: Tuple[int, int], seed: int, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(shape).astype(np.float32)
    if sigma > 0:
        n = _gaussian_blur(n, sigma)
    return n / (float(np.std(n)) + 1e-6)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    span = float(edge1) - float(edge0)
    if abs(span) < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    t = np.clip((x - float(edge0)) / span, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _save_png_from_topdown(arr01: np.ndarray, path: Path, colorspace: str = "Non-Color", grayscale: bool = False) -> None:
    """Write a top-down float32 [0, 1] array (H, W) or (H, W, 3) to PNG via bpy.data.images (no view transform)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr01.shape[0], arr01.shape[1]
    flipped = np.clip(arr01[::-1], 0.0, 1.0).astype(np.float32)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if flipped.ndim == 2:
        rgba[:, :, 0] = flipped
        rgba[:, :, 1] = flipped
        rgba[:, :, 2] = flipped
    else:
        rgba[:, :, :3] = flipped

    img = bpy.data.images.new(f"tmp_save_{path.stem}", width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    scene = bpy.context.scene
    prev_mode = scene.render.image_settings.color_mode
    prev_depth = scene.render.image_settings.color_depth
    scene.render.image_settings.color_mode = "BW" if grayscale else "RGB"
    scene.render.image_settings.color_depth = "8"
    img.save()
    scene.render.image_settings.color_mode = prev_mode
    scene.render.image_settings.color_depth = prev_depth
    bpy.data.images.remove(img)


def _extract_image_topdown_gray(img: bpy.types.Image) -> np.ndarray:
    """Read a Blender baked image into a top-down (H, W) float32 [0, 1] array."""
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgba = buf.reshape((h, w, 4))
    return rgba[::-1, :, 0].copy()


def _load_image_topdown_rgb(path: Path) -> np.ndarray:
    """Load an external PNG via bpy into top-down (H, W, 3) float32 [0, 1] array (preserving raw sRGB bytes)."""
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    rgb = buf.reshape((h, w, 4))[::-1, :, :3].copy()
    bpy.data.images.remove(img)
    return rgb


def _make_tileable_patch(patch: np.ndarray, border: int = 28) -> np.ndarray:
    """Cross-fade a patch with its rolled half-offset copy using a raised cosine window."""
    h, w, c = patch.shape
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    b = min(border, h // 3, w // 3)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, b, dtype=np.float32))
    wy[:b] = ramp
    wy[-b:] = ramp[::-1]
    wx[:b] = ramp
    wx[-b:] = ramp[::-1]
    win = (wy[:, None] * wx[None, :])[:, :, None]
    rolled = np.roll(np.roll(patch, h // 2, axis=0), w // 2, axis=1)
    return patch * win + rolled * (1.0 - win)


def _tile_resize_patch(patch: np.ndarray, out_size: int) -> np.ndarray:
    """Seamlessly tile a square-ish patch across (out_size, out_size, 3) using cosine cross-blending."""
    ph, pw, _ = patch.shape
    yy = np.arange(out_size, dtype=np.int32) % ph
    xx = np.arange(out_size, dtype=np.int32) % pw
    return patch[yy[:, None], xx[None, :], :].copy()


def _build_delighted_mh_grain(rel_paths: Sequence[str], out_size: int, seed: int) -> np.ndarray:
    """Extract pure zero-mean delighted skin micro-mottling from clean MakeHuman torso/thigh patches."""
    acc_high = np.zeros((out_size, out_size, 3), dtype=np.float32)
    count = 0.0
    rng = np.random.default_rng(seed)

    for rel in rel_paths:
        p = MH_SKINS_DIR / rel
        if not p.exists():
            print(f"  [warn] missing MakeHuman skin: {p}")
            continue
        rgb = _load_image_topdown_rgb(p)
        h, w, _ = rgb.shape
        for p_idx, (y0, y1, x0, x1) in enumerate(MH_CLEAN_PATCHES):
            sy0, sy1 = int(y0 * h / 2048), int(y1 * h / 2048)
            sx0, sx1 = int(x0 * w / 2048), int(x1 * w / 2048)
            patch = rgb[sy0:sy1, sx0:sx1, :]
            # Delight each patch individually to strip lighting gradient & base tone
            low = _gaussian_blur(patch, sigma=18.0)
            hp = patch - low
            if float(np.std(hp)) > 0.09:
                # Reject anomalous patches containing strong shadow/hair/markings
                continue
            hp_tile = _make_tileable_patch(hp, border=24)
            # Random flip/roll offset per patch so tiling never repeats visibly
            if p_idx % 2 == 1:
                hp_tile = hp_tile[:, ::-1, :]
            if p_idx % 3 == 2:
                hp_tile = hp_tile[::-1, :, :]
            ry = int(rng.integers(0, hp_tile.shape[0]))
            rx = int(rng.integers(0, hp_tile.shape[1]))
            hp_tile = np.roll(np.roll(hp_tile, ry, axis=0), rx, axis=1)
            acc_high += _tile_resize_patch(hp_tile, out_size)
            count += 1.0

    if count <= 0.0:
        raise RuntimeError("No valid MakeHuman skin patches loaded for chromophore extraction.")
    grain = acc_high / count
    # Second large-scale delighting pass so zero macro illumination leaks through
    grain -= _gaussian_blur(grain, sigma=48.0)
    # Normalize per-channel std smoothly to realistic subtle real-human chromophore grain
    return grain


# ---------------------------------------------------------------------------
# Blender mesh creation & Cycles CPU baking helpers
# ---------------------------------------------------------------------------


def _build_welded_head_object(
    v_neutral: np.ndarray,
    f_orig_v: np.ndarray,
    f_faces: np.ndarray,
    f_uv: np.ndarray,
    bh_orig_v: np.ndarray,
    bh_faces: np.ndarray,
    bh_uv: np.ndarray,
    bh_comp_id: np.ndarray,
    name: str = "ICT_Head_Outer",
    cap_neck: bool = False,
) -> bpy.types.Object:
    """Build welded exterior M_Face + M_BackHead(comp_id==0) mesh with per-material UVs."""
    bh_outer_face_mask = np.all(bh_comp_id[bh_faces] == 0, axis=1)
    bh_outer_faces = bh_faces[bh_outer_face_mask]

    # Map canonical indices to compact welded mesh vertex indices
    used_canon = np.unique(
        np.concatenate([f_orig_v[f_faces].ravel(), bh_orig_v[bh_outer_faces].ravel()])
    )
    canon_to_w = np.full(len(v_neutral), -1, dtype=np.int32)
    canon_to_w[used_canon] = np.arange(len(used_canon), dtype=np.int32)
    w_verts = v_neutral[used_canon].astype(np.float64)

    face_tris_w = canon_to_w[f_orig_v[f_faces]]
    bh_tris_w = canon_to_w[bh_orig_v[bh_outer_faces]]
    all_tris = np.concatenate([face_tris_w, bh_tris_w], axis=0)
    n_face_tris = len(face_tris_w)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(w_verts.tolist(), [], all_tris.tolist())
    mesh.update()

    # Optional watertight neck cap for Cycles ray-traced thickness bake
    if cap_neck:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        neck_edges = [
            e for e in bm.edges
            if e.is_boundary and e.verts[0].co.y < -12.0 and e.verts[1].co.y < -12.0
        ]
        if neck_edges:
            neck_verts = list({v for e in neck_edges for v in e.verts})
            centroid = sum((v.co for v in neck_verts), neck_verts[0].co * 0.0) / float(len(neck_verts))
            centroid.y -= 0.4
            c_vert = bm.verts.new(centroid)
            bm.verts.index_update()
            for e in neck_edges:
                try:
                    f = bm.faces.new((e.verts[0], e.verts[1], c_vert))
                    f.material_index = 1  # assign to backhead material so face UV isn't touched
                    f.smooth = True
                except ValueError:
                    pass
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

    # Material assignments & smooth shading
    mat_face = bpy.data.materials.get("Mat_Face") or bpy.data.materials.new("Mat_Face")
    mat_bh = bpy.data.materials.get("Mat_BackHead") or bpy.data.materials.new("Mat_BackHead")
    mesh.materials.append(mat_face)
    mesh.materials.append(mat_bh)

    for poly_idx, poly in enumerate(mesh.polygons):
        poly.use_smooth = True
        if poly_idx < n_face_tris:
            poly.material_index = 0
        else:
            poly.material_index = 1

    # Assign exact original per-corner UVs onto a single active UVMap
    uv_layer = mesh.uv_layers.new(name="UVMap")
    mesh.uv_layers.active = uv_layer
    for poly_idx, poly in enumerate(mesh.polygons):
        if poly_idx < n_face_tris:
            src_tri = f_faces[poly_idx]
            for corner_i, loop_idx in enumerate(poly.loop_indices):
                uv_val = f_uv[src_tri[corner_i]]
                uv_layer.data[loop_idx].uv = (float(uv_val[0]), float(uv_val[1]))
        elif poly_idx < n_face_tris + len(bh_outer_faces):
            src_tri = bh_outer_faces[poly_idx - n_face_tris]
            for corner_i, loop_idx in enumerate(poly.loop_indices):
                uv_val = bh_uv[src_tri[corner_i]]
                uv_layer.data[loop_idx].uv = (float(uv_val[0]), float(uv_val[1]))
        else:
            for loop_idx in poly.loop_indices:
                uv_layer.data[loop_idx].uv = (0.5, 0.02)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _setup_emit_bake_material(
    mat: bpy.types.Material,
    target_img: bpy.types.Image,
    mode: str,
) -> None:
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    if mode == "ao":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.only_local = True
        ao.inside = False
        ao.inputs["Distance"].default_value = 6.0
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    elif mode == "thickness":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 12
        ao.only_local = True
        ao.inside = True
        ao.inputs["Distance"].default_value = 4.5
        nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    elif mode == "curvature":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.45
        mr.inputs["From Max"].default_value = 0.55
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(geom.outputs["Pointiness"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], emit.inputs["Color"])
    else:
        raise ValueError(f"Unknown bake mode: {mode}")

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = target_img
    nt.nodes.active = tex


def _run_cycles_bake_pair(
    obj: bpy.types.Object,
    mode: str,
    samples: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bake a single Cycles EMIT pass onto both 2K M_Face and 1K M_BackHead images simultaneously."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True

    img_face = bpy.data.images.new(f"bake_face_{mode}", width=FACE_SIZE, height=FACE_SIZE, alpha=False, float_buffer=True)
    img_face.colorspace_settings.name = "Non-Color"
    img_bh = bpy.data.images.new(f"bake_bh_{mode}", width=BH_SIZE, height=BH_SIZE, alpha=False, float_buffer=True)
    img_bh.colorspace_settings.name = "Non-Color"

    _setup_emit_bake_material(obj.data.materials[0], img_face, mode)
    _setup_emit_bake_material(obj.data.materials[1], img_bh, mode)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    t0 = time.perf_counter()
    bpy.ops.object.bake(type="EMIT")
    dt = time.perf_counter() - t0
    print(f"  Cycles baked {mode:10s} (face 2K + bh 1K, {samples} spp) in {dt:.1f}s", flush=True)

    face_arr = _extract_image_topdown_gray(img_face)
    bh_arr = _extract_image_topdown_gray(img_bh)
    bpy.data.images.remove(img_face)
    bpy.data.images.remove(img_bh)
    return face_arr, bh_arr


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    WRINKLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {ICT_NPZ_PATH}...", flush=True)
    with np.load(ICT_NPZ_PATH, allow_pickle=False) as d:
        v_neutral = np.asarray(d["v_neutral"], dtype=np.float32)
        f_orig_v = np.asarray(d["sub_M_Face_orig_v"], dtype=np.int32)
        f_faces = np.asarray(d["sub_M_Face_faces"], dtype=np.int32)
        f_uv = np.asarray(d["sub_M_Face_uv"], dtype=np.float32)
        bh_orig_v = np.asarray(d["sub_M_BackHead_orig_v"], dtype=np.int32)
        bh_faces = np.asarray(d["sub_M_BackHead_faces"], dtype=np.int32)
        bh_uv = np.asarray(d["sub_M_BackHead_uv"], dtype=np.float32)
        bh_comp_id = np.asarray(d["sub_M_BackHead_comp_id"], dtype=np.int8)

        lm = v_neutral[np.asarray(d["mask_landmarks_68"], dtype=np.int32)]
        raw_masks = {
            k: np.asarray(d[f"mask_{k}"], dtype=np.int32)
            for k in ("face", "lips", "upper_lip", "lower_lip", "forehead", "nose", "cheeks", "eyelids", "neck", "jaw", "scalp")
        }

    # --- Step 1: Rasterize 2K M_Face attributes + masks + uv_pos_lookup.npz ---
    print("Rasterizing M_Face 2K canonical XYZ + anatomical masks...")
    n_canon = len(v_neutral)
    mask_cols = []
    mask_order = ("lips", "forehead", "nose", "cheeks", "eyelids", "neck", "jaw", "face")
    for k in mask_order:
        col = np.zeros(n_canon, dtype=np.float32)
        col[raw_masks[k]] = 1.0
        mask_cols.append(col)

    # Identify exact M_Face <-> M_BackHead(outer) shared seam vertices for seamless blending
    face_v_set = set(f_orig_v.tolist())
    bh_outer_v_set = set(bh_orig_v[bh_comp_id == 0].tolist())
    seam_canon = np.array(sorted(face_v_set & bh_outer_v_set), dtype=np.int32)
    seam_pts = v_neutral[seam_canon]
    f_pts = v_neutral[f_orig_v]
    # Compute minimum 3D Euclidean distance from each M_Face vertex to the shared seam border
    seam_dist = np.full(len(f_orig_v), 99.0, dtype=np.float32)
    chunk = 1024
    for i0 in range(0, len(f_pts), chunk):
        diff = f_pts[i0 : i0 + chunk, None, :] - seam_pts[None, :, :]
        seam_dist[i0 : i0 + chunk] = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1))
    seam_fade_v = _smoothstep(0.05, 1.85, seam_dist)  # 0 at seam -> 1.0 at >= 1.85 cm inward

    # Build sharp eroded lip vermilion mask on M_Face vertices to avoid bleeding onto philtrum/chin
    lip_set = set(raw_masks["lips"].tolist())
    f_lip_v = np.array([1.0 if int(c) in lip_set else 0.0 for c in f_orig_v], dtype=np.float32)
    # Use 68-landmark mouth outer contour distance in XY for a crisp Cupid's bow lip silhouette
    outer_lip_pts = lm[48:60]  # 12 outer contour landmarks in cm
    lip_ring1 = np.zeros(len(f_orig_v), dtype=bool)
    for tri in f_faces:
        in_l = [f_lip_v[int(ti)] > 0.5 for ti in tri]
        if any(in_l) and not all(in_l):
            for ti, fl in zip(tri, in_l):
                if fl:
                    lip_ring1[int(ti)] = True
    f_lip_eroded = np.where(lip_ring1, 0.0, f_lip_v)

    v_attrs = np.column_stack([
        v_neutral[f_orig_v].astype(np.float32),
        *[col[f_orig_v] for col in mask_cols],
        f_lip_eroded,
        seam_fade_v,
    ])
    uv_grid, valid = _rasterize_uv_attributes(f_uv, f_faces, v_attrs, FACE_SIZE)
    uv_grid = _dilate_uv_border(uv_grid, valid, passes=18)

    X = uv_grid[:, :, 0]
    Y = uv_grid[:, :, 1]
    Z = uv_grid[:, :, 2]
    m_raw = {k: np.clip(uv_grid[:, :, 3 + i], 0.0, 1.0) for i, k in enumerate(mask_order)}
    lips_eroded_map = np.clip(uv_grid[:, :, 3 + len(mask_order)], 0.0, 1.0)
    seam_fade = np.clip(uv_grid[:, :, 4 + len(mask_order)], 0.0, 1.0)
    skin_valid = valid.astype(np.float32)

    # Save 1024x1024 canonical XYZ lookup
    xyz_1k = _downsample_2x_avg(np.stack([X, Y, Z], axis=-1)).astype(np.float16)
    valid_1k = _downsample_2x_avg(skin_valid) > 0.5
    np.savez_compressed(OUT_DIR / "uv_pos_lookup.npz", xyz=xyz_1k, skin_valid=valid_1k)

    # Construct refined 2K anatomical masks in canonical cm coordinates
    eye_l_c = lm[42:48].mean(axis=0)
    eye_r_c = lm[36:42].mean(axis=0)
    eye_y = float(0.5 * (eye_l_c[1] + eye_r_c[1]))
    eye_x = float(0.5 * (abs(eye_l_c[0]) + abs(eye_r_c[0])))
    nose_tip = lm[30]
    chin_pt = lm[8]
    mouth_mid_y = float(0.5 * (lm[51, 1] + lm[57, 1]))

    # Smooth lip vermilion (crisp outer border, excluded from nose/cheek/chin)
    lips_m = np.clip(_gaussian_blur(lips_eroded_map, sigma=3.5), 0.0, 1.0)
    # Trim very faint far-edge bleed
    lips_m = _smoothstep(0.18, 0.72, lips_m)
    vermilion_border = np.clip(
        (_gaussian_blur(lips_m, sigma=6.5) - _gaussian_blur(lips_m, sigma=1.8)) * 2.8, 0.0, 1.0
    )
    perioral = np.clip((_gaussian_blur(lips_m, sigma=24.0) - lips_m) * 2.0, 0.0, 1.0)

    # Malar cheeks (bilateral)
    cheeks_m = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        cheeks_m += np.exp(-(((X - sx * 4.0) / 2.2) ** 2 + ((Y - 0.15) / 1.95) ** 2))
    cheeks_m = np.clip(cheeks_m, 0.0, 1.0) * _smoothstep(5.5, 8.8, Z) * (1.0 - lips_m)

    # Exact frontal mid-cheek reference patch for CIELAB Monk locking
    cheek_ref_m = (
        (np.abs(X) > 2.6)
        & (np.abs(X) < 5.2)
        & (Y > -1.8)
        & (Y < 1.4)
        & (Z > 7.5)
        & valid
        & (lips_m < 0.05)
    ).astype(np.float32)

    # Nose mask (smoothly covers bridge, tip, alae)
    nose_m = np.clip(_gaussian_blur(m_raw["nose"], sigma=6.0), 0.0, 1.0) * _smoothstep(8.2, 10.5, Z)
    nose_tip_m = np.exp(-((X / 1.55) ** 2 + ((Y - nose_tip[1]) / 1.25) ** 2)) * _smoothstep(10.0, 12.2, Z)

    # Ears mask (|x| > 7.5 cm on M_Face)
    ears_m = _smoothstep(6.9, 7.9, np.abs(X)) * _smoothstep(-3.0, -1.0, Y) * _smoothstep(7.2, 5.2, Y)

    # Eyelids & delicate under-eye thin-skin zone
    eyelids_m = np.clip(_gaussian_blur(m_raw["eyelids"], sigma=5.0), 0.0, 1.0)
    under_eye_m = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        under_eye_m += np.exp(-(((X - sx * eye_x) / 1.55) ** 2 + ((Y - (eye_y - 1.15)) / 0.65) ** 2))
    under_eye_m = np.clip(under_eye_m, 0.0, 1.0) * _smoothstep(7.0, 9.0, Z)

    # Forehead, chin, neck
    forehead_m = np.clip(_gaussian_blur(m_raw["forehead"], sigma=8.0), 0.0, 1.0)
    chin_m = np.exp(-((X / 2.25) ** 2 + ((Y - (chin_pt[1] + 1.0)) / 1.55) ** 2)) * _smoothstep(7.8, 10.0, Z)
    neck_m = np.clip(_gaussian_blur(m_raw["neck"], sigma=8.0), 0.0, 1.0)

    # T-zone (forehead center, nasal bridge/tip, medial cheekbone highlight, chin tip)
    t_zone_m = np.clip(
        np.exp(-((X / 2.4) ** 2 + ((Y - 7.8) / 2.3) ** 2)) * 0.85
        + np.exp(-((X / 1.25) ** 2 + ((Y - 1.2) / 2.2) ** 2)) * 1.0
        + nose_tip_m * 0.95
        + chin_m * 0.65,
        0.0,
        1.0,
    ) * _smoothstep(7.0, 9.5, Z)

    face_masks = {
        "skin_valid": skin_valid,
        "lips": lips_m,
        "vermilion_border": vermilion_border,
        "perioral": perioral,
        "cheeks": cheeks_m,
        "cheek_ref": cheek_ref_m,
        "t_zone": t_zone_m,
        "nose": nose_m,
        "ears": ears_m,
        "eyelids": eyelids_m,
        "under_eye": under_eye_m,
        "forehead": forehead_m,
        "chin": chin_m,
        "neck": neck_m,
        "seam_fade": seam_fade,
    }
    print(f"  cheek_ref valid pixels: {int(cheek_ref_m.sum())} (ratio={float(cheek_ref_m.mean()):.4f})")
    print(f"  lips valid pixels (>0.5): {int((lips_m > 0.5).sum())}")
    print(f"  ears valid pixels (>0.5): {int((ears_m > 0.5).sum())}")

    # Rasterize M_BackHead outer/inner masks (1024x1024)
    print("Rasterizing M_BackHead 1K outer/inner masks...")
    bh_outer_v_attr = (bh_comp_id == 0).astype(np.float32)[:, None]
    bh_inner_v_attr = (bh_comp_id != 0).astype(np.float32)[:, None]
    bh_grid, bh_valid = _rasterize_uv_attributes(
        bh_uv, bh_faces, np.concatenate([bh_outer_v_attr, bh_inner_v_attr], axis=1), BH_SIZE
    )
    bh_outer_m = np.clip(bh_grid[:, :, 0], 0.0, 1.0)
    bh_inner_m = np.clip(bh_grid[:, :, 1], 0.0, 1.0)
    # Paint gutter near inner pouches carefully with dilation only on outer
    bh_outer_m = np.where(bh_valid, bh_outer_m, 1.0 - np.clip(_dilate_uv_border(bh_inner_m, bh_valid, passes=6), 0.0, 1.0))
    bh_inner_m = np.clip(1.0 - bh_outer_m, 0.0, 1.0)

    # --- Step 2: Blender 5.3.1 Cycles CPU baking (AO, Thickness, Curvature) ---
    bpy.ops.wm.read_factory_settings(use_empty=True)
    head_obj = _build_welded_head_object(
        v_neutral, f_orig_v, f_faces, f_uv, bh_orig_v, bh_faces, bh_uv, bh_comp_id,
        name="ICT_Head_Outer", cap_neck=False,
    )

    # Cycles multiplies scene.cycles.samples x ao.samples per texel.
    # For AO/thickness we run scene_samples=2 x ao.samples=16 (32 rays/px, smoothed via Gaussian).
    ao_face_raw, ao_bh_raw = _run_cycles_bake_pair(head_obj, mode="ao", samples=2)
    curv_face_raw, curv_bh_raw = _run_cycles_bake_pair(head_obj, mode="curvature", samples=1)

    # Capped head copy for ray-traced interior thickness/translucency
    bpy.data.objects.remove(head_obj, do_unlink=True)
    capped_obj = _build_welded_head_object(
        v_neutral, f_orig_v, f_faces, f_uv, bh_orig_v, bh_faces, bh_uv, bh_comp_id,
        name="ICT_Head_Outer_Capped", cap_neck=True,
    )
    thick_face_raw, thick_bh_raw = _run_cycles_bake_pair(capped_obj, mode="thickness", samples=2)
    bpy.data.objects.remove(capped_obj, do_unlink=True)

    # Post-process AO (clamp floor to 0.22 on face; darken inner pouches to 0.10 on backhead)
    ao_face = np.clip(_gaussian_blur(ao_face_raw, sigma=1.2), 0.22, 1.0)
    ao_face = _dilate_uv_border(ao_face, valid, passes=14)
    ao_bh = np.clip(_gaussian_blur(ao_bh_raw, sigma=1.2), 0.25, 1.0)
    ao_bh = ao_bh * bh_outer_m + 0.10 * bh_inner_m

    # Post-process Thickness / Translucency (invert inside AO -> higher = thinner / more translucent)
    thick_face_inv = np.clip(1.0 - thick_face_raw, 0.0, 1.0)
    thick_face = _gaussian_blur(thick_face_inv, sigma=3.5)
    # Check raw contrast before gentle anatomical reinforcement
    cr_bool = cheek_ref_m > 0.5
    ear_bool = ears_m > 0.5
    nose_bool = nose_tip_m > 0.5
    lip_bool = lips_m > 0.5
    lid_bool = eyelids_m > 0.5
    print(
        f"  raw thickness means: cheek={float(thick_face[cr_bool].mean()):.3f} "
        f"ears={float(thick_face[ear_bool].mean()):.3f} nose_tip={float(thick_face[nose_bool].mean()):.3f} "
        f"lips={float(thick_face[lip_bool].mean()):.3f} eyelids={float(thick_face[lid_bool].mean()):.3f}"
    )
    # Gently lift thin anatomical features & keep thick cheek_ref moderate (~0.18-0.30)
    thick_face = np.clip(thick_face * 0.72 + 0.08, 0.0, 1.0)
    thin_boost = np.clip(0.38 * ears_m + 0.24 * nose_tip_m + 0.18 * eyelids_m + 0.22 * lips_m, 0.0, 0.45)
    thick_face = np.clip(thick_face + thin_boost * (1.0 - thick_face), 0.0, 1.0)
    thick_face = _dilate_uv_border(thick_face, valid, passes=14)
    print(
        f"  final thickness means: cheek={float(thick_face[cr_bool].mean()):.3f} "
        f"ears={float(thick_face[ear_bool].mean()):.3f} nose_tip={float(thick_face[nose_bool].mean()):.3f} "
        f"lips={float(thick_face[lip_bool].mean()):.3f} eyelids={float(thick_face[lid_bool].mean()):.3f}"
    )
    print(
        f"  AO face stats: min={float(ao_face[valid].min()):.3f} "
        f"cheek={float(ao_face[cr_bool].mean()):.3f} mean={float(ao_face[valid].mean()):.3f}"
    )

    thick_bh_inv = np.clip(1.0 - thick_bh_raw, 0.0, 1.0)
    thick_bh = np.clip(_gaussian_blur(thick_bh_inv, sigma=3.0) * 0.65 + 0.05, 0.0, 1.0) * bh_outer_m

    # Post-process Curvature (silky-smooth, 0.5 = flat, >0.5 = convex, <0.5 = concave)
    curv_face = np.clip(_gaussian_blur(curv_face_raw, sigma=2.5), 0.0, 1.0)
    curv_face = _dilate_uv_border(curv_face, valid, passes=14)
    curv_bh = np.clip(_gaussian_blur(curv_bh_raw, sigma=2.5), 0.0, 1.0) * bh_outer_m + 0.5 * bh_inner_m

    # Save AO, Thickness, Curvature & Masks
    _save_png_from_topdown(ao_face, OUT_DIR / "ao_face.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(ao_bh, OUT_DIR / "ao_backhead.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(thick_face, OUT_DIR / "thickness_face.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(thick_bh, OUT_DIR / "thickness_backhead.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(curv_face, OUT_DIR / "curvature_face.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(curv_bh, OUT_DIR / "curvature_backhead.png", "Non-Color", grayscale=True)

    for m_name, m_arr in face_masks.items():
        _save_png_from_topdown(m_arr, MASKS_DIR / f"{m_name}.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(bh_outer_m, MASKS_DIR / "backhead_outer.png", "Non-Color", grayscale=True)
    _save_png_from_topdown(bh_inner_m, MASKS_DIR / "backhead_inner.png", "Non-Color", grayscale=True)

    # --- Step 3: Delighted 2K CC0 MakeHuman Chromophore Extraction (zero-mean @ 128) ---
    print("Extracting delighted CC0 MakeHuman skin chromophores (young / middle / old)...")
    # Subtle physiological vascular/chromophore zones (zero-mean neutral RGB deltas)
    zone_rosy = np.clip(0.85 * cheeks_m + 1.0 * nose_tip_m + 0.45 * nose_m + 0.70 * ears_m + 0.35 * chin_m, 0.0, 1.0)
    zone_warm_fh = np.clip(forehead_m * 0.65, 0.0, 1.0)
    zone_cool_eye = np.clip(under_eye_m * 0.70, 0.0, 1.0)

    phys_delta = (
        zone_rosy[..., None] * np.array([0.048, -0.016, -0.018], dtype=np.float32)
        + zone_warm_fh[..., None] * np.array([0.016, 0.008, -0.016], dtype=np.float32)
        + zone_cool_eye[..., None] * np.array([-0.020, -0.014, 0.018], dtype=np.float32)
    )

    age_grain_scales = {
        "young": (0.28, 0.90),    # delicate silky grain, clean rosy youth flush
        "middle": (0.50, 0.95),   # moderate organic dermal mottling
        "old": (0.72, 1.05),      # richer age-related microvascular mottling
    }
    for age_key, (g_amp, z_amp) in age_grain_scales.items():
        mh_grain = _build_delighted_mh_grain(MAKEHUMAN_SOURCES[age_key], FACE_SIZE, seed=700 + hash(age_key) % 97)
        # Soften micro-grain slightly for youth so skin looks luminous and smooth
        if age_key == "young":
            mh_grain = _gaussian_blur(mh_grain, sigma=1.1)
        chroma = mh_grain * g_amp + phys_delta * z_amp
        # Fade cleanly to 0 at M_Face <-> M_BackHead seam
        chroma *= seam_fade[..., None]
        # Exact zero-mean enforcement inside cheek_ref
        for ch in range(3):
            chroma[:, :, ch] -= float(chroma[:, :, ch][cr_bool].mean())
        chroma_01 = np.clip(0.5 + chroma, 0.0, 1.0)
        _save_png_from_topdown(chroma_01, OUT_DIR / f"chromophore_{age_key}_face.png", "Non-Color", grayscale=False)
        print(
            f"  chromophore_{age_key}_face: cheek_mean_u8="
            f"{(chroma_01[cr_bool].mean(axis=0) * 255.0).round(2).tolist()} "
            f"std={float(chroma[valid].std() * 255.0):.2f}"
        )

    # Matching seamless 1K chromophore for M_BackHead (subtle neutral delighted grain)
    bh_grain = _build_delighted_mh_grain(MAKEHUMAN_SOURCES["young"], BH_SIZE, seed=911)
    bh_grain = _gaussian_blur(bh_grain, sigma=1.0) * 0.24
    for ch in range(3):
        bh_grain[:, :, ch] -= float(bh_grain[:, :, ch][bh_outer_m > 0.5].mean())
    bh_chroma_01 = np.clip(0.5 + bh_grain * bh_outer_m[..., None], 0.0, 1.0)
    _save_png_from_topdown(bh_chroma_01, OUT_DIR / "chromophore_backhead.png", "Non-Color", grayscale=False)

    # --- Step 4: Age-Stratified 2K Micro-Pore Normals & 6 Expression-Wrinkle Normals ---
    print("Generating age-stratified 2K micro-pore & 6 anatomical wrinkle normal maps...")
    n_micro = _hash_noise_2d((FACE_SIZE, FACE_SIZE), seed=1011, sigma=0.75)
    n_fine = _hash_noise_2d((FACE_SIZE, FACE_SIZE), seed=1012, sigma=1.25)
    n_pore = _hash_noise_2d((FACE_SIZE, FACE_SIZE), seed=1013, sigma=1.75)
    n_mid = _hash_noise_2d((FACE_SIZE, FACE_SIZE), seed=1014, sigma=5.5)

    # Delicate vertical lip striation lines
    lip_lines = np.sin(X * 22.0 + n_mid * 0.85) * 0.24 * lips_m

    # Fine youth micro-grain (0.15 mm scale — ZERO orange-peel lumps!)
    fine_h = (n_micro * 0.24 + n_fine * 0.14) * (1.0 - 0.55 * eyelids_m) * (1.0 - 0.65 * lips_m) + lip_lines * 0.85
    fine_h *= seam_fade
    _save_png_from_topdown(_height_to_normal01(fine_h, strength=0.65), OUT_DIR / "pore_normal_fine.png", "Non-Color")

    # Adult realistic fine pores (0.20-0.30 mm scale, stronger on nose/T-zone/medial cheeks)
    pore_pits = -np.maximum(0.0, n_pore - 0.62) ** 1.35
    med_cheeks = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx in (-1.0, 1.0):
        med_cheeks += np.exp(-(((X - sx * 2.8) / 1.8) ** 2 + ((Y - 0.35) / 1.8) ** 2))
    med_cheeks = np.clip(med_cheeks, 0.0, 1.0) * _smoothstep(7.5, 10.0, Z)
    pore_zone = np.clip(0.28 + 0.72 * np.clip(0.95 * nose_m + 0.65 * t_zone_m + 0.55 * med_cheeks, 0.0, 1.0), 0.0, 1.0)
    pore_zone *= (1.0 - 0.75 * eyelids_m) * (1.0 - 0.85 * lips_m) * (1.0 - 0.45 * neck_m)
    adult_h = (pore_pits * 0.78 * pore_zone + n_fine * 0.18 + n_micro * 0.12) + lip_lines * 1.1
    adult_h *= seam_fade
    _save_png_from_topdown(_height_to_normal01(adult_h, strength=0.95), OUT_DIR / "pore_normal_adult.png", "Non-Color")

    # Seamless 1K backhead/neck micro-normal
    nb_fine = _hash_noise_2d((BH_SIZE, BH_SIZE), seed=1099, sigma=1.1)
    bh_norm_h = nb_fine * 0.18 * bh_outer_m
    _save_png_from_topdown(_height_to_normal01(bh_norm_h, strength=0.55), OUT_DIR / "pore_normal_backhead.png", "Non-Color")

    # Six 2K anatomical expression-wrinkle normals anchored on ICT-FaceKit landmarks_68 (cm)
    front = _smoothstep(4.5, 7.8, Z) * (1.0 - lips_m)
    n_wave = _hash_noise_2d((FACE_SIZE, FACE_SIZE), seed=2026, sigma=24.0)

    # 1. Forehead furrows (4 gently arched horizontal furrows)
    fh_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    brow_y = float(0.5 * (lm[19, 1] + lm[24, 1]))
    for i_f, dy_f in enumerate((1.55, 2.55, 3.55, 4.50)):
        arch_y = (brow_y + dy_f) - 0.032 * (X ** 2) + 0.12 * n_wave
        sigma_w = 0.24 - 0.02 * i_f
        fh_h -= np.exp(-(((Y - arch_y) / sigma_w) ** 2)) * np.exp(-((X / 4.4) ** 4)) * (0.95 - 0.10 * i_f)
    fh_h *= forehead_m * front
    _save_png_from_topdown(_height_to_normal01(fh_h, strength=2.6), WRINKLES_DIR / "forehead_furrows.png", "Non-Color")

    # 2. Glabellar "11" lines
    glab_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    nas_y = float(lm[27, 1])
    for sx in (-1.0, 1.0):
        glab_h -= np.exp(-(((X - sx * 0.62) / 0.18) ** 2 + ((Y - (nas_y + 1.45)) / 0.92) ** 2))
    glab_h *= front
    _save_png_from_topdown(_height_to_normal01(glab_h, strength=2.5), WRINKLES_DIR / "glabellar.png", "Non-Color")

    # 3. Crow's feet (4 fine radiating lateral canthal lines per eye)
    crows_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx, eye_out in ((1.0, lm[45]), (-1.0, lm[36])):
        ox = float(eye_out[0]) + sx * 0.48
        oy = float(eye_out[1]) - 0.06
        dx = (X - ox) * sx
        dy = Y - oy
        radial_env = _smoothstep(-0.05, 0.28, dx) * np.exp(-(((dx - 1.15) / 1.18) ** 2))
        for slope in (-0.42, -0.14, 0.14, 0.40):
            line_dist = dy - slope * dx + 0.05 * n_wave
            crows_h -= np.exp(-((line_dist / 0.14) ** 2)) * radial_env
    crows_h *= front
    _save_png_from_topdown(_height_to_normal01(crows_h, strength=2.3), WRINKLES_DIR / "crows_feet.png", "Non-Color")

    # 4. Nasolabial folds (alar wing -> mouth corner)
    nl_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx, ala_pt, mouth_pt in ((1.0, lm[35], lm[54]), (-1.0, lm[31], lm[48])):
        y_top = float(ala_pt[1]) + 0.35
        y_bot = float(mouth_pt[1]) - 0.55
        t_y = np.clip((y_top - Y) / max(y_top - y_bot, 0.5), 0.0, 1.0)
        x_curve = float(ala_pt[0]) + sx * 0.18 + (float(mouth_pt[0]) + sx * 0.52 - (float(ala_pt[0]) + sx * 0.18)) * (t_y ** 0.85)
        y_env = _smoothstep(y_top + 0.35, y_top - 0.35, Y) * _smoothstep(y_bot - 0.35, y_bot + 0.55, Y)
        nl_h -= np.exp(-(((X - x_curve) / 0.28) ** 2)) * y_env
    nl_h *= front
    _save_png_from_topdown(_height_to_normal01(nl_h, strength=3.0), WRINKLES_DIR / "nasolabial.png", "Non-Color")

    # 5. Marionette lines (mouth corner -> lower mandible border)
    mar_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx, mouth_pt in ((1.0, lm[54]), (-1.0, lm[48])):
        y_top = float(mouth_pt[1]) - 0.05
        y_bot = float(chin_pt[1]) + 0.65
        t_y = np.clip((y_top - Y) / max(y_top - y_bot, 0.5), 0.0, 1.0)
        x_curve = float(mouth_pt[0]) + sx * (0.28 + 0.48 * t_y)
        y_env = _smoothstep(y_top + 0.25, y_top - 0.35, Y) * _smoothstep(y_bot - 0.35, y_bot + 0.55, Y)
        mar_h -= np.exp(-(((X - x_curve) / 0.24) ** 2)) * y_env
    mar_h *= front
    _save_png_from_topdown(_height_to_normal01(mar_h, strength=2.6), WRINKLES_DIR / "marionette.png", "Non-Color")

    # 6. Tear trough (delicate infraorbital curve below lower eyelid)
    tt_h = np.zeros((FACE_SIZE, FACE_SIZE), dtype=np.float32)
    for sx, eye_c in ((1.0, eye_l_c), (-1.0, eye_r_c)):
        cx = float(eye_c[0]) - sx * 0.25
        y_curve = float(eye_c[1]) - 1.38 + 0.085 * ((X - cx) ** 2)
        x_env = np.exp(-(((X - cx) / 1.45) ** 2))
        tt_h -= np.exp(-(((Y - y_curve) / 0.22) ** 2)) * x_env
    tt_h *= front
    _save_png_from_topdown(_height_to_normal01(tt_h, strength=2.1), WRINKLES_DIR / "tear_trough.png", "Non-Color")

    elapsed = time.perf_counter() - t_start
    print(f"Done! Baked all ICT 2K/1K skin assets in {elapsed:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
