"""Headless Blender 5.3.1 Cycles CPU baker: 2K ray-traced Ambient Occlusion on FLAME L1 UV layout.

Reads:
  - assets/flame/flame2023_Open.pkl
  - assets/flame/loop_subdiv_L1.npz

Writes:
  - assets/skin/ao.png (2048x2048 grayscale PNG)

Run via:
    "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background --python scripts/blender/bake_skin_assets.py
"""

from __future__ import annotations

import io
from pathlib import Path
import pickle
from typing import Tuple

import bpy
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
FLAME_PATH = BASE_DIR / "assets" / "flame" / "flame2023_Open.pkl"
SUBDIV_PATH = BASE_DIR / "assets" / "flame" / "loop_subdiv_L1.npz"
OUT_AO_PATH = BASE_DIR / "assets" / "skin" / "ao.png"


def _load_flame_template_only(pkl_path: Path) -> np.ndarray:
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

    data = _Unpickler(io.BytesIO(pkl_path.read_bytes()), encoding="latin1").load()
    return np.asarray(data["v_template"], dtype=np.float64)


def _csr_matmul(data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, shape: Tuple[int, int], x: np.ndarray) -> np.ndarray:
    """Pure-NumPy CSR @ dense matmul (avoids scipy dependency inside Blender Python)."""
    n_rows = shape[0]
    out = np.zeros((n_rows, x.shape[1]), dtype=np.float64)
    for r in range(n_rows):
        s, e = int(indptr[r]), int(indptr[r + 1])
        if e > s:
            out[r] = data[s:e] @ x[indices[s:e]]
    return out


def main() -> None:
    v_template = _load_flame_template_only(FLAME_PATH)
    with np.load(SUBDIV_PATH, allow_pickle=False) as d:
        v_hi = _csr_matmul(
            d["S_data"], d["S_indices"], d["S_indptr"],
            tuple(int(x) for x in d["S_shape"]), v_template
        )
        split_v_idx = np.asarray(d["split_v_idx"], dtype=np.int64)
        split_uv = np.asarray(d["split_uv"], dtype=np.float64)
        split_faces = np.asarray(d["split_faces"], dtype=np.int64)

    verts_export = v_hi[split_v_idx]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = False
    scene.render.bake.margin = 16
    scene.render.bake.use_clear = True

    mesh_data = bpy.data.meshes.new("FLAME_L1_AO")
    mesh_data.from_pydata(verts_export.tolist(), [], split_faces.tolist())
    mesh_data.update()

    # Smooth shading for clean AO normals
    for poly in mesh_data.polygons:
        poly.use_smooth = True

    uv_layer = mesh_data.uv_layers.new(name="UVMap")
    mesh_data.uv_layers.active = uv_layer
    for poly in mesh_data.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = mesh_data.loops[loop_idx].vertex_index
            uv_layer.data[loop_idx].uv = (float(split_uv[v_idx, 0]), float(split_uv[v_idx, 1]))

    obj = bpy.data.objects.new("FLAME_L1_AO", mesh_data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Create target 2K image & material
    img = bpy.data.images.new("FLAME_AO_2K", width=2048, height=2048, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    mat = bpy.data.materials.new("AO_Bake_Mat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nodes.active = tex_node
    obj.data.materials.append(mat)

    bpy.ops.object.bake(type="AO")

    OUT_AO_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(OUT_AO_PATH)
    img.file_format = "PNG"
    scene.render.image_settings.color_mode = "BW"
    scene.render.image_settings.color_depth = "8"
    img.save_render(str(OUT_AO_PATH)) if False else img.save()
    print(f"Baked 2K Cycles AO -> {OUT_AO_PATH} ({OUT_AO_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
