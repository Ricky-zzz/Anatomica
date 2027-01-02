"""glTF / trimesh export, UV seam splitting, neck cap, and offscreen rendering helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from config.settings import settings
from src.schema.trait_schema import TraitSchema

logger = logging.getLogger(__name__)

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942


def _json_safe(obj: Any) -> Any:
    """Recursively convert metadata values to JSON-serializable Python types."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def read_glb_json(glb_path: Path) -> Dict[str, Any]:
    """Read and parse the JSON chunk (chunk 0) of a GLB 2.0 binary."""
    data = Path(glb_path).read_bytes()
    if len(data) < 20 or data[:4] != GLB_MAGIC:
        raise ValueError(f"Invalid GLB header in {glb_path}")
    version, total_len = struct.unpack_from("<II", data, 4)
    if version != GLB_VERSION or total_len > len(data):
        raise ValueError(f"Unsupported or truncated GLB v{version} in {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != GLB_CHUNK_JSON:
        raise ValueError(f"First GLB chunk is not JSON in {glb_path}")
    return json.loads(data[20 : 20 + chunk_len].decode("utf-8"))


def export_glb_with_extras(
    trimesh_scene: Any,
    glb_path: Path,
    asset_extras: Optional[Dict[str, Any]] = None,
    morph_targets_by_node: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> bytes:
    """Export a trimesh Scene to GLB 2.0, injecting node/material/asset extras and optional morph targets.

    Uses ``pygltflib`` when embedding morph targets (or falls back to lightweight
    chunk-0 patching if pygltflib is unavailable and no morph targets are requested).
    """
    raw = bytes(trimesh_scene.export(file_type="glb"))
    if len(raw) < 20 or raw[:4] != GLB_MAGIC:
        raise ValueError("trimesh.Scene.export did not produce a valid GLB 2.0 stream")

    # Build metadata lookup by both scene node name and geometry name
    meta_by_name: Dict[str, Dict[str, Any]] = {}
    uv1_by_name: Dict[str, np.ndarray] = {}
    for geom_name, geom in (getattr(trimesh_scene, "geometry", None) or {}).items():
        md = getattr(geom, "metadata", None)
        if isinstance(md, dict) and md:
            if isinstance(md.get("_uv1"), np.ndarray):
                uv1_by_name[str(geom_name)] = np.asarray(md["_uv1"], dtype=np.float32)
            safe_md = {
                str(k): _json_safe(v)
                for k, v in md.items()
                if not str(k).startswith("_") and k != "file_path"
            }
            if safe_md:
                meta_by_name[str(geom_name)] = safe_md

    graph = getattr(trimesh_scene, "graph", None)
    if graph is not None:
        for node_name in list(getattr(graph, "nodes_geometry", [])):
            try:
                _, geom_name = graph[node_name]
                if str(geom_name) in meta_by_name and str(node_name) not in meta_by_name:
                    meta_by_name[str(node_name)] = dict(meta_by_name[str(geom_name)])
                if str(geom_name) in uv1_by_name and str(node_name) not in uv1_by_name:
                    uv1_by_name[str(node_name)] = uv1_by_name[str(geom_name)]
            except Exception:
                continue

    try:
        import pygltflib
    except ImportError:
        pygltflib = None  # type: ignore[assignment]

    if pygltflib is not None:
        gltf = pygltflib.GLTF2.load_from_bytes(raw)
        meshes = gltf.meshes or []
        materials = gltf.materials or []
        mat_tags: Dict[int, set[str]] = {}

        for node in gltf.nodes or []:
            node_name = str(node.name or "")
            mesh_idx = node.mesh
            mesh_name = (
                str(meshes[mesh_idx].name or "")
                if isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes)
                else ""
            )
            extras = meta_by_name.get(node_name) or meta_by_name.get(mesh_name)
            if extras:
                merged = dict(node.extras or {}) if isinstance(node.extras, dict) else {}
                merged.update(extras)
                node.extras = merged
                tag = merged.get("anatomica_material")
                if tag and isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes):
                    for prim in meshes[mesh_idx].primitives or []:
                        m_idx = prim.material
                        if isinstance(m_idx, int) and 0 <= m_idx < len(materials):
                            mat_tags.setdefault(m_idx, set()).add(str(tag))

        for m_idx, tags in mat_tags.items():
            if len(tags) == 1:
                mat_obj = materials[m_idx]
                mat_extras = dict(mat_obj.extras or {}) if isinstance(mat_obj.extras, dict) else {}
                mat_extras["anatomica_material"] = next(iter(tags))
                mat_obj.extras = mat_extras

        if asset_extras:
            cur_asset = dict(gltf.asset.extras or {}) if isinstance(gltf.asset.extras, dict) else {}
            cur_asset.update(_json_safe(asset_extras))
            gltf.asset.extras = cur_asset

        if morph_targets_by_node or uv1_by_name:
            blob = bytearray(gltf.binary_blob() or b"")
            gltf.bufferViews = list(gltf.bufferViews or [])
            gltf.accessors = list(gltf.accessors or [])
            attached_uv1_meshes: set[int] = set()

            if uv1_by_name:
                for node in gltf.nodes or []:
                    node_name = str(node.name or "")
                    mesh_idx = node.mesh
                    if not (isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes)):
                        continue
                    if mesh_idx in attached_uv1_meshes:
                        continue
                    mesh_name = str(meshes[mesh_idx].name or "")
                    uv1_arr = uv1_by_name.get(node_name)
                    if uv1_arr is None:
                        uv1_arr = uv1_by_name.get(mesh_name)
                    if uv1_arr is None:
                        continue
                    mesh = meshes[mesh_idx]
                    if not mesh.primitives:
                        continue
                    prim = mesh.primitives[0]
                    pos_acc_idx = getattr(prim.attributes, "POSITION", None)
                    if pos_acc_idx is None or pos_acc_idx >= len(gltf.accessors):
                        continue
                    expected_count = int(gltf.accessors[pos_acc_idx].count)
                    if uv1_arr.shape != (expected_count, 2):
                        logger.warning(
                            "Skipping _uv1 on '%s': shape %s != (%d, 2)",
                            node_name, uv1_arr.shape, expected_count,
                        )
                        continue
                    # Convert OpenGL bottom-left UV to glTF top-left convention (v' = 1 - v)
                    uv1_gltf = np.empty_like(uv1_arr, dtype=np.float32)
                    uv1_gltf[:, 0] = uv1_arr[:, 0]
                    uv1_gltf[:, 1] = 1.0 - uv1_arr[:, 1]
                    uv1_gltf = np.ascontiguousarray(uv1_gltf, dtype=np.float32)
                    while len(blob) % 4 != 0:
                        blob.append(0)
                    byte_offset = len(blob)
                    raw_uv = uv1_gltf.tobytes()
                    blob.extend(raw_uv)

                    bv_idx = len(gltf.bufferViews)
                    gltf.bufferViews.append(
                        pygltflib.BufferView(
                            buffer=0,
                            byteOffset=byte_offset,
                            byteLength=len(raw_uv),
                            target=pygltflib.ARRAY_BUFFER,
                        )
                    )
                    acc_idx = len(gltf.accessors)
                    gltf.accessors.append(
                        pygltflib.Accessor(
                            bufferView=bv_idx,
                            componentType=pygltflib.FLOAT,
                            count=expected_count,
                            type=pygltflib.VEC2,
                            min=[float(uv1_gltf[:, 0].min()), float(uv1_gltf[:, 1].min())],
                            max=[float(uv1_gltf[:, 0].max()), float(uv1_gltf[:, 1].max())],
                        )
                    )
                    prim.attributes.TEXCOORD_1 = acc_idx
                    m_idx = prim.material
                    if isinstance(m_idx, int) and 0 <= m_idx < len(materials):
                        occ_tex = getattr(materials[m_idx], "occlusionTexture", None)
                        if occ_tex is not None:
                            occ_tex.texCoord = 1
                    attached_uv1_meshes.add(mesh_idx)

            attached_meshes: set[int] = set()

            for node in (gltf.nodes or []) if morph_targets_by_node else ():
                node_name = str(node.name or "")
                mesh_idx = node.mesh
                if not (isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes)):
                    continue
                mesh_name = str(meshes[mesh_idx].name or "")
                targets_map = morph_targets_by_node.get(node_name) or morph_targets_by_node.get(mesh_name)
                if not targets_map or mesh_idx in attached_meshes:
                    continue

                mesh = meshes[mesh_idx]
                if not mesh.primitives:
                    continue
                prim = mesh.primitives[0]
                pos_acc_idx = getattr(prim.attributes, "POSITION", None)
                if pos_acc_idx is None or pos_acc_idx >= len(gltf.accessors):
                    continue
                expected_count = int(gltf.accessors[pos_acc_idx].count)

                prim.targets = list(prim.targets or [])
                target_names: list[str] = []
                for t_name, delta_arr in targets_map.items():
                    delta_f32 = np.ascontiguousarray(delta_arr, dtype=np.float32)
                    if delta_f32.shape != (expected_count, 3):
                        raise ValueError(
                            f"Morph target '{t_name}' on '{node_name}' has shape {delta_f32.shape}, "
                            f"expected ({expected_count}, 3)"
                        )

                    # Use standard glTF 2.0 sparse accessors when >45% of vertices have zero delta.
                    # Drops dense 3.9 MB float32 morph payloads to ~0.4-0.6 MB with native Three.js support.
                    nz_mask = np.any(np.abs(delta_f32) > 1e-5, axis=1)
                    nz_indices = np.flatnonzero(nz_mask)
                    nz_count = int(nz_indices.size)
                    use_sparse = expected_count > 0 and nz_count < int(expected_count * 0.55)

                    if use_sparse:
                        if nz_count == 0:
                            # glTF 2.0 requires sparse.count >= 1; emit a single zero delta at vertex 0.
                            nz_indices = np.array([0], dtype=np.int64)
                            nz_values = np.zeros((1, 3), dtype=np.float32)
                            d_min = [0.0, 0.0, 0.0]
                            d_max = [0.0, 0.0, 0.0]
                        else:
                            nz_values = np.ascontiguousarray(delta_f32[nz_indices], dtype=np.float32)
                            # Full accessor min/max includes implicit zeros at untouched vertices.
                            d_min = [float(min(0.0, float(x))) for x in nz_values.min(axis=0)]
                            d_max = [float(max(0.0, float(x))) for x in nz_values.max(axis=0)]

                        if expected_count <= 65535:
                            idx_arr = np.ascontiguousarray(nz_indices, dtype=np.uint16)
                            idx_comp = pygltflib.UNSIGNED_SHORT
                        else:
                            idx_arr = np.ascontiguousarray(nz_indices, dtype=np.uint32)
                            idx_comp = pygltflib.UNSIGNED_INT

                        while len(blob) % 4 != 0:
                            blob.append(0)
                        idx_off = len(blob)
                        raw_idx = idx_arr.tobytes()
                        blob.extend(raw_idx)
                        idx_bv = len(gltf.bufferViews)
                        gltf.bufferViews.append(
                            pygltflib.BufferView(
                                buffer=0,
                                byteOffset=idx_off,
                                byteLength=len(raw_idx),
                            )
                        )

                        while len(blob) % 4 != 0:
                            blob.append(0)
                        val_off = len(blob)
                        raw_val = nz_values.tobytes()
                        blob.extend(raw_val)
                        val_bv = len(gltf.bufferViews)
                        gltf.bufferViews.append(
                            pygltflib.BufferView(
                                buffer=0,
                                byteOffset=val_off,
                                byteLength=len(raw_val),
                            )
                        )

                        acc_idx = len(gltf.accessors)
                        gltf.accessors.append(
                            pygltflib.Accessor(
                                bufferView=None,
                                byteOffset=None,
                                componentType=pygltflib.FLOAT,
                                count=expected_count,
                                type=pygltflib.VEC3,
                                min=d_min,
                                max=d_max,
                                sparse=pygltflib.Sparse(
                                    count=int(nz_indices.size),
                                    indices=pygltflib.AccessorSparseIndices(
                                        bufferView=idx_bv,
                                        byteOffset=0,
                                        componentType=idx_comp,
                                    ),
                                    values=pygltflib.AccessorSparseValues(
                                        bufferView=val_bv,
                                        byteOffset=0,
                                    ),
                                ),
                            )
                        )
                    else:
                        while len(blob) % 4 != 0:
                            blob.append(0)
                        byte_offset = len(blob)
                        raw_vec = delta_f32.tobytes()
                        blob.extend(raw_vec)

                        bv_idx = len(gltf.bufferViews)
                        gltf.bufferViews.append(
                            pygltflib.BufferView(
                                buffer=0,
                                byteOffset=byte_offset,
                                byteLength=len(raw_vec),
                                target=pygltflib.ARRAY_BUFFER,
                            )
                        )
                        d_min = [float(x) for x in delta_f32.min(axis=0)]
                        d_max = [float(x) for x in delta_f32.max(axis=0)]
                        acc_idx = len(gltf.accessors)
                        gltf.accessors.append(
                            pygltflib.Accessor(
                                bufferView=bv_idx,
                                componentType=pygltflib.FLOAT,
                                count=expected_count,
                                type=pygltflib.VEC3,
                                min=d_min,
                                max=d_max,
                            )
                        )
                    prim.targets.append(pygltflib.Attributes(POSITION=acc_idx))
                    target_names.append(str(t_name))

                if target_names:
                    attached_meshes.add(mesh_idx)
                    mesh.weights = [0.0] * len(target_names)
                    mesh_extras = dict(mesh.extras or {}) if isinstance(mesh.extras, dict) else {}
                    mesh_extras["targetNames"] = target_names
                    mesh.extras = mesh_extras

            while len(blob) % 4 != 0:
                blob.append(0)
            if gltf.buffers:
                gltf.buffers[0].byteLength = len(blob)
            gltf.set_binary_blob(bytes(blob))

        raw_saved = gltf.save_to_bytes()
        out_bytes = b"".join(raw_saved) if isinstance(raw_saved, (list, tuple)) else bytes(raw_saved)
        glb_path = Path(glb_path)
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        glb_path.write_bytes(out_bytes)
        return out_bytes

    if morph_targets_by_node:
        raise RuntimeError("pygltflib is required to export glTF morph targets")

    # Fallback chunk-0 patch when pygltflib is absent and no morph targets are requested
    chunk0_len, chunk0_type = struct.unpack_from("<II", raw, 12)
    if chunk0_type != GLB_CHUNK_JSON:
        raise ValueError("Expected GLB JSON chunk at offset 12")
    gltf_json = json.loads(raw[20 : 20 + chunk0_len].decode("utf-8"))
    trailing_chunks = raw[20 + chunk0_len :]

    meshes = gltf_json.get("meshes") or []
    materials = gltf_json.get("materials") or []
    mat_tags = {}
    for node in gltf_json.get("nodes") or []:
        node_name = str(node.get("name") or "")
        mesh_idx = node.get("mesh")
        mesh_name = (
            str(meshes[mesh_idx].get("name") or "")
            if isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes)
            else ""
        )
        extras = meta_by_name.get(node_name) or meta_by_name.get(mesh_name)
        if extras:
            merged = dict(node.get("extras") or {})
            merged.update(extras)
            node["extras"] = merged
            tag = merged.get("anatomica_material")
            if tag and isinstance(mesh_idx, int) and 0 <= mesh_idx < len(meshes):
                for prim in meshes[mesh_idx].get("primitives") or []:
                    m_idx = prim.get("material")
                    if isinstance(m_idx, int) and 0 <= m_idx < len(materials):
                        mat_tags.setdefault(m_idx, set()).add(str(tag))

    for m_idx, tags in mat_tags.items():
        if len(tags) == 1:
            mat_obj = materials[m_idx]
            mat_extras = dict(mat_obj.get("extras") or {})
            mat_extras["anatomica_material"] = next(iter(tags))
            mat_obj["extras"] = mat_extras

    if asset_extras:
        asset_obj = gltf_json.setdefault("asset", {})
        cur_asset_extras = dict(asset_obj.get("extras") or {})
        cur_asset_extras.update(_json_safe(asset_extras))
        asset_obj["extras"] = cur_asset_extras

    json_bytes = json.dumps(gltf_json, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad_len = (4 - (len(json_bytes) % 4)) % 4
    if pad_len:
        json_bytes += b" " * pad_len

    total_len = 12 + 8 + len(json_bytes) + len(trailing_chunks)
    header = struct.pack("<III", int.from_bytes(GLB_MAGIC, "little"), GLB_VERSION, total_len)
    chunk0_hdr = struct.pack("<II", len(json_bytes), GLB_CHUNK_JSON)
    patched = header + chunk0_hdr + json_bytes + trailing_chunks

    glb_path = Path(glb_path)
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    glb_path.write_bytes(patched)
    return patched


def split_mesh_on_uv_seams_indices(
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute UV-seam vertex split mapping from (faces, vt, ft).

    Returns:
        split_v_idx: (N_split,) int64 mapping each exported vertex to its source vertex index.
        split_uv:    (N_split, 2) float64 UV coordinates per exported vertex.
        split_faces: (F, 3) int64 re-indexed triangle array.
    """
    faces = np.asarray(faces, dtype=np.int64)
    vt = np.asarray(vt, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.int64)
    if faces.shape != ft.shape:
        raise ValueError(f"faces shape {faces.shape} does not match ft shape {ft.shape}")

    v_flat = faces.ravel()
    t_flat = ft.ravel()
    # Pack (vi, ti) pairs into 64-bit keys for deterministic vectorized deduplication
    max_t = int(t_flat.max()) + 1 if len(t_flat) else 1
    pair_keys = v_flat * max_t + t_flat
    _, first_occ, inverse = np.unique(pair_keys, return_index=True, return_inverse=True)
    # Sort by first appearance so vertex order stays close to original mesh order
    order = np.argsort(first_occ)
    inv_remap = np.empty(len(order), dtype=np.int64)
    inv_remap[order] = np.arange(len(order), dtype=np.int64)

    ordered_occ = first_occ[order]
    split_v_idx = v_flat[ordered_occ].astype(np.int64)
    split_uv = vt[t_flat[ordered_occ]].astype(np.float64)
    split_faces = inv_remap[inverse].reshape(-1, 3).astype(np.int64)
    return split_v_idx, split_uv, split_faces


def split_mesh_on_uv_seams(
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    v_colors: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Split mesh vertices across UV seams so every corner has a unique (pos, uv)."""
    split_v_idx, split_uv, split_faces = split_mesh_on_uv_seams_indices(faces, vt, ft)
    verts_out = verts[split_v_idx]
    colors_out = v_colors[split_v_idx] if v_colors is not None else None
    return verts_out, split_faces, split_uv, colors_out


def build_neck_cap_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    skin_rgb: np.ndarray,
) -> Optional[Any]:
    """Build a standalone cap mesh closing the open bottom neck loop."""
    import trimesh

    tmp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    single_rows = trimesh.grouping.group_rows(tmp.edges_sorted, require_count=1)
    if len(single_rows) == 0:
        return None

    b_edges = tmp.edges_sorted[single_rows]
    neck_edges = [e for e in b_edges if verts[e[0], 1] < -0.5 and verts[e[1], 1] < -0.5]
    if not neck_edges:
        return None

    loop_verts = np.unique(np.asarray(neck_edges).ravel())
    cap_center = verts[loop_verts].mean(axis=0)
    cap_center[1] -= 0.02

    # Build compact local cap mesh (avoid mutating head vertex/face topology)
    local_verts = np.vstack([verts[loop_verts], cap_center[None, :]])
    v_to_local = {int(v_id): idx for idx, v_id in enumerate(loop_verts)}
    cap_local_idx = len(loop_verts)

    cap_faces = []
    for a, b in neck_edges:
        la, lb = v_to_local[int(a)], v_to_local[int(b)]
        va, vb = local_verts[la], local_verts[lb]
        normal = np.cross(vb - va, cap_center - va)
        if normal[1] <= 0:
            cap_faces.append([la, lb, cap_local_idx])
        else:
            cap_faces.append([lb, la, cap_local_idx])

    cap_mesh = trimesh.Trimesh(
        vertices=local_verts,
        faces=np.asarray(cap_faces, dtype=np.int64),
        process=False,
    )
    cap_color = np.append(np.asarray(skin_rgb, dtype=np.float64) * 0.88, 255.0)
    cap_mesh.visual.vertex_colors = np.tile(
        np.clip(cap_color, 0, 255).astype(np.uint8),
        (len(local_verts), 1),
    )
    return cap_mesh


def build_head_trimesh(
    verts_export: np.ndarray,
    faces_export: np.ndarray,
    uv_export: Optional[np.ndarray],
    colors_export: Optional[np.ndarray] = None,
    pbr_material: Optional[Any] = None,
) -> Any:
    """Create the FLAME head Trimesh with process=False, UVs (TEXCOORD_0), and optional COLOR_0."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    mesh = trimesh.Trimesh(vertices=verts_export, faces=faces_export, process=False)
    if uv_export is not None:
        mat = pbr_material or PBRMaterial(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            metallicFactor=0.0,
            roughnessFactor=0.85,
        )
        mesh.visual = TextureVisuals(uv=np.asarray(uv_export, dtype=np.float64), material=mat)
        if colors_export is not None:
            rgba_f = (np.clip(colors_export, 0.0, 255.0) / 255.0).astype(np.float32)
            mesh.vertex_attributes["COLOR_0"] = rgba_f
    elif colors_export is not None:
        mesh.visual.vertex_colors = np.clip(colors_export, 0, 255).astype(np.uint8)
    return mesh


def look_at_pose(
    eye: Tuple[float, float, float],
    target: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build a 4x4 camera/light pose matrix looking from eye toward target along -Z."""
    eye_v = np.asarray(eye, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - eye_v
    fwd /= max(np.linalg.norm(fwd), 1e-6)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = right
    pose[:3, 1] = up
    pose[:3, 2] = -fwd
    pose[:3, 3] = eye_v
    return pose


def _extract_rgba_colors(geom: Any) -> Optional[np.ndarray]:
    """Resolve uint8 RGBA vertex colors from either visual.vertex_colors or vertex_attributes['COLOR_0']."""
    v_attrs = getattr(geom, "vertex_attributes", None) or {}
    color_key = "COLOR_0" if "COLOR_0" in v_attrs else ("_COLOR_0" if "_COLOR_0" in v_attrs else None)
    if color_key is not None:
        arr = np.asarray(v_attrs[color_key], dtype=np.float64)
        if arr.max() <= 1.05:
            arr = arr * 255.0
        if arr.shape[1] == 3:
            alpha = np.full((len(arr), 1), 255.0)
            arr = np.hstack([arr, alpha])
        return np.clip(arr, 0, 255).astype(np.uint8)
    try:
        vc = np.asarray(geom.visual.vertex_colors)
        if len(vc) == len(geom.vertices):
            return vc.astype(np.uint8)
    except Exception:
        pass
    # Sample baseColorTexture at vertex UVs for CPU fallback when PBR texture is attached
    mat = getattr(geom.visual, "material", None)
    base_tex = getattr(mat, "baseColorTexture", None)
    uv = getattr(geom.visual, "uv", None)
    if base_tex is not None and uv is not None and len(uv) == len(geom.vertices):
        tex_arr = np.asarray(base_tex.convert("RGBA"), dtype=np.uint8)
        h, w = tex_arr.shape[:2]
        px = np.clip(np.round(uv[:, 0] * (w - 1)).astype(np.int64), 0, w - 1)
        py = np.clip(np.round((1.0 - uv[:, 1]) * (h - 1)).astype(np.int64), 0, h - 1)
        return tex_arr[py, px]
    return None


def _to_pyrender_ready_trimesh(geom: Any) -> Tuple[Any, Optional[str], Optional[float], Optional[bool]]:
    """Prepare trimesh geometry for pyrender and return (geom, alphaMode, alphaCutoff, doubleSided)."""
    import trimesh

    mat = getattr(geom.visual, "material", None)
    alpha_mode = getattr(mat, "alphaMode", None)
    alpha_cutoff = getattr(mat, "alphaCutoff", None)
    double_sided = getattr(mat, "doubleSided", None)
    has_base_tex = getattr(mat, "baseColorTexture", None) is not None
    if has_base_tex:
        return geom, alpha_mode, alpha_cutoff, double_sided
    v_attrs = getattr(geom, "vertex_attributes", None) or {}
    if "COLOR_0" in v_attrs or "_COLOR_0" in v_attrs:
        rgba = _extract_rgba_colors(geom)
        if rgba is not None:
            tmp = trimesh.Trimesh(vertices=geom.vertices, faces=geom.faces, process=False)
            tmp.visual.vertex_colors = rgba
            return tmp, alpha_mode, alpha_cutoff, double_sided
    return geom, alpha_mode, alpha_cutoff, double_sided


def _build_pyrender_scene(
    trimesh_scene: Any,
    camera_eye: Optional[Tuple[float, float, float]] = None,
    camera_target: Optional[Tuple[float, float, float]] = None,
) -> Any:
    import pyrender

    has_pbr_tex = any(
        getattr(getattr(g.visual, "material", None), "baseColorTexture", None) is not None
        for g in trimesh_scene.geometry.values()
    )
    has_shirt = "shirt_bust" in trimesh_scene.geometry
    amb = [0.16, 0.155, 0.155] if has_pbr_tex else [0.24, 0.23, 0.23]
    py_scene = pyrender.Scene(bg_color=[244, 246, 250, 255], ambient_light=amb)

    for name, geom in trimesh_scene.geometry.items():
        render_geom, alpha_mode, alpha_cutoff, double_sided = _to_pyrender_ready_trimesh(geom)
        py_mesh = pyrender.Mesh.from_trimesh(render_geom, smooth=True)
        for prim in py_mesh.primitives:
            if prim.material is not None:
                if alpha_mode == "MASK":
                    prim.material.alphaMode = "MASK"
                    prim.material.alphaCutoff = 0.35 if alpha_cutoff is None else float(alpha_cutoff)
                elif alpha_mode == "BLEND":
                    prim.material.alphaMode = "BLEND"
                if double_sided is not None:
                    prim.material.doubleSided = bool(double_sided)
        py_scene.add(py_mesh, name=name)

    if camera_eye is None:
        camera_eye = (0.0, -0.14, 3.58) if has_shirt else (0.0, -0.04, 3.15)
    if camera_target is None:
        camera_target = (0.0, -0.14, 0.0) if has_shirt else (0.0, -0.04, 0.0)

    camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.2, aspectRatio=1.0)
    cam_pose = look_at_pose(camera_eye, camera_target)
    py_scene.add(camera, pose=cam_pose)

    key_i = 1.78 if has_pbr_tex else 1.05
    fill_i = 0.78 if has_pbr_tex else 0.45
    rim_i = 0.40 if has_pbr_tex else 0.35

    key_pose = look_at_pose((1.4, 1.1, 3.0), (0.0, 0.0, 0.1))
    py_scene.add(pyrender.DirectionalLight(color=[1.0, 0.98, 0.94], intensity=key_i), pose=key_pose)

    fill_pose = look_at_pose((-1.6, 0.35, 2.8), (0.0, 0.0, 0.1))
    py_scene.add(pyrender.DirectionalLight(color=[0.96, 0.97, 1.0], intensity=fill_i), pose=fill_pose)

    rim_pose = look_at_pose((0.2, 2.2, 1.2), (0.0, 0.1, 0.0))
    py_scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=rim_i), pose=rim_pose)
    return py_scene


def render_scene_offscreen(
    trimesh_scene: Any,
    output_path: Path,
    glb_path: Optional[Path] = None,
    backend: Optional[str] = None,
    size: Optional[int] = None,
    lighting_mode: str = "clinical",
) -> str:
    """Frontal clinical/studio render: Playwright + Three.js PBR with pyrender/CPU fallbacks.

    Returns the backend identifier actually used:
    ``"playwright_three"``, ``"pyrender"``, or ``"cpu_smooth"``.
    """
    resolved_backend = (backend or settings.arm2_offscreen_backend or "auto").strip().lower()
    resolved_size = int(size if size is not None else settings.arm2_render_size)

    if resolved_backend in {"auto", "web"} and glb_path is not None and Path(glb_path).exists():
        try:
            from src.renderers.web_capture import capture_glb_png

            capture_glb_png(
                Path(glb_path),
                Path(output_path),
                size=resolved_size,
                lighting_mode=lighting_mode,
            )
            return "playwright_three"
        except Exception as exc:
            logger.warning(
                f"Playwright/Three.js offscreen capture failed ({exc}); falling back to pyrender."
            )

    try:
        import pyrender

        py_scene = _build_pyrender_scene(trimesh_scene)
        r = pyrender.OffscreenRenderer(resolved_size, resolved_size)
        try:
            color, _ = r.render(py_scene)
        finally:
            r.delete()

        Image.fromarray(color).save(output_path, "PNG")
        return "pyrender"
    except Exception as exc:
        logger.warning(f"pyrender offscreen failed ({exc}); using CPU smooth-shader fallback.")
        render_cpu_smooth(trimesh_scene, output_path, size=min(resolved_size, 512))
        return "cpu_smooth"


def render_scene_multiview(trimesh_scene: Any, size: int = 384) -> Dict[str, Image.Image]:
    """Render front, left 3/4, and right 3/4 views for QA inspection."""
    import pyrender

    has_shirt = "shirt_bust" in trimesh_scene.geometry
    y_c = -0.14 if has_shirt else -0.04
    z_dist = 3.58 if has_shirt else 3.15
    views = {
        "front": (0.0, y_c, z_dist),
        "left_3q": (z_dist * 0.56, y_c + 0.06, z_dist * 0.83),
        "right_3q": (-z_dist * 0.56, y_c + 0.06, z_dist * 0.83),
    }
    images: Dict[str, Image.Image] = {}
    r = pyrender.OffscreenRenderer(size, size)
    try:
        for view_name, eye in views.items():
            py_scene = _build_pyrender_scene(trimesh_scene, camera_eye=eye, camera_target=(0.0, y_c, 0.0))
            col, _ = r.render(py_scene)
            images[view_name] = Image.fromarray(col)
    finally:
        r.delete()
    return images


def render_cpu_smooth(trimesh_scene: Any, output_path: Path, size: int = 512) -> None:
    """Pure-NumPy smooth vertex-normal + Blinn-Phong Z-buffer rasterizer (CPU-only fallback)."""
    import trimesh

    all_v, all_f, all_c = [], [], []
    offset = 0
    for _name, geom in trimesh_scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        v = np.asarray(geom.vertices, dtype=np.float64)
        f = np.asarray(geom.faces, dtype=np.int64)
        rgba = _extract_rgba_colors(geom)
        c = rgba[:, :3].astype(np.float64) if rgba is not None else np.full((len(v), 3), 200.0)
        all_v.append(v)
        all_f.append(f + offset)
        all_c.append(c)
        offset += len(v)
    if not all_v:
        raise RuntimeError("CPU fallback: empty scene")
    V = np.vstack(all_v)
    F = np.vstack(all_f)
    C = np.vstack(all_c) / 255.0

    eye = np.array([0.0, -0.04, 3.15])
    focal = (size * 0.5) / np.tan((np.pi / 4.2) * 0.5)
    rel = V - eye
    depth = np.maximum(-rel[:, 2], 1e-6)
    px = (rel[:, 0] / depth * focal + size * 0.5).astype(np.float64)
    py = (-rel[:, 1] / depth * focal + size * 0.5).astype(np.float64)

    N = np.zeros_like(V)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    area = np.linalg.norm(fn, axis=1, keepdims=True)
    fn /= np.maximum(area, 1e-12)
    for k in range(3):
        np.add.at(N, F[:, k], fn * area.ravel()[:, None])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    key_d = np.array([0.42, 0.35, -0.93]); key_d /= np.linalg.norm(key_d)
    fill_d = np.array([-0.5, 0.12, -0.86]); fill_d /= np.linalg.norm(fill_d)
    rim_d = np.array([0.06, 0.7, -0.71]); rim_d /= np.linalg.norm(rim_d)
    view_d = np.array([0.0, 0.0, -1.0])
    n_dot_k = np.clip(N @ key_d * -1.0, 0.0, 1.0)
    n_dot_f = np.clip(N @ fill_d * -1.0, 0.0, 1.0)
    n_dot_r = np.clip(N @ rim_d * -1.0, 0.0, 1.0)
    diffuse = 0.26 + 0.48 * n_dot_k + 0.18 * n_dot_f + 0.12 * n_dot_r
    half_v = (key_d * -1.0 + view_d * -1.0)
    half_v /= max(np.linalg.norm(half_v), 1e-6)
    spec = np.clip(N @ half_v, 0.0, 1.0) ** 42.0
    wet = np.clip((C.mean(axis=1) - 0.72) / 0.28, 0.0, 1.0)
    shaded = C * diffuse[:, None] + (0.10 + 0.55 * wet)[:, None] * spec[:, None]
    shaded = np.clip(shaded, 0.0, 1.0)

    img = np.full((size, size, 3), 244.0 / 255.0)
    zbuf = np.full((size, size), np.inf)
    tri_px = px[F]
    tri_py = py[F]
    z_tri = depth[F].mean(axis=1)
    order = np.argsort(z_tri)[::-1]
    for ti in order:
        xs = tri_px[ti]; ys = tri_py[ti]
        minx, maxx = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), size - 1))
        miny, maxy = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), size - 1))
        if maxx < minx or maxy < miny:
            continue
        denom = ((ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2]))
        if abs(denom) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(minx, maxx + 1), np.arange(miny, maxy + 1))
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / denom
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue
        z = w0 * depth[F[ti, 0]] + w1 * depth[F[ti, 1]] + w2 * depth[F[ti, 2]]
        sub = zbuf[miny:maxy + 1, minx:maxx + 1]
        upd = inside & (z < sub)
        if not np.any(upd):
            continue
        col = w0[..., None] * shaded[F[ti, 0]] + w1[..., None] * shaded[F[ti, 1]] + w2[..., None] * shaded[F[ti, 2]]
        region = img[miny:maxy + 1, minx:maxx + 1]
        region[upd] = col[upd]
        sub[upd] = z[upd]

    Image.fromarray((img * 255.0).astype(np.uint8)).save(output_path, "PNG")


def render_schematic_mesh(schema: TraitSchema, params: Dict[str, Any], output_path: Path) -> None:
    """Fallback schematic diagram if OpenGL offscreen context is unavailable."""
    img = Image.new("RGB", (512, 512), color=(20, 24, 30))
    draw = ImageDraw.Draw(img)

    draw.rectangle([(20, 20), (492, 492)], outline=(50, 180, 120), width=3)
    draw.text((40, 40), "ARM 2: PARAMETRIC 3D (SCHEMATIC FALLBACK)", fill=(50, 220, 150))
    draw.text((40, 80), f"Skin Base: {schema.skin_tone.value} RGB: {params['base_albedo_rgb']}", fill=(200, 200, 200))

    draw.ellipse([(156, 110), (356, 380)], outline=(80, 120, 160), width=2)
    draw.line([(190, 210), (240, 210)], fill=(120, 180, 240), width=2)
    draw.line([(270, 210), (320, 210)], fill=(120, 180, 240), width=2)
    draw.line([(220, 310), (290, 310)], fill=(120, 180, 240), width=2)

    y = 390
    active_tints = [f"{k}={v:.2f}" for k, v in params["material_tints"].items() if v > 0]
    active_shapes = [f"{k}={v:.2f}" for k, v in params["blendshape_weights"].items() if v > 0]
    draw.text((40, y), f"Tints: {', '.join(active_tints) or 'none'}", fill=(240, 240, 180))
    draw.text((40, y + 22), f"Blendshapes: {', '.join(active_shapes) or 'none'}", fill=(180, 240, 240))
    img.save(output_path, "PNG")
