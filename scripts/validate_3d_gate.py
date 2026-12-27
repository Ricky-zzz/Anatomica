"""Dual 3D Verification Gate for Anatomica Arm 2 (v3 ICT-FaceKit default; v2 FLAME supported).

Branch A — Deterministic Integrity & Performance Checks:
  1. Zero vertex drift across PBR / attachments / morph stages (0.0 mm).
  2. glTF 2.0 round-trip integrity (pygltflib + trimesh process=False, UVs, PBR textures,
     all 15 ICT FACS morph targets [or 13 FLAME targets in v2], node extras, rig metadata,
     deterministic GLB SHA-256).
  3. Unilateral asymmetry parity (right ptosis, right facial_droop + CN VII gains,
     and right custom_cues swelling in v3).
  4. CIELAB Monk 1-10 calibration (texture mean dE00 < 0.5, optional rendered cheek mean dE00 < 3.5).
  5. Live WebGL2 performance & warm Playwright PNG capture latency (< 1000 ms) [v3].

Branch B — Perceptual Face Realism Benchmark (CPU pyiqa topiq_nr-face):
  - Paired comparison across matching v1 vs v2 vs v3 grid PNGs (plus any non-mock Arm 1 PNGs),
    requiring v3_mean > v2_mean (> 0.7479) and v3_mean > v1_mean (> 0.6808).

Usage:
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py --fast-monk
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py --engine v2 --fast-monk
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from PIL import Image
import pygltflib
import trimesh

from src.renderers.flame import (
    MONK_PALETTE,
    MORPH_TARGET_NAMES,
    build_clinical_animation_profile,
    ciede2000,
    compose_skin_pbr,
    load_flame_masks,
    load_flame_model,
    map_schema_to_parameters,
    srgb_to_lab,
)
from src.renderers.flame.skin_pbr import SKIN_ASSETS_DIR
from src.renderers.ict import (
    ICT_MORPH_TARGET_NAMES,
    build_ict_scene,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    load_ict_model,
)
from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import benchmark_glb_fps, capture_glb_png
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    CustomCue,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
from src.utils.iqa import is_iqa_available, resolve_topiq_face_metric, score_topiq_nr_face


def _head_verts_from_glb(glb_path: Path, node_name: str) -> np.ndarray:
    sc = trimesh.load(glb_path, process=False)
    return np.asarray(sc.geometry[sc.graph[node_name][1]].vertices, dtype=np.float64)


def check_zero_vertex_drift(tmp_dir: Path, engine: str = "v3") -> Dict[str, Any]:
    """Verify PBR textures, attachments, and morphs add strictly 0.0 mm rest-pose vertex drift."""
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.GERIATRIC,
        age_years=76.0,
        skin_tone=MonkSkinTone.MONK_05,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT),
            ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera"),
        ],
    )
    head_node = "M_Face" if engine == "v3" else "flame_head"
    tex_size = 1024 if engine == "v3" else None

    r_full = ParametricRenderer(
        engine=engine,
        enable_pbr=True,
        enable_attachments=True,
        enable_morphs=True,
        texture_size=tex_size,
        offscreen_backend="pyrender",
        render_size=256,
    )
    r_no_pbr = ParametricRenderer(
        engine=engine,
        enable_pbr=False,
        enable_attachments=True,
        enable_morphs=True,
        texture_size=tex_size,
        offscreen_backend="pyrender",
        render_size=256,
    )
    r_no_att = ParametricRenderer(
        engine=engine,
        enable_pbr=True,
        enable_attachments=False,
        enable_morphs=True,
        texture_size=tex_size,
        offscreen_backend="pyrender",
        render_size=256,
    )
    r_no_morph = ParametricRenderer(
        engine=engine,
        enable_pbr=True,
        enable_attachments=True,
        enable_morphs=False,
        texture_size=tex_size,
        offscreen_backend="pyrender",
        render_size=256,
    )

    res_full = r_full.render(schema, tmp_dir / "drift_full.png")
    res_pbr = r_no_pbr.render(schema, tmp_dir / "drift_no_pbr.png")
    res_att = r_no_att.render(schema, tmp_dir / "drift_no_att.png")
    res_morph = r_no_morph.render(schema, tmp_dir / "drift_no_morph.png")

    v_full = _head_verts_from_glb(Path(res_full.metadata["glb_path"]), head_node)
    d_pbr = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_pbr.metadata["glb_path"]), head_node))))
    d_att = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_att.metadata["glb_path"]), head_node))))
    d_morph = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_morph.metadata["glb_path"]), head_node))))

    passed = (d_pbr == 0.0) and (d_att == 0.0) and (d_morph == 0.0)
    return {
        "passed": passed,
        "engine": engine,
        "head_node": head_node,
        "pbr_drift_max": d_pbr,
        "attachments_drift_max": d_att,
        "morphs_drift_max": d_morph,
    }


def check_gltf_roundtrip(tmp_dir: Path, engine: str = "v3") -> Dict[str, Any]:
    """Verify deterministic GLB SHA-256, pygltflib & trimesh round-trip, UVs, PBR maps, and morph targets."""
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT),
            ClinicalSign(sign="diaphoresis", severity=Severity.MODERATE, region="forehead"),
        ],
    )
    renderer = ParametricRenderer(engine=engine, offscreen_backend="pyrender", render_size=256)
    res_a = renderer.render(schema, tmp_dir / "rt_a.png")
    res_b = renderer.render(schema, tmp_dir / "rt_b.png")
    glb_a = Path(res_a.metadata["glb_path"])
    glb_b = Path(res_b.metadata["glb_path"])

    sha_a = hashlib.sha256(glb_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(glb_b.read_bytes()).hexdigest()
    deterministic = sha_a == sha_b

    g = pygltflib.GLTF2.load(str(glb_a))
    sc = trimesh.load(glb_a, process=False)

    head_node = "M_Face" if engine == "v3" else "flame_head"
    expected_targets = list(ICT_MORPH_TARGET_NAMES) if engine == "v3" else list(MORPH_TARGET_NAMES)
    head_geom = sc.geometry[sc.graph[head_node][1]]
    n_verts = int(len(head_geom.vertices))
    n_faces = int(len(head_geom.faces))
    uv = getattr(head_geom.visual, "uv", None)
    uv_ok = uv is not None and len(uv) == n_verts and float(uv.min()) >= -1e-4 and float(uv.max()) <= 1.0001

    mesh_by_node = {n.name: g.meshes[n.mesh] for n in g.nodes if n.mesh is not None}
    if engine == "v3":
        required_tagged = {
            "M_Face",
            "M_BackHead",
            "M_Teeth",
            "M_GumsTongue",
            "M_ScleraLeft",
            "M_IrisLeft",
            "M_EyeLashes",
            "M_EyeOcclusion",
            "eye_cornea_left",
            "eyebrow_cards",
            "hair_cards",
            "shirt_bust",
        }
        present_tagged = {
            n.name
            for n in g.nodes
            if n.name in required_tagged and (n.extras or {}).get("anatomica_material") is not None
        }
        node_extras_ok = present_tagged == required_tagged
        geom_count_ok = n_verts == 9547 and n_faces == 18460
    else:
        node_extras_ok = all(
            (n.extras or {}).get("anatomica_material") is not None
            for n in g.nodes
            if n.name in {"flame_head", "neck_skin_bridge", "shirt_bust", "eyelashes", "eye_cornea_left", "sweat_0"}
        )
        geom_count_ok = n_verts >= 20000 and n_faces == 39904

    head_mesh_gltf = mesh_by_node[head_node]
    target_names = (head_mesh_gltf.extras or {}).get("targetNames") or []
    targets_ok = target_names == expected_targets and len(head_mesh_gltf.primitives[0].targets) == len(expected_targets)

    accessors_ok = True
    for t in head_mesh_gltf.primitives[0].targets:
        pos_idx = t["POSITION"] if isinstance(t, dict) else t.POSITION
        acc = g.accessors[pos_idx]
        if acc.count != n_verts or acc.min is None or acc.max is None:
            accessors_ok = False
            break

    glb_raw = glb_a.read_bytes()
    pbr_tags_ok = all(
        tag in glb_raw
        for tag in (b"baseColorTexture", b"normalTexture", b"metallicRoughnessTexture", b"occlusionTexture")
    )
    rig_ok = bool(((g.asset.extras or {}).get("anatomica_rig") or {}).get("smile_right_gain", 1.0) < 0.25)

    passed = all(
        [
            res_a.error is None,
            deterministic,
            geom_count_ok,
            uv_ok,
            node_extras_ok,
            targets_ok,
            accessors_ok,
            pbr_tags_ok,
            rig_ok,
        ]
    )
    return {
        "passed": passed,
        "engine": engine,
        "glb_sha256": sha_a,
        "deterministic": deterministic,
        "head_node": head_node,
        "head_vertices": n_verts,
        "head_faces": n_faces,
        "uv_ok": uv_ok,
        "node_extras_ok": node_extras_ok,
        "morph_targets_count": len(target_names),
        "accessors_ok": accessors_ok,
        "pbr_tags_ok": pbr_tags_ok,
        "rig_ok": rig_ok,
    }


def check_unilateral_asymmetry(engine: str = "v3") -> Dict[str, Any]:
    """Verify unilateral clinical geometry deltas & CN VII / ptosis animation gains."""
    s_base = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04, signs=[])

    if engine == "v3":
        ict = load_ict_model()
        sc_base, _ = build_ict_scene(
            s_base, model=ict, enable_pbr=False, enable_attachments=False, enable_morphs=False
        )
        v_base = np.asarray(sc_base.geometry["M_Face"].vertices, dtype=np.float64)
        lashes_base = np.asarray(sc_base.geometry["M_EyeLashes"].vertices, dtype=np.float64)

        # 1. Right ptosis -> right upper lashes drop significantly, left stays 0
        s_ptosis_r = s_base.model_copy(
            update={
                "signs": [ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)]
            }
        )
        sc_pt, meta_pt = build_ict_scene(
            s_ptosis_r, model=ict, enable_pbr=False, enable_attachments=False, enable_morphs=False
        )
        lashes_pt = np.asarray(sc_pt.geometry["M_EyeLashes"].vertices, dtype=np.float64)
        dy_lash = lashes_pt[:, 1] - lashes_base[:, 1]
        lash_r_mean = float(dy_lash[lashes_base[:, 0] < -0.05].mean())
        lash_l_max = float(np.max(np.abs(dy_lash[lashes_base[:, 0] > 0.05])))
        rig_pt = meta_pt["clinical_rig"]

        # 2. Right facial droop -> right lower face/mouth drops >> left, CN VII smile_right_gain < 0.25
        s_droop_r = s_base.model_copy(
            update={
                "signs": [ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)]
            }
        )
        sc_dr, meta_dr = build_ict_scene(
            s_droop_r, model=ict, enable_pbr=False, enable_attachments=False, enable_morphs=False
        )
        v_dr = np.asarray(sc_dr.geometry["M_Face"].vertices, dtype=np.float64)
        dy_head = v_dr[:, 1] - v_base[:, 1]
        mouth_r_min = float(dy_head[v_base[:, 0] < -0.08].min())
        mouth_l_max = float(np.max(np.abs(dy_head[v_base[:, 0] > 0.08])))
        droop_ratio = abs(mouth_r_min) / max(mouth_l_max, 1e-6)
        rig_dr = meta_dr["clinical_rig"]
        rig_asym = (
            rig_dr["smile_left_gain"] == 1.0
            and rig_dr["smile_right_gain"] < 0.25
            and rig_pt["blink_left_gain"] == 1.0
            and rig_pt["blink_right_gain"] < 0.70
        )

        # 3. Unilateral custom_cues swelling on patient RIGHT cheek (-X)
        s_swell_r = s_base.model_copy(
            update={
                "custom_cues": [
                    CustomCue(
                        id="right_cheek_swelling",
                        description="swollen right cheek",
                        category="swelling",
                        region="cheek",
                        laterality=Laterality.RIGHT,
                        severity=Severity.MODERATE,
                    )
                ]
            }
        )
        sc_sw, _ = build_ict_scene(
            s_swell_r, model=ict, enable_pbr=False, enable_attachments=False, enable_morphs=False
        )
        v_sw = np.asarray(sc_sw.geometry["M_Face"].vertices, dtype=np.float64)
        disp_sw = np.linalg.norm(v_sw - v_base, axis=1)
        sw_r_max = float(disp_sw[v_base[:, 0] < -0.08].max())
        sw_l_max = float(disp_sw[v_base[:, 0] > 0.08].max())
        sw_ratio = sw_r_max / max(sw_l_max, 1e-6)

        passed = (
            (lash_r_mean < -0.010)
            and (lash_l_max < 1e-3)
            and (mouth_r_min < -0.03)
            and (droop_ratio > 12.0)
            and (sw_r_max > 0.02)
            and (sw_ratio > 15.0)
            and rig_asym
        )
        return {
            "passed": passed,
            "engine": "v3",
            "ptosis_right_lash_mean_dy": round(lash_r_mean, 5),
            "ptosis_left_lash_max_abs_dy": round(lash_l_max, 6),
            "droop_right_min_dy": round(mouth_r_min, 5),
            "droop_left_max_abs_dy": round(mouth_l_max, 6),
            "droop_r_over_l_ratio": round(droop_ratio, 1),
            "custom_swelling_r_over_l_ratio": round(sw_ratio, 1),
            "droop_smile_right_gain": rig_dr["smile_right_gain"],
            "droop_smile_left_gain": rig_dr["smile_left_gain"],
        }

    # Legacy v2 FLAME branch
    r = ParametricRenderer(engine="v2")
    flame_path = r._resolve_flame_path()
    flame_data = load_flame_model(flame_path)

    sc_base, _ = r._build_flame_scene(flame_path, s_base, r.map_schema_to_parameters(s_base))
    v_base = np.asarray(sc_base.geometry["flame_head"].vertices)
    lashes_base = np.asarray(sc_base.geometry["eyelashes"].vertices)

    s_ptosis_r = s_base.model_copy(
        update={"signs": [ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)]}
    )
    sc_pt, _ = r._build_flame_scene(flame_path, s_ptosis_r, r.map_schema_to_parameters(s_ptosis_r))
    lashes_pt = np.asarray(sc_pt.geometry["eyelashes"].vertices)
    dy_lash = lashes_pt[:, 1] - lashes_base[:, 1]
    lash_r_mean = float(dy_lash[lashes_base[:, 0] < -0.05].mean())
    lash_l_max = float(np.max(np.abs(dy_lash[lashes_base[:, 0] > 0.05])))

    s_droop_r = s_base.model_copy(
        update={"signs": [ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)]}
    )
    p_dr = r.map_schema_to_parameters(s_droop_r)
    sc_dr, meta_dr = r._build_flame_scene(flame_path, s_droop_r, p_dr)
    v_dr = np.asarray(sc_dr.geometry["flame_head"].vertices)
    dy_head = v_dr[:, 1] - v_base[:, 1]
    mouth_r_min = float(dy_head[v_base[:, 0] < -0.05].min())
    mouth_l_max = float(np.max(np.abs(dy_head[v_base[:, 0] > 0.05])))
    droop_ratio = abs(mouth_r_min) / max(mouth_l_max, 1e-6)

    rig_dr = meta_dr.get("clinical_rig") or build_clinical_animation_profile(
        s_droop_r, p_dr, flame_data["v_template"] * flame_data["neutral_scale"], flame_data
    )
    rig_asym = rig_dr["smile_left_gain"] == 1.0 and rig_dr["smile_right_gain"] < 0.25

    passed = (lash_r_mean < -0.015) and (lash_l_max < 1e-4) and (mouth_r_min < -0.04) and (droop_ratio > 20.0) and rig_asym
    return {
        "passed": passed,
        "engine": "v2",
        "ptosis_right_lash_mean_dy": round(lash_r_mean, 5),
        "ptosis_left_lash_max_abs_dy": round(lash_l_max, 6),
        "droop_right_min_dy": round(mouth_r_min, 5),
        "droop_left_max_abs_dy": round(mouth_l_max, 6),
        "droop_r_over_l_ratio": round(droop_ratio, 1),
        "droop_smile_right_gain": rig_dr["smile_right_gain"],
        "droop_smile_left_gain": rig_dr["smile_left_gain"],
    }


def _project_ict_cheek_pixels(
    ict: Any,
    verts_cm: np.ndarray,
    img_size: int,
    has_shirt: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project ICT mid-cheek vertices through the exact frontal Three.js viewer camera."""
    cam_pos = np.array([0.0, -0.14 if has_shirt else -0.04, 3.58 if has_shirt else 3.15], dtype=np.float64)
    fov_deg = 180.0 / 4.2
    face_v = ict.submeshes["M_Face"].orig_v
    xyz_cm = verts_cm[face_v]
    chk_mask = (
        (np.abs(xyz_cm[:, 0]) > 2.6)
        & (np.abs(xyz_cm[:, 0]) < 5.0)
        & (xyz_cm[:, 1] > -1.4)
        & (xyz_cm[:, 1] < 1.2)
        & (xyz_cm[:, 2] > 7.8)
    )
    pts_v = ict.to_viewer_space(xyz_cm[chk_mask]).astype(np.float64)
    rel = pts_v - cam_pos[None, :]
    depth = np.maximum(-rel[:, 2], 1e-6)
    focal = (img_size * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    px = np.clip(np.round(rel[:, 0] / depth * focal + img_size * 0.5).astype(np.int32), 0, img_size - 1)
    py = np.clip(np.round(-rel[:, 1] / depth * focal + img_size * 0.5).astype(np.int32), 0, img_size - 1)
    return px, py


def check_monk_calibration(tmp_dir: Path, fast: bool = False, engine: str = "v3") -> Dict[str, Any]:
    """Verify CIELAB Monk 1-10 cheek fidelity (texture-space always, rendered optional for speed)."""
    if engine == "v3":
        ict = load_ict_model()
        base_schema = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADULT,
            age_years=28.0,
            skin_tone=MonkSkinTone.MONK_04,
            skin_tone_specified=True,
            signs=[],
        )
        shape = evaluate_demographic_shape(ict, schema=base_schema, age_years=28.0)
        renderer = None if fast else ParametricRenderer(engine="v3", render_size=512)
        tex_des: List[float] = []
        ren_des: List[float] = []

        for tone in MonkSkinTone:
            schema = base_schema.model_copy(update={"skin_tone": tone})
            pbr = compose_ict_skin_pbr(schema, age_years=28.0, face_resolution=1024, backhead_resolution=512, use_cache=True)
            tex_des.append(float(pbr.texture_de00))

            if renderer is not None:
                out_png = tmp_dir / f"monk_{tone.value}.png"
                renderer.render(schema, out_png)
                with Image.open(out_png) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                px, py = _project_ict_cheek_pixels(ict, shape.verts_cm, arr.shape[0], has_shirt=True)
                samples = [
                    arr[max(0, y - 1) : min(arr.shape[0], y + 2), max(0, x - 1) : min(arr.shape[1], x + 2)].reshape(-1, 3)
                    for x, y in zip(px, py)
                ]
                ren_lab = srgb_to_lab(np.concatenate(samples, axis=0)).mean(axis=0)
                target_rgb = np.array(MONK_PALETTE[tone.value], dtype=np.float32) / 255.0
                target_lab = srgb_to_lab(target_rgb[None, :])[0]
                ren_des.append(float(ciede2000(target_lab, ren_lab)))

        tex_mean = float(np.mean(tex_des))
        tex_max = float(np.max(tex_des))
        passed = (tex_mean < 0.5) and (tex_max < 1.0)
        result: Dict[str, Any] = {
            "passed": passed,
            "engine": "v3",
            "fast_mode": fast,
            "texture_mean_de00": round(tex_mean, 3),
            "texture_max_de00": round(tex_max, 3),
        }
        if ren_des:
            ren_mean = float(np.mean(ren_des))
            ren_max = float(np.max(ren_des))
            result["rendered_mean_de00"] = round(ren_mean, 3)
            result["rendered_max_de00"] = round(ren_max, 3)
            result["passed"] = bool(passed and ren_mean < 3.5 and ren_max <= 6.5)
        return result

    # Legacy v2 FLAME branch
    with Image.open(SKIN_ASSETS_DIR / "masks" / "cheek_ref.png") as im:
        cheek_ref = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127

    renderer = None if fast else ParametricRenderer(engine="v2", render_size=512)
    tex_des = []
    ren_des = []

    for tone in MonkSkinTone:
        schema = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADULT,
            age_years=35.0,
            skin_tone=tone,
            skin_tone_specified=True,
            signs=[],
        )
        params = map_schema_to_parameters(schema)
        pbr = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024)
        target_rgb = np.array(MONK_PALETTE[tone.value], dtype=np.float32) / 255.0
        target_lab = srgb_to_lab(target_rgb[None, :])[0]

        tex_lab = srgb_to_lab(np.asarray(pbr.albedo, dtype=np.float32)[cheek_ref] / 255.0).mean(axis=0)
        tex_des.append(float(ciede2000(target_lab, tex_lab)))

        if renderer is not None:
            out_png = tmp_dir / f"monk_{tone.value}.png"
            renderer.render(schema, out_png)
            with Image.open(out_png) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            h_im, w_im = arr.shape[:2]
            y0, y1 = int(round(230.0 / 512.0 * h_im)), int(round(260.0 / 512.0 * h_im))
            xl0, xl1 = int(round(206.0 / 512.0 * w_im)), int(round(228.0 / 512.0 * w_im))
            xr0, xr1 = int(round(284.0 / 512.0 * w_im)), int(round(306.0 / 512.0 * w_im))
            roi = np.concatenate([arr[y0:y1, xl0:xl1].reshape(-1, 3), arr[y0:y1, xr0:xr1].reshape(-1, 3)], axis=0)
            ren_lab = srgb_to_lab(roi).mean(axis=0)
            ren_des.append(float(ciede2000(target_lab, ren_lab)))

    tex_mean = float(np.mean(tex_des))
    tex_max = float(np.max(tex_des))
    passed = (tex_mean < 1.0) and (tex_max < 1.5)
    result = {
        "passed": passed,
        "engine": "v2",
        "fast_mode": fast,
        "texture_mean_de00": round(tex_mean, 3),
        "texture_max_de00": round(tex_max, 3),
    }
    if ren_des:
        ren_mean = float(np.mean(ren_des))
        ren_max = float(np.max(ren_des))
        result["rendered_mean_de00"] = round(ren_mean, 3)
        result["rendered_max_de00"] = round(ren_max, 3)
        result["passed"] = bool(passed and ren_mean <= 5.0 and ren_max <= 6.5)
    return result


def check_performance_and_fps(tmp_dir: Path, engine: str = "v3") -> Dict[str, Any]:
    """Verify warm Playwright offscreen capture < 1000 ms and live WebGL2 FPS (~60 FPS)."""
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADOLESCENT,
        age_years=16.0,
        skin_tone=MonkSkinTone.MONK_03,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL),
            ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
        ],
    )
    renderer = ParametricRenderer(engine=engine, offscreen_backend="web", render_size=1024)
    # First capture warms up Playwright Chromium + Three.js page
    res_warm = renderer.render(schema, tmp_dir / "perf_warmup.png")
    glb_path = Path(res_warm.metadata["glb_path"])

    # Second capture measures true warm Playwright PNG latency
    t0 = time.perf_counter()
    cap = capture_glb_png(glb_path, tmp_dir / "perf_measured.png", size=1024)
    warm_capture_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    fps_info = benchmark_glb_fps(glb_path, size=1024, frames=90)
    fps = float(fps_info.get("fps") or 0.0)
    webgl_errors = list(fps_info.get("webglErrors") or [])

    passed = (res_warm.error is None) and (warm_capture_ms < 1000.0) and (fps >= 50.0) and (len(webgl_errors) == 0)
    return {
        "passed": passed,
        "engine": engine,
        "warm_capture_ms": warm_capture_ms,
        "fps": round(fps, 1),
        "gl_renderer": cap.get("gl_renderer") or fps_info.get("glRenderer"),
        "webgl_error_count": len(webgl_errors),
    }


def _summarize_scores(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(vals),
        "mean": round(float(statistics.mean(vals)), 4),
        "median": round(float(statistics.median(vals)), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
    }


def run_branch_b_iqa(
    v1_dir: Path = BASE_DIR / "results" / "grids" / "v1",
    v2_dir: Path = BASE_DIR / "results" / "grids" / "v2",
    v3_dir: Optional[Path] = BASE_DIR / "results" / "grids" / "v3",
    arm1_dir: Path = BASE_DIR / "results" / "arm1",
    engine: str = "v3",
) -> Dict[str, Any]:
    """Score perceptual facial quality via pyiqa topiq_nr-face across v1, v2, v3, and Arm 1 renders."""
    if not is_iqa_available():
        return {"available": False, "passed": False, "reason": "pyiqa/torch not installed"}

    metric_name = resolve_topiq_face_metric()
    use_v3 = (engine == "v3") and (v3_dir is not None) and v3_dir.exists()

    paired_rel_paths: List[Path] = []
    if v1_dir.exists() and v2_dir.exists():
        for sub in ("archetypes", "signs", "monk"):
            s1 = v1_dir / sub
            if not s1.exists():
                continue
            for p1 in sorted(s1.glob("*.png")):
                rel = Path(sub) / p1.name
                if (v2_dir / rel).exists() and (not use_v3 or (v3_dir / rel).exists()):  # type: ignore[operator]
                    paired_rel_paths.append(rel)

    v1_scores: List[float] = []
    v2_scores: List[float] = []
    v3_scores: List[float] = []
    paired_rows: List[Dict[str, Any]] = []

    for rel in paired_rel_paths:
        s_v1 = score_topiq_nr_face(v1_dir / rel, metric_name=metric_name)
        s_v2 = score_topiq_nr_face(v2_dir / rel, metric_name=metric_name)
        s_v3 = score_topiq_nr_face(v3_dir / rel, metric_name=metric_name) if (use_v3 and v3_dir is not None) else None
        if s_v1 is not None and s_v2 is not None and (not use_v3 or s_v3 is not None):
            v1_scores.append(s_v1)
            v2_scores.append(s_v2)
            row: Dict[str, Any] = {
                "case": rel.as_posix(),
                "v1": s_v1,
                "v2": s_v2,
                "v2_minus_v1": round(s_v2 - s_v1, 5),
            }
            if s_v3 is not None:
                v3_scores.append(s_v3)
                row["v3"] = s_v3
                row["v3_minus_v2"] = round(s_v3 - s_v2, 5)
                row["v3_minus_v1"] = round(s_v3 - s_v1, 5)
            paired_rows.append(row)

    arm1_scores: List[float] = []
    if arm1_dir.exists():
        for p in sorted(arm1_dir.glob("*.png"))[:30]:
            if "_attempt" in p.name:
                continue
            s = score_topiq_nr_face(p, metric_name=metric_name)
            if s is not None:
                arm1_scores.append(s)

    v1_stat = _summarize_scores(v1_scores)
    v2_stat = _summarize_scores(v2_scores)
    v3_stat = _summarize_scores(v3_scores)
    arm1_stat = _summarize_scores(arm1_scores)
    v2_v1_delta = (
        round(float(v2_stat["mean"] - v1_stat["mean"]), 4)
        if (v1_stat["mean"] is not None and v2_stat["mean"] is not None)
        else None
    )
    v3_v2_delta = (
        round(float(v3_stat["mean"] - v2_stat["mean"]), 4)
        if (v3_stat["mean"] is not None and v2_stat["mean"] is not None)
        else None
    )
    v3_v1_delta = (
        round(float(v3_stat["mean"] - v1_stat["mean"]), 4)
        if (v3_stat["mean"] is not None and v1_stat["mean"] is not None)
        else None
    )

    if engine == "v3":
        passed = bool(
            use_v3
            and paired_rows
            and v3_v2_delta is not None
            and v3_v1_delta is not None
            and v3_v2_delta > 0.0
            and v3_v1_delta > 0.0
        )
    else:
        passed = bool(paired_rows and v2_v1_delta is not None and v2_v1_delta > 0.0)

    return {
        "available": True,
        "engine": engine,
        "metric": metric_name,
        "paired_count": len(paired_rows),
        "v1": v1_stat,
        "v2": v2_stat,
        "v3": v3_stat if use_v3 else None,
        "arm1": arm1_stat,
        "v2_minus_v1_mean_delta": v2_v1_delta,
        "v3_minus_v2_mean_delta": v3_v2_delta,
        "v3_minus_v1_mean_delta": v3_v1_delta,
        "passed": passed,
        "paired_details": paired_rows,
    }


def run_verification_gate(
    output_path: Optional[Path] = None,
    skip_branch_b: bool = False,
    fast_monk: bool = False,
    engine: str = "v3",
    skip_perf: bool = False,
) -> Dict[str, Any]:
    """Run Branch A integrity checks and optional Branch B IQA comparison."""
    out_p = output_path or (BASE_DIR / "results" / "grids" / engine / "gate_report.json")
    with tempfile.TemporaryDirectory(prefix="anatomica_gate_") as tmp_str:
        tmp_dir = Path(tmp_str)
        branch_a: Dict[str, Any] = {
            "zero_vertex_drift": check_zero_vertex_drift(tmp_dir, engine=engine),
            "gltf_roundtrip": check_gltf_roundtrip(tmp_dir, engine=engine),
            "unilateral_asymmetry": check_unilateral_asymmetry(engine=engine),
            "monk_calibration": check_monk_calibration(tmp_dir, fast=fast_monk, engine=engine),
        }
        if engine == "v3" and not skip_perf:
            branch_a["performance_fps"] = check_performance_and_fps(tmp_dir, engine=engine)
    branch_a_passed = all(bool(v.get("passed")) for v in branch_a.values())

    if skip_branch_b:
        branch_b: Dict[str, Any] = {"skipped": True, "passed": True}
    else:
        branch_b = run_branch_b_iqa(engine=engine)

    overall_passed = bool(branch_a_passed and branch_b.get("passed", True))
    report = {
        "generated_at": datetime.now().isoformat(),
        "engine": engine,
        "overall_passed": overall_passed,
        "branch_a_passed": branch_a_passed,
        "branch_a": branch_a,
        "branch_b": branch_b,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Anatomica Dual 3D Verification Gate (Branches A + B)")
    parser.add_argument("--engine", choices=["v2", "v3"], default="v3")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-branch-b", action="store_true")
    parser.add_argument("--fast-monk", action="store_true", help="Skip 10-tone rendered Monk check in Branch A")
    parser.add_argument("--skip-perf", action="store_true", help="Skip Playwright FPS/latency benchmark in Branch A")
    args = parser.parse_args()

    out_path = args.output or (BASE_DIR / "results" / "grids" / args.engine / "gate_report.json")

    try:
        report = run_verification_gate(
            output_path=out_path,
            skip_branch_b=args.skip_branch_b,
            fast_monk=args.fast_monk,
            engine=args.engine,
            skip_perf=args.skip_perf,
        )
    finally:
        try:
            from src.renderers.web_capture import shutdown_web_capture

            shutdown_web_capture()
        except Exception:
            pass

    print(f"=== Anatomica Dual 3D Verification Gate (engine={args.engine}) ===")
    for name, res in report["branch_a"].items():
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"  Branch A [{name:21s}]: {status} | { {k: v for k, v in res.items() if k != 'passed'} }")
    bb = report["branch_b"]
    if bb.get("skipped"):
        print("  Branch B [topiq_nr-face      ]: SKIPPED")
    else:
        v3_str = f" v3_mean={bb.get('v3', {}).get('mean')} (v3-v2={bb.get('v3_minus_v2_mean_delta')})" if bb.get("v3") else ""
        print(
            f"  Branch B [{bb.get('metric', 'iqa'):21s}]: {'PASS' if bb.get('passed') else 'FAIL'} | "
            f"paired={bb.get('paired_count')} v1_mean={bb.get('v1', {}).get('mean')} "
            f"v2_mean={bb.get('v2', {}).get('mean')}{v3_str}"
        )
    print(f"Wrote gate report: {out_path}")
    if not report["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
