"""Dual 3D Verification Gate for Anatomica Arm 2 (v4 Phases 1-3 ICT-FaceKit default; v2 FLAME supported).

Note: Phase 4 (Face Customizer: ict_sculpt_basis.npz, jaw_width_R, test_v4_phase4_customizer.py)
is intentionally deferred to additional.md and excluded from this v4-final release gate.

Branch A — Deterministic Integrity, Calibration, Dual-Mode Performance & School-PC Weight Audit:
  1. Zero rest-pose vertex drift (0.0 mm) across PBR / attachments / morphs.
  2. glTF 2.0 round-trip integrity (pygltflib + trimesh process=False, UVs, PBR textures,
     all 15 ICT FACS morph targets [or 13 FLAME targets in v2], v4 node extras including
     micro_detail_strength, draped bust TEXCOORD_1 + occlusionTexture.texCoord == 1,
     hair_flyaway_cards, rig metadata, deterministic GLB SHA-256).
  3. Unilateral asymmetry parity (right ptosis, right CN VII facial droop, right custom_cues swelling).
  4. Clinical Mode CIELAB Monk 1-10 calibration (texture mean dE00 < 0.5, rendered cheek mean dE00 < 3.5).
  5. Dual-Mode WebGL2 FPS & shader audit in BOTH `clinical` and `studio` modes
     (>= 55 FPS, target 60 FPS, zero GLSL/WebGL errors, warm Playwright PNG capture < 1000 ms).
  6. School-Use Weight Audit: total cached static browser payload under `src/web/vendor/`
     (< 3.5 MiB) and average `.glb` file size (< 8.0 MB).

Branch B — Perceptual Face Realism Benchmark (CPU pyiqa topiq_nr-face):
  - Paired comparison across matched prompts for v1-preoral (0.6808), v2-final (0.7479),
    v3-final (0.7630), v4-clinical, and v4-studio (plus any non-mock Arm 1 PNGs),
    requiring v4_studio_mean > 0.7630 and v4_clinical_mean >= 0.7630.

Usage:
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py --fast-monk
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py --output results/v4_qa/gate_report_v4.json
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

# Documented thesis release baselines (Branch B topiq_nr-face)
V1_PREORAL_TOPIQ_BASELINE = 0.6808
V2_FINAL_TOPIQ_BASELINE = 0.7479
V3_FINAL_TOPIQ_BASELINE = 0.7630

VENDOR_DIR = BASE_DIR / "src" / "web" / "vendor"
SCHOOL_VENDOR_LIMIT_MIB = 3.5
SCHOOL_GLB_MEAN_LIMIT_MB = 8.0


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
    """Verify deterministic GLB SHA-256, pygltflib & trimesh round-trip, UVs, PBR maps, v4 extras, and morph targets."""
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

    glb_bytes_a = glb_a.read_bytes()
    sha_a = hashlib.sha256(glb_bytes_a).hexdigest()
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

    node_by_name = {n.name: n for n in g.nodes if n.name}
    mesh_by_node = {n.name: g.meshes[n.mesh] for n in g.nodes if n.mesh is not None and n.name}
    v4_extras_ok = True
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
            "hair_flyaway_cards",
            "shirt_bust",
        }
        present_tagged = {
            n.name
            for n in g.nodes
            if n.name in required_tagged and (n.extras or {}).get("anatomica_material") is not None
        }
        node_extras_ok = present_tagged == required_tagged
        geom_count_ok = n_verts == 9547 and n_faces == 18460

        # v4 Phase 3 node & material checks (micro_detail_strength + draped bust UV1 AO)
        face_skin_params = ((node_by_name.get("M_Face").extras or {}).get("anatomica_skin_params") or {}) if "M_Face" in node_by_name else {}
        micro_detail_ok = "micro_detail_strength" in face_skin_params
        shirt_prim = mesh_by_node["shirt_bust"].primitives[0] if "shirt_bust" in mesh_by_node else None
        shirt_mat = g.materials[shirt_prim.material] if (shirt_prim is not None and shirt_prim.material is not None) else None
        draped_bust_ok = bool(
            shirt_prim is not None
            and shirt_prim.attributes.TEXCOORD_1 is not None
            and shirt_mat is not None
            and shirt_mat.occlusionTexture is not None
            and shirt_mat.occlusionTexture.texCoord == 1
        )
        v4_extras_ok = micro_detail_ok and draped_bust_ok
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

    pbr_tags_ok = all(
        tag in glb_bytes_a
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
            v4_extras_ok,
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
        "glb_size_bytes": len(glb_bytes_a),
        "glb_size_mb": round(len(glb_bytes_a) / (1024.0 * 1024.0), 3),
        "deterministic": deterministic,
        "head_node": head_node,
        "head_vertices": n_verts,
        "head_faces": n_faces,
        "uv_ok": uv_ok,
        "node_extras_ok": node_extras_ok,
        "v4_extras_ok": v4_extras_ok,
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
    """Project ICT mid-cheek vertices through the exact frontal 28 deg Three.js viewer camera."""
    cam_pos = np.array([0.0, -0.14 if has_shirt else -0.04, 5.60 if has_shirt else 4.92], dtype=np.float64)
    fov_deg = 28.0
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
    """Verify Clinical Mode CIELAB Monk 1-10 cheek fidelity (texture < 0.5, rendered < 3.5)."""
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
        renderer = None if fast else ParametricRenderer(engine="v3", render_size=512, lighting_mode="clinical")
        tex_des: List[float] = []
        ren_des: List[float] = []
        per_tone: Dict[str, Dict[str, float]] = {}

        for tone in MonkSkinTone:
            schema = base_schema.model_copy(update={"skin_tone": tone})
            pbr = compose_ict_skin_pbr(schema, age_years=28.0, face_resolution=1024, backhead_resolution=512, use_cache=True)
            t_de = float(pbr.texture_de00)
            tex_des.append(t_de)
            per_tone[tone.value] = {"texture_de00": round(t_de, 3)}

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
                r_de = float(ciede2000(target_lab, ren_lab))
                ren_des.append(r_de)
                per_tone[tone.value]["rendered_de00"] = round(r_de, 3)

        tex_mean = float(np.mean(tex_des))
        tex_max = float(np.max(tex_des))
        passed = (tex_mean < 0.5) and (tex_max < 1.0)
        result: Dict[str, Any] = {
            "passed": passed,
            "engine": "v3",
            "lighting_mode": "clinical",
            "fast_mode": fast,
            "texture_mean_de00": round(tex_mean, 3),
            "texture_max_de00": round(tex_max, 3),
        }
        if ren_des:
            ren_mean = float(np.mean(ren_des))
            ren_max = float(np.max(ren_des))
            result["rendered_mean_de00"] = round(ren_mean, 3)
            result["rendered_max_de00"] = round(ren_max, 3)
            result["per_tone"] = per_tone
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
    """Audit dual-mode WebGL2 FPS (>= 55 FPS), GLSL errors (0), and warm Playwright PNG capture (< 1000 ms).

    Uses the standard v3/v4 teen patient with bilateral epiphora + rhinorrhea, exercising
    dual-pass wavy_layered hair + feathered brows + micro-detail skin + iris parallax +
    draped collar + wet secretions in both clinical and studio modes.
    """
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
    renderer = ParametricRenderer(engine=engine, offscreen_backend="web", render_size=1024, lighting_mode="clinical")
    res_build = renderer.render(schema, tmp_dir / "perf_build.png")
    glb_path = Path(res_build.metadata["glb_path"])

    modes_out: Dict[str, Any] = {}
    all_errors: List[str] = []
    gl_renderer = None

    for mode, expected_env in (("clinical", "room"), ("studio", "hdri")):
        # Warm up this specific lighting mode (envMap + toneMapping shader programs) before timing warm captures
        capture_glb_png(glb_path, tmp_dir / f"perf_warmup_{mode}.png", size=1024, lighting_mode=mode)
        capture_times: List[float] = []
        cap_errs: List[str] = []
        cap: Dict[str, Any] = {}
        for rep in range(3):
            t0 = time.perf_counter()
            cap = capture_glb_png(glb_path, tmp_dir / f"perf_measured_{mode}_{rep}.png", size=1024, lighting_mode=mode)
            capture_times.append((time.perf_counter() - t0) * 1000.0)
            cap_errs.extend(list(cap.get("shader_errors") or []))
        warm_ms = round(float(statistics.median(capture_times)), 2)
        fps_info = benchmark_glb_fps(glb_path, size=1024, frames=90, lighting_mode=mode)
        fps = float(fps_info.get("fps") or 0.0)
        fps_errs = list(fps_info.get("shaderErrors") or fps_info.get("webglErrors") or [])
        errs = cap_errs + fps_errs
        all_errors.extend(errs)
        gl_renderer = gl_renderer or cap.get("gl_renderer") or fps_info.get("glRenderer")
        env_source = fps_info.get("envSource") or cap.get("env_source")
        mode_passed = (
            (warm_ms < 1000.0)
            and (fps >= 55.0)
            and (len(errs) == 0)
            and (env_source == expected_env)
        )
        modes_out[mode] = {
            "passed": mode_passed,
            "warm_capture_ms": warm_ms,
            "warm_capture_samples_ms": [round(x, 1) for x in capture_times],
            "fps": round(fps, 1),
            "avg_frame_ms": fps_info.get("avgFrameMs"),
            "env_source": env_source,
            "webgl_error_count": len(errs),
            "errors": errs[:5],
        }

    passed = (res_build.error is None) and all(m["passed"] for m in modes_out.values())
    return {
        "passed": passed,
        "engine": engine,
        "gl_renderer": gl_renderer,
        "warm_capture_ms": modes_out["clinical"]["warm_capture_ms"],
        "studio_warm_capture_ms": modes_out["studio"]["warm_capture_ms"],
        "fps": modes_out["clinical"]["fps"],
        "studio_fps": modes_out["studio"]["fps"],
        "webgl_error_count": len(all_errors),
        "clinical": modes_out["clinical"],
        "studio": modes_out["studio"],
    }


def check_school_weight_audit(
    tmp_dir: Path,
    glb_dir: Optional[Path] = None,
    engine: str = "v3",
) -> Dict[str, Any]:
    """Audit total cached static browser payload under src/web/vendor/ (< 3.5 MiB) and mean .glb size (< 8 MB)."""
    vendor_files: Dict[str, int] = {}
    vendor_total_bytes = 0
    if VENDOR_DIR.exists():
        for p in sorted(VENDOR_DIR.rglob("*")):
            if p.is_file():
                rel = p.relative_to(VENDOR_DIR).as_posix()
                sz = int(p.stat().st_size)
                vendor_files[rel] = sz
                vendor_total_bytes += sz

    vendor_total_mib = vendor_total_bytes / (1024.0 * 1024.0)
    vendor_total_mb_dec = vendor_total_bytes / 1_000_000.0

    # Measure average .glb size from v4 grid directory when available, else render a representative 3-patient sample
    glb_paths: List[Path] = []
    glb_source = "none"
    candidate_dir = glb_dir or (BASE_DIR / "results" / "grids" / "v4_clinical")
    if candidate_dir.exists():
        glb_paths = sorted(candidate_dir.rglob("*.glb"))
        if glb_paths:
            glb_source = str(candidate_dir.relative_to(BASE_DIR).as_posix()) if candidate_dir.is_relative_to(BASE_DIR) else str(candidate_dir)

    if not glb_paths and engine == "v3":
        glb_source = "synthetic_3_archetype_sample"
        r = ParametricRenderer(engine="v3", offscreen_backend="pyrender", render_size=256)
        samples = [
            TraitSchema(sex=Sex.FEMALE, age=AgeGroup.INFANT, age_years=0.8, skin_tone=MonkSkinTone.MONK_02),
            TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_04),
            TraitSchema(
                sex=Sex.MALE,
                age=AgeGroup.ADULT,
                age_years=32.0,
                skin_tone=MonkSkinTone.MONK_05,
                parametric_overrides={"hair_style": "swept_medium", "beard_style": "full"},
            ),
        ]
        for idx, sc in enumerate(samples):
            res = r.render(sc, tmp_dir / f"weight_sample_{idx}.png")
            if res.metadata.get("glb_path"):
                glb_paths.append(Path(res.metadata["glb_path"]))

    glb_sizes_mb = [p.stat().st_size / (1024.0 * 1024.0) for p in glb_paths if p.exists()]
    glb_mean_mb = float(statistics.mean(glb_sizes_mb)) if glb_sizes_mb else 0.0
    glb_max_mb = float(max(glb_sizes_mb)) if glb_sizes_mb else 0.0
    glb_min_mb = float(min(glb_sizes_mb)) if glb_sizes_mb else 0.0

    vendor_ok = vendor_total_bytes > 0 and vendor_total_mib < SCHOOL_VENDOR_LIMIT_MIB
    glb_ok = bool(glb_sizes_mb) and glb_mean_mb < SCHOOL_GLB_MEAN_LIMIT_MB
    return {
        "passed": bool(vendor_ok and glb_ok),
        "vendor_file_count": len(vendor_files),
        "vendor_total_bytes": vendor_total_bytes,
        "vendor_total_mib": round(vendor_total_mib, 3),
        "vendor_total_mb_decimal": round(vendor_total_mb_dec, 3),
        "vendor_limit_mib": SCHOOL_VENDOR_LIMIT_MIB,
        "vendor_files": vendor_files,
        "glb_source": glb_source,
        "glb_count": len(glb_sizes_mb),
        "glb_mean_mb": round(glb_mean_mb, 3),
        "glb_min_mb": round(glb_min_mb, 3),
        "glb_max_mb": round(glb_max_mb, 3),
        "glb_mean_limit_mb": SCHOOL_GLB_MEAN_LIMIT_MB,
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
    v4_clinical_dir: Optional[Path] = BASE_DIR / "results" / "grids" / "v4_clinical",
    v4_studio_dir: Optional[Path] = BASE_DIR / "results" / "grids" / "v4_studio",
    arm1_dir: Path = BASE_DIR / "results" / "arm1",
    engine: str = "v3",
) -> Dict[str, Any]:
    """Score perceptual facial quality via pyiqa topiq_nr-face across v1, v2, v3, v4-clinical, v4-studio, and Arm 1."""
    if not is_iqa_available():
        return {"available": False, "passed": False, "reason": "pyiqa/torch not installed"}

    metric_name = resolve_topiq_face_metric()
    use_v3 = (engine == "v3") and (v3_dir is not None) and v3_dir.exists()
    use_v4 = (
        (engine == "v3")
        and (v4_clinical_dir is not None)
        and v4_clinical_dir.exists()
        and (v4_studio_dir is not None)
        and v4_studio_dir.exists()
    )

    paired_rel_paths: List[Path] = []
    if v1_dir.exists() and v2_dir.exists():
        for sub in ("archetypes", "signs", "monk"):
            s1 = v1_dir / sub
            if not s1.exists():
                continue
            for p1 in sorted(s1.glob("*.png")):
                rel = Path(sub) / p1.name
                ok = (v2_dir / rel).exists()
                if use_v3 and v3_dir is not None:
                    ok = ok and (v3_dir / rel).exists()
                if use_v4 and v4_clinical_dir is not None and v4_studio_dir is not None:
                    ok = ok and (v4_clinical_dir / rel).exists() and (v4_studio_dir / rel).exists()
                if ok:
                    paired_rel_paths.append(rel)

    v1_scores: List[float] = []
    v2_scores: List[float] = []
    v3_scores: List[float] = []
    v4_clin_scores: List[float] = []
    v4_stud_scores: List[float] = []
    by_section: Dict[str, Dict[str, List[float]]] = {
        sec: {"v1": [], "v2": [], "v3": [], "v4_clinical": [], "v4_studio": []}
        for sec in ("archetypes", "signs", "monk")
    }
    paired_rows: List[Dict[str, Any]] = []

    for rel in paired_rel_paths:
        sec = rel.parts[0]
        s_v1 = score_topiq_nr_face(v1_dir / rel, metric_name=metric_name)
        s_v2 = score_topiq_nr_face(v2_dir / rel, metric_name=metric_name)
        s_v3 = score_topiq_nr_face(v3_dir / rel, metric_name=metric_name) if (use_v3 and v3_dir is not None) else None
        s_v4c = (
            score_topiq_nr_face(v4_clinical_dir / rel, metric_name=metric_name)
            if (use_v4 and v4_clinical_dir is not None)
            else None
        )
        s_v4s = (
            score_topiq_nr_face(v4_studio_dir / rel, metric_name=metric_name)
            if (use_v4 and v4_studio_dir is not None)
            else None
        )
        valid = (
            s_v1 is not None
            and s_v2 is not None
            and (not use_v3 or s_v3 is not None)
            and (not use_v4 or (s_v4c is not None and s_v4s is not None))
        )
        if not valid:
            continue

        v1_scores.append(s_v1)  # type: ignore[arg-type]
        v2_scores.append(s_v2)  # type: ignore[arg-type]
        by_section[sec]["v1"].append(s_v1)  # type: ignore[arg-type]
        by_section[sec]["v2"].append(s_v2)  # type: ignore[arg-type]
        row: Dict[str, Any] = {
            "case": rel.as_posix(),
            "v1": s_v1,
            "v2": s_v2,
            "v2_minus_v1": round(s_v2 - s_v1, 5),  # type: ignore[operator]
        }
        if s_v3 is not None:
            v3_scores.append(s_v3)
            by_section[sec]["v3"].append(s_v3)
            row["v3"] = s_v3
            row["v3_minus_v2"] = round(s_v3 - s_v2, 5)  # type: ignore[operator]
            row["v3_minus_v1"] = round(s_v3 - s_v1, 5)  # type: ignore[operator]
        if s_v4c is not None and s_v4s is not None:
            v4_clin_scores.append(s_v4c)
            v4_stud_scores.append(s_v4s)
            by_section[sec]["v4_clinical"].append(s_v4c)
            by_section[sec]["v4_studio"].append(s_v4s)
            row["v4_clinical"] = s_v4c
            row["v4_studio"] = s_v4s
            if s_v3 is not None:
                row["v4_clinical_minus_v3"] = round(s_v4c - s_v3, 5)
                row["v4_studio_minus_v3"] = round(s_v4s - s_v3, 5)
            row["v4_studio_minus_clinical"] = round(s_v4s - s_v4c, 5)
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
    v4c_stat = _summarize_scores(v4_clin_scores)
    v4s_stat = _summarize_scores(v4_stud_scores)
    arm1_stat = _summarize_scores(arm1_scores)

    def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return round(float(a - b), 4) if (a is not None and b is not None) else None

    v2_v1_delta = _delta(v2_stat["mean"], v1_stat["mean"])
    v3_v2_delta = _delta(v3_stat["mean"], v2_stat["mean"])
    v3_v1_delta = _delta(v3_stat["mean"], v1_stat["mean"])
    v4c_v3_delta = _delta(v4c_stat["mean"], v3_stat["mean"])
    v4s_v3_delta = _delta(v4s_stat["mean"], v3_stat["mean"])
    v4c_v3_final_delta = _delta(v4c_stat["mean"], V3_FINAL_TOPIQ_BASELINE)
    v4s_v3_final_delta = _delta(v4s_stat["mean"], V3_FINAL_TOPIQ_BASELINE)
    v4s_v2_delta = _delta(v4s_stat["mean"], v2_stat["mean"])
    v4s_v1_delta = _delta(v4s_stat["mean"], v1_stat["mean"])

    section_summary = {
        sec: {k: _summarize_scores(vals)["mean"] for k, vals in buckets.items() if vals}
        for sec, buckets in by_section.items()
    }

    if engine == "v3" and use_v4:
        passed = bool(
            paired_rows
            and v4s_stat["mean"] is not None
            and v4c_stat["mean"] is not None
            and float(v4s_stat["mean"]) > V3_FINAL_TOPIQ_BASELINE
            and float(v4c_stat["mean"]) >= V3_FINAL_TOPIQ_BASELINE
        )
    elif engine == "v3":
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
        "baselines": {
            "v1_preoral": V1_PREORAL_TOPIQ_BASELINE,
            "v2_final": V2_FINAL_TOPIQ_BASELINE,
            "v3_final": V3_FINAL_TOPIQ_BASELINE,
        },
        "v1": v1_stat,
        "v2": v2_stat,
        "v3": v3_stat if use_v3 else None,
        "v4_clinical": v4c_stat if use_v4 else None,
        "v4_studio": v4s_stat if use_v4 else None,
        "arm1": arm1_stat,
        "by_section_mean": section_summary,
        "v2_minus_v1_mean_delta": v2_v1_delta,
        "v3_minus_v2_mean_delta": v3_v2_delta,
        "v3_minus_v1_mean_delta": v3_v1_delta,
        "v4_clinical_minus_v3_grid_delta": v4c_v3_delta,
        "v4_studio_minus_v3_grid_delta": v4s_v3_delta,
        "v4_clinical_minus_v3_final_delta": v4c_v3_final_delta,
        "v4_studio_minus_v3_final_delta": v4s_v3_final_delta,
        "v4_studio_minus_v2_delta": v4s_v2_delta,
        "v4_studio_minus_v1_delta": v4s_v1_delta,
        "passed": passed,
        "paired_details": paired_rows,
    }


def run_verification_gate(
    output_path: Optional[Path] = None,
    skip_branch_b: bool = False,
    fast_monk: bool = False,
    engine: str = "v3",
    skip_perf: bool = False,
    v4_clinical_dir: Optional[Path] = None,
    v4_studio_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run Branch A integrity/calibration/perf/weight checks and optional Branch B IQA comparison."""
    v4c_dir = v4_clinical_dir or (BASE_DIR / "results" / "grids" / "v4_clinical")
    v4s_dir = v4_studio_dir or (BASE_DIR / "results" / "grids" / "v4_studio")
    default_out = (
        BASE_DIR / "results" / "v4_qa" / "gate_report_v4.json"
        if engine == "v3"
        else BASE_DIR / "results" / "grids" / engine / "gate_report.json"
    )
    out_p = output_path or default_out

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
        if engine == "v3":
            branch_a["school_weight_audit"] = check_school_weight_audit(tmp_dir, glb_dir=v4c_dir, engine=engine)
    branch_a_passed = all(bool(v.get("passed")) for v in branch_a.values())

    if skip_branch_b:
        branch_b: Dict[str, Any] = {"skipped": True, "passed": True}
    else:
        branch_b = run_branch_b_iqa(
            v4_clinical_dir=v4c_dir,
            v4_studio_dir=v4s_dir,
            engine=engine,
        )

    overall_passed = bool(branch_a_passed and branch_b.get("passed", True))
    report = {
        "generated_at": datetime.now().isoformat(),
        "release_target": "v4-final (Phases 1-3; Phase 4 deferred to additional.md)" if engine == "v3" else engine,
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
    parser = argparse.ArgumentParser(description="Anatomica Dual 3D Verification Gate (v4 Phases 1-3 Branches A + B)")
    parser.add_argument("--engine", choices=["v2", "v3"], default="v3")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--v4-clinical-dir", type=Path, default=None)
    parser.add_argument("--v4-studio-dir", type=Path, default=None)
    parser.add_argument("--skip-branch-b", action="store_true")
    parser.add_argument("--fast-monk", action="store_true", help="Skip 10-tone rendered Monk check in Branch A")
    parser.add_argument("--skip-perf", action="store_true", help="Skip Playwright FPS/latency benchmark in Branch A")
    args = parser.parse_args()

    out_path = args.output or (
        BASE_DIR / "results" / "v4_qa" / "gate_report_v4.json"
        if args.engine == "v3"
        else BASE_DIR / "results" / "grids" / args.engine / "gate_report.json"
    )

    try:
        report = run_verification_gate(
            output_path=out_path,
            skip_branch_b=args.skip_branch_b,
            fast_monk=args.fast_monk,
            engine=args.engine,
            skip_perf=args.skip_perf,
            v4_clinical_dir=args.v4_clinical_dir,
            v4_studio_dir=args.v4_studio_dir,
        )
    finally:
        try:
            from src.renderers.web_capture import shutdown_web_capture

            shutdown_web_capture()
        except Exception:
            pass

    print(f"=== Anatomica Dual 3D Verification Gate ({report['release_target']}) ===")
    for name, res in report["branch_a"].items():
        status = "PASS" if res.get("passed") else "FAIL"
        summary_dict = {k: v for k, v in res.items() if k not in {"passed", "vendor_files", "per_tone"}}
        print(f"  Branch A [{name:21s}]: {status} | {summary_dict}")
    bb = report["branch_b"]
    if bb.get("skipped"):
        print("  Branch B [topiq_nr-face      ]: SKIPPED")
    else:
        v3_str = f" v3_grid={bb.get('v3', {}).get('mean')}" if bb.get("v3") else ""
        v4c_str = (
            f" v4_clin={bb.get('v4_clinical', {}).get('mean')} (vs v3_final={bb.get('v4_clinical_minus_v3_final_delta')})"
            if bb.get("v4_clinical")
            else ""
        )
        v4s_str = (
            f" v4_stud={bb.get('v4_studio', {}).get('mean')} (vs v3_final={bb.get('v4_studio_minus_v3_final_delta')})"
            if bb.get("v4_studio")
            else ""
        )
        print(
            f"  Branch B [{bb.get('metric', 'iqa'):21s}]: {'PASS' if bb.get('passed') else 'FAIL'} | "
            f"paired={bb.get('paired_count')} v1={bb.get('v1', {}).get('mean')} "
            f"v2={bb.get('v2', {}).get('mean')}{v3_str}{v4c_str}{v4s_str}"
        )
    print(f"Wrote gate report: {out_path}")
    if not report["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
