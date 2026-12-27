"""Anatomica Plan 2 (Phase 6) — Native ICT-FaceKit FACS exam expressions, v3 cutover & verification tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from src.pipeline.orchestrator import _nudge_arm2_params
from src.renderers.ict import (
    ICT_MORPH_TARGET_NAMES,
    apply_ict_clinical_deformations,
    build_ict_canonical_morphs_cm,
    build_ict_clinical_animation_profile,
    build_ict_scene,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_model,
    map_ict_clinical_parameters,
)
from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import benchmark_glb_fps, capture_glb_png
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
import web_app

requires_ict_v3 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT-FaceKit v3 compiled model, 2K skin assets, or attachments not available",
)


@requires_ict_v3
def test_ict_phase6_canonical_facs_morphs_coherence_and_rig():
    ict = load_ict_model()
    s_droop = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=28.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)],
    )
    params = map_ict_clinical_parameters(s_droop)
    shape = evaluate_demographic_shape(ict, schema=s_droop)
    v_pre = shape.verts_cm.copy()
    v_cur, _ = apply_ict_clinical_deformations(v_pre, ict, params)

    deltas = build_ict_canonical_morphs_cm(ict, v_cur, v_pre, params)
    assert list(deltas.keys()) == list(ICT_MORPH_TARGET_NAMES)
    assert len(deltas) == 15

    for k, arr in deltas.items():
        assert arr.shape == (ict.canonical_vertex_count, 3)
        assert not np.isnan(arr).any(), f"NaN in ICT morph target {k}"
        assert float(np.max(np.abs(arr))) > 1e-3, f"Zero delta in active ICT morph target {k}"

    # Native jaw_open lowers mandible teeth while keeping maxilla upper teeth fixed
    d_jaw = deltas["jaw_open"]
    upper_t = ict.masks["teeth_upper"]
    lower_t = ict.masks["teeth_lower"]
    assert float(np.max(np.abs(d_jaw[upper_t]))) < 0.05
    assert float(d_jaw[lower_t, 1].mean()) < -1.5

    # Gaze left rotates both eyeballs rigidly toward +X (patient left) preserving radius
    eb_l = ict.masks["left_eyeball"]
    eb_r = ict.masks["right_eyeball"]
    d_gl = deltas["gaze_left"]
    d_gr = deltas["gaze_right"]
    c_l = v_cur[eb_l].mean(axis=0)
    r_before = np.linalg.norm(v_cur[eb_l] - c_l, axis=1)
    r_after = np.linalg.norm((v_cur[eb_l] + d_gl[eb_l]) - c_l, axis=1)
    assert float(np.max(np.abs(r_after - r_before))) < 1e-3
    # Front-most left eyeball vertex shifts +X for gaze_left and -X for gaze_right
    front_l = eb_l[int(np.argmax(v_cur[eb_l, 2]))]
    assert float(d_gl[front_l, 0]) > 0.20
    assert float(d_gr[front_l, 0]) < -0.20
    assert float(d_gl[eb_r[int(np.argmax(v_cur[eb_r, 2]))], 0]) > 0.20

    # PupilDilate_L/R affects strictly M_IrisLeft / M_IrisRight
    iris_l = ict.submeshes["M_IrisLeft"].orig_v
    iris_r = ict.submeshes["M_IrisRight"].orig_v
    assert float(np.max(np.abs(deltas["pupil_dilate_left"][iris_l]))) > 0.20
    assert float(np.max(np.abs(deltas["pupil_dilate_left"][iris_r]))) < 1e-5
    assert float(np.max(np.abs(deltas["pupil_dilate_right"][iris_r]))) > 0.20
    assert float(np.max(np.abs(deltas["pupil_dilate_right"][iris_l]))) < 1e-5

    # Rig profile: right facial droop attenuates right smile/brow gains & exposes 5 joints
    rig = build_ict_clinical_animation_profile(s_droop, params, v_cur, ict)
    assert rig["target_names"] == list(ICT_MORPH_TARGET_NAMES)
    assert rig["smile_left_gain"] == 1.0
    assert rig["smile_right_gain"] < 0.25
    assert rig["brow_left_gain"] == 1.0
    assert rig["brow_right_gain"] < 0.35
    assert rig["has_severity_deltas"] is True
    assert set(rig["joints"].keys()) == {"neck", "head", "jaw", "left_eye", "right_eye"}


@requires_ict_v3
def test_ict_phase6_parametric_v3_roundtrip_and_zero_drift(tmp_path):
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
    r_full = ParametricRenderer(offscreen_backend="pyrender", render_size=256)
    assert r_full.engine == "v3"
    res_a = r_full.render(schema, tmp_path / "v3_a.png")
    res_b = r_full.render(schema, tmp_path / "v3_b.png")
    assert res_a.error is None
    assert res_a.metadata["arm2_engine"] == "v3"
    assert res_a.metadata["is_ict_native"] is True
    assert res_a.metadata["morphs_applied"] is True
    assert res_a.metadata["morph_target_names"] == list(ICT_MORPH_TARGET_NAMES)
    assert res_a.metadata["morph_build_ms"] < 600.0

    glb_a = Path(res_a.metadata["glb_path"])
    glb_b = Path(res_b.metadata["glb_path"])
    assert hashlib.sha256(glb_a.read_bytes()).hexdigest() == hashlib.sha256(glb_b.read_bytes()).hexdigest()

    # Zero vertex drift when morphs, PBR, or attachments are disabled
    res_nm = ParametricRenderer(enable_morphs=False, offscreen_backend="pyrender", render_size=256).render(
        schema, tmp_path / "v3_nm.png"
    )
    sc_a = trimesh.load(glb_a, process=False)
    sc_nm = trimesh.load(Path(res_nm.metadata["glb_path"]), process=False)
    v_a = sc_a.geometry[sc_a.graph["M_Face"][1]].vertices
    v_nm = sc_nm.geometry[sc_nm.graph["M_Face"][1]].vertices
    assert float(np.max(np.abs(v_a - v_nm))) == 0.0

    # pygltflib inspection: all 15 morph targets on M_Face, jaw_open on M_Teeth/M_OralCavity,
    # gaze on M_IrisLeft/eye_cornea_left, brow on eyebrow_cards, 0 morphs on hair_cards
    g = pygltflib.GLTF2.load(str(glb_a))
    assert (g.asset.extras or {}).get("pipeline") == "anatomica_v3"
    mesh_by_node = {n.name: g.meshes[n.mesh] for n in g.nodes if n.mesh is not None}
    assert (mesh_by_node["M_Face"].extras or {}).get("targetNames") == list(ICT_MORPH_TARGET_NAMES)
    assert "jaw_open" in ((mesh_by_node["M_Teeth"].extras or {}).get("targetNames") or [])
    assert "jaw_open" in ((mesh_by_node["M_GumsTongue"].extras or {}).get("targetNames") or [])
    assert "jaw_open" in ((mesh_by_node["M_OralCavity"].extras or {}).get("targetNames") or [])
    assert "blink_left" in ((mesh_by_node["M_EyeLashes"].extras or {}).get("targetNames") or [])
    assert "gaze_left" in ((mesh_by_node["M_IrisLeft"].extras or {}).get("targetNames") or [])
    assert "pupil_dilate_left" in ((mesh_by_node["M_IrisLeft"].extras or {}).get("targetNames") or [])
    assert "gaze_left" in ((mesh_by_node["eye_cornea_left"].extras or {}).get("targetNames") or [])
    assert "brow_left" in ((mesh_by_node["eyebrow_cards"].extras or {}).get("targetNames") or [])
    assert not (mesh_by_node["hair_cards"].primitives[0].targets or [])


@requires_ict_v3
def test_ict_phase6_live_playwright_exams_unilateral_droop_gaze_jaw_and_fps(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=28.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.SEVERE, region="face", laterality=Laterality.RIGHT)],
    )
    out_neutral = tmp_path / "v3_droop_neutral.png"
    res = ParametricRenderer(offscreen_backend="web", render_size=512).render(schema, out_neutral)
    assert res.error is None
    assert res.metadata["offscreen_backend"] == "playwright_three"
    glb_path = Path(res.metadata["glb_path"])

    # Warm capture speed (< 1.0 s budget)
    t0 = time.perf_counter()
    cap_smile = capture_glb_png(glb_path, tmp_path / "v3_droop_smile.png", size=512, exam_action="smile")
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 1000.0, f"Warm capture took {warm_ms:.1f} ms (>= 1000 ms)"
    assert "smile_left" in cap_smile["morph_targets"]
    assert "gaze_left" in cap_smile["morph_targets"]
    assert "pupil_dilate_left" in cap_smile["morph_targets"]

    arr_n = np.asarray(Image.open(out_neutral).convert("RGB"), dtype=np.float32)
    arr_s = np.asarray(Image.open(tmp_path / "v3_droop_smile.png").convert("RGB"), dtype=np.float32)
    diff_smile = np.abs(arr_s - arr_n).mean(axis=2)

    # Unilateral right CN VII facial droop: viewer right (patient left, healthy) moves >> viewer left (patient right)
    patient_right_mouth = float(diff_smile[265:345, 180:256].mean())
    patient_left_mouth = float(diff_smile[265:345, 256:332].mean())
    assert patient_left_mouth > patient_right_mouth * 2.5

    # Open jaw visibly changes mouth region & exposes dark oral cavity interior
    capture_glb_png(glb_path, tmp_path / "v3_jaw.png", size=512, exam_action="jaw_open")
    arr_j = np.asarray(Image.open(tmp_path / "v3_jaw.png").convert("RGB"), dtype=np.float32)
    assert float(np.abs(arr_j - arr_n)[270:360, 200:312].mean()) > 4.0

    # Gaze left vs gaze right visibly moves irises in eye band
    capture_glb_png(glb_path, tmp_path / "v3_gl.png", size=512, morph_weights={"gaze_left": 1.0})
    capture_glb_png(glb_path, tmp_path / "v3_gr.png", size=512, morph_weights={"gaze_right": 1.0})
    arr_gl = np.asarray(Image.open(tmp_path / "v3_gl.png").convert("RGB"), dtype=np.float32)
    arr_gr = np.asarray(Image.open(tmp_path / "v3_gr.png").convert("RGB"), dtype=np.float32)
    assert float(np.abs(arr_gl - arr_gr)[185:245, 175:337].mean()) > 1.0

    # Severity slider mild vs severe shifts right face geometry visibly
    capture_glb_png(glb_path, tmp_path / "v3_mild.png", size=512, severity=0.0)
    capture_glb_png(glb_path, tmp_path / "v3_severe.png", size=512, severity=1.0)
    arr_mi = np.asarray(Image.open(tmp_path / "v3_mild.png").convert("RGB"), dtype=np.float32)
    arr_se = np.asarray(Image.open(tmp_path / "v3_severe.png").convert("RGB"), dtype=np.float32)
    assert float(np.abs(arr_se - arr_mi)[240:345, 175:256].mean()) > 0.6

    # Live WebGL2 FPS benchmark (>= 50 FPS, zero WebGL errors)
    fps_res = benchmark_glb_fps(glb_path, size=1024, frames=60)
    assert float(fps_res.get("fps") or 0.0) >= 50.0, f"Low FPS: {fps_res}"
    assert not (fps_res.get("webglErrors") or [])

    # /api/config reports v3 and ict_native=True
    cfg = TestClient(web_app.app).get("/api/config").json()
    assert cfg["arm2_engine"] == "v3"
    assert cfg["ict_native"] is True


@requires_ict_v3
def test_ict_phase6_nudge_arm2_params_measurably_changes_v3_render(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)],
    )
    r = ParametricRenderer(texture_size=1024, offscreen_backend="pyrender", render_size=256)
    res_before = r.render(schema, tmp_path / "v3_before.png")
    v_before = trimesh.load(res_before.metadata["glb_path"], process=False).geometry["M_Face"].vertices
    pbr_before = np.asarray(
        compose_ict_skin_pbr(schema, face_resolution=512, backhead_resolution=256, use_cache=False).face_albedo,
        dtype=np.float32,
    )

    nudge = _nudge_arm2_params(
        schema,
        missing=["ptosis"],
        skin_mismatch=True,
        verification={"skin_tone_evaluated": "monk_2"},
    )
    assert nudge["sign_gains"]["ptosis"] > 1.3
    assert nudge["skin_tone_shift"] > 0.0

    res_after = r.render(schema, tmp_path / "v3_after.png")
    v_after = trimesh.load(res_after.metadata["glb_path"], process=False).geometry["M_Face"].vertices
    pbr_after = np.asarray(
        compose_ict_skin_pbr(
            schema,
            skin_tone_shift=float(nudge["skin_tone_shift"]),
            face_resolution=512,
            backhead_resolution=256,
            use_cache=False,
        ).face_albedo,
        dtype=np.float32,
    )

    # Right ptosis deepened + skin albedo measurably darkened toward monk_4
    assert float(np.max(np.abs(v_after - v_before))) > 0.01
    assert float(pbr_after.mean()) < float(pbr_before.mean()) - 3.0
