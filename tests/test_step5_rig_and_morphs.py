from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from src.renderers.flame import (
    JOINT_LEFT_EYE,
    JOINT_RIGHT_EYE,
    MORPH_TARGET_NAMES,
    apply_flame_lbs,
    attachments_available,
    build_clinical_animation_profile,
    build_head_expression_deltas_5k,
    compute_joints,
    load_flame_masks,
    load_flame_model,
    load_loop_subdiv,
    map_schema_to_parameters,
)
from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import capture_glb_png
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

FLAME_DIR = Path("assets/flame")
FLAME_PKL = FLAME_DIR / "flame2023_Open.pkl"

requires_step5 = pytest.mark.skipif(
    not (FLAME_PKL.exists() and attachments_available()),
    reason="FLAME pickle or Step 3/5 assets not available",
)


@requires_step5
def test_lbs_zero_pose_identity_jaw_and_eye_joints():
    fd = load_flame_model(FLAME_PKL)
    masks = load_flame_masks(FLAME_DIR)
    v0 = fd["v_template"].copy() * fd["neutral_scale"]

    # Zero pose is exact identity
    v_id = apply_flame_lbs(v0, fd)
    assert float(np.max(np.abs(v_id - v0))) < 1e-12

    # Jaw rotation lowers chin & lower lip while forehead moves negligibly (pose-corrective only)
    v_jaw_rigid = apply_flame_lbs(v0, fd, jaw_pose=(0.22, 0.0, 0.0), use_posedirs=False)
    v_jaw = apply_flame_lbs(v0, fd, jaw_pose=(0.22, 0.0, 0.0), use_posedirs=True)
    lips = masks["lips"]
    fh = masks["forehead"]
    assert float(v_jaw[lips, 1].min() - v0[lips, 1].min()) < -0.06
    assert float(np.max(np.abs(v_jaw_rigid[fh] - v0[fh]))) < 0.01
    assert float(np.max(np.abs(v_jaw[fh] - v0[fh]))) < 0.02

    # Left eyeball joint rotates left eyeball cleanly without moving right eyeball
    eb_l = masks["left_eyeball"]
    eb_r = masks["right_eyeball"]
    J = compute_joints(v0, fd["J_regressor"])
    v_eye = apply_flame_lbs(v0, fd, left_eye_pose=(0.0, 0.30, 0.0))
    assert float(np.max(np.abs(v_eye[eb_l] - v0[eb_l]))) > 0.02
    assert float(np.max(np.abs(v_eye[eb_r] - v0[eb_r]))) < 1e-5
    # Radial distance to left eye joint preserved (rigid rotation)
    r_before = np.linalg.norm(v0[eb_l] - J[JOINT_LEFT_EYE], axis=1)
    r_after = np.linalg.norm(v_eye[eb_l] - J[JOINT_LEFT_EYE], axis=1)
    assert float(np.max(np.abs(r_before - r_after))) < 0.015


@requires_step5
def test_supr_expression_deltas_and_clinical_palsy_rules():
    fd = load_flame_model(FLAME_PKL)
    masks = load_flame_masks(FLAME_DIR)
    r = ParametricRenderer()

    s_droop = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)],
    )
    params_d = map_schema_to_parameters(s_droop)
    deltas = build_head_expression_deltas_5k(
        fd["v_template"] * fd["neutral_scale"],
        fd["v_template"] * fd["neutral_scale"],
        fd,
        masks,
        params_d,
    )
    assert set(deltas.keys()) == set(MORPH_TARGET_NAMES)
    for k, arr in deltas.items():
        assert arr.shape == fd["v_template"].shape
        assert not np.isnan(arr).any(), f"NaN in morph target {k}"
        if not k.startswith("severity_"):
            assert float(np.max(np.abs(arr))) > 1e-3

    # CN VII palsy: right facial droop severely attenuates right smile/brow gains
    rig_d = build_clinical_animation_profile(s_droop, params_d, fd["v_template"] * fd["neutral_scale"], fd)
    assert rig_d["smile_left_gain"] == 1.0
    assert rig_d["smile_right_gain"] < 0.25
    assert rig_d["brow_left_gain"] == 1.0
    assert rig_d["brow_right_gain"] < 0.35

    # Ptosis: right ptosis attenuates right eyelid blink excursion
    s_ptosis = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)],
    )
    rig_p = build_clinical_animation_profile(
        s_ptosis, map_schema_to_parameters(s_ptosis), fd["v_template"] * fd["neutral_scale"], fd
    )
    assert rig_p["blink_left_gain"] == 1.0
    assert rig_p["blink_right_gain"] < 0.70


@requires_step5
def test_glb_morph_targets_roundtrip_and_zero_rest_drift(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)],
    )
    out_m = tmp_path / "with_morphs.png"
    out_nm = tmp_path / "no_morphs.png"
    res_m = ParametricRenderer(engine="v2", enable_morphs=True, offscreen_backend="pyrender", render_size=512).render(schema, out_m)
    res_nm = ParametricRenderer(engine="v2", enable_morphs=False, offscreen_backend="pyrender", render_size=512).render(schema, out_nm)
    assert res_m.error is None
    assert res_m.metadata.get("morphs_applied") is True
    assert res_m.metadata.get("morph_target_names") == list(MORPH_TARGET_NAMES)
    assert res_m.metadata.get("morph_build_ms", 9999) < 500.0

    glb_m = Path(res_m.metadata["glb_path"])
    glb_nm = Path(res_nm.metadata["glb_path"])

    # pygltflib inspection
    g = pygltflib.GLTF2.load(str(glb_m))
    rig_extras = (g.asset.extras or {}).get("anatomica_rig") or {}
    assert rig_extras.get("smile_right_gain", 1.0) < 0.25

    mesh_by_node = {n.name: g.meshes[n.mesh] for n in g.nodes if n.mesh is not None}
    assert (mesh_by_node["flame_head"].extras or {}).get("targetNames") == list(MORPH_TARGET_NAMES)
    assert len(mesh_by_node["flame_head"].primitives[0].targets) == len(MORPH_TARGET_NAMES)
    for t in mesh_by_node["flame_head"].primitives[0].targets:
        pos_idx = t["POSITION"] if isinstance(t, dict) else t.POSITION
        acc = g.accessors[pos_idx]
        assert acc.min is not None and acc.max is not None and len(acc.min) == 3

    assert "blink_left" in ((mesh_by_node["eyelashes"].extras or {}).get("targetNames") or [])
    assert "brow_left" in ((mesh_by_node["eyebrow_cards"].extras or {}).get("targetNames") or [])
    assert "jaw_open" in ((mesh_by_node["teeth"].extras or {}).get("targetNames") or [])
    assert "gaze_left" in ((mesh_by_node["eye_cornea_left"].extras or {}).get("targetNames") or [])

    # trimesh round-trip + 0.0 mm rest-pose vertex drift vs enable_morphs=False
    sc_m = trimesh.load(glb_m, process=False)
    sc_nm = trimesh.load(glb_nm, process=False)
    v_m = sc_m.geometry[sc_m.graph["flame_head"][1]].vertices
    v_nm = sc_nm.geometry[sc_nm.graph["flame_head"][1]].vertices
    assert float(np.max(np.abs(v_m - v_nm))) == 0.0


@requires_step5
def test_right_droop_smile_is_unilateral_in_playwright_render_and_ui_has_exam_controls(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.SEVERE, region="face", laterality=Laterality.RIGHT)],
    )
    out_neutral = tmp_path / "droop_neutral.png"
    res = ParametricRenderer(engine="v2", offscreen_backend="web", render_size=512).render(schema, out_neutral)
    assert res.error is None
    glb_path = Path(res.metadata["glb_path"])

    out_smile = tmp_path / "droop_smile.png"
    t0 = time.perf_counter()
    cap = capture_glb_png(glb_path, out_smile, size=512, exam_action="smile")
    assert (time.perf_counter() - t0) * 1000.0 < 2000.0
    assert "smile_left" in cap["morph_targets"]

    arr_n = np.asarray(Image.open(out_neutral).convert("RGB"), dtype=np.float32)
    arr_s = np.asarray(Image.open(out_smile).convert("RGB"), dtype=np.float32)
    diff = np.abs(arr_s - arr_n).mean(axis=2)

    # Lower face/mouth region (y: 280..360 on 512px): viewer left (patient right, paralyzed) vs viewer right (patient left, smiling)
    patient_right_mouth_diff = float(diff[280:360, 175:256].mean())
    patient_left_mouth_diff = float(diff[280:360, 256:337].mean())
    assert patient_left_mouth_diff > patient_right_mouth_diff * 2.5

    # UI exam controls check
    html = TestClient(web_app.app).get("/").text
    for expected in ("Smile", "Raise brows", "Open jaw", "Follow penlight", "explore-severity-slider", "eyes", "mouth"):
        assert expected in html
