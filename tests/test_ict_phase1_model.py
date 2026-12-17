"""Phase 1 unit tests for MIT USC-ICT/ICT-FaceKit asset provenance, .npz compiler, and model loader."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pygltflib
import pytest
import trimesh

from src.renderers.ict import (
    DEFAULT_ICT_MODEL_PATH,
    ICT_MATERIAL_ORDER,
    clear_ict_model_cache,
    export_phase1_preview_glb,
    ict_model_available,
    load_ict_model,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MANIFEST_PATH = BASE_DIR / "assets" / "third_party" / "manifest.json"
LICENSES_MD_PATH = BASE_DIR / "assets" / "LICENSES.md"

requires_ict_phase1 = pytest.mark.skipif(
    not ict_model_available(),
    reason="assets/ict/ict_model.npz not compiled yet",
)


@requires_ict_phase1
def test_ict_third_party_manifest_and_licenses_provenance():
    assert MANIFEST_PATH.exists(), "assets/third_party/manifest.json missing"
    assert LICENSES_MD_PATH.exists(), "assets/LICENSES.md missing"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ict_entries = manifest.get("ict_facekit", [])
    assert len(ict_entries) >= 158, f"Expected >=158 ICT-FaceKit entries, got {len(ict_entries)}"

    names = {e["name"] for e in ict_entries}
    assert "generic_neutral_mesh.obj" in names
    assert "vertex_indices.json" in names
    assert "jawOpen.obj" in names
    assert "mouthSmile_L.obj" in names
    assert "mouthSmile_R.obj" in names
    assert "PupilDilate_L.obj" in names
    assert "PupilDilate_R.obj" in names
    for i in range(100):
        assert f"identity{i:03d}.obj" in names

    licenses_text = LICENSES_MD_PATH.read_text(encoding="utf-8")
    for e in ict_entries:
        assert e["license"] == "MIT"
        assert len(e["sha256"]) == 64
        assert int(e["size_bytes"]) > 0
        assert e["sha256"] in licenses_text, f"SHA-256 for {e['name']} missing from assets/LICENSES.md"


@requires_ict_phase1
def test_ict_model_load_latency_under_250ms_and_zero_nans():
    clear_ict_model_cache()
    t0 = time.perf_counter()
    model = load_ict_model(DEFAULT_ICT_MODEL_PATH, use_cache=False)
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert cold_ms < 250.0, f"ICT cold load took {cold_ms:.1f} ms (must be < 250 ms)"

    # Verify size stays compact (~20-35 MB)
    npz_mb = DEFAULT_ICT_MODEL_PATH.stat().st_size / (1024 * 1024)
    assert 15.0 <= npz_mb <= 35.0, f"Unexpected ict_model.npz size {npz_mb:.2f} MB"

    assert model.canonical_vertex_count == 26719
    assert model.v_neutral.shape == (26719, 3)
    assert model.facs_count == 53
    assert len(model.expression_names) == 57
    assert model.expression_deltas.shape == (57, 26719, 3)
    assert len(model.identity_names) == 100
    assert model.identity_deltas.shape == (100, 26719, 3)

    # Zero NaNs / Infs everywhere
    for arr in (
        model.v_neutral,
        model.expression_deltas.astype(np.float32),
        model.identity_deltas.astype(np.float32),
        model.identity_singular_norms,
        model.oral_shell_bind_w,
        model.oral_shell_rest_offset,
        model.oral_shell_uv,
    ):
        assert np.isfinite(arr).all()


@requires_ict_phase1
def test_ict_submesh_topology_uvs_and_process_false_indexing():
    model = load_ict_model()
    assert model.material_names == ICT_MATERIAL_ORDER

    expected_vert_counts = {
        "M_Face": 9547,
        "M_BackHead": 5082,
        "M_Teeth": 5352,
        "M_GumsTongue": 3362,
        "M_ScleraLeft": 802,
        "M_ScleraRight": 802,
        "M_IrisLeft": 918,
        "M_IrisRight": 918,
        "M_LacrimalFluid": 408,
        "M_EyeBlend": 48,
        "M_EyeOcclusion": 304,
        "M_EyeLashes": 1368,
    }
    assert sum(expected_vert_counts.values()) == 28911

    covered_canonical = []
    for mat_name in ICT_MATERIAL_ORDER:
        sub = model.submeshes[mat_name]
        assert sub.vertex_count == expected_vert_counts[mat_name], f"{mat_name} vertex count mismatch"
        assert sub.orig_v.min() >= 0 and sub.orig_v.max() < 26719
        assert sub.faces.min() >= 0 and sub.faces.max() < sub.vertex_count
        assert np.isfinite(sub.uv).all()
        assert float(sub.uv.min()) >= 0.0 and float(sub.uv.max()) <= 1.0

        # Ensure trimesh(process=False) keeps exact vertex count and order (0.0 drift)
        pos, faces, uv, _ = model.extract_submesh(mat_name, viewer_space=False)
        tm = trimesh.Trimesh(vertices=pos, faces=faces, process=False)
        assert len(tm.vertices) == sub.vertex_count
        assert np.allclose(tm.vertices, model.v_neutral[sub.orig_v], atol=0.0)
        covered_canonical.append(sub.orig_v)

    all_used = np.unique(np.concatenate(covered_canonical))
    assert len(all_used) == 26719, f"Expected all 26,719 canonical verts used across 12 materials, got {len(all_used)}"


@requires_ict_phase1
def test_ict_anatomical_masks_and_pivots():
    model = load_ict_model()
    required_masks = (
        "face",
        "cheeks",
        "eyelids",
        "lips",
        "nose",
        "forehead",
        "neck",
        "jaw",
        "scalp",
        "oral_cavity",
    )
    for m_name in required_masks:
        assert m_name in model.masks, f"Missing required mask {m_name!r}"
        idx = model.masks[m_name]
        assert len(idx) >= 50, f"Mask {m_name!r} suspiciously small: {len(idx)}"
        assert idx.min() >= 0 and idx.max() < 26719

    # Bilateral balance check on eyelids, cheeks, and eyeballs
    assert abs(len(model.masks["left_eyelid"]) - len(model.masks["right_eyelid"])) <= 4
    assert abs(len(model.masks["left_cheek"]) - len(model.masks["right_cheek"])) <= 4
    assert len(model.masks["left_eyeball"]) == len(model.masks["right_eyeball"])
    assert len(model.masks["landmarks_68"]) == 68

    # Pivots: neck < head < jaw < eyes vertically, and symmetric L/R eyes (+X = left, -X = right)
    p = model.joint_pivots
    assert set(p.keys()) == {"neck", "head", "jaw", "left_eye", "right_eye"}
    assert p["neck"][1] < p["head"][1] < p["jaw"][1] < p["left_eye"][1]
    assert p["left_eye"][0] > 2.5 and p["right_eye"][0] < -2.5
    assert np.isclose(p["left_eye"][0], -p["right_eye"][0], atol=1e-4)
    assert np.isclose(p["left_eye"][1], p["right_eye"][1], atol=1e-4)
    assert np.isclose(p["left_eye"][2], p["right_eye"][2], atol=1e-4)


@requires_ict_phase1
def test_native_jaw_open_maxilla_vs_mandible_coherence_and_zero_stretched_triangles():
    model = load_ict_model()
    v0 = model.v_neutral
    v_jaw = model.deform_canonical(expression_weights={"jawOpen": 1.0})
    d_jaw = v_jaw - v0

    upper_teeth = model.masks["teeth_upper"]
    lower_teeth = model.masks["teeth_lower"]
    assert len(upper_teeth) > 2000 and len(lower_teeth) > 2000

    # 1. Maxillary upper teeth remain completely stationary (< 0.05 mm = 0.005 cm)
    upper_disp_cm = np.linalg.norm(d_jaw[upper_teeth], axis=1)
    assert float(upper_disp_cm.max()) < 0.005, f"Upper teeth moved in jawOpen: {upper_disp_cm.max():.4f} cm"

    # 2. Mandibular lower teeth open downward cleanly (> 2.2 cm = 22 mm) as a coherent rigid arch
    lower_dy_cm = d_jaw[lower_teeth, 1]
    assert float(lower_dy_cm.mean()) < -2.2, f"Lower teeth did not drop enough: mean dy={lower_dy_cm.mean():.3f} cm"

    p0 = v0[lower_teeth].astype(np.float64)
    p1 = v_jaw[lower_teeth].astype(np.float64)
    c0, c1 = p0.mean(axis=0), p1.mean(axis=0)
    u_mat, _, vt_mat = np.linalg.svd((p0 - c0).T @ (p1 - c1))
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1] *= -1.0
        rot = vt_mat.T @ u_mat.T
    rigid_recon = (rot @ (p0 - c0).T).T + c1
    rigid_err_mm = float(np.max(np.linalg.norm(rigid_recon - p1, axis=1)) * 10.0)
    assert rigid_err_mm < 0.5, f"Lower dental arch deformed non-rigidly ({rigid_err_mm:.3f} mm > 0.5 mm)"

    # 3. Zero stretched "silver curtain" triangles in M_Teeth across upper & lower arches
    teeth_sub = model.submeshes["M_Teeth"]
    t0 = v0[teeth_sub.orig_v][teeth_sub.faces]
    t1 = v_jaw[teeth_sub.orig_v][teeth_sub.faces]
    e0 = np.linalg.norm(t0[:, [1, 2, 0]] - t0, axis=-1).max(axis=1)
    e1 = np.linalg.norm(t1[:, [1, 2, 0]] - t1, axis=-1).max(axis=1)
    stretch_ratio = e1 / np.maximum(e0, 1e-5)
    assert float(stretch_ratio.max()) < 1.05, f"Stretched tooth triangle detected: ratio={stretch_ratio.max():.3f}"


@requires_ict_phase1
def test_native_mouth_smile_zero_lip_tooth_clipping_and_closed_oral_shell():
    model = load_ict_model()
    v_smile = model.deform_canonical(
        expression_weights={"mouthSmile_L": 1.0, "mouthSmile_R": 1.0, "cheekSquint_L": 0.25, "cheekSquint_R": 0.25}
    )

    # Anterior central incisors vs anterior vermilion lip surface (|x| < 1.2 cm): lips stay cleanly in front or parted above
    teeth_pts = v_smile[model.masks["teeth_upper"]]
    central_incisors = teeth_pts[(np.abs(teeth_pts[:, 0]) < 1.2) & (teeth_pts[:, 2] > 9.5)]
    incisor_max_z = float(central_incisors[:, 2].max())

    upper_lip_pts = v_smile[model.masks["upper_lip"]]
    anterior_upper_lip = upper_lip_pts[np.abs(upper_lip_pts[:, 0]) < 1.2]
    lip_front_z = float(np.percentile(anterior_upper_lip[:, 2], 90))
    assert lip_front_z > incisor_max_z + 0.15, (
        f"Upper teeth clipped through upper lip in smile: lip_z={lip_front_z:.3f} vs incisor_z={incisor_max_z:.3f}"
    )

    # Verify closed dark oral cavity shell stays finite and behind teeth/lips under jawOpen
    v_jaw = model.deform_canonical(expression_weights={"jawOpen": 1.0})
    oral_pos, oral_faces, oral_uv = model.evaluate_oral_cavity_shell(v_jaw, viewer_space=False)
    assert np.isfinite(oral_pos).all() and np.isfinite(oral_uv).all()
    assert len(oral_faces) > 4200
    # Pharyngeal cap vertices sit deep in the throat (z < 4.0 cm) and inside neck skin bounds
    cap_pos, cap_faces, _ = model.evaluate_oral_cavity_shell(v_jaw, viewer_space=False, pharyngeal_cap_only=True)
    assert len(cap_faces) == 108  # 36 * 3 sealed pharyngeal cap triangles
    assert float(cap_pos[:, 2].max()) < 4.0 and float(cap_pos[:, 2].min()) > 0.4


@requires_ict_phase1
def test_phase1_preview_glb_roundtrip_and_morph_accessors(tmp_path: Path):
    glb_path = tmp_path / "ict_phase1_neutral.glb"
    export_phase1_preview_glb(glb_path)
    assert glb_path.exists() and glb_path.stat().st_size > 200_000

    gltf = pygltflib.GLTF2().load(str(glb_path))
    assert gltf.asset.extras["pipeline"] == "anatomica_v3_ict_phase1"
    rig_targets = gltf.asset.extras["anatomica_rig"]["target_names"]
    assert "jaw_open" in rig_targets
    assert "smile_left" in rig_targets
    assert "smile_right" in rig_targets

    mesh_by_name = {m.name: m for m in (gltf.meshes or [])}
    for req_mesh in ("M_Face", "M_BackHead", "M_Teeth", "M_GumsTongue", "M_OralCavity"):
        assert req_mesh in mesh_by_name, f"Missing mesh {req_mesh} in exported GLB"
        prim = mesh_by_name[req_mesh].primitives[0]
        pos_count = gltf.accessors[prim.attributes.POSITION].count
        assert prim.targets, f"Expected glTF morph targets on {req_mesh}"
        for tgt in prim.targets:
            tgt_count = gltf.accessors[tgt["POSITION"]].count
            assert tgt_count == pos_count
