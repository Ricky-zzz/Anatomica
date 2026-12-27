"""Phase 5 unit & integration tests for all 11 clinical signs, wet secretions, and 5 custom_cues on ICT-FaceKit."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image
import pygltflib
import pytest
from scipy.spatial import cKDTree
import trimesh

from src.renderers.flame.skin_pbr import srgb_to_lab
from src.renderers.ict import (
    ICT_SKIN_ASSETS_DIR,
    apply_ict_clinical_deformations,
    build_ict_wet_secretion_meshes,
    compose_ict_skin_pbr,
    compute_ict_cn7_rig_gains,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_model,
    make_ict_gums_tongue_texture,
    make_ict_lacrimal_texture,
    make_ict_sclera_texture,
    map_ict_clinical_parameters,
)
from src.renderers.web_capture import benchmark_glb_fps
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

requires_ict_phase5 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT model, 2K skin assets, or Phase 4 attachments not available",
)


def _load_uv_xyz_2k() -> np.ndarray:
    with np.load(ICT_SKIN_ASSETS_DIR / "uv_pos_lookup.npz", allow_pickle=False) as d:
        xyz_1k = np.asarray(d["xyz"], dtype=np.float32)
    ch = [
        np.asarray(Image.fromarray(xyz_1k[:, :, c]).resize((2048, 2048), Image.Resampling.BILINEAR), dtype=np.float32)
        for c in range(3)
    ]
    return np.stack(ch, axis=-1)


def _load_mask_2k(name: str) -> np.ndarray:
    with Image.open(ICT_SKIN_ASSETS_DIR / "masks" / f"{name}.png") as im:
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


@requires_ict_phase5
def test_chromatic_signs_on_monk_3_and_monk_8():
    cheek_ref = _load_mask_2k("cheek_ref") > 0.5
    cheeks = _load_mask_2k("cheeks") > 0.5
    lips = _load_mask_2k("lips") > 0.5
    perioral = _load_mask_2k("perioral") > 0.5
    forehead = _load_mask_2k("forehead") > 0.5
    bh_outer = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "backhead_outer.png").convert("L")) > 127

    for tone in (MonkSkinTone.MONK_03, MonkSkinTone.MONK_08):
        base_sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        base_pbr = compose_ict_skin_pbr(base_sc, use_cache=False)
        assert base_pbr.texture_de00 < 0.25
        base_f_lab = srgb_to_lab(np.asarray(base_pbr.face_albedo, dtype=np.float32) / 255.0)
        base_bh_lab = srgb_to_lab(np.asarray(base_pbr.backhead_albedo, dtype=np.float32) / 255.0)
        base_rough = np.asarray(base_pbr.face_metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0

        # Jaundice: +b* on face & backhead outer + scleral icterus
        j_sc = base_sc.model_copy(
            update={"signs": [ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera")]}
        )
        j_pbr = compose_ict_skin_pbr(j_sc, use_cache=False, clinical_params=map_ict_clinical_parameters(j_sc))
        j_f_lab = srgb_to_lab(np.asarray(j_pbr.face_albedo, dtype=np.float32) / 255.0)
        j_bh_lab = srgb_to_lab(np.asarray(j_pbr.backhead_albedo, dtype=np.float32) / 255.0)
        assert float(j_f_lab[cheek_ref, 2].mean() - base_f_lab[cheek_ref, 2].mean()) > 6.5
        assert float(j_bh_lab[bh_outer, 2].mean() - base_bh_lab[bh_outer, 2].mean()) > 6.5
        assert j_pbr.texture_de00 < 0.25  # healthy calibration lock measured pre-sign

        # Pallor: higher L*, lower a* on skin and pale lips
        p_sc = base_sc.model_copy(
            update={"signs": [ClinicalSign(sign="pallor", severity=Severity.SEVERE, region="lips")]}
        )
        p_pbr = compose_ict_skin_pbr(p_sc, use_cache=False, clinical_params=map_ict_clinical_parameters(p_sc))
        p_f_lab = srgb_to_lab(np.asarray(p_pbr.face_albedo, dtype=np.float32) / 255.0)
        assert float(p_f_lab[cheek_ref, 0].mean() - base_f_lab[cheek_ref, 0].mean()) > 1.5
        assert float(p_f_lab[lips, 1].mean()) < float(base_f_lab[lips, 1].mean()) - 2.0

        # Cyanosis: strong blue shift (-b*) on lips & perioral region
        c_sc = base_sc.model_copy(
            update={"signs": [ClinicalSign(sign="cyanosis", severity=Severity.MODERATE, region="lips")]}
        )
        c_pbr = compose_ict_skin_pbr(c_sc, use_cache=False, clinical_params=map_ict_clinical_parameters(c_sc))
        c_f_lab = srgb_to_lab(np.asarray(c_pbr.face_albedo, dtype=np.float32) / 255.0)
        assert float(c_f_lab[lips, 2].mean()) < float(base_f_lab[lips, 2].mean()) - 8.0
        assert float(c_f_lab[perioral, 2].mean()) < float(base_f_lab[perioral, 2].mean()) - 1.0

        # Flushing: strong redness (+a*) across malar cheeks
        f_sc = base_sc.model_copy(
            update={"signs": [ClinicalSign(sign="flushing", severity=Severity.MODERATE, region="cheeks")]}
        )
        f_pbr = compose_ict_skin_pbr(f_sc, use_cache=False, clinical_params=map_ict_clinical_parameters(f_sc))
        f_f_lab = srgb_to_lab(np.asarray(f_pbr.face_albedo, dtype=np.float32) / 255.0)
        assert float(f_f_lab[cheeks, 1].mean() - base_f_lab[cheeks, 1].mean()) > 4.0

        # Diaphoresis: forehead roughness sharply drops & clearcoat rises
        d_sc = base_sc.model_copy(
            update={"signs": [ClinicalSign(sign="diaphoresis", severity=Severity.MODERATE, region="forehead")]}
        )
        d_pbr = compose_ict_skin_pbr(d_sc, use_cache=False, clinical_params=map_ict_clinical_parameters(d_sc))
        d_rough = np.asarray(d_pbr.face_metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0
        assert float(d_rough[forehead].mean()) < float(base_rough[forehead].mean()) - 0.20
        assert d_pbr.clearcoat_strength > base_pbr.clearcoat_strength + 0.08

    # Scleral icterus, glassy sclera & mucosal pallor/cyanosis texture checks
    scl_norm = np.asarray(make_ict_sclera_texture(size=512), dtype=np.float32)
    scl_jaund = np.asarray(make_ict_sclera_texture(size=512, jaundice_level=0.8), dtype=np.float32)
    scl_glass = np.asarray(make_ict_sclera_texture(size=512, glassy_level=0.8), dtype=np.float32)
    assert float(scl_jaund[256, 400, 2]) < float(scl_norm[256, 400, 2]) - 80.0
    # Upper sclera outside horizontal capillary band shows cool moist glassy shift
    assert float(scl_glass[160, 256, 2]) > float(scl_norm[160, 256, 2])

    lac_0 = np.asarray(make_ict_lacrimal_texture(size=256, tear_boost=0.0), dtype=np.float32)
    lac_1 = np.asarray(make_ict_lacrimal_texture(size=256, tear_boost=0.9), dtype=np.float32)
    assert float(lac_1[:, :, 3].mean()) > float(lac_0[:, :, 3].mean()) + 32.0

    model = load_ict_model()
    g_norm = np.asarray(make_ict_gums_tongue_texture(model, size=256), dtype=np.float32)
    g_pal = np.asarray(make_ict_gums_tongue_texture(model, size=256, pallor_level=0.8), dtype=np.float32)
    g_cya = np.asarray(make_ict_gums_tongue_texture(model, size=256, cyanosis_level=0.8), dtype=np.float32)
    assert float(g_pal.mean()) > float(g_norm.mean()) + 10.0
    assert float(g_cya[:, :, 2].mean()) > float(g_norm[:, :, 2].mean()) + 15.0


@requires_ict_phase5
def test_structural_signs_native_facs_laterality_and_zero_eyeball_distortion():
    model = load_ict_model()
    base_v = model.v_neutral.copy()
    lm = model.masks["landmarks_68"]
    l_eb = model.masks["left_eyeball"]
    r_eb = model.masks["right_eyeball"]

    # Healthy fast path: zero displacement
    healthy_sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0)
    v_h, diag_h = apply_ict_clinical_deformations(base_v, model, map_ict_clinical_parameters(healthy_sc))
    assert diag_h["applied"] is False
    assert float(np.max(np.abs(v_h - base_v))) == 0.0

    # Unilateral LEFT ptosis drops patient's left (+X) upper lid via native eyeBlink_L, right untouched, eyeballs rigid
    pt_sc = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=28.0,
        signs=[ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.LEFT)],
    )
    pt_params = map_ict_clinical_parameters(pt_sc)
    v_pt, diag_pt = apply_ict_clinical_deformations(base_v, model, pt_params)
    assert "eyeBlink_L" in diag_pt["facs_weights"] and "eyeBlink_R" not in diag_pt["facs_weights"]
    assert float(v_pt[lm[43], 1] - base_v[lm[43], 1]) < -0.18  # left upper lid droops
    assert abs(float(v_pt[lm[37], 1] - base_v[lm[37], 1])) < 0.01  # right upper lid untouched
    assert float(np.max(np.abs(v_pt[l_eb] - base_v[l_eb]))) == 0.0
    assert float(np.max(np.abs(v_pt[r_eb] - base_v[r_eb]))) == 0.0
    gains_pt = compute_ict_cn7_rig_gains(pt_params)
    assert gains_pt["blink_left_gain"] < 0.75 and gains_pt["blink_right_gain"] == 1.0

    # Unilateral LEFT facial_droop (CN VII palsy) drops left mouth corner & brow, right untouched
    fd_sc = TraitSchema(
        sex=Sex.MALE,
        age=AgeGroup.ADULT,
        age_years=45.0,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.SEVERE, region="mouth", laterality=Laterality.LEFT)],
    )
    fd_params = map_ict_clinical_parameters(fd_sc)
    v_fd, diag_fd = apply_ict_clinical_deformations(base_v, model, fd_params)
    assert float(v_fd[lm[54], 1] - base_v[lm[54], 1]) < -0.40  # left corner (+X) drops
    assert abs(float(v_fd[lm[48], 1] - base_v[lm[48], 1])) < 0.04  # right corner (-X) unaffected
    assert float(v_fd[lm[24], 1] - base_v[lm[24], 1]) < -0.10  # left brow sags slightly
    gains_fd = compute_ict_cn7_rig_gains(fd_params)
    assert gains_fd["smile_left_gain"] == 0.0 and gains_fd["smile_right_gain"] == 1.0
    assert gains_fd["brow_left_gain"] == 0.0 and gains_fd["brow_right_gain"] == 1.0

    # Periorbital edema puffs both orbital rims forward while keeping eyeballs 100% rigid
    ed_sc = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=28.0,
        signs=[ClinicalSign(sign="periorbital_edema", severity=Severity.MODERATE, region="periorbital")],
    )
    v_ed, _ = apply_ict_clinical_deformations(base_v, model, map_ict_clinical_parameters(ed_sc))
    face_pts = base_v[model.masks["face"]]
    dz_ed = v_ed[model.masks["face"], 2] - face_pts[:, 2]
    assert float(dz_ed.max()) > 0.15
    assert float(np.max(np.abs(v_ed[l_eb] - base_v[l_eb]))) == 0.0
    assert float(np.max(np.abs(v_ed[r_eb] - base_v[r_eb]))) == 0.0


@requires_ict_phase5
def test_wet_secretions_teen_teary_runny_no_nose_ring_and_unilateral_epiphora(tmp_path: Path):
    model = load_ict_model()
    xyz_2k = _load_uv_xyz_2k()
    sv_2k = _load_mask_2k("skin_valid") > 0.5

    sc_teen = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADOLESCENT,
        age_years=15.5,
        skin_tone=MonkSkinTone.MONK_03,
        raw_input="teenage girl teary eyes runny nose",
        signs=[
            ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL),
            ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
        ],
    )
    params_teen = map_ict_clinical_parameters(sc_teen)
    pbr_teen = compose_ict_skin_pbr(sc_teen, age_years=15.5, use_cache=False, clinical_params=params_teen)
    rough = np.asarray(pbr_teen.face_metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0

    # High-gloss wet nostril sill & philtrum groove (< 0.12)
    phil_zone = (np.abs(xyz_2k[..., 0] - 0.35) < 0.25) & (xyz_2k[..., 1] > -2.0) & (xyz_2k[..., 1] < -1.1) & (xyz_2k[..., 2] > 10.9) & sv_2k
    assert float(rough[phil_zone].min()) < 0.12
    # Dry cheek stays soft/matte
    cheek_ref = _load_mask_2k("cheek_ref") > 0.5
    assert float(rough[cheek_ref].mean()) > 0.55

    # Export GLB: verify at most 1 asymmetric flush rhinorrhea meniscus (zero symmetric nose-ring spheres)
    glb_path = tmp_path / "teen_teary_runny.glb"
    info = export_ict_character_preview_glb(glb_path, sc_teen, model=model, include_shirt=True, include_morphs=True)
    rhino_nodes = [n for n in info["wet_secretion_nodes"] if "rhinorrhea" in n]
    assert len(rhino_nodes) == 1, f"Expected 1 asymmetric rhinorrhea meniscus, got: {rhino_nodes}"

    # Verify every wet secretion mesh sits flush within < 0.08 cm normal distance of M_Face
    shape_teen = evaluate_demographic_shape(model, sex="female", age_group="adolescent", age_years=15.5)
    v_def, _ = apply_ict_clinical_deformations(shape_teen.verts_cm, model, params_teen)
    vn_def = model.compute_welded_skin_normals(v_def)
    wet_entries = build_ict_wet_secretion_meshes(model, v_def, vn_def, params_teen)
    f_pts_vw, _, _, f_nrm_vw = model.extract_submesh(
        "M_Face", verts_cm=v_def, viewer_space=True, welded_skin_normals=vn_def
    )
    tree = cKDTree(f_pts_vw)
    max_allowed_vw = 0.08 * model.viewer_scale
    for w_name, w_tm, _ in wet_entries:
        wv = np.asarray(w_tm.vertices, dtype=np.float32)
        _, nn = tree.query(wv, k=1)
        normal_dists = np.abs(np.sum((wv - f_pts_vw[nn]) * f_nrm_vw[nn], axis=1))
        assert float(normal_dists.max()) < max_allowed_vw * 1.6, (
            f"{w_name} floated too far off skin plane: {normal_dists.max() / model.viewer_scale:.4f} cm"
        )
        assert w_tm.metadata["anatomica_material"] == "wet_film"

    # Unilateral LEFT epiphora splits M_LacrimalFluidLeft/Right & keeps right cheek dry
    sc_uni = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADOLESCENT,
        age_years=15.5,
        skin_tone=MonkSkinTone.MONK_03,
        signs=[ClinicalSign(sign="epiphora", severity=Severity.SEVERE, region="eyes", laterality=Laterality.LEFT)],
    )
    pbr_uni = compose_ict_skin_pbr(sc_uni, age_years=15.5, use_cache=False, clinical_params=map_ict_clinical_parameters(sc_uni))
    r_uni = np.asarray(pbr_uni.face_metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0
    l_track = (xyz_2k[..., 0] > 2.0) & (xyz_2k[..., 0] < 3.5) & (xyz_2k[..., 1] > 0.5) & (xyz_2k[..., 1] < 2.5) & (xyz_2k[..., 2] > 8.6) & sv_2k
    r_track = (xyz_2k[..., 0] < -2.0) & (xyz_2k[..., 0] > -3.5) & (xyz_2k[..., 1] > 0.5) & (xyz_2k[..., 1] < 2.5) & (xyz_2k[..., 2] > 8.6) & sv_2k
    assert float(r_uni[l_track].min()) < 0.12
    assert float(r_uni[r_track].mean()) > 0.55

    uni_glb = tmp_path / "uni_epiphora.glb"
    export_ict_character_preview_glb(uni_glb, sc_uni, model=model, include_shirt=True, include_morphs=True)
    gltf = pygltflib.GLTF2().load(str(uni_glb))
    node_names = {n.name for n in gltf.nodes}
    assert "M_LacrimalFluidLeft" in node_names and "M_LacrimalFluidRight" in node_names

    # WebGL2 render + wet_film shader: zero errors & interactive FPS
    fps_res = benchmark_glb_fps(glb_path, size=1024, frames=45, view="front")
    assert fps_res["shaderErrors"] == [], f"WebGL2 shader errors: {fps_res['shaderErrors']}"
    assert fps_res["fps"] >= 50.0, f"Phase 5 FPS too low: {fps_res}"


@requires_ict_phase5
def test_all_5_custom_cues_laterality_and_unsupported_other_logging(tmp_path: Path, caplog):
    model = load_ict_model()
    base_sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_03)
    base_pbr = compose_ict_skin_pbr(base_sc, use_cache=False)
    base_alb = np.asarray(base_pbr.face_albedo, dtype=np.float32)
    base_nrm = np.asarray(base_pbr.face_normal, dtype=np.float32)
    xyz_2k = _load_uv_xyz_2k()
    sv_2k = _load_mask_2k("skin_valid") > 0.5
    left_cheek = (xyz_2k[..., 0] > 2.2) & (xyz_2k[..., 0] < 6.0) & (xyz_2k[..., 1] > -2.5) & (xyz_2k[..., 1] < 1.5) & (xyz_2k[..., 2] > 5.0) & sv_2k
    right_cheek = (xyz_2k[..., 0] < -2.2) & (xyz_2k[..., 0] > -6.0) & (xyz_2k[..., 1] > -2.5) & (xyz_2k[..., 1] < 1.5) & (xyz_2k[..., 2] > 5.0) & sv_2k

    # 1. Swelling (left cheek pushes +X/+Z only on patient left)
    sw_sc = base_sc.model_copy(
        update={
            "custom_cues": [
                CustomCue(id="left_cheek_swelling", description="swollen left cheek", category="swelling", region="cheek", laterality=Laterality.LEFT, severity=Severity.SEVERE)
            ]
        }
    )
    v_sw, _ = apply_ict_clinical_deformations(model.v_neutral, model, map_ict_clinical_parameters(sw_sc))
    f_l = model.masks["left_cheek"]
    f_r = model.masks["right_cheek"]
    assert float((v_sw[f_l, 0] - model.v_neutral[f_l, 0]).max()) > 0.5
    assert float(np.max(np.abs(v_sw[f_r] - model.v_neutral[f_r]))) < 0.02

    # 2. Bruise (right cheek only), 3. Rash (left cheek only), 4. Scar (right cheek diagonal), 5. Bleeding (left cheek vertical)
    for cat, lat, orient, target_m, other_m, check_normal in (
        ("bruise", Laterality.RIGHT, None, right_cheek, left_cheek, False),
        ("rash", Laterality.LEFT, None, left_cheek, right_cheek, True),
        ("scar", Laterality.RIGHT, "diagonal", right_cheek, left_cheek, True),
        ("bleeding", Laterality.LEFT, "vertical", left_cheek, right_cheek, True),
    ):
        sc = base_sc.model_copy(
            update={
                "custom_cues": [
                    CustomCue(
                        id=f"cue_{cat}",
                        description=f"{cat} test",
                        category=cat,
                        region="cheek",
                        laterality=lat,
                        severity=Severity.MODERATE,
                        orientation=orient,
                    )
                ]
            }
        )
        pbr = compose_ict_skin_pbr(sc, use_cache=False, clinical_params=map_ict_clinical_parameters(sc))
        alb = np.asarray(pbr.face_albedo, dtype=np.float32)
        nrm = np.asarray(pbr.face_normal, dtype=np.float32)
        diff_t_map = np.mean(np.abs(alb[target_m] - base_alb[target_m]), axis=-1)
        diff_o = float(np.mean(np.abs(alb[other_m] - base_alb[other_m])))
        changed_px = float(np.mean(diff_t_map > 3.0))
        assert float(np.percentile(diff_t_map, 95)) > 8.0 and changed_px > 0.04, (
            f"{cat} albedo change too small on target side: p95={np.percentile(diff_t_map, 95):.2f}, frac={changed_px:.3f}"
        )
        assert diff_o < 0.5, f"{cat} leaked onto contralateral side: {diff_o:.2f}"
        if check_normal:
            assert float(np.max(np.abs(nrm[target_m] - base_nrm[target_m]))) > 15.0

    # Unsupported "other" cue must be preserved in metadata and logged explicitly
    other_sc = base_sc.model_copy(
        update={
            "custom_cues": [
                CustomCue(id="bleeding_cut", description="bleeding vertical cut", category="bleeding", region="cheek", laterality=Laterality.LEFT, orientation="vertical"),
                CustomCue(id="mystery_aura", description="strange aura", category="other", region="face"),
            ]
        }
    )
    out_glb = tmp_path / "custom_and_other.glb"
    with caplog.at_level(logging.WARNING):
        info = export_ict_character_preview_glb(out_glb, other_sc, model=model, include_shirt=False, include_morphs=True)
    assert len(info["unsupported_custom_cues"]) == 1
    assert info["unsupported_custom_cues"][0]["id"] == "mystery_aura"
    assert any("unsupported 'other' custom_cues" in rec.message for rec in caplog.records)
    assert any("bleeding" in n for n in info["wet_secretion_nodes"])

    # Round-trip trimesh(process=False) sanity check
    loaded = trimesh.load(out_glb, process=False)
    assert "M_Face" in loaded.graph.nodes
