from pathlib import Path
import time

import numpy as np
import pytest
import trimesh

from src.renderers.flame import (
    apply_base_betas_and_normalize,
    apply_clinical_deformations,
    apply_dimorphic_sculpt,
    apply_geriatric_sculpt,
    apply_neoteny_sculpt,
    load_flame_masks,
    load_flame_model,
    load_loop_subdiv,
    map_schema_to_parameters,
)
from src.renderers.parametric import ParametricRenderer
from src.renderers.parametric_v1 import ParametricRenderer as ParametricV1Renderer
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)

FLAME_DIR = Path("assets/flame")
FLAME_PKL = FLAME_DIR / "flame2023_Open.pkl"
SUBDIV_NPZ = FLAME_DIR / "loop_subdiv_L1.npz"

requires_flame = pytest.mark.skipif(
    not (FLAME_PKL.exists() and SUBDIV_NPZ.exists()),
    reason="FLAME pickle or loop_subdiv_L1.npz not available",
)


def _v1_5k_verts(renderer: ParametricV1Renderer, schema: TraitSchema) -> np.ndarray:
    flame_data = load_flame_model(FLAME_PKL)
    masks = load_flame_masks(FLAME_DIR)
    params = renderer.map_schema_to_parameters(schema)
    verts, age_years, maturity, geriatric_strength = apply_base_betas_and_normalize(
        flame_data, masks, schema, params
    )
    dummy_c = np.zeros((len(verts), 4), dtype=np.float64)
    verts = renderer._apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
    verts = renderer._apply_dimorphic_sculpt(
        verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0))
    )
    verts = renderer._apply_geriatric_sculpt(verts, dummy_c, masks, geriatric_strength)
    return verts


def _v2_5k_verts(schema: TraitSchema, with_clinical: bool = False) -> np.ndarray:
    flame_data = load_flame_model(FLAME_PKL)
    masks = load_flame_masks(FLAME_DIR)
    params = map_schema_to_parameters(schema)
    verts, age_years, maturity, geriatric_strength = apply_base_betas_and_normalize(
        flame_data, masks, schema, params
    )
    verts = apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
    verts = apply_dimorphic_sculpt(
        verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0))
    )
    verts = apply_geriatric_sculpt(verts, None, masks, geriatric_strength)
    if with_clinical:
        verts, _ = apply_clinical_deformations(verts, masks, params["blendshape_weights"])
    return verts


@requires_flame
def test_loop_subdiv_operator_invariants_and_speed():
    flame_data = load_flame_model(FLAME_PKL)
    op = load_loop_subdiv(FLAME_DIR)
    assert op is not None
    assert op.S.shape == (20018, 5023)
    assert op.faces_hi.shape == (39904, 3)

    row_sums = np.asarray(op.S.sum(axis=1)).ravel()
    assert np.max(np.abs(row_sums - 1.0)) < 1e-10
    assert op.split_uv.min() >= 0.0 and op.split_uv.max() <= 1.0
    assert len(op.masks_hi) >= 14

    v_template = flame_data["v_template"]
    timings_ms = []
    for _ in range(25):
        t0 = time.perf_counter()
        v_hi = op.subdivide_vertices(v_template)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    assert v_hi.shape == (20018, 3)
    assert float(np.median(timings_ms)) < 5.0


@requires_flame
def test_midline_pinch_fixed_in_v2_dimorphic_sculpt():
    flame_data = load_flame_model(FLAME_PKL)
    masks = load_flame_masks(FLAME_DIR)
    schema_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    schema_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)

    params_f = map_schema_to_parameters(schema_f)
    v_before, _, mat_f, _ = apply_base_betas_and_normalize(flame_data, masks, schema_f, params_f)

    v1_renderer = ParametricV1Renderer()
    v1_after = v1_renderer._apply_dimorphic_sculpt(v_before.copy(), masks, "female", mat_f, 1.0)
    v2_after = apply_dimorphic_sculpt(v_before.copy(), masks, "female", mat_f, 1.0)

    # Check vertices away from exact numeric zero (|x| > 1e-3) for sign flips across x=0
    non_center = np.abs(v_before[:, 0]) > 1e-3
    v1_crossovers = int(np.sum((v_before[non_center, 0] * v1_after[non_center, 0]) < 0.0))
    v2_crossovers = int(np.sum((v_before[non_center, 0] * v2_after[non_center, 0]) < 0.0))
    assert v1_crossovers > 0, "Expected v1 np.sign sculpt to exhibit midline crossover"
    assert v2_crossovers == 0, f"v2 tanh sculpt had {v2_crossovers} midline crossovers"

    # Preserve demographic jaw separation (male > female)
    v_f = _v2_5k_verts(schema_f)
    v_m = _v2_5k_verts(schema_m)
    face_idx = masks["face"]
    def _jaw_width(v):
        fv = v[face_idx]
        fv = fv[fv[:, 2] > 0.0]
        band = fv[(fv[:, 1] > -0.38) & (fv[:, 1] < -0.08)]
        return float(band[:, 0].max() - band[:, 0].min())
    assert _jaw_width(v_m) > _jaw_width(v_f) + 0.04


@requires_flame
def test_clinical_laterality_parity_with_v1():
    masks = load_flame_masks(FLAME_DIR)
    base_schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04, signs=[])

    v1_renderer = ParametricV1Renderer()
    v1_neutral = _v1_5k_verts(v1_renderer, base_schema)
    v2_neutral = _v2_5k_verts(base_schema, with_clinical=True)

    for sign_id, region in [("ptosis", "eyelid"), ("facial_droop", "mouth")]:
        s_right = base_schema.model_copy(
            update={"signs": [ClinicalSign(sign=sign_id, severity=Severity.MODERATE, region=region, laterality=Laterality.RIGHT)]}
        )
        params_r = map_schema_to_parameters(s_right)
        v2_right = _v2_5k_verts(s_right, with_clinical=True)
        delta_v2 = v2_right - v2_neutral

        # Also apply identical clinical deformation on v1 neutral for delta parity
        v1_right, _ = apply_clinical_deformations(v1_neutral.copy(), masks, params_r["blendshape_weights"])
        delta_v1 = v1_right - v1_neutral

        # Patient right is -X; patient left is +X (Gaussian tail at x=+0.05 matches v1)
        right_side = v2_neutral[:, 0] < -0.05
        left_side = v2_neutral[:, 0] > 0.05
        assert float(delta_v2[right_side, 1].min()) < -0.03
        assert float(np.max(np.abs(delta_v2[left_side]))) < 2.5e-3
        assert float(np.max(np.abs(delta_v2[right_side]))) > 20.0 * float(np.max(np.abs(delta_v2[left_side])))
        # Clinical deformation engine produces equivalent unilateral displacement magnitudes
        assert float(delta_v1[right_side, 1].min()) < -0.03
        assert np.allclose(delta_v2, delta_v1, atol=1.5e-2)


@requires_flame
def test_human_demographic_proportions_across_life_stages():
    masks = load_flame_masks(FLAME_DIR)
    face_idx = masks["face"]
    neck_idx = masks["neck"]
    el_idx = masks["left_eyeball"]
    er_idx = masks["right_eyeball"]

    def _metrics(sex: Sex, age: AgeGroup, years: float):
        v = _v2_5k_verts(TraitSchema(sex=sex, age=age, age_years=years, skin_tone=MonkSkinTone.MONK_04))
        fv = v[face_idx]
        fv = fv[fv[:, 2] > 0.0]
        jaw_band = fv[(fv[:, 1] > -0.38) & (fv[:, 1] < -0.08)]
        jaw_w = float(jaw_band[:, 0].max() - jaw_band[:, 0].min())
        neck_w = float(np.ptp(v[neck_idx, 0]))
        eye_y = 0.5 * (float(v[el_idx, 1].mean()) + float(v[er_idx, 1].mean()))
        cranium_ratio = (float(v[:, 1].max()) - eye_y) / max(eye_y - float(fv[:, 1].min()), 1e-4)
        return jaw_w, neck_w, cranium_ratio

    inf_jaw, _, inf_cr = _metrics(Sex.FEMALE, AgeGroup.INFANT, 0.8)
    ch_f_jaw, _, ch_cr = _metrics(Sex.FEMALE, AgeGroup.CHILD, 7.0)
    tn_m_jaw, _, _ = _metrics(Sex.MALE, AgeGroup.ADOLESCENT, 15.0)
    ad_f_jaw, ad_f_neck, ad_cr = _metrics(Sex.FEMALE, AgeGroup.ADULT, 35.0)
    ad_m_jaw, ad_m_neck, _ = _metrics(Sex.MALE, AgeGroup.ADULT, 35.0)

    assert ad_m_jaw > ad_f_jaw + 0.08
    assert ad_m_neck > ad_f_neck + 0.10
    assert tn_m_jaw < ad_m_jaw
    assert ch_f_jaw < ad_m_jaw
    assert inf_cr > ch_cr > ad_cr
    assert inf_jaw > 0.0


@requires_flame
def test_v2_glb_roundtrip_uv_and_subdiv_counts(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)],
    )
    out_png = tmp_path / "v2_roundtrip.png"
    res = ParametricRenderer().render(schema, out_png)
    assert res.error is None
    assert res.metadata["subdiv_applied"] is True
    assert res.metadata["has_uv"] is True

    glb_path = out_png.with_suffix(".glb")
    glb_bytes = glb_path.read_bytes()
    assert b"TEXCOORD_0" in glb_bytes
    assert (b"baseColorTexture" in glb_bytes) or (b"COLOR_0" in glb_bytes)

    loaded = trimesh.load(glb_path, process=False)
    assert isinstance(loaded, trimesh.Scene)
    assert "flame_head" in loaded.graph.nodes_geometry
    _, head_geom_name = loaded.graph["flame_head"]
    head_geom = loaded.geometry[head_geom_name]
    assert len(head_geom.vertices) >= 20000
    assert len(head_geom.faces) == 39904
    uv = getattr(head_geom.visual, "uv", None)
    assert uv is not None and len(uv) == len(head_geom.vertices)
    assert float(uv.min()) >= 0.0 and float(uv.max()) <= 1.0
    v_attrs = getattr(head_geom, "vertex_attributes", None) or {}
    mat = getattr(head_geom.visual, "material", None)
    assert (getattr(mat, "baseColorTexture", None) is not None) or any(
        k in ("COLOR_0", "_COLOR_0") for k in v_attrs
    )
