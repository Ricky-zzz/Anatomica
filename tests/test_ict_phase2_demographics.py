"""Phase 2 unit tests for ICT-FaceKit demographic identity curation, pediatric/geriatric sculpts, ethnicity, and BMI."""

from __future__ import annotations

import numpy as np
import pytest

from src.renderers.ict import (
    BMI_IDENTITY_BASIS,
    ETHNICITY_IDENTITY_BASES,
    analyze_identity_modes,
    evaluate_demographic_shape,
    ict_model_available,
    infer_bmi_from_schema,
    infer_ethnicity_from_schema,
    load_ict_model,
)
from src.renderers.ict.sculpt import _FEMALE_IDENTITY_ANCHORS, _MALE_IDENTITY_ANCHORS
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

requires_ict_model = pytest.mark.skipif(
    not ict_model_available(),
    reason="assets/ict/ict_model.npz not compiled yet",
)


def _fit_sphere_err(pts: np.ndarray) -> float:
    pts64 = np.asarray(pts, dtype=np.float64)
    a_mat = np.column_stack([2.0 * pts64, np.ones(len(pts64), dtype=np.float64)])
    b_vec = np.sum(pts64**2, axis=1)
    sol, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    c = sol[:3]
    r = float(np.sqrt(max(sol[3] + float(np.sum(c**2)), 1e-8)))
    return float(np.max(np.abs(np.linalg.norm(pts64 - c, axis=1) - r)))


@requires_ict_model
def test_identity_mode_audit_and_strict_symmetry_curation():
    model = load_ict_model()
    audit = analyze_identity_modes(model)

    assert len(audit["modes"]) == 100
    sym_set = set(audit["symmetric_mode_indices"])
    assert len(sym_set) >= 70
    assert 9 in audit["antisymmetric_mode_indices"]
    assert 20 in audit["antisymmetric_mode_indices"]

    # Every curated PCA index across sex/age, ethnicity, and BMI must be strictly symmetric
    used_indices = set(BMI_IDENTITY_BASIS.keys())
    for anchor in (*_FEMALE_IDENTITY_ANCHORS, *_MALE_IDENTITY_ANCHORS):
        used_indices.update(anchor.keys())
    for basis in ETHNICITY_IDENTITY_BASES.values():
        used_indices.update(basis.keys())

    bad = sorted(idx for idx in used_indices if idx not in sym_set)
    assert not bad, f"Antisymmetric Light-Stage modes leaked into demographic bases: {bad}"


@requires_ict_model
def test_nine_archetypes_finite_and_bilaterally_symmetric():
    model = load_ict_model()
    lc = model.masks["left_cheek"]
    rc = model.masks["right_cheek"]
    le = model.masks["left_eyeball"]
    re = model.masks["right_eyeball"]

    specs = [
        ("infant", "female", "infant", 0.8),
        ("child", "female", "child", 7.0),
        ("teen_female", "female", "adolescent", 15.5),
        ("teen_male", "male", "adolescent", 16.0),
        ("adult_female", "female", "adult", 28.0),
        ("adult_male", "male", "adult", 30.0),
        ("middle_female", "female", "adult", 50.0),
        ("elderly_female", "female", "geriatric", 76.0),
        ("elderly_male", "male", "geriatric", 76.0),
    ]
    for label, sex, ag, yrs in specs:
        res = evaluate_demographic_shape(model, sex=sex, age_group=ag, age_years=yrs)
        v = res.verts_cm
        assert v.shape == (26719, 3)
        assert np.isfinite(v).all(), f"{label} produced non-finite vertices"
        # Check bilateral Y/Z symmetry of cheeks and eyeballs
        cheek_dy = abs(float(v[lc, 1].mean() - v[rc, 1].mean()))
        cheek_dz = abs(float(v[lc, 2].mean() - v[rc, 2].mean()))
        eye_dy = abs(float(v[le, 1].mean() - v[re, 1].mean()))
        assert cheek_dy < 0.03 and cheek_dz < 0.03 and eye_dy < 0.02, (
            f"{label} broke bilateral symmetry: cheek_dy={cheek_dy:.4f}, cheek_dz={cheek_dz:.4f}, eye_dy={eye_dy:.4f}"
        )


@requires_ict_model
def test_sexual_dimorphism_separation_male_vs_female():
    model = load_ict_model()
    lm = model.masks["landmarks_68"]
    neck = model.masks["neck"]

    res_f = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)
    res_m = evaluate_demographic_shape(model, sex="male", age_group="adult", age_years=30.0)
    vf, vm = res_f.verts_cm, res_m.verts_cm

    def _stats(v: np.ndarray):
        pts = v[lm]
        jaw_w = float(abs(pts[12, 0] - pts[4, 0]))
        brow_prom = float(pts[17:27, 2].mean() - pts[36:48, 2].mean())
        face_len = float(pts[27, 1] - pts[8, 1])
        mn = v[neck]
        mn = mn[(mn[:, 1] > -12.5) & (mn[:, 1] < -8.5)]
        neck_w = float(np.percentile(mn[:, 0], 95) - np.percentile(mn[:, 0], 5))
        return jaw_w, brow_prom, face_len, neck_w

    jf, bf, ff, nf = _stats(vf)
    jm, bm, fm, nm = _stats(vm)

    assert jm > jf + 0.5, f"Male jaw ({jm:.2f}) should be clearly broader than female ({jf:.2f})"
    assert bm > bf + 0.25, f"Male brow prominence ({bm:.2f}) should exceed female ({bf:.2f})"
    assert fm > ff + 0.4, f"Male facial length ({fm:.2f}) should exceed female ({ff:.2f})"
    assert nm > nf + 1.0, f"Male neck width ({nm:.2f}) should exceed female ({nf:.2f})"


@requires_ict_model
def test_pediatric_allometry_and_eyeball_sphericity():
    model = load_ict_model()
    lm = model.masks["landmarks_68"]
    sclera_l = np.unique(model.submeshes["M_ScleraLeft"].orig_v)
    sclera_r = np.unique(model.submeshes["M_ScleraRight"].orig_v)
    neutral_err_l = _fit_sphere_err(model.v_neutral[sclera_l])

    res_inf = evaluate_demographic_shape(model, sex="female", age_group="infant", age_years=0.8)
    res_ch = evaluate_demographic_shape(model, sex="female", age_group="child", age_years=7.0)
    res_ad = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)
    res_el = evaluate_demographic_shape(model, sex="female", age_group="geriatric", age_years=76.0)

    # 1. Apparent iris-to-sclera proportion decreases monotonically from infant -> child -> adult -> elderly
    assert res_inf.iris_scale_factor > res_ch.iris_scale_factor > res_ad.iris_scale_factor > res_el.iris_scale_factor

    # 2. Neurocranium-to-lower-face ratio: (crown_y - eye_y) / (eye_y - menton_y) strictly higher in Infant > Child > Adult
    def _cran_face_ratio(v: np.ndarray) -> float:
        crown_y = float(v[:, 1].max())
        eye_y = float(v[lm[36:48], 1].mean())
        chin_y = float(v[lm[8], 1])
        return (crown_y - eye_y) / max(eye_y - chin_y, 1e-4)

    r_inf = _cran_face_ratio(res_inf.verts_cm)
    r_ch = _cran_face_ratio(res_ch.verts_cm)
    r_ad = _cran_face_ratio(res_ad.verts_cm)
    assert r_inf > r_ch > r_ad, f"Expected neurocranium-to-face ratio infant({r_inf:.3f}) > child({r_ch:.3f}) > adult({r_ad:.3f})"

    # 3. Spherical eyeball geometry preserved (isotropic scale around sphere center => zero ellipsoid squashing)
    for lbl, res in (("infant", res_inf), ("child", res_ch)):
        err_l = _fit_sphere_err(res.verts_cm[sclera_l])
        err_r = _fit_sphere_err(res.verts_cm[sclera_r])
        assert abs(err_l - neutral_err_l * res.ocular_scale_factor) < 0.025, (
            f"{lbl} left eyeball lost sphericity: err={err_l:.4f} cm vs expected ~{neutral_err_l * res.ocular_scale_factor:.4f}"
        )
        assert abs(err_l - err_r) < 0.01


@requires_ict_model
def test_ethnicity_and_bmi_schema_resolution_and_monotonicity():
    model = load_ict_model()

    # Schema prompt & override resolution
    s_fil = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, raw_input="Filipino teenage girl with runny nose")
    s_afr = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, raw_input="35yo African man with jaundice")
    s_ob = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, raw_input="obese 52-year-old man")
    s_uw = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.GERIATRIC, raw_input="frail underweight 78yo woman")
    assert infer_ethnicity_from_schema(s_fil) == "southeast_east_asian"
    assert infer_ethnicity_from_schema(s_afr) == "african"
    assert infer_bmi_from_schema(s_ob) > 0.5
    assert infer_bmi_from_schema(s_uw) < -0.5

    # All 4 ethnic bases produce distinct, moderate structural variations (no extreme caricatures)
    base_v = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=26.0, ethnicity="neutral").verts_cm
    eth_verts = {}
    for eth in ("southeast_east_asian", "caucasian", "african", "hispanic_south_asian"):
        ev = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=26.0, ethnicity=eth).verts_cm
        diff_cm = float(np.linalg.norm(ev - base_v, axis=1).max())
        assert 0.08 < diff_cm < 1.5, f"Ethnicity {eth} max disp out of natural bounds: {diff_cm:.3f} cm"
        eth_verts[eth] = ev
    assert float(np.linalg.norm(eth_verts["southeast_east_asian"] - eth_verts["caucasian"], axis=1).max()) > 0.20

    # BMI monotonicity: buccal cheek width & neck width strictly increase from underweight -> healthy -> high BMI
    lc = model.masks["left_cheek"]
    rc = model.masks["right_cheek"]
    neck = model.masks["neck"]
    widths = []
    neck_ws = []
    for bmi in (-0.9, 0.0, 0.85):
        v = evaluate_demographic_shape(model, sex="male", age_group="adult", age_years=32.0, bmi_offset=bmi).verts_cm
        widths.append(float(v[lc, 0].mean() - v[rc, 0].mean()))
        mn = v[neck]
        mn = mn[(mn[:, 1] > -12.5) & (mn[:, 1] < -8.5)]
        neck_ws.append(float(np.percentile(mn[:, 0], 95) - np.percentile(mn[:, 0], 5)))
    assert widths[0] < widths[1] < widths[2], f"Expected monotonic buccal width across BMI: {widths}"
    assert neck_ws[0] < neck_ws[1] < neck_ws[2], f"Expected monotonic neck width across BMI: {neck_ws}"


@requires_ict_model
def test_facs_smile_and_jaw_open_remain_clip_free_across_demographics():
    model = load_ict_model()
    d_smile = model.combine_expression_deltas({"mouthSmile_L": 1.0, "mouthSmile_R": 1.0, "cheekSquint_L": 0.25, "cheekSquint_R": 0.25})
    d_jaw = model.get_expression_delta("jawOpen", 1.0)

    for label, sex, ag, yrs in (
        ("infant", "female", "infant", 0.8),
        ("child", "female", "child", 7.0),
        ("teen_female", "female", "adolescent", 15.5),
        ("adult_male", "male", "adult", 30.0),
        ("elderly_male", "male", "geriatric", 76.0),
    ):
        base = evaluate_demographic_shape(model, sex=sex, age_group=ag, age_years=yrs).verts_cm
        for expr_name, delta in (("smile", d_smile), ("jawOpen", d_jaw)):
            v = base + delta
            assert np.isfinite(v).all()
            teeth_pts = v[model.masks["teeth_upper"]]
            incisors = teeth_pts[(np.abs(teeth_pts[:, 0]) < 1.2) & (teeth_pts[:, 2] > float(teeth_pts[:, 2].max()) - 1.2)]
            lip_pts = v[model.masks["upper_lip"]]
            ant_lip = lip_pts[np.abs(lip_pts[:, 0]) < 1.2]
            assert float(np.percentile(ant_lip[:, 2], 90)) > float(incisors[:, 2].max()) + 0.08, (
                f"Lip/incisor clipping on {label} under {expr_name}"
            )
