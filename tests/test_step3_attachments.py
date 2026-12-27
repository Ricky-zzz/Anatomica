from pathlib import Path
import time

import numpy as np
import pytest
import trimesh

from src.renderers.flame import (
    attachments_available,
    load_attachment,
    load_flame_model,
    load_loop_subdiv,
)
from src.renderers.parametric import ParametricRenderer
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

requires_step3 = pytest.mark.skipif(
    not (FLAME_PKL.exists() and attachments_available()),
    reason="FLAME pickle or fitted Step 3 attachments not available",
)

EXPECTED_ATTACHMENTS = (
    "eyelashes",
    "eye_occlusion",
    "lacrimal_meniscus",
    "teeth",
    "gums_tongue",
    "eyebrow_female",
    "eyebrow_male",
    "hair_long01",
    "hair_ponytail01",
    "hair_short01",
    "hair_short04",
)


@requires_step3
def test_attachments_load_and_evaluate_fast():
    fd = load_flame_model(FLAME_PKL)
    subdiv = load_loop_subdiv(FLAME_DIR)
    assert subdiv is not None
    v_hi = subdiv.subdivide_vertices(fd["v_template"])

    for name in EXPECTED_ATTACHMENTS:
        att = load_attachment(name)
        assert att is not None, f"Missing attachment {name}.npz"
        t0 = time.perf_counter()
        pts = att.evaluate(v_hi, subdiv.faces_hi)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert pts.ndim == 2 and pts.shape[1] == 3
        assert not np.isnan(pts).any()
        assert elapsed_ms < 20.0


@requires_step3
def test_ptosis_moves_eyelashes_unilaterally():
    r = ParametricRenderer(engine="v2")
    ff = r._resolve_flame_path()
    s_neutral = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04, signs=[])
    s_ptosis = s_neutral.model_copy(
        update={"signs": [ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)]}
    )

    sc_n, _ = r._build_flame_scene(ff, s_neutral, r.map_schema_to_parameters(s_neutral))
    sc_p, _ = r._build_flame_scene(ff, s_ptosis, r.map_schema_to_parameters(s_ptosis))

    v_n = np.asarray(sc_n.geometry["eyelashes"].vertices)
    v_p = np.asarray(sc_p.geometry["eyelashes"].vertices)
    dy = v_p[:, 1] - v_n[:, 1]

    right_lashes = v_n[:, 0] < -0.05
    left_lashes = v_n[:, 0] > 0.05
    assert float(dy[right_lashes].mean()) < -0.015
    assert float(dy[right_lashes].min()) < -0.025
    assert float(np.max(np.abs(dy[left_lashes]))) < 1e-4


@requires_step3
def test_step3_replaces_placeholders_and_zero_head_drift(tmp_path):
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    out_att = tmp_path / "with_att.png"
    out_no = tmp_path / "no_att.png"

    res_att = ParametricRenderer(engine="v2", enable_attachments=True).render(schema, out_att)
    res_no = ParametricRenderer(engine="v2", enable_attachments=False).render(schema, out_no)
    assert res_att.error is None
    assert res_att.metadata.get("attachments_applied") is True
    parts = set(res_att.metadata.get("attachment_parts") or [])

    for expected in (
        "shirt_bust",
        "eyelashes",
        "eye_occlusion",
        "lacrimal_meniscus",
        "teeth",
        "gums_tongue",
        "eye_cornea_left",
        "eye_cornea_right",
        "eyebrow_cards",
        "hair_cards",
    ):
        assert expected in parts, f"Missing Step 3 part {expected}"

    sc_att = trimesh.load(out_att.with_suffix(".glb"), process=False)
    for old_part in ("flame_hair_bun", "flame_hair_cap", "flame_neck_cap", "brow_left", "brow_right"):
        assert old_part not in sc_att.graph.nodes_geometry

    # Verify 0.0 mm head vertex drift from attachments
    sc_no = trimesh.load(out_no.with_suffix(".glb"), process=False)
    v_att = sc_att.geometry[sc_att.graph["flame_head"][1]].vertices
    v_no = sc_no.geometry[sc_no.graph["flame_head"][1]].vertices
    assert float(np.max(np.abs(v_att - v_no))) == 0.0


@requires_step3
def test_secretions_use_translucent_water_material():
    r = ParametricRenderer(engine="v2")
    ff = r._resolve_flame_path()
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        signs=[
            ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.RIGHT),
            ClinicalSign(sign="diaphoresis", severity=Severity.MODERATE, region="forehead"),
            ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
        ],
    )
    sc, _ = r._build_flame_scene(ff, schema, r.map_schema_to_parameters(schema))
    drop_names = [n for n in sc.geometry if n.startswith(("epiphora_right_drop_", "rhinorrhea_", "sweat_"))]
    assert len(drop_names) >= 5
    for name in drop_names:
        g = sc.geometry[name]
        mat = getattr(g.visual, "material", None)
        assert mat is not None
        assert getattr(mat, "alphaMode", None) == "BLEND"
        assert float(getattr(mat, "roughnessFactor", 1.0)) <= 0.08
    assert not any(n.startswith("epiphora_left_") for n in sc.geometry)


def test_licenses_ledger_covers_step3_assets():
    txt = Path("assets/LICENSES.md").read_text(encoding="utf-8")
    assert "ICT-FaceKit" in txt
    assert "MakeHuman" in txt
    assert "cotton_jersey" in txt
