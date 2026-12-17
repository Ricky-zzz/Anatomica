import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.settings import Settings
from src.pipeline.orchestrator import GenerationPipeline
from src.renderers import (
    ParametricRenderer,
    ParametricV1Renderer,
    create_parametric_renderer,
)
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_settings_arm2_engine_validation():
    s_default = Settings(_env_file=None)
    assert s_default.arm2_engine == "v1"

    s_v1 = Settings(_env_file=None, ARM2_ENGINE=" V1 ")
    assert s_v1.arm2_engine == "v1"

    s_v2 = Settings(_env_file=None, ARM2_ENGINE="v2")
    assert s_v2.arm2_engine == "v2"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ARM2_ENGINE="v3")


def test_create_parametric_renderer_and_pipeline_wiring():
    r_v1 = create_parametric_renderer("v1")
    r_v2 = create_parametric_renderer("v2")
    assert isinstance(r_v1, ParametricV1Renderer)
    assert isinstance(r_v2, ParametricRenderer)

    with pytest.raises(ValueError):
        create_parametric_renderer("invalid")

    pipe_v1 = GenerationPipeline(offline=True, arm2_engine="v1")
    pipe_v2 = GenerationPipeline(offline=True, arm2_engine="v2")
    assert isinstance(pipe_v1.parametric_renderer, ParametricV1Renderer)
    assert isinstance(pipe_v2.parametric_renderer, ParametricRenderer)


def test_v1_and_v2_determinism_and_v2_upgrade(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(
                sign="facial_droop",
                severity=Severity.MODERATE,
                region="mouth",
                laterality=Laterality.RIGHT,
            ),
            ClinicalSign(
                sign="jaundice",
                severity=Severity.MODERATE,
                region="sclera",
                laterality=None,
            ),
        ],
        raw_input="adult female with right facial droop and jaundice, monk_4",
    )

    out_v1_a = tmp_path / "v1_a" / "case.png"
    out_v1_b = tmp_path / "v1_b" / "case.png"
    out_v2_a = tmp_path / "v2_a" / "case.png"
    out_v2_b = tmp_path / "v2_b" / "case.png"

    res_v1_a = ParametricV1Renderer().render(schema, out_v1_a)
    res_v1_b = ParametricV1Renderer().render(schema, out_v1_b)
    res_v2_a = ParametricRenderer().render(schema, out_v2_a)
    res_v2_b = ParametricRenderer().render(schema, out_v2_b)

    for res in (res_v1_a, res_v1_b, res_v2_a, res_v2_b):
        assert res.error is None
        assert res.image_path.exists()
        assert res.image_path.with_suffix(".glb").exists()

    # Frozen v1 determinism & v2 GLB + PNG determinism
    assert _sha256(out_v1_a) == _sha256(out_v1_b)
    assert _sha256(out_v1_a.with_suffix(".glb")) == _sha256(out_v1_b.with_suffix(".glb"))
    assert _sha256(out_v2_a.with_suffix(".glb")) == _sha256(out_v2_b.with_suffix(".glb"))

    import numpy as np
    from PIL import Image
    arr_a = np.asarray(Image.open(out_v2_a), dtype=np.int16)
    arr_b = np.asarray(Image.open(out_v2_b), dtype=np.int16)
    assert float(np.mean(np.abs(arr_a - arr_b))) < 0.5

    flame_open = Path("assets/flame/flame2023_Open.pkl")
    if flame_open.exists():
        assert res_v1_a.metadata.get("is_flame_native") is True
        assert res_v2_a.metadata.get("is_flame_native") is True
        assert res_v2_a.metadata.get("subdiv_applied") is True
        assert res_v2_a.metadata.get("has_uv") is True
        assert res_v2_a.metadata.get("head_vertices", 0) >= 20000
        assert res_v2_a.metadata.get("head_faces") == 39904
        assert _sha256(out_v1_a.with_suffix(".glb")) != _sha256(out_v2_a.with_suffix(".glb"))
