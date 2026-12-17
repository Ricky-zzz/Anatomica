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


def test_v1_frozen_byte_for_byte_reproducibility(tmp_path):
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

    out_v1 = tmp_path / "v1" / "case.png"
    out_v2 = tmp_path / "v2" / "case.png"
    res_v1 = ParametricV1Renderer().render(schema, out_v1)
    res_v2 = ParametricRenderer().render(schema, out_v2)

    assert res_v1.error is None
    assert res_v2.error is None
    assert out_v1.exists() and out_v2.exists()

    glb_v1 = out_v1.with_suffix(".glb")
    glb_v2 = out_v2.with_suffix(".glb")
    assert glb_v1.exists() and glb_v2.exists()

    flame_open = Path("assets/flame/flame2023_Open.pkl")
    if flame_open.exists():
        assert res_v1.metadata.get("is_flame_native") is True
        assert res_v2.metadata.get("is_flame_native") is True

    assert _sha256(out_v1) == _sha256(out_v2)
    assert _sha256(glb_v1) == _sha256(glb_v2)
