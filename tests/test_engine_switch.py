import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from config.settings import Settings
from src.pipeline.orchestrator import GenerationPipeline
from src.renderers import ParametricRenderer, create_parametric_renderer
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
    assert s_default.arm2_engine == "v3"

    s_v3 = Settings(_env_file=None, ARM2_ENGINE=" V3 ")
    assert s_v3.arm2_engine == "v3"

    s_v2 = Settings(_env_file=None, ARM2_ENGINE=" V2 ")
    assert s_v2.arm2_engine == "v2"

    for unsupported in ("v1", "v4", "invalid"):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, ARM2_ENGINE=unsupported)


def test_create_parametric_renderer_and_pipeline_wiring():
    r_v3 = create_parametric_renderer("v3")
    assert isinstance(r_v3, ParametricRenderer)
    assert r_v3.engine == "v3"

    r_v2 = create_parametric_renderer("v2")
    assert isinstance(r_v2, ParametricRenderer)
    assert r_v2.engine == "v2"

    for unsupported in ("v1", "invalid"):
        with pytest.raises(ValueError):
            create_parametric_renderer(unsupported)

    pipe_v3 = GenerationPipeline(offline=True)
    assert pipe_v3.arm2_engine == "v3"
    assert isinstance(pipe_v3.parametric_renderer, ParametricRenderer)
    assert pipe_v3.parametric_renderer.engine == "v3"

    pipe_v2 = GenerationPipeline(offline=True, arm2_engine="v2")
    assert isinstance(pipe_v2.parametric_renderer, ParametricRenderer)
    assert pipe_v2.parametric_renderer.engine == "v2"


def test_v2_determinism_and_geometry(tmp_path):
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

    out_v2_a = tmp_path / "v2_a" / "case.png"
    out_v2_b = tmp_path / "v2_b" / "case.png"

    res_v2_a = ParametricRenderer(engine="v2").render(schema, out_v2_a)
    res_v2_b = ParametricRenderer(engine="v2").render(schema, out_v2_b)

    for res in (res_v2_a, res_v2_b):
        assert res.error is None
        assert res.image_path.exists()
        assert res.image_path.with_suffix(".glb").exists()

    assert _sha256(out_v2_a.with_suffix(".glb")) == _sha256(out_v2_b.with_suffix(".glb"))

    arr_a = np.asarray(Image.open(out_v2_a), dtype=np.int16)
    arr_b = np.asarray(Image.open(out_v2_b), dtype=np.int16)
    assert float(np.mean(np.abs(arr_a - arr_b))) < 0.5

    flame_open = Path("assets/flame/flame2023_Open.pkl")
    if flame_open.exists():
        assert res_v2_a.metadata.get("is_flame_native") is True
        assert res_v2_a.metadata.get("subdiv_applied") is True
        assert res_v2_a.metadata.get("has_uv") is True
        assert res_v2_a.metadata.get("head_vertices", 0) >= 20000
        assert res_v2_a.metadata.get("head_faces") == 39904
