import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import trimesh

from config.settings import settings
from scripts.run_benchmark import run_benchmark
from scripts.validate_3d_gate import run_verification_gate
from src.agents.parser import ParserAgent
from src.pipeline.orchestrator import GenerationPipeline, _nudge_arm2_params
from src.renderers.flame import attachments_available, compose_skin_pbr, map_schema_to_parameters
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
from src.utils.iqa import is_iqa_available, score_topiq_nr_face
from src.utils.run_store import export_runs_csv

FLAME_PKL = Path("assets/flame/flame2023_Open.pkl")

requires_v2_full = pytest.mark.skipif(
    not (FLAME_PKL.exists() and attachments_available()),
    reason="FLAME pickle or v2 assets not available",
)


@requires_v2_full
def test_pipeline_defaults_to_v3_and_records_engine_and_csv(tmp_path, monkeypatch):
    for name in ("arm1", "arm2", "runs", "logs"):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(settings, f"{name}_dir", d)

    pipe = GenerationPipeline(offline=True)
    assert pipe.arm2_engine == "v3"
    assert isinstance(pipe.parametric_renderer, ParametricRenderer)
    assert pipe.parametric_renderer.engine == "v3"

    # execute_arm tracks arm2_engine
    schema = ParserAgent(provider="offline").parse("adult female with right ptosis, monk_4")
    arm_out = pipe.execute_arm(schema, arm_choice=1)
    assert arm_out["arm2_engine"] == "v3"
    audit = json.loads(arm_out["json_path"].read_text(encoding="utf-8"))
    assert audit["arm2_engine"] == "v3"

    # execute_run_stream tracks arm2_engine + CSV export columns
    events = list(
        pipe.execute_run_stream(
            prompt="adult female with jaundice and cyanosis, monk_4",
            mode="compare",
        )
    )
    final_run = [e["run"] for e in events if e["type"] == "run_complete"][0]
    assert final_run["arm2_engine"] == "v3"
    assert final_run["arms"]["arm2"]["arm2_engine"] == "v3"
    assert final_run["arms"]["arm2"]["metrics"]["pbr_applied"] is True

    csv_text = export_runs_csv()
    rows = list(csv.DictReader(csv_text.splitlines()))
    assert len(rows) == 1
    assert rows[0]["arm2_engine"] == "v3"
    assert rows[0]["arm2_offscreen_backend"] in {"playwright_three", "pyrender", "cpu_smooth"}


@requires_v2_full
def test_nudge_arm2_params_measurably_changes_v2_render(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT),
        ],
    )
    r = ParametricRenderer(engine="v2", offscreen_backend="pyrender", render_size=256)
    res_before = r.render(schema, tmp_path / "before.png")
    v_before = trimesh.load(res_before.metadata["glb_path"], process=False).geometry["flame_head"].vertices
    pbr_before = np.asarray(
        compose_skin_pbr(schema, r.map_schema_to_parameters(schema), 0.0, resolution=512, use_cache=False).albedo,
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

    res_after = r.render(schema, tmp_path / "after.png")
    v_after = trimesh.load(res_after.metadata["glb_path"], process=False).geometry["flame_head"].vertices
    pbr_after = np.asarray(
        compose_skin_pbr(schema, r.map_schema_to_parameters(schema), 0.0, resolution=512, use_cache=False).albedo,
        dtype=np.float32,
    )

    # Lid geometry deepened on right eye & skin albedo darkened noticeably
    assert float(np.max(np.abs(v_after - v_before))) > 0.015
    assert float(pbr_after.mean()) < float(pbr_before.mean()) - 3.0


@requires_v2_full
def test_validate_3d_gate_branch_a_passes(tmp_path):
    report = run_verification_gate(
        output_path=tmp_path / "gate_report.json",
        skip_branch_b=True,
        fast_monk=True,
        engine="v3",
        skip_perf=True,
    )
    assert report["overall_passed"] is True
    assert report["branch_a_passed"] is True
    for check_res in report["branch_a"].values():
        assert check_res["passed"] is True


@requires_v2_full
def test_benchmark_suite_coverage_and_offline_smoke(tmp_path):
    cases_obj = json.loads(Path("config/benchmark_cases.json").read_text(encoding="utf-8"))
    cases = cases_obj["cases"]
    assert 24 <= len(cases) <= 30

    signs_cfg = json.loads(Path("config/signs.json").read_text(encoding="utf-8"))
    catalog_ids = {
        entry["id"]
        for entries in (signs_cfg.get("categories") or {}).values()
        for entry in entries
    }
    covered_ids = {
        sg["sign"]
        for c in cases
        for sg in (c.get("expected_signs") or [])
    }
    assert catalog_ids.issubset(covered_ids), f"Missing signs: {catalog_ids - covered_ids}"

    summary = run_benchmark(
        cases_path=Path("config/benchmark_cases.json"),
        arms=("arm1", "arm2_v2"),
        offline=True,
        skip_iqa=True,
        limit=2,
        output_dir=tmp_path / "bench_smoke",
    )
    csv_path = Path(summary["csv_path"])
    assert csv_path.exists()
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {r["arm"] for r in rows} == {"arm1", "arm2_v2"}
    assert Path(tmp_path / "bench_smoke" / "benchmark_summary.json").exists()


@pytest.mark.skipif(not is_iqa_available(), reason="pyiqa/torch not installed")
@requires_v2_full
def test_topiq_nr_face_iqa_scores_v2_image(tmp_path):
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    out_png = tmp_path / "iqa_test.png"
    res = ParametricRenderer(render_size=512).render(schema, out_png)
    assert res.error is None
    score = score_topiq_nr_face(out_png)
    assert score is not None
    assert 0.0 < score <= 1.0
