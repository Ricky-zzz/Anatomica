from pathlib import Path
from fastapi.testclient import TestClient
from config.settings import settings
from src.agents.parser import ParserAgent
from src.pipeline.orchestrator import GenerationPipeline
from src.renderers.parametric import ParametricRenderer
from src.utils.llm_client import parse_json_with_meta
from src.utils.run_store import clear_all_runs, count_result_files, delete_run, list_runs, save_run
import web_app


def test_parse_json_with_meta_tracks_first_try():
    raw_obj, first_try_raw = parse_json_with_meta('{"sex": "female"}')
    assert first_try_raw is True
    assert raw_obj == {"sex": "female"}

    fenced_obj, first_try_fenced = parse_json_with_meta('```json\n{"sex": "male"}\n```')
    assert first_try_fenced is False
    assert fenced_obj == {"sex": "male"}


def test_parametric_renderer_exports_glb_and_png(tmp_path):
    schema = ParserAgent(provider="offline").parse(
        "adult female with right facial droop and epiphora on the right eye, monk_4"
    )
    sign_names = {s.sign for s in schema.signs}
    assert {"facial_droop", "epiphora"}.issubset(sign_names)

    out_png = tmp_path / "arm2_head.png"
    res = ParametricRenderer().render(schema, out_png)
    assert res.error is None
    assert out_png.exists()
    assert Path(res.metadata["glb_path"]).exists()
    assert res.metadata["is_schematic"] is False
    assert res.metadata["parameters"]["material_tints"]["epiphora_right"] > 0


def test_stream_compare_and_web_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "arm1_dir", tmp_path / "arm1")
    monkeypatch.setattr(settings, "arm2_dir", tmp_path / "arm2")
    monkeypatch.setattr(settings, "runs_dir", tmp_path / "runs")
    monkeypatch.setattr(settings, "logs_dir", tmp_path / "logs")
    (tmp_path / "arm1").mkdir()
    (tmp_path / "arm2").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "logs").mkdir()

    pipeline = GenerationPipeline(offline=True)
    events = list(
        pipeline.execute_run_stream(
            prompt="adult female with right facial droop and cyanosis, monk_4",
            mode="compare",
            model_override="glm-5.3-flash",
            temperature=0.1,
        )
    )
    types = [e["type"] for e in events]
    assert "run_start" in types
    assert "arm_complete" in types
    assert "run_complete" in types

    final_run = [e["run"] for e in events if e["type"] == "run_complete"][0]
    run_id = final_run["run_id"]
    assert "arm1" in final_run["arms"]
    assert "arm2" in final_run["arms"]
    assert final_run["category"] == "Asymmetric"
    assert (tmp_path / "logs" / f"{run_id}.log").exists()
    assert len(final_run["arms"]["arm1"]["attempt_history"]) == 1

    client = TestClient(web_app.app)
    assert client.get("/").status_code == 200
    assert client.get("/api/config").status_code == 200
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    assert any(r["run_id"] == run_id for r in runs_resp.json()["runs"])

    insights_resp = client.get("/api/insights")
    assert insights_resp.status_code == 200
    assert insights_resp.json()["total_runs"] >= 1

    csv_resp = client.get("/api/export?format=csv")
    assert csv_resp.status_code == 200
    assert run_id in csv_resp.text

    html_resp = client.get("/")
    assert "confirmDeleteRun" in html_resp.text
    assert "confirmClearAll" in html_resp.text
    assert "delete-modal" in html_resp.text
    assert 'id="nav-library" data-nav="library" class="nav-item"' in html_resp.text
    assert 'id="nav-insights" data-nav="insights" class="nav-item"' in html_resp.text
    assert "insights-kpi-grid" in html_resp.text
    assert "insights-sign-tbody" in html_resp.text

    del_resp = client.delete(f"/api/runs/{run_id}?delete_results=true")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_run"] is True
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}").status_code == 404
    assert count_result_files() == 0


def test_delete_run_and_clear_all_store_helpers(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    arm1_dir = results_dir / "arm1"
    arm2_dir = results_dir / "arm2"
    runs_dir = results_dir / "runs"
    logs_dir = results_dir / "logs"
    for d in (arm1_dir, arm2_dir, runs_dir, logs_dir):
        d.mkdir(parents=True)
        (d / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(settings, "results_dir", results_dir)
    monkeypatch.setattr(settings, "arm1_dir", arm1_dir)
    monkeypatch.setattr(settings, "arm2_dir", arm2_dir)
    monkeypatch.setattr(settings, "runs_dir", runs_dir)
    monkeypatch.setattr(settings, "logs_dir", logs_dir)

    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("keep me", encoding="utf-8")

    # Run 1: includes arm1 (with attempt history), arm2, log, plus a traversal attempt
    (arm1_dir / "r1.png").write_bytes(b"png1")
    (arm1_dir / "r1_attempt1.png").write_bytes(b"png1_att1")
    (arm1_dir / "r1.json").write_text("{}", encoding="utf-8")
    (arm2_dir / "r1.png").write_bytes(b"png2")
    (arm2_dir / "r1.glb").write_bytes(b"glb2")
    (arm2_dir / "r1.json").write_text("{}", encoding="utf-8")
    (logs_dir / "run_1.log").write_text("log1", encoding="utf-8")

    save_run({
        "run_id": "run_1",
        "created_at": "2026-12-03T01:00:00",
        "title": "Run 1",
        "prompt": "jaundice",
        "log_url": "/results/logs/run_1.log",
        "arms": {
            "arm1": {
                "image_url": "/results/arm1/r1.png",
                "json_url": "/results/arm1/r1.json",
                "attempt_history": [
                    {"attempt": 1, "image_url": "/results/arm1/r1_attempt1.png"},
                    {"attempt": 2, "image_url": "/results/arm1/../../secret.txt"},
                ],
            },
            "arm2": {
                "image_url": "/results/arm2/r1.png",
                "glb_url": "/results/arm2/r1.glb",
                "json_url": "/results/arm2/r1.json",
                "render_metadata": {"glb_path": str(arm2_dir / "r1.glb")},
            },
        },
    })

    # Run 2: preserve results on chat-only delete, then wipe via clear_all_runs
    (arm1_dir / "r2.png").write_bytes(b"png_r2")
    (logs_dir / "run_2.log").write_text("log2", encoding="utf-8")
    save_run({
        "run_id": "run_2",
        "created_at": "2026-12-03T02:00:00",
        "title": "Run 2",
        "prompt": "ptosis",
        "log_url": "/results/logs/run_2.log",
        "arms": {"arm1": {"image_url": "/results/arm1/r2.png"}},
    })

    assert delete_run("../secret") is None
    assert delete_run("missing_run") is None

    res1 = delete_run("run_1", delete_results=True)
    assert res1 is not None and res1["deleted_run"] is True
    assert not (runs_dir / "run_1.json").exists()
    assert not (arm1_dir / "r1.png").exists()
    assert not (arm1_dir / "r1_attempt1.png").exists()
    assert not (arm1_dir / "r1.json").exists()
    assert not (arm2_dir / "r1.png").exists()
    assert not (arm2_dir / "r1.glb").exists()
    assert not (arm2_dir / "r1.json").exists()
    assert not (logs_dir / "run_1.log").exists()
    assert outside_file.exists()

    # Delete run_2 chat only, keeping its result files
    res2 = delete_run("run_2", delete_results=False)
    assert res2 is not None and res2["deleted_files"] == []
    assert not (runs_dir / "run_2.json").exists()
    assert (arm1_dir / "r2.png").exists()
    assert (logs_dir / "run_2.log").exists()
    assert count_result_files() == 2

    # Clear all leftover results + confirm .gitkeep files stay intact
    cleared = clear_all_runs(delete_results=True)
    assert cleared["deleted_files_count"] == 2
    assert count_result_files() == 0
    assert list_runs() == []
    for d in (arm1_dir, arm2_dir, runs_dir, logs_dir):
        assert (d / ".gitkeep").exists()


def test_delete_endpoints_keep_results_and_clear_all(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    arm1_dir = results_dir / "arm1"
    arm2_dir = results_dir / "arm2"
    runs_dir = results_dir / "runs"
    logs_dir = results_dir / "logs"
    for d in (arm1_dir, arm2_dir, runs_dir, logs_dir):
        d.mkdir(parents=True)
        (d / ".gitkeep").write_text("", encoding="utf-8")

    monkeypatch.setattr(settings, "results_dir", results_dir)
    monkeypatch.setattr(settings, "arm1_dir", arm1_dir)
    monkeypatch.setattr(settings, "arm2_dir", arm2_dir)
    monkeypatch.setattr(settings, "runs_dir", runs_dir)
    monkeypatch.setattr(settings, "logs_dir", logs_dir)

    (arm1_dir / "a.png").write_bytes(b"a")
    (arm2_dir / "b.png").write_bytes(b"b")
    save_run({
        "run_id": "run_a",
        "created_at": "2026-12-03T01:00:00",
        "title": "Run A",
        "prompt": "pallor",
        "arms": {"arm1": {"image_url": "/results/arm1/a.png"}},
    })
    save_run({
        "run_id": "run_b",
        "created_at": "2026-12-03T02:00:00",
        "title": "Run B",
        "prompt": "cyanosis",
        "arms": {"arm2": {"image_url": "/results/arm2/b.png"}},
    })

    client = TestClient(web_app.app)
    resp_list = client.get("/api/runs")
    assert resp_list.status_code == 200
    assert len(resp_list.json()["runs"]) == 2
    assert resp_list.json()["result_files_count"] == 4

    # Delete run_a chat only (preserve results)
    resp_del_a = client.delete("/api/runs/run_a?delete_results=false")
    assert resp_del_a.status_code == 200
    assert (arm1_dir / "a.png").exists()
    assert not (runs_dir / "run_a.json").exists()

    # Clear all remaining chats and leftover results
    resp_clear = client.delete("/api/runs?delete_results=true")
    assert resp_clear.status_code == 200
    assert resp_clear.json()["deleted_runs"] == 1
    assert resp_clear.json()["deleted_files_count"] == 2
    assert client.get("/api/runs").json() == {"runs": [], "result_files_count": 0}
    assert (arm1_dir / ".gitkeep").exists()
    assert (runs_dir / ".gitkeep").exists()


def test_insights_clinical_metrics_and_per_sign_breakdown(tmp_path, monkeypatch):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "runs_dir", runs_dir)

    save_run({
        "run_id": "run_clinical_1",
        "created_at": "2026-12-14T10:00:00",
        "title": "Right droop + epiphora",
        "prompt": "adult female with right facial droop and epiphora, monk_4",
        "mode": "compare",
        "category": "Asymmetric",
        "schema": {
            "sex": "female",
            "age": "adult",
            "skin_tone": "monk_4",
            "signs": [
                {"sign": "facial_droop", "severity": "moderate", "region": "face", "laterality": "right"},
                {"sign": "epiphora", "severity": "moderate", "region": "eye", "laterality": "right"},
            ],
        },
        "agent_traces": {
            "parse": {"schema_first_try": True, "duration_ms": 2000.0, "total_tokens": 600},
        },
        "arms": {
            "arm1": {
                "status": "success",
                "is_mock": False,
                "steps": [{"id": "render", "duration_ms": 80000.0}],
                "verification": {
                    "present_signs": ["epiphora"],
                    "missing_signs": ["facial_droop"],
                    "extra_signs": ["left_facial_droop"],
                    "skin_tone_evaluated": "monk_6",
                    "plausibility_score_1_to_5": 2,
                },
                "attempt_history": [
                    {
                        "attempt": 1,
                        "error": None,
                        "verification": {
                            "present_signs": ["epiphora"],
                            "missing_signs": ["facial_droop"],
                            "extra_signs": [],
                        },
                    }
                ],
                "metrics": {
                    "time_s": 100.0,
                    "tokens": 10000,
                    "schema_first_try": True,
                    "accuracy_passed": False,
                    "recall_rate": 0.5,
                    "fixes_before_render": 2,
                },
            },
            "arm2": {
                "status": "success",
                "is_mock": False,
                "steps": [{"id": "render", "duration_ms": 2500.0}],
                "verification": {
                    "present_signs": ["facial_droop", "epiphora"],
                    "missing_signs": [],
                    "extra_signs": [],
                    "skin_tone_evaluated": "monk_4",
                    "plausibility_score_1_to_5": 4,
                },
                "attempt_history": [
                    {
                        "attempt": 1,
                        "error": None,
                        "verification": {
                            "present_signs": ["facial_droop", "epiphora"],
                            "missing_signs": [],
                            "extra_signs": [],
                        },
                    }
                ],
                "metrics": {
                    "time_s": 10.0,
                    "tokens": 2500,
                    "schema_first_try": True,
                    "accuracy_passed": True,
                    "recall_rate": 1.0,
                    "fixes_before_render": 0,
                },
            },
        },
    })

    client = TestClient(web_app.app)
    resp = client.get("/api/insights")
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_runs"] == 1
    assert data["paired_runs"] == 1
    assert data["head_to_head"]["arm2_speedup_x"] == 10.0
    assert data["head_to_head"]["arm2_wins_recall"] == 1
    assert data["head_to_head"]["arm1_wins_recall"] == 0
    assert data["parser"]["valid_first_try_pct"] == 100.0

    a1, a2 = data["arm1"], data["arm2"]
    assert a1["first_pass_pct"] == 0.0
    assert a2["first_pass_pct"] == 100.0
    assert a1["avg_plausibility"] == 2.0
    assert a2["avg_plausibility"] == 4.0
    assert a1["monk_match_pct"] == 0.0
    assert a1["avg_monk_drift"] == 2.0
    assert a1["skin_tone_mismatches"] == 1
    assert a2["monk_match_pct"] == 100.0
    assert a2["avg_monk_drift"] == 0.0
    assert a1["hallucination_rate_pct"] == 100.0
    assert a2["hallucination_rate_pct"] == 0.0
    assert a1["median_render_s"] == 80.0
    assert a2["median_render_s"] == 2.5
    assert a1["top_missed_signs"] == [{"sign": "facial_droop", "count": 1}]
    assert a1["top_extra_signs"] == [{"sign": "left_facial_droop", "count": 1}]

    by_sign = {row["sign"]: row for row in data["by_sign"]}
    assert by_sign["facial_droop"]["arm1_recall_pct"] == 0.0
    assert by_sign["facial_droop"]["arm2_recall_pct"] == 100.0
    assert by_sign["epiphora"]["arm1_recall_pct"] == 100.0
    assert by_sign["epiphora"]["arm2_recall_pct"] == 100.0


def test_humanized_comparison_summary_and_notes():
    from src.agents.verifier import _humanize_note
    from src.schema.trait_schema import ClinicalSign, Laterality, Severity, TraitSchema

    schema = TraitSchema(
        signs=[
            ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL)
        ]
    )
    summary = GenerationPipeline._build_comparison_summary(
        schema,
        {
            "arm1": {"metrics": {"time_s": 28.43, "accuracy_passed": True, "fixes_before_render": 0}},
            "arm2": {"metrics": {"time_s": 34.0, "accuracy_passed": True, "fixes_before_render": 0}},
        },
    )
    assert "—" not in summary
    assert "watery eyes" in summary
    assert "5.6 seconds faster" in summary

    cleaned = _humanize_note(
        "Bilateral tearing is visible; age, sex, and skin tone match the schema — cheek swelling mentioned in raw input is absent."
    )
    assert "—" not in cleaned
    assert ";" not in cleaned
    assert "the requested profile" in cleaned
    assert "your prompt" in cleaned

    client = TestClient(web_app.app)
    html_text = client.get("/").text
    assert "Image VLM:" not in html_text
    assert "3D VLM:" not in html_text
    assert "clinical-note-list" in html_text
    assert "openExploreArm('arm1')" in html_text
    assert "openExploreArm('arm2')" in html_text
    assert "explore-3d-stage" in html_text
    assert "auto default" in html_text


def test_custom_cues_mixed_conditions_and_unspecified_skin_tone(tmp_path, monkeypatch):
    from src.pipeline.orchestrator import _has_skin_tone_mismatch
    from src.renderers.diffusion import DiffusionRenderer

    parser = ParserAgent(provider="offline")

    # Case 1: Swollen left cheeks + teary eyes, no skin tone specified
    s1 = parser.parse("young boy with swollen left cheeks and teary eyes")
    assert s1.age.value == "child"
    assert s1.sex.value == "male"
    assert s1.skin_tone_specified is False
    assert s1.skin_tone.value == settings.default_skin_tone
    assert any(sg.sign == "epiphora" and (sg.laterality is None or sg.laterality.value == "bilateral") for sg in s1.signs)
    assert any(c.category == "swelling" and c.region == "cheek" and c.laterality and c.laterality.value == "left" for c in s1.custom_cues)
    assert _has_skin_tone_mismatch(s1, {"skin_tone_evaluated": "monk_8"}) is False

    p1 = DiffusionRenderer(provider="offline").compile_prompt(s1)
    assert "viewer's right side" in p1
    assert "swollen" in p1.lower() or "cheek" in p1.lower()

    # Case 2: Open-ended prompt completely outside the 11 signs
    s2 = parser.parse("vertical scar under right eye bleeding with left cheeks puffy")
    assert len(s2.custom_cues) == 2
    scar_cue = next(c for c in s2.custom_cues if c.category == "bleeding")
    swell_cue = next(c for c in s2.custom_cues if c.category == "swelling")
    assert scar_cue.region == "under_eye"
    assert scar_cue.laterality and scar_cue.laterality.value == "right"
    assert scar_cue.orientation == "vertical"
    assert swell_cue.region == "cheek"
    assert swell_cue.laterality and swell_cue.laterality.value == "left"

    p2 = DiffusionRenderer(provider="offline").compile_prompt(s2)
    assert "viewer's left side" in p2
    assert "viewer's right side" in p2

    out_png = tmp_path / "scar_and_cheek.png"
    res3d = ParametricRenderer().render(s2, out_png)
    assert res3d.error is None
    assert out_png.exists()
    assert Path(res3d.metadata["glb_path"]).exists()
    assert len(res3d.metadata["parameters"]["custom_3d_effects"]) == 2
    assert res3d.metadata["parameters"]["unsupported_custom_cues"] == []

    # Case 3: Mixed named condition ("high fever") + extra direct custom cue ("left cheeks puffy")
    monkeypatch.setattr(settings, "arm1_dir", tmp_path / "arm1")
    monkeypatch.setattr(settings, "arm2_dir", tmp_path / "arm2")
    monkeypatch.setattr(settings, "runs_dir", tmp_path / "runs")
    monkeypatch.setattr(settings, "logs_dir", tmp_path / "logs")
    for sub in ("arm1", "arm2", "runs", "logs"):
        (tmp_path / sub).mkdir()

    pipeline = GenerationPipeline(offline=True)
    events = list(
        pipeline.execute_run_stream(
            prompt="adult male with high fever and left cheeks puffy",
            mode="compare",
        )
    )
    final_run = [e["run"] for e in events if e["type"] == "run_complete"][0]
    merged_sign_ids = {sg["sign"] for sg in final_run["schema"]["signs"]}
    merged_cue_cats = {c["category"] for c in final_run["schema"]["custom_cues"]}
    assert {"flushing", "diaphoresis", "glassy_eyes"}.issubset(merged_sign_ids)
    assert "swelling" in merged_cue_cats
    assert final_run["schema"]["skin_tone_specified"] is False
    assert "—" not in final_run["summary_text"]

    # Telemetry should not grade Monk fidelity when skin_tone_specified is False
    from src.utils.run_store import compute_insights

    insights = compute_insights()
    assert insights["arm1"]["monk_match_pct"] is None
    assert insights["arm2"]["monk_match_pct"] is None


def test_stop_individual_arms_and_ui_cleanup(tmp_path, monkeypatch):
    import threading

    monkeypatch.setattr(settings, "arm1_dir", tmp_path / "arm1")
    monkeypatch.setattr(settings, "arm2_dir", tmp_path / "arm2")
    monkeypatch.setattr(settings, "runs_dir", tmp_path / "runs")
    monkeypatch.setattr(settings, "logs_dir", tmp_path / "logs")
    for sub in ("arm1", "arm2", "runs", "logs"):
        (tmp_path / sub).mkdir()

    pipeline = GenerationPipeline(offline=True)

    # Stop Arm 1 only: Arm 1 emits arm_stopped, Arm 2 still completes
    cancel_arm1 = {"arm1": threading.Event(), "arm2": threading.Event()}
    cancel_arm1["arm1"].set()
    events_1 = list(
        pipeline.execute_run_stream(
            prompt="adult female with right facial droop, monk_4",
            mode="compare",
            cancel_events=cancel_arm1,
        )
    )
    assert any(e["type"] == "arm_stopped" and e["arm"] == "arm1" for e in events_1)
    assert any(e["type"] == "arm_complete" and e["arm"] == "arm2" for e in events_1)
    run_1 = [e["run"] for e in events_1 if e["type"] == "run_complete"][0]
    assert "arm1" not in run_1["arms"]
    assert "arm2" in run_1["arms"]

    # Stop both arms: emits arm_stopped for both and run_stopped
    cancel_both = {"arm1": threading.Event(), "arm2": threading.Event()}
    cancel_both["arm1"].set()
    cancel_both["arm2"].set()
    events_both = list(
        pipeline.execute_run_stream(
            prompt="adult male with jaundice, monk_5",
            mode="compare",
            cancel_events=cancel_both,
        )
    )
    assert any(e["type"] == "arm_stopped" and e["arm"] == "arm1" for e in events_both)
    assert any(e["type"] == "arm_stopped" and e["arm"] == "arm2" for e in events_both)
    assert any(e["type"] == "run_stopped" for e in events_both)
    assert not any(e["type"] == "run_complete" for e in events_both)

    # Endpoint & HTML checks
    client = TestClient(web_app.app)
    ev = web_app._register_run_cancels("run_test_stop")
    try:
        resp = client.post("/api/runs/run_test_stop/stop", json={"arm": "arm2"})
        assert resp.status_code == 200
        assert resp.json()["stopped"] is True
        assert ev["arm2"].is_set() is True
        assert ev["arm1"].is_set() is False
    finally:
        web_app._unregister_run_cancels("run_test_stop")

    assert client.post("/api/runs/run_test_stop/stop", json={"arm": "invalid"}).status_code == 400

    html = client.get("/").text
    assert 'id="header-status"' not in html
    assert "01 — prompt" not in html
    assert "02 — recent cases" not in html
    assert "stopArm(" in html
    assert "arm-stop-" in html
