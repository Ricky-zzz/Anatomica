import csv
import json
from pathlib import Path
import re

import pytest

from scripts.build_eval_packets import build_eval_packets, unblind_ratings_csv
from scripts.run_benchmark import run_benchmark
from src.renderers.flame import attachments_available

FLAME_PKL = Path("assets/flame/flame2023_Open.pkl")

requires_step7 = pytest.mark.skipif(
    not (FLAME_PKL.exists() and attachments_available()),
    reason="FLAME pickle or v2 assets not available",
)


@requires_step7
def test_benchmark_resume_and_clean_render_copies(tmp_path):
    bench_dir = tmp_path / "bench"

    # First run: 1 case
    s1 = run_benchmark(
        cases_path=Path("config/benchmark_cases.json"),
        arms=("arm1", "arm2_v2"),
        offline=True,
        skip_iqa=True,
        limit=1,
        output_dir=bench_dir,
        resume=False,
    )
    assert s1["by_arm"]["arm1"]["count"] == 1
    assert s1["by_arm"]["arm2_v2"]["count"] == 1
    assert (bench_dir / "renders" / "arm1" / "ss_01_jaundice.png").exists()
    assert (bench_dir / "renders" / "arm2_v2" / "ss_01_jaundice.png").exists()
    assert (bench_dir / "renders" / "arm2_v2" / "ss_01_jaundice.glb").exists()

    # Resume with limit=2: must keep row 1..2 from case 1 and add only case 2 (total 4 rows)
    s2 = run_benchmark(
        cases_path=Path("config/benchmark_cases.json"),
        arms=("arm1", "arm2_v2"),
        offline=True,
        skip_iqa=True,
        limit=2,
        output_dir=bench_dir,
        resume=True,
    )
    assert s2["by_arm"]["arm1"]["count"] == 2
    assert s2["by_arm"]["arm2_v2"]["count"] == 2
    with open(bench_dir / "benchmark.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert rows[1]["glb_path"].endswith("ss_01_jaundice.glb")


@requires_step7
def test_eval_packet_blinding_no_leakage_and_unblind_roundtrip(tmp_path):
    bench_dir = tmp_path / "bench"
    run_benchmark(
        cases_path=Path("config/benchmark_cases.json"),
        arms=("arm1", "arm2_v2"),
        offline=True,
        skip_iqa=True,
        limit=3,
        output_dir=bench_dir,
    )

    pkt_dir = tmp_path / "packets"
    res = build_eval_packets(
        benchmark_csv=bench_dir / "benchmark.csv",
        cases_path=Path("config/benchmark_cases.json"),
        arms=("arm1", "arm2_v2"),
        seed=2026,
        output_dir=pkt_dir,
    )
    assert res["stimuli_count"] == 3

    html_path = Path(res["packet_html"])
    sheet_path = Path(res["rating_sheet_csv"])
    key_path = Path(res["blinding_key_json"])
    assert html_path.exists() and sheet_path.exists() and key_path.exists()

    stim_files = sorted((pkt_dir / "stimuli").glob("*.png"))
    assert [p.name for p in stim_files] == [
        "S01_A.png",
        "S01_B.png",
        "S02_A.png",
        "S02_B.png",
        "S03_A.png",
        "S03_B.png",
    ]

    # Ensure zero leakage of true arm/engine identifiers into the faculty HTML or blank CSV
    html_text = html_path.read_text(encoding="utf-8").lower()
    for forbidden in ("arm1", "arm2", "diffusion", "parametric", "v1", "v2"):
        assert re.search(rf"\b{forbidden}\b", html_text) is None, f"Leaked '{forbidden}' into packet HTML"

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(key_data["stimuli"]) == 3

    # Fill ratings sheet & verify unblinding restores exact true_arm & preferred_arm
    with open(sheet_path, newline="", encoding="utf-8") as f:
        sheet_rows = list(csv.DictReader(f))
    assert len(sheet_rows) == 6

    filled_csv = tmp_path / "filled.csv"
    for r in sheet_rows:
        r["rater_id"] = "FAC_01"
        r["sign_accuracy_1_5"] = "5" if r["option_label"] == "A" else "3"
        r["realism_1_5"] = "4"
        r["demographic_skin_1_5"] = "5"
        r["teaching_utility_1_5"] = "5"
        r["overall_preference"] = "A"
        r["notes"] = "test"
    with open(filled_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet_rows[0].keys()))
        w.writeheader()
        w.writerows(sheet_rows)

    unblind_csv = tmp_path / "unblinded.csv"
    unblind_ratings_csv(filled_csv, key_path, unblind_csv)
    with open(unblind_csv, newline="", encoding="utf-8") as f:
        unblind_rows = list(csv.DictReader(f))
    assert len(unblind_rows) == 6
    assert {r["true_arm"] for r in unblind_rows} == {"arm1", "arm2_v2"}
    assert all(r["preferred_arm"] in {"arm1", "arm2_v2"} for r in unblind_rows)
