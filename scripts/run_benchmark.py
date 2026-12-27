"""Fixed-case comparative benchmark harness for Anatomica Chapter 4 (Arm 1 vs Arm 2 v1 vs Arm 2 v2).

Outputs into --output-dir (default results/benchmark/):
  - benchmark.csv          One unified Chapter 4 table (one row per case x arm)
  - benchmark_summary.json Per-arm aggregated means/medians and runtime telemetry
  - renders/<arm>/<case_id>.png (.glb for Arm 2)

Usage:
    .venv\\Scripts\\python.exe scripts/run_benchmark.py --offline --limit 3
    .venv\\Scripts\\python.exe scripts/run_benchmark.py --resume --delay-s 1.0
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from PIL import Image
import psutil

from config.settings import settings
from src.pipeline.orchestrator import GenerationPipeline
from src.renderers.flame import MONK_PALETTE, ciede2000, srgb_to_lab
from src.utils.iqa import is_iqa_available, score_topiq_nr_face

VALID_ARMS = ("arm1", "arm2_v2", "arm2_v3")

BENCHMARK_FIELDNAMES = [
    "case_id",
    "category",
    "arm",
    "arm2_engine",
    "offscreen_backend",
    "status",
    "is_mock",
    "recall_rate",
    "accuracy_passed",
    "first_pass",
    "retries",
    "expected_monk",
    "evaluated_monk",
    "monk_match",
    "monk_delta_e00",
    "latency_ms",
    "render_ms",
    "tokens",
    "cpu_pct",
    "peak_ram_mb",
    "topiq_nr_face",
    "image_path",
    "glb_path",
]


def _measure_cheek_delta_e00(png_path: Path, expected_monk: str) -> Optional[float]:
    if not png_path.exists() or expected_monk not in MONK_PALETTE:
        return None
    try:
        with Image.open(png_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        h_im, w_im = arr.shape[:2]
        y0, y1 = int(round(230.0 / 512.0 * h_im)), int(round(260.0 / 512.0 * h_im))
        xl0, xl1 = int(round(206.0 / 512.0 * w_im)), int(round(228.0 / 512.0 * w_im))
        xr0, xr1 = int(round(284.0 / 512.0 * w_im)), int(round(306.0 / 512.0 * w_im))
        roi = np.concatenate([arr[y0:y1, xl0:xl1].reshape(-1, 3), arr[y0:y1, xr0:xr1].reshape(-1, 3)], axis=0)
        target_rgb = np.array(MONK_PALETTE[expected_monk], dtype=np.float32) / 255.0
        target_lab = srgb_to_lab(target_rgb[None, :])[0]
        ren_lab = srgb_to_lab(roi).mean(axis=0)
        return round(float(ciede2000(target_lab, ren_lab)), 3)
    except Exception:
        return None


def _resolve_arm_artifacts(arm_key: str, arm_data: Dict[str, Any]) -> Tuple[Optional[Path], Optional[Path]]:
    rm = arm_data.get("render_metadata") or {}
    if arm_key == "arm1":
        url = str(arm_data.get("image_url") or "")
        fname = Path(url).name if url else ""
        if fname and (settings.arm1_dir / fname).exists():
            return settings.arm1_dir / fname, None
        return None, None

    png_path: Optional[Path] = None
    glb_path: Optional[Path] = None
    glb_str = rm.get("glb_path")
    if glb_str and Path(glb_str).exists():
        glb_path = Path(glb_str)
        cand = glb_path.with_suffix(".png")
        if cand.exists():
            png_path = cand
    if png_path is None:
        url = str(arm_data.get("image_url") or "")
        fname = Path(url).name if url else ""
        if fname and (settings.arm2_dir / fname).exists():
            png_path = settings.arm2_dir / fname
    if glb_path is None:
        gurl = str(arm_data.get("glb_url") or "")
        gname = Path(gurl).name if gurl else ""
        if gname and (settings.arm2_dir / gname).exists():
            glb_path = settings.arm2_dir / gname
    return png_path, glb_path


def _copy_case_renders(
    case_id: str,
    arm_label: str,
    output_dir: Path,
    src_png: Optional[Path],
    src_glb: Optional[Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    dest_dir = output_dir / "renders" / arm_label
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_png: Optional[Path] = None
    out_glb: Optional[Path] = None
    if src_png is not None and src_png.exists():
        out_png = dest_dir / f"{case_id}.png"
        shutil.copy2(src_png, out_png)
    if src_glb is not None and src_glb.exists():
        out_glb = dest_dir / f"{case_id}.glb"
        shutil.copy2(src_glb, out_glb)
    return out_png, out_glb


def _run_single_case_arm(
    case: Dict[str, Any],
    arm_label: str,
    pipeline: GenerationPipeline,
    output_dir: Path,
    skip_iqa: bool,
) -> Dict[str, Any]:
    proc = psutil.Process()
    proc.cpu_percent(interval=None)
    mem_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    arm_key = "arm1" if arm_label == "arm1" else "arm2"
    mode = "arm1" if arm_label == "arm1" else "arm2"

    t0 = time.perf_counter()
    final_run: Optional[Dict[str, Any]] = None
    for event in pipeline.execute_run_stream(prompt=case["prompt"], mode=mode):
        if event.get("type") == "run_complete":
            final_run = event.get("run")
    wall_ms = (time.perf_counter() - t0) * 1000.0

    cpu_pct = float(proc.cpu_percent(interval=None))
    mem_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_ram_mb = max(mem_before_mb, mem_after_mb)

    arm_data = ((final_run or {}).get("arms") or {}).get(arm_key) or {}
    metrics = arm_data.get("metrics") or {}
    ver = arm_data.get("verification") or {}
    steps = arm_data.get("steps") or []
    rm = arm_data.get("render_metadata") or {}

    render_ms = 0.0
    for st in steps:
        if st.get("id") == "render":
            render_ms = float(st.get("duration_ms") or 0.0)
            break

    retries = int(metrics.get("fixes_before_render") or 0)
    accuracy_passed = bool(metrics.get("accuracy_passed"))
    first_pass = bool(accuracy_passed and retries == 0)

    expected_monk = case.get("expected_monk") or ""
    evaluated_monk = str(ver.get("skin_tone_evaluated") or "")
    monk_specified = bool(case.get("skin_tone_specified", False))
    monk_match: Optional[bool] = None
    if monk_specified and expected_monk and evaluated_monk and evaluated_monk != "unknown":
        monk_match = expected_monk.lower() == evaluated_monk.lower()

    src_png, src_glb = _resolve_arm_artifacts(arm_key, arm_data)
    png_path, glb_path = _copy_case_renders(case["id"], arm_label, output_dir, src_png, src_glb)

    monk_de00 = (
        _measure_cheek_delta_e00(png_path, expected_monk)
        if (arm_key == "arm2" and monk_specified and png_path is not None)
        else None
    )

    topiq_score = None
    is_mock = bool(arm_data.get("is_mock", False))
    if not skip_iqa and not is_mock and png_path is not None and is_iqa_available():
        topiq_score = score_topiq_nr_face(png_path)

    return {
        "case_id": case["id"],
        "category": case.get("category", ""),
        "arm": arm_label,
        "arm2_engine": arm_data.get("arm2_engine")
        or rm.get("arm2_engine")
        or (
            "v3"
            if arm_label == "arm2_v3"
            else ("v2" if arm_label == "arm2_v2" else ("v1" if arm_label == "arm2_v1" else ""))
        ),
        "offscreen_backend": rm.get("offscreen_backend", ""),
        "status": arm_data.get("status", "error"),
        "is_mock": is_mock,
        "recall_rate": metrics.get("recall_rate"),
        "accuracy_passed": accuracy_passed,
        "first_pass": first_pass,
        "retries": retries,
        "expected_monk": expected_monk,
        "evaluated_monk": evaluated_monk,
        "monk_match": monk_match if monk_match is not None else "",
        "monk_delta_e00": monk_de00 if monk_de00 is not None else "",
        "latency_ms": round(wall_ms, 2),
        "render_ms": round(render_ms, 2),
        "tokens": int(metrics.get("tokens") or 0),
        "cpu_pct": round(cpu_pct, 1),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "topiq_nr_face": topiq_score if topiq_score is not None else "",
        "image_path": str(png_path) if png_path else "",
        "glb_path": str(glb_path) if glb_path else "",
    }


def _to_float_opt(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_bool_opt(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def _aggregate_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    recalls = [v for v in (_to_float_opt(r.get("recall_rate")) for r in rows) if v is not None]
    lat = [float(r["latency_ms"]) for r in rows if _to_float_opt(r.get("latency_ms")) is not None]
    ren = [float(r["render_ms"]) for r in rows if _to_float_opt(r.get("render_ms")) is not None]
    toks = [int(float(r["tokens"])) for r in rows if _to_float_opt(r.get("tokens")) is not None]
    de00s = [v for v in (_to_float_opt(r.get("monk_delta_e00")) for r in rows) if v is not None]
    iqas = [v for v in (_to_float_opt(r.get("topiq_nr_face")) for r in rows) if v is not None]
    matches = [b for b in (_to_bool_opt(r.get("monk_match")) for r in rows) if b is not None]
    first_passes = sum(1 for r in rows if _to_bool_opt(r.get("first_pass")) is True)
    acc_passes = sum(1 for r in rows if _to_bool_opt(r.get("accuracy_passed")) is True)
    mocks = sum(1 for r in rows if _to_bool_opt(r.get("is_mock")) is True)
    retries = [int(float(r["retries"])) for r in rows if _to_float_opt(r.get("retries")) is not None]
    rams = [float(r["peak_ram_mb"]) for r in rows if _to_float_opt(r.get("peak_ram_mb")) is not None]

    return {
        "count": len(rows),
        "mock_count": mocks,
        "mean_recall": round(statistics.mean(recalls), 4) if recalls else None,
        "first_pass_pct": round(100.0 * first_passes / len(rows), 1),
        "accuracy_passed_pct": round(100.0 * acc_passes / len(rows), 1),
        "mean_retries": round(statistics.mean(retries), 3) if retries else 0.0,
        "monk_match_pct": round(100.0 * sum(1 for m in matches if m) / len(matches), 1) if matches else None,
        "mean_monk_delta_e00": round(statistics.mean(de00s), 3) if de00s else None,
        "median_latency_ms": round(statistics.median(lat), 1) if lat else None,
        "mean_render_ms": round(statistics.mean(ren), 1) if ren else None,
        "mean_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
        "mean_peak_ram_mb": round(statistics.mean(rams), 1) if rams else None,
        "mean_topiq_nr_face": round(statistics.mean(iqas), 4) if iqas else None,
    }


def _write_benchmark_csv(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCHMARK_FIELDNAMES)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in BENCHMARK_FIELDNAMES})


def run_benchmark(
    cases_path: Path = BASE_DIR / "config" / "benchmark_cases.json",
    arms: Sequence[str] = VALID_ARMS,
    offline: bool = False,
    skip_iqa: bool = False,
    limit: Optional[int] = None,
    output_dir: Path = BASE_DIR / "results" / "benchmark",
    resume: bool = False,
    delay_s: float = 0.0,
) -> Dict[str, Any]:
    """Execute the fixed benchmark cases across specified arms and write benchmark.csv + summary."""
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unsupported arm '{a}'. Expected subset of {VALID_ARMS}")

    cases_data = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = list(cases_data.get("cases") or [])
    if limit is not None and limit > 0:
        cases = cases[:limit]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "benchmark.csv"

    rows: List[Dict[str, Any]] = []
    completed_keys: set[Tuple[str, str]] = set()
    if resume and csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for existing in csv.DictReader(f):
                cid = str(existing.get("case_id") or "")
                arm = str(existing.get("arm") or "")
                if cid and arm:
                    rows.append(dict(existing))
                    completed_keys.add((cid, arm))

    orig_dirs = (
        settings.arm1_dir,
        settings.arm2_dir,
        settings.runs_dir,
        settings.logs_dir,
    )
    art_root = output_dir / "_artifacts"
    for sub in ("arm1", "arm2", "runs", "logs"):
        (art_root / sub).mkdir(parents=True, exist_ok=True)

    settings.arm1_dir = art_root / "arm1"
    settings.arm2_dir = art_root / "arm2"
    settings.runs_dir = art_root / "runs"
    settings.logs_dir = art_root / "logs"

    try:
        pipelines: Dict[str, GenerationPipeline] = {}
        for arm_label in arms:
            eng = "v3" if arm_label == "arm2_v3" else ("v2" if arm_label == "arm2_v2" else settings.arm2_engine)
            pipelines[arm_label] = GenerationPipeline(offline=offline, arm2_engine=eng)

        for idx, case in enumerate(cases, start=1):
            for arm_label in arms:
                key = (case["id"], arm_label)
                if key in completed_keys:
                    print(f"[{idx:02d}/{len(cases):02d}] {case['id']:24s} | {arm_label:7s} | SKIPPED (resumed)")
                    continue
                row = _run_single_case_arm(
                    case=case,
                    arm_label=arm_label,
                    pipeline=pipelines[arm_label],
                    output_dir=output_dir,
                    skip_iqa=skip_iqa,
                )
                rows.append(row)
                completed_keys.add(key)
                _write_benchmark_csv(csv_path, rows)
                print(
                    f"[{idx:02d}/{len(cases):02d}] {case['id']:24s} | {arm_label:7s} | "
                    f"recall={row['recall_rate']} | mock={row['is_mock']} | lat={row['latency_ms']:.0f}ms | topiq={row['topiq_nr_face']}"
                )
                if delay_s > 0.0:
                    time.sleep(delay_s)
    finally:
        (
            settings.arm1_dir,
            settings.arm2_dir,
            settings.runs_dir,
            settings.logs_dir,
        ) = orig_dirs

    _write_benchmark_csv(csv_path, rows)

    summary = {
        "generated_at": datetime.now().isoformat(),
        "cases_file": str(cases_path),
        "cases_count": len(cases),
        "arms": list(arms),
        "offline": bool(offline),
        "skip_iqa": bool(skip_iqa),
        "by_arm": {a: _aggregate_arm([r for r in rows if r.get("arm") == a]) for a in arms},
        "csv_path": str(csv_path),
    }
    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Anatomica Chapter 4 Comparative Benchmark")
    parser.add_argument("--cases", type=Path, default=BASE_DIR / "config" / "benchmark_cases.json")
    parser.add_argument("--arms", type=str, default="arm1,arm2_v3")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-iqa", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from existing benchmark.csv")
    parser.add_argument("--delay-s", type=float, default=0.0, help="Delay in seconds between case-arm runs")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results" / "benchmark")
    args = parser.parse_args()

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    try:
        summary = run_benchmark(
            cases_path=args.cases,
            arms=arm_list,
            offline=args.offline,
            skip_iqa=args.skip_iqa,
            limit=args.limit,
            output_dir=args.output_dir,
            resume=args.resume,
            delay_s=args.delay_s,
        )
    finally:
        try:
            from src.renderers.web_capture import shutdown_web_capture

            shutdown_web_capture()
        except Exception:
            pass

    print(f"\nWrote {summary['csv_path']}")
    for arm_label, agg in summary["by_arm"].items():
        print(f"  {arm_label:8s}: {agg}")


if __name__ == "__main__":
    main()
