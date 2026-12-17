import csv
import io
import json
from pathlib import Path
import re
import statistics
from typing import Any, Dict, List, Optional
from config.settings import settings


def _runs_dir() -> Path:
    d = settings.runs_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_run_id(run_id: str) -> Optional[str]:
    """Validate that run_id is a single safe filename stem without traversal."""
    if not run_id or "/" in run_id or "\\" in run_id:
        return None
    safe = Path(run_id).name
    if not safe or safe in (".", "..") or safe.startswith("."):
        return None
    return safe


def _is_within(path: Path, root: Path) -> bool:
    """Return True if resolved path is inside resolved root."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_artifact_path(ref: Optional[str], default_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Resolve a /results/... URL, filename, or absolute path into a safe artifact Path.
    Restricts targets to arm1_dir, arm2_dir, logs_dir, or results_dir (excluding runs_dir and .gitkeep).
    """
    if not ref or not isinstance(ref, str):
        return None

    dir_map = {
        "arm1": settings.arm1_dir,
        "arm2": settings.arm2_dir,
        "logs": settings.logs_dir,
    }
    allowed_roots = [settings.arm1_dir, settings.arm2_dir, settings.logs_dir, settings.results_dir]

    cleaned = ref.strip()
    if cleaned.startswith("/results/"):
        rel = cleaned[len("/results/"):].lstrip("/")
        parts = Path(rel).parts
        if not parts:
            return None
        if parts[0] == "runs":
            return None
        if parts[0] in dir_map:
            root = dir_map[parts[0]]
            candidate = root.joinpath(*parts[1:])
            if not _is_within(candidate, root):
                return None
        else:
            candidate = settings.results_dir.joinpath(*parts)
            if not _is_within(candidate, settings.results_dir):
                return None
    else:
        p = Path(cleaned)
        if p.is_absolute():
            candidate = p
        elif default_dir is not None:
            candidate = default_dir / p
        else:
            return None
        if not any(_is_within(candidate, root) for root in allowed_roots):
            return None

    resolved = candidate.resolve()
    if resolved.name == ".gitkeep" or _is_within(resolved, settings.runs_dir):
        return None
    return resolved


def _collect_run_result_paths(run_id: str, run_data: Dict[str, Any]) -> List[Path]:
    """Collect deduplicated result file paths (images, GLBs, audit JSONs, attempts, logs) for a run."""
    candidates: List[Optional[Path]] = [
        _resolve_artifact_path(f"{run_id}.log", default_dir=settings.logs_dir),
        _resolve_artifact_path(run_data.get("log_url")),
    ]
    arms = run_data.get("arms") or {}
    for arm_key, arm_data in arms.items():
        if not isinstance(arm_data, dict):
            continue
        arm_dir = settings.arm1_dir if arm_key == "arm1" else (settings.arm2_dir if arm_key == "arm2" else None)
        candidates.extend([
            _resolve_artifact_path(arm_data.get("image_url")),
            _resolve_artifact_path(arm_data.get("glb_url")),
            _resolve_artifact_path(arm_data.get("json_url")),
        ])
        meta = arm_data.get("render_metadata") or {}
        if isinstance(meta, dict):
            candidates.append(_resolve_artifact_path(meta.get("glb_path")))
            candidates.append(_resolve_artifact_path(meta.get("glb_file"), default_dir=arm_dir))
        for attempt in arm_data.get("attempt_history") or []:
            if not isinstance(attempt, dict):
                continue
            candidates.append(_resolve_artifact_path(attempt.get("image_url")))
            candidates.append(_resolve_artifact_path(attempt.get("image_file"), default_dir=arm_dir))

    seen = set()
    ordered: List[Path] = []
    for c in candidates:
        if c is not None and c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def save_run(run_data: Dict[str, Any]) -> Path:
    """Persist a complete paired/single run record to results/runs/<run_id>.json."""
    run_id = run_data["run_id"]
    path = _runs_dir() / f"{run_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run_data, f, indent=2, default=str)
    return path


def load_run(run_id: str) -> Optional[Dict[str, Any]]:
    """Load a single run record safely by ID."""
    safe_id = _safe_run_id(run_id)
    if not safe_id:
        return None
    path = _runs_dir() / f"{safe_id}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def delete_run(run_id: str, delete_results: bool = True) -> Optional[Dict[str, Any]]:
    """Delete a single saved run record and optionally all of its generated result files."""
    safe_id = _safe_run_id(run_id)
    if not safe_id:
        return None
    run_path = _runs_dir() / f"{safe_id}.json"
    if not run_path.exists():
        return None

    run_data: Dict[str, Any] = {}
    try:
        with open(run_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                run_data = loaded
    except Exception:
        run_data = {}

    target_paths = _collect_run_result_paths(safe_id, run_data) if delete_results else []
    run_path.unlink()

    deleted_files: List[str] = []
    if delete_results and target_paths:
        still_referenced = set()
        for other_path in _runs_dir().glob("*.json"):
            try:
                with open(other_path, "r", encoding="utf-8") as f:
                    other_data = json.load(f)
                if isinstance(other_data, dict):
                    other_id = str(other_data.get("run_id") or other_path.stem)
                    still_referenced.update(_collect_run_result_paths(other_id, other_data))
            except Exception:
                continue

        for target in target_paths:
            if target in still_referenced:
                continue
            if target.is_file() and target.name != ".gitkeep":
                target.unlink()
                deleted_files.append(str(target))

    return {
        "run_id": safe_id,
        "deleted_run": True,
        "deleted_results": delete_results,
        "deleted_files": deleted_files,
    }


def count_result_files() -> int:
    """Count non-.gitkeep files across runs, logs, arm1, and arm2 directories."""
    seen = set()
    for d in (settings.runs_dir, settings.logs_dir, settings.arm1_dir, settings.arm2_dir):
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.is_file() and p.name != ".gitkeep":
                seen.add(p.resolve())
    return len(seen)


def clear_all_runs(delete_results: bool = True) -> Dict[str, Any]:
    """Delete all saved run records and optionally clear all generated result artifacts."""
    deleted_runs = 0
    for p in _runs_dir().iterdir():
        if p.is_file() and p.name != ".gitkeep":
            p.unlink()
            if p.suffix == ".json":
                deleted_runs += 1

    deleted_files: List[str] = []
    if delete_results:
        for d in (settings.logs_dir, settings.arm1_dir, settings.arm2_dir):
            if not d.exists():
                continue
            for p in d.iterdir():
                if p.is_file() and p.name != ".gitkeep":
                    p.unlink()
                    deleted_files.append(str(p))

    return {
        "deleted_runs": deleted_runs,
        "deleted_results": delete_results,
        "deleted_files_count": len(deleted_files),
    }


def list_runs(query: str = "", limit: int = 50) -> List[Dict[str, Any]]:
    """Return saved runs sorted newest-first, optionally filtered by query text."""
    runs: List[Dict[str, Any]] = []
    q = (query or "").strip().lower()
    for p in _runs_dir().glob("*.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                item = json.load(f)
            if q:
                haystack = f"{item.get('title', '')} {item.get('prompt', '')} {item.get('category', '')}".lower()
                if q not in haystack:
                    continue
            runs.append(item)
        except Exception:
            continue

    runs.sort(key=lambda r: r.get("created_at", ""), reverse=True)
    return runs[:limit]


def _classify_run_category(schema_dict: Dict[str, Any]) -> str:
    if schema_dict.get("source") == "disease_expanded":
        return "Disease-Only"
    signs = schema_dict.get("signs") or []
    asymmetric_ids = {"ptosis", "facial_droop", "epiphora"}
    color_ids = {"jaundice", "pallor", "cyanosis", "flushing"}
    if any(s.get("sign") in asymmetric_ids or s.get("laterality") in ("left", "right") for s in signs):
        return "Asymmetric"
    if any(s.get("sign") in color_ids for s in signs):
        return "Color"
    return "Symmetric"


def _parse_monk_tier(value: Any) -> Optional[int]:
    if not value:
        return None
    m = re.search(r"monk_?(10|[1-9])", str(value).lower())
    return int(m.group(1)) if m else None


def _attempt_passed(expected_signs: List[str], verification: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(verification, dict):
        return False
    present = set(verification.get("present_signs") or [])
    missing = list(verification.get("missing_signs") or [])
    extra = list(verification.get("extra_signs") or [])
    if not expected_signs:
        return len(extra) == 0
    return len(missing) == 0 and all(s in present for s in expected_signs)


def compute_insights() -> Dict[str, Any]:
    """Aggregate Arm 1 vs Arm 2 clinical fidelity, latency, cost, and diagnostic telemetry."""
    runs = list_runs(limit=500)

    def _new_arm_bucket() -> Dict[str, Any]:
        return {
            "times_s": [],
            "render_times_s": [],
            "tokens": [],
            "first_try": [],
            "first_pass": [],
            "acc_passed": [],
            "acc_rates": [],
            "fixes": [],
            "plausibility": [],
            "monk_match": [],
            "monk_drift": [],
            "hallucinated": [],
            "fallback_count": 0,
            "skin_tone_mismatches": 0,
            "missed_signs": {},
            "extra_signs": {},
            "failures": {},
        }

    arm_stats: Dict[str, Dict[str, Any]] = {
        "arm1": _new_arm_bucket(),
        "arm2": _new_arm_bucket(),
    }
    by_category: Dict[str, Dict[str, Any]] = {}
    by_sign: Dict[str, Dict[str, Any]] = {}
    parser_first_try: List[float] = []
    parser_ms: List[float] = []
    parser_tokens: List[int] = []

    paired_runs = 0
    arm1_wins_recall = 0
    arm2_wins_recall = 0
    ties_recall = 0

    for run in runs:
        schema = run.get("schema") or {}
        cat = run.get("category") or _classify_run_category(schema)
        cat_bucket = by_category.setdefault(
            cat,
            {
                "category": cat,
                "count": 0,
                "arm1_times": [],
                "arm2_times": [],
                "arm1_acc": [],
                "arm2_acc": [],
                "arm1_recall": [],
                "arm2_recall": [],
            },
        )
        cat_bucket["count"] += 1

        parse_trace = (run.get("agent_traces") or {}).get("parse") or {}
        if parse_trace:
            parser_first_try.append(1.0 if parse_trace.get("schema_first_try", True) else 0.0)
            if parse_trace.get("duration_ms") is not None:
                parser_ms.append(float(parse_trace.get("duration_ms") or 0.0))
            if parse_trace.get("total_tokens") is not None:
                parser_tokens.append(int(parse_trace.get("total_tokens") or 0))

        skin_tone_specified = schema.get("skin_tone_specified", True)
        expected_monk = _parse_monk_tier(schema.get("skin_tone")) if skin_tone_specified else None
        expected_signs = [
            s.get("sign")
            for s in (schema.get("signs") or [])
            if isinstance(s, dict) and s.get("sign")
        ] + [
            c.get("id")
            for c in (schema.get("custom_cues") or [])
            if isinstance(c, dict) and c.get("id")
        ]

        arms = run.get("arms") or {}
        arm_recalls_this_run: Dict[str, float] = {}

        for arm_key in ("arm1", "arm2"):
            arm_data = arms.get(arm_key)
            if not arm_data:
                continue
            s = arm_stats[arm_key]
            m = arm_data.get("metrics") or {}

            if arm_data.get("status") == "error":
                step = arm_data.get("failed_step") or "render"
                s["failures"][step] = s["failures"].get(step, 0) + 1
                continue

            if arm_data.get("status") == "fallback" or arm_data.get("is_mock"):
                s["fallback_count"] += 1

            time_s = float(m.get("time_s") or 0.0)
            tokens = int(m.get("tokens") or 0)
            fixes = int(m.get("fixes_before_render") or 0)
            acc_passed = bool(m.get("accuracy_passed", False))
            recall_rate = float(m.get("recall_rate", 1.0 if acc_passed else 0.0))

            s["times_s"].append(time_s)
            s["tokens"].append(tokens)
            s["first_try"].append(1.0 if m.get("schema_first_try", True) else 0.0)
            s["acc_passed"].append(1.0 if acc_passed else 0.0)
            s["acc_rates"].append(recall_rate)
            s["fixes"].append(fixes)
            arm_recalls_this_run[arm_key] = recall_rate

            # Pure render duration from step telemetry
            for st in arm_data.get("steps") or []:
                if isinstance(st, dict) and st.get("id") == "render" and st.get("duration_ms") is not None:
                    s["render_times_s"].append(float(st["duration_ms"]) / 1000.0)
                    break

            # First-pass accuracy (Attempt 1 without retry loops)
            attempts = arm_data.get("attempt_history") or []
            if attempts and isinstance(attempts[0], dict) and isinstance(attempts[0].get("verification"), dict):
                first_ok = _attempt_passed(expected_signs, attempts[0]["verification"]) and not attempts[0].get("error")
            else:
                first_ok = acc_passed and fixes == 0
            s["first_pass"].append(1.0 if first_ok else 0.0)

            # Verification clinical details (plausibility, skin tone, missing/extra signs)
            ver = arm_data.get("verification") or {}
            if isinstance(ver, dict):
                plaus = ver.get("plausibility_score_1_to_5")
                if isinstance(plaus, (int, float)) and 1 <= float(plaus) <= 5:
                    s["plausibility"].append(float(plaus))

                eval_monk = _parse_monk_tier(ver.get("skin_tone_evaluated"))
                if expected_monk is not None and eval_monk is not None:
                    drift = abs(expected_monk - eval_monk)
                    s["monk_drift"].append(drift)
                    s["monk_match"].append(1.0 if drift <= 1 else 0.0)
                    if drift >= 2:
                        s["skin_tone_mismatches"] += 1

                extra_signs = [str(x) for x in (ver.get("extra_signs") or []) if x]
                s["hallucinated"].append(1.0 if extra_signs else 0.0)
                for ex in extra_signs:
                    s["extra_signs"][ex] = s["extra_signs"].get(ex, 0) + 1

                missing_signs = [str(x) for x in (ver.get("missing_signs") or []) if x]
                for ms in missing_signs:
                    s["missed_signs"][ms] = s["missed_signs"].get(ms, 0) + 1

                present_set = set(ver.get("present_signs") or [])
                missing_set = set(missing_signs)
                for sign_id in expected_signs:
                    sb = by_sign.setdefault(
                        sign_id,
                        {"sign": sign_id, "arm1_hits": 0, "arm1_total": 0, "arm2_hits": 0, "arm2_total": 0},
                    )
                    sb[f"{arm_key}_total"] += 1
                    if sign_id in present_set and sign_id not in missing_set:
                        sb[f"{arm_key}_hits"] += 1

            cat_bucket[f"{arm_key}_times"].append(time_s)
            cat_bucket[f"{arm_key}_acc"].append(1.0 if acc_passed else 0.0)
            cat_bucket[f"{arm_key}_recall"].append(recall_rate)

        if "arm1" in arm_recalls_this_run and "arm2" in arm_recalls_this_run:
            paired_runs += 1
            r1 = arm_recalls_this_run["arm1"]
            r2 = arm_recalls_this_run["arm2"]
            if r2 > r1 + 1e-6:
                arm2_wins_recall += 1
            elif r1 > r2 + 1e-6:
                arm1_wins_recall += 1
            else:
                ties_recall += 1

    def _top_counts(d: Dict[str, int], limit: int = 5) -> List[Dict[str, Any]]:
        return [{"sign": k, "count": v} for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]

    def summarize(s: Dict[str, Any]) -> Dict[str, Any]:
        n = len(s["times_s"])
        return {
            "runs": n,
            "median_time_s": round(statistics.median(s["times_s"]), 2) if n else 0.0,
            "median_render_s": round(statistics.median(s["render_times_s"]), 2) if s["render_times_s"] else None,
            "median_tokens": int(round(statistics.median(s["tokens"]))) if n else 0,
            "valid_first_try_pct": round(100.0 * sum(s["first_try"]) / n, 1) if n else 0.0,
            "first_pass_pct": round(100.0 * sum(s["first_pass"]) / n, 1) if n else 0.0,
            "accuracy_passed_pct": round(100.0 * sum(s["acc_passed"]) / n, 1) if n else 0.0,
            "avg_recall_pct": round(100.0 * sum(s["acc_rates"]) / n, 1) if n else 0.0,
            "avg_fixes": round(sum(s["fixes"]) / n, 2) if n else 0.0,
            "avg_plausibility": round(sum(s["plausibility"]) / len(s["plausibility"]), 2) if s["plausibility"] else None,
            "monk_match_pct": round(100.0 * sum(s["monk_match"]) / len(s["monk_match"]), 1) if s["monk_match"] else None,
            "avg_monk_drift": round(sum(s["monk_drift"]) / len(s["monk_drift"]), 2) if s["monk_drift"] else None,
            "hallucination_rate_pct": round(100.0 * sum(s["hallucinated"]) / len(s["hallucinated"]), 1) if s["hallucinated"] else 0.0,
            "fallback_count": s["fallback_count"],
            "skin_tone_mismatches": s["skin_tone_mismatches"],
            "top_missed_signs": _top_counts(s["missed_signs"]),
            "top_extra_signs": _top_counts(s["extra_signs"]),
            "failures": s["failures"],
        }

    arm1_summary = summarize(arm_stats["arm1"])
    arm2_summary = summarize(arm_stats["arm2"])

    speedup_x = None
    if arm1_summary["median_time_s"] > 0 and arm2_summary["median_time_s"] > 0:
        speedup_x = round(arm1_summary["median_time_s"] / arm2_summary["median_time_s"], 1)

    category_rows = []
    for cat_name, b in by_category.items():
        category_rows.append(
            {
                "category": cat_name,
                "runs": b["count"],
                "arm1_median_s": round(statistics.median(b["arm1_times"]), 2) if b["arm1_times"] else None,
                "arm2_median_s": round(statistics.median(b["arm2_times"]), 2) if b["arm2_times"] else None,
                "arm1_acc_pct": round(100.0 * sum(b["arm1_acc"]) / len(b["arm1_acc"]), 1) if b["arm1_acc"] else None,
                "arm2_acc_pct": round(100.0 * sum(b["arm2_acc"]) / len(b["arm2_acc"]), 1) if b["arm2_acc"] else None,
                "arm1_recall_pct": round(100.0 * sum(b["arm1_recall"]) / len(b["arm1_recall"]), 1) if b["arm1_recall"] else None,
                "arm2_recall_pct": round(100.0 * sum(b["arm2_recall"]) / len(b["arm2_recall"]), 1) if b["arm2_recall"] else None,
            }
        )

    sign_rows = []
    for sign_id, sb in sorted(
        by_sign.items(),
        key=lambda kv: (-(kv[1]["arm1_total"] + kv[1]["arm2_total"]), kv[0]),
    ):
        sign_rows.append(
            {
                "sign": sign_id,
                "appearances": max(sb["arm1_total"], sb["arm2_total"]),
                "arm1_hits": sb["arm1_hits"],
                "arm1_total": sb["arm1_total"],
                "arm1_recall_pct": round(100.0 * sb["arm1_hits"] / sb["arm1_total"], 1) if sb["arm1_total"] else None,
                "arm2_hits": sb["arm2_hits"],
                "arm2_total": sb["arm2_total"],
                "arm2_recall_pct": round(100.0 * sb["arm2_hits"] / sb["arm2_total"], 1) if sb["arm2_total"] else None,
            }
        )

    return {
        "total_runs": len(runs),
        "paired_runs": paired_runs,
        "head_to_head": {
            "paired_runs": paired_runs,
            "arm2_speedup_x": speedup_x,
            "arm1_wins_recall": arm1_wins_recall,
            "arm2_wins_recall": arm2_wins_recall,
            "ties_recall": ties_recall,
        },
        "parser": {
            "runs": len(parser_first_try),
            "valid_first_try_pct": round(100.0 * sum(parser_first_try) / len(parser_first_try), 1) if parser_first_try else None,
            "median_ms": round(statistics.median(parser_ms), 1) if parser_ms else None,
            "median_tokens": int(round(statistics.median(parser_tokens))) if parser_tokens else None,
        },
        "arm1": arm1_summary,
        "arm2": arm2_summary,
        "by_category": category_rows,
        "by_sign": sign_rows,
    }


def export_runs_csv() -> str:
    """Export all comparison runs as a clean CSV string for Chapter 4 analysis."""
    runs = list_runs(limit=1000)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "run_id",
            "created_at",
            "mode",
            "category",
            "model",
            "temperature",
            "prompt",
            "arm1_time_s",
            "arm1_tokens",
            "arm1_schema_first_try",
            "arm1_accuracy_passed",
            "arm1_recall_label",
            "arm1_fixes",
            "arm2_time_s",
            "arm2_tokens",
            "arm2_schema_first_try",
            "arm2_accuracy_passed",
            "arm2_recall_label",
            "arm2_fixes",
            "arm2_engine",
            "arm2_offscreen_backend",
        ]
    )
    for r in runs:
        arms = r.get("arms") or {}
        arm2 = arms.get("arm2") or {}
        m1 = (arms.get("arm1") or {}).get("metrics") or {}
        m2 = arm2.get("metrics") or {}
        rm2 = arm2.get("render_metadata") or {}
        arm2_eng = arm2.get("arm2_engine") or r.get("arm2_engine") or ""
        arm2_backend = m2.get("offscreen_backend") or rm2.get("offscreen_backend") or ""
        writer.writerow(
            [
                r.get("run_id", ""),
                r.get("created_at", ""),
                r.get("mode", ""),
                r.get("category", ""),
                r.get("model", ""),
                r.get("temperature", ""),
                r.get("prompt", ""),
                m1.get("time_s", ""),
                m1.get("tokens", ""),
                m1.get("schema_first_try", ""),
                m1.get("accuracy_passed", ""),
                m1.get("recall_label", ""),
                m1.get("fixes_before_render", ""),
                m2.get("time_s", ""),
                m2.get("tokens", ""),
                m2.get("schema_first_try", ""),
                m2.get("accuracy_passed", ""),
                m2.get("recall_label", ""),
                m2.get("fixes_before_render", ""),
                arm2_eng,
                arm2_backend,
            ]
        )
    return buf.getvalue()
