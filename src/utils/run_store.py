import csv
import io
import json
from pathlib import Path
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


def compute_insights() -> Dict[str, Any]:
    """Aggregate Arm 1 vs Arm 2 performance, reliability, and sign-category metrics."""
    runs = list_runs(limit=500)

    arm_stats: Dict[str, Dict[str, Any]] = {
        "arm1": {"times_s": [], "tokens": [], "first_try": [], "acc_passed": [], "acc_rates": [], "fixes": [], "failures": {}},
        "arm2": {"times_s": [], "tokens": [], "first_try": [], "acc_passed": [], "acc_rates": [], "fixes": [], "failures": {}},
    }
    by_category: Dict[str, Dict[str, Any]] = {}

    for run in runs:
        cat = run.get("category") or _classify_run_category(run.get("schema") or {})
        cat_bucket = by_category.setdefault(
            cat,
            {"category": cat, "count": 0, "arm1_times": [], "arm2_times": [], "arm1_acc": [], "arm2_acc": []},
        )
        cat_bucket["count"] += 1

        arms = run.get("arms") or {}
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

            time_s = float(m.get("time_s") or 0.0)
            tokens = int(m.get("tokens") or 0)
            s["times_s"].append(time_s)
            s["tokens"].append(tokens)
            s["first_try"].append(1.0 if m.get("schema_first_try", True) else 0.0)
            s["acc_passed"].append(1.0 if m.get("accuracy_passed", False) else 0.0)
            s["acc_rates"].append(float(m.get("recall_rate", 1.0 if m.get("accuracy_passed") else 0.0)))
            s["fixes"].append(int(m.get("fixes_before_render") or 0))

            cat_bucket[f"{arm_key}_times"].append(time_s)
            cat_bucket[f"{arm_key}_acc"].append(1.0 if m.get("accuracy_passed", False) else 0.0)

    def summarize(s: Dict[str, Any]) -> Dict[str, Any]:
        n = len(s["times_s"])
        return {
            "runs": n,
            "median_time_s": round(statistics.median(s["times_s"]), 2) if n else 0.0,
            "median_tokens": int(round(statistics.median(s["tokens"]))) if n else 0,
            "valid_first_try_pct": round(100.0 * sum(s["first_try"]) / n, 1) if n else 0.0,
            "accuracy_passed_pct": round(100.0 * sum(s["acc_passed"]) / n, 1) if n else 0.0,
            "avg_recall_pct": round(100.0 * sum(s["acc_rates"]) / n, 1) if n else 0.0,
            "avg_fixes": round(sum(s["fixes"]) / n, 2) if n else 0.0,
            "failures": s["failures"],
        }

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
            }
        )

    return {
        "total_runs": len(runs),
        "arm1": summarize(arm_stats["arm1"]),
        "arm2": summarize(arm_stats["arm2"]),
        "by_category": category_rows,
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
        ]
    )
    for r in runs:
        arms = r.get("arms") or {}
        m1 = (arms.get("arm1") or {}).get("metrics") or {}
        m2 = (arms.get("arm2") or {}).get("metrics") or {}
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
            ]
        )
    return buf.getvalue()
