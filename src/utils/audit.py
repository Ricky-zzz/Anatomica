import json
from pathlib import Path
from typing import Any, Dict, List


def save_audit_log(audit_path: Path, data: Dict[str, Any]) -> None:
    """Serializes audit trail data to a formatted JSON file."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def format_run_log(run_record: Dict[str, Any]) -> str:
    """Format a complete human-readable execution trace log for review and debugging."""
    lines: List[str] = [
        f"=== ANATOMICA GENERATION LOG ===",
        f"Run ID      : {run_record.get('run_id', '')}",
        f"Timestamp   : {run_record.get('created_at', '')}",
        f"Mode        : {run_record.get('mode', '')}",
        f"Category    : {run_record.get('category', '')}",
        f"LLM/VLM     : {run_record.get('model', '')} (temp={run_record.get('temperature', '')})",
        f"Prompt      : {run_record.get('prompt', '')}",
        "",
        "--- Extracted TraitSchema ---",
        json.dumps(run_record.get("schema") or {}, indent=2, default=str),
    ]

    traces = run_record.get("agent_traces") or {}
    if traces:
        lines.append("")
        lines.append("--- Shared Agent Traces ---")
        for stage in ("parse", "expand"):
            t = traces.get(stage)
            if not t:
                continue
            lines.append(
                f"[{stage.upper()}] provider={t.get('provider')} model={t.get('model')} "
                f"duration={t.get('duration_ms')}ms tokens={t.get('total_tokens')} "
                f"first_try={t.get('schema_first_try')}"
            )
            if t.get("error"):
                lines.append(f"  error: {t['error']}")
            if t.get("raw_text"):
                lines.append(f"  raw_response: {t['raw_text']}")

    arms = run_record.get("arms") or {}
    for arm_key in ("arm1", "arm2"):
        arm_data = arms.get(arm_key)
        if not arm_data:
            continue
        lines.append("")
        lines.append(f"=== {arm_key.upper()} ({arm_data.get('title', '')}) ===")
        lines.append(f"Status: {arm_data.get('status')} | Error: {arm_data.get('error')}")
        metrics = arm_data.get("metrics") or {}
        lines.append(
            f"Metrics: time={metrics.get('time_s')}s | tokens={metrics.get('tokens')} | "
            f"recall={metrics.get('recall_label')} | fixes={metrics.get('fixes_before_render')}"
        )

        meta = arm_data.get("render_metadata") or {}
        if arm_key == "arm1":
            lines.append(
                f"Diffusion: provider={meta.get('provider')} model={meta.get('model')} mode={meta.get('mode')}"
            )
            lines.append(f"Final Prompt: {meta.get('prompt', '')}")
            attempts = arm_data.get("attempt_history") or []
            for att in attempts:
                ver = att.get("verification") or {}
                lines.append(
                    f"  [Attempt {att.get('attempt')}] mode={att.get('mode')} file={att.get('image_file')} "
                    f"render_ms={att.get('render_ms')} recall={att.get('recall_label')}"
                )
                lines.append(f"    prompt: {att.get('prompt')}")
                lines.append(
                    f"    verify: present={ver.get('present_signs')} missing={ver.get('missing_signs')} "
                    f"extra={ver.get('extra_signs')} skin={ver.get('skin_tone_evaluated')} "
                    f"score={ver.get('plausibility_score_1_to_5')}"
                )
                if ver.get("notes"):
                    lines.append(f"    notes : {ver.get('notes')}")
                if att.get("verify_raw_text"):
                    lines.append(f"    raw   : {att.get('verify_raw_text')}")
        else:
            lines.append(f"3D Engine: {meta.get('model_source')} (flame_native={meta.get('is_flame_native')})")
            lines.append("Parameters:")
            lines.append(json.dumps(meta.get("parameters") or {}, indent=2, default=str))
            ver = arm_data.get("verification") or {}
            lines.append(
                f"Verify: present={ver.get('present_signs')} missing={ver.get('missing_signs')} "
                f"extra={ver.get('extra_signs')} skin={ver.get('skin_tone_evaluated')} "
                f"score={ver.get('plausibility_score_1_to_5')}"
            )
            if ver.get("notes"):
                lines.append(f"  notes : {ver.get('notes')}")
            if arm_data.get("verify_raw_text"):
                lines.append(f"  raw   : {arm_data.get('verify_raw_text')}")

    lines.append("")
    return "\n".join(lines)


def save_run_log(log_path: Path, run_record: Dict[str, Any]) -> Path:
    """Write a human-readable execution log file alongside JSON artifacts."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(format_run_log(run_record), encoding="utf-8")
    return log_path
