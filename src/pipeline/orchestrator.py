from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import logging
from pathlib import Path
import queue
import re
import shutil
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional
import uuid
from config.settings import is_configured_secret, settings
from src.agents.expander import ExpanderAgent
from src.agents.parser import ParserAgent
from src.agents.verifier import VerifierAgent
from src.renderers import create_parametric_renderer
from src.renderers.diffusion import DiffusionRenderer
from src.schema.trait_schema import TraitSchema
from src.utils.audit import save_audit_log, save_run_log
from src.utils.naming import generate_result_filename
from src.utils.run_store import save_run

logger = logging.getLogger(__name__)


class _ArmCancelled(Exception):
    """Raised internally when a user stops an active arm during execution."""


def _is_arm_cancelled(cancel_events: Optional[Dict[str, threading.Event]], arm: str) -> bool:
    if not cancel_events:
        return False
    ev = cancel_events.get(arm)
    return bool(ev and ev.is_set())


def _all_arms_cancelled(cancel_events: Optional[Dict[str, threading.Event]], arms: List[str]) -> bool:
    if not cancel_events or not arms:
        return False
    return all(_is_arm_cancelled(cancel_events, a) for a in arms)


def _run_cancellable(
    cancel_events: Optional[Dict[str, threading.Event]],
    arm_keys: List[str],
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a blocking step in a worker thread, aborting early if all arm_keys are cancelled."""
    if not cancel_events:
        return fn(*args, **kwargs)
    if _all_arms_cancelled(cancel_events, arm_keys):
        raise _ArmCancelled()

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    try:
        while not future.done():
            if _all_arms_cancelled(cancel_events, arm_keys):
                raise _ArmCancelled()
            time.sleep(0.1)
        return future.result()
    finally:
        executor.shutdown(wait=False)


def _fallback_offscreen_from_glb(
    glb_path: Optional[Path],
    schema: TraitSchema,
    params: Dict[str, Any],
    output_path: Path,
) -> tuple[str, float]:
    """Server-side Playwright-free PNG fallback when browser capture fails or times out."""
    import trimesh
    from src.renderers.flame.export import render_scene_offscreen, render_schematic_mesh

    t0 = time.perf_counter()
    try:
        if glb_path is not None and Path(glb_path).exists():
            scene = trimesh.load(str(glb_path), process=False)
            backend = render_scene_offscreen(
                scene,
                output_path,
                glb_path=glb_path,
                backend="pyrender",
                size=min(int(settings.arm2_render_size), 512),
            )
            return backend, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        logger.warning(f"Fallback offscreen render from GLB failed ({exc}); using schematic PNG.")
    render_schematic_mesh(schema, params, output_path)
    return "schematic_fallback", (time.perf_counter() - t0) * 1000.0


def _to_web_path(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(settings.results_dir.resolve())
        return f"/results/{rel.as_posix()}"
    except Exception:
        return str(path)


def _classify_category(schema: TraitSchema) -> str:
    if schema.source == "disease_expanded" and not getattr(schema, "custom_cues", []):
        return "Disease-Only"
    asymmetric_ids = {"ptosis", "facial_droop", "epiphora"}
    color_ids = {"jaundice", "pallor", "cyanosis", "flushing"}
    if any(s.sign in asymmetric_ids or (s.laterality and s.laterality.value in ("left", "right")) for s in schema.signs):
        return "Asymmetric"
    if any(c.laterality and c.laterality.value in ("left", "right") for c in getattr(schema, "custom_cues", []) or []):
        return "Asymmetric"
    if any(s.sign in color_ids for s in schema.signs):
        return "Color"
    if getattr(schema, "custom_cues", []):
        return "Custom"
    return "Symmetric"


def _compute_recall(schema: TraitSchema, verification: Dict[str, Any]) -> Dict[str, Any]:
    expected = [s.sign for s in schema.signs] + [c.id for c in getattr(schema, "custom_cues", []) or []]
    present = set(verification.get("present_signs") or [])
    missing = list(verification.get("missing_signs") or [])
    extra = list(verification.get("extra_signs") or [])

    if not expected:
        return {
            "accuracy_passed": len(extra) == 0,
            "recall_rate": 1.0 if len(extra) == 0 else 0.5,
            "recall_label": "Baseline OK" if len(extra) == 0 else f"{len(extra)} extra",
        }

    matched = sum(1 for s in expected if s in present and s not in missing)
    recall_rate = matched / len(expected)
    passed = len(missing) == 0 and matched == len(expected)
    return {
        "accuracy_passed": passed,
        "recall_rate": round(recall_rate, 3),
        "recall_label": f"Passed ({matched}/{len(expected)})" if passed else f"Partial ({matched}/{len(expected)})",
    }


def _has_skin_tone_mismatch(schema: TraitSchema, verification: Dict[str, Any], threshold: int = 2) -> bool:
    """Return True when skin tone was explicitly requested and VLM-evaluated Monk tier diverges by >= threshold."""
    if not getattr(schema, "skin_tone_specified", False):
        return False
    exp_m = re.search(r"monk_?(10|[1-9])", schema.skin_tone.value.lower())
    eval_raw = str(verification.get("skin_tone_evaluated") or "").lower()
    ev_m = re.search(r"monk_?(10|[1-9])", eval_raw)
    if not exp_m or not ev_m:
        return False
    return abs(int(exp_m.group(1)) - int(ev_m.group(1))) >= threshold


def _make_short_title(prompt: str, schema: TraitSchema) -> str:
    cleaned = " ".join((prompt or "").strip().split())
    if len(cleaned) <= 44:
        return cleaned.capitalize() if cleaned else "Patient Case"
    return cleaned[:41].rstrip() + "..."


def _nudge_arm2_params(
    schema: TraitSchema,
    missing: List[str],
    skin_mismatch: bool,
    verification: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic VLM-retry nudges for Arm 2: boost missed sign gains, correct skin tone, clarify demographics."""
    overrides = dict(getattr(schema, "parametric_overrides", None) or {})
    gains = dict(overrides.get("sign_gains") or {})
    for sign_id in missing:
        try:
            gains[sign_id] = float(min(max(float(gains.get(sign_id, 1.0)) * 1.45, 0.2), 2.5))
        except Exception:
            gains[sign_id] = 1.45
    overrides["sign_gains"] = gains
    if skin_mismatch:
        # Positive shift = darker (toward higher Monk numbers), negative = lighter.
        cur_shift = float(overrides.get("skin_tone_shift", 0.0))
        step = 0.75
        if verification:
            exp_m = re.search(r"monk_?(10|[1-9])", schema.skin_tone.value.lower())
            ev_m = re.search(r"monk_?(10|[1-9])", str(verification.get("skin_tone_evaluated") or "").lower())
            if exp_m and ev_m:
                diff = int(exp_m.group(1)) - int(ev_m.group(1))
                step = 0.75 if diff > 0 else -0.75
        overrides["skin_tone_shift"] = float(min(max(cur_shift + step, -3.0), 3.0))
    # Slight demographic clarification boost on every retry so age/sex read more clearly
    # under the same frontal camera (thesis: retry must do something measurable).
    overrides["aging_boost"] = float(min(max(float(overrides.get("aging_boost", 1.0)) * 1.15, 0.5), 2.0))
    overrides["dimorphism_boost"] = float(min(max(float(overrides.get("dimorphism_boost", 1.0)) * 1.12, 0.5), 2.0))
    schema.parametric_overrides = overrides
    return {"sign_gains": dict(gains), "skin_tone_shift": float(overrides.get("skin_tone_shift", 0.0)),
            "aging_boost": float(overrides["aging_boost"]), "dimorphism_boost": float(overrides["dimorphism_boost"])}


class GenerationPipeline:
    """The fixed comparative pipeline: parse -> expand -> render -> verify -> audit."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        offline: bool = False,
        arm2_engine: Optional[str] = None,
    ):
        llm_provider = "offline" if offline else settings.llm_provider
        vlm_provider = "offline" if offline else settings.vlm_provider
        image_provider = "offline" if offline else settings.image_provider

        self.parser = ParserAgent(api_key=api_key, provider=llm_provider)
        self.expander = ExpanderAgent(api_key=api_key, provider=llm_provider)
        self.verifier = VerifierAgent(api_key=api_key, provider=vlm_provider)
        self.diffusion_renderer = DiffusionRenderer(provider=image_provider)
        self.arm2_engine = (arm2_engine or settings.arm2_engine or "v3").strip().lower()
        self.parametric_renderer = create_parametric_renderer(engine=self.arm2_engine)

    def parse_input(self, text: str) -> TraitSchema:
        """Step 1: Parse natural text to clinical trait schema."""
        return self.parser.parse(text)

    def expand_disease(self, schema: TraitSchema, disease_name: str) -> TraitSchema:
        """Optional Step: Propose signs for disease-only inputs (with faculty confirmation)."""
        proposed = self.expander.expand(disease_name)
        return schema.model_copy(
            update={"signs": schema.signs + proposed, "source": "disease_expanded"}
        )

    def execute_arm(self, schema: TraitSchema, arm_choice: int) -> Dict[str, Any]:
        """
        Runs generation through selected arm (CLI & test-compatible entrypoint):
          0 -> Arm 1: Diffusion PNG
          1 -> Arm 2: Parametric 3D Head
        """
        if arm_choice == 0:
            target_dir = settings.arm1_dir
            renderer = self.diffusion_renderer
            arm_name = "arm1_diffusion"
        elif arm_choice == 1:
            target_dir = settings.arm2_dir
            renderer = self.parametric_renderer
            arm_name = "arm2_parametric"
        else:
            raise ValueError(f"Invalid arm choice '{arm_choice}'. Choose 0 (Arm 1) or 1 (Arm 2).")

        raw_text = schema.raw_input or "patient"
        base_name = generate_result_filename(raw_text, ext="png")
        image_path = target_dir / base_name
        json_path = target_dir / base_name.replace(".png", ".json")

        render_result = renderer.render(schema, image_path)
        verification_report = self.verifier.verify(image_path, schema)

        # Arm 2 closed-loop retry: nudge continuous 3D sliders and re-render (deterministic retries).
        fixes_before_render = 0
        if arm_choice == 1 and render_result.error is None and settings.max_edit_loops > 0:
            missing = list(verification_report.get("missing_signs") or [])
            skin_mismatch = _has_skin_tone_mismatch(schema, verification_report)
            for _loop in range(settings.max_edit_loops):
                if not missing and not skin_mismatch:
                    break
                _nudge_arm2_params(schema, missing, skin_mismatch, verification_report)
                fixes_before_render += 1
                render_result = renderer.render(schema, image_path)
                if render_result.error is not None:
                    break
                verification_report = self.verifier.verify(image_path, schema)
                missing = list(verification_report.get("missing_signs") or [])
                skin_mismatch = _has_skin_tone_mismatch(schema, verification_report)

        audit_payload = {
            "timestamp": datetime.now().isoformat(),
            "arm": arm_name,
            "arm2_engine": self.arm2_engine if arm_choice == 1 else None,
            "input_text": schema.raw_input,
            "schema": schema.model_dump(),
            "render_metadata": render_result.metadata,
            "latency_ms": render_result.generation_time_ms,
            "verification": verification_report,
            "image_file": str(image_path.name),
            "status": "success" if render_result.error is None else "error",
            "error": render_result.error,
            "fixes_before_render": fixes_before_render,
            "parametric_overrides": getattr(schema, "parametric_overrides", {}),
        }

        save_audit_log(json_path, audit_payload)

        return {
            "arm": arm_name,
            "arm2_engine": self.arm2_engine if arm_choice == 1 else None,
            "image_path": image_path,
            "json_path": json_path,
            "latency_ms": render_result.generation_time_ms,
            "render_metadata": render_result.metadata,
            "verification": verification_report,
            "fixes_before_render": fixes_before_render,
        }

    def execute_run_stream(
        self,
        prompt: str,
        mode: str = "compare",
        model_override: Optional[str] = None,
        temperature: Optional[float] = None,
        base_schema: Optional[TraitSchema] = None,
        followup_instruction: Optional[str] = None,
        image_model_override: Optional[str] = None,
        run_id: Optional[str] = None,
        cancel_events: Optional[Dict[str, threading.Event]] = None,
        client_capture: bool = False,
        capture_bridge: Optional[Any] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Execute Compare / Arm 1 / Arm 2 with real-time step telemetry for Web GUI SSE streaming.
        Holds the parsed TraitSchema, model, and temperature constant across both arms.
        """
        run_id = run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        llm_prov = (self.parser.provider or settings.llm_provider or "opencode").strip().lower()
        default_model = settings.gemini_model if llm_prov == "gemini" else settings.opencode_model
        active_model = model_override or default_model
        active_temp = settings.llm_temperature if temperature is None else temperature
        selected_arms = ["arm1", "arm2"] if mode == "compare" else ([mode] if mode in ("arm1", "arm2") else ["arm1", "arm2"])

        yield {
            "type": "run_start",
            "run_id": run_id,
            "mode": mode,
            "prompt": prompt,
            "model": active_model,
            "temperature": active_temp,
            "selected_arms": selected_arms,
        }

        if _all_arms_cancelled(cancel_events, selected_arms):
            for arm_key in selected_arms:
                yield {"type": "arm_stopped", "arm": arm_key, "reason": "Stopped by user"}
            yield {"type": "run_stopped", "run_id": run_id}
            return

        # --- Shared Stage 1: Parse (or Refine existing schema) ---
        try:
            if base_schema is not None and followup_instruction:
                for arm_key in selected_arms:
                    if not _is_arm_cancelled(cancel_events, arm_key):
                        yield {"type": "step_update", "arm": arm_key, "step": "parse", "status": "running", "detail": "Updating TraitSchema from chat context"}
                schema, parse_meta = _run_cancellable(
                    cancel_events,
                    selected_arms,
                    self.parser.refine_with_meta,
                    base_schema,
                    followup_instruction,
                    model_override=active_model,
                    temperature=active_temp,
                )
                n_total = len(schema.signs) + len(schema.custom_cues)
                tone_lbl = schema.skin_tone.value if schema.skin_tone_specified else f"{schema.skin_tone.value} default"
                cue_part = f" (+{len(schema.custom_cues)} custom)" if schema.custom_cues else ""
                parse_detail = f"Updated {n_total} cues{cue_part} ({schema.age.value} {schema.sex.value}, {tone_lbl})"
            else:
                for arm_key in selected_arms:
                    if not _is_arm_cancelled(cancel_events, arm_key):
                        yield {"type": "step_update", "arm": arm_key, "step": "parse", "status": "running", "detail": "Extracting TraitSchema JSON"}
                schema, parse_meta = _run_cancellable(
                    cancel_events,
                    selected_arms,
                    self.parser.parse_with_meta,
                    prompt,
                    model_override=active_model,
                    temperature=active_temp,
                )
                n_total = len(schema.signs) + len(schema.custom_cues)
                tone_lbl = schema.skin_tone.value if schema.skin_tone_specified else f"{schema.skin_tone.value} default"
                cue_part = f" (+{len(schema.custom_cues)} custom)" if schema.custom_cues else ""
                parse_detail = f"Extracted {n_total} cues{cue_part} ({schema.age.value} {schema.sex.value}, {tone_lbl})"
        except _ArmCancelled:
            for arm_key in selected_arms:
                yield {"type": "arm_stopped", "arm": arm_key, "reason": "Stopped by user"}
            yield {"type": "run_stopped", "run_id": run_id}
            return

        parse_step_info = {
            "id": "parse",
            "label": "Parse",
            "status": "done",
            "detail": parse_detail,
            "duration_ms": round(parse_meta["duration_ms"], 1),
            "tokens": int(parse_meta.get("total_tokens", 0)),
            "schema_first_try": bool(parse_meta.get("schema_first_try", True)),
        }
        for arm_key in selected_arms:
            if not _is_arm_cancelled(cancel_events, arm_key):
                yield {"type": "step_update", "arm": arm_key, **parse_step_info}

        # --- Shared Stage 2: Disease Expansion (runs on named conditions OR disease-only prompts, merging with explicit cues) ---
        expand_meta: Dict[str, Any] = {"duration_ms": 0.0, "total_tokens": 0, "schema_first_try": True}
        conditions = list(getattr(schema, "mentioned_conditions", []) or [])
        should_expand = bool(conditions) or (not schema.signs and not schema.custom_cues)
        try:
            if should_expand:
                expand_query = ", ".join(conditions) if conditions else prompt
                for arm_key in selected_arms:
                    if not _is_arm_cancelled(cancel_events, arm_key):
                        yield {"type": "step_update", "arm": arm_key, "step": "expand", "status": "running", "detail": f"Expanding {expand_query} to visible signs"}
                proposed, expand_meta = _run_cancellable(
                    cancel_events,
                    selected_arms,
                    self.expander.expand_with_meta,
                    expand_query,
                    model_override=active_model,
                    temperature=active_temp,
                )
                existing_ids = {s.sign for s in schema.signs}
                added = [p for p in proposed if p.sign not in existing_ids]
                merged_signs = list(schema.signs) + added
                new_source = "disease_expanded" if not schema.signs and not schema.custom_cues else schema.source
                schema = schema.model_copy(update={"signs": merged_signs, "source": new_source})
                if conditions and (existing_ids or schema.custom_cues):
                    expand_detail = f"Added {len(added)} signs from {', '.join(conditions)} (kept direct cues)"
                else:
                    expand_detail = f"Expanded {len(added)} visible signs"
            else:
                expand_detail = "Direct cues provided (0ms)"
        except _ArmCancelled:
            for arm_key in selected_arms:
                yield {"type": "arm_stopped", "arm": arm_key, "reason": "Stopped by user"}
            yield {"type": "run_stopped", "run_id": run_id}
            return

        expand_step_info = {
            "id": "expand",
            "label": "Expand",
            "status": "done",
            "detail": expand_detail,
            "duration_ms": round(expand_meta["duration_ms"], 1),
            "tokens": int(expand_meta.get("total_tokens", 0)),
            "schema_first_try": bool(expand_meta.get("schema_first_try", True)),
        }
        for arm_key in selected_arms:
            if not _is_arm_cancelled(cancel_events, arm_key):
                yield {"type": "step_update", "arm": arm_key, **expand_step_info}

        agent_traces = {
            "parse": {
                "provider": parse_meta.get("provider"),
                "model": parse_meta.get("model"),
                "duration_ms": round(parse_meta.get("duration_ms", 0.0), 1),
                "total_tokens": int(parse_meta.get("total_tokens", 0)),
                "schema_first_try": bool(parse_meta.get("schema_first_try", True)),
                "error": parse_meta.get("error"),
                "raw_text": parse_meta.get("raw_text", ""),
            },
            "expand": {
                "provider": expand_meta.get("provider", "skipped"),
                "model": expand_meta.get("model", "skipped"),
                "duration_ms": round(expand_meta.get("duration_ms", 0.0), 1),
                "total_tokens": int(expand_meta.get("total_tokens", 0)),
                "schema_first_try": bool(expand_meta.get("schema_first_try", True)),
                "error": expand_meta.get("error"),
                "raw_text": expand_meta.get("raw_text", ""),
            },
        }

        arm_results: Dict[str, Any] = {}
        arm_results_lock = threading.Lock()

        def _stream_arm1() -> Generator[Dict[str, Any], None, None]:
            if _is_arm_cancelled(cancel_events, "arm1"):
                yield {"type": "arm_stopped", "arm": "arm1", "reason": "Stopped by user"}
                return
            arm1_schema = schema.model_copy(deep=True)
            try:
                if (
                    image_model_override
                    and (
                        image_model_override != self.diffusion_renderer.model
                    )
                ):
                    base_prov = self.diffusion_renderer.provider
                    low_img = image_model_override.lower()
                    if base_prov == "offline":
                        override_prov = "offline"
                    elif image_model_override.startswith("@cf/"):
                        override_prov = "cloudflare"
                    elif image_model_override.startswith("black-forest-labs/"):
                        override_prov = "nvidia"
                    elif any(k in low_img for k in ("nano-banana", "grok", "gpt-image")):
                        override_prov = "opencode"
                    elif "imagen" in low_img or (
                        "gemini" in low_img and (base_prov == "gemini" or is_configured_secret(settings.gemini_api_key))
                    ):
                        override_prov = "gemini"
                    elif "gemini" in low_img:
                        override_prov = "opencode"
                    else:
                        override_prov = base_prov
                    active_diffusion = DiffusionRenderer(
                        provider=override_prov,
                        account_id=self.diffusion_renderer.account_id,
                        api_token=self.diffusion_renderer.api_token,
                        opencode_api_key=self.diffusion_renderer.opencode_api_key,
                        nvidia_api_key=self.diffusion_renderer.nvidia_api_key,
                        gemini_api_key=self.diffusion_renderer.gemini_api_key,
                        model=image_model_override,
                    )
                else:
                    active_diffusion = self.diffusion_renderer
                arm1_steps: List[Dict[str, Any]] = [dict(parse_step_info), dict(expand_step_info)]
                t_compile = time.perf_counter()
                yield {"type": "step_update", "arm": "arm1", "id": "compile", "label": "Compile Prompt", "status": "running", "detail": "Grounding signs from signs.json"}
                compiled_prompt = active_diffusion.compile_prompt(arm1_schema)
                compile_ms = (time.perf_counter() - t_compile) * 1000.0
                total_cues = len(arm1_schema.signs) + len(arm1_schema.custom_cues)
                compile_step = {
                    "id": "compile",
                    "label": "Compile Prompt",
                    "status": "done",
                    "detail": f"Grounded {total_cues} {'cue' if total_cues == 1 else 'cues'} ({len(compiled_prompt)} chars)",
                    "duration_ms": round(compile_ms, 1),
                    "tokens": 0,
                }
                arm1_steps.append(compile_step)
                yield {"type": "step_update", "arm": "arm1", **compile_step}

                if _is_arm_cancelled(cancel_events, "arm1"):
                    raise _ArmCancelled()

                base_name = generate_result_filename(arm1_schema.raw_input or prompt, ext="png")
                image_path = settings.arm1_dir / base_name
                json_path = settings.arm1_dir / base_name.replace(".png", ".json")

                yield {"type": "step_update", "arm": "arm1", "id": "render", "label": "Diffusion Render", "status": "running", "detail": f"Generating via {active_diffusion.model}"}
                render_res = _run_cancellable(
                    cancel_events, ["arm1"], active_diffusion.render, arm1_schema, image_path
                )
                latest_render_res = render_res
                is_mock = bool(render_res.metadata.get("is_mock"))
                w = render_res.metadata.get("width", "?")
                h = render_res.metadata.get("height", "?")
                render_detail = (
                    f"{'Offline mock' if is_mock else active_diffusion.model} • {w}×{h} PNG"
                    if render_res.error is None
                    else f"Fallback mock ({render_res.error[:60]})"
                )
                render_step = {
                    "id": "render",
                    "label": "Diffusion Render",
                    "status": "done",
                    "detail": render_detail,
                    "duration_ms": round(render_res.generation_time_ms, 1),
                    "tokens": 0,
                }
                arm1_steps.append(render_step)
                yield {"type": "step_update", "arm": "arm1", **render_step}

                if _is_arm_cancelled(cancel_events, "arm1"):
                    raise _ArmCancelled()

                # Verify + optional self-correction loop
                yield {"type": "step_update", "arm": "arm1", "id": "verify", "label": "VLM Verify", "status": "running", "detail": "Checking generated PNG against schema"}
                ver_report, ver_meta = _run_cancellable(
                    cancel_events,
                    ["arm1"],
                    self.verifier.verify_with_meta,
                    image_path,
                    arm1_schema,
                    model_override=active_model,
                    temperature=active_temp,
                )
                recall = _compute_recall(arm1_schema, ver_report)
                fixes_count = 0
                attempt_history: List[Dict[str, Any]] = [
                    {
                        "attempt": 1,
                        "mode": render_res.metadata.get("mode", "text_to_image"),
                        "model": render_res.metadata.get("model"),
                        "prompt": render_res.metadata.get("prompt"),
                        "image_file": image_path.name,
                        "image_url": _to_web_path(image_path),
                        "render_ms": round(render_res.generation_time_ms, 1),
                        "error": render_res.error,
                        "verification": ver_report,
                        "recall_label": recall["recall_label"],
                        "verify_raw_text": ver_meta.get("raw_text", ""),
                    }
                ]

                missing = list(ver_report.get("missing_signs") or [])
                skin_mismatch = _has_skin_tone_mismatch(arm1_schema, ver_report)
                if (missing or skin_mismatch) and settings.max_edit_loops > 0 and not is_mock and render_res.error is None:
                    for loop_idx in range(settings.max_edit_loops):
                        if _is_arm_cancelled(cancel_events, "arm1"):
                            raise _ArmCancelled()
                        fixes_count += 1
                        preserved_path = image_path.with_name(f"{image_path.stem}_attempt{loop_idx + 1}.png")
                        if image_path.exists():
                            shutil.copy2(image_path, preserved_path)
                            attempt_history[-1]["image_file"] = preserved_path.name
                            attempt_history[-1]["image_url"] = _to_web_path(preserved_path)

                        fix_reasons = list(missing) + (["skin_tone"] if skin_mismatch else [])
                        action_verb = "Editing" if active_diffusion.supports_image_edit else "Retrying"
                        yield {
                            "type": "step_update",
                            "arm": "arm1",
                            "id": "verify",
                            "status": "running",
                            "detail": f"{action_verb} #{loop_idx + 1} for: {', '.join(fix_reasons)}",
                        }
                        render_res_retry = _run_cancellable(
                            cancel_events,
                            ["arm1"],
                            active_diffusion.render,
                            arm1_schema,
                            image_path,
                            missing_signs=missing,
                            source_image_path=preserved_path if preserved_path.exists() else None,
                            skin_tone_mismatch=skin_mismatch,
                        )
                        latest_render_res = render_res_retry
                        render_step["duration_ms"] = round(render_step["duration_ms"] + render_res_retry.generation_time_ms, 1)
                        ver_report_2, ver_meta_2 = _run_cancellable(
                            cancel_events,
                            ["arm1"],
                            self.verifier.verify_with_meta,
                            image_path,
                            arm1_schema,
                            model_override=active_model,
                            temperature=active_temp,
                        )
                        ver_meta["duration_ms"] += ver_meta_2["duration_ms"]
                        ver_meta["total_tokens"] += ver_meta_2["total_tokens"]
                        ver_meta["raw_text"] = ver_meta_2.get("raw_text", "")
                        ver_report = ver_report_2
                        recall = _compute_recall(arm1_schema, ver_report)
                        missing = list(ver_report.get("missing_signs") or [])
                        skin_mismatch = _has_skin_tone_mismatch(arm1_schema, ver_report)
                        attempt_history.append(
                            {
                                "attempt": loop_idx + 2,
                                "mode": render_res_retry.metadata.get("mode", "text_to_image"),
                                "model": render_res_retry.metadata.get("model"),
                                "prompt": render_res_retry.metadata.get("prompt"),
                                "image_file": image_path.name,
                                "image_url": _to_web_path(image_path),
                                "render_ms": round(render_res_retry.generation_time_ms, 1),
                                "error": render_res_retry.error,
                                "verification": ver_report,
                                "recall_label": recall["recall_label"],
                                "verify_raw_text": ver_meta_2.get("raw_text", ""),
                            }
                        )
                        if not missing and not skin_mismatch:
                            break

                if _is_arm_cancelled(cancel_events, "arm1"):
                    raise _ArmCancelled()

                verify_step = {
                    "id": "verify",
                    "label": "VLM Verify",
                    "status": "done",
                    "detail": f"{recall['recall_label']} • {fixes_count} fixes",
                    "duration_ms": round(ver_meta["duration_ms"], 1),
                    "tokens": int(ver_meta.get("total_tokens", 0)),
                }
                arm1_steps.append(verify_step)
                yield {"type": "step_update", "arm": "arm1", **verify_step}

                total_ms = sum(s["duration_ms"] for s in arm1_steps)
                total_tokens = sum(s["tokens"] for s in arm1_steps)
                schema_first_try = bool(parse_meta.get("schema_first_try", True)) and bool(expand_meta.get("schema_first_try", True))
                final_error = latest_render_res.error
                final_is_mock = bool(latest_render_res.metadata.get("is_mock"))

                save_audit_log(
                    json_path,
                    {
                        "timestamp": datetime.now().isoformat(),
                        "run_id": run_id,
                        "arm": "arm1_diffusion",
                        "input_text": arm1_schema.raw_input,
                        "schema": arm1_schema.model_dump(),
                        "agent_traces": agent_traces,
                        "render_metadata": latest_render_res.metadata,
                        "attempt_history": attempt_history,
                        "steps": arm1_steps,
                        "latency_ms": total_ms,
                        "verification": ver_report,
                        "verify_raw_text": ver_meta.get("raw_text", ""),
                        "image_file": image_path.name,
                        "status": "success" if final_error is None else "fallback",
                        "error": final_error,
                    },
                )

                arm1_data = {
                    "arm": "arm1",
                    "title": "Diffusion Image",
                    "status": "success" if final_error is None else "fallback",
                    "is_mock": final_is_mock,
                    "error": final_error,
                    "image_url": _to_web_path(image_path),
                    "glb_url": None,
                    "json_url": _to_web_path(json_path),
                    "steps": arm1_steps,
                    "verification": ver_report,
                    "verify_raw_text": ver_meta.get("raw_text", ""),
                    "render_metadata": latest_render_res.metadata,
                    "attempt_history": attempt_history,
                    "metrics": {
                        "time_s": round(total_ms / 1000.0, 2),
                        "tokens": total_tokens,
                        "schema_first_try": schema_first_try,
                        "accuracy_passed": recall["accuracy_passed"],
                        "recall_rate": recall["recall_rate"],
                        "recall_label": recall["recall_label"],
                        "fixes_before_render": fixes_count,
                    },
                }
                with arm_results_lock:
                    arm_results["arm1"] = arm1_data
                yield {"type": "arm_complete", "arm": "arm1", "data": arm1_data}
            except _ArmCancelled:
                yield {"type": "arm_stopped", "arm": "arm1", "reason": "Stopped by user"}

        def _stream_arm2() -> Generator[Dict[str, Any], None, None]:
            if _is_arm_cancelled(cancel_events, "arm2"):
                yield {"type": "arm_stopped", "arm": "arm2", "reason": "Stopped by user"}
                return
            arm2_schema = schema.model_copy(deep=True)
            try:
                arm2_steps: List[Dict[str, Any]] = [dict(parse_step_info), dict(expand_step_info)]
                t_map = time.perf_counter()
                yield {"type": "step_update", "arm": "arm2", "id": "map", "label": "Map Parameters", "status": "running", "detail": "Computing deterministic albedo & blendshapes"}
                mapped_params = self.parametric_renderer.map_schema_to_parameters(arm2_schema)
                map_ms = (time.perf_counter() - t_map) * 1000.0
                active_w = [k for k, v in mapped_params["blendshape_weights"].items() if v > 0]
                active_t = [k for k, v in mapped_params["material_tints"].items() if v > 0]
                active_custom = list(mapped_params.get("custom_3d_effects") or [])
                unsupported_custom = list(mapped_params.get("unsupported_custom_cues") or [])
                tone_tag = arm2_schema.skin_tone.value if arm2_schema.skin_tone_specified else f"{arm2_schema.skin_tone.value} default"
                custom_bits = f", {len(active_custom)} custom 3D" if active_custom else ""
                unsup_bits = f" ({len(unsupported_custom)} 2D-only)" if unsupported_custom else ""
                map_step = {
                    "id": "map",
                    "label": "Map Parameters",
                    "status": "done",
                    "detail": f"{tone_tag} • {len(active_w)} shapes, {len(active_t)} tints{custom_bits}{unsup_bits}",
                    "duration_ms": round(map_ms, 1),
                    "tokens": 0,
                }
                arm2_steps.append(map_step)
                yield {"type": "step_update", "arm": "arm2", **map_step}

                if _is_arm_cancelled(cancel_events, "arm2"):
                    raise _ArmCancelled()

                base_name = generate_result_filename(arm2_schema.raw_input or prompt, ext="png")
                image_path = settings.arm2_dir / base_name
                json_path = settings.arm2_dir / base_name.replace(".png", ".json")
                use_client_capture = bool(client_capture and capture_bridge is not None)

                def _run_arm2_render_attempt(
                    attempt_num: int,
                    step_id: str,
                    step_label: str,
                ) -> Generator[Dict[str, Any], None, Any]:
                    progress_q: "queue.Queue[str]" = queue.Queue()

                    def _on_progress(msg: str) -> None:
                        progress_q.put(msg)

                    executor = ThreadPoolExecutor(max_workers=1)
                    future = executor.submit(
                        self.parametric_renderer.render,
                        arm2_schema,
                        image_path,
                        skip_offscreen=use_client_capture,
                        progress_cb=_on_progress,
                    )
                    try:
                        while not future.done():
                            if _is_arm_cancelled(cancel_events, "arm2"):
                                raise _ArmCancelled()
                            while True:
                                try:
                                    msg = progress_q.get_nowait()
                                except queue.Empty:
                                    break
                                yield {
                                    "type": "step_update",
                                    "arm": "arm2",
                                    "id": step_id,
                                    "label": step_label,
                                    "status": "running",
                                    "detail": msg,
                                }
                            time.sleep(0.05)
                        while True:
                            try:
                                msg = progress_q.get_nowait()
                            except queue.Empty:
                                break
                            yield {
                                "type": "step_update",
                                "arm": "arm2",
                                "id": step_id,
                                "label": step_label,
                                "status": "running",
                                "detail": msg,
                            }
                        res = future.result()
                    finally:
                        executor.shutdown(wait=False)

                    if use_client_capture and res.error is None:
                        g_str = res.metadata.get("glb_path")
                        g_path = Path(g_str) if g_str else None
                        if g_path is not None and g_path.exists():
                            capture_bridge.prepare(attempt_num, image_path)
                            yield {
                                "type": "step_update",
                                "arm": "arm2",
                                "id": step_id,
                                "label": step_label,
                                "status": "running",
                                "detail": "Capturing frontal render in browser",
                            }
                            yield {
                                "type": "arm2_glb_ready",
                                "run_id": run_id,
                                "arm": "arm2",
                                "attempt": attempt_num,
                                "glb_url": _to_web_path(g_path),
                                "lighting_mode": getattr(self.parametric_renderer, "lighting_mode", "clinical"),
                                "render_size": int(settings.arm2_render_size),
                            }
                            cap_res = capture_bridge.wait(attempt_num, cancel_events)
                            if _is_arm_cancelled(cancel_events, "arm2"):
                                raise _ArmCancelled()
                            if cap_res.get("ok"):
                                cap_ms = float(cap_res.get("elapsed_ms", 0.0))
                                res.metadata["offscreen_backend"] = "browser_three"
                                res.metadata["offscreen_ms"] = round(cap_ms, 2)
                                res.generation_time_ms += cap_ms
                            else:
                                logger.warning(
                                    "Browser capture fallback for %s attempt %d: %s",
                                    run_id,
                                    attempt_num,
                                    cap_res.get("error") or "timeout",
                                )
                                yield {
                                    "type": "step_update",
                                    "arm": "arm2",
                                    "id": step_id,
                                    "label": step_label,
                                    "status": "running",
                                    "detail": "Browser capture unavailable — using CPU fallback",
                                }
                                fb_backend, fb_ms = _fallback_offscreen_from_glb(
                                    g_path,
                                    arm2_schema,
                                    res.metadata.get("parameters") or mapped_params,
                                    image_path,
                                )
                                res.metadata["offscreen_backend"] = fb_backend
                                res.metadata["offscreen_ms"] = round(fb_ms, 2)
                                res.generation_time_ms += fb_ms
                    return res

                yield {"type": "step_update", "arm": "arm2", "id": "render", "label": "3D Mesh & Render", "status": "running", "detail": "Building 3D mesh (.glb)"}
                render_res = yield from _run_arm2_render_attempt(1, "render", "3D Mesh & Render")
                glb_path_str = render_res.metadata.get("glb_path")
                glb_path = Path(glb_path_str) if glb_path_str else None
                if render_res.metadata.get("is_ict_native"):
                    engine_label = "ICT-FaceKit v3"
                elif render_res.metadata.get("is_flame_native"):
                    engine_label = "FLAME 2023"
                else:
                    engine_label = "Anatomical 3D GLB + PNG"
                if render_res.metadata.get("offscreen_backend") == "browser_three":
                    engine_label = f"{engine_label} • browser render"
                render_step = {
                    "id": "render",
                    "label": "3D Mesh & Render",
                    "status": "done",
                    "detail": engine_label,
                    "duration_ms": round(render_res.generation_time_ms, 1),
                    "tokens": 0,
                }
                arm2_steps.append(render_step)
                yield {"type": "step_update", "arm": "arm2", **render_step}

                if _is_arm_cancelled(cancel_events, "arm2"):
                    raise _ArmCancelled()

                yield {"type": "step_update", "arm": "arm2", "id": "verify", "label": "VLM Verify", "status": "running", "detail": "Checking frontal 3D PNG against schema"}
                ver_report, ver_meta = _run_cancellable(
                    cancel_events,
                    ["arm2"],
                    self.verifier.verify_with_meta,
                    image_path,
                    arm2_schema,
                    model_override=active_model,
                    temperature=active_temp,
                )
                recall = _compute_recall(arm2_schema, ver_report)
                missing = list(ver_report.get("missing_signs") or [])
                skin_mismatch = _has_skin_tone_mismatch(arm2_schema, ver_report)
                fixes_count = 0
                latest_render_res = render_res
                attempt_history: List[Dict[str, Any]] = [
                    {
                        "attempt": 1,
                        "mode": "parametric_3d",
                        "model": latest_render_res.metadata.get("model_source"),
                        "prompt": arm2_schema.raw_input,
                        "image_file": image_path.name,
                        "image_url": _to_web_path(image_path),
                        "render_ms": round(latest_render_res.generation_time_ms, 1),
                        "error": latest_render_res.error,
                        "verification": ver_report,
                        "recall_label": recall["recall_label"],
                        "verify_raw_text": ver_meta.get("raw_text", ""),
                        "parametric_overrides": dict(getattr(arm2_schema, "parametric_overrides", None) or {}),
                    }
                ]
                # Only trigger 3D nudges for cues that the 3D engine can actually control
                unsupported_ids = {
                    c.get("id")
                    for c in (latest_render_res.metadata.get("parameters", {}).get("unsupported_custom_cues") or [])
                    if isinstance(c, dict)
                }
                nudgeable_missing = [m_id for m_id in missing if m_id not in unsupported_ids]
                if (nudgeable_missing or skin_mismatch) and settings.max_edit_loops > 0 and latest_render_res.error is None:
                    for loop_idx in range(settings.max_edit_loops):
                        if _is_arm_cancelled(cancel_events, "arm2"):
                            raise _ArmCancelled()
                        fixes_count += 1
                        preserved_path = image_path.with_name(f"{image_path.stem}_attempt{loop_idx + 1}.png")
                        if image_path.exists():
                            shutil.copy2(image_path, preserved_path)
                            attempt_history[-1]["image_file"] = preserved_path.name
                            attempt_history[-1]["image_url"] = _to_web_path(preserved_path)
                        fix_reasons = list(nudgeable_missing) + (["skin_tone"] if skin_mismatch else [])
                        nudge = _nudge_arm2_params(arm2_schema, nudgeable_missing, skin_mismatch, ver_report)
                        yield {
                            "type": "step_update",
                            "arm": "arm2",
                            "id": "verify",
                            "status": "running",
                            "detail": f"3D param nudge #{loop_idx + 1} for: {', '.join(fix_reasons)} (gains={nudge['sign_gains']})",
                        }
                        render_retry = yield from _run_arm2_render_attempt(
                            loop_idx + 2, "verify", "VLM Verify"
                        )
                        latest_render_res = render_retry
                        render_step["duration_ms"] = round(render_step["duration_ms"] + render_retry.generation_time_ms, 1)
                        # Refresh map detail so the GUI shows continuous sliders actually moved
                        mapped_retry = self.parametric_renderer.map_schema_to_parameters(arm2_schema)
                        active_w_r = [k for k, v in mapped_retry["blendshape_weights"].items() if v > 0]
                        map_step["detail"] = (
                            f"{arm2_schema.skin_tone.value} • {len(active_w_r)} shapes • "
                            f"age {mapped_retry.get('age_years', 0):.1f}y • aging x{mapped_retry.get('aging_boost', 1.0):.2f}"
                        )
                        ver_report_2, ver_meta_2 = _run_cancellable(
                            cancel_events,
                            ["arm2"],
                            self.verifier.verify_with_meta,
                            image_path,
                            arm2_schema,
                            model_override=active_model,
                            temperature=active_temp,
                        )
                        ver_meta["duration_ms"] += ver_meta_2["duration_ms"]
                        ver_meta["total_tokens"] += ver_meta_2["total_tokens"]
                        ver_meta["raw_text"] = ver_meta_2.get("raw_text", "")
                        ver_report = ver_report_2
                        recall = _compute_recall(arm2_schema, ver_report)
                        missing = list(ver_report.get("missing_signs") or [])
                        nudgeable_missing = [m_id for m_id in missing if m_id not in unsupported_ids]
                        skin_mismatch = _has_skin_tone_mismatch(arm2_schema, ver_report)
                        attempt_history.append(
                            {
                                "attempt": loop_idx + 2,
                                "mode": "parametric_3d_retry",
                                "model": render_retry.metadata.get("model_source"),
                                "prompt": arm2_schema.raw_input,
                                "image_file": image_path.name,
                                "image_url": _to_web_path(image_path),
                                "render_ms": round(render_retry.generation_time_ms, 1),
                                "error": render_retry.error,
                                "verification": ver_report,
                                "recall_label": recall["recall_label"],
                                "verify_raw_text": ver_meta_2.get("raw_text", ""),
                                "parametric_overrides": dict(getattr(arm2_schema, "parametric_overrides", None) or {}),
                            }
                        )
                        if (not nudgeable_missing and not skin_mismatch) or render_retry.error is not None:
                            break
                if _is_arm_cancelled(cancel_events, "arm2"):
                    raise _ArmCancelled()
                render_res = latest_render_res
                glb_path_str = render_res.metadata.get("glb_path")
                glb_path = Path(glb_path_str) if glb_path_str else None
                verify_step = {
                    "id": "verify",
                    "label": "VLM Verify",
                    "status": "done",
                    "detail": f"{recall['recall_label']} • {fixes_count} 3D nudges",
                    "duration_ms": round(ver_meta["duration_ms"], 1),
                    "tokens": int(ver_meta.get("total_tokens", 0)),
                }
                arm2_steps.append(verify_step)
                yield {"type": "step_update", "arm": "arm2", **verify_step}

                total_ms = sum(s["duration_ms"] for s in arm2_steps)
                total_tokens = sum(s["tokens"] for s in arm2_steps)
                schema_first_try = bool(parse_meta.get("schema_first_try", True)) and bool(expand_meta.get("schema_first_try", True))

                save_audit_log(
                    json_path,
                    {
                        "timestamp": datetime.now().isoformat(),
                        "run_id": run_id,
                        "arm": "arm2_parametric",
                        "arm2_engine": self.arm2_engine,
                        "input_text": arm2_schema.raw_input,
                        "schema": arm2_schema.model_dump(),
                        "agent_traces": agent_traces,
                        "render_metadata": render_res.metadata,
                        "attempt_history": attempt_history,
                        "steps": arm2_steps,
                        "latency_ms": total_ms,
                        "verification": ver_report,
                        "verify_raw_text": ver_meta.get("raw_text", ""),
                        "image_file": image_path.name,
                        "glb_file": glb_path.name if glb_path else None,
                        "status": "success" if render_res.error is None else "fallback",
                        "error": render_res.error,
                    },
                )

                arm2_data = {
                    "arm": "arm2",
                    "arm2_engine": self.arm2_engine,
                    "title": "Parametric 3D",
                    "status": "success" if render_res.error is None else "fallback",
                    "is_mock": bool(render_res.metadata.get("is_schematic")),
                    "error": render_res.error,
                    "image_url": _to_web_path(image_path),
                    "glb_url": _to_web_path(glb_path),
                    "json_url": _to_web_path(json_path),
                    "steps": arm2_steps,
                    "verification": ver_report,
                    "verify_raw_text": ver_meta.get("raw_text", ""),
                    "render_metadata": render_res.metadata,
                    "attempt_history": attempt_history,
                    "metrics": {
                        "time_s": round(total_ms / 1000.0, 2),
                        "tokens": total_tokens,
                        "schema_first_try": schema_first_try,
                        "accuracy_passed": recall["accuracy_passed"],
                        "recall_rate": recall["recall_rate"],
                        "recall_label": recall["recall_label"],
                        "fixes_before_render": fixes_count,
                        "offscreen_backend": render_res.metadata.get("offscreen_backend"),
                        "pbr_applied": render_res.metadata.get("pbr_applied"),
                        "morphs_applied": render_res.metadata.get("morphs_applied"),
                    },
                }
                with arm_results_lock:
                    arm_results["arm2"] = arm2_data
                yield {"type": "arm_complete", "arm": "arm2", "data": arm2_data}
            except _ArmCancelled:
                yield {"type": "arm_stopped", "arm": "arm2", "reason": "Stopped by user"}

        arm_runners = {"arm1": _stream_arm1, "arm2": _stream_arm2}
        if len(selected_arms) <= 1:
            for arm_key in selected_arms:
                if arm_key in arm_runners:
                    yield from arm_runners[arm_key]()
        else:
            ev_queue: "queue.Queue[tuple]" = queue.Queue()

            def _pump(arm_key: str, gen_fn: Callable[[], Generator[Dict[str, Any], None, None]]) -> None:
                try:
                    for ev in gen_fn():
                        ev_queue.put(("event", ev))
                except Exception as exc:
                    logger.exception(f"Unhandled error in {arm_key} stream")
                    ev_queue.put(("error", arm_key, exc))
                finally:
                    ev_queue.put(("done", arm_key))

            threads = [
                threading.Thread(target=_pump, args=(k, arm_runners[k]), daemon=True)
                for k in selected_arms
                if k in arm_runners
            ]
            for t in threads:
                t.start()

            remaining = len(threads)
            first_error: Optional[Exception] = None
            while remaining > 0:
                item = ev_queue.get()
                kind = item[0]
                if kind == "event":
                    yield item[1]
                elif kind == "error" and first_error is None:
                    first_error = item[2]
                elif kind == "done":
                    remaining -= 1

            for t in threads:
                t.join(timeout=1.0)
            if first_error is not None:
                raise first_error

        if not arm_results:
            yield {"type": "run_stopped", "run_id": run_id}
            return

        summary_text = self._build_comparison_summary(schema, arm_results)
        log_path = settings.logs_dir / f"{run_id}.log"
        run_record = {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(),
            "title": _make_short_title(prompt, schema),
            "prompt": prompt,
            "mode": mode,
            "arm2_engine": self.arm2_engine if "arm2" in selected_arms else None,
            "category": _classify_category(schema),
            "model": active_model,
            "temperature": active_temp,
            "schema": schema.model_dump(),
            "agent_traces": agent_traces,
            "arms": arm_results,
            "summary_text": summary_text,
            "log_url": _to_web_path(log_path),
        }
        save_run_log(log_path, run_record)
        save_run(run_record)
        yield {"type": "run_complete", "run": run_record}

    @staticmethod
    def _build_comparison_summary(schema: TraitSchema, arms: Dict[str, Any]) -> str:
        plain_names = {
            "jaundice": "jaundice",
            "pallor": "pallor",
            "cyanosis": "cyanosis",
            "flushing": "facial flushing",
            "periorbital_edema": "eye puffiness",
            "diaphoresis": "sweating",
            "glassy_eyes": "glassy eyes",
            "ptosis": "drooping eyelid",
            "facial_droop": "facial droop",
            "rhinorrhea": "runny nose",
            "epiphora": "watery eyes",
        }

        def _join_plain(items: List[str]) -> str:
            if not items:
                return ""
            if len(items) == 1:
                return items[0]
            if len(items) == 2:
                return f"{items[0]} and {items[1]}"
            return ", ".join(items[:-1]) + f", and {items[-1]}"

        def _format_sign(sign_obj) -> str:
            base = plain_names.get(sign_obj.sign, sign_obj.sign.replace("_", " "))
            lat = sign_obj.laterality.value if sign_obj.laterality else None
            if lat in ("left", "right"):
                if sign_obj.sign == "epiphora":
                    base = "watery eye"
                return f"{lat} {base}"
            return base

        def _format_cue(cue_obj) -> str:
            desc = (cue_obj.description or cue_obj.id.replace("_", " ")).strip()
            lat = cue_obj.laterality.value if cue_obj.laterality else None
            if lat in ("left", "right") and lat not in desc.lower():
                return f"{lat} {desc}"
            return desc

        cue_name_map = {c.id: _format_cue(c) for c in getattr(schema, "custom_cues", []) or []}

        def _format_sign_ids(sign_ids: List[str]) -> str:
            labels = [
                plain_names.get(s, cue_name_map.get(s, str(s).replace("_", " ")))
                for s in sign_ids
                if s
            ]
            return _join_plain(labels)

        def _format_seconds(val: float) -> str:
            rounded = round(float(val), 1)
            unit = "second" if abs(rounded - 1.0) < 0.05 else "seconds"
            return f"{rounded:.1f} {unit}"

        tracked_labels = [_format_sign(s) for s in schema.signs] + [
            _format_cue(c) for c in getattr(schema, "custom_cues", []) or []
        ]
        tracked_phrase = _join_plain(tracked_labels)

        unsupported_3d_list = []
        if "arm2" in arms:
            arm2_params = (arms["arm2"].get("render_metadata") or {}).get("parameters") or {}
            unsupported_3d_list = [
                str(c.get("description") or c.get("id", "")).strip()
                for c in (arm2_params.get("unsupported_custom_cues") or [])
                if isinstance(c, dict) and (c.get("description") or c.get("id"))
            ]
        unsupported_note = (
            f" Note that {_join_plain(unsupported_3d_list)} cannot be sculpted on the 3D head mesh yet, so only the 2D image can show it."
            if unsupported_3d_list
            else ""
        )

        if "arm1" in arms and "arm2" in arms:
            m1 = arms["arm1"]["metrics"]
            m2 = arms["arm2"]["metrics"]
            v1 = arms["arm1"].get("verification") or {}
            v2 = arms["arm2"].get("verification") or {}
            diff = abs(float(m1["time_s"]) - float(m2["time_s"]))
            faster = "the 3D model" if m2["time_s"] <= m1["time_s"] else "the 2D image"
            speed_clause = (
                "both finished in about the same time"
                if diff < 0.2
                else f"{faster} finished {_format_seconds(diff)} faster"
            )

            p1 = bool(m1.get("accuracy_passed"))
            p2 = bool(m2.get("accuracy_passed"))
            fixes = int(m1.get("fixes_before_render") or 0)
            fix_phrase = f" even after {fixes} {'retry' if fixes == 1 else 'retries'}" if fixes else ""
            missed1 = _format_sign_ids(list(v1.get("missing_signs") or []))
            missed2 = _format_sign_ids(list(v2.get("missing_signs") or []))

            if not tracked_labels:
                if p1 and p2:
                    lead = f"Both the 2D image and the 3D model rendered a clean baseline face with no extra symptoms, and {speed_clause}."
                elif p2 and not p1:
                    lead = f"The 3D model stayed clean with no extra symptoms, while the 2D image added unintended details, and {speed_clause}."
                elif p1 and not p2:
                    lead = f"The 2D image stayed clean with no extra symptoms, while the 3D model showed extra details, and {speed_clause}."
                else:
                    lead = f"Both outputs showed some unintended extra details on the baseline face, and {speed_clause}."
            elif p1 and p2:
                lead = f"Both the 2D image and the 3D model clearly showed {tracked_phrase}, and {speed_clause}."
            elif p2 and not p1:
                miss_detail = missed1 or "some symptoms"
                lead = f"The 3D model showed {tracked_phrase} accurately on the first try, while the 2D image missed {miss_detail}{fix_phrase}. Overall, {speed_clause}."
            elif p1 and not p2:
                miss_detail = missed2 or "some details"
                lead = f"The 2D image showed {tracked_phrase} accurately, while the 3D model missed {miss_detail}. Overall, {speed_clause}."
            else:
                miss_detail = missed1 or "some details"
                lead = f"Both outputs only captured part of the requested signs, and the 2D image still missed {miss_detail}{fix_phrase}. Overall, {speed_clause}."

            asym = [
                _format_sign(s)
                for s in schema.signs
                if s.laterality and s.laterality.value in ("left", "right")
            ] + [
                _format_cue(c)
                for c in getattr(schema, "custom_cues", []) or []
                if c.laterality and c.laterality.value in ("left", "right") and c.category in {"swelling", "scar", "bleeding", "bruise", "rash"}
            ]
            if asym:
                verb = "is" if len(asym) == 1 else "are"
                asym_note = (
                    f" Because {_join_plain(asym)} {verb} one-sided, the 3D model builds the placement "
                    "directly into the face geometry so the side stays consistent."
                )
            else:
                asym_note = ""
            return f"{lead}{asym_note}{unsupported_note}"

        only_key, only_arm = next(iter(arms.items()))
        m = only_arm["metrics"]
        v = only_arm.get("verification") or {}
        label = "The 2D image" if only_key == "arm1" else "The 3D model"
        elapsed = _format_seconds(m["time_s"])
        if not tracked_labels:
            if m.get("accuracy_passed"):
                return f"{label} finished in {elapsed} and rendered a clean baseline face."
            return f"{label} finished in {elapsed}, though a few unintended details appeared on the face."
        if m.get("accuracy_passed"):
            return f"{label} finished in {elapsed} and clearly showed {tracked_phrase}.{unsupported_note}"
        missed = _format_sign_ids(list(v.get("missing_signs") or []))
        if missed:
            return f"{label} finished in {elapsed}, though {missed} was missing or placed on the wrong side.{unsupported_note}"
        return f"{label} finished in {elapsed}, though some requested symptoms were missing or placed on the wrong side.{unsupported_note}"
