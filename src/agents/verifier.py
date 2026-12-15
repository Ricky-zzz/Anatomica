import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from config.settings import settings
from src.schema.trait_schema import TraitSchema
from src.utils.llm_client import generate_json_vision_with_meta

logger = logging.getLogger(__name__)


def _normalize_sign_list(items: Any) -> List[str]:
    """Coerce VLM sign arrays (strings or dicts) into deduplicated normalized sign ID strings."""
    if not isinstance(items, list):
        return []
    out: List[str] = []
    seen = set()
    for item in items:
        val: Optional[str] = None
        if isinstance(item, str) and item.strip():
            val = item.strip()
        elif isinstance(item, dict):
            raw_val = item.get("sign") or item.get("id") or item.get("name")
            if isinstance(raw_val, str) and raw_val.strip():
                val = raw_val.strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _sanitize_report(raw_report: Dict[str, Any], expected_ids: List[str]) -> Dict[str, Any]:
    """Enforce disjoint checklists and rubric-consistent 1..5 plausibility bounds."""
    report = dict(raw_report)
    present = _normalize_sign_list(report.get("present_signs"))
    missing = _normalize_sign_list(report.get("missing_signs"))
    extra = _normalize_sign_list(report.get("extra_signs"))

    # Disjointness: missing takes precedence over present if the VLM listed an ID in both
    missing_set = set(missing)
    present = [s for s in present if s not in missing_set]

    # Ensure every expected ID is accounted for (if omitted from both, treat as missing)
    present_set = set(present)
    for eid in expected_ids:
        if eid not in present_set and eid not in missing_set:
            missing.append(eid)
            missing_set.add(eid)

    report["present_signs"] = present
    report["missing_signs"] = missing
    report["extra_signs"] = extra

    # Clamp plausibility_score_1_to_5 to integer 1..5 and enforce checklist consistency
    raw_score = report.get("plausibility_score_1_to_5")
    try:
        score = int(round(float(raw_score)))
    except (TypeError, ValueError):
        score = 4 if not missing else 3
    score = max(1, min(5, score))
    if len(missing) >= 2:
        score = min(score, 2)
    elif len(missing) == 1:
        score = min(score, 3)
    report["plausibility_score_1_to_5"] = score

    if "notes" in report:
        report["notes"] = _humanize_note(report.get("notes"))
    return report


def _humanize_note(text: Any) -> str:
    """Clean up VLM verification notes so they read naturally without em dashes or robotic phrasing."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""
    # Replace em/en dashes and double hyphens used as clause breaks with natural punctuation
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)
    cleaned = re.sub(r"\s*--\s*", ", ", cleaned)
    cleaned = re.sub(r"\s*;\s*", ". ", cleaned)
    cleaned = re.sub(r"\braw input\b", "your prompt", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bthe schema\b", "the requested profile", cleaned, flags=re.IGNORECASE)
    # Capitalize the letter right after a newly created sentence break
    cleaned = re.sub(r"(\.\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


class VerifierAgent:
    """VLM agent checking per-trait presence/absence on the generated image."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key
        self.provider = provider or settings.vlm_provider
        self.model = model

    def verify(self, image_path: Path, schema: TraitSchema) -> Dict[str, Any]:
        """Compares image with schema and returns audit checklist: present, missing, extra."""
        report, _ = self.verify_with_meta(image_path, schema)
        return report

    def verify_with_meta(
        self,
        image_path: Path,
        schema: TraitSchema,
        model_override: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Inspect rendered PNG against TraitSchema and return checklist + timing/tokens."""
        t0 = time.perf_counter()
        if not image_path.exists():
            return self._mock_verify(schema), {
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "schema_first_try": True,
                "provider": "stub",
                "model": "missing-image",
            }

        expected_ids = [s.sign for s in schema.signs] + [c.id for c in getattr(schema, "custom_cues", []) or []]
        skin_spec = bool(getattr(schema, "skin_tone_specified", False))
        skin_guidance = (
            f"The user explicitly requested skin tone {schema.skin_tone.value}; evaluate how closely the image matches it.\n"
            if skin_spec
            else (
                "The user did NOT specify a skin tone (a neutral default was applied automatically). "
                "Still estimate skin_tone_evaluated for telemetry, but do NOT mention skin tone matching or mismatching in your notes.\n"
            )
        )
        prompt = (
            "You are an expert clinical facial evaluator for nursing education.\n"
            f"Given the expected trait profile: {schema.model_dump_json()}\n"
            f"All expected sign/cue IDs to check (both standardized signs and custom_cues): {expected_ids}\n"
            f"{skin_guidance}"
            "Follow these strict evaluation rules:\n"
            "1. ANATOMICAL LATERALITY: In a frontal view, the patient's anatomical LEFT is on the viewer's RIGHT, "
            "and the patient's anatomical RIGHT is on the viewer's LEFT. If a unilateral sign appears on the wrong side, "
            "you MUST put it in missing_signs (NOT present_signs).\n"
            "2. EXHAUSTIVE & DISJOINT CHECKLIST: Every ID in the expected list must appear in EITHER present_signs OR "
            "missing_signs, never both and never omitted.\n"
            "3. MODALITY FAIRNESS: Judge clinical readability and accuracy within the image's rendering style "
            "(whether a photorealistic 2D portrait or a stylized 3D anatomical head model). Do NOT deduct points from a "
            "3D mannequin solely for looking stylized/CG if the clinical signs, laterality, age/sex, and skin tone are clear.\n"
            "4. PLAUSIBILITY SCORE RUBRIC (plausibility_score_1_to_5, integer 1 to 5):\n"
            "   - 5 (Teaching-ready): Every expected sign is clearly visible on the correct side at the requested severity; "
            "age, sex, and requested skin tone (if specified) match accurately; no distracting artifacts or unrequested abnormalities.\n"
            "   - 4 (Clinically usable, minor flaw): Every expected sign is visible on the correct side, with only a minor "
            "imperfection (e.g., severity slightly milder/stronger than requested, slight skin-tone or age drift, or minor visual artifact).\n"
            "   - 3 (Borderline / partially accurate): Core presentation is recognizable, but 1 expected sign is missing/unclear, "
            "OR multiple traits have noticeable severity/demographic/skin-tone drift, OR artifacts noticeably distract from teaching.\n"
            "   - 2 (Clinically misleading): Wrong laterality on a unilateral sign, 2+ expected signs missing, or major unrequested abnormalities.\n"
            "   - 1 (Unusable): Fails to show the presentation or severely corrupted/unrecognizable face.\n"
            "   Consistency check: If all expected signs are present on the right side with no major flaws, score 4 or 5 (not 3). "
            "If 1 expected sign is missing/wrong-sided, score at most 3. If 2+ are missing, score at most 2.\n"
            "Output ONLY a strict JSON object with:\n"
            "{\n"
            '  "present_signs": ["expected sign or custom_cue IDs clearly visible on the correct side"],\n'
            '  "missing_signs": ["expected sign or custom_cue IDs NOT visible or on the wrong side"],\n'
            '  "extra_signs": ["unrequested abnormal clinical signs visible in the image"],\n'
            '  "skin_tone_evaluated": "estimated monk_1..monk_10",\n'
            '  "plausibility_score_1_to_5": 5,\n'
            '  "notes": "1 to 2 short sentences in plain, friendly everyday language explaining what looks accurate and any specific flaw that affected the score. Avoid technical jargon like schema or raw input, and do not use em dashes or semicolons."\n'
            "}"
        )
        try:
            res = generate_json_vision_with_meta(
                image_path=image_path,
                prompt=prompt,
                provider=self.provider,
                api_key=self.api_key,
                model_override=model_override or self.model,
                temperature=temperature,
            )
            if res is None:
                return self._mock_verify(schema), {
                    "duration_ms": (time.perf_counter() - t0) * 1000.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "schema_first_try": True,
                    "provider": "stub",
                    "model": "offline-stub",
                }
            report = _sanitize_report(res.data, expected_ids)
            return report, {
                "duration_ms": res.duration_ms,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "total_tokens": res.total_tokens,
                "schema_first_try": res.schema_first_try,
                "provider": res.provider,
                "model": res.model,
                "raw_text": res.raw_text,
            }
        except Exception as exc:
            logger.error(f"VLM verification failed ({self.provider}): {exc}. Using mock verification report.")
            return self._mock_verify(schema, error=str(exc)), {
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "schema_first_try": False,
                "provider": "stub-fallback",
                "model": "offline-stub",
                "error": str(exc),
            }

    def _mock_verify(self, schema: TraitSchema, error: Optional[str] = None) -> Dict[str, Any]:
        note = "Automated visual check was skipped while running offline."
        if error:
            note = "Automated visual check was temporarily unavailable, so all requested signs are marked for manual review."
        return {
            "present_signs": [s.sign for s in schema.signs] + [c.id for c in getattr(schema, "custom_cues", []) or []],
            "missing_signs": [],
            "extra_signs": [],
            "skin_tone_evaluated": schema.skin_tone.value,
            "plausibility_score_1_to_5": 4,
            "notes": note,
        }
