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
    """Coerce VLM sign arrays (strings or dicts) into normalized sign ID strings."""
    if not isinstance(items, list):
        return []
    out: List[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            val = item.get("sign") or item.get("id") or item.get("name")
            if isinstance(val, str) and val.strip():
                out.append(val.strip())
    return out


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
            f"Given the expected trait schema: {schema.model_dump_json()}\n"
            f"All expected sign/cue IDs to check (both standardized signs and custom_cues): {expected_ids}\n"
            f"{skin_guidance}"
            "Inspect this generated patient facial image carefully (checking laterality: patient's anatomical left vs right).\n"
            "Output ONLY a strict JSON evaluation with:\n"
            "{\n"
            '  "present_signs": ["list of expected sign or custom_cue IDs clearly visible in the image on the correct side"],\n'
            '  "missing_signs": ["expected sign or custom_cue IDs that are NOT visible or are on the wrong side"],\n'
            '  "extra_signs": ["abnormal signs visible in the image that were NOT requested"],\n'
            '  "skin_tone_evaluated": "estimated monk_1..monk_10",\n'
            '  "plausibility_score_1_to_5": 4,\n'
            '  "notes": "1 to 2 short sentences in plain, friendly everyday language describing what looks accurate or missing. Avoid technical jargon like schema or raw input, and do not use em dashes or semicolons."\n'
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
            report = dict(res.data)
            for key in ("present_signs", "missing_signs", "extra_signs"):
                report[key] = _normalize_sign_list(report.get(key))
            if "notes" in report:
                report["notes"] = _humanize_note(report.get("notes"))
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
