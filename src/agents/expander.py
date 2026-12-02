import logging
import time
from typing import Any, Dict, List, Optional, Tuple
from config.settings import settings
from src.schema.trait_schema import ClinicalSign, Severity
from src.utils.llm_client import generate_json_text_with_meta

logger = logging.getLogger(__name__)


class ExpanderAgent:
    """Proposes visible facial signs from disease/condition names (instructor-in-the-loop)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key
        self.provider = provider or settings.llm_provider
        self.model = model

    def expand(self, disease_term: str) -> List[ClinicalSign]:
        """Returns proposed clinical signs that typically manifest visibly on the face."""
        signs, _ = self.expand_with_meta(disease_term)
        return signs

    def expand_with_meta(
        self,
        disease_term: str,
        model_override: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[List[ClinicalSign], Dict[str, Any]]:
        """Propose visible facial signs from disease/condition names with step telemetry."""
        t0 = time.perf_counter()
        prompt = (
            f"Given the clinical diagnosis or condition '{disease_term}', propose ONLY the typical VISIBLE signs "
            "that appear on a patient's face. "
            "Use allowed sign IDs where possible: jaundice, pallor, cyanosis, flushing, periorbital_edema, "
            "diaphoresis, glassy_eyes, ptosis, facial_droop, rhinorrhea, epiphora. "
            "Output ONLY a valid JSON list of objects with keys: "
            "'sign', 'severity' (mild/moderate/severe), 'region', 'laterality' (optional)."
        )
        try:
            res = generate_json_text_with_meta(
                prompt=prompt,
                provider=self.provider,
                api_key=self.api_key,
                model_override=model_override or self.model,
                temperature=temperature,
            )
            if res is None:
                signs = self._heuristic_expand(disease_term)
                return signs, {
                    "duration_ms": (time.perf_counter() - t0) * 1000.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "schema_first_try": True,
                    "provider": "heuristic",
                    "model": "rule-based-fallback",
                }
            items = res.data
            if isinstance(items, dict) and "signs" in items:
                items = items["signs"]
            signs = [ClinicalSign(**item) for item in items]
            return signs, {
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
            logger.error(f"LLM expand failed ({self.provider}): {exc}. Using fallback expansion.")
            signs = self._heuristic_expand(disease_term)
            return signs, {
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "schema_first_try": False,
                "provider": "heuristic-fallback",
                "model": "rule-based-fallback",
                "error": str(exc),
            }

    def _heuristic_expand(self, disease_term: str) -> List[ClinicalSign]:
        lower = disease_term.lower()
        if "fever" in lower or "dengue" in lower or "influenza" in lower:
            return [
                ClinicalSign(sign="flushing", severity=Severity.MODERATE, region="cheeks"),
                ClinicalSign(sign="diaphoresis", severity=Severity.MILD, region="forehead"),
                ClinicalSign(sign="glassy_eyes", severity=Severity.MILD, region="eyes"),
            ]
        if "jaundice" in lower or "hepatitis" in lower or "liver" in lower:
            return [
                ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera_skin"),
            ]
        if "stroke" in lower or "palsy" in lower:
            return [
                ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="mouth"),
            ]
        return [
            ClinicalSign(sign="pallor", severity=Severity.MILD, region="skin"),
        ]
