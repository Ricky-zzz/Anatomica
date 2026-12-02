import logging
import re
import time
from typing import Any, Dict, Optional, Tuple
from config.settings import settings
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
from src.utils.llm_client import generate_json_text_with_meta

logger = logging.getLogger(__name__)


class ParserAgent:
    """Parses free-text clinical description into a structured TraitSchema."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.api_key = api_key
        self.provider = provider or settings.llm_provider
        self.model = model

    def parse(self, text: str) -> TraitSchema:
        """Parse natural language into TraitSchema."""
        schema, _ = self.parse_with_meta(text)
        return schema

    def parse_with_meta(
        self,
        text: str,
        model_override: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[TraitSchema, Dict[str, Any]]:
        """Parse text into TraitSchema and return step timing/token/validity metadata."""
        t0 = time.perf_counter()
        system_instruction = (
            "You are a clinical facial sign extractor for nursing education. "
            "Extract demographic traits and visible facial signs from the given description. "
            "Allowed sign IDs: jaundice, pallor, cyanosis, flushing, periorbital_edema, "
            "diaphoresis, glassy_eyes, ptosis, facial_droop, rhinorrhea, epiphora. "
            "Output ONLY valid JSON adhering to the following schema:\n"
            "{\n"
            '  "sex": "female" | "male" | "other",\n'
            '  "age": "infant" | "child" | "adolescent" | "adult" | "geriatric",\n'
            '  "skin_tone": "monk_1" to "monk_10",\n'
            '  "signs": [\n'
            '    {"sign": "string", "severity": "mild"|"moderate"|"severe", "region": "string", "laterality": "left"|"right"|"bilateral"|null}\n'
            "  ]\n"
            "}"
        )
        try:
            res = generate_json_text_with_meta(
                prompt=f"Patient description: {text}",
                system_instruction=system_instruction,
                provider=self.provider,
                api_key=self.api_key,
                model_override=model_override or self.model,
                temperature=temperature,
            )
            if res is None:
                logger.info("No LLM API key configured. Using fallback heuristic parser.")
                schema = self._heuristic_parse(text)
                return schema, {
                    "duration_ms": (time.perf_counter() - t0) * 1000.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "schema_first_try": True,
                    "provider": "heuristic",
                    "model": "rule-based-fallback",
                }

            data = dict(res.data)
            data["raw_input"] = text
            data["source"] = "description"
            schema = TraitSchema(**data)
            return schema, {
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
            logger.error(f"LLM parse failed ({self.provider}): {exc}. Falling back to heuristic parse.")
            schema = self._heuristic_parse(text)
            return schema, {
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "schema_first_try": False,
                "provider": "heuristic-fallback",
                "model": "rule-based-fallback",
                "error": str(exc),
            }

    def refine_with_meta(
        self,
        current_schema: TraitSchema,
        instruction: str,
        model_override: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Tuple[TraitSchema, Dict[str, Any]]:
        """Apply a conversational follow-up change to an existing TraitSchema."""
        t0 = time.perf_counter()
        system_instruction = (
            "You update an existing clinical patient TraitSchema JSON based on a follow-up edit request. "
            "Preserve unaffected traits and signs. Allowed sign IDs: jaundice, pallor, cyanosis, flushing, "
            "periorbital_edema, diaphoresis, glassy_eyes, ptosis, facial_droop, rhinorrhea, epiphora. "
            "Output ONLY the updated valid JSON matching:\n"
            '{"sex":"female|male|other","age":"infant|child|adolescent|adult|geriatric",'
            '"skin_tone":"monk_1..monk_10","signs":[{"sign":"...","severity":"mild|moderate|severe",'
            '"region":"...","laterality":"left|right|bilateral|null"}]}'
        )
        prompt = (
            f"Current schema:\n{current_schema.model_dump_json()}\n\n"
            f"Requested change: {instruction}"
        )
        try:
            res = generate_json_text_with_meta(
                prompt=prompt,
                system_instruction=system_instruction,
                provider=self.provider,
                api_key=self.api_key,
                model_override=model_override or self.model,
                temperature=temperature,
            )
            if res is not None:
                data = dict(res.data)
                data["raw_input"] = f"{current_schema.raw_input or ''} | edit: {instruction}".strip(" |")
                data["source"] = current_schema.source
                updated = TraitSchema(**data)
                return updated, {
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
            logger.warning(f"LLM refine failed ({exc}); applying heuristic merge.")

        # Deterministic offline merge fallback
        delta = self._heuristic_parse(instruction)
        lower = instruction.lower()
        merged_signs = list(current_schema.signs)
        existing_map = {s.sign: idx for idx, s in enumerate(merged_signs)}

        for s in delta.signs:
            if s.sign in existing_map:
                merged_signs[existing_map[s.sign]] = s
            else:
                merged_signs.append(s)

        if "severe" in lower and not delta.signs and merged_signs:
            merged_signs = [s.model_copy(update={"severity": Severity.SEVERE}) for s in merged_signs]
        elif "mild" in lower and not delta.signs and merged_signs:
            merged_signs = [s.model_copy(update={"severity": Severity.MILD}) for s in merged_signs]

        updated = current_schema.model_copy(
            update={
                "sex": delta.sex if any(w in lower for w in ("male", "female", "man", "woman")) else current_schema.sex,
                "age": delta.age if any(w in lower for w in ("elderly", "geriatric", "child", "adult")) else current_schema.age,
                "skin_tone": delta.skin_tone if "monk" in lower else current_schema.skin_tone,
                "signs": merged_signs,
                "raw_input": f"{current_schema.raw_input or ''} | edit: {instruction}".strip(" |"),
            }
        )
        return updated, {
            "duration_ms": (time.perf_counter() - t0) * 1000.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "schema_first_try": True,
            "provider": "heuristic",
            "model": "rule-based-fallback",
        }

    def _heuristic_parse(self, text: str) -> TraitSchema:
        """Rule-based offline fallback for rapid testing and unit tests."""
        lower = text.lower()

        def has_word(word: str) -> bool:
            return bool(re.search(rf"\b{re.escape(word)}\b", lower))

        sex = Sex.FEMALE if any(has_word(w) for w in ["female", "woman", "girl", "she", "her"]) else Sex.MALE
        age = AgeGroup.ADULT
        if any(has_word(w) for w in ["elderly", "old", "geriatric", "senior"]):
            age = AgeGroup.GERIATRIC
        elif any(has_word(w) for w in ["child", "kid", "boy", "girl", "pediatric"]):
            age = AgeGroup.CHILD

        skin_tone = MonkSkinTone(settings.default_skin_tone)
        monk_match = re.search(r"\bmonk[\s_-]?(10|[1-9])\b", lower)
        if monk_match:
            skin_tone = MonkSkinTone(f"monk_{monk_match.group(1)}")

        default_sev = Severity.SEVERE if has_word("severe") else (Severity.MILD if has_word("mild") else Severity.MODERATE)

        signs = []
        if has_word("jaundice") or has_word("yellow") or has_word("yellowish"):
            signs.append(ClinicalSign(sign="jaundice", severity=default_sev, region="sclera_skin"))
        if has_word("pallor") or has_word("pale"):
            signs.append(ClinicalSign(sign="pallor", severity=default_sev, region="lips"))
        if has_word("cyanosis") or has_word("bluish") or has_word("cyanotic"):
            signs.append(ClinicalSign(sign="cyanosis", severity=default_sev, region="lips"))
        if has_word("flush") or has_word("flushed") or has_word("erythema"):
            signs.append(ClinicalSign(sign="flushing", severity=default_sev, region="cheeks"))
        if has_word("edema") or has_word("puffy") or has_word("swelling"):
            signs.append(ClinicalSign(sign="periorbital_edema", severity=default_sev, region="periorbital"))
        if has_word("sweat") or has_word("sweating") or has_word("diaphoresis"):
            signs.append(ClinicalSign(sign="diaphoresis", severity=default_sev, region="forehead"))
        if has_word("runny") or has_word("rhinorrhea") or has_word("nasal discharge"):
            signs.append(ClinicalSign(sign="rhinorrhea", severity=Severity.MILD, region="nose"))
        if has_word("epiphora") or has_word("tearing") or has_word("watery eye") or has_word("watery eyes") or has_word("weepy"):
            lat = Laterality.LEFT if has_word("left") else (Laterality.RIGHT if has_word("right") else None)
            signs.append(ClinicalSign(sign="epiphora", severity=default_sev, region="eyes", laterality=lat))
        if has_word("glassy"):
            signs.append(ClinicalSign(sign="glassy_eyes", severity=default_sev, region="eyes"))
        if has_word("ptosis") or has_word("drooping eyelid") or has_word("eyelid droop"):
            lat = Laterality.LEFT if has_word("left") else (Laterality.RIGHT if has_word("right") else None)
            signs.append(ClinicalSign(sign="ptosis", severity=default_sev, region="eyelid", laterality=lat))
        if has_word("facial droop") or has_word("facial asymmetry") or has_word("palsy") or (
            has_word("droop") and not has_word("eyelid")
        ):
            lat = Laterality.LEFT if has_word("left") else (Laterality.RIGHT if has_word("right") else None)
            signs.append(ClinicalSign(sign="facial_droop", severity=default_sev, region="mouth", laterality=lat))

        return TraitSchema(
            sex=sex,
            age=age,
            skin_tone=skin_tone,
            signs=signs,
            source="description",
            raw_input=text,
        )
