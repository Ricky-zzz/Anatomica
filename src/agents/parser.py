import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from config.settings import settings
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    CustomCue,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
from src.utils.llm_client import generate_json_text_with_meta

logger = logging.getLogger(__name__)

STANDARD_SIGN_IDS = {
    "jaundice",
    "pallor",
    "cyanosis",
    "flushing",
    "periorbital_edema",
    "diaphoresis",
    "glassy_eyes",
    "ptosis",
    "facial_droop",
    "rhinorrhea",
    "epiphora",
}

VALID_CUE_CATEGORIES = {"swelling", "scar", "bleeding", "bruise", "rash", "other"}
VALID_CUE_REGIONS = {
    "cheek",
    "under_eye",
    "eye",
    "forehead",
    "nose",
    "lips",
    "chin",
    "jaw",
    "temple",
    "neck",
    "face",
}


def _slug_id(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return cleaned[:48] or "custom_cue"


def _infer_cue_category(text: str, explicit: Optional[str] = None) -> str:
    if explicit and str(explicit).strip().lower() in VALID_CUE_CATEGORIES:
        cat = str(explicit).strip().lower()
        low = (text or "").lower()
        if cat == "scar" and any(w in low for w in ("bleed", "blood", "ooz", "fresh cut", "lacerat", "open wound")):
            return "bleeding"
        return cat
    low = (text or "").lower()
    if any(w in low for w in ("bleed", "blood", "lacerat", "gash", "cut", "wound", "ooz")):
        return "bleeding"
    if any(w in low for w in ("scar", "stitch", "suture", "incision")):
        return "scar"
    if any(w in low for w in ("swell", "swollen", "puffy", "puffiness", "edema", "oedema", "bloated", "lump", "bump")):
        return "swelling"
    if any(w in low for w in ("bruis", "ecchym", "black eye", "hematoma", "contusion", "purplish mark")):
        return "bruise"
    if any(w in low for w in ("rash", "hive", "urticaria", "lesion", "blister", "acne", "eczema", "burn", "patch", "red spot")):
        return "rash"
    return "other"


def _infer_cue_region(text: str, explicit: Optional[str] = None) -> str:
    if explicit:
        low_exp = str(explicit).strip().lower().replace("-", "_").replace(" ", "_")
        if low_exp in VALID_CUE_REGIONS:
            return low_exp
        if "under" in low_exp and "eye" in low_exp:
            return "under_eye"
        if "cheek" in low_exp or "malar" in low_exp or "buccal" in low_exp:
            return "cheek"
        if "lip" in low_exp or "mouth" in low_exp:
            return "lips"
        if "eye" in low_exp or "lid" in low_exp or "orbital" in low_exp:
            return "eye"
        if "forehead" in low_exp or "brow" in low_exp:
            return "forehead"
        if "nose" in low_exp or "nasal" in low_exp:
            return "nose"
        if "chin" in low_exp:
            return "chin"
        if "jaw" in low_exp or "mandible" in low_exp or "parotid" in low_exp:
            return "jaw"
        if "temple" in low_exp:
            return "temple"
        if "neck" in low_exp:
            return "neck"

    low = (text or "").lower()
    if re.search(r"\b(under|below|beneath)\b.{0,18}\beyes?\b", low) or "infraorbital" in low or "under-eye" in low or "under eye" in low:
        return "under_eye"
    if any(w in low for w in ("cheek", "cheeks", "malar", "buccal")):
        return "cheek"
    if any(w in low for w in ("forehead", "brow", "eyebrow")):
        return "forehead"
    if any(w in low for w in ("lip", "lips", "mouth")):
        return "lips"
    if any(w in low for w in ("nose", "nasal", "nostril")):
        return "nose"
    if any(w in low for w in ("chin",)):
        return "chin"
    if any(w in low for w in ("jaw", "jawline", "parotid")):
        return "jaw"
    if any(w in low for w in ("temple", "temples")):
        return "temple"
    if any(w in low for w in ("neck",)):
        return "neck"
    if any(w in low for w in ("eye", "eyelid", "orbital")):
        return "eye"
    return "face"


def _infer_orientation(text: str, explicit: Optional[str] = None) -> Optional[str]:
    if explicit and str(explicit).strip().lower() in ("vertical", "horizontal", "diagonal"):
        return str(explicit).strip().lower()
    low = (text or "").lower()
    if "vertical" in low or "upright" in low:
        return "vertical"
    if "horizontal" in low or "across" in low:
        return "horizontal"
    if "diagonal" in low or "slanted" in low or "angled" in low:
        return "diagonal"
    return None


def _coerce_laterality(val: Any) -> Optional[Laterality]:
    if val is None:
        return None
    low = str(val).strip().lower()
    if low in ("left", "right", "bilateral"):
        return Laterality(low)
    return None


def _coerce_severity(val: Any) -> Severity:
    low = str(val or "moderate").strip().lower()
    if low in ("mild", "moderate", "severe"):
        return Severity(low)
    return Severity.MODERATE


def _has_explicit_skin_tone_hint(text: str) -> bool:
    """Return True if free text mentions Monk scale, complexion, skin color, or ethnicity cues."""
    low = (text or "").lower()
    if re.search(r"\bmonk[\s_-]?(10|[1-9])\b", low):
        return True
    if re.search(r"\bfitzpatrick\b", low):
        return True
    skin_patterns = [
        r"\b(very\s+)?(fair|light|light-medium|medium|medium-deep|olive|tan|tanned|golden|caramel|brown|chestnut|dark|deep|ebony|porcelain|ivory|bronze|morena|moreno|kayumanggi)\s+(skin|complexion|tone|skinned)\b",
        r"\b(fair|light|dark|deep|olive|brown|tan|ebony)[-\s]skinned\b",
        r"\b(skin\s+tone|complexion)\b",
        r"\b(african|black|caucasian|white|east\s+asian|south\s+asian|filipino|hispanic|latino|latina|middle\s+eastern|mediterranean)\b",
    ]
    return any(re.search(pat, low) for pat in skin_patterns)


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

    @staticmethod
    def _normalize_parsed_data(raw_data: Dict[str, Any], text: str, source: str = "description") -> TraitSchema:
        """Normalize LLM JSON output: keep 11 standard signs, promote extras to custom_cues, enforce skin_tone_specified."""
        data = dict(raw_data or {})

        # Handle skin_tone_specified honestly: never let an unspecified prompt invent a random Monk tier.
        raw_specified = data.get("skin_tone_specified")
        if isinstance(raw_specified, bool):
            skin_specified = raw_specified
        else:
            skin_specified = _has_explicit_skin_tone_hint(text)
        if not skin_specified:
            data["skin_tone"] = settings.default_skin_tone
        elif not data.get("skin_tone"):
            data["skin_tone"] = settings.default_skin_tone
        data["skin_tone_specified"] = skin_specified

        # Split standardized 11 signs vs non-catalog cues so nothing is silently dropped.
        clean_signs: List[Dict[str, Any]] = []
        clean_cues: List[Dict[str, Any]] = []
        seen_sign_ids = set()
        seen_cue_ids = set()

        for item in data.get("signs") or []:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("sign") or "").strip().lower()
            if not sid:
                continue
            if sid in STANDARD_SIGN_IDS:
                if sid not in seen_sign_ids:
                    seen_sign_ids.add(sid)
                    clean_signs.append(
                        {
                            "sign": sid,
                            "severity": _coerce_severity(item.get("severity")),
                            "region": str(item.get("region") or "face").strip() or "face",
                            "laterality": _coerce_laterality(item.get("laterality")),
                        }
                    )
            else:
                desc = str(item.get("description") or sid.replace("_", " ")).strip()
                region = _infer_cue_region(desc, item.get("region"))
                cat = _infer_cue_category(desc, item.get("category"))
                cue_id = _slug_id(sid)
                if cue_id not in seen_cue_ids:
                    seen_cue_ids.add(cue_id)
                    clean_cues.append(
                        {
                            "id": cue_id,
                            "description": desc,
                            "category": cat,
                            "region": region,
                            "laterality": _coerce_laterality(item.get("laterality")),
                            "severity": _coerce_severity(item.get("severity")),
                            "orientation": _infer_orientation(desc, item.get("orientation")),
                        }
                    )

        for item in data.get("custom_cues") or []:
            if not isinstance(item, dict):
                continue
            desc = str(item.get("description") or item.get("cue") or item.get("id") or "").strip()
            if not desc:
                continue
            cue_id = _slug_id(str(item.get("id") or item.get("cue") or desc))
            if cue_id in STANDARD_SIGN_IDS:
                # If the LLM accidentally placed a standard sign into custom_cues, promote it properly.
                if cue_id not in seen_sign_ids:
                    seen_sign_ids.add(cue_id)
                    clean_signs.append(
                        {
                            "sign": cue_id,
                            "severity": _coerce_severity(item.get("severity")),
                            "region": str(item.get("region") or "face").strip() or "face",
                            "laterality": _coerce_laterality(item.get("laterality")),
                        }
                    )
                continue
            if cue_id in seen_cue_ids:
                continue
            seen_cue_ids.add(cue_id)
            clean_cues.append(
                {
                    "id": cue_id,
                    "description": desc,
                    "category": _infer_cue_category(f"{cue_id} {desc}", item.get("category")),
                    "region": _infer_cue_region(f"{cue_id} {desc}", item.get("region")),
                    "laterality": _coerce_laterality(item.get("laterality")),
                    "severity": _coerce_severity(item.get("severity")),
                    "orientation": _infer_orientation(f"{cue_id} {desc}", item.get("orientation")),
                }
            )

        conditions: List[str] = []
        seen_cond = set()
        for cond in data.get("mentioned_conditions") or []:
            c = str(cond or "").strip()
            if c and c.lower() not in seen_cond:
                seen_cond.add(c.lower())
                conditions.append(c)

        data["signs"] = clean_signs
        data["custom_cues"] = clean_cues
        data["mentioned_conditions"] = conditions
        data["raw_input"] = text
        data["source"] = source
        return TraitSchema(**data)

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
            "Extract demographic traits, standardized clinical signs, any extra visible facial cues, and any named conditions from the description.\n"
            "Rules:\n"
            "1. Standardized `signs` MUST ONLY use these 11 IDs: jaundice, pallor, cyanosis, flushing, periorbital_edema, "
            "diaphoresis, glassy_eyes, ptosis, facial_droop, rhinorrhea, epiphora.\n"
            "2. NEVER drop visible facial cues that are outside those 11 (for example: swollen/puffy cheeks, swollen lips/jaw, "
            "scars, bleeding, cuts/lacerations, bruises, rashes, lesions, bandages). Put ALL such visible cues into `custom_cues`. "
            "Note: `periorbital_edema` is ONLY puffiness around the eyes; swollen/puffy cheeks belong in `custom_cues` with category `swelling` and region `cheek`.\n"
            "3. If the description mentions a disease, syndrome, or systemic condition (for example: high fever, Bell's palsy, stroke, "
            "hepatitis, dengue, mumps, anemia, allergic reaction), include it in `mentioned_conditions` EVEN IF explicit facial signs are also present.\n"
            "4. Skin tone: set `skin_tone_specified` to true ONLY if the user explicitly mentions a Monk tier, skin tone, complexion, "
            "or ethnicity cue. If NOT mentioned, set `skin_tone_specified` to false and `skin_tone` to `"
            f"{settings.default_skin_tone}` (do not guess a random Monk tier).\n"
            "5. Age groups: infant (0-2y: baby, newborn, neonate, toddler), child (3-11y), "
            "adolescent (12-18y: teen, teenager, youth), adult (19-64y), geriatric (65+y: elderly, senior). "
            "When an exact age is stated (e.g. '78-year-old', '6-month-old', '15yo', '10 months old'), also output `age_years` as a float in years (months/12).\n"
            "6. Pay careful attention to each cue's own anatomical laterality (`left`, `right`, `bilateral`, or null). "
            "Do not bleed laterality from one symptom onto another.\n"
            "Output ONLY valid JSON adhering to this schema:\n"
            "{\n"
            '  "sex": "female" | "male" | "other",\n'
            '  "age": "infant" | "child" | "adolescent" | "adult" | "geriatric",\n'
            '  "age_years": number | null,\n'
            '  "skin_tone": "monk_1" to "monk_10",\n'
            '  "skin_tone_specified": true | false,\n'
            '  "signs": [\n'
            '    {"sign": "string", "severity": "mild"|"moderate"|"severe", "region": "string", "laterality": "left"|"right"|"bilateral"|null}\n'
            "  ],\n"
            '  "custom_cues": [\n'
            '    {"id": "snake_case_id", "description": "short plain description", "category": "swelling"|"scar"|"bleeding"|"bruise"|"rash"|"other", '
            '"region": "cheek"|"under_eye"|"eye"|"forehead"|"nose"|"lips"|"chin"|"jaw"|"temple"|"neck"|"face", '
            '"laterality": "left"|"right"|"bilateral"|null, "severity": "mild"|"moderate"|"severe", "orientation": "vertical"|"horizontal"|"diagonal"|null}\n'
            "  ],\n"
            '  "mentioned_conditions": ["condition name"]\n'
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

            schema = self._normalize_parsed_data(dict(res.data), text, source="description")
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
            "Preserve unaffected traits, signs, and custom_cues. "
            "Standardized `signs` MUST ONLY use: jaundice, pallor, cyanosis, flushing, "
            "periorbital_edema, diaphoresis, glassy_eyes, ptosis, facial_droop, rhinorrhea, epiphora. "
            "Put any visible facial cue outside those 11 (e.g. swollen cheek, scar, bleeding, bruise, rash) into `custom_cues`. "
            "Put any newly mentioned diagnosis/condition (e.g. high fever) into `mentioned_conditions`. "
            "Preserve `skin_tone_specified` unless the user explicitly changes skin tone (then set `skin_tone_specified` to true). "
            "Age groups: infant (0-2y), child (3-11y), adolescent (12-18y: teen/teenager), adult (19-64y), geriatric (65+y). "
            "If the edit states an exact age, also set `age_years` (float years, months/12). "
            "Output ONLY the updated valid JSON matching:\n"
            '{"sex":"female|male|other","age":"infant|child|adolescent|adult|geriatric","age_years":number|null,'
            '"skin_tone":"monk_1..monk_10","skin_tone_specified":true|false,'
            '"signs":[{"sign":"...","severity":"mild|moderate|severe","region":"...","laterality":"left|right|bilateral|null"}],'
            '"custom_cues":[{"id":"...","description":"...","category":"swelling|scar|bleeding|bruise|rash|other",'
            '"region":"cheek|under_eye|eye|forehead|nose|lips|chin|jaw|temple|neck|face","laterality":"left|right|bilateral|null",'
            '"severity":"mild|moderate|severe","orientation":"vertical|horizontal|diagonal"|null}],'
            '"mentioned_conditions":["..."]}'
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
                if "skin_tone_specified" not in data:
                    data["skin_tone_specified"] = (
                        True if _has_explicit_skin_tone_hint(instruction) else current_schema.skin_tone_specified
                    )
                combined_raw = f"{current_schema.raw_input or ''} | edit: {instruction}".strip(" |")
                updated = self._normalize_parsed_data(data, combined_raw, source=current_schema.source)
                if not updated.skin_tone_specified and current_schema.skin_tone_specified:
                    updated = updated.model_copy(
                        update={"skin_tone": current_schema.skin_tone, "skin_tone_specified": True}
                    )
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

        merged_cues = list(current_schema.custom_cues)
        existing_cues = {c.id: idx for idx, c in enumerate(merged_cues)}
        for c in delta.custom_cues:
            if c.id in existing_cues:
                merged_cues[existing_cues[c.id]] = c
            else:
                merged_cues.append(c)

        merged_conditions = list(current_schema.mentioned_conditions)
        for cond in delta.mentioned_conditions:
            if cond.lower() not in {x.lower() for x in merged_conditions}:
                merged_conditions.append(cond)

        if "severe" in lower and not delta.signs and not delta.custom_cues and merged_signs:
            merged_signs = [s.model_copy(update={"severity": Severity.SEVERE}) for s in merged_signs]
        elif "mild" in lower and not delta.signs and not delta.custom_cues and merged_signs:
            merged_signs = [s.model_copy(update={"severity": Severity.MILD}) for s in merged_signs]

        skin_changed = delta.skin_tone_specified
        updated = current_schema.model_copy(
            update={
                "sex": delta.sex if any(w in lower for w in ("male", "female", "man", "woman", "boy", "girl")) else current_schema.sex,
                "age": delta.age if (
                    delta.age_years is not None
                    or any(w in lower for w in (
                        "infant", "baby", "newborn", "toddler", "child", "kid", "boy", "girl",
                        "adolescent", "teen", "youth", "adult", "elderly", "geriatric",
                        "senior", "old", "year", "month",
                    ))
                ) else current_schema.age,
                "age_years": delta.age_years if delta.age_years is not None else current_schema.age_years,
                "skin_tone": delta.skin_tone if skin_changed else current_schema.skin_tone,
                "skin_tone_specified": True if skin_changed else current_schema.skin_tone_specified,
                "signs": merged_signs,
                "custom_cues": merged_cues,
                "mentioned_conditions": merged_conditions,
                "parametric_overrides": dict(current_schema.parametric_overrides or {}),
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

    @staticmethod
    def _extract_age_years(text: str) -> Optional[float]:
        """Extract an exact numeric age in years (months/12) from free text."""
        lower = text.lower()
        # Months first (e.g. "6-month-old", "10 months old", "8mo")
        m_month = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*months?(?:\s*-?\s*old)?\b", lower)
        if m_month:
            try:
                return round(float(m_month.group(1)) / 12.0, 3)
            except ValueError:
                pass
        m_mo = re.search(r"(\d+(?:\.\d+)?)\s*mo\b", lower)
        if m_mo and "month" not in lower:
            # Ambiguous "mo" — only trust when paired with old/baby/infant context
            if any(w in lower for w in ("old", "baby", "infant", "newborn", "neonate")):
                try:
                    return round(float(m_mo.group(1)) / 12.0, 3)
                except ValueError:
                    pass
        # Years (e.g. "78-year-old", "78 yo", "78 y/o", "15yo", "7 years old")
        m_year = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:-?\s*year[-\s]*old|y\.?o\.?|yold|years?\s*old|\byears?\b|\byo\b|\byr\b)",
            lower,
        )
        if m_year:
            try:
                return float(m_year.group(1))
            except ValueError:
                pass
        # Bare "15yo" without space
        m_yo = re.search(r"\b(\d{1,3})\s*yo\b", lower)
        if m_yo:
            try:
                return float(m_yo.group(1))
            except ValueError:
                pass
        if any(w in lower for w in ("newborn", "neonate")):
            return 0.1
        return None

    @staticmethod
    def _age_group_from_years(age_years: float) -> AgeGroup:
        if age_years < 2.0:
            return AgeGroup.INFANT
        if age_years < 12.0:
            return AgeGroup.CHILD
        if age_years < 19.0:
            return AgeGroup.ADOLESCENT
        if age_years < 65.0:
            return AgeGroup.ADULT
        return AgeGroup.GERIATRIC

    @staticmethod
    def _clause_laterality(clause: str) -> Optional[Laterality]:
        low = clause.lower()
        has_l = bool(re.search(r"\bleft\b", low))
        has_r = bool(re.search(r"\bright\b", low))
        if re.search(r"\b(bilateral|both)\b", low) or (has_l and has_r):
            return Laterality.BILATERAL
        if has_l:
            return Laterality.LEFT
        if has_r:
            return Laterality.RIGHT
        return None

    def _heuristic_parse(self, text: str) -> TraitSchema:
        """Rule-based offline fallback for rapid testing and unit tests."""
        lower = text.lower()

        def has_word(word: str) -> bool:
            return bool(re.search(rf"\b{re.escape(word)}\b", lower))

        sex = Sex.FEMALE if any(has_word(w) for w in ["female", "woman", "girl", "she", "her"]) else Sex.MALE
        if has_word("male") or has_word("man") or has_word("boy") or has_word("his") or has_word("he"):
            # Explicit male tokens win unless a female token is clearly the subject
            if not any(has_word(w) for w in ["female", "woman", "she", "her"]):
                sex = Sex.MALE

        age_years = self._extract_age_years(text)
        if age_years is not None:
            age = self._age_group_from_years(age_years)
        elif any(has_word(w) for w in ["infant", "baby", "babies", "newborn", "neonate", "neonatal", "toddler"]):
            age = AgeGroup.INFANT
        elif any(has_word(w) for w in ["adolescent", "teen", "teens", "teenager", "teenagers", "youth"]):
            age = AgeGroup.ADOLESCENT
        elif any(has_word(w) for w in ["elderly", "geriatric", "senior", "seniors", "aged"]):
            age = AgeGroup.GERIATRIC
        elif has_word("old") and not re.search(r"\d+\s*-?\s*(year|month|mo|yo|y\.?o)", lower):
            # Bare "old" (e.g. "old man") implies geriatric; numeric ages handled above
            age = AgeGroup.GERIATRIC
        elif any(has_word(w) for w in ["child", "children", "kid", "kids", "boy", "girl", "pediatric", "paediatric", "schoolgirl", "schoolboy"]):
            age = AgeGroup.CHILD
        else:
            age = AgeGroup.ADULT

        skin_tone = MonkSkinTone(settings.default_skin_tone)
        skin_tone_specified = False
        monk_match = re.search(r"\bmonk[\s_-]?(10|[1-9])\b", lower)
        if monk_match:
            skin_tone = MonkSkinTone(f"monk_{monk_match.group(1)}")
            skin_tone_specified = True
        elif _has_explicit_skin_tone_hint(text):
            skin_tone_specified = True
            if any(w in lower for w in ("porcelain", "very fair")):
                skin_tone = MonkSkinTone.MONK_01
            elif any(w in lower for w in ("fair", "light skin", "light-skinned")):
                skin_tone = MonkSkinTone.MONK_02
            elif any(w in lower for w in ("olive", "tan", "golden")):
                skin_tone = MonkSkinTone.MONK_04
            elif any(w in lower for w in ("medium brown", "caramel", "morena", "moreno", "kayumanggi")):
                skin_tone = MonkSkinTone.MONK_06
            elif any(w in lower for w in ("dark brown", "deep brown", "dark skin", "dark-skinned")):
                skin_tone = MonkSkinTone.MONK_08
            elif any(w in lower for w in ("ebony", "very dark")):
                skin_tone = MonkSkinTone.MONK_10

        default_sev = Severity.SEVERE if has_word("severe") else (Severity.MILD if has_word("mild") else Severity.MODERATE)

        clauses = [c.strip() for c in re.split(r"[,;]+|\band\b|\bwith\b", lower) if c.strip()]

        def clause_for(keywords: Tuple[str, ...]) -> Optional[str]:
            for cl in clauses:
                if any(re.search(rf"\b{re.escape(k)}\b", cl) for k in keywords):
                    return cl
            return None

        signs: List[ClinicalSign] = []
        custom_cues: List[CustomCue] = []
        mentioned_conditions: List[str] = []

        # Detect named clinical conditions even when explicit cues are also present
        condition_patterns = [
            (r"\bhigh\s+fever\b", "high fever"),
            (r"\bfever\b", "fever"),
            (r"\bdengue\b", "dengue"),
            (r"\binfluenza\b|\bflu\b", "influenza"),
            (r"\bhepatitis\b", "hepatitis"),
            (r"\bbell'?s?\s+palsy\b", "Bell's palsy"),
            (r"\bstroke\b", "stroke"),
            (r"\bmumps\b", "mumps"),
            (r"\banemia\b|\banaemia\b", "anemia"),
        ]
        for pat, label in condition_patterns:
            if re.search(pat, lower):
                if label == "fever" and "high fever" in mentioned_conditions:
                    continue
                if label not in mentioned_conditions:
                    mentioned_conditions.append(label)

        if has_word("jaundice") or has_word("yellow") or has_word("yellowish"):
            signs.append(ClinicalSign(sign="jaundice", severity=default_sev, region="sclera_skin"))
        if has_word("pallor") or has_word("pale"):
            signs.append(ClinicalSign(sign="pallor", severity=default_sev, region="lips"))
        if has_word("cyanosis") or has_word("bluish") or has_word("cyanotic"):
            signs.append(ClinicalSign(sign="cyanosis", severity=default_sev, region="lips"))
        if has_word("flush") or has_word("flushed") or has_word("erythema"):
            signs.append(ClinicalSign(sign="flushing", severity=default_sev, region="cheeks"))

        # Periorbital edema is strictly eye/eyelid puffiness; cheek/lip/jaw swelling goes to custom_cues
        if (
            "periorbital" in lower
            or re.search(r"\b(puffy|swollen|swelling|edema)\b.{0,18}\b(eye|eyes|eyelid|eyelids)\b", lower)
            or re.search(r"\b(eye|eyes|eyelid|eyelids)\b.{0,18}\b(puffy|swollen|swelling|edema)\b", lower)
        ):
            signs.append(ClinicalSign(sign="periorbital_edema", severity=default_sev, region="periorbital"))

        if has_word("sweat") or has_word("sweating") or has_word("diaphoresis"):
            signs.append(ClinicalSign(sign="diaphoresis", severity=default_sev, region="forehead"))
        if has_word("runny") or has_word("rhinorrhea") or "nasal discharge" in lower:
            signs.append(ClinicalSign(sign="rhinorrhea", severity=Severity.MILD, region="nose"))

        epi_clause = clause_for(("epiphora", "tearing", "teary", "watery", "weepy"))
        if epi_clause is not None and any(w in epi_clause for w in ("epiphora", "tearing", "teary", "watery", "weepy")):
            lat = self._clause_laterality(epi_clause)
            if lat is None and "eyes" in epi_clause:
                lat = Laterality.BILATERAL
            signs.append(ClinicalSign(sign="epiphora", severity=default_sev, region="eyes", laterality=lat))

        if has_word("glassy"):
            signs.append(ClinicalSign(sign="glassy_eyes", severity=default_sev, region="eyes"))

        ptosis_clause = clause_for(("ptosis", "eyelid"))
        if has_word("ptosis") or "drooping eyelid" in lower or "eyelid droop" in lower:
            lat = self._clause_laterality(ptosis_clause or lower)
            signs.append(ClinicalSign(sign="ptosis", severity=default_sev, region="eyelid", laterality=lat))

        droop_clause = clause_for(("droop", "asymmetry", "palsy"))
        if "facial droop" in lower or "facial asymmetry" in lower or (has_word("droop") and not has_word("eyelid")):
            lat = self._clause_laterality(droop_clause or lower)
            signs.append(ClinicalSign(sign="facial_droop", severity=default_sev, region="mouth", laterality=lat))

        # Extract custom visible cues outside the 11 standardized signs per clause
        seen_cues = set()
        for cl in clauses:
            # Localized swelling (cheek, lip, jaw, forehead, chin, face — excluding eye-only periorbital_edema)
            if re.search(r"\b(swollen|swelling|puffy|puffiness|bloated|edema)\b", cl) and not re.search(
                r"\b(periorbital|eyelid|eyelids)\b", cl
            ):
                reg = _infer_cue_region(cl)
                if reg != "eye":
                    lat = self._clause_laterality(cl)
                    cid = _slug_id(f"{reg}_swelling")
                    if cid not in seen_cues:
                        seen_cues.add(cid)
                        custom_cues.append(
                            CustomCue(
                                id=cid,
                                description=cl.strip(),
                                category="swelling",
                                region=reg,
                                laterality=lat,
                                severity=default_sev,
                            )
                        )

            # Scars / bleeding / cuts / lacerations
            if re.search(r"\b(scar|bleeding|bleed|blood|laceration|gash|cut|wound|stitches|sutures)\b", cl):
                cat = _infer_cue_category(cl)
                reg = _infer_cue_region(cl)
                lat = self._clause_laterality(cl)
                ori = _infer_orientation(cl)
                prefix = "bleeding_" if cat == "bleeding" else ""
                core = "scar" if "scar" in cl else ("laceration" if "laceration" in cl else ("cut" if "cut" in cl else "wound"))
                cid = _slug_id(f"{prefix}{ori + '_' if ori else ''}{core}")
                if cid not in seen_cues:
                    seen_cues.add(cid)
                    custom_cues.append(
                        CustomCue(
                            id=cid,
                            description=cl.strip(),
                            category=cat,
                            region=reg,
                            laterality=lat,
                            severity=default_sev,
                            orientation=ori,
                        )
                    )

            # Bruises / black eye
            if re.search(r"\b(bruise|bruised|bruising|black eye|ecchymosis|hematoma)\b", cl):
                reg = "under_eye" if "black eye" in cl else _infer_cue_region(cl)
                lat = self._clause_laterality(cl)
                cid = _slug_id(f"{reg}_bruise")
                if cid not in seen_cues:
                    seen_cues.add(cid)
                    custom_cues.append(
                        CustomCue(
                            id=cid,
                            description=cl.strip(),
                            category="bruise",
                            region=reg,
                            laterality=lat,
                            severity=default_sev,
                        )
                    )

            # Rashes / lesions / burns
            if re.search(r"\b(rash|hives|lesion|blister|eczema|burn)\b", cl):
                reg = _infer_cue_region(cl)
                lat = self._clause_laterality(cl)
                cid = _slug_id(f"{reg}_rash")
                if cid not in seen_cues:
                    seen_cues.add(cid)
                    custom_cues.append(
                        CustomCue(
                            id=cid,
                            description=cl.strip(),
                            category="rash",
                            region=reg,
                            laterality=lat,
                            severity=default_sev,
                        )
                    )

        return TraitSchema(
            sex=sex,
            age=age,
            age_years=age_years,
            skin_tone=skin_tone,
            skin_tone_specified=skin_tone_specified,
            signs=signs,
            custom_cues=custom_cues,
            mentioned_conditions=mentioned_conditions,
            source="description",
            raw_input=text,
        )
