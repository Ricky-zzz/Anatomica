from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Sex(str, Enum):
    FEMALE = "female"
    MALE = "male"
    OTHER = "other"


class AgeGroup(str, Enum):
    INFANT = "infant"
    CHILD = "child"
    ADOLESCENT = "adolescent"
    ADULT = "adult"
    GERIATRIC = "geriatric"


class MonkSkinTone(str, Enum):
    MONK_01 = "monk_1"
    MONK_02 = "monk_2"
    MONK_03 = "monk_3"
    MONK_04 = "monk_4"
    MONK_05 = "monk_5"
    MONK_06 = "monk_6"
    MONK_07 = "monk_7"
    MONK_08 = "monk_8"
    MONK_09 = "monk_9"
    MONK_10 = "monk_10"


class Severity(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class Laterality(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"


class ClinicalSign(BaseModel):
    sign: str = Field(description="Normalized identifier of the sign, e.g. jaundice, ptosis")
    severity: Severity = Field(default=Severity.MODERATE, description="Severity grade")
    region: str = Field(description="Facial anatomical region involved, e.g. lips, sclera, eyelid")
    laterality: Optional[Laterality] = Field(
        default=None,
        description="Laterality for asymmetric signs (left, right, bilateral)"
    )


class CustomCue(BaseModel):
    id: str = Field(description="Normalized snake_case identifier, e.g. cheek_swelling, bleeding_vertical_scar")
    description: str = Field(description="Concise plain visual description of the cue")
    category: str = Field(
        default="other",
        description="Broad visual type: swelling, scar, bleeding, bruise, rash, or other",
    )
    region: str = Field(
        default="face",
        description="Facial region: cheek, under_eye, eye, forehead, nose, lips, chin, jaw, temple, neck, or face",
    )
    laterality: Optional[Laterality] = Field(
        default=None,
        description="Anatomical side if specified (left, right, bilateral)",
    )
    severity: Severity = Field(default=Severity.MODERATE, description="Severity grade")
    orientation: Optional[str] = Field(
        default=None,
        description="Optional line orientation for scars or lacerations: vertical, horizontal, diagonal",
    )


class TraitSchema(BaseModel):
    sex: Sex = Field(default=Sex.FEMALE, description="Biological sex presentation")
    age: AgeGroup = Field(default=AgeGroup.ADULT, description="Apparent age group")
    age_years: Optional[float] = Field(
        default=None,
        description="Exact numeric age in years when stated (e.g. 0.5 for 6-month-old, 78.0). Falls back to age-group defaults.",
    )
    skin_tone: MonkSkinTone = Field(default=MonkSkinTone.MONK_04, description="Monk Skin Tone Scale (1-10)")
    skin_tone_specified: bool = Field(
        default=False,
        description="True only when the user explicitly mentioned a skin tone, complexion, ethnicity cue, or Monk tier.",
    )
    signs: List[ClinicalSign] = Field(default_factory=list, description="List of present standardized clinical facial signs")
    custom_cues: List[CustomCue] = Field(
        default_factory=list,
        description="Additional visible facial cues described outside the 11 standardized signs.",
    )
    mentioned_conditions: List[str] = Field(
        default_factory=list,
        description="Diagnoses or clinical conditions mentioned in the prompt (e.g. high fever, Bell's palsy) to expand into visible signs.",
    )
    parametric_overrides: Dict[str, Any] = Field(
        default_factory=dict,
        description="Continuous Arm-2 3D sliders and VLM retry nudges (sign_gains, skin_tone_shift, aging_boost, dimorphism_boost).",
    )
    source: str = Field(default="description", description="Input type: description or disease_expanded")
    raw_input: Optional[str] = Field(default=None, description="Original raw user prompt text")
