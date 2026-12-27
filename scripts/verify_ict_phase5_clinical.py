"""Verify Plan 2 Phase 5: All 11 Clinical Signs, Realistic Wet Secretions & 5 Custom Cues on ICT-FaceKit.

Generates under results/grids/:
  - ict_phase5_teen_teary_runny.png  (mild / moderate / severe + eyes & nose/philtrum close-ups)
  - ict_phase5_all_11_signs.png      (baseline + all 11 standardized signs incl. unilateral CN VII smile)
  - ict_phase5_custom_cues.png       (all 5 custom_cues categories with L/R laterality checks)

Usage:
    .venv\\Scripts\\python.exe scripts/verify_ict_phase5_clinical.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.ict import export_ict_character_preview_glb, load_ict_model
from src.renderers.web_capture import capture_glb_png, shutdown_web_capture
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

GRIDS_DIR = BASE_DIR / "results" / "grids"


def _stamp_label(im: Image.Image, lines: List[str]) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    max_len = max((len(s) for s in lines), default=10)
    box_w = min(out.width - 12, max(160, max_len * 7 + 20))
    box_h = 12 + 16 * len(lines)
    draw.rectangle([8, 8, 8 + box_w, 8 + box_h], fill=(24, 24, 27))
    for i, s in enumerate(lines):
        draw.text((14, 13 + i * 16), s, fill=(250, 250, 250))
    return out


def _compose_grid(tiles: List[Image.Image], cols: int, rows: int, tile_w: int, tile_h: int) -> Image.Image:
    grid = Image.new("RGB", (cols * tile_w, rows * tile_h), (244, 246, 250))
    for i, im in enumerate(tiles):
        grid.paste(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS), ((i % cols) * tile_w, (i // cols) * tile_h))
    return grid


def main() -> None:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_ict_model()

    with tempfile.TemporaryDirectory(prefix="ict_p5_verify_") as tmp_dir:
        tmp = Path(tmp_dir)
        tmp_glb = tmp / "clin.glb"
        tmp_png = tmp / "clin.png"

        def _render_tile(
            sc: TraitSchema,
            label: str,
            sublabel: str = "",
            *,
            size: int = 512,
            view: str = "front",
            morphs: Optional[Dict[str, float]] = None,
        ) -> Image.Image:
            export_ict_character_preview_glb(tmp_glb, sc, model=model, include_shirt=True, include_morphs=True)
            capture_glb_png(tmp_glb, tmp_png, size=size, view=view, morph_weights=morphs)
            with Image.open(tmp_png) as im:
                rgb = im.convert("RGB")
            lines = [label] + ([sublabel] if sublabel else [])
            return _stamp_label(rgb, lines)

        # 1. Hero case: "teenage girl teary eyes runny nose" (2x3 grid)
        print("1. Rendering teen teary eyes + runny nose QA sheet...")
        teen_tiles: List[Image.Image] = []
        for sev in (Severity.MILD, Severity.MODERATE, Severity.SEVERE):
            sc = TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADOLESCENT,
                age_years=15.5,
                skin_tone=MonkSkinTone.MONK_03,
                raw_input="teenage girl teary eyes runny nose",
                signs=[
                    ClinicalSign(sign="epiphora", severity=sev, region="eyes", laterality=Laterality.BILATERAL),
                    ClinicalSign(sign="rhinorrhea", severity=sev, region="nose"),
                ],
            )
            teen_tiles.append(_render_tile(sc, f"Teary + Runny ({sev.value})", "front full bust", size=540, view="front"))
            print(f"  teen {sev.value} front")

        sc_mod = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADOLESCENT,
            age_years=15.5,
            skin_tone=MonkSkinTone.MONK_03,
            raw_input="teenage girl teary eyes runny nose",
            signs=[
                ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL),
                ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
            ],
        )
        teen_tiles.append(_render_tile(sc_mod, "Eyes Close-up (moderate)", "lacrimal meniscus + tear track", size=540, view="eyes"))
        teen_tiles.append(_render_tile(sc_mod, "Nose/Philtrum (moderate)", "single asymmetric wet meniscus", size=540, view="mouth"))
        sc_uni = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADOLESCENT,
            age_years=15.5,
            skin_tone=MonkSkinTone.MONK_03,
            signs=[ClinicalSign(sign="epiphora", severity=Severity.SEVERE, region="eyes", laterality=Laterality.LEFT)],
        )
        teen_tiles.append(_render_tile(sc_uni, "Unilateral LEFT Epiphora", "patient +X wet, -X dry", size=540, view="front"))
        out_teen = GRIDS_DIR / "ict_phase5_teen_teary_runny.png"
        _compose_grid(teen_tiles, 3, 2, 540, 540).save(out_teen)
        print(f"Saved {out_teen}")

        # 2. All 11 standardized signs (4x4 grid = 16 panels)
        print("2. Rendering all 11 standardized clinical signs sheet...")
        base_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
        base_m8 = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_08, skin_tone_specified=True)
        base_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=45.0, skin_tone=MonkSkinTone.MONK_04, skin_tone_specified=True)

        fd_sc = base_m.model_copy(
            update={"signs": [ClinicalSign(sign="facial_droop", severity=Severity.SEVERE, region="mouth", laterality=Laterality.LEFT)]}
        )
        sign_specs: List[Tuple[str, str, TraitSchema, str, Optional[Dict[str, float]]]] = [
            ("Healthy Baseline (M3)", "no signs (0.0 mm drift)", base_f, "front", None),
            ("Jaundice (Monk 3)", "scleral icterus + dermal +b*", base_f.model_copy(update={"signs": [ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera")]}), "front", None),
            ("Jaundice (Monk 8)", "bilirubin shift on dark skin", base_m8.model_copy(update={"signs": [ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera")]}), "front", None),
            ("Pallor (severe)", "pale lips & washed-out skin", base_f.model_copy(update={"signs": [ClinicalSign(sign="pallor", severity=Severity.SEVERE, region="lips")]}), "front", None),
            ("Cyanosis (moderate)", "bluish-purple lips & perioral", base_f.model_copy(update={"signs": [ClinicalSign(sign="cyanosis", severity=Severity.MODERATE, region="lips")]}), "front", None),
            ("Flushing (moderate)", "malar cheeks & forehead redness", base_f.model_copy(update={"signs": [ClinicalSign(sign="flushing", severity=Severity.MODERATE, region="cheeks")]}), "front", None),
            ("Diaphoresis (severe)", "glistening sweat + micro-beads", base_m.model_copy(update={"signs": [ClinicalSign(sign="diaphoresis", severity=Severity.SEVERE, region="forehead")]}), "front", None),
            ("Periorbital Edema", "upper/lower orbital puffiness", base_f.model_copy(update={"signs": [ClinicalSign(sign="periorbital_edema", severity=Severity.SEVERE, region="periorbital")]}), "eyes", None),
            ("Glassy Eyes (severe)", "moist cornea + lacrimal sheen", base_f.model_copy(update={"signs": [ClinicalSign(sign="glassy_eyes", severity=Severity.SEVERE, region="eyes")]}), "eyes", None),
            ("Ptosis LEFT (severe)", "native eyeBlink_L partial droop", base_f.model_copy(update={"signs": [ClinicalSign(sign="ptosis", severity=Severity.SEVERE, region="eyelid", laterality=Laterality.LEFT)]}), "eyes", None),
            ("Ptosis Bilateral", "native eyeBlink_L/R droop", base_f.model_copy(update={"signs": [ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.BILATERAL)]}), "eyes", None),
            ("CN VII Droop LEFT (rest)", "sagging left corner & brow", fd_sc, "front", None),
            ("CN VII Droop LEFT (smile)", "attenuated L, normal R smile", fd_sc, "front", {"smile_left": 0.0, "smile_right": 1.0}),
            ("Epiphora Bilateral", "wet meniscus + tear rivulets", base_f.model_copy(update={"signs": [ClinicalSign(sign="epiphora", severity=Severity.SEVERE, region="eyes", laterality=Laterality.BILATERAL)]}), "front", None),
            ("Rhinorrhea (severe)", "wet sill + asymmetric trail", base_f.model_copy(update={"signs": [ClinicalSign(sign="rhinorrhea", severity=Severity.SEVERE, region="nose")]}), "mouth", None),
            ("Jaundice Eyes Close-up", "scleral icterus detail", base_f.model_copy(update={"signs": [ClinicalSign(sign="jaundice", severity=Severity.SEVERE, region="sclera")]}), "eyes", None),
        ]
        sign_tiles: List[Image.Image] = []
        for label, sub, sc, vw, mw in sign_specs:
            sign_tiles.append(_render_tile(sc, label, sub, size=420, view=vw, morphs=mw))
            print(f"  {label}")
        out_signs = GRIDS_DIR / "ict_phase5_all_11_signs.png"
        _compose_grid(sign_tiles, 4, 4, 420, 420).save(out_signs)
        print(f"Saved {out_signs}")

        # 3. All 5 custom_cues categories (3x2 grid)
        print("3. Rendering 5 custom_cues categories + combined trauma case...")
        cue_specs = [
            ("Swelling — LEFT Cheek", "viewer right (+X)", [CustomCue(id="sw_l", description="left cheek swelling", category="swelling", region="cheek", laterality=Laterality.LEFT, severity=Severity.SEVERE)]),
            ("Bruise — RIGHT Under-Eye", "viewer left (-X)", [CustomCue(id="br_r", description="right periorbital bruise", category="bruise", region="under_eye", laterality=Laterality.RIGHT, severity=Severity.MODERATE)]),
            ("Scar — RIGHT Cheek (diag)", "2K normal ridge + border", [CustomCue(id="sc_r", description="diagonal right cheek scar", category="scar", region="cheek", laterality=Laterality.RIGHT, severity=Severity.MODERATE, orientation="diagonal")]),
            ("Bleeding — LEFT Cheek", "wet laceration + drip track", [CustomCue(id="bl_l", description="bleeding vertical cut left cheek", category="bleeding", region="cheek", laterality=Laterality.LEFT, severity=Severity.SEVERE, orientation="vertical")]),
            ("Rash — LEFT Cheek", "maculopapular erythema", [CustomCue(id="ra_l", description="red rash left cheek", category="rash", region="cheek", laterality=Laterality.LEFT, severity=Severity.MODERATE)]),
            ("Combined L/R Check", "swelling+bleeding L, bruise+scar R", [
                CustomCue(id="c1", description="left forehead cut", category="bleeding", region="forehead", laterality=Laterality.LEFT, severity=Severity.MODERATE, orientation="diagonal"),
                CustomCue(id="c2", description="right cheek bruise", category="bruise", region="cheek", laterality=Laterality.RIGHT, severity=Severity.MODERATE),
            ]),
        ]
        cue_tiles: List[Image.Image] = []
        for label, sub, cues in cue_specs:
            sc_c = base_f.model_copy(update={"custom_cues": cues})
            cue_tiles.append(_render_tile(sc_c, label, sub, size=512, view="front"))
            print(f"  {label}")
        out_cues = GRIDS_DIR / "ict_phase5_custom_cues.png"
        _compose_grid(cue_tiles, 3, 2, 512, 512).save(out_cues)
        print(f"Saved {out_cues}")

    shutdown_web_capture()


if __name__ == "__main__":
    main()
