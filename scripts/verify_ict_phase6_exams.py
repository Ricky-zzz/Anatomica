"""Visual verification contact sheet for Phase 6 ICT-FaceKit v3 FACS exam actions.

Renders `results/grids/ict_phase6_exam_expressions.png` showcasing:
  Row 1 (Teenage Girl — Epiphora + Rhinorrhea): Neutral, Smile, Open Jaw, Raise Brows
  Row 2 (Teenage Girl — Ocular Exams):          Blink, Gaze Left, Gaze Right, Pupil Dilate (Eyes Close-Up)
  Row 3 (Adult Female — Right CN VII Droop):    Droop Neutral, Droop Smile (Unilateral), Severity Mild, Severity Severe
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import List, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PIL import Image, ImageDraw, ImageFont

from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import capture_glb_png, shutdown_web_capture
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _make_grid(tiles: List[Tuple[str, Image.Image]], cols: int, out_path: Path) -> Path:
    tile_w, tile_h = tiles[0][1].size
    pad = 12
    label_h = 28
    banner_h = 54
    rows = (len(tiles) + cols - 1) // cols
    W = pad + cols * (tile_w + pad)
    H = banner_h + pad + rows * (tile_h + label_h + pad)
    canvas = Image.new("RGB", (W, H), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_lbl = _load_font(14)

    draw.rectangle([0, 0, W, banner_h], fill=(20, 29, 44))
    draw.text((pad, 14), "Anatomica Plan 2 (Phase 6) — Live ICT-FaceKit v3 FACS Exam Bar Verification", fill=(248, 250, 252), font=f_title)

    for idx, (label, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = banner_h + pad + r * (tile_h + label_h + pad)
        draw.rectangle([x - 1, y - 1, x + tile_w + 1, y + tile_h + label_h], fill=(255, 255, 255), outline=(203, 213, 225))
        canvas.paste(im, (x, y))
        draw.text((x + 8, y + tile_h + 6), label, fill=(24, 34, 48), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def main() -> None:
    renderer = ParametricRenderer(engine="v3", offscreen_backend="web", render_size=512)
    tiles: List[Tuple[str, Image.Image]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="ict_p6_exams_") as tmp_s:
            tmp = Path(tmp_s)

            # Case A: Teenage girl with teary eyes & runny nose (exact live QA prompt from plan2.md!)
            s_teen = TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADOLESCENT,
                age_years=16.0,
                skin_tone=MonkSkinTone.MONK_03,
                skin_tone_specified=True,
                signs=[
                    ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL),
                    ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
                ],
                raw_input="teenage girl teary eyes runny nose",
            )
            res_teen = renderer.render(s_teen, tmp / "teen_neutral.png")
            glb_teen = Path(res_teen.metadata["glb_path"])

            teen_shots = [
                ("1. Teen Teary/Runny (Neutral)", {"view": "front"}),
                ("2. Exam: SMILE (Native FACS)", {"view": "front", "exam_action": "smile"}),
                ("3. Exam: OPEN JAW (Oral Interior)", {"view": "front", "exam_action": "jaw_open"}),
                ("4. Exam: RAISE BROWS + Furrows", {"view": "front", "exam_action": "brow_raise"}),
                ("5. Exam: BLINK (Lids + Lashes)", {"view": "eyes", "exam_action": "blink"}),
                ("6. Penlight: GAZE LEFT (+X)", {"view": "eyes", "morph_weights": {"gaze_left": 1.0}}),
                ("7. Penlight: GAZE RIGHT (-X)", {"view": "eyes", "morph_weights": {"gaze_right": 1.0}}),
                ("8. Neuro: PUPIL DILATE (L+R)", {"view": "eyes", "morph_weights": {"pupil_dilate_left": 1.0, "pupil_dilate_right": 1.0}}),
            ]
            for i, (lbl, kw) in enumerate(teen_shots):
                out_p = tmp / f"teen_{i}.png"
                capture_glb_png(glb_teen, out_p, size=512, **kw)
                with Image.open(out_p) as im:
                    tiles.append((lbl, im.convert("RGB")))

            # Case B: Adult female with severe right CN VII facial droop (asymmetric smile + severity slider)
            s_droop = TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADULT,
                age_years=32.0,
                skin_tone=MonkSkinTone.MONK_04,
                skin_tone_specified=True,
                signs=[
                    ClinicalSign(sign="facial_droop", severity=Severity.SEVERE, region="face", laterality=Laterality.RIGHT),
                ],
                raw_input="adult female with severe right facial droop, monk_4",
            )
            res_dr = renderer.render(s_droop, tmp / "droop_neutral.png")
            glb_dr = Path(res_dr.metadata["glb_path"])

            droop_shots = [
                ("9. Right CN VII Droop (Neutral)", {"view": "front"}),
                ("10. CN VII Droop: SMILE (Unilateral)", {"view": "front", "exam_action": "smile"}),
                ("11. Slider: MILD (severity=0.0)", {"view": "front", "severity": 0.0}),
                ("12. Slider: SEVERE (severity=1.0)", {"view": "front", "severity": 1.0}),
            ]
            for i, (lbl, kw) in enumerate(droop_shots):
                out_p = tmp / f"droop_{i}.png"
                capture_glb_png(glb_dr, out_p, size=512, **kw)
                with Image.open(out_p) as im:
                    tiles.append((lbl, im.convert("RGB")))

        out_sheet = BASE_DIR / "results" / "grids" / "ict_phase6_exam_expressions.png"
        _make_grid(tiles, cols=4, out_path=out_sheet)
        print(f"Wrote Phase 6 exam expressions sheet: {out_sheet}")
    finally:
        shutdown_web_capture()


if __name__ == "__main__":
    main()
