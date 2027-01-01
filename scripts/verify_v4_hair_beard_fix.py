"""Focused 1024px macro QA sheet verifying the hair crown, glare, hairline & beard fixes.

Generates `results/v4_qa/phase3_hair_beard_fix_check.png` (3x2 grid of 1024->512 close-ups).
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

from src.renderers.ict import export_ict_character_preview_glb, load_ict_model
from src.renderers.web_capture import capture_glb_png, shutdown_web_capture
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def main() -> None:
    model = load_ict_model()
    sc_teen_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
    sc_ad_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05, skin_tone_specified=True)

    tiles: List[Tuple[str, Image.Image]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="v4_hb_fix_") as tmp_s:
            tmp = Path(tmp_s)
            g_f = tmp / "teen_f.glb"
            g_m_short = tmp / "ad_m_short.glb"
            g_m_full = tmp / "ad_m_full.glb"
            export_ict_character_preview_glb(g_f, sc_teen_f, model=model, hair_style="wavy_layered", hair_color="dark_espresso", beard_style="none", eye_color="warm_brown", include_shirt=True, include_morphs=True)
            export_ict_character_preview_glb(g_m_short, sc_ad_m, model=model, hair_style="swept_medium", hair_color="dark_espresso", beard_style="short", beard_color="dark_espresso", eye_color="blue", include_shirt=True, include_morphs=True)
            export_ict_character_preview_glb(g_m_full, sc_ad_m, model=model, hair_style="swept_medium", hair_color="dark_espresso", beard_style="full", beard_color="dark_espresso", eye_color="blue", include_shirt=True, include_morphs=True)

            shots = [
                (g_f, "front", (220, 40, 804, 624), "Female wavy_layered · Front Crown & Forehead"),
                (g_f, "angle", (200, 40, 784, 624), "Female wavy_layered · 3/4 Crown & Temples"),
                (g_m_short, "front", (220, 40, 804, 624), "Male swept_medium · Front Crown & Bangs"),
                (g_m_short, "angle", (200, 40, 784, 624), "Male swept_medium · 3/4 Crown & Sideburns"),
                (g_m_short, "mouth", (180, 220, 844, 884), "Male beard_short · Macro Lips / Jaw / Fade"),
                (g_m_full, "mouth", (180, 220, 844, 884), "Male beard_full · Macro Lips / Jaw / Fade"),
            ]
            for i, (glb_p, view, box, label) in enumerate(shots):
                out_p = tmp / f"fix_{i}.png"
                cap = capture_glb_png(glb_p, out_p, size=1024, view=view, lighting_mode="studio")
                print(f"[{i+1}/6] {label}: errs={len(cap['shader_errors'])}")
                with Image.open(out_p) as im:
                    crop = im.convert("RGB").crop(box).resize((512, 512), Image.Resampling.LANCZOS)
                tiles.append((label, crop))
    finally:
        shutdown_web_capture()

    pad, lbl_h, ban_h, cols = 12, 28, 54, 3
    rows = 2
    W = pad + cols * (512 + pad)
    H = ban_h + pad + rows * (512 + lbl_h + pad)
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, ban_h], fill=(14, 17, 22))
    draw.text((pad, 15), "Anatomica v4 — Hair Crown, Matte Scalp, Hairline & Close-Up Beard Fix Verification", fill=(242, 245, 250), font=_font(20))
    for i, (label, im) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (512 + pad)
        y = ban_h + pad + r * (512 + lbl_h + pad)
        draw.rectangle([x - 1, y - 1, x + 513, y + 512 + lbl_h], fill=(32, 36, 44), outline=(60, 68, 82))
        canvas.paste(im, (x, y))
        draw.text((x + 8, y + 518), label, fill=(230, 235, 242), font=_font(13))
    out_path = BASE_DIR / "results" / "v4_qa" / "phase3_hair_beard_fix_check.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
