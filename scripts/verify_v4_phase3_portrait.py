"""Visual verification contact sheets for Plan 3 (v4) Phase 3.

Generates:
  1. results/v4_qa/phase3_closeup_skin_eyes.png
       Macro `eyes` & `mouth` close-ups across Teen Female, Adult Male, and Elderly Female
       in Studio & Clinical modes (pores, vertical lip lines, iris parallax, upper-lid shadow,
       feathered double-layer eyebrows).
  2. results/v4_qa/phase3_archetypes_studio.png
       Studio bust comparison across Infant, Teen Female (Monk 3), Adult Male (Monk 5 + beard),
       Adult Female (Monk 8), and Elderly Female (Monk 6) showing draped collar fit, tighter
       cotton_jersey knit weave, and portrait fidelity.
  3. results/v4_qa/phase3_macro_zooms.png
       High-resolution zoomed crops of eye+brow, lips+nostril, and collar+neck.

Usage:
    .venv\\Scripts\\python.exe scripts/verify_v4_phase3_portrait.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
from typing import List, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PIL import Image, ImageDraw, ImageFont

from src.renderers.ict import export_ict_character_preview_glb, load_ict_model
from src.renderers.web_capture import (
    benchmark_glb_fps,
    capture_glb_png,
    shutdown_web_capture,
)
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _make_grid(tiles: List[Tuple[str, Image.Image]], cols: int, title: str, out_path: Path) -> Path:
    tile_w, tile_h = tiles[0][1].size
    pad = 12
    label_h = 28
    banner_h = 54
    rows = (len(tiles) + cols - 1) // cols
    W = pad + cols * (tile_w + pad)
    H = banner_h + pad + rows * (tile_h + label_h + pad)
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_lbl = _load_font(13)

    draw.rectangle([0, 0, W, banner_h], fill=(14, 17, 22))
    draw.text((pad, 15), title, fill=(242, 245, 250), font=f_title)

    for idx, (label, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = banner_h + pad + r * (tile_h + label_h + pad)
        draw.rectangle([x - 1, y - 1, x + tile_w + 1, y + tile_h + label_h], fill=(32, 36, 44), outline=(60, 68, 82))
        canvas.paste(im, (x, y))
        draw.text((x + 8, y + tile_h + 6), label, fill=(230, 235, 242), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def main() -> None:
    model = load_ict_model()
    out_dir = BASE_DIR / "results" / "v4_qa"
    out_dir.mkdir(parents=True, exist_ok=True)

    sc_infant = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.INFANT, age_years=0.8, skin_tone=MonkSkinTone.MONK_02, skin_tone_specified=True)
    sc_teen_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
    sc_ad_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05, skin_tone_specified=True)
    sc_ad_f_m8 = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=29.0, skin_tone=MonkSkinTone.MONK_08, skin_tone_specified=True)
    sc_eld_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.GERIATRIC, age_years=74.0, skin_tone=MonkSkinTone.MONK_06, skin_tone_specified=True)

    specs = [
        ("infant", sc_infant, "infant_wispy", "soft_infant_brown", "none", "hazel"),
        ("teen_f", sc_teen_f, "wavy_layered", "dark_espresso", "none", "warm_brown"),
        ("adult_m", sc_ad_m, "swept_medium", "dark_espresso", "short", "blue"),
        ("adult_f_m8", sc_ad_f_m8, "curly", "jet_black", "none", "dark_brown"),
        ("eld_f", sc_eld_f, "ponytail", "silver_gray", "none", "gray"),
    ]

    try:
        with tempfile.TemporaryDirectory(prefix="v4_p3_qa_") as tmp_s:
            tmp = Path(tmp_s)
            glb_map = {}
            for tag, sc, hs, hc, bs, ec in specs:
                glb_p = tmp / f"{tag}.glb"
                export_ict_character_preview_glb(
                    glb_p,
                    sc,
                    model=model,
                    hair_style=hs,
                    hair_color=hc,
                    beard_style=bs,
                    beard_color=hc,
                    eye_color=ec,
                    include_shirt=True,
                    include_morphs=True,
                )
                glb_map[tag] = glb_p

            # Sheet 1: Close-up Skin, Eyes, Brows & Lips (4x3)
            closeup_shots = [
                ("teen_f", "eyes", "studio", "Teen F (0.16) · Eyes/Brows | Studio"),
                ("teen_f", "eyes", "clinical", "Teen F (0.16) · Eyes/Brows | Clinical"),
                ("teen_f", "mouth", "studio", "Teen F (0.16) · Lips/Nose | Studio"),
                ("teen_f", "mouth", "clinical", "Teen F (0.16) · Lips/Nose | Clinical"),
                ("adult_m", "eyes", "studio", "Adult M (0.28, Blue) · Eyes/Brows | Studio"),
                ("adult_m", "eyes", "clinical", "Adult M (0.28, Blue) · Eyes/Brows | Clinical"),
                ("adult_m", "mouth", "studio", "Adult M (0.28) · Lips/Nostril | Studio"),
                ("adult_m", "mouth", "clinical", "Adult M (0.28) · Lips/Nostril | Clinical"),
                ("eld_f", "eyes", "studio", "Elderly F (0.44) · Eyes/Brows | Studio"),
                ("eld_f", "eyes", "clinical", "Elderly F (0.44) · Eyes/Brows | Clinical"),
                ("eld_f", "mouth", "studio", "Elderly F (0.44) · Lips/Nose | Studio"),
                ("eld_f", "mouth", "clinical", "Elderly F (0.44) · Lips/Nose | Clinical"),
            ]
            c_tiles: List[Tuple[str, Image.Image]] = []
            for i, (tag, view, lm, label) in enumerate(closeup_shots):
                out_p = tmp / f"close_{i:02d}.png"
                t0 = time.perf_counter()
                cap = capture_glb_png(glb_map[tag], out_p, size=512, view=view, lighting_mode=lm)
                with Image.open(out_p) as im:
                    rgb = im.convert("RGB")
                print(f"[Close {i+1:2d}/12] {label}: {(time.perf_counter()-t0)*1000:.0f}ms errs={len(cap['shader_errors'])}")
                c_tiles.append((label, rgb))
            _make_grid(
                c_tiles,
                cols=4,
                title="Anatomica v4 (Phase 3) — Micro-Detail Skin Pores · Dual-Lobe Specular · Iris Parallax · Feathered Brows",
                out_path=out_dir / "phase3_closeup_skin_eyes.png",
            )

            # Sheet 2: Studio Bust Archetypes & Draped Collar (5x2: Front + 3/4)
            arch_shots = [
                ("infant", "front", "Infant (Monk 2) · Front"),
                ("teen_f", "front", "Teen F (Monk 3) · Front"),
                ("adult_m", "front", "Adult M (Monk 5, short beard) · Front"),
                ("adult_f_m8", "front", "Adult F (Monk 8) · Front"),
                ("eld_f", "front", "Elderly F (Monk 6) · Front"),
                ("infant", "angle", "Infant · 3/4 Draped Collar"),
                ("teen_f", "angle", "Teen F · 3/4 Draped Collar"),
                ("adult_m", "angle", "Adult M · 3/4 Draped Collar"),
                ("adult_f_m8", "angle", "Adult F (Monk 8) · 3/4 Draped Collar"),
                ("eld_f", "angle", "Elderly F · 3/4 Draped Collar"),
            ]
            a_tiles: List[Tuple[str, Image.Image]] = []
            for i, (tag, view, label) in enumerate(arch_shots):
                out_p = tmp / f"arch_{i:02d}.png"
                cap = capture_glb_png(glb_map[tag], out_p, size=512, view=view, lighting_mode="studio")
                with Image.open(out_p) as im:
                    rgb = im.convert("RGB")
                print(f"[Arch  {i+1:2d}/10] {label}: errs={len(cap['shader_errors'])}")
                a_tiles.append((label, rgb))
            _make_grid(
                a_tiles,
                cols=5,
                title="Anatomica v4 (Phase 3) — Studio Archetypes · Sculpted Draped Bust Collar & Knit Weave",
                out_path=out_dir / "phase3_archetypes_studio.png",
            )

            # Sheet 3: High-res zoomed crops (1024 -> tight crop resized to 512 for macro inspection)
            z_tiles: List[Tuple[str, Image.Image]] = []
            for tag, view, crop_box, label in (
                ("adult_m", "eyes", (210, 260, 560, 610), "Macro Zoom · Blue Iris Parallax + Brow"),
                ("teen_f", "eyes", (210, 260, 560, 610), "Macro Zoom · Teen Brow + Lid Shadow"),
                ("adult_m", "mouth", (290, 320, 730, 760), "Macro Zoom · Lips + Alar Nostril AO"),
                ("eld_f", "mouth", (290, 320, 730, 760), "Macro Zoom · Elderly Pores + Lip Lines"),
                ("adult_m", "front", (260, 580, 764, 1024), "Macro Zoom · Collar Rib + Knit + AO"),
                ("teen_f", "angle", (240, 560, 764, 1024), "Macro Zoom · 3/4 Draped Collar Fit"),
            ):
                out_p = tmp / f"zoom_{len(z_tiles)}.png"
                capture_glb_png(glb_map[tag], out_p, size=1024, view=view, lighting_mode="studio")
                with Image.open(out_p) as im:
                    crop = im.convert("RGB").crop(crop_box).resize((512, 512), Image.Resampling.LANCZOS)
                z_tiles.append((label, crop))
            _make_grid(
                z_tiles,
                cols=3,
                title="Anatomica v4 (Phase 3) — 1024px Macro Inspection Crops",
                out_path=out_dir / "phase3_macro_zooms.png",
            )

            fps_info = benchmark_glb_fps(glb_map["adult_m"], size=1024, frames=90, view="front", lighting_mode="studio")
            print(f"[FPS] Studio 1024px 90f (adult_m swept_medium + beard_short + Phase 3): {fps_info}")
            print(f"Wrote QA sheets under {out_dir}")
    finally:
        shutdown_web_capture()


if __name__ == "__main__":
    main()
