"""Verify Plan 2 Phase 4: Alive Game Eyes, Fuller Brows, Smoothed Hair, Oral Interior & Clinical Shirt Bust.

Generates under results/grids/:
  - ict_phase4_eyes_closeup.png       (Teen Female, Adult Male, Elderly Female eyes + PupilDilate 0 vs 1)
  - ict_phase4_hair_styles.png        (All 7 smoothed hair styles in front + 3/4 view)
  - ict_phase4_oral_interior.png      (jawOpen + mouthSmile close-ups verifying ivory enamel & throat AO)
  - ict_phase4_character_showcase.png (9-archetype full-bust demographic grid with fitted shirt bust)

Usage:
    .venv\\Scripts\\python.exe scripts/verify_ict_phase4_character.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import List, Tuple

from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.ict import (
    ICT_HAIR_STYLES,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    load_ict_model,
)
from src.renderers.web_capture import (
    benchmark_glb_fps,
    capture_glb_multiview,
    capture_glb_png,
    shutdown_web_capture,
)
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

GRIDS_DIR = BASE_DIR / "results" / "grids"


def _stamp_label(im: Image.Image, lines: List[str]) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    max_len = max((len(s) for s in lines), default=10)
    box_w = min(out.width - 12, max(160, max_len * 7 + 22))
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

    with tempfile.TemporaryDirectory(prefix="ict_p4_verify_") as tmp_dir:
        tmp = Path(tmp_dir)
        tmp_glb = tmp / "char.glb"
        tmp_png = tmp / "char.png"

        # 1. Eyes & Brows close-ups (2x2 grid)
        print("1. Rendering eyes & brows close-ups...")
        eye_cases = [
            ("Teen Female (dark_brown)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03), None, None),
            ("Adult Male (hazel)", TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=30.0, skin_tone=MonkSkinTone.MONK_04, raw_input="hazel eyes"), None, "hazel"),
            ("Elderly Female (warm_brown)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.GERIATRIC, age_years=76.0, skin_tone=MonkSkinTone.MONK_03), None, "warm_brown"),
            ("Teen Female PupilDilate=1.0", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03), {"pupil_dilate_left": 1.0, "pupil_dilate_right": 1.0}, "amber"),
        ]
        eye_tiles: List[Image.Image] = []
        for label, sc, morphs, e_col in eye_cases:
            info = export_ict_character_preview_glb(
                tmp_glb,
                sc,
                model=model,
                eye_color=e_col,
                include_shirt=True,
                include_morphs=True,
            )
            capture_glb_png(tmp_glb, tmp_png, size=640, view="eyes", morph_weights=morphs)
            with Image.open(tmp_png) as im:
                rgb_im = im.convert("RGB")
            eye_tiles.append(_stamp_label(rgb_im, [label, f"brow={info['eyebrow_variant']}  eye={info['eye_color']}"]))
            print(f"  {label}")
        out_eyes = GRIDS_DIR / "ict_phase4_eyes_closeup.png"
        _compose_grid(eye_tiles, 2, 2, 640, 640).save(out_eyes)
        print(f"Saved {out_eyes}")

        # 2. All 7 smoothed strand-textured hair styles (front + 3/4 -> 4 cols x 4 rows? No: 7 rows of front|3q packed 2 styles per row -> 4x4)
        print("2. Rendering all 7 smoothed strand-textured hair styles...")
        hair_tiles: List[Image.Image] = []
        hair_demos = {
            "long": (Sex.FEMALE, AgeGroup.ADOLESCENT, 15.5, MonkSkinTone.MONK_03, "dark_espresso"),
            "bob": (Sex.FEMALE, AgeGroup.ADULT, 26.0, MonkSkinTone.MONK_03, "warm_brown"),
            "ponytail": (Sex.FEMALE, AgeGroup.ADULT, 30.0, MonkSkinTone.MONK_04, "dark_espresso"),
            "short": (Sex.MALE, AgeGroup.ADULT, 28.0, MonkSkinTone.MONK_04, "dark_espresso"),
            "curly": (Sex.FEMALE, AgeGroup.ADULT, 26.0, MonkSkinTone.MONK_08, "jet_black"),
            "receding": (Sex.MALE, AgeGroup.GERIATRIC, 72.0, MonkSkinTone.MONK_03, "silver_gray"),
            "infant_wispy": (Sex.FEMALE, AgeGroup.INFANT, 0.8, MonkSkinTone.MONK_03, "soft_infant_brown"),
        }
        for st in ICT_HAIR_STYLES:
            sex, ag, yrs, tone, hcol = hair_demos[st]
            sc = TraitSchema(sex=sex, age=ag, age_years=yrs, skin_tone=tone)
            export_ict_character_preview_glb(
                tmp_glb,
                sc,
                model=model,
                hair_style=st,
                hair_color=hcol,
                include_shirt=True,
                include_morphs=False,
            )
            views = capture_glb_multiview(tmp_glb, views=("front", "angle"), size=420)
            hair_tiles.append(_stamp_label(views["front"], [f"hair_{st} (front)", f"color={hcol}"]))
            hair_tiles.append(_stamp_label(views["angle"], [f"hair_{st} (3/4)", "check crown & hairline"]))
            print(f"  hair_{st}")
        # Pad 16th slot
        blank = Image.new("RGB", (420, 420), (244, 246, 250))
        while len(hair_tiles) < 16:
            hair_tiles.append(blank)
        out_hair = GRIDS_DIR / "ict_phase4_hair_styles.png"
        _compose_grid(hair_tiles, 4, 4, 420, 420).save(out_hair)
        print(f"Saved {out_hair}")

        # 3. Oral interior close-ups (jawOpen + mouthSmile, 2x2 grid)
        print("3. Rendering oral interior close-ups (jawOpen + mouthSmile)...")
        oral_sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)
        export_ict_character_preview_glb(tmp_glb, oral_sc, model=model, include_shirt=True, include_morphs=True)
        oral_cases = [
            ("jaw_open = 1.0 (mouth)", "mouth", {"jaw_open": 1.0}),
            ("jaw_open = 0.65 (front)", "front", {"jaw_open": 0.65}),
            ("smile = 1.0 (mouth)", "mouth", {"smile_left": 1.0, "smile_right": 1.0}),
            ("smile=0.8 + jaw=0.35", "mouth", {"smile_left": 0.8, "smile_right": 0.8, "jaw_open": 0.35}),
        ]
        oral_tiles: List[Image.Image] = []
        for label, vw, mw in oral_cases:
            capture_glb_png(tmp_glb, tmp_png, size=560, view=vw, morph_weights=mw)
            with Image.open(tmp_png) as im:
                oral_tiles.append(_stamp_label(im.convert("RGB"), [label]))
            print(f"  {label}")
        out_oral = GRIDS_DIR / "ict_phase4_oral_interior.png"
        _compose_grid(oral_tiles, 2, 2, 560, 560).save(out_oral)
        print(f"Saved {out_oral}")

        # 4. 9-archetype full-bust demographic showcase (3x3 grid)
        print("4. Rendering 9-archetype full-bust character showcase...")
        archetypes: List[Tuple[str, TraitSchema]] = [
            ("Infant Female (10 mo)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.INFANT, age_years=0.8, skin_tone=MonkSkinTone.MONK_03)),
            ("Child Female (7 yr)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.CHILD, age_years=7.0, skin_tone=MonkSkinTone.MONK_04)),
            ("Teen Female (15.5 yr)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)),
            ("Teen Male (15.5 yr)", TraitSchema(sex=Sex.MALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_04)),
            ("Adult Female (28 yr)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_05)),
            ("Adult Male (30 yr)", TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=30.0, skin_tone=MonkSkinTone.MONK_06)),
            ("Middle Female (50 yr)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=50.0, skin_tone=MonkSkinTone.MONK_04)),
            ("Elderly Female (76 yr)", TraitSchema(sex=Sex.FEMALE, age=AgeGroup.GERIATRIC, age_years=76.0, skin_tone=MonkSkinTone.MONK_03)),
            ("Elderly Male (76 yr)", TraitSchema(sex=Sex.MALE, age=AgeGroup.GERIATRIC, age_years=76.0, skin_tone=MonkSkinTone.MONK_05)),
        ]
        arch_tiles: List[Image.Image] = []
        for label, sc in archetypes:
            info = export_ict_character_preview_glb(tmp_glb, sc, model=model, include_shirt=True, include_morphs=False)
            capture_glb_png(tmp_glb, tmp_png, size=512, view="front")
            with Image.open(tmp_png) as im:
                arch_tiles.append(
                    _stamp_label(
                        im.convert("RGB"),
                        [label, f"hair={info['hair_style']}  brow={info['eyebrow_variant']}  dE={info['texture_de00']:.2f}"],
                    )
                )
            print(f"  {label:24s} hair={info['hair_style']:12s} dE={info['texture_de00']:.3f}")
        out_arch = GRIDS_DIR / "ict_phase4_character_showcase.png"
        _compose_grid(arch_tiles, 3, 3, 512, 512).save(out_arch)
        print(f"Saved {out_arch}")

        # 5. WebGL2 FPS benchmark on full Phase 4 character bust
        print("5. Benchmarking WebGL2 FPS (full Phase 4 teen female bust, 1024px, 60 frames)...")
        bench_sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)
        export_ict_character_preview_glb(tmp_glb, bench_sc, model=model, include_shirt=True, include_morphs=True)
        fps_res = benchmark_glb_fps(tmp_glb, size=1024, frames=60, view="front")
        print(f"  FPS Benchmark: {fps_res}")

    shutdown_web_capture()


if __name__ == "__main__":
    main()
