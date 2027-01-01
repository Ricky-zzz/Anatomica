"""Visual verification contact sheet for Plan 3 (v4) Phase 2 Hair Cards, Forehead AO & Beards.

Generates `results/v4_qa/phase2_hair_and_beards.png` (4x3 Studio grid):
  Row 1: Elderly Female `ponytail` (Front, 3/4) | Adult Male `short` (Front, 3/4)
         — proves Phase 1 floating cap/visor overhang is eliminated!
  Row 2: Teen Female `wavy_layered` (Front, 3/4) | Adult Male `swept_medium` (Front, 3/4)
         — showcases the 2 new flagship portrait styles!
  Row 3: Adult Male `swept_medium` + `stubble` (Front) | `short` beard (3/4) |
         `goatee` (Front) | `full` beard + `jaw_open=1.0` (3/4)

Usage:
    .venv\\Scripts\\python.exe scripts/verify_v4_phase2_hair.py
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


def _make_grid(tiles: List[Tuple[str, Image.Image]], cols: int, out_path: Path) -> Path:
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
    draw.text(
        (pad, 15),
        "Anatomica v4 (Phase 2) — Dual-Pass Hair Cards · Scalp-Hug Fit · Forehead AO · 4 Facial Hair Packs",
        fill=(242, 245, 250),
        font=f_title,
    )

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
    tiles: List[Tuple[str, Image.Image]] = []

    sc_eld_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.GERIATRIC, age_years=74.0, skin_tone=MonkSkinTone.MONK_06, skin_tone_specified=True)
    sc_teen_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
    sc_ad_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05, skin_tone_specified=True)

    # Unique GLBs to export
    specs = [
        ("eld_ponytail", sc_eld_f, "ponytail", "silver_gray", "none"),
        ("male_short", sc_ad_m, "short", "dark_espresso", "none"),
        ("teen_wavy", sc_teen_f, "wavy_layered", "dark_espresso", "none"),
        ("male_swept", sc_ad_m, "swept_medium", "dark_espresso", "none"),
        ("male_stubble", sc_ad_m, "swept_medium", "dark_espresso", "stubble"),
        ("male_b_short", sc_ad_m, "swept_medium", "dark_espresso", "short"),
        ("male_b_goatee", sc_ad_m, "swept_medium", "dark_espresso", "goatee"),
        ("male_b_full", sc_ad_m, "swept_medium", "dark_espresso", "full"),
    ]

    shots = [
        ("eld_ponytail", "front", None, "Elderly F · ponytail | Front"),
        ("eld_ponytail", "angle", None, "Elderly F · ponytail | 3/4 (Scalp-Hug)"),
        ("male_short", "front", None, "Adult M · short | Front"),
        ("male_short", "angle", None, "Adult M · short | 3/4 (Scalp-Hug)"),
        ("teen_wavy", "front", None, "Teen F · wavy_layered | Front"),
        ("teen_wavy", "angle", None, "Teen F · wavy_layered | 3/4"),
        ("male_swept", "front", None, "Adult M · swept_medium | Front"),
        ("male_swept", "angle", None, "Adult M · swept_medium | 3/4"),
        ("male_stubble", "front", None, "Adult M · stubble | Front"),
        ("male_b_short", "angle", None, "Adult M · beard_short | 3/4"),
        ("male_b_goatee", "front", None, "Adult M · beard_goatee | Front"),
        ("male_b_full", "angle", "jaw_open", "Adult M · beard_full + jaw_open | 3/4"),
    ]

    try:
        with tempfile.TemporaryDirectory(prefix="v4_p2_qa_") as tmp_s:
            tmp = Path(tmp_s)
            glb_map = {}
            for tag, sc, hs, hc, bs in specs:
                glb_p = tmp / f"{tag}.glb"
                export_ict_character_preview_glb(
                    glb_p,
                    sc,
                    model=model,
                    hair_style=hs,
                    hair_color=hc,
                    beard_style=bs,
                    beard_color=hc,
                    include_shirt=True,
                    include_morphs=True,
                )
                glb_map[tag] = glb_p

            for i, (tag, view, action, label) in enumerate(shots):
                out_p = tmp / f"shot_{i:02d}.png"
                t0 = time.perf_counter()
                cap = capture_glb_png(
                    glb_map[tag],
                    out_p,
                    size=512,
                    view=view,
                    exam_action=action,
                    lighting_mode="studio",
                )
                ms = (time.perf_counter() - t0) * 1000.0
                with Image.open(out_p) as im:
                    rgb = im.convert("RGB")
                print(f"[{i+1:2d}/12] {label}: ms={ms:.1f} env={cap['env_source']} errs={len(cap['shader_errors'])}")
                tiles.append((label, rgb))

            fps_info = benchmark_glb_fps(glb_map["male_b_full"], size=1024, frames=90, view="front", lighting_mode="studio")
            print(f"[FPS] Studio 1024px 90f (swept_medium + beard_full): {fps_info}")

        out_sheet = BASE_DIR / "results" / "v4_qa" / "phase2_hair_and_beards.png"
        _make_grid(tiles, cols=4, out_path=out_sheet)
        print(f"Wrote Phase 2 QA sheet: {out_sheet}")
    finally:
        shutdown_web_capture()


if __name__ == "__main__":
    main()
