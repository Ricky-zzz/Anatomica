"""Monk Skin Tone Scale (1-10) CIELAB Delta E00 calibration report for Arm 2 v2.

Renders adult_female (neutral) across monk_1..monk_10, measures both:
  1. Texture-space cheek reference patch Delta E00 vs. target Monk swatch
  2. Rendered frontal PNG cheek ROI Delta E00 vs. target Monk swatch

Outputs:
  - results/grids/v2/monk_calibration_report.json
  - results/grids/v2/monk_1_to_10.png

Usage:
    .venv\\Scripts\\python.exe scripts/check_monk.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import SKIN_ASSETS_DIR, ciede2000, compose_skin_pbr, srgb_to_lab
from src.renderers.parametric import ParametricRenderer
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

OUT_DIR = BASE_DIR / "results" / "grids" / "v2"
TONES = [
    MonkSkinTone.MONK_01,
    MonkSkinTone.MONK_02,
    MonkSkinTone.MONK_03,
    MonkSkinTone.MONK_04,
    MonkSkinTone.MONK_05,
    MonkSkinTone.MONK_06,
    MonkSkinTone.MONK_07,
    MonkSkinTone.MONK_08,
    MonkSkinTone.MONK_09,
    MonkSkinTone.MONK_10,
]


def _load_font(size: int = 13) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    renderer = ParametricRenderer()

    # Load cheek_ref mask at 1024 for texture-space verification
    with Image.open(SKIN_ASSETS_DIR / "masks" / "cheek_ref.png") as im:
        cheek_ref = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127

    records: List[Dict[str, Any]] = []
    tiles: List[Image.Image] = []

    for tone in TONES:
        schema = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADULT,
            age_years=35.0,
            skin_tone=tone,
            skin_tone_specified=True,
            signs=[],
            raw_input=f"adult female neutral {tone.value}",
        )
        out_png = OUT_DIR / "monk_1_10" / f"{tone.value}.png"
        res = renderer.render(schema, out_png)

        params = renderer.map_schema_to_parameters(schema)
        pbr = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024)

        target_rgb = np.array(MONK_PALETTE[tone.value], dtype=np.float32)
        target_lab = srgb_to_lab((target_rgb / 255.0)[None, :])[0]

        # Texture-space cheek mean RGB & Delta E00
        tex_arr = np.asarray(pbr.albedo, dtype=np.float32) / 255.0
        tex_cheek_lab = srgb_to_lab(tex_arr[cheek_ref]).mean(axis=0)
        tex_de00 = float(ciede2000(target_lab, tex_cheek_lab))

        # Rendered PNG frontal cheek ROI (scale proportionally to output size for 512/768/1024)
        with Image.open(out_png) as im:
            rgb_im = im.convert("RGB")
            arr = np.asarray(rgb_im, dtype=np.float32) / 255.0
            tiles.append(rgb_im.resize((200, 200), Image.Resampling.LANCZOS))

        h_im, w_im = arr.shape[:2]
        y0 = int(round(230.0 / 512.0 * h_im))
        y1 = int(round(260.0 / 512.0 * h_im))
        xl0 = int(round(206.0 / 512.0 * w_im))
        xl1 = int(round(228.0 / 512.0 * w_im))
        xr0 = int(round(284.0 / 512.0 * w_im))
        xr1 = int(round(306.0 / 512.0 * w_im))
        roi_l = arr[y0:y1, xl0:xl1]
        roi_r = arr[y0:y1, xr0:xr1]
        roi_pixels = np.concatenate([roi_l.reshape(-1, 3), roi_r.reshape(-1, 3)], axis=0)
        ren_cheek_rgb = roi_pixels.mean(axis=0) * 255.0
        ren_cheek_lab = srgb_to_lab(roi_pixels).mean(axis=0)
        ren_de00 = float(ciede2000(target_lab, ren_cheek_lab))

        rec = {
            "skin_tone": tone.value,
            "target_rgb": [int(x) for x in target_rgb],
            "rendered_cheek_rgb": [round(float(x), 1) for x in ren_cheek_rgb],
            "texture_delta_e00": round(tex_de00, 3),
            "rendered_delta_e00": round(ren_de00, 3),
            "pbr_build_ms": res.metadata.get("pbr_build_ms"),
            "pbr_cache_hit": res.metadata.get("pbr_cache_hit"),
            "offscreen_backend": res.metadata.get("offscreen_backend"),
            "offscreen_ms": res.metadata.get("offscreen_ms"),
        }
        records.append(rec)
        print(
            f"{tone.value:7s} | target={rec['target_rgb']} rendered={rec['rendered_cheek_rgb']} "
            f"| tex_dE00={tex_de00:.3f} | ren_dE00={ren_de00:.3f} | {rec['offscreen_backend']} {rec['offscreen_ms']} ms"
        )

    mean_tex = float(np.mean([r["texture_delta_e00"] for r in records]))
    max_tex = float(np.max([r["texture_delta_e00"] for r in records]))
    mean_ren = float(np.mean([r["rendered_delta_e00"] for r in records]))
    max_ren = float(np.max([r["rendered_delta_e00"] for r in records]))

    report = {
        "mean_texture_delta_e00": round(mean_tex, 3),
        "max_texture_delta_e00": round(max_tex, 3),
        "mean_rendered_delta_e00": round(mean_ren, 3),
        "max_rendered_delta_e00": round(max_ren, 3),
        "records": records,
    }
    report_path = OUT_DIR / "monk_calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build 10-up Monk calibration strip with target swatch header
    tile_w = 200
    swatch_h = 34
    label_h = 38
    canvas = Image.new("RGB", (tile_w * 10, swatch_h + tile_w + label_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(12)
    for i, (tile, rec) in enumerate(zip(tiles, records)):
        x0 = i * tile_w
        swatch_rgb = tuple(rec["target_rgb"])
        draw.rectangle([x0, 0, x0 + tile_w, swatch_h], fill=swatch_rgb)
        txt_col = (20, 20, 20) if sum(swatch_rgb) > 380 else (245, 245, 245)
        draw.text((x0 + 8, 9), f"{rec['skin_tone']} target", fill=txt_col, font=font)
        canvas.paste(tile, (x0, swatch_h))
        draw.text((x0 + 6, swatch_h + tile_w + 4), f"tex dE00: {rec['texture_delta_e00']:.2f}", fill=(25, 35, 50), font=font)
        draw.text((x0 + 6, swatch_h + tile_w + 20), f"ren dE00: {rec['rendered_delta_e00']:.2f}", fill=(25, 35, 50), font=font)

    strip_path = OUT_DIR / "monk_1_to_10.png"
    canvas.save(strip_path)
    print(
        f"\nSummary: tex_dE00 mean={mean_tex:.3f} max={max_tex:.3f} | "
        f"ren_dE00 mean={mean_ren:.3f} max={max_ren:.3f}\n"
        f"Wrote {report_path} & {strip_path}"
    )


if __name__ == "__main__":
    main()
