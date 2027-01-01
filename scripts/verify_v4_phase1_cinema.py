"""Visual verification contact sheet for Plan 3 (v4) Phase 1 Portrait Cinema Rig.

Generates `results/v4_qa/phase1_clinical_vs_studio.png`:
  Row 1: Teen Female (16 yr, Monk 3)    — Clinical Front | Studio Front | Studio 3/4 Angle
  Row 2: Adult Male (32 yr, Monk 5)     — Clinical Front | Studio Front | Studio 3/4 Angle
  Row 3: Elderly Female (74 yr, Monk 6) — Clinical Front | Studio Front | Studio 3/4 Angle

Usage:
    .venv\\Scripts\\python.exe scripts/verify_v4_phase1_cinema.py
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

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.renderers.parametric import ParametricRenderer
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


def _corner_lum(im: Image.Image, patch: int = 32) -> Tuple[float, float]:
    """Return (top_2_corner_lum, all_4_corner_lum) so wide shoulders don't skew backdrop reads."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    p = min(patch, h // 4, w // 4)
    top_corners = [arr[:p, :p].mean(), arr[:p, w - p :].mean()]
    bot_corners = [arr[h - p :, :p].mean(), arr[h - p :, w - p :].mean()]
    return float(np.mean(top_corners)), float(np.mean(top_corners + bot_corners))


def _make_grid(tiles: List[Tuple[str, Image.Image]], cols: int, out_path: Path) -> Path:
    tile_w, tile_h = tiles[0][1].size
    pad = 14
    label_h = 30
    banner_h = 56
    rows = (len(tiles) + cols - 1) // cols
    W = pad + cols * (tile_w + pad)
    H = banner_h + pad + rows * (tile_h + label_h + pad)
    canvas = Image.new("RGB", (W, H), (22, 25, 31))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_lbl = _load_font(14)

    draw.rectangle([0, 0, W, banner_h], fill=(14, 17, 22))
    draw.text(
        (pad, 16),
        "Anatomica v4 (Phase 1) — Portrait Cinema Rig: 28° Telephoto · Studio Softbox HDRI · AgX vs Clinical",
        fill=(242, 245, 250),
        font=f_title,
    )

    for idx, (label, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = banner_h + pad + r * (tile_h + label_h + pad)
        draw.rectangle([x - 1, y - 1, x + tile_w + 1, y + tile_h + label_h], fill=(32, 36, 44), outline=(60, 68, 82))
        canvas.paste(im, (x, y))
        draw.text((x + 8, y + tile_h + 7), label, fill=(230, 235, 242), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def main() -> None:
    renderer = ParametricRenderer(engine="v3", offscreen_backend="web", render_size=512)
    cases = [
        ("Teen Female (16 yr, Monk 3)", Sex.FEMALE, AgeGroup.ADOLESCENT, 16.0, MonkSkinTone.MONK_03),
        ("Adult Male (32 yr, Monk 5)", Sex.MALE, AgeGroup.ADULT, 32.0, MonkSkinTone.MONK_05),
        ("Elderly Female (74 yr, Monk 6)", Sex.FEMALE, AgeGroup.GERIATRIC, 74.0, MonkSkinTone.MONK_06),
    ]
    tiles: List[Tuple[str, Image.Image]] = []
    last_glb: Path | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="v4_p1_qa_") as tmp_s:
            tmp = Path(tmp_s)
            for idx, (name, sex, ag, yrs, tone) in enumerate(cases):
                schema = TraitSchema(
                    sex=sex,
                    age=ag,
                    age_years=yrs,
                    skin_tone=tone,
                    skin_tone_specified=True,
                )
                base_png = tmp / f"case_{idx}_base.png"
                res = renderer.render(schema, base_png)
                glb_path = Path(res.metadata["glb_path"])
                last_glb = glb_path

                shots = [
                    (f"{name} | Clinical Front (28° · Neutral)", "clinical", "front"),
                    (f"{name} | Studio Front (28° · AgX + HDRI)", "studio", "front"),
                    (f"{name} | Studio 3/4 Angle (Sculpted)", "studio", "angle"),
                ]
                for si, (label, lmode, view) in enumerate(shots):
                    out_p = tmp / f"case_{idx}_{si}.png"
                    t0 = time.perf_counter()
                    cap = capture_glb_png(glb_path, out_p, size=512, view=view, lighting_mode=lmode)
                    ms = (time.perf_counter() - t0) * 1000.0
                    with Image.open(out_p) as im:
                        rgb = im.convert("RGB")
                    top_lum, all_lum = _corner_lum(rgb)
                    print(
                        f"[{idx+1}.{si+1}] {label}: env={cap['env_source']} "
                        f"top_lum={top_lum:.1f} all4_lum={all_lum:.1f} ms={ms:.1f} errors={len(cap['shader_errors'])}"
                    )
                    tiles.append((label, rgb))

            assert last_glb is not None
            fps_info = benchmark_glb_fps(last_glb, size=1024, frames=90, view="front", lighting_mode="studio")
            print(f"[FPS] Studio 1024px 90f: {fps_info}")

        out_sheet = BASE_DIR / "results" / "v4_qa" / "phase1_clinical_vs_studio.png"
        _make_grid(tiles, cols=3, out_path=out_sheet)
        print(f"Wrote Phase 1 QA sheet: {out_sheet}")
    finally:
        shutdown_web_capture()


if __name__ == "__main__":
    main()
