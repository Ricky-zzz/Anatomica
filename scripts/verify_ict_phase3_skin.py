"""Verify Plan 2 Phase 3: 2K ICT-FaceKit Skin PBR, Monk 1-10 CIELAB Calibration, SSS A/B & 60 FPS.

Generates under results/grids/:
  - ict_phase3_skin_ages.png    (6 age archetypes + teen cheek close-up crop)
  - ict_phase3_monk10.png       (2x5 Monk 1-10 contact sheet with texture & rendered ΔE00)
  - ict_phase3_sss_compare.png  (3/4 view SSS OFF vs SSS ON on Teen Female & Adult Male)

Usage:
    .venv\\Scripts\\python.exe scripts/verify_ict_phase3_skin.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import ciede2000, srgb_to_lab
from src.renderers.ict import (
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_skin_preview_glb,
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

# Exact camera matching ANATOMICA_VIEWER_CONFIG when hasShirt == false
CAM_FOV_DEG = 180.0 / 4.2
CAM_POS = np.array([0.0, -0.04, 3.15], dtype=np.float64)
CAM_TARGET = np.array([0.0, -0.04, 0.0], dtype=np.float64)


def _stamp_label(im: Image.Image, lines: List[str]) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    max_len = max((len(s) for s in lines), default=10)
    box_w = min(out.width - 12, max(160, max_len * 7 + 22))
    box_h = 14 + 16 * len(lines)
    draw.rectangle([8, 8, 8 + box_w, 8 + box_h], fill=(24, 24, 27))
    for i, s in enumerate(lines):
        draw.text((15, 14 + i * 16), s, fill=(250, 250, 250))
    return out


def _compose_grid(tiles: List[Image.Image], cols: int, rows: int, tile_size: int) -> Image.Image:
    grid = Image.new("RGB", (cols * tile_size, rows * tile_size), (244, 246, 250))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % cols) * tile_size, (i // cols) * tile_size))
    return grid


def project_cheek_ref_pixels(model: Any, verts_cm: np.ndarray, img_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Project canonical cheek_ref vertices through the exact frontal Three.js camera."""
    fsub = model.submeshes["M_Face"]
    xyz_cm = verts_cm[fsub.orig_v]
    chk_mask = (
        (np.abs(xyz_cm[:, 0]) > 2.6)
        & (np.abs(xyz_cm[:, 0]) < 5.0)
        & (xyz_cm[:, 1] > -1.4)
        & (xyz_cm[:, 1] < 1.2)
        & (xyz_cm[:, 2] > 7.8)
    )
    pts_v = model.to_viewer_space(xyz_cm[chk_mask]).astype(np.float64)
    rel = pts_v - CAM_POS[None, :]
    depth = np.maximum(-rel[:, 2], 1e-6)
    focal = (img_size * 0.5) / math.tan(math.radians(CAM_FOV_DEG) * 0.5)
    px = np.clip(np.round(rel[:, 0] / depth * focal + img_size * 0.5).astype(np.int32), 0, img_size - 1)
    py = np.clip(np.round(-rel[:, 1] / depth * focal + img_size * 0.5).astype(np.int32), 0, img_size - 1)
    return px, py


def measure_rendered_cheek_de00(
    im: Image.Image,
    model: Any,
    verts_cm: np.ndarray,
    skin_tone: MonkSkinTone,
) -> Tuple[float, np.ndarray]:
    """Sample rendered frontal mid-cheek RGB patch (both cheeks) and return CIEDE2000 vs Monk target."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    size = arr.shape[0]
    px, py = project_cheek_ref_pixels(model, verts_cm, size)
    # Sample small 3x3 neighborhoods around projected cheek_ref points to stabilize against specular noise
    samples = []
    for x, y in zip(px, py):
        y0, y1 = max(0, y - 1), min(size, y + 2)
        x0, x1 = max(0, x - 1), min(size, x + 2)
        samples.append(arr[y0:y1, x0:x1].reshape(-1, 3))
    rgb_patch = np.concatenate(samples, axis=0)
    ren_lab = srgb_to_lab(rgb_patch).mean(axis=0)
    target_rgb = np.array(MONK_PALETTE[skin_tone.value], dtype=np.float32) / 255.0
    target_lab = srgb_to_lab(target_rgb[None, :])[0]
    return float(ciede2000(target_lab, ren_lab)), ren_lab


def main() -> None:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_ict_model()

    with tempfile.TemporaryDirectory(prefix="ict_p3_verify_") as tmp_dir:
        tmp = Path(tmp_dir)
        tmp_glb = tmp / "skin_preview.glb"
        tmp_png = tmp / "skin_preview.png"

        # 1. Age showcase (6 archetypes + teen cheek close-up panel = 4x2 grid)
        print("1. Rendering age showcase (infant -> elderly + teen close-up)...")
        age_specs = [
            ("Infant (10 mo)", Sex.FEMALE, AgeGroup.INFANT, 0.8),
            ("Child (7 yr)", Sex.FEMALE, AgeGroup.CHILD, 7.0),
            ("Teen Female (15.5 yr)", Sex.FEMALE, AgeGroup.ADOLESCENT, 15.5),
            ("Adult Female (28 yr)", Sex.FEMALE, AgeGroup.ADULT, 28.0),
            ("Middle Female (50 yr)", Sex.FEMALE, AgeGroup.ADULT, 50.0),
            ("Elderly Female (76 yr)", Sex.FEMALE, AgeGroup.GERIATRIC, 76.0),
        ]
        age_tiles: List[Image.Image] = []
        teen_full_im: Image.Image | None = None
        teen_3q_im: Image.Image | None = None

        for label, sex, ag, yrs in age_specs:
            schema = TraitSchema(sex=sex, age=ag, age_years=yrs, skin_tone=MonkSkinTone.MONK_03)
            shape = evaluate_demographic_shape(model, sex=sex.value, age_group=ag.value, age_years=yrs)
            pbr = compose_ict_skin_pbr(schema, age_years=yrs, use_cache=True)
            export_ict_skin_preview_glb(
                tmp_glb,
                pbr,
                model=model,
                verts_cm=shape.verts_cm,
                iris_scale=shape.iris_scale_factor,
                sss_enabled=True,
            )
            views = capture_glb_multiview(tmp_glb, views=("front", "left_3q"), size=512)
            age_tiles.append(
                _stamp_label(
                    views["front"],
                    [label, f"nScale={pbr.normal_scale:.2f}  SSS={pbr.sss_strength:.2f}  dE={pbr.texture_de00:.2f}"],
                )
            )
            if ag == AgeGroup.ADOLESCENT:
                # Capture high-res teen close-up directly
                capture_glb_png(tmp_glb, tmp_png, size=1024, view="front")
                with Image.open(tmp_png) as hi_im:
                    teen_full_im = hi_im.convert("RGB")
                teen_3q_im = views["left_3q"]
            print(f"  {label:24s} nScale={pbr.normal_scale:.3f} tex_dE00={pbr.texture_de00:.3f} build={pbr.build_ms:.0f}ms (cache={pbr.cache_hit})")

        assert teen_full_im is not None and teen_3q_im is not None
        # Cheek/nose/eye close-up crop from 1024px teen render
        crop = teen_full_im.crop((310, 290, 714, 694)).resize((512, 512), Image.Resampling.LANCZOS)
        age_tiles.append(_stamp_label(crop, ["Teen Cheek Close-up (2K Skin)", "Verify zero orange-peel lumps"]))
        age_tiles.append(_stamp_label(teen_3q_im, ["Teen Female 3/4 View", "Check M_Face <-> M_BackHead seam"]))

        out_ages = GRIDS_DIR / "ict_phase3_skin_ages.png"
        _compose_grid(age_tiles, cols=4, rows=2, tile_size=512).save(out_ages)
        print(f"Saved {out_ages}")

        # 2. Monk 1-10 Calibration Contact Sheet
        print("2. Rendering Monk 1-10 calibration sheet...")
        monk_tiles: List[Image.Image] = []
        tex_des: List[float] = []
        ren_des: List[float] = []
        adult_shape = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)

        for tone in MonkSkinTone:
            schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
            pbr = compose_ict_skin_pbr(schema, age_years=28.0, use_cache=True)
            export_ict_skin_preview_glb(
                tmp_glb,
                pbr,
                model=model,
                verts_cm=adult_shape.verts_cm,
                iris_scale=adult_shape.iris_scale_factor,
                sss_enabled=True,
            )
            capture_glb_png(tmp_glb, tmp_png, size=512, view="front")
            with Image.open(tmp_png) as im:
                rgb_im = im.convert("RGB")
            ren_de00, ren_lab = measure_rendered_cheek_de00(rgb_im, model, adult_shape.verts_cm, tone)
            tex_des.append(pbr.texture_de00)
            ren_des.append(ren_de00)
            monk_tiles.append(
                _stamp_label(
                    rgb_im,
                    [f"{tone.value.upper()}", f"tex dE00={pbr.texture_de00:.2f}  ren dE00={ren_de00:.2f}"],
                )
            )
            print(
                f"  {tone.value:8s} tex_dE00={pbr.texture_de00:.3f}  ren_dE00={ren_de00:.2f}  "
                f"target_L={pbr.target_lab[0]:.1f} ren_L={ren_lab[0]:.1f} "
                f"(da={ren_lab[1]-pbr.target_lab[1]:+.1f} db={ren_lab[2]-pbr.target_lab[2]:+.1f})"
            )

        print(
            f"Monk 1-10 Summary: tex_mean={np.mean(tex_des):.3f} tex_max={np.max(tex_des):.3f} | "
            f"ren_mean={np.mean(ren_des):.2f} ren_max={np.max(ren_des):.2f}"
        )
        out_monk = GRIDS_DIR / "ict_phase3_monk10.png"
        _compose_grid(monk_tiles, cols=5, rows=2, tile_size=512).save(out_monk)
        print(f"Saved {out_monk}")

        # 3. SSS OFF vs SSS ON 3/4 comparison (Teen Female & Adult Male)
        print("3. Rendering SSS OFF vs SSS ON comparison...")
        sss_tiles: List[Image.Image] = []
        for label, sex, ag, yrs, tone in (
            ("Teen Female", Sex.FEMALE, AgeGroup.ADOLESCENT, 15.5, MonkSkinTone.MONK_03),
            ("Adult Male", Sex.MALE, AgeGroup.ADULT, 30.0, MonkSkinTone.MONK_05),
        ):
            schema = TraitSchema(sex=sex, age=ag, age_years=yrs, skin_tone=tone)
            shape = evaluate_demographic_shape(model, sex=sex.value, age_group=ag.value, age_years=yrs)
            pbr = compose_ict_skin_pbr(schema, age_years=yrs, use_cache=True)
            for sss_flag in (False, True):
                export_ict_skin_preview_glb(
                    tmp_glb,
                    pbr,
                    model=model,
                    verts_cm=shape.verts_cm,
                    iris_scale=shape.iris_scale_factor,
                    sss_enabled=sss_flag,
                )
                views = capture_glb_multiview(tmp_glb, views=("left_3q",), size=512)
                tag = "SSS ON" if sss_flag else "SSS OFF"
                sss_tiles.append(_stamp_label(views["left_3q"], [f"{label} - {tag}", f"sssStrength={pbr.sss_strength if sss_flag else 0.0:.2f}"]))

        out_sss = GRIDS_DIR / "ict_phase3_sss_compare.png"
        _compose_grid(sss_tiles, cols=2, rows=2, tile_size=512).save(out_sss)
        print(f"Saved {out_sss}")

        # 4. Headless WebGL2 FPS Benchmark (2K skin + SSS shader)
        print("4. Running WebGL2 FPS benchmark (1024px, 90 frames, 2K skin + SSS)...")
        fps_res = benchmark_glb_fps(tmp_glb, size=1024, frames=90, view="front")
        print(f"  FPS Benchmark: {fps_res}")

    shutdown_web_capture()


if __name__ == "__main__":
    main()
