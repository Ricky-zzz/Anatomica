"""Render the Plan 2 Phase 2 9-archetype demographic contact sheet + ethnicity/BMI sheet in Three.js r169.

Generates:
  - results/grids/ict_phase2_archetypes_front.png  (3x3 contact sheet: infant -> elderly, M/F, front view)
  - results/grids/ict_phase2_archetypes_3q.png     (3x3 contact sheet: infant -> elderly, M/F, 3/4 view)
  - results/grids/ict_phase2_ethnicity_bmi.png     (2x4 contact sheet: 4 ethnic bases + 3 BMI levels + neutral)

Usage:
    .venv\\Scripts\\python.exe scripts/render_ict_archetypes.py
    .venv\\Scripts\\python.exe scripts/render_ict_archetypes.py --tile-size 512 --skip-extras
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.ict import (
    evaluate_demographic_shape,
    export_phase1_preview_glb,
    load_ict_model,
)
from src.renderers.web_capture import capture_glb_multiview, shutdown_web_capture

GRIDS_DIR = BASE_DIR / "results" / "grids"

# Exact 9 archetypes specified in plan2.md Phase 2 Work Item 3
ARCHETYPE_SPECS: Tuple[Dict[str, Any], ...] = (
    {"id": "infant", "label": "Infant (10 mo)", "sex": "female", "age_group": "infant", "age_years": 0.8},
    {"id": "child", "label": "Child (7 yr)", "sex": "female", "age_group": "child", "age_years": 7.0},
    {"id": "teen_female", "label": "Teen Female (15 yr)", "sex": "female", "age_group": "adolescent", "age_years": 15.5},
    {"id": "teen_male", "label": "Teen Male (16 yr)", "sex": "male", "age_group": "adolescent", "age_years": 16.0},
    {"id": "adult_female", "label": "Adult Female (28 yr)", "sex": "female", "age_group": "adult", "age_years": 28.0},
    {"id": "adult_male", "label": "Adult Male (30 yr)", "sex": "male", "age_group": "adult", "age_years": 30.0},
    {"id": "middle_female", "label": "Middle Female (50 yr)", "sex": "female", "age_group": "adult", "age_years": 50.0},
    {"id": "elderly_female", "label": "Elderly Female (76 yr)", "sex": "female", "age_group": "geriatric", "age_years": 76.0},
    {"id": "elderly_male", "label": "Elderly Male (76 yr)", "sex": "male", "age_group": "geriatric", "age_years": 76.0},
)

ETHNICITY_BMI_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "label": "SE/East Asian (Adult F)",
        "sex": "female",
        "age_group": "adult",
        "age_years": 26.0,
        "ethnicity": "southeast_east_asian",
        "bmi_offset": 0.0,
        "skin_rgb": (222, 182, 148),
    },
    {
        "label": "Caucasian (Adult F)",
        "sex": "female",
        "age_group": "adult",
        "age_years": 26.0,
        "ethnicity": "caucasian",
        "bmi_offset": 0.0,
        "skin_rgb": (236, 200, 176),
    },
    {
        "label": "African (Adult F)",
        "sex": "female",
        "age_group": "adult",
        "age_years": 26.0,
        "ethnicity": "african",
        "bmi_offset": 0.0,
        "skin_rgb": (118, 78, 56),
    },
    {
        "label": "Hispanic/S.Asian (Adult F)",
        "sex": "female",
        "age_group": "adult",
        "age_years": 26.0,
        "ethnicity": "hispanic_south_asian",
        "bmi_offset": 0.0,
        "skin_rgb": (196, 146, 108),
    },
    {
        "label": "BMI Underweight (-0.9)",
        "sex": "male",
        "age_group": "adult",
        "age_years": 32.0,
        "ethnicity": "neutral",
        "bmi_offset": -0.9,
        "skin_rgb": (218, 174, 142),
    },
    {
        "label": "BMI Healthy (0.0)",
        "sex": "male",
        "age_group": "adult",
        "age_years": 32.0,
        "ethnicity": "neutral",
        "bmi_offset": 0.0,
        "skin_rgb": (218, 174, 142),
    },
    {
        "label": "BMI High (+0.85)",
        "sex": "male",
        "age_group": "adult",
        "age_years": 32.0,
        "ethnicity": "neutral",
        "bmi_offset": 0.85,
        "skin_rgb": (218, 174, 142),
    },
    {
        "label": "Teen F (SE Asian, jawOpen)",
        "sex": "female",
        "age_group": "adolescent",
        "age_years": 15.5,
        "ethnicity": "southeast_east_asian",
        "bmi_offset": 0.0,
        "skin_rgb": (222, 182, 148),
        "extra_expr": {"jawOpen": 0.65},
    },
)


def _stamp_label(im: Image.Image, text: str) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    box_w = min(out.width - 16, max(190, len(text) * 8 + 26))
    draw.rectangle([10, 10, 10 + box_w, 38], fill=(24, 24, 27))
    draw.text((18, 18), text, fill=(250, 250, 250))
    return out


def _compose_grid(tiles: List[Image.Image], cols: int, rows: int, tile_size: int) -> Image.Image:
    grid = Image.new("RGB", (cols * tile_size, rows * tile_size), (244, 246, 250))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % cols) * tile_size, (i // cols) * tile_size))
    return grid


def render_archetypes(tile_size: int = 512, include_extras: bool = True) -> Dict[str, Path]:
    GRIDS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_ict_model()
    outputs: Dict[str, Path] = {}

    front_tiles: List[Image.Image] = []
    q3_tiles: List[Image.Image] = []

    with tempfile.TemporaryDirectory(prefix="ict_p2_arch_") as tmp_dir:
        tmp_glb = Path(tmp_dir) / "archetype.glb"

        for spec in ARCHETYPE_SPECS:
            res = evaluate_demographic_shape(
                model,
                sex=spec["sex"],
                age_group=spec["age_group"],
                age_years=spec["age_years"],
            )
            export_phase1_preview_glb(
                tmp_glb,
                model=model,
                verts_cm=res.verts_cm,
                iris_scale=res.iris_scale_factor,
            )
            views = capture_glb_multiview(tmp_glb, views=("front", "left_3q"), size=tile_size)
            front_tiles.append(_stamp_label(views["front"], spec["label"]))
            q3_tiles.append(_stamp_label(views["left_3q"], spec["label"]))
            print(
                f"  rendered {spec['id']:15s}: ped={res.pediatric_strength:.2f} "
                f"ger={res.geriatric_strength:.2f} iris={res.iris_scale_factor:.2f}"
            )

        out_front = GRIDS_DIR / "ict_phase2_archetypes_front.png"
        out_3q = GRIDS_DIR / "ict_phase2_archetypes_3q.png"
        _compose_grid(front_tiles, cols=3, rows=3, tile_size=tile_size).save(out_front)
        _compose_grid(q3_tiles, cols=3, rows=3, tile_size=tile_size).save(out_3q)
        outputs["front"] = out_front
        outputs["3q"] = out_3q

        if include_extras:
            extra_tiles: List[Image.Image] = []
            for spec in ETHNICITY_BMI_SPECS:
                res = evaluate_demographic_shape(
                    model,
                    sex=spec["sex"],
                    age_group=spec["age_group"],
                    age_years=spec["age_years"],
                    ethnicity=spec["ethnicity"],
                    bmi_offset=spec["bmi_offset"],
                )
                v_cm = res.verts_cm
                if spec.get("extra_expr"):
                    v_cm = (v_cm + model.combine_expression_deltas(spec["extra_expr"])).astype("float32")
                export_phase1_preview_glb(
                    tmp_glb,
                    model=model,
                    skin_rgb=spec["skin_rgb"],
                    verts_cm=v_cm,
                    iris_scale=res.iris_scale_factor,
                )
                views = capture_glb_multiview(tmp_glb, views=("front",), size=tile_size)
                extra_tiles.append(_stamp_label(views["front"], spec["label"]))
            out_extra = GRIDS_DIR / "ict_phase2_ethnicity_bmi.png"
            _compose_grid(extra_tiles, cols=4, rows=2, tile_size=tile_size).save(out_extra)
            outputs["ethnicity_bmi"] = out_extra

    shutdown_web_capture()
    for key, p in outputs.items():
        print(f"Saved {key}: {p}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Phase 2 9-archetype demographic contact sheets.")
    parser.add_argument("--tile-size", type=int, default=512, help="Per-tile square pixel resolution.")
    parser.add_argument("--skip-extras", action="store_true", help="Skip ethnicity/BMI contact sheet.")
    args = parser.parse_args()
    render_archetypes(tile_size=args.tile_size, include_extras=not args.skip_extras)


if __name__ == "__main__":
    main()
