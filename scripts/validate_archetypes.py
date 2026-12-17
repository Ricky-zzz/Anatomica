"""Validate Arm 2 demographic readability across 9 human life-stage archetypes.

Renders FLAME-native frontal PNGs + computes geometry metrics directly
from the v2 sculpt pipeline (jaw width, neck width, cranial-to-face ratio)
so demographic separation claims are numeric, not vibes.

Usage:
    .venv\\Scripts\\python.exe scripts/validate_archetypes.py
Outputs:
    results/archetypes/<name>.png + .glb
    results/archetypes/grid.png (9-up grid)
    results/archetypes/metrics.json
"""

from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame import (
    apply_base_betas_and_normalize,
    apply_dimorphic_sculpt,
    apply_geriatric_sculpt,
    apply_neoteny_sculpt,
    load_flame_masks,
    load_flame_model,
)
from src.renderers.parametric import ParametricRenderer
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

ARCHETYPES = [
    ("infant_neutral", Sex.FEMALE, AgeGroup.INFANT, 0.8),
    ("child_female", Sex.FEMALE, AgeGroup.CHILD, 7.0),
    ("child_male", Sex.MALE, AgeGroup.CHILD, 7.0),
    ("adolescent_female", Sex.FEMALE, AgeGroup.ADOLESCENT, 15.0),
    ("adolescent_male", Sex.MALE, AgeGroup.ADOLESCENT, 15.0),
    ("adult_female", Sex.FEMALE, AgeGroup.ADULT, 35.0),
    ("adult_male", Sex.MALE, AgeGroup.ADULT, 35.0),
    ("geriatric_female", Sex.FEMALE, AgeGroup.GERIATRIC, 76.0),
    ("geriatric_male", Sex.MALE, AgeGroup.GERIATRIC, 76.0),
]

OUT = Path("results/archetypes")
OUT.mkdir(parents=True, exist_ok=True)


def sculpted_verts(renderer: ParametricRenderer, schema: TraitSchema):
    """Run the exact v2 5k sculpt vertex pipeline, return verts + masks."""
    flame_file = renderer._resolve_flame_path()
    flame_data = load_flame_model(flame_file)
    masks = load_flame_masks(flame_file.parent)
    params = renderer.map_schema_to_parameters(schema)
    verts, age_years, maturity, geriatric_strength = apply_base_betas_and_normalize(
        flame_data, masks, schema, params
    )
    verts = apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
    verts = apply_dimorphic_sculpt(
        verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0))
    )
    verts = apply_geriatric_sculpt(verts, None, masks, geriatric_strength)
    return verts, masks


def metrics_for(verts: np.ndarray, masks=None):
    v = verts
    if masks is not None and "face" in masks:
        v = verts[np.asarray(masks["face"])]
    v = v[v[:, 2] > 0.0]
    jaw_band = v[(v[:, 1] > -0.38) & (v[:, 1] < -0.08)]
    jaw_width = float(jaw_band[:, 0].max() - jaw_band[:, 0].min()) if len(jaw_band) else 0.0
    neck_width = (
        float(np.ptp(verts[np.asarray(masks["neck"]), 0]))
        if masks is not None and "neck" in masks
        else 0.0
    )
    el = verts[np.asarray(masks["left_eyeball"])].mean(axis=0)
    er = verts[np.asarray(masks["right_eyeball"])].mean(axis=0)
    eye_y = 0.5 * (float(el[1]) + float(er[1]))
    top_y = float(verts[:, 1].max())
    chin_y = float(v[:, 1].min())
    cranium_ratio = (top_y - eye_y) / max(eye_y - chin_y, 1e-4)
    return {
        "jaw_width": round(jaw_width, 4),
        "neck_width": round(neck_width, 4),
        "cranium_ratio": round(cranium_ratio, 4),
        "cranium_top_y": round(top_y, 4),
        "chin_bottom_y": round(float(verts[:, 1].min()), 4),
        "face_height": round(float(verts[:, 1].max() - verts[:, 1].min()), 4),
    }


def main():
    renderer = ParametricRenderer()
    all_metrics = {}
    thumbs = []
    for name, sex, age, years in ARCHETYPES:
        schema = TraitSchema(
            sex=sex, age=age, age_years=years, skin_tone=MonkSkinTone.MONK_04, signs=[]
        )
        out_png = OUT / f"{name}.png"
        res = renderer.render(schema, out_png)
        verts, masks = sculpted_verts(renderer, schema)
        m = metrics_for(verts, masks)
        m["is_flame_native"] = bool(res.metadata.get("is_flame_native"))
        m["is_schematic"] = bool(res.metadata.get("is_schematic"))
        all_metrics[name] = m
        print(
            f"{name}: jaw={m['jaw_width']} neck={m['neck_width']} "
            f"cranium_ratio={m['cranium_ratio']} topY={m['cranium_top_y']} flame={m['is_flame_native']}"
        )
        thumbs.append(Image.open(out_png).convert("RGB").resize((256, 256)))

    grid = Image.new("RGB", (256 * len(ARCHETYPES), 256 + 30), (244, 246, 250))
    d = ImageDraw.Draw(grid)
    for i, (thumb, (name, _, _, _)) in enumerate(zip(thumbs, ARCHETYPES)):
        grid.paste(thumb, (i * 256, 30))
        d.text((i * 256 + 8, 8), name, fill=(20, 20, 20))
    grid.save(OUT / "grid.png")
    with open(OUT / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    am, af = all_metrics["adult_male"]["jaw_width"], all_metrics["adult_female"]["jaw_width"]
    inf_cr = all_metrics["infant_neutral"]["cranium_ratio"]
    ad_cr = all_metrics["adult_female"]["cranium_ratio"]
    print(f"\nAdult M jaw ({am}) > Adult F jaw ({af}): {am > af} (delta={am - af:.4f})")
    print(f"Infant cranium_ratio ({inf_cr}) > Adult F ({ad_cr}): {inf_cr > ad_cr}")
    print("Wrote results/archetypes/grid.png + metrics.json")


if __name__ == "__main__":
    main()
