"""Validate Arm 2 demographic readability across 7 archetypes.

Renders FLAME-native frontal PNGs + computes geometry metrics directly
from the sculpt pipeline (jaw width, cranial height, lower-face height)
so pre-oral claims are numeric, not vibes.

Usage:
    .venv\\Scripts\\python.exe scripts/validate_archetypes.py
Outputs:
    results/archetypes/<name>.png + .glb
    results/archetypes/grid.png (7-up for Dr. Evan trial)
    results/archetypes/metrics.json
"""
from pathlib import Path
import sys
import json
import pickle
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PIL import Image

from src.schema.trait_schema import TraitSchema, Sex, AgeGroup, MonkSkinTone
from src.renderers.parametric import ParametricRenderer

ARCHETYPES = [
    ("infant_neutral", Sex.FEMALE, AgeGroup.INFANT, 0.8),
    ("child_female", Sex.FEMALE, AgeGroup.CHILD, 7.0),
    ("child_male", Sex.MALE, AgeGroup.CHILD, 7.0),
    ("adult_female", Sex.FEMALE, AgeGroup.ADULT, 35.0),
    ("adult_male", Sex.MALE, AgeGroup.ADULT, 35.0),
    ("geriatric_female", Sex.FEMALE, AgeGroup.GERIATRIC, 76.0),
    ("geriatric_male", Sex.MALE, AgeGroup.GERIATRIC, 76.0),
]

OUT = Path("results/archetypes")
OUT.mkdir(parents=True, exist_ok=True)


def sculpted_verts(renderer: ParametricRenderer, schema: TraitSchema):
    """Re-run the exact _build_flame_scene vertex pipeline, return verts + masks."""
    flame_file = renderer._resolve_flame_path()
    with open(flame_file, "rb") as f:
        flame_data = pickle.load(f, encoding="latin1")
    masks = renderer._load_flame_masks(flame_file.parent)
    v_template = np.asarray(flame_data["v_template"], dtype=np.float64)
    shapedirs = np.asarray(flame_data["shapedirs"], dtype=np.float64)
    params = renderer.map_schema_to_parameters(schema)
    verts = v_template.copy()
    age_years = float(params.get("age_years", 35.0))
    maturity = float(np.clip(
        renderer._maturity_factor(age_years) * float(params.get("dimorphism_boost", 1.0)), 0.0, 1.2))
    geriatric_strength = float(
        renderer._geriatric_factor(age_years, schema.age.value) * float(params.get("aging_boost", 1.0)))
    betas = np.zeros(min(shapedirs.shape[-1], 300), dtype=np.float64)
    if schema.sex.value == "male":
        betas[2] = 0.12 * maturity
    elif schema.sex.value == "female":
        betas[2] = -0.12 * maturity
        betas[7] = 0.08 * maturity
    if schema.age.value == "child" or (6.0 <= age_years < 12.0):
        betas[1] = 0.12
    elif schema.age.value == "infant" or age_years < 3.0:
        betas[1] = 0.15
        betas[4] = 0.08
    verts += np.tensordot(shapedirs[:, :, : len(betas)], betas, axes=([2], [0]))
    neutral_scale = 2.25 / max(float(np.ptp(v_template[:, 1])), 1e-6)
    verts *= neutral_scale
    core_idx = np.unique(np.concatenate([masks["face"], masks["scalp"]]))
    center = verts[core_idx].mean(axis=0)
    center[1] -= 0.04
    center[2] -= 0.12
    verts -= center
    # Same order as renderer: neoteny -> dimorphism -> geriatric (colors dummy)
    dummy_colors = np.zeros((len(verts), 4))
    verts = renderer._apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
    verts = renderer._apply_dimorphic_sculpt(
        verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0)))
    verts = renderer._apply_geriatric_sculpt(verts, dummy_colors, masks, geriatric_strength)
    return verts, masks


def metrics_for(verts: np.ndarray, masks=None):
    # Scaled coords: jaw angle y≈-0.22, lips y=-0.30 — band captures gonial width.
    # Restrict to face mask + front (z>0) so ears (x=±0.54, static) don't dominate.
    v = verts
    if masks is not None and "face" in masks:
        v = verts[np.asarray(masks["face"])]
    v = v[v[:, 2] > 0.0]
    jaw_band = v[(v[:, 1] > -0.38) & (v[:, 1] < -0.08)]
    jaw_width = float(jaw_band[:, 0].max() - jaw_band[:, 0].min()) if len(jaw_band) else 0.0
    return {
        "jaw_width": round(jaw_width, 4),
        "cranium_top_y": round(float(verts[:, 1].max()), 4),
        "chin_bottom_y": round(float(verts[:, 1].min()), 4),
        "face_height": round(float(verts[:, 1].max() - verts[:, 1].min()), 4),
    }


def main():
    renderer = ParametricRenderer()
    all_metrics = {}
    thumbs = []
    for name, sex, age, years in ARCHETYPES:
        schema = TraitSchema(sex=sex, age=age, age_years=years,
                             skin_tone=MonkSkinTone.MONK_04, signs=[])
        out_png = OUT / f"{name}.png"
        res = renderer.render(schema, out_png)
        verts, masks = sculpted_verts(renderer, schema)
        m = metrics_for(verts, masks)
        m["is_flame_native"] = bool(res.metadata.get("is_flame_native"))
        m["is_schematic"] = bool(res.metadata.get("is_schematic"))
        all_metrics[name] = m
        print(f"{name}: jaw={m['jaw_width']} topY={m['cranium_top_y']} "
              f"botY={m['chin_bottom_y']} flame={m['is_flame_native']}")
        thumbs.append(Image.open(out_png).convert("RGB").resize((256, 256)))
    # 7-up grid for Dr. Evan trial
    grid = Image.new("RGB", (256 * 7, 256 + 30), (244, 246, 250))
    from PIL import ImageDraw
    d = ImageDraw.Draw(grid)
    for i, (thumb, (name, _, _, _)) in enumerate(zip(thumbs, ARCHETYPES)):
        grid.paste(thumb, (i * 256, 30))
        d.text((i * 256 + 8, 8), name, fill=(20, 20, 20))
    grid.save(OUT / "grid.png")
    with open(OUT / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    # Thesis-ready numeric checks
    am, af = all_metrics["adult_male"]["jaw_width"], all_metrics["adult_female"]["jaw_width"]
    inf_top = all_metrics["infant_neutral"]["cranium_top_y"]
    ad_top = all_metrics["adult_female"]["cranium_top_y"]
    print(f"\nAdult M jaw ({am}) > Adult F jaw ({af}): {am > af} (delta={am - af:.4f})")
    print(f"Infant topY ({inf_top}) >= Adult F topY ({ad_top}): {inf_top >= ad_top}")
    print("Wrote results/archetypes/grid.png + metrics.json")


if __name__ == "__main__":
    main()
