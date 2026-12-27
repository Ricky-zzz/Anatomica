from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import trimesh

from src.renderers.flame.model import MONK_PALETTE, map_schema_to_parameters
from src.renderers.flame.skin_pbr import (
    SKIN_ASSETS_DIR,
    _load_source_assets,
    ciede2000,
    compose_skin_pbr,
    skin_assets_available,
    srgb_to_lab,
)
from src.renderers.parametric import ParametricRenderer
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)

requires_skin_assets = pytest.mark.skipif(
    not (Path("assets/flame/flame2023_Open.pkl").exists() and skin_assets_available()),
    reason="FLAME pickle or 2K baked skin assets not available",
)


@requires_skin_assets
def test_skin_pbr_determinism_and_cache_speed(tmp_path):
    _load_source_assets(1024)
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    params = map_schema_to_parameters(schema)

    cold = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024, use_cache=True, cache_dir=tmp_path)
    assert cold.cache_hit is False
    assert cold.build_ms < 1500.0, f"1K cold build exceeded 1.5s budget: {cold.build_ms} ms"

    warm = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024, use_cache=True, cache_dir=tmp_path)
    assert warm.cache_hit is True
    assert warm.build_ms < 250.0
    assert np.array_equal(np.asarray(cold.albedo), np.asarray(warm.albedo))
    assert np.array_equal(np.asarray(cold.normal), np.asarray(warm.normal))
    assert np.array_equal(np.asarray(cold.metallic_roughness), np.asarray(warm.metallic_roughness))


@requires_skin_assets
def test_skin_pbr_zero_vertex_drift(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.GERIATRIC,
        age_years=76.0,
        skin_tone=MonkSkinTone.MONK_05,
        signs=[
            ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT),
            ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera"),
        ],
    )
    out_pbr = tmp_path / "with_pbr.png"
    out_raw = tmp_path / "no_pbr.png"
    res_pbr = ParametricRenderer(engine="v2", enable_pbr=True).render(schema, out_pbr)
    res_raw = ParametricRenderer(engine="v2", enable_pbr=False).render(schema, out_raw)
    assert res_pbr.metadata.get("pbr_applied") is True
    assert res_raw.metadata.get("pbr_applied") is False

    sc_pbr = trimesh.load(out_pbr.with_suffix(".glb"), process=False)
    sc_raw = trimesh.load(out_raw.with_suffix(".glb"), process=False)
    v_pbr = sc_pbr.geometry[sc_pbr.graph["flame_head"][1]].vertices
    v_raw = sc_raw.geometry[sc_raw.graph["flame_head"][1]].vertices
    assert v_pbr.shape == v_raw.shape
    max_drift = float(np.max(np.abs(v_pbr - v_raw)))
    assert max_drift == 0.0, f"Expected 0.0 mm vertex drift from PBR pass, got {max_drift}"


@requires_skin_assets
def test_monk_albedo_cielab_calibration_all_10_tones(tmp_path):
    with Image.open(SKIN_ASSETS_DIR / "masks" / "cheek_ref.png") as im:
        cheek_ref = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127

    for tone in MonkSkinTone:
        schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=tone)
        params = map_schema_to_parameters(schema)
        pbr = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024, use_cache=False)
        target_rgb = np.array(MONK_PALETTE[tone.value], dtype=np.float32) / 255.0
        target_lab = srgb_to_lab(target_rgb[None, :])[0]
        tex_lab = srgb_to_lab(np.asarray(pbr.albedo, dtype=np.float32)[cheek_ref] / 255.0).mean(axis=0)
        de00 = float(ciede2000(target_lab, tex_lab))
        assert de00 < 1.5, f"{tone.value} cheek texture Delta E00 too high: {de00:.3f}"


@requires_skin_assets
def test_clinical_uv_overlays_wetness_and_wrinkles():
    with Image.open(SKIN_ASSETS_DIR / "masks" / "lips.png") as im:
        lips_m = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127
    with Image.open(SKIN_ASSETS_DIR / "masks" / "cheek_ref.png") as im:
        cheek_m = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127
    with np.load(SKIN_ASSETS_DIR / "uv_pos_lookup.npz", allow_pickle=False) as d:
        xyz = np.asarray(d["xyz"], dtype=np.float32)

    base = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    pbr_base = compose_skin_pbr(base, map_schema_to_parameters(base), geriatric_strength=0.0, resolution=1024, use_cache=False)

    # Cyanosis shifts lip b* negative (bluer)
    cyan = base.model_copy(update={"signs": [ClinicalSign(sign="cyanosis", severity=Severity.MODERATE, region="lips")]})
    pbr_cyan = compose_skin_pbr(cyan, map_schema_to_parameters(cyan), geriatric_strength=0.0, resolution=1024, use_cache=False)
    lab_lip_base = srgb_to_lab(np.asarray(pbr_base.albedo, dtype=np.float32)[lips_m] / 255.0).mean(axis=0)
    lab_lip_cyan = srgb_to_lab(np.asarray(pbr_cyan.albedo, dtype=np.float32)[lips_m] / 255.0).mean(axis=0)
    assert lab_lip_cyan[2] < lab_lip_base[2] - 12.0

    # Jaundice shifts cheek b* positive (yellower)
    jaund = base.model_copy(update={"signs": [ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera")]})
    pbr_jaund = compose_skin_pbr(jaund, map_schema_to_parameters(jaund), geriatric_strength=0.0, resolution=1024, use_cache=False)
    lab_chk_base = srgb_to_lab(np.asarray(pbr_base.albedo, dtype=np.float32)[cheek_m] / 255.0).mean(axis=0)
    lab_chk_jaund = srgb_to_lab(np.asarray(pbr_jaund.albedo, dtype=np.float32)[cheek_m] / 255.0).mean(axis=0)
    assert lab_chk_jaund[2] > lab_chk_base[2] + 5.0

    # Unilateral right epiphora lowers roughness on right cheek track only (X < -0.15)
    epi = base.model_copy(update={"signs": [ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.RIGHT)]})
    pbr_epi = compose_skin_pbr(epi, map_schema_to_parameters(epi), geriatric_strength=0.0, resolution=1024, use_cache=False)
    r_base = np.asarray(pbr_base.metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0
    r_epi = np.asarray(pbr_epi.metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0
    right_track = (xyz[..., 0] < -0.16) & (xyz[..., 0] > -0.24) & (xyz[..., 1] < 0.08) & (xyz[..., 1] > -0.18) & (xyz[..., 2] > 0.12)
    left_track = (xyz[..., 0] > 0.16) & (xyz[..., 0] < 0.24) & (xyz[..., 1] < 0.08) & (xyz[..., 1] > -0.18) & (xyz[..., 2] > 0.12)
    assert float((r_base[right_track] - r_epi[right_track]).mean()) > 0.15
    assert float(np.max(np.abs(r_base[left_track] - r_epi[left_track]))) < 0.01

    # Geriatric normal map has stronger tangent-space XY energy than young adult
    pbr_ger = compose_skin_pbr(base, map_schema_to_parameters(base), geriatric_strength=1.0, resolution=1024, use_cache=False)
    n_base = np.asarray(pbr_base.normal, dtype=np.float32)[:, :, :2] - 128.0
    n_ger = np.asarray(pbr_ger.normal, dtype=np.float32)[:, :, :2] - 128.0
    assert float(np.linalg.norm(n_ger)) > float(np.linalg.norm(n_base)) * 1.15


@requires_skin_assets
def test_v2_glb_embeds_full_pbr_textures(tmp_path):
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04)
    out_png = tmp_path / "pbr_glb.png"
    res = ParametricRenderer(engine="v2").render(schema, out_png)
    assert res.error is None
    assert res.metadata.get("pbr_applied") is True
    glb_bytes = out_png.with_suffix(".glb").read_bytes()
    for tag in (b"baseColorTexture", b"normalTexture", b"metallicRoughnessTexture", b"occlusionTexture"):
        assert tag in glb_bytes, f"Missing {tag} in exported v2 GLB"
