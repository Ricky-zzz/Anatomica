"""Plan 3 (v4) Phase 2 tests: dual-pass hair cards, scalp-hug fit, forehead AO & beards."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
import pygltflib
import pytest
from scipy.spatial import cKDTree
import trimesh

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import ciede2000, srgb_to_lab
from src.renderers.ict import (
    ICT_ATTACHMENTS_TEX_DIR,
    ICT_BEARD_MESH_STYLES,
    ICT_BEARD_STYLES,
    ICT_HAIR_STYLES,
    ICT_SKIN_ASSETS_DIR,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    infer_hair_appearance,
    load_ict_attachment,
    load_ict_model,
)
from src.renderers.web_capture import benchmark_glb_fps, capture_glb_png
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

requires_ict_v4_p2 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT model, 2K skin assets, or Phase 2 hair/beard attachments not available",
)


def _skin_tree_and_normals(model, verts_cm: np.ndarray):
    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    pts = verts_cm[skin_ids]
    nrm = model.compute_welded_skin_normals(verts_cm)[skin_ids]
    return cKDTree(pts), pts, nrm


@requires_ict_v4_p2
def test_phase2_atlases_hair_and_beard_packs_and_rgb_roughness():
    model = load_ict_model()
    v_neutral = model.v_neutral

    # Procedural 1024x1024 multi-strand atlases (RGB roughness with shift jitter in B channel)
    for prefix in ("hair_card_v4", "beard_v4"):
        dp = ICT_ATTACHMENTS_TEX_DIR / f"{prefix}_diffuse.png"
        np_p = ICT_ATTACHMENTS_TEX_DIR / f"{prefix}_normal.png"
        rp = ICT_ATTACHMENTS_TEX_DIR / f"{prefix}_roughness.png"
        assert dp.exists() and np_p.exists() and rp.exists()
        with Image.open(dp) as im:
            assert im.size == (1024, 1024) and im.mode == "RGBA"
            arr = np.asarray(im, dtype=np.float32) / 255.0
            a = arr[..., 3]
            min_cov = 0.25 if prefix == "hair_card_v4" else 0.14
            assert float((a > 0.5).mean()) > min_cov and float((a < 0.05).mean()) > 0.15
            vis = a > 0.35
            luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            assert float(np.percentile(luma[vis], 95) - np.percentile(luma[vis], 50)) > 0.12, (
                f"{prefix} diffuse lacks visible strand highlight contrast"
            )
        with Image.open(rp) as im:
            assert im.size == (1024, 1024) and im.mode == "RGB"
            r_arr = np.asarray(im, dtype=np.float32)
            assert float(r_arr[..., 2].std()) > 18.0, f"{prefix} roughness.b lacks shift jitter"

    # All 9 hairstyles + RGB roughness + wisp layers (except infant_wispy)
    assert len(ICT_HAIR_STYLES) == 9
    assert "wavy_layered" in ICT_HAIR_STYLES and "swept_medium" in ICT_HAIR_STYLES
    for st in ICT_HAIR_STYLES:
        att = load_ict_attachment(f"hair_{st}")
        pts = att.evaluate(v_neutral)
        assert not np.any(np.isnan(pts))
        assert att.uv is not None and att.uv.shape == (len(pts), 2)
        if st != "infant_wispy":
            assert att.wisp_layer is not None, f"Missing wisp layer on {st}"
            wpts = att.wisp_layer.evaluate(v_neutral)
            assert len(wpts) > 200 and not np.any(np.isnan(wpts))
        with Image.open(ICT_ATTACHMENTS_TEX_DIR / f"hair_{st}_roughness.png") as im:
            assert im.mode == "RGB", f"hair_{st}_roughness.png must be 3-channel RGB"
            assert float(np.asarray(im, dtype=np.float32)[..., 2].std()) > 15.0

    # 3 beard card meshes
    assert ICT_BEARD_STYLES == ("none", "stubble", "short", "goatee", "full")
    for bd in ICT_BEARD_MESH_STYLES:
        att = load_ict_attachment(f"beard_{bd}")
        pts = att.evaluate(v_neutral)
        assert len(pts) > 2000 and not np.any(np.isnan(pts))
        assert att.part_type == "beard"
        assert att.uv is not None and att.uv.shape == (len(pts), 2)


@requires_ict_v4_p2
def test_phase2_hair_ao_and_stubble_zero_spill_on_cheek_ref():
    cheek_ref = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "cheek_ref.png").convert("L")) > 127
    masks_dir = ICT_SKIN_ASSETS_DIR / "masks"

    for st in ICT_HAIR_STYLES:
        p = masks_dir / f"hair_ao_{st}.png"
        assert p.exists(), f"Missing {p}"
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        assert arr.shape == (2048, 2048)
        assert float(arr.max()) > 0.25, f"hair_ao_{st}.png looks empty"
        assert float(arr[cheek_ref].max()) < 0.005, f"hair_ao_{st}.png spills onto cheek_ref"

    for fn in ("stubble_light.png", "stubble_full.png", "stubble_goatee.png"):
        p = masks_dir / fn
        assert p.exists(), f"Missing {p}"
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0
        assert arr.shape == (2048, 2048)
        assert float(arr.max()) > 0.45
        assert float(arr[cheek_ref].max()) < 0.005, f"{fn} spills onto cheek_ref"


@requires_ict_v4_p2
def test_phase2_forehead_temple_scalp_hug_no_floating_visor():
    model = load_ict_model()
    v_neutral = model.v_neutral
    tree, skin_pts, skin_n = _skin_tree_and_normals(model, v_neutral)

    p95_limits = {
        "ponytail": 0.65,
        "short": 0.75,
        "receding": 0.70,
        "long": 0.65,
        "bob": 0.65,
        "curly": 1.00,
        "infant_wispy": 0.35,
        "wavy_layered": 0.75,
        "swept_medium": 0.85,
    }
    for st, lim in p95_limits.items():
        att = load_ict_attachment(f"hair_{st}")
        hp = att.evaluate(v_neutral)
        d, nn = tree.query(hp, k=1)
        sd = np.sum((hp - skin_pts[nn]) * skin_n[nn], axis=1)
        fh = (hp[:, 2] > 4.6) & (hp[:, 1] > 6.2) & (d < 4.5)
        assert fh.any(), f"No forehead vertices found for {st}"
        p95 = float(np.percentile(sd[fh], 95))
        assert p95 < lim, f"{st} forehead gap p95={p95:.2f} cm >= {lim:.2f} cm (hovering visor!)"


@requires_ict_v4_p2
def test_phase2_beard_jaw_open_coherence_and_hair_static():
    model = load_ict_model()
    v_neutral = model.v_neutral
    d_jaw = model.get_expression_delta("jawOpen", 1.0)
    v_open = v_neutral + d_jaw
    face_orig = model.submeshes["M_Face"].orig_v
    face_tree_open = cKDTree(v_open[face_orig])
    face_n_open = model.compute_welded_skin_normals(v_open)[face_orig]

    for bd in ICT_BEARD_MESH_STYLES:
        att = load_ict_attachment(f"beard_{bd}")
        p0 = att.evaluate(v_neutral)
        p1 = att.evaluate(v_open)
        dy = p1[:, 1] - p0[:, 1]

        # Chin/mandible cards move downward with jaw
        chin_mask = p0[:, 1] < -5.2
        assert chin_mask.any()
        assert float(dy[chin_mask].mean()) < -1.4, f"{bd} chin did not track jaw_open: {dy[chin_mask].mean():.2f}"

        # Upper-lip mustache cards stay anchored near maxilla (no taffy stretch across lips)
        must_mask = (p0[:, 1] > -2.55) & (np.abs(p0[:, 0]) < 2.6) & (p0[:, 2] > 10.2)
        if must_mask.any():
            assert abs(float(dy[must_mask].mean())) < 0.65, f"{bd} mustache dragged with jaw: {dy[must_mask].mean():.2f}"

        # Zero chin clipping under jaw_open=1.0
        dists, nn = face_tree_open.query(p1[chin_mask], k=1)
        sd = np.sum((p1[chin_mask] - v_open[face_orig][nn]) * face_n_open[nn], axis=1)
        assert float(np.percentile(sd, 5)) > -0.15, f"{bd} clipped into chin on jaw_open: p5={np.percentile(sd, 5):.3f}"


@requires_ict_v4_p2
def test_phase2_prompt_inference_and_parametric_overrides():
    s_teen_f = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03)
    assert infer_hair_appearance(s_teen_f)["hair_style"] == "wavy_layered"
    assert infer_hair_appearance(s_teen_f)["beard_style"] == "none"

    s_ad_m = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05)
    assert infer_hair_appearance(s_ad_m)["hair_style"] == "swept_medium"
    assert infer_hair_appearance(s_ad_m)["beard_style"] == "none"

    s_prompt = TraitSchema(
        sex=Sex.MALE,
        age=AgeGroup.ADULT,
        age_years=38.0,
        skin_tone=MonkSkinTone.MONK_04,
        raw_input="middle-aged man with a short beard and messy stubble",
    )
    assert infer_hair_appearance(s_prompt)["beard_style"] == "stubble"

    s_prompt_full = TraitSchema(
        sex=Sex.MALE,
        age=AgeGroup.ADULT,
        age_years=40.0,
        skin_tone=MonkSkinTone.MONK_05,
        raw_input="adult male with a full beard",
    )
    assert infer_hair_appearance(s_prompt_full)["beard_style"] == "full"

    s_ov = TraitSchema(
        sex=Sex.MALE,
        age=AgeGroup.ADULT,
        age_years=32.0,
        skin_tone=MonkSkinTone.MONK_05,
        parametric_overrides={
            "hair_style": "short",
            "hair_color": "auburn",
            "beard_style": "goatee",
            "beard_color": "dark_espresso",
        },
    )
    g = infer_hair_appearance(s_ov)
    assert g["hair_style"] == "short"
    assert g["hair_color_key"] == "auburn"
    assert g["beard_style"] == "goatee"
    assert g["beard_color_key"] == "dark_espresso"


@requires_ict_v4_p2
def test_phase2_monk_1_to_10_texture_accuracy_across_hair_and_beards():
    for tone in MonkSkinTone:
        sc = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(
            sc,
            age_years=32.0,
            use_cache=False,
            hair_style="swept_medium",
            hair_color_rgb=(36, 28, 24),
            hairline_style="full",
            beard_style="full",
            beard_color_rgb=(36, 28, 24),
            brow_variant="male",
            brow_color_rgb=(28, 22, 18),
            brow_shadow_strength=0.50,
            lashline_strength=0.58,
            lash_color_rgb=(16, 12, 12),
        )
        assert pbr.texture_de00 < 0.5, f"{tone.value} with swept_medium+full beard drifted dE00={pbr.texture_de00:.3f}"


@requires_ict_v4_p2
def test_phase2_dual_pass_webgl2_render_zero_drift_and_fps(tmp_path: Path):
    model = load_ict_model()
    sc = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05, skin_tone_specified=True)
    shape = evaluate_demographic_shape(model, schema=sc)
    glb_path = tmp_path / "phase2_male_beard.glb"
    info = export_ict_character_preview_glb(
        glb_path,
        sc,
        model=model,
        hair_style="swept_medium",
        beard_style="full",
        include_shirt=True,
        include_morphs=True,
    )
    assert info["hair_style"] == "swept_medium"
    assert info["beard_style"] == "full"

    # Zero vertex drift on M_Face
    loaded = trimesh.load(glb_path, process=False)
    v_face_glb = np.asarray(loaded.geometry[loaded.graph["M_Face"][1]].vertices, dtype=np.float32)
    v_face_ref, _, _, _ = model.extract_submesh("M_Face", verts_cm=shape.verts_cm, viewer_space=True)
    assert float(np.max(np.abs(v_face_glb - v_face_ref))) == 0.0

    # Hair nodes strictly static (0 morph targets); beard_cards carries jaw_open
    gltf = pygltflib.GLTF2.load(str(glb_path))
    by_node = {n.name: gltf.meshes[n.mesh] for n in gltf.nodes if n.mesh is not None}
    assert "hair_cards" in by_node and "hair_flyaway_cards" in by_node and "beard_cards" in by_node
    assert not (by_node["hair_cards"].primitives[0].targets or [])
    assert not (by_node["hair_flyaway_cards"].primitives[0].targets or [])
    assert "jaw_open" in ((by_node["beard_cards"].extras or {}).get("targetNames") or [])

    # Capture + Dual-Pass WebGL2 FPS benchmark (>= 55 FPS, zero shader errors)
    cap = capture_glb_png(glb_path, tmp_path / "p2_studio.png", size=512, view="angle", lighting_mode="studio")
    assert cap["shader_errors"] == [], f"Shader errors: {cap['shader_errors']}"
    assert "hair_cards_wisps" in cap["parts"]
    assert "beard_cards_wisps" in cap["parts"]

    fps = benchmark_glb_fps(glb_path, size=1024, frames=60, view="front", lighting_mode="studio")
    assert fps["shaderErrors"] == [], f"FPS benchmark shader errors: {fps['shaderErrors']}"
    assert fps["fps"] >= 55.0, f"Dual-pass Studio FPS too low: {fps}"
