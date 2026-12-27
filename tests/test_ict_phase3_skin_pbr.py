"""Phase 3 unit & integration tests for ICT-FaceKit 2K Skin PBR, CIELAB Monk 1-10, age-gating, and SSS."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import ciede2000, srgb_to_lab
from src.renderers.ict import (
    ICT_SKIN_ASSETS_DIR,
    clear_ict_skin_asset_cache,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_skin_preview_glb,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_model,
    skin_normal_scale_for_age,
)
from src.renderers.web_capture import benchmark_glb_fps, capture_glb_png
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

requires_ict_phase3 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available()),
    reason="ICT model or Blender-baked 2K skin assets not available yet",
)


def _measure_rendered_cheek_de00(im: Image.Image, model, verts_cm: np.ndarray, tone: MonkSkinTone) -> float:
    fsub = model.submeshes["M_Face"]
    xyz_cm = verts_cm[fsub.orig_v]
    chk_mask = (
        (np.abs(xyz_cm[:, 0]) > 2.6)
        & (np.abs(xyz_cm[:, 0]) < 5.0)
        & (xyz_cm[:, 1] > -1.4)
        & (xyz_cm[:, 1] < 1.2)
        & (xyz_cm[:, 2] > 7.8)
    )
    cam_pos = np.array([0.0, -0.04, 3.15], dtype=np.float64)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    size = arr.shape[0]
    pts_v = model.to_viewer_space(xyz_cm[chk_mask]).astype(np.float64)
    rel = pts_v - cam_pos[None, :]
    depth = np.maximum(-rel[:, 2], 1e-6)
    focal = (size * 0.5) / math.tan(math.radians(180.0 / 4.2) * 0.5)
    px = np.clip(np.round(rel[:, 0] / depth * focal + size * 0.5).astype(np.int32), 0, size - 1)
    py = np.clip(np.round(-rel[:, 1] / depth * focal + size * 0.5).astype(np.int32), 0, size - 1)
    patches = [arr[max(0, y - 1) : min(size, y + 2), max(0, x - 1) : min(size, x + 2)].reshape(-1, 3) for x, y in zip(px, py)]
    ren_lab = srgb_to_lab(np.concatenate(patches, axis=0)).mean(axis=0)
    target_lab = srgb_to_lab(np.array(MONK_PALETTE[tone.value], dtype=np.float32)[None, :] / 255.0)[0]
    return float(ciede2000(target_lab, ren_lab))


@requires_ict_phase3
def test_baked_2k_skin_assets_and_sss_map_contrast():
    ao_f = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "ao_face.png").convert("L"), dtype=np.float32) / 255.0
    thick_f = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "thickness_face.png").convert("L"), dtype=np.float32) / 255.0
    curv_f = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "curvature_face.png").convert("L"), dtype=np.float32) / 255.0
    cheek_ref = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "cheek_ref.png").convert("L")) > 127
    ears = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "ears.png").convert("L")) > 127
    lips = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "lips.png").convert("L")) > 127

    assert ao_f.shape == (2048, 2048)
    assert thick_f.shape == (2048, 2048)
    assert curv_f.shape == (2048, 2048)
    assert float(ao_f.min()) >= 0.21
    assert float(ao_f[cheek_ref].mean()) > 0.85
    # Thin features (ears, lips) must be more translucent than thick cheeks
    assert float(thick_f[ears].mean()) > float(thick_f[cheek_ref].mean()) + 0.12
    assert float(thick_f[lips].mean()) > float(thick_f[cheek_ref].mean()) + 0.08
    # Curvature must have real non-flat variance
    assert float(curv_f.std()) > 0.03

    # Verify chromophores are strictly zero-mean on cheek_ref (centered around 128)
    for age_key in ("young", "middle", "old"):
        ch = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / f"chromophore_{age_key}_face.png").convert("RGB"), dtype=np.float32)
        mean_diff = np.max(np.abs(ch[cheek_ref].mean(axis=0) - 128.0))
        assert mean_diff < 1.2, f"chromophore_{age_key}_face drifted from 128 on cheek_ref: {mean_diff:.2f}"


@requires_ict_phase3
def test_compose_ict_skin_pbr_determinism_cache_and_zero_vertex_drift(tmp_path: Path):
    clear_ict_skin_asset_cache()
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)

    cold = compose_ict_skin_pbr(schema, use_cache=True, cache_dir=tmp_path)
    assert cold.cache_hit is False
    assert cold.face_albedo.size == (2048, 2048)
    assert cold.backhead_albedo.size == (1024, 1024)

    warm = compose_ict_skin_pbr(schema, use_cache=True, cache_dir=tmp_path)
    assert warm.cache_hit is True
    assert warm.build_ms < 1000.0
    assert np.array_equal(np.asarray(cold.face_albedo), np.asarray(warm.face_albedo))
    assert np.array_equal(np.asarray(cold.face_normal), np.asarray(warm.face_normal))
    assert np.array_equal(np.asarray(cold.face_ao_sss), np.asarray(warm.face_ao_sss))

    # Zero vertex drift vs Phase 1 geometry
    model = load_ict_model()
    shape = evaluate_demographic_shape(model, sex="female", age_group="adolescent", age_years=15.5)
    glb_pbr = tmp_path / "with_pbr.glb"
    export_ict_skin_preview_glb(glb_pbr, warm, model=model, verts_cm=shape.verts_cm, iris_scale=shape.iris_scale_factor)

    sc = trimesh.load(glb_pbr, process=False)
    v_face_glb = np.asarray(sc.geometry[sc.graph["M_Face"][1]].vertices, dtype=np.float32)
    v_face_ref, _, _, _ = model.extract_submesh("M_Face", verts_cm=shape.verts_cm, viewer_space=True)
    assert float(np.max(np.abs(v_face_glb - v_face_ref))) == 0.0

    # Verify glTF embeds all 4 PBR maps + SSS node extras
    gltf = pygltflib.GLTF2().load(str(glb_pbr))
    assert gltf.asset.extras["pipeline"] == "anatomica_v3_ict_phase3"
    node_face = next(n for n in gltf.nodes if n.name == "M_Face")
    assert node_face.extras["anatomica_material"] == "skin"
    assert node_face.extras["anatomica_skin_params"]["sss_aux_in_ao"] is True
    glb_bytes = glb_pbr.read_bytes()
    for tag in (b"baseColorTexture", b"normalTexture", b"metallicRoughnessTexture", b"occlusionTexture"):
        assert tag in glb_bytes, f"Missing {tag} in ICT Phase 3 GLB"


@requires_ict_phase3
def test_age_gating_roughness_zones_and_seam_continuity():
    # Strict normal_scale age-gating guarantees
    ns_inf = skin_normal_scale_for_age(0.8, "infant")
    ns_ch = skin_normal_scale_for_age(7.0, "child")
    ns_teen = skin_normal_scale_for_age(15.5, "adolescent")
    ns_ad = skin_normal_scale_for_age(28.0, "adult")
    ns_mid = skin_normal_scale_for_age(50.0, "adult")
    ns_el = skin_normal_scale_for_age(76.0, "geriatric")

    assert 0.04 <= ns_inf <= 0.12
    assert 0.04 <= ns_ch <= 0.12
    assert 0.04 <= ns_teen <= 0.12
    assert 0.20 <= ns_ad <= 0.30
    assert ns_inf < ns_ch < ns_teen < ns_ad < ns_mid < ns_el

    # Monotonic tangent-space normal XY energy across teen < adult < middle < elderly
    energies = []
    for ag, yrs in ((AgeGroup.ADOLESCENT, 15.5), (AgeGroup.ADULT, 28.0), (AgeGroup.ADULT, 50.0), (AgeGroup.GERIATRIC, 76.0)):
        sc = TraitSchema(sex=Sex.FEMALE, age=ag, age_years=yrs, skin_tone=MonkSkinTone.MONK_03)
        pbr = compose_ict_skin_pbr(sc, age_years=yrs, use_cache=False)
        nxy = (np.asarray(pbr.face_normal, dtype=np.float32)[:, :, :2] - 128.0) / 127.0
        energies.append(float(np.linalg.norm(nxy)))
    assert energies[0] < energies[1] < energies[2] < energies[3], f"Expected monotonic normal energy: {energies}"

    # Dual-zone roughness: lips < nose/t_zone < cheeks
    pbr_ad = compose_ict_skin_pbr(
        TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_03),
        use_cache=False,
    )
    rough = np.asarray(pbr_ad.face_metallic_roughness, dtype=np.float32)[:, :, 1] / 255.0
    lips = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "lips.png").convert("L")) > 127
    nose = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "nose.png").convert("L")) > 127
    cheek = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "cheek_ref.png").convert("L")) > 127
    assert float(rough[lips].mean()) < float(rough[nose].mean()) < float(rough[cheek].mean())

    # M_Face <-> M_BackHead seam border color continuity (< 3.0 / 255 mean RGB diff)
    seam_fade = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "seam_fade.png").convert("L"))
    skin_valid = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "skin_valid.png").convert("L")) > 127
    bh_outer = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "backhead_outer.png").convert("L")) > 127
    seam_ring = (seam_fade < 25) & skin_valid
    f_alb = np.asarray(pbr_ad.face_albedo, dtype=np.float32)
    b_alb = np.asarray(pbr_ad.backhead_albedo, dtype=np.float32)
    seam_diff = float(np.mean(np.abs(f_alb[seam_ring].mean(axis=0) - b_alb[bh_outer].mean(axis=0))))
    assert seam_diff < 3.0, f"M_Face <-> M_BackHead seam color mismatch: {seam_diff:.2f} / 255"


@requires_ict_phase3
def test_monk_1_to_10_texture_and_rendered_cielab_accuracy(tmp_path: Path):
    model = load_ict_model()
    adult_shape = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)
    tmp_glb = tmp_path / "monk.glb"
    tmp_png = tmp_path / "monk.png"

    tex_des = []
    ren_des = []
    for tone in MonkSkinTone:
        schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(schema, age_years=28.0, use_cache=True)
        assert pbr.texture_de00 < 0.25, f"{tone.value} texture ΔE00={pbr.texture_de00:.3f} >= 0.25"
        tex_des.append(pbr.texture_de00)

        export_ict_skin_preview_glb(
            tmp_glb, pbr, model=model, verts_cm=adult_shape.verts_cm, iris_scale=adult_shape.iris_scale_factor, sss_enabled=True
        )
        capture_glb_png(tmp_glb, tmp_png, size=512, view="front")
        with Image.open(tmp_png) as im:
            ren_des.append(_measure_rendered_cheek_de00(im, model, adult_shape.verts_cm, tone))

    assert float(np.mean(ren_des)) < 3.0, f"Mean rendered Monk 1-10 ΔE00={np.mean(ren_des):.2f} >= 3.0 ({ren_des})"


@requires_ict_phase3
def test_webgl2_sss_shader_zero_errors_and_interactive_fps(tmp_path: Path):
    model = load_ict_model()
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)
    shape = evaluate_demographic_shape(model, sex="female", age_group="adolescent", age_years=15.5)
    pbr = compose_ict_skin_pbr(schema, age_years=15.5, use_cache=True)
    tmp_glb = tmp_path / "fps_check.glb"
    export_ict_skin_preview_glb(
        tmp_glb, pbr, model=model, verts_cm=shape.verts_cm, iris_scale=shape.iris_scale_factor, sss_enabled=True
    )

    res = benchmark_glb_fps(tmp_glb, size=1024, frames=45, view="front")
    assert res["shaderErrors"] == [], f"WebGL2 SSS shader errors: {res['shaderErrors']}"
    assert res["fps"] >= 50.0, f"Interactive FPS below threshold: {res}"
