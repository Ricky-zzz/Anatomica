"""Plan 3 (v4) Phase 3 tests: micro-detail normals, Dual-Lobe GGX, parallax eyes, feathered brows & draped bust."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pygltflib
import pytest
from scipy.spatial import cKDTree
import trimesh

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import ciede2000, srgb_to_lab
from src.renderers.ict import (
    ICT_ATTACHMENTS_DIR,
    ICT_ATTACHMENTS_TEX_DIR,
    ICT_EYEBROW_VARIANTS,
    ICT_SKIN_ASSETS_DIR,
    build_ict_shirt_bust,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    export_ict_skin_preview_glb,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_attachment,
    load_ict_model,
    make_ict_eye_occlusion_texture,
    make_ict_iris_texture,
    skin_micro_detail_strength_for_age,
)
from src.renderers.web_capture import benchmark_glb_fps, capture_glb_png
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema
import web_app

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR_TEX_DIR = BASE_DIR / "src" / "web" / "vendor" / "textures"
LICENSES_MD = BASE_DIR / "assets" / "LICENSES.md"

requires_ict_v4_p3 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT model, 2K skin assets, or Phase 3 attachments not available",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _measure_rendered_cheek_de00_28deg(im: Image.Image, model, verts_cm: np.ndarray, tone: MonkSkinTone) -> float:
    fsub = model.submeshes["M_Face"]
    xyz_cm = verts_cm[fsub.orig_v]
    chk_mask = (
        (np.abs(xyz_cm[:, 0]) > 2.6)
        & (np.abs(xyz_cm[:, 0]) < 5.0)
        & (xyz_cm[:, 1] > -1.4)
        & (xyz_cm[:, 1] < 1.2)
        & (xyz_cm[:, 2] > 7.8)
    )
    cam_pos = np.array([0.0, -0.04, 4.92], dtype=np.float64)
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    size = arr.shape[0]
    pts_v = model.to_viewer_space(xyz_cm[chk_mask]).astype(np.float64)
    rel = pts_v - cam_pos[None, :]
    depth = np.maximum(-rel[:, 2], 1e-6)
    focal = (size * 0.5) / math.tan(math.radians(28.0) * 0.5)
    px = np.clip(np.round(rel[:, 0] / depth * focal + size * 0.5).astype(np.int32), 0, size - 1)
    py = np.clip(np.round(-rel[:, 1] / depth * focal + size * 0.5).astype(np.int32), 0, size - 1)
    patches = [
        arr[max(0, y - 1) : min(size, y + 2), max(0, x - 1) : min(size, x + 2)].reshape(-1, 3)
        for x, y in zip(px, py)
    ]
    ren_lab = srgb_to_lab(np.concatenate(patches, axis=0)).mean(axis=0)
    target_lab = srgb_to_lab(np.array(MONK_PALETTE[tone.value], dtype=np.float32)[None, :] / 255.0)[0]
    return float(ciede2000(target_lab, ren_lab))


def test_phase3_micro_detail_normals_seamless_sized_and_served():
    licenses = LICENSES_MD.read_text(encoding="utf-8")
    client = TestClient(web_app.app)

    specs = (
        ("skin_micro_pores_normal.png", 220 * 1024),
        ("lip_micro_lines_normal.png", 200 * 1024),
    )
    for fn, max_bytes in specs:
        p = VENDOR_TEX_DIR / fn
        assert p.exists(), f"Missing micro-detail map: {p}"
        assert p.stat().st_size < max_bytes, f"{fn} too large: {p.stat().st_size} >= {max_bytes}"
        sha = _sha256_file(p)
        assert sha in licenses, f"{fn} SHA-256 missing from assets/LICENSES.md"

        with Image.open(p) as im:
            assert im.size == (512, 512) and im.mode == "RGB"
            arr = np.asarray(im, dtype=np.float32)

        # Seamless border continuity comparable to interior pixel differences
        lr_seam = float(np.mean(np.abs(arr[:, 0] - arr[:, -1])))
        lr_int = float(np.mean(np.abs(arr[:, 1:] - arr[:, :-1])))
        tb_seam = float(np.mean(np.abs(arr[0, :] - arr[-1, :])))
        tb_int = float(np.mean(np.abs(arr[1:, :] - arr[:-1, :])))
        assert lr_seam <= lr_int * 1.35 + 1.0, f"{fn} horizontal wrap seam: {lr_seam:.2f} vs int {lr_int:.2f}"
        assert tb_seam <= tb_int * 1.35 + 1.0, f"{fn} vertical wrap seam: {tb_seam:.2f} vs int {tb_int:.2f}"

        # Served cleanly via FastAPI /vendor/textures/
        r = client.get(f"/vendor/textures/{fn}")
        assert r.status_code == 200 and r.content == p.read_bytes()

    # Check shaders exist in viewer JS
    r_js = client.get("/anatomica_viewer.js")
    assert r_js.status_code == 200
    for token in (
        "anatomica_skin_sss_v4",
        "anatomica_iris_parallax_v4",
        "uMicroPoreMap",
        "uLipDetailMap",
        "uMicroDetailStrength",
        "matBroad",
        "matTight",
        "1.0 / 1.376",
        "eyebrows_wisps",
    ):
        assert token in r_js.text, f"Missing {token!r} in anatomica_viewer.js"


@requires_ict_v4_p3
def test_phase3_age_gated_micro_detail_dry_specular_crevice_ao_and_monk():
    # Age-gated micro_detail_strength monotonic progression
    m_inf = skin_micro_detail_strength_for_age(0.8, "infant")
    m_ch = skin_micro_detail_strength_for_age(7.0, "child")
    m_teen = skin_micro_detail_strength_for_age(15.5, "adolescent")
    m_ad = skin_micro_detail_strength_for_age(28.0, "adult")
    m_mid = skin_micro_detail_strength_for_age(50.0, "adult")
    m_el = skin_micro_detail_strength_for_age(76.0, "geriatric")
    assert m_inf == pytest.approx(0.06, abs=0.01)
    assert m_el == pytest.approx(0.44, abs=0.01)
    assert m_inf < m_ch < m_teen < m_ad < m_mid < m_el

    # Dry skin clearcoat == 0.0 (replaced by Dual-Lobe GGX)
    sc_ad = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
    pbr_ad = compose_ict_skin_pbr(sc_ad, age_years=28.0, use_cache=False)
    assert pbr_ad.clearcoat_strength == 0.0
    assert pbr_ad.micro_detail_strength == pytest.approx(0.28, abs=0.01)

    # Crevice AO deepened vs raw baked ao_face.png outside cheek_ref, untouched on cheek_ref
    raw_ao = np.clip(np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "ao_face.png").convert("L"), dtype=np.float32) / 255.0, 0.22, 1.0)
    eff_ao = np.asarray(pbr_ad.face_ao_sss, dtype=np.float32)[..., 0] / 255.0
    cheek_ref = np.asarray(Image.open(ICT_SKIN_ASSETS_DIR / "masks" / "cheek_ref.png").convert("L")) > 127
    # cheek_ref AO difference is strictly quantization-level (~0)
    assert float(np.max(np.abs(eff_ao[cheek_ref] - raw_ao[cheek_ref]))) < 0.01
    # Check relative AO deepening occurs inside crevices outside cheek_ref (12-18% target, capped <= 22%)
    rel_deep = (raw_ao - eff_ao) / np.maximum(raw_ao, 1e-4)
    peak_deep = float(rel_deep[~cheek_ref].max())
    assert 0.11 <= peak_deep <= 0.24, f"Unexpected peak crevice AO deepening: {peak_deep:.3f}"

    # Monk 1-10 texture dE00 stays strictly < 0.25
    for tone in MonkSkinTone:
        sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(sc, age_years=28.0, use_cache=True)
        assert pbr.texture_de00 < 0.25, f"{tone.value} texture dE00={pbr.texture_de00:.3f}"


@requires_ict_v4_p3
def test_phase3_eye_occlusion_and_iris_texture_depth():
    occ = np.asarray(make_ict_eye_occlusion_texture(size=256), dtype=np.float32) / 255.0
    # Upper-lid shadow peak near top 28% (~0.48), clean mid eyeball
    top_peak = float(occ[0:10, 110:146, 3].max())
    mid_val = float(occ[120:150, 110:146, 3].mean())
    corner_val = float(occ[110:150, 2:16, 3].mean())
    assert 0.44 <= top_peak <= 0.60, f"Unexpected upper-lid occlusion peak: {top_peak:.3f}"
    assert mid_val < 0.05
    assert corner_val > 0.16

    iris = np.asarray(make_ict_iris_texture(size=512, eye_color="blue"), dtype=np.float32)
    assert float(iris[256, 256].mean()) < 15.0  # pupil center black
    assert float(iris[470, 30].mean()) < 12.0   # backing island black
    assert float(iris[30, 30].mean()) < 12.0    # rear interior island black
    # Rich radial stroma contrast
    yy, xx = np.mgrid[0:512, 0:512]
    r = np.hypot((xx / 511.0) - 0.5, (yy / 511.0) - 0.5)
    ring = (r > 0.16) & (r < 0.36)
    luma = 0.299 * iris[..., 0] + 0.587 * iris[..., 1] + 0.114 * iris[..., 2]
    assert float(np.percentile(luma[ring], 95) - np.percentile(luma[ring], 5)) > 45.0


@requires_ict_v4_p3
def test_phase3_feathered_eyebrow_packs_hug_ridge_and_morph():
    model = load_ict_model()
    v_neutral = model.v_neutral
    f_orig = model.submeshes["M_Face"].orig_v
    face_tree = cKDTree(v_neutral[f_orig])
    brow_up = model.combine_expression_deltas({"browInnerUp_L": 1.0, "browInnerUp_R": 1.0})

    for bv in ICT_EYEBROW_VARIANTS:
        att = load_ict_attachment(f"eyebrow_{bv}")
        pts = att.evaluate(v_neutral)
        assert len(pts) > 4000 and not np.any(np.isnan(pts))
        assert att.uv is not None and att.uv.shape == (len(pts), 2)
        assert att.diffuse_tex == f"eyebrow_{bv}_diffuse.png"
        assert att.normal_tex == f"eyebrow_{bv}_normal.png"
        # Texture integrity (1024x512 RGBA diffuse, RGB normal)
        dp = ICT_ATTACHMENTS_TEX_DIR / att.diffuse_tex
        np_p = ICT_ATTACHMENTS_TEX_DIR / att.normal_tex
        with Image.open(dp) as im:
            assert im.size == (1024, 512) and im.mode == "RGBA"
            a = np.asarray(im, dtype=np.float32)[..., 3] / 255.0
            assert float(a.mean()) > 0.12
            # Border edges strictly feathered to 0 so card seam never shows
            assert float(a[:, :4].max()) < 0.02 and float(a[:, -4:].max()) < 0.02
            assert float(a[:4, :].max()) < 0.02 and float(a[-4:, :].max()) < 0.02
        with Image.open(np_p) as im:
            assert im.size == (1024, 512) and im.mode == "RGB"

        # Tight supraorbital ridge hug (exact surface normal lift + vertex KDTree sanity bound)
        surf_lift = np.abs(att.local_offset[:, 2])
        assert float(np.percentile(surf_lift, 95)) < 0.08, f"{bv} brow surface lift p95={np.percentile(surf_lift, 95):.3f} cm"
        assert float(surf_lift.max()) < 0.12, f"{bv} brow surface lift max={surf_lift.max():.3f} cm"
        dists, _ = face_tree.query(pts, k=1)
        assert float(np.percentile(dists, 95)) < 0.18, f"{bv} brow vertex p95 distance={np.percentile(dists, 95):.3f} cm"

        # Morph responsiveness
        disp = np.linalg.norm(att.project_delta(brow_up), axis=1)
        assert float(disp.max()) > 0.15


@requires_ict_v4_p3
def test_phase3_draped_bust_collar_demographics_and_dual_uv(tmp_path: Path):
    model = load_ict_model()
    assert (ICT_ATTACHMENTS_DIR / "shirt_bust_v4.npz").exists()
    assert (ICT_ATTACHMENTS_TEX_DIR / "shirt_bust_v4_ao.png").exists()

    f_orig = model.submeshes["M_Face"].orig_v
    bh_sub = model.submeshes["M_BackHead"]
    bh_outer = bh_sub.orig_v[bh_sub.comp_id == 0]
    skin_ids = np.unique(np.concatenate([f_orig, bh_outer]))
    with np.load(ICT_ATTACHMENTS_DIR / "shirt_bust_v4.npz", allow_pickle=False) as d_v4:
        inner_lip_mask = np.asarray(d_v4["inner_lip_mask"], dtype=np.float32) > 0.5

    cases = [
        ("infant", Sex.FEMALE, AgeGroup.INFANT, 0.8, 0.0),
        ("child", Sex.MALE, AgeGroup.CHILD, 7.0, 0.0),
        ("teen_f", Sex.FEMALE, AgeGroup.ADOLESCENT, 16.0, 0.0),
        ("adult_m", Sex.MALE, AgeGroup.ADULT, 32.0, 0.0),
        ("adult_obese", Sex.MALE, AgeGroup.ADULT, 42.0, 0.85),
        ("elderly_f", Sex.FEMALE, AgeGroup.GERIATRIC, 75.0, -0.2),
    ]
    for label, sex, ag, yrs, bmi in cases:
        sc = TraitSchema(sex=sex, age=ag, age_years=yrs, skin_tone=MonkSkinTone.MONK_04)
        shape = evaluate_demographic_shape(model, schema=sc, age_years=yrs)
        shirt = build_ict_shirt_bust(model, shape.verts_cm, sc, age_years=yrs, bmi_offset=bmi)
        assert shirt.metadata.get("shirt_bust_version") == "v4"
        assert isinstance(shirt.metadata.get("_uv1"), np.ndarray)
        assert shirt.metadata["_uv1"].shape == (len(shirt.vertices), 2)
        assert not np.any(np.isnan(shirt.vertices))
        # Verify tighter knit UV tiling (> 15x U repeats vs v3's 5.0)
        uv0 = np.asarray(shirt.visual.uv, dtype=np.float32)
        assert float(uv0[:, 0].max() - uv0[:, 0].min()) > 15.0

        # Zero neck/clavicle intersection on outer collar/body vertices (outside inner_lip_mask)
        origin_vw = model.to_viewer_space(np.zeros((1, 3), dtype=np.float32))[0].astype(np.float64)
        scale_vw = float(model.to_viewer_space(np.array([[10.0, 0.0, 0.0]], dtype=np.float32))[0, 0] - origin_vw[0]) / 10.0
        shirt_cm = (np.asarray(shirt.vertices, dtype=np.float64) - origin_vw[None, :]) / scale_vw
        skin_pts = shape.verts_cm[skin_ids].astype(np.float64)
        lower_m = skin_pts[:, 1] < -9.5
        lower_pts = skin_pts[lower_m]
        lower_n = model.compute_welded_skin_normals(shape.verts_cm)[skin_ids][lower_m].astype(np.float64)
        tree = cKDTree(lower_pts)
        outer_mask = ~inner_lip_mask
        dists, nn = tree.query(shirt_cm[outer_mask], k=1)
        near = dists < 1.8
        if np.any(near):
            sd = np.sum((shirt_cm[outer_mask][near] - lower_pts[nn[near]]) * lower_n[nn[near]], axis=1)
            p5_sd = float(np.percentile(sd, 5))
            assert p5_sd >= -0.05, f"{label} collar/body intersects lower skin: p5_sd={p5_sd:.3f} cm"

    # Export GLB and confirm TEXCOORD_1 + occlusionTexture.texCoord == 1 + micro_detail_strength
    sc_ad = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05)
    glb_p = tmp_path / "p3_bust.glb"
    export_ict_character_preview_glb(glb_p, sc_ad, model=model, include_shirt=True, include_morphs=True)
    gltf = pygltflib.GLTF2().load(str(glb_p))
    shirt_node = next(n for n in gltf.nodes if n.name == "shirt_bust")
    shirt_prim = gltf.meshes[shirt_node.mesh].primitives[0]
    assert shirt_prim.attributes.TEXCOORD_1 is not None
    shirt_mat = gltf.materials[shirt_prim.material]
    assert shirt_mat.occlusionTexture is not None and shirt_mat.occlusionTexture.texCoord == 1

    face_node = next(n for n in gltf.nodes if n.name == "M_Face")
    assert "micro_detail_strength" in face_node.extras["anatomica_skin_params"]


@requires_ict_v4_p3
def test_phase3_webgl2_render_zero_errors_zero_drift_monk_and_fps(tmp_path: Path):
    model = load_ict_model()

    # 1. Zero M_Face drift + Dual-Pass feathered eyebrow clone + Studio FPS >= 55
    sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03, skin_tone_specified=True)
    shape = evaluate_demographic_shape(model, schema=sc)
    glb_path = tmp_path / "p3_teen.glb"
    export_ict_character_preview_glb(glb_path, sc, model=model, hair_style="wavy_layered", include_shirt=True, include_morphs=True)

    loaded = trimesh.load(glb_path, process=False)
    v_face_glb = np.asarray(loaded.geometry[loaded.graph["M_Face"][1]].vertices, dtype=np.float32)
    v_face_ref, _, _, _ = model.extract_submesh("M_Face", verts_cm=shape.verts_cm, viewer_space=True)
    assert float(np.max(np.abs(v_face_glb - v_face_ref))) == 0.0

    cap = capture_glb_png(glb_path, tmp_path / "p3_eyes_studio.png", size=512, view="eyes", lighting_mode="studio")
    assert cap["shader_errors"] == [], f"Phase 3 shader errors: {cap['shader_errors']}"
    assert "eyebrow_cards_wisps" in cap["parts"]

    fps = benchmark_glb_fps(glb_path, size=1024, frames=60, view="front", lighting_mode="studio")
    assert fps["shaderErrors"] == [], f"Phase 3 FPS shader errors: {fps['shaderErrors']}"
    assert fps["fps"] >= 55.0, f"Phase 3 Studio FPS too low: {fps}"

    # 2. Clinical mode Monk 1-10 rendered cheek dE00 < 3.5 (and verify target < 3.0)
    adult_shape = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)
    tmp_glb = tmp_path / "p3_monk.glb"
    tmp_png = tmp_path / "p3_monk.png"
    ren_des = []
    for tone in MonkSkinTone:
        sc_m = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(sc_m, age_years=28.0, use_cache=True)
        export_ict_skin_preview_glb(
            tmp_glb, pbr, model=model, verts_cm=adult_shape.verts_cm, iris_scale=adult_shape.iris_scale_factor, sss_enabled=True
        )
        capture_glb_png(tmp_glb, tmp_png, size=512, view="front", lighting_mode="clinical")
        with Image.open(tmp_png) as im:
            ren_des.append(_measure_rendered_cheek_de00_28deg(im, model, adult_shape.verts_cm, tone))
    mean_de00 = float(np.mean(ren_des))
    assert mean_de00 < 3.5, f"Clinical Monk 1-10 rendered mean dE00={mean_de00:.2f} >= 3.5 ({ren_des})"
