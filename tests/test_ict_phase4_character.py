"""Phase 4 unit & integration tests for ICT-FaceKit eyes, brows, hair, oral cavity, and clinical shirt bust."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from src.renderers.ict import (
    ICT_ATTACHMENTS_DIR,
    ICT_ATTACHMENTS_TEX_DIR,
    ICT_EYEBROW_VARIANTS,
    ICT_HAIR_STYLES,
    ICT_SKIN_ASSETS_DIR,
    build_ict_shirt_bust,
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    extract_cornea_cap_submesh,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_attachment,
    load_ict_model,
    make_ict_eye_blend_texture,
    make_ict_eye_occlusion_texture,
    make_ict_eyelash_texture,
    make_ict_gums_tongue_texture,
    make_ict_iris_texture,
    make_ict_lacrimal_texture,
    make_ict_sclera_texture,
    make_ict_teeth_texture,
)
from src.renderers.web_capture import benchmark_glb_fps
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema

requires_ict_phase4 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT model, 2K skin assets, or Phase 4 attachments not available",
)


@requires_ict_phase4
def test_hair_and_eyebrow_attachments_integrity_and_rigging():
    model = load_ict_model()
    v_neutral = model.v_neutral

    # 7 smoothed strand-textured hair styles + PBR texture sets
    for st in ICT_HAIR_STYLES:
        att = load_ict_attachment(f"hair_{st}")
        pts = att.evaluate(v_neutral)
        assert pts.shape[0] > 5000
        assert not np.any(np.isnan(pts))
        assert float(np.ptp(pts[:, 0])) < 34.0
        assert float(np.ptp(pts[:, 2])) < 36.0
        assert att.uv is not None and att.uv.shape == (pts.shape[0], 2)
        for suffix in ("diffuse", "normal", "roughness"):
            tp = ICT_ATTACHMENTS_TEX_DIR / f"hair_{st}_{suffix}.png"
            assert tp.exists() and tp.stat().st_size > 1000, f"Missing hair texture: {tp}"

    # 4 fuller lower-set CC0 3D strand eyebrows moving with browInnerUp_L/R
    brow_up = model.combine_expression_deltas({"browInnerUp_L": 1.0, "browInnerUp_R": 1.0})
    f_orig = model.submeshes["M_Face"].orig_v
    f_y_min = float(v_neutral[f_orig, 1].min())
    for bv in ICT_EYEBROW_VARIANTS:
        att = load_ict_attachment(f"eyebrow_{bv}")
        pts = att.evaluate(v_neutral)
        assert pts.shape[0] > 4000
        assert not np.any(np.isnan(pts))
        assert float(pts[:, 1].min()) > max(4.1, f_y_min)
        assert float(pts[:, 1].max()) < 6.8
        delta = att.project_delta(brow_up)
        max_disp = float(np.max(np.linalg.norm(delta, axis=1)))
        assert max_disp > 0.15, f"Eyebrow {bv} did not follow browInnerUp: {max_disp:.4f} cm"
        # Matching soft brow-bed mask exists
        assert (ICT_SKIN_ASSETS_DIR / "masks" / f"brow_bed_{bv}.png").exists()

    # Hairline, scalp & upper lashline masks exist
    for mk in ("hairline_full_face.png", "hairline_receding_face.png", "hairline_infant_face.png", "scalp_backhead.png", "upper_lashline_face.png"):
        assert (ICT_SKIN_ASSETS_DIR / "masks" / mk).exists()


@requires_ict_phase4
def test_ocular_and_oral_textures_and_cornea_cap():
    model = load_ict_model()

    # Sclera: crystal-clear corneal aperture vs opaque warm off-white periphery
    scl = np.asarray(make_ict_sclera_texture(size=512, iris_scale=1.0), dtype=np.float32)
    assert scl.shape == (512, 512, 4)
    assert scl[256, 256, 3] < 5.0  # transparent over pupil
    assert scl[256, 400, 3] > 240.0  # opaque sclera
    assert 200.0 < scl[256, 400, 0] < 248.0  # warm off-white, not pure blown-out 255

    # Iris: pitch-black center, pupil-backing UV island & rear interior island behind dilated pupil
    iris = np.asarray(make_ict_iris_texture(size=512, eye_color="hazel"), dtype=np.float32)
    assert iris.shape == (512, 512, 3)
    assert float(iris[256, 256].mean()) < 15.0  # deep black pupil center
    assert float(iris[470, 30].mean()) < 12.0   # bottom-left pupil backing island
    assert float(iris[30, 30].mean()) < 12.0    # top-left back interior island (PupilDilate=1.0)

    # EyeOcclusion: upper-lid shadow significantly darker/more opaque than center
    occ = np.asarray(make_ict_eye_occlusion_texture(size=256), dtype=np.float32)
    assert float(occ[10:30, 100:156, 3].mean()) > float(occ[128:150, 100:156, 3].mean()) + 60.0

    # EyeBlend: feathered caruncle peaks near medial U~0.64, fades to 0 near borders
    eb = np.asarray(make_ict_eye_blend_texture(size=256), dtype=np.float32)
    assert float(eb[120:145, 155:175, 3].mean()) > 90.0
    assert float(eb[5, :, 3].max()) < 20.0
    assert float(eb[:, 10, 3].max()) < 10.0

    # Lacrimal & Eyelashes
    lac = np.asarray(make_ict_lacrimal_texture(size=256), dtype=np.float32)
    assert float(lac[200:240, 180:230, 3].mean()) > float(lac[20:60, 100:150, 3].mean())
    lash = np.asarray(make_ict_eyelash_texture(size=512), dtype=np.float32)
    # Upper bands (rows ~ 0..240) denser than lower bands (rows ~ 270..500)
    assert float(lash[20:220, :, 3].mean()) > float(lash[280:500, :, 3].mean()) * 2.0

    # Cornea dome extraction preserves native canonical indices
    c_pos, c_faces, c_uv, c_orig = extract_cornea_cap_submesh(model, "left", model.v_neutral)
    assert c_pos.shape[0] > 60 and c_faces.shape[0] > 80
    assert c_uv.shape[0] == c_pos.shape[0] and c_orig.shape[0] == c_pos.shape[0]

    # Teeth & Gums: posterior oral cavity darker than anterior front teeth
    teeth = np.asarray(make_ict_teeth_texture(model, size=512), dtype=np.float32)
    gums = np.asarray(make_ict_gums_tongue_texture(model, size=512), dtype=np.float32)
    assert teeth.shape == (512, 512, 3) and gums.shape == (512, 512, 3)
    assert float(teeth.max()) > 190.0 and float(teeth.min()) < 110.0


@requires_ict_phase4
def test_phase4_grooming_preserves_monk_1_to_10_calibration():
    for tone in MonkSkinTone:
        sc = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(
            sc,
            age_years=28.0,
            use_cache=False,
            hair_color_rgb=(36, 28, 24),
            hairline_style="full",
            brow_variant="female",
            brow_color_rgb=(32, 24, 20),
            brow_shadow_strength=0.34,
            lashline_strength=0.66,
            lash_color_rgb=(18, 14, 13),
        )
        assert pbr.texture_de00 < 0.25, f"{tone.value} grooming drifted cheek_ref ΔE00={pbr.texture_de00:.3f}"


@requires_ict_phase4
def test_fitted_shirt_bust_clearance_and_glb_roundtrip_fps(tmp_path: Path):
    model = load_ict_model()

    # Zero major geometry errors on Infant, Teen Female, Adult Male
    for sex, ag, yrs in ((Sex.FEMALE, AgeGroup.INFANT, 0.8), (Sex.FEMALE, AgeGroup.ADOLESCENT, 15.5), (Sex.MALE, AgeGroup.ADULT, 30.0)):
        sc = TraitSchema(sex=sex, age=ag, age_years=yrs, skin_tone=MonkSkinTone.MONK_03)
        shape = evaluate_demographic_shape(model, sex=sex.value, age_group=ag.value, age_years=yrs)
        shirt = build_ict_shirt_bust(model, shape.verts_cm, sc, age_years=yrs, bmi_offset=shape.bmi_offset)
        assert len(shirt.vertices) > 500 and len(shirt.faces) > 900
        assert not np.any(np.isnan(shirt.vertices))
        assert shirt.metadata["anatomica_material"] == "cloth"

    # Full Phase 4 GLB export + zero vertex drift + hair strictly static under jaw/smile + 60 FPS WebGL2
    sc_teen = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=15.5, skin_tone=MonkSkinTone.MONK_03)
    shape_teen = evaluate_demographic_shape(model, sex="female", age_group="adolescent", age_years=15.5)
    glb_path = tmp_path / "teen_phase4.glb"
    info = export_ict_character_preview_glb(
        glb_path,
        sc_teen,
        model=model,
        verts_cm=shape_teen.verts_cm,
        iris_scale=shape_teen.iris_scale_factor,
        include_shirt=True,
        include_morphs=True,
    )
    assert info["hair_style"] == "wavy_layered"
    assert info["eyebrow_variant"] == "female"

    gltf = pygltflib.GLTF2().load(str(glb_path))
    assert gltf.asset.extras["pipeline"] == "anatomica_v3_ict_phase4"
    node_names = {n.name for n in gltf.nodes}
    for req in ("M_Face", "M_BackHead", "M_ScleraLeft", "M_IrisLeft", "eye_cornea_left", "eye_cornea_right", "M_EyeOcclusion", "M_EyeBlend", "M_EyeLashes", "M_Teeth", "M_GumsTongue", "M_OralCavity", "eyebrow_cards", "hair_cards", "shirt_bust"):
        assert req in node_names, f"Missing node {req!r} in Phase 4 GLB"

    # Hair node must have zero facial morph targets (0.0 cm movement under jawOpen/smile)
    hair_node = next(n for n in gltf.nodes if n.name == "hair_cards")
    assert gltf.meshes[hair_node.mesh].primitives[0].targets in (None, [])

    # Round-trip zero vertex drift on M_Face
    loaded_sc = trimesh.load(glb_path, process=False)
    v_face_glb = np.asarray(loaded_sc.geometry[loaded_sc.graph["M_Face"][1]].vertices, dtype=np.float32)
    v_face_ref, _, _, _ = model.extract_submesh("M_Face", verts_cm=shape_teen.verts_cm, viewer_space=True)
    assert float(np.max(np.abs(v_face_glb - v_face_ref))) == 0.0

    # WebGL2 render + anisotropic hair shader + SSS shader: zero errors & interactive FPS
    fps_res = benchmark_glb_fps(glb_path, size=1024, frames=45, view="front")
    assert fps_res["shaderErrors"] == [], f"WebGL2 shader errors: {fps_res['shaderErrors']}"
    assert fps_res["fps"] >= 50.0, f"Phase 4 FPS too low: {fps_res}"
