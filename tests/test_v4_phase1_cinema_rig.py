"""Plan 3 (v4) Phase 1 tests: Portrait Cinema Rig (28 deg lens, HDRI, shadows, dual lighting)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import ciede2000, srgb_to_lab
from src.renderers.ict import (
    compose_ict_skin_pbr,
    evaluate_demographic_shape,
    export_ict_character_preview_glb,
    export_ict_skin_preview_glb,
    ict_attachments_available,
    ict_model_available,
    ict_skin_assets_available,
    load_ict_model,
)
from src.renderers.web_capture import (
    MIME_TYPES,
    benchmark_glb_fps,
    capture_glb_multiview,
    capture_glb_png,
)
from src.schema.trait_schema import AgeGroup, MonkSkinTone, Sex, TraitSchema
import web_app

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR_HDRI = BASE_DIR / "src" / "web" / "vendor" / "env" / "studio_small_09_1k.hdr"
VENDOR_RGBE = BASE_DIR / "src" / "web" / "vendor" / "three" / "loaders" / "RGBELoader.js"
LICENSES_MD = BASE_DIR / "assets" / "LICENSES.md"
MANIFEST_JSON = BASE_DIR / "assets" / "third_party" / "manifest.json"

requires_ict_v3 = pytest.mark.skipif(
    not (ict_model_available() and ict_skin_assets_available() and ict_attachments_available()),
    reason="ICT-FaceKit v3 model, skin assets, or attachments not available",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _corner_mean_brightness(im: Image.Image, patch: int = 32) -> float:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    p = min(patch, h // 4, w // 4)
    corners = [
        arr[:p, :p],
        arr[:p, w - p :],
        arr[h - p :, :p],
        arr[h - p :, w - p :],
    ]
    return float(np.mean([c.mean() for c in corners]))


def _measure_rendered_cheek_de00_28deg(
    im: Image.Image,
    model,
    verts_cm: np.ndarray,
    tone: MonkSkinTone,
    has_shirt: bool = False,
) -> float:
    fsub = model.submeshes["M_Face"]
    xyz_cm = verts_cm[fsub.orig_v]
    chk_mask = (
        (np.abs(xyz_cm[:, 0]) > 2.6)
        & (np.abs(xyz_cm[:, 0]) < 5.0)
        & (xyz_cm[:, 1] > -1.4)
        & (xyz_cm[:, 1] < 1.2)
        & (xyz_cm[:, 2] > 7.8)
    )
    cam_pos = np.array([0.0, -0.14 if has_shirt else -0.04, 5.60 if has_shirt else 4.92], dtype=np.float64)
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


def test_phase1_vendored_hdri_and_rgbeloader_provenance():
    assert VENDOR_HDRI.exists(), f"Missing vendored HDRI: {VENDOR_HDRI}"
    hdri_size = VENDOR_HDRI.stat().st_size
    assert 50_000 < hdri_size < 2_621_440, f"Unexpected HDRI size: {hdri_size}"
    hdr_head = VENDOR_HDRI.read_bytes()[:32]
    assert hdr_head.startswith(b"#?RADIANCE") or hdr_head.startswith(b"#?RGBE")

    assert VENDOR_RGBE.exists(), f"Missing vendored RGBELoader: {VENDOR_RGBE}"
    rgbe_text = VENDOR_RGBE.read_text(encoding="utf-8")
    assert "from 'three'" in rgbe_text
    assert "RGBELoader" in rgbe_text and "export" in rgbe_text

    hdri_sha = _sha256_file(VENDOR_HDRI)
    rgbe_sha = _sha256_file(VENDOR_RGBE)

    licenses_text = LICENSES_MD.read_text(encoding="utf-8")
    assert hdri_sha in licenses_text, "studio_small_09_1k.hdr SHA-256 missing from assets/LICENSES.md"
    assert rgbe_sha in licenses_text, "RGBELoader.js SHA-256 missing from assets/LICENSES.md"

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    assert manifest["polyhaven_studio_hdri"]["vendor_sha256"] == hdri_sha
    assert manifest["polyhaven_studio_hdri"]["license"] == "CC0-1.0"
    assert manifest["three_r169_rgbeloader"]["sha256"] == rgbe_sha
    assert manifest["three_r169_rgbeloader"]["license"] == "MIT"


def test_phase1_static_vendor_parity_and_ui_toggle():
    assert MIME_TYPES[".hdr"] == "application/octet-stream"
    assert MIME_TYPES[".bin"] == "application/octet-stream"

    client = TestClient(web_app.app)

    r_hdr = client.get("/vendor/env/studio_small_09_1k.hdr")
    assert r_hdr.status_code == 200
    assert r_hdr.content == VENDOR_HDRI.read_bytes()

    r_rgbe = client.get("/vendor/three/loaders/RGBELoader.js")
    assert r_rgbe.status_code == 200
    assert r_rgbe.content == VENDOR_RGBE.read_bytes()

    r_js = client.get("/anatomica_viewer.js")
    assert r_js.status_code == 200
    for token in (
        "AgXToneMapping",
        "RGBELoader",
        "ANATOMICA_LIGHTING_PRESETS",
        "setLightingMode",
        "whenEnvironmentReady",
        "fovDeg: 28",
    ):
        assert token in r_js.text, f"Missing {token!r} in anatomica_viewer.js"

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    for token in (
        "anatomica-lighting-mode",
        "toggleLightingMode",
        "explore-lighting-toggle-btn",
        "data-lighting-toggle",
    ):
        assert token in r_idx.text, f"Missing {token!r} in index.html"


@requires_ict_v3
def test_phase1_dual_lighting_captures_vignette_and_zero_errors(tmp_path: Path):
    model = load_ict_model()
    schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADOLESCENT, age_years=16.0, skin_tone=MonkSkinTone.MONK_03)
    glb_path = tmp_path / "phase1_teen.glb"
    export_ict_character_preview_glb(glb_path, schema, model=model, include_shirt=True, include_morphs=True)

    p_def = tmp_path / "default_clinical.png"
    p_clin = tmp_path / "explicit_clinical.png"
    p_stud = tmp_path / "studio.png"
    p_after = tmp_path / "after_studio_clinical.png"

    cap_def = capture_glb_png(glb_path, p_def, size=512, view="front")
    cap_clin = capture_glb_png(glb_path, p_clin, size=512, view="front", lighting_mode="clinical")
    cap_stud = capture_glb_png(glb_path, p_stud, size=512, view="front", lighting_mode="studio")
    cap_after = capture_glb_png(glb_path, p_after, size=512, view="front")

    for cap in (cap_def, cap_clin, cap_stud, cap_after):
        assert cap["shader_errors"] == [], f"WebGL/shader errors: {cap['shader_errors']}"

    assert cap_def["lighting_mode"] == "clinical" and cap_def["env_source"] == "room"
    assert cap_clin["lighting_mode"] == "clinical" and cap_clin["env_source"] == "room"
    assert cap_stud["lighting_mode"] == "studio" and cap_stud["env_source"] == "hdri"
    assert cap_after["lighting_mode"] == "clinical" and cap_after["env_source"] == "room"

    for p, expected_op in ((p_def, "high"), (p_clin, "high"), (p_after, "high"), (p_stud, "low")):
        with Image.open(p) as im:
            lum = _corner_mean_brightness(im)
        if expected_op == "high":
            assert lum > 220.0, f"{p.name} clinical corner brightness too low: {lum:.2f}"
        else:
            assert lum < 55.0, f"{p.name} studio corner brightness too high: {lum:.2f}"

    views = capture_glb_multiview(glb_path, views=("front", "angle"), size=384, lighting_mode="studio")
    assert set(views.keys()) == {"front", "angle"}
    assert _corner_mean_brightness(views["front"]) < 55.0
    assert _corner_mean_brightness(views["angle"]) < 55.0
    arr_f = np.asarray(views["front"], dtype=np.int16)
    arr_a = np.asarray(views["angle"], dtype=np.int16)
    assert float(np.mean(np.abs(arr_f - arr_a))) > 5.0


@requires_ict_v3
def test_phase1_clinical_mode_monk_1_to_10_no_regression(tmp_path: Path):
    model = load_ict_model()
    adult_shape = evaluate_demographic_shape(model, sex="female", age_group="adult", age_years=28.0)
    tmp_glb = tmp_path / "monk_p1.glb"
    tmp_png = tmp_path / "monk_p1.png"

    ren_des = []
    for tone in MonkSkinTone:
        schema = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=28.0, skin_tone=tone, skin_tone_specified=True)
        pbr = compose_ict_skin_pbr(schema, age_years=28.0, use_cache=True)
        assert pbr.texture_de00 < 0.25, f"{tone.value} texture dE00={pbr.texture_de00:.3f} >= 0.25"
        export_ict_skin_preview_glb(
            tmp_glb,
            pbr,
            model=model,
            verts_cm=adult_shape.verts_cm,
            iris_scale=adult_shape.iris_scale_factor,
            sss_enabled=True,
        )
        capture_glb_png(tmp_glb, tmp_png, size=512, view="front", lighting_mode="clinical")
        with Image.open(tmp_png) as im:
            ren_des.append(_measure_rendered_cheek_de00_28deg(im, model, adult_shape.verts_cm, tone, has_shirt=False))

    mean_de00 = float(np.mean(ren_des))
    assert mean_de00 < 3.5, f"Clinical mode Monk 1-10 mean rendered dE00={mean_de00:.2f} >= 3.5 ({ren_des})"


@requires_ict_v3
def test_phase1_studio_mode_live_fps_and_zero_shader_warnings(tmp_path: Path):
    model = load_ict_model()
    schema = TraitSchema(sex=Sex.MALE, age=AgeGroup.ADULT, age_years=32.0, skin_tone=MonkSkinTone.MONK_05)
    glb_path = tmp_path / "studio_fps.glb"
    export_ict_character_preview_glb(glb_path, schema, model=model, include_shirt=True, include_morphs=True)

    res = benchmark_glb_fps(glb_path, size=1024, frames=60, view="front", lighting_mode="studio")
    assert res["shaderErrors"] == [], f"Studio mode WebGL/GLSL errors: {res['shaderErrors']}"
    assert res["envSource"] == "hdri", f"Studio mode did not load HDRI env: {res}"
    assert res["fps"] >= 55.0, f"Studio mode FPS below 55: {res}"
