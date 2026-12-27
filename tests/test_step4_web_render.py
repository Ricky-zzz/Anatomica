import hashlib
from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest
import trimesh

from config.settings import Settings
from src.renderers.flame import attachments_available, read_glb_json
from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import capture_glb_multiview, capture_glb_png
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
import web_app

FLAME_PKL = Path("assets/flame/flame2023_Open.pkl")

requires_step4 = pytest.mark.skipif(
    not (FLAME_PKL.exists() and attachments_available()),
    reason="FLAME pickle or fitted Step 3 attachments not available",
)


def _sample_schema() -> TraitSchema:
    return TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="diaphoresis", severity=Severity.MODERATE, region="forehead"),
        ],
        raw_input="adult female with diaphoresis, monk_4",
    )


def test_settings_offscreen_validation():
    s = Settings(_env_file=None)
    assert s.arm2_offscreen_backend == "auto"
    assert s.arm2_render_size == 1024

    s_py = Settings(_env_file=None, ARM2_OFFSCREEN_BACKEND=" PYRENDER ", ARM2_RENDER_SIZE=768)
    assert s_py.arm2_offscreen_backend == "pyrender"
    assert s_py.arm2_render_size == 768

    with pytest.raises(Exception):
        Settings(_env_file=None, ARM2_OFFSCREEN_BACKEND="invalid_backend")
    with pytest.raises(Exception):
        Settings(_env_file=None, ARM2_RENDER_SIZE=999)


@requires_step4
def test_glb_export_writes_node_extras_and_roundtrips(tmp_path):
    schema = _sample_schema()
    renderer = ParametricRenderer(engine="v2", offscreen_backend="pyrender", render_size=512)

    out_a = tmp_path / "a.png"
    out_b = tmp_path / "b.png"
    res_a = renderer.render(schema, out_a)
    res_b = renderer.render(schema, out_b)
    assert res_a.error is None
    assert res_b.error is None

    glb_a = Path(res_a.metadata["glb_path"])
    glb_b = Path(res_b.metadata["glb_path"])
    assert hashlib.sha256(glb_a.read_bytes()).hexdigest() == hashlib.sha256(glb_b.read_bytes()).hexdigest()

    j = read_glb_json(glb_a)
    asset_extras = (j.get("asset") or {}).get("extras") or {}
    assert asset_extras.get("pipeline") == "anatomica_v2"
    assert asset_extras.get("pbr_applied") is True
    assert asset_extras.get("attachments_applied") is True

    by_node = {
        n.get("name"): (n.get("extras") or {}).get("anatomica_material")
        for n in j.get("nodes") or []
    }
    expected_tags = {
        "flame_head": "skin",
        "neck_skin_bridge": "skin_neck",
        "shirt_bust": "cloth",
        "eyelashes": "eyelashes",
        "eye_occlusion": "eye_occlusion",
        "lacrimal_meniscus": "tear",
        "teeth": "teeth",
        "gums_tongue": "mucosa",
        "eye_cornea_left": "cornea",
        "eye_cornea_right": "cornea",
        "eyebrow_cards": "eyebrows",
        "hair_cards": "hair",
        "sweat_0": "tear",
    }
    for node_name, expected_tag in expected_tags.items():
        assert by_node.get(node_name) == expected_tag, f"{node_name}: {by_node.get(node_name)}"

    loaded = trimesh.load(glb_a, process=False)
    assert "flame_head" in loaded.graph.nodes_geometry
    assert "shirt_bust" in loaded.graph.nodes_geometry


def test_web_app_serves_shared_viewer_and_render_page():
    client = TestClient(web_app.app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "/anatomica_viewer.js" in r_idx.text

    r_js = client.get("/anatomica_viewer.js")
    assert r_js.status_code == 200
    assert "RoomEnvironment" in r_js.text
    assert "MeshPhysicalMaterial" in r_js.text
    assert "NeutralToneMapping" in r_js.text

    r_ren = client.get("/render.html")
    assert r_ren.status_code == 200
    assert "window.renderGlb" in r_ren.text
    assert "window.renderViews" in r_ren.text

    r_env = client.get("/vendor/three/environments/RoomEnvironment.js")
    assert r_env.status_code == 200
    assert "class RoomEnvironment" in r_env.text


@requires_step4
def test_playwright_three_offscreen_capture_speed_and_determinism(tmp_path):
    schema = _sample_schema()
    renderer = ParametricRenderer(engine="v2", offscreen_backend="web", render_size=1024)

    png_1 = tmp_path / "web_1.png"
    res_1 = renderer.render(schema, png_1)
    assert res_1.error is None
    assert res_1.metadata["offscreen_backend"] == "playwright_three"

    with Image.open(png_1) as im1:
        assert im1.size == (1024, 1024)
        arr_1 = np.asarray(im1.convert("RGB"), dtype=np.int16)

    # Warm capture benchmark directly via capture_glb_png
    glb_path = Path(res_1.metadata["glb_path"])
    png_2 = tmp_path / "web_2.png"
    t0 = time.perf_counter()
    cap = capture_glb_png(glb_path, png_2, size=1024)
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_ms < 2000.0, f"Warm 1024px Three.js capture exceeded 2.0s budget: {warm_ms:.1f} ms"
    assert "flame_head" in cap["parts"]
    assert cap["materials"].get("flame_head") == "skin"
    assert cap["materials"].get("shirt_bust") == "cloth"

    with Image.open(png_2) as im2:
        assert im2.size == (1024, 1024)
        arr_2 = np.asarray(im2.convert("RGB"), dtype=np.int16)

    assert float(np.mean(np.abs(arr_1 - arr_2))) < 1.0


@requires_step4
def test_playwright_multiview_capture(tmp_path):
    schema = _sample_schema()
    png_path = tmp_path / "mv.png"
    res = ParametricRenderer(engine="v2", offscreen_backend="web", render_size=512).render(schema, png_path)
    assert res.error is None

    views = capture_glb_multiview(
        Path(res.metadata["glb_path"]),
        views=("front", "left_3q", "right_3q"),
        size=384,
    )
    assert set(views.keys()) == {"front", "left_3q", "right_3q"}
    for im in views.values():
        assert isinstance(im, Image.Image)
        assert im.size == (384, 384)

    arr_f = np.asarray(views["front"], dtype=np.int16)
    arr_l = np.asarray(views["left_3q"], dtype=np.int16)
    arr_r = np.asarray(views["right_3q"], dtype=np.int16)
    assert float(np.mean(np.abs(arr_f - arr_l))) > 5.0
    assert float(np.mean(np.abs(arr_l - arr_r))) > 5.0


@requires_step4
def test_offscreen_pyrender_fallback_and_explicit_override(tmp_path, monkeypatch):
    schema = _sample_schema()

    # 1. Explicit pyrender override
    out_py = tmp_path / "explicit_py.png"
    res_py = ParametricRenderer(engine="v2", offscreen_backend="pyrender", render_size=512).render(schema, out_py)
    assert res_py.error is None
    assert res_py.metadata["offscreen_backend"] == "pyrender"
    with Image.open(out_py) as im:
        assert im.size == (512, 512)

    # 2. Auto backend falls back cleanly to pyrender when web capture fails
    import src.renderers.web_capture as wc

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated headless WebGL crash")

    monkeypatch.setattr(wc, "capture_glb_png", _boom)
    out_fb = tmp_path / "fallback_py.png"
    res_fb = ParametricRenderer(engine="v2", offscreen_backend="auto", render_size=512).render(schema, out_fb)
    assert res_fb.error is None
    assert res_fb.metadata["offscreen_backend"] == "pyrender"
    assert out_fb.exists()
