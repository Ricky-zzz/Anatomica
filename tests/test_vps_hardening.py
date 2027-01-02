"""Tests for VPS hardening: FIFO queue, sparse glTF morphs, 1K default PBR, and browser capture."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from config.settings import Settings, settings
from src.renderers.flame.export import export_glb_with_extras
from src.renderers.ict.model import ict_model_available
from src.renderers.parametric import ParametricRenderer
from src.schema.trait_schema import AgeGroup, ClinicalSign, Laterality, MonkSkinTone, Severity, Sex, TraitSchema
from src.utils.job_queue import GenerationQueue
import web_app


def _make_png_data_url(size: int = 64) -> str:
    buf = BytesIO()
    Image.new("RGB", (size, size), (210, 175, 145)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_accessor_vec3(gltf: pygltflib.GLTF2, acc_idx: int) -> np.ndarray:
    """Decode either a dense or glTF 2.0 sparse VEC3 FLOAT accessor into a dense (N, 3) array."""
    blob = gltf.binary_blob() or b""
    acc = gltf.accessors[acc_idx]
    out = np.zeros((int(acc.count), 3), dtype=np.float32)
    if acc.bufferView is not None:
        bv = gltf.bufferViews[acc.bufferView]
        off = int(bv.byteOffset or 0) + int(acc.byteOffset or 0)
        out[:] = np.frombuffer(blob, dtype=np.float32, count=int(acc.count) * 3, offset=off).reshape(-1, 3)
    if acc.sparse is not None:
        sp = acc.sparse
        ibv = gltf.bufferViews[sp.indices.bufferView]
        ioff = int(ibv.byteOffset or 0) + int(sp.indices.byteOffset or 0)
        idtype = {
            pygltflib.UNSIGNED_BYTE: np.uint8,
            pygltflib.UNSIGNED_SHORT: np.uint16,
            pygltflib.UNSIGNED_INT: np.uint32,
        }[int(sp.indices.componentType)]
        idx = np.frombuffer(blob, dtype=idtype, count=int(sp.count), offset=ioff)

        vbv = gltf.bufferViews[sp.values.bufferView]
        voff = int(vbv.byteOffset or 0) + int(sp.values.byteOffset or 0)
        vals = np.frombuffer(blob, dtype=np.float32, count=int(sp.count) * 3, offset=voff).reshape(-1, 3)
        out[idx] = vals
    return out


def test_settings_vps_defaults_and_validation():
    s = Settings(_env_file=None)
    assert s.skin_texture_size == 1024
    assert s.max_concurrent_runs == 1
    assert s.client_capture_timeout_s == 30.0

    s_cli = Settings(_env_file=None, ARM2_OFFSCREEN_BACKEND="client", MAX_CONCURRENT_RUNS=2)
    assert s_cli.arm2_offscreen_backend == "client"
    assert s_cli.max_concurrent_runs == 2

    with pytest.raises(Exception):
        Settings(_env_file=None, MAX_CONCURRENT_RUNS=0)


def test_generation_queue_fifo_ordering_and_cancel():
    q = GenerationQueue(max_concurrent=1)

    t1 = q.enqueue("run_1")
    t2 = q.enqueue("run_2")
    cancel_3 = {"arm1": threading.Event(), "arm2": threading.Event()}
    t3 = q.enqueue("run_3", cancel_events=cancel_3)
    t4 = q.enqueue("run_4")

    assert q.snapshot() == {"active": 1, "queued": 3, "max_concurrent": 1}
    assert q.status_for("run_1")[0] == "active"
    assert q.status_for("run_2")[:2] == ("queued", 1)
    assert q.status_for("run_3")[:2] == ("queued", 2)
    assert q.status_for("run_4")[:2] == ("queued", 3)

    # Cancel run_3 while queued: run_4 shifts up cleanly
    cancel_3["arm1"].set()
    cancel_3["arm2"].set()
    gen3 = t3.wait_events(keepalive_interval=5.0, poll_interval=0.05)
    acquired_3 = None
    try:
        while True:
            next(gen3)
    except StopIteration as stop:
        acquired_3 = stop.value
    assert acquired_3 is False
    assert q.status_for("run_4")[:2] == ("queued", 2)

    # Release run_1 -> run_2 becomes active, run_4 moves to position 1
    order: list[str] = []
    positions_for_4: list[int] = []

    def _wait_and_record(ticket, name, track_pos=False):
        gen = ticket.wait_events(keepalive_interval=5.0, poll_interval=0.02)
        try:
            while True:
                ev = next(gen)
                if track_pos and isinstance(ev, dict) and ev.get("type") == "queued":
                    positions_for_4.append(int(ev["position"]))
        except StopIteration as stop:
            assert stop.value is True
        order.append(name)
        time.sleep(0.05)
        ticket.release()

    th2 = threading.Thread(target=_wait_and_record, args=(t2, "run_2"))
    th4 = threading.Thread(target=_wait_and_record, args=(t4, "run_4", True))
    th2.start()
    th4.start()
    time.sleep(0.05)
    t1.release()
    th2.join(timeout=3.0)
    th4.join(timeout=3.0)

    assert order == ["run_2", "run_4"]
    assert 1 in positions_for_4
    assert q.snapshot() == {"active": 0, "queued": 0, "max_concurrent": 1}


def test_sparse_gltf_morph_targets_exact_roundtrip_and_size_savings(tmp_path):
    # Create a mesh with 2,500 vertices and sparse morph deltas (only 120 vertices move)
    mesh = trimesh.creation.icosphere(subdivisions=4)
    n_verts = len(mesh.vertices)
    assert n_verts > 2000

    sparse_delta = np.zeros((n_verts, 3), dtype=np.float32)
    active_idx = np.arange(0, 120, dtype=np.int64)
    sparse_delta[active_idx, 0] = 0.015
    sparse_delta[active_idx, 1] = -0.022
    sparse_delta[active_idx, 2] = 0.008

    zero_delta = np.zeros((n_verts, 3), dtype=np.float32)

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="head_mesh", geom_name="head_mesh")
    glb_path = tmp_path / "sparse_test.glb"
    export_glb_with_extras(
        scene,
        glb_path,
        morph_targets_by_node={"head_mesh": {"blink_left": sparse_delta, "noop": zero_delta}},
    )

    gltf = pygltflib.GLTF2.load(str(glb_path))
    prim = gltf.meshes[0].primitives[0]
    assert len(prim.targets) == 2

    def _target_pos(target_entry) -> int:
        return int(target_entry["POSITION"] if isinstance(target_entry, dict) else target_entry.POSITION)

    pos_blink = _target_pos(prim.targets[0])
    pos_zero = _target_pos(prim.targets[1])

    acc_blink = gltf.accessors[pos_blink]
    assert acc_blink.bufferView is None
    assert acc_blink.sparse is not None
    assert acc_blink.sparse.count == 120

    decoded_blink = _decode_accessor_vec3(gltf, pos_blink)
    assert float(np.max(np.abs(decoded_blink - sparse_delta))) < 1e-6

    decoded_zero = _decode_accessor_vec3(gltf, pos_zero)
    assert float(np.max(np.abs(decoded_zero))) == 0.0


@pytest.mark.skipif(not ict_model_available(settings.ict_model_path), reason="ICT model not installed")
def test_ict_1024_default_and_skip_offscreen_compact_glb(tmp_path):
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=28.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.LEFT)],
    )
    progress_msgs: list[str] = []
    r = ParametricRenderer(engine="v3")
    res = r.render(schema, tmp_path / "compact.png", skip_offscreen=True, progress_cb=progress_msgs.append)

    assert res.error is None
    assert res.metadata["pbr_resolution"] == settings.skin_texture_size
    assert res.metadata["offscreen_backend"] == "client_pending"
    assert len(progress_msgs) >= 4

    glb_path = Path(res.metadata["glb_path"])
    assert glb_path.exists()
    glb_mb = glb_path.stat().st_size / (1024 * 1024)
    # With sparse morphs + 1024px textures, GLB should be well under the old 11.75 MB baseline
    assert glb_mb < 6.5, f"Expected compact GLB < 6.5 MB, got {glb_mb:.2f} MB"

    gltf = pygltflib.GLTF2.load(str(glb_path))
    sparse_targets = [
        a for a in (gltf.accessors or []) if getattr(a, "sparse", None) is not None
    ]
    assert len(sparse_targets) > 0


def test_web_health_headers_and_optional_internal_secret(monkeypatch):
    client = TestClient(web_app.app)
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["rss_mb"] > 0
    assert "queue" in body

    # Internal secret protection activates only when configured
    monkeypatch.setattr(settings, "internal_api_secret", "super-secret-token")
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", headers={"X-Anatomica-Secret": "wrong"}).status_code == 401
    assert client.get("/api/runs", headers={"X-Anatomica-Secret": "super-secret-token"}).status_code == 200


def test_client_capture_stream_handoff_without_playwright(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "llm_provider", "offline")
    monkeypatch.setattr(settings, "vlm_provider", "offline")
    monkeypatch.setattr(settings, "image_provider", "offline")
    monkeypatch.setattr(settings, "max_edit_loops", 0)
    monkeypatch.setattr(settings, "internal_api_secret", "")
    monkeypatch.setattr(settings, "results_dir", tmp_path)
    monkeypatch.setattr(settings, "arm1_dir", tmp_path / "arm1")
    monkeypatch.setattr(settings, "arm2_dir", tmp_path / "arm2")
    monkeypatch.setattr(settings, "runs_dir", tmp_path / "runs")
    monkeypatch.setattr(settings, "logs_dir", tmp_path / "logs")
    for d in (settings.arm1_dir, settings.arm2_dir, settings.runs_dir, settings.logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure server-side Playwright is NEVER called during client_capture=True
    import src.renderers.web_capture as wc

    def _forbid_playwright(*args, **kwargs):
        raise AssertionError("Server Playwright must not be invoked when client_capture=True")

    monkeypatch.setattr(wc, "capture_glb_png", _forbid_playwright)

    # Use a fast lightweight dummy GLB builder so this test runs in <1s
    def _fake_render(self, schema, output_path, *, skip_offscreen=False, progress_cb=None):
        from src.renderers.base import RenderResult

        if progress_cb:
            progress_cb("Building test GLB")
        glb_path = output_path.with_suffix(".glb")
        glb_path.write_bytes(b"glTF\x02\x00\x00\x00\x14\x00\x00\x00\x00\x00\x00\x00JSON")
        return RenderResult(
            arm="arm2_parametric",
            image_path=output_path,
            metadata={
                "arm2_engine": "v3",
                "model_source": "test_stub",
                "is_ict_native": True,
                "is_flame_native": False,
                "is_schematic": False,
                "glb_path": str(glb_path),
                "glb_file": glb_path.name,
                "offscreen_backend": "client_pending" if skip_offscreen else "pyrender",
                "offscreen_ms": 0.0,
                "parameters": self.map_schema_to_parameters(schema),
            },
            generation_time_ms=12.0,
        )

    monkeypatch.setattr(ParametricRenderer, "render", _fake_render)

    client = TestClient(web_app.app)
    events = []
    png_data_url = _make_png_data_url()

    # Starlette's synchronous TestClient buffers StreamingResponse until completion,
    # so simulate the asynchronous browser POST as soon as the server registers the capture slot.
    stop_watcher = threading.Event()
    posted_slots: list[tuple[str, int]] = []

    def _browser_poster() -> None:
        while not stop_watcher.is_set():
            with web_app._ACTIVE_RUNS_LOCK:
                keys = list(web_app._ACTIVE_CAPTURE_SLOTS.keys())
            for rid, att in keys:
                if (rid, att) in posted_slots:
                    continue
                posted_slots.append((rid, att))
                cap = client.post(
                    f"/api/runs/{rid}/arm2-capture",
                    json={"attempt": att, "image_data_url": png_data_url},
                )
                assert cap.status_code == 200
                assert cap.json()["accepted"] is True
                return
            stop_watcher.wait(0.02)

    watcher = threading.Thread(target=_browser_poster, daemon=True)
    watcher.start()
    try:
        with client.stream(
            "POST",
            "/api/runs/stream",
            json={"prompt": "adult female with right facial droop", "mode": "arm2", "client_capture": True},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-accel-buffering") == "no"
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                evt = json.loads(line[5:].strip())
                events.append(evt)
    finally:
        stop_watcher.set()
        watcher.join(timeout=2.0)

    assert len(posted_slots) == 1
    types = [e.get("type") for e in events]
    assert "arm2_glb_ready" in types
    assert "arm_complete" in types
    assert "run_complete" in types
    arm2_done = next(e for e in events if e.get("type") == "arm_complete")
    assert arm2_done["data"]["render_metadata"]["offscreen_backend"] == "browser_three"
