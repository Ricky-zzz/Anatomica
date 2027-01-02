import base64
from datetime import datetime
import gc
import hmac
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, Generator, Optional, Tuple
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import psutil
from pydantic import BaseModel, Field
import uvicorn

from config.settings import is_configured_secret, settings
from src.pipeline.orchestrator import GenerationPipeline
from src.schema.trait_schema import TraitSchema
from src.utils.job_queue import GenerationQueue
from src.utils.llm_client import fetch_opencode_models, get_available_llm_models
from src.utils.run_store import (
    clear_all_runs,
    compute_insights,
    count_result_files,
    delete_run,
    export_runs_csv,
    list_runs,
    load_run,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "src" / "web"

settings.results_dir.mkdir(parents=True, exist_ok=True)
settings.arm1_dir.mkdir(parents=True, exist_ok=True)
settings.arm2_dir.mkdir(parents=True, exist_ok=True)
settings.runs_dir.mkdir(parents=True, exist_ok=True)
settings.logs_dir.mkdir(parents=True, exist_ok=True)

DEFAULT_IMAGE_MODELS = [
    {"id": "gemini-3.1-flash-lite-image", "label": "Nano Banana 2 Lite (Google AI Studio)", "provider": "gemini"},
    {"id": "gemini-3.1-flash-image-preview", "label": "Nano Banana 2 (Google AI Studio)", "provider": "gemini"},
    {"id": "gemini-nano-banana-3", "label": "Nano Banana 3 (Google AI Studio)", "provider": "gemini"},
    {"id": "gemini-2.5-flash-image", "label": "Gemini 2.5 Flash Image (Google AI Studio)", "provider": "gemini"},
    {"id": "gemini-nano-banana-2.1", "label": "Nano Banana 2.1 (OpenCode)", "provider": "opencode"},
    {"id": "grok-imagine-image-2.0", "label": "Grok Imagine 2.0 (OpenCode)", "provider": "opencode"},
    {"id": "black-forest-labs/flux-3-image-klein", "label": "FLUX 3 Image Klein (NVIDIA NIM)", "provider": "nvidia"},
    {"id": "@cf/black-forest-labs/flux-2-klein-9b", "label": "FLUX.2 Klein 9B (Cloudflare)", "provider": "cloudflare"},
    {"id": "@cf/black-forest-labs/flux-2-dev", "label": "FLUX.2 Dev (Cloudflare)", "provider": "cloudflare"},
    {"id": "@cf/leonardo/lucid-origin", "label": "Leonardo Lucid Origin (Cloudflare)", "provider": "cloudflare"},
    {"id": "@cf/black-forest-labs/flux-1-schnell", "label": "FLUX.1 Schnell (Cloudflare)", "provider": "cloudflare"},
]

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}
MAX_CLIENT_CAPTURE_BYTES = 12 * 1024 * 1024  # 12 MB safety ceiling for browser PNG uploads

app = FastAPI(title="Anatomica Studio", version="1.0.0")
app.mount("/results", StaticFiles(directory=str(settings.results_dir)), name="results")
VENDOR_DIR = WEB_DIR / "vendor"
if VENDOR_DIR.exists():
    app.mount("/vendor", StaticFiles(directory=str(VENDOR_DIR)), name="vendor")

_ACTIVE_RUNS_LOCK = threading.Lock()
_ACTIVE_RUN_CANCELS: Dict[str, Dict[str, threading.Event]] = {}
_ACTIVE_CAPTURE_SLOTS: Dict[Tuple[str, int], Dict[str, Any]] = {}
_RUN_QUEUE = GenerationQueue(max_concurrent=settings.max_concurrent_runs)


def _require_internal_secret(
    x_anatomica_secret: Optional[str] = Header(default=None, alias="X-Anatomica-Secret"),
) -> None:
    """Enforce X-Anatomica-Secret only when ANATOMICA_INTERNAL_SECRET is configured."""
    expected = (settings.internal_api_secret or "").strip()
    if not is_configured_secret(expected):
        return
    if not x_anatomica_secret or not hmac.compare_digest(x_anatomica_secret.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid or missing internal API secret")


def _new_run_id() -> str:
    return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def _register_run_cancels(run_id: str) -> Dict[str, threading.Event]:
    events = {"arm1": threading.Event(), "arm2": threading.Event()}
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUN_CANCELS[run_id] = events
    return events


def _unregister_run_cancels(run_id: str) -> None:
    with _ACTIVE_RUNS_LOCK:
        _ACTIVE_RUN_CANCELS.pop(run_id, None)
        stale_keys = [k for k in _ACTIVE_CAPTURE_SLOTS if k[0] == run_id]
        for k in stale_keys:
            slot = _ACTIVE_CAPTURE_SLOTS.pop(k, None)
            if slot is not None:
                slot["event"].set()


class _ClientCaptureBridge:
    """Synchronizes server-side Arm 2 VLM verification with browser-captured frontal PNGs."""

    def __init__(self, run_id: str, timeout_s: float) -> None:
        self.run_id = run_id
        self.timeout_s = max(1.0, float(timeout_s))

    def prepare(self, attempt: int, target_path: Path) -> None:
        slot = {
            "event": threading.Event(),
            "target_path": Path(target_path),
            "status": "pending",
            "error": None,
            "started_at": time.perf_counter(),
            "finished_at": None,
        }
        with _ACTIVE_RUNS_LOCK:
            _ACTIVE_CAPTURE_SLOTS[(self.run_id, int(attempt))] = slot

    def wait(
        self,
        attempt: int,
        cancel_events: Optional[Dict[str, threading.Event]] = None,
    ) -> Dict[str, Any]:
        key = (self.run_id, int(attempt))
        with _ACTIVE_RUNS_LOCK:
            slot = _ACTIVE_CAPTURE_SLOTS.get(key)
        if slot is None:
            return {"ok": False, "error": "Capture slot not registered", "elapsed_ms": 0.0}

        deadline = time.perf_counter() + self.timeout_s
        arm2_cancel = (cancel_events or {}).get("arm2")
        try:
            while not slot["event"].is_set():
                if arm2_cancel is not None and arm2_cancel.is_set():
                    return {
                        "ok": False,
                        "error": "Cancelled by user",
                        "elapsed_ms": (time.perf_counter() - slot["started_at"]) * 1000.0,
                    }
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return {
                        "ok": False,
                        "error": f"Timed out after {self.timeout_s:.1f}s waiting for browser capture",
                        "elapsed_ms": (time.perf_counter() - slot["started_at"]) * 1000.0,
                    }
                slot["event"].wait(timeout=min(0.15, remaining))

            end_t = slot.get("finished_at") or time.perf_counter()
            elapsed_ms = (end_t - slot["started_at"]) * 1000.0
            if slot.get("status") == "ok" and slot["target_path"].exists():
                return {"ok": True, "error": None, "elapsed_ms": elapsed_ms}
            return {
                "ok": False,
                "error": slot.get("error") or "Browser capture failed",
                "elapsed_ms": elapsed_ms,
            }
        finally:
            with _ACTIVE_RUNS_LOCK:
                _ACTIVE_CAPTURE_SLOTS.pop(key, None)


def _stream_with_queue_and_keepalive(
    run_id: str,
    cancel_events: Dict[str, threading.Event],
    produce_events: Any,
    keepalive_s: float = 3.0,
) -> Generator[str, None, None]:
    """Gate execution behind the FIFO queue and emit proxy-safe SSE keepalives."""
    ticket = _RUN_QUEUE.enqueue(run_id, cancel_events=cancel_events)
    try:
        wait_gen = ticket.wait_events(keepalive_interval=keepalive_s)
        acquired = False
        while True:
            try:
                ev = next(wait_gen)
            except StopIteration as stop:
                acquired = bool(stop.value)
                break
            if ev is None:
                yield ": keepalive\n\n"
            else:
                yield f"data: {json.dumps(ev, default=str)}\n\n"

        if not acquired:
            yield f"data: {json.dumps({'type': 'run_stopped', 'run_id': run_id})}\n\n"
            return

        out_q: "queue.Queue[tuple]" = queue.Queue()

        def _worker() -> None:
            try:
                for event in produce_events():
                    out_q.put(("event", event))
            except Exception as exc:
                out_q.put(("error", exc))
            finally:
                out_q.put(("done", None))

        worker_thread = threading.Thread(target=_worker, name=f"anatomica-run-{run_id}", daemon=True)
        worker_thread.start()

        while True:
            try:
                kind, payload = out_q.get(timeout=keepalive_s)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if kind == "event":
                yield f"data: {json.dumps(payload, default=str)}\n\n"
            elif kind == "error":
                raise payload
            elif kind == "done":
                break
        worker_thread.join(timeout=1.0)
    finally:
        # Cancel any background pipeline steps if the client disconnected mid-stream.
        for ev in cancel_events.values():
            ev.set()
        ticket.release()
        _unregister_run_cancels(run_id)
        gc.collect()


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="compare")
    model: Optional[str] = Field(default=None)
    image_model: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    client_capture: bool = Field(default=False)


class RefineRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=1000)
    mode: Optional[str] = Field(default=None)
    model: Optional[str] = Field(default=None)
    image_model: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    client_capture: bool = Field(default=False)


class StopArmRequest(BaseModel):
    arm: str = Field(default="all")


class Arm2CaptureRequest(BaseModel):
    attempt: int = Field(default=1, ge=1, le=10)
    image_data_url: Optional[str] = Field(default=None)
    failed: bool = Field(default=False)
    error: Optional[str] = Field(default=None, max_length=500)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = WEB_DIR / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/styles.css")
def styles():
    css_path = WEB_DIR / "styles.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="Stylesheet not found")
    return FileResponse(
        css_path,
        media_type="text/css",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/anatomica_viewer.js")
def anatomica_viewer_js():
    js_path = WEB_DIR / "anatomica_viewer.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="Viewer module not found")
    return FileResponse(
        js_path,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/render.html", response_class=HTMLResponse)
def render_page():
    render_path = WEB_DIR / "render.html"
    if not render_path.exists():
        raise HTTPException(status_code=404, detail="Render page not found")
    return HTMLResponse(
        render_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
def api_health():
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    return {
        "status": "ok",
        "rss_mb": rss_mb,
        "queue": _RUN_QUEUE.snapshot(),
        "arm2_engine": settings.arm2_engine,
        "skin_texture_size": settings.skin_texture_size,
        "arm2_offscreen_backend": settings.arm2_offscreen_backend,
    }


@app.get("/api/config")
def get_config():
    from src.renderers.ict.model import ict_model_available

    flame_exists = settings.flame_model_path.exists() or (settings.flame_model_path.parent / "flame2023_Open.pkl").exists()
    ict_exists = ict_model_available(settings.ict_model_path)
    llm_prov = (settings.llm_provider or "opencode").strip().lower()
    default_model = settings.gemini_model if llm_prov == "gemini" else settings.opencode_model
    return {
        "llm_provider": settings.llm_provider,
        "vlm_provider": settings.vlm_provider,
        "image_provider": settings.image_provider,
        "default_model": default_model,
        "opencode_model": settings.opencode_model,
        "opencode_image_model": settings.opencode_image_model,
        "gemini_model": settings.gemini_model,
        "gemini_image_model": settings.gemini_image_model,
        "nvidia_image_model": settings.nvidia_image_model,
        "cloudflare_image_model": settings.cloudflare_image_model,
        "temperature": settings.llm_temperature,
        "opencode_configured": is_configured_secret(settings.opencode_api_key),
        "nvidia_configured": is_configured_secret(settings.nvidia_api_key),
        "cloudflare_configured": (
            is_configured_secret(settings.cloudflare_account_id)
            and is_configured_secret(settings.cloudflare_api_token)
        ),
        "gemini_configured": is_configured_secret(settings.gemini_api_key),
        "arm2_engine": settings.arm2_engine,
        "skin_texture_size": settings.skin_texture_size,
        "arm2_offscreen_backend": settings.arm2_offscreen_backend,
        "max_concurrent_runs": settings.max_concurrent_runs,
        "ict_native": ict_exists,
        "flame_native": flame_exists,
        "models": get_available_llm_models(),
        "image_models": DEFAULT_IMAGE_MODELS,
    }


@app.post("/api/runs/stream", dependencies=[Depends(_require_internal_secret)])
def stream_run(req: RunRequest):
    pipeline = GenerationPipeline()
    run_id = _new_run_id()
    cancel_events = _register_run_cancels(run_id)
    use_client_capture = bool(req.client_capture)
    capture_bridge = (
        _ClientCaptureBridge(run_id, timeout_s=settings.client_capture_timeout_s)
        if use_client_capture
        else None
    )

    def _produce():
        return pipeline.execute_run_stream(
            prompt=req.prompt.strip(),
            mode=req.mode,
            model_override=req.model,
            temperature=req.temperature,
            image_model_override=req.image_model,
            run_id=run_id,
            cancel_events=cancel_events,
            client_capture=use_client_capture,
            capture_bridge=capture_bridge,
        )

    return StreamingResponse(
        _stream_with_queue_and_keepalive(run_id, cancel_events, _produce),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.post("/api/runs/{run_id}/arm2-capture", dependencies=[Depends(_require_internal_secret)])
def submit_arm2_capture(run_id: str, req: Arm2CaptureRequest):
    key = (run_id, int(req.attempt))
    with _ACTIVE_RUNS_LOCK:
        slot = _ACTIVE_CAPTURE_SLOTS.get(key)
    if slot is None:
        raise HTTPException(status_code=404, detail="No active Arm 2 capture slot for this run/attempt")

    if req.failed or not req.image_data_url:
        slot["status"] = "failed"
        slot["error"] = req.error or "Client reported capture failure"
        slot["finished_at"] = time.perf_counter()
        slot["event"].set()
        return {"run_id": run_id, "attempt": req.attempt, "accepted": False}

    prefix = "data:image/png;base64,"
    data_url = req.image_data_url.strip()
    if not data_url.startswith(prefix):
        raise HTTPException(status_code=400, detail="Expected data:image/png;base64,... payload")

    try:
        raw_bytes = base64.b64decode(data_url[len(prefix) :], validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 PNG payload: {exc}") from exc

    if len(raw_bytes) == 0 or len(raw_bytes) > MAX_CLIENT_CAPTURE_BYTES:
        raise HTTPException(status_code=400, detail="Captured PNG exceeds allowed size limit")

    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            im.load()
            rgb = im.convert("RGB")
            target_path: Path = slot["target_path"]
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_path.with_suffix(".tmp.png")
            rgb.save(tmp_path, format="PNG")
            os.replace(tmp_path, target_path)
    except Exception as exc:
        slot["status"] = "failed"
        slot["error"] = f"Invalid PNG image: {exc}"
        slot["finished_at"] = time.perf_counter()
        slot["event"].set()
        raise HTTPException(status_code=400, detail=f"Invalid PNG image: {exc}") from exc

    slot["status"] = "ok"
    slot["error"] = None
    slot["finished_at"] = time.perf_counter()
    slot["event"].set()
    return {"run_id": run_id, "attempt": req.attempt, "accepted": True}


@app.post("/api/runs/{run_id}/stop", dependencies=[Depends(_require_internal_secret)])
def stop_run_arm(run_id: str, req: StopArmRequest):
    arm = (req.arm or "all").strip().lower()
    if arm not in ("arm1", "arm2", "all"):
        raise HTTPException(status_code=400, detail="Invalid arm; expected arm1, arm2, or all")
    with _ACTIVE_RUNS_LOCK:
        events = _ACTIVE_RUN_CANCELS.get(run_id)
        capture_slots = [slot for (rid, _att), slot in _ACTIVE_CAPTURE_SLOTS.items() if rid == run_id]
    if not events:
        return {"run_id": run_id, "arm": arm, "stopped": False, "detail": "Run is not active"}
    targets = ["arm1", "arm2"] if arm == "all" else [arm]
    for target in targets:
        if target in events:
            events[target].set()
    if arm in ("arm2", "all"):
        for slot in capture_slots:
            slot["event"].set()
    if all(ev.is_set() for ev in events.values()):
        _RUN_QUEUE.release(run_id)
    return {"run_id": run_id, "arm": arm, "stopped": True}


@app.post("/api/runs/{run_id}/refine/stream", dependencies=[Depends(_require_internal_secret)])
def refine_run(run_id: str, req: RefineRequest):
    prior = load_run(run_id)
    if not prior:
        raise HTTPException(status_code=404, detail="Run not found")

    prior_schema = TraitSchema(**prior["schema"])
    pipeline = GenerationPipeline()
    mode = req.mode or prior.get("mode", "compare")
    model = req.model or prior.get("model")
    prior_img_model = (prior.get("arms", {}).get("arm1") or {}).get("render_metadata", {}).get("model")
    image_model = req.image_model or prior_img_model
    new_run_id = _new_run_id()
    cancel_events = _register_run_cancels(new_run_id)
    use_client_capture = bool(req.client_capture)
    capture_bridge = (
        _ClientCaptureBridge(new_run_id, timeout_s=settings.client_capture_timeout_s)
        if use_client_capture
        else None
    )

    def _produce():
        return pipeline.execute_run_stream(
            prompt=f"{prior.get('prompt', '')} -> {req.instruction.strip()}",
            mode=mode,
            model_override=model,
            temperature=req.temperature if req.temperature is not None else prior.get("temperature"),
            base_schema=prior_schema,
            followup_instruction=req.instruction.strip(),
            image_model_override=image_model,
            run_id=new_run_id,
            cancel_events=cancel_events,
            client_capture=use_client_capture,
            capture_bridge=capture_bridge,
        )

    return StreamingResponse(
        _stream_with_queue_and_keepalive(new_run_id, cancel_events, _produce),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.get("/api/runs", dependencies=[Depends(_require_internal_secret)])
def api_list_runs(q: str = Query(default=""), limit: int = Query(default=50, le=200)):
    return {
        "runs": list_runs(query=q, limit=limit),
        "result_files_count": count_result_files(),
    }


@app.delete("/api/runs", dependencies=[Depends(_require_internal_secret)])
def api_clear_runs(delete_results: bool = Query(default=True)):
    return clear_all_runs(delete_results=delete_results)


@app.get("/api/runs/{run_id}", dependencies=[Depends(_require_internal_secret)])
def api_get_run(run_id: str):
    run = load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.delete("/api/runs/{run_id}", dependencies=[Depends(_require_internal_secret)])
def api_delete_run(run_id: str, delete_results: bool = Query(default=True)):
    deleted = delete_run(run_id, delete_results=delete_results)
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found")
    return deleted


@app.get("/api/insights", dependencies=[Depends(_require_internal_secret)])
def api_insights():
    return compute_insights()


@app.get("/api/export", dependencies=[Depends(_require_internal_secret)])
def api_export(format: str = Query(default="csv")):
    if format.lower() == "json":
        return PlainTextResponse(
            json.dumps({"runs": list_runs(limit=1000)}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=anatomica_runs.json"},
        )
    return PlainTextResponse(
        export_runs_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=anatomica_runs.csv"},
    )


if __name__ == "__main__":
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)
