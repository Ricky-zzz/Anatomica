from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Dict, Optional
import uuid
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from config.settings import is_configured_secret, settings
from src.pipeline.orchestrator import GenerationPipeline
from src.schema.trait_schema import TraitSchema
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

app = FastAPI(title="Anatomica Studio", version="1.0.0")
app.mount("/results", StaticFiles(directory=str(settings.results_dir)), name="results")
VENDOR_DIR = WEB_DIR / "vendor"
if VENDOR_DIR.exists():
    app.mount("/vendor", StaticFiles(directory=str(VENDOR_DIR)), name="vendor")

_ACTIVE_RUNS_LOCK = threading.Lock()
_ACTIVE_RUN_CANCELS: Dict[str, Dict[str, threading.Event]] = {}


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


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="compare")
    model: Optional[str] = Field(default=None)
    image_model: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)


class RefineRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=1000)
    mode: Optional[str] = Field(default=None)
    model: Optional[str] = Field(default=None)
    image_model: Optional[str] = Field(default=None)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)


class StopArmRequest(BaseModel):
    arm: str = Field(default="all")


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
        "ict_native": ict_exists,
        "flame_native": flame_exists,
        "models": get_available_llm_models(),
        "image_models": DEFAULT_IMAGE_MODELS,
    }


@app.post("/api/runs/stream")
def stream_run(req: RunRequest):
    pipeline = GenerationPipeline()
    run_id = _new_run_id()
    cancel_events = _register_run_cancels(run_id)

    def event_stream():
        try:
            for event in pipeline.execute_run_stream(
                prompt=req.prompt.strip(),
                mode=req.mode,
                model_override=req.model,
                temperature=req.temperature,
                image_model_override=req.image_model,
                run_id=run_id,
                cancel_events=cancel_events,
            ):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            _unregister_run_cancels(run_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/runs/{run_id}/stop")
def stop_run_arm(run_id: str, req: StopArmRequest):
    arm = (req.arm or "all").strip().lower()
    if arm not in ("arm1", "arm2", "all"):
        raise HTTPException(status_code=400, detail="Invalid arm; expected arm1, arm2, or all")
    with _ACTIVE_RUNS_LOCK:
        events = _ACTIVE_RUN_CANCELS.get(run_id)
    if not events:
        return {"run_id": run_id, "arm": arm, "stopped": False, "detail": "Run is not active"}
    targets = ["arm1", "arm2"] if arm == "all" else [arm]
    for target in targets:
        if target in events:
            events[target].set()
    return {"run_id": run_id, "arm": arm, "stopped": True}


@app.post("/api/runs/{run_id}/refine/stream")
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

    def event_stream():
        try:
            for event in pipeline.execute_run_stream(
                prompt=f"{prior.get('prompt', '')} -> {req.instruction.strip()}",
                mode=mode,
                model_override=model,
                temperature=req.temperature if req.temperature is not None else prior.get("temperature"),
                base_schema=prior_schema,
                followup_instruction=req.instruction.strip(),
                image_model_override=image_model,
                run_id=new_run_id,
                cancel_events=cancel_events,
            ):
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            _unregister_run_cancels(new_run_id)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/api/runs")
def api_list_runs(q: str = Query(default=""), limit: int = Query(default=50, le=200)):
    return {
        "runs": list_runs(query=q, limit=limit),
        "result_files_count": count_result_files(),
    }


@app.delete("/api/runs")
def api_clear_runs(delete_results: bool = Query(default=True)):
    return clear_all_runs(delete_results=delete_results)


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str):
    run = load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: str, delete_results: bool = Query(default=True)):
    deleted = delete_run(run_id, delete_results=delete_results)
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found")
    return deleted


@app.get("/api/insights")
def api_insights():
    return compute_insights()


@app.get("/api/export")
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
