"""Persistent headless Playwright + Three.js r169 offscreen PNG renderer."""

from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, Optional, Sequence
import uuid

from PIL import Image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
WEB_DIR = BASE_DIR / "src" / "web"

MIME_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".hdr": "application/octet-stream",
    ".bin": "application/octet-stream",
    ".png": "image/png",
    ".woff2": "font/woff2",
}


class _WebCaptureHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _AssetRegistry:
    """Thread-safe static + ephemeral GLB file server for Playwright."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._glb_map: Dict[str, Path] = {}
        self._server: Optional[_WebCaptureHttpServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: Optional[int] = None

    def ensure_started(self) -> int:
        with self._lock:
            if self._server is not None and self.port is not None:
                return self.port

            registry = self

            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, format: str, *args: Any) -> None:
                    return

                def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(data)

                def do_GET(self) -> None:
                    req_path = self.path.split("?", 1)[0].lstrip("/")
                    if req_path.startswith("glb/"):
                        token = req_path[4:]
                        glb_file = registry.get_glb(token)
                        if glb_file is None or not glb_file.exists():
                            self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain", b"GLB not found")
                            return
                        self._send_bytes(HTTPStatus.OK, MIME_TYPES[".glb"], glb_file.read_bytes())
                        return

                    if not req_path:
                        req_path = "render.html"
                    target = (WEB_DIR / req_path).resolve()
                    try:
                        target.relative_to(WEB_DIR.resolve())
                    except ValueError:
                        self._send_bytes(HTTPStatus.FORBIDDEN, "text/plain", b"Forbidden")
                        return

                    if not target.is_file():
                        self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")
                        return

                    ctype = MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
                    self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())

            self._server = _WebCaptureHttpServer(("127.0.0.1", 0), Handler)
            self.port = int(self._server.server_address[1])
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="anatomica-web-capture-http",
                daemon=True,
            )
            self._thread.start()
            return self.port

    def register_glb(self, glb_path: Path) -> str:
        token = f"{uuid.uuid4().hex}.glb"
        with self._lock:
            self._glb_map[token] = Path(glb_path).resolve()
        return token

    def unregister_glb(self, token: str) -> None:
        with self._lock:
            self._glb_map.pop(token, None)

    def get_glb(self, token: str) -> Optional[Path]:
        with self._lock:
            return self._glb_map.get(token)

    def stop(self) -> None:
        with self._lock:
            srv = self._server
            self._server = None
            self.port = None
            self._glb_map.clear()
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


def _find_playwright_executables() -> list[Path]:
    """Discover installed Chromium headless shell / Chromium executables locally."""
    roots = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        roots.append(Path(local_app) / "ms-playwright")
    roots.append(Path.home() / "AppData" / "Local" / "ms-playwright")
    roots.append(Path.home() / ".cache" / "ms-playwright")

    found: list[Path] = []
    seen: set[Path] = set()
    patterns = (
        "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
        "chromium-*/chrome-win64/chrome.exe",
        "chromium_headless_shell-*/chrome-headless-shell-linux/chrome-headless-shell",
        "chromium-*/chrome-linux/chrome",
    )
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            for cand in sorted(root.glob(pat), reverse=True):
                res = cand.resolve()
                if res.is_file() and res not in seen:
                    seen.add(res)
                    found.append(res)
    return found


def _launch_chromium(pw: Any) -> Any:
    """Launch headless Chromium with hardware ANGLE WebGL2 enabled (or channel fallback)."""
    gpu_args = [
        "--use-gl=angle",
        "--use-angle=d3d11",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
    ]
    attempts: list[tuple[str, Dict[str, Any]]] = [
        ("default", {"args": gpu_args}),
    ]
    for exe in _find_playwright_executables():
        attempts.append((f"exe:{exe.name}", {"executable_path": str(exe), "args": gpu_args}))
    attempts.append(("channel:chrome", {"channel": "chrome", "args": gpu_args}))
    attempts.append(("channel:msedge", {"channel": "msedge", "args": gpu_args}))
    attempts.append(("default_no_gpu_flags", {}))

    errors: list[str] = []
    for label, kw in attempts:
        try:
            browser = pw.chromium.launch(headless=True, **kw)
            logger.info(f"Launched Playwright headless browser ({label})")
            return browser
        except Exception as exc:
            errors.append(f"{label}: {str(exc).splitlines()[0]}")
    raise RuntimeError("No Playwright Chromium/Edge executable could be launched: " + "; ".join(errors))


@dataclass
class _WorkerTask:
    fn_name: str
    payload: Dict[str, Any]
    reply: "queue.Queue[tuple[bool, Any]]"


class _WebCaptureWorker:
    """Single-thread Playwright worker maintaining one warm Three.js r169 page."""

    def __init__(self, assets: _AssetRegistry) -> None:
        self._assets = assets
        self._lock = threading.Lock()
        self._tasks: Optional[queue.Queue[Optional[_WorkerTask]]] = None
        self._thread: Optional[threading.Thread] = None

    def _ensure_worker(self) -> queue.Queue[Optional[_WorkerTask]]:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._tasks is not None:
                return self._tasks
            q: queue.Queue[Optional[_WorkerTask]] = queue.Queue()
            ready_q: queue.Queue[Optional[Exception]] = queue.Queue(maxsize=1)
            self._tasks = q
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(q, ready_q),
                name="anatomica-playwright-worker",
                daemon=True,
            )
            self._thread.start()
            init_err = ready_q.get(timeout=45.0)
            if init_err is not None:
                self._tasks = None
                self._thread = None
                raise RuntimeError(f"Playwright Three.js worker init failed: {init_err}") from init_err
            return q

    def _run_loop(
        self,
        task_q: "queue.Queue[Optional[_WorkerTask]]",
        ready_q: "queue.Queue[Optional[Exception]]",
    ) -> None:
        from playwright.sync_api import sync_playwright

        pw = None
        browser = None
        context = None
        page = None
        try:
            port = self._assets.ensure_started()
            pw = sync_playwright().start()
            browser = _launch_chromium(pw)
            context = browser.new_context(viewport={"width": 1024, "height": 1024}, device_scale_factor=1)
            page = context.new_page()
            console_errors: list[str] = []
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{port}/render.html", wait_until="domcontentloaded", timeout=25000)
            page.wait_for_function("() => Boolean(window.__anatomicaReady)", timeout=25000)
            if console_errors:
                raise RuntimeError(f"render.html page error: {console_errors[0]}")
            ready_q.put(None)
        except Exception as exc:
            ready_q.put(exc)
            for closer in (page, context, browser, pw):
                try:
                    if closer is not None:
                        closer.close() if hasattr(closer, "close") else closer.stop()
                except Exception:
                    pass
            return

        try:
            while True:
                task = task_q.get()
                if task is None:
                    break
                try:
                    if task.fn_name == "render_glb":
                        res = page.evaluate(
                            "([url, opts]) => window.renderGlb(url, opts)",
                            [task.payload["glb_url"], task.payload["opts"]],
                        )
                    elif task.fn_name == "render_views":
                        res = page.evaluate(
                            "([url, views, opts]) => window.renderViews(url, views, opts)",
                            [task.payload["glb_url"], task.payload["views"], task.payload["opts"]],
                        )
                    elif task.fn_name == "benchmark_fps":
                        res = page.evaluate(
                            "([url, opts]) => window.benchmarkGlbFps(url, opts)",
                            [task.payload["glb_url"], task.payload["opts"]],
                        )
                    else:
                        raise ValueError(f"Unknown web capture task: {task.fn_name}")
                    task.reply.put((True, res))
                except Exception as exc:
                    task.reply.put((False, exc))
        finally:
            for obj, method in ((page, "close"), (context, "close"), (browser, "close"), (pw, "stop")):
                try:
                    if obj is not None:
                        getattr(obj, method)()
                except Exception:
                    pass

    def call(self, fn_name: str, payload: Dict[str, Any], timeout_s: float = 30.0) -> Any:
        task_q = self._ensure_worker()
        reply_q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)
        task_q.put(_WorkerTask(fn_name=fn_name, payload=payload, reply=reply_q))
        ok, res = reply_q.get(timeout=timeout_s)
        if not ok:
            raise res
        return res

    def stop(self) -> None:
        with self._lock:
            q = self._tasks
            t = self._thread
            self._tasks = None
            self._thread = None
        if q is not None:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=5.0)


_ASSET_REGISTRY = _AssetRegistry()
_CAPTURE_WORKER = _WebCaptureWorker(_ASSET_REGISTRY)


def _decode_data_url_png(data_url: str) -> bytes:
    prefix = "data:image/png;base64,"
    if not data_url.startswith(prefix):
        raise ValueError("Expected data:image/png;base64,... URL from browser canvas")
    return base64.b64decode(data_url[len(prefix) :])


def capture_glb_png(
    glb_path: Path,
    output_path: Path,
    size: int = 1024,
    view: str = "front",
    bg_hex: Optional[int] = None,
    timeout_s: float = 30.0,
    exposure: Optional[float] = None,
    environment_intensity: Optional[float] = None,
    exam_action: Optional[str] = None,
    severity: Optional[float] = None,
    morph_weights: Optional[Dict[str, float]] = None,
    lighting_mode: str = "clinical",
) -> Dict[str, Any]:
    """Capture a single offscreen PNG from a GLB using headless Chromium + Three.js r169."""
    glb_path = Path(glb_path)
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")

    port = _ASSET_REGISTRY.ensure_started()
    token = _ASSET_REGISTRY.register_glb(glb_path)
    t0 = time.perf_counter()
    try:
        opts: Dict[str, Any] = {
            "size": int(size),
            "view": str(view),
            "lightingMode": str(lighting_mode),
        }
        if bg_hex is not None:
            opts["bgHex"] = int(bg_hex)
        if exposure is not None:
            opts["exposure"] = float(exposure)
        if environment_intensity is not None:
            opts["environmentIntensity"] = float(environment_intensity)
        if exam_action is not None:
            opts["examAction"] = str(exam_action)
        if severity is not None:
            opts["severity"] = float(severity)
        if morph_weights is not None:
            opts["morphWeights"] = {str(k): float(v) for k, v in morph_weights.items()}
        result = _CAPTURE_WORKER.call(
            "render_glb",
            {"glb_url": f"http://127.0.0.1:{port}/glb/{token}", "opts": opts},
            timeout_s=timeout_s,
        )
        png_bytes = _decode_data_url_png(result["dataUrl"])
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "output_path": str(output_path),
            "size": int(size),
            "view": view,
            "capture_ms": round(elapsed_ms, 2),
            "parts": result.get("parts") or [],
            "materials": result.get("materials") or {},
            "morph_targets": result.get("morphTargets") or [],
            "rig": result.get("rig"),
            "gl_renderer": result.get("glRenderer"),
            "lighting_mode": result.get("lightingMode", lighting_mode),
            "env_source": result.get("envSource"),
            "shader_errors": result.get("shaderErrors") or [],
        }
    finally:
        _ASSET_REGISTRY.unregister_glb(token)


def capture_glb_multiview(
    glb_path: Path,
    views: Sequence[str] = ("front", "left_3q", "right_3q"),
    size: int = 768,
    bg_hex: Optional[int] = None,
    timeout_s: float = 30.0,
    lighting_mode: str = "clinical",
) -> Dict[str, Image.Image]:
    """Capture multiple camera views from one GLB load in headless Chromium."""
    glb_path = Path(glb_path)
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")

    port = _ASSET_REGISTRY.ensure_started()
    token = _ASSET_REGISTRY.register_glb(glb_path)
    try:
        opts: Dict[str, Any] = {"size": int(size), "lightingMode": str(lighting_mode)}
        if bg_hex is not None:
            opts["bgHex"] = int(bg_hex)
        result = _CAPTURE_WORKER.call(
            "render_views",
            {
                "glb_url": f"http://127.0.0.1:{port}/glb/{token}",
                "views": list(views),
                "opts": opts,
            },
            timeout_s=timeout_s,
        )
        images: Dict[str, Image.Image] = {}
        for v_name, data_url in (result.get("views") or {}).items():
            png_bytes = _decode_data_url_png(data_url)
            with Image.open(BytesIO(png_bytes)) as im:
                images[v_name] = im.convert("RGB")
        return images
    finally:
        _ASSET_REGISTRY.unregister_glb(token)


def benchmark_glb_fps(
    glb_path: Path,
    size: int = 1024,
    frames: int = 90,
    view: str = "front",
    bg_hex: Optional[int] = None,
    timeout_s: float = 45.0,
    lighting_mode: str = "clinical",
) -> Dict[str, Any]:
    """Measure live WebGL2 frame rate & shader compile health on a GLB in headless Chromium."""
    glb_path = Path(glb_path)
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")

    port = _ASSET_REGISTRY.ensure_started()
    token = _ASSET_REGISTRY.register_glb(glb_path)
    try:
        opts: Dict[str, Any] = {
            "size": int(size),
            "frames": int(frames),
            "view": str(view),
            "lightingMode": str(lighting_mode),
        }
        if bg_hex is not None:
            opts["bgHex"] = int(bg_hex)
        return _CAPTURE_WORKER.call(
            "benchmark_fps",
            {"glb_url": f"http://127.0.0.1:{port}/glb/{token}", "opts": opts},
            timeout_s=timeout_s,
        )
    finally:
        _ASSET_REGISTRY.unregister_glb(token)


def shutdown_web_capture() -> None:
    """Tear down persistent Playwright browser worker and local HTTP asset server."""
    _CAPTURE_WORKER.stop()
    _ASSET_REGISTRY.stop()


atexit.register(shutdown_web_capture)
