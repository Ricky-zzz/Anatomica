"""Concurrent professor stress-test for Anatomica (local or Azure/Hostinger VPS).

Examples:
    # Self-hosted offline 4-prof Arm 2 stress test (zero API keys needed):
    .venv\\Scripts\\python.exe scripts/stress_test_vps.py --self-host --concurrency 4 --simulate-browser-capture

    # Against a running Azure / Hostinger VPS instance:
    python scripts/stress_test_vps.py --url http://127.0.0.1:8000 --concurrency 4 --mode arm2 --simulate-browser-capture
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
from PIL import Image

SAMPLE_PROMPTS = [
    "elderly male with jaundice, pale lips, and severe left eyelid ptosis, monk_5",
    "adult female with right facial droop and epiphora on the right eye, monk_4",
    "teenage girl with left facial droop and runny nose, monk_3",
    "infant boy with flushed cheeks and diaphoresis, monk_6",
]


def _make_dummy_png_data_url(size: int = 256) -> str:
    buf = BytesIO()
    Image.new("RGB", (size, size), (220, 185, 155)).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 30.0, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_err = ""
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", headers=headers, timeout=3.0)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s: {last_err}")


def _run_single_client(
    idx: int,
    base_url: str,
    prompt: str,
    mode: str,
    simulate_browser_capture: bool,
    dummy_png_url: str,
    headers: Dict[str, str],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    first_event_ms: Optional[float] = None
    glb_ready_ms: Optional[float] = None
    queued_positions: List[int] = []
    glb_url: Optional[str] = None
    run_id: Optional[str] = None
    offscreen_backend: Optional[str] = None
    status = "unknown"
    error: Optional[str] = None
    step_events = 0

    payload = {
        "prompt": prompt,
        "mode": mode,
        "client_capture": simulate_browser_capture,
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
            with client.stream("POST", f"{base_url}/api/runs/stream", json=payload, headers=headers) as resp:
                if resp.status_code != 200:
                    return {
                        "client": idx + 1,
                        "ok": False,
                        "error": f"HTTP {resp.status_code}",
                        "total_s": round(time.perf_counter() - t0, 2),
                    }
                x_accel = resp.headers.get("x-accel-buffering", "")
                for line in resp.iter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    evt = json.loads(line[5:].strip())
                    now_ms = (time.perf_counter() - t0) * 1000.0
                    if first_event_ms is None:
                        first_event_ms = now_ms
                    etype = evt.get("type")
                    if etype == "queued":
                        queued_positions.append(int(evt.get("position", 0)))
                        run_id = evt.get("run_id") or run_id
                    elif etype == "run_start":
                        run_id = evt.get("run_id") or run_id
                    elif etype == "step_update":
                        step_events += 1
                    elif etype == "arm2_glb_ready":
                        glb_ready_ms = now_ms
                        glb_url = evt.get("glb_url")
                        cap_rid = evt.get("run_id") or run_id
                        attempt = int(evt.get("attempt", 1))
                        if simulate_browser_capture and cap_rid:
                            client.post(
                                f"{base_url}/api/runs/{cap_rid}/arm2-capture",
                                json={"attempt": attempt, "image_data_url": dummy_png_url},
                                headers=headers,
                                timeout=15.0,
                            )
                    elif etype == "arm_complete" and evt.get("arm") == "arm2":
                        data = evt.get("data") or {}
                        glb_url = data.get("glb_url") or glb_url
                        offscreen_backend = (data.get("render_metadata") or {}).get("offscreen_backend")
                    elif etype == "run_complete":
                        status = "complete"
                    elif etype == "run_stopped":
                        status = "stopped"

            glb_raw_mb: Optional[float] = None
            glb_gz_mb: Optional[float] = None
            if glb_url:
                g_resp = client.get(f"{base_url}{glb_url}", headers=headers, timeout=30.0)
                if g_resp.status_code == 200:
                    raw = g_resp.content
                    glb_raw_mb = round(len(raw) / (1024 * 1024), 2)
                    glb_gz_mb = round(len(gzip.compress(raw, compresslevel=5)) / (1024 * 1024), 2)

            return {
                "client": idx + 1,
                "run_id": run_id,
                "ok": status == "complete",
                "status": status,
                "x_accel_buffering": x_accel,
                "queued_positions": queued_positions,
                "step_events": step_events,
                "first_event_ms": round(first_event_ms or 0.0, 1),
                "glb_ready_s": round(glb_ready_ms / 1000.0, 2) if glb_ready_ms is not None else None,
                "total_s": round(time.perf_counter() - t0, 2),
                "offscreen_backend": offscreen_backend,
                "glb_raw_mb": glb_raw_mb,
                "glb_gz_mb": glb_gz_mb,
                "error": error,
            }
    except Exception as exc:
        return {
            "client": idx + 1,
            "run_id": run_id,
            "ok": False,
            "status": "error",
            "total_s": round(time.perf_counter() - t0, 2),
            "error": str(exc),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent faculty stress-test for Anatomica VPS readiness.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Target Anatomica server URL")
    parser.add_argument("--self-host", action="store_true", help="Spawn a temporary offline local Uvicorn server")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of simultaneous faculty requests")
    parser.add_argument("--mode", default="arm2", choices=["arm1", "arm2", "compare"], help="Generation mode")
    parser.add_argument("--simulate-browser-capture", action="store_true", help="Test browser PNG handoff (no server Playwright)")
    parser.add_argument("--secret", default="", help="Optional X-Anatomica-Secret header value")
    parser.add_argument("--cleanup", action="store_true", help="Delete stress-test runs from server after finishing")
    args = parser.parse_args()

    headers: Dict[str, str] = {}
    if args.secret:
        headers["X-Anatomica-Secret"] = args.secret

    proc: Optional[subprocess.Popen] = None
    base_url = args.url.rstrip("/")

    if args.self_host:
        port = _pick_free_port()
        base_url = f"http://127.0.0.1:{port}"
        env = dict(os.environ)
        env.update(
            {
                "LLM_PROVIDER": "offline",
                "VLM_PROVIDER": "offline",
                "IMAGE_PROVIDER": "offline",
                "ARM2_ENGINE": "v3",
                "ARM2_OFFSCREEN_BACKEND": "client" if args.simulate_browser_capture else "pyrender",
                "SKIN_TEXTURE_SIZE": env.get("SKIN_TEXTURE_SIZE", "1024"),
                "MAX_CONCURRENT_RUNS": env.get("MAX_CONCURRENT_RUNS", "1"),
                "MAX_EDIT_LOOPS": "0",
            }
        )
        root_dir = Path(__file__).resolve().parents[1]
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "web_app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(root_dir),
            env=env,
        )

    try:
        initial_health = _wait_health(base_url, headers=headers)
        print(
            f"Target: {base_url} | engine={initial_health.get('arm2_engine')} "
            f"| tex={initial_health.get('skin_texture_size')}px "
            f"| max_concurrent={initial_health.get('queue', {}).get('max_concurrent')} "
            f"| baseline_rss={initial_health.get('rss_mb')} MB"
        )

        peak_rss_mb = float(initial_health.get("rss_mb") or 0.0)
        peak_queued = 0
        stop_poll = threading.Event()

        def _poll_health() -> None:
            nonlocal peak_rss_mb, peak_queued
            while not stop_poll.is_set():
                try:
                    h = httpx.get(f"{base_url}/api/health", headers=headers, timeout=2.0).json()
                    peak_rss_mb = max(peak_rss_mb, float(h.get("rss_mb") or 0.0))
                    peak_queued = max(peak_queued, int((h.get("queue") or {}).get("queued") or 0))
                except Exception:
                    pass
                stop_poll.wait(0.25)

        poller = threading.Thread(target=_poll_health, daemon=True)
        poller.start()

        dummy_png = _make_dummy_png_data_url()
        t_wall0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [
                pool.submit(
                    _run_single_client,
                    i,
                    base_url,
                    SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)],
                    args.mode,
                    args.simulate_browser_capture,
                    dummy_png,
                    headers,
                )
                for i in range(args.concurrency)
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

        wall_s = round(time.perf_counter() - t_wall0, 2)
        stop_poll.set()
        poller.join(timeout=1.0)
        final_health = _wait_health(base_url, headers=headers)

        results.sort(key=lambda r: r["client"])
        print("\n--- Per-Client Results ---")
        for r in results:
            print(
                f"  Prof #{r['client']}: ok={r['ok']} total={r['total_s']}s "
                f"first_evt={r.get('first_event_ms')}ms glb_ready={r.get('glb_ready_s')}s "
                f"queued={r.get('queued_positions')} steps={r.get('step_events')} "
                f"backend={r.get('offscreen_backend')} glb={r.get('glb_raw_mb')}MB "
                f"(gz={r.get('glb_gz_mb')}MB) err={r.get('error')}"
            )

        passed = sum(1 for r in results if r["ok"])
        print("\n--- Summary ---")
        print(f"  Succeeded     : {passed}/{len(results)}")
        print(f"  Total wall    : {wall_s}s")
        print(f"  Peak RSS      : {peak_rss_mb:.1f} MB (final: {final_health.get('rss_mb')} MB)")
        print(f"  Peak queue    : {peak_queued} waiting")

        if args.cleanup:
            for r in results:
                if r.get("run_id"):
                    try:
                        httpx.delete(
                            f"{base_url}/api/runs/{r['run_id']}?delete_results=true",
                            headers=headers,
                            timeout=10.0,
                        )
                    except Exception:
                        pass
            print("  Cleaned up stress-test runs.")

        return 0 if passed == len(results) else 1
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
