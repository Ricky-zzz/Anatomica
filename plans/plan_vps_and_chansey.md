# Anatomica — VPS-Hardening Plan & Chansey Side-by-Side Deployment Blueprint

> **Status:**
> - **Part A (Implemented & Verified on `feat/3d-v4-aaa`):** `anatomica` VPS hardening, browser-side capture, FIFO queue, sparse glTF morphs, `1024px` default PBR, deploy configs, and stress-test script (`121/121` `pytest` passing; `4/4` concurrent stress test passing).
> - **Part B (Blueprint Only — Pending):** `chansey` (`feat/anatomica-integration`) ↔ `anatomica` side-by-side integration, separate Faculty Face Studio & Gallery UX, Scenario Gallery picker, student mobile-safe 3D viewer, and SQLite/MariaDB VPS checklist. **No files in `chansey` have been modified yet.**
> - **Part C (Deployment Playbook):** Azure Student (`Standard_B2s` / `B1ms`) & Hostinger KVM 1 VPS setup, asset upload, HTTPS sharing, and stress-testing steps.
> - **Part D (Deferred Pending Faculty Feedback):** Visual tweaks held back until Nursing Informatics faculty review current `v4` outputs.

---

## Measured Before vs. After (`feat/3d-v4-aaa`)

| Metric | Before | After Part A |
|---|---|---|
| **Arm 2 server render time** | **24.7 s** (silent freeze) | **~5–7 s** warm (live 15-event sub-step SSE) |
| **Server-side Playwright RAM** | **~500–800 MB** persistent Chromium | **0 MB** in Web Studio (`browser_three` capture with automatic CPU fallback) |
| **GLB file size** | **11.75 MB** (`5.38 MB` imgs + `3.94 MB` dense morphs) | **5.9–6.3 MB** raw / **4.2–4.6 MB** gzipped (`1.80 MB` imgs at `1024px` + `0.59 MB` sparse morphs) |
| **4 concurrent profs** | All 4 run simultaneously → CPU/RAM spike & OOM risk | **4/4 succeeded in 28.83 s** via FIFO queue (`queued: [3, 2, 1]`, first SSE event **~24 ms**) |
| **Peak server RSS (4 concurrent profs)** | Unbounded | **704.7 MB peak** → **473.3 MB** post-GC (fits Azure `B1ms` 2 GB / Hostinger KVM 1 4 GB) |

---

## Part A — Anatomica VPS-Hardening (Implemented)

### A1. Browser-Side Capture Replacing Server Playwright (Web Flow)
Playwright/pyrender remain intact for CLI (`main.py`), `pytest`, and offline benchmark scripts, while live Web Studio runs capture the frontal `clinical` PNG in the professor's browser.

- **[src/renderers/parametric.py](../src/renderers/parametric.py):** Added `skip_offscreen: bool = False` and `progress_cb` to `ParametricRenderer.render`, and wired `face_res` to honor `settings.skin_texture_size` (`1024` default, switchable to `2048` in `.env`).
- **[config/settings.py](../config/settings.py) & [.env.example](../.env.example):** Added `"client"` to `ARM2_OFFSCREEN_BACKEND`, plus `MAX_CONCURRENT_RUNS=1`, `CLIENT_CAPTURE_TIMEOUT_S=30`, and optional `ANATOMICA_INTERNAL_SECRET`.
- **[src/pipeline/orchestrator.py](../src/pipeline/orchestrator.py):** Streams granular Arm 2 build-stage `step_update` events, emits `arm2_glb_ready` immediately after GLB export, awaits browser-rendered PNG via `capture_bridge`, and automatically falls back to `pyrender` / `cpu_smooth` on timeout or WebGL failure.
- **[web_app.py](../web_app.py):** Added `POST /api/runs/{run_id}/arm2-capture` (12 MB PNG validation + atomic write), `GET /api/health` (RSS + queue depth), optional `X-Anatomica-Secret` guard, and `client_capture` flag on stream/refine requests.
- **[src/web/anatomica_viewer.js](../src/web/anatomica_viewer.js) & [src/web/index.html](../src/web/index.html):** Added reusable offscreen `window.captureGlbClinicalPng`, immediate interactive 3D mount on `arm2_glb_ready`, queue banner with cancel support, and mobile/tablet GPU caps (`devicePixelRatio <= 1.5`, `1024` shadow maps on `pointer: coarse`).

### A2. 1-Worker FIFO Job Queue & Proxy-Safe SSE Streaming
- **[src/utils/job_queue.py](../src/utils/job_queue.py):** Thread-safe FIFO `GenerationQueue` enforcing `MAX_CONCURRENT_RUNS`, emitting live `queued` position updates and supporting clean mid-queue cancellation.
- **[web_app.py](../web_app.py):** Added `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and `Connection: keep-alive` headers on SSE responses, 3-second `: keepalive` comments during slow steps/queue waits, and `gc.collect()` after each run.

### A3. Compact `.glb` Export (Sparse glTF 2.0 Morphs + `1024px` Default PBR)
- **[src/renderers/flame/export.py](../src/renderers/flame/export.py):** Encodes morph target `POSITION` deltas as standard glTF 2.0 `sparse` accessors whenever `< 55%` of vertices move (`|delta| > 1e-5`), natively decoded by Three.js `GLTFLoader` with zero decoder extensions.
- **[src/renderers/ict/export.py](../src/renderers/ict/export.py):** Emits stage progress callbacks and exports `1024px` face / `512px` backhead PBR maps by default.

### A4. VPS Deployment Configs & Stress-Test Kit
- **[deploy/anatomica.service](../deploy/anatomica.service):** `systemd` unit bound to `127.0.0.1:8000` with `Nice=15`, `MemoryMax=1500M`, `CPUQuota=80%`, `SKIN_TEXTURE_SIZE=1024`, `ARM2_OFFSCREEN_BACKEND=client`, and `MAX_CONCURRENT_RUNS=1`.
- **[deploy/nginx-anatomica.conf](../deploy/nginx-anatomica.conf):** Reverse-proxy config with `proxy_buffering off` for SSE streams, `gzip` for `model/gltf-binary` (`.glb`), and cache headers for `/results/` and `/vendor/`.
- **[scripts/stress_test_vps.py](../scripts/stress_test_vps.py):** Concurrent faculty stress test (self-hosted offline mode or live Azure/Hostinger URL).
- **[tests/test_vps_hardening.py](../tests/test_vps_hardening.py):** Unit and integration tests covering FIFO queueing, sparse morph round-trip accuracy, compact 1K GLB output, health/secret checks, and Playwright-free browser capture handoff.

---

## Part B — Blueprint Only: Chansey ↔ Anatomica Integration (Pending)

> Agreed architecture for `chansey` branch `feat/anatomica-integration`. **Keep the two repositories strictly separate (never nest `anatomica` inside `chansey`).**

### B1. Side-by-Side Service Boundary (Mirrors Laragon Dev 1:1)
```text
/var/www/chansey     ← Laravel 12 (branch: feat/anatomica-integration) — public via Nginx :80/:443
/var/www/anatomica   ← Python FastAPI (branch: feat/3d-v4-aaa → main)  — private on 127.0.0.1:8000
```
- Chansey `.env`:
  ```env
  ANATOMICA_URL=http://127.0.0.1:8000
  ANATOMICA_SECRET=<random-32-char-secret>
  ```
- Anatomica `.env`:
  ```env
  ANATOMICA_INTERNAL_SECRET=<same-32-char-secret>
  ```
- Public traffic hits **only** Chansey (Nginx + PHP-FPM). Port `8000` stays closed to the internet.
- Graceful degradation: if `ANATOMICA_URL` is blank or Anatomica is offline, Chansey still runs 100% normally—saved faces continue to work for students, and only the Faculty "Generate New Face" action displays an offline notice.

### B2. Data Model & Reusable Face Library
- New table `patient_faces` in Chansey:
  - `id`, `uuid`, `title`, `arm_type` (`arm1_diffusion` | `arm2_parametric` | `both`), `glb_path` (nullable), `png_path`, `schema_json`, `clinical_summary`, `created_by_faculty_id`, `timestamps`.
- Add nullable `patient_face_id` foreign key to `scenarios`.
- **Do not duplicate files per `ScenarioSession`:** All 300–500 student sandbox sessions spawned from a `Scenario` inherit and share that single saved `PatientFace` record and file on disk.

### B3. Faculty UX Split (Studio/Gallery Separate from Scenario Form)
1. **Faculty → Patient Face Studio & Gallery (`/faculty/patient-faces`):**
   - **Gallery tab:** Browse all saved `PatientFace` records (thumbnails, signs, demographics, Arm 1 / Arm 2 tags, 3D inspect preview, delete unused).
   - **Face Studio tab:** Proxies SSE generation + browser PNG capture through Laravel (guarded by the existing `faculty` gate + `X-Anatomica-Secret`) to `http://127.0.0.1:8000`. Clicking **"Save to Gallery"** downloads the final `.glb` + `.png` + `TraitSchema` JSON into `storage/app/public/patient-faces/{uuid}/` and calls `DELETE /api/runs/{run_id}?delete_results=true` on Anatomica so temp files never pile up.
2. **Faculty → Create / Edit Scenario:**
   - Clean **"Patient Face (Optional)" gallery picker** showing thumbnails of already-saved faces (plus a quick `"Open Face Studio →"` link in a new tab if they want to generate a brand-new one). Keeps scenario creation fast and uncluttered.

### B4. Student Ward Chart Viewer (Zero FastAPI Dependency + Mobile-Safe)
- Copy the lightweight static viewer bundle (`anatomica_viewer.js` + `vendor/three/` + `studio_small_09_1k.hdr` + micro-pore normals, ~3.4 MB total) into Chansey's `public/vendor/anatomica/` so **students never hit FastAPI at all**—everything serves directly from Nginx/Cloudflare static files.
- Inside the student's active scenario ward chart:
  - Render the saved **`.png` preview (~150–300 KB)** immediately for instant load on slow school Wi-Fi or budget phones.
  - Provide an **"Inspect 3D Face"** button/modal that lazy-loads the interactive 3D exam viewer (orbit, Smile / Raise Brows / Open Jaw / Penlight / Severity slider, Studio/Clinical lighting, mobile DPR/shadow caps, automatic `.png` fallback if WebGL2 fails).

### B5. Chansey SQLite vs. MariaDB on a Small Hostinger VPS
Currently Chansey's `config/database.php` leaves `busy_timeout`, `journal_mode`, and `synchronous` as `null`, while `.env.example` puts `SESSION_DRIVER=database`, `CACHE_STORE=database`, and `QUEUE_CONNECTION=database` on the same SQLite file.
- **If keeping SQLite (saves ~250–400 MB RAM on a small VPS):**
  1. Enable `journal_mode=WAL`, `synchronous=NORMAL`, and `busy_timeout=5000` on the `sqlite` connection.
  2. Switch `SESSION_DRIVER=file` and `CACHE_STORE=file` so student page loads don't contend for SQLite's write lock during a 50-student charting lab.
- **Validation rule on Azure:** Run a 50-concurrent-student charting test against tuned SQLite. If zero `database is locked` errors occur, keep tuned SQLite; otherwise switch `.env` to MariaDB.

---

## Part C — Azure Student VPS Deployment & External Testing Playbook

1. **Provision Azure VM (Ubuntu 24.04 LTS):**
   - **`Standard_B2s`** (2 vCPU, 4 GB RAM — matches Hostinger KVM 1's 4 GB RAM) or **`Standard_B1ms`** (1 vCPU, 2 GB RAM — stricter stress test), 30 GB Standard SSD.
   - Inbound NSG ports: **`22`, `80`, `443` only** (keep `8000` closed).
   - Assign an Azure DNS label (e.g., `chansey-demo.southeastasia.cloudapp.azure.com`) and install **Certbot (Let's Encrypt)** for `https://` testing on laptops and phones.
2. **Install & Deploy Side by Side:**
   - **Chansey (`/var/www/chansey`):** `git clone` → checkout `feat/anatomica-integration` → `composer install --no-dev` → `npm ci && npm run build` → configure `.env` → `php artisan migrate --seed` → `php artisan storage:link`.
   - **Anatomica (`/var/www/anatomica`):** `git clone` → create `.venv` → install Python dependencies (**skip `pyiqa`/PyTorch and Playwright Chromium on the VPS** to save >1.5 GB disk & RAM) → configure `.env` (`SKIN_TEXTURE_SIZE=1024`, `ARM2_OFFSCREEN_BACKEND=client`, `MAX_CONCURRENT_RUNS=1`, `ANATOMICA_INTERNAL_SECRET=...`).
   - **Upload gitignored 3D assets once from local PC:** Because `.gitignore` excludes `assets/ict/*.npz`, `assets/skin/*`, and `assets/third_party/*`, sync `assets/` via `scp`/`rsync` into `/var/www/anatomica/assets/`.
   - **Enable systemd & Nginx:** Install `deploy/anatomica.service` (`Nice=15`, `MemoryMax=1500M`) and configure one Nginx site serving `/var/www/chansey/public` with `gzip` on `model/gltf-binary` and `fastcgi_buffering off` on Chansey's faculty SSE proxy route.
3. **Verify, Pre-Seed for Demo & Share:**
   - Run `scripts/stress_test_vps.py --url http://127.0.0.1:8000 --concurrency 4 --mode arm2 --simulate-browser-capture --cleanup` on the VM and verify zero OOMs / clean FIFO queueing.
   - Pre-generate & save 3–4 strong clinical scenarios (CN VII right facial droop + Smile exam, jaundice + ptosis, pediatric flushing) into the Gallery before sharing with faculty/testers or presenting to the VP.
   - **Credit conservation:** Hit **Stop (Deallocate)** in Azure Portal between testing sessions so VM compute drops to \$0/hr while preserving disk and config.

---

## Part D — Visual Quality Decision (Hold Until Prof Feedback)

Branch `feat/3d-v4-aaa` already completed Plan 3 Phases 1–3 (`Studio Softbox HDRI`, `AgX` tone mapping, telephoto `28°` lens, dual-pass hair cards, micro-pore normals, iris parallax, and draped collar — see `results/v4_qa/phase5_manual_qa_cases_1_to_5.png`).

- **Stick with the `ICT-FaceKit` base mesh (`26,719` vertices).** Swapping to third-party game-engine heads would break all 11 clinical signs, 15 FACS exam animations, infant-to-geriatric demographic morphs, Monk 1–10 calibration, and open-license redistribution.
- Send current `v4` screenshots to Nursing Informatics faculty first. Only tune specular roughness (e.g., forehead gloss on Monk 8–10) or add topology-preserving sculpt deltas (Plan 3 Phase 4) *if* faculty specifically request it.
