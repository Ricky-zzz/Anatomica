# Anatomica — Deferred Post-Acceptance Roadmap (`additional.md`)

> **Status:** **Deferred — Execute Only After `v4-final` Visual & Faculty Sign-Off.**
> **Gate Condition:** Do **not** begin either module below until `plan3.md` Phases 1–3 pass **Phase 5** (`v4-final` automated verification gate, `topiq_nr-face` & performance audit, and manual browser QA) **and** professors/faculty accept the visual output quality and clinical sign accuracy for capstone integration with **Chansey HIS**.
> **Why Deferred:** Phases 1–3 of [plan3.md](plan3.md) already deliver 100% of the visual realism upgrades (Portrait Cinema Rig & Dual Lighting, Dual-Pass Hair Cards & Beards, Micro-Detail Skin, Dual-Lobe Specular, Parallax Eyes, Feathered Brows & Draped Bust). Locking and reviewing `v4-final` first avoids adding UI authoring or animation-timeline complexity before core visual fidelity is accepted.

---

## Module 1 (Priority 1 for Chansey HIS Scenario Assessment) — Clinical Reaction Animations (`plan2.md` Phase 7)

**Objective:** Turn the static `v4-final` portrait bust into a reactive simulated patient during **Chansey HIS** Nursing Informatics scenario assessments by animating already-exported native `ICT-FaceKit` FACS blendshapes + head/neck/chest transforms at 60 FPS in WebGL2 (`src/web/anatomica_viewer.js`) with zero `.glb` rebuilds.

### Clinical Reaction Event Table

| Clinical Reaction Event | Native `ICT-FaceKit` Morphs + Joint Timeline (60 FPS in Three.js) |
|---|---|
| **Subtle Living Idle *(Optional Baseline)*** | Gentle physiological breathing (subtle clavicle/chest rise) + spontaneous natural blinking (`eyeBlink_L/R` every `3–6 s`) so patients feel alive during HIS assessments. |
| **Normal / Labored Breathing (Dyspnea / Tachypnea)** | Rhythmic clavicle/chest shirt rise + subtle `noseSneer_L/R` (nostril flare) + rhythmic `jawOpen`/`mouthFunnel` gasping scaled by respiratory rate. |
| **Coughing Episode** | Sharp anticipatory inhale (`jawOpen`, subtle head tilt back) → explosive neck/head forward pitch impulse + `eyeSquint_L/R` + `browDown_L/R` + `cheekPuff` → forceful open-mouth expulsion (`jawOpen` + `mouthStretch`). |
| **Seizure / Violent Adverse Drug Reaction** | Clonic high-frequency head/neck/shoulder tremor + tonic jaw clench (`mouthPress` + `jawLeft/Right` trismus) + upward tonic ocular roll (`eyeLookUp_L/R`) + bilateral `PupilDilate_L/R` + asymmetric facial spasms + progressive diaphoresis sheen & cyanosis/pallor shift. |

### Chansey HIS Scenario-Assessment Integration Contract
- Expose clean deterministic controls on `createAnatomicaViewer(...)`:
  - `viewer.playClinicalReaction(eventName, { severity = 1.0, loop = false, rate = 1.0 })`
  - `viewer.stopClinicalReaction()` (smoothly eases back to resting pose)
- Support an optional same-origin / allowlisted `window.postMessage` bridge so an embedded Chansey HIS iframe can trigger patient reactions deterministically on scenario events (e.g., incorrect drug or dosage administered) without regenerating the `.glb`.

### Module 1 Verification Gate
- Sustained `>= 55–60 FPS` WebGL2 playback on Intel UHD 630 with zero shader/console errors.
- Zero mesh clipping during `jawOpen` / `cough` / `seizure` (beard, teeth, tongue, gums, eyelids, and lashes stay cleanly tracked).
- Clean reset to neutral rest pose (`0.0 mm` residual drift) when `stopClinicalReaction()` finishes.

---

## Module 2 (Priority 2 — Instructor Authoring Polish) — Post-Generation Interactive Face Customizer (`plan3.md` Phase 4)

**Objective:** Give instructors full freedom *after* prompt generation to either reprompt in chat OR click **`Customize`** to sculpt 25 anatomical regions live at 60 FPS, swap hair/beards/brows/eyes/Monk skin/clinical signs, save deterministically back into the run library (no LLM call), and export/import portable Preset Codes & QR Patient Cards.

### 2A. Regional Anatomical Sculpt Basis (`scripts/build_ict_sculpt_rig.py` + `src/renderers/ict/sculpt_rig.py`)
1. Create `scripts/build_ict_sculpt_rig.py` to compile **`assets/ict/ict_sculpt_basis.npz`** (deterministic, offline, 100% derived from `ICT-FaceKit` masks + Light-Stage identity subspace + smooth anatomical deformation kernels):
   - **25 Named Anatomical Sliders (`SCULPT_SLIDER_SPECS`):**
     | Group | Slider Key | Symmetry Mode | Physical Effect (`-1.0 ↔ +1.0`) |
     |---|---|---|---|
     | **Face Frame** | `face_width` | Bilateral (`L/R`) | Narrow ↔ broad bizygomatic & temporal width |
     | | `face_length` | Midline | Shorter compact ↔ longer vertical mid/lower face |
     | | `cheekbone_height` | Bilateral (`L/R`) | Lower ↔ higher malar eminence |
     | | `cheekbone_prominence` | Bilateral (`L/R`) | Flat ↔ sculpted projecting cheekbones |
     | | `jaw_width` | Bilateral (`L/R`) | Tapered V-line ↔ broad masculine gonial width |
     | | `jaw_angle` | Bilateral (`L/R`) | Soft rounded ↔ sharp defined mandibular angle |
     | **Chin & Cheeks** | `chin_height` | Midline | Shorter ↔ taller vertical chin |
     | | `chin_width` | Bilateral (`L/R`) | Pointed/delicate ↔ square/broad chin |
     | | `chin_projection` | Midline | Recessed ↔ prominent forward chin |
     | | `cheek_fullness` | Bilateral (`L/R`) | Lean/hollow buccal ↔ fuller soft cheeks |
     | **Eyes & Brows** | `eye_size` | Bilateral (`L/R`) | Narrower aperture ↔ larger open orbital aperture |
     | | `eye_spacing` | Bilateral (`L/R`) | Closer-set ↔ wider-set eyes (rigidly shifts eye sphere pivots!) |
     | | `eye_tilt` | Bilateral (`L/R`) | Down-turned ↔ upward lateral canthal tilt |
     | | `eye_depth` | Bilateral (`L/R`) | Prominent ↔ deep-set orbital sockets (rigidly shifts eyeballs!) |
     | | `brow_height` | Bilateral (`L/R`) | Low intense brow ↔ high open brow |
     | | `brow_arch` | Bilateral (`L/R`) | Flat straight brow ↔ sculpted arched lateral brow |
     | **Nose** | `nose_bridge_height` | Midline | Low soft bridge ↔ high aquiline nasal bridge |
     | | `nose_bridge_width` | Bilateral (`L/R`) | Narrow defined ↔ wider nasal bridge |
     | | `nose_length` | Midline | Shorter upturned ↔ longer nasal dorsum |
     | | `nose_tip_upturn` | Midline | Down-turned ↔ upturned nasal tip |
     | | `nostril_width` | Bilateral (`L/R`) | Narrow alae ↔ wider nasal alae |
     | **Mouth & Lips** | `mouth_width` | Bilateral (`L/R`) | Narrower ↔ wider oral commissures |
     | | `upper_lip_fullness` | Midline | Thinner ↔ fuller upper vermilion + Cupid's bow |
     | | `lower_lip_fullness` | Midline | Thinner ↔ fuller lower vermilion |
     | | `mouth_corner_tilt` | Bilateral (`L/R`) | Subtle downturned ↔ subtly lifted resting corners |
   - **Mathematical Invariants Baked Into `ict_sculpt_basis.npz`:**
     - Separate `_L` (`+X` patient left) and `_R` (`-X` patient right) smooth deltas using `tanh(x / 0.75)` midline falloff (`C¹`-smooth across `X = 0`, zero midline seam under asymmetric editing).
     - Eyeball vertices (`M_ScleraLeft/Right`, `M_IrisLeft/Right`) receive **only** pure rigid translation on `eye_spacing` and `eye_depth` (`0.0` non-rigid shear/scale).
     - Sparse CSR-style format (`indices`, `deltas_f16`), `< 480 KB` total browser transfer.
     - Safe range `[-1.0, +1.0]` (`±0.25–0.75 cm`) so extreme combinations never self-intersect or break `jawOpen` / `mouthSmile` / `eyeBlink`.
2. Create `src/renderers/ict/sculpt_rig.py`:
   - `load_ict_sculpt_basis()`, `normalize_sculpt_sliders(raw_sliders)`, `apply_ict_sculpt_sliders_cm(verts_cm, basis, sliders)` (`< 2 ms`, applied inside `evaluate_demographic_shape` before clinical signs), `build_browser_sculpt_payload(model, basis, scene_meta)`, and `encode_preset_code(schema)` / `decode_preset_code(code)` (`ANAT4:` zlib+base64url, ~120–320 chars).

### 2B. Backend Customization API (`web_app.py` + `src/pipeline/orchestrator.py` + `src/utils/run_store.py`)
- **`GET /api/runs/{run_id}/sculpt-rig`** — returns `slider_specs`, `current_state`, `catalog`, and `sparse_deltas_b64` (cached per `(hair_style, beard_style, eyebrow_variant)`).
- **`POST /api/runs/{run_id}/customize`** — deterministic zero-LLM rebuild (`~1.0–1.5 s`), supporting in-place updates and `save_as_new: true` forked copies.
- **`POST /api/presets/decode`** — validates/decodes an `ANAT4:...` preset string (and optionally materializes a new run).
- Preserve `prior_schema.parametric_overrides` across **`POST /api/runs/{run_id}/refine/stream`** unless explicitly overridden by the follow-up prompt.

### 2C. Live 60 FPS Client-Side Sculpt Engine (`src/web/anatomica_viewer.js`)
- `viewer.setSculptRig(rigPayload)`, `viewer.setSculptSliders(sliderValues)`, `viewer.resetSculptSliders()`, and `viewer.capturePortraitCardDataUrl({ title, presetCode, qrCanvas })` for downloadable Patient Portrait Card PNGs with embedded QR codes.

### 2D. Post-Generation `Customize` Drawer UI (`src/web/index.html` + `src/web/styles.css`)
- Keeps the main prompt composer uncluttered; `Customize` appears only **after** a 3D patient renders (chat card + Expanded Clinical Viewer `#explore-3d-controls`).
- Right-hand drawer (`360px` desktop, collapsible bottom sheet `< 900px`) with 4 tabs: **`Face`** (Symmetry Lock + 25 sliders), **`Hair & Skin`** (9 hair styles, 9 hair colors, 5 beard styles, 4 brow styles, 7 eye colors, Monk 1–10, Sex, continuous Age), **`Clinical`** (11 standardized signs + severity/laterality + `custom_cues`), and **`Preset`** (`Studio / Clinical` toggle, Copy/Paste `ANAT4:` code, QR Patient Card PNG via tiny vendored MIT `src/web/vendor/qr_svg.js` `< 8 KB`).
- Sticky footer: `Reset`, `Save Copy`, and **`Apply & Save`**.

### Module 2 Verification Gate
- Add `tests/test_v4_phase4_customizer.py` verifying:
  1. `ict_sculpt_basis.npz` contains all 25 sliders with `_L`/`_R` symmetry, `0.0` non-rigid eyeball deformation, and `0.0 mm` drift when all sliders are `0.0`.
  2. Python ↔ browser sparse-delta parity `< 1.5e-3` viewer units (`< 0.25 mm`).
  3. `encode_preset_code` → `decode_preset_code` round-trip fidelity.
  4. FastAPI `TestClient` coverage for `/sculpt-rig`, `/customize` (in-place + `save_as_new=True`), and `/presets/decode`.
  5. Playwright E2E smoke test: open `Customize` drawer, drag `jaw_width` + `nose_bridge_height` live (`>= 55 FPS`, zero console errors), click `Apply & Save`, confirm updated GLB reloads cleanly.
- Manual QA Case 6: Prompt → `Customize` → sculpt live → toggle Symmetry OFF → swap hair/beard/Monk → `Apply & Save` → copy Preset Code / QR Card → reload → reprompt in chat and verify edits persist.

---

## Recommended Execution Order & Model/Quota Guide

| Order | Module | Recommended Model & Level | Rationale |
|---|---|---|---|
| **1st** | **Module 1 — Clinical Reaction Animations (`plan2.md` Phase 7)** | **Gemini 4 Carbon (`Medium`)** *(alt: Hydrogen `High`)* | Directly powers Chansey HIS scenario assessments (dyspnea, coughing, seizure/ADR); drives already-exported FACS morphs & joint curves at 60 FPS. |
| **2nd** | **Module 2 — Post-Generation Face Customizer (`plan3.md` Phase 4)** | **Gemini 4 Carbon (`High`)** *(alt: Orchestrator `Carbon High` + `Hydrogen High`)* | Structured multi-file Python/FastAPI/Three.js/HTML/CSS instructor authoring polish, best added once core patient quality and HIS reaction playback are accepted. |
