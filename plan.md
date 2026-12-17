# Anatomica — Implemented System & 3D v2 Architecture Reference

> **Status:** Implemented & verified (Arm 2 v2 active runtime; **67/67 `pytest` tests passing**; Dual 3D Gate passed).
> **Note on scope:** Model creation is locked to **v2 only** (`src/renderers/parametric_v1.py` removed from active code; frozen v1 remains in Git under tag `v1-preoral` and `results/grids/v1/`). The live 28-case benchmark (`scripts/run_benchmark.py`), blinded faculty packets (`scripts/build_eval_packets.py`), and Chansey HIS integration are intentionally held until after manual browser testing.

---

## 1. Study Framing & Problem Addressed

### Simulator-Driven Comparative Framing (Framing A)
> *"The nursing informatics system simulator requires scenarios that nursing students need to respond to. This is based on the instructor's defined situation or condition of a patient that actually needs an image of a patient based on a certain condition. That image is a **variable-based image**. Then your study now is a **comparative study of two common agents for generating images that can be integrated to your current system**."*

| Defense / Panel Requirement | How Anatomica Addresses It |
|---|---|
| **Simulator-driven variable-based images** | Shared LLM Parser/Expander converts clinical prompts into structured `TraitSchema` variables (sex, age/age_years, Monk 1–10 skin tone, 11 standardized clinical signs, severity, L/R laterality, and open-ended `custom_cues`). |
| **Dual-agent comparative GUI** | [index.html](src/web/index.html) keeps **Arm 1 (Diffusion 2D image)** and **Arm 2 (Parametric 3D v2 + PNG)** side by side (`Both image & 3D`, `Image only`, `3D model only`). |
| **Guaranteed laterality & Monk control** | Arm 2 v2 enforces deterministic `L/R` coordinate laterality (`+X` = patient's left, `-X` = patient's right) and CIELAB Monk 1–10 calibration (`0.0 mm` appearance drift). |
| **3D-only clinical exam capabilities** | Interactive orbit/presets (`front`, `L 3/4`, `R 3/4`, `eyes`, `mouth`), live `mild`↔`severe` slider, `Follow penlight` gaze tracking, and CN VII palsy-aware `Smile` / `Raise brows` / `Open jaw` animations. |
| **Engineering ablation (v1 vs. v2)** | Frozen v1 baseline (`v1-preoral` tag + `results/grids/v1/`) vs. upgraded v2 (`results/grids/v2/`) measured objectively via `topiq_nr-face` and Monk $\Delta E_{00}$. |

---

## 2. Pre-Oral v1 Issues Fixed in v2

1. **Coarse Vertex Colors ("PS2 clay") → 1K/2K Deterministic Skin PBR:** Replaced 5,023-vertex painting with a custom CC-BY-4.0 UV layout, Loop subdivision (`5,023 → 20,018` verts / `20,500` UV-split export verts, `39,904` faces), and UV-space albedo, pore/wrinkle normal, roughness/wetness, and ray-traced AO maps.
2. **Female Midline Pinching → Smooth `tanh` Sculpt:** Replaced discontinuous `np.sign(x)` in `apply_dimorphic_sculpt` with `np.tanh(x / 0.045)` (`0` midline crossovers).
3. **Weak Demographic Age/Sex Separation → Human-Scan FLAME PCA Curves:** Replaced tiny `±0.12` betas with piecewise-linear FLAME PCA (`PC 0–13`) across 5 age anchors (`0.8, 7.0, 15.0, 35.0, 76.0` yrs) + pediatric neoteny sculpt across 9 archetypes.
4. **Placeholder Accessories → Barycentric Surface Attachments:** Replaced flat painted eyes, scalp-shell/bun, tube brows, neck cap, and opaque blue secretion spheres with UV eyeballs + clearcoat corneas, MIT `ICT-FaceKit` lashes/occlusion/lacrimal meniscus/teeth/gums-tongue, CC0 MakeHuman hair/brow cards, CC0 Poly Haven `cotton_jersey` shirt bust, and refractive water droplets.
5. **Material-Destroying Viewer → Shared Three.js r169 PBR Module:** Replaced `index.html`'s uniform `MeshStandardMaterial` override with `src/web/anatomica_viewer.js` (`MeshPhysicalMaterial` per `anatomica_material` tag, `RoomEnvironment` PMREM IBL, `PCFSoftShadowMap`, `NeutralToneMapping`) shared 1-to-1 with headless Playwright capture (`render.html`).
6. **Static Head → 5-Joint LBS Rig + 13 glTF Morph Targets:** Activated FLAME's `J_regressor`, `weights`, `kintree_table`, `posedirs`, and SUPR expression basis (`shapedirs[:, :, 300:400]`) exported via `pygltflib`.

---

## 3. Implemented Architecture (Five-Layer Decoupled Pipeline)

```text
Clinical Prompt ──► Shared LLM Parser / Expander (TraitSchema Variables)
                                       │
         ┌─────────────────────────────┴─────────────────────────────┐
         ▼                                                           ▼
[L1: Locked Macro-Geometry (FLAME 2023 Open)]          [L2 & L3: Zero-Drift Micro-Geo + Intrinsic PBR]
 1. Human-scan PCA betas + tanh sculpt (9 archetypes)   1. CC0 micro-albedo + 14 masks locked in CIELAB
 2. 5-joint LBS rig + 13 SUPR/LBS morph targets            to exact Monk 1–10 (mean tex dE00 = 0.144)
 3. Unilateral/bilateral clinical deformations          2. Tangent-space pore + 6 wrinkle normal layers
 4. Sparse Loop Subdivision (5k → 20k, ~0.31 ms CPU)       (0.0 mm vertex drift — preserves sign metrics)
    [Strict trimesh(process=False) index firewall]      3. Roughness/wetness + AO + UV clinical overlays
         │                                                 (icterus, pallor, cyanosis, rash, scar, bruise)
         └─────────────────────────────┬─────────────────────────────┘
                                       ▼
        [L4: Multi-Material PBR .glb + Open-Licensed Sub-Meshes]
        - MIT USC-ICT/ICT-FaceKit bound via SurfaceAttachment:
          eyelashes, lacrimal_meniscus, eye_occlusion, teeth, gums_tongue
        - Clearcoat cornea shells + CC0 MakeHuman hair/brows + CC0 cotton_jersey shirt bust
        - Refractive water droplets (diaphoresis, rhinorrhea, epiphora)
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
     Three.js r169 Shared PBR Viewer            Unified Offscreen PNG Capture
     (src/web/anatomica_viewer.js:              (Headless Playwright + Three.js r169
      MeshPhysicalMaterial, RoomEnvironment      via src/web/render.html & web_capture.py;
      IBL, NeutralToneMapping, PCFSoftShadowMap, ~439–493 ms warm; pyrender fallback)
      60 FPS CN-VII/ptosis exam UI)                         │
                                                            ▼
                     [L5: Automated Dual Verification Gate (CPU-Runnable)]
                     - Branch A (Integrity): 0.0 mm drift + pygltflib/trimesh
                       round-trip + L/R asymmetry + Monk CIELAB ΔE00 (mean ~3.0)
                     - Branch B (Perceptual IQA): pyiqa `topiq_nr-face`
                       (v1 mean 0.6808 → v2 mean 0.7479, +0.0671)
```

*Verified hardware baseline:* Intel UHD Graphics 630 (ANGLE D3D11 WebGL2, **no NVIDIA CUDA GPU**), `trimesh 5.2.2`, `pygltflib 1.16.5`, `pyrender 0.1.45`, `torch 2.14.1+cpu`, `pyiqa 0.1.17`, `playwright`, vendored `Three.js r169`.

---

## 4. Open-License Discipline (Option B — Implemented)

All assets follow **Option B (100% open licenses only)** and are logged with URLs, licenses, sizes, and SHA-256 checksums in `assets/LICENSES.md`:
- `assets/flame/flame2023_Open.pkl`: **CC-BY-4.0** (FLAME 2023 Open) + custom CC-BY-4.0 UV unwrap (`flame_uv.npz`) + Loop subdivision (`loop_subdiv_L1.npz`).
- `assets/third_party/ict_facekit/`: **MIT** (`USC-ICT/ICT-FaceKit` sub-meshes; fetched reproducibly via `scripts/fetch_third_party_assets.py`).
- `assets/third_party/polyhaven/cotton_jersey/`: **CC0-1.0** (Poly Haven 2K cloth PBR maps).
- `assets/third_party/makehuman_cc0/`: **CC0-1.0** (MakeHuman Community hair, eyebrows, skin packs).
- `src/web/vendor/three/`: **MIT** (`Three.js r169` + `OrbitControls.js`, `GLTFLoader.js`, `BufferGeometryUtils.js`, `RoomEnvironment.js`).
- `src/web/vendor/fonts/GeistPixel-Square.woff2`: **OFL-1.1**.
- *Not used:* `AlbedoMM`, `FFHQ-UV-Intrinsics`, MPI `head_template.obj` (academic-only licenses).

---

## 5. Handling Clinical Signs & Out-of-Scope Details (`custom_cues`)

1. **11 Standardized Signs (`config/signs.json`):** `jaundice`, `pallor`, `cyanosis`, `flushing`, `periorbital_edema`, `diaphoresis`, `glassy_eyes`, `ptosis`, `facial_droop`, `rhinorrhea`, `epiphora`.
2. **Open-Ended Clinical Cues Outside the 11 (`schema.custom_cues`):**
   - `src/agents/parser.py` extracts extra facial findings with `category`, `region`, `laterality`, `orientation`, and `severity`.
   - **Arm 2 v2 supports 5 custom categories across facial regions & laterality:**
     - `swelling`: 3D vertex inflation (`signs_geometry.py`) + localized UV warmth.
     - `scar`: linear UV scar + tangent-space normal ridge (`skin_pbr.py`).
     - `bleeding`: blood-red UV wound track + normal groove + raised surface strip (`accessories.py`).
     - `bruise`: purple-indigo core → yellow-green hemosiderin halo in UV albedo.
     - `rash`: procedural speckled erythema/papule noise in UV albedo.
   - **Unsupported cues (`category == "other"`, e.g., glasses, bandages, piercings):** Rendered by Arm 1 (Diffusion), logged explicitly in `parameters["unsupported_custom_cues"]` by Arm 2 v2, and skipped during 3D retry nudges.

---

## 6. Implemented Modules & Verification Summary

### Key Implemented Files
| Area | Implemented Files |
|---|---|
| **Config & Pipeline** | `config/settings.py` (`ARM2_ENGINE=v2` locked, `ARM2_OFFSCREEN_BACKEND=auto`, `ARM2_RENDER_SIZE=1024`, `SKIN_TEXTURE_SIZE=1024`), `src/pipeline/orchestrator.py`, `src/utils/run_store.py`, `src/utils/iqa.py`, `web_app.py` |
| **FLAME v2 Renderer** | `src/renderers/parametric.py`, `src/renderers/flame/` (`model.py`, `sculpt.py`, `signs_geometry.py`, `subdiv.py`, `skin_pbr.py`, `attachments.py`, `lbs.py`, `expressions.py`, `export.py`, `accessories.py`), `src/renderers/web_capture.py` |
| **Web Viewer & Capture** | `src/web/anatomica_viewer.js`, `src/web/render.html`, `src/web/index.html`, `src/web/styles.css`, `src/web/vendor/three/environments/RoomEnvironment.js` |
| **Offline Dev / Asset Scripts** | `scripts/fetch_third_party_assets.py`, `scripts/blender/unwrap_flame.py`, `scripts/blender/bake_skin_assets.py`, `scripts/build_subdiv.py`, `scripts/build_skin_layers.py`, `scripts/fit_attachments.py` |
| **QA, Gate & Eval Scripts** | `scripts/render_grid.py`, `scripts/check_monk.py`, `scripts/validate_3d_gate.py`, `config/benchmark_cases.json` (28 cases), `scripts/run_benchmark.py`, `scripts/build_eval_packets.py` |

### Key Implementation Adjustments vs. Original Draft
- **Tone Mapping (`AgXToneMapping` → `NeutralToneMapping`):** `AgXToneMapping` compressed and desaturated Monk 1–4 (`max ΔE00 ≈ 12.0`). Switching to Three.js r169's Khronos PBR `NeutralToneMapping` + `RoomEnvironment` IBL (`exposure: 1.04`, `environmentIntensity: 0.36`) reduced rendered Monk $\Delta E_{00}$ to **mean `2.993–3.006`, max `5.404–5.434`**.
- **v1 Removal:** `src/renderers/parametric_v1.py` was removed from active code after Step 6/7 verification per user request; historical v1 remains accessible in Git tag `v1-preoral` and frozen images in `results/grids/v1/`.
- **Offline Blender Version:** Dev-time asset scripts ran on **Blender 5.3.1** (rather than 5.2 LTS); runtime remains 100% Blender-free.

### Observed Verification Metrics
- **Test Suite:** `67 passed, 0 failed` (`pytest tests/`).
- **Subdivision Speed:** Median `0.313 ms` CPU (`5,023 → 20,018` verts, `39,904` faces).
- **Skin PBR & Monk 1–10:** Texture $\Delta E_{00}$ mean `0.144` (max `0.182`); rendered cheek $\Delta E_{00}$ mean `3.006` (max `5.434`).
- **Playwright + Three.js Offscreen Capture:** Warm 1024×1024 capture mean `438.5 ms` (`493.2 ms` with morph targets embedded); live vs. offscreen pixel parity `mean_abs_diff = 0.0000` (`100%`); interactive viewer `60.0 FPS` after shader warmup.
- **Dual 3D Gate (`scripts/validate_3d_gate.py`):**
  - Branch A (`zero_vertex_drift`, `gltf_roundtrip`, `unilateral_asymmetry`, `monk_calibration`): **PASS** (`0.0 mm` drift across PBR/attachments/morphs; `21.5x` R/L droop asymmetry; `13` morph targets verified).
  - Branch B (`topiq_nr-face` across 26 paired renders): **PASS** (`v1_mean = 0.6808` → `v2_mean = 0.7479`, `delta = +0.0671`).

---

## 7. Remaining Manual / Evaluation Steps (When Ready)

1. **Manual Browser QA:** Run `.venv\Scripts\python.exe web_app.py` and test prompts, Arm 1 vs. Arm 2 v2 outputs, and interactive 3D exam controls.
2. **Full 28-Case Benchmark (for Chapter 4):**
   ```powershell
   .venv\Scripts\python.exe scripts/run_benchmark.py --arms arm1,arm2_v2 --resume --delay-s 1.0
   ```
3. **Blinded Faculty Rating Packets & Unblinding:**
   ```powershell
   .venv\Scripts\python.exe scripts/build_eval_packets.py --arms arm1,arm2_v2 --seed 2026
   # After collecting ratings CSV:
   .venv\Scripts\python.exe scripts/build_eval_packets.py --unblind rated.csv --key results/eval_packets/blinding_key.json --out unblinded_ratings.csv
   ```
4. **Post-Evaluation:** Chansey HIS integration and thesis manuscript / chapter updates.
