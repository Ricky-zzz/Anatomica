# Anatomica — Post-Defense System & 3D Improvement Plan

> **Status:** Decisions locked Dec 17, 2026. Step-by-step execution plan is in Section 8. Program first, documentation last. (No code or thesis manuscript changes yet.)
> **Purpose of this file:** Capture the clarified study framing, current 3D defect audit, `toconsider.md` review, and phased 3D upgrade roadmap so you can compare/merge it with your own research before we start implementation.

---

## 1. Clarifying the Study Purpose (Your Answer vs. Your Prof's Message)

### Your prof's exact framing
> *"The nursing informatics system simulator requires scenarios that nursing students need to respond to. This is based on the instructor's defined situation or condition of a patient that actually needs an image of a patient based on a certain condition. That image is a **variable-based image**. Then your study now is a **comparative study of two common agents for generating images that can be integrated to your current system**."*

### Why it sounded the same to you — and why the panel reacted differently
You weren't off-topic; your short defense answer (*"to provide visual materials for profs in nursing informatics"*) just left out the **three technical anchors** your prof included:

| What was heard in defense | What your prof's framing actually specifies | Why it matters to CS panelists |
|---|---|---|
| *"Provide visual materials for profs"* | **Simulator-driven requirement:** The Nursing Informatics HIS (Chansey) runs dynamic scenarios that students must assess and respond to. | Moves it from "slides/clipart for teachers" to a **system module requirement**. |
| *(Missing)* | **Variable-based image:** Each patient visual must change programmatically based on instructor-defined variables (sex, age, Monk 1–10 skin tone, clinical signs, severity, left/right laterality). | Kills *"just go to Gemini web and upload"* — manual web prompting doesn't scale across variable combinations and breaks variable control (e.g., [run_20261215_171123_46eba1.json](results/runs/run_20261215_171123_46eba1.json): Gemini flipped right facial droop & epiphora to the patient's **left** side twice, while 3D passed 2/2 in 639 ms). |
| *"Compare Gemini vs. my rough 3D head"* | **Integratable agent evaluation:** Evaluate/develop generation agents that can be **integrated directly into the simulator** to render variable-based patient states reliably. | Anchors the research question on **controllability, clinical fidelity, and system integrability** rather than "which AI draws prettier faces." |

### Reconciling Your Prof + All Three Panelists + Classmate
- **Prof + Panel 2 (Keep Diffusion, elevate 3D):** Keep the dual-agent architecture inside Anatomica (so the comparative/benchmark capability stays intact), while investing heavily in upgrading the **Parametric 3D agent** so it is a serious, polished contender with clear advantages Gemini web lacks (guaranteed laterality, exact Monk calibration, 3D inspection, live variable sliders, animations, and a modular path toward a full-body patient).
- **Panel 1 (*"Why integrate image gen if Gemini web is realistic — or make 3D actually good"*):** Answered directly by **variable-based programmatic control** + **3D-only capabilities** (multi-angle exam, continuous severity, animated cranial nerve exams) once the 3D quality gap is closed.
- **Panel 3 (*"Evaluate the 3D model itself instead of an unfair fight vs. Gemini Nano"*):** Two clean thesis framing options to align with your adviser after your search:
  - **Framing A (Comparative + 3D Engineering):** Keep the prof's comparative study of the two integratable variable-based agents, *after* upgrading 3D to high-fidelity PBR so it's a fair, defensible evaluation — plus include a **3D v1 (baseline) vs. v2 (upgraded)** engineering ablation.
  - **Framing B (3D-Centered Evaluation + Diffusion Reference):** Make evaluating the upgraded Parametric 3D variable-based engine the primary study (v1 vs. v2 + faculty rubric across signs, demographics, and Monk 1–10), keeping Diffusion as a secondary photorealism reference benchmark.
- **Classmate (*"Lacks polygons and is very smooth"*):** Solved directly by **Loop subdivision + 2K UV PBR normal/roughness/albedo maps + real eye/hair/lash assets**.

---

## 2. Visual & Technical Audit of the Current 3D Model

Root causes verified directly in `src/renderers/parametric.py`, `src/web/index.html`, and recent renders (`results/arm2/*.png`):

1. **Vertex-Colors-Only Shading (Main cause of the "PS2 clay" look):**
   - `assets/flame/flame2023_Open.pkl` has only **5,023 vertices / 9,976 triangles** total (1,787 face vertices, 254 lips, 133 forehead).
   - Eyes (iris/pupil/sclera), lips, wrinkles, jaundice, flushing, and bruises are all painted on coarse vertices (`mesh.visual.vertex_colors`), producing jagged pupils, blurry lip borders, smeared grey wrinkle smudges, and flat uniform skin with zero pores or ambient occlusion.
2. **Low Polygon Density & Zero Micro-Surface Relief ("lacks polygons and is very smooth"):**
   - No subdivision -> faceted silhouettes around jawline, hairline, nostrils, ears, and neck rim.
   - No normal, bump, or roughness maps -> uniform matte plastic light response.
3. **Midline Pinching Geometry Bug on Female Models:**
   - `_apply_dimorphic_sculpt` (`src/renderers/parametric.py`, lines ~1124–1150) uses `np.sign(verts[:, 0])`, which jumps discontinuously at `x = 0`. For females (`direction = -1.0`), vertices near `x = 0` get pulled inward and cross the midline, creating a visible vertical crease down the nose bridge and throat (visible in `adult-female-with-right.png` and `geriatric_female.png`).
4. **Uncanny Procedural Accessories:**
   - **Eyes:** Flat vertex-colored spheres — no radial iris texture, no dark limbal ring, no glossy cornea catchlights, and **no eyelashes/lashline**.
   - **Hair & Brows:** Solid extruded scalp shell with jagged triangle hairline + smooth egg-sphere bun; eyebrows are floating solid tubes.
   - **Wet Secretions (`epiphora`, `rhinorrhea`, `diaphoresis`):** Opaque pastel-blue icospheres glued to the face instead of translucent water PBR droplets + wet cheek specular trail.
   - **Severed Neck Bust:** Hard capped neck cutoff instead of shoulders + plain clinical t-shirt/scrub neckline.
5. **Three.js Material Destruction & Flat Lighting (`src/web/index.html`, lines 541–601):**
   - The web viewer **overwrites every GLB mesh material** with a single uniform `MeshStandardMaterial({ roughness: 0.85, metalness: 0.0 })`, uses `NoToneMapping`, has no environment map (IBL) for eye catchlights, and has no shadows.
   - Python offscreen renders (`pyrender`) don't render Three.js physical materials (transmission, clearcoat, sheen), creating a gap between evaluated PNGs and real-time PBR capabilities.
6. **Unused FLAME Articulation Rig & Expression Space:**
   - `flame2023_Open.pkl` **already contains** `J_regressor (5, 5023)`, `weights (5023, 5)`, `kintree_table (2, 5)`, `posedirs (5023, 3, 36)` (root, neck, jaw, left eye, right eye), AND `100 SUPR expression components` (`shapedirs[:, :, 300:400]`) — none of which are used yet.

---

## 3. Evaluation of `toconsider.md` — Are Those Items Enough?

**Verdict: No.** `toconsider.md` was written pre-defense to make demographics look more distinct on the 5,023-vertex mesh. Doing those items alone will still look like low-poly vertex-colored clay.

| `toconsider.md` Item | Verdict | Assessment |
|---|---|---|
| **#1 Multi-base FLAME 2020 (M/F/Infant)** | **Skip / Low priority** | Still 5,023 verts and untextured; adds MPI restriction without fixing clay shading or polygon count. |
| **#2 Switch to BFM 2019 / LSFM** | **Do NOT switch** | BFM is an unrigged face mask (loses neck/jaw/eyeball rig AND loses FLAME's 1-to-1 path to **SMPL-X** full-body expansion for Panel 2); forces rewriting all clinical masks from scratch. |
| **#3 Blender archetype deltas (`.npy`)** | **Optional Polish (Phase 5B)** | Good for cleaner infant/child/adult/geriatric bone proportions, but must come *after* subdivision + PBR textures. |
| **#4 Hybrid pre-baked albedo** | **YES — Redesign as Layered Deterministic PBR** | Do **not** bake raw colored diffusion portraits per prompt (breaks Monk determinism). Bake/author **neutral micro-skin + pore/wrinkle normals + roughness + AO** once, then apply **exact CIELAB Monk 1–10 calibration** + **2K UV clinical signs** deterministically at runtime. |
| **#5 Static poly assets (hair cards, lashes, teeth, normal maps)** | **ESSENTIAL (High ROI)** | Directly fixes hair, missing eyelashes, brows, inner mouth/teeth for jaw animation, and wrinkle relief. |

### Critical Additions Missing From `toconsider.md`
1. **Precomputed Sparse Loop Subdivision** (`5,023 → ~20,030` verts / `39,904` tris in `< 5 ms` CPU via cached sparse matrix `S`).
2. **2K Deterministic UV-Space Skin & Clinical Sign Compositor** (replacing 5k vertex colors with crisp 1K–2K albedo, normal, roughness, and AO maps).
3. **Multi-Layer Realistic Eyes (512px iris/sclera + glossy clearcoat cornea) & Translucent Wet Fluid Shaders** (real tear sheen & cheek roughness track).
4. **Three.js r169 PBR Upgrade + Unified Headless PBR PNG Rendering** (respect GLB materials, studio softbox `PMREMGenerator` IBL, `AgXToneMapping`, soft shadows, and matching offscreen PNGs via already-installed `playwright` + Three.js, with `pyrender` fallback).
5. **Activating FLAME's Built-In 5-Joint LBS Rig & 100 SUPR Expressions + Clinical Shirt Bust** (delivering Panel 2's animation & modular full-body vision — and showcasing interactive bedside assessments static 2D images cannot do).

---

## 4. Target Upgraded 3D Pipeline Architecture (Five-Layer Decoupled Design)

Adopting the **Accuracy-Locked Five-Layer Decoupling** principle from 2024–2026 3DMM research gives your Chapter 3 methodology and defense an airtight scientific guarantee: **macro clinical geometry and Monk calibration stay behind a deterministic firewall (`0.0 mm` drift from appearance passes)**, while realism comes from orthogonal micro-surface, intrinsic PBR, and sub-mesh layers.

```text
Clinical Prompt ──► Shared LLM Parser / Expander (TraitSchema Variables)
                                       │
         ┌─────────────────────────────┴─────────────────────────────┐
         ▼                                                           ▼
[L1: Locked Macro-Geometry (FLAME 2023 Open)]          [L2 & L3: Zero-Drift Micro-Geo + Intrinsic PBR]
 1. Shape betas + clean sculpt (no midline pinch)       1. AlbedoMM FLAME PCA + delighted micro-skin
 2. FLAME 5-joint LBS rig + SUPR expressions              locked in CIELAB space to exact Monk 1–10
 3. Unilateral/bilateral clinical deformations          2. Tangent-space pore + age-wrinkle normal maps
 4. Sparse Loop Subdivision (5k → 20k verts, <5ms)        (0.0 mm vertex drift — preserves sign metrics)
    [Strict trimesh(process=False) index firewall]      3. Roughness, AO & wetness maps + crisp 2K UV
         │                                                 clinical overlays (icterus, cyanosis, rash)
         └─────────────────────────────┬─────────────────────────────┘
                                       ▼
        [L4: Multi-Material PBR .glb + MIT Anatomical Sub-Meshes]
        - Harvested MIT USC-ICT/ICT-FaceKit sub-meshes fitted once to FLAME:
          eyelashes, lacrimal tear-meniscus, eye-occlusion strips, teeth, gums/tongue
        - Glossy clearcoat cornea + CC0 hair cards + shoulders & clinical shirt collar
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
     Three.js r169 OpenPBR-Inspired Viewer      Unified Offscreen PNG Render
     (3-layer skin: dermal scatter + sebum      (Headless Playwright+Three.js
      clearcoat + peach-fuzz sheen; Studio       for 100% PBR parity; pyrender
      IBL, AgX, Shadows, CN-VII Animations)      PBR fallback)
                                                            │
                                                            ▼
                     [L5: Automated Dual Verification Gate (CPU-Runnable)]
                     - Branch A (Metric & Clinical): 0.0 mm drift + glTF audit +
                       L/R asymmetry check + Monk CIELAB ΔE00 concordance
                     - Branch B (Perceptual Realism): pyiqa `topiq_nr_face`
                       (no-reference face IQA) + VLM clinical sign checklist
```

*Hardware baseline verified on this machine:* Intel UHD Graphics 630 (integrated, **no NVIDIA CUDA GPU**), `trimesh 5.2.2`, `pyrender 0.1.45` (OpenGL offscreen works), `scipy 1.15.3`, `playwright 1.66.0`, and vendored `Three.js r169`. Every runtime stage above executes cleanly on standard school PCs without a dedicated GPU.

---

## 5. Phased 3D Upgrade Roadmap (Updated With Deep Research Wins)

### Phase 1 — Geometry Fixes, `process=False` Firewall, Canonical UVs & Sparse Loop Subdivision
- **Enforce `process=False` index firewall** across every `trimesh.Trimesh()` / `trimesh.load()` call so vertex ordering, clinical masks, and morph correspondences never silently scramble.
- **Fix midline pinching bug** in `src/renderers/parametric.py`: replace `np.sign(verts[:, 0])` with smooth `np.tanh(verts[:, 0] / 0.045)` in `_apply_dimorphic_sculpt`.
- **Attach canonical FLAME UVs (`assets/flame/flame_uv.npz`):**
  - **LOCKED — Option B:** Self-contained CC-BY-4.0 seam-at-back-of-head unwrap made in Blender directly from `flame2023_Open.pkl`.
  - *(Not used: MPI Academic `head_template.obj` UVs — academic-only license.)*
- **Precompute sparse Loop subdivision matrix (`assets/flame/loop_subdiv_L1.npz`):**
  - Offline: compute sparse matrix `S` (`~20k x 5023`) + subdivided faces + subdivided UVs once.
  - Runtime: `V_hi = S @ V_flame` in `< 5 ms` CPU — eliminates coarse polygonal edges cleanly.

### Phase 2 — Zero-Drift Micro-Geometry & 2K Intrinsic PBR Skin Compositor
- Build a dedicated texture synthesizer module (`src/renderers/skin_pbr.py`) generating 1024×1024 / 2048×2048 intrinsic PBR maps deterministically on CPU:
  - **Delighted Albedo (CC0 + CIELAB Monk Lock):** CC0 skin micro-detail (no baked-in shadows) plus hand-authored anatomical color zones, shifted in **CIELAB space** to match the exact **Monk 1–10** target. *(`AlbedoMM` / `FFHQ-UV-Intrinsics` not used — academic-only licenses; cite in Ch. 2 only.)*
  - **Zero-Drift Tangent Normal Map (`0.0 mm` vertex shift):** Micro-pore base normal + age-weighted wrinkle normal layers (forehead furrows, glabellar lines, crow's feet, nasolabial folds, tear troughs) + scar ridges — sharp skin relief with zero corruption of clinical blendshapes.
  - **Specular / Roughness & AO Maps:** Anatomically varied sebum shine (glossier T-zone/lips/eyelid rim vs. matte cheeks) + nostril/eyelid/lip-parting AO + dynamic glossy wetness along `diaphoresis`, `rhinorrhea`, and `epiphora` tear tracks.
  - **UV clinical sign overlays:** High-res peripheral scleral icterus, crisp lip pallor/cyanosis masks, multi-scale erythema/rash/bruise patterns (replacing blurry 5k vertex blobs).

### Phase 3 — MIT Anatomical Sub-Meshes (`ICT-FaceKit` Harvest) & Clinical Bust
- **Harvest MIT-licensed sub-meshes from `USC-ICT/ICT-FaceKit`** (fitted once offline to FLAME canonical space and driven by FLAME's eyelid/jaw weights):
  - **Eyelashes L/R (`684v × 2`)**, **Eye-Occlusion AO shadow strips L/R (`152v × 2`)**, and **Lacrimal Tear-Meniscus Fluid L/R (`204v × 2`)** — replaces procedural placeholders with real studio-grade ocular anatomy!
  - **Teeth (`4,412v`) + Gums & Tongue (`2,977v`)** — completes the inner oral cavity for facial droop and open-mouth animations.
- **Multi-Layer Lifelike Eyes:** 512×512 fibrous iris + dark limbal ring + capillary sclera + separate glossy transparent cornea shell (`clearcoat: 1.0`, `roughness: 0.03`) for realistic catchlights.
- **Hair & Feathered Eyebrows:** Curated CC0 hair-card / layered meshes across demographics (infant wisps, child M/F, adult M/F, geriatric M/F) + feathered UV/card eyebrows.
- **Wet Secretions:** Translucent clear water droplets (`ior: 1.333`, `transmission: 0.92`, `roughness: 0.03`) paired with `ICT-FaceKit`'s lacrimal meniscus and Phase 2 wet cheek roughness trails.
- **Patient Shoulders & Clinical T-Shirt Collar:** Eliminates the severed-bust look, matches Arm 1 framing, and forms the modular neck/torso seam toward future **SMPL-X** full-body expansion.
- *(Optional Offline Dev Speedup)*: If Blender 5.2 LTS is installed on the dev machine, use **`HoldMyBeer-gg/blenderwright`** (MIT typed MCP) + **`EL4CTEO/blender-skills` / `scenario-labs/skills`** (MIT playbooks) to automate sub-mesh fitting, AO/normal baking, and `bx_audit` glTF QA offline — keeping end-user runtime 100% Blender-free.

### Phase 4 — OpenPBR-Inspired Three.js r169 Shading & Unified Offscreen PNG Parity
- **Translate OpenPBR v1.1's 3-layer human skin optics into real-time `Three.js r169` (`src/web/index.html`):**
  - Stop overwriting GLB materials with uniform `roughness: 0.85`.
  - Configure `MeshPhysicalMaterial` with: (1) warm red-biased dermal scatter approximation + `aoMap`, (2) sebum/wetness **Coat** lobe (`clearcoat` + `clearcoatRoughnessMap`), and (3) grazing-angle peach-fuzz **Fuzz** lobe (`sheen`, `sheenRoughness`, warm `sheenColor`).
  - Add an offline procedural Studio Softbox `PMREMGenerator` environment map, `THREE.AgXToneMapping` (calibrated for exact Monk 1–10 luminance), and `PCFSoftShadowMap` soft directional shadows.
- **Unify offscreen PNG capture:**
  - Persistent headless Playwright + Three.js r169 worker (with `pyrender` PBR fallback) so the 512×512/1024×1024 PNGs evaluated by the VLM, `pyiqa`, and Nursing Faculty match the live 3D PBR quality 1-to-1.

### Phase 5 — Built-In FLAME Rig, Clinical Exam Animations & Automated Dual Verification Gate
- **Wire up FLAME's native 5-joint LBS rig + 100 SUPR expressions** in pure NumPy and export glTF morph targets inside `.glb`.
- **Interactive clinical exam features in Web Studio:**
  - Natural idle breathing + blinking (with **asymmetric/incomplete blink** when unilateral ptosis/palsy is present).
  - **Cranial Nerve VII Exam ("Ask patient to smile / raise brows"):** Healthy side animates while affected side stays flat.
  - **Eye Gaze / Penlight Follow** + **Live Severity Slider (`Mild ↔ Severe`) & Clinical Camera Presets**.
- **Automated Dual Verification Gate (`scripts/validate_3d_gate.py` — directly answers Panel 3!):**
  - **Branch A (Clinical & Geometric Integrity):** Asserts `0.0 mm` vertex drift from texture/normal passes, glTF round-trip mesh/UV/morph health, quantitative L/R asymmetry delta for unilateral signs, and frontal cheek **CIELAB $\Delta E_{00}$ Monk 1–10 accuracy**.
  - **Branch B (Objective Perceptual Realism on CPU):** Runs **`pyiqa` (`topiq_nr_face`)** — a peer-reviewed No-Reference Face Image Quality metric that requires **no reference photograph** — producing statistically testable realism scores comparing **Arm 2 v1 (Pre-Oral Clay)** vs. **Arm 2 v2 (Upgraded Intrinsic PBR)** alongside VLM recall and Nursing Faculty Likert scores.

---

## 6. Deep Research Collision & Triage Matrix (What Helps vs. What to Reject)

> **Why we filter the Deep Research report:** Gemini Deep Research assumed a **2D-Photo-to-3D Reconstruction + 16 GB NVIDIA GPU + Offline Blender Cycles** pipeline. Anatomica is **Clinical Text Variables (`TraitSchema`) → Live CPU/WebGL Synthetic Patient** on an **Intel UHD 630 (no CUDA GPU)** under **RA 10173 (zero patient photos)**.

| Deep Research Item | Triage Verdict for Anatomica | Exact Reason & How We Use (or Skip) It |
|---|---|---|
| **Five-Layer Decoupling (`0.0 mm` Metric Firewall)** | **ADOPT (Core Methodology)** | Gives Chapter 3 & defense proof that realism upgrades (tangent normals + intrinsic PBR) never distort clinical geometry or laterality. |
| **FLAME 2023 Open (`CC-BY-4.0`) + `trimesh(process=False)`** | **ADOPT (Keep as L1 Base)** | Validates our backbone choice, preserves SMPL-X full-body roadmap (Panel 2), and adds the critical `process=False` vertex-order safeguard. |
| **`USC-ICT/ICT-FaceKit` (`MIT`, 26.7k verts)** | **ADAPT (Harvest Sub-Meshes!)** | Open Light repo has **0 albedo textures** and switching bases breaks `FLAME_masks.pkl` + SMPL-X. **Big win:** harvest its MIT **eyelashes, teeth, gums/tongue, lacrimal tear-meniscus, and eye-occlusion strips** onto FLAME! |
| **`waps101/AlbedoMM` (FLAME Diffuse + Specular PCA)** | **ADOPT (CPU Runtime)** | Registered directly to FLAME topology; linear NumPy PCA runs in `< 5 ms` on CPU with zero GPU! |
| **`FFHQ-UV-Intrinsics` (MoSAR Delighted PBR Maps)** | **ADAPT (Offline Baking Only)** | Research-licensed delighted diffuse/specular/normal/AO/translucency priors; distill once offline into static base skin detail maps (zero runtime cost). |
| **OpenPBR Surface v1.1 (3-Layer Skin Optics)** | **ADAPT (Map to Three.js r169)** | Translate OpenPBR's *dermal scatter + sebum Coat + peach-fuzz Fuzz* directly into real-time `THREE.MeshPhysicalMaterial` instead of slow offline Cycles. |
| **`pyiqa` (`topiq_nr_face` No-Reference Face IQA)** | **ADOPT (Chapter 4 Eval Gate!)** | Runs on CPU and needs **no ground-truth photo** — gives Panel 3 an objective quantitative facial realism metric (`v1 Clay` vs. `v2 PBR` vs. `Diffusion`). |
| **`blenderwright` + `EL4CTEO/blender-skills` + `scenario-labs/skills`** | **ADOPT (Offline Dev Only)** | Use with local Blender 5.2 LTS *only during development* to fit sub-meshes, bake AO/normals, and run `bx_audit` glTF QA. End-user runtime stays 100% Blender-free. |
| **`Sculta / Forma` (Rust Headless CAD)** | **REJECT** | Hard-surface CSG CAD only; zero organic faces, blendshapes, or skin PBR. |
| **Photo Fitters (`MICA`, `SMIRK`, `Pixel3DMM`, `3DDFA-V3`, `NPHM`, `HRN`)** | **REJECT (Cite Only)** | Reconstruct 3D from an **input photo** on CUDA GPUs. Anatomica synthesizes from **text variables** with zero patient photos (RA 10173). Cite `SMIRK`/`HRN` in Ch. 2 only. |
| **GPU Texture Painters (`MARCUS-Avatar`, `StableGen`, `Hunyuan3D-Paint`, `MV-Adapter`, `SDXL ControlNet`)** | **REJECT for Runtime** | Require **8–21 GB NVIDIA VRAM** (unavailable on Intel UHD 630 / school PCs), take minutes per case, and re-introduce stochastic color drift on Monk 1–10 & jaundice/cyanosis. |
| **3D/2D Gaussian Splatting (`GaussianAvatars`, `FlashAvatar`, `MixedGaussianAvatar`)** | **REJECT** | Require RTX-class GPU training per video/subject; incompatible with instant variable-driven clinical sign synthesis in a web HIS. |
| **Scan Metrology & Photo ID (`NoW`, `REALY`, `M3DFB`, `CloudCompare`, `ArcFace`)** | **REJECT (Wrong Task)** | Require ground-truth 3dMD laser scans or input photos of a real person. Replaced in Anatomica by zero-drift assertions, L/R asymmetry checks, and Monk CIELAB $\Delta E_{00}$. |
| **Runtime `Blender Cycles`, `Mitsuba 3`, `OpenUSD` Stack** | **REJECT for Runtime** | Minutes-per-frame CPU path tracing breaks live interactive web simulation; `.glb` + `Three.js r169` handles live orbiting, morphs, and fast headless snapshots cleanly. |

---

## 7. Locked Decisions (Dec 17, 2026)

- [x] **UV & Albedo Base — Option B:** 100% open CC-BY-4.0 custom seam-at-back UV unwrap on `flame2023_Open.pkl` + CC0 2K PBR skin/normal/roughness/AO maps + exact CIELAB Monk 1–10 calibration. No MPI registration, no `AlbedoMM` (academic-only) dependency.
- [x] **Offline Asset Prep — Blender 5.2 LTS (dev-time only):** UV unwrap, fit MIT `ICT-FaceKit` sub-meshes + CC0 hair/shirt, bake AO/normal maps once into `assets/`. End users never need Blender.
- [x] **Offscreen PNG Parity — Headless Playwright + Three.js r169**, with `pyrender` kept as fallback for offline tests.
- [x] **Study Framing — Framing A:** Prof's comparative study of two integratable variable-based image agents (Diffusion vs. 3D v2) + a 3D v1 vs. v2 engineering ablation for Panel 3.
- [x] **Priority Order:** Finish the program first. Literature, Chapters 1–5, and presentation materials are handled last.

---

## 8. Step-by-Step Execution Plan (Program First)

> **Ground rules for every step**
> - Work on a `feat/3d-v2` branch; Arm 1 (diffusion) must keep working the whole time.
> - The v1 engine stays runnable (`ARM2_ENGINE=v1`) because it is the ablation baseline for Chapter 4.
> - Every step ends with: `pytest tests/` passing offline + a visual check grid + the acceptance criteria listed.
> - Every downloaded asset gets its source URL + license recorded in `assets/LICENSES.md`.
> - All `trimesh` loads/constructions use `process=False`.

### Target calendar (Dec 17 → March)
| Window | Steps |
|---|---|
| Dec 17–22 | Step 0 (setup + v1 baseline freeze) |
| Dec 23 – Jan 3 | Step 1 (geometry, UV, subdivision) |
| Jan 4–10 | Step 2 (skin PBR compositor) |
| Jan 11–17 | Step 3 (eyes, lashes, teeth, hair, shirt) |
| Jan 18–24 | Step 4 (Three.js PBR + headless capture) |
| Jan 25–31 | Step 5 (rig + clinical animations) |
| Feb 1–7 | Step 6 (pipeline integration + verification gate + benchmark harness) |
| Feb 8–28 | Step 7 (code freeze, run benchmark, faculty evaluation) |
| Mar | Documentation, chapters, presentation (last) |

Roughly one buffer week is built into the Dec 23 – Jan 3 window for holidays.

---

### Step 0 — Setup & Freeze the v1 Baseline
| # | Task | Output |
|---|---|---|
| 0.1 | Commit current state, tag `v1-preoral`, create branch `feat/3d-v2`. | Git tag + branch |
| 0.2 | Add `ARM2_ENGINE=v1\|v2` to `config/settings.py` + `.env.example`. Copy current renderer to `src/renderers/parametric_v1.py` (frozen, untouched from now on). | Engine switch |
| 0.3 | Write `scripts/render_grid.py`: renders 7 archetypes × 11 signs × Monk 1/4/7/10 for a chosen engine into `results/grids/<engine>/` + a contact sheet PNG. | `results/grids/v1/` baseline |
| 0.4 | **(You)** Install Blender 5.2 LTS. Optional: `blenderwright` MCP + `EL4CTEO/blender-skills`. | Blender on dev machine |
| 0.5 | Download MIT `USC-ICT/ICT-FaceKit` (Light) + CC0 skin detail maps (ambientCG / Poly Haven) + CC0 hair assets. Create `assets/LICENSES.md`. | `assets/third_party/` |

**Done when:** v1 grid exists, `ARM2_ENGINE=v1` reproduces today's output byte-for-byte, tests pass.

---

### Step 1 — Geometry Cleanup, UVs & Subdivision
| # | Task | Output |
|---|---|---|
| 1.1 | Split the 1,990-line `parametric.py` into a package: `src/renderers/flame/` → `model.py` (load/cache), `sculpt.py` (demographics), `signs_geometry.py` (ptosis/droop/edema/swelling), `subdiv.py`, `export.py`. `parametric.py` becomes a thin facade. | Modular v2 renderer |
| 1.2 | Fix midline pinch: replace `np.sign(x)` with `np.tanh(x / 0.045)` in jaw/cheek/nose/neck sculpts. | No crease on female nose/throat |
| 1.3 | Blender script `scripts/blender/unwrap_flame.py`: import neutral FLAME, mark seams (back of scalp, behind ears, neck bottom, eyeball separation), unwrap, export `assets/flame/flame_uv.npz` (`vt` UV coords + `ft` per-face UV indices). | Custom CC-BY UV layout |
| 1.4 | `scripts/build_subdiv.py`: precompute sparse Loop subdivision operator `S` (5,023 → ~20k verts), subdivided faces, subdivided UVs, and propagated region masks (new edge vertex inherits a mask if both parents are in it). Save `assets/flame/loop_subdiv_L1.npz`. | Runtime `V_hi = S @ V` |
| 1.5 | Pipeline order: base + sculpt + clinical deformations on the 5k mesh → subdivide → split vertices on UV seams at export. | v2 geometry path |

**Acceptance:** subdivision < 5 ms; crease gone in female renders; ptosis/droop laterality unchanged vs. v1 (L/R displacement test); tests pass.

---

### Step 2 — Deterministic Skin PBR Compositor (CPU)
| # | Task | Output |
|---|---|---|
| 2.1 | In Blender, author/bake UV-space source layers (2K): neutral micro-albedo detail, pore normal, AO, and grayscale region masks (lips, vermilion border, cheeks, T-zone, nose, eyelids, perioral, forehead, under-eye). | `assets/skin/*.png` |
| 2.2 | Author separate wrinkle normal layers: forehead furrows, glabellar lines, crow's feet, nasolabial, marionette, tear trough. | `assets/skin/wrinkles/*.png` |
| 2.3 | `src/renderers/flame/skin_pbr.py`: build albedo (detail + region warmth, shifted in CIELAB so the cheek reference patch hits the Monk target), normal (pore + wrinkles weighted by `geriatric_strength`), roughness (T-zone/lips glossier, wetness from diaphoresis/rhinorrhea/epiphora), AO. | Per-case PBR maps |
| 2.4 | UV clinical overlays: jaundice skin undertone (Monk-aware), pallor, cyanosis (lips + perioral), flushing, bruise (purple core → yellow-green halo), rash (procedural noise), scar (albedo + normal ridge). | Crisp sign textures |
| 2.5 | Cache textures by hash of the parameters in `results/cache/textures/`. Default 1K, 2K option. | Fast repeated runs |
| 2.6 | `scripts/check_monk.py`: render Monk 1–10, measure cheek patch ΔE00 vs. Monk swatches. | Calibration report |

**Acceptance:** texture build < 1.5 s at 1K on this laptop (cache hit ≈ 0); Monk ΔE00 within agreed threshold on all 10 tones; no vertex movement from Step 2 (0.0 mm drift test).

---

### Step 3 — Anatomical Assets (Eyes, Lashes, Teeth, Hair, Shirt, Fluids)
| # | Task | Output |
|---|---|---|
| 3.1 | Eyes: procedural iris texture (radial fibers, limbal ring, round pupil), sclera texture (capillaries, icterus overlay, glassy tint), separate cornea shell mesh. | `eye_*` parts |
| 3.2 | In Blender, fit ICT-FaceKit eyelashes, lacrimal meniscus, eye-occlusion strips, teeth, gums/tongue to neutral FLAME. Export each as an **attachment**: per-vertex (FLAME triangle id + barycentric coords + normal offset). | `assets/flame/attachments/*.npz` |
| 3.3 | Runtime binding: attachments follow the deformed + subdivided FLAME surface, so lashes move with ptosis/blink and teeth move with jaw. | Deforming accessories |
| 3.4 | Hair cards per archetype (infant, child M/F, adult M/F, geriatric M/F) + card eyebrows, bound the same way. Remove old scalp-shell, sphere bun, and tube brows. | Realistic hair/brows |
| 3.5 | Shoulders + plain gray crew-neck shirt bust bound to the neck. Remove the flat neck cap. | Patient bust |
| 3.6 | Secretions: tears/sweat/mucus as clear droplets (transmission material) + wet roughness trails from Step 2. Remove opaque blue spheres. | Wet-looking fluids |

**Acceptance:** blinking/ptosis moves lashes correctly; no z-fighting or clipping in front + 3/4 views; every asset listed in `assets/LICENSES.md`.

---

### Step 4 — PBR Rendering in Browser + Headless PNG Capture
| # | Task | Output |
|---|---|---|
| 4.1 | GLB export with per-part materials and embedded textures. trimesh does not write `KHR_materials_clearcoat/sheen/transmission`, so store material intent in node `extras` (`{"anatomica_material": "skin" \| "cornea" \| "tear" ...}`). Switch to `pygltflib` if trimesh limits block us (also needed for morph targets in Step 5). | `.glb` v2 |
| 4.2 | Move viewer code out of `index.html` into `src/web/anatomica_viewer.js`: read `extras`, build `MeshPhysicalMaterial` per part (skin: sheen + clearcoat-from-roughness map; cornea: clearcoat; tears: transmission), stop overriding materials. | Shared viewer module |
| 4.3 | Vendor `RoomEnvironment.js` (Three.js r169 addon) → `PMREMGenerator` studio IBL; `AgXToneMapping`; `PCFSoftShadowMap` key-light shadows. Calibrate exposure so Monk ΔE00 still passes. | Studio lighting |
| 4.4 | `src/web/render.html` + `src/renderers/web_capture.py`: persistent headless Chromium via Playwright loads the same viewer module, renders frontal 1024 PNG (+ optional left/right 3/4). Fallback to `pyrender` if Playwright/WebGL fails. | Matching PNGs |
| 4.5 | Measure capture time on this Intel UHD 630 machine (warm browser). | Perf numbers |

**Acceptance:** live viewer and PNG look the same (side-by-side check); warm capture ≲ 2 s; Monk ΔE00 still within threshold.

---

### Step 5 — FLAME Rig & Clinical Animations
| # | Task | Output |
|---|---|---|
| 5.1 | `src/renderers/flame/lbs.py`: NumPy linear blend skinning from `J_regressor`, `weights`, `kintree_table`, `posedirs` (neck, jaw, left/right eye joints). | Posable head |
| 5.2 | Use the 100 SUPR expression components (`shapedirs[:, :, 300:400]`) to build named expressions: blink L/R, smile L/R, brow raise L/R, jaw open. Identify components by testing + region masks. | Expression library |
| 5.3 | Export glTF morph targets (blink L/R, smile L/R, brow L/R, jaw open, severity) via `pygltflib`. | Animatable `.glb` |
| 5.4 | Clinical rules: affected side gets reduced/zero smile + brow weights (CN VII palsy); ptosis eye gets incomplete blink; severity slider blends mild ↔ severe deltas. | Sign-aware motion |
| 5.5 | Viewer UI: idle blink + breathing, "Smile", "Raise brows", "Follow penlight" (eye joints), severity slider, camera presets (front, L/R 3/4, eyes, mouth). | Interactive exam |

**Acceptance:** right facial droop case visibly fails to smile on the patient's right only; morph export round-trips; viewer holds smooth frame rate on this laptop.

---

### Step 6 — Pipeline Integration, Verification Gate & Benchmark Harness
| # | Task | Output |
|---|---|---|
| 6.1 | Orchestrator + run store record `arm2_engine` (v1/v2) and render metadata; Arm 2 retry nudges work with v2 parameters. | Integrated v2 |
| 6.2 | `scripts/validate_3d_gate.py` Branch A: 0.0 mm drift across appearance steps, glTF round-trip (mesh/UV/morph integrity), L/R asymmetry delta for unilateral signs, Monk ΔE00. | Integrity report |
| 6.3 | Branch B: add `pyiqa` (CPU torch) and score `topiq_nr_face` for v1, v2, and diffusion images. | Realism scores |
| 6.4 | `scripts/run_benchmark.py`: runs the 24–30 fixed cases through Arm 1, Arm 2 v1, Arm 2 v2; exports one CSV (recall, first-pass, retries, Monk, latency, tokens, CPU/RAM, topiq). | Chapter 4 data source |
| 6.5 | Update/add pytest coverage: subdivision, UV seams, attachments binding, skin compositor determinism, morph export, gate checks. | Green test suite |

**Acceptance:** one command produces the full benchmark CSV; gate passes for v2; all tests pass offline.

---

### Step 7 — Code Freeze & Evaluation Run
| # | Task | Output |
|---|---|---|
| 7.1 | Tag `v2-final`. No feature work after this, only bug fixes. | Frozen build |
| 7.2 | Run the benchmark; generate blinded, randomized faculty rating packets (images + optional 3D viewer links). | Evaluation stimuli |
| 7.3 | Faculty rating session; collect Likert data. | Raw ratings |
| 7.4 | Confirm HIS (Chansey) integration endpoint works with v2 outputs. | Integration demo |

After Step 7: chapters, literature updates, and presentation (handled last, per priority).

---

### Known Risks & Fallbacks
| Risk | Fallback |
|---|---|
| Headless Chromium WebGL is slow/unstable on Intel UHD 630 | Keep `pyrender` PBR path; render PNGs at 768px; reuse one warm browser page. |
| trimesh can't export needed glTF features | Build GLB with `pygltflib` (MIT). |
| SUPR expression components don't map cleanly to blink/smile | Author those few morphs as hand-made deltas in Blender on FLAME topology. |
| Blender learning curve eats time | Use `blenderwright` + `blender-skills` to script it; limit Blender work to Steps 1.3, 2.1–2.2, 3.2, 3.4–3.5. |
| 2K texture build too slow on CPU | Default 1K + cache; 2K only for final evaluation renders. |
