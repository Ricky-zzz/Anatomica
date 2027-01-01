# Anatomica — Plan 3: AAA WebGL2 Portrait Fidelity & Post-Generation Face Customizer (v4)

> **Status:** **Phases 1, 2 & 3 Complete and Visually Signed Off on Branch `feat/3d-v4-aaa` (Branched from `main` / tag `v3-final` at `0cc0ce8`); Phase 4 (Face Customizer) Deferred to [additional.md](additional.md) Alongside Phase 7 Animations; Ready for Phase 5 (`v4-final` Verification Gate & Faculty Review).**
> **Predecessor:** [plan2.md](plan2.md) (**Plan 2 / Arm 2 v3**) is **merged into `main` and tagged `v3-final`** (`97/97` `pytest` tests passing; Dual 3D Gate passed: `topiq_nr-face` `0.7630` vs v2 `0.7479` vs v1 `0.6808`, Monk 1–10 rendered mean $\Delta E_{00} = 2.578$, `60.7 FPS`, `837.4 ms` warm Playwright capture).
> **Target Quality Bar:** Close **~70–85% of the visual gap** toward modern AAA character creators (e.g., *Where Winds Meet* / *Black Desert* portrait fidelity and granular facial sculpting) while preserving **100% WebGL2 universal school/hospital compatibility**, **100% open licenses**, and **60 FPS on Intel UHD 630**.
> **Explicit Non-Goals:**
> - **NO WebGPU migration.** Stay 100% on Three.js r169 **WebGL2** so faculty laptops, older school lab PCs (Intel UHD drivers), student phones, and Playwright headless captures work with zero driver blocklists or fallback drift.
> - **NO reverse-engineering or copyrighted game assets.** Every mesh, texture, HDRI, and shader is clean-room authored or fetched from `MIT`, `CC0-1.0`, `CC-BY-4.0`, or `OFL-1.1` sources with SHA-256 provenance logged in `assets/LICENSES.md`.
> - **NO base topology swap.** Retain MIT `USC-ICT/ICT-FaceKit` (`26,719` canonical vertices, 100 Light-Stage identity modes, 57 native FACS/auxiliary morphs) as the unified studio head base.

---

## 1. Visual Diagnosis: Why v3 (`v3-final`) Still Reads as "Clinical 3D" vs. AAA Portrait Creators

Side-by-side inspection of live `v3-final` renders against modern AAA character-creator portraits pinpoints **6 concrete root causes** in the current codebase (none of which require replacing `ICT-FaceKit`):

| # | Observed Gap in `v3-final` | Exact Root Cause in Current Codebase | Concrete Fix in Plan 3 (`v4`) |
|---|---|---|---|
| **1. Camera Lens, Lighting & Backdrop** | Flat front-heavy lighting, slightly wide-angle facial distortion (nose enlarged, cheekbones flattened), pure white `#fafafa` canvas with weak shadow sculpting. | `src/web/anatomica_viewer.js` (`ANATOMICA_VIEWER_CONFIG`): `fovDeg = 180 / 4.2 ≈ 42.86°`, front-heavy key (`[1.4, 1.15, 3.1]`) + strong fill (`[-1.6, 0.35, 2.8]`, `0.78`), generic `RoomEnvironment`, `NeutralToneMapping`, wide `±1.6` shadow frustum. | Portrait telephoto lens (`fovDeg = 28°` ≈ 72mm portrait with matched framing distance), CC0 Poly Haven Studio Softbox HDRI (`studio_small_09`), tightened `±1.05` `2048×2048` head shadow frustum, sculpted 3-point key/fill/rim + **`THREE.AgXToneMapping`**, and a **Studio Portrait ↔ Clinical White** mode toggle. |
| **2. Jagged Hair Silhouette & Pasted-On Hairline** | Stair-stepped black pixel jaggies along forehead/outer hair edges; hair casts zero shadow onto forehead; thin legacy MakeHuman ribbon strips lack face-framing wisps and volume. | `src/web/anatomica_viewer.js`: `case 'hair'` uses binary `alphaTest: 0.30`, `castShadow = false`, and fake tangent `cross(hairN, vec3(1,0,0))`. `scripts/blender/smooth_strand_hair.py` smooths MakeHuman shells without adding multi-layer wispy flyaway cards or forehead shadow AO. | **Dual-Pass Hair Rendering** (`hair_core` depth-write `alphaTest: 0.48` + `alphaToCoverage: true` + shadow casting, paired with `hair_wisps` soft alpha-blended flyaway pass), **true UV-tangent Kajiya-Kay dual-lobe hair sheen**, baked per-style **forehead hair AO mask**, Blender-generated layered face-framing wispy cards + 2 portrait styles (`wavy_layered`, `swept_medium`), and **4 male facial hair / beard packs**. |
| **3. Waxy Cheeks, Flat Lips & Soft Crevices** | Cheek highlights show a single slightly plastic clearcoat patch; lips lack vertical micro-line texture; nostrils, lid creases, and mouth corners lack crisp contact AO. | `src/web/anatomica_viewer.js` (`applySkinSSSShader`): single uniform `clearcoat: 0.14` hotspot, no fragment-level tiled micro-detail normal maps; `src/renderers/ict/skin_pbr.py` relies on MakeHuman-projected 2K normals without high-frequency lip/pore micro-tiling. | Fragment-shader **tiled 512×512 micro-pore & vertical lip-line detail normals** (Whiteout-blended, age-gated), **Dual-Lobe GGX Skin Specular** (tight sebum + broad velvety scatter) + deeper crevice AO strictly outside `cheek_ref` (preserving Monk $\Delta E_{00} < 3.0$). |
| **4. Wide-Eyed Gaze & Stippled Eyebrows** | Flat iris plane lacks optical depth under the cornea; eyebrows look sparse/stippled rather than dense flowing hair. | `src/web/anatomica_viewer.js`: `case 'eye_iris'` is plain Lambert/PBR without cornea refraction parallax; `eyebrow_*.npz` renders untextured sparse triangles (`!origMat.map`). | **Anterior-chamber iris parallax shader** (`IOR = 1.376`), deeper upper-eyelid `M_EyeOcclusion` gradient + softbox HDRI catchlights, and **layered feathered-alpha brow cards** with directional 1024×512 strand textures. |
| **5. Cylinder-Like Bust Collar** | Smooth untextured-looking grey shoulders cut off flat at the bottom, lowering perceived realism of the whole portrait. | `src/renderers/ict/attachments.py` (`build_ict_shirt_bust`): procedural tubular rings without natural neckline drape, clavicle contour, or hem shading. | Headless Blender sculpted **draped clinical neckline / collar bust** with clavicle folds, higher-frequency `cotton_jersey` weave tiling, neck-collar contact AO, and clean bust framing. |
| **6. Prompt-Only Editing** | Instructors can only adjust faces by re-prompting in chat; no direct granular anatomical sculpting or reusable preset sharing. | `src/web/index.html` exposes exam buttons + severity slider only; `web_app.py` has `/refine/stream` (LLM loop) but no direct deterministic customize endpoint. | **Post-Generation `Customize` Drawer** (appears after prompt generation so instructors can *either* reprompt *or* sculpt directly): **25 live 60 FPS regional face sculpt sliders** (Symmetry Lock ON/OFF), Hair/Beard/Skin/Clinical controls, 1-click deterministic **Apply & Save**, and portable **Preset Code / QR Patient Card**. |

---

## 2. Locked Architectural Decisions & Invariants (Zero-Guessing Rules)

Execution agents **must** obey every rule below without deviation:

1. **WebGL2 Universal Runtime (`Three.js r169`):**
   - Vendored `src/web/vendor/three/three.module.js` (`REVISION = '169'`) already ships `THREE.AgXToneMapping` (`6`), `THREE.ACESFilmicToneMapping` (`4`), `THREE.NeutralToneMapping` (`7`), and `material.alphaToCoverage = true`.
   - Never import from external CDNs for 3D rendering. Vendor `RGBELoader.js` (matching r169 exact ESM imports from `three`) under `src/web/vendor/three/loaders/RGBELoader.js`.
2. **Static Asset Parity Between Live Server & Offscreen Capture:**
   - Every browser-loaded asset (HDRI, micro-detail normal maps, JS modules) **must** live under `src/web/vendor/` so both `web_app.py` (`/vendor/...`) and `src/renderers/web_capture.py` (which serves all files under `src/web/`) serve the exact same URLs with zero path drift.
   - Update `MIME_TYPES` in `src/renderers/web_capture.py` to include `".hdr": "application/octet-stream"` and `".bin": "application/octet-stream"`.
3. **Dual Lighting Contract (`studio` vs. `clinical`):**
   - **Interactive Web UI (`src/web/index.html`):** Defaults to `lightingMode = "studio"` (portrait vignette backdrop + softbox HDRI + sculpted 3-point lights + `AgXToneMapping`), with a 1-click `STUDIO | CLINICAL` toggle on both the 3D card and the Expanded Clinical Viewer modal.
   - **Offscreen Clinical Capture & Thesis Monk Calibration (`src/web/render.html` / `validate_3d_gate.py`):** Defaults to `lightingMode = "clinical"` unless `opts.lightingMode = "studio"` is explicitly passed, guaranteeing zero regression on Monk 1–10 CIELAB cheek $\Delta E_{00}$ (`< 3.5`) and existing v3 tests.
   - **Shared Portrait Telephoto Lens (`fovDeg = 28.0`):** Applied consistently to **both** `studio` and `clinical` modes with exact distance scaling so apparent bust framing matches `v3-final` while removing wide-angle nose distortion.
4. **Zero-Drift & GLB Size Discipline:**
   - Toggling `enable_pbr`, `enable_attachments`, or `enable_morphs` (or passing all-zero `sculpt_sliders`) **must** produce strictly **`0.0 mm` vertex drift** on `M_Face`.
   - Do **not** bloat normal prompt-generated `.glb` files with 25–50 sculpting morph targets. Standard `.glb` files keep the exact **15 clinical FACS exam targets** (`ICT_MORPH_TARGET_NAMES`). Regional sculpt deltas live in a dedicated compact binary (`assets/ict/ict_sculpt_basis.npz`) served on demand as sparse float16 deltas (`< 500 KB`) when the instructor opens the `Customize` drawer.
5. **Exact Python ↔ Browser Sculpt Parity:**
   - Live browser dragging applies sparse deltas from `ict_sculpt_basis.npz` directly to `M_Face`, `M_BackHead`, eyeballs (rigid pivot shift), oral interior, and attachments.
   - Clicking **Apply & Save** executes the **exact same `ict_sculpt_basis.npz` deltas in Python** inside `src/renderers/ict/sculpt.py`, re-runs hair/beard/brow/shirt surface fitting (eliminating any possible stretch or clipping), saves via `src/utils/run_store.py`, and re-exports the canonical `.glb` and `.png`.
6. **Backward Compatibility of `TraitSchema` & Existing Runs:**
   - Store all v4 customizer state inside `TraitSchema.parametric_overrides` (already `Dict[str, Any]` in `src/schema/trait_schema.py`) so all old saved JSON runs under `results/runs/` load cleanly with zero schema migration breakage:
     ```json
     "parametric_overrides": {
       "sculpt_sliders": { "jaw_width": 0.25, "nose_bridge_height": -0.15, "eye_tilt_L": 0.10, "eye_tilt_R": 0.10 },
       "hair_style": "wavy_layered",
       "hair_color": "dark_espresso",
       "eyebrow_variant": "female",
       "beard_style": "none",
       "beard_color": "dark_espresso",
       "eye_color": "dark_brown",
       "lighting_mode": "studio"
     }
     ```
7. **Headless Blender 5.3 Pipeline & Open-License Provenance:**
   - All offline asset generation runs via:
     `"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts/blender/<script>.py`
   - Live runtime remains **100% Blender-free** (CPU Python + Three.js r169 WebGL2).
   - Every downloaded external file (Poly Haven HDRI, vendored Three.js r169 `RGBELoader.js`, vendored QR SVG helper) is checksummed and appended to `assets/LICENSES.md` and `assets/third_party/manifest.json`.

---

## 3. Target System Architecture (Plan 3 / Arm 2 v4)

```text
Instructor Prompt ──► LLM Parser / Expander (TraitSchema)
                             │
                             ▼
               [Arm 2 Parametric 3D v4 Pipeline]
  ┌──────────────────────────┴───────────────────────────┐
  ▼                                                      ▼
[L1: ICT-FaceKit 26.7k + Regional Sculpt Basis]    [L2: 2K Skin + Hair AO + Micro-Detail]
 1. 100 Light-Stage demographics + age/BMI          1. 2K M_Face + 1K M_BackHead CIELAB Monk 1-10
 2. Optional 25-region `ict_sculpt_basis.npz`       2. Per-hairstyle forehead/temple AO shadow mask
    deltas (symmetric or L/R asymmetric)            3. Male facial-hair stubble underlay + deeper
 3. 15 native FACS exam targets + clinical signs       crevice AO (cheek_ref untouched)
  └──────────────────────────┬───────────────────────────┘
                             ▼
         [L3: v4 Character Attachments & Draped Bust]
          - Multi-layered Blender hair cards (9 styles incl. wavy_layered & swept_medium)
          - 4 layered facial hair / beard packs (stubble, short, goatee, full)
          - Layered feathered-alpha 1024x512 brow cards + sculpted draped clinical bust
                             │
         ┌───────────────────┴───────────────────┐
         ▼                                       ▼
[Three.js r169 WebGL2 Portrait Viewer]   [Post-Generation "Customize" Drawer]
 - Portrait 28° lens + Studio Softbox HDRI  - Opens AFTER prompt generation (or reprompt in chat!)
 - Studio Portrait (AgX + vignette) <->     - Live 60 FPS sparse-delta dragging (25 sculpt sliders
   Clinical White (Neutral, Monk ΔE00<3.5)    + Symmetry ON/OFF) via GET /api/runs/{id}/sculpt-rig
 - Dual-pass alphaToCoverage hair + UV-tan  - Hair/Beard/Brow/Eye/Monk/Age/Clinical controls
   Kajiya-Kay sheen + hair shadow casting   - 1-click deterministic POST /api/runs/{id}/customize
 - Tiled micro-pore/lip normals + Dual-Lobe - Portable Preset Code & QR Patient Card import/export
   Skin Specular + Iris Refraction Parallax
```

---

## 4. Five-Phase Execution Roadmap (Step-by-Step Zero-Guessing Spec)

### Phase 1 — Portrait Cinema Rig: Telephoto Lens, Studio Softbox HDRI, Sculpted Shadows & Dual Lighting

**Objective:** Deliver an immediate, dramatic studio-portrait visual jump strictly in the WebGL2 viewer & capture pipeline—without changing any head geometry or breaking Monk $\Delta E_{00}$ clinical calibration.

#### Exact Files to Add / Modify
1. **`scripts/fetch_third_party_assets.py` & `assets/LICENSES.md`**
   - Add a `fetch_polyhaven_studio_hdri()` function downloading Poly Haven CC0 **`studio_small_09`** (`1k` `.hdr` from `https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr`, fallback API lookup via `https://api.polyhaven.com/files/studio_small_09`).
   - Verify SHA-256, store raw copy under `assets/third_party/polyhaven/studio_small_09_1k.hdr`, and copy into **`src/web/vendor/env/studio_small_09_1k.hdr`** (tracked/served asset; verify file size `< 2.5 MB`, optionally resize in Python to `512×256` RGBE `.hdr` if `> 1.8 MB` to keep school-LAN loads instant).
   - Add a vendored **`src/web/vendor/three/loaders/RGBELoader.js`** sourced from official Three.js `r169` (`examples/jsm/loaders/RGBELoader.js`, MIT License) with its `import` rewritten to `'three'`, matching `GLTFLoader.js` and `RoomEnvironment.js`. Log both in `assets/LICENSES.md`.
2. **`src/renderers/web_capture.py`**
   - Add `".hdr": "application/octet-stream"` and `".bin": "application/octet-stream"` to `MIME_TYPES`.
   - Extend `capture_glb_png(...)` and `capture_glb_views(...)` with optional `lighting_mode: str = "clinical"` (forwarded into `window.renderGlb` / `window.renderViews` `opts.lightingMode`). Default stays `"clinical"` so all existing tests/gates keep exact baseline behavior unless `"studio"` is requested.
3. **`src/web/anatomica_viewer.js`**
   - **Camera Portrait Telephoto Lens (Both Modes):**
     - Change `ANATOMICA_VIEWER_CONFIG.fovDeg` from `180 / 4.2` (`42.86°`) to **`28.0`** (full-frame ~72mm portrait focal length).
     - Update `near: 0.25`, `far: 60.0`.
     - Update `getCameraPreset(view, hasShirt)` distances using exact framing parity factor `tan(42.86°/2) / tan(28°/2) = 1.568`:
       - `yCenter = hasShirt ? -0.14 : -0.04`
       - `zDist = hasShirt ? 5.60 : 4.92`
       - `eyes`: `position: [0, 0.21, 2.32]`, `target: [0, 0.20, 0.35]`
       - `mouth`: `position: [0, -0.22, 2.32]`, `target: [0, -0.22, 0.35]`
       - `left` / `right` / `angle`: keep exact angular ratios (`0.56/0.83`, `0.48/0.88`) multiplied by the new `zDist`.
   - **Dual Lighting Presets (`LIGHTING_PRESETS`):**
     - Define exported `ANATOMICA_LIGHTING_PRESETS`:
       - **`clinical`** (calibrated Monk 1–10 verification & bright inspection):
         - `toneMapping: THREE.NeutralToneMapping`, `exposure: 1.04`, `envSource: 'room'`, `environmentIntensity: 0.36`, `bgType: 'solid'`, `bgHex: 0xf4f6fa` (or theme bg in interactive), `keyLight: { color: 0xfff8ef, intensity: 1.65, position: [1.4, 1.15, 3.1] }`, `fillLight: { color: 0xf4f7ff, intensity: 0.78, position: [-1.6, 0.35, 2.8] }`, `rimLight: { color: 0xffffff, intensity: 0.40, position: [0.2, 2.2, -1.4] }`.
       - **`studio`** (AAA sculpted portrait mode):
         - `toneMapping: THREE.AgXToneMapping`, `exposure: 1.05`, `envSource: 'hdri'` (`/vendor/env/studio_small_09_1k.hdr`, with automatic `RoomEnvironment` fallback on load error), `environmentIntensity: 0.46`, `bgType: 'vignette'` (cached 512×512 offscreen `<canvas>` radial gradient `THREE.CanvasTexture` assigned to `scene.background` — inner `#353b47`, mid `#22262f`, outer `#13161c`, sRGB colorSpace — so the radial studio backdrop renders identically in both live WebGL2 and PNG exports!).
         - `keyLight: { color: 0xfff4e6, intensity: 2.20, position: [1.65, 1.55, 2.25] }` (classic 38° Rembrandt/butterfly sculpting angle).
         - `fillLight: { color: 0xd4e4ff, intensity: 0.48, position: [-1.95, 0.20, 1.90] }` (subtle cool shadow lift — preserves cheek/jaw carving).
         - `rimLight: { color: 0xf0f6ff, intensity: 1.15, position: [-0.95, 1.80, -2.05] }` (crisp separation along hair/jaw/shoulders).
         - Add a soft low-intensity bounce fill (`hemiLight` `0xe8eef7` / `0x3a322d`, intensity `0.18` in studio, `0.0` in clinical) so under-chin shadows stay rich without crushing to pure black.
   - **Tightened Head-Fitted Shadow Frustum:**
     - `keyLight.shadow.mapSize.set(2048, 2048)` (1024 on low-DPI fallback if `maxTextureSize < 2048`).
     - `shadow.camera`: `left = -1.05`, `right = 1.05`, `top = 1.05`, `bottom = -1.05`, `near = 0.8`, `far = 6.5`, `bias = -0.0003`, `normalBias = 0.014`, `radius = 2.5`.
   - **Async HDRI Preload & `setLightingMode(mode)` API:**
     - Cache the PMREM-processed HDRI `envMap` in a module-level singleton per `WebGLRenderer` (or per viewer instance) so switching models or toggling `studio ↔ clinical` is instant (`< 1 ms`, zero re-decode).
     - Add `viewer.whenEnvironmentReady()` Promise (awaited inside `render.html` before snapshotting PNG in studio mode so offscreen renders never capture an un-loaded HDRI frame!).
     - Export `viewer.setLightingMode('studio' | 'clinical')` and `viewer.getLightingMode()`.
4. **`src/web/render.html` & `src/web/index.html`**
   - In `render.html`: accept `opts.lightingMode` (`'clinical'` default); call `viewer.setLightingMode(...)` and `await viewer.whenEnvironmentReady()` before rendering.
   - In `index.html`:
     - Default interactive viewers to `lightingMode: 'studio'` (remembered in `localStorage['anatomica-lighting-mode']`).
     - Add a crisp 1-click **`STUDIO` / `CLINICAL`** pill toggle button next to `FRONT | ANGLE | PNG` on every 3D chat card and inside `#explore-3d-controls` in the Expanded Clinical Viewer modal.

#### Phase 1 Verification & Exit Gate
- Add `tests/test_v4_phase1_cinema_rig.py` testing:
  1. `studio_small_09_1k.hdr` and `RGBELoader.js` exist, non-empty, and logged in `assets/LICENSES.md`.
  2. `capture_glb_png(..., lighting_mode="clinical")` and `capture_glb_png(..., lighting_mode="studio")` both succeed with zero WebGL/shader console errors and visibly distinct backdrop luminance (clinical mean corner brightness > 220, studio mean corner brightness < 55).
  3. Clinical mode Monk 1–10 rendered cheek mean $\Delta E_{00}$ remains `< 3.5` (no regression).
  4. Live FPS benchmark (`benchmark_glb_fps`) in Studio mode stays `>= 55 FPS` with zero GLSL warnings.
- Create `scripts/verify_v4_phase1_cinema.py` producing a side-by-side `results/v4_qa/phase1_clinical_vs_studio.png` sheet across teen female, adult male, and elderly female for visual sign-off before Phase 2.

---

### Phase 2 — Next-Gen WebGL2 Hair Cards, Dual-Pass Soft Edges, Forehead Shadows & Facial Hair Pack

**Objective:** Eliminate jagged black alpha-cutout edges and pasted-on hairlines, add natural face-framing wisps and 2 flagship portrait hairstyles, and introduce a 4-style layered male facial hair / beard pack.

#### Exact Files to Add / Modify
1. **Headless Blender Hair & Facial Hair Generator (`scripts/blender/upgrade_v4_hair_and_beards.py`)**
   - Run via `"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --python scripts/blender/upgrade_v4_hair_and_beards.py`.
   - **Part A — Upgrade Existing 7 Hairstyles + Add 2 Flagship Portrait Styles:**
     - Add two new CC0 procedural Blender Curve → Layered Hair Card styles:
       - **`wavy_layered`** (soft layered shoulder-length portrait hair with natural crown part, root lift, wispy face-framing cheek locks, and feathered ends — flagship female/teen portrait style).
       - **`swept_medium`** (layered swept-back/side-parted medium portrait hair with loose forehead wisps and crown volume — flagship male portrait style inspired by Image 2's silhouette).
     - Enhance existing `long`, `bob`, `ponytail`, `short`, `curly`, `receding` by adding an **outer wispy flyaway & face-framing lock card layer** generated from Blender NURBS/Bezier ribbons around the hairline, temples, and outer contour with clean root-to-tip UV mapping (`V = 0` root → `V = 1` tip, `U` across card width).
     - Bake high-resolution **1024×1024 procedural multi-strand hair card texture packs** (`hair_card_v4_{diffuse,normal,roughness,id}.png`) with:
       - Crisp tapered individual hair strands with smooth gradient alpha feathering at roots and tips (for dual-pass rendering),
       - Tangent-space cylindrical strand normal map (gives cylindrical roundness to every hair group),
       - Per-strand shift/ID variation packed into `roughness` (R = per-strand luminance variation, G = roughness, B = tangent shift jitter for Kajiya-Kay shader!).
   - **Part B — Per-Style Hair-on-Forehead Soft AO Masks:**
     - For every hairstyle (`long`, `bob`, `ponytail`, `short`, `curly`, `receding`, `infant_wispy`, `wavy_layered`, `swept_medium`), raycast/project soft contact distance from hair cards onto `M_Face` UV lookup (`assets/ict/skin/uv_pos_lookup.npz`) and Gaussian-blur to write **`assets/ict/skin/masks/hair_ao_{style}.png`** (2048×2048 `L`, smooth 0–1 shadow intensity concentrated strictly along the forehead, temples, and upper cheekbones where hair overhangs skin — zero spill onto `cheek_ref`!).
   - **Part C — 4 Layered Male Facial Hair / Beard Packs:**
     - Generate barycentric `ICT-FaceKit` attachments bound strictly to lower-face/jaw/chin/upper-lip triangles (so they track `jawOpen`, `mouthSmile`, and Phase 4 regional jaw/chin sliders with zero separation!):
       - `assets/ict/attachments/beard_short.npz` (trimmed layered beard + mustache cards)
       - `assets/ict/attachments/beard_goatee.npz` (sculpted mustache + chin goatee + soul patch cards)
       - `assets/ict/attachments/beard_full.npz` (dense layered portrait beard + mustache + feathered cheek-line fade cards)
       - Shared 1024×1024 feathered beard-strand RGBA/normal/roughness textures (`assets/ict/attachments/textures/beard_v4_{diffuse,normal,roughness}.png`).
     - Generate 2048×2048 UV skin-layer stubble/follicle shadow masks on `M_Face`:
       - `assets/ict/skin/masks/stubble_light.png` (for `beard_stubble` and cheek fade)
       - `assets/ict/skin/masks/stubble_full.png` (underlay beneath `beard_short` / `beard_full` so skin never peeks brightly between beard cards)
       - `assets/ict/skin/masks/stubble_goatee.png` (underlay beneath `beard_goatee`).
2. **`src/web/anatomica_viewer.js` — Dual-Pass `alphaToCoverage` Hair + True UV-Tangent Kajiya-Kay Shader**
   - Upgrade `applyHairAnisotropicSheenShader(mat)` to compute the real strand flow tangent from screen-space UV derivatives (`dFdx(vMapUv)`, `dFdy(vMapUv)` → tangent along `V` root-to-tip axis, with safe fallback when gradient is degenerate) and sample per-strand tangent shift jitter from `roughnessMap.b`:
     - **Primary highlight:** narrow, slightly root-shifted, subtle neutral white (`exp = 72.0`, weight `0.18`).
     - **Secondary highlight:** wider, tip-shifted, hair-albedo tinted (`exp = 24.0`, weight `0.13`).
     - **Rim/backlight fiber transmission:** soft Fresnel edge scatter on back/rim light so loose wisps glow naturally against the dark Studio backdrop!
   - Upgrade `upgradeGltfMaterials(root)` for meshes tagged `'hair'` and `'beard'`:
     - Automatically split/clone into a **2-pass pair** (zero `.glb` duplication!):
       1. **Core pass (`obj`, `renderOrder = 1`):** `transparent: false`, `alphaTest: 0.48`, `depthWrite: true`, **`alphaToCoverage: true`**, `castShadow: true`, `receiveShadow: true`, plus a dedicated `customDepthMaterial` (`THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, map: origMat.map, alphaTest: 0.48 })`) so hair casts clean strand-shaped soft shadows onto the forehead and neck!
       2. **Wispy edge pass (`wispClone`, `renderOrder = 3`, sharing exact same `geometry` & morph bindings!):** `transparent: true`, `alphaTest: 0.01`, `depthWrite: false`, `opacity: 0.90`, `castShadow: false`, `receiveShadow: true`, `polygonOffset: true`, `polygonOffsetFactor: -0.5` — smoothly renders the soft translucent alpha tail `[0.01..0.48]` around every hairline and flyaway strand, completely eliminating jagged black edges!
     - Ensure `disposeObject3DResources` cleans up cloned materials cleanly without double-disposing shared geometry.
3. **`src/renderers/ict/skin_pbr.py`, `src/renderers/ict/eyes_oral.py`, `src/renderers/ict/attachments.py`, `src/renderers/ict/export.py`**
   - Add `ICT_HAIR_STYLES` entries `"wavy_layered"` and `"swept_medium"`, and add `ICT_BEARD_STYLES = ("none", "stubble", "short", "goatee", "full")`.
   - Update `infer_hair_appearance(...)` in `eyes_oral.py` to:
     - Default adolescent/young adult females without explicit style cues to `"wavy_layered"` (clean portrait silhouette, keeping eyes/cheeks unobstructed for clinical exams) and young/middle adult males without explicit style cues to `"swept_medium"` or `"short"` (prompt regexes for `"stubble"`, `"beard"`, `"goatee"`, `"mustache"`, `"unshaven"`, `"facial hair"` infer `beard_style`; default `"none"` unless mentioned or selected in Customizer).
     - Respect explicit `parametric_overrides` (`hair_style`, `hair_color`, `beard_style`, `beard_color`).
   - Update `compose_ict_skin_pbr(...)` in `skin_pbr.py` to accept `hair_style` and `beard_style` / `beard_color_rgb`:
     - Composite `hair_ao_{style}.png` into `M_Face` albedo (`0.16–0.22` soft warm-brownish AO darkening right along the hairline overhang; strictly zero on `cheek_ref`).
     - Composite `stubble_{light,full,goatee}.png` into `M_Face` albedo & slightly increase roughness (`+0.08`) in stubble follicles when `beard_style != "none"`.
   - Update `build_ict_scene(...)` in `export.py` to attach the selected beard mesh (`beard_cards`, `anatomica_material = "beard"`) and bind its morph deltas to all 15 FACS exam targets (`jaw_open`, `smile_left/right`, etc.) using the exact same barycentric evaluation already used for hair/eyebrows!

#### Phase 2 Verification & Exit Gate
- Add `tests/test_v4_phase2_hair_and_beards.py` testing:
  1. All 9 hair `.npz` packs + 3 beard `.npz` packs + `hair_ao_*.png` + `stubble_*.png` load cleanly with valid UVs, finite offsets, and zero NaNs.
  2. Opening jaw (`jaw_open = 1.0`) moves beard cards coherently with mandible chin vertices (gap `< 2.5 mm`, zero chin clipping).
  3. Rendering with dual-pass `alphaToCoverage` + `customDepthMaterial` produces zero WebGL errors and maintains `>= 55 FPS`.
  4. Monk 1–10 texture $\Delta E_{00}$ on `cheek_ref` remains `< 0.5` across all hair/beard styles.
- Create `scripts/verify_v4_phase2_hair.py` rendering a contact sheet `results/v4_qa/phase2_hair_and_beards.png` (teen female `wavy_layered`, adult male `swept_medium` + `beard_full`, `beard_stubble`, `beard_goatee`, and `jaw_open` mouth-open beard check).

---

### Phase 3 — AAA Skin Micro-Detail, Dual-Lobe Specular, Parallax Eyes, Feathered Brows & Draped Bust

**Objective:** Replace smooth/waxy cheek reflections, flat irises, stippled eyebrows, and tubular shoulders with crisp micro-scale portrait realism while keeping texture downloads lightweight for school networks.

#### Exact Files to Add / Modify
1. **Tileable Micro-Detail Normal Generator (`scripts/build_v4_micro_details.py`)**
   - Generate two seamless tileable CC0 512×512 PNG normal maps (pure NumPy/Pillow procedural multi-octave Worley/Voronoi cellular pore basins + directional skin grain + fine vertical vermilion lip creases):
     - **`src/web/vendor/textures/skin_micro_pores_normal.png`** (`512×512`, seamless, `< 220 KB`)
     - **`src/web/vendor/textures/lip_micro_lines_normal.png`** (`512×512`, seamless vertical lip furrows + fine micro-pebble, `< 200 KB`)
   - Log as project-authored CC0 procedural assets in `assets/LICENSES.md`.
2. **Upgraded Skin Shader & Crevice AO (`src/web/anatomica_viewer.js` + `src/renderers/ict/skin_pbr.py`)**
   - Load the two micro-detail normal maps once per viewer (`THREE.RepeatWrapping`, anisotropic filtering `maxAnisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 4)`).
   - Upgrade `applySkinSSSShader(mat, skinParams)` in `anatomica_viewer.js` (`customProgramCacheKey = () => 'anatomica_skin_sss_v4'`):
     - **Micro-Detail Whiteout Normal Blending:**
       - Add uniforms `uMicroPoreMap`, `uLipDetailMap`, `uMicroDetailStrength` (age-gated from Python: `0.06` infant, `0.10` child, `0.16` teen, `0.28` adult, `0.38` middle, `0.44` elderly).
       - In fragment shader (right after `#include <normal_fragment_maps>`), sample `uMicroPoreMap` at `vMapUv * 18.0` (masked smoothly away from lips using UV mouth region bounds `u in [0.35..0.65], v in [0.60..0.74]`) and `uLipDetailMap` at `vMapUv * vec2(14.0, 9.0)` inside the lip zone, and apply Whiteout tangent-space blending (`normalize(vec3(n1.xy + n2.xy * w, n1.z * n2.z))`).
     - **Dual-Lobe GGX Skin Specular:**
       - Replace the single plastic-looking `clearcoat: 0.14` default on dry skin (keep `clearcoat` strictly for wet signs like `diaphoresis` / sweat / oily T-zone) with a **dual-lobe GGX specular** inside `RE_Direct_AnatomicaSkin`:
         - Broad epidermal velvet lobe (`roughness_broad = clamp(material.roughness * 1.18, 0.35, 0.96)`, weight `0.72`).
         - Tight lipid/pore micro-glint lobe (`roughness_tight = clamp(material.roughness * 0.46, 0.16, 0.55)`, weight `0.28`).
         - Result: cheeks read as soft living velvet instead of varnished plastic, while pores, nose bridge, and lip vermilion catch crisp micro-highlights!
   - In `src/renderers/ict/skin_pbr.py`:
     - Deepen baked AO selectively inside high-curvature crevices (alar nostril grooves, supratarsal eyelid folds, medial canthus, oral commissures, philtrum groove) by `12–18%`, strictly masked to `0%` inside `masks/cheek_ref.png` so Monk 1–10 calibration stays exact.
     - Export `micro_detail_strength` inside `anatomica_skin_params` GLB node extras.
3. **Living Parallax Eyes & Deeper Upper-Lid Occlusion (`src/web/anatomica_viewer.js` + `src/renderers/ict/eyes_oral.py`)**
   - Add `applyIrisParallaxShader(mat)` on `case 'eye_iris'` in `anatomica_viewer.js`:
     - Computes view vector in iris tangent space and applies a physically inspired anterior-chamber refraction parallax offset (`parallaxDepth = 0.042`, `1.0 / 1.376` Snell attenuation, tapered smoothly to `0` at the outer limbal ring `r >= 0.46`) before sampling `map`.
     - Adds a subtle opposing-side caustic scatter boost (light entering one side of the cornea illuminates the opposite iris stroma — signature AAA eye realism trick!).
   - In `src/renderers/ict/eyes_oral.py`:
     - Strengthen upper-eyelid shadow band in `make_ict_eye_occlusion_texture(...)` (peak opacity `0.48` right under the upper lid margin, feathering softly over the top 28% of the eyeball + subtle dark corners at medial/lateral canthi).
     - Enrich `make_ict_iris_texture(...)` radial stroma contrast, crypt depth, and limbal-ring feathering so parallax depth reads crisply at close-up (`eyes` camera preset).
4. **Layered Feathered-Alpha Eyebrow Cards (`scripts/blender/upgrade_v4_eyebrows.py` + `src/renderers/ict/attachments.py`)**
   - Replace the sparse untextured 3D triangle eyebrows (`eyebrow_{female,male,child,elderly}.npz`) with **smooth, anatomically contoured double-layer brow ribbon meshes** conforming cleanly to `ICT-FaceKit`'s supraorbital brow ridge (inner skin-hugging base layer + slightly lifted directional hair-flow layer, zero floating gaps).
   - Generate crisp **1024×512 directional hair-strand RGBA + normal textures** for all 4 variants (`assets/ict/attachments/textures/eyebrow_{female,male,child,elderly}_{diffuse,normal}.png`):
     - Individual tapered curved brow hairs flowing upward at the medial head, sweeping laterally across the arch, and tapering finely at the tail — completely eliminating the sparse stippled dot look.
   - Update `case 'eyebrows'` in `anatomica_viewer.js` to render feathered brow cards with `alphaToCoverage: true` + dual-pass soft alpha (reusing the exact same hair helper) and subtle directional sheen.
5. **Sculpted Draped Clinical Bust Collar (`scripts/blender/build_v4_bust_collar.py` + `src/renderers/ict/attachments.py`)**
   - Run headless Blender 5.3 to sculpt a clean, manifold, barycentrically fitted **draped clinical collar / scrub bust** (`assets/ict/attachments/shirt_bust_v4.npz`) fitted to `ICT-FaceKit`'s neck base, clavicles, trapezius slope, and upper chest:
     - Natural ribbed crew/soft V-neckline collar rim with subtle fabric thickness (`~3 mm` inward lip so it never reads as paper-thin).
     - Subtle anatomical clavicle drape folds + shoulder seams + baked neck-to-collar contact AO (`assets/ict/attachments/textures/shirt_bust_v4_ao.png`).
     - Properly scaled UV tiling (`~3.5×` tighter weave than v3) so Poly Haven `cotton_jersey` knit normal map reads clearly as woven cloth rather than smooth grey plastic.
   - Update `build_ict_shirt_bust(...)` in `attachments.py` to deform `shirt_bust_v4.npz` cleanly with neck/shoulder width scaling across infant → elderly & BMI offsets (retaining procedural fallback if `.npz` is absent).

#### Phase 3 Verification & Exit Gate
- Add `tests/test_v4_phase3_skin_eyes_bust.py` testing:
  1. Both tileable micro-detail normal maps exist under `src/web/vendor/textures/`, are `512×512`, seamless across borders, and `< 250 KB`.
  2. All 4 upgraded textured eyebrow packs + `shirt_bust_v4.npz` load cleanly, deform with zero NaNs across infant/teen/adult/elderly, and have zero collar-neck intersection.
  3. Iris parallax shader and v4 Dual-Lobe Skin SSS shader compile with zero WebGL warnings and maintain `>= 55 FPS`.
  4. Clinical Mode Monk 1–10 rendered mean $\Delta E_{00} < 3.5$ and zero vertex drift (`0.0 mm`).
- Create `scripts/verify_v4_phase3_portrait.py` producing close-up & bust comparison sheets (`results/v4_qa/phase3_closeup_skin_eyes.png` and `results/v4_qa/phase3_archetypes_studio.png`) comparing `v3-final` vs `v4-phase3` side by side.

---

### Phase 4 — Post-Generation Interactive *Where Winds Meet*-Style Face Customizer

> [!NOTE]
> **Deferred to [additional.md](additional.md):** Phase 4 has been moved out of the critical path for `v4-final` faculty review and grouped with `plan2.md` Phase 7 (Nursing Informatics clinical reaction animations: breathing, coughing, seizure/adverse drug reactions). Proceed directly to **Phase 5** to verify Phases 1–3 and prepare `v4-final` for professor acceptance before integrating into Chansey HIS.

**Objective:** Give instructors full freedom *after* prompt generation to either reprompt in chat OR click **`Customize`** to sculpt 25 anatomical regions live at 60 FPS, swap hair/beards/brows/eyes/Monk skin/clinical signs, save deterministically back into the run library (no LLM call), and export/import portable Preset Codes & QR Patient Cards.

#### Exact Sub-Steps & File Specification

##### 4A. Regional Anatomical Sculpt Basis (`scripts/build_ict_sculpt_rig.py` + `src/renderers/ict/sculpt_rig.py`)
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
     - Every bilateral slider stores **separate `_L` (`+X` patient left) and `_R` (`-X` patient right)** smooth deltas using `tanh(x / 0.75)` midline falloff so `delta_L + delta_R` is strictly `C¹`-smooth across `X = 0`, and asymmetric editing (`Symmetry Lock = OFF`) never creates a midline seam!
     - Eyeball vertices (`M_ScleraLeft/Right`, `M_IrisLeft/Right`) **only** receive pure rigid translation on `eye_spacing` and `eye_depth` (strictly `0.0` non-rigid shear/scale so eyeballs stay 100% spherical and gaze rotations never clip!).
     - All non-zero vertices per slider are also stored in sparse CSR-style format (`indices`, `deltas_f16`) so total browser transfer for all sliders is **`< 480 KB`**.
     - Range clamped safely to `[-1.0, +1.0]` with conservative physical displacements (`±0.25–0.75 cm`) so extreme slider combinations never cause self-intersection or break `jawOpen` / `mouthSmile` / `eyeBlink`.
2. Create `src/renderers/ict/sculpt_rig.py`:
   - `load_ict_sculpt_basis()` (cached singleton loader for `assets/ict/ict_sculpt_basis.npz`).
   - `normalize_sculpt_sliders(raw_sliders)` (validates keys, clamps `[-1.0, +1.0]`, expands symmetric keys into `_L`/`_R` cleanly).
   - `apply_ict_sculpt_sliders_cm(verts_cm, basis, sliders)` (fast NumPy evaluation `< 2 ms`, called inside `evaluate_demographic_shape` in `src/renderers/ict/sculpt.py` right after demographic/BMI sculpt and *before* clinical signs so clinical signs and FACS morphs compose cleanly on top!).
   - `build_browser_sculpt_payload(model, basis, scene_meta)` (emits a compact JSON + base64 float16 sparse delta bundle mapped directly to the active GLB's `M_Face`, `M_BackHead`, eyeballs, and attachment node vertex indices so the browser can deform the live Three.js mesh at 60 FPS with exact parity!).
   - `encode_preset_code(schema)` / `decode_preset_code(code)` → compact zlib-compressed base64url string prefixed `ANAT4:` containing demographic, sculpt sliders, grooming, lighting, and clinical signs (typically 120–320 characters — easily fits inside a Version 6–10 scannable QR code!).

##### 4B. Backend Customization API (`web_app.py` + `src/pipeline/orchestrator.py` + `src/utils/run_store.py`)
1. Add Pydantic models and 3 lightweight endpoints to `web_app.py`:
   - **`GET /api/runs/{run_id}/sculpt-rig`**
     - Loads the run's `TraitSchema`, returns:
       - `slider_specs` (grouped metadata: key, label, group, bilateral flag)
       - `current_state` (current `sculpt_sliders`, `sex`, `age_years`, `skin_tone`, `hair_style`, `hair_color`, `eyebrow_variant`, `beard_style`, `beard_color`, `eye_color`, `signs`, `custom_cues`, `lighting_mode`, `preset_code`)
       - `catalog` (available hair styles, hair colors, beard styles, eyebrow variants, eye colors, Monk 1–10 swatches, 11 standardized clinical signs from `config/signs.json`)
       - `sparse_deltas_b64` (compact float16 sparse vertex deltas per node for instant 60 FPS client-side sculpting; cached in memory per `(hair_style, beard_style, eyebrow_variant)`).
   - **`POST /api/runs/{run_id}/customize`**
     - Deterministic, **zero-LLM** rebuild endpoint (`~1.0–1.5s` total latency):
       - Accepts modified `sculpt_sliders`, demographic/grooming/skin fields, `signs`, `custom_cues`, `lighting_mode`, and `save_as_new: bool = False`.
       - Merges cleanly onto the prior run's `TraitSchema` (updating `parametric_overrides` + top-level `sex`, `age`, `age_years`, `skin_tone`, `signs`, `custom_cues`).
       - Runs `ParametricRenderer(engine="v3").render(updated_schema, out_png_path)` directly (skipping Arm 1 diffusion and skipping LLM parser!).
       - Saves updated Arm 2 `.glb`, `.png`, `schema`, and `preset_code` into `run_store` (in-place revision or forked child run when `save_as_new=True`) and returns the full updated run JSON immediately.
   - **`POST /api/presets/decode`**
     - Validates and decodes an `ANAT4:...` preset string into a structured `TraitSchema` preview (and optionally materializes a new run directly from a shared preset code!).
2. Ensure **`POST /api/runs/{run_id}/refine/stream`** (re-prompting in chat) preserves `prior_schema.parametric_overrides` (`sculpt_sliders`, `hair_style`, `beard_style`, etc.) unless the follow-up prompt explicitly requests changing them — so instructors can freely alternate between **Sculpting → Reprompting → Sculpting** without losing edits!

##### 4C. Live 60 FPS Client-Side Sculpt Engine (`src/web/anatomica_viewer.js`)
- Add clean live-sculpt methods to `createAnatomicaViewer(...)`:
  - `viewer.setSculptRig(rigPayload)`: caches base rest vertex arrays (`Float32Array`) for `M_Face`, `M_BackHead`, eyeballs, eyelashes, occlusion, lacrimal, brows, hair, and beard nodes + decodes float16 sparse deltas once (`< 5 ms`).
  - `viewer.setSculptSliders(sliderValues)`:
    - Recomputes affected vertex positions in-place (`pos[i] = base[i] + sum(w_k * delta_k[i])`), sets `positionAttr.needsUpdate = true`, recomputes smooth normals on affected regions (throttled cleanly to `requestAnimationFrame`), and keeps all 15 FACS exam morph targets working seamlessly on top!
    - Also supports instant live preview tinting for `hair_color` and `eye_color` (material tint update while dragging, exact texture rebake on **Apply & Save**).
  - `viewer.resetSculptSliders()`: instantly restores base prompt geometry.
  - `viewer.capturePortraitCardDataUrl({ title, presetCode, qrCanvas })`: composites a crisp downloadable Patient Portrait Card PNG (3D render + clinical summary + scannable QR code in the bottom-left corner!).

##### 4D. Post-Generation `Customize` Drawer UI (`src/web/index.html` + `src/web/styles.css`)
- **Strict Post-Generation Visibility:**
  - The main prompt composer stays completely clean and uncluttered—instructors type a prompt just as before.
  - As soon as a 3D patient finishes rendering, a **`Customize`** button appears on the 3D result card (right beside `FRONT | ANGLE | STUDIO | PNG | ↗`) **and** inside `#explore-3d-controls` of the Expanded Clinical Viewer modal.
- **Drawer Layout (inside Expanded Clinical Viewer modal so the 3D bust stays large and interactive on the left while sculpting on the right):**
  - Clicking `Customize` from a chat card opens the Expanded Clinical Viewer with the right-hand **Customize Drawer (`360px` desktop, collapsible bottom sheet `< 900px`)** open and pre-populated with that run's exact state.
  - **4 Clean Tabs:**
    1. **`Face`:** Symmetry Lock (`MIRROR L/R` toggle) + collapsible region groups (*Face Frame*, *Chin & Cheeks*, *Eyes & Brows*, *Nose*, *Mouth & Lips*) with `-100 .. +100` sliders, double-click slider to zero, and per-group `reset` button. Dragging updates the 3D face at **60 FPS immediately**.
    2. **`Hair & Skin`:** Visual selector chips for all 9 hair styles, 9 hair colors, 5 facial hair styles (`None`, `Stubble`, `Short`, `Goatee`, `Full`), 4 eyebrow styles, 7 eye colors, Monk 1–10 color bar, Sex selector, and continuous Age slider (`0.5–90 yrs`).
    3. **`Clinical`:** Toggle any of the 11 standardized signs with Severity (`Mild / Moderate / Severe`) and Laterality (`Left / Right / Bilateral`) selectors, plus view/remove `custom_cues`.
    4. **`Preset`:** `Studio / Clinical` lighting switch, `Copy Preset Code`, `Paste & Load Preset Code`, `Download QR Patient Card PNG` (using a tiny vendored MIT client-side QR SVG generator at `src/web/vendor/qr_svg.js`, `< 8 KB`, zero external APIs!).
  - **Sticky Footer Actions:**
    - `Reset` (reverts unsaved changes to the run's saved state)
    - `Save Copy` (`save_as_new: true` — keeps original prompt run untouched in Recents/Library)
    - **`Apply & Save`** (`save_as_new: false` — deterministic ~1.2s rebuild, updates both the Expanded Viewer and the chat card's 3D viewer/thumbnail live, shows subtle "Saved" toast!).
  - Note: While dragging `Face` sliders, changes are instant (`0 ms` server latency). Whenever a `Hair & Skin` or `Clinical` control is changed (which requires texture/mesh rebuild), show a crisp non-blocking *"Unsaved surface changes — click Apply & Save"* pill on the footer button.

#### Phase 4 Verification & Exit Gate
- Add `tests/test_v4_phase4_customizer.py` testing:
  1. `ict_sculpt_basis.npz` exists, contains all 25 sliders with `_L`/`_R` symmetry for bilateral keys, `0.0` non-rigid deformation on eyeball spheres, and `0.0 mm` drift when all sliders are `0.0`.
  2. Python-vs-browser sparse-delta parity: applying a random multi-slider vector via `apply_ict_sculpt_sliders_cm` vs reconstructing from `build_browser_sculpt_payload` matches within `< 1.5e-3` viewer units (`< 0.25 mm`).
  3. `encode_preset_code` → `decode_preset_code` round-trips 100% faithfully across demographics, sculpt sliders, hair/beard/eye/Monk overrides, and clinical signs.
  4. FastAPI `TestClient` tests for `GET /api/runs/{id}/sculpt-rig`, `POST /api/runs/{id}/customize` (both in-place update and `save_as_new=True`), and `POST /api/presets/decode`.
  5. Playwright end-to-end smoke test: open a rendered patient in browser, open `Customize` drawer, drag `jaw_width` + `nose_bridge_height` live, verify FPS `>= 55` and zero console errors, click `Apply & Save`, verify updated GLB reloads cleanly.

---

### Phase 5 — Automated Verification Gate, School-PC Performance Audit & `v4-final` Release QA

**Objective:** Verify zero regressions against `v3-final`, quantify perceptual & performance gains objectively, and prepare `feat/3d-v4-aaa` for manual browser QA and `v4-final` tagging.

#### Exact Work Items
1. **Upgrade `scripts/validate_3d_gate.py` for v4 Coverage:**
   - Preserve all existing v3 Branch A checks:
     - Zero rest-pose vertex drift (`0.0 mm`) across PBR / attachments / morphs / zeroed sculpt basis.
     - glTF 2.0 round-trip integrity (`pygltflib` + `trimesh(process=False)`, all 15 FACS morph targets, node extras, deterministic GLB SHA-256).
     - Unilateral asymmetry parity (right ptosis, right CN VII facial droop, right custom_cues swelling, plus asymmetric sculpt slider `jaw_width_R`).
     - **Clinical Mode** CIELAB Monk 1–10 calibration (texture mean $\Delta E_{00} < 0.5$, rendered cheek mean $\Delta E_{00} < 3.5$).
     - WebGL2 FPS & shader audit in **both** `clinical` and `studio` modes (`>= 55 FPS`, target `60 FPS`, zero GLSL errors) + warm Playwright PNG capture `< 1000 ms`.
   - Upgrade Branch B perceptual benchmark (`topiq_nr-face`):
     - Compare matched prompts across `v1-preoral` (`0.6808`), `v2-final` (`0.7479`), `v3-final` (`0.7630`), `v4-clinical`, and `v4-studio` — requiring `v4_studio_mean > v3_final` (`> 0.7630`) and `v4_clinical_mean >= v3_final`.
   - Add a **School-Use Weight Audit** reporting total static browser payload under `src/web/vendor/` (target `< 3.5 MB` total cached) and average `.glb` size (target `< 8 MB`).
2. **Full Regression Suite:**
   - Run `.venv\Scripts\python.exe -m pytest tests/ -q` — require 100% pass across all 97 existing tests + all new v4 Phase 1–4 tests.
   - Run `.venv\Scripts\python.exe scripts/validate_3d_gate.py` and archive gate JSON + comparison grids under `results/v4_qa/`.
3. **Manual Browser QA Checklist (Before Merging `feat/3d-v4-aaa` → `main` & Tagging `v4-final`):**
   - [ ] Case 1: `"teenage girl teary eyes runny nose"` — verify smooth silky skin, soft wispy hairline (zero jagged black pixels), forehead hair shadow, realistic eyes, wet tears/philtrum sheen, and Studio vs Clinical toggle.
   - [ ] Case 2: `"30-year-old male with medium swept hair and full beard"` — verify layered beard + swept hair + sculpted Rembrandt portrait lighting + clean `OPEN JAW` with beard tracking mandible.
   - [ ] Case 3: `"68-year-old male with right-sided facial droop, mild jaundice, and stubble"` — verify unilateral CN VII smile/brow asymmetry, realistic geriatric pores/wrinkles, and stubble + jaundice clarity.
   - [ ] Case 4: `"1-year-old infant girl with flushing"` — verify smooth baby skin (`micro_detail = 0.06`), natural pediatric proportions, wispy hair, and fitted collar.
   - [ ] Case 5: `"young adult female Monk 9 dark skin tone with curly hair"` — verify rich natural SSS & specular balance in Studio mode AND Monk $\Delta E_{00}$ accuracy in Clinical mode.
   - [ ] Case 6: **Customizer Round-Trip** — generate a patient from prompt → click `Customize` → sculpt jaw/nose/eyes live at 60 FPS → toggle Symmetry OFF for subtle asymmetry → change hair/beard/Monk tone → click `Apply & Save` → copy Preset Code & download QR Patient Card PNG → reload from Preset Code → send a chat follow-up reprompt and confirm custom edits persist!

---

## 5. Acceptance Checklist (Execution Tracker)

- [x] **Phase 1:** Poly Haven CC0 `studio_small_09` HDRI + r169 `RGBELoader.js` vendored; 28° portrait telephoto lens; `2048×2048` head-fitted shadow frustum; `AgXToneMapping` Studio Portrait mode + Clinical White toggle; Phase 1 tests & visual sheet verified.
- [x] **Phase 2:** Dual-pass `alphaToCoverage` hair rendering + UV-tangent Kajiya-Kay sheen + `customDepthMaterial` hair shadows; per-style forehead hair AO masks; 2 flagship portrait hairstyles (`wavy_layered`, `swept_medium`) + 4 male facial hair packs (`stubble`, `short`, `goatee`, `full`); Phase 2 tests & visual sheet verified.
- [x] **Phase 3:** Seamless 512×512 micro-pore & lip-line detail normal shader; Dual-Lobe GGX Skin Specular + crevice AO; anterior-chamber iris parallax shader + deeper `M_EyeOcclusion`; feathered-alpha layered eyebrow cards; sculpted draped clinical bust collar; Phase 3 tests, close-up sheet & hair/beard/ponytail polish verified & signed off.
- [ ] **Phase 4 *(Deferred → [additional.md](additional.md))*:** 25-region `ict_sculpt_basis.npz` (symmetric + L/R asymmetric, rigid eyeball pivots); `GET /api/runs/{id}/sculpt-rig`, `POST /api/runs/{id}/customize`, `POST /api/presets/decode`; live 60 FPS browser sculpt engine; post-generation `Customize` drawer + portable Preset Code & QR Patient Card.
- [ ] **Phase 5:** All Phases 1–3 `pytest` suites green; Dual 3D Gate passes (`topiq_nr-face` > `0.7630`, Clinical Monk $\Delta E_{00} < 3.5$, `0.0 mm` drift, `>= 55–60 FPS` WebGL2); manual browser QA Cases 1–5 signed off (Case 6 Customizer check deferred to `additional.md`); merged to `main` & tagged `v4-final`.
- [ ] **Post-`v4-final` (Carried from `plan2.md` & [additional.md](additional.md)):** Live 28-case benchmark (`scripts/run_benchmark.py`), blinded faculty packets (`scripts/build_eval_packets.py`), Phase 7 Nursing Informatics reactions (breathing/coughing/seizure), Phase 4 Face Customizer (optional), Chansey HIS integration, and thesis manuscript updates.

---

## 6. Recommended Model, Thinking Level & Quota Pacing Guide

Start a **fresh conversation for each phase** (prompting: *"Read `plan3.md` and execute Phase X only"*) so every phase runs cleanly with low token overhead and zero context bloat:

| Phase | Core Workload | Recommended Model & Level | Budget / Alternate Option | Why This Tier Fits |
|---|---|---|---|---|
| **Phase 1** — Portrait Cinema Rig & Dual Lighting | Poly Haven HDRI + r169 `RGBELoader` vendoring, camera FOV/distance math, shadow frustum, `AgX` studio preset, UI toggle | **Gemini 4 Carbon (`Medium`)** | **Gemini 4 Hydrogen (`High`)** | Well-scoped Three.js r169 lighting/camera configuration with exact numerical targets already locked above. |
| **Phase 2** — Next-Gen Hair, Dual-Pass Alpha & Beards | Headless Blender 5.3 curve-to-card hair & beard generation, per-style forehead AO baking, UV-tangent Kajiya-Kay GLSL + dual-pass depth shadows | **Gemini 4 Neon (`High`)** | **Orchestrator** (`Neon High` + `Hydrogen High`) | **Highest geometric + shader complexity.** Worth Neon so Blender ribbon topology, barycentric jaw-tracking beards, and dual-pass WebGL2 alpha sorting look seamless on the first pass. |
| **Phase 3** — Micro-Detail Skin, Parallax Eyes, Brows & Bust | Tileable pore/lip normals, Dual-Lobe GGX + Whiteout GLSL, iris parallax GLSL, Blender feathered brow cards + sculpted draped collar | **Gemini 4 Neon (`High`)** | **Gemini 4 Carbon (`High`)** *(for bust/brow scripting)* → **Neon (`High`)** for GLSL shaders | Custom fragment shaders (skin dual-lobe + eye parallax) and artistic brow/collar silhouettes benefit heavily from strong spatial & visual judgment. |
| **Phase 4** — Post-Generation Face Customizer | 25-region `ict_sculpt_basis.npz` math (L/R midline smoothness + rigid eye pivots), sparse binary API, live 60 FPS JS deformer, drawer UI + QR preset | **Gemini 4 Carbon (`High`)** | **Orchestrator** (`Carbon High` + `Hydrogen High`) | Structured multi-file Python + FastAPI + Three.js + HTML/CSS engineering; specs and parity invariants are fully explicit. |
| **Phase 5** — Verification Gate, Audits & QA Polish | Extending `validate_3d_gate.py`, running `pytest` + Playwright FPS/IQA benchmarks, bug fixes, visual polish | **Gemini 4 Carbon (`Medium`)** | **Gemini 4 Hydrogen (`High`)** | Verification, test-fixing, and metric logging are ideal low-quota workloads. |
