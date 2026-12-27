# Anatomica — Plan 2: Game-Character 3D Realism & Animation-Ready Architecture (v3)

> **Status:** **Phase 6 Implementation & Automated Gate Complete (`97/97` `pytest` tests passing, v3 Dual 3D Gate passed: `topiq_nr-face` `0.7630` vs v2 `0.7479`, Monk 1–10 rendered mean $\Delta E_{00} = 2.578$, `60.7 FPS`, `837.4 ms` warm capture); Ready for Manual Browser QA & `v3-final` Tagging.**
> **Predecessor:** [plan.md](plan.md) (**Plan 1 / Arm 2 v2**) is **complete and verified** (`67/67` `pytest` tests passing, Dual 3D Gate passed, Git tags `v1-preoral` and `v2-final` preserved, active runtime locked to v2).
> **Scope & Timing:** Chansey HIS deploys in January, with faculty trial-and-error evaluation following after. Because there is no immediate deadline crunch, Plan 2 invests in true **game-character 3D realism** first so faculty acceptance is fast and the rig is cleanly prepared for future Nursing Informatics dynamic animations (breathing, coughing, and violent adverse-drug/seizure reactions).
> **Explicit Deferrals:** Viewer backdrop stays untouched for now. Live 28-case benchmarking (`scripts/run_benchmark.py`), blinded faculty packets (`scripts/build_eval_packets.py`), Chansey HIS integration, and thesis manuscript edits remain held until Plan 2 (v3) passes manual browser inspection.

---

## 1. Where Plan 1 Ended & Why Plan 2 Is Needed

### What Plan 1 (`plan.md`) Completed
Plan 1 successfully replaced the pre-oral PS2-style vertex-colored prototype (`v1-preoral`) with a clean, deterministic, 100% open-licensed 3D pipeline (`v2-final`):
- Modular FLAME 2023 Open pipeline (`src/renderers/flame/`) with custom CC-BY-4.0 UV unwrapping, Loop subdivision (`5,023 → 20,018` verts), CIELAB Monk 1–10 calibration (mean rendered $\Delta E_{00} \approx 3.0$), and 0.0 mm appearance drift.
- Shared Three.js r169 PBR viewer (`src/web/anatomica_viewer.js`) + headless Playwright offscreen capture (`src/renderers/web_capture.py`, ~439–493 ms warm, `0.0000` live-vs-offscreen parity).
- 5-joint LBS rig + 13 exam morph targets (`SMILE`, `RAISE BROWS`, `OPEN JAW`, `FOLLOW PENLIGHT`, `MILD↔SEVERE` slider) and automated verification (`scripts/validate_3d_gate.py`, `topiq_nr-face` `0.6808 → 0.7479`, `67/67` tests passing).

### Live Browser QA Findings That Triggered Plan 2
Manual browser testing (e.g., `"teenage girl teary eyes runny nose"`) confirmed clinical sign detection (`epiphora` + `rhinorrhea`) worked, **but exposed structural limits of using FLAME as the base head mesh**:

| Visual / Functional Defect Observed | Root Cause in Plan 1 (FLAME v2) |
|---|---|
| **`OPEN JAW` "silver curtain" across open mouth** | FLAME has no native mouth interior. Bolted-on `ICT-FaceKit` teeth/gums were split by a flat height cutoff (`y < lips_y - 0.005`) instead of separate upper/lower arches, stretching triangles vertically across the mouth while high `envMapIntensity` made them gleam chrome-silver with no dark oral cavity behind them. |
| **`SMILE` jagged teeth clipping through lips** | FLAME's statistical PCA `expr[0]` is not a clean muscle smile; at `2.6×` it pulls parted lips backward (`-Z`) straight through the front incisors. |
| **"Pores" looked like wrinkly, lumpy aged skin on a teenager** | FLAME squeezes the entire head, scalp, and neck onto one UV map, leaving only ~16% (`~420×420` px) for the face. Multi-pixel bump noise at that density turns into 2–5 mm bumps applied at full strength (`normalScale = 0.85`) regardless of age. |
| **Startled "3D doll" eyes, missing creases & thin high brows** | FLAME's 5k base mesh lacks polygon loops for supratarsal upper-eyelid creases, sharp Cupid's bow/philtrum, and inner eye caruncles. Clamped `eye_occlusion` (`opacity = 0.05`) removed upper-eyelid shadow over the top of the eyeball, and eyebrow cards sat too high and pencil-thin. |
| **Runny nose & tears looked like symmetrical piercings** | Two symmetric oval beads hanging beneath the septum read visually like a nose ring instead of glossy wet trails and a pooled tear meniscus. |
| **Jagged low-poly hair peak & harsh hairline** | Unsubdivided legacy MakeHuman hair mesh showed triangular roof-peaks at the crown part and a sharp cut against the forehead. |

### Updated Study Framing (3D-Centered Evaluation)
- **Primary Evaluation Focus:** Evaluating the **interactive, variable-driven 3D patient model** itself (anatomical realism, clinical sign fidelity, demographic accuracy, and interactive examination value).
- **Role of Arm 1 (Diffusion 2D):** Retained in the GUI not as an equal 50/50 competitor, but as a contrasting baseline demonstrating that while online generative models exist, they are **static** and **hallucination-prone** (e.g., flipping clinical laterality or altering patient identity), whereas the parametric 3D model is deterministic, controllable, and interactive.

---

## 2. Locked Decisions for Plan 2 (v3)

1. **Base 3D Architecture — Migrate from FLAME to MIT `USC-ICT/ICT-FaceKit`:**
   - Replace the 5,023-vertex FLAME webcam-tracker mesh with **`USC-ICT/ICT-FaceKit`** (`26,719` studio-sculpted vertices, **100% MIT License**), including its **100 Light-Stage scanned human identity shapes** (`identity000–099.obj`) and **53 hand-sculpted ARKit/FACS expression blendshapes** (`mouthSmile_L/R`, `jawOpen`, `mouthClose`, `eyeBlink_L/R`, `eyeSquint_L/R`, `eyeWide_L/R`, `eyeLook*`, `browInnerUp/OuterUp/Down`, `cheekPuff`, `noseSneer_L/R`, and `PupilDilate_L/R`).
   - All 12 native sub-meshes (`M_Face`, `M_BackHead`, `M_Teeth`, `M_GumsTongue`, `M_ScleraLeft/Right`, `M_IrisLeft/Right`, `M_EyeLashes`, `M_LacrimalFluid`, `M_EyeBlend`, `M_EyeOcclusion`) belong to **one unified topology** and deform cleanly together inside every FACS blendshape—eliminating bolted-on alignment hacks and jaw/smile clipping.
   - `M_Face` owns **100% of its own `[0, 1] × [0, 1]` UV tile** (~25× more facial texels than a 1K FLAME face island), enabling silky-smooth youth skin and crisp micro-detail.
2. **Hair Aesthetic — Smoothed Strand-Textured Hair (NOT Clay/Poly Blocks):**
   - Use **multi-layered, strand-textured hair** (never solid clay/sculpted blobs).
   - Legacy low-poly MakeHuman CC0 hair meshes will be **automatically subdivided, smoothed, and reshaped** via headless Blender Python scripts to remove jagged crown peaks, paired with rich strand alpha/normal/roughness maps and a soft **feathered hairline + baby-hair scalp shadow** on the head texture.
3. **Zero Manual Blender Work Required:**
   - All asset prep (UV baking, skin projection, hair subdivision/smoothing, shirt fitting) runs through **automated headless Blender 5.3 CLI Python scripts** (`blender.exe --background --python ...`).
   - Live application runtime stays **100% Blender-free** (CPU Python + Three.js r169 on Intel UHD 630 WebGL2).
4. **100% Open-License Discipline (Option B):**
   - Strictly `MIT`, `CC0-1.0`, `CC-BY-4.0`, and `OFL-1.1` only. Every downloaded asset is verified and logged with source URL, license, and SHA-256 checksum in `assets/LICENSES.md`.
5. **Backdrop Deferred:**
   - Leave the viewer/capture backdrop untouched during Plan 2; focus on lighting, skin subsurface scattering, anatomy, eyes, hair, and expressions first.

---

## 3. Target Architecture (Plan 2 / Arm 2 v3)

```text
Clinical Prompt ──► Shared LLM Parser / Expander (TraitSchema Variables)
                                       │
         ┌─────────────────────────────┴─────────────────────────────┐
         ▼                                                           ▼
[L1: MIT ICT-FaceKit 26.7k Studio Mesh]                [L2 & L3: Game-Grade 2K Skin PBR + SSS]
 1. 100 Light-Stage identity basis (Male/Female/        1. Delighted 2K CC0 human skin chromophore
    Ethnic/BMI) + pediatric craniofacial scaling           maps baked onto dedicated M_Face UV tile
 2. Native unified M_Teeth, M_GumsTongue, eyes,         2. Exact CIELAB Monk 1–10 calibration (ΔE00 < 3)
    M_EyeLashes, M_LacrimalFluid, M_EyeBlend,           3. Age-gated micro-detail normal (~0.04 baby/teen,
    M_EyeOcclusion (zero bolted-on clipping!)              progressive meso-wrinkles for middle/elderly)
 3. 53 native FACS blendshapes + PupilDilate_L/R        4. Wetness roughness/clearcoat trails + UV
 4. Clinical sign geometry + head/neck/jaw pivots          clinical signs (11 signs + 5 custom_cues)
         │                                                           │
         └─────────────────────────────┬─────────────────────────────┘
                                       ▼
        [L4: Multi-Material PBR .glb + Smoothed Strand Hair & Bust]
        - Native dark oral cavity interior + realistic enamel/mucosa shaders
        - Fuller lower-set CC0 eyebrows + soft brow-bed skin shading
        - Headless-Blender smoothed strand-textured hair + feathered hairline shadow
        - Fitted CC0 cotton_jersey clinical shirt bust
                                       │
                  ┌────────────────────┴────────────────────┐
                  ▼                                         ▼
     Three.js r169 Game-PBR Viewer              Unified Offscreen PNG Capture
     (Pre-Integrated Skin SSS red-wrap          (Headless Playwright + Three.js r169,
      onBeforeCompile shader, 3-point            100% live-vs-offscreen pixel parity)
      portrait lighting, 60 FPS FACS
      exam bar + Nursing reaction hooks)
```

### Honest Drawbacks & Mitigations
| Drawback of Switching to `ICT-FaceKit` | Engineering Mitigation |
|---|---|
| **No built-in infant/child scans** (100 scans are mostly teen-to-older adult) | Layer smooth craniofacial allometric proportion morphs onto the 26.7k mesh (larger cranium-to-jaw ratio, fuller buccal cheeks, shorter nasal bridge, larger relative iris scale, zero skin wrinkles/pores) for Infant and Child presets. |
| **~150 raw `.obj` files upstream (~250 MB raw)** | One-time fetch + offline compiler compresses identity modes and 53 FACS deltas into a single compact binary pack (`assets/ict/ict_model.npz`, ~20–30 MB), keeping runtime generation fast (~1–2 s on CPU). |
| **Renderer module refactor** | Build a clean `src/renderers/ict/` package implementing the same `ParametricRenderer` interface (`TraitSchema → .glb + .png + metadata`), keeping `web_app.py`, `orchestrator.py`, `anatomica_viewer.js`, and `run_store.py` intact. |

---

## 4. Six-Phase Implementation Roadmap

### Phase 1 — `ICT-FaceKit` Asset Fetch & Compact Binary Compiler
- **Goal:** Fetch all MIT `USC-ICT/ICT-FaceKit` identity & FACS blendshapes, log licenses/checksums, and compile a fast, zero-drift runtime `.npz` model.
- **Work Items:**
  1. Extend `scripts/fetch_third_party_assets.py` to fetch the 53 FACS expression `.obj` files + 100 identity `.obj` files (`identity000–099.obj`) from `USC-ICT/ICT-FaceKit/FaceXModel/` (MIT License) with SHA-256 verification and update `assets/LICENSES.md`.
  2. Create `scripts/build_ict_model.py` to compile `assets/ict/ict_model.npz` containing:
     - Split sub-mesh topology and UVs per material (`M_Face`, `M_BackHead`, `M_Teeth`, `M_GumsTongue`, `M_ScleraLeft/Right`, `M_IrisLeft/Right`, `M_LacrimalFluid`, `M_EyeBlend`, `M_EyeOcclusion`, `M_EyeLashes`), enforcing `process=False` vertex indexing.
     - Compressed float16/float32 delta arrays for all **53 FACS blendshapes** + top **identity modes** + clean anatomical region masks derived from `vertex_indices.json` and 3D coordinates (face, cheeks, eyelids, lips, nose, forehead, neck, jaw, scalp, oral cavity).
     - Anatomical pivot joints (`neck`, `head`, `jaw`, `left_eye`, `right_eye`) and a closed **dark inner oral cavity shell** behind `M_GumsTongue` so an open mouth always has realistic throat depth shadow.
  3. Create `src/renderers/ict/model.py` loader and unit tests (`tests/test_ict_phase1_model.py`) verifying vertex counts, zero NaNs, native `jawOpen` maxilla-vs-mandible coherence, and load latency (`< 250 ms`).
- **Exit Gate:** Neutral `ICT-FaceKit` bust loads cleanly in Three.js with native `jawOpen` and `mouthSmile` showing zero stretched triangles or lip clipping.

---

### Phase 2 — Natural Human Demographics & Age Proportions (Infant → Elderly)
- **Goal:** Ensure every age bracket and sex looks unmistakably, naturally human—eliminating the uncanny/androgynous base-face issues reported in earlier demos.
- **Work Items:**
  1. Analyze the 100 real Light-Stage `identity000–099` modes (automated geometric metrics: jaw width/taper, supraorbital prominence, cheekbone breadth, nasal bridge height, lip fullness, facial length) to curate clean, attractive, realistic archetype basis vectors for:
     - **Sex:** Female (teen, young adult, middle-aged, elderly) & Male (teen, young adult, middle-aged, elderly).
     - **Ethnic facial feature variation** aligned with clinical prompts (Southeast/East Asian, Caucasian, African, Hispanic/South Asian structural softness without stereotyping).
     - **BMI / Soft-Tissue Fullness:** Underweight / hollow buccal cheeks ↔ healthy ↔ fullness/submental softness.
  2. Author clean **pediatric craniofacial proportion morphs** (`src/renderers/ict/sculpt.py`) for **Infant (0–2 yrs)** and **Child (3–11 yrs)** (neurocranium-to-face ratio, soft round buccal fat pads, shorter upturned nasal bridge, softer brow ridge, slightly larger apparent iris-to-sclera proportion) and geriatric volume descent for **Elderly (65+ yrs)**.
  3. Build `scripts/render_ict_archetypes.py` to generate a 9-archetype contact sheet (`infant`, `child`, `teen_female`, `teen_male`, `adult_female`, `adult_male`, `middle_female`, `elderly_female`, `elderly_male`) for visual review before moving to Phase 3.
- **Exit Gate:** Visual approval of the 9 demographic archetypes—specifically verifying the teenage girl, adult female, adult male, child, and elderly bases look clearly human and age-accurate.

---

### Phase 3 — Game-Grade 2K Skin PBR & Real-Time Subsurface Scattering (SSS)
- **Goal:** Replace lumpy procedural "orange-peel" skin with silky-smooth youth skin, anatomically accurate vascular color zones, and real-time dermal light scatter like AAA game characters.
- **Work Items:**
  1. Create an automated headless Blender 5.3 bake script (`scripts/blender/bake_ict_skin_assets.py`) that:
     - Projects delighted **2K CC0 MakeHuman human skin textures** (young / middle-aged / old) onto `M_Face`'s dedicated `[0..1]` 2K UV tile and seamless `M_BackHead` tile, extracting **pure neutral chromophore maps** (subtle rosy cheeks/nose/ears, warm forehead, cooler thin periorbital skin, natural lip vermilion gradient) without baking in fixed skin tones.
     - Bakes crisp high-resolution **2K Ambient Occlusion (`ao.png`)** and **curvature/thickness maps** (thin translucent zones at ears, nostrils, eyelids, and lips for SSS).
     - Generates clean 2K **age-stratified micro-pore and expression-wrinkle normal maps** (forehead, crow's feet, nasolabial, glabellar, tear trough).
  2. Build `src/renderers/ict/skin_pbr.py` (2K `M_Face` + 1K `M_BackHead` compositor):
     - Exact **CIELAB Monk 1–10 calibration** (keeping texture $\Delta E_{00} < 0.25$ and rendered cheek $\Delta E_{00} < 3.0$).
     - **Strict age-gating on surface bump:** Infant/Child/Teen normal strength stays ultra-smooth (`0.04–0.12`, zero coarse orange-peel lumps); Adult (`0.20–0.30`); Middle-Aged/Elderly progressively activate fine pores + anatomical wrinkle layers.
     - **Dual-zone skin roughness:** Soft natural oil sheen on T-zone (nose tip, forehead, cheekbones, lip highlight) vs. matte velour cheeks.
  3. Upgrade `src/web/anatomica_viewer.js` skin material with a lightweight **`onBeforeCompile` Pre-Integrated Skin Subsurface Scattering (SSS) shader hook** (red-channel diffuse N·L wrap tinted by curvature/thickness + dual-lobe specular) plus refined 3-point portrait key/fill/rim light balance (keeping backdrop untouched) — verified at **60 FPS on Intel UHD 630**.
- **Exit Gate:** Smooth, luminous teenage skin with zero wrinkly bump artifacts; Monk 1–10 $\Delta E_{00}$ passes automated calibration checks; 60 FPS confirmed.

---

### Phase 4 — Alive Game Eyes, Fuller Brows, Smoothed Strand Hair & Bust
- **Goal:** Eliminate the "startled doll" gaze and jagged low-poly hair so the bust reads as a polished, cohesive 3D game character.
- **Work Items:**
  1. **Game-Grade Ocular Stack (`M_Sclera`, `M_Iris`, `M_EyeOcclusion`, `M_EyeBlend`, `M_EyeLashes`, `M_LacrimalFluid`):**
     - Warm off-white vascular sclera texture (subtle peripheral capillary tint + darkening toward outer corners, not flat glowing white).
     - Deep radial iris fiber texture with dark limbal ring, collarette detail, subtle opposite-side caustic highlight, and clearcoat cornea reflection + active `PupilDilate_L/R` support.
     - Tune native **`M_EyeOcclusion`** to cast a soft upper-eyelid shadow gradient over the top ~30% of the eyeball (instant realism boost!).
     - Tune native **`M_EyeBlend`** as a soft pink wet transition at the medial tear caruncle.
     - Rich dark upper lashline tightline on `M_Face` UV + alpha-feathered multi-layered native **`M_EyeLashes`** (dense upper curve + delicate lower lashes).
  2. **Fuller, Anatomically Placed Eyebrows:**
     - Fit fuller, lower-set CC0 eyebrow cards from `assets/third_party/makehuman_cc0/eyebrows01/` (distinct natural female, fuller male, soft child, and sparser graying elderly variants) hugging the supraorbital rim, paired with a soft feathered **brow-bed shadow** in the `M_Face` UV albedo so brows blend naturally into skin.
  3. **Natural Teeth & Inner Mouth:**
     - Replace chrome-like tooth reflection with warm ivory enamel gradient (slightly darker/pinker near gums, translucent incisal edge), darkened inner oral cavity AO, and moist satin `M_GumsTongue` mucosa.
  4. **Smoothed Strand-Textured Hair (Headless Blender 5.3 Pipeline):**
     - Create `scripts/blender/smooth_strand_hair.py` to automatically subdivide (Catmull-Clark + Laplacian fairing), refit, and relax CC0 MakeHuman strand-textured hair styles (`long`, `bob/medium`, `short`, `curly/textured`, `receding/thinning`, `infant wispy`) onto `ICT-FaceKit`'s cranium—completely eliminating low-poly roof-peaks while keeping crisp layered strand textures, alpha-feathered tips, and an anisotropic-like soft hair sheen shader in Three.js.
     - Paint a **soft feathered hairline + baby-hair scalp transition** into `M_Face`/`M_BackHead` UV albedo matched to hair color so the forehead-to-hairline border looks seamless.
  5. **Fitted Clinical Shirt Bust:**
     - Fit the CC0 Poly Haven `cotton_jersey` clinical t-shirt / patient gown bust cleanly to `ICT-FaceKit`'s clavicles and shoulders.
- **Exit Gate:** Side-by-side check confirms natural rested gaze, realistic lower brows, zero hairline gaps, zero crown polygon peaks, and clean oral interior.

---

### Phase 5 — Port All Clinical Signs & Realistic Wet Secretions
- **Goal:** Map all 11 standardized signs + 5 open-ended `custom_cues` onto `ICT-FaceKit` with clinical accuracy and replace floating "nose-ring" beads with believable wet rendering.
- **Work Items:**
  1. Port all **11 standardized signs** (`config/signs.json`) onto `ICT-FaceKit` (`src/renderers/ict/signs_geometry.py` + `skin_pbr.py`):
     - **Chromatic / UV signs:** `jaundice` (scleral icterus + dermal yellowing), `pallor`, `cyanosis` (perioral/lip mucosa), `flushing` (malar/cheek erythema), `diaphoresis` (forehead/T-zone glistening sweat roughness + subtle micro-beads).
     - **Structural / Native FACS signs:** `ptosis` (native unilateral/bilateral `eyeBlink_L/R` partial upper-lid droop), `facial_droop` (asymmetric lower-face/commissure relaxation + unilateral CN VII smile/brow attenuation), `periorbital_edema` (localized lower/upper orbital puffiness), `glassy_eyes` (enhanced cornea/lacrimal specular wetness + mild conjunctival sheen).
     - **Upgraded Wet Secretions (`epiphora` & `rhinorrhea`):**
       - Remove symmetric floating spheres under the septum.
       - Drive `epiphora` via amplified glistening **`M_LacrimalFluid`** pooled lower-lid tear meniscus + wet lower-lid margin roughness (`0.04`) + subtle **asymmetric, skin-conforming tear rivulet trail** (normal/roughness track + flat meniscus mesh only at moderate/severe).
       - Drive `rhinorrhea` via a **high-gloss wet specular sheen** inside the nostril sill and down the philtrum groove + subtle asymmetric clear mucosal meniscus clinging to the nostril rim.
  2. Port all **5 open-ended `custom_cues` categories** (`swelling`, `scar`, `bleeding`, `bruise`, `rash`) with full L/R laterality and facial region targeting (`+X` = patient left, `-X` = patient right), preserving explicit logging of unsupported `"other"` cues.
- **Exit Gate:** Re-testing `"teenage girl teary eyes runny nose"` plus unilateral CN VII palsy, jaundice, cyanosis, and custom bruises/scars shows unambiguous clinical readability without floating artifacts.

---

### Phase 6 — Native FACS Exam Expressions, Runtime Cutover & Automated Verification Gate
- **Goal:** Wire native `ICT-FaceKit` FACS expressions into the live 60 FPS exam bar, switch active Arm 2 runtime cleanly to v3, and pass the full automated verification suite.
- **Work Items:**
  1. Build `src/renderers/ict/expressions.py` & `src/renderers/ict/export.py` exporting compact `.glb` morph targets driven by **native `ICT-FaceKit` FACS shapes**:
     - `smile_left` / `smile_right`: `mouthSmile_L/R` + subtle `cheekSquint_L/R` (*Duchenne* eye crinkle) + `mouthDimple_L/R` — lips glide naturally over upper teeth with zero clipping.
     - `brow_left` / `brow_right`: `browInnerUp_L/R` + `browOuterUp_L/R` with forehead wrinkle normal blending.
     - `jaw_open`: Native `jawOpen` (skin, lower teeth, gums, and tongue move cleanly as one unit over the dark oral cavity).
     - `blink_left` / `blink_right`: Native `eyeBlink_L/R` (eyelids, lashes, eye occlusion, and lacrimal fluid close seamlessly together).
     - `gaze_left/right/up/down`: Native `eyeLook*` + eyeball/cornea joint rotation for `Follow penlight`.
     - `severity_mild` / `severity_severe`: Live clinical intensity interpolation.
     - **Bonus clinical targets baked in:** `pupil_dilate_left` / `pupil_dilate_right` (`PupilDilate_L/R`) ready for neurological/drug-reaction exams.
  2. Wire `src/renderers/parametric.py` (clean v3 runtime cutover) and update `scripts/validate_3d_gate.py` + `pytest tests/` to verify:
     - Zero vertex drift across PBR/monk sweeps (`0.0 mm`).
     - `pygltflib` + `trimesh(process=False)` round-trip integrity.
     - Deterministic L/R unilateral asymmetry (`facial_droop`, `ptosis`, `custom_cues`).
     - CIELAB Monk 1–10 rendered accuracy (`mean ΔE00 < 3.5`).
     - Perceptual IQA (`topiq_nr-face`) improvement over both `v1-preoral` (`0.6808`) and `v2-final` (`0.7479`).
     - Interactive `60 FPS` and warm Playwright PNG capture `< 1.0 s`.
  3. Manual browser QA session across diverse demographics and clinical prompts before tagging `v3-final`.

---

## 5. Future Roadmap (Phase 7 — Post-Realism Nursing Informatics Reactions)

Once Phases 1–6 achieve faculty-ready realism, the `ICT-FaceKit` FACS morphs + neck/head/jaw/eye rig unlocked by Plan 2 directly enable interactive **Nursing Informatics clinical simulation events** (e.g., triggered by Chansey HIS when a student administers an incorrect drug or dosage):

| Clinical Reaction Event | Native `ICT-FaceKit` Morphs + Joint Timeline (60 FPS in Three.js) |
|---|---|
| **Normal / Labored Breathing (Dyspnea / Tachypnea)** | Rhythmic clavicle/chest shirt rise + subtle `noseSneer_L/R` (nostril flare) + rhythmic `jawOpen`/`mouthFunnel` gasping scaled by respiratory rate. |
| **Coughing Episode** | Sharp anticipatory inhale (`jawOpen`, slight head tilt back) → explosive neck/head forward pitch impulse + `eyeSquint_L/R` + `browDown_L/R` + `cheekPuff` → forceful open-mouth expulsion (`jawOpen` + `mouthStretch`). |
| **Seizure / Violent Adverse Drug Reaction** | Clonic high-frequency head/neck/shoulder tremor + tonic jaw clench (`mouthPress` + `jawLeft/Right` trismus) + upward tonic ocular roll (`eyeLookUp_L/R`) + bilateral `PupilDilate_L/R` + asymmetric facial spasms + progressive diaphoresis sheen & cyanosis/pallor shift. |

---

## 6. Acceptance Checklist Before Moving to Faculty Evaluation

- [x] **Phase 1:** MIT `ICT-FaceKit` assets fetched, SHA-256 logged in `assets/LICENSES.md`, `ict_model.npz` compiled and verified.
- [x] **Phase 2:** 9 demographic archetypes (`infant` → `elderly`, male & female) visually approved as natural, realistic humans.
- [x] **Phase 3:** Smooth youth skin (no lumpy pores on teen/child/infant), Monk 1–10 $\Delta E_{00}$ calibrated, real-time Skin SSS running at 60 FPS.
- [x] **Phase 4:** Realistic shaded eyes (`M_EyeOcclusion` + `M_EyeBlend`), fuller lower brows, natural oral cavity, and smoothed strand-textured hair with soft hairline transition.
- [x] **Phase 5:** All 11 signs + 5 `custom_cues` verified; natural wet `epiphora`/`rhinorrhea` without floating nose-ring beads.
- [x] **Phase 6 (Engineering & Automated Gate):** Native 15-target FACS morphs (`SMILE`, `OPEN JAW`, `RAISE BROWS`, `BLINK`, `FOLLOW PENLIGHT`, `MILD↔SEVERE`, `PupilDilate_L/R`) wired; runtime cut over to v3 (`ICT-FaceKit`); `97/97` `pytest` tests + Dual 3D Gate passed (`topiq_nr-face` `0.7630` > v2 `0.7479`); ready for manual browser QA before tagging `v3-final`.
- [ ] **Post-Approval Only:** Run 28-case benchmark (`scripts/run_benchmark.py`), generate blinded faculty packets (`scripts/build_eval_packets.py`), build Phase 7 Nursing Informatics reaction animations, integrate with Chansey HIS, and update thesis chapters.

---

## 7. Recommended Model, Thinking Level & Quota Pacing Guide

To preserve your Antigravity 5-hour and weekly quota while keeping visual and engineering quality high, **start a fresh conversation for each phase** (prompting: *"Read `plan2.md` and execute Phase X only"*). Starting fresh prevents re-sending massive conversation history on every turn.

> **Thinking Level Note:** **Gemini 4 Neon** and **Gemini 4 Hydrogen** support `Low`, `Medium`, `High`, and `Extra`. **Gemini 4 Carbon** supports `Low`, `Medium`, and `High`. Because all three share your Gemini quota based on total reasoning + tool work, avoid leaving **Neon (`Extra`)** enabled for routine downloads, refactors, or test runs.

### Model & Intensity Mapping by Phase

| Phase | Core Workload | Recommended Model & Level | Budget / Alternate Option | Why This Tier Fits |
|---|---|---|---|---|
| **Phase 1** — Asset Fetch & `.npz` Compiler | GitHub downloads, SHA-256 logging, `.obj` parsing, `.npz` pack, unit tests | **Gemini 4 Carbon (`Medium`)** | **Gemini 4 Hydrogen (`High`)** *(lowest quota cost)* | Mostly deterministic scripting and file I/O; only the UV-seam index firewall (`process=False`) and oral cavity cap need careful math. |
| **Phase 2** — Demographics & 9 Archetypes | Analyzing 100 Light-Stage scans, female/male/ethnic blends, infant/child allometry, visual inspection | **Gemini 4 Neon (`High`)** | **Gemini 4 Carbon (`High`)** *(switch to Neon only when tuning the visual contact sheet)* | Needs strong spatial/anatomical judgment so teen, female, male, child, and elderly bases look unmistakably human. |
| **Phase 3** — 2K Skin PBR & Real-Time SSS | Headless Blender 5.3 UV baking, CIELAB Monk 1–10 lock, custom WebGL2 `onBeforeCompile` GLSL Skin SSS shader | **Gemini 4 Neon (`High`)** | **Orchestrator** (`Neon High` planner + `Hydrogen High` executor) | **Highest complexity phase.** Best place to spend Neon quota so cross-topology baking and custom GLSL shaders compile cleanly on Intel UHD 630. |
| **Phase 4** — Eyes, Brows, Strand Hair & Bust | `M_EyeOcclusion`/`M_EyeBlend`, fuller brows, Blender hair subdivision (`smooth_strand_hair.py`), hairline fade | **Gemini 4 Carbon (`High`)** | **Orchestrator** (`Carbon High` + `Hydrogen High`), drop to **Carbon (`Medium`)** for tweaks | Multi-file Blender + Three.js material tuning; Carbon handles visual asset integration accurately at lower quota burn than Neon. |
| **Phase 5** — 11 Clinical Signs & Wetness | Porting proven Plan 1 clinical sign logic + `custom_cues` onto `ICT-FaceKit`, specular wetness trails | **Gemini 4 Carbon (`Medium`)** | **Orchestrator** (`Carbon Medium` + `Hydrogen High`) | Algorithms and clinical L/R laterality rules are already proven in `src/renderers/flame/`; mainly careful porting + wet-map tuning. |
| **Phase 6** — FACS Morphs, Cutover & Gate | Wiring native FACS glTF morphs (`pygltflib`), runtime cutover, running `pytest` & Dual 3D Gate | **Gemini 4 Carbon (`Medium`)** → **Gemini 4 Hydrogen (`High`)** for test fixes | **Gemini 4 Hydrogen (`High`)** throughout once morph wiring is done | Native `ICT-FaceKit` FACS deltas are much simpler than FLAME PCA hacks; save quota by dropping to Hydrogen for test/validation loops. |
| **Phase 7** *(Future)* — Nursing Reactions | Procedural Three.js animation timelines (breathing, coughing, seizure/adverse drug reaction) | **Gemini 4 Carbon (`Medium`)** | **Gemini 4 Hydrogen (`High`)** | Purely driving already-exported FACS morph weights and neck/head joint curves at 60 FPS. |

### Practical Quota Pacing (No Extra Spend Needed)
- **You likely do not need to pay extra** since there is no rush:
  1. **Today (within current 5-hour / 43% weekly):** Run **Phase 1** in a fresh chat on **Hydrogen (`High`)** or **Carbon (`Medium`)** — low quota footprint.
  2. **After 5-hour reset (still before weekly reset):** Optionally run **Phase 2** on **Carbon (`High`)** or **Neon (`High`)** and visually inspect the 9-archetype contact sheet.
  3. **After the 2-day weekly reset (fresh 100% quota):** Tackle **Phase 3 (`Neon High`)** first while your weekly bar is full, then pace **Phases 4–6** (`Carbon` + `Hydrogen`) cleanly across separate sessions.
- **If you ever choose to push through without waiting:** On paid Google AI Pro / Ultra personal accounts, you can optionally purchase Google One AI credits (`https://one.google.com/ai/credits`) and toggle **Settings > Models > Enable AI credit overages** (Antigravity always spends your included baseline quota first and automatically switches back once it refreshes).

