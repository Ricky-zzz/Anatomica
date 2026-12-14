# Chapter 3

## Methodology

This study combines a comparative experimental research design with developmental software engineering to test two patient-face rendering modalities: diffusion-based image generation (Arm 1) and parametric three-dimensional head rendering (Arm 2). Both arms execute inside **Anatomica**, a modular Python comparative engine and FastAPI Web Studio architected for integration into Chansey, an educational hospital information system (HIS). The pipeline never changes between arms. Every scenario passes through the exact same clinical text parser, disease-to-sign expander, Pydantic `TraitSchema`, and Vision-Language Model (VLM) checklist verifier, isolating rendering modality as the sole independent variable driving differences in trait fidelity, clinical plausibility, skin-tone concordance, latency, and token cost.

Software development follows the Rapid Application Development (RAD) model. Visual suitability in nursing education cannot be settled from code alone; it has to hold up against what clinical instructors look for during bedside simulation. Short RAD cycles allow the team to generate paired outputs across both arms, demonstrate both 2D portraits and rotatable 3D heads to nursing faculty stakeholders, and tune sign prompt phrasing, Monk skin-tone mappings, vertex tint weights, and facial deformation curves ahead of the formal evaluation run.

---

### Software Development Life Cycle (SDLC) Model

Development proceeds across four RAD stages: Requirements Planning and Quick Design, Iterative Prototype Cycles (Build, Demonstrate, Refine), Testing and Comparative Evaluation, and Chansey HIS Integration.

```mermaid
flowchart LR
    A[1. Requirements & Quick Design] --> B((Prototype Cycles))
    subgraph B [Iterative Prototyping]
        direction TB
        B1[Build Anatomica Studio, Renderers & FLAME] --> B2[Demonstrate to Nursing Faculty]
        B2 --> B3[Refine Sign Catalog, Tints & Edit Loops]
        B3 --> B1
    end
    B --> C[3. Testing & Comparative Evaluation]
    C --> D[4. Chansey HIS Integration]
```

**[Figure 3.1: Rapid Application Development (RAD) Model]**

#### 1. Requirements Planning and Quick Design
Work started by pinning down clinical and hardware constraints with nursing faculty stakeholders. Faculty needed a visual patient portrait tied directly to written scenarios without using real patient photos and without needing a local GPU. From those constraints, the team defined the Pydantic `TraitSchema`, the 10-point Monk Skin Tone Scale (`monk_1`–`monk_10`), and the versioned 11-sign catalog (`config/signs.json`).

#### 2. Prototype Cycles (Build, Demonstrate, Refine)
Each prototype cycle moved through three fast steps:
- **Build**: Implement **Anatomica** (`main.py` CLI and `web_app.py` FastAPI Web Studio), including `ParserAgent`, `ExpanderAgent`, `DiffusionRenderer` (Arm 1 with VLM-guided `image_edit` retry loop), `ParametricRenderer` (Arm 2 with native `flame2023_Open.pkl` + `FLAME_masks.pkl` CPU rendering, age-gated demographic sculpting, smooth CPU Blinn-Phong fallback, deterministic parameter nudging, and `.glb` export), `VerifierAgent`, Three.js 3D previewing, and JSON/CSV telemetry logging.
- **Demonstrate**: Run representative clinical prompts (such as right facial droop with epiphora, left ptosis with jaundice, or high fever) side by side in Anatomica Web Studio via live Server-Sent Events (SSE) and present the 2D PNGs, interactive 3D meshes, and VLM audit traces to nursing faculty.
- **Refine**: Tune grounded phrasing in `config/signs.json`, viewer-perspective spatial disambiguation, Monk-safe complexion descriptors (preventing literal `"monk"` attire hallucinations), severity intensities (`0.35`, `0.65`, `0.95`), post-scale craniofacial demographic sculpts (neoteny, sexual dimorphism, and geriatric folds), frontal hair silhouettes, vertex-color blending, and eyelid/mouth deformation profiles based on observed failures and faculty input.

#### 3. Testing and Comparative Evaluation Phase
Testing covers two layers: automated `pytest` verification (schema integrity, prompt compilation, provider adapters, FLAME `.glb`/PNG rendering, and run-store persistence) followed by the formal 24-to-30-scenario comparative experiment graded blindly by Nursing Department faculty.

#### 4. Chansey HIS Integration Phase
Following comparative evaluation, Anatomica's FastAPI service boundary (`web_app.py` / `GenerationPipeline`) connects via REST HTTP/JSON to the Laravel-based Chansey HIS Faculty Scenario Builder so instructors can trigger patient face previews, confirm disease-expanded signs, and gate publication to student ward charts.

---

### System Development Tools

Anatomica keeps the Python generative engine decoupled from the Laravel HIS host so swapping LLM, diffusion, or VLM providers requires only configuration changes.

#### Programming Languages, Frameworks, and Providers
- **Python 3.10+ & FastAPI / Uvicorn**: Powers the core comparative pipeline (`GenerationPipeline`), SSE streaming studio (`web_app.py`), Rich interactive CLI (`main.py`), Pydantic 2.7+ `TraitSchema` validation, `httpx` cloud API clients, and `pytest` verification.
- **OpenCode Inference & Google Gemini API (Text LLM & Multimodal VLM)**: `ParserAgent`, `ExpanderAgent`, and `VerifierAgent` default to OpenCode Inference (`glm-5.3-flash`, with selectable OpenAI chat-completions and Google `generateContent` endpoints including DeepSeek, Gemini, Kimi, MiniMax, and Mistral models) and support Google AI Studio (`gemini-2.5-flash`) as an optional fallback.
- **Cloud Image APIs (Arm 1 — Diffusion Image Renderer)**: Supports interchangeable zero-GPU cloud rendering via **OpenCode Inference** (`gemini-nano-banana-2.1`, `grok-imagine-image-2.0`), **NVIDIA NIM** (`black-forest-labs/flux-3-image-klein`), and **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-2-klein-9b`, `flux-2-dev`, `lucid-origin`, `flux-1-schnell`).
- **FLAME 2023 Open + Trimesh / PyRender / NumPy Smooth Rasterizer (Arm 2 — Parametric 3D Renderer)**: Runs `flame2023_Open.pkl` and `FLAME_masks.pkl` (CC-BY-4.0) on CPU using NumPy, `trimesh`, `pyrender`, and `PyOpenGL==3.1.0` (with a built-in pure-NumPy smooth vertex-normal Blinn-Phong Z-buffer rasterizer fallback for headless CPU environments) to export interactive `.glb` head meshes and offscreen 512×512 PNG renders.
- **Anatomica Web Studio Frontend (`src/web/index.html`)**: Uses HTML5, Tailwind CSS, **Three.js** (`GLTFLoader` + `OrbitControls`) for interactive 3D inspection, and **Chart.js** for real-time Insights telemetry charts.
- **PHP 8.2+ / Laravel 12 (Target Chansey HIS Host)**: Integrates with Anatomica over HTTP JSON for faculty approval workflows and student bedside ward views.

#### Integrated Development Environment (IDE)
Visual Studio Code served as the main workspace for Python virtual environment isolation, Git version control, automated test execution, and web studio debugging.

#### Data Persistence and Telemetry Store
During experimentation, Anatomica stores per-arm outputs and audit JSONs in `results/arm1/` and `results/arm2/` (including intermediate edit attempts and `.glb` meshes), unified paired comparison records in `results/runs/`, and human-readable trace logs in `results/logs/`, with one-click CSV and JSON export (`/api/export`). In the target Chansey HIS deployment, **PostgreSQL** (with **SQLite** for local testing) persists scenario records, trait schemas, approved face assets, and faculty ratings.

---

### Experimental Stimuli and Evaluation Dataset

To compare Arm 1 and Arm 2 without bias toward one diagnosis, the study evaluates a pre-registered dataset of 24 to 30 clinical scenario descriptions authored prior to the formal experiment.

Every stimulus maps onto the **11 standardized clinical signs** defined in `config/signs.json` (version 1.1.0), grouped into four categories:
1. **Color Signs (4)**: `jaundice` (sclera, skin, mucosa), `pallor` (lips, skin, conjunctiva), `cyanosis` (lips, perioral, skin), and `flushing` (cheeks, forehead, neck).
2. **Structural Symmetric Signs (3)**: `periorbital_edema` (periorbital, eyelids), `diaphoresis` (forehead, face), and `glassy_eyes` (eyes).
3. **Structural Asymmetric Signs (2)**: Unilateral or bilateral `ptosis` (eyelid) and `facial_droop` (mouth, cheek, nasolabial fold).
4. **Secretions (2)**: `rhinorrhea` (nose, philtrum) and `epiphora` (eyes, cheeks, supporting unilateral laterality).

Stimuli are balanced across biological sex presentations (`female`, `male`), the five pediatric-to-geriatric age cohorts (`infant`, `child`, `adolescent`, `adult`, `geriatric`, with optional continuous `age_years` extraction), and the **10-point Monk Skin Tone Scale (`monk_1` through `monk_10`)**. The dataset includes both explicit trait descriptions (e.g., *"adult female with right facial droop and epiphora on the right eye, monk_4"*) and disease-only inputs (e.g., *"adult male presenting with high fever, monk_6"*) to exercise `ExpanderAgent`.

```
+-------------------------------------------------------------------------+
|                  [Figure 3.2: Experimental Stimulus Grid]               |
|                                                                         |
|  [Arm 1: Diffusion PNG]                 [Arm 2: Parametric 3D Head]     |
|  - Grounded signs.json + viewer hints   - FLAME 2023 Open CPU geometry  |
|  - Monk-safe visual descriptors         - Deterministic RGB albedo      |
|  - VLM-guided edit/retry loop           - Region tints & 3D secretions  |
+-------------------------------------------------------------------------+
```

**[Figure 3.2: Experimental Stimulus Comparison Across Rendering Modalities]**

A clinical educator establishes a ground-truth checklist for each scenario specifying expected sign IDs, anatomical regions, laterality (`left`, `right`, `bilateral`), and severity (`mild`, `moderate`, `severe`).

---

### Algorithms and Modalities Applied

Both arms receive the exact same validated `TraitSchema` object (and shared LLM parsing/expansion trace) and emit a standardized 512×512 PNG for side-by-side comparison and VLM auditing.

```
+-------------------------------------------------------------------------+
|                 [Figure 3.3: Comparative Modality Overview]             |
|                                                                         |
|  TraitSchema -> signs.json Compiler -> Cloud Diffusion (+ Edit Loop)    |
|  TraitSchema -> FLAME Shape/Tint/Deform Map -> CPU Render (PNG + GLB)   |
+-------------------------------------------------------------------------+
```

**[Figure 3.3: Comparison of Arm 1 and Arm 2 Rendering Pipelines]**

#### Arm 1: Diffusion-Based Image Generation (Cloud APIs & VLM Edit Loop)
`DiffusionRenderer` (`src/renderers/diffusion.py`) compiles each `TraitSchema` deterministically into a clinical portrait photography prompt. Grounded visual clauses come directly from `config/signs.json`. For asymmetric signs (`ptosis`, `facial_droop`, `epiphora`) carrying `left` or `right` laterality, `_describe_sign()` converts anatomical patient laterality into viewer-perspective spatial anchors (specifying, for example, *"on the viewer's right side of the photograph"* when the patient's left side is affected, while explicitly keeping the opposite side normal). To counter light-skin bias (Joerg et al., 2025; O'Malley et al., 2024) without triggering clothing hallucinations from the literal word `"monk"`, `_skin_descriptor()` maps `monk_1`–`monk_10` to `MONK_SKIN_DESCRIPTORS` paired with Fitzpatrick scale references, reinforced by `DEFAULT_NEGATIVE_PROMPT` excluding doctor coats, stethoscopes, religious robes, and cartoon distortions.

The compiled prompt runs over HTTPS on the configured cloud image provider (OpenCode Inference, NVIDIA NIM, or Cloudflare Workers AI). Once rendered, `VerifierAgent` audits the PNG. If `missing_signs` are flagged or the VLM-evaluated Monk tier diverges from the expected tier by two or more levels (`_has_skin_tone_mismatch`), `GenerationPipeline` preserves the prior image (`*_attempt1.png`) and invokes a bounded correction cycle (`max_edit_loops`, default `1`). On edit-capable models (`gemini-nano-banana-2.1`, `grok-imagine-image-2.0`, `flux-2-*`, `flux-3-image-klein`), `compile_edit_prompt()` sends `input_image_0` with a targeted viewer-perspective edit instruction; on single-pass models, it retries with emphasized missing traits. Every intermediate attempt, prompt, latency, and VLM report is stored in `attempt_history`.

#### Arm 2: Parametric 3D Head Generation (FLAME 2023 Open)
`ParametricRenderer` (`src/renderers/parametric.py`) builds an explicit 3D head mesh on CPU using **FLAME 2023 Open** (`flame2023_Open.pkl`) and anatomical vertex region masks (`FLAME_masks.pkl`). FLAME models facial geometry as a linear combination of learned shape, pose, and expression bases (Li et al., 2017, as required for FLAME2023_Open model attribution):

$$M(\beta, \theta, \psi) = \bar{T} + B_s(\beta) + B_p(\theta) + B_e(\psi)$$

where $\bar{T}$ is the base template mesh, $B_s(\beta)$ encodes identity shape displacements, $B_p(\theta)$ represents pose corrective blendshapes, and $B_e(\psi)$ encodes expression displacements.

`map_schema_to_parameters()` and `_build_flame_head_scene()` translate every `TraitSchema` deterministically:
- **Demographics, Age-Gated Sculpting & Hair Silhouettes**: Because `flame2023_Open.pkl` ships a single neutral template (`v_template`) where principal component $PC_0$ is dominated by overall head scale, Arm 2 locks scale normalization to the neutral template height (`2.25 / ptp(v_template[:, 1])`), applies non-scale identity components (`betas[1], [2], [4], [7]`), and layers three continuous age-gated (`_resolve_age_years`, `_maturity_factor`, `_geriatric_factor`) post-scale anatomical sculpt passes:
  1. *Pediatric Neoteny (`_apply_neoteny_sculpt`)*: Expands the cranial vault dome, compresses lower-face vertical height, rounds buccal cheek pads, shortens the nasal tip, and scales the iris-to-sclera radius factor (`0.52` in `infant` down to `0.42` in `geriatric`).
  2. *Maturity-Gated Sexual Dimorphism (`_apply_dimorphic_sculpt`)*: Widens the mandibular gonial angle ($x \approx \pm 0.35$), projects the mental protuberance, bosses the supraorbital brow ridge, elevates the nasal dorsum, and broadens the neck cylinder in adult males, while sculpting fuller zygomatic cheeks, a narrower lower mandible, and fuller lip vermilion in adult females (producing an adult male-to-female jaw width delta of `0.1196` normalized units, or ~50 pixels at 512×512).
  3. *Geriatric Structural Aging (`_apply_geriatric_sculpt`)*: Carves nasolabial and marionette fold grooves paired with shadowed crease albedo, sags mandibular jowls, hollows sub-malar cheeks, indents infraorbital tear troughs and lateral Crow's feet, and etches transverse forehead and vertical glabellar furrows alongside lip thinning.
  4. *Frontal-Visible Hair & Brow Archetypes (`_build_flame_hair`)*: Constructs sex- and age-specific frontal silhouettes—female temple-framing side locks ($x \approx \pm 0.40$) and an elevated crown bun ($Y \approx 1.05$) visible above the frontal hairline, male squared temporal hairlines and proud pre-auricular sideburns, geriatric M-shaped temporal recession and crown thinning with silver-gray pigmentation, infant bare scalp with sparse light brows, and age-adapted eyebrow thickness and arch lift.
- **Skin Tone**: `monk_1`–`monk_10` map directly to calibrated RGB `base_albedo_rgb` values, with support for continuous step interpolation (`skin_tone_shift` in `parametric_overrides`).
- **Severity & Per-Sign Gains**: Grades map deterministically to intensity weights (`mild = 0.35`, `moderate = 0.65`, `severe = 0.95`), modulated by optional per-sign multipliers (`sign_gains` clamped to `[0.2, 2.5]`).
- **Color Signs**: Vertex-color blending inside anatomical masks sets `sclera_tint_yellow` and `skin_tint_yellow` (`jaundice`), lip/skin desaturation (`pallor`), perioral/lip bluish tint (`cyanosis`), and Gaussian cheek erythema (`flushing`) without spilling onto eyeballs or lips.
- **Structural & Secretion Signs**: `ptosis` drops upper-eyelid vertices inside the affected `eye_region`; `facial_droop` applies Gaussian downward displacement across the affected mouth corner, cheek, lower lid, and brow arch; `periorbital_edema` puffs periorbital vertices forward; `glassy_eyes` adds cool sclera sheen; `diaphoresis` places 2–4 sweat beads across forehead coordinates; `rhinorrhea` tints the nasal tip and places sub-nostril droplets; and `epiphora` moistens the lower lid margin and places unilateral or bilateral tear meniscus and cheek droplets.

The scene exports an interactive `.glb` mesh (rotatable via Three.js in Anatomica Web Studio) and renders a 512×512 frontal PNG under a 3-point clinical lighting rig (key, fill, and rim directional lights) via `pyrender.OffscreenRenderer` (**0 image-generation tokens**). When headless CPU environments lack an OpenGL context, Arm 2 automatically falls back to `_render_cpu_smooth()`, a pure-NumPy smooth vertex-normal Blinn-Phong Z-buffer rasterizer with barycentric vertex-color interpolation, preserving shaded 3D FLAME geometry without collapsing to 2D schematic wireframes. Furthermore, to maintain pipeline symmetry with Arm 1, if `VerifierAgent` flags a missed subtle sign or a Monk tier mismatch ($\ge 2$ steps) on the rendered 3D PNG, `GenerationPipeline` executes a bounded deterministic parameter-nudge retry (`_nudge_arm2_params` within `max_edit_loops`), multiplying missed sign gains by `1.45`, stepping `skin_tone_shift` by $\pm 0.75$ toward the target Monk level, and nudging `aging_boost` ($\times 1.15$) and `dimorphism_boost` ($\times 1.12$) before re-rendering on CPU and recording `attempt_history`.

---

### Methods of Evaluation

Evaluation combines automated pipeline telemetry with blinded nursing faculty scoring to answer all five research questions.

#### 1. Quantitative Trait Fidelity Metrics (RQ1)
Each rendered PNG is scored against its scenario ground-truth checklist using four outcomes:
- **True Positive (TP)**: A requested clinical trait is visibly present in the right region and laterality.
- **False Positive (FP) / Hallucination**: An unrequested abnormal sign, wrong-side deformation, or clinical artifact appears.
- **False Negative (FN)**: A requested sign is absent, obscured, or placed on the wrong anatomical side.
- **True Negative (TN)**: An unrequested catalog sign remains properly absent.

Standard fidelity metrics follow directly:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Trait recall rate, first-pass accuracy rate (before any Arm 1 edit retries), `fixes_before_render`, and hallucinated extra sign count measure trait fidelity across all four sign categories (`Color`, `Symmetric`, `Asymmetric`, `Disease-Only`).

#### 2. Skin-Tone Concordance (RQ3)
Skin-tone fidelity compares the target Monk Skin Tone level (`monk_1`–`monk_10`) against the observed skin tone in the rendered image, evaluated on exact-match accuracy and within-one-step tolerance (±1 Monk level) to detect demographic drift.

#### 3. Operational Performance Metrics (RQ4)
Anatomica records per-stage telemetry automatically into JSON audit trails (`results/arm1/`, `results/arm2/`, `results/runs/`), plain-text trace logs (`results/logs/`), and CSV exports (`/api/export`):
- **Latency (ms / s)**: Stage timings across parsing, expansion, prompt compilation or parameter mapping, rendering (including Arm 1 edit retries), and VLM verification.
- **Token & Schema Reliability**: Prompt, completion, and vision token totals plus `schema_first_try` JSON compliance rate.
- **Hardware Footprint**: Local CPU/RAM usage during FLAME 3D mesh generation versus remote cloud API execution.

#### 4. Faculty Rating of Clinical Plausibility and Teaching Usefulness (RQ2)
A panel of Nursing Department faculty reviews rendered outputs in blinded, randomized order, rating each image on a 5-point Likert scale across **Clinical Plausibility**, **Sign Fidelity**, and **Teaching Usefulness**. Table 3.1 defines the weighted mean interpretation intervals.

#### Table 3.1: Five-Point Likert Scale Interpretation for Clinical Plausibility and Teaching Usefulness

| Scale Value | Statistical Range | Qualitative Interpretation |
|---|---|---|
| 5 | 4.21 – 5.00 | Strongly Agree / Highly Plausible |
| 4 | 3.41 – 4.20 | Agree / Plausible |
| 3 | 2.61 – 3.40 | Neutral / Moderately Plausible |
| 2 | 1.81 – 2.60 | Disagree / Implausible |
| 1 | 1.00 – 1.80 | Strongly Disagree / Completely Implausible |

The weighted mean is calculated as:

$$\bar{x} = \frac{\sum (f \times x)}{N}$$

where $f$ is the response frequency per scale value, $x$ is the Likert score (1–5), and $N$ is the total number of ratings.

#### 5. Statistical Significance Testing (RQ3)
Paired inferential tests compare Arm 1 and Arm 2 on matched scenario pairs at $\alpha = 0.05$ ($\alpha = 0.01$ for high significance):
- **McNemar's Test**: Compares paired binary trait correctness across matched scenarios.
- **Wilcoxon Signed-Rank Test**: Compares paired ordinal faculty Likert ratings without assuming normality.
- **Paired-Samples t-Test** (or Wilcoxon fallback if skewed): Compares continuous latency and token metrics.
- **Cohen's Kappa ($\kappa$)**: Measures inter-rater agreement among nursing faculty and evaluates agreement between `VerifierAgent` and human clinical grading (Hayes et al., 2025).

The null hypothesis ($H_0$) posits no significant difference between Arm 1 and Arm 2 on trait fidelity, faculty plausibility, skin-tone concordance, or operational latency.

---

### System Architecture

Anatomica uses a three-tier modular architecture connecting the interactive Web Studio / CLI directly to the comparative pipeline and providing a REST boundary for Chansey HIS.

```mermaid
flowchart TD
    subgraph Presentation_Layer [Presentation Layer - Anatomica Studio & Chansey UI]
        UI1[Anatomica Web Studio - Tailwind, Chart.js, Three.js GLB]
        UI2[Anatomica Interactive CLI - main.py]
        UI3[Chansey HIS Faculty Builder & Ward View - Target Host]
    end

    subgraph Application_Layer [Application Layer - FastAPI & Fixed Pipeline]
        FastAPI[FastAPI Server - web_app.py SSE & REST API]
        Orchestrator[GenerationPipeline - orchestrator.py]
        Parser[ParserAgent - LLM Parse & Refine]
        Expander[ExpanderAgent - Disease Sign Expansion]
        DiffEngine[Arm 1: DiffusionRenderer + VLM Edit Loop]
        FlameEngine[Arm 2: ParametricRenderer - FLAME 2023 Open CPU]
        Verifier[VerifierAgent - Multimodal VLM Checklist]

        FastAPI <--> Orchestrator
        Orchestrator --> Parser
        Orchestrator --> Expander
        Orchestrator --> DiffEngine
        Orchestrator --> FlameEngine
        Orchestrator --> Verifier
    end

    subgraph Data_Layer [Data Layer - Persistence, Assets & Telemetry]
        Assets[(config/signs.json & assets/flame/flame2023_Open.pkl)]
        RunStore[(results/runs JSON, results/logs, CSV/JSON Export)]
        ArmStore[(results/arm1 & arm2 PNG, GLB, Audit JSON)]
        HisDB[(Chansey PostgreSQL / SQLite - Target DB)]
    end

    UI1 <-->|SSE / HTTP| FastAPI
    UI2 <--> Orchestrator
    UI3 <-->|REST HTTP / JSON| FastAPI
    Application_Layer <--> Data_Layer
```

**[Figure 3.4: Three-Tier System Architecture of Anatomica and Chansey HIS]**

#### 1. Presentation Layer
`src/web/index.html` provides the Anatomica Web Studio workspace: side-by-side Arm 1 (2D PNG with attempt history) and Arm 2 (interactive Three.js `.glb` 3D viewer with camera view resets and frontal PNG fallback), live SSE step progress, conversational follow-up refinement, a Generated Patient Library, and Chart.js Insights analytics. `main.py` provides a lightweight Rich CLI for terminal demonstrations, while Chansey HIS Blade views provide the target clinical approval and bedside ward display.

#### 2. Application Layer
`web_app.py` exposes SSE endpoints (`/api/runs/stream`, `/api/runs/{run_id}/refine/stream`), run management (`/api/runs`), analytics (`/api/insights`), and dataset export (`/api/export`). Underneath, `GenerationPipeline` (`src/pipeline/orchestrator.py`) holds `ParserAgent`, `ExpanderAgent`, and `VerifierAgent` constant while dispatching `TraitSchema` to `DiffusionRenderer` and `ParametricRenderer`.

#### 3. Data Layer
`config/signs.json` and `assets/flame/` (`flame2023_Open.pkl` and `FLAME_masks.pkl`) supply grounded catalog definitions and 3D model weights. `run_store.py` and `audit.py` persist paired PNGs, `.glb` meshes, per-arm audit JSONs, unified comparison records, and trace logs, with PostgreSQL handling scenario persistence inside Chansey HIS.

---

### Data Flow Diagram (DFD)

#### Level 0 Data Flow Diagram (Context DFD)

```mermaid
flowchart TD
    Faculty[Nursing Faculty / Researcher]
    Student[Nursing Student - Chansey Target]
    System((1.0 Anatomica Studio & Patient FaceGen Pipeline))

    Faculty -->|Patient Description, Diagnosis, or Follow-Up Edit| System
    Faculty -->|Sign Confirmation & Approval Decision| System
    System -->|Arm 1 PNG, Arm 2 3D GLB/PNG, VLM Audit & CSV/JSON Telemetry| Faculty

    System -->|Approved Patient Face on Bedside Chart| Student
    Student -->|Clinical Assessment Observations| System
```

**[Figure 3.5: Level 0 Context Data Flow Diagram]**

#### Level 1 Data Flow Diagram (Fixed Comparative Pipeline)

```mermaid
flowchart TD
    Input[Patient Description or Follow-Up Edit] --> P1[1.0 Parse or Refine - ParserAgent]
    P1 -->|TraitSchema JSON| C{Explicit Signs Found?}
    C -->|No - Disease Only| P2[2.0 Propose Visible Signs - ExpanderAgent]
    P2 --> Confirm[Instructor Confirmation]
    Confirm --> Schema[Validated TraitSchema]
    C -->|Yes| Schema

    Schema -->|Arm 1| P3A[3.1 Ground signs.json + Monk Descriptors & Cloud Render]
    P3A --> V1[4.1 VLM Verify]
    V1 -->|Missing Sign / Skin Drift| Edit[Targeted image_edit Retry]
    Edit --> P3A

    Schema -->|Arm 2| P3B[3.2 Map Albedo/Sculpts/Tints/Deforms & FLAME CPU Render]
    P3B --> V2[4.2 VLM Verify]
    V2 -->|Missing Sign / Skin Drift| Nudge[Deterministic Parameter Nudge Retry]
    Nudge --> P3B

    V1 -->|Final PNG + Attempt History| Store[(5.0 Audit JSON, Trace Log & Run Store)]
    V2 -->|512x512 PNG + 3D GLB + Attempt History| Store
    Store --> Review[Faculty Review & Chansey Approval Gate]
```

**[Figure 3.6: Level 1 Data Flow Diagram of the Fixed Comparative Pipeline]**

---

### Entity-Relationship Diagram (ERD)

Figure 3.7 defines the relational database schema linking Chansey HIS scenario records with Anatomica run outputs and blinded faculty ratings.

```mermaid
erDiagram
    SCENARIO ||--o{ SCENARIO_FACE_ASSET : owns
    SCENARIO ||--|| TRAIT_SCHEMA : defines
    SCENARIO_FACE_ASSET ||--o{ VLM_AUDIT_LOG : generates
    SCENARIO_FACE_ASSET ||--o{ FACULTY_EVALUATION : receives

    SCENARIO {
        int id PK
        string title
        text patient_description
        string chief_complaint
        boolean is_simulation
    }

    TRAIT_SCHEMA {
        int id PK
        int scenario_id FK
        string sex
        string age_group
        float age_years
        string skin_tone
        json signs_array
        json parametric_overrides
        string source_type
    }

    SCENARIO_FACE_ASSET {
        int id PK
        int scenario_id FK
        string run_id
        string arm_modality
        string provider_model
        string image_path
        string glb_path
        float latency_ms
        int total_tokens
        int fixes_count
        boolean is_approved
    }

    VLM_AUDIT_LOG {
        int id PK
        int asset_id FK
        json present_signs
        json missing_signs
        json extra_signs
        string skin_tone_evaluated
        int plausibility_score_1_to_5
        text notes
    }

    FACULTY_EVALUATION {
        int id PK
        int asset_id FK
        int faculty_id FK
        int plausibility_rating
        int sign_fidelity_rating
        int teaching_usefulness_rating
        text rater_comments
    }
```

**[Figure 3.7: Entity-Relationship Diagram (ERD)]**

---

### Use Case Diagrams

#### Faculty Use Case Diagram

```mermaid
flowchart LR
    subgraph Faculty_Actor [Faculty / Researcher User]
        F((Nursing Faculty))
    end

    subgraph Faculty_Actions [Scenario & Face Generation]
        UC1([Enter Clinical Description or Diagnosis])
        UC2([Confirm Expanded Signs / Follow-Up Edits])
        UC3([Compare Arm 1 PNG & Arm 2 3D GLB/PNG])
        UC4([Inspect VLM Audit & Insights Telemetry])
        UC5([Approve & Attach Face to Scenario])
    end

    F --> UC1
    F --> UC2
    F --> UC3
    F --> UC4
    F --> UC5
```

**[Figure 3.8: Faculty Use Case Diagram]**

#### Student Use Case Diagram

```mermaid
flowchart LR
    subgraph Student_Actor [Student User]
        S((Nursing Student))
    end

    subgraph Student_Actions [Simulation Ward Interaction]
        UC6([Open Assigned Patient Chart])
        UC7([Inspect Approved Patient Facial Signs])
        UC8([Correlate Visual Cues with Vitals & Orders])
    end

    S --> UC6
    S --> UC7
    S --> UC8
```

**[Figure 3.9: Student Use Case Diagram]**

---

### Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Faculty as Nursing Faculty / Researcher
    participant UI as Anatomica Web Studio / Chansey UI
    participant API as FastAPI Server (web_app.py)
    participant Pipe as GenerationPipeline
    participant LLM as Parser / Expander (OpenCode Go)
    participant Arm1 as Arm 1 (Cloud Diffusion + Edit)
    participant Arm2 as Arm 2 (FLAME 2023 Open CPU)
    participant VLM as VerifierAgent (Multimodal VLM)
    participant Store as Run Store & Audit Logs

    Faculty->>UI: Submit patient prompt & mode (Compare / Arm 1 / Arm 2)
    UI->>API: POST /api/runs/stream (SSE)
    API->>Pipe: execute_run_stream()
    Pipe->>LLM: Parse free text into TraitSchema (+ expand if disease-only)
    LLM-->>Pipe: Validated TraitSchema + token/timing trace
    Pipe-->>UI: SSE step_update (Parse / Expand done)

    par Arm 1 Rendering & Bounded Verify-Edit Loop
        Pipe->>Arm1: Compile signs.json + Monk prompt & render PNG
        Arm1-->>Pipe: Initial 512x512 PNG
        Pipe->>VLM: Audit PNG against TraitSchema
        VLM-->>Pipe: Report {present_signs, missing_signs, skin_tone_evaluated}
        opt Missing signs or Monk drift >= 2
            Pipe->>Arm1: Targeted image_edit / retry pass
            Arm1-->>Pipe: Updated PNG
            Pipe->>VLM: Re-verify updated PNG
            VLM-->>Pipe: Updated verification report
        end
        Pipe-->>UI: SSE arm_complete (arm1)
    and Arm 2 Deterministic Rendering & Parameter-Nudge Loop
        Pipe->>Arm2: Map Monk RGB, age/sex sculpts, tints & FLAME deformations
        Arm2-->>Pipe: Export .glb + offscreen/CPU-smooth 512x512 PNG
        Pipe->>VLM: Audit frontal 3D PNG against TraitSchema
        VLM-->>Pipe: Report {present_signs, missing_signs, skin_tone_evaluated}
        opt Missing signs or Monk drift >= 2
            Pipe->>Arm2: Deterministic parameter nudge (_nudge_arm2_params) & CPU re-render
            Arm2-->>Pipe: Updated .glb + 512x512 PNG
            Pipe->>VLM: Re-verify updated 3D PNG
            VLM-->>Pipe: Updated verification report
        end
        Pipe-->>UI: SSE arm_complete (arm2)
    end

    Pipe->>Store: Save run JSON, per-arm audit JSONs & trace log
    Pipe-->>UI: SSE run_complete (summary metrics & Three.js GLB URL)
```

**[Figure 3.10: Sequence Diagram for Patient Face Generation and Verification]**

---

### Constant Agentic Pipeline Diagram

```mermaid
flowchart TD
    A[Faculty Input Text] --> B[ParserAgent: OpenCode Go / Gemini LLM]
    B --> C{Explicit Facial Signs?}
    C -->|No - Disease Only| D[ExpanderAgent: Propose Visible Signs]
    D --> E[Instructor Confirmation]
    C -->|Yes| F[Validated TraitSchema JSON]
    E --> F

    F --> G1[Arm 1: DiffusionRenderer]
    F --> G2[Arm 2: ParametricRenderer]

    G1 --> H1[Compile signs.json + Viewer Hints + Monk Descriptors]
    H1 --> I1[Cloud Diffusion API: OpenCode / NVIDIA NIM / Cloudflare]
    I1 --> V1[VerifierAgent: VLM Checklist]
    V1 -->|Missing Sign or Skin Drift >= 2| E1[Bounded image_edit / Retry Loop]
    E1 --> V1
    V1 -->|Complete / Max Loops| K[Comparison & Telemetry Store]

    G2 --> H2[Map Monk RGB, Age/Sex Sculpts, Severity 0.35/0.65/0.95 & Deformations]
    H2 --> I2[FLAME 2023 Open CPU Render: PNG + GLB]
    I2 --> V2[VerifierAgent: VLM Checklist]
    V2 -->|Missing Sign or Skin Drift >= 2| E2[Bounded Deterministic Parameter Nudge Loop]
    E2 --> H2
    V2 -->|Complete / Max Loops| K

    K --> M[Anatomica Studio Review & CSV/JSON Export]
    M --> N[Chansey HIS Faculty Approval Gate]
    N --> O[Active Simulation Ward Patient Face]
```

**[Figure 3.11: Constant Agentic Generation and Verification Pipeline]**

---

### Software Requirements Specification (SRS)

#### Table 3.2: System Requirements Specification (Hardware, Software, Network, and Environment)

| Category | Minimum Requirements | Recommended Requirements |
|---|---|---|
| **Operating System** | Windows 10 (64-bit), Ubuntu 20.04 LTS | Windows 11 (64-bit), Ubuntu 22.04 LTS |
| **Web Browser** | Google Chrome, Microsoft Edge, Brave (WebGL enabled) | Latest Google Chrome or Brave |
| **Runtime Environment** | Python 3.10+, PHP 8.2+, Composer 2.5+ | Python 3.11+, PHP 8.3+, Composer 2.7+ |
| **Core Libraries** | FastAPI, Uvicorn, Pydantic 2.7+, httpx, Pillow, NumPy, Trimesh, PyRender, PyOpenGL 3.1.0, pytest | Same + Three.js, Chart.js, Laravel 12 (Chansey host) |
| **3D Model Assets** | Pure-`trimesh` parametric head fallback | FLAME 2023 Open (`flame2023_Open.pkl` + `FLAME_masks.pkl`) |
| **Database / Storage** | Local JSON run store & trace logs / SQLite 3.35+ | PostgreSQL 14+ (Chansey HIS) |
| **Hardware** | Intel Core i3 / AMD Ryzen 3, 8 GB RAM (No GPU required) | Intel Core i5 / AMD Ryzen 5, 16 GB RAM (No GPU required) |
| **Network** | Broadband Internet (20 Mbps) for cloud APIs | Stable Broadband (50 Mbps+) |

#### Functional Requirements
1. **Clinical Text Parsing & Refinement**: Parse free-text descriptions into a validated `TraitSchema` (`sex`, five pediatric-to-geriatric `age` groups spanning `infant`, `child`, `adolescent`, `adult`, and `geriatric`, optional numeric `age_years`, `skin_tone` `monk_1`–`monk_10`, `signs` with severity, region, and laterality, and `parametric_overrides`), and support conversational follow-up refinement while preserving unaffected traits.
2. **Instructor-Confirmed Disease Expansion**: Propose visible facial signs via `ExpanderAgent` when given disease-only inputs, requiring instructor confirmation before clinical publishing.
3. **Dual-Modality Rendering**: Generate 512×512 PNG portraits from the same `TraitSchema` through Arm 1 (multi-provider cloud diffusion) and Arm 2 (CPU-based FLAME 2023 Open 3D rendering with 3-point clinical lighting and a pure-NumPy smooth Blinn-Phong Z-buffer fallback, exporting both frontal PNG and interactive `.glb`).
4. **Symmetric VLM-Guided Self-Correction Loops**: Automatically trigger a bounded `image_edit` (or re-emphasized retry) pass for Arm 1 and a deterministic parameter-nudge pass (`_nudge_arm2_params`, boosting missed sign gains $\times 1.45$, stepping `skin_tone_shift` $\pm 0.75$, and nudging demographic sculpt weights) for Arm 2 whenever `VerifierAgent` detects missing signs or a Monk tier mismatch of two or more steps, preserving `attempt_history`.
5. **Deterministic Arm 2 Demographic & Clinical Mapping**: Map Monk RGB albedos, fixed neutral-template height scaling, age-gated anatomical sculpting (neoteny, sexual dimorphism, and geriatric structural creases), frontal-visible hair silhouettes, severity levels (`0.35`, `0.65`, `0.95`), regional vertex-color tints, unilateral/bilateral deformations, and 3D secretion meshes across all 11 cataloged signs without random seeds.
6. **Automated VLM Verification & Telemetry**: Audit rendered PNGs via `VerifierAgent` and persist per-arm audit JSONs, unified run records, human-readable trace logs, live Insights aggregations, and CSV/JSON exports.
7. **Offline Fallback Testing**: Support offline heuristic parsing/expansion, placeholder/pure-mesh fallbacks, and stubbed VLM verification so automated tests pass without API keys.
8. **Faculty Approval Gate**: Keep all outputs in preview status inside Chansey HIS until explicitly approved by nursing faculty for student ward viewing.

#### Non-Functional Requirements
1. **Latency & Streaming Feedback**: Stream per-step progress via SSE in real time so instructors see intermediate parsing, rendering, edit attempts, and verification latency transparently.
2. **Determinism (Arm 2)**: Produce identical 3D geometry, `.glb` assets, and parameter vectors across repeated runs of Arm 2 on the same `TraitSchema`.
3. **Data Privacy**: Use synthetic generation exclusively with zero real patient photographs, complying with the Philippine Data Privacy Act of 2012 (Republic Act No. 10173).
4. **Zero-GPU Deployment**: Run completely on CPU workstations by delegating neural LLM, diffusion, and VLM inference to cloud APIs and executing FLAME linear algebra on CPU.
5. **Provider Modularity**: Abstract text LLM, image generation, and VLM providers behind `.env` configuration so model updates require zero pipeline rewrites.

---

### References

Hayes, K. D., Goldblum, M., Somepalli, G., Sehwag, V., Panda, A., & Goldstein, T. (2025). FineGRAIN: Evaluating failure modes of text-to-image models with vision language model judges. *Advances in Neural Information Processing Systems*, *38*. https://doi.org/10.48550/arXiv.2512.02161

Joerg, L., Kabakova, M., Wang, J. Y., Austin, E., Cohen, M., Kurtti, A., & Jagdeo, J. (2025). AI-generated dermatologic images show deficient skin tone diversity and poor diagnostic accuracy: An experimental study. *Journal of the European Academy of Dermatology and Venereology*, *39*(12), 2134–2141. https://doi.org/10.1111/jdv.20849

Li, T., Bolkart, T., Black, M. J., Li, H., & Romero, J. (2017). Learning a model of facial shape and expression from 4D scans. *ACM Transactions on Graphics*, *36*(6), Article 194. https://doi.org/10.1145/3130800.3130813

O'Malley, A. S., Veenhuizen, M. A., & Ahmed, A. (2024). Ensuring appropriate representation in artificial intelligence–generated medical imagery: Protocol for a methodological approach to address skin tone bias. *JMIR AI*, *3*, e58275. https://doi.org/10.2196/58275

Republic Act No. 10173. (2012). *An Act Protecting Individual Personal Information in Information and Communications Systems in the Government and the Private Sector, Creating for This Purpose a National Privacy Commission, and for Other Purposes* [Data Privacy Act of 2012]. Official Gazette of the Republic of the Philippines. https://www.officialgazette.gov.ph/2012/08/15/republic-act-no-10173/
