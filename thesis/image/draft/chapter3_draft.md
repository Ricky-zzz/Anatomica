# Chapter 3

## Methodology

This study combines a comparative experimental research design with developmental software engineering to test two patient-face rendering modalities: diffusion-based image generation (Arm 1) and parametric three-dimensional head rendering (Arm 2). Both arms run inside **Anatomica**, a modular Python comparative generation engine built for integration into Chansey, an educational hospital information system (HIS). The pipeline does not change between arms. Every scenario passes through the same clinical text parser, disease-to-sign expander, standardized `TraitSchema`, and vision-language model (VLM) verifier, which isolates rendering modality as the sole independent variable driving differences in trait fidelity, clinical plausibility, skin-tone concordance, and operational cost.

Development follows the Rapid Application Development (RAD) model. In nursing simulation, visual adequacy cannot be guessed from a developer's desk—it has to be checked against what clinical instructors actually need to teach bedside assessment. Short RAD prototyping cycles allow the team to generate sample outputs across both arms, demonstrate them to the Nursing Department clinical lead and faculty stakeholders, and tune sign prompt phrasing, Monk skin-tone mappings, color tint intensities, and blendshape weights before locking the formal experimental run.

---

### Software Development Life Cycle (SDLC) Model

The system is built across four RAD phases: Requirements Planning and Quick Design, Iterative Prototype Cycles (Build, Demonstrate, Refine), Formal Testing and Evaluation, and HIS Integration.

```mermaid
flowchart LR
    A[1. Requirements & Quick Design] --> B((Prototype Cycles))
    subgraph B [Iterative Prototyping]
        direction TB
        B1[Build Anatomica Pipeline & Renderers] --> B2[Demonstrate to Nursing Faculty]
        B2 --> B3[Refine Sign Catalog, Tints & Prompts]
        B3 --> B1
    end
    B --> C[3. Testing & Comparative Evaluation]
    C --> D[4. Chansey HIS Integration]
```

**[Figure 3.1: Rapid Application Development (RAD) Model]**

#### 1. Requirements Planning and Quick Design
Work started by pinning down the clinical and technical requirements with nursing faculty stakeholders. Faculty needed a way to visualize described patient faces without real clinical photographs and without requiring a local GPU. From those constraints, the team defined the Pydantic `TraitSchema`, the 10-point Monk Skin Tone enumeration (`monk_1` to `monk_10`), and the versioned clinical sign catalog (`config/signs.json`).

#### 2. Prototype Cycles (Build, Demonstrate, Refine)
Each prototype cycle looped through three short steps:
- **Build**: Implement the standalone Python comparative engine (`Anatomica`), including the `ParserAgent`, `ExpanderAgent`, `DiffusionRenderer` (Arm 1), `ParametricRenderer` (Arm 2), `VerifierAgent`, JSON audit logging, and automated `pytest` verification.
- **Demonstrate**: Run representative scenarios (e.g., jaundice, pallor, cyanosis, unilateral ptosis, facial droop) through both arms via the interactive CLI and present the paired PNG outputs and VLM audit reports to nursing faculty.
- **Refine**: Adjust grounded sign descriptions in `config/signs.json`, unilateral contrast templates, Monk RGB base albedos, material tint weights, and blendshape intensities based on clinical feedback—for example, dialing yellow sclera and skin tints so jaundice remains legible on darker Monk skin tones without washing out the face.

#### 3. Testing and Comparative Evaluation Phase
Once both arms and the sign catalog stabilize, the system undergoes two layers of testing: automated unit and pipeline tests (`pytest`) covering schema validation, offline fallbacks, and provider adapters, followed by the formal 24-to-30-scenario comparative experiment rated by Nursing Department faculty.

#### 4. Implementation and Chansey HIS Integration Phase
Following experimental validation, Anatomica's Python pipeline is exposed through an HTTP microservice boundary (`FastAPI`) consumed by the Laravel-based Chansey HIS Faculty Scenario Builder. Instructors can then trigger generation, review the VLM checklist, and approve faces directly inside their scenario authoring workflow.

---

### System Development Tools

The platform separates the Python generative engine from the Laravel web host so AI provider swaps never disrupt core HIS records.

#### Programming Languages, Frameworks, and Providers
- **Python 3.10+ (Core Comparative Engine — Anatomica)**: Implements the fixed agentic pipeline using `Pydantic` / `pydantic-settings` for strict schema validation, `httpx` for cloud API calls, `Pillow` and `NumPy` for image handling, `Rich` for CLI presentation, and `pytest` for automated testing.
- **OpenCode Go API (Text LLM — Parser & Expander)**: An OpenAI-compatible inference endpoint (defaulting to `deepseek-chat`, with Google Gemini supported as a configurable provider swap) that extracts structured `TraitSchema` JSON from free text and proposes visible signs for disease-only inputs.
- **Cloudflare Workers AI (Arm 1 — Diffusion Image Renderer)**: Serves open-weight text-to-image diffusion models (`@cf/black-forest-labs/flux-1-schnell` at 4 denoising steps, or `@cf/stabilityai/stable-diffusion-xl-base-1.0`) over HTTPS without local GPU hardware.
- **FLAME 2023 Open + Trimesh / PyRender (Arm 2 — Parametric 3D Renderer)**: Uses the CC-BY-4.0 FLAME 2023 Open head model with CPU-compatible offscreen rendering (`trimesh`, `pyrender`, `PyOpenGL==3.1.0`) to produce deterministic 512×512 PNG views.
- **Google AI Studio Gemini 2.5 Flash (VLM Verifier)**: Powers `VerifierAgent` to inspect rendered PNGs against the expected `TraitSchema` and emit structured present/missing/extra JSON checklists (with optional OpenCode Go vision fallback).
- **PHP 8.2+ / Laravel 12, Blade, Tailwind CSS, and FastAPI (Chansey HIS Integration Layer)**: Provides the target web host for scenario management, faculty approval gates, and student ward chart display, communicating with Anatomica over REST HTTP/JSON.

#### Integrated Development Environment (IDE)
Visual Studio Code served as the primary development environment for Python virtual environment management, Git version control, test execution, and Laravel/Python integration.

#### Data Persistence and Audit Logging
During standalone comparative experimentation, Anatomica persists every run as a paired PNG image and structured JSON audit log (`results/arm1/` and `results/arm2/`), recording timestamp, arm identifier, raw input, `TraitSchema`, render metadata, latency in milliseconds, and the VLM verification report. Within Chansey HIS, **PostgreSQL** (with **SQLite** for lightweight testing) stores relational scenario records, trait schemas, approved face assets, and faculty ratings.

---

### Experimental Stimuli and Evaluation Dataset

To compare Arm 1 and Arm 2 fairly without overfitting to a single diagnosis, the study uses a pre-registered stimulus set of 24 to 30 clinical scenario descriptions authored prior to the formal run.

Every stimulus draws directly from the 11 clinical signs standardized in `config/signs.json` (version 1.1.0), grouped into four categories:
1. **Color Signs (4)**: Jaundice (sclera, skin, mucosa), pallor (lips, skin, conjunctiva), cyanosis (lips, perioral, skin), and facial flushing / erythema (cheeks, forehead, neck).
2. **Structural Symmetric Signs (3)**: Periorbital edema (periorbital, eyelids), diaphoresis / sweating (forehead, face), and glassy eyes (eyes).
3. **Structural Asymmetric Signs (2)**: Unilateral or bilateral ptosis (eyelid) and facial droop / asymmetry (mouth, cheek, nasolabial fold).
4. **Secretions (2)**: Rhinorrhea / runny nose (nose, philtrum) and epiphora / weepy eyes (eyes, cheeks).

Stimuli are balanced across biological sex presentations (`female`, `male`), age groups (`child`, `adult`, `geriatric`), and the **10-point Monk Skin Tone Scale (`monk_1` through `monk_10`)**. The dataset includes both explicit trait descriptions (e.g., *"adult female patient with pale lips, yellow eyes, and runny nose"*) and disease-only inputs (e.g., *"acute viral hepatitis"* or *"Bell's palsy"*) to test the instructor-confirmed `ExpanderAgent`.

```
+-------------------------------------------------------------------------+
|                  [Figure 3.2: Experimental Stimulus Grid]               |
|                                                                         |
|  [Arm 1: Diffusion PNG]                 [Arm 2: Parametric 3D Head]     |
|  - Grounded prompt from signs.json      - Deterministic RGB albedo      |
|  - Unilateral contrast phrasing         - Region material tint weights  |
|  - Monk Skin Tone 1-10 injection        - Unilateral/bilateral shapes   |
+-------------------------------------------------------------------------+
```

**[Figure 3.2: Experimental Stimulus Comparison Across Rendering Modalities]**

A clinical educator converts each pre-registered scenario into a ground-truth checklist specifying the expected signs, anatomical regions, laterality, and severity grades (`mild`, `moderate`, `severe`).

---

### Algorithms and Modalities Applied

Both rendering arms consume the exact same Pydantic `TraitSchema` object and emit a standardized 512×512 PNG plus metadata.

```
+-------------------------------------------------------------------------+
|                 [Figure 3.3: Comparative Modality Overview]             |
|                                                                         |
|  TraitSchema -> signs.json Compiler -> Cloudflare FLUX/SDXL -> PNG      |
|  TraitSchema -> Albedo/Tint/Blendshape Map -> FLAME CPU Render -> PNG   |
+-------------------------------------------------------------------------+
```

**[Figure 3.3: Comparison of Arm 1 and Arm 2 Rendering Pipelines]**

#### Arm 1: Diffusion-Based Image Generation (Cloudflare Workers AI)
Arm 1 compiles the `TraitSchema` into a clinical portrait prompt using deterministic templates from `config/signs.json`. For bilateral or diffuse traits, the compiler injects each sign's severity and grounded `visual_prompt`. For asymmetric traits (`ptosis`, `facial_droop`, `epiphora`) with `left` or `right` laterality, it switches to a `unilateral_prompt` template that explicitly contrasts the affected side against the normal opposite side—for instance, specifying drooping of only the patient's left upper eyelid while the right eye remains normally open. To counter default light-skin bias (Joerg et al., 2025), the prompt explicitly injects the target Monk Skin Tone level (`monk_1` through `monk_10`), following the demographic conditioning approach shown by O'Malley et al. (2024).

The compiled prompt is sent via HTTPS to Cloudflare Workers AI (`@cf/black-forest-labs/flux-1-schnell` using 4 denoising steps, or SDXL as a configurable baseline), and the returned image payload is saved as a PNG. In offline test mode, the renderer produces an annotated placeholder canvas so schema and pipeline tests run without burning API quota. Because Arm 1 is stochastic, repeated runs across multiple seeds can be logged to measure generation consistency.

#### Arm 2: Parametric 3D Head Generation (FLAME 2023 Open)
Arm 2 replaces probabilistic pixel synthesis with explicit facial geometry and deterministic parameter mapping. FLAME represents head shape, pose, and expression as linear combinations of learned basis vectors:

$$M(\beta, \theta, \psi) = \bar{T} + B_s(\beta) + B_p(\theta) + B_e(\psi)$$

Where $\bar{T}$ is the resting template mesh, $B_s(\beta)$ encodes identity shape displacements, $B_p(\theta)$ encodes pose corrective blendshapes, and $B_e(\psi)$ encodes expression displacements.

In `ParametricRenderer`, `map_schema_to_parameters()` maps each `TraitSchema` deterministically:
- **Base Skin Tone**: Mapped directly from `monk_1`–`monk_10` to calibrated RGB base albedo values.
- **Severity Scaling**: Mapped deterministically to intensity coefficients (`mild = 0.3`, `moderate = 0.6`, `severe = 0.9`).
- **Color Signs**: Mapped to region-level material tint weights (`sclera_tint_yellow`, `skin_tint_yellow`, `lips_pallor_level`, `lips_cyanosis_level`, `cheeks_flush_red`), preventing color hallucination by construction.
- **Structural Signs**: Mapped to unilateral or bilateral blendshape weights (`ptosis_left`, `ptosis_right`, `facial_droop_left`, `facial_droop_right`, `periorbital_edema`).

The parameterized mesh is rendered offscreen on CPU using `trimesh` and `pyrender` into a 512×512 PNG. When FLAME mesh weights are absent during offline development, a schematic wireframe fallback records the exact deterministic parameter vector for audit verification. Surface secretions and subtle ocular cues (`rhinorrhea`, `epiphora`, `diaphoresis`, `glassy_eyes`) and custom unilateral blendshape deformations are evaluated through a planned go/no-go validation spike; any sign not supported by the 3D mesh basis is documented transparently in the comparative results rather than simulated via diffusion textures.

---

### Methods of Evaluation

The evaluation pairs objective automated metrics with blinded nursing faculty scoring to answer all five research questions.

#### 1. Quantitative Trait Fidelity Metrics (RQ1)
Each rendered face is graded against the scenario's ground-truth checklist using four outcomes:
- **True Positive (TP)**: A requested clinical sign appears in the correct anatomical region and laterality.
- **False Positive (FP) / Hallucination**: An unrequested abnormal sign or clinical artifact appears on the face.
- **False Negative (FN)**: A requested sign is missing, severely misplaced, or rendered with the wrong laterality.
- **True Negative (TN)**: An unrequested catalog sign is correctly absent.

From these counts, standard classification metrics are computed:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

$$\text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall} = \frac{TP}{TP + FN}$$

$$\text{F1 Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Per-trait recall and hallucinated extra sign count serve as the primary fidelity indicators.

#### 2. Skin-Tone Concordance (RQ3)
Skin-tone fidelity compares the requested Monk Skin Tone level (`monk_1` to `monk_10`) against the observed skin tone of the output image. Concordance is recorded as both exact-level match rate and within-one-level tolerance ($\pm 1$ Monk step) to detect systematic drift toward lighter or darker tones.

#### 3. Operational Performance Metrics (RQ4)
Every execution automatically logs technical telemetry into its JSON audit file:
- **End-to-End Latency (ms)**: Wall-clock rendering time in milliseconds for each arm.
- **API / Token Cost**: Input, output, and vision token counts for LLM parsing, expansion, and VLM verification, plus cloud inference neuron/API usage for Arm 1.
- **Hardware Footprint**: CPU utilization and memory overhead during Arm 2 offscreen rendering versus Arm 1 remote API calls, verifying zero-GPU feasibility.

#### 4. Faculty Rating of Clinical Plausibility and Teaching Usefulness (RQ2)
A panel of Nursing Department faculty (including the clinical lead) reviews the generated faces in blinded, randomized order. Raters score each image on a 5-point Likert scale across three criteria:
1. **Clinical Plausibility**: Does the face appear anatomically believable and clinically coherent?
2. **Sign Fidelity**: Are the requested clinical signs clear, recognizable, and properly localized?
3. **Teaching Usefulness**: Would this visual aid help nursing students recognize the described condition during simulation?

Weighted mean intervals guide qualitative interpretation:

| Scale Value | Statistical Range | Qualitative Interpretation |
|---|---|---|
| 5 | 4.21 – 5.00 | Strongly Agree / Highly Plausible |
| 4 | 3.41 – 4.20 | Agree / Plausible |
| 3 | 2.61 – 3.40 | Neutral / Moderately Plausible |
| 2 | 1.81 – 2.60 | Disagree / Implausible |
| 1 | 1.00 – 1.80 | Strongly Disagree / Completely Implausible |

The weighted mean is computed as:

$$\bar{x} = \frac{\sum (f \times x)}{N}$$

where $f$ is the response frequency per scale point, $x$ is the Likert value (1 to 5), and $N$ is the total number of ratings.

#### 5. Statistical Significance Testing (RQ3)
Inferential tests compare Arm 1 and Arm 2 across matched scenario pairs:
- **McNemar's Test**: Evaluates paired binary per-trait correctness (present vs. absent/incorrect) across matched scenarios.
- **Wilcoxon Signed-Rank Test**: Compares paired ordinal faculty Likert ratings (plausibility, sign fidelity, teaching usefulness) without assuming normality.
- **Paired-Samples t-Test** (or Wilcoxon fallback if skewed): Compares continuous operational latency in milliseconds.
- **Cohen's Kappa ($\kappa$)**: Measures inter-rater reliability among nursing faculty and quantifies agreement between the automated VLM verifier and human clinical grading, directly testing the VLM reliability boundary highlighted by Hayes et al. (2025).

The null hypothesis ($H_0$) states that no statistically significant difference exists between Arm 1 and Arm 2 in trait fidelity, faculty-rated plausibility, skin-tone concordance, or latency. Significance is evaluated at $\alpha = 0.05$ (with $\alpha = 0.01$ denoting high significance).

---

### System Architecture

Anatomica is structured as a decoupled Python engine designed to plug into Chansey HIS as a three-tier architecture.

```mermaid
flowchart TD
    subgraph Presentation_Layer [Presentation Layer - Web Client / CLI]
        UI1[Faculty Scenario Builder - Chansey]
        UI2[Student Ward Patient View]
        UI3[Anatomica Interactive CLI - Experiment Runner]
    end

    subgraph Application_Layer [Application Layer - HIS Core & Anatomica Engine]
        Laravel[Laravel 12 HIS Core - Target Host]
        Orchestrator[Anatomica Pipeline Orchestrator / FastAPI Boundary]
        Parser[ParserAgent - OpenCode Go LLM]
        Expander[ExpanderAgent - Instructor-Confirmed]
        DiffEngine[Arm 1: Cloudflare Workers AI FLUX/SDXL]
        FlameEngine[Arm 2: FLAME 2023 3D CPU Renderer]
        Verifier[VerifierAgent - Gemini 2.5 Flash VLM]

        Laravel <-->|REST HTTP / JSON| Orchestrator
        Orchestrator --> Parser
        Orchestrator --> Expander
        Orchestrator --> DiffEngine
        Orchestrator --> FlameEngine
        Orchestrator --> Verifier
    end

    subgraph Data_Layer [Data Layer - Persistence & Audit]
        DB[(PostgreSQL / SQLite - Chansey)]
        Catalog[(config/signs.json & FLAME Assets)]
        AuditStore[(results/arm1 & arm2 PNG + Audit JSON)]
    end

    Presentation_Layer <--> Laravel
    UI3 <--> Orchestrator
    Application_Layer <--> Data_Layer
```

**[Figure 3.4: Three-Tier System Architecture of Anatomica and Chansey HIS]**

#### 1. Presentation Layer
During experimental evaluation, researchers and faculty can invoke Anatomica directly through its Rich-powered CLI (`main.py`). In the integrated Chansey HIS environment, Blade templates and Tailwind CSS expose the Faculty Scenario Builder (triggering generation, reviewing VLM checklists, and approving assets) and the Student Ward View (displaying the approved face beside vitals and orders).

#### 2. Application Layer
`GenerationPipeline` (`src/pipeline/orchestrator.py`) enforces the fixed sequence `parse -> expand -> render -> verify -> audit`. `ParserAgent` and `ExpanderAgent` call OpenCode Go via `src/utils/llm_client.py`; `DiffusionRenderer` calls Cloudflare Workers AI; `ParametricRenderer` maps traits to FLAME geometry/material vectors; and `VerifierAgent` calls Gemini 2.5 Flash Vision. All external providers include offline heuristic/placeholder fallbacks so automated tests run reliably without network access.

#### 3. Data Layer
Anatomica reads standardized sign definitions from `config/signs.json` and writes paired PNG outputs and JSON audit logs to `results/arm1/` and `results/arm2/`. When deployed inside Chansey HIS, PostgreSQL persists scenarios, trait schemas, approved asset paths, VLM audit logs, and faculty evaluations.

---

### Data Flow Diagram (DFD)

#### Level 0 Data Flow Diagram (Context DFD)

```mermaid
flowchart TD
    Faculty[Nursing Faculty / Instructor]
    Student[Nursing Student]
    System((1.0 Anatomica / Chansey Patient FaceGen System))

    Faculty -->|Scenario Description or Diagnosis| System
    Faculty -->|Sign Confirmation & Approval Decision| System
    System -->|Arm 1 & Arm 2 Face Previews + VLM Audit JSON| Faculty

    System -->|Approved Patient Face on Bedside Chart| Student
    Student -->|Simulation Assessment Observations| System
```

**[Figure 3.5: Level 0 Context Data Flow Diagram]**

#### Level 1 Data Flow Diagram (Fixed Comparative Pipeline)

```mermaid
flowchart TD
    Input[Faculty Scenario Text] --> P1[1.0 Parse Clinical Description - ParserAgent]
    P1 -->|TraitSchema JSON| C{Disease-Only Input?}
    C -->|Yes| P2[2.0 Propose Visible Signs - ExpanderAgent]
    P2 --> Confirm[Instructor Confirmation]
    Confirm --> Schema[Validated TraitSchema]
    C -->|No| Schema

    Schema -->|Arm 1| P3A[3.1 Compile signs.json Prompt & Cloudflare Diffusion Render]
    Schema -->|Arm 2| P3B[3.2 Map Albedo/Tints/Blendshapes & FLAME CPU Render]

    P3A -->|512x512 PNG| P4[4.0 VLM Trait Verification - VerifierAgent]
    P3B -->|512x512 PNG| P4

    P4 -->|Audit JSON Report| P5[5.0 Faculty Review & Approval Gate]
    P5 -->|Approved Asset| Store[(Audit Store / Chansey Scenarios DB)]
    P5 -->|Reject / Regenerate| Schema
```

**[Figure 3.6: Level 1 Data Flow Diagram of the Fixed Comparative Pipeline]**

---

### Entity-Relationship Diagram (ERD)

Figure 3.7 defines the relational schema supporting Chansey HIS integration and experimental logging.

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
        string skin_tone
        json signs_array
        string source_type
    }

    SCENARIO_FACE_ASSET {
        int id PK
        int scenario_id FK
        string arm_modality
        string provider_model
        string image_path
        float latency_ms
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
    subgraph Faculty_Actor [Faculty User]
        F((Nursing Faculty))
    end

    subgraph Faculty_Actions [Scenario & Face Generation]
        UC1([Author Clinical Description])
        UC2([Confirm Expanded Signs])
        UC3([Generate Arm 1 / Arm 2 Previews])
        UC4([Inspect VLM Audit Checklist])
        UC5([Approve & Attach Patient Face])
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
        UC7([Observe Rendered Facial Signs])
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
    actor Faculty as Nursing Faculty
    participant UI as Chansey Web UI / CLI
    participant Pipe as Anatomica Orchestrator
    participant LLM as Parser / Expander (OpenCode Go)
    participant Arm as Renderer (Arm 1 Cloudflare / Arm 2 FLAME)
    participant VLM as VerifierAgent (Gemini 2.5 Flash)
    participant Store as Audit JSON / Database

    Faculty->>UI: Submit patient description & select arm
    UI->>Pipe: Execute fixed pipeline
    Pipe->>LLM: Parse free text into TraitSchema
    LLM-->>Pipe: Validated TraitSchema JSON
    Pipe->>Arm: Render 512x512 PNG from TraitSchema
    Arm-->>Pipe: Rendered PNG + render metadata + latency
    Pipe->>VLM: Audit PNG against TraitSchema checklist
    VLM-->>Pipe: Report {present_signs, missing_signs, extra_signs, skin_tone_evaluated}
    Pipe->>Store: Save PNG + JSON audit trail
    Pipe-->>UI: Return preview image & checklist report
    Faculty->>UI: Review clinical fidelity & approve asset
    UI->>Store: Mark asset approved & bind to scenario
```

**[Figure 3.10: Sequence Diagram for Patient Face Generation and Verification]**

---

### Constant Agentic Pipeline Diagram

```mermaid
flowchart TD
    A[Faculty Input Text] --> B[ParserAgent: OpenCode Go LLM]
    B --> C{Disease-Only Input?}
    C -->|Yes| D[ExpanderAgent: Propose Visible Signs]
    D --> E[Instructor Confirmation]
    C -->|No| F[Validated TraitSchema JSON]
    E --> F

    F --> G1[Arm 1: DiffusionRenderer]
    F --> G2[Arm 2: ParametricRenderer]

    G1 --> H1[Compile Grounded signs.json Prompt + Monk Scale]
    H1 --> I1[Cloudflare Workers AI FLUX.1 Schnell / SDXL]
    I1 --> K[512x512 PNG Output]

    G2 --> H2[Map Monk RGB Albedo, Region Tints & Blendshapes]
    H2 --> I2[FLAME 2023 Open Offscreen CPU Render]
    I2 --> K

    K --> L[VerifierAgent: Gemini 2.5 Flash VLM Checklist]
    L --> M[Audit JSON Log + Side-by-Side Faculty Review]
    M --> N[Faculty Approval Gate]
    N --> O[Simulation Bedside Chart Visual]
```

**[Figure 3.11: Constant Agentic Generation and Verification Pipeline]**

The pipeline enforces an instructor-in-the-loop rule throughout. Disease-only inputs never bypass confirmation, and generated faces never reach students without explicit faculty sign-off.

---

### Software Requirements Specification (SRS)

#### Table 3.1: System Requirements

| Category | Minimum Requirements | Recommended Requirements |
|---|---|---|
| **Operating System** | Windows 10 (64-bit), Ubuntu 20.04 LTS | Windows 11 (64-bit), Ubuntu 22.04 LTS |
| **Web Browser** | Google Chrome, Microsoft Edge, Brave (latest 2 versions) | Google Chrome, Brave (latest version) |
| **Runtime Environment** | Python 3.10+, PHP 8.2+, Composer 2.5+ | Python 3.11+, PHP 8.3+, Composer 2.7+ |
| **Core Libraries** | Pydantic 2.7+, httpx, Pillow, NumPy, Trimesh, PyRender, PyOpenGL 3.1.0, pytest | Same + Laravel 12, FastAPI (for HIS microservice host) |
| **Database / Storage** | Local JSON audit store / SQLite 3.35+ | PostgreSQL 14+ (Chansey HIS) |
| **Hardware** | Intel Core i3 / AMD Ryzen 3, 8 GB RAM (No GPU required) | Intel Core i5 / AMD Ryzen 5, 16 GB RAM (No GPU required) |
| **Network** | Broadband Internet (20 Mbps) for LLM/Diffusion/VLM APIs | Stable Broadband (50 Mbps+) |

#### Functional Requirements
1. **Clinical Text Parsing**: Parse free-text descriptions into a validated `TraitSchema` containing sex, age group, Monk skin tone (`monk_1`–`monk_10`), and clinical signs with severity, anatomical region, and laterality.
2. **Instructor-Confirmed Disease Expansion**: For disease-only inputs, propose visible facial signs via `ExpanderAgent` and require instructor confirmation before rendering.
3. **Dual-Modality Rendering**: Render 512×512 PNG faces from the same `TraitSchema` through either Arm 1 (Cloudflare Workers AI diffusion using grounded `signs.json` prompts) or Arm 2 (deterministic FLAME 2023 Open parametric CPU rendering).
4. **Automated VLM Verification**: Evaluate rendered outputs against the expected `TraitSchema` via `VerifierAgent` and output structured `present_signs`, `missing_signs`, `extra_signs`, `skin_tone_evaluated`, and `plausibility_score_1_to_5` fields.
5. **Audit Trail Persistence**: Save every generation run as a paired PNG and JSON audit log recording schema, provider metadata, latency, and verification output.
6. **Offline Fallback Testing**: Support offline heuristic parsing, expansion, placeholder/schematic rendering, and mock verification so automated tests run without API credentials.
7. **Faculty Approval Gate**: Keep all generated faces in an unapproved preview state until explicitly approved by nursing faculty for Chansey HIS simulation use.

#### Non-Functional Requirements
1. **Latency**: Complete single-arm rendering and verification within practical classroom authoring bounds (target under 15 seconds per run, depending on network latency).
2. **Determinism (Arm 2)**: Produce identical parameter vectors and rendered geometry across repeated runs of Arm 2 on the same `TraitSchema`.
3. **Data Privacy**: Use exclusively synthetic generation with zero real patient photographs, aligning with the Philippine Data Privacy Act of 2012 (Republic Act No. 10173).
4. **Zero-GPU Availability**: Operate fully on standard CPU hardware by routing neural inference to free-tier/cloud APIs and executing 3D mesh rendering on CPU.
5. **Modularity**: Maintain clean provider abstraction (`llm_client.py`, `BaseRenderer`) so switching LLM, diffusion, or VLM providers requires only `.env` configuration changes rather than pipeline rewrites.
