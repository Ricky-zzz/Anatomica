# Anatomica

> **Comparative Evaluation of Diffusion-Based versus Parametric 3D Generation of Patient Facial Visualizations from Clinical Scenario Descriptions**  
> *Research Domain: Nursing Informatics / Multimodal Generative AI*

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Architecture: Fixed Agentic Pipeline](https://img.shields.io/badge/Architecture-Fixed_Pipeline-green.svg)]()

---

## 1. Overview

**Anatomica** is a comparative patient-face generation engine built for nursing simulation education and designed for integration into Chansey, an educational Hospital Information System (HIS).

In nursing simulation, instructors author written scenarios describing physical conditions, yet students cannot actually see signs like jaundice, cyanosis, ptosis, or facial droop from prose alone. Standard text-to-image models often fail on unilateral clinical signs and exhibit strong light-skin bias.

Anatomica compares two rendering modalities under **one constant agentic pipeline**:

```text
Natural Clinical Description (e.g., "runny nose, yellowish eyes, pale lips, female adult")
                                │
                                ▼
                  1. ParserAgent & ExpanderAgent (LLM)
                     - OpenCode Go (deepseek-chat) / Gemini
                     - Outputs validated Pydantic TraitSchema
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼                                             ▼
  [Arm 1: Diffusion Image]                      [Arm 2: Parametric 3D]
  - Cloudflare Workers AI (FLUX.1 / SDXL)       - FLAME 2023 Open Head Model
  - Grounded config/signs.json prompts          - Deterministic region albedo tints
  - Monk Skin Tone Scale (1–10) injection       - Unilateral/bilateral blendshapes
         │                                             │
         └──────────────────────┬──────────────────────┘
                                ▼
                     2. 512x512 PNG Render Output
                                │
                                ▼
               3. VerifierAgent (Gemini 2.5 Flash VLM)
                  - Per-trait checklist: present / missing / extra
                                │
                                ▼
                 Output PNG + Structured Audit JSON Log
```

---

## 2. Experimental Arms

| Dimension | Arm 1 (Diffusion Image) | Arm 2 (Parametric 3D Model) |
|---|---|---|
| **Underlying Engine** | Cloudflare Workers AI (`flux-1-schnell` / `sdxl`) | FLAME 2023 Open (CC-BY-4.0) |
| **Color Signs** (jaundice, pallor, cyanosis, flushing) | Grounded `signs.json` visual prompts | Deterministic region albedo tinting (zero hallucination) |
| **Structural / Asymmetric** (ptosis, facial droop) | Explicit unilateral contrast prompt templates | Unilateral/bilateral blendshape weights |
| **Skin-Tone Control** | Monk Skin Tone Scale (1–10) prompt injection | Explicit Monk RGB base albedo palette |
| **Hardware Requirement** | Cloud API (no local GPU required) | CPU-compatible offscreen rendering (`trimesh` / `pyrender`) |
| **Determinism** | Stochastic (seed-dependent) | 100% deterministic parameter vector |

---

## 3. Directory Layout

```text
anatomica/
├── main.py                     # CLI Interactive Presentation Tool
├── requirements.txt            # Python dependencies (open-source / free tier)
├── .env.example                # Multi-provider API configuration template
├── .gitignore
├── README.md                   # Project documentation
│
├── config/
│   ├── settings.py             # Environment configuration and paths
│   └── signs.json              # Standardized clinical facial sign catalog (v1.1.0)
│
├── src/
│   ├── schema/
│   │   └── trait_schema.py     # Pydantic schema (demographics, Monk 1–10, signs)
│   ├── agents/
│   │   ├── parser.py           # Natural text to TraitSchema extractor
│   │   ├── expander.py         # Disease name to visible manifestations expander
│   │   └── verifier.py         # VLM-based visual sign audit checklist
│   ├── renderers/
│   │   ├── base.py             # Abstract BaseRenderer definition
│   │   ├── diffusion.py        # Arm 1: Cloudflare Workers AI FLUX/SDXL renderer
│   │   └── parametric.py       # Arm 2: Parametric 3D FLAME pipeline
│   ├── pipeline/
│   │   └── orchestrator.py     # Fixed comparative workflow coordinator
│   └── utils/
│       ├── llm_client.py       # OpenCode Go & Gemini LLM/VLM client adapter
│       ├── audit.py            # Audit trail JSON logger
│       ├── image_io.py         # Image helper functions
│       └── naming.py           # Standardized slug and timestamp generator
│
├── thesis/                     # Thesis drafts (Chapters 1–3) & DOCX compiler
├── results/
│   ├── arm1/                   # Generated PNGs and audit JSONs for Arm 1
│   └── arm2/                   # Generated PNGs and audit JSONs for Arm 2
├── assets/
│   └── flame/                  # FLAME 2023 Open model weights directory
└── tests/                      # Automated pytest suite
```

---

## 4. Getting Started

### Prerequisites

- **Python 3.10+** installed
- **Git**
- Optional free-tier API keys for live cloud runs (OpenCode Go, Google AI Studio Gemini, Cloudflare Workers AI). Offline heuristic and placeholder fallbacks are included for local testing without keys.

### Installation

#### On Windows (PowerShell)

```powershell
git clone https://github.com/Ricky-zzz/Anatomica.git
cd Anatomica
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

#### On macOS / Linux (Bash)

```bash
git clone https://github.com/Ricky-zzz/Anatomica.git
cd Anatomica
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 5. Configuration

Copy the example environment file:

```bash
# Windows:
copy .env.example .env

# macOS / Linux:
cp .env.example .env
```

Edit `.env` to configure your providers (see [.env.example](.env.example) for all options):

```env
# Provider Selection
LLM_PROVIDER=opencode
VLM_PROVIDER=gemini
IMAGE_PROVIDER=cloudflare

# 1. OpenCode Go (Parser & Expander LLM)
OPENCODE_API_KEY=your_opencode_go_api_key_here
OPENCODE_BASE_URL=https://opencode.ai/zen/go/v1
OPENCODE_MODEL=deepseek-chat

# 2. Google AI Studio Free Tier (VLM Verifier)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash

# 3. Cloudflare Workers AI Free Tier (Arm 1 Diffusion: FLUX.1 Schnell / SDXL)
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_IMAGE_MODEL=@cf/black-forest-labs/flux-1-schnell
```

> **Note:** If API keys are omitted or providers are set to `offline`, Anatomica runs in **offline demonstration mode** using heuristic clinical parsing, annotated placeholder/schematic canvases, and stubbed VLM verification.

---

## 6. Running the Interactive Demo

Launch the interactive CLI:

```bash
python main.py
```

### Demonstration Walkthrough

1. **Input:** Enter a clinical patient description:
   ```text
   > adult female patient with pale lips, yellow eyes, and runny nose
   ```
2. **Clinical Parsing:** Anatomica extracts demographics and maps signs to `TraitSchema`:
   - *Sex:* Female
   - *Age:* Adult
   - *Skin Tone:* Monk Scale 4 (`monk_4`)
   - *Signs:* Jaundice (sclera), Pallor (lips), Rhinorrhea (nose)
3. **Modality Selection:** Choose the experimental arm:
   - `0` for **Arm 1 — Diffusion Image (Cloudflare Workers AI: FLUX / SDXL)**
   - `1` for **Arm 2 — Parametric 3D Head Model (FLAME Offscreen Render)**
4. **Output:**
   - The generated 512×512 PNG is saved to `results/arm1/` or `results/arm2/`.
   - A paired `.json` audit log recording schema, provider metadata, latency, and VLM checklist results is written alongside the image.

---

## 7. Running Tests

Run the automated test suite (runs completely offline):

```bash
pytest tests/
```

---

## 8. License & Attribution

- **Source Code:** Released under the [MIT License](LICENSE).
- **FLAME 2023 Open:** Head model topology and blendshape basis are licensed under [CC-BY-4.0](https://flame.is.tue.mpg.de/) by the Max Planck Institute for Intelligent Systems.
