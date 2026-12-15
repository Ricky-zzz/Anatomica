# Anatomica

> **Comparative Evaluation of Diffusion-Based and Parametric 3D Rendering of Patient Facial Signs for Nursing Simulation**  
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
                     - OpenCode Inference (GLM / DeepSeek / Gemini) or Google AI Studio
                     - Outputs validated Pydantic TraitSchema
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼                                             ▼
  [Arm 1: Diffusion / Image]                    [Arm 2: Parametric 3D]
  - OpenCode (Nano Banana 2.1 / Grok)           - FLAME 2023 Open Head Model
    NVIDIA NIM (FLUX 3 Klein) / Cloudflare      - Deterministic region albedo tints
  - Grounded signs.json + Monk visual map       - Unilateral/bilateral blendshapes
  - VLM-guided image-edit retry loop            - Tears (epiphora), eyebrows, hair
         │                                             │
         └──────────────────────┬──────────────────────┘
                                ▼
                     2. PNG (+ 3D GLB) Render Output
                                │
                                ▼
               3. VerifierAgent (Multimodal VLM)
                  - Per-trait checklist: present / missing / extra
                                │
                                ▼
           Output PNG/GLB + Audit JSON + Execution Log (.log)
```

---

## 2. Experimental Arms

| Dimension | Arm 1 (Diffusion / Image) | Arm 2 (Parametric 3D Model) |
|---|---|---|
| **Underlying Engine** | OpenCode (`gemini-nano-banana-2.1` / `grok-imagine-image-2.0`), NVIDIA NIM (`flux-3-image-klein`), or Cloudflare (`flux-2-klein-9b`) | FLAME 2023 Open (CC-BY-4.0) |
| **Color Signs** (jaundice, pallor, cyanosis, flushing) | Grounded `signs.json` visual prompts + VLM edit loop | Deterministic region albedo tinting (zero hallucination) |
| **Structural / Asymmetric** (ptosis, facial droop, epiphora) | Grounded unilateral + viewer-side spatial prompts | Unilateral/bilateral blendshapes + 3D tear droplets |
| **Skin-Tone Control** | Monk 1–10 mapped to visual Fitzpatrick descriptors | Explicit Monk RGB base albedo palette |
| **Hardware Requirement** | Cloud API (no local GPU required) | CPU-compatible offscreen rendering (`trimesh` / `pyrender`) |
| **Determinism** | Stochastic (seed-dependent) | 100% deterministic parameter vector |

---

## 3. Directory Layout

```text
anatomica/
├── web_app.py                  # FastAPI Web Studio UI (SSE streaming + 3D GLB viewer)
├── main.py                     # CLI Interactive Presentation Tool
├── requirements.txt            # Python dependencies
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
│   │   ├── diffusion.py        # Arm 1: OpenCode / NVIDIA NIM / Cloudflare renderer
│   │   └── parametric.py       # Arm 2: Parametric 3D FLAME pipeline (PNG + GLB)
│   ├── pipeline/
│   │   └── orchestrator.py     # Fixed comparative workflow coordinator
│   ├── web/
│   │   └── index.html          # Anatomica Web Studio frontend
│   └── utils/
│       ├── llm_client.py       # OpenCode (OpenAI + Google generateContent) & Gemini client
│       ├── audit.py            # Audit trail JSON & plain-text .log writer
│       ├── run_store.py        # Run history, insights, and CSV/JSON export
│       ├── image_io.py         # Image helper functions
│       └── naming.py           # Standardized slug and timestamp generator
│
├── thesis/                     # Thesis drafts (Chapters 1–3) & DOCX compiler
├── results/
│   ├── arm1/                   # Generated PNGs (incl. *_attempt1.png) & audit JSONs for Arm 1
│   ├── arm2/                   # Generated PNGs, 3D .glb meshes, and audit JSONs for Arm 2
│   ├── runs/                   # Unified comparison run records (run_*.json)
│   └── logs/                   # Human-readable debug trace logs (run_*.log)
├── assets/
│   └── flame/                  # FLAME 2023 Open model weights directory
└── tests/                      # Automated pytest suite
```

---

## 4. Getting Started (Clone & Run Web Studio)

### Prerequisites

- **Python 3.10+** installed
- **Git**
- Optional free-tier API keys for live cloud runs (OpenCode Go, Google AI Studio Gemini, NVIDIA NIM, or Cloudflare Workers AI). Offline heuristic and placeholder fallbacks are included for local testing without keys.

### 1. Clone & Install Dependencies

#### On Windows (PowerShell)

```powershell
git clone https://github.com/Ricky-zzz/Anatomica.git
cd Anatomica
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **PowerShell Tip:** If script execution is blocked when activating `.venv`, either run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or run commands directly with `.venv\Scripts\python.exe` (e.g., `.venv\Scripts\python.exe web_app.py`).

#### On macOS / Linux (Bash)

```bash
git clone https://github.com/Ricky-zzz/Anatomica.git
cd Anatomica
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Optional: Copy FLAME 3D Assets (for Arm 2)

Large `.pkl` model files are excluded from Git (`.gitignore`). For full **FLAME 2023 Open** 3D rendering on a new machine, copy `flame2023_Open.pkl` and `FLAME_masks.pkl` into `assets/flame/`. If omitted, Arm 2 automatically falls back to the built-in FLAME-compatible parametric 3D head.

---

## 5. Configuration

Copy the example environment file (`.env` is gitignored, so you will need to create it on each machine):

```bash
# Windows (PowerShell / CMD):
copy .env.example .env

# macOS / Linux:
cp .env.example .env
```

Edit `.env` to configure your providers (see [.env.example](.env.example) for the complete template):

### Switching Providers in `.env`

- **LLM & VLM Agents (`LLM_PROVIDER` / `VLM_PROVIDER`):**
  - `opencode` (default): uses `OPENCODE_API_KEY` and supports both OpenAI-compatible models (`glm-5.3-flash`, `deepseek-v4.1-flash`, `kimi-k3.1-pro`) and Google `generate-content` models (`gemini-4-argon`, `gemini-3.8-flash`).
  - `gemini`: uses `GEMINI_API_KEY` directly via Google AI Studio.
  - `offline`: heuristic parser + stub verification (no API keys required).
- **Arm 1 Image Generation (`IMAGE_PROVIDER`):**
  - `opencode` (default): uses `OPENCODE_IMAGE_MODEL` (`gemini-nano-banana-2.1`, or swap to `grok-imagine-image-2.0`).
  - `nvidia`: uses `NVIDIA_API_KEY` (`nvapi-...` from `build.nvidia.com`) and `NVIDIA_IMAGE_MODEL` (`black-forest-labs/flux-3-image-klein`).
  - `cloudflare`: uses `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_IMAGE_MODEL` (`@cf/black-forest-labs/flux-2-klein-9b`, `flux-2-dev`, `lucid-origin`, or `flux-1-schnell`).
  - `offline`: annotated placeholder PNGs.
- **Tuning variables:**
  - `LLM_TEMPERATURE=0.1`: keeps JSON extraction and VLM checklist evaluation deterministic (automatically omitted for models like `gemini-4-argon` that disallow temperature).
  - `MAX_EDIT_LOOPS=1`: max VLM-guided image-edit retry attempts when Arm 1 misses a sign or skin tone.

> **Note:** Restart `web_app.py` whenever you edit `.env`. If API keys are omitted or providers are set to `offline`, Anatomica runs in **offline demonstration mode**.

---

## 6. Running Anatomica

### Option A: Web Studio UI (Recommended)

With your virtual environment activated:

```bash
python web_app.py
```

*(On Windows without activating `.venv`, you can also run `.venv\Scripts\python.exe web_app.py`.)*

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (press `Ctrl+C` in the terminal to stop the server):
1. Choose **Mode** (`Both image and 3D`, `Image`, or `3D model`) and **LLM/VLM Model** (`GLM-5.3-Flash`, `Gemini 4 Argon`, etc.).
2. Click a preset or type a clinical prompt (e.g. `adult female with right facial droop and epiphora on the right eye, monk_4`) and submit.
3. Rotate the live 3D FLAME bust directly in the browser, compare metrics, or ask follow-up edits in the bottom chat bar.

### Option B: Interactive CLI

```bash
python main.py
```

1. **Input:** Enter a clinical patient description (e.g. `adult female patient with pale lips, yellow eyes, and runny nose`).
2. **Modality Selection:** Choose `0` for **Arm 1 (Image)** or `1` for **Arm 2 (Parametric 3D)**.

### Generated Outputs & Logs

- **Arm 1 outputs:** `results/arm1/*.png` (plus `*_attempt1.png` if edited) and `results/arm1/*.json`.
- **Arm 2 outputs:** `results/arm2/*.png`, interactive 3D `results/arm2/*.glb`, and `results/arm2/*.json`.
- **Unified runs & debug logs:** `results/runs/run_*.json` and plain-text traces in `results/logs/run_*.log`.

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
