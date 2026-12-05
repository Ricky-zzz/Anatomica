# Chapter 1

## The Problem and Its Background

### Introduction

This chapter presents the background of the study, the statement of the problem, the objectives, the significance, and the scope and limitations. At its core, the thesis asks a practical nursing informatics question: when a simulation scenario describes a patient's physical condition in text, can an automated pipeline render a patient face that actually shows those clinical signs, and which rendering modality—diffusion-based image synthesis (Arm 1) or parametric three-dimensional head rendering (Arm 2)—delivers them more faithfully for nursing simulation?

---

### Background of the Study

Philippine nursing schools train students under outcome-based education standards mandated by the Commission on Higher Education (2017), which require graduates to demonstrate safe clinical assessment before caring for real patients. Simulation does much of that heavy lifting. Students practice spotting patient deterioration, prioritizing interventions, and correlating bedside cues without risking real harm (Bambini, 2016; Jeffries, 2012). Yet building strong simulation scenarios is demanding work, and the Healthcare Simulation Standards of Best Practice expect every case to carry clear learning objectives, realistic clinical cues, and structured debriefing (Watts et al., 2021).

Even well-written scenarios share one blind spot: they live as text. An instructor writes out the patient's history, vitals, laboratory results, and physical exam notes—scleral jaundice, pale lips, periorbital edema, or a right-sided facial droop—and hands that chart to the learner. Text alone leaves a gap. Physical signs are visual by nature. Asking a nursing student who has never seen unilateral ptosis or central cyanosis on a real person to picture it from two lines of prose forces them to guess. Sourcing real clinical photographs is rarely practical either, since real patient images carry strict privacy, consent, and copyright barriers, while textbook photos seldom match the exact mix of signs, age, sex, and skin tone a case requires.

Text-to-image diffusion generators look like an easy fix until you test them on clinical signs. Kumar et al. (2024) evaluated DALL-E 2 and Midjourney on medical education illustrations for hypothyroidism and Horner syndrome. Symmetric, diffuse features like the facial puffiness of hypothyroidism rendered well enough. Horner syndrome failed consistently. Because Horner syndrome demands unilateral ptosis and anisocoria on one specific side of the face, both generators fell back into symmetric or anatomically distorted faces even after prompt tuning. Fan et al. (2023) likewise explored AI-generated facial pathology for medical education as a privacy-safe alternative to patient photos, concluding that the outputs still require expert clinical vetting before any student sees them. Haider et al. (2025) evaluated four text-to-image models (Midjourney v6.0, DALL-E 3, Gemini Ultra 1.0, and Stable Diffusion 2.0) on craniofacial anatomy; expert raters agreed strongly on the defects (ICC = 0.858), and every tested model produced serious structural errors. Plain diffusion generators make convincing portraits. They just struggle to place a localized clinical sign on the right side of the face.

Skin-tone accuracy adds a second barrier, and in Philippine nursing education it matters directly. Joerg et al. (2025) analyzed 4,000 AI-generated dermatology images across four platforms (ChatGPT-4o, Midjourney, Stable Diffusion, and Adobe Firefly) and found that 89.8 percent depicted light skin tones, while blinded dermatology residents correctly identified the intended skin condition in only 15 percent of cases. O'Malley et al. (2024) confirmed that standard prompts in DALL-E 3 and Midjourney skewed heavily toward light skin ($p < .001$ against target population demographics), and that correcting the distribution required deliberate demographic prompt engineering rather than default prompting.

Nursing informatics is left with a clear design trade-off. Diffusion models (Arm 1) generate photorealistic portraits through cloud APIs without requiring local graphics hardware, and can even pair with a Vision-Language Model (VLM) edit loop to fix missed traits, yet they remain probabilistic and susceptible to lateral inversion, artifact hallucination, and skin-tone drift. Parametric 3D head models (Arm 2), built on explicit geometric models like FLAME 2023 Open, give up photorealism in exchange for deterministic control over skin-tone albedo, age- and sex-specific craniofacial geometry, regional color tints, and localized facial deformations—all on a standard CPU. Prior studies benchmark one diffusion model against another on isolated medical images. None compare cloud diffusion rendering (with VLM-guided verification and editing) directly against native parametric 3D head rendering under one fixed agentic pipeline, evaluated across a 10-point skin-tone scale and graded by nursing faculty for simulation teaching. That is the gap addressed by **Anatomica**, a comparative patient-face rendering system and interactive studio built for integration into Chansey, an educational hospital information system (HIS).

---

### Statement of the Problem

Written nursing simulation scenarios describe visible facial signs—spanning jaundice, pallor, cyanosis, flushing, periorbital edema, diaphoresis, glassy eyes, ptosis, facial droop, rhinorrhea, and epiphora—without giving students an image of the patient. Learners have to imagine those signs from text. While text-to-image diffusion models can synthesize patient faces from prompts, they often drop localized or asymmetric signs, swap anatomical left and right sides, add unrequested visual artifacts, or drift away from target skin tones. Parametric 3D head models enforce deterministic geometry and regional color control, yet their stylized appearance may affect how realistic nursing educators find them. No controlled study has compared both rendering modalities under the same agentic pipeline for nursing simulation.

This study develops **Anatomica**, a dual-modality scenario-to-face rendering system and evaluation studio designed for Chansey HIS, and evaluates diffusion-based image rendering (Arm 1) against parametric 3D head rendering (Arm 2) while holding clinical text parsing, disease-to-sign expansion, schema normalization, and VLM verification constant. Specifically, it seeks to answer the following questions:

1. What is the per-trait fidelity of Arm 1 (diffusion-generated PNG) versus Arm 2 (parametric 3D head render), measured through trait recall rate, first-pass accuracy, edit/retry count, and hallucinated extra signs against a clinician-authored trait checklist?
2. How do Nursing Department faculty rate each rendering modality on clinical plausibility, sign fidelity, and teaching usefulness?
3. Is there a statistically significant difference between Arm 1 and Arm 2 in per-trait fidelity, faculty-rated plausibility, and skin-tone concordance across the 10-point Monk Skin Tone Scale?
4. How do the two modalities compare in operational latency, token consumption, and local hardware requirements under the same pipeline?
5. Which rendering modality is more suitable for visualizing patient facial signs in nursing simulation within Chansey HIS, and across which sign categories does each excel?

---

### Objectives of the Study

The general objective of this study is to design, implement, and comparatively evaluate a dual-modality patient-face rendering system (**Anatomica**) for nursing simulation, pitting diffusion-based image synthesis (Arm 1) against parametric 3D head modeling (Arm 2) under one fixed agentic pipeline. Specifically, this study aims to:

1. Build and validate the fixed agentic pipeline and Anatomica studio interface—combining LLM clinical trait parsing, disease-to-sign expansion, grounded Arm 1 cloud diffusion rendering with a VLM-guided edit/retry loop, Arm 2 CPU-based FLAME 2023 Open 3D rendering (exporting both frontal PNG and interactive `.glb` meshes), automated VLM checklist verification, and structured JSON/CSV telemetry logging—for integration into Chansey HIS.
2. Evaluate Arm 1 and Arm 2 on per-trait fidelity (trait recall, edit loop counts, and hallucinated extra signs against a ground-truth clinical checklist) and on Nursing Department faculty ratings of clinical plausibility and teaching usefulness (RQ1, RQ2).
3. Test whether statistically significant differences exist between Arm 1 and Arm 2 in per-trait fidelity, faculty-rated plausibility, and Monk Skin Tone Scale concordance (RQ3).
4. Benchmark end-to-end latency, LLM/VLM token consumption, and CPU/GPU hardware requirements for both modalities under realistic school deployment constraints (RQ4).
5. Recommend the more suitable rendering modality—or category-based routing strategy—for Chansey HIS simulation scenarios based on empirical evidence from Objectives 2 through 4 (RQ5).

---

### Significance of the Study

This study directly serves the educators, learners, and developers working around nursing simulation.

**Nursing Department Faculty.** Instructors gain a practical way to turn written clinical scenario descriptions into visual patient portraits without hunting for copyrighted textbook photos or risking patient privacy with clinical photographs. Disease-only inputs remain subject to instructor confirmation, and final integration into student charts sits behind a faculty approval gate so educators keep full clinical control.

**Nursing Students.** Viewing a rendered patient face showing scleral icterus, perioral cyanosis, or unilateral facial droop beside the written bedside chart bridges the gap between clinical prose and bedside recognition. Testing skin-tone concordance across the 10-point Monk Skin Tone Scale also helps ensure visual cases reflect the full range of patient complexions students encounter in Philippine clinical practice.

**Nursing Informatics Researchers and Developers.** Rather than comparing minor prompt tweaks within a single generator, this research isolates rendering modality as the experimental variable inside one fixed agentic pipeline. The Pydantic `TraitSchema`, versioned sign catalog (`config/signs.json`), VLM checklist verifier, execution trace logs, and CSV/JSON export tools provide a reproducible testbed for future multimodal clinical studies.

**Nursing Schools and Educational Institutions.** Both arms run without a local GPU—Arm 1 through remote cloud APIs and Arm 2 through CPU-based offscreen 3D mesh rendering—showing that resource-limited nursing programs can adopt visual simulation tools supporting CHED Memorandum Order No. 15, s. 2017 (Commission on Higher Education, 2017) without expensive workstation upgrades.

---

### Scope and Limitations

This study covers the design, implementation, and comparative evaluation of **Anatomica**, a Python comparative generation engine and FastAPI Web Studio architected for integration into the Faculty Scenario Builder of Chansey, an educational HIS. Both rendering arms run inside one shared pipeline: an LLM parser (`ParserAgent`) converts free-text patient descriptions into a validated `TraitSchema` (biological sex presentation, five pediatric-to-geriatric age groups spanning `infant`, `child`, `adolescent`, `adult`, and `geriatric` alongside optional continuous `age_years`, Monk skin tone `monk_1`–`monk_10`, clinical signs with severity, anatomical region, and laterality, and optional `parametric_overrides`), and also supports conversational trait refinement; an expander (`ExpanderAgent`) proposes visible signs when given disease-only inputs; the selected arm renders a 512×512 frontal PNG (and an interactive `.glb` 3D mesh for Arm 2); and a multimodal VLM verifier (`VerifierAgent`) audits the rendered PNG against the schema checklist, gates bounded self-correction, and writes paired JSON and plain-text telemetry logs.

The comparative experiment evaluates two modalities. **Arm 1 (Diffusion Image)** compiles `TraitSchema` into a grounded medical-reference portrait prompt using `config/signs.json` phrasing, viewer-perspective left/right spatial hints, negative prompt guards, and Monk-safe complexion descriptors (`MONK_SKIN_DESCRIPTORS`) before invoking cloud image APIs (supporting OpenCode Inference, NVIDIA NIM, and Cloudflare Workers AI without a local GPU). When the VLM verifier detects missing traits or a skin-tone mismatch of two or more Monk steps, the pipeline triggers a bounded VLM-guided edit or retry cycle (`max_edit_loops`). **Arm 2 (Parametric 3D Head)** runs **FLAME 2023 Open** (`flame2023_Open.pkl` with `FLAME_masks.pkl`, CC-BY-4.0) on CPU via NumPy, `trimesh`, and `pyrender` (backed by a pure-NumPy smooth vertex-normal Blinn-Phong Z-buffer rasterizer when headless environments lack an OpenGL context). It deterministically maps Monk 1–10 RGB base albedos, fixed neutral-template scale normalization, age-gated anatomical sculpting (pediatric neoteny, adult sexual dimorphism, and geriatric structural folds/furrows), frontal-visible hair silhouettes, region material tints, localized unilateral/bilateral vertex deformations, and 3D secretion geometry across all 11 cataloged signs—exporting both an interactive `.glb` asset for Three.js inspection and a frontal 512×512 PNG, with a bounded deterministic parameter-nudge retry loop (`_nudge_arm2_params`) if the VLM flags subtle sign or complexion drift. No neural models are trained or fine-tuned in this study.

Experimental evaluation uses a pre-registered stimulus set of 24 to 30 clinical scenario descriptions covering all 11 standardized signs in `config/signs.json` (version 1.1.0): color signs (`jaundice`, `pallor`, `cyanosis`, `flushing`), structural symmetric signs (`periorbital_edema`, `diaphoresis`, `glassy_eyes`), structural asymmetric signs (`ptosis`, `facial_droop`), and secretions (`rhinorrhea`, `epiphora`), balanced across sexes, age cohorts (`infant` through `geriatric`), and the 10-point Monk Skin Tone Scale, including both trait-list and disease-only inputs. Visual scope is restricted to the head and face; full-body or multi-patient ward scenes are out of scope.

Several limitations apply. First, the 24–30 scenario stimulus set and faculty rater panel come from a single nursing department, limiting broad institutional generalization. Second, raters are nursing educators rather than physicians, so ratings measure nursing-education plausibility and teaching usefulness rather than medical diagnostic accuracy. Third, Arm 1 and the LLM/VLM agents rely on external third-party cloud APIs, meaning provider model updates or rate limits can affect long-term bit-for-bit repeatability. Fourth, Arm 2 uses vertex-colored parametric geometry rather than photorealistic skin micro-textures, creating an intentional realism trade-off evaluated directly through faculty ratings. Finally, `VerifierAgent` acts as an automated screen whose reliability against human grading is measured via Cohen's kappa rather than assumed, and no student-facing face publishes inside Chansey HIS without explicit faculty approval.

---

### References

Bambini, D. (2016). Writing a simulation scenario: A step-by-step guide. *AACN Advanced Critical Care*, *27*(1), 62–70. https://doi.org/10.4037/aacnacc2016986

Commission on Higher Education. (2017). *Policies, standards and guidelines for the Bachelor of Science in Nursing (BSN) program* (CMO No. 15, s. 2017). https://ched.gov.ph/wp-content/uploads/2017/10/CMO-15-s-2017.pdf

Fan, B. E., Chow, M., & Winkler, S. (2023). Artificial intelligence-generated facial images for medical education. *Medical Science Educator*, *34*, 5–7. https://doi.org/10.1007/s40670-023-01942-5

Haider, S. A., Prabha, S., Gomez-Cabello, C. A., Borna, S., Pressman, S. M., Genovese, A., Trabilsy, M., Galvao, A., Aziz, K. T., Murray, P. M., Parte, Y., Yu, Y., Tao, C., & Forte, A. J. (2025). A validity analysis of text-to-image generative artificial intelligence models for craniofacial anatomy illustration. *Journal of Clinical Medicine*, *14*(7), 2136. https://doi.org/10.3390/jcm14072136

Jeffries, P. R. (Ed.). (2012). *Simulation in nursing education: From conceptualization to evaluation* (2nd ed.). National League for Nursing.

Joerg, L., Kabakova, M., Wang, J. Y., Austin, E., Cohen, M., Kurtti, A., & Jagdeo, J. (2025). AI-generated dermatologic images show deficient skin tone diversity and poor diagnostic accuracy: An experimental study. *Journal of the European Academy of Dermatology and Venereology*, *39*(12), 2134–2141. https://doi.org/10.1111/jdv.20849

Kumar, A., Burr, P., & Young, T. M. (2024). Using AI text-to-image generation to create novel illustrations for medical education: Current limitations as illustrated by hypothyroidism and Horner syndrome. *JMIR Medical Education*, *10*, e52155. https://doi.org/10.2196/52155

O'Malley, A. S., Veenhuizen, M. A., & Ahmed, A. (2024). Ensuring appropriate representation in artificial intelligence–generated medical imagery: Protocol for a methodological approach to address skin tone bias. *JMIR AI*, *3*, e58275. https://doi.org/10.2196/58275

Watts, P. I., McDermott, D. S., Alinier, G., Charnetski, M., Ludlow, J., Horsley, E., Meakim, C., & Nawathe, P. A. (2021). Healthcare Simulation Standards of Best Practice: Simulation design. *Clinical Simulation in Nursing*, *58*, 14–21. https://doi.org/10.1016/j.ecns.2021.08.009
