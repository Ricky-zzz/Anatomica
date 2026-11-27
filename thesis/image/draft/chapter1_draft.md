# Chapter 1

## The Problem and Its Background

### Introduction

This chapter lays out the background of the study, the statement of the problem, the objectives, the significance, and the scope and limitations. At its core, the thesis asks a practical nursing informatics question: when a clinical simulation scenario describes a patient's physical condition in text, can a generative AI pipeline render a face that actually shows those clinical signs, and which rendering approach—diffusion-based image generation (Arm 1) or a parametric three-dimensional head model (Arm 2)—does the job more faithfully for nursing education?

---

### Background of the Study

Philippine nursing schools operate under outcome-based education standards set by the Commission on Higher Education (2017), which require graduates to demonstrate safe clinical assessment before handling real patients. Simulation carries a large part of that load. Students practice recognizing deterioration, prioritizing interventions, and correlating bedside findings in a setting where mistakes do not harm anyone (Bambini, 2016; Jeffries, 2012). Yet simulation design is demanding. The Healthcare Simulation Standards of Best Practice expect every case to carry clear learning objectives, realistic clinical cues, and structured debriefing (Watts et al., 2021).

Most simulation scenarios still live as plain text. A faculty member writes out the patient's history, vital signs, lab results, and physical assessment findings—say, scleral jaundice, pale lips, periorbital edema, or a left-sided facial droop—and hands that chart to the student. Text alone leaves a gap. Physical signs are visual by nature, and asking a nursing student who has never seen unilateral ptosis or central cyanosis on a real patient to picture it from two lines of prose forces them to guess. Sourcing real clinical photographs is not a clean fix either, because real patient images bring strict privacy, consent, and copyright barriers, while textbook stock photos rarely match the exact combination of signs, age, sex, and skin tone a faculty member wrote into a case.

Generative text-to-image models look like an obvious shortcut, until you test them on actual clinical signs. Kumar et al. (2024) evaluated DALL-E 2 and Midjourney on medical education illustrations for hypothyroidism and Horner syndrome. Symmetric, generalized traits like the facial puffiness of hypothyroidism came out passably enough. Horner syndrome did not. Because Horner syndrome requires unilateral ptosis and anisocoria on one side of the face, both models failed repeatedly, collapsing back into symmetric or anatomically distorted faces even after prompt adjustments. Fan et al. (2023) similarly explored AI-generated facial pathology for medical education as a privacy-safe alternative to patient photos, noting its promise while warning that clinical experts still have to vet outputs before students ever see them. Haider et al. (2025) pushed this further by testing four major text-to-image models (Midjourney v6.0, DALL-E 3, Gemini Ultra 1.0, and Stable Diffusion 2.0) on craniofacial anatomy; expert reviewers strongly agreed on what was wrong (ICC = 0.858), and every single model produced serious structural flaws. Plain image generators make convincing portraits. They just do not reliably put the right clinical sign in the right anatomical spot, especially when the sign is one-sided.

Skin tone is a separate problem, and in Philippine nursing education it cannot be brushed aside. Joerg et al. (2025) examined 4,000 dermatology images produced across four text-to-image platforms (ChatGPT-4o, Midjourney, Stable Diffusion, and Adobe Firefly) and found that 89.8 percent depicted light skin tones, while blinded dermatology residents could only identify the intended skin condition in 15 percent of cases. O'Malley et al. (2024) showed that standard prompts in DALL-E 3 and Midjourney skewed heavily toward lighter skin ($p < .001$ against expected population demographics), and that shifting the output toward realistic representation required deliberate demographic prompt injection rather than default prompting.

That leaves nursing informatics with an open engineering question. Diffusion models (Arm 1) produce photorealistic images from text, even on free-tier cloud inference, but they remain stochastic and prone to symmetry bias, hallucinated artifacts, and skin-tone drift. Parametric 3D head models (Arm 2), built on explicit mathematical geometry like FLAME, trade photorealism for deterministic control over regional color tints, skin-tone albedo, and localized facial deformation—without needing a local GPU. Existing studies benchmark one diffusion model against another on isolated medical specialties. None have put diffusion image generation directly against a parametric 3D head renderer inside one fixed agentic pipeline, tested on the same nursing scenario descriptions across a 10-point skin-tone scale, and evaluated by nursing faculty for teaching usefulness. That is the gap this study addresses through **Anatomica**, a comparative patient-face generation engine designed for integration into Chansey, an educational hospital information system (HIS).

---

### Statement of the Problem

Written nursing simulation scenarios describe visible clinical signs—such as jaundice, pallor, cyanosis, facial flushing, periorbital edema, ptosis, facial droop, and rhinorrhea—without giving students a visual of the patient. Learners have to imagine those signs from text alone. While generative AI can synthesize patient faces from descriptions, standard text-to-image diffusion models frequently miss localized or asymmetric signs, add unrequested visual artifacts, and default to light skin tones. Parametric 3D head models offer deterministic control over region tints and structural deformations, yet their stylized appearance may affect perceived clinical plausibility. No controlled comparison has evaluated both rendering modalities under the same agentic pipeline for nursing education.

This study develops **Anatomica**, a comparative scenario-to-face generation pipeline designed for the Faculty Scenario Builder of Chansey HIS, and evaluates diffusion-based image generation (Arm 1) against parametric 3D head rendering (Arm 2) while holding all upstream parsing, expansion, and verification constant. Specifically, it answers the following questions:

1. What is the per-trait fidelity of Arm 1 (diffusion-generated PNG) versus Arm 2 (parametric 3D head render), measured through trait recall rate and count of hallucinated extra signs against a clinician-authored trait checklist?
2. How do Nursing Department faculty rate each rendering modality on clinical plausibility, sign fidelity, and teaching usefulness?
3. Is there a statistically significant difference between Arm 1 and Arm 2 in per-trait fidelity, faculty-rated plausibility, and skin-tone fidelity across the 10-point Monk Skin Tone Scale?
4. How do the two modalities compare in operational latency, API/token cost, and local hardware requirements under the same pipeline?
5. Which rendering modality is more suitable for patient face visualization in nursing simulation education within Chansey HIS, and under what sign categories does each perform best?

---

### Objectives of the Study

The general objective of this study is to design, implement, and comparatively evaluate a dual-modality patient-face generation pipeline (Anatomica) for nursing education, comparing diffusion image synthesis (Arm 1) against parametric 3D head rendering (Arm 2) under a single constant agentic workflow. Specifically, the study aims to:

1. Design and build the constant agentic pipeline—comprising an LLM-based clinical trait parser, an instructor-confirmed disease-to-sign expander, interchangeable Arm 1 (Cloudflare Workers AI diffusion) and Arm 2 (FLAME 2023 Open parametric 3D) renderers, a VLM-based trait verifier, and structured JSON audit logging—structured for integration with Chansey HIS.
2. Evaluate Arm 1 and Arm 2 on per-trait fidelity (trait recall and hallucinated extra signs against a ground-truth clinical checklist) and on Nursing Department faculty ratings of clinical plausibility and teaching usefulness (RQ1, RQ2).
3. Test whether statistically significant differences exist between Arm 1 and Arm 2 on per-trait fidelity, faculty-rated plausibility, and Monk Skin Tone Scale concordance (RQ3).
4. Benchmark operational latency, API/token cost, and CPU/GPU hardware requirements for both modalities under realistic classroom deployment constraints (RQ4).
5. Recommend the more suitable rendering modality—or sign-category routing strategy—for patient visualization in Chansey HIS based on empirical evidence from Objectives 2 through 4 (RQ5).

---

### Significance of the Study

This study matters most to the people who actually build and use nursing simulations.

**Nursing Department Faculty.** Instructors gain a structured way to turn their own written patient descriptions into visual teaching aids without hunting for copyrighted textbook photos or risking patient privacy with real clinical photographs. Because disease-only inputs require instructor confirmation and every rendered face sits behind a faculty approval gate, clinical control stays with the educator.

**Nursing Students.** Seeing a patient face with scleral icterus, perioral cyanosis, or unilateral ptosis alongside the written chart bridges the gap between textbook terminology and bedside observation. Measuring skin-tone concordance across the full 10-point Monk Skin Tone Scale also ensures that visual training reflects the diverse patient population Filipino nursing students encounter in clinical practice.

**Nursing Informatics Researchers and Developers.** Rather than comparing two competing prompt tricks on the same diffusion engine, this study isolates rendering modality as the independent variable under a fixed agentic pipeline. The Pydantic trait schema, grounded sign catalog (`signs.json`), VLM verification checklist, and JSON audit trails provide a reproducible baseline that future researchers can extend or fine-tune once enough instructor-approved faces are collected.

**Nursing Schools and Educational Institutions.** Both arms are engineered to run without an on-site GPU—Arm 1 through free-tier cloud inference and Arm 2 through CPU-based offscreen 3D rendering—showing that resource-constrained nursing programs can adopt visual simulation tools that support CHED Memorandum Order No. 15, s. 2017 (Commission on Higher Education, 2017) without heavy hardware investments.

---

### Scope and Limitations

This study covers the design, implementation, and experimental evaluation of **Anatomica**, a comparative patient-face generation engine built in Python and architected for integration into the Faculty Scenario Builder of Chansey, a Laravel-based educational HIS. Both experimental arms share one constant agentic pipeline: a text LLM parses free-text scenario descriptions into a validated `TraitSchema` (sex, age group, Monk skin tone 1–10, and clinical signs with severity, region, and laterality); an expander proposes visible signs for disease-only inputs subject to faculty confirmation; the selected rendering arm produces a 512×512 PNG output; and a vision-language model (VLM) verifier audits the rendered image against the expected trait checklist and logs the result to JSON.

The comparative experiment evaluates two modalities. **Arm 1 (Diffusion Image)** compiles the `TraitSchema` into a grounded clinical photography prompt—pulling standardized visual phrasing and unilateral contrast templates from `config/signs.json` along with explicit Monk Skin Tone descriptors—and generates a PNG via Cloudflare Workers AI (open-weight FLUX.1 Schnell or SDXL). **Arm 2 (Parametric 3D Head)** maps the same `TraitSchema` deterministically to Monk RGB base albedo, per-region material tint intensities, and unilateral or bilateral structural blendshape weights on the FLAME 2023 Open head model (CC-BY-4.0), rendered offscreen on CPU. Both arms use API-based LLM/VLM services (OpenCode Go for text parsing/expansion and Google AI Studio Gemini 2.5 Flash for VLM verification, with offline heuristic fallbacks for local testing). No neural network training or fine-tuning is performed in this study.

The evaluation uses a pre-registered stimulus set of 24 to 30 scenario descriptions spanning four sign categories in the catalog: color signs (jaundice, pallor, cyanosis, facial flushing), structural symmetric signs (periorbital edema, diaphoresis, glassy eyes), structural asymmetric signs (ptosis, facial droop), and secretions (rhinorrhea, epiphora), balanced across biological sex presentations and the 10-point Monk Skin Tone Scale. Visual scope is limited strictly to the head and face; full-body rendering and whole-ward scenes are excluded.

Several limitations bound these findings. First, the stimulus set (24 to 30 scenarios) and faculty rater pool come from a single nursing department, so results may not generalize to every clinical specialty or sign catalog. Second, evaluators are nursing faculty rather than licensed physicians; the study measures nursing-education plausibility and teaching usefulness, not diagnostic accuracy. Third, Arm 1 relies on hosted third-party cloud inference, meaning future model updates or rate-limit changes by the provider can affect exact reproducibility. Fourth, Arm 2's parametric implementation prioritizes deterministic mapping of core color and structural signs (jaundice, pallor, cyanosis, flushing, ptosis, facial droop, and periorbital edema); surface secretions and subtle ocular cues (such as rhinorrhea, epiphora, diaphoresis, and glassy eyes) and custom unilateral blendshapes depend on mesh asset availability and a planned go/no-go validation spike. Finally, the system never publishes faces autonomously—every output remains an unapproved preview until faculty review and approve it.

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
