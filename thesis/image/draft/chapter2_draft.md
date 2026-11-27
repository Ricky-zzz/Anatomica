# Chapter 2

## Review of Related Literature and Studies

This chapter reviews the technical and educational literature that anchors the comparative evaluation of diffusion-based image generation (Arm 1) against parametric 3D head modeling (Arm 2) for nursing education. It covers latent diffusion foundations, documented visual failures and skin-tone bias in AI-generated clinical imagery, parametric 3D facial modeling, vision-language model (VLM) verification limits, and synthetic patient privacy. From there, it lays out the specific research gaps, synthesizes the evidence, and establishes the theoretical framework behind the study's evaluation metrics.

---

### Related Literature

#### Latent diffusion and clinical prompt grounding

Modern text-to-image generators rely largely on latent diffusion. Rombach et al. (2022) introduced latent diffusion models, moving the iterative denoising process out of raw pixel space and into a compressed latent representation so high-resolution synthesis could run efficiently without massive compute. That architecture underpins open-weight diffusion families—including Stable Diffusion XL (SDXL) and rectified-flow / transformer diffusion variants such as FLUX.1 Schnell—that cloud inference platforms like Cloudflare Workers AI serve on low-cost or free tiers.

The core strength of diffusion is also its clinical weakness. Diffusion models learn statistical correlations between text tokens and visual patterns across vast image-caption corpora, which means they aim for what *looks* plausible rather than enforcing strict anatomical rules. Global visual cues, like a flushed face or diffuse pallor, are relatively easy for the denoiser to render. Precise local constraints are much harder. Asking a diffusion model to droop only the patient's left upper eyelid while keeping the right eye open—or to tint only the sclera yellow without turning the entire lighting warm—often breaks down because the model has no explicit geometric representation of left versus right anatomy. To give Arm 1 a fair shot without relying on unverified free-form prompting, Anatomica compiles every `TraitSchema` into a grounded clinical prompt using standardized visual descriptions and explicit unilateral contrast templates from `config/signs.json`, paired with Monk Skin Tone descriptors.

#### Visual failure in AI-generated clinical images

Published clinical evaluations confirm that plain text-to-image prompting is unreliable for teaching physical assessment.

Kumar et al. (2024) tested DALL-E 2 and Midjourney on two contrasting medical conditions: hypothyroidism and Horner syndrome. Hypothyroidism presents with symmetric, diffuse facial changes (periorbital edema, facial puffiness, coarse features), and both generators handled it reasonably well. Horner syndrome requires unilateral ptosis and anisocoria on one side of the face. Here, both tools failed consistently, outputting symmetric or anatomically garbled faces even after iterative prompt tuning. That asymmetry bottleneck is directly relevant to nursing assessment, where unilateral cranial nerve signs like ptosis and facial droop are high-stakes red flags.

Fan et al. (2023) generated synthetic faces showing clinical pathology for medical education and highlighted an obvious benefit: synthetic faces sidestep patient consent and privacy restrictions. Even so, they cautioned that generated visuals must pass expert clinical review before entering any curriculum, because subtle anatomical errors that slip past a developer or student can still teach the wrong physical cue.

Haider et al. (2025) evaluated four widely used text-to-image models (Midjourney v6.0, DALL-E 3, Gemini Ultra 1.0, and Stable Diffusion 2.0) on craniofacial anatomy illustrations. Expert reviewers showed strong inter-rater agreement (ICC = 0.858) when grading errors, yet every single model produced critical anatomical defects, including missing foramina, misplaced suture lines, and distorted neurovascular paths. For this study, Haider et al. contribute two things: clear proof that photorealistic polish does not equal anatomical fidelity, and methodological support for using structured expert checklists to grade clinical visuals.

#### Skin-tone bias in AI-generated medical imagery

Clinical sign fidelity is only half the problem; who the generated patient looks like matters just as much.

Joerg et al. (2025) analyzed 4,000 dermatology images generated across four major platforms—ChatGPT-4o, Midjourney, Stable Diffusion, and Adobe Firefly. Across all 4,000 outputs, 89.8 percent depicted light skin tones, leaving only 10.2 percent for darker skin presentations. Worse, when blinded dermatology residents inspected the images for clinical accuracy, only 15 percent were correctly identified as showing the intended condition.

O'Malley et al. (2024) ran a focused experiment on psoriasis imagery using DALL-E 3 and Midjourney. Default prompts produced a statistically significant skew toward lighter skin tones compared to population benchmarks ($p < .001$). When the researchers injected explicit demographic descriptors into the prompt pipeline, the skin-tone distribution shifted substantially closer to the target population. Default prompting will not fix demographic bias on its own; it has to be engineered into the prompt compiler.

For Philippine nursing education, these findings directly justify making skin-tone concordance a primary experimental axis across the 10-point Monk Skin Tone Scale. Arm 1 applies explicit Monk Scale demographic prompt injection (following O'Malley et al., 2024), whereas Arm 2 sets base skin tone directly as an RGB albedo value, letting the study test whether explicit prompt injection in diffusion matches deterministic albedo control in 3D.

#### Parametric 3D face modeling

Arm 2 approaches the visualization problem from geometry rather than probability. FLAME (Faces Learned with an Articulated Model and Expressions), introduced by Li et al. (2017) and released in its open version as FLAME 2023 Open (CC-BY-4.0), models human head shape, pose, and expression through linear basis vectors learned from registered 3D scans. Feed the model the same parameter vector twice and you get the exact same mesh twice. No random seed, no stochastic drift. Because the math is linear algebra over a compact mesh, offscreen rendering runs on a standard CPU via `trimesh` and `pyrender` with zero GPU requirement.

Prior text-to-3D work shows why separating geometry from diffusion texturing matters. Rowan et al. (2023) proposed Text2Face, mapping text descriptions to FLAME shape parameters through CLIP embeddings while generating facial textures via DALL-E. That hybrid design still inherits diffusion's color unreliability: if a diffusion model paints the texture map, it can still wash out pallor, miss scleral icterus, or drift away from the requested skin tone. Anatomica avoids that trap in Arm 2 by keeping both geometry and color strictly parametric—mapping clinical signs directly to region-level material tints (sclera, skin, lips, cheeks) and localized structural blendshape weights (left/right ptosis, left/right facial droop, periorbital edema). The trade-off is obvious. Arm 2 looks stylized rather than photographic. Whether nursing faculty prefer deterministic clinical clarity over photorealism is precisely what this study tests.

#### VLM-based verification of generated images

Anatomica includes an automated Vision-Language Model (VLM) verifier (`VerifierAgent`, powered by Gemini 2.5 Flash) that inspects each rendered PNG against the expected `TraitSchema` and reports present, missing, and hallucinated extra signs. Treating that VLM output as ground truth would be a mistake.

Hayes et al. (2025) introduced FineGRAIN to benchmark how well text-to-image models follow fine-grained prompts and how reliably VLM judges catch 27 distinct visual failure modes. While structured VLM evaluation outperformed older proxy scores, VLM judges still exhibited blind spots and imperfect agreement with human raters on subtle spatial and attribute errors. In Anatomica, the VLM verifier is therefore framed as a fast automated screen and audit logger—never a replacement for clinician grading. By computing Cohen's kappa ($\kappa$) between the VLM verifier and Nursing Department faculty ratings, the study treats VLM reliability as an empirical measurement rather than an untested assumption.

#### Privacy, identity leakage, and synthetic patient ethics

In the Philippines, the Data Privacy Act of 2012 (Republic Act No. 10173) classifies health information as sensitive personal data carrying strict consent and handling obligations. Using real patient photographs inside an educational HIS creates immediate legal and ethical exposure.

Even synthetic data carries risks if trained carelessly. Tian et al. (2025) built MeMa, a dataset of over 40,000 synthetic patient faces depicting medical manifestations, starting from real clinical photographs collected through hospital ethics review. Their work exposed two critical realities: first, building a fine-tuned clinical face generator requires massive consented hospital photo datasets and formal medical ethics infrastructure; second, naive diffusion pipelines risk leaking real patient identities unless specialized de-identification mechanisms are built in. Those findings directly justify Anatomica's zero-training design. No real patient photographs enter the system at any point. Inputs are faculty-authored scenario texts, outputs are synthetic renders labeled as AI-generated with full JSON audit trails, and a mandatory faculty approval gate sits between generation and student viewing.

---

### Related Studies

The core empirical studies are grouped below by the specific design or evaluation claim they support:

- **Diffusion models struggle with localized and asymmetric facial pathology.** Kumar et al. (2024) demonstrated that while symmetric conditions like hypothyroidism rendered acceptably, asymmetric signs like Horner syndrome failed consistently. Haider et al. (2025) confirmed universal structural anatomy errors across four major text-to-image models with high expert agreement (ICC = 0.858), and Fan et al. (2023) established both the privacy value and the mandatory clinical review requirement for AI-generated educational faces.
- **Skin-tone bias is severe by default and requires explicit control.** Joerg et al. (2025) documented 89.8 percent light-skin dominance and 15 percent diagnostic accuracy across 4,000 AI dermatology images, while O'Malley et al. (2024) showed that explicit demographic prompt injection significantly counters this skew—directly informing Arm 1's Monk Scale prompt injection and the study's skin-tone concordance metric.
- **Parametric 3D models offer deterministic geometry, provided color is decoupled from diffusion.** Li et al. (2017) established FLAME's expressive facial parameter space, and Rowan et al. (2023) showed text-to-FLAME feasibility while exposing the weakness of diffusion-generated textures, motivating Arm 2's deterministic albedo and material-tint mapping.
- **Automated VLM judges need human calibration.** Hayes et al. (2025) showed that VLM judges miss fine-grained visual errors on complex prompts, justifying Anatomica's dual evaluation design (VLM audit screen plus blinded nursing faculty scoring and $\kappa$ agreement testing).
- **Training custom clinical face models requires hospital-scale consented data.** Tian et al. (2025) demonstrated the institutional scale and identity-leakage risks of training on clinical face photos, validating Anatomica's API-first, zero-training architecture for a school-based HIS.

---

### Gaps in the Literature

Three clear gaps remain after reviewing the literature.

First, existing evaluations compare diffusion model against diffusion model (e.g., DALL-E vs. Midjourney vs. Stable Diffusion) within the same stochastic paradigm. None compare a diffusion image generator (Arm 1) directly against a deterministic parametric 3D head renderer (Arm 2) on the exact same clinical descriptions under one fixed agentic pipeline.

Second, clinical image evaluations in the literature center on dermatologists, ophthalmologists, or anatomy specialists rather than nursing educators. Nursing simulation asks a distinct question: does this face clearly communicate bedside assessment cues—like pallor, scleral icterus, or facial droop—well enough to teach student nurses?

Third, skin-tone concordance has not been evaluated across a 10-point Monk Skin Tone Scale inside a comparative nursing simulation visualization pipeline. Measuring whether explicit demographic prompt injection (Arm 1) keeps pace with deterministic RGB albedo mapping (Arm 2) remains untested in nursing informatics.

---

### Synthesis of the Reviewed Literature and Studies

Diffusion models produce visually convincing portraits, yet their probabilistic nature leads to symmetry bias (Kumar et al., 2024), structural errors (Haider et al., 2025), and light-skin skew (Joerg et al., 2025; O'Malley et al., 2024). Parametric 3D models like FLAME (Li et al., 2017) remove stochastic hallucination by turning skin tone, regional color tints, and facial deformations into explicit parameters—at the cost of photorealism. Meanwhile, VLM judges (Hayes et al., 2025) can screen outputs automatically but still need clinician validation, and privacy realities (Tian et al., 2025; Fan et al., 2023) rule out using real patient photos or ad-hoc model training in an undergraduate nursing platform.

Putting these threads together points straight to Anatomica's experimental design: hold the agentic parsing, expansion, and VLM verification pipeline constant, pit grounded diffusion (Arm 1) against parametric 3D rendering (Arm 2), measure per-trait fidelity and Monk Scale skin-tone concordance objectively, and let nursing faculty judge clinical plausibility and teaching usefulness.

---

### Theoretical Framework

Three learning and simulation theories explain why patient-face visualization matters and why clinical sign fidelity—not raw photorealism—is the study's primary standard.

#### NLN Jeffries Simulation Theory

Jeffries (2012) established that effective nursing simulation depends on fidelity: the alignment between learning objectives, clinical accuracy, and perceived realism. Watts et al. (2021) operationalized this in the Healthcare Simulation Standards of Best Practice, emphasizing that fidelity should be calibrated to learner level and clinical objective rather than maximized blindly. A rendered patient face acts as a physical-fidelity cue. When it depicts the right sign in the right region, it strengthens scenario realism without real patient photos or costly moulage; when it renders a symmetric face for a unilateral stroke scenario, it breaks fidelity outright. Jeffries' framework therefore defines success for both arms as accurate sign representation and teaching usefulness, even if Arm 2 looks stylized.

#### Cognitive Load Theory

Sweller's (1988) cognitive load theory separates mental effort into intrinsic load (the complexity of the clinical concept), extraneous load (unnecessary mental work caused by poor presentation), and germane load (the effort spent building clinical schemas). Reading a text-only scenario forces a novice nursing student to mentally invent what "moderate scleral jaundice" or "left-sided ptosis" looks like before they can even start clinical reasoning. That mental guesswork is pure extraneous load. Showing an accurate visual—whether photographic or parametric—removes the imagination bottleneck so working memory goes toward interpreting the patient's condition instead.

#### Cognitive Theory of Multimedia Learning

Mayer (2001) demonstrated that learners build stronger mental models from words and visuals presented together than from words alone, because dual-channel encoding improves retention and later recognition. In nursing education, pairing written assessment data with an accurate facial visual should help students recognize those same physical signs faster at the bedside. While this thesis evaluates visual fidelity and faculty-rated teaching usefulness rather than running a longitudinal student exam trial, Mayer's theory supplies the pedagogical rationale for embedding facial visualization inside an educational HIS.

#### Application in the Study

Together, these three theories map cleanly onto the evaluation rubric: Jeffries (2012) and Watts et al. (2021) anchor clinical plausibility and sign fidelity; Sweller (1988) explains why even a stylized parametric 3D render can lower extraneous load if its cues are clear; and Mayer (2001) justifies pairing visual patient faces with written nursing charts in Chansey HIS.

---

### References

Commission on Higher Education. (2017). *Policies, standards and guidelines for the Bachelor of Science in Nursing (BSN) program* (CMO No. 15, s. 2017). https://ched.gov.ph/wp-content/uploads/2017/10/CMO-15-s-2017.pdf

Fan, B. E., Chow, M., & Winkler, S. (2023). Artificial intelligence-generated facial images for medical education. *Medical Science Educator*, *34*, 5–7. https://doi.org/10.1007/s40670-023-01942-5

Haider, S. A., Prabha, S., Gomez-Cabello, C. A., Borna, S., Pressman, S. M., Genovese, A., Trabilsy, M., Galvao, A., Aziz, K. T., Murray, P. M., Parte, Y., Yu, Y., Tao, C., & Forte, A. J. (2025). A validity analysis of text-to-image generative artificial intelligence models for craniofacial anatomy illustration. *Journal of Clinical Medicine*, *14*(7), 2136. https://doi.org/10.3390/jcm14072136

Hayes, K. D., Goldblum, M., Somepalli, G., Sehwag, V., Panda, A., & Goldstein, T. (2025). FineGRAIN: Evaluating failure modes of text-to-image models with vision language model judges. *Advances in Neural Information Processing Systems*, *38*. https://doi.org/10.48550/arXiv.2512.02161

Jeffries, P. R. (Ed.). (2012). *Simulation in nursing education: From conceptualization to evaluation* (2nd ed.). National League for Nursing.

Joerg, L., Kabakova, M., Wang, J. Y., Austin, E., Cohen, M., Kurtti, A., & Jagdeo, J. (2025). AI-generated dermatologic images show deficient skin tone diversity and poor diagnostic accuracy: An experimental study. *Journal of the European Academy of Dermatology and Venereology*, *39*(12), 2134–2141. https://doi.org/10.1111/jdv.20849

Kumar, A., Burr, P., & Young, T. M. (2024). Using AI text-to-image generation to create novel illustrations for medical education: Current limitations as illustrated by hypothyroidism and Horner syndrome. *JMIR Medical Education*, *10*, e52155. https://doi.org/10.2196/52155

Li, T., Bolkart, T., Black, M. J., Li, H., & Romero, J. (2017). Learning a model of facial shape and expression from 4D scans. *ACM Transactions on Graphics*, *36*(6), Article 194. https://doi.org/10.1145/3130800.3130813

Mayer, R. E. (2001). *Multimedia learning*. Cambridge University Press.

O'Malley, A. S., Veenhuizen, M. A., & Ahmed, A. (2024). Ensuring appropriate representation in artificial intelligence–generated medical imagery: Protocol for a methodological approach to address skin tone bias. *JMIR AI*, *3*, e58275. https://doi.org/10.2196/58275

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022)*, 10684–10695. https://doi.org/10.48550/arXiv.2112.10752

Rowan, W., Huber, P., Pears, N., & Keeling, A. (2023). Text2Face: A multi-modal 3D face model. *arXiv preprint arXiv:2303.02688*. https://doi.org/10.48550/arXiv.2303.02688

Sweller, J. (1988). Cognitive load during problem solving: Effects on learning. *Cognitive Science*, *12*(2), 257–285. https://doi.org/10.1207/s15516709cog1202_4

Tian, Y., Wang, S., & Zhai, G. (2025). Medical manifestation-aware de-identification. In *Proceedings of the AAAI Conference on Artificial Intelligence*, *39*. https://doi.org/10.48550/arXiv.2412.10804

Watts, P. I., McDermott, D. S., Alinier, G., Charnetski, M., Ludlow, J., Horsley, E., Meakim, C., & Nawathe, P. A. (2021). Healthcare Simulation Standards of Best Practice: Simulation design. *Clinical Simulation in Nursing*, *58*, 14–21. https://doi.org/10.1016/j.ecns.2021.08.009
