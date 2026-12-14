# Chapter 2

## Review of Related Literature and Studies

This chapter reviews the technical and educational literature supporting the comparative evaluation of diffusion-based image synthesis (Arm 1) against parametric 3D head modeling (Arm 2) for nursing simulation. It examines latent diffusion and instruction-guided editing, clinical sign failures in text-to-image models, skin-tone bias, parametric 3D facial modeling, Vision-Language Model (VLM) verification limits, and synthetic patient privacy. From there, it groups the core empirical studies, identifies three research gaps, synthesizes the evidence, and establishes the theoretical framework behind the study's evaluation criteria.

---

### Related Literature

#### Latent diffusion, prompt grounding, and instruction-based editing

Modern image generators rely primarily on latent diffusion and related flow-based generative architectures. Rombach et al. (2022) introduced latent diffusion models, compressing images into a lower-dimensional latent space before executing iterative denoising so high-resolution synthesis becomes computationally practical. That foundation underpins contemporary cloud-served models—such as FLUX variants (served via Cloudflare Workers AI and NVIDIA NIM) and multimodal image synthesis endpoints (served via OpenCode Inference)—that generate clinical portraits without local GPU hardware.

Diffusion models optimize statistical plausibility given a text prompt rather than enforcing hard geometric constraints. Global visual cues, such as diffuse facial flushing or pallor, match common statistical patterns and tend to appear reliably. Localized asymmetric constraints are much harder. Asking a generator to droop only the patient's left upper eyelid—which sits on the *viewer's right* side of a frontal photograph—frequently causes lateral reversal or bilateral symmetry collapse because the generator holds no explicit anatomical coordinate frame.

When a single-shot render drops a requested trait or drifts in complexion, instruction-based image editing offers a structured second chance. Brooks et al. (2023) introduced InstructPix2Pix, demonstrating that conditioning a diffusion model on an existing image alongside a targeted text edit instruction can modify specific visual attributes while keeping the rest of the portrait intact. Anatomica applies that same principle in Arm 1: it first grounds prompts using standardized `config/signs.json` descriptions, viewer-perspective left/right phrasing, negative prompt exclusions, and Monk-safe visual descriptors (`MONK_SKIN_DESCRIPTORS`, avoiding the literal word `"monk"` to prevent attire hallucinations). When `VerifierAgent` catches a missing sign or major skin-tone drift, the pipeline feeds the initial image back into an instruction-guided `image_edit` pass (or re-emphasized retry on non-editing models) to test whether iterative correction closes the fidelity gap.

#### Visual failure in AI-generated clinical images

Empirical evaluations in medical education show why plain prompting cannot be trusted blindly.

Kumar et al. (2024) tested DALL-E 2 and Midjourney on medical illustrations for hypothyroidism and Horner syndrome. Hypothyroidism presents with symmetric, generalized facial features (puffiness, periorbital edema), and both tools rendered it passably. Horner syndrome demands unilateral ptosis and anisocoria on one side of the face. Both models failed repeatedly, collapsing back into symmetric or anatomically distorted outputs even after careful prompt refinement. That asymmetry bottleneck directly mirrors nursing neuro-assessment scenarios like stroke and Bell's palsy.

Fan et al. (2023) explored AI-generated facial pathology for medical education as a privacy-safe substitute for real patient photos. While promising for avoiding consent barriers, they warned that subtle anatomical distortions must be caught by clinical experts before learners ever see the visuals.

Haider et al. (2025) tested four prominent text-to-image systems (Midjourney v6.0, DALL-E 3, Gemini Ultra 1.0, and Stable Diffusion 2.0) on craniofacial anatomy illustrations. Expert reviewers showed strong inter-rater reliability (ICC = 0.858) when grading errors, and every single tested generator exhibited serious structural flaws across foramina, suture lines, and neurovascular paths. Photorealistic polish clearly does not guarantee clinical accuracy, and structured clinician checklists remain essential for grading generated anatomy.

#### Skin-tone bias in AI-generated medical imagery

Clinical sign accuracy is only half of visual validity; demographic skin-tone fidelity matters just as much.

Joerg et al. (2025) analyzed 4,000 dermatology images across four platforms (ChatGPT-4o, Midjourney, Stable Diffusion, and Adobe Firefly). Across all 4,000 generated images, 89.8 percent showed light skin tones, leaving only 10.2 percent for darker skin presentations. Under blinded review by dermatology residents, only 15 percent of the images were accurately identified as depicting the target condition.

O'Malley et al. (2024) tested DALL-E 3 and Midjourney on psoriasis imagery and measured a statistically significant skew toward lighter skin ($p < .001$ compared with target demographic distributions). Injecting explicit demographic descriptors into the prompt pipeline shifted generated outputs substantially closer to the expected population mix. Default prompting leaves darker complexions underrepresented; skin tone has to be conditioned deliberately.

For nursing simulation in the Philippines, these studies justify treating Monk Skin Tone Scale concordance (`monk_1`–`monk_10`) as a primary experimental variable. Arm 1 relies on explicit Fitzpatrick/complexion prompt injection (`MONK_SKIN_DESCRIPTORS`) and VLM-triggered correction, while Arm 2 sets skin tone directly as an RGB vertex albedo parameter on a 3D mesh—allowing a direct empirical comparison between probabilistic prompt control and deterministic color assignment.

#### Parametric 3D face modeling

Arm 2 shifts the rendering problem from probabilistic pixel sampling to explicit 3D geometry. FLAME (Faces Learned with an Articulated Model and Expressions), introduced by Li et al. (2017) and distributed in its open release as FLAME 2023 Open (CC-BY-4.0), represents human heads through a 5,023-vertex base template ($\bar{T}$), 300 identity shape principal components and 100 expression components (`shapedirs`), articulated pose blendshapes (`posedirs`), and 14 semantic anatomical vertex masks (`FLAME_masks.pkl`). Given identical inputs, the mesh and vertex colors compute identically every time—no random seed, no stochastic hallucination, and no cloud image-generation cost. Because vertex manipulation and offscreen 3-point clinical rendering via `trimesh`, `pyrender`, and a pure-NumPy smooth vertex-normal Blinn-Phong Z-buffer fallback rely on standard CPU linear algebra, Arm 2 runs without a local GPU and exports both a frontal PNG and an interactive `.glb` mesh viewable in Three.js.

Prior text-to-3D studies highlight two critical requirements for clinical 3D rendering: decoupling surface pigmentation from diffusion and overcoming the demographic uniformity of a single neutral base template. Rowan et al. (2023) proposed Text2Face, mapping text prompts to FLAME shape vectors via CLIP embeddings while relying on DALL-E outputs to texture the face. Whenever texture painting returns to a diffusion generator, color signs like scleral icterus, lip pallor, or skin tone remain vulnerable to stochastic drift. Furthermore, because `flame2023_Open.pkl` ships a single gender-neutral base template (`v_template`) whose first principal component ($PC_0$) is dominated by overall head scale, naive height normalization cancels out demographic shape variance across age and sex. Anatomica resolves both limitations deterministically on the single CC-BY-4.0 FLAME base: scale normalization is locked to the neutral template height, and three age-gated post-scale anatomical sculpt passes layer pediatric neoteny (cranial vault doming, lower-face vertical compression, buccal cheek fullness, and enlarged iris-to-sclera ratios for `infant` and `child` cohorts), maturity-gated sexual dimorphism (mandibular gonial flare, chin projection, supraorbital brow bossing, and neck breadth for males versus zygomatic fullness and softer jaw taper for females), and geriatric structural aging (nasolabial and marionette fold grooves, jowl ptosis, infraorbital tear troughs, Crow's feet, and transverse/glabellar forehead furrows), paired with frontal-visible hair silhouettes. On the surface, Monk 1–10 palettes set exact base RGB albedos; vertex-mask blending paints jaundice, pallor, cyanosis, and cheek flushing; localized vertex displacements form ptosis, facial droop, and periorbital edema; and discrete geometric droplets/beads represent diaphoresis, rhinorrhea, and epiphora. The trade-off is clear. Arm 2 produces stylized vertex-colored geometry rather than photographic skin. Whether nursing faculty value deterministic sign and demographic clarity over photographic texture is the core empirical question.

#### VLM-based verification of generated images

Anatomica incorporates `VerifierAgent` (powered by multimodal VLMs via OpenCode Inference or Google Gemini) to audit each rendered PNG against the expected `TraitSchema`, flagging missing signs, unrequested hallucinations, and skin-tone drift—and gating bounded self-correction across both modalities (triggering instruction-guided `image_edit` or prompt retry in Arm 1, and deterministic parameter nudging via `_nudge_arm2_params` in Arm 2). Yet automated VLM judges are not ground truth.

Hayes et al. (2025) introduced FineGRAIN to benchmark text-to-image models across 27 fine-grained failure modes alongside VLM judges evaluating prompt adherence. Although structured VLM evaluation outperformed coarse proxy scores, VLM judges still suffered blind spots on nuanced spatial and attribute checks. Anatomica therefore treats `VerifierAgent` as a fast automated screen and telemetry logger rather than an unverified oracle. By computing Cohen's kappa ($\kappa$) between `VerifierAgent` outputs and blinded Nursing Department faculty evaluations, the study measures VLM reliability empirically.

#### Privacy, identity leakage, and synthetic patient ethics

Under the Philippine Data Privacy Act of 2012 (Republic Act No. 10173), patient medical information and identifiable clinical photographs carry strict consent and security obligations. Using real hospital patient portraits inside an undergraduate educational HIS creates unacceptable privacy risk.

Training custom generative models on clinical faces introduces similar hurdles. Tian et al. (2025) built MeMa, a dataset of over 40,000 synthetic medical patient faces regenerated from consented hospital photographs, and found that naive diffusion setups risked leaking real training identities unless dedicated de-identification steps were added. Their study underscores two practical constraints: fine-tuning medical face generators demands massive hospital-approved photo corpora, and identity privacy must be engineered deliberately. Anatomica avoids real patient photography completely. Inputs come solely from synthetic scenario text, no model training occurs on clinical photos, and every generated visual stays strictly synthetic and subject to faculty approval inside Chansey HIS.

---

### Related Studies

The reviewed empirical studies anchor five concrete decisions in Anatomica:

- **Diffusion models fail frequently on localized and asymmetric clinical signs.** Kumar et al. (2024) documented repeated failures on unilateral Horner syndrome versus symmetric hypothyroidism; Haider et al. (2025) confirmed structural errors across four major generators alongside strong expert rater agreement (ICC = 0.858); and Fan et al. (2023) reinforced the requirement for clinical review before student exposure.
- **Instruction-based editing offers a structured recovery path for diffusion.** Brooks et al. (2023) established image-conditioned text editing, directly informing Arm 1's bounded VLM-guided `image_edit` retry loop.
- **Default diffusion exhibits severe light-skin bias.** Joerg et al. (2025) quantified 89.8 percent light-skin dominance and 15 percent clinical identification accuracy across 4,000 images, while O'Malley et al. (2024) demonstrated that explicit demographic prompt injection shifts representations closer to target populations—motivating Arm 1's `MONK_SKIN_DESCRIPTORS` injection and the study's Monk 1–10 concordance metric.
- **Parametric 3D faces provide deterministic geometry once texture diffusion is removed.** Li et al. (2017) established FLAME's articulated facial model, and Rowan et al. (2023) exposed the risk of diffusion-generated textures in Text2Face, guiding Arm 2's fully deterministic vertex-color, tint, and blendshape design.
- **Automated VLM screens require human calibration, and training requires large consented datasets.** Hayes et al. (2025) demonstrated bounded VLM-human agreement on fine-grained visual errors, justifying $\kappa$ validation against nursing faculty, while Tian et al. (2025) justified Anatomica's zero-training, synthetic-only architecture.

---

### Gaps in the Literature

Three gaps stand out across the reviewed work.

First, prior benchmarks compare one text-to-image diffusion model against another within the same stochastic paradigm. None pit cloud diffusion synthesis (even with grounded prompts and a VLM-guided edit/retry loop) directly against a deterministic FLAME 2023 Open parametric 3D renderer using identical scenario schemas inside one constant agentic pipeline.

Second, existing clinical image studies rely on dermatologists, ophthalmologists, or anatomy specialists rather than nursing educators. Nursing simulation asks whether a face clearly conveys bedside assessment cues—jaundice, pallor, cyanosis, ptosis, facial droop, edema, or secretions—for student clinical training.

Third, skin-tone concordance across the full 10-point Monk Skin Tone Scale has not been tested between demographic prompt injection in diffusion and explicit RGB vertex albedo in parametric 3D within a nursing simulation system.

---

### Synthesis of the Reviewed Literature and Studies

Probabilistic diffusion generators create realistic faces yet remain vulnerable to asymmetry breakdown (Kumar et al., 2024), anatomical inaccuracies (Haider et al., 2025), and light-skin bias (Joerg et al., 2025; O'Malley et al., 2024). Even with grounded prompts and instruction-guided editing loops (Brooks et al., 2023), diffusion outputs vary by seed and consume multi-attempt inference time and tokens. Parametric 3D head models based on FLAME (Li et al., 2017) trade photorealism for zero-hallucination deterministic control over geometry and pigmentation, avoiding the diffusion-texture pitfalls seen in Text2Face (Rowan et al., 2023). Meanwhile, VLM verifiers (Hayes et al., 2025) can catch obvious misses automatically but still require calibration against human educators, and privacy constraints (Tian et al., 2025; Fan et al., 2023) keep the pipeline strictly synthetic and instructor-gated.

Together, these findings point directly to Anatomica's controlled experimental design: hold parsing, expansion, and VLM verification constant, compare grounded/edited diffusion (Arm 1) against deterministic FLAME 3D rendering (Arm 2), and evaluate both using objective trait/skin-tone metrics, operational telemetry, and blinded nursing faculty ratings.

---

### Theoretical Framework

Three educational and simulation theories explain why rendering accurate facial signs matters and why sign fidelity—not raw photorealism—is the study's central measure of success.

#### NLN Jeffries Simulation Theory

Jeffries (2012) established that effective clinical simulation depends on fidelity: aligning learning objectives, clinical accuracy, and realism so learners acquire reliable clinical patterns. Watts et al. (2021) reinforced in the Healthcare Simulation Standards of Best Practice that fidelity should match educational goals rather than pursue cosmetic realism for its own sake. A rendered patient face acts as a physical-fidelity artifact. When scleral jaundice or left-sided ptosis appears clearly in the right region, it strengthens simulation fidelity without patient privacy issues or physical moulage. When an asymmetric stroke scenario renders a symmetric smile, fidelity fails regardless of photographic detail. Jeffries' framework therefore defines success for both Arm 1 and Arm 2 through sign accuracy and teaching usefulness.

#### Cognitive Load Theory

Sweller's (1988) cognitive load theory distinguishes intrinsic load (task complexity), extraneous load (unnecessary mental effort caused by presentation format), and germane load (schema building). Reading a text-only scenario forces a novice nursing student to mentally invent what "moderate scleral icterus" or "right facial droop" looks like before clinical reasoning can even begin. That guesswork adds pure extraneous load. Displaying a clear visual face—whether photorealistic or stylized 3D—removes the mental visualization step so working memory goes toward clinical interpretation.

#### Cognitive Theory of Multimedia Learning

Mayer (2001) demonstrated that learners retain and transfer knowledge better from coordinated words and visuals than from prose alone, because dual-channel processing strengthens mental model retrieval. Pairing bedside nursing charts with accurate facial visuals should help students recognize those clinical signs faster during real clinical rotations. While this thesis measures visual fidelity and faculty-rated teaching usefulness rather than running a longitudinal student exam experiment, Mayer's theory provides the pedagogical rationale for embedding visual faces inside Chansey HIS.

#### Application in the Study

These three theories map directly to the evaluation dimensions. Jeffries (2012) defines simulation fidelity as alignment between objectives, cues, and realism, which anchors clinical plausibility and sign fidelity. Watts et al. (2021) operationalizes that foundation into testable simulation-design criteria applied during evaluation. Sweller (1988) explains how even a stylized FLAME 3D face reduces extraneous load when cues are unambiguous. Mayer (2001) justifies integrating visual patient representations alongside written scenario charts in Chansey HIS.

---

### References

Brooks, T., Holynski, A., & Efros, A. A. (2023). InstructPix2Pix: Learning to follow image editing instructions. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023)*, 18392–18402. https://doi.org/10.1109/CVPR52729.2023.01764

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

Republic Act No. 10173. (2012). *An Act Protecting Individual Personal Information in Information and Communications Systems in the Government and the Private Sector, Creating for This Purpose a National Privacy Commission, and for Other Purposes* [Data Privacy Act of 2012]. Official Gazette of the Republic of the Philippines. https://www.officialgazette.gov.ph/2012/08/15/republic-act-no-10173/

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2022)*, 10684–10695. https://doi.org/10.48550/arXiv.2112.10752

Rowan, W., Huber, P., Pears, N., & Keeling, A. (2023). Text2Face: A multi-modal 3D face model. *arXiv preprint arXiv:2303.02688*. https://doi.org/10.48550/arXiv.2303.02688

Sweller, J. (1988). Cognitive load during problem solving: Effects on learning. *Cognitive Science*, *12*(2), 257–285. https://doi.org/10.1207/s15516709cog1202_4

Tian, Y., Wang, S., & Zhai, G. (2025). Medical manifestation-aware de-identification. In *Proceedings of the AAAI Conference on Artificial Intelligence*, *39*. https://doi.org/10.48550/arXiv.2412.10804

Watts, P. I., McDermott, D. S., Alinier, G., Charnetski, M., Ludlow, J., Horsley, E., Meakim, C., & Nawathe, P. A. (2021). Healthcare Simulation Standards of Best Practice: Simulation design. *Clinical Simulation in Nursing*, *58*, 14–21. https://doi.org/10.1016/j.ecns.2021.08.009
