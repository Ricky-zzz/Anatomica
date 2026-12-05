# Arm 2 3D — To Consider AFTER Pre-Oral (Dec 12)

> Single-base FLAME 2023 Open is locked for pre-oral. Do NOT swap bases before defense.
> Revisit these only if Dr. Evan / panel asks for more realism or stronger demographics.

## Status locked for pre-oral
- Base: `assets/flame/flame2023_Open.pkl` neutral template (CC-BY-4.0) + `FLAME_masks.pkl`
- Demographics: code sculpt in `src/renderers/parametric.py`
  (`_apply_dimorphic_sculpt` ~2x jaw/chin/brow, `_apply_neoteny_sculpt`,
  `_apply_geriatric_sculpt` + Crow's feet, frontal hair at x≈±0.40, bun Y≈1.05)
- Validate: `.venv\Scripts\python.exe scripts/validate_archetypes.py`
  → `results/archetypes/grid.png` + `metrics.json` (jaw M>F, infant cranium high)
- Arm 1 stays prompt-engineering only (Nano Banana). No Arm 2 texture diffusion.

## 1. Multi-base FLAME (male / female / infant templates)
- What: acquire FLAME 2020 `male_model.pkl` + `female_model.pkl` (same 5023 topology, lerpable) + infant/SMIL template.
- Pros: real gendered bone priors instead of hand sculpt; infant skull proportions free.
- Cons: NOT CC-BY-4.0 — needs MPI registration, breaks reproducibility story in Chapter 3;
  must rewrite all `FLAME_masks.pkl` clinical-sign code for 2–3 templates; infant topology may differ.
- Cost: ~1 week + license paperwork. Only if panel demands "why single neutral template?"
- Thesis slot: Chapter 5 Future Work ("gendered priors").

## 2. Switch 3DMM base (Basel Face Model 2019 / LSFM / FaceWarehouse)
- What: BFM 2019 has regressed age/gender/height/weight sliders + high-res texture model.
- Pros: best demographic sliders out of the box; texture helps aging (spots, wrinkles).
- Cons: research-license application; new loader/topology (not 5023); every mask
  (`lips/nose/forehead/scalp/eyeballs`) + jaundice/pallor/ptosis/droop code must be re-authored;
  heavier assets; 1–2 weeks minimum, high pre-oral risk.
- Thesis slot: Future Work, with MeMa-style "train-later" justification.

## 3. Blender-authored archetype deltas (full D)
- What: load FLAME mesh in Blender → sculpt 6 targets
  (infant, child M/F, adult M/F, geriatric M/F) with Multires → export delta `.npy`
  to `assets/flame/archetypes/` → runtime lerp by `age_years` + sex.
- Pros: artist control for jaw/chin/wrinkles; still CPU + deterministic at runtime;
  nice thesis story ("clinician-validated archetype sculpts").
- Cons: Blender time + skill learning; need Dr. Evan sign-off per archetype or it looks arbitrary.
- Lite version (DONE pre-oral): NumPy sculpt functions ARE the archetypes; baking `.npy`
  is optional caching. Full Blender pass only if time after pre-oral.
- Cost: ~3–5 days sculpt + validation grid.

## 4. Hybrid texture — diffusion albedo for 3D (use sparingly)
- What: pre-generate 6 albedo textures once with Nano Banana / Flux (per age/gender),
  reuse deterministically in Arm 2. Geometry stays parametric.
- Pros: biggest realism jump for wrinkles, spots, lip color.
- Cons: blurs Arm 1 vs Arm 2 purity — panel will ask "is your 3D still parametric?";
  must disclose as pre-baked texture, keep geometry deterministic. Do NOT do before pre-oral.
- Thesis slot: Chapter 5 ("pre-baked albedo, geometry unchanged").

## 5. Blender / 3D-skills MCP (poly assets, not base swap)
- Worth it: hair cards, eyelashes, teeth, wrinkle normal maps as static poly assets.
  Cheap, no base change, big frontal payoff.
- Not worth it pre-oral: full head rebuild in Blender, rigging, or switching renderer to Blender Cycles.
  Keep `trimesh` + `pyrender` + CPU fallback.

## Decision rule after pre-oral
1. If Dr. Evan says "demographics read fine" → do nothing, spend time on signs + Chapter 4 stats.
2. If "still looks same" → do #3 (Blender deltas) first, then #1 if needed.
3. If panel demands realism → propose #4 (pre-baked albedo) as controlled extension, never live diffusion in Arm 2.
4. Never do #2 before thesis submission unless adviser explicitly orders a base change.
