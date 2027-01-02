"""Anatomica Plan 2 (Phase 6) — Production ICT-FaceKit v3 scene assembler & GLB exporter.

Assembles all Phases 1-6 components into one deterministic, zero-drift `trimesh.Scene`
and exports a compact GLB 2.0 binary with:
  - Phase 1: MIT USC-ICT/ICT-FaceKit 26,719-vertex unified studio topology
  - Phase 2: Natural Light-Stage demographics, ethnicity, BMI & pediatric/geriatric sculpts
  - Phase 3: Dedicated 2K M_Face + 1K M_BackHead PBR textures, CIELAB Monk 1-10 lock & SSS params
  - Phase 4: Alive game eyes, fuller lower brows, smoothed strand hair & fitted clinical shirt bust
  - Phase 5: All 11 standardized signs, 5 open-ended custom_cues & skin-conforming wet films
  - Phase 6: All 15 native FACS exam morph targets (including gaze + severity + pupil dilation)
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from src.renderers.flame.export import export_glb_with_extras
from src.renderers.flame.model import MONK_PALETTE
from src.renderers.flame.skin_pbr import lab_to_srgb, srgb_to_lab
from src.renderers.ict.attachments import (
    ICT_BEARD_MESH_STYLES,
    _apply_beard_clearance_cm,
    _apply_hair_clearance_cm,
    _compute_groom_blended_normals,
    _compute_smooth_normals,
    _load_tinted_hair_maps,
    build_ict_shirt_bust,
    ict_attachments_available,
    load_ict_attachment,
)
from src.renderers.ict.eyes_oral import (
    extract_cornea_cap_submesh,
    infer_eye_color,
    infer_hair_appearance,
    make_ict_eye_blend_texture,
    make_ict_eye_occlusion_texture,
    make_ict_eyelash_texture,
    make_ict_gums_tongue_texture,
    make_ict_iris_texture,
    make_ict_lacrimal_texture,
    make_ict_sclera_texture,
    make_ict_teeth_texture,
)
from src.renderers.ict.expressions import (
    ICT_MORPH_TARGET_NAMES,
    build_ict_canonical_morphs_cm,
    build_ict_clinical_animation_profile,
    compute_ict_scene_morph_targets,
)
from src.renderers.ict.model import (
    ICTModel,
    _make_backhead_skin_with_dark_cavities,
    _make_solid_skin_image,
    load_ict_model,
)
from src.renderers.ict.sculpt import (
    evaluate_demographic_shape,
    resolve_ict_age_years,
)
from src.renderers.ict.signs_geometry import (
    apply_ict_clinical_deformations,
    build_ict_custom_cue_meshes,
    build_ict_wet_secretion_meshes,
    has_active_clinical_effects,
    map_ict_clinical_parameters,
)
from src.renderers.ict.skin_pbr import (
    ICTSkinPBRResult,
    compose_ict_skin_pbr,
    ict_skin_assets_available,
)
from src.schema.trait_schema import TraitSchema

logger = logging.getLogger(__name__)


def _resolve_target_skin_rgb_and_darkness(
    schema: TraitSchema,
    skin_tone_shift: float = 0.0,
) -> Tuple[Tuple[int, int, int], float]:
    """Compute Monk target RGB (uint8) and darkness scalar in [0, 1] including retry shifts."""
    monk_rgb_u8 = MONK_PALETTE.get(schema.skin_tone.value, (228, 184, 144))
    rgb01 = np.array(monk_rgb_u8, dtype=np.float32) / 255.0
    lab = srgb_to_lab(rgb01[None, :])[0]
    if abs(float(skin_tone_shift)) > 1e-6:
        lab = lab.copy()
        lab[0] = float(np.clip(lab[0] - float(skin_tone_shift) * 4.5, 8.0, 96.0))
        rgb01 = lab_to_srgb(lab[None, :])[0]
        monk_rgb_u8 = tuple(int(c) for c in np.clip(np.round(rgb01 * 255.0), 0, 255))
    darkness = float(np.clip((76.0 - float(lab[0])) / 56.0, 0.0, 1.0))
    return monk_rgb_u8, darkness


def build_ict_scene(
    schema: TraitSchema,
    params: Optional[Mapping[str, Any]] = None,
    *,
    model: Optional[ICTModel] = None,
    model_path: Optional[Path] = None,
    enable_pbr: bool = True,
    enable_attachments: bool = True,
    enable_morphs: bool = True,
    sss_enabled: bool = True,
    face_resolution: int = 2048,
    backhead_resolution: int = 1024,
    use_skin_cache: bool = True,
    hair_style: Optional[str] = None,
    hair_color: Optional[str] = None,
    beard_style: Optional[str] = None,
    beard_color: Optional[str] = None,
    eye_color: Optional[str] = None,
    include_shirt: bool = True,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[trimesh.Scene, Dict[str, Any]]:
    """Build the complete production Arm 2 v3 (ICT-FaceKit) `trimesh.Scene` and metadata.

    Zero-drift invariant: toggling `enable_pbr`, `enable_attachments`, or `enable_morphs`
    NEVER alters `M_Face` rest-pose vertex coordinates (strictly 0.0 mm drift).
    """
    def _report(msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(msg)
            except Exception:
                pass

    _report("Sculpting ICT-FaceKit mesh & clinical geometry")
    ict = model if model is not None else load_ict_model(model_path=model_path)
    clinical_params: Dict[str, Any] = (
        dict(params) if params is not None else map_ict_clinical_parameters(schema)
    )
    overrides = schema.parametric_overrides or {}
    eff_age = resolve_ict_age_years(schema)

    # 1. Phase 2 demographic shape (respects ethnicity, BMI, dimorphism_boost & aging_boost)
    shape = evaluate_demographic_shape(ict, schema=schema, age_years=eff_age)
    verts_pre_clinical_cm = shape.verts_cm.copy()
    v_cm = shape.verts_cm.copy()
    eff_iris_scale = float(shape.iris_scale_factor)
    eff_bmi = float(shape.bmi_offset)
    eff_geriatric = float(shape.geriatric_strength)

    # 2. Phase 5 clinical deformations (native FACS ptosis/droop/edema + custom_cues swelling)
    unsupported_cues = list(clinical_params.get("unsupported_custom_cues") or [])
    if unsupported_cues:
        logger.warning(
            "ICT v3 render: unsupported 'other' custom_cues skipped in 3D: %s",
            [c.get("id") or c.get("description") for c in unsupported_cues],
        )

    clinical_active = has_active_clinical_effects(clinical_params)
    tints = clinical_params.get("material_tints") or {}
    if clinical_active:
        v_cm, _clin_diag = apply_ict_clinical_deformations(v_cm, ict, clinical_params)

    welded_normals = ict.compute_welded_skin_normals(v_cm)

    # 3. Skin tone & grooming parameters
    skin_tone_shift = float(
        clinical_params.get("skin_tone_shift", overrides.get("skin_tone_shift", 0.0))
    )
    monk_rgb_u8, skin_darkness = _resolve_target_skin_rgb_and_darkness(schema, skin_tone_shift)

    groom = infer_hair_appearance(
        schema,
        eff_age,
        style_override=hair_style,
        color_override=hair_color,
        beard_style_override=beard_style,
        beard_color_override=beard_color,
    )
    eff_hair_style = str(groom["hair_style"])
    eff_hairline_style = str(groom["hairline_style"])
    eff_hair_rgb: Tuple[int, int, int] = groom["hair_color_rgb"]  # type: ignore[assignment]
    eff_beard_style = str(groom["beard_style"])
    eff_beard_color_key = str(groom["beard_color_key"])
    eff_beard_rgb: Tuple[int, int, int] = groom["beard_color_rgb"]  # type: ignore[assignment]
    eff_brow_var = str(groom["brow_variant"])
    eff_brow_rgb: Tuple[int, int, int] = groom["brow_color_rgb"]  # type: ignore[assignment]
    eff_brow_shadow = float(groom["brow_shadow_strength"])
    eff_lash_rgb: Tuple[int, int, int] = groom["lash_color_rgb"]  # type: ignore[assignment]
    eff_lashline_str = float(groom["lashline_strength"])
    eff_eye_color = eye_color if eye_color is not None else infer_eye_color(schema)

    # 4. Phase 3/4/5 2K Skin PBR composition (or solid Monk fallback when enable_pbr=False)
    use_pbr = bool(enable_pbr and ict_skin_assets_available())
    skin_pbr: Optional[ICTSkinPBRResult] = None
    skin_params_meta: Optional[Dict[str, Any]] = None
    pbr_meta: Dict[str, Any] = {"pbr_applied": False}

    if use_pbr:
        _report(f"Compositing {int(face_resolution)}px skin PBR textures")
        skin_pbr = compose_ict_skin_pbr(
            schema,
            age_years=eff_age,
            geriatric_strength=eff_geriatric,
            skin_tone_shift=skin_tone_shift,
            face_resolution=int(face_resolution),
            backhead_resolution=int(backhead_resolution),
            use_cache=bool(use_skin_cache),
            hair_style=eff_hair_style,
            hair_color_rgb=eff_hair_rgb if eff_hairline_style != "none" else None,
            hairline_style=eff_hairline_style,
            beard_style=eff_beard_style,
            beard_color_rgb=eff_beard_rgb if eff_beard_style != "none" else None,
            brow_variant=eff_brow_var,
            brow_color_rgb=eff_brow_rgb,
            brow_shadow_strength=eff_brow_shadow,
            lashline_strength=eff_lashline_str,
            lash_color_rgb=eff_lash_rgb,
            clinical_params=clinical_params if clinical_active else None,
        )
        diaph_lvl = float(tints.get("diaphoresis_level", 0.0))
        spec_int = round(float(np.clip(0.22 + 0.14 * skin_darkness + 0.18 * diaph_lvl, 0.22, 0.52)), 3)
        skin_params_meta = {
            "normal_scale": float(skin_pbr.normal_scale),
            "micro_detail_strength": float(skin_pbr.micro_detail_strength),
            "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
            "sss_tint": list(skin_pbr.sss_tint_rgb),
            "sss_aux_in_ao": True,
            "ao_intensity": float(skin_pbr.ao_intensity),
            "clearcoat": float(skin_pbr.clearcoat_strength),
            "specular_intensity": spec_int,
        }
        pbr_meta = {
            "pbr_applied": True,
            "pbr_cache_hit": bool(skin_pbr.cache_hit),
            "pbr_build_ms": float(skin_pbr.build_ms),
            "pbr_resolution": int(skin_pbr.face_resolution),
            "pbr_backhead_resolution": int(skin_pbr.backhead_resolution),
            "pbr_cache_key": str(skin_pbr.cache_key),
            "texture_de00": float(skin_pbr.texture_de00),
            "normal_scale": float(skin_pbr.normal_scale),
            "sss_strength": float(skin_pbr.sss_strength if sss_enabled else 0.0),
        }
    else:
        face_solid = _make_solid_skin_image(monk_rgb_u8)
        bh_solid = _make_backhead_skin_with_dark_cavities(ict.submeshes["M_BackHead"], monk_rgb_u8)

    # 5. Phase 4/5 ocular & oral textures
    jaund_sclera = float(tints.get("sclera_tint_yellow", 0.0))
    glassy_lvl = float(tints.get("glassy_eyes_level", 0.0))
    ep_l = float(tints.get("epiphora_left", 0.0))
    ep_r = float(tints.get("epiphora_right", 0.0))
    tear_boost_l = float(np.clip(max(ep_l, 0.55 * glassy_lvl), 0.0, 1.0))
    tear_boost_r = float(np.clip(max(ep_r, 0.55 * glassy_lvl), 0.0, 1.0))
    split_lacrimal = abs(tear_boost_l - tear_boost_r) >= 1e-4

    ep_red_l = float(np.clip(0.14 + 0.28 * ep_l, 0.0, 0.45)) if ep_l > 0.0 else 0.0
    ep_red_r = float(np.clip(0.14 + 0.28 * ep_r, 0.0, 0.45)) if ep_r > 0.0 else 0.0

    sclera_tex_l = make_ict_sclera_texture(
        size=512,
        iris_scale=eff_iris_scale,
        age_years=eff_age,
        conjunctival_redness=ep_red_l,
        jaundice_level=jaund_sclera,
        glassy_level=max(glassy_lvl, 0.50 * ep_l),
    )
    sclera_tex_r = (
        sclera_tex_l
        if abs(ep_l - ep_r) < 1e-4
        else make_ict_sclera_texture(
            size=512,
            iris_scale=eff_iris_scale,
            age_years=eff_age,
            conjunctival_redness=ep_red_r,
            jaundice_level=jaund_sclera,
            glassy_level=max(glassy_lvl, 0.50 * ep_r),
        )
    )
    iris_tex = make_ict_iris_texture(size=512, eye_color=eff_eye_color, iris_scale=eff_iris_scale, age_years=eff_age)
    occ_tex = make_ict_eye_occlusion_texture(size=256, skin_darkness=skin_darkness)
    blend_tex = make_ict_eye_blend_texture(
        size=256, skin_darkness=skin_darkness, irritation_level=max(ep_red_l, ep_red_r)
    )
    lac_tex = make_ict_lacrimal_texture(size=256, tear_boost=tear_boost_l)
    lash_tex = make_ict_eyelash_texture(size=512, lash_color_rgb=eff_lash_rgb, age_years=eff_age)
    teeth_tex = make_ict_teeth_texture(ict, size=512, age_years=eff_age)
    gums_tex = make_ict_gums_tongue_texture(
        ict,
        size=512,
        skin_darkness=skin_darkness,
        pallor_level=float(tints.get("lips_pallor_level", 0.0)),
        cyanosis_level=float(tints.get("lips_cyanosis_level", 0.0)),
    )

    scene = trimesh.Scene()
    lacrimal_orig_by_node: Dict[str, np.ndarray] = {}
    cornea_orig_by_node: Dict[str, np.ndarray] = {}
    head_verts_count = 0
    head_faces_count = 0

    for mat_name in ict.material_names:
        if mat_name == "M_LacrimalFluid" and split_lacrimal:
            lac_sub = ict.submeshes["M_LacrimalFluid"]
            lac_x = ict.v_neutral[lac_sub.orig_v, 0]
            for side_tag, side_cond, tb_val in (
                ("M_LacrimalFluidLeft", lac_x > 0.0, tear_boost_l),
                ("M_LacrimalFluidRight", lac_x < 0.0, tear_boost_r),
            ):
                f_mask = np.all(side_cond[lac_sub.faces], axis=1)
                kept_f = lac_sub.faces[f_mask]
                if len(kept_f) == 0:
                    continue
                uniq_l, inv = np.unique(kept_f.ravel(), return_inverse=True)
                s_faces = inv.reshape(-1, 3).astype(np.int32)
                s_orig = lac_sub.orig_v[uniq_l].astype(np.int32)
                s_uv = lac_sub.uv[uniq_l].astype(np.float32)
                s_pos = ict.to_viewer_space(v_cm[s_orig])
                s_pbr = PBRMaterial(
                    name=f"mat_{side_tag}",
                    baseColorTexture=make_ict_lacrimal_texture(size=256, tear_boost=tb_val),
                    alphaMode="BLEND",
                    metallicFactor=0.0,
                    roughnessFactor=0.03,
                )
                s_tm = trimesh.Trimesh(
                    vertices=s_pos,
                    faces=s_faces,
                    visual=TextureVisuals(uv=s_uv, material=s_pbr),
                    process=False,
                )
                s_tm.metadata["ict_submesh"] = side_tag
                s_tm.metadata["anatomica_material"] = "lacrimal_meniscus"
                scene.add_geometry(s_tm, node_name=side_tag, geom_name=side_tag)
                lacrimal_orig_by_node[side_tag] = s_orig
            continue

        pos, faces, uv, v_normals = ict.extract_submesh(
            mat_name,
            verts_cm=v_cm,
            viewer_space=True,
            welded_skin_normals=welded_normals,
        )
        if mat_name == "M_Face":
            head_verts_count = int(len(pos))
            head_faces_count = int(len(faces))

        meta: Dict[str, Any] = {"ict_submesh": mat_name}
        if mat_name == "M_Face":
            if skin_pbr is not None and skin_params_meta is not None:
                pbr = PBRMaterial(
                    name="mat_M_Face",
                    baseColorTexture=skin_pbr.face_albedo,
                    normalTexture=skin_pbr.face_normal,
                    metallicRoughnessTexture=skin_pbr.face_metallic_roughness,
                    occlusionTexture=skin_pbr.face_ao_sss,
                    metallicFactor=0.0,
                    roughnessFactor=1.0,
                )
                meta["anatomica_material"] = "skin"
                meta["anatomica_skin_params"] = dict(skin_params_meta)
            else:
                pbr = PBRMaterial(
                    name="mat_M_Face",
                    baseColorTexture=face_solid,
                    metallicFactor=0.0,
                    roughnessFactor=0.66,
                )
                meta["anatomica_material"] = "skin"
        elif mat_name == "M_BackHead":
            if skin_pbr is not None and skin_params_meta is not None:
                pbr = PBRMaterial(
                    name="mat_M_BackHead",
                    baseColorTexture=skin_pbr.backhead_albedo,
                    normalTexture=skin_pbr.backhead_normal,
                    metallicRoughnessTexture=skin_pbr.backhead_metallic_roughness,
                    occlusionTexture=skin_pbr.backhead_ao_sss,
                    metallicFactor=0.0,
                    roughnessFactor=1.0,
                    doubleSided=True,
                )
                meta["anatomica_material"] = "skin"
                meta["anatomica_skin_params"] = dict(skin_params_meta)
            else:
                pbr = PBRMaterial(
                    name="mat_M_BackHead",
                    baseColorTexture=bh_solid,
                    metallicFactor=0.0,
                    roughnessFactor=0.68,
                    doubleSided=True,
                )
                meta["anatomica_material"] = "skin"
        elif mat_name == "M_Teeth":
            pbr = PBRMaterial(
                name="mat_M_Teeth",
                baseColorTexture=teeth_tex,
                metallicFactor=0.0,
                roughnessFactor=0.28,
            )
            meta["anatomica_material"] = "teeth"
        elif mat_name == "M_GumsTongue":
            pbr = PBRMaterial(
                name="mat_M_GumsTongue",
                baseColorTexture=gums_tex,
                metallicFactor=0.0,
                roughnessFactor=0.34,
                doubleSided=True,
            )
            meta["anatomica_material"] = "mucosa"
        elif mat_name in ("M_ScleraLeft", "M_ScleraRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=sclera_tex_l if mat_name == "M_ScleraLeft" else sclera_tex_r,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.08,
            )
            meta["anatomica_material"] = "eye_sclera"
        elif mat_name in ("M_IrisLeft", "M_IrisRight"):
            pbr = PBRMaterial(
                name=f"mat_{mat_name}",
                baseColorTexture=iris_tex,
                metallicFactor=0.0,
                roughnessFactor=0.44,
            )
            meta["anatomica_material"] = "eye_iris"
        elif mat_name == "M_LacrimalFluid":
            pbr = PBRMaterial(
                name="mat_M_LacrimalFluid",
                baseColorTexture=lac_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.03,
            )
            meta["anatomica_material"] = "lacrimal_meniscus"
        elif mat_name == "M_EyeBlend":
            pbr = PBRMaterial(
                name="mat_M_EyeBlend",
                baseColorTexture=blend_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.20,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eye_blend"
        elif mat_name == "M_EyeOcclusion":
            pbr = PBRMaterial(
                name="mat_M_EyeOcclusion",
                baseColorTexture=occ_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.95,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eye_occlusion"
        elif mat_name == "M_EyeLashes":
            pbr = PBRMaterial(
                name="mat_M_EyeLashes",
                baseColorTexture=lash_tex,
                alphaMode="BLEND",
                metallicFactor=0.0,
                roughnessFactor=0.56,
                doubleSided=True,
            )
            meta["anatomica_material"] = "eyelashes"
        else:
            pbr = PBRMaterial(name=f"mat_{mat_name}", metallicFactor=0.0, roughnessFactor=0.7)

        tm = trimesh.Trimesh(
            vertices=pos,
            faces=faces,
            vertex_normals=v_normals,
            visual=TextureVisuals(uv=uv, material=pbr),
            process=False,
        )
        tm.metadata.update(meta)
        scene.add_geometry(tm, node_name=mat_name, geom_name=mat_name)

    # 6. Native convex corneal specular domes (additive clearcoat catchlight, co-rotates on gaze)
    for side in ("left", "right"):
        c_pos, c_faces, c_uv, c_orig = extract_cornea_cap_submesh(ict, side, v_cm)
        c_pbr = PBRMaterial(
            name=f"mat_eye_cornea_{side}",
            baseColorFactor=[0, 0, 0, 210],
            alphaMode="BLEND",
            metallicFactor=0.0,
            roughnessFactor=0.03,
        )
        c_node = f"eye_cornea_{side}"
        c_tm = trimesh.Trimesh(
            vertices=c_pos,
            faces=c_faces,
            visual=TextureVisuals(uv=c_uv, material=c_pbr),
            process=False,
        )
        c_tm.metadata["anatomica_material"] = "eye_cornea_additive"
        ep_side = ep_l if side == "left" else ep_r
        side_glassy = max(glassy_lvl, 0.55 * ep_side)
        if side_glassy > 0.0:
            c_tm.metadata["anatomica_glassy_boost"] = float(side_glassy)
        scene.add_geometry(c_tm, node_name=c_node, geom_name=c_node)
        cornea_orig_by_node[c_node] = c_orig

    # 7. Sealed dark pharyngeal throat cap behind M_GumsTongue
    cap_pos, cap_faces, cap_uv = ict.evaluate_oral_cavity_shell(
        verts_cm=v_cm,
        viewer_space=True,
        pharyngeal_cap_only=True,
    )
    cap_pbr = PBRMaterial(
        name="mat_M_OralCavity",
        baseColorFactor=[12, 4, 6, 255],
        metallicFactor=0.0,
        roughnessFactor=0.98,
        doubleSided=True,
    )
    cap_tm = trimesh.Trimesh(
        vertices=cap_pos,
        faces=cap_faces,
        visual=TextureVisuals(uv=cap_uv, material=cap_pbr),
        process=False,
    )
    cap_tm.metadata["ict_submesh"] = "M_OralCavity"
    scene.add_geometry(cap_tm, node_name="M_OralCavity", geom_name="M_OralCavity")

    # 8. Phase 4/5 attachments: fuller lower-set eyebrows, smoothed strand hair, shirt bust, wet films
    _report("Fitting hair, eyebrows & clinical attachments")
    use_attachments = bool(enable_attachments and ict_attachments_available())
    attachment_parts: List[str] = []
    wet_secretion_nodes: List[str] = []
    clinical_bindings_by_node: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    eyebrow_att = None
    beard_att = None
    attachments_ms = 0.0

    if use_attachments:
        t_att = time.perf_counter()

        # Eyebrows (Plan 3 / v4 Phase 3 layered feathered-alpha strand cards, fallback to untextured)
        eyebrow_att = load_ict_attachment(f"eyebrow_{eff_brow_var}")
        brow_pos_cm = eyebrow_att.evaluate(v_cm)
        brow_pos_vw = ict.to_viewer_space(brow_pos_cm)
        if eyebrow_att.diffuse_tex and eyebrow_att.uv is not None:
            eb_diff, eb_norm, _ = _load_tinted_hair_maps(eyebrow_att, eff_brow_rgb)
            eb_normals = _compute_groom_blended_normals(
                brow_pos_cm, eyebrow_att.faces, ict, v_cm, welded_normals, skin_blend=0.75
            )
            brow_pbr = PBRMaterial(
                name="mat_eyebrow_cards",
                baseColorTexture=eb_diff,
                normalTexture=eb_norm,
                alphaMode="MASK",
                alphaCutoff=0.45,
                metallicFactor=0.0,
                roughnessFactor=0.68,
                doubleSided=True,
            )
            brow_tm = trimesh.Trimesh(
                vertices=brow_pos_vw,
                faces=eyebrow_att.faces,
                vertex_normals=eb_normals,
                visual=TextureVisuals(uv=eyebrow_att.uv, material=brow_pbr),
                process=False,
            )
        else:
            brow_pbr = PBRMaterial(
                name="mat_eyebrow_cards",
                baseColorFactor=[eff_brow_rgb[0], eff_brow_rgb[1], eff_brow_rgb[2], 255],
                metallicFactor=0.0,
                roughnessFactor=0.68,
                doubleSided=True,
            )
            brow_tm = trimesh.Trimesh(
                vertices=brow_pos_vw,
                faces=eyebrow_att.faces,
                visual=TextureVisuals(uv=np.zeros((len(brow_pos_vw), 2), dtype=np.float32), material=brow_pbr),
                process=False,
            )
        brow_tm.metadata["anatomica_material"] = "eyebrows"
        scene.add_geometry(brow_tm, node_name="eyebrow_cards", geom_name="eyebrow_cards")
        attachment_parts.append("eyebrow_cards")

        # Smoothed strand-textured hair (cranium-bound -> 0.0 cm jaw/smile movement)
        if eff_hair_style != "none":
            hair_att = load_ict_attachment(f"hair_{eff_hair_style}")
            fh_max_map = {
                "ponytail": 0.44,
                "short": 0.56,
                "receding": 0.46,
                "long": 0.54,
                "bob": 0.54,
                "curly": 0.92,
                "infant_wispy": 0.28,
                "wavy_layered": 0.54,
                "swept_medium": 0.60,
            }
            fh_max_cm = fh_max_map.get(eff_hair_style, 0.58)
            hair_pos_cm = hair_att.evaluate(v_cm)
            hair_pos_cm = _apply_hair_clearance_cm(
                hair_pos_cm,
                ict,
                v_cm,
                welded_normals,
                min_clearance_cm=0.18 if hair_att.is_wispy else 0.24,
                max_forehead_clearance_cm=fh_max_cm,
            )
            hair_pos_vw = ict.to_viewer_space(hair_pos_cm)
            hair_n = _compute_groom_blended_normals(
                hair_pos_cm, hair_att.faces, ict, v_cm, welded_normals, skin_blend=0.55
            )
            h_diff, h_norm, h_mr = _load_tinted_hair_maps(hair_att, eff_hair_rgb)
            h_pbr = PBRMaterial(
                name="mat_hair_cards",
                baseColorTexture=h_diff,
                normalTexture=h_norm,
                metallicRoughnessTexture=h_mr,
                alphaMode="BLEND" if hair_att.is_wispy else "MASK",
                alphaCutoff=None if hair_att.is_wispy else 0.48,
                metallicFactor=0.0,
                roughnessFactor=1.0 if h_mr is not None else 0.56,
                doubleSided=True,
            )
            h_tm = trimesh.Trimesh(
                vertices=hair_pos_vw,
                faces=hair_att.faces,
                vertex_normals=hair_n,
                visual=TextureVisuals(
                    uv=hair_att.uv if hair_att.uv is not None else np.zeros((len(hair_pos_vw), 2), dtype=np.float32),
                    material=h_pbr,
                ),
                process=False,
            )
            h_tm.metadata["anatomica_material"] = "hair"
            scene.add_geometry(h_tm, node_name="hair_cards", geom_name="hair_cards")
            attachment_parts.append("hair_cards")

            # Optional outer wispy flyaway & face-framing card layer (bound strictly to cranium)
            if hair_att.wisp_layer is not None:
                w_att = hair_att.wisp_layer
                w_pos_cm = w_att.evaluate(v_cm)
                w_pos_cm = _apply_hair_clearance_cm(
                    w_pos_cm,
                    ict,
                    v_cm,
                    welded_normals,
                    min_clearance_cm=0.20,
                    max_forehead_clearance_cm=fh_max_cm + 0.08,
                )
                w_pos_vw = ict.to_viewer_space(w_pos_cm)
                w_n = _compute_groom_blended_normals(
                    w_pos_cm, w_att.faces, ict, v_cm, welded_normals, skin_blend=0.55
                )
                w_diff, w_norm, w_mr = _load_tinted_hair_maps(w_att, eff_hair_rgb)
                w_pbr = PBRMaterial(
                    name="mat_hair_flyaway_cards",
                    baseColorTexture=w_diff,
                    normalTexture=w_norm,
                    metallicRoughnessTexture=w_mr,
                    alphaMode="MASK",
                    alphaCutoff=0.48,
                    metallicFactor=0.0,
                    roughnessFactor=1.0 if w_mr is not None else 0.56,
                    doubleSided=True,
                )
                w_tm = trimesh.Trimesh(
                    vertices=w_pos_vw,
                    faces=w_att.faces,
                    vertex_normals=w_n,
                    visual=TextureVisuals(
                        uv=w_att.uv if w_att.uv is not None else np.zeros((len(w_pos_vw), 2), dtype=np.float32),
                        material=w_pbr,
                    ),
                    process=False,
                )
                w_tm.metadata["anatomica_material"] = "hair"
                scene.add_geometry(w_tm, node_name="hair_flyaway_cards", geom_name="hair_flyaway_cards")
                attachment_parts.append("hair_flyaway_cards")

        # Domain-split facial hair / beard cards (bound to upper lip & mandible -> tracks jaw_open/smile!)
        if eff_beard_style in ICT_BEARD_MESH_STYLES:
            beard_att = load_ict_attachment(f"beard_{eff_beard_style}")
            bd_pos_cm = _apply_beard_clearance_cm(
                beard_att.evaluate(v_cm), ict, v_cm, welded_normals, min_clearance_cm=0.06
            )
            bd_pos_vw = ict.to_viewer_space(bd_pos_cm)
            bd_n = _compute_groom_blended_normals(
                bd_pos_cm, beard_att.faces, ict, v_cm, welded_normals, skin_blend=0.60
            )
            b_diff, b_norm, b_mr = _load_tinted_hair_maps(beard_att, eff_beard_rgb)
            b_pbr = PBRMaterial(
                name="mat_beard_cards",
                baseColorTexture=b_diff,
                normalTexture=b_norm,
                metallicRoughnessTexture=b_mr,
                alphaMode="MASK",
                alphaCutoff=0.48,
                metallicFactor=0.0,
                roughnessFactor=1.0 if b_mr is not None else 0.66,
                doubleSided=True,
            )
            b_tm = trimesh.Trimesh(
                vertices=bd_pos_vw,
                faces=beard_att.faces,
                vertex_normals=bd_n,
                visual=TextureVisuals(
                    uv=beard_att.uv if beard_att.uv is not None else np.zeros((len(bd_pos_vw), 2), dtype=np.float32),
                    material=b_pbr,
                ),
                process=False,
            )
            b_tm.metadata["anatomica_material"] = "beard"
            scene.add_geometry(b_tm, node_name="beard_cards", geom_name="beard_cards")
            attachment_parts.append("beard_cards")

        # Fitted clinical shirt bust
        if include_shirt:
            shirt_tm = build_ict_shirt_bust(ict, v_cm, schema, age_years=eff_age, bmi_offset=eff_bmi)
            scene.add_geometry(shirt_tm, node_name="shirt_bust", geom_name="shirt_bust")
            attachment_parts.append("shirt_bust")

        # Phase 5 skin-conforming wet secretion films & glossy bleeding lacerations
        if clinical_active:
            clinical_meshes = list(build_ict_wet_secretion_meshes(ict, v_cm, welded_normals, clinical_params))
            clinical_meshes.extend(
                build_ict_custom_cue_meshes(ict, v_cm, welded_normals, clinical_params, skin_rgb=monk_rgb_u8)
            )
            for cm_name, cm_tm, cm_bind in clinical_meshes:
                scene.add_geometry(cm_tm, node_name=cm_name, geom_name=cm_name)
                attachment_parts.append(cm_name)
                wet_secretion_nodes.append(cm_name)
                if cm_bind is not None:
                    clinical_bindings_by_node[cm_name] = cm_bind

        attachments_ms = (time.perf_counter() - t_att) * 1000.0

    # 9. Phase 6 native FACS morph targets + clinical animation rig profile
    _report("Computing clinical exam morph targets")
    morph_targets: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    morphs_applied = False
    morph_build_ms = 0.0
    rig_profile = build_ict_clinical_animation_profile(schema, clinical_params, v_cm, ict)

    if enable_morphs:
        t_morph = time.perf_counter()
        canonical_morphs_cm = build_ict_canonical_morphs_cm(
            model=ict,
            verts_cm=v_cm,
            verts_pre_clinical_cm=verts_pre_clinical_cm,
            params=clinical_params,
        )
        morph_targets = compute_ict_scene_morph_targets(
            model=ict,
            canonical_morphs_cm=canonical_morphs_cm,
            cornea_orig_by_node=cornea_orig_by_node,
            lacrimal_orig_by_node=lacrimal_orig_by_node if lacrimal_orig_by_node else None,
            eyebrow_attachment=eyebrow_att,
            beard_attachment=beard_att,
            verts_cm=v_cm,
            clinical_bindings_by_node=clinical_bindings_by_node if clinical_bindings_by_node else None,
            include_oral_cavity=True,
        )
        morphs_applied = True
        morph_build_ms = (time.perf_counter() - t_morph) * 1000.0

    meta: Dict[str, Any] = {
        "pipeline": "anatomica_v3",
        "license": ict.license_name,
        "head_node": "M_Face",
        "canonical_vertices": int(ict.canonical_vertex_count),
        "head_vertices": head_verts_count,
        "head_faces": head_faces_count,
        "has_uv": True,
        "subdiv_applied": False,
        "attachments_applied": use_attachments,
        "attachments_ms": round(attachments_ms, 2),
        "attachment_parts": attachment_parts,
        "wet_secretion_nodes": wet_secretion_nodes,
        "morphs_applied": morphs_applied,
        "morph_build_ms": round(morph_build_ms, 2),
        "morph_target_names": list(ICT_MORPH_TARGET_NAMES) if morphs_applied else [],
        "clinical_rig": rig_profile,
        "anatomica_character": {
            "hair_style": eff_hair_style,
            "hair_color": str(groom["hair_color_key"]),
            "beard_style": eff_beard_style,
            "beard_color": eff_beard_color_key,
            "eyebrow_variant": eff_brow_var,
            "eye_color": eff_eye_color,
            "ethnicity": shape.ethnicity,
            "bmi_offset": round(eff_bmi, 3),
            "has_shirt": bool(include_shirt and use_attachments),
        },
        "unsupported_custom_cues": unsupported_cues,
        "_morph_targets": morph_targets,
        **pbr_meta,
    }
    return scene, meta


def _encode_pil_for_glb(
    pil: Image.Image,
    *,
    is_normal: bool,
    max_size: Optional[int],
    jpeg_quality: int,
    normal_quality: int,
) -> Tuple[bytes, str]:
    """Encode a PIL image once for GLB embedding (compact JPEG for opaque RGB, PNG for alpha)."""
    has_alpha = pil.mode in ("RGBA", "LA") and pil.getextrema()[-1][0] < 255
    work = pil
    if max_size is not None and max(work.size) > max_size:
        ratio = float(max_size) / float(max(work.size))
        new_w = max(2, int(round(work.width * ratio)))
        new_h = max(2, int(round(work.height * ratio)))
        work = work.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    if has_alpha:
        work.save(buf, format="PNG", compress_level=9, optimize=True)
        return buf.getvalue(), "image/png"

    q = normal_quality if is_normal else jpeg_quality
    work.convert("RGB").save(buf, format="JPEG", quality=int(q), optimize=True)
    return buf.getvalue(), "image/jpeg"


def _export_ict_glb_fast_jpeg(
    scene: trimesh.Scene,
    glb_path: Path,
    asset_extras: Dict[str, Any],
    morph_targets_by_node: Optional[Dict[str, Dict[str, np.ndarray]]],
    *,
    jpeg_quality: int = 88,
    normal_quality: int = 88,
) -> bytes:
    """Export scene to GLB 2.0 encoding every unique texture ONCE (no trimesh PNG round-trip).

    Temporarily swaps real PIL images on PBRMaterial slots for unique 2x2 RGB sentinel images
    so `trimesh` writes the GLB in milliseconds; then encodes each unique real image directly
    into the binary blob (JPEG for opaque RGB, PNG for RGBA alpha), deduplicates shared images
    (by object id and encoded byte hash), packs M_Face normal/MR/AO at 1024px (while keeping
    M_Face baseColor at full 2048px and fragment-shader micro-detail normals at full rate),
    and compacts bufferViews in a single pass. Always restores original scene materials in `finally`.
    """
    import hashlib
    import pygltflib

    tex_slots = (
        "baseColorTexture",
        "normalTexture",
        "metallicRoughnessTexture",
        "occlusionTexture",
        "emissiveTexture",
    )
    saved_slots: List[Tuple[Any, str, Image.Image]] = []
    # Deduplicate by Python object id so identical shared PIL images (e.g. iris, sclera) map once
    id_to_slot: Dict[int, int] = {}
    slot_meta: Dict[int, Dict[str, Any]] = {}
    slot_sentinel: Dict[int, Image.Image] = {}

    def _slot_max_size(mat_name: str, attr: str, im: Image.Image) -> Optional[int]:
        cur_max = max(im.size)
        if mat_name == "mat_M_Face":
            # Preserve full 2048px baseColor for clinical signs & Monk calibration;
            # pack normal at 1280px (preserves macro wrinkles while Phase 3 fragment shader overlays 512px pores/lips)
            # and smooth MR/AO maps at 1024px.
            if attr == "normalTexture" and cur_max > 1280:
                return 1280
            if attr in ("metallicRoughnessTexture", "occlusionTexture") and cur_max > 1024:
                return 1024
            return None
        if mat_name == "mat_M_BackHead":
            if attr in ("normalTexture", "metallicRoughnessTexture", "occlusionTexture") and cur_max > 512:
                return 512
            return None
        if mat_name == "mat_hair_flyaway_cards":
            if cur_max > 768:
                return 768
            return None
        if mat_name in ("mat_hair_cards", "mat_beard_cards", "mat_eyebrow_cards", "mat_shirt_bust"):
            if attr in ("normalTexture", "metallicRoughnessTexture", "occlusionTexture") and cur_max > 768:
                return 768
            if attr == "baseColorTexture" and mat_name in ("mat_hair_cards", "mat_beard_cards") and cur_max > 896:
                return 896
            return None
        return None

    def _register_image(im: Image.Image, mat_name: str, attr: str) -> Image.Image:
        oid = id(im)
        slot = id_to_slot.get(oid)
        is_norm = attr == "normalTexture"
        max_sz = _slot_max_size(mat_name, attr, im)
        if slot is None:
            slot = len(id_to_slot)
            id_to_slot[oid] = slot
            slot_meta[slot] = {
                "pil": im,
                "is_normal": is_norm,
                "max_size": max_sz,
            }
            sig = (slot & 0xFF, (slot >> 8) & 0xFF, 173)
            # Use RGBA only if original carries meaningful alpha so trimesh keeps alphaMode behavior
            has_a = im.mode in ("RGBA", "LA") and im.getextrema()[-1][0] < 255
            if has_a:
                sent = Image.new("RGBA", (2, 2), (sig[0], sig[1], sig[2], 254))
            else:
                sent = Image.new("RGB", (2, 2), sig)
            slot_sentinel[slot] = sent
        else:
            if is_norm:
                slot_meta[slot]["is_normal"] = True
            prev_max = slot_meta[slot]["max_size"]
            if max_sz is None or prev_max is None:
                slot_meta[slot]["max_size"] = None
            else:
                slot_meta[slot]["max_size"] = max(prev_max, max_sz)
        return slot_sentinel[slot]

    try:
        for geom in (getattr(scene, "geometry", None) or {}).values():
            vis = getattr(geom, "visual", None)
            mat = getattr(vis, "material", None)
            if mat is None:
                continue
            mat_name = str(getattr(mat, "name", "") or "")
            for attr in tex_slots:
                im = getattr(mat, attr, None)
                if isinstance(im, Image.Image):
                    saved_slots.append((mat, attr, im))
                    setattr(mat, attr, _register_image(im, mat_name, attr))

        # Fast GLB export with tiny 2x2 sentinels (avoids trimesh's slow 2K PNG encoding!)
        export_glb_with_extras(
            trimesh_scene=scene,
            glb_path=glb_path,
            asset_extras=asset_extras,
            morph_targets_by_node=morph_targets_by_node,
        )
    finally:
        for mat, attr, orig_im in saved_slots:
            setattr(mat, attr, orig_im)

    if not slot_meta:
        return glb_path.read_bytes()

    gltf = pygltflib.GLTF2.load(str(glb_path))
    if not gltf.images or not gltf.bufferViews:
        return glb_path.read_bytes()

    old_blob = bytearray(gltf.binary_blob() or b"")
    # Pass 1: identify sentinel slot for every image BEFORE mutating any bufferView
    # (trimesh may share one bufferView across two gltf.images entries!).
    old_idx_to_slot: Dict[int, Optional[int]] = {}
    for old_idx, img_obj in enumerate(gltf.images):
        if img_obj.bufferView is None:
            old_idx_to_slot[old_idx] = None
            continue
        bv = gltf.bufferViews[img_obj.bufferView]
        raw = bytes(old_blob[bv.byteOffset : bv.byteOffset + bv.byteLength])
        slot_id: Optional[int] = None
        try:
            with Image.open(io.BytesIO(raw)) as sent_im:
                if sent_im.size == (2, 2):
                    px = sent_im.convert("RGB").getpixel((0, 0))
                    if px[2] == 173:
                        cand = int(px[0]) | (int(px[1]) << 8)
                        if cand in slot_meta:
                            slot_id = cand
        except Exception:
            slot_id = None
        old_idx_to_slot[old_idx] = slot_id

    # Pass 2: encode each unique slot once, deduplicate shared images & bufferViews cleanly
    slot_to_new_img_idx: Dict[int, int] = {}
    old_img_to_new_img: Dict[int, int] = {}
    new_images: List[Any] = []
    kept_bvs: set[int] = set()
    removed_bvs: set[int] = set()
    mutated_bvs: set[int] = set()

    for old_idx, img_obj in enumerate(gltf.images):
        slot_id = old_idx_to_slot[old_idx]
        if img_obj.bufferView is None or slot_id is None:
            if img_obj.bufferView is not None:
                kept_bvs.add(int(img_obj.bufferView))
            old_img_to_new_img[old_idx] = len(new_images)
            new_images.append(img_obj)
            continue

        bv_idx = int(img_obj.bufferView)
        if slot_id in slot_to_new_img_idx:
            old_img_to_new_img[old_idx] = slot_to_new_img_idx[slot_id]
            if bv_idx not in kept_bvs:
                removed_bvs.add(bv_idx)
            continue

        bv = gltf.bufferViews[bv_idx]
        if bv_idx not in mutated_bvs:
            meta_info = slot_meta[slot_id]
            enc_bytes, mime = _encode_pil_for_glb(
                meta_info["pil"],
                is_normal=bool(meta_info["is_normal"]),
                max_size=meta_info["max_size"],
                jpeg_quality=jpeg_quality,
                normal_quality=normal_quality,
            )
            while len(old_blob) % 4 != 0:
                old_blob.append(0)
            off = len(old_blob)
            old_blob.extend(enc_bytes)
            bv.byteOffset = off
            bv.byteLength = len(enc_bytes)
            mutated_bvs.add(bv_idx)
            img_obj.mimeType = mime
        kept_bvs.add(bv_idx)
        removed_bvs.discard(bv_idx)
        new_idx = len(new_images)
        slot_to_new_img_idx[slot_id] = new_idx
        old_img_to_new_img[old_idx] = new_idx
        new_images.append(img_obj)

    gltf.images = new_images
    for tex in gltf.textures or []:
        if tex.source is not None and int(tex.source) in old_img_to_new_img:
            tex.source = old_img_to_new_img[int(tex.source)]

    # Compact bufferViews cleanly (drop unreferenced duplicate sentinel bufferViews)
    compacted = bytearray()
    bv_remap: Dict[int, int] = {}
    new_bvs: List[Any] = []
    for old_bv_idx, bv in enumerate(gltf.bufferViews):
        if old_bv_idx in removed_bvs:
            continue
        while len(compacted) % 4 != 0:
            compacted.append(0)
        chunk = old_blob[bv.byteOffset : bv.byteOffset + bv.byteLength]
        bv.byteOffset = len(compacted)
        compacted.extend(chunk)
        bv_remap[old_bv_idx] = len(new_bvs)
        new_bvs.append(bv)
    while len(compacted) % 4 != 0:
        compacted.append(0)

    gltf.bufferViews = new_bvs
    for img_obj in gltf.images:
        if img_obj.bufferView is not None and int(img_obj.bufferView) in bv_remap:
            img_obj.bufferView = bv_remap[int(img_obj.bufferView)]
    for acc in gltf.accessors or []:
        if acc.bufferView is not None and int(acc.bufferView) in bv_remap:
            acc.bufferView = bv_remap[int(acc.bufferView)]
        if acc.sparse is not None:
            if acc.sparse.indices is not None and acc.sparse.indices.bufferView in bv_remap:
                acc.sparse.indices.bufferView = bv_remap[int(acc.sparse.indices.bufferView)]
            if acc.sparse.values is not None and acc.sparse.values.bufferView in bv_remap:
                acc.sparse.values.bufferView = bv_remap[int(acc.sparse.values.bufferView)]

    if gltf.buffers:
        gltf.buffers[0].byteLength = len(compacted)
    gltf.set_binary_blob(bytes(compacted))

    raw_saved = gltf.save_to_bytes()
    out_bytes = b"".join(raw_saved) if isinstance(raw_saved, (list, tuple)) else bytes(raw_saved)
    glb_path.write_bytes(out_bytes)
    return out_bytes


def export_ict_glb(
    scene: trimesh.Scene,
    glb_path: Path,
    extra_meta: Dict[str, Any],
    compact_jpeg: bool = True,
) -> bytes:
    """Export an ICT-FaceKit v3 scene + morph targets + rig metadata to GLB 2.0."""
    morph_targets_by_node = extra_meta.pop("_morph_targets", None)
    rig_profile = extra_meta.get("clinical_rig")
    asset_extras: Dict[str, Any] = {
        "pipeline": str(extra_meta.get("pipeline", "anatomica_v3")),
        "license": str(extra_meta.get("license", "MIT")),
        "canonical_vertices": int(extra_meta.get("canonical_vertices", 26719)),
        "pbr_applied": bool(extra_meta.get("pbr_applied")),
        "attachments_applied": bool(extra_meta.get("attachments_applied")),
        "morphs_applied": bool(extra_meta.get("morphs_applied")),
    }
    if extra_meta.get("anatomica_character"):
        asset_extras["anatomica_character"] = extra_meta["anatomica_character"]
    if rig_profile is not None:
        asset_extras["anatomica_rig"] = rig_profile

    if compact_jpeg:
        return _export_ict_glb_fast_jpeg(
            scene=scene,
            glb_path=glb_path,
            asset_extras=asset_extras,
            morph_targets_by_node=morph_targets_by_node,
        )

    return export_glb_with_extras(
        trimesh_scene=scene,
        glb_path=glb_path,
        asset_extras=asset_extras,
        morph_targets_by_node=morph_targets_by_node,
    )
