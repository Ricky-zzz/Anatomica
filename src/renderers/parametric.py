"""Arm 2 Parametric 3D Head Renderer facade delegating to ICT-FaceKit (v3, default) or FLAME (v2)."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from config.settings import settings
from src.renderers.base import BaseRenderer, RenderResult
from src.renderers.flame import (
    AGE_DEFAULT_YEARS,
    MORPH_TARGET_NAMES,
    add_flame_custom_cue_geometry,
    add_flame_epiphora_drops,
    add_flame_eyebrows,
    add_secretion_beads,
    apply_base_betas_and_normalize,
    apply_clinical_deformations,
    apply_custom_cues_surface,
    apply_dimorphic_sculpt,
    apply_geriatric_sculpt,
    apply_neoteny_sculpt,
    apply_skin_and_sign_vertex_colors,
    attachments_available,
    build_anatomical_attachments,
    build_clinical_animation_profile,
    build_fallback_parametric_head_scene,
    build_flame_hair,
    build_head_trimesh,
    build_neck_cap_mesh,
    build_shirt_bust_meshes,
    build_wet_secretion_meshes,
    compose_skin_pbr,
    compute_base_skin_rgb,
    compute_scene_morph_targets,
    export_glb_with_extras,
    geriatric_factor,
    get_active_surface_attachments,
    iris_radius_factor,
    load_flame_masks,
    load_flame_model,
    load_flame_uv,
    load_loop_subdiv,
    map_schema_to_parameters,
    maturity_factor,
    paint_eyeball_vertex_colors,
    render_scene_offscreen,
    render_schematic_mesh,
    resolve_age_years,
    resolve_flame_path,
    skin_assets_available,
    split_mesh_on_uv_seams,
)
from src.renderers.ict import (
    DEFAULT_ICT_MODEL_PATH,
    ICT_MORPH_TARGET_NAMES,
    build_ict_scene,
    export_ict_glb,
    ict_model_available,
)
from src.schema.trait_schema import TraitSchema

logger = logging.getLogger(__name__)


class ParametricRenderer(BaseRenderer):
    """Arm 2 Parametric 3D renderer: MIT ICT-FaceKit (v3, default) or FLAME 2023 Open (v2)."""

    AGE_DEFAULT_YEARS = AGE_DEFAULT_YEARS

    def __init__(
        self,
        model_path: Optional[str] = None,
        enable_pbr: bool = True,
        enable_attachments: bool = True,
        enable_morphs: bool = True,
        texture_size: Optional[int] = None,
        offscreen_backend: Optional[str] = None,
        render_size: Optional[int] = None,
        engine: Optional[str] = None,
        sss_enabled: bool = True,
        lighting_mode: str = "clinical",
    ):
        resolved_engine = (engine or settings.arm2_engine or "v3").strip().lower()
        if resolved_engine not in {"v2", "v3"}:
            raise ValueError(
                f"Unsupported ParametricRenderer engine '{resolved_engine}'. Expected 'v3' or 'v2'."
            )
        self.engine = resolved_engine
        if self.engine == "v3":
            self.model_path = Path(model_path) if model_path else settings.ict_model_path
        else:
            self.model_path = Path(model_path) if model_path else settings.flame_model_path
        self.enable_pbr = bool(enable_pbr)
        self.enable_attachments = bool(enable_attachments)
        self.enable_morphs = bool(enable_morphs)
        self.sss_enabled = bool(sss_enabled)
        self.texture_size = texture_size
        self.offscreen_backend = offscreen_backend
        self.render_size = render_size
        self.lighting_mode = lighting_mode

    def _resolve_ict_path(self) -> Optional[Path]:
        if ict_model_available(self.model_path):
            return self.model_path
        if ict_model_available(DEFAULT_ICT_MODEL_PATH):
            return DEFAULT_ICT_MODEL_PATH
        return None

    def _resolve_flame_path(self) -> Optional[Path]:
        return resolve_flame_path(self.model_path)

    def _load_flame_masks(self, flame_dir: Path) -> Dict[str, np.ndarray]:
        return load_flame_masks(flame_dir)

    @staticmethod
    def _maturity_factor(age_years: float) -> float:
        return maturity_factor(age_years)

    @staticmethod
    def _geriatric_factor(age_years: float, age_label: str) -> float:
        return geriatric_factor(age_years, age_label)

    @staticmethod
    def _iris_radius_factor(age_label: str, age_years: float) -> float:
        return iris_radius_factor(age_label, age_years)

    def _resolve_age_years(self, schema: TraitSchema) -> float:
        return resolve_age_years(schema)

    def _apply_neoteny_sculpt(
        self,
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        age_years: float,
        age_label: str,
    ) -> np.ndarray:
        return apply_neoteny_sculpt(verts, masks, age_years, age_label)

    def _apply_dimorphic_sculpt(
        self,
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        sex: str,
        maturity: float,
        dimorphism_boost: float,
    ) -> np.ndarray:
        return apply_dimorphic_sculpt(verts, masks, sex, maturity, dimorphism_boost)

    def _apply_geriatric_sculpt(
        self,
        verts: np.ndarray,
        v_colors: Optional[np.ndarray],
        masks: Dict[str, np.ndarray],
        geriatric_strength: float,
    ) -> np.ndarray:
        return apply_geriatric_sculpt(verts, v_colors, masks, geriatric_strength)

    def map_schema_to_parameters(self, schema: TraitSchema) -> Dict[str, Any]:
        return map_schema_to_parameters(schema)

    def render(
        self,
        schema: TraitSchema,
        output_path: Path,
        *,
        skip_offscreen: bool = False,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> RenderResult:
        start_time = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        glb_path = output_path.with_suffix(".glb")

        params = self.map_schema_to_parameters(schema)

        def _report(msg: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(msg)
                except Exception:
                    pass

        try:
            extra_meta: Dict[str, Any] = {}
            is_ict = False
            is_flame = False
            active_model_path: Optional[Path] = None

            if self.engine == "v3":
                ict_file = self._resolve_ict_path()
                if ict_file is not None:
                    face_res = int(self.texture_size) if self.texture_size is not None else int(settings.skin_texture_size)
                    bh_res = 512 if face_res <= 1024 else min(1024, face_res)
                    scene, extra_meta = build_ict_scene(
                        schema=schema,
                        params=params,
                        model_path=ict_file,
                        enable_pbr=self.enable_pbr,
                        enable_attachments=self.enable_attachments,
                        enable_morphs=self.enable_morphs,
                        sss_enabled=self.sss_enabled,
                        face_resolution=face_res,
                        backhead_resolution=bh_res,
                        progress_cb=_report,
                    )
                    model_source = f"USC-ICT ICT-FaceKit ({ict_file.name}, v3 CPU)"
                    is_ict = True
                    active_model_path = ict_file
                    _report("Exporting compact GLB (sparse morphs)")
                    export_ict_glb(scene, glb_path, extra_meta)
                else:
                    scene = build_fallback_parametric_head_scene(schema, params)
                    model_source = "Parametric 3D Anatomical Head (Fallback, CPU)"
                    _report("Exporting fallback 3D GLB")
                    export_glb_with_extras(
                        scene,
                        glb_path,
                        asset_extras={"pipeline": "anatomica_v3_fallback"},
                    )
            else:
                flame_file = self._resolve_flame_path()
                if flame_file is not None:
                    _report("Sculpting FLAME 2023 mesh & PBR textures")
                    scene, extra_meta = self._build_flame_scene(flame_file, schema, params)
                    model_source = f"FLAME 2023 Open ({flame_file.name}, v2 CPU)"
                    is_flame = True
                    active_model_path = flame_file
                else:
                    scene = build_fallback_parametric_head_scene(schema, params)
                    model_source = "Parametric 3D Anatomical Head (FLAME-compatible, CPU)"
                    is_flame = False

                morph_targets_by_node = extra_meta.pop("_morph_targets", None)
                rig_profile = extra_meta.get("clinical_rig")
                asset_extras: Dict[str, Any] = {
                    "pipeline": "anatomica_v2",
                    "pbr_applied": bool(extra_meta.get("pbr_applied")),
                    "attachments_applied": bool(extra_meta.get("attachments_applied")),
                    "morphs_applied": bool(extra_meta.get("morphs_applied")),
                }
                if rig_profile is not None:
                    asset_extras["anatomica_rig"] = rig_profile

                _report("Exporting compact GLB (sparse morphs)")
                export_glb_with_extras(
                    scene,
                    glb_path,
                    asset_extras=asset_extras,
                    morph_targets_by_node=morph_targets_by_node,
                )

            if skip_offscreen:
                offscreen_backend = "client_pending"
                offscreen_ms = 0.0
            else:
                _report("Rendering frontal clinical PNG")
                t_off = time.perf_counter()
                offscreen_backend = render_scene_offscreen(
                    scene,
                    output_path,
                    glb_path=glb_path,
                    backend=self.offscreen_backend,
                    size=self.render_size,
                    lighting_mode=self.lighting_mode,
                )
                offscreen_ms = (time.perf_counter() - t_off) * 1000.0
            elapsed_ms = (time.time() - start_time) * 1000.0
            return RenderResult(
                arm="arm2_parametric",
                image_path=output_path,
                metadata={
                    "arm2_engine": self.engine,
                    "model_source": model_source,
                    "is_ict_native": is_ict,
                    "is_flame_native": is_flame,
                    "is_schematic": False,
                    "glb_path": str(glb_path),
                    "glb_file": glb_path.name,
                    "offscreen_backend": offscreen_backend,
                    "offscreen_ms": round(offscreen_ms, 2),
                    "parameters": params,
                    "model_path": str(active_model_path or self.model_path),
                    **extra_meta,
                },
                generation_time_ms=elapsed_ms,
            )
        except Exception as exc:
            logger.error(f"3D offscreen rendering failed: {exc}. Falling back to schematic rendering.")
            render_schematic_mesh(schema, params, output_path)
            elapsed_ms = (time.time() - start_time) * 1000.0
            return RenderResult(
                arm="arm2_parametric",
                image_path=output_path,
                metadata={
                    "arm2_engine": self.engine,
                    "model_source": "Parametric 3D Schematic Fallback",
                    "is_ict_native": False,
                    "is_flame_native": False,
                    "is_schematic": True,
                    "glb_path": str(glb_path) if glb_path.exists() else None,
                    "glb_file": glb_path.name if glb_path.exists() else None,
                    "parameters": params,
                },
                generation_time_ms=elapsed_ms,
                error=str(exc),
            )

    def _build_flame_scene(
        self,
        flame_file: Path,
        schema: TraitSchema,
        params: Dict[str, Any],
    ) -> Tuple[Any, Dict[str, Any]]:
        """Build v2 FLAME scene: 5k sculpt + clinical defs -> Loop subdiv -> UV seam split."""
        import trimesh

        flame_data = load_flame_model(flame_file)
        masks = load_flame_masks(flame_file.parent)
        subdiv_op = load_loop_subdiv(flame_file.parent)
        uv_data = load_flame_uv(flame_file.parent) if subdiv_op is None else None

        faces = flame_data["f"]
        verts, age_years, maturity, geriatric_strength = apply_base_betas_and_normalize(
            flame_data, masks, schema, params
        )

        weights = params["blendshape_weights"]
        tints = params["material_tints"]
        skin_rgb = compute_base_skin_rgb(params)
        use_pbr = bool(self.enable_pbr and subdiv_op is not None and skin_assets_available())
        v_colors = None if use_pbr else np.tile(np.append(skin_rgb, 255.0), (len(verts), 1))

        # 1. Demographic sculpts on 5k mesh (neoteny -> dimorphic -> geriatric)
        verts = apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
        verts = apply_dimorphic_sculpt(
            verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0))
        )
        verts = apply_geriatric_sculpt(verts, v_colors, masks, geriatric_strength)

        # 2. Clinical deformations on 5k mesh (ptosis, edema, facial droop)
        verts_pre_clinical = verts.copy()
        verts, nose_protect = apply_clinical_deformations(verts, masks, weights)

        # 3. Skin/lip/flush colors (vertex colors only when PBR is off) + custom cue surface (swelling)
        eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
        eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
        lips_idx = masks.get("lips", np.array([], dtype=np.int64))
        if use_pbr:
            skin_mask = np.ones(len(verts), dtype=bool)
        else:
            skin_mask = apply_skin_and_sign_vertex_colors(
                verts, faces, v_colors, masks, schema, params, skin_rgb
            )
        apply_custom_cues_surface(
            verts,
            v_colors,
            masks,
            skin_mask,
            nose_protect,
            lips_idx,
            eyeball_l_idx,
            eyeball_r_idx,
            params.get("custom_3d_effects") or [],
        )

        # 4. Sparse Loop subdivision (5,023 -> ~20k verts) + UV seam split
        subdiv_ms = 0.0
        pbr_meta: Dict[str, Any] = {"pbr_applied": False}
        pbr_material = None
        if subdiv_op is not None:
            t_sub = time.perf_counter()
            verts_hi = subdiv_op.subdivide_vertices(verts)
            subdiv_ms = (time.perf_counter() - t_sub) * 1000.0

            verts_export = verts_hi[subdiv_op.split_v_idx]
            faces_export = subdiv_op.split_faces
            uv_export = subdiv_op.split_uv

            if use_pbr:
                from trimesh.visual.material import PBRMaterial

                pbr_res = compose_skin_pbr(
                    schema=schema,
                    params=params,
                    geriatric_strength=geriatric_strength,
                    resolution=self.texture_size,
                )
                pbr_material = PBRMaterial(
                    baseColorTexture=pbr_res.albedo,
                    normalTexture=pbr_res.normal,
                    metallicRoughnessTexture=pbr_res.metallic_roughness,
                    occlusionTexture=pbr_res.ao,
                    metallicFactor=0.0,
                    roughnessFactor=1.0,
                )
                colors_export = None
                pbr_meta = {
                    "pbr_applied": True,
                    "pbr_cache_hit": pbr_res.cache_hit,
                    "pbr_build_ms": pbr_res.build_ms,
                    "pbr_resolution": pbr_res.resolution,
                    "pbr_cache_key": pbr_res.cache_key,
                }
            else:
                colors_hi = subdiv_op.subdivide_colors(v_colors)
                paint_eyeball_vertex_colors(verts_hi, colors_hi, subdiv_op.masks_hi, schema, tints, age_years)
                colors_export = colors_hi[subdiv_op.split_v_idx]

            active_verts = verts_hi
            active_faces = subdiv_op.faces_hi
            active_masks = subdiv_op.masks_hi
        else:
            paint_eyeball_vertex_colors(verts, v_colors, masks, schema, tints, age_years)
            if uv_data is not None:
                verts_export, faces_export, uv_export, colors_export = split_mesh_on_uv_seams(
                    verts, faces, uv_data["vt"], uv_data["ft"], v_colors
                )
            else:
                verts_export, faces_export, uv_export, colors_export = verts, faces, None, v_colors
            active_verts = verts
            active_faces = faces
            active_masks = masks

        scene = trimesh.Scene()
        head_mesh = build_head_trimesh(
            verts_export, faces_export, uv_export, colors_export, pbr_material=pbr_material
        )
        head_mesh.metadata["anatomica_material"] = "skin" if use_pbr else "skin_vertex"
        head_mesh.metadata["pbr_applied"] = bool(use_pbr)
        scene.add_geometry(head_mesh, node_name="flame_head", geom_name="flame_head")

        # 5. Step 3 Anatomical attachments, shirt bust & clear wet secretions (or transitional fallback)
        use_attachments = bool(
            self.enable_attachments and subdiv_op is not None and attachments_available()
        )
        attachment_parts: list[str] = []
        attachments_ms = 0.0
        if use_attachments:
            t_att = time.perf_counter()
            for part_name, part_mesh in build_shirt_bust_meshes(
                active_verts, active_faces, skin_rgb, schema, age_years=age_years
            ):
                scene.add_geometry(part_mesh, node_name=part_name, geom_name=part_name)
                attachment_parts.append(part_name)

            for part_name, part_mesh in build_anatomical_attachments(
                active_verts, active_faces, active_masks, schema, params, age_years=age_years
            ):
                scene.add_geometry(part_mesh, node_name=part_name, geom_name=part_name)
                attachment_parts.append(part_name)

            for part_name, part_mesh in build_wet_secretion_meshes(active_verts, active_masks, tints):
                scene.add_geometry(part_mesh, node_name=part_name, geom_name=part_name)
                attachment_parts.append(part_name)

            add_flame_custom_cue_geometry(
                scene,
                active_verts,
                active_masks,
                params.get("custom_3d_effects") or [],
                skin_rgb,
            )
            attachments_ms = (time.perf_counter() - t_att) * 1000.0
        else:
            neck_cap = build_neck_cap_mesh(active_verts, active_faces, skin_rgb)
            if neck_cap is not None:
                scene.add_geometry(neck_cap, node_name="flame_neck_cap")

            add_flame_epiphora_drops(scene, active_verts, active_masks, tints)
            add_flame_custom_cue_geometry(
                scene,
                active_verts,
                active_masks,
                params.get("custom_3d_effects") or [],
                skin_rgb,
            )
            for hair_name, hair_part in build_flame_hair(
                active_verts, active_faces, active_masks, schema, age_years=age_years
            ):
                scene.add_geometry(hair_part, node_name=hair_name)
            add_flame_eyebrows(scene, active_verts, active_masks, weights, schema, age_years=age_years)
            add_secretion_beads(scene, active_verts, active_masks, tints)

        # 6. Step 5 FLAME LBS + SUPR glTF Morph Targets & Clinical Rig Profile
        morph_targets: Optional[Dict[str, Dict[str, np.ndarray]]] = None
        morphs_applied = False
        morph_build_ms = 0.0
        rig_profile: Optional[Dict[str, Any]] = None
        if self.enable_morphs and subdiv_op is not None and "J_regressor" in flame_data:
            t_morph = time.perf_counter()
            active_atts = get_active_surface_attachments(schema, age_years) if use_attachments else {}
            morph_targets = compute_scene_morph_targets(
                verts_5k=verts,
                verts_pre_clinical_5k=verts_pre_clinical,
                verts_hi=active_verts,
                masks=masks,
                flame_data=flame_data,
                subdiv_op=subdiv_op,
                params=params,
                scene=scene,
                active_attachments=active_atts,
            )
            rig_profile = build_clinical_animation_profile(
                schema=schema,
                params=params,
                verts_5k=verts,
                flame_data=flame_data,
            )
            morphs_applied = True
            morph_build_ms = (time.perf_counter() - t_morph) * 1000.0

        meta: Dict[str, Any] = {
            "subdiv_applied": subdiv_op is not None,
            "subdiv_ms": round(subdiv_ms, 3),
            "head_vertices": int(len(verts_export)),
            "head_faces": int(len(faces_export)),
            "has_uv": uv_export is not None,
            "attachments_applied": use_attachments,
            "attachments_ms": round(attachments_ms, 2),
            "attachment_parts": attachment_parts,
            "morphs_applied": morphs_applied,
            "morph_build_ms": round(morph_build_ms, 2),
            "morph_target_names": list(MORPH_TARGET_NAMES) if morphs_applied else [],
            "clinical_rig": rig_profile,
            "_morph_targets": morph_targets,
            **pbr_meta,
        }
        return scene, meta
