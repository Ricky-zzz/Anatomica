import logging
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw
from config.settings import settings
from src.renderers.base import BaseRenderer, RenderResult
from src.schema.trait_schema import TraitSchema

logger = logging.getLogger(__name__)


class ParametricRenderer(BaseRenderer):
    """Arm 2: Parametric 3D Head model (FLAME 2023 Open / FLAME-compatible anatomical mesh)."""

    _FLAME_CACHE: Dict[str, Dict[str, Any]] = {}
    _MASK_CACHE: Dict[str, Dict[str, np.ndarray]] = {}

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = Path(model_path) if model_path else settings.flame_model_path

    def _resolve_flame_path(self) -> Optional[Path]:
        if self.model_path.exists():
            return self.model_path
        alt_open = self.model_path.parent / "flame2023_Open.pkl"
        if alt_open.exists():
            return alt_open
        return None

    def render(self, schema: TraitSchema, output_path: Path) -> RenderResult:
        start_time = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        glb_path = output_path.with_suffix(".glb")

        params = self.map_schema_to_parameters(schema)
        flame_file = self._resolve_flame_path()

        try:
            if flame_file is not None:
                scene = self._build_flame_scene(flame_file, schema, params)
                model_source = f"FLAME 2023 Open ({flame_file.name}, CPU)"
                is_flame = True
            else:
                scene = self._build_parametric_head_scene(schema, params)
                model_source = "Parametric 3D Anatomical Head (FLAME-compatible, CPU)"
                is_flame = False

            scene.export(str(glb_path))
            self._render_scene_offscreen(scene, output_path)
            elapsed_ms = (time.time() - start_time) * 1000.0
            return RenderResult(
                arm="arm2_parametric",
                image_path=output_path,
                metadata={
                    "model_source": model_source,
                    "is_flame_native": is_flame,
                    "is_schematic": False,
                    "glb_path": str(glb_path),
                    "glb_file": glb_path.name,
                    "parameters": params,
                    "model_path": str(flame_file or self.model_path),
                },
                generation_time_ms=elapsed_ms,
            )
        except Exception as exc:
            logger.error(f"3D offscreen rendering failed: {exc}. Falling back to schematic rendering.")
            self._render_schematic_mesh(schema, params, output_path)
            elapsed_ms = (time.time() - start_time) * 1000.0
            return RenderResult(
                arm="arm2_parametric",
                image_path=output_path,
                metadata={
                    "model_source": "Parametric 3D Schematic Fallback",
                    "is_flame_native": False,
                    "is_schematic": True,
                    "glb_path": str(glb_path) if glb_path.exists() else None,
                    "glb_file": glb_path.name if glb_path.exists() else None,
                    "parameters": params,
                },
                generation_time_ms=elapsed_ms,
                error=str(exc),
            )

    def map_schema_to_parameters(self, schema: TraitSchema) -> Dict[str, Any]:
        """Translates clinical traits deterministically into geometry and material values."""
        monk_palette = {
            "monk_1": (246, 237, 228),
            "monk_2": (243, 231, 219),
            "monk_3": (244, 216, 186),
            "monk_4": (228, 184, 144),
            "monk_5": (198, 146, 104),
            "monk_6": (160, 114, 78),
            "monk_7": (128, 86, 58),
            "monk_8": (94, 62, 44),
            "monk_9": (64, 44, 34),
            "monk_10": (42, 32, 27),
        }

        base_albedo = monk_palette.get(schema.skin_tone.value, (214, 163, 124))

        overrides = dict(getattr(schema, "parametric_overrides", None) or {})
        sign_gains: Dict[str, float] = dict(overrides.get("sign_gains") or {})
        skin_tone_shift = float(overrides.get("skin_tone_shift", 0.0))
        aging_boost = float(overrides.get("aging_boost", 1.0))
        dimorphism_boost = float(overrides.get("dimorphism_boost", 1.0))
        # Clamp retry nudges to sane thesis-defensible ranges
        skin_tone_shift = float(np.clip(skin_tone_shift, -3.0, 3.0))
        aging_boost = float(np.clip(aging_boost, 0.5, 2.0))
        dimorphism_boost = float(np.clip(dimorphism_boost, 0.5, 2.0))

        if skin_tone_shift != 0.0:
            # Positive shift = darker (toward higher Monk numbers), negative = lighter.
            base_albedo = tuple(
                int(np.clip(c - skin_tone_shift * 14.0, 0, 255)) for c in base_albedo
            )

        def _gain(sign_id: str) -> float:
            try:
                return float(np.clip(float(sign_gains.get(sign_id, 1.0)), 0.2, 2.5))
            except Exception:
                return 1.0

        material_tints = {
            "sclera_tint_yellow": 0.0,
            "skin_tint_yellow": 0.0,
            "lips_pallor_level": 0.0,
            "lips_cyanosis_level": 0.0,
            "cheeks_flush_red": 0.0,
            "diaphoresis_level": 0.0,
            "rhinorrhea_level": 0.0,
            "glassy_eyes_level": 0.0,
            "epiphora_left": 0.0,
            "epiphora_right": 0.0,
        }

        blendshape_weights = {
            "ptosis_left": 0.0,
            "ptosis_right": 0.0,
            "facial_droop_left": 0.0,
            "facial_droop_right": 0.0,
            "periorbital_edema": 0.0,
        }

        for s in schema.signs:
            base_intensity = 0.35 if s.severity.value == "mild" else (0.65 if s.severity.value == "moderate" else 0.95)
            intensity = float(np.clip(base_intensity * _gain(s.sign), 0.0, 1.5))

            if s.sign == "jaundice":
                material_tints["sclera_tint_yellow"] = max(material_tints["sclera_tint_yellow"], intensity)
                material_tints["skin_tint_yellow"] = max(material_tints["skin_tint_yellow"], intensity * 0.65)
            elif s.sign == "pallor":
                material_tints["lips_pallor_level"] = max(material_tints["lips_pallor_level"], intensity)
            elif s.sign == "cyanosis":
                material_tints["lips_cyanosis_level"] = max(material_tints["lips_cyanosis_level"], intensity)
            elif s.sign == "flushing":
                material_tints["cheeks_flush_red"] = max(material_tints["cheeks_flush_red"], intensity)
            elif s.sign == "diaphoresis":
                material_tints["diaphoresis_level"] = max(material_tints["diaphoresis_level"], intensity)
            elif s.sign == "rhinorrhea":
                material_tints["rhinorrhea_level"] = max(material_tints["rhinorrhea_level"], intensity)
            elif s.sign == "glassy_eyes":
                material_tints["glassy_eyes_level"] = max(material_tints["glassy_eyes_level"], intensity)
            elif s.sign == "epiphora":
                if s.laterality and s.laterality.value == "left":
                    material_tints["epiphora_left"] = intensity
                elif s.laterality and s.laterality.value == "right":
                    material_tints["epiphora_right"] = intensity
                else:
                    material_tints["epiphora_left"] = intensity
                    material_tints["epiphora_right"] = intensity
            elif s.sign == "ptosis":
                if s.laterality and s.laterality.value == "left":
                    blendshape_weights["ptosis_left"] = intensity
                elif s.laterality and s.laterality.value == "right":
                    blendshape_weights["ptosis_right"] = intensity
                else:
                    blendshape_weights["ptosis_left"] = intensity
                    blendshape_weights["ptosis_right"] = intensity
            elif s.sign == "facial_droop":
                if s.laterality and s.laterality.value == "left":
                    blendshape_weights["facial_droop_left"] = intensity
                elif s.laterality and s.laterality.value == "right":
                    blendshape_weights["facial_droop_right"] = intensity
                else:
                    blendshape_weights["facial_droop_left"] = intensity
                    blendshape_weights["facial_droop_right"] = intensity
            elif s.sign == "periorbital_edema":
                blendshape_weights["periorbital_edema"] = intensity

        age_years = self._resolve_age_years(schema)

        supported_custom_categories = {"swelling", "scar", "bleeding", "bruise", "rash"}
        custom_3d_effects: List[Dict[str, Any]] = []
        unsupported_custom_cues: List[Dict[str, Any]] = []
        for cue in getattr(schema, "custom_cues", []) or []:
            cat = (cue.category or "other").strip().lower()
            base_int = 0.45 if cue.severity.value == "mild" else (0.78 if cue.severity.value == "moderate" else 1.12)
            eff_int = float(np.clip(base_int * _gain(cue.id), 0.15, 1.8))
            entry = {
                "id": cue.id,
                "description": cue.description,
                "category": cat,
                "region": (cue.region or "face").strip().lower(),
                "laterality": cue.laterality.value if cue.laterality else None,
                "orientation": cue.orientation,
                "intensity": eff_int,
            }
            if cat in supported_custom_categories:
                custom_3d_effects.append(entry)
            else:
                unsupported_custom_cues.append(entry)

        return {
            "base_albedo_rgb": base_albedo,
            "material_tints": material_tints,
            "blendshape_weights": blendshape_weights,
            "custom_3d_effects": custom_3d_effects,
            "unsupported_custom_cues": unsupported_custom_cues,
            "shape_identity_dim": 100,
            "expression_dim": 50,
            "demographic": {"sex": schema.sex.value, "age": schema.age.value},
            "age_years": age_years,
            "aging_boost": aging_boost,
            "dimorphism_boost": dimorphism_boost,
            "skin_tone_shift": skin_tone_shift,
            "sign_gains": sign_gains,
        }

    # ------------------------------------------------------------------
    # Demographic helpers (continuous age + maturity curves)
    # ------------------------------------------------------------------
    AGE_DEFAULT_YEARS = {
        "infant": 0.8,
        "child": 7.0,
        "adolescent": 15.0,
        "adult": 35.0,
        "geriatric": 76.0,
    }

    def _resolve_age_years(self, schema: TraitSchema) -> float:
        try:
            v = getattr(schema, "age_years", None)
            if v is not None:
                return float(np.clip(float(v), 0.0, 100.0))
        except Exception:
            pass
        return float(self.AGE_DEFAULT_YEARS.get(schema.age.value, 35.0))

    @staticmethod
    def _maturity_factor(age_years: float) -> float:
        """Anatomical sexual-dimorphism maturity 0..1 (babies show almost no adult bone traits)."""
        anchors = [
            (0.0, 0.05), (1.0, 0.08), (2.0, 0.12), (6.0, 0.25),
            (10.0, 0.42), (12.0, 0.55), (15.0, 0.75), (18.0, 0.95),
            (25.0, 1.0), (60.0, 1.0), (75.0, 0.90), (90.0, 0.80),
        ]
        a = float(age_years)
        if a <= anchors[0][0]:
            return anchors[0][1]
        for (x0, y0), (x1, y1) in zip(anchors[:-1], anchors[1:]):
            if a <= x1:
                t = (a - x0) / max(x1 - x0, 1e-6)
                return float(y0 + t * (y1 - y0))
        return anchors[-1][1]

    @staticmethod
    def _geriatric_factor(age_years: float, age_label: str) -> float:
        """Structural-aging strength: 0 below ~45y, ramps to ~1 at 75y, up to ~1.4 at 90y."""
        if age_label == "geriatric" and age_years < 50.0:
            # Explicit geriatric label without numeric age still ages fully
            base = 1.0
        else:
            a = float(age_years)
            if a < 45.0:
                base = 0.0
            elif a < 60.0:
                base = (a - 45.0) / 15.0 * 0.45
            elif a < 75.0:
                base = 0.45 + (a - 60.0) / 15.0 * 0.55
            else:
                base = 1.0 + min((a - 75.0) / 15.0, 1.0) * 0.4
            if age_label == "geriatric":
                base = max(base, 1.0)
        return float(base)

    @staticmethod
    def _iris_radius_factor(age_label: str, age_years: float) -> float:
        """Neotenous eyes: infants read clearly larger relative to the eye opening."""
        table = {"infant": 0.52, "child": 0.48, "adolescent": 0.46, "adult": 0.44, "geriatric": 0.42}
        base = table.get(age_label, 0.44)
        if age_years < 2.0:
            base = 0.52
        elif age_years < 6.0:
            base = 0.50
        return float(base)

    @staticmethod
    def _color_mesh(mesh: Any, rgba: np.ndarray) -> Any:
        mesh.visual.vertex_colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(mesh.vertices), 1))
        return mesh

    @staticmethod
    def _blend_rgb(base: Tuple[int, int, int], target: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int]:
        a = float(np.clip(alpha, 0.0, 1.0))
        return tuple(int(round((1.0 - a) * b + a * t)) for b, t in zip(base, target))

    @staticmethod
    def _create_smooth_eyelid(radius: float, y_min: float, y_max: float, z_min_deg: float = -15.0) -> Any:
        """Build a smooth UV spherical shell so eyelid margins have no jagged icosphere edges."""
        import trimesh

        n_lat, n_lon = 14, 28
        phis = np.linspace(np.arcsin(np.clip(y_min, -0.99, 0.99)), np.arcsin(np.clip(y_max, -0.99, 0.99)), n_lat)
        thetas = np.linspace(np.radians(-78.0), np.radians(78.0), n_lon)
        verts: List[List[float]] = []
        for phi in phis:
            for theta in thetas:
                x = radius * np.cos(phi) * np.sin(theta)
                y = radius * np.sin(phi)
                z = radius * np.cos(phi) * np.cos(theta)
                verts.append([x, y, z])

        faces: List[List[int]] = []
        for i in range(n_lat - 1):
            for j in range(n_lon - 1):
                a = i * n_lon + j
                b = a + 1
                c = a + n_lon
                d = c + 1
                faces.append([a, b, d])
                faces.append([a, d, c])

        return trimesh.Trimesh(vertices=np.array(verts), faces=np.array(faces), process=False)

    def _load_flame_masks(self, flame_dir: Path) -> Dict[str, np.ndarray]:
        """Load optional FLAME_masks.pkl vertex region indices from the same directory (cached)."""
        masks_path = flame_dir / "FLAME_masks.pkl"
        if not masks_path.exists():
            return {}
        cache_key = str(masks_path.resolve())
        if cache_key in self._MASK_CACHE:
            return self._MASK_CACHE[cache_key]
        try:
            with open(masks_path, "rb") as f:
                raw = pickle.load(f, encoding="latin1")
            parsed = {k: np.asarray(v, dtype=np.int64) for k, v in raw.items()}
            self._MASK_CACHE[cache_key] = parsed
            return parsed
        except Exception as exc:
            logger.warning(f"Could not load FLAME_masks.pkl: {exc}")
            return {}

    @staticmethod
    def _cap_neck_boundary(
        verts: np.ndarray,
        faces: np.ndarray,
        v_colors: np.ndarray,
        skin_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Close the open bottom neck loop so orbiting underneath shows a solid bust."""
        import trimesh

        tmp = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        single_rows = trimesh.grouping.group_rows(tmp.edges_sorted, require_count=1)
        if len(single_rows) == 0:
            return verts, faces, v_colors

        b_edges = tmp.edges_sorted[single_rows]
        neck_edges = [e for e in b_edges if verts[e[0], 1] < -0.5 and verts[e[1], 1] < -0.5]
        if not neck_edges:
            return verts, faces, v_colors

        loop_verts = np.unique(np.asarray(neck_edges).ravel())
        cap_center = verts[loop_verts].mean(axis=0)
        cap_center[1] -= 0.02
        cap_idx = len(verts)

        cap_color = np.append(skin_rgb * 0.88, 255.0)
        new_verts = np.vstack([verts, cap_center[None, :]])
        new_colors = np.vstack([v_colors, cap_color[None, :]])

        cap_faces: List[List[int]] = []
        for a, b in neck_edges:
            va, vb = new_verts[int(a)], new_verts[int(b)]
            normal = np.cross(vb - va, cap_center - va)
            if normal[1] <= 0:
                cap_faces.append([int(a), int(b), cap_idx])
            else:
                cap_faces.append([int(b), int(a), cap_idx])

        new_faces = np.vstack([faces, np.asarray(cap_faces, dtype=np.int64)])
        return new_verts, new_faces, new_colors

    def _create_hair_lock(
        self,
        top: np.ndarray,
        bottom: np.ndarray,
        radius_top: float,
        radius_bottom: float,
        out_z: float = 0.012,
    ) -> Any:
        """Tapered frontal side-framing hair lock (tube from temple down past the jaw)."""
        import trimesh

        n_pts, n_ring = 8, 8
        centers = np.linspace(np.asarray(top, dtype=np.float64), np.asarray(bottom, dtype=np.float64), n_pts)
        radii = np.linspace(radius_top, radius_bottom, n_pts)
        ring_angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        tube_verts: List[List[float]] = []
        for pt, rad in zip(centers, radii):
            for ang in ring_angles:
                tube_verts.append([pt[0] + rad * np.cos(ang) * 0.7, pt[1] + rad * np.sin(ang), pt[2] + out_z + rad * np.cos(ang) * 0.4])
        tube_faces: List[List[int]] = []
        for i in range(n_pts - 1):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                a, b = i * n_ring + j, i * n_ring + jn
                c, d = (i + 1) * n_ring + j, (i + 1) * n_ring + jn
                tube_faces.append([a, c, d])
                tube_faces.append([a, d, b])
        return trimesh.Trimesh(vertices=np.array(tube_verts), faces=np.array(tube_faces), process=False)

    def _build_flame_hair(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        masks: Dict[str, np.ndarray],
        schema: TraitSchema,
        age_years: float = 35.0,
    ) -> List[Tuple[str, Any]]:
        """Frontal-visible hair archetypes: hairline shape, crown volume, and side framing read in 2D."""
        import trimesh

        if "scalp" not in masks:
            return []
        age_label = schema.age.value
        # Infants keep a nearly bare crown so the neotenous forehead/cranium dominates
        if age_label == "infant" and age_years < 1.5:
            return []
        is_female = schema.sex.value == "female"
        is_other = schema.sex.value == "other"
        is_geriatric = age_label == "geriatric" or age_years >= 65.0

        exclude = set()
        for key in ("face", "forehead", "left_ear", "right_ear", "neck"):
            if key in masks:
                exclude.update(masks[key].tolist())
        scalp_ids = masks["scalp"]
        scalp_verts = verts[scalp_ids]
        keep_mask = np.ones(len(scalp_ids), dtype=bool)
        # Geriatric male: receding M-shaped frontotemporal hairline + thinner crown (POST-SCALE coords)
        if (not is_female and not is_other) and is_geriatric:
            for i, vid in enumerate(scalp_ids):
                x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
                # Recede frontotemporal temples (front hemisphere z > -0.05)
                if z > -0.05 and 0.36 < y < 0.76 and 0.16 < abs(x) < 0.44:
                    if abs(x) > 0.24 or y > 0.52:
                        keep_mask[i] = False
                # Thinning front-crown window
                if z > -0.10 and y > 0.74 and abs(x) < 0.20:
                    keep_mask[i] = False
        # Geriatric female: keep crown volume, soften temples only slightly
        elif is_female and is_geriatric:
            for i, vid in enumerate(scalp_ids):
                x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
                if z > 0.0 and 0.44 < y < 0.68 and abs(x) > 0.36:
                    keep_mask[i] = False
        # Adult/child male: squared frontotemporal hairline
        elif not is_female and not is_other:
            for i, vid in enumerate(scalp_ids):
                x, y, z = float(verts[int(vid), 0]), float(verts[int(vid), 1]), float(verts[int(vid), 2])
                if z > 0.0 and 0.38 < y < 0.64 and abs(x) > 0.30:
                    keep_mask[i] = False
        kept_scalp = set(scalp_ids[keep_mask].tolist()) - exclude
        hair_faces = np.array(
            [tri for tri in faces if all(int(idx) in kept_scalp for idx in tri)],
            dtype=np.int64,
        )
        if len(hair_faces) == 0:
            return []

        unique_v, inverse = np.unique(hair_faces.ravel(), return_inverse=True)
        local_faces = inverse.reshape(-1, 3)
        hv = verts[unique_v].copy()

        tmp = trimesh.Trimesh(vertices=hv, faces=local_faces, process=False)
        b_rows = trimesh.grouping.group_rows(tmp.edges_sorted, require_count=1)
        boundary_local = set(tmp.edges_sorted[b_rows].ravel().tolist()) if len(b_rows) > 0 else set()
        ring1_local = set()
        for tri in local_faces:
            t_list = [int(x) for x in tri]
            if any(x in boundary_local for x in t_list):
                ring1_local.update(t_list)
        ring1_local -= boundary_local

        head_center = np.array([0.0, 0.25, -0.25], dtype=np.float64)
        dirs = hv - head_center
        norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)
        unit_dirs = dirs / norms

        # Crown volume by archetype (frontal silhouette cue)
        if age_label == "infant":
            max_offset = 0.006
        elif is_geriatric and not is_female:
            max_offset = 0.014
        elif is_female:
            max_offset = 0.034
        elif is_other:
            max_offset = 0.026
        else:
            max_offset = 0.022
        offsets = np.full(len(hv), max_offset, dtype=np.float64)
        for idx in boundary_local:
            offsets[idx] = 0.002
        for idx in ring1_local:
            offsets[idx] = max_offset * 0.55
        hv += unit_dirs * offsets[:, None]
        hair_rgb = (130, 134, 142) if is_geriatric else ((58, 44, 36) if is_female or is_other else (46, 34, 28))

        parts: List[Tuple[str, Any]] = []
        cap_mesh = trimesh.Trimesh(vertices=hv, faces=local_faces, process=False)
        self._color_mesh(cap_mesh, (*hair_rgb, 255))
        parts.append(("flame_hair_cap", cap_mesh))

        # Seated crown bun for female archetypes (tucked naturally into the scalp silhouette
        # without side-lock/sideburn tubes that clip through cheek/temple vertices).
        if is_female and age_label in ("child", "adolescent", "adult", "geriatric"):
            bun = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
            bv = bun.vertices.copy()
            bv[:, 0] *= 0.27
            bv[:, 1] *= 0.17
            bv[:, 2] *= 0.22
            crown_top_y = float(hv[:, 1].max())
            bv[:, 1] += crown_top_y + 0.015
            bv[:, 2] -= 0.24
            bun.vertices = bv
            self._color_mesh(bun, (*hair_rgb, 255))
            parts.append(("flame_hair_bun", bun))
        return parts

    def _create_smooth_brow_arch(
        self,
        verts: np.ndarray,
        eb_center: np.ndarray,
        eb_radius: float,
        er_top_y: float,
        droop_w: float,
        is_female: bool,
        thin_factor: float = 1.0,
        lift_boost: float = 0.0,
    ) -> Any:
        """Sweep a continuous smooth tapered brow arch fitted cleanly onto FLAME's brow ridge."""
        import trimesh

        n_pts = 11
        n_ring = 10
        xs = np.linspace(eb_center[0] - 1.28 * eb_radius, eb_center[0] + 1.28 * eb_radius, n_pts)
        arch_lift = (0.022 if is_female else 0.010) + float(lift_boost)
        thick_x = (0.011 if is_female else 0.015) * float(thin_factor)
        thick_y = (0.012 if is_female else 0.017) * float(thin_factor)

        front_mask = verts[:, 2] > (eb_center[2] - 0.02)
        front_verts = verts[front_mask] if np.any(front_mask) else verts

        z_samples: List[float] = []
        y_vals: List[float] = []
        for idx, x_pos in enumerate(xs):
            u = (2.0 * idx / (n_pts - 1)) - 1.0
            y_pos = er_top_y + 0.036 + arch_lift * (1.0 - u * u) - 0.014 * droop_w
            band = (np.abs(front_verts[:, 0] - x_pos) < 0.055) & (np.abs(front_verts[:, 1] - y_pos) < 0.055)
            z_surf = float(front_verts[band, 2].max()) if np.any(band) else float(front_verts[np.argmin((front_verts[:, 0] - x_pos) ** 2 + (front_verts[:, 1] - y_pos) ** 2), 2])
            y_vals.append(y_pos)
            z_samples.append(z_surf + 0.018)

        # Gentle 3-point moving smooth on z while staying strictly proud of surface
        c_arr = np.zeros((n_pts, 3), dtype=np.float64)
        c_arr[:, 0] = xs
        c_arr[:, 1] = y_vals
        for idx in range(n_pts):
            lo, hi = max(0, idx - 1), min(n_pts, idx + 2)
            c_arr[idx, 2] = max(z_samples[idx], float(np.mean(z_samples[lo:hi])))

        ring_angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        tube_verts: List[List[float]] = []
        for idx, pt in enumerate(c_arr):
            u = (2.0 * idx / (n_pts - 1)) - 1.0
            taper = max(0.30, 1.0 - 0.68 * (u * u))
            rx = thick_x * taper
            ry = thick_y * taper
            for ang in ring_angles:
                tube_verts.append([
                    pt[0],
                    pt[1] + ry * np.sin(ang),
                    pt[2] + rx * np.cos(ang),
                ])

        tube_faces: List[List[int]] = []
        for i in range(n_pts - 1):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                a = i * n_ring + j
                b = i * n_ring + jn
                c = (i + 1) * n_ring + j
                d = (i + 1) * n_ring + jn
                tube_faces.append([a, c, d])
                tube_faces.append([a, d, b])

        # Cap start and end rings
        start_c_idx = len(tube_verts)
        tube_verts.append(c_arr[0].tolist())
        end_c_idx = len(tube_verts)
        tube_verts.append(c_arr[-1].tolist())
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            tube_faces.append([start_c_idx, jn, j])
            base = (n_pts - 1) * n_ring
            tube_faces.append([end_c_idx, base + j, base + jn])

        return trimesh.Trimesh(vertices=np.array(tube_verts), faces=np.array(tube_faces), process=False)

    def _add_flame_eyebrows(
        self,
        scene: Any,
        verts: np.ndarray,
        eyeball_l_idx: np.ndarray,
        eyeball_r_idx: np.ndarray,
        eye_reg_l_idx: np.ndarray,
        eye_reg_r_idx: np.ndarray,
        weights: Dict[str, float],
        schema: TraitSchema,
        age_years: float = 35.0,
    ) -> None:
        """Smooth brow arches with sex/age cues: faint sparse infant, thick male, arched female, gray thin geriatric."""
        is_female = schema.sex.value == "female"
        is_infant = schema.age.value == "infant" or age_years < 3.0
        is_geriatric = schema.age.value == "geriatric" or age_years >= 65.0
        if is_infant:
            brow_rgb = (150, 120, 105)
        elif is_geriatric:
            brow_rgb = (124, 126, 132)
        else:
            brow_rgb = (52, 36, 30) if is_female else (40, 29, 24)

        for side_name, eb_idx, er_idx, droop_key in [
            ("left", eyeball_l_idx, eye_reg_l_idx, "facial_droop_left"),
            ("right", eyeball_r_idx, eye_reg_r_idx, "facial_droop_right"),
        ]:
            if len(eb_idx) == 0 or len(er_idx) == 0:
                continue
            eb_center = verts[eb_idx].mean(axis=0)
            eb_radius = max(np.ptp(verts[eb_idx][:, 0]) * 0.5, 1e-4)
            er_top_y = float(verts[er_idx][:, 1].max())
            droop_w = weights.get(droop_key, 0.0)

            brow = self._create_smooth_brow_arch(
                verts, eb_center, eb_radius, er_top_y, droop_w, is_female,
                thin_factor=0.45 if is_infant else (0.7 if is_geriatric else 1.0),
                lift_boost=-0.008 if is_infant else (0.004 if is_geriatric else 0.0),
            )
            self._color_mesh(brow, (*brow_rgb, 255))
            scene.add_geometry(brow, node_name=f"brow_{side_name}")

    def _add_flame_epiphora(
        self,
        scene: Any,
        verts: np.ndarray,
        v_colors: np.ndarray,
        masks: Dict[str, np.ndarray],
        eyeball_l_idx: np.ndarray,
        eyeball_r_idx: np.ndarray,
        eye_reg_l_idx: np.ndarray,
        eye_reg_r_idx: np.ndarray,
        tints: Dict[str, float],
    ) -> None:
        """Render visible unilateral/bilateral epiphora (wet lower lid meniscus + overflowing tears)."""
        import trimesh

        face_idx = masks.get("face", np.arange(len(verts), dtype=np.int64))
        face_verts = verts[face_idx]

        for side_name, side_sign, eb_idx, er_idx, tint_key in [
            ("left", 1.0, eyeball_l_idx, eye_reg_l_idx, "epiphora_left"),
            ("right", -1.0, eyeball_r_idx, eye_reg_r_idx, "epiphora_right"),
        ]:
            ep_w = tints.get(tint_key, 0.0)
            if ep_w <= 0 or len(eb_idx) == 0:
                continue

            eb_center = verts[eb_idx].mean(axis=0)
            eb_radius = max(np.ptp(verts[eb_idx][:, 0]) * 0.5, 1e-4)

            # Moist, slightly erythematous lower eyelid rim
            if len(er_idx) > 0:
                er_v = verts[er_idx]
                lower_lid = (
                    (er_v[:, 1] < eb_center[1] - 0.12 * eb_radius)
                    & (er_v[:, 1] > eb_center[1] - 1.15 * eb_radius)
                    & (er_v[:, 2] > eb_center[2] - 0.15 * eb_radius)
                )
                if np.any(lower_lid):
                    lid_ids = er_idx[lower_lid]
                    wet_alpha = 0.28 * ep_w
                    v_colors[lid_ids, :3] = (1.0 - wet_alpha) * v_colors[lid_ids, :3] + wet_alpha * np.array([218.0, 168.0, 172.0])

            # Glistening tear meniscus pool along lower lid margin
            if len(er_idx) > 0:
                er_v = verts[er_idx]
                meniscus_x = eb_center[0] - 0.20 * side_sign * eb_radius
                meniscus_y = eb_center[1] - 0.62 * eb_radius
                m_idx = int(np.argmin((er_v[:, 0] - meniscus_x) ** 2 + (er_v[:, 1] - meniscus_y) ** 2))
                meniscus_pos = er_v[m_idx] + np.array([0.0, 0.002, 0.011])
            else:
                meniscus_pos = eb_center + np.array([0.0, -0.05, eb_radius + 0.012])

            meniscus = trimesh.creation.icosphere(subdivisions=2, radius=0.014 * (0.85 + 0.35 * ep_w))
            meniscus.apply_scale([1.45, 0.72, 0.85])
            meniscus.apply_translation(meniscus_pos)
            self._color_mesh(meniscus, (192, 234, 255, 255))
            scene.add_geometry(meniscus, node_name=f"epiphora_{side_name}_meniscus")

            # Overflowing tear droplets running down the upper cheek
            drop_offsets = [(-0.02 * side_sign, -0.095), (-0.01 * side_sign, -0.175)]
            count = 2 if ep_w >= 0.5 else 1
            for d_i, (dx, dy) in enumerate(drop_offsets[:count]):
                tx = eb_center[0] + dx
                ty = eb_center[1] + dy
                nearest = int(np.argmin((face_verts[:, 0] - tx) ** 2 + (face_verts[:, 1] - ty) ** 2))
                drop_pos = face_verts[nearest] + np.array([0.0, 0.0, 0.011])
                drop = trimesh.creation.icosphere(subdivisions=2, radius=0.015 * (0.85 + 0.25 * ep_w))
                drop.apply_scale([0.78, 1.48, 0.75])
                drop.apply_translation(drop_pos)
                self._color_mesh(drop, (186, 232, 255, 255))
                scene.add_geometry(drop, node_name=f"epiphora_{side_name}_drop_{d_i}")

    @staticmethod
    def _resolve_flame_cue_anchors(
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        eyeball_l_idx: np.ndarray,
        eyeball_r_idx: np.ndarray,
        lips_idx: np.ndarray,
        region: str,
        laterality: Optional[str],
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Return list of (cx, cy, rx, ry, side_sign) anchors in post-scale FLAME coordinates.
        Convention: +X = patient left (viewer right), -X = patient right (viewer left).
        """
        eb_l = verts[eyeball_l_idx].mean(axis=0) if len(eyeball_l_idx) > 0 else np.array([0.22, 0.17, 0.20])
        eb_r = verts[eyeball_r_idx].mean(axis=0) if len(eyeball_r_idx) > 0 else np.array([-0.22, 0.17, 0.20])
        eye_y = 0.5 * (float(eb_l[1]) + float(eb_r[1]))
        eye_x = 0.5 * (abs(float(eb_l[0])) + abs(float(eb_r[0])))
        lip_y = float(verts[lips_idx, 1].mean()) if len(lips_idx) > 0 else -0.30

        paired_regions = {"cheek", "under_eye", "eye", "jaw", "temple"}
        if laterality == "left":
            sides = [1.0]
        elif laterality == "right":
            sides = [-1.0]
        elif laterality == "bilateral" or region in paired_regions:
            sides = [1.0, -1.0]
        else:
            sides = [0.0]

        anchors: List[Tuple[float, float, float, float, float]] = []
        for s in sides:
            if region == "cheek":
                anchors.append((s * (eye_x + 0.12), 0.5 * (eye_y + lip_y) - 0.015, 0.175, 0.175, s))
            elif region == "under_eye":
                anchors.append((s * eye_x, eye_y - 0.145, 0.11, 0.08, s))
            elif region == "eye":
                anchors.append((s * eye_x, eye_y, 0.12, 0.09, s))
            elif region == "jaw":
                anchors.append((s * (eye_x + 0.13), lip_y - 0.06, 0.16, 0.16, s))
            elif region == "temple":
                anchors.append((s * (eye_x + 0.18), eye_y + 0.10, 0.12, 0.12, s))
            elif region == "forehead":
                cx = s * 0.16 if s != 0.0 else 0.0
                anchors.append((cx, eye_y + 0.25, 0.18 if s == 0.0 else 0.13, 0.11, s))
            elif region == "nose":
                anchors.append((s * 0.04, 0.5 * (eye_y + lip_y) + 0.07, 0.08, 0.11, s))
            elif region == "lips":
                cx = s * 0.09 if s != 0.0 else 0.0
                anchors.append((cx, lip_y, 0.13 if s == 0.0 else 0.09, 0.08, s))
            elif region == "chin":
                anchors.append((s * 0.06, lip_y - 0.20, 0.13, 0.11, s))
            elif region == "neck":
                anchors.append((s * 0.12, lip_y - 0.42, 0.16, 0.16, s))
            else:  # general face
                cx = s * 0.24 if s != 0.0 else 0.0
                anchors.append((cx, 0.5 * (eye_y + lip_y), 0.20, 0.20, s))
        return anchors

    def _apply_flame_custom_cues_surface(
        self,
        verts: np.ndarray,
        v_colors: np.ndarray,
        masks: Dict[str, np.ndarray],
        skin_mask: np.ndarray,
        nose_protect: np.ndarray,
        lips_idx: np.ndarray,
        eyeball_l_idx: np.ndarray,
        eyeball_r_idx: np.ndarray,
        effects: List[Dict[str, Any]],
        skin_rgb: np.ndarray,
    ) -> None:
        """Apply vertex displacements (swelling) and skin-color effects (bruise, rash, periwound) on FLAME."""
        if not effects:
            return

        # Exclude eyeballs from all deformations; allow lips only for lip-targeted cues
        no_eye_mask = np.ones(len(verts), dtype=bool)
        for idx_arr in (eyeball_l_idx, eyeball_r_idx):
            if len(idx_arr) > 0:
                no_eye_mask[idx_arr] = False
        lip_mask = np.zeros(len(verts), dtype=bool)
        if len(lips_idx) > 0:
            lip_mask[lips_idx] = True

        for eff in effects:
            cat = eff.get("category", "other")
            region = eff.get("region", "face")
            laterality = eff.get("laterality")
            intensity = float(eff.get("intensity", 0.78))
            anchors = self._resolve_flame_cue_anchors(
                verts, masks, eyeball_l_idx, eyeball_r_idx, lips_idx, region, laterality
            )

            for cx, cy, rx, ry, side_sign in anchors:
                # Strict side-isolation for unilateral cues so opposite side stays untouched
                if side_sign > 0:
                    side_gate = np.clip((verts[:, 0] - 0.02) / 0.08, 0.0, 1.0)
                elif side_sign < 0:
                    side_gate = np.clip((-verts[:, 0] - 0.02) / 0.08, 0.0, 1.0)
                else:
                    side_gate = np.ones(len(verts), dtype=np.float64)

                front_gate = (verts[:, 2] > -0.26).astype(np.float64)
                gauss = np.exp(-(((verts[:, 0] - cx) / rx) ** 2 + ((verts[:, 1] - cy) / ry) ** 2))

                if cat == "swelling":
                    allow_mask = no_eye_mask.astype(np.float64)
                    if region == "lips":
                        allow_mask = allow_mask * lip_mask.astype(np.float64)
                    else:
                        if len(lips_idx) > 0:
                            lv = verts[lips_idx]
                            lx_span = max(float(np.max(np.abs(lv[:, 0]))), 0.16)
                            ly_mid = float(lv[:, 1].mean())
                            ly_half = max(float(np.ptp(lv[:, 1]) * 0.5), 0.07)
                            dx_lip = np.maximum(0.0, np.abs(verts[:, 0]) - (lx_span + 0.02))
                            dy_lip = np.maximum(0.0, np.abs(verts[:, 1] - ly_mid) - (ly_half + 0.02))
                            lip_dist = np.hypot(dx_lip, dy_lip)
                            lip_fade = np.clip(lip_dist / 0.11, 0.0, 1.0)
                            allow_mask = allow_mask * lip_fade
                        if region not in ("nose",):
                            allow_mask = allow_mask * nose_protect.astype(np.float64)
                    puff_w = gauss * side_gate * front_gate * allow_mask
                    if region in ("cheek", "jaw", "temple", "face") and side_sign != 0.0:
                        verts[:, 0] += side_sign * 0.112 * intensity * puff_w
                        verts[:, 2] += 0.098 * intensity * puff_w
                        verts[:, 1] -= 0.014 * intensity * puff_w
                    elif region == "lips":
                        verts[:, 2] += 0.075 * intensity * puff_w
                        verts[:, 1] += 0.015 * intensity * puff_w * np.sign(verts[:, 1] - cy)
                    else:
                        verts[:, 2] += 0.090 * intensity * puff_w
                        if side_sign != 0.0:
                            verts[:, 0] += side_sign * 0.050 * intensity * puff_w
                    # Subtle taut warm blush so frontal lighting reads cheek/tissue swelling cleanly
                    blush_alpha = np.clip(puff_w, 0.0, 1.0) * min(0.24 * intensity, 0.34) * skin_mask
                    v_colors[:, :3] = (1.0 - blush_alpha[:, None]) * v_colors[:, :3] + blush_alpha[:, None] * np.array(
                        [218.0, 108.0, 102.0]
                    )

                elif cat == "bruise":
                    core = np.exp(-(((verts[:, 0] - cx) / (rx * 0.72)) ** 2 + ((verts[:, 1] - cy) / (ry * 0.72)) ** 2))
                    halo = np.exp(-(((verts[:, 0] - cx) / (rx * 1.15)) ** 2 + ((verts[:, 1] - cy) / (ry * 1.15)) ** 2))
                    h_alpha = np.clip(halo * side_gate * front_gate, 0.0, 1.0) * min(0.28 * intensity, 0.38) * skin_mask
                    v_colors[:, :3] = (1.0 - h_alpha[:, None]) * v_colors[:, :3] + h_alpha[:, None] * np.array(
                        [138.0, 126.0, 84.0]
                    )
                    c_alpha = np.clip(core * side_gate * front_gate, 0.0, 1.0) * min(0.62 * intensity, 0.75) * skin_mask
                    v_colors[:, :3] = (1.0 - c_alpha[:, None]) * v_colors[:, :3] + c_alpha[:, None] * np.array(
                        [86.0, 62.0, 118.0]
                    )

                elif cat == "rash":
                    # Deterministic organic patchy pattern over the requested anatomical region
                    patch = 0.55 + 0.45 * np.sin(verts[:, 0] * 48.0) * np.cos(verts[:, 1] * 52.0)
                    r_alpha = (
                        np.clip(gauss * patch * side_gate * front_gate, 0.0, 1.0)
                        * min(0.58 * intensity, 0.72)
                        * skin_mask
                    )
                    v_colors[:, :3] = (1.0 - r_alpha[:, None]) * v_colors[:, :3] + r_alpha[:, None] * np.array(
                        [216.0, 72.0, 78.0]
                    )

                elif cat in ("bleeding", "scar"):
                    # Soft localized periwound irritation around the scar/cut line
                    peri = np.exp(-(((verts[:, 0] - cx) / (rx * 0.65)) ** 2 + ((verts[:, 1] - cy) / (ry * 1.05)) ** 2))
                    tint_rgb = np.array([186.0, 62.0, 64.0]) if cat == "bleeding" else np.array([196.0, 128.0, 126.0])
                    p_alpha = (
                        np.clip(peri * side_gate * front_gate, 0.0, 1.0)
                        * min((0.30 if cat == "bleeding" else 0.16) * intensity, 0.40)
                        * skin_mask
                    )
                    v_colors[:, :3] = (1.0 - p_alpha[:, None]) * v_colors[:, :3] + p_alpha[:, None] * tint_rgb

    @staticmethod
    def _project_xy_to_flame_surface(front_verts: np.ndarray, px: float, py: float, z_offset: float = 0.008) -> np.ndarray:
        """Interpolate smooth frontal Z surface height at (px, py) from nearest FLAME face vertices."""
        d2 = (front_verts[:, 0] - px) ** 2 + (front_verts[:, 1] - py) ** 2
        k = min(4, len(front_verts))
        idx = np.argpartition(d2, k - 1)[:k]
        weights = 1.0 / (np.sqrt(d2[idx]) + 1e-4)
        weights /= weights.sum()
        z_interp = float(np.dot(weights, front_verts[idx, 2]))
        # Stay at least slightly proud of the single nearest vertex so no clipping occurs on curved cheeks
        z_max_near = float(front_verts[idx[np.argmin(d2[idx])], 2])
        z_pos = max(z_interp, z_max_near - 0.003) + z_offset
        return np.array([px, py, z_pos], dtype=np.float64)

    @staticmethod
    def _create_surface_strip_mesh(
        points: np.ndarray,
        width_r: float = 0.010,
        depth_r: float = 0.007,
        n_ring: int = 10,
    ) -> Any:
        """Sweep a smooth tapered 3D tube along an arbitrary surface-projected polyline."""
        import trimesh

        n_pts = len(points)
        ring_angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        tube_verts: List[List[float]] = []

        for idx, pt in enumerate(points):
            if idx == 0:
                tangent = points[1] - points[0]
            elif idx == n_pts - 1:
                tangent = points[-1] - points[-2]
            else:
                tangent = points[idx + 1] - points[idx - 1]
            tx, ty = float(tangent[0]), float(tangent[1])
            norm = float(np.hypot(tx, ty))
            if norm < 1e-6:
                nx, ny = 1.0, 0.0
            else:
                nx, ny = -ty / norm, tx / norm

            u = (2.0 * idx / max(n_pts - 1, 1)) - 1.0
            taper = max(0.24, 1.0 - 0.76 * (u * u))
            rw = width_r * taper
            rd = depth_r * taper
            for ang in ring_angles:
                ca = float(np.cos(ang))
                sa = float(np.sin(ang))
                tube_verts.append([
                    float(pt[0]) + nx * rw * ca,
                    float(pt[1]) + ny * rw * ca,
                    float(pt[2]) + rd * sa,
                ])

        tube_faces: List[List[int]] = []
        for i in range(n_pts - 1):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                a = i * n_ring + j
                b = i * n_ring + jn
                c = (i + 1) * n_ring + j
                d = (i + 1) * n_ring + jn
                tube_faces.append([a, c, d])
                tube_faces.append([a, d, b])

        start_c_idx = len(tube_verts)
        tube_verts.append(points[0].tolist())
        end_c_idx = len(tube_verts)
        tube_verts.append(points[-1].tolist())
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            tube_faces.append([start_c_idx, jn, j])
            base = (n_pts - 1) * n_ring
            tube_faces.append([end_c_idx, base + j, base + jn])

        return trimesh.Trimesh(vertices=np.array(tube_verts), faces=np.array(tube_faces), process=False)

    def _add_flame_custom_cue_geometry(
        self,
        scene: Any,
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        eyeball_l_idx: np.ndarray,
        eyeball_r_idx: np.ndarray,
        lips_idx: np.ndarray,
        effects: List[Dict[str, Any]],
        skin_rgb: np.ndarray,
    ) -> None:
        """Add crisp surface-hugging 3D geometry for scars, lacerations, and active bleeding droplets."""
        import trimesh

        if not effects:
            return

        face_idx = masks.get("face", np.arange(len(verts), dtype=np.int64))
        face_verts = verts[face_idx]
        front_verts = face_verts[face_verts[:, 2] > 0.02]
        if len(front_verts) < 8:
            front_verts = face_verts

        for eff_idx, eff in enumerate(effects):
            cat = eff.get("category", "other")
            if cat not in ("scar", "bleeding"):
                continue

            region = eff.get("region", "face")
            laterality = eff.get("laterality")
            intensity = float(eff.get("intensity", 0.78))
            orientation = eff.get("orientation") or ("vertical" if region == "under_eye" else "diagonal")
            anchors = self._resolve_flame_cue_anchors(
                verts, masks, eyeball_l_idx, eyeball_r_idx, lips_idx, region, laterality
            )

            length = 0.165 * (0.82 + 0.25 * min(intensity, 1.3))
            if region in ("forehead", "cheek"):
                length *= 1.15
            elif region in ("lips", "nose"):
                length *= 0.75

            for a_idx, (cx, cy, _rx, _ry, side_sign) in enumerate(anchors):
                n_pts = 14
                ts = np.linspace(-0.5, 0.5, n_pts)
                pts = np.zeros((n_pts, 3), dtype=np.float64)
                for i, t in enumerate(ts):
                    if orientation == "horizontal":
                        px = cx + t * length
                        py = cy
                    elif orientation == "diagonal":
                        slope = side_sign if side_sign != 0.0 else 1.0
                        px = cx + t * length * 0.65 * slope
                        py = cy - t * length * 0.75
                    else:  # vertical
                        px = cx
                        py = cy - t * length
                    pts[i] = self._project_xy_to_flame_surface(front_verts, px, py, z_offset=0.010)

                # Smooth Z gently while staying proud of the cheek/face surface
                z_smooth = pts[:, 2].copy()
                for i in range(n_pts):
                    lo, hi = max(0, i - 1), min(n_pts, i + 2)
                    z_smooth[i] = max(pts[i, 2], float(np.mean(pts[lo:hi, 2])))
                pts[:, 2] = z_smooth

                if cat == "bleeding":
                    strip = self._create_surface_strip_mesh(
                        pts,
                        width_r=0.0105 * (0.88 + 0.18 * min(intensity, 1.3)),
                        depth_r=0.008,
                    )
                    self._color_mesh(strip, (142, 16, 22, 255))
                    scene.add_geometry(strip, node_name=f"custom_bleeding_{eff_idx}_{a_idx}")

                    # Add glossy crimson blood droplets trickling down from the lower half of the wound
                    bottom_pt = pts[-1]
                    mid_pt = pts[int(n_pts * 0.65)]
                    drop_specs = [
                        (mid_pt[0] + 0.006 * (side_sign or 1.0), mid_pt[1] - 0.022, 0.012),
                        (bottom_pt[0], bottom_pt[1] - 0.024, 0.014),
                        (bottom_pt[0] - 0.004 * (side_sign or 1.0), bottom_pt[1] - 0.078, 0.013),
                    ]
                    drop_count = 3 if intensity >= 0.6 else 2
                    for d_i, (dx, dy, rad) in enumerate(drop_specs[:drop_count]):
                        d_pos = self._project_xy_to_flame_surface(front_verts, dx, dy, z_offset=0.011)
                        drop = trimesh.creation.icosphere(subdivisions=2, radius=rad)
                        drop.apply_scale([0.75, 1.48, 0.72])
                        drop.apply_translation(d_pos)
                        self._color_mesh(drop, (168, 18, 24, 255))
                        scene.add_geometry(drop, node_name=f"custom_blood_drop_{eff_idx}_{a_idx}_{d_i}")
                else:
                    # Non-bleeding scar: contrast subtly against base skin tone so it reads on all Monk 1-10 tones
                    luma = float(0.299 * skin_rgb[0] + 0.587 * skin_rgb[1] + 0.114 * skin_rgb[2])
                    scar_rgb = (188, 122, 120, 255) if luma > 130.0 else (152, 108, 96, 255)
                    strip = self._create_surface_strip_mesh(
                        pts,
                        width_r=0.0095 * (0.88 + 0.18 * min(intensity, 1.3)),
                        depth_r=0.0065,
                    )
                    self._color_mesh(strip, scar_rgb)
                    scene.add_geometry(strip, node_name=f"custom_scar_{eff_idx}_{a_idx}")

    def _apply_dimorphic_sculpt(
        self,
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        sex: str,
        maturity: float,
        dimorphism_boost: float,
    ) -> np.ndarray:
        """Multi-PC + anatomical region sculpt for male/female bone structure (age-gated).

        Tuned for frontal 512px readability (pre-oral): ~2x jaw/chin/brow vs
        naive PCA so adult M/F separate clearly in silhouette + shading.
        Still CPU, deterministic, single neutral template.

        COORDINATES ARE POST-SCALE (head height 2.25, eyes x=±0.22/y=0.17,
        lips x=±0.20/y=-0.30, ears x=±0.54). Do NOT use native FLAME units here.
        """
        strength = float(np.clip(maturity * dimorphism_boost, 0.0, 1.2))
        if strength <= 0.01:
            return verts
        direction = 1.0 if sex == "male" else (-1.0 if sex == "female" else 0.0)
        if direction == 0.0:
            # 'other': keep neutral, add very slight softening for inclusivity
            return verts
        face_idx = masks.get("face", np.array([], dtype=np.int64))
        forehead_idx = masks.get("forehead", np.array([], dtype=np.int64))
        nose_idx = masks.get("nose", np.array([], dtype=np.int64))
        lips_idx = masks.get("lips", np.array([], dtype=np.int64))
        neck_idx = masks.get("neck", np.array([], dtype=np.int64))
        # Jaw width / gonial angle (scaled: jaw angle x≈±0.35, y≈-0.22)
        jaw_w = np.exp(-(((np.abs(verts[:, 0]) - 0.350) / 0.140) ** 2 + ((verts[:, 1] + 0.220) / 0.180) ** 2))
        jaw_w *= (verts[:, 2] > -0.60).astype(np.float64)
        verts[:, 0] += direction * strength * 0.068 * jaw_w * np.sign(verts[:, 0])
        # Chin height/squareness (scaled: chin y≈-0.55 below lips y=-0.30)
        chin_w = np.exp(-((verts[:, 0] / 0.120) ** 2 + ((verts[:, 1] + 0.550) / 0.150) ** 2))
        verts[:, 1] -= direction * strength * 0.038 * chin_w
        verts[:, 2] += direction * strength * 0.022 * chin_w
        # Brow bossing (scaled: ridge above eyes, y≈0.28, x≈±0.22)
        brow_w = np.exp(-(((np.abs(verts[:, 0]) - 0.220) / 0.120) ** 2 + ((verts[:, 1] - 0.280) / 0.070) ** 2))
        verts[:, 2] += direction * strength * 0.030 * brow_w
        # Cheekbone: male flatter/wider, female softer/rounder (subtle Z + X)
        cheek_w = np.exp(-(((np.abs(verts[:, 0]) - 0.330) / 0.100) ** 2 + ((verts[:, 1] - 0.020) / 0.120) ** 2))
        verts[:, 0] += direction * strength * 0.018 * cheek_w * np.sign(verts[:, 0])
        verts[:, 2] += direction * strength * 0.008 * cheek_w
        # Nasal bridge breadth (post-scale nose y spans ~-0.13..+0.25)
        if len(nose_idx) > 0:
            nw = np.exp(-((verts[nose_idx, 1] - 0.04) / 0.14) ** 2)
            verts[nose_idx, 0] += direction * strength * 0.022 * nw * np.sign(verts[nose_idx, 0])
            verts[nose_idx, 2] += direction * strength * 0.008 * nw
        # Lip fullness inverse (female fuller)
        if len(lips_idx) > 0:
            verts[lips_idx, 2] -= direction * strength * 0.014
        # Neck / sternocleidomastoid thickness
        if len(neck_idx) > 0:
            verts[neck_idx, 0] += direction * strength * 0.036 * np.sign(verts[neck_idx, 0])
            verts[neck_idx, 2] += direction * strength * 0.014
        return verts

    def _apply_neoteny_sculpt(
        self,
        verts: np.ndarray,
        masks: Dict[str, np.ndarray],
        age_years: float,
        age_label: str,
    ) -> np.ndarray:
        """Pediatric neoteny: big cranium/forehead dome, short round lower face, button nose.

        Amplified pre-oral so infant/child read instantly in frontal 512px:
        larger cranium-to-face ratio, rounder cheeks, shorter chin.
        POST-SCALE coords (head y -1.31..+0.94, chin bottom ≈-1.31, scalp top +0.94).
        """
        if age_label not in ("infant", "child", "adolescent") and age_years >= 19.0:
            return verts
        # Neoteny strength 1.0 infant -> 0.55 child -> 0.25 adolescent
        if age_years < 2.0 or age_label == "infant":
            s = 1.0
        elif age_years < 12.0 or age_label == "child":
            s = 0.60
        else:
            s = 0.30
        # Expand upper neurocranium / forehead dome (dome y > 0.15)
        upper_w = np.clip((verts[:, 1] - 0.15) / 0.45, 0.0, 1.0) ** 1.5
        verts[:, 1] += s * 0.048 * upper_w
        verts[:, 0] *= (1.0 + s * 0.095 * upper_w)
        verts[:, 2] += s * 0.018 * upper_w
        # Vertically compress lower third (chin y < -0.15)
        lower_w = np.clip((-0.15 - verts[:, 1]) / 0.50, 0.0, 1.0)
        verts[:, 1] += s * 0.085 * lower_w
        # Buccal fat pads (chubby cheeks, scaled: x≈±0.28, y≈-0.15)
        cheek_w = np.exp(-(((np.abs(verts[:, 0]) - 0.280) / 0.140) ** 2 + ((verts[:, 1] + 0.150) / 0.150) ** 2))
        verts[:, 2] += s * 0.038 * cheek_w
        verts[:, 0] += s * 0.016 * cheek_w * np.sign(verts[:, 0])
        # Shorten/soften chin (scaled: chin y≈-0.55)
        chin_w = np.exp(-((verts[:, 0] / 0.140) ** 2 + ((verts[:, 1] + 0.550) / 0.180) ** 2))
        verts[:, 1] += s * 0.034 * chin_w
        verts[:, 2] -= s * 0.013 * chin_w
        # Button nose: shorter, upturned tip (post-scale nose tip y ~ -0.13..0.0)
        nose_idx = masks.get("nose", np.array([], dtype=np.int64))
        if len(nose_idx) > 0:
            tip_w = np.clip((0.02 - verts[nose_idx, 1]) / 0.14, 0.0, 1.0)
            verts[nose_idx, 1] += s * 0.026 * tip_w
            verts[nose_idx, 2] -= s * 0.015 * tip_w
        return verts

    def _apply_geriatric_sculpt(
        self,
        verts: np.ndarray,
        v_colors: np.ndarray,
        masks: Dict[str, np.ndarray],
        geriatric_strength: float,
    ) -> np.ndarray:
        """Structural aging: jowls, tear troughs, nasolabial/marionette grooves, forehead furrows.

        Amplified pre-oral: deeper folds + stronger vertex-color shading so
        geriatric reads in frontal 512px without GPU/normal maps.
        POST-SCALE coords (lips y=-0.30, mouth corners x=±0.20, eyes y=0.17).
        """
        g = float(np.clip(geriatric_strength, 0.0, 1.4))
        if g <= 0.02:
            return verts
        # Jowl sag along lower jaw border (scaled: x≈±0.33, y≈-0.42)
        jowl_w = np.exp(-(((np.abs(verts[:, 0]) - 0.330) / 0.120) ** 2 + ((verts[:, 1] + 0.420) / 0.120) ** 2))
        verts[:, 1] -= g * 0.040 * jowl_w
        verts[:, 2] -= g * 0.015 * jowl_w
        v_colors[:, :3] -= (g * 10.0 * jowl_w)[:, None] * np.array([1.0, 0.9, 0.85])
        # Sub-malar hollowing (cheek volume loss above jowl, scaled: x≈±0.30, y≈-0.15)
        hollow_w = np.exp(-(((np.abs(verts[:, 0]) - 0.300) / 0.100) ** 2 + ((verts[:, 1] + 0.150) / 0.100) ** 2))
        verts[:, 2] -= g * 0.018 * hollow_w
        v_colors[:, :3] -= (g * 8.0 * hollow_w)[:, None] * np.array([1.0, 0.9, 0.85])
        # Nasolabial grooves (ala x≈±0.10/y≈-0.10 -> mouth corner x≈±0.20/y≈-0.30)
        for side in (1.0, -1.0):
            nl = np.exp(-(((verts[:, 0] - side * 0.150) / 0.060) ** 2 + ((verts[:, 1] + 0.200 - (np.abs(verts[:, 0]) - 0.150) * 0.6) / 0.110) ** 2))
            nl *= ((np.abs(verts[:, 0]) > 0.060) & (np.abs(verts[:, 0]) < 0.300) & (verts[:, 1] > -0.360) & (verts[:, 1] < 0.020)).astype(np.float64)
            verts[:, 2] -= g * 0.022 * nl
            v_colors[:, :3] -= (g * 32.0 * nl)[:, None] * np.array([1.0, 0.9, 0.85])
            # Marionette lines (mouth corner x≈±0.20/y≈-0.32 -> chin)
            mar = np.exp(-(((verts[:, 0] - side * 0.220) / 0.045) ** 2 + ((verts[:, 1] + 0.450) / 0.100) ** 2))
            verts[:, 2] -= g * 0.017 * mar
            v_colors[:, :3] -= (g * 28.0 * mar)[:, None] * np.array([1.0, 0.9, 0.85])
        # Tear troughs / under-eye bags + Crow's feet corners (POST-SCALE eye region coords)
        eye_l = masks.get("left_eye_region", np.array([], dtype=np.int64))
        eye_r = masks.get("right_eye_region", np.array([], dtype=np.int64))
        for er_idx in (eye_l, eye_r):
            if len(er_idx) == 0:
                continue
            ev = verts[er_idx]
            cy = float(ev[:, 1].mean())
            cx = float(ev[:, 0].mean())
            trough = np.exp(-(((ev[:, 1] - (cy - 0.065)) / 0.035) ** 2))
            verts[er_idx, 2] -= g * 0.010 * trough
            v_colors[er_idx, :3] -= (g * 20.0 * trough)[:, None] * np.array([1.0, 0.85, 0.8])
            crows = np.exp(-(((np.abs(ev[:, 0]) - (abs(cx) + 0.110)) / 0.045) ** 2 + ((ev[:, 1] - cy) / 0.050) ** 2))
            v_colors[er_idx, :3] -= (g * 16.0 * crows)[:, None] * np.array([1.0, 0.9, 0.85])
        # Forehead furrows (scaled: forehead y≈0.35..0.60, face top 0.64) + glabellar 11s
        fh_idx = masks.get("forehead", np.array([], dtype=np.int64))
        if len(fh_idx) > 0:
            fh = verts[fh_idx]
            furrow = np.zeros(len(fh_idx))
            for fy in (0.400, 0.470, 0.540):
                furrow += np.exp(-((fh[:, 1] - fy) / 0.022) ** 2) * (np.abs(fh[:, 0]) < 0.260)
            glabella = np.exp(-((np.abs(fh[:, 0]) - 0.060) / 0.035) ** 2 - ((fh[:, 1] - 0.300) / 0.060) ** 2)
            verts[fh_idx, 2] -= g * 0.008 * np.clip(furrow + 0.8 * glabella, 0.0, 1.5)
            v_colors[fh_idx, :3] -= (g * 22.0 * np.clip(furrow + 0.8 * glabella, 0.0, 1.5))[:, None] * np.array([1.0, 0.92, 0.88])
        # Lip thinning + nose tip broadening
        lips_idx = masks.get("lips", np.array([], dtype=np.int64))
        if len(lips_idx) > 0:
            verts[lips_idx, 1] *= (1.0 - g * 0.06)
            verts[lips_idx, 2] -= g * 0.003
        nose_idx = masks.get("nose", np.array([], dtype=np.int64))
        if len(nose_idx) > 0:
            tip = np.clip((0.0 - verts[nose_idx, 1]) / 0.08, 0.0, 1.0)
            verts[nose_idx, 0] += g * 0.005 * tip * np.sign(verts[nose_idx, 0])
        return verts

    def _build_flame_scene(self, flame_file: Path, schema: TraitSchema, params: Dict[str, Any]):
        """Load official FLAME 2023 Open pickle + vertex masks and apply deterministic clinical traits."""
        import trimesh

        cache_key = str(flame_file.resolve())
        flame_data = self._FLAME_CACHE.get(cache_key)
        if flame_data is None:
            with open(flame_file, "rb") as f:
                raw_flame = pickle.load(f, encoding="latin1")
            flame_data = {
                "v_template": np.asarray(raw_flame["v_template"], dtype=np.float64),
                "f": np.asarray(raw_flame["f"], dtype=np.int64),
                "shapedirs": np.asarray(raw_flame["shapedirs"], dtype=np.float64),
            }
            self._FLAME_CACHE[cache_key] = flame_data

        masks = self._load_flame_masks(flame_file.parent)
        v_template = flame_data["v_template"]
        faces = flame_data["f"]
        shapedirs = flame_data["shapedirs"]

        verts = v_template.copy()
        # Demographic shape betas on shape PCs (0..299); expression PCs (300..399) stay neutral.
        # Main gender/age read comes from anatomical sculpt below; betas add subtle identity variance.
        age_years = float(params.get("age_years", self._resolve_age_years(schema)))
        maturity = float(np.clip(self._maturity_factor(age_years) * float(params.get("dimorphism_boost", 1.0)), 0.0, 1.2))
        geriatric_strength = float(self._geriatric_factor(age_years, schema.age.value) * float(params.get("aging_boost", 1.0)))
        betas = np.zeros(min(shapedirs.shape[-1], 300), dtype=np.float64)
        if schema.sex.value == "male":
            betas[2] = 0.12 * maturity
        elif schema.sex.value == "female":
            betas[2] = -0.12 * maturity
            betas[7] = 0.08 * maturity
        if schema.age.value == "child" or (6.0 <= age_years < 12.0):
            betas[1] = 0.12
        elif schema.age.value == "infant" or age_years < 3.0:
            betas[1] = 0.15
            betas[4] = 0.08

        verts += np.tensordot(shapedirs[:, :, : len(betas)], betas, axes=([2], [0]))

        # Fixed neutral-template normalization (do NOT re-normalize after morphs:
        # preserves pediatric/geriatric proportions instead of cancelling them).
        neutral_scale = 2.25 / max(float(np.ptp(v_template[:, 1])), 1e-6)
        verts *= neutral_scale
        if "face" in masks and "scalp" in masks:
            core_idx = np.unique(np.concatenate([masks["face"], masks["scalp"]]))
            center = verts[core_idx].mean(axis=0)
            center[1] -= 0.04
            center[2] -= 0.12
        else:
            center = verts.mean(axis=0)
        verts -= center

        weights = params["blendshape_weights"]
        tints = params["material_tints"]
        base_rgb = np.array(params["base_albedo_rgb"], dtype=np.float64)

        # Skin base color (jaundice yellow + subtle pallor desaturation)
        skin_rgb = base_rgb.copy()
        if tints["skin_tint_yellow"] > 0:
            skin_rgb = (1.0 - 0.36 * tints["skin_tint_yellow"]) * skin_rgb + (
                0.36 * tints["skin_tint_yellow"]
            ) * np.array([232.0, 198.0, 78.0])
        if tints["lips_pallor_level"] > 0:
            skin_rgb = (1.0 - 0.18 * tints["lips_pallor_level"]) * skin_rgb + (
                0.18 * tints["lips_pallor_level"]
            ) * np.array([226.0, 214.0, 206.0])

        v_colors = np.tile(np.append(skin_rgb, 255.0), (len(verts), 1))

        # ---- Demographic geometry (order: neoteny -> dimorphism -> aging) ----
        verts = self._apply_neoteny_sculpt(verts, masks, age_years, schema.age.value)
        verts = self._apply_dimorphic_sculpt(verts, masks, schema.sex.value, maturity, float(params.get("dimorphism_boost", 1.0)))
        verts = self._apply_geriatric_sculpt(verts, v_colors, masks, geriatric_strength)

        lips_idx = masks.get("lips", np.array([], dtype=np.int64))
        nose_idx = masks.get("nose", np.array([], dtype=np.int64))
        eyeball_l_idx = masks.get("left_eyeball", np.array([], dtype=np.int64))
        eyeball_r_idx = masks.get("right_eyeball", np.array([], dtype=np.int64))
        eye_reg_l_idx = masks.get("left_eye_region", np.array([], dtype=np.int64))
        eye_reg_r_idx = masks.get("right_eye_region", np.array([], dtype=np.int64))

        exclude_skin = np.unique(
            np.concatenate([idx for idx in (lips_idx, eyeball_l_idx, eyeball_r_idx) if len(idx) > 0])
        ) if any(len(idx) > 0 for idx in (lips_idx, eyeball_l_idx, eyeball_r_idx)) else np.array([], dtype=np.int64)
        skin_mask = np.ones(len(verts), dtype=bool)
        if len(exclude_skin) > 0:
            skin_mask[exclude_skin] = False

        # (Geriatric forehead furrows already carved in _apply_geriatric_sculpt with
        # multi-groove displacement + shading; no single-stripe overlay here.)

        # Smooth Gaussian cheek flush (never spills onto eyeballs/lips)
        if tints["cheeks_flush_red"] > 0:
            cheek_centers = (
                [verts[eyeball_r_idx].mean(axis=0), verts[eyeball_l_idx].mean(axis=0)]
                if len(eyeball_l_idx) > 0 and len(eyeball_r_idx) > 0
                else [np.array([-0.24, 0.0, 0.25]), np.array([0.24, 0.0, 0.25])]
            )
            flush_w = np.zeros(len(verts), dtype=np.float64)
            for sign, ec in [(-1.0, cheek_centers[0]), (1.0, cheek_centers[1])]:
                cx, cy = ec[0] + sign * 0.04, ec[1] - 0.20
                flush_w += np.exp(-(((verts[:, 0] - cx) / 0.16) ** 2 + ((verts[:, 1] - cy) / 0.13) ** 2)) * (
                    verts[:, 2] > ec[2] - 0.05
                )
            flush_alpha = np.clip(flush_w, 0.0, 1.0) * (0.58 * tints["cheeks_flush_red"]) * skin_mask
            v_colors[:, :3] = (1.0 - flush_alpha[:, None]) * v_colors[:, :3] + flush_alpha[:, None] * np.array(
                [224.0, 68.0, 72.0]
            )

        # Rhinorrhea nasal redness
        if tints["rhinorrhea_level"] > 0 and len(nose_idx) > 0:
            nose_verts = verts[nose_idx]
            nose_tip_y = nose_verts[:, 1].min() + 0.08
            nose_w = np.exp(-(((nose_verts[:, 1] - nose_tip_y) / 0.09) ** 2)) * (0.45 * tints["rhinorrhea_level"])
            v_colors[nose_idx, :3] = (1.0 - nose_w[:, None]) * v_colors[nose_idx, :3] + nose_w[:, None] * np.array(
                [215.0, 92.0, 92.0]
            )

        # Lips color (erode outer perioral skin ring via face adjacency so tint hugs vermilion border)
        if len(lips_idx) > 0:
            lip_tint_strength = 0.62 if schema.sex.value == "female" else 0.52
            lip_rgb = (1.0 - lip_tint_strength) * skin_rgb + lip_tint_strength * np.array([174.0, 82.0, 92.0])
            if tints["lips_pallor_level"] > 0:
                a = 0.78 * tints["lips_pallor_level"]
                lip_rgb = (1.0 - a) * lip_rgb + a * np.array([224.0, 204.0, 198.0])
            if tints["lips_cyanosis_level"] > 0:
                a = 0.84 * tints["lips_cyanosis_level"]
                lip_rgb = (1.0 - a) * lip_rgb + a * np.array([82.0, 86.0, 174.0])

            lip_set = set(lips_idx.tolist())
            ring1_outer = set()
            for tri in faces:
                in_l = [int(idx) in lip_set for idx in tri]
                if any(in_l) and not all(in_l):
                    for idx, flag in zip(tri, in_l):
                        if flag:
                            ring1_outer.add(int(idx))
            ring2_mid = set()
            inner_only = lip_set - ring1_outer
            for tri in faces:
                in_i = [int(idx) in inner_only for idx in tri]
                if any(in_i) and not all(in_i):
                    for idx, flag in zip(tri, in_i):
                        if flag:
                            ring2_mid.add(int(idx))

            for v_id in lips_idx:
                vid = int(v_id)
                w = 0.0 if vid in ring1_outer else (0.55 if vid in ring2_mid else 1.0)
                if w > 0:
                    v_colors[vid, :3] = (1.0 - w) * v_colors[vid, :3] + w * lip_rgb

        # Eyeballs: Sclera (with jaundice / glassy tint) + Iris + Pupil painted smoothly onto FLAME eyeballs
        sclera_rgb = (1.0 - 0.90 * tints["sclera_tint_yellow"]) * np.array([248.0, 248.0, 246.0]) + (
            0.90 * tints["sclera_tint_yellow"]
        ) * np.array([235.0, 206.0, 48.0])
        if tints["glassy_eyes_level"] > 0:
            sclera_rgb = (1.0 - 0.30 * tints["glassy_eyes_level"]) * sclera_rgb + (
                0.30 * tints["glassy_eyes_level"]
            ) * np.array([226.0, 244.0, 255.0])

        for eb_idx, er_idx, ptosis_w in [
            (eyeball_l_idx, eye_reg_l_idx, weights["ptosis_left"]),
            (eyeball_r_idx, eye_reg_r_idx, weights["ptosis_right"]),
        ]:
            if len(eb_idx) == 0:
                continue
            eb_verts = verts[eb_idx]
            eb_center = eb_verts.mean(axis=0)
            eb_radius = max(np.ptp(eb_verts[:, 0]) * 0.5, 1e-4)
            front = eb_verts[:, 2] > eb_center[2] + 0.15 * eb_radius
            radial = np.sqrt((eb_verts[:, 0] - eb_center[0]) ** 2 + (eb_verts[:, 1] - eb_center[1]) ** 2) / eb_radius

            eb_rgb = np.tile(sclera_rgb, (len(eb_verts), 1))
            iris_r = self._iris_radius_factor(schema.age.value, age_years)
            iris_mask = front & (radial < iris_r)
            pupil_mask = front & (radial < iris_r * 0.48)
            eb_rgb[iris_mask] = np.array([72.0, 46.0, 32.0])
            eb_rgb[pupil_mask] = np.array([14.0, 14.0, 16.0])
            v_colors[eb_idx, :3] = eb_rgb

            # Smooth unilateral upper-eyelid ptosis (+ periorbital edema puff) constrained inside eye_region
            if ptosis_w > 0 and len(er_idx) > 0:
                er_verts = verts[er_idx]
                upper_w = np.clip((er_verts[:, 1] - eb_center[1]) / (0.65 * eb_radius), 0.0, 1.0)
                horiz_w = np.exp(-(((er_verts[:, 0] - eb_center[0]) / (1.55 * eb_radius)) ** 2))
                front_w = (er_verts[:, 2] > eb_center[2] - 0.2 * eb_radius).astype(np.float64)
                lid_drop = upper_w * horiz_w * front_w
                verts[er_idx, 1] -= 0.068 * ptosis_w * lid_drop
                verts[er_idx, 2] += 0.016 * ptosis_w * lid_drop

            if weights["periorbital_edema"] > 0 and len(er_idx) > 0:
                er_verts = verts[er_idx]
                puff = np.exp(-(((er_verts[:, 0] - eb_center[0]) / (1.8 * eb_radius)) ** 2 + ((er_verts[:, 1] - eb_center[1]) / (1.1 * eb_radius)) ** 2))
                verts[er_idx, 2] += 0.022 * weights["periorbital_edema"] * puff

        # Smooth Gaussian unilateral facial droop (mouth corner + subtle lower-cheek/eyelid relaxation)
        lip_corner_x = np.max(np.abs(verts[lips_idx, 0])) if len(lips_idx) > 0 else 0.19
        lip_y = verts[lips_idx, 1].mean() if len(lips_idx) > 0 else -0.34
        front_z = (verts[lips_idx, 2].min() - 0.12) if len(lips_idx) > 0 else 0.10
        nose_protect = np.ones(len(verts), dtype=bool)
        if len(nose_idx) > 0:
            nose_protect[nose_idx] = False

        for side_sign, key, eb_idx, er_idx in [
            (1.0, "facial_droop_left", eyeball_l_idx, eye_reg_l_idx),
            (-1.0, "facial_droop_right", eyeball_r_idx, eye_reg_r_idx),
        ]:
            w = weights[key]
            if w > 0:
                cx = side_sign * (lip_corner_x + 0.05)
                cy = lip_y - 0.02
                droop_w = (
                    np.exp(-(((verts[:, 0] - cx) / 0.16) ** 2 + ((verts[:, 1] - cy) / 0.14) ** 2))
                    * (verts[:, 2] > front_z)
                    * nose_protect
                )
                verts[:, 1] -= 0.082 * w * droop_w
                verts[:, 2] -= 0.015 * w * droop_w

                if len(er_idx) > 0 and len(eb_idx) > 0:
                    eb_c = verts[eb_idx].mean(axis=0)
                    lower_lid = np.clip((eb_c[1] - verts[er_idx, 1]) / 0.08, 0.0, 1.0) * (verts[er_idx, 2] > eb_c[2])
                    verts[er_idx, 1] -= 0.015 * w * lower_lid

        scene = trimesh.Scene()

        # Epiphora (wet lower lid + overflowing tear droplets) applied before building final head mesh
        self._add_flame_epiphora(
            scene,
            verts,
            v_colors,
            masks,
            eyeball_l_idx,
            eyeball_r_idx,
            eye_reg_l_idx,
            eye_reg_r_idx,
            tints,
        )

        # Open-ended custom clinical cues (regional swelling, bruising, rash, periwound blush)
        self._apply_flame_custom_cues_surface(
            verts,
            v_colors,
            masks,
            skin_mask,
            nose_protect,
            lips_idx,
            eyeball_l_idx,
            eyeball_r_idx,
            params.get("custom_3d_effects") or [],
            skin_rgb,
        )

        capped_verts, capped_faces, capped_colors = self._cap_neck_boundary(verts, faces, v_colors, skin_rgb)
        mesh = trimesh.Trimesh(vertices=capped_verts, faces=capped_faces, process=False)
        mesh.visual.vertex_colors = np.clip(capped_colors, 0, 255).astype(np.uint8)
        scene.add_geometry(mesh, node_name="flame_head")

        # Surface-hugging 3D geometry for custom cues (scars, bleeding lacerations & droplets)
        self._add_flame_custom_cue_geometry(
            scene,
            verts,
            masks,
            eyeball_l_idx,
            eyeball_r_idx,
            lips_idx,
            params.get("custom_3d_effects") or [],
            skin_rgb,
        )

        for hair_name, hair_part in self._build_flame_hair(verts, faces, masks, schema, age_years=age_years):
            scene.add_geometry(hair_part, node_name=hair_name)

        self._add_flame_eyebrows(
            scene,
            verts,
            eyeball_l_idx,
            eyeball_r_idx,
            eye_reg_l_idx,
            eye_reg_r_idx,
            weights,
            schema,
            age_years=age_years,
        )

        # Optional wet/fluid beads placed relative to FLAME mask coordinates
        if tints["rhinorrhea_level"] > 0 and len(nose_idx) > 0:
            nose_v = verts[nose_idx]
            ny, nz = nose_v[:, 1].min(), nose_v[:, 2].max() - 0.045
            for side_name, nx in [("left", 0.032), ("right", -0.032)]:
                drop = trimesh.creation.icosphere(subdivisions=2, radius=0.016)
                drop.apply_scale([0.75, 1.35, 0.75])
                drop.apply_translation([nx, ny - 0.012, nz])
                self._color_mesh(drop, (195, 232, 255, 255))
                scene.add_geometry(drop, node_name=f"rhinorrhea_{side_name}")

        if tints["diaphoresis_level"] > 0 and "forehead" in masks:
            fh_v = verts[masks["forehead"]]
            fh_y_mid = fh_v[:, 1].mean()
            fh_x_span = max(np.ptp(fh_v[:, 0]) * 0.5, 0.1)
            fh_y_span = max(np.ptp(fh_v[:, 1]) * 0.5, 0.1)
            targets = [(-0.42, 0.08), (-0.15, 0.36), (0.18, 0.24), (0.44, 0.02)]
            count = 4 if tints["diaphoresis_level"] >= 0.6 else 2
            for idx, (tx, ty) in enumerate(targets[:count]):
                px, py = tx * fh_x_span, fh_y_mid + ty * fh_y_span
                nearest = int(np.argmin((fh_v[:, 0] - px) ** 2 + (fh_v[:, 1] - py) ** 2))
                bead = trimesh.creation.icosphere(subdivisions=2, radius=0.014)
                bead.apply_translation(fh_v[nearest] + np.array([0.0, 0.0, 0.010]))
                self._color_mesh(bead, (220, 240, 255, 255))
                scene.add_geometry(bead, node_name=f"sweat_{idx}")

        return scene

    def _build_parametric_head_scene(self, schema: TraitSchema, params: Dict[str, Any]):
        """
        Builds a deterministic, anatomically articulated 3D human head mesh in trimesh.
        Convention: Patient faces +Z. Anatomical patient LEFT = +X (viewer's right).
        """
        import trimesh

        weights = params["blendshape_weights"]
        tints = params["material_tints"]
        base_rgb = params["base_albedo_rgb"]

        # Skin base with jaundice / pallor modulation
        skin_rgb = base_rgb
        if tints["skin_tint_yellow"] > 0:
            skin_rgb = self._blend_rgb(skin_rgb, (230, 198, 78), 0.36 * tints["skin_tint_yellow"])
        if tints["lips_pallor_level"] > 0:
            skin_rgb = self._blend_rgb(skin_rgb, (226, 214, 206), 0.22 * tints["lips_pallor_level"])

        # Demographic proportions
        jaw_taper = 0.94 if schema.sex.value == "female" else 1.03
        head_scale_y = 0.90 if schema.age.value == "child" else 1.0

        scene = trimesh.Scene()

        # 1. Head & Face Sculpted Mesh (deformable vertex grid)
        head = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        v = head.vertices.copy()
        # Ellipsoidal proportions: taller Y, slightly deeper Z
        v[:, 0] *= 0.78
        v[:, 1] *= 1.04 * head_scale_y
        v[:, 2] *= 0.88

        # Taper lower jaw & chin
        lower = v[:, 1] < 0.0
        v[lower, 0] *= (1.0 + 0.18 * v[lower, 1]) * jaw_taper
        # Subtle chin prominence
        chin = np.exp(-((v[:, 0] / 0.22) ** 2 + ((v[:, 1] + 0.72) / 0.20) ** 2)) * (v[:, 2] > 0.2)
        v[:, 2] += 0.10 * chin

        # Subtle eye socket recesses so eyeballs sit naturally inside
        for ex in (-0.27, 0.27):
            socket = np.exp(-(((v[:, 0] - ex) / 0.17) ** 2 + ((v[:, 1] - 0.16) / 0.12) ** 2)) * (v[:, 2] > 0.25)
            v[:, 2] -= 0.17 * socket

        # Brow ridge
        for ex in (-0.27, 0.27):
            brow = np.exp(-(((v[:, 0] - ex) / 0.18) ** 2 + ((v[:, 1] - 0.32) / 0.06) ** 2)) * (v[:, 2] > 0.25)
            v[:, 2] += 0.045 * brow

        # Cheekbones
        for ex in (-0.36, 0.36):
            cheekbone = np.exp(-(((v[:, 0] - ex) / 0.20) ** 2 + ((v[:, 1] + 0.05) / 0.14) ** 2)) * (v[:, 2] > 0.2)
            v[:, 2] += 0.05 * cheekbone

        # Unilateral facial droop deformation (+X = patient left, -X = patient right)
        for side_sign, key in [(1.0, "facial_droop_left"), (-1.0, "facial_droop_right")]:
            w = weights[key]
            if w > 0:
                droop_zone = np.exp(
                    -(((v[:, 0] - side_sign * 0.24) / 0.22) ** 2 + ((v[:, 1] + 0.30) / 0.20) ** 2)
                ) * (v[:, 2] > 0.2)
                v[:, 1] -= 0.13 * w * droop_zone
                v[:, 2] -= 0.025 * w * droop_zone

        # Per-vertex facial skin colors (cheek flush, periorbital redness)
        v_rgb = np.tile(np.array(skin_rgb, dtype=np.float64), (len(v), 1))
        if tints["cheeks_flush_red"] > 0:
            flush_mask = np.zeros(len(v))
            for ex in (-0.34, 0.34):
                flush_mask += np.exp(-(((v[:, 0] - ex) / 0.21) ** 2 + ((v[:, 1] + 0.06) / 0.15) ** 2)) * (v[:, 2] > 0.25)
            flush_mask = np.clip(flush_mask, 0.0, 1.0) * (0.60 * tints["cheeks_flush_red"])
            v_rgb = (1.0 - flush_mask[:, None]) * v_rgb + flush_mask[:, None] * np.array([224.0, 68.0, 72.0])

        # Subtle geriatric crease shading on forehead
        if schema.age.value == "geriatric":
            crease = np.exp(-((v[:, 1] - 0.52) / 0.028) ** 2) * (np.abs(v[:, 0]) < 0.32) * (v[:, 2] > 0.45)
            v_rgb -= 22.0 * crease[:, None]

        head.vertices = v
        head.visual.vertex_colors = np.hstack([np.clip(v_rgb, 0, 255), np.full((len(v), 1), 255.0)]).astype(np.uint8)
        scene.add_geometry(head, node_name="head_skin")

        # 2. Neck & Ears
        neck = trimesh.creation.cylinder(radius=0.33, height=0.75, sections=28)
        neck.apply_translation([0.0, -1.08, -0.08])
        self._color_mesh(neck, (*skin_rgb, 255))
        scene.add_geometry(neck, node_name="neck")

        for label, sx in [("ear_right", -0.77), ("ear_left", 0.77)]:
            ear = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            ear.apply_scale([0.085, 0.21, 0.12])
            ear.apply_translation([sx, 0.02, -0.02])
            self._color_mesh(ear, (*self._blend_rgb(skin_rgb, (160, 100, 90), 0.14), 255))
            scene.add_geometry(ear, node_name=label)

        # 3. Sculpted Proportional Nose Bridge & Tip
        nose_color = self._blend_rgb(skin_rgb, (165, 115, 100), 0.12)
        if tints["rhinorrhea_level"] > 0:
            nose_color = self._blend_rgb(skin_rgb, (215, 95, 95), 0.42 * tints["rhinorrhea_level"])
        nose = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        nv = nose.vertices.copy()
        nv[:, 0] *= 0.072 * (1.0 - 0.25 * nv[:, 1])
        nv[:, 1] *= 0.155
        nv[:, 2] *= 0.095
        nose.vertices = nv
        nose.apply_translation([0.0, -0.02, 0.88])
        self._color_mesh(nose, (*nose_color, 255))
        scene.add_geometry(nose, node_name="nose")

        for wing_name, wx in [("nostril_right", -0.068), ("nostril_left", 0.068)]:
            wing = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            wing.apply_scale([0.045, 0.042, 0.05])
            wing.apply_translation([wx, -0.145, 0.865])
            self._color_mesh(wing, (*nose_color, 255))
            scene.add_geometry(wing, node_name=wing_name)

        if tints["rhinorrhea_level"] > 0:
            for nx in (-0.042, 0.042):
                drop = trimesh.creation.icosphere(subdivisions=2, radius=0.024 * (0.75 + 0.5 * tints["rhinorrhea_level"]))
                drop.apply_scale([0.75, 1.35, 0.75])
                drop.apply_translation([nx, -0.21, 0.89])
                self._color_mesh(drop, (195, 232, 255, 255))
                scene.add_geometry(drop, node_name=f"rhinorrhea_{nx}")

        # 4. Left & Right Eyeballs (Sclera + Iris + Pupil) + Eyelids
        sclera_rgb = self._blend_rgb((248, 248, 246), (235, 206, 48), 0.90 * tints["sclera_tint_yellow"])
        if tints["glassy_eyes_level"] > 0:
            sclera_rgb = self._blend_rgb(sclera_rgb, (230, 245, 255), 0.32 * tints["glassy_eyes_level"])

        eye_specs = [
            ("right", -0.27, weights["ptosis_right"], tints["epiphora_right"]),
            ("left", 0.27, weights["ptosis_left"], tints["epiphora_left"]),
        ]
        for side_name, ex, ptosis_w, epiphora_w in eye_specs:
            eyeball_center = np.array([ex, 0.16, 0.70])
            eyeball = trimesh.creation.icosphere(subdivisions=3, radius=0.125)
            eyeball.apply_translation(eyeball_center)
            self._color_mesh(eyeball, (*sclera_rgb, 255))
            scene.add_geometry(eyeball, node_name=f"sclera_{side_name}")

            # trimesh.creation.cylinder is already aligned along Z; face points cleanly toward +Z camera
            iris = trimesh.creation.cylinder(radius=0.056, height=0.018, sections=32)
            iris.apply_translation(eyeball_center + np.array([0.0, 0.0, 0.114]))
            self._color_mesh(iris, (74, 48, 34, 255))
            scene.add_geometry(iris, node_name=f"iris_{side_name}")

            pupil = trimesh.creation.cylinder(radius=0.026, height=0.022, sections=28)
            pupil.apply_translation(eyeball_center + np.array([0.0, 0.0, 0.117]))
            self._color_mesh(pupil, (14, 14, 16, 255))
            scene.add_geometry(pupil, node_name=f"pupil_{side_name}")

            # Smooth UV-grid upper eyelid cap (rotates forward/down smoothly over iris on ptosis)
            lid_color = self._blend_rgb(skin_rgb, (145, 95, 95), 0.22 + 0.28 * weights["periorbital_edema"])
            edema_puff = 1.0 + 0.13 * weights["periorbital_edema"]

            upper_lid = self._create_smooth_eyelid(radius=0.136 * edema_puff, y_min=0.05, y_max=0.98)
            tilt_angle = -0.62 + 0.92 * ptosis_w
            upper_lid.apply_transform(trimesh.transformations.rotation_matrix(tilt_angle, [1, 0, 0]))
            upper_lid.apply_translation(eyeball_center + np.array([0.0, 0.012 - 0.020 * ptosis_w, 0.008]))
            self._color_mesh(upper_lid, (*lid_color, 255))
            scene.add_geometry(upper_lid, node_name=f"upper_eyelid_{side_name}")

            # Smooth UV-grid lower eyelid rim
            lower_lid = self._create_smooth_eyelid(radius=0.134 * edema_puff, y_min=-0.92, y_max=-0.42)
            lower_lid.apply_translation(eyeball_center + np.array([0.0, -0.012, 0.010 * edema_puff]))
            self._color_mesh(lower_lid, (*lid_color, 255))
            scene.add_geometry(lower_lid, node_name=f"lower_eyelid_{side_name}")

            # Eyebrow arch
            brow_bar = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            brow_bar.apply_scale([0.16, 0.022, 0.035])
            droop_side = weights["facial_droop_left"] if side_name == "left" else weights["facial_droop_right"]
            brow_bar.apply_translation([ex, 0.35 - 0.038 * droop_side, 0.78])
            self._color_mesh(brow_bar, (42, 31, 25, 255))
            scene.add_geometry(brow_bar, node_name=f"brow_{side_name}")

            if epiphora_w > 0:
                tear = trimesh.creation.icosphere(subdivisions=2, radius=0.024)
                tear.apply_scale([0.7, 1.4, 0.7])
                tear.apply_translation([ex, 0.02, 0.82])
                self._color_mesh(tear, (180, 225, 255, 255))
                scene.add_geometry(tear, node_name=f"epiphora_{side_name}")

        # 5. Sculpted Mouth / Lips positioned cleanly proud of facial surface (z ~ 0.85)
        healthy_lip = self._blend_rgb(skin_rgb, (176, 84, 92), 0.62)
        lip_rgb = healthy_lip
        if tints["lips_pallor_level"] > 0:
            lip_rgb = self._blend_rgb(lip_rgb, (224, 204, 198), 0.78 * tints["lips_pallor_level"])
        if tints["lips_cyanosis_level"] > 0:
            lip_rgb = self._blend_rgb(lip_rgb, (84, 88, 172), 0.82 * tints["lips_cyanosis_level"])

        # Mouth dark parting seam + upper/lower lips
        mouth_parts = [
            ("mouth_seam", -0.360, 0.011, 0.042, 0.848, (58, 32, 34)),
            ("upper_lip", -0.340, 0.026, 0.056, 0.850, lip_rgb),
            ("lower_lip", -0.382, 0.030, 0.058, 0.846, lip_rgb),
        ]
        for part_name, y_off, y_scale, z_scale, z_pos, col in mouth_parts:
            part = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
            lv = part.vertices.copy()
            lv[:, 0] *= 0.195
            lv[:, 1] *= y_scale
            lv[:, 2] *= z_scale
            lv[:, 2] -= 0.42 * (lv[:, 0] ** 2)
            left_pull = np.clip(lv[:, 0] / 0.195, 0.0, 1.0)
            right_pull = np.clip(-lv[:, 0] / 0.195, 0.0, 1.0)
            lv[:, 1] -= 0.095 * weights["facial_droop_left"] * (left_pull ** 1.3)
            lv[:, 1] -= 0.095 * weights["facial_droop_right"] * (right_pull ** 1.3)

            part.vertices = lv
            part.apply_translation([0.0, y_off, z_pos])
            self._color_mesh(part, (*col, 255))
            scene.add_geometry(part, node_name=part_name)

        # 6. Forehead Diaphoresis (sweat beads)
        if tints["diaphoresis_level"] > 0:
            bead_coords = [(-0.22, 0.52, 0.74), (-0.08, 0.58, 0.75), (0.11, 0.55, 0.76), (0.24, 0.49, 0.73)]
            count = 4 if tints["diaphoresis_level"] >= 0.6 else 2
            for idx, (bx, by, bz) in enumerate(bead_coords[:count]):
                bead = trimesh.creation.icosphere(subdivisions=2, radius=0.018)
                bead.apply_translation([bx, by, bz])
                self._color_mesh(bead, (220, 240, 255, 255))
                scene.add_geometry(bead, node_name=f"sweat_{idx}")

        return scene

    @staticmethod
    def _look_at_pose(eye: Tuple[float, float, float], target: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        """Build a 4x4 camera/light pose matrix looking from eye toward target along -Z."""
        eye_v = np.asarray(eye, dtype=np.float64)
        fwd = np.asarray(target, dtype=np.float64) - eye_v
        fwd /= max(np.linalg.norm(fwd), 1e-6)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up_ref)
        if np.linalg.norm(right) < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 0] = right
        pose[:3, 1] = up
        pose[:3, 2] = -fwd
        pose[:3, 3] = eye_v
        return pose

    def _render_scene_offscreen(self, trimesh_scene: Any, output_path: Path) -> None:
        """Frontal clinical render: smooth pyrender path with CPU smooth-shader fallback (no GPU)."""
        try:
            import pyrender

            py_scene = pyrender.Scene(bg_color=[244, 246, 250, 255], ambient_light=[0.24, 0.23, 0.23])

            for name, geom in trimesh_scene.geometry.items():
                # Omit explicit material so pyrender preserves geom.visual.vertex_colors
                py_mesh = pyrender.Mesh.from_trimesh(geom, smooth=True)
                py_scene.add(py_mesh, name=name)

            camera = pyrender.PerspectiveCamera(yfov=np.pi / 4.2, aspectRatio=1.0)
            camera_pose = np.eye(4)
            camera_pose[:3, 3] = [0.0, -0.04, 3.15]
            py_scene.add(camera, pose=camera_pose)

            # Balanced clinical 3-point lighting calibrated so frontal cheeks preserve true Monk albedo
            # without washing out ~1 tier lighter under over-bright directional lights.
            key_pose = self._look_at_pose((1.4, 1.1, 3.0), (0.0, 0.0, 0.1))
            py_scene.add(pyrender.DirectionalLight(color=[1.0, 0.98, 0.94], intensity=1.05), pose=key_pose)

            fill_pose = self._look_at_pose((-1.6, 0.35, 2.8), (0.0, 0.0, 0.1))
            py_scene.add(pyrender.DirectionalLight(color=[0.96, 0.97, 1.0], intensity=0.45), pose=fill_pose)

            rim_pose = self._look_at_pose((0.2, 2.2, 1.2), (0.0, 0.1, 0.0))
            py_scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=0.35), pose=rim_pose)

            r = pyrender.OffscreenRenderer(512, 512)
            try:
                color, _ = r.render(py_scene)
            finally:
                r.delete()

            img = Image.fromarray(color)
            img.save(output_path, "PNG")
            return
        except Exception as exc:
            logger.warning(f"pyrender offscreen failed ({exc}); using CPU smooth-shader fallback.")
            self._render_cpu_smooth(trimesh_scene, output_path)

    def _render_cpu_smooth(self, trimesh_scene: Any, output_path: Path, size: int = 512) -> None:
        """Pure-NumPy smooth vertex-normal + Blinn-Phong Z-buffer rasterizer (CPU-only fallback).

        Interpolates per-vertex normals across triangles (no flat facets) with soft
        wrap diffuse + specular highlights so geriatric wrinkles and wet clinical
        signs keep relief even without an OpenGL context.
        """
        import trimesh

        all_v, all_f, all_c = [], [], []
        offset = 0
        for _name, geom in trimesh_scene.geometry.items():
            if not isinstance(geom, trimesh.Trimesh):
                continue
            v = np.asarray(geom.vertices, dtype=np.float64)
            f = np.asarray(geom.faces, dtype=np.int64)
            try:
                c = np.asarray(geom.visual.vertex_colors[:, :3], dtype=np.float64)
            except Exception:
                c = np.full((len(v), 3), 200.0)
            all_v.append(v)
            all_f.append(f + offset)
            all_c.append(c)
            offset += len(v)
        if not all_v:
            raise RuntimeError("CPU fallback: empty scene")
        V = np.vstack(all_v)
        F = np.vstack(all_f)
        C = np.vstack(all_c) / 255.0

        # Frontal camera matching pyrender pose (yfov=pi/4.2, eye=[0,-0.04,3.15])
        eye = np.array([0.0, -0.04, 3.15])
        f = (size * 0.5) / np.tan((np.pi / 4.2) * 0.5)
        rel = V - eye
        depth = np.maximum(-rel[:, 2], 1e-6)
        px = (rel[:, 0] / depth * f + size * 0.5).astype(np.float64)
        py = (-rel[:, 1] / depth * f + size * 0.5).astype(np.float64)

        # Area-weighted smooth vertex normals
        N = np.zeros_like(V)
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        area = np.linalg.norm(fn, axis=1, keepdims=True)
        fn /= np.maximum(area, 1e-12)
        for k in range(3):
            np.add.at(N, F[:, k], fn * area.ravel()[:, None])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

        # Lighting: warm key + cool fill + top rim, Blinn-Phong specular
        key_d = np.array([0.42, 0.35, -0.93]); key_d /= np.linalg.norm(key_d)
        fill_d = np.array([-0.5, 0.12, -0.86]); fill_d /= np.linalg.norm(fill_d)
        rim_d = np.array([0.06, 0.7, -0.71]); rim_d /= np.linalg.norm(rim_d)
        view_d = np.array([0.0, 0.0, -1.0])
        n_dot_k = np.clip(N @ key_d * -1.0, 0.0, 1.0)
        n_dot_f = np.clip(N @ fill_d * -1.0, 0.0, 1.0)
        n_dot_r = np.clip(N @ rim_d * -1.0, 0.0, 1.0)
        # Normalize frontal diffuse gain near ~0.95 so skin tone matches Monk albedo without washing out
        diffuse = 0.26 + 0.48 * n_dot_k + 0.18 * n_dot_f + 0.12 * n_dot_r
        half_v = (key_d * -1.0 + view_d * -1.0)
        half_v /= max(np.linalg.norm(half_v), 1e-6)
        spec = np.clip(N @ half_v, 0.0, 1.0) ** 42.0
        # Wet-look boost for near-white/blue fluid beads and bright sclera
        wet = np.clip((C.mean(axis=1) - 0.72) / 0.28, 0.0, 1.0)
        shaded = C * diffuse[:, None] + (0.10 + 0.55 * wet)[:, None] * spec[:, None]
        shaded = np.clip(shaded, 0.0, 1.0)

        img = np.full((size, size, 3), 244.0 / 255.0)
        zbuf = np.full((size, size), np.inf)
        tri_px = px[F]
        tri_py = py[F]
        z_tri = depth[F].mean(axis=1)
        order = np.argsort(z_tri)[::-1]
        for ti in order:
            xs = tri_px[ti]; ys = tri_py[ti]
            minx, maxx = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), size - 1))
            miny, maxy = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), size - 1))
            if maxx < minx or maxy < miny:
                continue
            denom = ((ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2]))
            if abs(denom) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(minx, maxx + 1), np.arange(miny, maxy + 1))
            w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / denom
            w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
            if not np.any(inside):
                continue
            z = w0 * depth[F[ti, 0]] + w1 * depth[F[ti, 1]] + w2 * depth[F[ti, 2]]
            sub = zbuf[miny:maxy + 1, minx:maxx + 1]
            upd = inside & (z < sub)
            if not np.any(upd):
                continue
            col = w0[..., None] * shaded[F[ti, 0]] + w1[..., None] * shaded[F[ti, 1]] + w2[..., None] * shaded[F[ti, 2]]
            region = img[miny:maxy + 1, minx:maxx + 1]
            region[upd] = col[upd]
            sub[upd] = z[upd]

        Image.fromarray((img * 255.0).astype(np.uint8)).save(output_path, "PNG")

    def _render_schematic_mesh(self, schema: TraitSchema, params: Dict[str, Any], output_path: Path) -> None:
        """Fallback schematic diagram if OpenGL offscreen context is unavailable."""
        img = Image.new("RGB", (512, 512), color=(20, 24, 30))
        draw = ImageDraw.Draw(img)

        draw.rectangle([(20, 20), (492, 492)], outline=(50, 180, 120), width=3)
        draw.text((40, 40), "ARM 2: PARAMETRIC 3D (SCHEMATIC FALLBACK)", fill=(50, 220, 150))
        draw.text((40, 80), f"Skin Base: {schema.skin_tone.value} RGB: {params['base_albedo_rgb']}", fill=(200, 200, 200))

        draw.ellipse([(156, 110), (356, 380)], outline=(80, 120, 160), width=2)
        draw.line([(190, 210), (240, 210)], fill=(120, 180, 240), width=2)
        draw.line([(270, 210), (320, 210)], fill=(120, 180, 240), width=2)
        draw.line([(220, 310), (290, 310)], fill=(120, 180, 240), width=2)

        y = 390
        active_tints = [f"{k}={v:.2f}" for k, v in params["material_tints"].items() if v > 0]
        active_shapes = [f"{k}={v:.2f}" for k, v in params["blendshape_weights"].items() if v > 0]
        draw.text((40, y), f"Tints: {', '.join(active_tints) or 'none'}", fill=(240, 240, 180))
        draw.text((40, y + 22), f"Blendshapes: {', '.join(active_shapes) or 'none'}", fill=(180, 240, 240))
        img.save(output_path, "PNG")
