"""Dual 3D Verification Gate for Anatomica Arm 2 (v2).

Branch A — Deterministic Integrity Checks:
  1. Zero vertex drift across appearance/attachment/morph stages (0.0 mm).
  2. glTF 2.0 round-trip integrity (pygltflib + trimesh process=False, UVs, PBR textures,
     all 13 morph targets, node extras, rig metadata, deterministic GLB SHA-256).
  3. Unilateral asymmetry parity (right ptosis & right facial_droop geometry + palsy gains).
  4. CIELAB Monk 1-10 calibration (texture dE00 < 1.5, optional rendered cheek dE00 <= 6.5).

Branch B — Perceptual Face Realism Benchmark (CPU pyiqa topiq_nr-face):
  - Paired comparison across matching v1 vs v2 grid PNGs (plus any non-mock Arm 1 PNGs).

Usage:
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py
    .venv\\Scripts\\python.exe scripts/validate_3d_gate.py --fast-monk
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from PIL import Image
import pygltflib
import trimesh

from src.renderers.flame import (
    MONK_PALETTE,
    MORPH_TARGET_NAMES,
    build_clinical_animation_profile,
    ciede2000,
    compose_skin_pbr,
    load_flame_masks,
    load_flame_model,
    map_schema_to_parameters,
    srgb_to_lab,
)
from src.renderers.flame.skin_pbr import SKIN_ASSETS_DIR
from src.renderers.parametric import ParametricRenderer
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
from src.utils.iqa import is_iqa_available, resolve_topiq_face_metric, score_topiq_nr_face


def _head_verts_from_glb(glb_path: Path) -> np.ndarray:
    sc = trimesh.load(glb_path, process=False)
    return np.asarray(sc.geometry[sc.graph["flame_head"][1]].vertices, dtype=np.float64)


def check_zero_vertex_drift(tmp_dir: Path) -> Dict[str, Any]:
    """Verify PBR textures, Step 3 attachments, and Step 5 morphs add 0.0 mm rest-pose vertex drift."""
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.GERIATRIC,
        age_years=76.0,
        skin_tone=MonkSkinTone.MONK_05,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT),
            ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera"),
        ],
    )
    r_full = ParametricRenderer(
        enable_pbr=True, enable_attachments=True, enable_morphs=True, offscreen_backend="pyrender", render_size=256
    )
    r_no_pbr = ParametricRenderer(
        enable_pbr=False, enable_attachments=True, enable_morphs=True, offscreen_backend="pyrender", render_size=256
    )
    r_no_att = ParametricRenderer(
        enable_pbr=True, enable_attachments=False, enable_morphs=True, offscreen_backend="pyrender", render_size=256
    )
    r_no_morph = ParametricRenderer(
        enable_pbr=True, enable_attachments=True, enable_morphs=False, offscreen_backend="pyrender", render_size=256
    )

    p_full = tmp_dir / "drift_full.png"
    p_pbr = tmp_dir / "drift_no_pbr.png"
    p_att = tmp_dir / "drift_no_att.png"
    p_morph = tmp_dir / "drift_no_morph.png"

    res_full = r_full.render(schema, p_full)
    res_pbr = r_no_pbr.render(schema, p_pbr)
    res_att = r_no_att.render(schema, p_att)
    res_morph = r_no_morph.render(schema, p_morph)

    v_full = _head_verts_from_glb(Path(res_full.metadata["glb_path"]))
    d_pbr = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_pbr.metadata["glb_path"])))))
    d_att = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_att.metadata["glb_path"])))))
    d_morph = float(np.max(np.abs(v_full - _head_verts_from_glb(Path(res_morph.metadata["glb_path"])))))

    passed = (d_pbr == 0.0) and (d_att == 0.0) and (d_morph == 0.0)
    return {
        "passed": passed,
        "pbr_drift_max": d_pbr,
        "attachments_drift_max": d_att,
        "morphs_drift_max": d_morph,
    }


def check_gltf_roundtrip(tmp_dir: Path) -> Dict[str, Any]:
    """Verify deterministic GLB SHA-256, pygltflib & trimesh round-trip, UVs, PBR maps, and morph targets."""
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.ADULT,
        age_years=35.0,
        skin_tone=MonkSkinTone.MONK_04,
        skin_tone_specified=True,
        signs=[
            ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT),
            ClinicalSign(sign="diaphoresis", severity=Severity.MODERATE, region="forehead"),
        ],
    )
    renderer = ParametricRenderer(offscreen_backend="pyrender", render_size=256)
    res_a = renderer.render(schema, tmp_dir / "rt_a.png")
    res_b = renderer.render(schema, tmp_dir / "rt_b.png")
    glb_a = Path(res_a.metadata["glb_path"])
    glb_b = Path(res_b.metadata["glb_path"])

    sha_a = hashlib.sha256(glb_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(glb_b.read_bytes()).hexdigest()
    deterministic = sha_a == sha_b

    g = pygltflib.GLTF2.load(str(glb_a))
    sc = trimesh.load(glb_a, process=False)

    head_geom = sc.geometry[sc.graph["flame_head"][1]]
    n_verts = int(len(head_geom.vertices))
    n_faces = int(len(head_geom.faces))
    uv = getattr(head_geom.visual, "uv", None)
    uv_ok = uv is not None and len(uv) == n_verts and float(uv.min()) >= -1e-4 and float(uv.max()) <= 1.0001

    mesh_by_node = {n.name: g.meshes[n.mesh] for n in g.nodes if n.mesh is not None}
    node_extras_ok = all(
        (n.extras or {}).get("anatomica_material") is not None
        for n in g.nodes
        if n.name in {"flame_head", "neck_skin_bridge", "shirt_bust", "eyelashes", "eye_cornea_left", "sweat_0"}
    )

    head_mesh_gltf = mesh_by_node["flame_head"]
    target_names = (head_mesh_gltf.extras or {}).get("targetNames") or []
    targets_ok = target_names == list(MORPH_TARGET_NAMES) and len(head_mesh_gltf.primitives[0].targets) == len(
        MORPH_TARGET_NAMES
    )
    accessors_ok = True
    for t in head_mesh_gltf.primitives[0].targets:
        pos_idx = t["POSITION"] if isinstance(t, dict) else t.POSITION
        acc = g.accessors[pos_idx]
        if acc.count != n_verts or acc.min is None or acc.max is None:
            accessors_ok = False
            break

    glb_raw = glb_a.read_bytes()
    pbr_tags_ok = all(
        tag in glb_raw
        for tag in (b"baseColorTexture", b"normalTexture", b"metallicRoughnessTexture", b"occlusionTexture")
    )
    rig_ok = bool(((g.asset.extras or {}).get("anatomica_rig") or {}).get("smile_right_gain", 1.0) < 0.25)

    passed = all(
        [
            res_a.error is None,
            deterministic,
            n_verts >= 20000,
            n_faces == 39904,
            uv_ok,
            node_extras_ok,
            targets_ok,
            accessors_ok,
            pbr_tags_ok,
            rig_ok,
        ]
    )
    return {
        "passed": passed,
        "glb_sha256": sha_a,
        "deterministic": deterministic,
        "head_vertices": n_verts,
        "head_faces": n_faces,
        "uv_ok": uv_ok,
        "node_extras_ok": node_extras_ok,
        "morph_targets_count": len(target_names),
        "accessors_ok": accessors_ok,
        "pbr_tags_ok": pbr_tags_ok,
        "rig_ok": rig_ok,
    }


def check_unilateral_asymmetry() -> Dict[str, Any]:
    """Verify unilateral clinical geometry deltas & CN VII / ptosis animation gains."""
    r = ParametricRenderer()
    flame_path = r._resolve_flame_path()
    flame_data = load_flame_model(flame_path)
    masks = load_flame_masks(flame_path.parent)
    eye_l = masks["left_eye_region"]
    eye_r = masks["right_eye_region"]

    s_base = TraitSchema(sex=Sex.FEMALE, age=AgeGroup.ADULT, age_years=35.0, skin_tone=MonkSkinTone.MONK_04, signs=[])
    sc_base, _ = r._build_flame_scene(flame_path, s_base, r.map_schema_to_parameters(s_base))
    v_base = np.asarray(sc_base.geometry["flame_head"].vertices)
    # Also inspect 5k region masks cleanly via eye_region / lashes
    lashes_base = np.asarray(sc_base.geometry["eyelashes"].vertices)

    s_ptosis_r = s_base.model_copy(
        update={"signs": [ClinicalSign(sign="ptosis", severity=Severity.MODERATE, region="eyelid", laterality=Laterality.RIGHT)]}
    )
    sc_pt, _ = r._build_flame_scene(flame_path, s_ptosis_r, r.map_schema_to_parameters(s_ptosis_r))
    lashes_pt = np.asarray(sc_pt.geometry["eyelashes"].vertices)
    dy_lash = lashes_pt[:, 1] - lashes_base[:, 1]
    lash_r_mean = float(dy_lash[lashes_base[:, 0] < -0.05].mean())
    lash_l_max = float(np.max(np.abs(dy_lash[lashes_base[:, 0] > 0.05])))

    s_droop_r = s_base.model_copy(
        update={"signs": [ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT)]}
    )
    p_dr = r.map_schema_to_parameters(s_droop_r)
    sc_dr, meta_dr = r._build_flame_scene(flame_path, s_droop_r, p_dr)
    v_dr = np.asarray(sc_dr.geometry["flame_head"].vertices)
    dy_head = v_dr[:, 1] - v_base[:, 1]
    mouth_r_min = float(dy_head[v_base[:, 0] < -0.05].min())
    mouth_l_max = float(np.max(np.abs(dy_head[v_base[:, 0] > 0.05])))
    droop_ratio = abs(mouth_r_min) / max(mouth_l_max, 1e-6)

    rig_dr = meta_dr.get("clinical_rig") or build_clinical_animation_profile(
        s_droop_r, p_dr, flame_data["v_template"] * flame_data["neutral_scale"], flame_data
    )
    rig_asym = rig_dr["smile_left_gain"] == 1.0 and rig_dr["smile_right_gain"] < 0.25

    passed = (lash_r_mean < -0.015) and (lash_l_max < 1e-4) and (mouth_r_min < -0.04) and (droop_ratio > 20.0) and rig_asym
    return {
        "passed": passed,
        "ptosis_right_lash_mean_dy": round(lash_r_mean, 5),
        "ptosis_left_lash_max_abs_dy": round(lash_l_max, 6),
        "droop_right_min_dy": round(mouth_r_min, 5),
        "droop_left_max_abs_dy": round(mouth_l_max, 6),
        "droop_r_over_l_ratio": round(droop_ratio, 1),
        "droop_smile_right_gain": rig_dr["smile_right_gain"],
        "droop_smile_left_gain": rig_dr["smile_left_gain"],
    }


def check_monk_calibration(tmp_dir: Path, fast: bool = False) -> Dict[str, Any]:
    """Verify CIELAB Monk 1-10 cheek fidelity (texture-space always, rendered optional for speed)."""
    with Image.open(SKIN_ASSETS_DIR / "masks" / "cheek_ref.png") as im:
        cheek_ref = np.asarray(im.convert("L").resize((1024, 1024), Image.Resampling.NEAREST)) > 127

    renderer = None if fast else ParametricRenderer(render_size=512)
    tex_des: List[float] = []
    ren_des: List[float] = []

    for tone in MonkSkinTone:
        schema = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADULT,
            age_years=35.0,
            skin_tone=tone,
            skin_tone_specified=True,
            signs=[],
        )
        params = map_schema_to_parameters(schema)
        pbr = compose_skin_pbr(schema, params, geriatric_strength=0.0, resolution=1024)
        target_rgb = np.array(MONK_PALETTE[tone.value], dtype=np.float32) / 255.0
        target_lab = srgb_to_lab(target_rgb[None, :])[0]

        tex_lab = srgb_to_lab(np.asarray(pbr.albedo, dtype=np.float32)[cheek_ref] / 255.0).mean(axis=0)
        tex_des.append(float(ciede2000(target_lab, tex_lab)))

        if renderer is not None:
            out_png = tmp_dir / f"monk_{tone.value}.png"
            renderer.render(schema, out_png)
            with Image.open(out_png) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            h_im, w_im = arr.shape[:2]
            y0, y1 = int(round(230.0 / 512.0 * h_im)), int(round(260.0 / 512.0 * h_im))
            xl0, xl1 = int(round(206.0 / 512.0 * w_im)), int(round(228.0 / 512.0 * w_im))
            xr0, xr1 = int(round(284.0 / 512.0 * w_im)), int(round(306.0 / 512.0 * w_im))
            roi = np.concatenate([arr[y0:y1, xl0:xl1].reshape(-1, 3), arr[y0:y1, xr0:xr1].reshape(-1, 3)], axis=0)
            ren_lab = srgb_to_lab(roi).mean(axis=0)
            ren_des.append(float(ciede2000(target_lab, ren_lab)))

    tex_mean = float(np.mean(tex_des))
    tex_max = float(np.max(tex_des))
    passed = (tex_mean < 1.0) and (tex_max < 1.5)
    result: Dict[str, Any] = {
        "passed": passed,
        "fast_mode": fast,
        "texture_mean_de00": round(tex_mean, 3),
        "texture_max_de00": round(tex_max, 3),
    }
    if ren_des:
        ren_mean = float(np.mean(ren_des))
        ren_max = float(np.max(ren_des))
        result["rendered_mean_de00"] = round(ren_mean, 3)
        result["rendered_max_de00"] = round(ren_max, 3)
        result["passed"] = bool(passed and ren_mean <= 5.0 and ren_max <= 6.5)
    return result


def _summarize_scores(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(vals),
        "mean": round(float(statistics.mean(vals)), 4),
        "median": round(float(statistics.median(vals)), 4),
        "min": round(float(min(vals)), 4),
        "max": round(float(max(vals)), 4),
    }


def run_branch_b_iqa(
    v1_dir: Path = BASE_DIR / "results" / "grids" / "v1",
    v2_dir: Path = BASE_DIR / "results" / "grids" / "v2",
    arm1_dir: Path = BASE_DIR / "results" / "arm1",
) -> Dict[str, Any]:
    """Score perceptual facial quality via pyiqa topiq_nr-face across v1, v2, and Arm 1 renders."""
    if not is_iqa_available():
        return {"available": False, "passed": False, "reason": "pyiqa/torch not installed"}

    metric_name = resolve_topiq_face_metric()
    paired_rel_paths: List[Path] = []
    if v1_dir.exists() and v2_dir.exists():
        for sub in ("archetypes", "signs", "monk"):
            s1 = v1_dir / sub
            if not s1.exists():
                continue
            for p1 in sorted(s1.glob("*.png")):
                rel = Path(sub) / p1.name
                if (v2_dir / rel).exists():
                    paired_rel_paths.append(rel)

    v1_scores: List[float] = []
    v2_scores: List[float] = []
    paired_rows: List[Dict[str, Any]] = []
    for rel in paired_rel_paths:
        s_v1 = score_topiq_nr_face(v1_dir / rel, metric_name=metric_name)
        s_v2 = score_topiq_nr_face(v2_dir / rel, metric_name=metric_name)
        if s_v1 is not None and s_v2 is not None:
            v1_scores.append(s_v1)
            v2_scores.append(s_v2)
            paired_rows.append(
                {"case": rel.as_posix(), "v1": s_v1, "v2": s_v2, "delta": round(s_v2 - s_v1, 5)}
            )

    arm1_scores: List[float] = []
    if arm1_dir.exists():
        for p in sorted(arm1_dir.glob("*.png"))[:30]:
            if "_attempt" in p.name:
                continue
            s = score_topiq_nr_face(p, metric_name=metric_name)
            if s is not None:
                arm1_scores.append(s)

    v1_stat = _summarize_scores(v1_scores)
    v2_stat = _summarize_scores(v2_scores)
    arm1_stat = _summarize_scores(arm1_scores)
    delta_mean = (
        round(float(v2_stat["mean"] - v1_stat["mean"]), 4)
        if (v1_stat["mean"] is not None and v2_stat["mean"] is not None)
        else None
    )
    return {
        "available": True,
        "metric": metric_name,
        "paired_count": len(paired_rows),
        "v1": v1_stat,
        "v2": v2_stat,
        "arm1": arm1_stat,
        "v2_minus_v1_mean_delta": delta_mean,
        "passed": bool(paired_rows and delta_mean is not None and delta_mean > 0.0),
        "paired_details": paired_rows,
    }


def run_verification_gate(
    output_path: Path = BASE_DIR / "results" / "grids" / "v2" / "gate_report.json",
    skip_branch_b: bool = False,
    fast_monk: bool = False,
) -> Dict[str, Any]:
    """Run Branch A integrity checks and optional Branch B IQA comparison."""
    with tempfile.TemporaryDirectory(prefix="anatomica_gate_") as tmp_str:
        tmp_dir = Path(tmp_str)
        branch_a = {
            "zero_vertex_drift": check_zero_vertex_drift(tmp_dir),
            "gltf_roundtrip": check_gltf_roundtrip(tmp_dir),
            "unilateral_asymmetry": check_unilateral_asymmetry(),
            "monk_calibration": check_monk_calibration(tmp_dir, fast=fast_monk),
        }
    branch_a_passed = all(bool(v.get("passed")) for v in branch_a.values())

    if skip_branch_b:
        branch_b: Dict[str, Any] = {"skipped": True, "passed": True}
    else:
        branch_b = run_branch_b_iqa()

    overall_passed = bool(branch_a_passed and branch_b.get("passed", True))
    report = {
        "generated_at": datetime.now().isoformat(),
        "overall_passed": overall_passed,
        "branch_a_passed": branch_a_passed,
        "branch_a": branch_a,
        "branch_b": branch_b,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Anatomica Dual 3D Verification Gate (Branches A + B)")
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "results" / "grids" / "v2" / "gate_report.json",
    )
    parser.add_argument("--skip-branch-b", action="store_true")
    parser.add_argument("--fast-monk", action="store_true", help="Skip 10-tone rendered Monk check in Branch A")
    args = parser.parse_args()

    try:
        report = run_verification_gate(
            output_path=args.output,
            skip_branch_b=args.skip_branch_b,
            fast_monk=args.fast_monk,
        )
    finally:
        try:
            from src.renderers.web_capture import shutdown_web_capture

            shutdown_web_capture()
        except Exception:
            pass

    print("=== Anatomica Dual 3D Verification Gate ===")
    for name, res in report["branch_a"].items():
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"  Branch A [{name:21s}]: {status} | { {k: v for k, v in res.items() if k != 'passed'} }")
    bb = report["branch_b"]
    if bb.get("skipped"):
        print("  Branch B [topiq_nr-face      ]: SKIPPED")
    else:
        print(
            f"  Branch B [{bb.get('metric', 'iqa'):21s}]: {'PASS' if bb.get('passed') else 'FAIL'} | "
            f"paired={bb.get('paired_count')} v1_mean={bb.get('v1', {}).get('mean')} "
            f"v2_mean={bb.get('v2', {}).get('mean')} delta={bb.get('v2_minus_v1_mean_delta')}"
        )
    print(f"Wrote gate report: {args.output}")
    if not report["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
