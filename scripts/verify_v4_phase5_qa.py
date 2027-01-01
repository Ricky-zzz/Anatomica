"""Phase 5 Release QA & Matched Benchmark Grid Generator for Anatomica v4 (Phases 1-3).

Generates:
  1. results/grids/v4_clinical/  — 28 matched slices (9 archetypes, 11 signs, 8 Monk neutral+jaundice)
                                   in Clinical Mode (keeping .glb files for weight audit + Studio reuse).
  2. results/grids/v4_studio/    — Exact same 28 matched GLBs re-captured in Studio Portrait Mode.
  3. results/v4_qa/phase5_v3_vs_v4_comparison.png — Side-by-side evolution grid (v1 | v2 | v3 | v4-Clinical | v4-Studio).
  4. results/v4_qa/phase5_manual_qa_cases_1_to_5.png — 5-row x 3-col high-res visual QA sheet covering
                                   all 5 Manual Browser QA cases from plan3.md Section 4 Phase 5.

Usage:
    .venv\\Scripts\\python.exe scripts/verify_v4_phase5_qa.py
    .venv\\Scripts\\python.exe scripts/verify_v4_phase5_qa.py --skip-grids
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PIL import Image, ImageDraw, ImageFont

from config.settings import settings
from scripts.render_grid import (
    _load_signs_catalog,
    _stitch_sections_contact_sheet,
    run_slices,
)
from src.renderers import create_parametric_renderer
from src.renderers.parametric import ParametricRenderer
from src.renderers.web_capture import capture_glb_png, shutdown_web_capture
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_v4_clinical_and_studio_grids(
    clin_dir: Path,
    stud_dir: Path,
    thumb_size: int = 256,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Render 28 matched v4 slices in clinical mode, then capture exact same GLBs in studio mode."""
    signs_catalog = _load_signs_catalog(settings.signs_catalog_path)
    renderer = create_parametric_renderer(engine="v3")
    if hasattr(renderer, "lighting_mode"):
        renderer.lighting_mode = "clinical"

    print(f"[1/4] Rendering 28 matched v4_clinical slices -> {clin_dir}")
    t0 = time.perf_counter()
    clin_manifest = run_slices(
        renderer=renderer,
        engine="v3",
        out_dir=clin_dir,
        signs_catalog=signs_catalog,
        thumb_size=thumb_size,
        keep_glb=True,
    )
    print(
        f"      v4_clinical done in {time.perf_counter() - t0:.1f}s "
        f"(errors={clin_manifest['error_count']}, mean={clin_manifest['mean_latency_ms']:.1f}ms)"
    )

    print(f"[2/4] Re-capturing exact same 28 GLBs in v4_studio mode -> {stud_dir}")
    t1 = time.perf_counter()
    stud_records: List[Dict[str, Any]] = []
    sec_tiles: Dict[str, List[Tuple[str, Path]]] = {"archetypes": [], "signs": [], "monk": []}

    for rec in clin_manifest["records"]:
        glb_path = Path(rec["glb_path"])
        rel = Path(rec["image_path"]).relative_to(clin_dir)
        out_png = stud_dir / rel
        out_png.parent.mkdir(parents=True, exist_ok=True)
        t_c = time.perf_counter()
        cap = capture_glb_png(glb_path, out_png, size=1024, view="front", lighting_mode="studio")
        ms = round((time.perf_counter() - t_c) * 1000.0, 2)
        if cap.get("shader_errors"):
            raise RuntimeError(f"Studio shader errors on {rel}: {cap['shader_errors']}")
        s_rec = dict(rec)
        s_rec.update({
            "image_path": str(out_png),
            "glb_path": str(glb_path),
            "lighting_mode": "studio",
            "latency_ms": ms,
            "png_sha256": _sha256_file(out_png),
        })
        stud_records.append(s_rec)
        lbl = rec["case_id"]
        if rec.get("laterality"):
            lbl = f"{lbl} ({rec['laterality']})"
        sec_tiles[rec["section"]].append((lbl, out_png))

    ts = datetime.now().isoformat(timespec="seconds")
    mean_ms = round(sum(r["latency_ms"] for r in stud_records) / max(1, len(stud_records)), 2)
    stud_manifest = {
        "engine": "v3",
        "lighting_mode": "studio",
        "mode": "slices",
        "generated_at": ts,
        "total_renders": len(stud_records),
        "ict_native_count": len(stud_records),
        "error_count": 0,
        "mean_capture_ms": mean_ms,
        "records": stud_records,
    }
    sheet_path = _stitch_sections_contact_sheet(
        sections=[
            ("1. Archetypes (9 @ monk_4, neutral — Studio Portrait)", sec_tiles["archetypes"], 5),
            ("2. Clinical Signs (11 @ adult_female, monk_4 — Studio Portrait)", sec_tiles["signs"], 6),
            ("3. Monk Scale (4 tones x neutral/jaundice — Studio Portrait)", sec_tiles["monk"], 4),
        ],
        title="Anatomica Arm 2 Grid — v4 Studio Portrait Mode (Phases 1-3)",
        subtitle=f"Generated {ts} | {len(stud_records)} renders | Mean Studio capture: {mean_ms:.1f} ms",
        out_path=stud_dir / "contact_sheet.png",
        thumb_size=thumb_size,
    )
    stud_manifest["contact_sheet"] = str(sheet_path)
    (stud_dir / "manifest.json").write_text(json.dumps(stud_manifest, indent=2), encoding="utf-8")
    print(f"      v4_studio done in {time.perf_counter() - t1:.1f}s (mean capture={mean_ms:.1f}ms)")
    return clin_manifest, stud_manifest


def build_evolution_comparison_grid(out_path: Path) -> Path:
    """Build side-by-side comparison grid: v1 | v2 | v3 | v4-Clinical | v4-Studio across 6 key cases."""
    print(f"[3/4] Building evolution comparison grid -> {out_path}")
    grids_root = BASE_DIR / "results" / "grids"
    cols_meta = [
        ("v1 (Pre-Oral FLAME)", grids_root / "v1"),
        ("v2 (FLAME PBR)", grids_root / "v2"),
        ("v3 (ICT-FaceKit)", grids_root / "v3"),
        ("v4 Clinical (Ph 1-3)", grids_root / "v4_clinical"),
        ("v4 Studio (Ph 1-3)", grids_root / "v4_studio"),
    ]
    rows_meta = [
        ("Adult Female (Neutral, Monk 4)", Path("archetypes/adult_female.png")),
        ("Adult Male (Neutral, Monk 4)", Path("archetypes/adult_male.png")),
        ("Geriatric Male (76y, Monk 4)", Path("archetypes/geriatric_male.png")),
        ("Infant (0.8y, Monk 4)", Path("archetypes/infant_neutral.png")),
        ("Right Facial Droop (CN VII)", Path("signs/facial_droop.png")),
        ("Monk 10 Dark Skin (Neutral)", Path("monk/monk_10_neutral.png")),
    ]

    tile = 320
    pad = 12
    row_lbl_w = 220
    hdr_h = 34
    banner_h = 56
    W = pad + row_lbl_w + len(cols_meta) * (tile + pad)
    H = banner_h + hdr_h + pad + len(rows_meta) * (tile + pad)

    canvas = Image.new("RGB", (W, H), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_hdr = _load_font(14)
    f_row = _load_font(13)

    draw.rectangle([0, 0, W, banner_h], fill=(12, 15, 20))
    draw.text(
        (pad, 16),
        "Anatomica Arm 2 Progression — v1 -> v2 -> v3 -> v4 Clinical vs v4 Studio (Phases 1-3)",
        fill=(244, 247, 252),
        font=f_title,
    )

    for c_idx, (c_title, _) in enumerate(cols_meta):
        x = pad + row_lbl_w + c_idx * (tile + pad)
        draw.rectangle([x, banner_h + 4, x + tile, banner_h + hdr_h - 2], fill=(32, 38, 48))
        draw.text((x + 10, banner_h + 10), c_title, fill=(230, 236, 246), font=f_hdr)

    for r_idx, (r_label, rel) in enumerate(rows_meta):
        y = banner_h + hdr_h + pad + r_idx * (tile + pad)
        draw.rectangle([pad, y, pad + row_lbl_w - 8, y + tile], fill=(28, 32, 40), outline=(52, 60, 74))
        draw.text((pad + 10, y + tile // 2 - 8), r_label, fill=(232, 237, 245), font=f_row)

        for c_idx, (_, root_dir) in enumerate(cols_meta):
            x = pad + row_lbl_w + c_idx * (tile + pad)
            img_p = root_dir / rel
            if img_p.exists():
                with Image.open(img_p) as im:
                    thumb = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x, y))
            else:
                draw.rectangle([x, y, x + tile, y + tile], fill=(60, 24, 24))
                draw.text((x + 16, y + tile // 2), "MISSING", fill=(255, 180, 180), font=f_hdr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def build_manual_qa_cases_sheet(out_path: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """Render and composite all 5 Manual QA Cases (plan3.md Phase 5) into a 5x3 high-res sheet."""
    print(f"[4/4] Rendering 5 Manual QA Cases (15 views) -> {out_path}")
    renderer = ParametricRenderer(engine="v3", offscreen_backend="pyrender", render_size=256)

    cases = [
        (
            "Case 1: Teen Girl (16y) — Teary Eyes & Runny Nose",
            TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADOLESCENT,
                age_years=16.0,
                skin_tone=MonkSkinTone.MONK_03,
                skin_tone_specified=True,
                signs=[
                    ClinicalSign(sign="epiphora", severity=Severity.MODERATE, region="eyes", laterality=Laterality.BILATERAL),
                    ClinicalSign(sign="rhinorrhea", severity=Severity.MODERATE, region="nose"),
                ],
                raw_input="teenage girl teary eyes runny nose",
            ),
            [
                ("Studio · Front", "front", "studio", None, 0.5),
                ("Clinical · Front", "front", "clinical", None, 0.5),
                ("Studio · Eyes/Philtrum", "eyes", "studio", None, 0.5),
            ],
        ),
        (
            "Case 2: Adult Male (30y) — Swept Hair + Full Beard + OPEN JAW",
            TraitSchema(
                sex=Sex.MALE,
                age=AgeGroup.ADULT,
                age_years=30.0,
                skin_tone=MonkSkinTone.MONK_05,
                skin_tone_specified=True,
                signs=[],
                parametric_overrides={"hair_style": "swept_medium", "beard_style": "full"},
                raw_input="30-year-old male with medium swept hair and full beard",
            ),
            [
                ("Studio · Front", "front", "studio", None, 0.5),
                ("Studio · 3/4 Angle", "angle", "studio", None, 0.5),
                ("Studio · OPEN JAW (1.0)", "angle", "studio", "jaw_open", 1.0),
            ],
        ),
        (
            "Case 3: Elderly Male (68y) — Right CN VII Droop + Mild Jaundice + Stubble",
            TraitSchema(
                sex=Sex.MALE,
                age=AgeGroup.GERIATRIC,
                age_years=68.0,
                skin_tone=MonkSkinTone.MONK_04,
                skin_tone_specified=True,
                signs=[
                    ClinicalSign(sign="facial_droop", severity=Severity.MODERATE, region="face", laterality=Laterality.RIGHT),
                    ClinicalSign(sign="jaundice", severity=Severity.MILD, region="sclera"),
                ],
                parametric_overrides={"beard_style": "stubble"},
                raw_input="68-year-old male with right-sided facial droop, mild jaundice, and stubble",
            ),
            [
                ("Studio · Front (Rest)", "front", "studio", None, 0.5),
                ("Clinical · Front (Jaundice)", "front", "clinical", None, 0.5),
                ("Studio · SMILE Exam (CN VII)", "front", "studio", "smile", 1.0),
            ],
        ),
        (
            "Case 4: Infant Girl (1y) — Flushing",
            TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.INFANT,
                age_years=1.0,
                skin_tone=MonkSkinTone.MONK_03,
                skin_tone_specified=True,
                signs=[
                    ClinicalSign(sign="flushing", severity=Severity.MODERATE, region="cheeks"),
                ],
                raw_input="1-year-old infant girl with flushing",
            ),
            [
                ("Studio · Front", "front", "studio", None, 0.5),
                ("Clinical · Front", "front", "clinical", None, 0.5),
                ("Studio · 3/4 Angle", "angle", "studio", None, 0.5),
            ],
        ),
        (
            "Case 5: Adult Female (26y) — Monk 9 Dark Skin + Curly Hair",
            TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADULT,
                age_years=26.0,
                skin_tone=MonkSkinTone.MONK_09,
                skin_tone_specified=True,
                signs=[],
                parametric_overrides={"hair_style": "curly"},
                raw_input="young adult female Monk 9 dark skin tone with curly hair",
            ),
            [
                ("Studio · Front (AgX/SSS)", "front", "studio", None, 0.5),
                ("Clinical · Front (Monk 9)", "front", "clinical", None, 0.5),
                ("Studio · 3/4 Angle", "angle", "studio", None, 0.5),
            ],
        ),
    ]

    tile = 448
    pad = 12
    label_h = 28
    row_hdr_h = 30
    banner_h = 56
    cols = 3
    W = pad + cols * (tile + pad)
    H = banner_h + pad + len(cases) * (row_hdr_h + tile + label_h + pad)

    canvas = Image.new("RGB", (W, H), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_row = _load_font(15)
    f_lbl = _load_font(13)

    draw.rectangle([0, 0, W, banner_h], fill=(12, 15, 20))
    draw.text(
        (pad, 16),
        "Anatomica v4-final Release QA — Manual QA Cases 1-5 (Phases 1-3; Phase 4 Deferred)",
        fill=(244, 247, 252),
        font=f_title,
    )

    qa_meta: List[Dict[str, Any]] = []
    y_cursor = banner_h + pad
    with tempfile.TemporaryDirectory(prefix="v4_phase5_qa_") as tmp_s:
        tmp = Path(tmp_s)
        for idx, (case_title, schema, shots) in enumerate(cases, start=1):
            draw.rectangle([pad, y_cursor, W - pad, y_cursor + row_hdr_h - 4], fill=(32, 38, 48))
            draw.text((pad + 10, y_cursor + 5), case_title, fill=(235, 240, 248), font=f_row)
            y_cursor += row_hdr_h

            res = renderer.render(schema, tmp / f"case_{idx}.png")
            if res.error:
                raise RuntimeError(f"Case {idx} build failed: {res.error}")
            glb_path = Path(res.metadata["glb_path"])
            glb_mb = round(glb_path.stat().st_size / (1024.0 * 1024.0), 3)
            shot_errors = 0

            for s_idx, (s_lbl, view, lmode, exam, sev) in enumerate(shots):
                shot_png = tmp / f"case_{idx}_shot_{s_idx}.png"
                cap = capture_glb_png(
                    glb_path,
                    shot_png,
                    size=512,
                    view=view,
                    lighting_mode=lmode,
                    exam_action=exam,
                    severity=sev,
                )
                shot_errors += len(cap.get("shader_errors") or [])
                with Image.open(shot_png) as im:
                    thumb = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                x = pad + s_idx * (tile + pad)
                draw.rectangle(
                    [x - 1, y_cursor - 1, x + tile + 1, y_cursor + tile + label_h],
                    fill=(30, 34, 42),
                    outline=(56, 64, 78),
                )
                canvas.paste(thumb, (x, y_cursor))
                draw.text((x + 8, y_cursor + tile + 6), s_lbl, fill=(228, 234, 242), font=f_lbl)

            qa_meta.append({
                "case": idx,
                "title": case_title,
                "glb_size_mb": glb_mb,
                "hair_style": res.metadata.get("hair_style"),
                "beard_style": res.metadata.get("beard_style"),
                "shader_errors": shot_errors,
            })
            print(
                f"      Case {idx}: glb={glb_mb:.2f} MB "
                f"hair={res.metadata.get('hair_style')} beard={res.metadata.get('beard_style')} errs={shot_errors}"
            )
            y_cursor += tile + label_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path, qa_meta


def recapture_v4_pngs_from_glbs(
    clin_dir: Path,
    stud_dir: Path,
    thumb_size: int = 256,
) -> None:
    """Re-capture v4_clinical (and v4_studio) PNGs directly from existing GLBs in clin_dir."""
    clin_manifest_path = clin_dir / "manifest.json"
    clin_manifest = json.loads(clin_manifest_path.read_text(encoding="utf-8"))
    for mode, target_dir in (("clinical", clin_dir), ("studio", stud_dir)):
        t0 = time.perf_counter()
        sec_tiles: Dict[str, List[Tuple[str, Path]]] = {"archetypes": [], "signs": [], "monk": []}
        recs: List[Dict[str, Any]] = []
        for rec in clin_manifest["records"]:
            glb_path = Path(rec["glb_path"])
            rel = Path(rec["image_path"]).relative_to(clin_dir)
            out_png = target_dir / rel
            out_png.parent.mkdir(parents=True, exist_ok=True)
            t_c = time.perf_counter()
            cap = capture_glb_png(glb_path, out_png, size=1024, view="front", lighting_mode=mode)
            ms = round((time.perf_counter() - t_c) * 1000.0, 2)
            if cap.get("shader_errors"):
                raise RuntimeError(f"{mode} shader errors on {rel}: {cap['shader_errors']}")
            n_rec = dict(rec)
            n_rec.update({
                "image_path": str(out_png),
                "glb_path": str(glb_path),
                "lighting_mode": mode,
                "latency_ms": ms,
                "png_sha256": _sha256_file(out_png),
            })
            recs.append(n_rec)
            lbl = rec["case_id"]
            if rec.get("laterality"):
                lbl = f"{lbl} ({rec['laterality']})"
            sec_tiles[rec["section"]].append((lbl, out_png))
        ts = datetime.now().isoformat(timespec="seconds")
        mean_ms = round(sum(r["latency_ms"] for r in recs) / max(1, len(recs)), 2)
        title_mode = "Studio Portrait Mode" if mode == "studio" else "Clinical Mode"
        sheet_path = _stitch_sections_contact_sheet(
            sections=[
                (f"1. Archetypes (9 @ monk_4, neutral — {title_mode})", sec_tiles["archetypes"], 5),
                (f"2. Clinical Signs (11 @ adult_female, monk_4 — {title_mode})", sec_tiles["signs"], 6),
                (f"3. Monk Scale (4 tones x neutral/jaundice — {title_mode})", sec_tiles["monk"], 4),
            ],
            title=f"Anatomica Arm 2 Grid — v4 {title_mode} (Phases 1-3)",
            subtitle=f"Generated {ts} | {len(recs)} renders | Mean {mode} capture: {mean_ms:.1f} ms",
            out_path=target_dir / "contact_sheet.png",
            thumb_size=thumb_size,
        )
        out_manifest = {
            "engine": "v3",
            "lighting_mode": mode,
            "mode": "slices",
            "generated_at": ts,
            "total_renders": len(recs),
            "ict_native_count": len(recs),
            "error_count": 0,
            "mean_capture_ms": mean_ms,
            "contact_sheet": str(sheet_path),
            "records": recs,
        }
        (target_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
        print(f"      Recaptured v4_{mode} ({len(recs)} PNGs) in {time.perf_counter() - t0:.1f}s (mean={mean_ms:.1f}ms)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 v4 matched grids + QA comparison sheet builder")
    parser.add_argument("--skip-grids", action="store_true", help="Reuse existing results/grids/v4_{clinical,studio}")
    parser.add_argument("--recapture-only", action="store_true", help="Re-capture PNGs from existing v4_clinical GLBs")
    args = parser.parse_args()

    clin_dir = BASE_DIR / "results" / "grids" / "v4_clinical"
    stud_dir = BASE_DIR / "results" / "grids" / "v4_studio"
    qa_dir = BASE_DIR / "results" / "v4_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.recapture_only:
            recapture_v4_pngs_from_glbs(clin_dir, stud_dir)
        elif not args.skip_grids:
            render_v4_clinical_and_studio_grids(clin_dir, stud_dir)
        build_evolution_comparison_grid(qa_dir / "phase5_v3_vs_v4_comparison.png")
        _, qa_meta = build_manual_qa_cases_sheet(qa_dir / "phase5_manual_qa_cases_1_to_5.png")
        (qa_dir / "phase5_manual_qa_summary.json").write_text(
            json.dumps({"generated_at": datetime.now().isoformat(), "cases": qa_meta}, indent=2),
            encoding="utf-8",
        )
        print(f"All Phase 5 grids & QA sheets archived under {qa_dir}")
    finally:
        shutdown_web_capture()


if __name__ == "__main__":
    main()
