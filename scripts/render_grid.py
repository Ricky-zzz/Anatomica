"""Render a deterministic baseline/ablation contact-sheet grid for Arm 2 (v1 or v2).

Modes:
  - slices (default, 26 renders):
      1. 7 archetypes at monk_4 (neutral)
      2. 11 standardized signs from config/signs.json on adult_female (monk_4)
      3. 4 Monk skin tones (monk_1, monk_4, monk_7, monk_10) neutral + jaundice
  - full (308 renders):
      Full Cartesian matrix of 7 archetypes x 11 signs x 4 Monk skin tones,
      producing per-Monk contact sheets + manifest_full.json.

Usage:
    .venv\\Scripts\\python.exe scripts/render_grid.py --engine v1
    .venv\\Scripts\\python.exe scripts/render_grid.py --engine v2 --mode full
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from PIL import Image, ImageDraw, ImageFont

from config.settings import settings
from src.renderers import create_parametric_renderer
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)

ARCHETYPES: List[Tuple[str, Sex, AgeGroup, float]] = [
    ("infant_neutral", Sex.FEMALE, AgeGroup.INFANT, 0.8),
    ("child_female", Sex.FEMALE, AgeGroup.CHILD, 7.0),
    ("child_male", Sex.MALE, AgeGroup.CHILD, 7.0),
    ("adolescent_female", Sex.FEMALE, AgeGroup.ADOLESCENT, 15.0),
    ("adolescent_male", Sex.MALE, AgeGroup.ADOLESCENT, 15.0),
    ("adult_female", Sex.FEMALE, AgeGroup.ADULT, 35.0),
    ("adult_male", Sex.MALE, AgeGroup.ADULT, 35.0),
    ("geriatric_female", Sex.FEMALE, AgeGroup.GERIATRIC, 76.0),
    ("geriatric_male", Sex.MALE, AgeGroup.GERIATRIC, 76.0),
]

MONK_TONES: List[MonkSkinTone] = [
    MonkSkinTone.MONK_01,
    MonkSkinTone.MONK_04,
    MonkSkinTone.MONK_07,
    MonkSkinTone.MONK_10,
]


def _sha256_file(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_signs_catalog(catalog_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    signs: List[Dict[str, Any]] = []
    for category, entries in (data.get("categories") or {}).items():
        for entry in entries:
            item = dict(entry)
            item["category"] = category
            signs.append(item)
    return signs


def _build_clinical_sign(sign_entry: Dict[str, Any]) -> ClinicalSign:
    sev_str = str(sign_entry.get("default_severity") or "moderate").lower()
    severity = Severity(sev_str) if sev_str in {s.value for s in Severity} else Severity.MODERATE
    regions = sign_entry.get("regions") or ["face"]
    region = str(regions[0])
    laterality = Laterality.RIGHT if sign_entry.get("laterality_allowed") else None
    return ClinicalSign(
        sign=str(sign_entry["id"]),
        severity=severity,
        region=region,
        laterality=laterality,
    )


def _render_case(
    renderer: Any,
    schema: TraitSchema,
    out_png: Path,
    keep_glb: bool,
) -> Dict[str, Any]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    res = renderer.render(schema, out_png)
    glb_path = out_png.with_suffix(".glb")
    png_sha = _sha256_file(out_png)
    glb_sha = _sha256_file(glb_path)
    if not keep_glb and glb_path.exists():
        glb_path.unlink()
    return {
        "image_path": str(out_png),
        "glb_path": str(glb_path) if (keep_glb and glb_path.exists()) else None,
        "is_ict_native": bool(res.metadata.get("is_ict_native")),
        "is_flame_native": bool(res.metadata.get("is_flame_native")),
        "is_schematic": bool(res.metadata.get("is_schematic")),
        "model_source": res.metadata.get("model_source"),
        "latency_ms": round(float(res.generation_time_ms), 2),
        "error": res.error,
        "png_sha256": png_sha,
        "glb_sha256": glb_sha,
    }


def _load_font(size: int = 14) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _stitch_sections_contact_sheet(
    sections: List[Tuple[str, List[Tuple[str, Path]], int]],
    title: str,
    subtitle: str,
    out_path: Path,
    thumb_size: int = 256,
) -> Path:
    """Stitch multiple labeled sections of thumbnails into one contact sheet PNG."""
    pad = 12
    label_h = 26
    section_hdr_h = 34
    banner_h = 58
    max_cols = max(cols for _, _, cols in sections)
    canvas_w = pad + max_cols * (thumb_size + pad)

    total_h = banner_h + pad
    for _, items, cols in sections:
        rows = max(1, (len(items) + cols - 1) // cols)
        total_h += section_hdr_h + rows * (thumb_size + label_h + pad) + pad

    canvas = Image.new("RGB", (canvas_w, total_h), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(20)
    font_section = _load_font(15)
    font_label = _load_font(12)

    draw.rectangle([0, 0, canvas_w, banner_h], fill=(22, 31, 46))
    draw.text((pad, 10), title, fill=(248, 250, 252), font=font_title)
    draw.text((pad, 36), subtitle, fill=(186, 198, 214), font=font_label)

    y_cursor = banner_h + pad
    for section_title, items, cols in sections:
        draw.rectangle([pad, y_cursor, canvas_w - pad, y_cursor + section_hdr_h - 6], fill=(223, 229, 238))
        draw.text((pad + 8, y_cursor + 6), section_title, fill=(28, 38, 54), font=font_section)
        y_cursor += section_hdr_h

        for idx, (label, img_path) in enumerate(items):
            row = idx // cols
            col = idx % cols
            x = pad + col * (thumb_size + pad)
            y = y_cursor + row * (thumb_size + label_h + pad)

            draw.rectangle(
                [x - 1, y - 1, x + thumb_size + 1, y + thumb_size + label_h],
                fill=(255, 255, 255),
                outline=(203, 213, 225),
            )
            with Image.open(img_path) as im:
                thumb = im.convert("RGB").resize((thumb_size, thumb_size), Image.Resampling.LANCZOS)
            canvas.paste(thumb, (x, y))
            draw.text((x + 6, y + thumb_size + 5), label[:34], fill=(30, 41, 59), font=font_label)

        rows = max(1, (len(items) + cols - 1) // cols)
        y_cursor += rows * (thumb_size + label_h + pad) + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _summarize_manifest(engine: str, mode: str, timestamp: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    latencies = [r["latency_ms"] for r in records]
    ict_count = sum(1 for r in records if r.get("is_ict_native"))
    flame_count = sum(1 for r in records if r["is_flame_native"])
    schematic_count = sum(1 for r in records if r["is_schematic"])
    error_count = sum(1 for r in records if r.get("error"))
    return {
        "engine": engine,
        "mode": mode,
        "generated_at": timestamp,
        "total_renders": len(records),
        "ict_native_count": ict_count,
        "flame_native_count": flame_count,
        "schematic_count": schematic_count,
        "error_count": error_count,
        "total_latency_ms": round(sum(latencies), 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "records": records,
    }


def run_slices(
    renderer: Any,
    engine: str,
    out_dir: Path,
    signs_catalog: List[Dict[str, Any]],
    thumb_size: int,
    keep_glb: bool,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []

    # 1. 7 archetypes at Monk 4 (neutral)
    archetype_tiles: List[Tuple[str, Path]] = []
    for name, sex, age, years in ARCHETYPES:
        schema = TraitSchema(
            sex=sex,
            age=age,
            age_years=years,
            skin_tone=MonkSkinTone.MONK_04,
            skin_tone_specified=True,
            signs=[],
            raw_input=f"{name} neutral monk_4",
        )
        out_png = out_dir / "archetypes" / f"{name}.png"
        rec = _render_case(renderer, schema, out_png, keep_glb=keep_glb)
        rec.update({"section": "archetypes", "case_id": name, "archetype": name, "sign": None, "skin_tone": "monk_4"})
        records.append(rec)
        archetype_tiles.append((name, out_png))

    # 2. 11 standardized signs on adult_female (35y, Monk 4)
    sign_tiles: List[Tuple[str, Path]] = []
    for entry in signs_catalog:
        sign_obj = _build_clinical_sign(entry)
        lat_tag = f" ({sign_obj.laterality.value})" if sign_obj.laterality else ""
        schema = TraitSchema(
            sex=Sex.FEMALE,
            age=AgeGroup.ADULT,
            age_years=35.0,
            skin_tone=MonkSkinTone.MONK_04,
            skin_tone_specified=True,
            signs=[sign_obj],
            raw_input=f"adult female with {sign_obj.sign}{lat_tag}, monk_4",
        )
        out_png = out_dir / "signs" / f"{sign_obj.sign}.png"
        rec = _render_case(renderer, schema, out_png, keep_glb=keep_glb)
        rec.update({
            "section": "signs",
            "case_id": sign_obj.sign,
            "archetype": "adult_female",
            "sign": sign_obj.sign,
            "laterality": sign_obj.laterality.value if sign_obj.laterality else None,
            "skin_tone": "monk_4",
        })
        records.append(rec)
        label = f"{sign_obj.sign}{lat_tag}"
        sign_tiles.append((label, out_png))

    # 3. 4 Monk tones (monk_1, monk_4, monk_7, monk_10) neutral + jaundice
    monk_tiles: List[Tuple[str, Path]] = []
    jaundice_entry = next(e for e in signs_catalog if e["id"] == "jaundice")
    jaundice_sign = _build_clinical_sign(jaundice_entry)
    for variant, signs in [("neutral", []), ("jaundice", [jaundice_sign])]:
        for tone in MONK_TONES:
            case_id = f"{tone.value}_{variant}"
            schema = TraitSchema(
                sex=Sex.FEMALE,
                age=AgeGroup.ADULT,
                age_years=35.0,
                skin_tone=tone,
                skin_tone_specified=True,
                signs=signs,
                raw_input=f"adult female {variant}, {tone.value}",
            )
            out_png = out_dir / "monk" / f"{case_id}.png"
            rec = _render_case(renderer, schema, out_png, keep_glb=keep_glb)
            rec.update({
                "section": "monk",
                "case_id": case_id,
                "archetype": "adult_female",
                "sign": None if variant == "neutral" else "jaundice",
                "skin_tone": tone.value,
            })
            records.append(rec)
            monk_tiles.append((case_id, out_png))

    timestamp = datetime.now().isoformat(timespec="seconds")
    manifest = _summarize_manifest(engine, "slices", timestamp, records)
    sheet_path = _stitch_sections_contact_sheet(
        sections=[
            ("1. Archetypes (9 @ monk_4, neutral)", archetype_tiles, 5),
            ("2. Clinical Signs (11 @ adult_female, monk_4)", sign_tiles, 6),
            ("3. Monk Scale Calibration (4 tones x neutral/jaundice @ adult_female)", monk_tiles, 4),
        ],
        title=f"Anatomica Arm 2 Grid — Engine {engine.upper()} (Slices Baseline)",
        subtitle=(
            f"Generated {timestamp} | {manifest['total_renders']} renders | "
            f"Native 3D: {(manifest['ict_native_count'] if engine == 'v3' else manifest['flame_native_count'])}/{manifest['total_renders']} | "
            f"Mean latency: {manifest['mean_latency_ms']:.1f} ms"
        ),
        out_path=out_dir / "contact_sheet.png",
        thumb_size=thumb_size,
    )
    manifest["contact_sheet"] = str(sheet_path)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_full(
    renderer: Any,
    engine: str,
    out_dir: Path,
    signs_catalog: List[Dict[str, Any]],
    thumb_size: int,
    keep_glb: bool,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    contact_sheets: List[str] = []

    for tone in MONK_TONES:
        tone_tiles: List[Tuple[str, Path]] = []
        for entry in signs_catalog:
            sign_obj = _build_clinical_sign(entry)
            for arch_name, sex, age, years in ARCHETYPES:
                case_id = f"{arch_name}__{sign_obj.sign}__{tone.value}"
                schema = TraitSchema(
                    sex=sex,
                    age=age,
                    age_years=years,
                    skin_tone=tone,
                    skin_tone_specified=True,
                    signs=[sign_obj],
                    raw_input=f"{arch_name} with {sign_obj.sign}, {tone.value}",
                )
                out_png = out_dir / "full" / tone.value / f"{case_id}.png"
                rec = _render_case(renderer, schema, out_png, keep_glb=keep_glb)
                rec.update({
                    "section": "full",
                    "case_id": case_id,
                    "archetype": arch_name,
                    "sign": sign_obj.sign,
                    "laterality": sign_obj.laterality.value if sign_obj.laterality else None,
                    "skin_tone": tone.value,
                })
                records.append(rec)
                tone_tiles.append((f"{arch_name} | {sign_obj.sign}", out_png))

        sheet_path = _stitch_sections_contact_sheet(
            sections=[(f"7 Archetypes x 11 Signs @ {tone.value}", tone_tiles, len(ARCHETYPES))],
            title=f"Anatomica Arm 2 Full Matrix — Engine {engine.upper()} ({tone.value})",
            subtitle=f"{len(tone_tiles)} renders (7 archetypes x 11 signs)",
            out_path=out_dir / f"contact_sheet_{tone.value}.png",
            thumb_size=thumb_size,
        )
        contact_sheets.append(str(sheet_path))

    timestamp = datetime.now().isoformat(timespec="seconds")
    manifest = _summarize_manifest(engine, "full", timestamp, records)
    manifest["contact_sheets"] = contact_sheets
    manifest_path = out_dir / "manifest_full.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Arm 2 contact-sheet grids (v3 ICT-FaceKit or v2 FLAME).")
    parser.add_argument(
        "--engine",
        choices=["v2", "v3"],
        default="v3",
        help="Parametric engine version to run (default: v3).",
    )
    parser.add_argument(
        "--mode",
        choices=["slices", "full"],
        default="slices",
        help="slices = 26 representative renders (default); full = 308 (7x11x4) matrix.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/grids/<engine>).",
    )
    parser.add_argument(
        "--thumb-size",
        type=int,
        default=256,
        help="Square thumbnail size in pixels for contact sheets (default: 256).",
    )
    parser.add_argument(
        "--keep-glb",
        action="store_true",
        help="Keep .glb files in full mode (slices mode always keeps .glb files).",
    )
    parser.add_argument(
        "--lighting-mode",
        choices=["clinical", "studio"],
        default="clinical",
        help="Offscreen WebGL2 lighting mode (default: clinical).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or (settings.results_dir / "grids" / args.engine)
    out_dir.mkdir(parents=True, exist_ok=True)
    signs_catalog = _load_signs_catalog(settings.signs_catalog_path)
    renderer = create_parametric_renderer(engine=args.engine)
    if hasattr(renderer, "lighting_mode"):
        renderer.lighting_mode = args.lighting_mode

    try:
        if args.mode == "slices":
            manifest = run_slices(
                renderer=renderer,
                engine=args.engine,
                out_dir=out_dir,
                signs_catalog=signs_catalog,
                thumb_size=args.thumb_size,
                keep_glb=True,
            )
        else:
            manifest = run_full(
                renderer=renderer,
                engine=args.engine,
                out_dir=out_dir,
                signs_catalog=signs_catalog,
                thumb_size=args.thumb_size,
                keep_glb=bool(args.keep_glb),
            )
    finally:
        try:
            from src.renderers.web_capture import shutdown_web_capture

            shutdown_web_capture()
        except Exception:
            pass

    print(
        f"Completed {args.mode} grid for engine={args.engine} lighting={args.lighting_mode}: "
        f"{manifest['total_renders']} renders, "
        f"ict_native={manifest['ict_native_count']}/{manifest['total_renders']}, "
        f"flame_native={manifest['flame_native_count']}/{manifest['total_renders']}, "
        f"schematic={manifest['schematic_count']}, "
        f"mean_latency={manifest['mean_latency_ms']} ms"
    )
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
