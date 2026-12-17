"""Build blinded, randomized faculty evaluation packets & unblind collected Likert ratings.

Usage (Build packets):
    .venv\\Scripts\\python.exe scripts/build_eval_packets.py
    .venv\\Scripts\\python.exe scripts/build_eval_packets.py --arms arm1,arm2_v2 --seed 2026

Usage (Unblind returned CSV):
    .venv\\Scripts\\python.exe scripts/build_eval_packets.py --unblind rated.csv --key results/eval_packets/blinding_key.json --out unblinded_ratings.csv
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import random
import shutil
import string
import sys
from typing import Any, Dict, List, Optional, Sequence

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _resolve_stimulus_paths(
    row: Dict[str, Any],
    case_id: str,
    arm: str,
    benchmark_dir: Path,
) -> tuple[Optional[Path], Optional[Path]]:
    img_str = str(row.get("image_path") or "").strip()
    img_path = Path(img_str) if img_str else None
    if img_path is None or not img_path.exists():
        cand = benchmark_dir / "renders" / arm / f"{case_id}.png"
        img_path = cand if cand.exists() else None

    glb_str = str(row.get("glb_path") or "").strip()
    glb_path = Path(glb_str) if glb_str else None
    if (glb_path is None or not glb_path.exists()) and arm != "arm1":
        cand_glb = benchmark_dir / "renders" / arm / f"{case_id}.glb"
        glb_path = cand_glb if cand_glb.exists() else None
    return img_path, glb_path


def _render_packet_html(
    stimuli: List[Dict[str, Any]],
    option_labels: Sequence[str],
    seed: int,
) -> str:
    cards_html: List[str] = []
    for item in stimuli:
        sid = html.escape(item["stimulus_id"])
        prompt_txt = html.escape(item["prompt"])
        cat_txt = html.escape(item["category"])

        opt_blocks: List[str] = []
        for label in option_labels:
            opt_data = item["options"][label]
            rel_img = html.escape(opt_data["rel_image_path"])
            glb_note = (
                f'<a href="{html.escape(opt_data["rel_glb_path"])}" download class="glb-link">Download interactive 3D mesh</a>'
                if opt_data.get("rel_glb_path")
                else '<span class="glb-note">2D Clinical Render</span>'
            )
            opt_blocks.append(
                f"""
          <div class="option-card" data-stimulus="{sid}" data-option="{label}">
            <div class="option-head">
              <strong>Option {label}</strong>
              {glb_note}
            </div>
            <img src="{rel_img}" alt="{sid} Option {label}" class="stim-img" />
            <div class="likert-grid">
              <label>Clinical Sign Accuracy (1–5)
                <select name="sign_accuracy_1_5" required>
                  <option value="">Select…</option>
                  <option value="1">1 — Absent / Wrong</option>
                  <option value="2">2 — Minimal</option>
                  <option value="3">3 — Partial</option>
                  <option value="4">4 — Clear</option>
                  <option value="5">5 — Textbook</option>
                </select>
              </label>
              <label>Anatomical &amp; Visual Realism (1–5)
                <select name="realism_1_5" required>
                  <option value="">Select…</option>
                  <option value="1">1 — Very Artificial</option>
                  <option value="2">2 — Somewhat Artificial</option>
                  <option value="3">3 — Acceptable</option>
                  <option value="4">4 — Realistic</option>
                  <option value="5">5 — Highly Realistic</option>
                </select>
              </label>
              <label>Demographic &amp; Skin-Tone Fidelity (1–5)
                <select name="demographic_skin_1_5" required>
                  <option value="">Select…</option>
                  <option value="1">1 — Poor Match</option>
                  <option value="2">2 — Weak Match</option>
                  <option value="3">3 — Fair Match</option>
                  <option value="4">4 — Good Match</option>
                  <option value="5">5 — Exact Match</option>
                </select>
              </label>
              <label>Clinical Teaching Utility (1–5)
                <select name="teaching_utility_1_5" required>
                  <option value="">Select…</option>
                  <option value="1">1 — Not Usable</option>
                  <option value="2">2 — Limited</option>
                  <option value="3">3 — Adequate</option>
                  <option value="4">4 — Effective</option>
                  <option value="5">5 — Excellent</option>
                </select>
              </label>
            </div>
          </div>"""
            )

        pref_opts = "".join(f'<option value="{lbl}">Option {lbl}</option>' for lbl in option_labels)
        cards_html.append(
            f"""
      <section class="case-card" data-case-stim="{sid}">
        <div class="case-head">
          <span class="badge">{sid}</span>
          <span class="cat">{cat_txt}</span>
        </div>
        <p class="prompt"><strong>Target Clinical Presentation:</strong> {prompt_txt}</p>
        <div class="options-row">
          {''.join(opt_blocks)}
        </div>
        <div class="case-footer">
          <label>Overall Clinical Preference:
            <select class="pref-select" data-pref-for="{sid}">
              <option value="">Select…</option>
              {pref_opts}
              <option value="Tie">Tie / Equivalent</option>
            </select>
          </label>
          <label class="notes-label">Evaluator Notes:
            <input type="text" class="notes-input" data-notes-for="{sid}" placeholder="Optional observations on landmarks, laterality, or tone…" />
          </label>
        </div>
      </section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Anatomica Blinded Faculty Clinical Evaluation Packet</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 1.5rem; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    header {{ background: #0f172a; color: #f8fafc; padding: 1.25rem 1.5rem; border-radius: 10px; margin-bottom: 1.5rem; }}
    header h1 {{ margin: 0 0 0.4rem 0; font-size: 1.35rem; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 0.9rem; line-height: 1.45; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 0.85rem; align-items: center; background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 0.9rem 1.2rem; margin-bottom: 1.25rem; position: sticky; top: 0.5rem; z-index: 10; }}
    .toolbar input {{ padding: 0.4rem 0.6rem; border: 1px solid #94a3b8; border-radius: 6px; font-size: 0.9rem; }}
    .btn {{ background: #0f172a; color: #fff; border: none; border-radius: 6px; padding: 0.5rem 0.95rem; font-weight: 600; cursor: pointer; }}
    .btn:hover {{ background: #1e293b; }}
    .case-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 1.15rem 1.25rem; margin-bottom: 1.25rem; }}
    .case-head {{ display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.5rem; }}
    .badge {{ background: #0f172a; color: #fff; font-family: monospace; font-size: 0.85rem; padding: 0.2rem 0.55rem; border-radius: 5px; }}
    .cat {{ font-size: 0.8rem; color: #475569; text-transform: uppercase; letter-spacing: 0.05em; }}
    .prompt {{ margin: 0.4rem 0 1rem 0; font-size: 0.98rem; }}
    .options-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 1rem; }}
    .option-card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.85rem; background: #f8fafc; }}
    .option-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; font-size: 0.92rem; }}
    .glb-link, .glb-note {{ font-size: 0.78rem; color: #475569; }}
    .stim-img {{ width: 100%; aspect-ratio: 1 / 1; object-fit: contain; background: #f4f6fa; border-radius: 6px; border: 1px solid #e2e8f0; margin-bottom: 0.75rem; }}
    .likert-grid {{ display: grid; gap: 0.5rem; }}
    .likert-grid label {{ display: flex; flex-direction: column; gap: 0.2rem; font-size: 0.82rem; color: #334155; }}
    select, input[type="text"] {{ padding: 0.36rem 0.5rem; border: 1px solid #cbd5e1; border-radius: 5px; background: #fff; font-size: 0.85rem; }}
    .case-footer {{ margin-top: 0.95rem; padding-top: 0.8rem; border-top: 1px solid #e2e8f0; display: flex; flex-wrap: wrap; gap: 0.85rem; align-items: center; }}
    .case-footer label {{ font-size: 0.86rem; font-weight: 500; display: flex; align-items: center; gap: 0.45rem; }}
    .notes-label {{ flex: 1; min-width: 240px; }}
    .notes-input {{ flex: 1; min-width: 180px; }}
    @media print {{ .toolbar {{ position: static; }} .btn {{ display: none; }} .case-card {{ page-break-inside: avoid; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Anatomica — Blinded Clinical Faculty Evaluation Packet</h1>
      <p>Randomization seed: {seed} &middot; Total cases: {len(stimuli)}. Evaluate each blinded patient visualization independently against the target clinical presentation using the 1–5 Likert scales, then export your completed sheet as CSV.</p>
    </header>
    <div class="toolbar">
      <label>Rater ID / Initials: <input type="text" id="rater-id" placeholder="e.g., FAC_01" /></label>
      <button type="button" class="btn" onclick="exportRatingsCsv()">Export Ratings CSV</button>
      <button type="button" class="btn" onclick="window.print()">Print Sheet</button>
      <span id="status-msg" style="font-size:0.85rem;color:#475569;"></span>
    </div>
    {''.join(cards_html)}
  </div>
  <script>
    function csvEscape(v) {{
      const s = String(v ?? '');
      return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }}
    function exportRatingsCsv() {{
      const rater = (document.getElementById('rater-id').value || '').trim() || 'UNSPECIFIED';
      const rows = [['rater_id','stimulus_id','option_label','sign_accuracy_1_5','realism_1_5','demographic_skin_1_5','teaching_utility_1_5','overall_preference','notes']];
      let missing = 0;
      document.querySelectorAll('.case-card').forEach((card) => {{
        const sid = card.getAttribute('data-case-stim');
        const pref = card.querySelector('.pref-select')?.value || '';
        const notes = card.querySelector('.notes-input')?.value || '';
        card.querySelectorAll('.option-card').forEach((opt) => {{
          const lbl = opt.getAttribute('data-option');
          const sig = opt.querySelector('[name="sign_accuracy_1_5"]')?.value || '';
          const real = opt.querySelector('[name="realism_1_5"]')?.value || '';
          const demo = opt.querySelector('[name="demographic_skin_1_5"]')?.value || '';
          const util = opt.querySelector('[name="teaching_utility_1_5"]')?.value || '';
          if (!sig || !real || !demo || !util) missing++;
          rows.push([rater, sid, lbl, sig, real, demo, util, pref, notes]);
        }});
      }});
      const csvText = rows.map(r => r.map(csvEscape).join(',')).join('\\n');
      const blob = new Blob([csvText], {{ type: 'text/csv;charset=utf-8;' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `anatomica_faculty_ratings_${{rater}}.csv`;
      a.click();
      document.getElementById('status-msg').textContent = missing > 0 ? `Exported with ${{missing}} unrated option(s).` : 'All ratings complete — CSV exported.';
    }}
  </script>
</body>
</html>
"""


def build_eval_packets(
    benchmark_csv: Path = BASE_DIR / "results" / "benchmark" / "benchmark.csv",
    cases_path: Path = BASE_DIR / "config" / "benchmark_cases.json",
    arms: Sequence[str] = ("arm1", "arm2_v2"),
    seed: int = 2026,
    output_dir: Path = BASE_DIR / "results" / "eval_packets",
) -> Dict[str, Any]:
    """Generate randomized, blinded side-by-side faculty evaluation packets and blinding key."""
    benchmark_csv = Path(benchmark_csv)
    if not benchmark_csv.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {benchmark_csv}")

    cases_obj = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    case_meta: Dict[str, Dict[str, Any]] = {c["id"]: c for c in (cases_obj.get("cases") or [])}

    rows_by_case: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with open(benchmark_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = str(r.get("case_id") or "")
            arm = str(r.get("arm") or "")
            if cid and arm in arms:
                rows_by_case.setdefault(cid, {})[arm] = dict(r)

    eligible_case_ids = [
        cid for cid, arm_map in rows_by_case.items() if all(a in arm_map for a in arms)
    ]
    if not eligible_case_ids:
        raise ValueError(f"No benchmark cases found having all requested arms {list(arms)}")

    rng = random.Random(seed)
    shuffled_ids = sorted(eligible_case_ids)
    rng.shuffle(shuffled_ids)

    output_dir = Path(output_dir)
    stim_dir = output_dir / "stimuli"
    if stim_dir.exists():
        shutil.rmtree(stim_dir)
    stim_dir.mkdir(parents=True, exist_ok=True)

    option_labels = list(string.ascii_uppercase[: len(arms)])
    benchmark_dir = benchmark_csv.parent
    stimuli_records: List[Dict[str, Any]] = []
    sheet_rows: List[List[str]] = []

    for idx, cid in enumerate(shuffled_ids, start=1):
        stim_id = f"S{idx:02d}"
        cmeta = case_meta.get(cid, {})
        arm_order = list(arms)
        rng.shuffle(arm_order)

        options_map: Dict[str, Dict[str, Any]] = {}
        for label, arm in zip(option_labels, arm_order):
            row = rows_by_case[cid][arm]
            src_png, src_glb = _resolve_stimulus_paths(row, cid, arm, benchmark_dir)
            if src_png is None or not src_png.exists():
                raise FileNotFoundError(f"Missing rendered PNG for {cid} arm={arm}")

            dest_png = stim_dir / f"{stim_id}_{label}.png"
            shutil.copy2(src_png, dest_png)

            rel_glb: Optional[str] = None
            dest_glb_str: Optional[str] = None
            if src_glb is not None and src_glb.exists():
                dest_glb = stim_dir / f"{stim_id}_{label}.glb"
                shutil.copy2(src_glb, dest_glb)
                rel_glb = f"stimuli/{dest_glb.name}"
                dest_glb_str = str(dest_glb)

            options_map[label] = {
                "arm": arm,
                "arm2_engine": row.get("arm2_engine", ""),
                "source_image_path": str(src_png),
                "blinded_image_path": str(dest_png),
                "rel_image_path": f"stimuli/{dest_png.name}",
                "source_glb_path": str(src_glb) if src_glb else None,
                "blinded_glb_path": dest_glb_str,
                "rel_glb_path": rel_glb,
            }
            sheet_rows.append([ "", stim_id, label, "", "", "", "", "", "" ])

        stimuli_records.append(
            {
                "stimulus_id": stim_id,
                "case_id": cid,
                "category": cmeta.get("category") or rows_by_case[cid][arm_order[0]].get("category", ""),
                "prompt": cmeta.get("prompt") or cid,
                "options": options_map,
            }
        )

    packet_html = _render_packet_html(stimuli_records, option_labels, seed=seed)
    html_path = output_dir / "faculty_rating_packet.html"
    html_path.write_text(packet_html, encoding="utf-8")

    csv_sheet_path = output_dir / "faculty_rating_sheet.csv"
    with open(csv_sheet_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rater_id",
                "stimulus_id",
                "option_label",
                "sign_accuracy_1_5",
                "realism_1_5",
                "demographic_skin_1_5",
                "teaching_utility_1_5",
                "overall_preference",
                "notes",
            ]
        )
        w.writerows(sheet_rows)

    key_payload = {
        "generated_at": datetime.now().isoformat(),
        "seed": seed,
        "arms": list(arms),
        "option_labels": option_labels,
        "stimuli_count": len(stimuli_records),
        "stimuli": stimuli_records,
    }
    key_path = output_dir / "blinding_key.json"
    key_path.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")

    return {
        "stimuli_count": len(stimuli_records),
        "packet_html": str(html_path),
        "rating_sheet_csv": str(csv_sheet_path),
        "blinding_key_json": str(key_path),
        "stimuli_dir": str(stim_dir),
    }


def unblind_ratings_csv(ratings_csv: Path, blinding_key_json: Path, out_csv: Path) -> Path:
    """Decode blinded faculty Likert CSV using blinding_key.json into an analysis-ready CSV."""
    key_data = json.loads(Path(blinding_key_json).read_text(encoding="utf-8"))
    by_stim = {item["stimulus_id"]: item for item in (key_data.get("stimuli") or [])}

    unblinded_rows: List[Dict[str, Any]] = []
    with open(ratings_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = str(row.get("stimulus_id") or "")
            lbl = str(row.get("option_label") or "")
            stim = by_stim.get(sid) or {}
            opts = stim.get("options") or {}
            chosen_arm = (opts.get(lbl) or {}).get("arm", "")

            pref = str(row.get("overall_preference") or "").strip()
            pref_arm = "Tie" if pref.lower() == "tie" else ((opts.get(pref) or {}).get("arm", ""))

            out_row = dict(row)
            out_row["case_id"] = stim.get("case_id", "")
            out_row["category"] = stim.get("category", "")
            out_row["true_arm"] = chosen_arm
            out_row["preferred_arm"] = pref_arm
            unblinded_rows.append(out_row)

    fieldnames = [
        "rater_id",
        "stimulus_id",
        "case_id",
        "category",
        "option_label",
        "true_arm",
        "sign_accuracy_1_5",
        "realism_1_5",
        "demographic_skin_1_5",
        "teaching_utility_1_5",
        "overall_preference",
        "preferred_arm",
        "notes",
    ]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in unblinded_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or unblind Anatomica faculty evaluation packets")
    parser.add_argument("--benchmark-csv", type=Path, default=BASE_DIR / "results" / "benchmark" / "benchmark.csv")
    parser.add_argument("--cases", type=Path, default=BASE_DIR / "config" / "benchmark_cases.json")
    parser.add_argument("--arms", type=str, default="arm1,arm2_v2")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results" / "eval_packets")
    parser.add_argument("--unblind", type=Path, default=None, help="Path to filled faculty rating CSV to unblind")
    parser.add_argument("--key", type=Path, default=BASE_DIR / "results" / "eval_packets" / "blinding_key.json")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "results" / "eval_packets" / "unblinded_ratings.csv")
    args = parser.parse_args()

    if args.unblind is not None:
        out_path = unblind_ratings_csv(args.unblind, args.key, args.out)
        print(f"Wrote unblinded ratings: {out_path}")
        return

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    res = build_eval_packets(
        benchmark_csv=args.benchmark_csv,
        cases_path=args.cases,
        arms=arm_list,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Built {res['stimuli_count']} blinded faculty evaluation cases in {args.output_dir}")
    print(f"  Packet HTML : {res['packet_html']}")
    print(f"  Rating CSV  : {res['rating_sheet_csv']}")
    print(f"  Blinding Key: {res['blinding_key_json']}")


if __name__ == "__main__":
    main()
