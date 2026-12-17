"""Fetch open-licensed (MIT / CC0) third-party assets for Anatomica Arm 2 v2.

Downloads and verifies:
  1. USC-ICT/ICT-FaceKit (MIT): generic_neutral_mesh.obj, material, vertex_indices.json, LICENSE
  2. Poly Haven cotton_jersey 2K PNG PBR maps (CC0)
  3. MakeHuman Community CC0 asset packs (system hair/eyebrows/eyelashes/skins, eyebrows01, shirts01)

Writes assets/third_party/manifest.json with SHA-256 checksums, sizes, and source URLs.
Binaries live under assets/third_party/ (gitignored) so the workspace stays lightweight.

Usage:
    .venv\\Scripts\\python.exe scripts/fetch_third_party_assets.py
    .venv\\Scripts\\python.exe scripts/fetch_third_party_assets.py --force
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.request
import zipfile

BASE_DIR = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = BASE_DIR / "assets" / "third_party"
MANIFEST_PATH = THIRD_PARTY_DIR / "manifest.json"
USER_AGENT = "Anatomica/1.0 (+https://github.com/chansey/anatomica)"

ICT_FACEKIT_FILES: List[Dict[str, str]] = [
    {
        "name": "LICENSE",
        "url": "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/LICENSE",
        "license": "MIT",
    },
    {
        "name": "generic_neutral_mesh.obj",
        "url": "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/generic_neutral_mesh.obj",
        "license": "MIT",
    },
    {
        "name": "ICTFaceModelMaterial.mtl",
        "url": "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/ICTFaceModelMaterial.mtl",
        "license": "MIT",
    },
    {
        "name": "vertex_indices.json",
        "url": "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master/FaceXModel/vertex_indices.json",
        "license": "MIT",
    },
]

POLYHAVEN_COTTON_JERSEY_FILES: List[Dict[str, str]] = [
    {
        "name": "cotton_jersey_diff_2k.png",
        "url": "https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_diff_2k.png",
        "license": "CC0-1.0",
    },
    {
        "name": "cotton_jersey_nor_gl_2k.png",
        "url": "https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_nor_gl_2k.png",
        "license": "CC0-1.0",
    },
    {
        "name": "cotton_jersey_rough_2k.png",
        "url": "https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_rough_2k.png",
        "license": "CC0-1.0",
    },
    {
        "name": "cotton_jersey_ao_2k.png",
        "url": "https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/cotton_jersey/cotton_jersey_ao_2k.png",
        "license": "CC0-1.0",
    },
]

MAKEHUMAN_PACKS: List[Dict[str, Any]] = [
    {
        "id": "makehuman_system_assets_cc0",
        "urls": [
            "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
            "https://files2.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip",
        ],
        "license": "CC0-1.0",
        "target_subdir": "system",
        "filter_categories": ("hair", "eyebrows", "eyelashes", "skins"),
    },
    {
        "id": "eyebrows01_cc0",
        "urls": [
            "https://files.makehumancommunity.org/asset_packs/eyebrows01/eyebrows01_cc0.zip",
            "https://files2.makehumancommunity.org/asset_packs/eyebrows01/eyebrows01_cc0.zip",
        ],
        "license": "CC0-1.0",
        "target_subdir": "eyebrows01",
        "filter_categories": None,
    },
    {
        "id": "shirts01_cc0",
        "urls": [
            "https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip",
            "https://files2.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip",
        ],
        "license": "CC0-1.0",
        "target_subdir": "shirts01",
        "filter_categories": None,
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_mirrors(urls: Sequence[str], dest: Path, timeout_s: int = 180) -> str:
    """Download from the first working URL into dest atomically; return resolved URL."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Optional[Exception] = None
    for url in urls:
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 512)
            tmp_path.replace(dest)
            return url
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"[warn] download failed for {url}: {exc}", file=sys.stderr)
    raise RuntimeError(f"All download URLs failed ({urls}): {last_exc}")


def _fetch_direct_group(
    group_name: str,
    entries: List[Dict[str, str]],
    target_dir: Path,
    force: bool,
) -> List[Dict[str, Any]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for entry in entries:
        dest = target_dir / entry["name"]
        if force or not dest.exists() or dest.stat().st_size == 0:
            print(f"[{group_name}] downloading {entry['name']} ...")
            _download_with_mirrors([entry["url"]], dest)
        else:
            print(f"[{group_name}] cached {entry['name']}")
        records.append({
            "name": entry["name"],
            "path": str(dest.relative_to(BASE_DIR).as_posix()),
            "url": entry["url"],
            "license": entry["license"],
            "size_bytes": dest.stat().st_size,
            "sha256": _sha256_file(dest),
        })
    return records


def _matches_category(rel_parts: Sequence[str], categories: Optional[Sequence[str]]) -> bool:
    if not categories:
        return True
    lowered = [p.lower() for p in rel_parts]
    cat_set = {c.lower() for c in categories}
    return any(part in cat_set for part in lowered[:-1]) or (bool(lowered) and lowered[0] in cat_set)


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    filter_categories: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Safely extract zip contents with zip-slip protection and optional category filtering."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted_files = 0
    total_bytes = 0
    matched_top_dirs = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            parts = [p for p in raw_name.split("/") if p and p != "."]
            if not parts or any(p == ".." for p in parts):
                raise RuntimeError(f"Unsafe zip entry path blocked: {info.filename}")
            if not _matches_category(parts, filter_categories):
                continue

            out_path = (dest_root / Path(*parts)).resolve()
            if out_path != dest_root and dest_root not in out_path.parents:
                raise RuntimeError(f"Zip-slip target outside destination blocked: {out_path}")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 256)
            extracted_files += 1
            total_bytes += info.file_size
            matched_top_dirs.add(parts[0])

    return {
        "extracted_files": extracted_files,
        "extracted_bytes": total_bytes,
        "top_dirs": sorted(matched_top_dirs),
    }


def _fetch_makehuman_packs(
    mh_root: Path,
    force: bool,
) -> List[Dict[str, Any]]:
    mh_root.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    marker_path = mh_root / ".packs_state.json"
    existing_state: Dict[str, Any] = {}
    if marker_path.exists():
        try:
            existing_state = json.loads(marker_path.read_text(encoding="utf-8"))
        except Exception:
            existing_state = {}

    for pack in MAKEHUMAN_PACKS:
        pack_id = pack["id"]
        target_dir = mh_root / pack["target_subdir"]
        cached = existing_state.get(pack_id)
        if not force and cached and target_dir.exists() and any(target_dir.rglob("*")):
            print(f"[makehuman] cached {pack_id} ({cached.get('extracted_files', '?')} files)")
            records.append(cached)
            continue

        if target_dir.exists():
            shutil.rmtree(target_dir)

        with tempfile.TemporaryDirectory(prefix=f"anatomica_{pack_id}_") as tmp_dir:
            zip_path = Path(tmp_dir) / f"{pack_id}.zip"
            print(f"[makehuman] downloading {pack_id} ...")
            resolved_url = _download_with_mirrors(pack["urls"], zip_path, timeout_s=300)
            zip_size = zip_path.stat().st_size
            zip_sha256 = _sha256_file(zip_path)
            print(f"[makehuman] extracting {pack_id} ...")
            extract_stats = _safe_extract_zip(
                zip_path,
                target_dir,
                filter_categories=pack["filter_categories"],
            )
            if extract_stats["extracted_files"] == 0:
                raise RuntimeError(
                    f"Extraction yielded 0 files for {pack_id} "
                    f"(filter={pack['filter_categories']})."
                )

        rec = {
            "id": pack_id,
            "url": resolved_url,
            "license": pack["license"],
            "target_dir": str(target_dir.relative_to(BASE_DIR).as_posix()),
            "filter_categories": list(pack["filter_categories"]) if pack["filter_categories"] else None,
            "zip_size_bytes": zip_size,
            "zip_sha256": zip_sha256,
            **extract_stats,
        }
        existing_state[pack_id] = rec
        marker_path.write_text(json.dumps(existing_state, indent=2), encoding="utf-8")
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch MIT/CC0 third-party assets for Anatomica v2.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract all assets.")
    args = parser.parse_args()

    THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)
    ict_records = _fetch_direct_group(
        "ict_facekit",
        ICT_FACEKIT_FILES,
        THIRD_PARTY_DIR / "ict_facekit",
        force=args.force,
    )
    polyhaven_records = _fetch_direct_group(
        "polyhaven",
        POLYHAVEN_COTTON_JERSEY_FILES,
        THIRD_PARTY_DIR / "polyhaven" / "cotton_jersey",
        force=args.force,
    )
    makehuman_records = _fetch_makehuman_packs(
        THIRD_PARTY_DIR / "makehuman_cc0",
        force=args.force,
    )

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ict_facekit": ict_records,
        "polyhaven_cotton_jersey": polyhaven_records,
        "makehuman_cc0": makehuman_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Quick summary
    vi_path = THIRD_PARTY_DIR / "ict_facekit" / "vertex_indices.json"
    vi_data = json.loads(vi_path.read_text(encoding="utf-8"))
    print("\n=== Fetch Summary ===")
    print(f"ICT-FaceKit files: {len(ict_records)} | vertex_indices keys: {list(vi_data.keys())}")
    print(f"Poly Haven cotton_jersey 2K files: {len(polyhaven_records)}")
    for mh in makehuman_records:
        print(
            f"MakeHuman {mh['id']}: {mh['extracted_files']} files "
            f"({mh['extracted_bytes'] / (1024 * 1024):.1f} MB) -> {mh['target_dir']}"
        )
    print(f"Wrote manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
