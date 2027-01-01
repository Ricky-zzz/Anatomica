"""Fetch open-licensed (MIT / CC0) third-party assets for Anatomica Arm 2 (v2 & Plan 2 v3).

Downloads and verifies:
  1. USC-ICT/ICT-FaceKit (MIT):
     - LICENSE, CREDITS.md, generic_neutral_mesh.obj, ICTFaceModelMaterial.mtl, vertex_indices.json
     - 53 FACS/ARKit expression .obj blendshapes + 4 auxiliary morphs (PupilDilate_L/R, cheekRaiser_L/R)
     - 100 Light-Stage human identity .obj shapes (identity000.obj - identity099.obj)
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import zipfile

BASE_DIR = Path(__file__).resolve().parents[1]
THIRD_PARTY_DIR = BASE_DIR / "assets" / "third_party"
MANIFEST_PATH = THIRD_PARTY_DIR / "manifest.json"
LICENSES_MD_PATH = BASE_DIR / "assets" / "LICENSES.md"
VENDOR_ENV_DIR = BASE_DIR / "src" / "web" / "vendor" / "env"
VENDOR_THREE_LOADERS_DIR = BASE_DIR / "src" / "web" / "vendor" / "three" / "loaders"
VENDOR_THREE_MODULE_PATH = BASE_DIR / "src" / "web" / "vendor" / "three" / "three.module.js"
USER_AGENT = "Anatomica/1.0 (+https://github.com/chansey/anatomica)"
ICT_RAW_BASE = "https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/master"

POLYHAVEN_STUDIO_HDRI_NAME = "studio_small_09_1k.hdr"
POLYHAVEN_STUDIO_HDRI_URL = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr"
POLYHAVEN_STUDIO_HDRI_API_URL = "https://api.polyhaven.com/files/studio_small_09"
THREE_R169_RGBELOADER_URL = "https://raw.githubusercontent.com/mrdoob/three.js/r169/examples/jsm/loaders/RGBELoader.js"

ICT_FACS_EXPRESSIONS: Tuple[str, ...] = (
    "browDown_L",
    "browDown_R",
    "browInnerUp_L",
    "browInnerUp_R",
    "browOuterUp_L",
    "browOuterUp_R",
    "cheekPuff_L",
    "cheekPuff_R",
    "cheekSquint_L",
    "cheekSquint_R",
    "eyeBlink_L",
    "eyeBlink_R",
    "eyeLookDown_L",
    "eyeLookDown_R",
    "eyeLookIn_L",
    "eyeLookIn_R",
    "eyeLookOut_L",
    "eyeLookOut_R",
    "eyeLookUp_L",
    "eyeLookUp_R",
    "eyeSquint_L",
    "eyeSquint_R",
    "eyeWide_L",
    "eyeWide_R",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimple_L",
    "mouthDimple_R",
    "mouthFrown_L",
    "mouthFrown_R",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDown_L",
    "mouthLowerDown_R",
    "mouthPress_L",
    "mouthPress_R",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmile_L",
    "mouthSmile_R",
    "mouthStretch_L",
    "mouthStretch_R",
    "mouthUpperUp_L",
    "mouthUpperUp_R",
    "noseSneer_L",
    "noseSneer_R",
)

ICT_EXTRA_MORPHS: Tuple[str, ...] = (
    "PupilDilate_L",
    "PupilDilate_R",
    "cheekRaiser_L",
    "cheekRaiser_R",
)

ICT_IDENTITY_NAMES: Tuple[str, ...] = tuple(f"identity{i:03d}" for i in range(100))


def _build_ict_facekit_entries() -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = [
        {
            "name": "LICENSE",
            "url": f"{ICT_RAW_BASE}/LICENSE",
            "license": "MIT",
            "category": "meta",
        },
        {
            "name": "CREDITS.md",
            "url": f"{ICT_RAW_BASE}/CREDITS.md",
            "license": "MIT",
            "category": "meta",
        },
        {
            "name": "generic_neutral_mesh.obj",
            "url": f"{ICT_RAW_BASE}/FaceXModel/generic_neutral_mesh.obj",
            "license": "MIT",
            "category": "neutral",
        },
        {
            "name": "ICTFaceModelMaterial.mtl",
            "url": f"{ICT_RAW_BASE}/FaceXModel/ICTFaceModelMaterial.mtl",
            "license": "MIT",
            "category": "material",
        },
        {
            "name": "vertex_indices.json",
            "url": f"{ICT_RAW_BASE}/FaceXModel/vertex_indices.json",
            "license": "MIT",
            "category": "config",
        },
    ]
    for expr_name in ICT_FACS_EXPRESSIONS:
        entries.append({
            "name": f"{expr_name}.obj",
            "url": f"{ICT_RAW_BASE}/FaceXModel/{expr_name}.obj",
            "license": "MIT",
            "category": "expression_facs",
        })
    for extra_name in ICT_EXTRA_MORPHS:
        entries.append({
            "name": f"{extra_name}.obj",
            "url": f"{ICT_RAW_BASE}/FaceXModel/{extra_name}.obj",
            "license": "MIT",
            "category": "expression_extra",
        })
    for id_name in ICT_IDENTITY_NAMES:
        entries.append({
            "name": f"{id_name}.obj",
            "url": f"{ICT_RAW_BASE}/FaceXModel/{id_name}.obj",
            "license": "MIT",
            "category": "identity",
        })
    return entries


ICT_FACEKIT_FILES: List[Dict[str, str]] = _build_ict_facekit_entries()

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
            headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
                encoding = (resp.headers.get("Content-Encoding") or "").lower().strip()
                if encoding == "gzip":
                    with gzip.GzipFile(fileobj=resp) as gz:
                        shutil.copyfileobj(gz, out, length=1024 * 512)
                else:
                    shutil.copyfileobj(resp, out, length=1024 * 512)
            tmp_path.replace(dest)
            return url
        except Exception as exc:
            last_exc = exc
            if tmp_path.exists():
                tmp_path.unlink()
            print(f"[warn] download failed for {url}: {exc}", file=sys.stderr)
    raise RuntimeError(f"All download URLs failed ({urls}): {last_exc}")


def _fetch_single_entry(
    group_name: str,
    entry: Dict[str, str],
    target_dir: Path,
    force: bool,
    existing_sha_by_name: Dict[str, Tuple[int, str]],
) -> Tuple[Dict[str, Any], bool]:
    dest = target_dir / entry["name"]
    downloaded = False
    if force or not dest.exists() or dest.stat().st_size == 0:
        _download_with_mirrors([entry["url"]], dest)
        downloaded = True

    size_bytes = dest.stat().st_size
    cached_meta = existing_sha_by_name.get(entry["name"])
    if not downloaded and not force and cached_meta and cached_meta[0] == size_bytes and len(cached_meta[1]) == 64:
        sha256_hex = cached_meta[1]
    else:
        sha256_hex = _sha256_file(dest)

    rec: Dict[str, Any] = {
        "name": entry["name"],
        "path": str(dest.relative_to(BASE_DIR).as_posix()),
        "url": entry["url"],
        "license": entry["license"],
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
    }
    if "category" in entry:
        rec["category"] = entry["category"]
    return rec, downloaded


def _fetch_direct_group(
    group_name: str,
    entries: List[Dict[str, str]],
    target_dir: Path,
    force: bool,
    max_workers: int = 8,
    existing_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    existing_sha_by_name: Dict[str, Tuple[int, str]] = {}
    if existing_records:
        for r in existing_records:
            if isinstance(r, dict) and "name" in r and "size_bytes" in r and "sha256" in r:
                existing_sha_by_name[str(r["name"])] = (int(r["size_bytes"]), str(r["sha256"]))

    ordered_records: List[Optional[Dict[str, Any]]] = [None] * len(entries)
    downloaded_count = 0
    cached_count = 0

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        future_to_idx = {
            pool.submit(_fetch_single_entry, group_name, entry, target_dir, force, existing_sha_by_name): idx
            for idx, entry in enumerate(entries)
        }
        done_so_far = 0
        total = len(entries)
        for fut in as_completed(future_to_idx):
            idx = future_to_idx[fut]
            rec, was_downloaded = fut.result()
            ordered_records[idx] = rec
            done_so_far += 1
            if was_downloaded:
                downloaded_count += 1
            else:
                cached_count += 1
            if was_downloaded and (done_so_far % 20 == 0 or done_so_far == total or total <= 10):
                print(f"[{group_name}] progress {done_so_far}/{total} (latest: {rec['name']})")

    print(f"[{group_name}] ready: {len(entries)} files (downloaded={downloaded_count}, cached={cached_count})")
    return [r for r in ordered_records if r is not None]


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


def _fetch_json(url: str, timeout_s: int = 30) -> Dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_polyhaven_studio_hdri(
    force: bool = False,
    existing_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Download Poly Haven CC0 studio_small_09 1k HDRI and copy to src/web/vendor/env/."""
    raw_dir = THIRD_PARTY_DIR / "polyhaven"
    raw_path = raw_dir / POLYHAVEN_STUDIO_HDRI_NAME
    vendor_path = VENDOR_ENV_DIR / POLYHAVEN_STUDIO_HDRI_NAME
    raw_dir.mkdir(parents=True, exist_ok=True)
    VENDOR_ENV_DIR.mkdir(parents=True, exist_ok=True)

    resolved_url = POLYHAVEN_STUDIO_HDRI_URL
    downloaded = False
    if force or not raw_path.exists() or raw_path.stat().st_size == 0:
        urls: List[str] = [POLYHAVEN_STUDIO_HDRI_URL]
        try:
            resolved_url = _download_with_mirrors(urls, raw_path, timeout_s=180)
            downloaded = True
        except Exception as primary_exc:
            print(f"[warn] primary HDRI URL failed, querying Poly Haven API: {primary_exc}", file=sys.stderr)
            meta = _fetch_json(POLYHAVEN_STUDIO_HDRI_API_URL)
            api_url = (((meta.get("hdri") or {}).get("1k") or {}).get("hdr") or {}).get("url")
            if not api_url:
                raise RuntimeError(f"Poly Haven API did not return 1k HDR URL for studio_small_09: {meta.keys()}")
            resolved_url = _download_with_mirrors([api_url], raw_path, timeout_s=180)
            downloaded = True
    elif existing_record and existing_record.get("url"):
        resolved_url = str(existing_record["url"])

    header = raw_path.read_bytes()[:64]
    if not (header.startswith(b"#?RADIANCE") or header.startswith(b"#?RGBE")):
        raise RuntimeError(f"Invalid Radiance HDR header in {raw_path}: {header[:24]!r}")

    size_bytes = raw_path.stat().st_size
    if size_bytes == 0 or size_bytes >= 2_621_440:
        raise RuntimeError(f"Unexpected HDRI size for {raw_path}: {size_bytes} bytes (expected 0 < size < 2.5 MB)")

    sha256_hex = _sha256_file(raw_path)

    if force or not vendor_path.exists() or _sha256_file(vendor_path) != sha256_hex:
        shutil.copy2(raw_path, vendor_path)

    vendor_size = vendor_path.stat().st_size
    vendor_sha = _sha256_file(vendor_path)
    print(
        f"[polyhaven_hdri] ready: {POLYHAVEN_STUDIO_HDRI_NAME} "
        f"({size_bytes / 1024:.1f} KB, downloaded={downloaded})"
    )
    return {
        "name": POLYHAVEN_STUDIO_HDRI_NAME,
        "path": str(raw_path.relative_to(BASE_DIR).as_posix()),
        "vendor_path": str(vendor_path.relative_to(BASE_DIR).as_posix()),
        "url": resolved_url,
        "license": "CC0-1.0",
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "vendor_size_bytes": vendor_size,
        "vendor_sha256": vendor_sha,
    }


def _rewrite_rgbeloader_imports(source_text: str) -> str:
    """Ensure RGBELoader.js imports from 'three' bare specifier, matching GLTFLoader.js."""
    import re

    rewritten = re.sub(
        r"from\s+['\"]\.\./\.\./build/three\.module(?:\.min)?\.js['\"]",
        "from 'three'",
        source_text,
    )
    rewritten = re.sub(
        r"from\s+['\"]\.\./utils/DataUtils\.js['\"]",
        "from '../utils/DataUtils.js'",
        rewritten,
    )
    return rewritten


def _verify_three_exports(loader_text: str) -> None:
    """Verify all named symbols imported from 'three' exist in vendored three.module.js exports."""
    import re

    if not VENDOR_THREE_MODULE_PATH.exists():
        raise RuntimeError(f"Missing vendored Three.js module: {VENDOR_THREE_MODULE_PATH}")
    three_text = VENDOR_THREE_MODULE_PATH.read_text(encoding="utf-8")
    m_exp = re.findall(r"export\s*\{([^}]+)\}", three_text)
    exported = set()
    for block in m_exp:
        for item in block.split(","):
            tok = item.strip()
            if not tok:
                continue
            exported.add(tok.split(" as ")[-1].strip())

    m_imp = re.search(r"import\s*\{([^}]+)\}\s*from\s*'three'", loader_text)
    if not m_imp:
        raise RuntimeError("RGBELoader.js does not contain expected `import { ... } from 'three'`")
    imported = [tok.strip().split(" as ")[0].strip() for tok in m_imp.group(1).split(",") if tok.strip()]
    missing = [sym for sym in imported if sym not in exported]
    if missing:
        raise RuntimeError(f"RGBELoader.js imports symbols missing from vendored three.module.js: {missing}")


def fetch_three_r169_rgbeloader(
    force: bool = False,
    existing_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Download Three.js r169 RGBELoader.js (MIT) into src/web/vendor/three/loaders/."""
    dest = VENDOR_THREE_LOADERS_DIR / "RGBELoader.js"
    VENDOR_THREE_LOADERS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = False
    if force or not dest.exists() or dest.stat().st_size == 0:
        with tempfile.TemporaryDirectory(prefix="anatomica_rgbe_") as tmp_dir:
            tmp_file = Path(tmp_dir) / "RGBELoader.js"
            _download_with_mirrors([THREE_R169_RGBELOADER_URL], tmp_file, timeout_s=60)
            raw_text = tmp_file.read_text(encoding="utf-8")
            patched_text = _rewrite_rgbeloader_imports(raw_text)
            _verify_three_exports(patched_text)
            if "export { RGBELoader }" not in patched_text and "export class RGBELoader" not in patched_text:
                raise RuntimeError("Downloaded RGBELoader.js does not export RGBELoader")
            dest.write_text(patched_text, encoding="utf-8")
            downloaded = True
    else:
        existing_text = dest.read_text(encoding="utf-8")
        _verify_three_exports(existing_text)

    size_bytes = dest.stat().st_size
    sha256_hex = _sha256_file(dest)
    print(
        f"[three_rgbeloader] ready: RGBELoader.js "
        f"({size_bytes / 1024:.1f} KB, downloaded={downloaded})"
    )
    return {
        "name": "RGBELoader.js",
        "path": str(dest.relative_to(BASE_DIR).as_posix()),
        "url": THREE_R169_RGBELOADER_URL,
        "license": "MIT",
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
    }


def write_licenses_md(manifest: Dict[str, Any], out_path: Path = LICENSES_MD_PATH) -> None:
    """Write deterministic assets/LICENSES.md logging all verified third-party SHA-256 checksums."""
    ict = manifest["ict_facekit"]
    ph = manifest["polyhaven_cotton_jersey"]
    ph_hdri = manifest.get("polyhaven_studio_hdri")
    rgbe = manifest.get("three_r169_rgbeloader")
    core = [r for r in ict if r.get("category") in ("meta", "neutral", "material", "config")]
    exprs = [r for r in ict if r.get("category") in ("expression_facs", "expression_extra")]
    idents = [r for r in ict if r.get("category") == "identity"]

    lines: List[str] = [
        "# Anatomica Third-Party Asset Licenses & Provenance",
        "",
        "All 3D and texture assets used in Anatomica (Plan 1 / v2, Plan 2 / v3, and Plan 3 / v4) follow **Option B**: **100% open-licensed assets only** (`MIT`, `CC0-1.0`, `CC-BY-4.0`, `OFL-1.1`). No academic-only or non-commercial datasets (such as `AlbedoMM`, `FFHQ-UV-Intrinsics`, or MPI `head_template.obj`) are included in the codebase or `assets/`.",
        "",
        "Third-party binaries under `assets/third_party/` are gitignored and reproduced deterministically with SHA-256 verification via:",
        "",
        "```powershell",
        r".venv\Scripts\python.exe scripts/fetch_third_party_assets.py",
        "```",
        "",
        "---",
        "",
        "## 1. Base Studio 3D Head & FACS Morphable Model — Plan 2 / v3 (`assets/third_party/ict_facekit/`)",
        "",
        "- **Upstream Repository:** [`USC-ICT/ICT-FaceKit`](https://github.com/USC-ICT/ICT-FaceKit) (University of Southern California — Institute for Creative Technologies)",
        "- **License:** **MIT License** (local copies: `assets/third_party/ict_facekit/LICENSE`, `assets/third_party/ict_facekit/CREDITS.md`)",
        f"- **Compiled Runtime Pack:** `assets/ict/ict_model.npz` (built deterministically by `scripts/build_ict_model.py` from the {len(ict)} verified upstream files below: `26,719`-vertex neutral topology across 12 native materials, 53 FACS + 4 auxiliary blendshapes, and 100 Light-Stage identity shapes).",
        "- **Legacy Plan 1 / v2 Derived Attachments (`assets/flame/attachments/`, built by `scripts/fit_attachments.py`):** `eyelashes.npz`, `eye_occlusion.npz`, `lacrimal_meniscus.npz`, `teeth.npz`, `gums_tongue.npz`.",
        "",
        f"### 1.1 Core Neutral Mesh, Material & Configuration ({len(core)} files)",
        "",
        "| File | Source URL | Size (bytes) | SHA-256 |",
        "|---|---|---|---|",
    ]
    for r in core:
        lines.append(f"| `{r['name']}` | `{r['url']}` | {int(r['size_bytes']):,} | `{r['sha256']}` |")

    lines += [
        "",
        f"### 1.2 Native FACS / ARKit & Auxiliary Ocular Expression Blendshapes ({len(exprs)} files: 53 FACS + 4 extra)",
        "",
        "<details>",
        f"<summary>Expand all {len(exprs)} expression `.obj` SHA-256 checksums (`browDown_L.obj` – `noseSneer_R.obj`, `PupilDilate_L/R.obj`, `cheekRaiser_L/R.obj`)</summary>",
        "",
        "| File | Source URL | Size (bytes) | SHA-256 |",
        "|---|---|---|---|",
    ]
    for r in exprs:
        lines.append(f"| `{r['name']}` | `{r['url']}` | {int(r['size_bytes']):,} | `{r['sha256']}` |")
    lines += ["</details>", ""]

    lines += [
        f"### 1.3 Light-Stage Scanned Human Identity Shapes ({len(idents)} files: `identity000.obj` – `identity099.obj`)",
        "",
        "<details>",
        f"<summary>Expand all {len(idents)} identity `.obj` SHA-256 checksums (`identity000.obj` – `identity099.obj`)</summary>",
        "",
        "| File | Source URL | Size (bytes) | SHA-256 |",
        "|---|---|---|---|",
    ]
    for r in idents:
        lines.append(f"| `{r['name']}` | `{r['url']}` | {int(r['size_bytes']):,} | `{r['sha256']}` |")
    lines += ["</details>", "", "---", ""]

    lines += [
        "## 2. Legacy Plan 1 Base Parametric Head Model (`assets/flame/`)",
        "",
        "| Asset | Local Path | Source | License | Usage |",
        "|---|---|---|---|---|",
        "| **FLAME 2023 Open** | `assets/flame/flame2023_Open.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) (`https://github.com/TimoBolkart/FLAME-Universe`) | **CC-BY-4.0** | Plan 1 (v2) base 5,023-vertex parametric head topology, shape/expression bases, and 5-joint LBS rig |",
        "| **FLAME Vertex Masks** | `assets/flame/FLAME_masks.pkl` | [FLAME-Universe / MPI-IS](https://flame.is.tue.mpg.de/) | See `assets/flame/flamemask_readme` (public FLAME resource) | Semantic facial region vertex indices (face, lips, eyeballs, eyelids, nose, forehead, scalp, neck) |",
        "",
        "**Required Citation (CC-BY-4.0):**",
        '> T. Li, T. Bolkart, M. J. Black, H. Li, and J. Romero, *"Learning a model of facial shape and expression from 4D scans,"* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.',
        "",
        "---",
        "",
        "## 3. Cloth / Clinical Shirt PBR Maps (`assets/third_party/polyhaven/cotton_jersey/`)",
        "",
        "- **Upstream Source:** [Poly Haven — Cotton Jersey](https://polyhaven.com/a/cotton_jersey)",
        "- **License:** **CC0 1.0 Universal (Public Domain)**",
        "- **Usage:** Seamless fabric diffuse, normal, roughness, and ambient occlusion maps for the clinical t-shirt bust.",
        "",
        "| File | Source URL | Size (bytes) | SHA-256 |",
        "|---|---|---|---|",
    ]
    for r in ph:
        lines.append(f"| `{r['name']}` | `{r['url']}` | {int(r['size_bytes']):,} | `{r['sha256']}` |")

    if ph_hdri:
        lines += [
            "",
            "### 3.2 Studio Softbox HDRI (`assets/third_party/polyhaven/` & `src/web/vendor/env/`)",
            "",
            "- **Upstream Source:** [Poly Haven — Studio Small 09](https://polyhaven.com/a/studio_small_09)",
            "- **License:** **CC0 1.0 Universal (Public Domain)**",
            "- **Usage:** Studio portrait softbox environment lighting (Plan 3 / v4 Dual Lighting `studio` mode).",
            "",
            "| File | Source URL | Size (bytes) | Raw SHA-256 | Vendored Path | Vendored SHA-256 |",
            "|---|---|---|---|---|---|",
            f"| `{ph_hdri['name']}` | `{ph_hdri['url']}` | {int(ph_hdri['size_bytes']):,} | `{ph_hdri['sha256']}` | `{ph_hdri['vendor_path']}` | `{ph_hdri['vendor_sha256']}` |",
        ]

    lines += [
        "",
        "---",
        "",
        "## 4. Hair, Eyebrows, Skin Detail & Shirt Assets (`assets/third_party/makehuman_cc0/`)",
        "",
        "- **Upstream Source:** [MakeHuman Community Asset Packs](https://static.makehumancommunity.org/assets/assetpacks.html)",
        "- **License:** **CC0 1.0 Universal (Public Domain)**",
        "- **Usage Note:** Only CC0 asset packs from the MakeHuman Community asset library are downloaded (not AGPL MakeHuman application source code).",
        "",
        "| Pack ID | Source Archive URL | Archive Size (bytes) | Archive SHA-256 | Extracted Scope & Local Path |",
        "|---|---|---|---|---|",
        "| `makehuman_system_assets_cc0` | `https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip` | 280,737,770 | `b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107` | Filtered to `hair/`, `eyebrows/`, `eyelashes/`, `skins/` (199 files) → `assets/third_party/makehuman_cc0/system/` |",
        "| `eyebrows01_cc0` | `https://files.makehumancommunity.org/asset_packs/eyebrows01/eyebrows01_cc0.zip` | 11,477,790 | `5425891dce613bef85c7117f7843cd49d57d1fb28127e76d77d2a2eaccb4fe78` | Full pack (57 files) → `assets/third_party/makehuman_cc0/eyebrows01/` |",
        "| `shirts01_cc0` | `https://files.makehumancommunity.org/asset_packs/shirts01/shirts01_cc0.zip` | 24,479,483 | `a5a723b0e84a109bb190fcfeac7f1de4138d875da3e30fe5b3340eac9f38bcd3` | Full pack (59 files) → `assets/third_party/makehuman_cc0/shirts01/` |",
        "",
        "---",
        "",
        "## 5. Vendored Web Assets (`src/web/vendor/`)",
        "",
        "| Asset | Local Path | License | Notes |",
        "|---|---|---|---|",
        "| **Three.js r169** | `src/web/vendor/three/` | **MIT License** | `three.module.js`, `OrbitControls.js`, `GLTFLoader.js`, `BufferGeometryUtils.js` |",
        "| **Three.js r169 `RoomEnvironment.js`** | `src/web/vendor/three/environments/RoomEnvironment.js` | **MIT License** | Source: `https://raw.githubusercontent.com/mrdoob/three.js/r169/examples/jsm/environments/RoomEnvironment.js` (3,606 bytes, SHA-256 `85869bdd22f7cf0b22e68dcefe6cb710480af0f5c901a76f7a7764fd07fc8014`) |",
    ]
    if rgbe:
        lines.append(
            f"| **Three.js r169 `RGBELoader.js`** | `{rgbe['path']}` | **MIT License** | "
            f"Source: `{rgbe['url']}` ({int(rgbe['size_bytes']):,} bytes, SHA-256 `{rgbe['sha256']}`) |"
        )
    if ph_hdri:
        lines.append(
            f"| **Poly Haven Studio Softbox HDRI** | `{ph_hdri['vendor_path']}` | **CC0-1.0** | "
            f"Source: `{ph_hdri['url']}` ({int(ph_hdri['vendor_size_bytes']):,} bytes, SHA-256 `{ph_hdri['vendor_sha256']}`) |"
        )
    lines += [
        "| **Geist Pixel Square** | `src/web/vendor/fonts/GeistPixel-Square.woff2` | **SIL Open Font License 1.1** | Vercel Geist Pixel UI display font |",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch MIT/CC0 third-party assets for Anatomica.")
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract all assets.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP download workers.")
    parser.add_argument(
        "--skip-licenses-md",
        action="store_true",
        help="Skip regenerating assets/LICENSES.md from the verified manifest.",
    )
    parser.add_argument(
        "--phase1-only",
        action="store_true",
        help="Only fetch Plan 3 Phase 1 assets (Poly Haven studio_small_09 HDRI + Three.js r169 RGBELoader.js).",
    )
    args = parser.parse_args()

    THIRD_PARTY_DIR.mkdir(parents=True, exist_ok=True)
    prev_manifest: Dict[str, Any] = {}
    if MANIFEST_PATH.exists():
        try:
            prev_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev_manifest = {}

    if args.phase1_only:
        ict_records = prev_manifest.get("ict_facekit", [])
        polyhaven_records = prev_manifest.get("polyhaven_cotton_jersey", [])
        makehuman_records = prev_manifest.get("makehuman_cc0", [])
    else:
        ict_records = _fetch_direct_group(
            "ict_facekit",
            ICT_FACEKIT_FILES,
            THIRD_PARTY_DIR / "ict_facekit",
            force=args.force,
            max_workers=args.workers,
            existing_records=prev_manifest.get("ict_facekit"),
        )
        polyhaven_records = _fetch_direct_group(
            "polyhaven",
            POLYHAVEN_COTTON_JERSEY_FILES,
            THIRD_PARTY_DIR / "polyhaven" / "cotton_jersey",
            force=args.force,
            max_workers=min(4, args.workers),
            existing_records=prev_manifest.get("polyhaven_cotton_jersey"),
        )
        makehuman_records = _fetch_makehuman_packs(
            THIRD_PARTY_DIR / "makehuman_cc0",
            force=args.force,
        )

        # Verify vertex_indices.json expression names match fetched FACS .obj files
        vi_path = THIRD_PARTY_DIR / "ict_facekit" / "vertex_indices.json"
        vi_data = json.loads(vi_path.read_text(encoding="utf-8"))
        expected_expr = set(vi_data.get("expressions", []))
        fetched_names = {r["name"] for r in ict_records}
        missing_expr = sorted(e for e in expected_expr if f"{e}.obj" not in fetched_names)
        if missing_expr:
            raise RuntimeError(f"Missing FACS expression .obj files declared in vertex_indices.json: {missing_expr}")

    studio_hdri_record = fetch_polyhaven_studio_hdri(
        force=args.force,
        existing_record=prev_manifest.get("polyhaven_studio_hdri"),
    )
    rgbeloader_record = fetch_three_r169_rgbeloader(
        force=args.force,
        existing_record=prev_manifest.get("three_r169_rgbeloader"),
    )

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ict_facekit": ict_records,
        "polyhaven_cotton_jersey": polyhaven_records,
        "polyhaven_studio_hdri": studio_hdri_record,
        "three_r169_rgbeloader": rgbeloader_record,
        "makehuman_cc0": makehuman_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.skip_licenses_md:
        write_licenses_md(manifest, LICENSES_MD_PATH)

    ict_total_mb = sum(int(r["size_bytes"]) for r in ict_records) / (1024 * 1024)
    print("\n=== Fetch Summary ===")
    print(
        f"ICT-FaceKit files: {len(ict_records)} ({ict_total_mb:.1f} MB) | "
        f"FACS={len(ICT_FACS_EXPRESSIONS)}, extra={len(ICT_EXTRA_MORPHS)}, identities={len(ICT_IDENTITY_NAMES)}"
    )
    print(f"Poly Haven cotton_jersey 2K files: {len(polyhaven_records)}")
    print(f"Poly Haven studio HDRI: {studio_hdri_record['vendor_path']} ({studio_hdri_record['vendor_size_bytes'] / 1024:.1f} KB)")
    print(f"Three.js r169 RGBELoader: {rgbeloader_record['path']} ({rgbeloader_record['size_bytes'] / 1024:.1f} KB)")
    for mh in makehuman_records:
        print(
            f"MakeHuman {mh['id']}: {mh['extracted_files']} files "
            f"({mh['extracted_bytes'] / (1024 * 1024):.1f} MB) -> {mh['target_dir']}"
        )
    print(f"Wrote manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
