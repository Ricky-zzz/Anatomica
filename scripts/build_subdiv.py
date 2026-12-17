"""Precompute sparse Loop subdivision operator (L1) and render UV layout preview.

Reads:
  - assets/flame/flame2023_Open.pkl
  - assets/flame/FLAME_masks.pkl
  - assets/flame/flame_uv.npz

Writes:
  - assets/flame/loop_subdiv_L1.npz
  - results/grids/flame_uv_preview.png

Usage:
    .venv\\Scripts\\python.exe scripts/build_subdiv.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.renderers.flame.model import load_flame_masks, load_flame_model, load_flame_uv
from src.renderers.flame.subdiv import build_loop_subdivision_operator

FLAME_DIR = BASE_DIR / "assets" / "flame"
OUT_SUBDIV_PATH = FLAME_DIR / "loop_subdiv_L1.npz"
OUT_PREVIEW_PATH = BASE_DIR / "results" / "grids" / "flame_uv_preview.png"


def _render_uv_preview(
    faces_hi: np.ndarray,
    vt_hi: np.ndarray,
    ft_hi: np.ndarray,
    masks_hi: Dict[str, np.ndarray],
    out_path: Path,
    size: int = 1024,
) -> None:
    """Render color-coded UV wireframe preview (v flipped so V=1 is top)."""
    img = Image.new("RGB", (size, size), (24, 28, 36))
    draw = ImageDraw.Draw(img)

    # Color priority order so specific regions pop cleanly
    palette: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
        ("lips", (220, 92, 118)),
        ("nose", (236, 178, 108)),
        ("left_eye_region", (110, 210, 225)),
        ("right_eye_region", (110, 210, 225)),
        ("forehead", (130, 175, 240)),
        ("left_eyeball", (245, 245, 250)),
        ("right_eyeball", (245, 245, 250)),
        ("left_ear", (215, 145, 210)),
        ("right_ear", (215, 145, 210)),
        ("face", (210, 168, 138)),
        ("scalp", (130, 104, 88)),
        ("neck", (165, 138, 118)),
    )

    n_verts = int(faces_hi.max()) + 1
    vert_colors = np.tile(np.array([150, 156, 168], dtype=np.int32), (n_verts, 1))
    for key, col in reversed(palette):
        idx = masks_hi.get(key)
        if idx is not None and len(idx) > 0:
            vert_colors[idx] = col

    for fi in range(len(faces_hi)):
        f_tri = faces_hi[fi]
        t_tri = ft_hi[fi]
        pts = [
            (float(vt_hi[t_tri[c], 0]) * (size - 1), (1.0 - float(vt_hi[t_tri[c], 1])) * (size - 1))
            for c in range(3)
        ]
        tri_col = tuple(int(x) for x in vert_colors[f_tri].mean(axis=0))
        outline_col = tuple(max(0, int(c * 0.58)) for c in tri_col)
        draw.polygon(pts, fill=tri_col, outline=outline_col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    flame_path = FLAME_DIR / "flame2023_Open.pkl"
    flame_data = load_flame_model(flame_path)
    masks = load_flame_masks(FLAME_DIR)
    uv_data = load_flame_uv(FLAME_DIR)
    if uv_data is None:
        raise RuntimeError(f"Missing {FLAME_DIR / 'flame_uv.npz'}. Run Blender unwrap_flame.py first.")

    v_template = flame_data["v_template"]
    faces = flame_data["f"]

    op = build_loop_subdivision_operator(
        num_verts=len(v_template),
        faces=faces,
        vt=uv_data["vt"],
        ft=uv_data["ft"],
        masks=masks,
    )

    # Verification assertions
    row_sums = np.asarray(op.S.sum(axis=1)).ravel()
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    assert max_sum_err < 1e-12, f"Row sum drift detected: {max_sum_err}"
    assert not np.isnan(op.S.data).any() and not np.isinf(op.S.data).any()
    assert not np.isnan(op.split_uv).any()
    assert op.split_uv.min() >= 0.0 and op.split_uv.max() <= 1.0

    # Benchmark S @ V over 50 iterations
    timings_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = op.subdivide_vertices(v_template)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(timings_ms))

    op.save_npz(OUT_SUBDIV_PATH)
    _render_uv_preview(op.faces_hi, op.vt_hi, op.ft_hi, op.masks_hi, OUT_PREVIEW_PATH)

    print(
        f"Built Loop L1 operator -> {OUT_SUBDIV_PATH}\n"
        f"  S shape: {op.S.shape}, nnz={op.S.nnz}, max_row_sum_err={max_sum_err:.2e}\n"
        f"  faces_hi: {op.faces_hi.shape}, vt_hi: {op.vt_hi.shape}\n"
        f"  split_export: verts={len(op.split_v_idx)}, faces={len(op.split_faces)}\n"
        f"  S @ V median: {median_ms:.3f} ms (50 runs)\n"
        f"  masks propagated: {len(op.masks_hi)} ({ {k: len(v) for k, v in op.masks_hi.items()} })\n"
        f"  UV preview: {OUT_PREVIEW_PATH}"
    )


if __name__ == "__main__":
    main()
