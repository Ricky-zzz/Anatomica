"""Generate seamless tileable CC0 512x512 procedural micro-detail normal maps for Plan 3 / v4 Phase 3.

Outputs:
  - src/web/vendor/textures/skin_micro_pores_normal.png (512x512 RGB, < 220 KB)
  - src/web/vendor/textures/lip_micro_lines_normal.png  (512x512 RGB, < 200 KB)

Both maps are authored purely procedurally in NumPy + Pillow with strictly periodic
toroidal coordinates so opposite edges wrap with zero visible seam.

Usage:
    .venv\\Scripts\\python.exe scripts/build_v4_micro_details.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "src" / "web" / "vendor" / "textures"
SIZE = 512


def _periodic_gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable periodic Gaussian blur via FFT so tile borders remain exact."""
    h, w = arr.shape
    fy = np.fft.fftfreq(h).astype(np.float32)
    fx = np.fft.fftfreq(w).astype(np.float32)
    ky = np.exp(-2.0 * (np.pi * sigma * fy) ** 2)[:, None]
    kx = np.exp(-2.0 * (np.pi * sigma * fx) ** 2)[None, :]
    spec = np.fft.rfft2(arr.astype(np.float32))
    kx_r = np.exp(-2.0 * (np.pi * sigma * np.fft.rfftfreq(w).astype(np.float32)) ** 2)[None, :]
    return np.fft.irfft2(spec * ky * kx_r, s=(h, w)).astype(np.float32)


def _toroidal_worley(size: int, n_cells: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly periodic 2D Worley/Voronoi (F1, F2) normalized to cell spacing."""
    rng = np.random.default_rng(seed)
    jitter_x = rng.uniform(0.16, 0.84, size=(n_cells, n_cells)).astype(np.float32)
    jitter_y = rng.uniform(0.16, 0.84, size=(n_cells, n_cells)).astype(np.float32)

    coords = (np.arange(size, dtype=np.float32) + 0.5) / float(size) * float(n_cells)
    gx, gy = np.meshgrid(coords, coords)
    ci = np.floor(gx).astype(np.int32) % n_cells
    cj = np.floor(gy).astype(np.int32) % n_cells

    f1 = np.full((size, size), 1e9, dtype=np.float32)
    f2 = np.full((size, size), 1e9, dtype=np.float32)

    for dj in (-1, 0, 1):
        nj = (cj + dj) % n_cells
        for di in (-1, 0, 1):
            ni = (ci + di) % n_cells
            # Feature point position in cell-space relative to current cell corner
            px = (np.floor(gx) + di) + jitter_x[nj, ni]
            py = (np.floor(gy) + dj) + jitter_y[nj, ni]
            d2 = (gx - px) ** 2 + (gy - py) ** 2
            closer = d2 < f1
            f2 = np.where(closer, f1, np.minimum(f2, d2))
            f1 = np.where(closer, d2, f1)

    return np.sqrt(f1).astype(np.float32), np.sqrt(f2).astype(np.float32)


def _periodic_height_to_normal_u8(height: np.ndarray, strength: float) -> np.ndarray:
    """Convert periodic heightfield into OpenGL tangent-space RGB uint8 normal map."""
    h = height.astype(np.float32)
    gx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1))
    # OpenGL +Y points up while image row increases downward
    gy = 0.5 * (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0))
    nx = -gx * float(strength)
    ny = -gy * float(strength)
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    rgb = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)
    u8 = np.clip(np.round((rgb * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return u8


def _periodic_fbm_harmonics(size: int, seed: int, terms: int = 16, max_freq: int = 10) -> np.ndarray:
    """Smooth isotropic periodic value noise from integer-frequency sinusoids."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)
    xx, yy = np.meshgrid(t, t)
    acc = np.zeros((size, size), dtype=np.float32)
    for _ in range(terms):
        kx = int(rng.integers(-max_freq, max_freq + 1))
        ky = int(rng.integers(-max_freq, max_freq + 1))
        if kx == 0 and ky == 0:
            kx = 1
        amp = 1.0 / max(np.hypot(kx, ky), 1.0) ** 0.85
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        acc += amp * np.sin(kx * xx + ky * yy + phase)
    std = float(acc.std())
    return (acc / max(std, 1e-6)).astype(np.float32)


def build_skin_micro_pores_normal(size: int = SIZE) -> np.ndarray:
    """Multi-octave cellular pore basins + crisscrossing skin micro-sulci + fine grain."""
    # Primary & secondary Worley pore lattices
    f1_a, f2_a = _toroidal_worley(size, n_cells=28, seed=1031)
    f1_b, f2_b = _toroidal_worley(size, n_cells=52, seed=2087)

    # Organic pore basin profiles (crisp shallow circular dimples, never harsh craters)
    pores_primary = np.exp(-((f1_a / 0.145) ** 2))
    pores_secondary = np.exp(-((f1_b / 0.165) ** 2))

    # Subtle crisscrossing epidermal micro-lines along Voronoi cell boundaries (F2 - F1)
    sulci_a = np.exp(-(((f2_a - f1_a) / 0.048) ** 2))
    sulci_b = np.exp(-(((f2_b - f1_b) / 0.055) ** 2))

    # Low-frequency variation so pore depth feels naturally uneven across skin patches
    macro = 0.72 + 0.28 * np.clip(_periodic_fbm_harmonics(size, seed=3109, terms=14, max_freq=6) * 0.4 + 0.5, 0.0, 1.0)
    grain = _periodic_fbm_harmonics(size, seed=4409, terms=20, max_freq=22) * 0.032

    height = (
        -0.56 * pores_primary * macro
        - 0.28 * pores_secondary * (0.65 + 0.35 * macro)
        - 0.19 * sulci_a
        - 0.10 * sulci_b
        + grain
    )
    # Anti-alias cleanly before normal extraction for crisp WebGL2 mipmaps and compact PNG size
    height = _periodic_gaussian_blur(height, sigma=1.18)
    return _periodic_height_to_normal_u8(height, strength=3.8)


def build_lip_micro_lines_normal(size: int = SIZE) -> np.ndarray:
    """Anisotropic vertical vermilion lip furrows + interlocking secondary striae + pebble."""
    t = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False, dtype=np.float32)
    xx, yy = np.meshgrid(t, t)

    # Organic periodic horizontal warp so vertical furrows curve subtly and fork naturally
    warp1 = (
        0.16 * np.sin(2.0 * yy + 0.4)
        + 0.09 * np.sin(4.0 * yy - 1.1 + 0.5 * np.cos(1.0 * xx))
        + 0.05 * np.sin(7.0 * yy + 2.0 * xx + 0.8)
    )
    warp2 = (
        0.12 * np.sin(3.0 * yy + 1.3 + 0.4 * np.sin(2.0 * xx))
        + 0.06 * np.cos(6.0 * yy - 0.6)
    )

    # Primary deep vertical lip creases (~22 across tile) with pillowy rounded ridges between them
    p_wave = 0.5 + 0.5 * np.sin(22.0 * xx + warp1 * 3.8)
    primary_furrow = np.power(np.clip(1.0 - p_wave, 0.0, 1.0), 2.3)

    # Interlocking secondary vertical furrows (~46 across tile), broken gently along V
    s_break = 0.62 + 0.38 * np.sin(3.0 * yy + 1.6 * np.cos(4.0 * xx))
    s_wave = 0.5 + 0.5 * np.sin(46.0 * xx + warp2 * 4.5 + 1.2)
    secondary_furrow = np.power(np.clip(1.0 - s_wave, 0.0, 1.0), 2.1) * s_break

    # Subtle fine oblique cross-cracks & soft micro-pebble vermilion cushions
    f1_p, _ = _toroidal_worley(size, n_cells=34, seed=7001)
    pebble = np.exp(-((f1_p / 0.24) ** 2)) * 0.14
    cross_lines = np.power(np.clip(1.0 - (0.5 + 0.5 * np.sin(10.0 * yy + 3.0 * xx + 0.5 * np.sin(6.0 * xx))), 0.0, 1.0), 3.6) * 0.16

    # Gentle spatial amplitude modulation so creases vary organically across the tile
    amp_mod = 0.78 + 0.22 * np.sin(1.0 * xx + 2.0 * yy + 0.7)

    height = (
        -0.66 * primary_furrow * amp_mod
        - 0.30 * secondary_furrow
        - cross_lines
        + pebble
    )
    height = _periodic_gaussian_blur(height, sigma=0.90)
    return _periodic_height_to_normal_u8(height, strength=4.6)


def _quantize_if_needed(arr_u8: np.ndarray, out_path: Path, max_bytes: int) -> Tuple[int, float]:
    """Save compact lossless PNG; fall back to light periodic step quantization only if over budget."""
    work = arr_u8
    for attempt in range(5):
        im = Image.fromarray(work, mode="RGB")
        im.save(out_path, format="PNG", optimize=True, compress_level=9)
        sz = out_path.stat().st_size
        if sz <= max_bytes:
            return sz, 0.0
        # Slight even quantization on XY (while keeping unit-length normal Z) shrinks PNG substantially
        step = (2, 3, 4, 6)[min(attempt, 3)]
        q = np.clip(np.round(arr_u8.astype(np.float32) / step) * step, 0, 255).astype(np.uint8)
        work = q
    # Final fallback: mild extra periodic smoothing on XY
    work_f = work.astype(np.float32)
    for c in range(3):
        work_f[..., c] = _periodic_gaussian_blur(work_f[..., c], sigma=0.8)
    work = np.clip(np.round(work_f), 0, 255).astype(np.uint8)
    Image.fromarray(work, mode="RGB").save(out_path, format="PNG", optimize=True, compress_level=9)
    sz = out_path.stat().st_size
    return sz, float(np.max(np.abs(work.astype(np.int16) - arr_u8.astype(np.int16))))


def _verify_tile_stats(name: str, path: Path, arr: np.ndarray, max_bytes: int) -> None:
    sz = path.stat().st_size
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    f = arr.astype(np.float32) / 255.0 * 2.0 - 1.0
    # Periodic seam step vs typical adjacent pixel step
    lr_seam = float(np.mean(np.abs(arr[:, 0].astype(np.float32) - arr[:, -1].astype(np.float32))))
    lr_int = float(np.mean(np.abs(arr[:, 1:].astype(np.float32) - arr[:, :-1].astype(np.float32))))
    tb_seam = float(np.mean(np.abs(arr[0, :].astype(np.float32) - arr[-1, :].astype(np.float32))))
    tb_int = float(np.mean(np.abs(arr[1:, :].astype(np.float32) - arr[:-1, :].astype(np.float32))))
    print(
        f"[{name}] shape={arr.shape} bytes={sz:,} (limit {max_bytes:,}) "
        f"mean_xy=({f[...,0].mean():+.4f}, {f[...,1].mean():+.4f}) "
        f"std_xy=({f[...,0].std():.4f}, {f[...,1].std():.4f}) "
        f"seam_lr={lr_seam:.2f} (int {lr_int:.2f}) seam_tb={tb_seam:.2f} (int {tb_int:.2f}) "
        f"sha256={sha}"
    )
    if sz > max_bytes:
        raise RuntimeError(f"{name} exceeded size budget: {sz} > {max_bytes}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pore_path = OUT_DIR / "skin_micro_pores_normal.png"
    lip_path = OUT_DIR / "lip_micro_lines_normal.png"

    pore_u8 = build_skin_micro_pores_normal(SIZE)
    _quantize_if_needed(pore_u8, pore_path, max_bytes=220 * 1024)
    pore_saved = np.asarray(Image.open(pore_path).convert("RGB"))
    _verify_tile_stats("skin_micro_pores_normal.png", pore_path, pore_saved, max_bytes=220 * 1024)

    lip_u8 = build_lip_micro_lines_normal(SIZE)
    _quantize_if_needed(lip_u8, lip_path, max_bytes=200 * 1024)
    lip_saved = np.asarray(Image.open(lip_path).convert("RGB"))
    _verify_tile_stats("lip_micro_lines_normal.png", lip_path, lip_saved, max_bytes=200 * 1024)


if __name__ == "__main__":
    main()
