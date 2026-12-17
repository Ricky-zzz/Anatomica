"""CPU-based Perceptual Face Image Quality Assessment (pyiqa topiq_nr-face)."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Sequence

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_METRIC_CACHE: Dict[str, Any] = {}


def is_iqa_available() -> bool:
    """Return True if pyiqa and torch can be imported."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("pyiqa") is not None
    )


def resolve_topiq_face_metric() -> str:
    """Resolve the active pyiqa face quality metric identifier."""
    import pyiqa

    models = set(pyiqa.list_models())
    for candidate in ("topiq_nr-face", "topiq_nr-face-v1", "topiq_nr_swin-face", "topiq_nr"):
        if candidate in models:
            return candidate
    raise RuntimeError("No TOPIQ face quality metric found in pyiqa.list_models()")


def _get_metric(metric_name: Optional[str] = None) -> Any:
    import pyiqa
    import torch

    name = metric_name or resolve_topiq_face_metric()
    with _LOCK:
        cached = _METRIC_CACHE.get(name)
        if cached is not None:
            return cached
        metric = pyiqa.create_metric(name, device=torch.device("cpu"))
        metric.eval()
        _METRIC_CACHE[name] = metric
        return metric


def _image_to_rgb_tensor(image_path: Path) -> Any:
    import torch

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def score_topiq_nr_face(
    image_path: Path,
    metric_name: Optional[str] = None,
) -> Optional[float]:
    """Score a single image using pyiqa topiq_nr-face on CPU. Returns None if unavailable."""
    p = Path(image_path)
    if not p.exists():
        return None
    if not is_iqa_available():
        logger.warning("pyiqa or torch is not installed; skipping topiq_nr-face scoring.")
        return None
    try:
        import torch

        metric = _get_metric(metric_name)
        tensor = _image_to_rgb_tensor(p)
        with torch.no_grad():
            score = metric(tensor)
        if hasattr(score, "item"):
            return round(float(score.item()), 5)
        return round(float(score), 5)
    except Exception as exc:
        logger.warning(f"IQA scoring failed for {p}: {exc}")
        return None


def score_images_topiq_nr_face(
    paths: Sequence[Path],
    metric_name: Optional[str] = None,
) -> Dict[str, Optional[float]]:
    """Score multiple images cleanly reusing the cached CPU TOPIQ metric."""
    results: Dict[str, Optional[float]] = {}
    for p in paths:
        results[str(p)] = score_topiq_nr_face(Path(p), metric_name=metric_name)
    return results
