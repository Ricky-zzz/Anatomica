from typing import Optional

from config.settings import settings

from .base import BaseRenderer, RenderResult
from .diffusion import DiffusionRenderer
from .parametric import ParametricRenderer


def create_parametric_renderer(
    engine: Optional[str] = None,
    model_path: Optional[str] = None,
) -> BaseRenderer:
    """Instantiate the Arm 2 parametric 3D renderer ('v3' ICT-FaceKit default, or 'v2' FLAME)."""
    selected = (engine or settings.arm2_engine or "v3").strip().lower()
    if selected in {"v2", "v3"}:
        return ParametricRenderer(model_path=model_path, engine=selected)
    raise ValueError(f"Unsupported ARM2_ENGINE '{selected}'. Expected 'v3' (ICT-FaceKit) or 'v2' (FLAME).")


__all__ = [
    "BaseRenderer",
    "RenderResult",
    "DiffusionRenderer",
    "ParametricRenderer",
    "create_parametric_renderer",
]
