from typing import Optional

from config.settings import settings

from .base import BaseRenderer, RenderResult
from .diffusion import DiffusionRenderer
from .parametric import ParametricRenderer


def create_parametric_renderer(
    engine: Optional[str] = None,
    model_path: Optional[str] = None,
) -> BaseRenderer:
    """Instantiate the Arm 2 v2 parametric 3D renderer."""
    selected = (engine or settings.arm2_engine or "v2").strip().lower()
    if selected == "v2":
        return ParametricRenderer(model_path=model_path)
    raise ValueError(f"Unsupported ARM2_ENGINE '{selected}'. Only 'v2' is active.")


__all__ = [
    "BaseRenderer",
    "RenderResult",
    "DiffusionRenderer",
    "ParametricRenderer",
    "create_parametric_renderer",
]
