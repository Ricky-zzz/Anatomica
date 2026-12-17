from typing import Optional

from config.settings import settings

from .base import BaseRenderer, RenderResult
from .diffusion import DiffusionRenderer
from .parametric import ParametricRenderer
from .parametric_v1 import ParametricRenderer as ParametricV1Renderer


def create_parametric_renderer(
    engine: Optional[str] = None,
    model_path: Optional[str] = None,
) -> BaseRenderer:
    """Instantiate the configured Arm 2 parametric renderer ('v1' frozen baseline or 'v2')."""
    selected = (engine or settings.arm2_engine or "v1").strip().lower()
    if selected == "v1":
        return ParametricV1Renderer(model_path=model_path)
    if selected == "v2":
        return ParametricRenderer(model_path=model_path)
    raise ValueError(f"Unsupported ARM2_ENGINE '{selected}'. Expected 'v1' or 'v2'.")


__all__ = [
    "BaseRenderer",
    "RenderResult",
    "DiffusionRenderer",
    "ParametricRenderer",
    "ParametricV1Renderer",
    "create_parametric_renderer",
]
