from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


def is_configured_secret(value: str) -> bool:
    """Return True if a secret/key is non-empty and not an example placeholder."""
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not (lowered.startswith("your_") or lowered.endswith("_here"))


class Settings(BaseSettings):
    # Provider selection
    llm_provider: str = Field(default="opencode", validation_alias="LLM_PROVIDER")
    vlm_provider: str = Field(default="opencode", validation_alias="VLM_PROVIDER")
    image_provider: str = Field(default="cloudflare", validation_alias="IMAGE_PROVIDER")

    # OpenCode Console Inference (OpenAI-compatible endpoint for Parser, Expander, and VLM Verifier)
    opencode_api_key: str = Field(default="", validation_alias="OPENCODE_API_KEY")
    opencode_base_url: str = Field(
        default="https://opencode.ai/inference/openai/v1",
        validation_alias="OPENCODE_BASE_URL",
    )
    opencode_model: str = Field(default="glm-5.3-flash", validation_alias="OPENCODE_MODEL")
    opencode_vision_model: str = Field(default="", validation_alias="OPENCODE_VISION_MODEL")
    opencode_image_model: str = Field(default="gemini-nano-banana-2.1", validation_alias="OPENCODE_IMAGE_MODEL")
    llm_temperature: float = Field(default=0.1, validation_alias="LLM_TEMPERATURE")

    # Optional Google AI Studio (LLM, VLM, and Arm 1 Image via Gemini / Nano Banana)
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", validation_alias="GEMINI_MODEL")
    gemini_image_model: str = Field(default="gemini-3.1-flash-lite-image", validation_alias="GEMINI_IMAGE_MODEL")
    gemini_image_size: str = Field(default="1K", validation_alias="GEMINI_IMAGE_SIZE")

    # Cloudflare Workers AI Free Tier (Arm 1 Diffusion: FLUX.1 Schnell / SDXL)
    cloudflare_account_id: str = Field(default="", validation_alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: str = Field(default="", validation_alias="CLOUDFLARE_API_TOKEN")
    cloudflare_image_model: str = Field(
        default="@cf/black-forest-labs/flux-2-klein-9b",
        validation_alias="CLOUDFLARE_IMAGE_MODEL",
    )

    # NVIDIA NIM Free Prototyping Tier (Arm 1 Diffusion via build.nvidia.com)
    nvidia_api_key: str = Field(default="", validation_alias="NVIDIA_API_KEY")
    nvidia_base_url: str = Field(
        default="https://ai.api.nvidia.com/v1/genai",
        validation_alias="NVIDIA_BASE_URL",
    )
    nvidia_image_model: str = Field(
        default="black-forest-labs/flux-3-image-klein",
        validation_alias="NVIDIA_IMAGE_MODEL",
    )

    # 3D Asset Configuration (Arm 2)
    arm2_engine: str = Field(default="v3", validation_alias="ARM2_ENGINE")
    arm2_offscreen_backend: str = Field(default="auto", validation_alias="ARM2_OFFSCREEN_BACKEND")
    arm2_render_size: int = Field(default=1024, validation_alias="ARM2_RENDER_SIZE")
    skin_texture_size: int = Field(default=1024, validation_alias="SKIN_TEXTURE_SIZE")
    flame_model_path: Path = BASE_DIR / "assets" / "flame" / "flame2023.pkl"
    ict_model_path: Path = BASE_DIR / "assets" / "ict" / "ict_model.npz"
    default_skin_tone: str = Field(default="monk_4", validation_alias="DEFAULT_SKIN_TONE")
    max_edit_loops: int = Field(default=1, validation_alias="MAX_EDIT_LOOPS")

    # VPS Concurrency, Browser Capture & Internal API Protection
    max_concurrent_runs: int = Field(default=1, validation_alias="MAX_CONCURRENT_RUNS")
    client_capture_timeout_s: float = Field(default=30.0, validation_alias="CLIENT_CAPTURE_TIMEOUT_S")
    internal_api_secret: str = Field(default="", validation_alias="ANATOMICA_INTERNAL_SECRET")

    results_dir: Path = BASE_DIR / "results"
    runs_dir: Path = BASE_DIR / "results" / "runs"
    logs_dir: Path = BASE_DIR / "results" / "logs"
    arm1_dir: Path = BASE_DIR / "results" / "arm1"
    arm2_dir: Path = BASE_DIR / "results" / "arm2"
    assets_dir: Path = BASE_DIR / "assets"
    signs_catalog_path: Path = BASE_DIR / "config" / "signs.json"

    @field_validator("arm2_engine")
    @classmethod
    def _validate_arm2_engine(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"v2", "v3"}:
            raise ValueError(f"Unsupported ARM2_ENGINE '{value}'. Expected 'v3' (ICT-FaceKit) or 'v2' (FLAME).")
        return normalized

    @field_validator("arm2_offscreen_backend")
    @classmethod
    def _validate_arm2_offscreen_backend(cls, value: str) -> str:
        normalized = (value or "").strip().lower()
        if normalized not in {"auto", "web", "pyrender", "client"}:
            raise ValueError(
                f"Unsupported ARM2_OFFSCREEN_BACKEND '{value}'. Expected 'auto', 'web', 'pyrender', or 'client'."
            )
        return normalized

    @field_validator("arm2_render_size")
    @classmethod
    def _validate_arm2_render_size(cls, value: int) -> int:
        if int(value) not in {512, 768, 1024}:
            raise ValueError(f"Unsupported ARM2_RENDER_SIZE '{value}'. Expected 512, 768, or 1024.")
        return int(value)

    @field_validator("skin_texture_size")
    @classmethod
    def _validate_skin_texture_size(cls, value: int) -> int:
        if int(value) not in {512, 1024, 2048}:
            raise ValueError(f"Unsupported SKIN_TEXTURE_SIZE '{value}'. Expected 512, 1024, or 2048.")
        return int(value)

    @field_validator("max_concurrent_runs")
    @classmethod
    def _validate_max_concurrent_runs(cls, value: int) -> int:
        val = int(value)
        if val < 1:
            raise ValueError(f"Unsupported MAX_CONCURRENT_RUNS '{value}'. Expected >= 1.")
        return val

    @field_validator("client_capture_timeout_s")
    @classmethod
    def _validate_client_capture_timeout_s(cls, value: float) -> float:
        val = float(value)
        if val < 1.0:
            raise ValueError(f"Unsupported CLIENT_CAPTURE_TIMEOUT_S '{value}'. Expected >= 1.0.")
        return val

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
