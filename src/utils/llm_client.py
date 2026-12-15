import base64
from dataclasses import dataclass
import io
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
from config.settings import is_configured_secret, settings

logger = logging.getLogger(__name__)

# Curated OpenCode Console defaults matching live OpenAI chat-completions + Google generate-content roster
DEFAULT_OPENCODE_MODELS: List[Dict[str, Any]] = [
    {"id": "glm-5.3-flash", "label": "GLM-5.3-Flash", "vision": True, "tier": "fast", "api_type": "chat-completions"},
    {"id": "deepseek-v4.1-flash", "label": "DeepSeek V4.1 Flash 1017", "vision": True, "tier": "fast", "api_type": "chat-completions"},
    {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash", "vision": True, "tier": "fast", "api_type": "generate-content"},
    {"id": "gemini-4-argon", "label": "Gemini 4 Argon", "vision": True, "tier": "pro", "api_type": "generate-content"},
    {"id": "minimax-m3", "label": "MiniMax-M3", "vision": True, "tier": "standard", "api_type": "chat-completions"},
    {"id": "mistral-large-4", "label": "Mistral Large 4", "vision": True, "tier": "standard", "api_type": "chat-completions"},
    {"id": "kimi-k3", "label": "Kimi K3", "vision": True, "tier": "pro", "api_type": "chat-completions"},
    {"id": "kimi-k3.1-pro", "label": "Kimi K3.1 Pro", "vision": True, "tier": "pro", "api_type": "chat-completions"},
]

DEFAULT_GEMINI_MODELS: List[Dict[str, Any]] = [
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash Lite", "vision": True, "tier": "fast", "api_type": "gemini"},
    {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash", "vision": True, "tier": "fast", "api_type": "gemini"},
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash", "vision": True, "tier": "fast", "api_type": "gemini"},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen", "vision": True, "tier": "fast", "api_type": "gemini"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon", "vision": True, "tier": "pro", "api_type": "gemini"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon", "vision": True, "tier": "pro", "api_type": "gemini"},
]

_OPENCODE_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def opencode_google_base_url(model_id: Optional[str] = None) -> str:
    """Resolve OpenCode Google generate-content base URL from cache or OPENCODE_BASE_URL."""
    if model_id and model_id in _OPENCODE_MODEL_CACHE:
        cached = _OPENCODE_MODEL_CACHE[model_id].get("base_url")
        if cached:
            return str(cached).rstrip("/")
    base = settings.opencode_base_url.rstrip("/")
    if "/inference/" in base:
        prefix = base.split("/inference/")[0]
        return f"{prefix}/inference/google/v1beta"
    return "https://opencode.ai/inference/google/v1beta"


def _is_opencode_google_model(model_id: str) -> bool:
    cached = _OPENCODE_MODEL_CACHE.get(model_id)
    if cached is not None:
        return cached.get("api_type") == "generate-content"
    return model_id.lower().startswith("gemini-")


def _supports_temperature(model_id: str) -> bool:
    cached = _OPENCODE_MODEL_CACHE.get(model_id)
    if cached is not None and "supports_temperature" in cached:
        return bool(cached["supports_temperature"])
    low = model_id.lower()
    return not any(tag in low for tag in ("argon", "carbon"))


@dataclass
class LLMCallResult:
    data: Any
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    schema_first_try: bool
    model: str
    provider: str
    raw_text: str = ""


def parse_json_with_meta(raw_text: str) -> Tuple[Any, bool]:
    """
    Parse JSON from an LLM response.
    Returns (parsed_obj, schema_first_try) where schema_first_try is True only if
    raw text parsed directly as valid JSON without stripping fences or repairs.
    """
    cleaned = (raw_text or "").strip()
    try:
        return json.loads(cleaned), True
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        return json.loads(fence_match.group(1).strip()), False

    # Last-resort extraction of outermost JSON object or array
    obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
    if obj_match:
        return json.loads(obj_match.group(1)), False

    return json.loads(cleaned), False


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON from an LLM response, stripping optional markdown code fences."""
    parsed, _ = parse_json_with_meta(raw_text)
    return parsed


def _get_provider_key(provider: str, override_key: Optional[str] = None) -> str:
    if override_key is not None:
        return override_key
    if provider == "opencode":
        return settings.opencode_api_key
    if provider == "gemini":
        return settings.gemini_api_key
    return ""


def _extract_openai_usage(body: Dict[str, Any]) -> Tuple[int, int, int]:
    usage = body.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    t_tok = int(usage.get("total_tokens") or (p_tok + c_tok))
    return p_tok, c_tok, t_tok


def fetch_opencode_models(timeout_s: float = 5.0) -> List[Dict[str, Any]]:
    """Query OpenCode Go /models when API key is configured, falling back to curated defaults."""
    key = settings.opencode_api_key
    if not is_configured_secret(key):
        return DEFAULT_OPENCODE_MODELS

    url = f"{settings.opencode_base_url.rstrip('/')}/models"
    try:
        resp = httpx.get(
            url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        payload = resp.json()
        raw_items = payload.get("data") or []
        if not raw_items:
            return DEFAULT_OPENCODE_MODELS

        vision_hints = (
            "gemini", "argon", "claude", "haiku", "gpt", "luna",
            "hy4", "kimi", "qwen", "glm", "deepseek", "mimo", "minimax",
        )
        is_inference_api = "/inference/" in settings.opencode_base_url
        models: List[Dict[str, Any]] = []
        for item in raw_items:
            mid = item.get("id")
            if not mid:
                continue
            if item.get("type") and item.get("type") != "chat":
                continue
            apis = item.get("api")
            api_type = "chat-completions"
            api_base = None
            if isinstance(apis, dict) and apis:
                if "chat-completions" in apis:
                    api_type = "chat-completions"
                    api_base = (apis["chat-completions"] or {}).get("base_url")
                elif "generate-content" in apis:
                    api_type = "generate-content"
                    api_base = (apis["generate-content"] or {}).get("base_url")
                else:
                    continue
            if is_inference_api and mid.endswith("-free"):
                continue

            modalities = item.get("modalities")
            if isinstance(modalities, dict) and "input" in modalities:
                vision = any(str(m).startswith("image/") for m in (modalities.get("input") or []))
            else:
                low = mid.lower()
                vision = any(h in low for h in vision_hints)

            caps = item.get("capabilities") or {}
            supports_temp = bool(caps.get("temperature", True))
            _OPENCODE_MODEL_CACHE[mid] = {
                "api_type": api_type,
                "base_url": api_base,
                "supports_temperature": supports_temp,
            }

            models.append(
                {
                    "id": mid,
                    "label": item.get("name") or mid,
                    "vision": vision,
                    "tier": "live",
                    "api_type": api_type,
                }
            )
        models.sort(
            key=lambda m: (
                0 if m["id"] == settings.opencode_model else 1,
                0 if (m["vision"] and "flash" in m["id"].lower()) else (1 if m["vision"] else 2),
                m["id"],
            )
        )
        return models or DEFAULT_OPENCODE_MODELS
    except Exception as exc:
        logger.debug(f"Could not fetch OpenCode models list: {exc}")
        return DEFAULT_OPENCODE_MODELS


def fetch_gemini_models(timeout_s: float = 5.0) -> List[Dict[str, Any]]:
    """Query Google AI Studio /v1beta/models when GEMINI_API_KEY is configured, falling back to defaults."""
    key = settings.gemini_api_key
    if not is_configured_secret(key):
        return [dict(m) for m in DEFAULT_GEMINI_MODELS]

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    try:
        resp = httpx.get(url, params={"key": key}, timeout=timeout_s)
        resp.raise_for_status()
        raw_items = (resp.json() or {}).get("models") or []
        models: List[Dict[str, Any]] = []
        skip_tags = ("-image", "imagen", "tts", "live", "audio", "embedding", "robotics", "computer-use")
        for item in raw_items:
            raw_name = item.get("name") or ""
            mid = raw_name.split("/", 1)[-1] if "/" in raw_name else raw_name
            low = mid.lower()
            methods = item.get("supportedGenerationMethods") or []
            if not mid.startswith("gemini-") or "generateContent" not in methods:
                continue
            if any(tag in low for tag in skip_tags):
                continue
            models.append(
                {
                    "id": mid,
                    "label": item.get("displayName") or mid,
                    "vision": True,
                    "tier": "live",
                    "api_type": "gemini",
                }
            )
        if not models:
            return [dict(m) for m in DEFAULT_GEMINI_MODELS]
        models.sort(
            key=lambda m: (
                0 if m["id"] == settings.gemini_model else 1,
                0 if "hydrogen" in m["id"].lower() else (1 if "neon" in m["id"].lower() else 2),
                m["id"],
            )
        )
        return models
    except Exception as exc:
        logger.debug(f"Could not fetch Gemini models list: {exc}")
        return [dict(m) for m in DEFAULT_GEMINI_MODELS]


def get_available_llm_models() -> List[Dict[str, Any]]:
    """Return selectable LLM/VLM models matching the active LLM_PROVIDER."""
    provider = (settings.llm_provider or "opencode").strip().lower()
    if provider == "gemini":
        models = fetch_gemini_models()
        configured = (settings.gemini_model or "").strip()
        if configured:
            idx = next((i for i, m in enumerate(models) if m["id"] == configured), None)
            if idx is None:
                models.insert(0, {"id": configured, "label": configured, "vision": True, "tier": "custom", "api_type": "gemini"})
            elif idx > 0:
                models.insert(0, models.pop(idx))
        return models
    return fetch_opencode_models()


def _resolve_gemini_model(model_override: Optional[str]) -> str:
    """Use model_override only if it is a direct Gemini/Gemma model ID, else settings.gemini_model."""
    if model_override and model_override.strip().lower().startswith(("gemini-", "gemma-")):
        return model_override.strip()
    return settings.gemini_model


GEMINI_FALLBACK_CHAIN: Tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
)


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Return True when Gemini returns a transient overload/rate-limit/availability error."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "503",
            "429",
            "500",
            "unavailable",
            "overloaded",
            "high demand",
            "resource_exhausted",
            "deadline_exceeded",
            "timed out",
        )
    )


def _gemini_generate_with_fallback(
    client: Any,
    model_id: str,
    contents: Any,
    base_config: Dict[str, Any],
    temperature: Optional[float] = None,
) -> Tuple[Any, str]:
    """Call Gemini generate_content with automatic fallback to fast stable models on transient 503/429."""
    candidates: List[str] = [model_id]
    for fb in GEMINI_FALLBACK_CHAIN:
        if fb.lower() != model_id.lower() and fb not in candidates:
            candidates.append(fb)

    last_exc: Optional[Exception] = None
    for idx, candidate in enumerate(candidates):
        cfg = dict(base_config)
        if temperature is not None and _supports_temperature(candidate):
            cfg["temperature"] = temperature
        else:
            cfg.pop("temperature", None)
        try:
            response = client.models.generate_content(
                model=candidate,
                contents=contents,
                config=cfg,
            )
            if idx > 0:
                logger.info(f"Gemini fallback succeeded using {candidate} (primary {model_id} unavailable).")
            return response, candidate
        except Exception as exc:
            last_exc = exc
            if _is_transient_gemini_error(exc) and idx + 1 < len(candidates):
                logger.warning(
                    f"Gemini model {candidate} transiently unavailable ({exc}); falling back to {candidates[idx + 1]}."
                )
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _call_opencode_google_generate_content(
    model_id: str,
    key: str,
    parts: List[Dict[str, Any]],
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout_s: float = 90.0,
) -> LLMCallResult:
    """Invoke OpenCode Inference Google generate-content endpoint for Gemini models (e.g. gemini-4-argon)."""
    t0 = time.perf_counter()
    url = f"{opencode_google_base_url(model_id)}/models/{model_id}:generateContent"
    gen_cfg: Dict[str, Any] = {"responseMimeType": "application/json"}
    if temperature is not None and _supports_temperature(model_id):
        gen_cfg["temperature"] = temperature

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    response = httpx.post(url, json=payload, headers=headers, timeout=max(timeout_s, 90.0))
    response.raise_for_status()
    body = response.json()

    resp_parts = ((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    text_chunks = [
        p.get("text", "")
        for p in resp_parts
        if isinstance(p, dict) and p.get("text") and not p.get("thought")
    ]
    if not text_chunks:
        text_chunks = [p.get("text", "") for p in resp_parts if isinstance(p, dict) and p.get("text")]
    content = "\n".join(text_chunks).strip()
    parsed, first_try = parse_json_with_meta(content)

    usage = body.get("usageMetadata") or {}
    p_tok = int(usage.get("promptTokenCount") or 0)
    c_tok = int(usage.get("candidatesTokenCount") or 0)
    t_tok = int(usage.get("totalTokenCount") or (p_tok + c_tok))
    return LLMCallResult(
        data=parsed,
        duration_ms=(time.perf_counter() - t0) * 1000.0,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        schema_first_try=first_try,
        model=model_id,
        provider="opencode",
        raw_text=content[:4000],
    )


def generate_json_text_with_meta(
    prompt: str,
    system_instruction: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout_s: float = 45.0,
) -> Optional[LLMCallResult]:
    """Call configured text LLM provider and return parsed JSON plus token/timing metrics."""
    active_provider = (provider or settings.llm_provider or "offline").strip().lower()
    if active_provider == "offline":
        return None

    key = _get_provider_key(active_provider, api_key)
    if not is_configured_secret(key):
        return None

    temp = settings.llm_temperature if temperature is None else temperature
    t0 = time.perf_counter()

    if active_provider == "opencode":
        model_id = model_override or settings.opencode_model
        if _is_opencode_google_model(model_id):
            return _call_opencode_google_generate_content(
                model_id=model_id,
                key=key,
                parts=[{"text": prompt}],
                system_instruction=system_instruction,
                temperature=temp,
                timeout_s=timeout_s,
            )

        url = f"{settings.opencode_base_url.rstrip('/')}/chat/completions"
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temp,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed, first_try = parse_json_with_meta(content)
        p_tok, c_tok, t_tok = _extract_openai_usage(body)
        return LLMCallResult(
            data=parsed,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            schema_first_try=first_try,
            model=model_id,
            provider="opencode",
            raw_text=(content or "")[:4000],
        )

    if active_provider == "gemini":
        from google import genai

        model_id = _resolve_gemini_model(model_override)
        client = genai.Client(api_key=key)
        config: Dict[str, Any] = {
            "response_mime_type": "application/json",
        }
        if system_instruction:
            config["system_instruction"] = system_instruction

        response, used_model = _gemini_generate_with_fallback(
            client=client,
            model_id=model_id,
            contents=prompt,
            base_config=config,
            temperature=temp,
        )
        parsed, first_try = parse_json_with_meta(response.text)
        meta = getattr(response, "usage_metadata", None)
        p_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(meta, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
        return LLMCallResult(
            data=parsed,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            schema_first_try=first_try,
            model=used_model,
            provider="gemini",
            raw_text=(response.text or "")[:4000],
        )

    raise ValueError(f"Unsupported LLM provider: {active_provider}")


def generate_json_text(
    prompt: str,
    system_instruction: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 45.0,
) -> Optional[Any]:
    """Backward-compatible wrapper returning only parsed JSON (or None if offline)."""
    res = generate_json_text_with_meta(
        prompt=prompt,
        system_instruction=system_instruction,
        provider=provider,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    return res.data if res is not None else None


def generate_json_vision_with_meta(
    image_path: Path,
    prompt: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model_override: Optional[str] = None,
    temperature: Optional[float] = None,
    timeout_s: float = 60.0,
) -> Optional[LLMCallResult]:
    """Call configured VLM provider with a PNG image and return parsed JSON + token/timing metrics."""
    active_provider = (provider or settings.vlm_provider or "offline").strip().lower()
    if active_provider == "offline" or not image_path.exists():
        return None

    key = _get_provider_key(active_provider, api_key)
    if not is_configured_secret(key):
        return None

    from PIL import Image

    pil_img = Image.open(image_path).convert("RGB")
    if pil_img.width > 512 or pil_img.height > 512:
        pil_img.thumbnail((512, 512))

    temp = settings.llm_temperature if temperature is None else temperature
    t0 = time.perf_counter()

    if active_provider == "opencode":
        model_id = model_override or settings.opencode_vision_model or settings.opencode_model
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=88)
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")
        if _is_opencode_google_model(model_id):
            return _call_opencode_google_generate_content(
                model_id=model_id,
                key=key,
                parts=[
                    {"text": prompt},
                    {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                ],
                temperature=temp,
                timeout_s=timeout_s,
            )

        url = f"{settings.opencode_base_url.rstrip('/')}/chat/completions"
        payload = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                        },
                    ],
                }
            ],
            "temperature": temp,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed, first_try = parse_json_with_meta(content)
        p_tok, c_tok, t_tok = _extract_openai_usage(body)
        return LLMCallResult(
            data=parsed,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            schema_first_try=first_try,
            model=model_id,
            provider="opencode",
            raw_text=(content or "")[:4000],
        )

    if active_provider == "gemini":
        from google import genai
        from google.genai import types

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        model_id = _resolve_gemini_model(model_override)
        client = genai.Client(api_key=key)
        image_part = types.Part.from_bytes(data=png_bytes, mime_type="image/png")
        vlm_config: Dict[str, Any] = {"response_mime_type": "application/json"}
        response, used_model = _gemini_generate_with_fallback(
            client=client,
            model_id=model_id,
            contents=[image_part, prompt],
            base_config=vlm_config,
            temperature=temp,
        )
        parsed, first_try = parse_json_with_meta(response.text)
        meta = getattr(response, "usage_metadata", None)
        p_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
        c_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(meta, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
        return LLMCallResult(
            data=parsed,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            schema_first_try=first_try,
            model=used_model,
            provider="gemini",
            raw_text=(response.text or "")[:4000],
        )

    raise ValueError(f"Unsupported VLM provider: {active_provider}")


def generate_json_vision(
    image_path: Path,
    prompt: str,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_s: float = 60.0,
) -> Optional[Any]:
    """Backward-compatible wrapper returning only parsed JSON (or None if offline)."""
    res = generate_json_vision_with_meta(
        image_path=image_path,
        prompt=prompt,
        provider=provider,
        api_key=api_key,
        timeout_s=timeout_s,
    )
    return res.data if res is not None else None
