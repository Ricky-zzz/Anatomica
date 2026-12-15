import base64
import io
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import httpx
from PIL import Image, ImageDraw
from config.settings import is_configured_secret, settings
from src.renderers.base import BaseRenderer, RenderResult
from src.schema.trait_schema import TraitSchema
from src.utils.llm_client import opencode_google_base_url

logger = logging.getLogger(__name__)

# Visual skin-tone descriptors for Monk Skin Tone Scale (1-10).
# Avoids passing the literal word "monk" into image prompts, which causes attire hallucinations.
MONK_SKIN_DESCRIPTORS: Dict[str, str] = {
    "monk_1": "very fair porcelain-ivory complexion with cool undertones (Fitzpatrick skin type I)",
    "monk_2": "fair light peach-ivory complexion with neutral undertones (Fitzpatrick skin type I-II)",
    "monk_3": "light-medium warm beige complexion with subtle golden undertones (Fitzpatrick skin type II-III)",
    "monk_4": "light-medium warm olive-tan complexion (Fitzpatrick skin type III)",
    "monk_5": "medium golden-tan to warm light-brown complexion (Fitzpatrick skin type IV)",
    "monk_6": "medium-deep caramel brown complexion with warm undertones (Fitzpatrick skin type IV-V)",
    "monk_7": "rich warm chestnut-brown complexion (Fitzpatrick skin type V)",
    "monk_8": "deep warm espresso-brown complexion (Fitzpatrick skin type V-VI)",
    "monk_9": "very deep dark brown complexion (Fitzpatrick skin type VI)",
    "monk_10": "deepest ebony-brown complexion (Fitzpatrick skin type VI)",
}

AGE_PHRASES: Dict[str, str] = {
    "infant": "an infant",
    "child": "a child",
    "adolescent": "an adolescent",
    "adult": "an adult",
    "geriatric": "an elderly",
}

DEFAULT_NEGATIVE_PROMPT = (
    "doctor coat, lab coat, stethoscope, hospital equipment, monk robe, religious attire, "
    "sunglasses, heavy makeup, cartoon, CGI, distorted face, extra limbs, duplicate eyes"
)


def _load_signs_lookup() -> Dict[str, dict]:
    """Load config/signs.json into a flat {sign_id: entry} dictionary."""
    if not settings.signs_catalog_path.exists():
        return {}
    try:
        catalog = json.loads(settings.signs_catalog_path.read_text(encoding="utf-8"))
        lookup: Dict[str, dict] = {}
        for entries in catalog.get("categories", {}).values():
            for entry in entries:
                if "id" in entry:
                    lookup[entry["id"]] = entry
        return lookup
    except Exception as exc:
        logger.warning(f"Could not load signs catalog: {exc}")
        return {}


class DiffusionRenderer(BaseRenderer):
    """Arm 1: Diffusion / Multimodal Image face generation via Gemini, OpenCode, NVIDIA NIM, or Cloudflare."""

    def __init__(
        self,
        account_id: Optional[str] = None,
        api_token: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        opencode_api_key: Optional[str] = None,
        nvidia_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
    ):
        self.provider = (provider or settings.image_provider or "cloudflare").strip().lower()
        self.account_id = account_id if account_id is not None else settings.cloudflare_account_id
        self.api_token = api_token if api_token is not None else settings.cloudflare_api_token
        self.opencode_api_key = opencode_api_key if opencode_api_key is not None else settings.opencode_api_key
        self.nvidia_api_key = nvidia_api_key if nvidia_api_key is not None else settings.nvidia_api_key
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else settings.gemini_api_key
        if model:
            self.model = model
        elif self.provider == "gemini":
            self.model = settings.gemini_image_model
        elif self.provider == "opencode":
            self.model = settings.opencode_image_model
        elif self.provider == "nvidia":
            self.model = settings.nvidia_image_model
        else:
            self.model = settings.cloudflare_image_model
        self._signs_lookup = _load_signs_lookup()

    @property
    def supports_image_edit(self) -> bool:
        """Return True when the configured image model supports input reference editing."""
        low = (self.model or "").lower()
        if self.provider == "opencode":
            return True
        if self.provider == "gemini":
            return "imagen" not in low
        if self.provider == "nvidia":
            return any(tag in low for tag in ("flux-3", "flux-2", "flux.2", "kontext"))
        return "flux-2" in low

    def _is_configured(self) -> bool:
        if self.provider == "offline":
            return False
        if self.provider == "gemini":
            return is_configured_secret(self.gemini_api_key)
        if self.provider == "opencode":
            return is_configured_secret(self.opencode_api_key)
        if self.provider == "nvidia":
            return is_configured_secret(self.nvidia_api_key)
        return is_configured_secret(self.account_id) and is_configured_secret(self.api_token)

    def render(
        self,
        schema: TraitSchema,
        output_path: Path,
        missing_signs: Optional[list] = None,
        source_image_path: Optional[Path] = None,
        skin_tone_mismatch: bool = False,
    ) -> RenderResult:
        start_time = time.time()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        use_edit = (
            source_image_path is not None
            and source_image_path.exists()
            and self.supports_image_edit
        )
        if use_edit:
            prompt = self.compile_edit_prompt(
                schema,
                missing_signs=missing_signs,
                skin_tone_mismatch=skin_tone_mismatch,
            )
        else:
            prompt = self.compile_prompt(
                schema,
                missing_signs=missing_signs,
                skin_tone_mismatch=skin_tone_mismatch,
            )

        metadata = {
            "provider": self.provider,
            "model": self.model,
            "mode": "image_edit" if use_edit else "text_to_image",
            "prompt": prompt,
            "skin_tone": schema.skin_tone.value,
            "skin_tone_specified": bool(getattr(schema, "skin_tone_specified", False)),
            "traits": [s.model_dump() for s in schema.signs],
            "custom_cues": [c.model_dump() for c in getattr(schema, "custom_cues", [])],
        }
        if use_edit and source_image_path is not None:
            metadata["edit_source"] = str(source_image_path)

        if not self._is_configured():
            logger.info("Image provider not configured. Generating synthetic Arm 1 placeholder visual.")
            self._generate_placeholder_image(schema, output_path, "ARM 1: DIFFUSION (MOCK)")
            elapsed_ms = (time.time() - start_time) * 1000
            metadata["is_mock"] = True
            metadata["width"] = 512
            metadata["height"] = 512
            return RenderResult(
                arm="arm1_diffusion",
                image_path=output_path,
                metadata=metadata,
                generation_time_ms=elapsed_ms,
            )

        try:
            edit_src = source_image_path if use_edit else None
            if self.provider == "gemini":
                image_bytes = self._call_gemini(prompt, source_image_path=edit_src)
            elif self.provider == "opencode":
                image_bytes = self._call_opencode_image(prompt, source_image_path=edit_src)
            elif self.provider == "nvidia":
                image_bytes = self._call_nvidia(prompt, source_image_path=edit_src)
            else:
                image_bytes = self._call_cloudflare(prompt, source_image_path=edit_src)
            image = Image.open(io.BytesIO(image_bytes))
            image.save(output_path, "PNG")

            elapsed_ms = (time.time() - start_time) * 1000
            metadata["is_mock"] = False
            metadata["width"] = image.width
            metadata["height"] = image.height
            return RenderResult(
                arm="arm1_diffusion",
                image_path=output_path,
                metadata=metadata,
                generation_time_ms=elapsed_ms,
            )
        except Exception as exc:
            logger.error(f"Image generation error ({self.provider}/{self.model}): {exc}. Generating placeholder fallback.")
            self._generate_placeholder_image(schema, output_path, f"ARM 1 ERROR: {type(exc).__name__}")
            elapsed_ms = (time.time() - start_time) * 1000
            metadata["is_mock"] = True
            metadata["width"] = 512
            metadata["height"] = 512
            return RenderResult(
                arm="arm1_diffusion",
                image_path=output_path,
                metadata=metadata,
                generation_time_ms=elapsed_ms,
                error=str(exc),
            )

    @staticmethod
    def _normalize_gemini_image_size(size_str: Optional[str]) -> Optional[str]:
        """Map friendly resolution labels (e.g. '0.5K', '512px', '1K') to Gemini ImageConfig.image_size values."""
        cleaned = (size_str or "").strip().upper()
        if not cleaned:
            return None
        if cleaned in ("0.5K", "512", "512PX"):
            return "512"
        if cleaned in ("1K", "1024", "1024PX"):
            return "1K"
        if cleaned in ("2K", "2048", "2048PX"):
            return "2K"
        if cleaned in ("4K", "4096", "4096PX"):
            return "4K"
        return cleaned

    def _call_gemini(
        self,
        prompt: str,
        source_image_path: Optional[Path] = None,
    ) -> bytes:
        """Invoke Google AI Studio Gemini / Imagen image generation (supports Nano Banana image editing)."""
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        model_id = self.model or settings.gemini_image_model

        if model_id.lower().startswith("imagen-"):
            response = client.models.generate_images(
                model=model_id,
                prompt=prompt,
                config=types.GenerateImagesConfig(number_of_images=1),
            )
            generated = getattr(response, "generated_images", None) or []
            if generated and getattr(generated[0], "image", None) and getattr(generated[0].image, "image_bytes", None):
                return generated[0].image.image_bytes
            raise ValueError(f"Gemini Imagen response contained no image bytes: {response}")

        contents: List[object] = [prompt]
        if source_image_path is not None and source_image_path.exists():
            contents.append(types.Part.from_bytes(data=source_image_path.read_bytes(), mime_type="image/png"))

        img_size = self._normalize_gemini_image_size(settings.gemini_image_size)
        # gemini-3.1-flash-lite-image only supports 1K output (rejects 512/2K/4K with 400 INVALID_ARGUMENT).
        if "flash-lite-image" in model_id.lower() and img_size != "1K":
            img_size = "1K"
        config_kwargs: Dict[str, object] = {"response_modalities": ["TEXT", "IMAGE"]}
        image_cfg_kwargs: Dict[str, object] = {"aspect_ratio": "1:1"}
        if img_size:
            image_cfg_kwargs["image_size"] = img_size
        config_kwargs["image_config"] = types.ImageConfig(**image_cfg_kwargs)

        try:
            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if img_size and any(tok in err_lower for tok in ("image_size", "imagesize", "image_config", "imageconfig", "512")):
                logger.warning(
                    f"Gemini model {model_id} rejected image_size={img_size!r} ({exc}); retrying with model default size."
                )
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
                )
            else:
                raise
        for cand in getattr(response, "candidates", None) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                data = getattr(inline, "data", None) if inline is not None else None
                if isinstance(data, bytes) and data:
                    return data
                if isinstance(data, str) and data:
                    return base64.b64decode(data)
        raise ValueError(f"Gemini image response contained no image data for model {model_id}")

    def _call_opencode_image(
        self,
        prompt: str,
        timeout_s: float = 120.0,
        source_image_path: Optional[Path] = None,
    ) -> bytes:
        """Invoke OpenCode Inference image models (Nano Banana 2.1 via Google generateContent, or Grok/GPT via /images)."""
        low = (self.model or "").lower()
        headers = {
            "Authorization": f"Bearer {self.opencode_api_key}",
            "Content-Type": "application/json",
        }

        if "gemini" in low or "nano-banana" in low:
            url = f"{opencode_google_base_url(self.model)}/models/{self.model}:generateContent"
            parts: List[dict] = [{"text": prompt}]
            if source_image_path is not None and source_image_path.exists():
                b64_src = base64.b64encode(source_image_path.read_bytes()).decode("ascii")
                parts.append({"inlineData": {"mimeType": "image/png", "data": b64_src}})
            payload = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            }
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
            response.raise_for_status()
            body = response.json()
            resp_parts = ((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            for part in resp_parts:
                if not isinstance(part, dict):
                    continue
                inline = part.get("inlineData") or part.get("inline_data")
                if isinstance(inline, dict) and inline.get("data"):
                    return base64.b64decode(inline["data"])
            raise ValueError(f"OpenCode Gemini image response contained no image data: {body}")

        # OpenCode xAI / OpenAI image endpoints (e.g. grok-imagine-image-2.0, gpt-image-2.5-sunburst)
        if "grok" in low:
            base = "https://opencode.ai/inference/xai/v1"
        else:
            base = settings.opencode_base_url.rstrip("/")

        if source_image_path is not None and source_image_path.exists() and "grok" in low:
            b64_src = base64.b64encode(source_image_path.read_bytes()).decode("ascii")
            url = f"{base}/images/edits"
            payload = {
                "model": self.model,
                "prompt": prompt,
                "image": {"url": f"data:image/png;base64,{b64_src}", "type": "image_url"},
                "response_format": "b64_json",
            }
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        elif source_image_path is not None and source_image_path.exists():
            url = f"{base}/images/edits"
            files = [
                ("model", (None, self.model)),
                ("prompt", (None, prompt)),
                ("image", (source_image_path.name, source_image_path.read_bytes(), "image/png")),
            ]
            response = httpx.post(
                url,
                files=files,
                headers={"Authorization": f"Bearer {self.opencode_api_key}"},
                timeout=timeout_s,
            )
        else:
            url = f"{base}/images/generations"
            payload = {
                "model": self.model,
                "prompt": prompt,
                "n": 1,
                "response_format": "b64_json",
            }
            response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)

        response.raise_for_status()
        body = response.json()
        item = (body.get("data") or [{}])[0]
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"])
        if item.get("url"):
            img_resp = httpx.get(item["url"], timeout=timeout_s)
            img_resp.raise_for_status()
            return img_resp.content
        raise ValueError(f"OpenCode image response missing image payload: {body}")

    def _call_nvidia(
        self,
        prompt: str,
        timeout_s: float = 120.0,
        source_image_path: Optional[Path] = None,
    ) -> bytes:
        """Invoke NVIDIA NIM GenAI REST endpoint (e.g. black-forest-labs/flux-3-image-klein)."""
        model_slug = (self.model or settings.nvidia_image_model).lstrip("/")
        url = f"{settings.nvidia_base_url.rstrip('/')}/{model_slug}"
        low = model_slug.lower()
        headers = {
            "Authorization": f"Bearer {self.nvidia_api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

        if any(tag in low for tag in ("flux-3", "flux-2", "flux.2", "kontext")):
            payload: dict = {
                "prompt": prompt,
                "width": 1024,
                "height": 1024,
                "steps": 50,
            }
            if source_image_path is not None and source_image_path.exists():
                b64_src = base64.b64encode(source_image_path.read_bytes()).decode("ascii")
                payload["image"] = [f"data:image/png;base64,{b64_src}"]
        else:
            payload = {
                "prompt": prompt,
                "mode": "base",
                "cfg_scale": 3.5,
                "width": 1024,
                "height": 1024,
                "steps": 50 if "dev" in low else 4,
            }

        response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        response.raise_for_status()
        body = response.json()
        artifacts = body.get("artifacts") or []
        if artifacts and isinstance(artifacts[0], dict) and artifacts[0].get("base64"):
            return base64.b64decode(artifacts[0]["base64"])
        if body.get("image"):
            return base64.b64decode(body["image"])
        data_items = body.get("data") or []
        if data_items and isinstance(data_items[0], dict):
            if data_items[0].get("b64_json"):
                return base64.b64decode(data_items[0]["b64_json"])
            if data_items[0].get("url"):
                img_resp = httpx.get(data_items[0]["url"], timeout=timeout_s)
                img_resp.raise_for_status()
                return img_resp.content
        raise ValueError(f"NVIDIA NIM image response missing image payload: {body}")

    def _call_cloudflare(
        self,
        prompt: str,
        timeout_s: float = 90.0,
        source_image_path: Optional[Path] = None,
    ) -> bytes:
        """Invoke Cloudflare Workers AI image endpoint (JSON or FLUX.2 multipart) and return image bytes."""
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/run/{self.model}"
        low = (self.model or "").lower()

        if "flux-2" in low:
            files: List[Tuple[str, Tuple[Optional[str], object, Optional[str]]]] = [
                ("prompt", (None, prompt, None)),
                ("width", (None, "768", None)),
                ("height", (None, "768", None)),
            ]
            if "klein" not in low:
                files.append(("steps", (None, "20", None)))
            if source_image_path is not None and source_image_path.exists():
                files.append(
                    ("input_image_0", (source_image_path.name, source_image_path.read_bytes(), "image/png"))
                )
            # Strip None mime fields so httpx encodes plain form parts cleanly
            clean_files = [
                (k, (v[0], v[1]) if v[2] is None else v)
                for k, v in files
            ]
            response = httpx.post(
                url,
                files=clean_files,
                headers={"Authorization": f"Bearer {self.api_token}"},
                timeout=timeout_s,
            )
            response.raise_for_status()
            return self._extract_image_bytes(response)

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        payload: dict = {"prompt": prompt}
        if "flux-1-schnell" in low:
            payload["steps"] = 4
        elif "phoenix" in low:
            payload["width"] = 768
            payload["height"] = 768
            payload["num_steps"] = 25
            payload["negative_prompt"] = DEFAULT_NEGATIVE_PROMPT
        elif "lucid-origin" in low:
            payload["width"] = 768
            payload["height"] = 768
            payload["num_steps"] = 25
        else:
            payload["negative_prompt"] = DEFAULT_NEGATIVE_PROMPT

        response = httpx.post(url, json=payload, headers=headers, timeout=timeout_s)
        response.raise_for_status()
        return self._extract_image_bytes(response)

    @staticmethod
    def _extract_image_bytes(response: httpx.Response) -> bytes:
        """Support both FLUX JSON base64 payloads and SDXL raw binary image responses."""
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            body = response.json()
            b64_data = body.get("result", {}).get("image") or body.get("image")
            if not b64_data:
                raise ValueError(f"Cloudflare JSON response missing image payload: {body}")
            return base64.b64decode(b64_data)
        return response.content

    def _describe_sign(self, s, emphasize: bool = False) -> str:
        """Build a grounded visual clause for a single ClinicalSign from config/signs.json."""
        entry = self._signs_lookup.get(s.sign, {})
        severity = s.severity.value

        if s.laterality and s.laterality.value in ("left", "right") and entry.get("unilateral_prompt"):
            side = s.laterality.value
            opposite = "right" if side == "left" else "left"
            viewer_side = "right" if side == "left" else "left"
            other_viewer = "left" if viewer_side == "right" else "right"
            phrase = entry["unilateral_prompt"].format(side=side, opposite=opposite)
            if ", while " in phrase:
                affected_part, opposite_part = phrase.split(", while ", 1)
                phrase = (
                    f"{affected_part} (on the viewer's {viewer_side} side of the photograph), "
                    f"while {opposite_part} (on the viewer's {other_viewer} side)"
                )
            else:
                phrase = f"{phrase} (affected {side} side is on the viewer's {viewer_side} side of the photograph)"
            desc = f"{severity} {phrase}"
        elif entry.get("visual_prompt"):
            lat_suffix = f" ({s.laterality.value})" if s.laterality else ""
            desc = f"{severity} {entry['visual_prompt']}{lat_suffix}"
        else:
            lat_str = f"on the {s.laterality.value} side" if s.laterality else ""
            desc = f"{severity} {s.sign} affecting {s.region} {lat_str}".strip()

        if emphasize:
            desc = f"CLEARLY VISIBLE, UNMISTAKABLE {desc}"
        return desc

    def _describe_custom_cue(self, cue, emphasize: bool = False) -> str:
        """Build a grounded viewer-perspective visual clause for an open-ended CustomCue."""
        severity = cue.severity.value
        desc = (cue.description or cue.id.replace("_", " ")).strip()
        if cue.laterality and cue.laterality.value in ("left", "right"):
            side = cue.laterality.value
            opposite = "right" if side == "left" else "left"
            viewer_side = "right" if side == "left" else "left"
            other_viewer = "left" if viewer_side == "right" else "right"
            phrase = (
                f"{severity} {desc} on ONLY the patient's {side} side "
                f"(on the viewer's {viewer_side} side of the photograph), "
                f"while the patient's {opposite} side (on the viewer's {other_viewer} side) remains normal"
            )
        elif cue.laterality and cue.laterality.value == "bilateral":
            phrase = f"{severity} {desc} (bilateral)"
        else:
            phrase = f"{severity} {desc}"

        if emphasize:
            phrase = f"CLEARLY VISIBLE, UNMISTAKABLE {phrase}"
        return phrase

    @staticmethod
    def _skin_descriptor(skin_tone_value: str) -> str:
        """Convert Monk Skin Tone ID into visual skin-tone text without leaking the word 'monk'."""
        return MONK_SKIN_DESCRIPTORS.get(
            skin_tone_value,
            "medium warm olive-tan complexion (Fitzpatrick skin type III-IV)",
        )

    def compile_prompt(
        self,
        schema: TraitSchema,
        missing_signs: Optional[list] = None,
        skin_tone_mismatch: bool = False,
    ) -> str:
        """
        Deterministically compiles a clinical photography prompt from TraitSchema using
        grounded visual phrasing from config/signs.json, open-ended custom cues, and Monk-safe skin descriptors.
        """
        missing_set = set(missing_signs or [])
        sign_descriptions = [
            self._describe_sign(s, emphasize=(s.sign in missing_set))
            for s in schema.signs
        ]
        for cue in getattr(schema, "custom_cues", []) or []:
            sign_descriptions.append(self._describe_custom_cue(cue, emphasize=(cue.id in missing_set)))
        signs_text = "; ".join(sign_descriptions) if sign_descriptions else "no acute distress, normal resting expression"

        age_phrase = AGE_PHRASES.get(schema.age.value, f"an {schema.age.value}")
        skin_desc = self._skin_descriptor(schema.skin_tone.value)
        skin_clause = (
            f"IMPORTANT accurate {skin_desc}"
            if (skin_tone_mismatch and getattr(schema, "skin_tone_specified", False))
            else skin_desc
        )

        prompt = (
            f"Frontal headshot portrait photograph of {age_phrase} {schema.sex.value} patient with {skin_clause}, "
            f"wearing a plain light-gray crew-neck t-shirt. "
            f"Plain neutral off-white studio wall background, even soft lighting, centered head-and-shoulders view looking straight at camera. "
            f"Visible clinical signs: {signs_text}. "
            f"Realistic medical reference photography, plain civilian shirt only, no doctor coat, no medical equipment, no unrequested symptoms."
        )
        return prompt

    def _describe_sign_for_edit(self, s) -> str:
        """Build an unambiguous viewer-perspective edit instruction for FLUX.2 image editing."""
        severity = s.severity.value
        if s.laterality and s.laterality.value in ("left", "right"):
            viewer_side = "right" if s.laterality.value == "left" else "left"
            other_side = "left" if viewer_side == "right" else "right"
            if s.sign == "ptosis":
                return (
                    f"{severity} upper eyelid drooping (ptosis) on ONLY the eye on the {viewer_side} side of the image "
                    f"so the eyelid hangs low covering the upper half of the iris and pupil, "
                    f"while keeping the eye on the {other_side} side of the image normally wide open (not drooping)"
                )
            if s.sign == "facial_droop":
                return (
                    f"{severity} downward sagging of ONLY the mouth corner and cheek on the {viewer_side} side of the image "
                    f"with a flattened nasolabial fold, keeping the {other_side} side of the face normal and symmetric"
                )
            if s.sign == "epiphora":
                return (
                    f"{severity} watery tears overflowing from ONLY the lower eyelid on the {viewer_side} side of the image "
                    f"onto the cheek, keeping the {other_side} eye completely dry"
                )
        return self._describe_sign(s, emphasize=True)

    def compile_edit_prompt(
        self,
        schema: TraitSchema,
        missing_signs: Optional[list] = None,
        skin_tone_mismatch: bool = False,
    ) -> str:
        """Compile a targeted image-editing instruction referencing input_image_0 for FLUX.2."""
        missing_set = set(missing_signs or [])
        edits: List[str] = [
            self._describe_sign_for_edit(s)
            for s in schema.signs
            if (not missing_set or s.sign in missing_set)
        ]
        for cue in getattr(schema, "custom_cues", []) or []:
            if not missing_set or cue.id in missing_set:
                edits.append(self._describe_custom_cue(cue, emphasize=True))
        if skin_tone_mismatch and getattr(schema, "skin_tone_specified", False):
            edits.append(f"adjust facial and neck skin tone to match a {self._skin_descriptor(schema.skin_tone.value)}")

        edit_clause = "; ".join(edits) if edits else "preserve all clinical signs accurately"
        return (
            "Edit the patient in image 0 while keeping the exact same person, facial structure, pose, "
            "plain light-gray t-shirt, and neutral off-white studio background. "
            f"Apply these specific visible changes clearly: {edit_clause}. "
            "Do not alter unaffected facial features or the unaffected side of the face."
        )

    def _generate_placeholder_image(self, schema: TraitSchema, output_path: Path, banner: str):
        """Creates an informative mock PNG for offline testing without burning API tokens."""
        img = Image.new("RGB", (512, 512), color=(235, 240, 248))
        draw = ImageDraw.Draw(img)

        draw.rectangle([10, 10, 502, 60], fill=(30, 64, 175))
        draw.text((25, 28), banner, fill=(255, 255, 255))

        y = 85
        tone_tag = schema.skin_tone.value if getattr(schema, "skin_tone_specified", False) else f"{schema.skin_tone.value} (default)"
        draw.text((25, y), f"Demographics: {schema.age.value} | {schema.sex.value} | {tone_tag}", fill=(30, 30, 30))
        y += 35
        draw.text((25, y), "Clinical Signs Rendered:", fill=(30, 30, 30))
        y += 25

        cues = getattr(schema, "custom_cues", []) or []
        if not schema.signs and not cues:
            draw.text((40, y), "- None (Baseline healthy presentation)", fill=(80, 80, 80))
        else:
            for s in schema.signs:
                lat = f" [{s.laterality.value}]" if s.laterality else ""
                draw.text((40, y), f"- {s.sign} ({s.severity.value}, {s.region}){lat}", fill=(180, 20, 20))
                y += 22
            for c in cues:
                lat = f" [{c.laterality.value}]" if c.laterality else ""
                draw.text((40, y), f"- [custom] {c.description[:44]} ({c.severity.value}){lat}", fill=(120, 40, 140))
                y += 22

        draw.ellipse([176, 230, 336, 430], outline=(100, 100, 120), width=3, fill=(224, 186, 155))
        draw.ellipse([210, 300, 235, 320], fill=(255, 255, 255), outline=(50, 50, 50))
        draw.ellipse([277, 300, 302, 320], fill=(255, 255, 255), outline=(50, 50, 50))
        draw.line([230, 385, 282, 385], fill=(160, 80, 80), width=4)

        draw.text((25, 470), "Offline Placeholder — Set CLOUDFLARE_ACCOUNT_ID & CLOUDFLARE_API_TOKEN in .env", fill=(100, 100, 100))
        img.save(output_path, "PNG")
