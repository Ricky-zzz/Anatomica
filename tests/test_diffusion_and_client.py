import base64
import httpx
from config.settings import is_configured_secret
from src.renderers.diffusion import DiffusionRenderer
from src.schema.trait_schema import (
    AgeGroup,
    ClinicalSign,
    Laterality,
    MonkSkinTone,
    Severity,
    Sex,
    TraitSchema,
)
from src.utils.llm_client import fetch_opencode_models, get_available_llm_models, parse_json_response


def test_is_configured_secret():
    assert not is_configured_secret("")
    assert not is_configured_secret("your_gemini_api_key_here")
    assert not is_configured_secret("YOUR_CLOUDFLARE_TOKEN_HERE")
    assert is_configured_secret("sk-live-real-token-12345")


def test_parse_json_response_strips_markdown_fences():
    fenced = '```json\n{"sex": "female", "signs": []}\n```'
    parsed = parse_json_response(fenced)
    assert parsed == {"sex": "female", "signs": []}


def test_compile_prompt_uses_grounded_clinical_and_unilateral_phrasing():
    renderer = DiffusionRenderer(provider="offline")
    schema = TraitSchema(
        sex=Sex.FEMALE,
        age=AgeGroup.GERIATRIC,
        skin_tone=MonkSkinTone.MONK_05,
        signs=[
            ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera"),
            ClinicalSign(
                sign="ptosis",
                severity=Severity.SEVERE,
                region="eyelid",
                laterality=Laterality.LEFT,
            ),
        ],
    )
    prompt = renderer.compile_prompt(schema)

    assert "scleral icterus" in prompt
    assert "left upper eyelid" in prompt
    assert "right eye remains normally open" in prompt
    assert "viewer's right side" in prompt
    assert "Fitzpatrick skin type IV" in prompt
    assert "monk" not in prompt.lower()


def test_compile_edit_prompt_references_image_0_and_missing_signs():
    renderer = DiffusionRenderer(provider="offline", model="@cf/black-forest-labs/flux-2-klein-9b")
    schema = TraitSchema(
        sex=Sex.MALE,
        age=AgeGroup.GERIATRIC,
        skin_tone=MonkSkinTone.MONK_05,
        signs=[
            ClinicalSign(sign="jaundice", severity=Severity.MODERATE, region="sclera"),
            ClinicalSign(sign="pallor", severity=Severity.MODERATE, region="lips"),
            ClinicalSign(sign="ptosis", severity=Severity.SEVERE, region="eyelid", laterality=Laterality.LEFT),
        ],
    )
    edit_prompt = renderer.compile_edit_prompt(schema, missing_signs=["jaundice", "ptosis"], skin_tone_mismatch=True)
    assert "image 0" in edit_prompt
    assert "scleral icterus" in edit_prompt
    assert "right side of the image" in edit_prompt
    assert "pallor" not in edit_prompt.lower()
    assert "monk" not in edit_prompt.lower()


def test_cloudflare_flux2_multipart_and_edit_image(monkeypatch, tmp_path):
    captured = {}

    def fake_post(url, files=None, headers=None, timeout=None):
        captured["url"] = url
        captured["files"] = files
        encoded = base64.b64encode(b"flux2-png").decode("ascii")
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            json={"result": {"image": encoded}, "success": True},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    src_img = tmp_path / "attempt1.png"
    src_img.write_bytes(b"fake-src-png")

    renderer = DiffusionRenderer(
        account_id="acct_123",
        api_token="tok_123",
        model="@cf/black-forest-labs/flux-2-klein-9b",
        provider="cloudflare",
    )
    assert renderer.supports_image_edit is True
    data = renderer._call_cloudflare("edit yellow eyes", source_image_path=src_img)
    assert data == b"flux2-png"
    keys = [k for k, _ in captured["files"]]
    assert "prompt" in keys
    assert "input_image_0" in keys
    assert "steps" not in keys


def test_cloudflare_extract_image_bytes_json_base64():
    raw = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    encoded = base64.b64encode(raw).decode("ascii")
    response = httpx.Response(
        status_code=200,
        headers={"content-type": "application/json"},
        json={"result": {"image": encoded}, "success": True},
    )
    assert DiffusionRenderer._extract_image_bytes(response) == raw


def test_cloudflare_extract_image_bytes_raw_binary():
    raw = b"\x89PNG\r\n\x1a\nraw-sdxl-bytes"
    response = httpx.Response(
        status_code=200,
        headers={"content-type": "image/png"},
        content=raw,
    )
    assert DiffusionRenderer._extract_image_bytes(response) == raw


def test_cloudflare_flux_payload_uses_steps_not_num_steps(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        encoded = base64.b64encode(b"png-data").decode("ascii")
        return httpx.Response(
            status_code=200,
            headers={"content-type": "application/json"},
            json={"result": {"image": encoded}, "success": True},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    renderer = DiffusionRenderer(
        account_id="acct_123",
        api_token="tok_123",
        model="@cf/black-forest-labs/flux-1-schnell",
        provider="cloudflare",
    )
    data = renderer._call_cloudflare("clinical face portrait")
    assert data == b"png-data"
    assert captured["json"]["steps"] == 4
    assert "num_steps" not in captured["json"]


def test_fetch_opencode_models_filters_chat_completions_and_free(monkeypatch):
    from config.settings import settings

    monkeypatch.setattr(settings, "opencode_api_key", "oc_sk_test_123456")
    monkeypatch.setattr(settings, "opencode_base_url", "https://opencode.ai/inference/openai/v1")
    monkeypatch.setattr(settings, "opencode_model", "deepseek-v4.1-flash")

    sample_payload = {
        "data": [
            {"id": "text-embedding-3-small", "type": "embedding", "api": {"embeddings": {}}, "modalities": {"input": ["text"]}},
            {"id": "deepseek-v4.1-flash-free", "type": "chat", "api": {"chat-completions": {}}, "modalities": {"input": ["text", "image/png"]}},
            {"id": "gemini-4-argon", "type": "chat", "api": {"interactions": {}}, "modalities": {"input": ["text", "image/png"]}},
            {"id": "glm-5.3", "type": "chat", "api": {"chat-completions": {}}, "modalities": {"input": ["text"]}},
            {"id": "deepseek-v4.1-flash", "name": "DeepSeek V4.1 Flash 1017", "type": "chat", "api": {"chat-completions": {}}, "modalities": {"input": ["text", "image/png"]}},
        ]
    }

    def fake_get(url, headers=None, timeout=None):
        return httpx.Response(status_code=200, json=sample_payload, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    models = fetch_opencode_models()
    ids = [m["id"] for m in models]
    assert ids == ["deepseek-v4.1-flash", "glm-5.3"]
    assert models[0]["vision"] is True
    assert models[1]["vision"] is False


def test_verifier_normalizes_dict_and_string_sign_lists():
    from src.agents.verifier import _normalize_sign_list, _sanitize_report

    raw = [
        "jaundice",
        {"sign": "ptosis", "laterality": "left"},
        {"id": "pallor"},
        "jaundice",
        "",
        None,
    ]
    assert _normalize_sign_list(raw) == ["jaundice", "ptosis", "pallor"]

    # Disjointness + omitted expected ID + rubric plausibility cap when signs are missing
    sanitized = _sanitize_report(
        {
            "present_signs": ["jaundice", "ptosis"],
            "missing_signs": ["ptosis"],
            "extra_signs": [],
            "plausibility_score_1_to_5": 5,
            "notes": "Good — mostly accurate.",
        },
        expected_ids=["jaundice", "ptosis", "pallor"],
    )
    assert sanitized["present_signs"] == ["jaundice"]
    assert sanitized["missing_signs"] == ["ptosis", "pallor"]
    assert sanitized["plausibility_score_1_to_5"] == 2
    assert "—" not in sanitized["notes"]

    perfect = _sanitize_report(
        {
            "present_signs": ["jaundice", "ptosis"],
            "missing_signs": [],
            "extra_signs": [],
            "plausibility_score_1_to_5": 5,
        },
        expected_ids=["jaundice", "ptosis"],
    )
    assert perfect["plausibility_score_1_to_5"] == 5


def test_fetch_opencode_models_includes_generate_content_models(monkeypatch):
    from config.settings import settings

    monkeypatch.setattr(settings, "opencode_api_key", "oc_sk_test_123456")
    monkeypatch.setattr(settings, "opencode_base_url", "https://opencode.ai/inference/openai/v1")

    sample_payload = {
        "data": [
            {
                "id": "gemini-4-argon",
                "name": "Gemini 4 Argon",
                "type": "chat",
                "api": {"generate-content": {"base_url": "https://opencode.ai/inference/google/v1beta"}},
                "modalities": {"input": ["text", "image/png"]},
                "capabilities": {"temperature": False},
            }
        ]
    }
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, headers=None, timeout=None: httpx.Response(
            status_code=200, json=sample_payload, request=httpx.Request("GET", url)
        ),
    )
    models = fetch_opencode_models()
    assert [m["id"] for m in models] == ["gemini-4-argon"]
    assert models[0]["vision"] is True
    assert models[0]["api_type"] == "generate-content"


def test_generate_json_text_opencode_google_generate_content(monkeypatch):
    from config.settings import settings
    from src.utils.llm_client import generate_json_text_with_meta

    monkeypatch.setattr(settings, "opencode_api_key", "oc_sk_test_123456")
    monkeypatch.setattr(settings, "opencode_base_url", "https://opencode.ai/inference/openai/v1")
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "thinking...", "thought": True},
                                {"text": '{"sex":"male"}'},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    res = generate_json_text_with_meta(
        prompt="elderly male",
        provider="opencode",
        model_override="gemini-4-argon",
        temperature=0.1,
    )
    assert res is not None
    assert res.data == {"sex": "male"}
    assert res.total_tokens == 15
    assert "gemini-4-argon:generateContent" in captured["url"]
    assert "temperature" not in captured["json"]["generationConfig"]


def test_opencode_nano_banana_and_grok_image_calls(monkeypatch, tmp_path):
    calls = []

    def fake_post(url, json=None, files=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json})
        if "generateContent" in url:
            b64 = base64.b64encode(b"banana-png").decode("ascii")
            return httpx.Response(
                status_code=200,
                json={"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64}}]}}]},
                request=httpx.Request("POST", url),
            )
        b64 = base64.b64encode(b"grok-png").decode("ascii")
        return httpx.Response(
            status_code=200,
            json={"data": [{"b64_json": b64}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    src = tmp_path / "src.png"
    src.write_bytes(b"src-img")

    nb = DiffusionRenderer(provider="opencode", model="gemini-nano-banana-2.1", opencode_api_key="oc_sk_123")
    assert nb._call_opencode_image("portrait", source_image_path=src) == b"banana-png"
    assert "gemini-nano-banana-2.1:generateContent" in calls[-1]["url"]
    assert len(calls[-1]["json"]["contents"][0]["parts"]) == 2

    gk = DiffusionRenderer(provider="opencode", model="grok-imagine-image-2.0", opencode_api_key="oc_sk_123")
    assert gk._call_opencode_image("portrait") == b"grok-png"
    assert calls[-1]["url"].endswith("/xai/v1/images/generations")
    assert gk._call_opencode_image("edit", source_image_path=src) == b"grok-png"
    assert calls[-1]["url"].endswith("/xai/v1/images/edits")


def test_nvidia_nim_flux3_klein_generate_and_edit(monkeypatch, tmp_path):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        b64 = base64.b64encode(b"nvidia-png").decode("ascii")
        return httpx.Response(
            status_code=200,
            json={"artifacts": [{"base64": b64}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    src = tmp_path / "src.png"
    src.write_bytes(b"src-img")

    nv = DiffusionRenderer(
        provider="nvidia",
        model="black-forest-labs/flux-3-image-klein",
        nvidia_api_key="nvapi-test-123",
    )
    assert nv.supports_image_edit is True
    assert nv._call_nvidia("clinical portrait") == b"nvidia-png"
    assert calls[-1]["url"].endswith("/black-forest-labs/flux-3-image-klein")
    assert "image" not in calls[-1]["json"]

    assert nv._call_nvidia("edit ptosis", source_image_path=src) == b"nvidia-png"
    assert calls[-1]["json"]["image"][0].startswith("data:image/png;base64,")


def test_gemini_image_generate_and_edit(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import google.genai as genai_mod

    calls = []

    class FakeModels:
        def generate_content(self, model=None, contents=None, config=None):
            calls.append({"model": model, "contents": contents, "config": config})
            part = SimpleNamespace(inline_data=SimpleNamespace(data=b"gemini-png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeClient:
        def __init__(self, api_key=None):
            self.api_key = api_key
            self.models = FakeModels()

    monkeypatch.setattr(genai_mod, "Client", FakeClient)
    src = tmp_path / "src.png"
    src.write_bytes(b"src-img")

    gm = DiffusionRenderer(
        provider="gemini",
        model="gemini-2.5-flash-image",
        gemini_api_key="AIzaSyTestKey123456",
    )
    assert gm._is_configured() is True
    assert gm.supports_image_edit is True
    assert gm._call_gemini("clinical portrait") == b"gemini-png"
    assert calls[-1]["model"] == "gemini-2.5-flash-image"
    assert len(calls[-1]["contents"]) == 1

    assert gm._call_gemini("edit ptosis", source_image_path=src) == b"gemini-png"
    assert len(calls[-1]["contents"]) == 2
    assert calls[-1]["config"].image_config.image_size == "1K"
    assert calls[-1]["config"].image_config.aspect_ratio == "1:1"


def test_gemini_image_size_normalization_and_fallback(monkeypatch):
    from types import SimpleNamespace
    import google.genai as genai_mod
    from config.settings import settings

    assert DiffusionRenderer._normalize_gemini_image_size("0.5K") == "512"
    assert DiffusionRenderer._normalize_gemini_image_size("512px") == "512"
    assert DiffusionRenderer._normalize_gemini_image_size("1k") == "1K"

    calls = []

    class FakeModels:
        def generate_content(self, model=None, contents=None, config=None):
            calls.append(config)
            img_cfg = getattr(config, "image_config", None)
            if img_cfg is not None and getattr(img_cfg, "image_size", None) == "512":
                raise ValueError("INVALID_ARGUMENT: image_size 512 is not supported by this model")
            part = SimpleNamespace(inline_data=SimpleNamespace(data=b"fallback-png"))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    class FakeClient:
        def __init__(self, api_key=None):
            self.models = FakeModels()

    monkeypatch.setattr(genai_mod, "Client", FakeClient)
    monkeypatch.setattr(settings, "gemini_image_size", "0.5K")

    gm = DiffusionRenderer(
        provider="gemini",
        model="gemini-nano-banana-3",
        gemini_api_key="AIzaSyTestKey123456",
    )
    assert gm._call_gemini("clinical portrait") == b"fallback-png"
    assert len(calls) == 2
    assert calls[0].image_config.image_size == "512"
    assert calls[0].image_config.aspect_ratio == "1:1"
    assert calls[1].image_config is None

    # gemini-3.1-flash-lite-image clamps 0.5K -> 1K up front so it never hits the 400 retry.
    calls.clear()
    lite = DiffusionRenderer(
        provider="gemini",
        model="gemini-3.1-flash-lite-image",
        gemini_api_key="AIzaSyTestKey123456",
    )
    assert lite._call_gemini("clinical portrait") == b"fallback-png"
    assert len(calls) == 1
    assert calls[0].image_config.image_size == "1K"
    assert calls[0].image_config.aspect_ratio == "1:1"


def test_gemini_llm_models_and_override_fallback(monkeypatch):
    from config.settings import settings
    from src.utils.llm_client import _resolve_gemini_model, fetch_gemini_models

    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-4-hydrogen")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    models = get_available_llm_models()
    assert models[0]["id"] == "gemini-4-hydrogen"
    assert any(m["id"] == "gemini-4-neon" for m in models)

    assert _resolve_gemini_model("glm-5.3-flash") == "gemini-4-hydrogen"
    assert _resolve_gemini_model("gemini-4-carbon") == "gemini-4-carbon"

    monkeypatch.setattr(settings, "gemini_api_key", "AIzaSyLiveKey12345")
    sample_gemini = {
        "models": [
            {"name": "models/gemini-2.5-flash-image", "displayName": "Nano Banana", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/text-embedding-004", "displayName": "Embed", "supportedGenerationMethods": ["embedContent"]},
            {"name": "models/gemini-4-neon", "displayName": "Gemini 4 Neon", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-4-hydrogen", "displayName": "Gemini 4 Hydrogen", "supportedGenerationMethods": ["generateContent"]},
        ]
    }
    monkeypatch.setattr(
        httpx,
        "get",
        lambda url, params=None, timeout=None: httpx.Response(
            status_code=200, json=sample_gemini, request=httpx.Request("GET", url)
        ),
    )
    live_models = fetch_gemini_models()
    assert [m["id"] for m in live_models] == ["gemini-4-hydrogen", "gemini-4-neon"]


def test_gemini_transient_503_fallback_and_clean_verifier_note(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    import google.genai as genai_mod
    from config.settings import settings
    from src.agents.verifier import VerifierAgent
    from src.utils.llm_client import generate_json_text_with_meta, generate_json_vision_with_meta

    tried_models = []

    class FakeModels:
        def generate_content(self, model=None, contents=None, config=None):
            tried_models.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
            return SimpleNamespace(
                text='{"ok": true}',
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
            )

    class FakeClient:
        def __init__(self, api_key=None):
            self.models = FakeModels()

    monkeypatch.setattr(genai_mod, "Client", FakeClient)
    monkeypatch.setattr(settings, "gemini_api_key", "AIzaSyLiveKey12345")

    text_res = generate_json_text_with_meta(
        prompt="parse test",
        provider="gemini",
        model_override="gemini-4-hydrogen",
    )
    assert text_res is not None
    assert text_res.data == {"ok": True}
    assert text_res.model == "gemini-3.8-flash"
    assert tried_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]

    tried_models.clear()
    img_path = tmp_path / "face.png"
    Image.new("RGB", (64, 64), color=(180, 140, 120)).save(img_path)

    vlm_res = generate_json_vision_with_meta(
        image_path=img_path,
        prompt="verify test",
        provider="gemini",
        model_override="gemini-4-hydrogen",
    )
    assert vlm_res is not None
    assert vlm_res.data == {"ok": True}
    assert vlm_res.model == "gemini-3.8-flash"
    assert tried_models == ["gemini-4-hydrogen", "gemini-3.8-flash"]

    # Ensure fallback mock notes never leak raw API error payloads to the UI
    agent = VerifierAgent(provider="offline")
    schema = TraitSchema(sex="male", age="geriatric", skin_tone="monk_5", signs=[])
    report = agent._mock_verify(schema, error="503 UNAVAILABLE. {'error': {'code': 503}}")
    assert "503" not in report["notes"]
    assert "UNAVAILABLE" not in report["notes"]
