"""Tests for auto provider routing, tolerant payload coercion, Ollama schema/options, and safe schema error logs."""

from __future__ import annotations

import base64
import io
import json

import httpx

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.providers.factory import build_auto_provider_specs, resolve_provider_chain
from src.ai.providers.mock import MockLLMProvider
from src.ai.providers.ollama_provider import OllamaProvider, build_ollama_json_schema, probe_ollama
from src.ai.router import route_with_fallback
from src.ai.schemas import PipelineRequest, SolvedItem
from src.handlers.default_pipeline import _normalize_chunk_payload, _validate_chunk_payload, run_pipeline
from src.services.cost_tracker import CostTracker
from src.services.logger import SafeJsonLogger


def test_solved_item_and_payload_coercion_handles_local_model_quirks():
    raw_payload = {
        "questions": [
            {
                "id": None,
                "subject": "Cálculo 2",
                "question": "Calcule Gx(1,2) para G(x,y) = x^2 y^3 - 2xy",
                "formula_used": "null",
                "numeric_expression": "2*1*(2**3) - 2*2",
                "steps": "1. Derivar em x\n2. Substituir (1,2)",
                "answer": "12",
                "unit": "adimensional",
                "confidence": "92%",
                "cited_entry_ids": None,
            }
        ],
        "extracted_fields": None,
    }
    normalized = _normalize_chunk_payload(raw_payload)
    _validate_chunk_payload(normalized)
    item = SolvedItem.model_validate(normalized["solved_items"][0])
    assert item.question_id == "Q1"
    assert item.topic == "Cálculo 2"
    assert item.formula_used is None
    assert item.unit is None
    assert item.confidence == 0.92
    assert item.answer_value == 12.0
    assert item.steps == ["1. Derivar em x", "2. Substituir (1,2)"]
    assert item.cited_entry_ids == []

    # Oversized unit / formula strings are truncated rather than dropping the whole batch
    long_item = SolvedItem(
        question_id="Q2",
        topic="Física",
        statement_summary="Velocidade",
        steps=["v = 10 m/s"],
        answer_value=10.0,
        unit="metros por segundo ao quadrado elevado a muita coisa",
        confidence=None,
    )
    assert len(long_item.unit) == 32
    assert long_item.confidence == 0.8


def test_build_auto_provider_specs_omits_unconfigured_cloud_providers(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    monkeypatch.setattr("src.ai.providers.factory.probe_ollama", lambda: (False, []))
    assert build_auto_provider_specs() == ["mock"]

    monkeypatch.setattr("src.ai.providers.factory.probe_ollama", lambda: (True, ["phi4-mini:3.8b"]))
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-gem")
    specs = build_auto_provider_specs()
    assert specs == [
        "gemini:gemini-3.5-flash-lite",
        "gemini:gemini-3.1-flash-lite",
        "ollama:phi4-mini:3.8b",
        "mock",
    ]
    assert all(not s.startswith("groq") for s in specs)

    chain = resolve_provider_chain(requested_provider="auto", enable_fallback=True)
    assert [(p.name, p.model) for p in chain] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("ollama", "phi4-mini:3.8b"),
        ("mock", "mock-physics-math-v2"),
    ]


def test_ollama_provider_sends_schema_num_ctx_and_probe():
    captured_req: dict = {}

    def handler_chat(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "phi4-mini:3.8b"}]})
        captured_req.update(json.loads(request.read().decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "phi4-mini:3.8b",
                "message": {
                    "role": "assistant",
                    "content": '{"solved_items":[{"question_id":"Q1","topic":"Derivadas","statement_summary":"x^2","steps":["d/dx(x^2)=2x"],"answer_value":"2*x","confidence":0.95}],"extracted_fields":[]}',
                },
                "prompt_eval_count": 200,
                "eval_count": 65,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler_chat))
    online, models = probe_ollama("http://127.0.0.1:11434", client=client)
    assert online is True
    assert models == ["phi4-mini:3.8b"]

    provider = OllamaProvider(model="phi4-mini:3.8b", client=client)
    assert provider.default_timeout_s == 180.0
    res = provider.invoke(system_prompt="sys", user_prompt="usr")
    assert res.payload["solved_items"][0]["answer_value"] == "2*x"
    assert captured_req["options"]["num_ctx"] == 8192
    assert captured_req["options"]["num_predict"] == 4096
    assert captured_req["format"] == build_ollama_json_schema()


def test_schema_validation_error_detail_logged_safely_without_user_text():
    class BadSchemaProvider(BaseLLMProvider):
        name = "bad_local"
        model = "bad-1b"
        supports_images = False
        default_timeout_s = 120.0

        def invoke(self, *, system_prompt, user_prompt, images=None, timeout_s=60.0, response_schema=None):
            _ = (system_prompt, user_prompt, images, timeout_s, response_schema)
            return LLMResult(provider=self.name, model=self.model, payload={"solved_items": "SECRET_USER_TEXT_LEAK"})

    stream = io.StringIO()
    logger = SafeJsonLogger(request_id="req-safe", stream=stream)
    tracker = CostTracker(request_id="req-safe")
    res, fb_used = route_with_fallback(
        providers=[BadSchemaProvider(), MockLLMProvider()],
        system_prompt="sys",
        user_prompt="Calcule a derivada de f(x) = 3*x^4 em x = 2.",
        cost_tracker=tracker,
        logger=logger,
        payload_validator=_validate_chunk_payload,
    )
    assert fb_used is True
    assert res.provider == "mock"
    log_text = stream.getvalue()
    assert "SECRET_USER_TEXT_LEAK" not in log_text
    assert '"error_detail": "invalid_list_field"' in log_text

    # Single-object payload normalization also passes end-to-end
    class SingleItemProvider(BaseLLMProvider):
        name = "single"
        model = "single-1b"

        def invoke(self, *, system_prompt, user_prompt, images=None, timeout_s=60.0, response_schema=None):
            _ = (system_prompt, user_prompt, images, timeout_s, response_schema)
            return LLMResult(
                provider=self.name,
                model=self.model,
                payload={
                    "statement_summary": "Energia",
                    "numeric_expression": "0.5 * 4 * (5**2)",
                    "answer": 50,
                    "steps": ["K = mv^2/2 = 50 J"],
                },
            )

    req = PipelineRequest(
        filename="energia.md",
        content_base64=base64.b64encode(b"Calcule K").decode("ascii"),
        cost_db_path="none",
        output_format="none",
    )
    out = run_pipeline(req, providers=[SingleItemProvider()])
    assert out.solved_items[0].answer_value == 50.0
    assert out.solved_items[0].verification_status == "verified"
