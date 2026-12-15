"""Tests for resilient LLM router: retry, fallback, timeout cutoff, and explicit selection."""

from __future__ import annotations

from io import StringIO
import base64
import json

import httpx
import pytest

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.providers.factory import resolve_provider_chain
from src.ai.providers.gemini import GeminiProvider, build_gemini_response_schema
from src.ai.router import route_with_fallback
from src.ai.schemas import PipelineRequest
from src.exceptions import (
    PipelineTimeoutError,
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTransientError,
    SchemaValidationError,
)
from src.handlers.default_pipeline import run_pipeline
from src.services.cost_tracker import CostTracker
from src.services.logger import SafeJsonLogger


class FlakyRateLimitProvider(BaseLLMProvider):
    name = "gemini"
    model = "gemini-test"

    def __init__(self, fail_times: int = 1):
        self.fail_times = fail_times
        self.calls = 0

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderRateLimitError("429")
        return LLMResult(provider=self.name, model=self.model, payload={"solved_items": [], "extracted_fields": []})


class AuthFailProvider(BaseLLMProvider):
    name = "gemini"
    model = "gemini-auth-fail"

    def __init__(self):
        self.calls = 0

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        self.calls += 1
        raise ProviderAuthError("401")


class SchemaFailProvider(BaseLLMProvider):
    name = "openai"
    model = "openai-bad-json"

    def __init__(self):
        self.calls = 0

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        self.calls += 1
        raise SchemaValidationError("bad schema")


class OkProvider(BaseLLMProvider):
    def __init__(self, name: str = "openai"):
        self.name = name
        self.model = f"{name}-ok"

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        return LLMResult(provider=self.name, model=self.model, payload={"solved_items": [], "extracted_fields": []})


def test_retry_once_on_429_and_succeed():
    p1 = FlakyRateLimitProvider(fail_times=1)
    tracker = CostTracker()
    logger = SafeJsonLogger(request_id="req-1", stream=StringIO())
    res, fb = route_with_fallback(
        providers=[p1, OkProvider("openai")],
        system_prompt="sys",
        user_prompt="usr",
        retry_delay_s=0.0,
        cost_tracker=tracker,
        logger=logger,
    )
    assert p1.calls == 2
    assert res.provider == "gemini"
    assert fb is False
    assert len(tracker.calls) == 2


def test_immediate_fallback_on_401_and_schema_error():
    p1 = AuthFailProvider()
    p2 = SchemaFailProvider()
    p3 = OkProvider("mock")
    tracker = CostTracker()
    logger = SafeJsonLogger(request_id="req-2", stream=StringIO())

    res, fb = route_with_fallback(
        providers=[p1, p2, p3],
        system_prompt="sys",
        user_prompt="usr",
        retry_delay_s=0.0,
        cost_tracker=tracker,
        logger=logger,
    )
    assert p1.calls == 1
    assert p2.calls == 1
    assert res.provider == "mock"
    assert fb is True
    assert len(tracker.calls) == 3


def test_timeout_cutoff_aborts_chain():
    tracker = CostTracker()
    logger = SafeJsonLogger(request_id="req-3", stream=StringIO())
    with pytest.raises(PipelineTimeoutError):
        route_with_fallback(
            providers=[OkProvider("gemini")],
            system_prompt="sys",
            user_prompt="usr",
            deadline_monotonic=0.0,  # already expired
            cost_tracker=tracker,
            logger=logger,
        )


def test_gemini_provider_normalizes_model_uses_header_and_surfaces_404_detail():
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if "missing-model" in request.url.path:
            return httpx.Response(
                404,
                json={"error": {"message": "models/missing-model is not found for API version v1beta"}},
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '```json\n{"solved_items": [], "extracted_fields": []}\n```'}]}}
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30},
            },
        )

    client_ok = httpx.Client(transport=httpx.MockTransport(handler))
    ok_provider = GeminiProvider(api_key="dummy-key", model="models/gemini-flash-latest", client=client_ok)
    res = ok_provider.invoke(system_prompt="sys", user_prompt="usr")
    assert ok_provider.model == "gemini-flash-latest"
    assert res.payload == {"solved_items": [], "extracted_fields": []}
    assert res.input_tokens == 120 and res.output_tokens == 30
    assert seen_requests[0].url.path == "/v1beta/models/gemini-flash-latest:generateContent"
    assert b"key=" not in seen_requests[0].url.query
    assert seen_requests[0].headers.get("x-goog-api-key") == "dummy-key"

    client_404 = httpx.Client(transport=httpx.MockTransport(handler))
    bad_provider = GeminiProvider(api_key="dummy-key", model="missing-model", client=client_404)
    with pytest.raises(ProviderAuthError, match="models/missing-model is not found"):
        bad_provider.invoke(system_prompt="sys", user_prompt="usr")


def test_gemini_response_schema_flag_and_503_detail():
    captured_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.read().decode("utf-8")))
        if len(captured_bodies) == 3:
            return httpx.Response(503, json={"error": {"message": "This model is currently experiencing high demand."}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"solved_items": [], "extracted_fields": []}'}]}}],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GeminiProvider(api_key="dummy-key", model="gemini-flash-latest", client=client)

    # Without schema
    provider.invoke(system_prompt="sys", user_prompt="usr", response_schema=None)
    assert "responseSchema" not in captured_bodies[0]["generationConfig"]

    # With dynamic 0..N array schema
    schema = build_gemini_response_schema("physics_math_solver")
    provider.invoke(system_prompt="sys", user_prompt="usr", response_schema=schema)
    gen_cfg = captured_bodies[1]["generationConfig"]
    assert gen_cfg["responseSchema"]["properties"]["solved_items"]["type"] == "ARRAY"

    # 503 safe detail
    with pytest.raises(ProviderTransientError, match="experiencing high demand"):
        provider.invoke(system_prompt="sys", user_prompt="usr", response_schema=schema)


def test_resolve_provider_chain_supports_provider_model_specs_and_deduplicates():
    chain = resolve_provider_chain(
        requested_provider="gemini:gemini-3.5-flash-lite",
        requested_chain=[
            "gemini:gemini-3.1-flash-lite",
            "gemini:gemini-3.5-flash-lite",
            "openai:gpt-4.1-mini",
            "mock:mock-custom",
        ],
        enable_fallback=True,
    )
    pairs = [(p.name, p.model) for p in chain]
    assert pairs == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("gemini", "gemini-3.1-flash-lite"),
        ("openai", "gpt-4.1-mini"),
        ("mock", "mock-custom"),
    ]


class _InvalidPydanticPayloadProvider(BaseLLMProvider):
    name = "gemini"
    model = "gemini-3.5-flash-lite"

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        # Valid JSON object, but confidence=9.9 violates SolvedItem (<= 1.0)
        return LLMResult(
            provider=self.name,
            model=self.model,
            payload={
                "solved_items": [
                    {
                        "question_id": "Q1",
                        "topic": "Derivada",
                        "statement_summary": "Enunciado",
                        "answer_value": 10.0,
                        "confidence": 9.9,
                    }
                ],
                "extracted_fields": [],
            },
            input_tokens=50,
            output_tokens=20,
        )


def test_run_pipeline_falls_back_to_next_model_when_pydantic_schema_fails():
    req = PipelineRequest(
        filename="questao.md",
        content_base64=base64.b64encode("Calcule m = 4 kg e v = 5 m/s.".encode("utf-8")).decode("ascii"),
        provider="gemini:gemini-3.5-flash-lite",
    )
    fallback_provider = OkProvider("gemini")
    fallback_provider.model = "gemini-3.1-flash-lite"
    # Provide valid SolvedItem on fallback model
    def valid_invoke(*, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        return LLMResult(
            provider="gemini",
            model="gemini-3.1-flash-lite",
            payload={
                "solved_items": [
                    {
                        "question_id": "Q1",
                        "topic": "Física · Energia Cinética",
                        "statement_summary": "m=4 kg, v=5 m/s",
                        "numeric_expression": "0.5 * 4 * (5**2)",
                        "steps": ["0.5 * 4 * 25 = 50"],
                        "answer_value": 50.0,
                        "unit": "J",
                        "confidence": 0.95,
                    }
                ],
                "extracted_fields": [],
            },
            input_tokens=80,
            output_tokens=30,
        )

    fallback_provider.invoke = valid_invoke  # type: ignore[method-assign]
    res = run_pipeline(req, providers=[_InvalidPydanticPayloadProvider(), fallback_provider], retry_delay_s=0.0)
    assert res.provider_used == "gemini"
    assert res.model_used == "gemini-3.1-flash-lite"
    assert res.costs.fallback_used is True
    assert len(res.costs.calls) == 2
    assert res.costs.calls[0].error_code == "SCHEMA_VALIDATION_ERROR"
    assert res.costs.calls[1].status == "ok"
    assert res.solved_items[0].answer_value == 50.0
    assert res.solved_items[0].verification_status == "verified"
