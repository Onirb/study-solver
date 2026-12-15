"""Tests for LaTeX-safe JSON parsing, local Ollama provider, and free Groq/OpenRouter providers."""

from __future__ import annotations

import json

import httpx
import pytest

from src.ai.providers.factory import resolve_provider_chain
from src.ai.providers.gemini import GeminiProvider
from src.ai.providers.json_utils import parse_llm_json
from src.ai.providers.ollama_provider import OllamaProvider
from src.ai.providers.openai_compat import GroqProvider, OpenRouterProvider
from src.exceptions import ProviderConfigError, ProviderRateLimitError, ProviderTransientError


def test_parse_llm_json_repairs_unescaped_latex_without_breaking_valid_pairs():
    raw_bad_escapes = (
        '{"solved_items": [{"question_id": "3", '
        '"formula_used": "\\frac{\\cos(x) - \\sin(x)}{x^2}", '
        '"single_escaped": "\\frac{u\'v - uv\'}{v^2}", '
        '"steps": ["Domínio: \\mathbb{R} \\setminus \\{0\\}, x \\neq 0, \\times 2", "Linha 1\\nLinha 2"]}], '
        '"extracted_fields": []}'
    )
    parsed = parse_llm_json(raw_bad_escapes)
    item = parsed["solved_items"][0]
    assert item["formula_used"] == r"\frac{\cos(x) - \sin(x)}{x^2}"
    assert item["single_escaped"] == r"\frac{u'v - uv'}{v^2}"
    assert r"\mathbb{R}" in item["steps"][0]
    assert r"\neq" in item["steps"][0]
    assert "Linha 1\nLinha 2" == item["steps"][1]

    # Works end-to-end inside GeminiProvider when model emits unescaped LaTeX
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": raw_bad_escapes}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 25},
            },
        )

    provider = GeminiProvider(
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = provider.invoke(system_prompt="sys", user_prompt="usr")
    assert res.payload["solved_items"][0]["single_escaped"] == r"\frac{u'v - uv'}{v^2}"


def test_ollama_provider_chat_parsing_and_error_mapping():
    captured: list[dict] = []

    def handler_ok(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.read().decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "phi4-mini:3.8b",
                "message": {
                    "role": "assistant",
                    "content": '{"solved_items": [{"question_id": "Q1", "topic": "Derivadas", "statement_summary": "x^2", "steps": ["Usar \\frac{d}{dx}"], "answer_value": "2*x", "confidence": 0.9}], "extracted_fields": []}',
                },
                "prompt_eval_count": 320,
                "eval_count": 90,
            },
        )

    ollama = OllamaProvider(
        base_url="http://127.0.0.1:11434",
        model="phi4-mini:3.8b",
        client=httpx.Client(transport=httpx.MockTransport(handler_ok)),
    )
    assert ollama.supports_images is False
    res = ollama.invoke(system_prompt="sys", user_prompt="usr", images=[("abc", "image/png")])
    assert res.provider == "ollama"
    assert res.model == "phi4-mini:3.8b"
    assert res.input_tokens == 320
    assert res.output_tokens == 90
    assert res.estimated_cost_usd == 0.0
    assert "images" not in captured[0]["messages"][1]
    assert res.payload["solved_items"][0]["steps"][0] == r"Usar \frac{d}{dx}"

    def handler_404(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    missing = OllamaProvider(
        model="missing-model:1b",
        client=httpx.Client(transport=httpx.MockTransport(handler_404)),
    )
    with pytest.raises(ProviderConfigError, match="ollama pull missing-model:1b"):
        missing.invoke(system_prompt="sys", user_prompt="usr")

    def handler_conn(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    offline = OllamaProvider(client=httpx.Client(transport=httpx.MockTransport(handler_conn)))
    with pytest.raises(ProviderTransientError, match="Ollama local indisponível"):
        offline.invoke(system_prompt="sys", user_prompt="usr")


def test_groq_and_openrouter_providers_and_fallback_chain(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderConfigError, match="GROQ_API_KEY"):
        GroqProvider().invoke(system_prompt="sys", user_prompt="usr")

    def handler_groq(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer gsk-test"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"solved_items": [], "extracted_fields": []}'}}],
                "usage": {"prompt_tokens": 110, "completion_tokens": 45},
            },
        )

    groq = GroqProvider(
        api_key="gsk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler_groq)),
    )
    res_g = groq.invoke(system_prompt="sys", user_prompt="usr")
    assert res_g.provider == "groq"
    assert res_g.estimated_cost_usd == 0.0
    assert res_g.input_tokens == 110

    def handler_429(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "rate limit exceeded"}})

    openrouter = OpenRouterProvider(
        api_key="or-test",
        client=httpx.Client(transport=httpx.MockTransport(handler_429)),
    )
    with pytest.raises(ProviderRateLimitError, match="OpenRouter"):
        openrouter.invoke(system_prompt="sys", user_prompt="usr")

    chain = resolve_provider_chain(
        requested_provider="gemini:gemini-3.5-flash-lite",
        requested_chain=[
            "groq:llama-3.3-70b-versatile",
            "openrouter:meta-llama/llama-3.3-70b-instruct:free",
            "ollama:phi4-mini:3.8b",
            "mock",
        ],
        enable_fallback=True,
    )
    assert [(p.name, p.model) for p in chain] == [
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
        ("ollama", "phi4-mini:3.8b"),
        ("mock", "mock-physics-math-v2"),
    ]
