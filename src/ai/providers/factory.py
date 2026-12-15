"""Provider factory and multi-model fallback chain resolution (`provider`, `provider:model`, or `auto`)."""

from __future__ import annotations

import os
from typing import Any

from src.ai.providers.base import BaseLLMProvider
from src.ai.providers.gemini import GeminiProvider
from src.ai.providers.mock import MockLLMProvider
from src.ai.providers.ollama_provider import OllamaProvider, probe_ollama
from src.ai.providers.openai_compat import GroqProvider, OpenRouterProvider
from src.ai.providers.openai_provider import OpenAIProvider
from src.exceptions import ProviderConfigError

PROVIDER_REGISTRY: dict[str, type[BaseLLMProvider]] = {
    "mock": MockLLMProvider,
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
    "groq": GroqProvider,
    "openrouter": OpenRouterProvider,
}


def discover_available_providers(*, probe_ollama_live: bool = True) -> dict[str, Any]:
    """Discovers locally running Ollama models and cloud providers with configured API keys (never exposing keys)."""
    has_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    has_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    has_openrouter = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    has_openai = bool(os.getenv("OPENAI_API_KEY", "").strip())

    ollama_online = False
    ollama_models: list[str] = []
    if probe_ollama_live:
        ollama_online, ollama_models = probe_ollama()

    preferred_ollama_model = os.getenv("OLLAMA_MODEL", "").strip() or (
        ollama_models[0] if ollama_models else "phi4-mini:3.8b"
    )
    ollama_spec = f"ollama:{preferred_ollama_model}"

    entries: list[dict[str, Any]] = []
    if ollama_online:
        entries.append(
            {
                "id": ollama_spec,
                "label": f"Ollama local ({preferred_ollama_model})",
                "configured": True,
            }
        )
    if has_gemini:
        entries.append(
            {
                "id": "gemini:gemini-3.5-flash-lite",
                "label": "Gemini 3.5 Flash-Lite",
                "configured": True,
            }
        )
        entries.append(
            {
                "id": "gemini:gemini-3.1-flash-lite",
                "label": "Gemini 3.1 Flash-Lite",
                "configured": True,
            }
        )
    if has_groq:
        entries.append(
            {
                "id": "groq:llama-3.3-70b-versatile",
                "label": "Groq Llama 3.3 70B (API grátis)",
                "configured": True,
            }
        )
    if has_openrouter:
        entries.append(
            {
                "id": "openrouter:meta-llama/llama-3.3-70b-instruct:free",
                "label": "OpenRouter Llama 3.3 70B (API grátis)",
                "configured": True,
            }
        )
    if has_openai:
        entries.append(
            {
                "id": "openai:gpt-4.1-mini",
                "label": "OpenAI GPT-4.1 Mini",
                "configured": True,
            }
        )
    entries.append(
        {
            "id": "mock",
            "label": "Mock determinístico (sem IA externa)",
            "configured": True,
        }
    )

    return {
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "ollama_spec": ollama_spec,
        "has_gemini": has_gemini,
        "has_groq": has_groq,
        "has_openrouter": has_openrouter,
        "has_openai": has_openai,
        "available_providers": entries,
    }


def build_auto_provider_specs(
    *,
    probe_ollama_live: bool = True,
    include_mock: bool = True,
) -> list[str]:
    """Builds an ordered chain containing only configured/reachable providers (eliminating 0ms config misses)."""
    info = discover_available_providers(probe_ollama_live=probe_ollama_live)
    specs: list[str] = []

    if info["has_gemini"]:
        specs.extend(["gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite"])
    if info["has_groq"]:
        specs.append("groq:llama-3.3-70b-versatile")
    if info["has_openrouter"]:
        specs.append("openrouter:meta-llama/llama-3.3-70b-instruct:free")
    if info["ollama_online"]:
        specs.append(str(info["ollama_spec"]))
    if info["has_openai"]:
        specs.append("openai:gpt-4.1-mini")

    if include_mock or not specs:
        specs.append("mock")

    deduped: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        if spec not in seen:
            seen.add(spec)
            deduped.append(spec)
    return deduped


def parse_provider_spec(spec: str) -> tuple[str, str | None]:
    """Parses `'provider'` or `'provider:model'` (splitting only on the first colon)."""
    cleaned = spec.strip()
    if not cleaned:
        raise ProviderConfigError("Especificação de provedor vazia.")
    if ":" in cleaned:
        raw_provider, raw_model = cleaned.split(":", 1)
        provider_key = raw_provider.strip().lower()
        model_name = raw_model.strip() or None
    else:
        provider_key = cleaned.lower()
        model_name = None

    if provider_key not in PROVIDER_REGISTRY:
        raise ProviderConfigError(f"Provedor de IA desconhecido: '{provider_key}'.")
    return provider_key, model_name


def build_provider(spec: str) -> BaseLLMProvider:
    provider_key, model_name = parse_provider_spec(spec)
    cls = PROVIDER_REGISTRY[provider_key]
    return cls(model=model_name) if model_name is not None else cls()


def resolve_provider_chain(
    *,
    requested_provider: str | None = None,
    requested_chain: list[str] | None = None,
    enable_fallback: bool | None = None,
    probe_ollama_live: bool = True,
) -> list[BaseLLMProvider]:
    primary = (requested_provider or os.getenv("DEFAULT_PROVIDER", "mock")).strip()
    fallback_on = (
        enable_fallback
        if enable_fallback is not None
        else os.getenv("ENABLE_FALLBACK", "true").strip().lower() in {"1", "true", "yes"}
    )

    if primary.lower() == "auto":
        auto_specs = build_auto_provider_specs(
            probe_ollama_live=probe_ollama_live,
            include_mock=fallback_on,
        )
        if requested_chain:
            raw_specs = [*auto_specs, *requested_chain] if fallback_on else [auto_specs[0]]
        else:
            raw_specs = auto_specs if fallback_on else [auto_specs[0]]
    elif requested_chain is not None:
        raw_specs = [primary, *requested_chain] if fallback_on else [primary]
    elif fallback_on:
        env_chain = [p.strip() for p in os.getenv("FALLBACK_CHAIN", "gemini,openai,mock").split(",") if p.strip()]
        raw_specs = [primary, *env_chain]
    else:
        raw_specs = [primary]

    instances: list[BaseLLMProvider] = []
    seen_pairs: set[tuple[str, str]] = set()
    for spec in raw_specs:
        if spec.strip().lower() == "auto":
            continue
        instance = build_provider(spec)
        pair = (instance.name, str(getattr(instance, "model", "")))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            instances.append(instance)

    return instances
