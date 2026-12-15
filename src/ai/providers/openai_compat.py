"""Free-tier OpenAI-compatible HTTP providers (Groq and OpenRouter)."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.providers.json_utils import parse_llm_json
from src.exceptions import (
    ProviderAuthError,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTransientError,
    SchemaValidationError,
)
from src.services.cost_tracker import estimate_call_cost_usd


def _safe_error_detail(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
    except Exception:
        return ""
    if not isinstance(payload, dict):
        return ""
    err = payload.get("error")
    msg = err.get("message") if isinstance(err, dict) else (err if isinstance(err, str) else "")
    if not isinstance(msg, str):
        return ""
    return re.sub(r"\s+", " ", msg).strip()[:200]


class _OpenAICompatibleProvider(BaseLLMProvider):
    env_key: str = ""
    env_model: str = ""
    default_model: str = ""
    endpoint: str = ""
    display_label: str = "OpenAI-Compatible"
    max_input_chars = 16000
    supports_images = False
    extra_headers: dict[str, str] = {}

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv(self.env_key, "")
        self.model = (model or os.getenv(self.env_model, self.default_model)).strip()
        self._client = client

    def invoke(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[tuple[str, str]] | None = None,
        timeout_s: float = 60.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        _ = (images, response_schema)
        if not self.api_key:
            raise ProviderConfigError(f"{self.env_key} não configurada.")

        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }

        try:
            if self._client is not None:
                resp = self._client.post(self.endpoint, headers=headers, json=body, timeout=timeout_s)
            else:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(self.endpoint, headers=headers, json=body)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderTransientError(
                f"Falha de rede/timeout em {self.display_label}: {type(exc).__name__}"
            ) from exc

        detail = _safe_error_detail(resp) if resp.status_code >= 400 else ""
        suffix = f" ({detail})" if detail else ""
        if resp.status_code in {401, 403, 404}:
            raise ProviderAuthError(
                f"Erro de autorização/endpoint em {self.display_label} (HTTP {resp.status_code}){suffix}."
            )
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"Limite de taxa (429) atingido em {self.display_label}{suffix}.")
        if resp.status_code >= 500:
            raise ProviderTransientError(
                f"Erro transitório em {self.display_label} (HTTP {resp.status_code}){suffix}."
            )
        if resp.status_code >= 400:
            raise SchemaValidationError(
                f"Requisição rejeitada por {self.display_label} (HTTP {resp.status_code}){suffix}."
            )

        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise SchemaValidationError(
                f"Resposta de {self.display_label} não contém conteúdo esperado."
            ) from exc

        parsed = parse_llm_json(str(text), provider_label=self.display_label)
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)
        est_cost = estimate_call_cost_usd(self.name, self.model, in_tok, out_tok)

        return LLMResult(
            provider=self.name,
            model=self.model,
            payload=parsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=est_cost,
        )


class GroqProvider(_OpenAICompatibleProvider):
    name = "groq"
    display_label = "Groq"
    env_key = "GROQ_API_KEY"
    env_model = "GROQ_MODEL"
    default_model = "llama-3.3-70b-versatile"
    endpoint = "https://api.groq.com/openai/v1/chat/completions"


class OpenRouterProvider(_OpenAICompatibleProvider):
    name = "openrouter"
    display_label = "OpenRouter"
    env_key = "OPENROUTER_API_KEY"
    env_model = "OPENROUTER_MODEL"
    default_model = "meta-llama/llama-3.3-70b-instruct:free"
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    extra_headers = {
        "HTTP-Referer": "https://github.com/study-solver",
        "X-Title": "Study Solver",
    }
