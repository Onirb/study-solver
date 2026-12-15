"""OpenAI Chat Completions HTTP client provider (JSON object mode)."""

from __future__ import annotations

import json
import os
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


class OpenAIProvider(BaseLLMProvider):
    name = "openai"
    max_input_chars = 16000
    supports_images = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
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
        if not self.api_key:
            raise ProviderConfigError("OPENAI_API_KEY não configurada.")

        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for b64, mime in images or []:
            user_content.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )

        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        url = "https://api.openai.com/v1/chat/completions"

        try:
            if self._client is not None:
                resp = self._client.post(url, headers=headers, json=body, timeout=timeout_s)
            else:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(url, headers=headers, json=body)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Falha de rede/timeout na OpenAI: {type(exc).__name__}") from exc

        if resp.status_code in {401, 403, 404}:
            raise ProviderAuthError(f"Erro de autorização/endpoint na OpenAI (HTTP {resp.status_code}).")
        if resp.status_code == 429:
            raise ProviderRateLimitError("Limite de taxa (429) atingido na OpenAI.")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"Erro transitório na OpenAI (HTTP {resp.status_code}).")
        if resp.status_code >= 400:
            raise SchemaValidationError(f"Requisição rejeitada pela OpenAI (HTTP {resp.status_code}).")

        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise SchemaValidationError("Resposta da OpenAI não contém JSON estruturado válido.") from exc
        parsed = parse_llm_json(str(text), provider_label="OpenAI")

        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        est_cost = estimate_call_cost_usd(self.name, self.model, in_tok, out_tok)

        return LLMResult(
            provider=self.name,
            model=self.model,
            payload=parsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=est_cost,
        )
