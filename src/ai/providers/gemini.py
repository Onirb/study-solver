"""Google Gemini HTTP client provider (JSON mode via REST API)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.providers.json_utils import parse_llm_json, strip_json_fences
from src.exceptions import (
    ProviderAuthError,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTransientError,
    SchemaValidationError,
)
from src.services.cost_tracker import estimate_call_cost_usd


def _safe_api_error_detail(resp: httpx.Response) -> str:
    """Extracts a sanitized short error message from Gemini JSON errors without leaking credentials."""
    try:
        payload = resp.json()
    except Exception:
        return ""
    if not isinstance(payload, dict):
        return ""
    err = payload.get("error")
    if not isinstance(err, dict):
        return ""
    msg = err.get("message")
    if not isinstance(msg, str):
        return ""
    cleaned = re.sub(r"\s+", " ", msg).strip()
    return cleaned[:200]


def _strip_json_fences(raw_text: str) -> str:
    return strip_json_fences(raw_text)


def build_gemini_response_schema(task_type: str = "physics_math_solver") -> dict[str, Any]:
    """Builds an OpenAPI schema compatible with Gemini `responseSchema` for arbitrary 0..N items."""
    solved_item_schema: dict[str, Any] = {
        "type": "OBJECT",
        "properties": {
            "question_id": {"type": "STRING"},
            "topic": {"type": "STRING"},
            "statement_summary": {"type": "STRING"},
            "formula_used": {"type": "STRING", "nullable": True},
            "numeric_expression": {"type": "STRING", "nullable": True},
            "steps": {"type": "ARRAY", "items": {"type": "STRING"}},
            "answer_value": {"type": "STRING"},
            "unit": {"type": "STRING", "nullable": True},
            "confidence": {"type": "NUMBER"},
            "instructional_tip": {"type": "STRING", "nullable": True},
            "common_mistake_alert": {"type": "STRING", "nullable": True},
            "cited_entry_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": ["question_id", "topic", "statement_summary", "steps", "answer_value", "confidence"],
    }
    extracted_field_schema: dict[str, Any] = {
        "type": "OBJECT",
        "properties": {
            "key": {"type": "STRING"},
            "value": {"type": "STRING"},
            "confidence": {"type": "NUMBER"},
            "evidence": {"type": "STRING", "nullable": True},
        },
        "required": ["key", "value", "confidence"],
    }
    _ = task_type  # kept explicit so solver vs extract shares uniform contract
    return {
        "type": "OBJECT",
        "properties": {
            "solved_items": {"type": "ARRAY", "items": solved_item_schema},
            "extracted_fields": {"type": "ARRAY", "items": extracted_field_schema},
        },
        "required": ["solved_items", "extracted_fields"],
    }


class GeminiProvider(BaseLLMProvider):
    name = "gemini"
    max_input_chars = 24000
    supports_images = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        use_response_schema: bool | None = None,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        raw_model = (model or os.getenv("GEMINI_MODEL", "gemini-flash-latest")).strip()
        self.model = raw_model[7:] if raw_model.startswith("models/") else raw_model
        self.use_response_schema = (
            use_response_schema
            if use_response_schema is not None
            else os.getenv("GEMINI_USE_RESPONSE_SCHEMA", "false").strip().lower() in {"1", "true", "yes"}
        )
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
            raise ProviderConfigError("GEMINI_API_KEY não configurada.")

        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for b64, mime in images or []:
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})

        generation_config: dict[str, Any] = {
            "temperature": 0.0,
            "maxOutputTokens": 8192,
            "responseMimeType": "application/json",
        }
        if response_schema is not None:
            generation_config["responseSchema"] = response_schema

        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": generation_config,
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        try:
            if self._client is not None:
                resp = self._client.post(url, headers=headers, json=body, timeout=timeout_s)
            else:
                with httpx.Client(timeout=timeout_s) as client:
                    resp = client.post(url, headers=headers, json=body)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Falha de rede/timeout no Gemini: {type(exc).__name__}") from exc

        detail = _safe_api_error_detail(resp) if resp.status_code >= 400 else ""
        suffix = f" ({detail})" if detail else ""
        if resp.status_code in {401, 403, 404}:
            raise ProviderAuthError(
                f"Erro de autorização/endpoint no Gemini (HTTP {resp.status_code}, model={self.model}){suffix}."
            )
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"Limite de taxa (429) atingido no Gemini{suffix}.")
        if resp.status_code >= 500:
            raise ProviderTransientError(f"Erro transitório no Gemini (HTTP {resp.status_code}){suffix}.")
        if resp.status_code >= 400:
            raise SchemaValidationError(f"Requisição rejeitada pelo Gemini (HTTP {resp.status_code}){suffix}.")

        data = resp.json()
        try:
            candidate = data["candidates"][0]
            text = candidate["content"]["parts"][0]["text"]
        except Exception as exc:
            raise SchemaValidationError(
                "Resposta do Gemini não contém JSON estruturado válido.",
                detail="gemini_empty_candidate",
            ) from exc
        try:
            parsed = parse_llm_json(str(text), provider_label="Gemini")
        except SchemaValidationError as exc:
            if isinstance(candidate, dict) and candidate.get("finishReason") == "MAX_TOKENS":
                raise SchemaValidationError(
                    "Resposta do Gemini truncada por limite de saída (MAX_TOKENS).",
                    detail="gemini_max_tokens_truncated",
                ) from exc
            raise

        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0))
        est_cost = estimate_call_cost_usd(self.name, self.model, in_tok, out_tok)

        return LLMResult(
            provider=self.name,
            model=self.model,
            payload=parsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=est_cost,
        )
