"""Local Ollama HTTP client provider (offline zero-cost inference)."""

from __future__ import annotations

import os
from typing import Any

import httpx

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.providers.json_utils import parse_llm_json
from src.exceptions import (
    ProviderConfigError,
    ProviderTransientError,
    SchemaValidationError,
)


def build_ollama_json_schema(task_type: str = "physics_math_solver") -> dict[str, Any]:
    """Builds a draft-07 JSON Schema for Ollama structured `format` output."""
    _ = task_type
    return {
        "type": "object",
        "properties": {
            "solved_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question_id": {"type": "string"},
                        "topic": {"type": "string"},
                        "statement_summary": {"type": "string"},
                        "formula_used": {"type": ["string", "null"]},
                        "numeric_expression": {"type": ["string", "null"]},
                        "steps": {"type": "array", "items": {"type": "string"}},
                        "answer_value": {"type": ["string", "number"]},
                        "unit": {"type": ["string", "null"]},
                        "confidence": {"type": "number"},
                        "instructional_tip": {"type": ["string", "null"]},
                        "common_mistake_alert": {"type": ["string", "null"]},
                        "cited_entry_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "question_id",
                        "topic",
                        "statement_summary",
                        "steps",
                        "answer_value",
                        "confidence",
                    ],
                },
            },
            "extracted_fields": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string"},
                        "value": {"type": ["string", "number", "boolean", "null"]},
                        "confidence": {"type": "number"},
                        "evidence": {"type": ["string", "null"]},
                    },
                    "required": ["key", "value", "confidence"],
                },
            },
        },
        "required": ["solved_items", "extracted_fields"],
    }


def probe_ollama(
    base_url: str | None = None,
    *,
    timeout_s: float = 0.8,
    client: httpx.Client | None = None,
) -> tuple[bool, list[str]]:
    """Checks if local Ollama daemon is responding and returns installed model names."""
    resolved_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).strip().rstrip("/")
    url = f"{resolved_url}/api/tags"
    try:
        if client is not None:
            resp = client.get(url, timeout=timeout_s)
        else:
            with httpx.Client(timeout=timeout_s, trust_env=False) as http_client:
                resp = http_client.get(url)
        if resp.status_code != 200:
            return False, []
        data = resp.json()
        raw_models = data.get("models", []) if isinstance(data, dict) else []
        names = [
            str(item.get("name")).strip()
            for item in raw_models
            if isinstance(item, dict) and item.get("name")
        ]
        return True, names
    except Exception:
        return False, []


class OllamaProvider(BaseLLMProvider):
    name = "ollama"
    max_input_chars = 12000
    default_timeout_s = 180.0

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        use_json_schema: bool | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).strip().rstrip("/")
        self.model = (model or os.getenv("OLLAMA_MODEL", "phi4-mini:3.8b")).strip()
        lowered = self.model.lower()
        self.supports_images = any(k in lowered for k in ("vision", "llava", "-vl", "gemma3", "minicpm-v"))
        self.use_json_schema = (
            use_json_schema
            if use_json_schema is not None
            else os.getenv("OLLAMA_USE_JSON_SCHEMA", "true").strip().lower() in {"1", "true", "yes"}
        )
        self._client = client

    def invoke(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[tuple[str, str]] | None = None,
        timeout_s: float = 180.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        _ = response_schema
        user_msg: dict[str, Any] = {"role": "user", "content": user_prompt}
        if images and self.supports_images:
            user_msg["images"] = [b64 for b64, _ in images]

        fmt: dict[str, Any] | str = build_ollama_json_schema() if self.use_json_schema else "json"
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "format": fmt,
            "options": {
                "temperature": 0.0,
                "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192")),
                "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "4096")),
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                user_msg,
            ],
        }
        url = f"{self.base_url}/api/chat"

        try:
            if self._client is not None:
                resp = self._client.post(url, json=body, timeout=timeout_s)
            else:
                with httpx.Client(timeout=timeout_s, trust_env=False) as client:
                    resp = client.post(url, json=body)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderTransientError(
                f"Ollama local indisponível em {self.base_url} ({type(exc).__name__})."
            ) from exc

        if resp.status_code == 404:
            raise ProviderConfigError(
                f"Modelo Ollama '{self.model}' não encontrado localmente (execute 'ollama pull {self.model}')."
            )
        if resp.status_code >= 500:
            raise ProviderTransientError(f"Erro interno no Ollama local (HTTP {resp.status_code}).")
        if resp.status_code >= 400:
            raise SchemaValidationError(
                f"Requisição rejeitada pelo Ollama (HTTP {resp.status_code}).",
                detail=f"ollama_http_{resp.status_code}",
            )

        try:
            data = resp.json()
            text = data["message"]["content"]
        except Exception as exc:
            raise SchemaValidationError(
                "Resposta do Ollama fora do formato /api/chat esperado.",
                detail="ollama_chat_shape",
            ) from exc

        try:
            parsed = parse_llm_json(str(text), provider_label="Ollama")
        except SchemaValidationError as exc:
            if isinstance(data, dict) and data.get("done_reason") == "length":
                raise SchemaValidationError(
                    "Resposta do Ollama truncada por limite de tokens (num_predict).",
                    detail="ollama_length_truncated",
                ) from exc
            raise

        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)

        return LLMResult(
            provider=self.name,
            model=self.model,
            payload=parsed,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=0.0,
        )
