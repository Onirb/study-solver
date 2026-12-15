"""Resilient LLM router with typed retries, fallback, and deadline cutoff."""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.exceptions import (
    PipelineError,
    PipelineTimeoutError,
    ProviderAuthError,
    ProviderConfigError,
    ProviderRateLimitError,
    ProviderTransientError,
    SchemaValidationError,
)
from src.services.cost_tracker import CostTracker
from src.services.logger import SafeJsonLogger


def route_with_fallback(
    *,
    providers: list[BaseLLMProvider],
    system_prompt: str,
    user_prompt: str,
    images: list[tuple[str, str]] | None = None,
    chunk_index: int = 0,
    chunk_count: int = 1,
    deadline_monotonic: float | None = None,
    retry_delay_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    cost_tracker: CostTracker,
    logger: SafeJsonLogger,
    response_schema: dict[str, Any] | None = None,
    payload_validator: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[LLMResult, bool]:
    if not providers:
        raise ProviderConfigError("Nenhum provedor de IA disponível para roteamento.")

    last_error: Exception | None = None

    for p_idx, provider in enumerate(providers):
        fallback_used = p_idx > 0
        max_attempts = 2
        attempt = 1

        while attempt <= max_attempts:
            if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                raise PipelineTimeoutError("Tempo limite global do handler atingido durante o roteamento.")

            remaining = (
                max(0.5, deadline_monotonic - time.monotonic())
                if deadline_monotonic is not None
                else 60.0
            )
            provider_timeout = float(getattr(provider, "default_timeout_s", 60.0))
            t0 = time.monotonic()
            try:
                invoke_kwargs: dict[str, Any] = {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "images": images if provider.supports_images else None,
                    "timeout_s": min(provider_timeout, remaining),
                }
                if (
                    response_schema is not None
                    and "response_schema" in inspect.signature(provider.invoke).parameters
                ):
                    invoke_kwargs["response_schema"] = response_schema
                res = provider.invoke(**invoke_kwargs)
                if payload_validator is not None:
                    payload_validator(res.payload)
                latency_ms = (time.monotonic() - t0) * 1000.0
                cost_tracker.record(
                    provider=res.provider,
                    model=res.model,
                    chunk_index=chunk_index,
                    attempt=attempt,
                    latency_ms=latency_ms,
                    status="ok",
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    estimated_cost_usd=res.estimated_cost_usd,
                    fallback_used=fallback_used,
                )
                logger.log(
                    "LLM_CALL",
                    provider=res.provider,
                    model=res.model,
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                    attempt=attempt,
                    latency_ms=round(latency_ms, 2),
                    status="ok",
                    fallback_used=fallback_used,
                    input_tokens=res.input_tokens,
                    output_tokens=res.output_tokens,
                    estimated_cost_usd=res.estimated_cost_usd,
                )
                return res, fallback_used

            except (ProviderRateLimitError, ProviderTransientError) as exc:
                last_error = exc
                latency_ms = (time.monotonic() - t0) * 1000.0
                cost_tracker.record(
                    provider=provider.name,
                    model=getattr(provider, "model", "unknown"),
                    chunk_index=chunk_index,
                    attempt=attempt,
                    latency_ms=latency_ms,
                    status="retryable_error",
                    error_code=exc.error_code,
                    fallback_used=fallback_used,
                )
                extra_retry_fields: dict[str, Any] = {}
                detail = getattr(exc, "detail", None)
                if detail:
                    extra_retry_fields["error_detail"] = str(detail)[:120]
                logger.log(
                    "LLM_CALL",
                    level="WARNING",
                    provider=provider.name,
                    model=getattr(provider, "model", "unknown"),
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                    attempt=attempt,
                    latency_ms=round(latency_ms, 2),
                    status="error",
                    error_code=exc.error_code,
                    fallback_used=fallback_used,
                    **extra_retry_fields,
                )
                if attempt < max_attempts:
                    if deadline_monotonic is not None and time.monotonic() + retry_delay_s >= deadline_monotonic:
                        raise PipelineTimeoutError("Tempo limite global insuficiente para retry.") from exc
                    if retry_delay_s > 0:
                        sleep_fn(retry_delay_s)
                    attempt += 1
                    continue
                break

            except (ProviderAuthError, ProviderConfigError, SchemaValidationError) as exc:
                last_error = exc
                latency_ms = (time.monotonic() - t0) * 1000.0
                cost_tracker.record(
                    provider=provider.name,
                    model=getattr(provider, "model", "unknown"),
                    chunk_index=chunk_index,
                    attempt=attempt,
                    latency_ms=latency_ms,
                    status="fallback_immediate",
                    error_code=exc.error_code,
                    fallback_used=fallback_used,
                )
                extra_fb_fields: dict[str, Any] = {}
                detail = getattr(exc, "detail", None)
                if detail:
                    extra_fb_fields["error_detail"] = str(detail)[:120]
                logger.log(
                    "LLM_CALL",
                    level="WARNING",
                    provider=provider.name,
                    model=getattr(provider, "model", "unknown"),
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                    attempt=attempt,
                    latency_ms=round(latency_ms, 2),
                    status="fallback_immediate",
                    error_code=exc.error_code,
                    fallback_used=fallback_used,
                    **extra_fb_fields,
                )
                break

    if isinstance(last_error, PipelineError):
        raise last_error
    raise ProviderTransientError("Todos os provedores configurados falharam.")
