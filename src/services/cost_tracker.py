"""Cost and invocation metric tracker across provider calls, pricing catalog, and real-time storage."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING, Callable

from src.ai.schemas import CostSummary, ProviderCallMetric

if TYPE_CHECKING:
    from src.repositories.cost_db import CostStore


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m_usd: float
    output_per_1m_usd: float
    quota_rpm: int | None = None
    quota_tpm: int | None = None
    quota_rpd: int | None = None


MODEL_CATALOG: dict[str, ModelPricing] = {
    "gemini-3.5-flash-lite": ModelPricing(0.10, 0.40, quota_rpm=15, quota_tpm=250_000, quota_rpd=500),
    "gemini-3.1-flash-lite": ModelPricing(0.10, 0.40, quota_rpm=15, quota_tpm=250_000, quota_rpd=500),
    "gemini-3.1-flash-lite-preview": ModelPricing(0.10, 0.40, quota_rpm=15, quota_tpm=250_000, quota_rpd=500),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.40, quota_rpm=10, quota_tpm=250_000, quota_rpd=20),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60, quota_rpm=5, quota_tpm=250_000, quota_rpd=20),
    "gemini-flash-latest": ModelPricing(0.15, 0.60, quota_rpm=5, quota_tpm=250_000, quota_rpd=20),
    "gemini-3-flash-preview": ModelPricing(0.15, 0.60, quota_rpm=5, quota_tpm=250_000, quota_rpd=20),
    "gemini-3.6-flash": ModelPricing(0.15, 0.60, quota_rpm=5, quota_tpm=250_000, quota_rpd=20),
    "gemini-3.8-flash": ModelPricing(0.15, 0.60, quota_rpm=5, quota_tpm=250_000, quota_rpd=20),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00, quota_rpm=2, quota_tpm=125_000, quota_rpd=50),
    "gemini-pro-latest": ModelPricing(1.25, 10.00, quota_rpm=2, quota_tpm=125_000, quota_rpd=50),
    "gemini-3.1-pro-preview": ModelPricing(1.25, 10.00, quota_rpm=2, quota_tpm=125_000, quota_rpd=50),
    "gemma-4-26b-a4b-it": ModelPricing(0.0, 0.0, quota_rpm=30, quota_tpm=16_000, quota_rpd=14_400),
    "gemma-4-31b-it": ModelPricing(0.0, 0.0, quota_rpm=30, quota_tpm=16_000, quota_rpd=14_400),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60),
    "gpt-4.1": ModelPricing(2.00, 8.00),
    "phi4-mini:3.8b": ModelPricing(0.0, 0.0),
    "qwen2.5-math:7b": ModelPricing(0.0, 0.0),
    "qwen2.5:3b": ModelPricing(0.0, 0.0),
    "llama-3.3-70b-versatile": ModelPricing(0.0, 0.0, quota_rpm=30, quota_tpm=12_000, quota_rpd=1_000),
    "llama-3.1-8b-instant": ModelPricing(0.0, 0.0, quota_rpm=30, quota_tpm=6_000, quota_rpd=14_400),
    "qwen/qwen3-32b": ModelPricing(0.0, 0.0, quota_rpm=60, quota_tpm=6_000, quota_rpd=1_000),
    "meta-llama/llama-3.3-70b-instruct:free": ModelPricing(0.0, 0.0, quota_rpm=20, quota_rpd=50),
    "mock-physics-math-v2": ModelPricing(0.0, 0.0),
}

_DEFAULT_PROVIDER_PRICING: dict[str, ModelPricing] = {
    "gemini": ModelPricing(0.15, 0.60),
    "openai": ModelPricing(0.40, 1.60),
    "ollama": ModelPricing(0.0, 0.0),
    "groq": ModelPricing(0.0, 0.0),
    "openrouter": ModelPricing(0.0, 0.0),
    "mock": ModelPricing(0.0, 0.0),
}


def normalize_model_name(model: str) -> str:
    cleaned = model.strip()
    return cleaned[7:] if cleaned.startswith("models/") else cleaned


def get_model_pricing(provider: str, model: str) -> ModelPricing:
    norm = normalize_model_name(model)
    if norm in MODEL_CATALOG:
        return MODEL_CATALOG[norm]
    return _DEFAULT_PROVIDER_PRICING.get(provider.strip().lower(), ModelPricing(0.0, 0.0))


def get_model_quota(model: str) -> dict[str, int | None]:
    pricing = MODEL_CATALOG.get(normalize_model_name(model))
    if pricing is None:
        return {"quota_rpm": None, "quota_tpm": None, "quota_rpd": None}
    return {
        "quota_rpm": pricing.quota_rpm,
        "quota_tpm": pricing.quota_tpm,
        "quota_rpd": pricing.quota_rpd,
    }


def estimate_call_cost_usd(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = get_model_pricing(provider, model)
    total = (max(0, input_tokens) * pricing.input_per_1m_usd + max(0, output_tokens) * pricing.output_per_1m_usd) / 1_000_000
    return round(total, 6)


class CostTracker:
    def __init__(
        self,
        *,
        cost_store: CostStore | None = None,
        request_id: str = "local",
        stage: str = "dev",
        task_type: str = "physics_math_solver",
        billing_tier: str | None = None,
        on_persist_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.calls: list[ProviderCallMetric] = []
        self.cost_store = cost_store
        self.request_id = request_id
        self.stage = stage
        self.task_type = task_type
        resolved_tier = (billing_tier if billing_tier is not None else os.getenv("BILLING_TIER", "free")).strip().lower()
        self.billing_tier = resolved_tier if resolved_tier in {"free", "paid"} else "free"
        self.on_persist_error = on_persist_error

    def record(
        self,
        *,
        provider: str,
        model: str,
        chunk_index: int,
        attempt: int,
        latency_ms: float,
        status: str,
        error_code: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        fallback_used: bool = False,
    ) -> ProviderCallMetric:
        list_price = (
            float(estimated_cost_usd)
            if estimated_cost_usd > 0
            else estimate_call_cost_usd(provider, model, input_tokens, output_tokens)
        )
        billed_cost = 0.0 if self.billing_tier == "free" else list_price

        metric = ProviderCallMetric(
            provider=provider,
            model=model,
            chunk_index=chunk_index,
            attempt=attempt,
            latency_ms=round(latency_ms, 2),
            status=status,
            error_code=error_code,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=round(list_price, 6),
        )
        self.calls.append(metric)

        if self.cost_store is not None:
            try:
                self.cost_store.record_event(
                    stage=self.stage,
                    request_id=self.request_id,
                    task_type=self.task_type,
                    provider=provider,
                    model=normalize_model_name(model),
                    chunk_index=chunk_index,
                    attempt=attempt,
                    status=status,
                    error_code=error_code,
                    fallback_used=fallback_used,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    billing_tier=self.billing_tier,
                    list_price_usd=round(list_price, 6),
                    billed_cost_usd=round(billed_cost, 6),
                    latency_ms=metric.latency_ms,
                )
            except Exception as exc:
                if self.on_persist_error is not None:
                    self.on_persist_error(exc)

        return metric

    def summarize(self, *, fallback_used: bool) -> CostSummary:
        return CostSummary(
            total_calls=len(self.calls),
            fallback_used=fallback_used,
            total_input_tokens=sum(c.input_tokens for c in self.calls),
            total_output_tokens=sum(c.output_tokens for c in self.calls),
            total_estimated_cost_usd=round(sum(c.estimated_cost_usd for c in self.calls), 6),
            calls=list(self.calls),
        )
