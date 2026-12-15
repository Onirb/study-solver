"""Base interface and response container for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResult:
    provider: str
    model: str
    payload: dict[str, Any]
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class BaseLLMProvider(ABC):
    name: str
    model: str
    max_input_chars: int = 12000
    supports_images: bool = True
    default_timeout_s: float = 60.0

    @abstractmethod
    def invoke(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[tuple[str, str]] | None = None,
        timeout_s: float = 60.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        """Executes a structured JSON inference call and returns parsed JSON dictionary."""
