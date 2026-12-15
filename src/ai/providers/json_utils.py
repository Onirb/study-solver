"""Lenient JSON parser for LLM outputs containing math/LaTeX backslashes."""

from __future__ import annotations

import json
import re
from typing import Any

from src.exceptions import SchemaValidationError

_LATEX_COLLISION_CMDS = "frac|forall|neq|nu|tan|times|theta|tau|to|text|beta|binom|bar|bmod|rightarrow|right|rho|rangle"
_REPAIR_ESCAPES_RE = re.compile(
    rf'(\\\\)|\\(?=(?:{_LATEX_COLLISION_CMDS})\b)|\\(?![\"\\/bfnrtu])'
)


def strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def repair_latex_json_escapes(text: str) -> str:
    """Repairs unescaped single LaTeX backslashes inside JSON strings while preserving valid pairs."""
    return _REPAIR_ESCAPES_RE.sub(lambda m: m.group(1) if m.group(1) else r"\\", text)


def parse_llm_json(raw_text: str, *, provider_label: str = "LLM") -> dict[str, Any]:
    """Parses structured JSON object from LLM text, repairing common unescaped LaTeX backslashes."""
    cleaned = strip_json_fences(raw_text)
    if not cleaned.startswith("{"):
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first != -1 and last > first:
            cleaned = cleaned[first : last + 1]

    repaired = repair_latex_json_escapes(cleaned)
    try:
        parsed = json.loads(repaired)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(cleaned)
        except Exception as exc:
            raise SchemaValidationError(
                f"Resposta do {provider_label} não contém JSON estruturado válido.",
                detail="json_decode_error",
            ) from exc

    if not isinstance(parsed, dict):
        raise SchemaValidationError(
            f"Resposta do {provider_label} deve ser um objeto JSON.",
            detail="json_not_object",
        )
    return parsed
