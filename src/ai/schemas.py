"""Pydantic v2 contracts for requests, extractions, solver outputs, and responses."""

from __future__ import annotations

import math
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

InputFormat = Literal["pdf", "docx", "md", "txt", "tex", "image"]
TaskType = Literal["physics_math_solver", "document_extract"]
OutputFormat = Literal["none", "markdown", "docx", "tex", "pdf"]
VerificationStatus = Literal["verified", "mismatch", "unverified"]

_NULL_STRINGS = {"", "null", "none", "n/a", "na"}


def _clean_text_default(v: Any, default: str, max_len: int) -> str:
    if v is None:
        return default
    cleaned = str(v).strip()
    if cleaned.lower() in {"", "null", "none"}:
        return default
    return cleaned[:max_len]


def _clean_optional_text(v: Any, max_len: int, *, extra_nulls: set[str] | None = None) -> str | None:
    if v is None:
        return None
    cleaned = str(v).strip()
    nulls = _NULL_STRINGS | (extra_nulls or set())
    if cleaned.lower() in nulls:
        return None
    return cleaned[:max_len]


def _coerce_confidence(v: Any, default: float = 0.8) -> float:
    if v is None:
        return default
    if isinstance(v, str):
        raw = v.strip().replace(",", ".")
        if not raw or raw.lower() in {"null", "none"}:
            return default
        is_pct = raw.endswith("%")
        if is_pct:
            raw = raw[:-1].strip()
        try:
            num = float(raw)
        except ValueError:
            return default
        if is_pct:
            num /= 100.0
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        num = float(v)
    else:
        return default

    if not math.isfinite(num):
        return default
    return num


class PipelineRequest(BaseModel):
    request_id: str | None = None
    filename: str = Field(..., min_length=1, max_length=255)
    content_base64: str = Field(..., min_length=1)
    input_format: InputFormat | None = None
    task_type: TaskType = "physics_math_solver"
    instructions: str | None = Field(default=None, max_length=2000)
    rag_context: list[str] = Field(default_factory=list, max_length=12)
    provider: str | None = None
    fallback_chain: list[str] | None = None
    enable_fallback: bool | None = None
    output_format: OutputFormat = "none"
    max_chunk_chars: int = Field(default=6000, ge=200, le=100000)
    review_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_input_bytes: int = Field(default=10 * 1024 * 1024, ge=64, le=25 * 1024 * 1024)
    use_rag: bool = False
    knowledge_db_path: str | None = None
    rag_top_k: int = Field(default=3, ge=1, le=10)
    discipline_filter: str | None = None
    instructional_mode: bool = True
    use_response_schema: bool = False
    cost_db_path: str | None = None

    @field_validator("filename")
    @classmethod
    def sanitize_filename(cls, v: str) -> str:
        normalized = v.replace("\\", "/").strip()
        if not normalized or ".." in PurePosixPath(normalized).parts or normalized.startswith("/"):
            raise ValueError("Nome de arquivo inválido ou caminho não permitido.")
        return PurePosixPath(normalized).name

    @model_validator(mode="after")
    def validate_rag_sizes(self) -> "PipelineRequest":
        for item in self.rag_context:
            if len(item) > 4000:
                raise ValueError("Cada trecho de rag_context deve ter no máximo 4000 caracteres.")
        return self


class DocumentMetadata(BaseModel):
    filename: str
    input_format: InputFormat
    mime_type: str
    byte_size: int = Field(ge=0)
    page_count: int = Field(ge=1)
    scanned_pages: list[int] = Field(default_factory=list)
    total_chars: int = Field(ge=0)
    chunk_count: int = Field(ge=1)


class SolvedItem(BaseModel):
    question_id: str = Field(..., min_length=1, max_length=64)
    topic: str = Field(..., min_length=1, max_length=120)
    statement_summary: str = Field(..., min_length=1, max_length=500)
    formula_used: str | None = Field(default=None, max_length=300)
    numeric_expression: str | None = Field(default=None, max_length=300)
    steps: list[str] = Field(default_factory=list)
    answer_value: float | str
    unit: str | None = Field(default=None, max_length=32)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    verification_status: VerificationStatus = "unverified"
    computed_value: float | None = None
    verification_note: str | None = None
    instructional_tip: str | None = None
    common_mistake_alert: str | None = None
    cited_entry_ids: list[str] = Field(default_factory=list)

    @field_validator("question_id", mode="before")
    @classmethod
    def coerce_question_id(cls, v: Any) -> str:
        return _clean_text_default(v, "Q1", 64)

    @field_validator("topic", mode="before")
    @classmethod
    def coerce_topic(cls, v: Any) -> str:
        return _clean_text_default(v, "Estudo", 120)

    @field_validator("statement_summary", mode="before")
    @classmethod
    def coerce_statement_summary(cls, v: Any) -> str:
        return _clean_text_default(v, "Questão analisada", 500)

    @field_validator("formula_used", "numeric_expression", mode="before")
    @classmethod
    def coerce_optional_formula(cls, v: Any) -> str | None:
        return _clean_optional_text(v, 300)

    @field_validator("unit", mode="before")
    @classmethod
    def coerce_unit(cls, v: Any) -> str | None:
        return _clean_optional_text(v, 32, extra_nulls={"adimensional", "dimensionless"})

    @field_validator("steps", mode="before")
    @classmethod
    def coerce_steps(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [line.strip() for line in v.splitlines() if line.strip()]
        if isinstance(v, list):
            out: list[str] = []
            for item in v:
                if item is None:
                    continue
                if isinstance(item, dict):
                    val = (
                        item.get("step")
                        or item.get("text")
                        or item.get("description")
                        or item.get("content")
                        or str(item)
                    )
                    cleaned = str(val).strip()
                else:
                    cleaned = str(item).strip()
                if cleaned:
                    out.append(cleaned)
            return out
        cleaned = str(v).strip()
        return [cleaned] if cleaned else []

    @field_validator("cited_entry_ids", mode="before")
    @classmethod
    def coerce_cited_entry_ids(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            cleaned = v.strip()
            return [cleaned] if cleaned else []
        if isinstance(v, list):
            return [str(x).strip() for x in v if x is not None and str(x).strip()]
        return []

    @field_validator("confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, v: Any) -> float:
        return _coerce_confidence(v, default=0.8)

    @field_validator("answer_value", mode="before")
    @classmethod
    def coerce_numeric_answer(cls, v: Any) -> float | str:
        if v is None:
            return "Ver passos"
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                return "Ver passos"
            try:
                num = float(stripped)
                if math.isfinite(num):
                    return num
            except ValueError:
                pass
            return v
        return str(v)


class ExtractedField(BaseModel):
    key: str = Field(..., min_length=1, max_length=120)
    value: Any
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    evidence: str | None = Field(default=None, max_length=300)

    @field_validator("key", mode="before")
    @classmethod
    def coerce_key(cls, v: Any) -> str:
        return _clean_text_default(v, "campo", 120)

    @field_validator("evidence", mode="before")
    @classmethod
    def coerce_evidence(cls, v: Any) -> str | None:
        return _clean_optional_text(v, 300)

    @field_validator("confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, v: Any) -> float:
        return _coerce_confidence(v, default=0.8)


class ProviderCallMetric(BaseModel):
    provider: str
    model: str
    chunk_index: int = Field(ge=0)
    attempt: int = Field(ge=1)
    latency_ms: float = Field(ge=0.0)
    status: str
    error_code: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class PostProcessSummary(BaseModel):
    verified_count: int = Field(ge=0)
    mismatch_count: int = Field(ge=0)
    unverified_count: int = Field(ge=0)
    min_confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    review_reasons: list[str] = Field(default_factory=list)


class GeneratedDocument(BaseModel):
    format: OutputFormat
    filename: str
    mime_type: str
    byte_size: int = Field(ge=0)
    sha256: str
    content_base64: str
    render_engine: str | None = None
    latex_source: str | None = None


class CostSummary(BaseModel):
    total_calls: int = Field(ge=0)
    fallback_used: bool
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_estimated_cost_usd: float = Field(ge=0.0)
    calls: list[ProviderCallMetric] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    request_id: str
    task_type: TaskType
    provider_used: str
    model_used: str
    document: DocumentMetadata
    solved_items: list[SolvedItem] = Field(default_factory=list)
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    postprocessing: PostProcessSummary
    costs: CostSummary
    generated_document: GeneratedDocument | None = None
    rag_hits_count: int = Field(default=0, ge=0)
    rag_entry_ids: list[str] = Field(default_factory=list)
