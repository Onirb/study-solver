"""End-to-end document processing orchestrator."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, TextIO
import uuid

from pydantic import ValidationError

from src.ai.providers.base import BaseLLMProvider
from src.ai.providers.factory import resolve_provider_chain
from src.ai.providers.gemini import build_gemini_response_schema
from src.ai.router import route_with_fallback
from src.ai.schemas import (
    DocumentMetadata,
    ExtractedField,
    PipelineRequest,
    PipelineResponse,
    SolvedItem,
)
from src.ai.solver.postprocessing import postprocess_items
from src.ai.solver.prompts import build_prompts
from src.exceptions import SchemaValidationError
from src.repositories.cost_db import resolve_cost_repository
from src.repositories.knowledge_db import KnowledgeRepository
from src.services.chunker import chunk_document
from src.services.cost_tracker import CostTracker
from src.services.document_reader import read_document
from src.services.logger import SafeJsonLogger
from src.services.output_builder import build_output_document


def _normalize_item_dict(item: Any, idx: int) -> Any:
    if not isinstance(item, dict):
        return item
    out = dict(item)
    if not out.get("question_id"):
        out["question_id"] = out.get("id") or out.get("number") or f"Q{idx}"
    if not out.get("statement_summary"):
        out["statement_summary"] = (
            out.get("question")
            or out.get("statement")
            or out.get("problem")
            or out.get("enunciado")
            or f"Questão {idx}"
        )
    if out.get("answer_value") is None:
        for alt_key in ("answer", "final_answer", "result", "solution"):
            if out.get(alt_key) is not None:
                out["answer_value"] = out[alt_key]
                break
    if not out.get("topic"):
        out["topic"] = out.get("subject") or out.get("tema") or "Estudo"
    return out


def _normalize_chunk_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SchemaValidationError(
            "Saída estruturada do modelo deve ser um objeto JSON.",
            detail="payload_not_dict",
        )

    out = dict(payload)
    if "solved_items" not in out:
        for alt_list in ("items", "questions", "solutions", "answers", "resolutions"):
            candidate = out.get(alt_list)
            if isinstance(candidate, list) and (not candidate or isinstance(candidate[0], dict)):
                out["solved_items"] = candidate
                break
        else:
            if any(k in out for k in ("answer_value", "answer", "final_answer")):
                out["solved_items"] = [dict(out)]
            else:
                out["solved_items"] = []

    raw_solved = [] if out.get("solved_items") is None else out.get("solved_items")
    raw_fields = [] if out.get("extracted_fields") is None else out.get("extracted_fields")
    if not isinstance(raw_solved, list) or not isinstance(raw_fields, list):
        raise SchemaValidationError(
            "Campos 'solved_items' e 'extracted_fields' devem ser listas JSON.",
            detail="invalid_list_field",
        )

    out["solved_items"] = [_normalize_item_dict(item, idx) for idx, item in enumerate(raw_solved, start=1)]
    out["extracted_fields"] = raw_fields
    return out


def _format_validation_detail(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:4]:
        loc = ".".join(str(seg) for seg in err.get("loc", ()))
        err_type = str(err.get("type", "validation_error"))
        parts.append(f"{loc}:{err_type}" if loc else err_type)
    return ";".join(parts)[:120] or "pydantic_validation_error"


def _validate_chunk_payload(payload: dict[str, Any]) -> None:
    normalized = _normalize_chunk_payload(payload)
    try:
        for item in normalized["solved_items"]:
            SolvedItem.model_validate(item)
        for fld in normalized["extracted_fields"]:
            ExtractedField.model_validate(fld)
    except ValidationError as exc:
        raise SchemaValidationError(
            "Saída estruturada do modelo violou o schema esperado.",
            detail=_format_validation_detail(exc),
        ) from exc


def run_pipeline(
    request: PipelineRequest,
    *,
    providers: list[BaseLLMProvider] | None = None,
    log_stream: TextIO | None = None,
    retry_delay_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> PipelineResponse:
    stage = os.getenv("STAGE", "dev")
    request_id = request.request_id or str(uuid.uuid4())
    timeout_s = float(os.getenv("HANDLER_TIMEOUT_S", "840"))
    deadline = time.monotonic() + timeout_s

    logger = SafeJsonLogger(request_id=request_id, stage=stage, stream=log_stream)
    cost_store = resolve_cost_repository(request.cost_db_path)
    cost_tracker = CostTracker(
        cost_store=cost_store,
        request_id=request_id,
        stage=stage,
        task_type=request.task_type,
        on_persist_error=lambda exc: logger.log(
            "COST_DB_WRITE_ERROR",
            level="WARNING",
            status="error",
            error_code=type(exc).__name__,
        ),
    )
    max_input_bytes = min(request.max_input_bytes, int(os.getenv("MAX_INPUT_BYTES", str(10 * 1024 * 1024))))

    t_read = time.monotonic()
    parsed = read_document(
        filename=request.filename,
        content_base64=request.content_base64,
        explicit_format=request.input_format,
        max_input_bytes=max_input_bytes,
    )
    logger.log(
        "DOCUMENT_PARSED",
        task_type=request.task_type,
        mime_type=parsed.mime_type,
        byte_size=parsed.byte_size,
        page_count=len(parsed.pages),
        scanned_pages=len(parsed.scanned_pages),
        latency_ms=round((time.monotonic() - t_read) * 1000.0, 2),
        status="ok",
    )

    chain = (
        providers
        if providers is not None
        else resolve_provider_chain(
            requested_provider=request.provider,
            requested_chain=request.fallback_chain,
            enable_fallback=request.enable_fallback,
        )
    )
    effective_max_chars = min(request.max_chunk_chars, min(p.max_input_chars for p in chain))
    chunks = chunk_document(parsed, max_chars=effective_max_chars)

    kb_repo: KnowledgeRepository | None = None
    if request.use_rag:
        resolved_db = request.knowledge_db_path or os.getenv("KNOWLEDGE_DB_PATH")
        if resolved_db and Path(resolved_db).exists():
            kb_repo = KnowledgeRepository(resolved_db)

    all_solved: list[SolvedItem] = []
    all_fields: list[ExtractedField] = []
    rag_entry_ids: list[str] = []
    any_fallback = False
    provider_used = chain[0].name
    model_used = getattr(chain[0], "model", "unknown")

    for chunk in chunks:
        chunk_rag_ctx = list(request.rag_context)
        if kb_repo is not None:
            t_rag = time.monotonic()
            hits = kb_repo.search(
                chunk.text,
                discipline=request.discipline_filter,
                top_k=request.rag_top_k,
            )
            for h in hits:
                chunk_rag_ctx.append(h.formatted_context)
                if h.entry_id not in rag_entry_ids:
                    rag_entry_ids.append(h.entry_id)
            logger.log(
                "RAG_RETRIEVAL",
                chunk_index=chunk.chunk_index,
                rag_hits_count=len(hits),
                discipline=request.discipline_filter or "all",
                latency_ms=round((time.monotonic() - t_rag) * 1000.0, 2),
                status="ok",
            )

        use_schema = (
            request.use_response_schema
            or os.getenv("GEMINI_USE_RESPONSE_SCHEMA", "false").strip().lower() in {"1", "true", "yes"}
        )
        response_schema = build_gemini_response_schema(request.task_type) if use_schema else None

        system_prompt, user_prompt = build_prompts(
            task_type=request.task_type,
            chunk_text=chunk.text,
            instructions=request.instructions,
            rag_context=chunk_rag_ctx or None,
            instructional_mode=request.instructional_mode,
        )
        llm_res, fb_used = route_with_fallback(
            providers=chain,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=chunk.images or None,
            chunk_index=chunk.chunk_index,
            chunk_count=chunk.chunk_count,
            deadline_monotonic=deadline,
            retry_delay_s=retry_delay_s,
            sleep_fn=sleep_fn,
            cost_tracker=cost_tracker,
            logger=logger,
            response_schema=response_schema,
            payload_validator=_validate_chunk_payload,
        )
        any_fallback = any_fallback or fb_used
        provider_used = llm_res.provider
        model_used = llm_res.model

        normalized_payload = _normalize_chunk_payload(llm_res.payload)
        raw_solved = normalized_payload.get("solved_items", [])
        raw_fields = normalized_payload.get("extracted_fields", [])
        try:
            for item in raw_solved:
                all_solved.append(SolvedItem.model_validate(item))
            for fld in raw_fields:
                all_fields.append(ExtractedField.model_validate(fld))
        except ValidationError as exc:
            raise SchemaValidationError(
                "Saída estruturada do modelo violou o schema esperado.",
                detail=_format_validation_detail(exc),
            ) from exc

    processed_items, post_summary = postprocess_items(
        all_solved,
        review_threshold=request.review_threshold,
    )
    if request.task_type == "document_extract" and all_fields:
        min_field_conf = min(f.confidence for f in all_fields)
        post_summary.min_confidence = round(min_field_conf, 4)
        post_summary.needs_human_review = min_field_conf < request.review_threshold
        post_summary.review_reasons = (
            [f"Campo abaixo do limiar de confiança ({min_field_conf:.2f} < {request.review_threshold:.2f})."]
            if post_summary.needs_human_review
            else []
        )

    costs = cost_tracker.summarize(fallback_used=any_fallback)
    generated_doc = build_output_document(
        output_format=request.output_format,
        request_id=request_id,
        source_filename=parsed.filename,
        task_type=request.task_type,
        provider_used=provider_used,
        solved_items=processed_items,
        extracted_fields=all_fields,
        postprocessing=post_summary,
    )

    doc_meta = DocumentMetadata(
        filename=parsed.filename,
        input_format=parsed.input_format,
        mime_type=parsed.mime_type,
        byte_size=parsed.byte_size,
        page_count=len(parsed.pages),
        scanned_pages=parsed.scanned_pages,
        total_chars=parsed.total_chars,
        chunk_count=len(chunks),
    )

    logger.log(
        "PIPELINE_RUN_REPORT",
        task_type=request.task_type,
        provider=provider_used,
        model=model_used,
        status="ok",
        byte_size=parsed.byte_size,
        page_count=len(parsed.pages),
        scanned_pages=len(parsed.scanned_pages),
        chunk_count=len(chunks),
        fallback_used=costs.fallback_used,
        input_tokens=costs.total_input_tokens,
        output_tokens=costs.total_output_tokens,
        estimated_cost_usd=costs.total_estimated_cost_usd,
        verified_count=post_summary.verified_count,
        mismatch_count=post_summary.mismatch_count,
        needs_human_review=post_summary.needs_human_review,
        output_format=request.output_format,
        rag_hits_count=len(rag_entry_ids),
    )

    return PipelineResponse(
        request_id=request_id,
        task_type=request.task_type,
        provider_used=provider_used,
        model_used=model_used,
        document=doc_meta,
        solved_items=processed_items,
        extracted_fields=all_fields,
        postprocessing=post_summary,
        costs=costs,
        generated_document=generated_doc,
        rag_hits_count=len(rag_entry_ids),
        rag_entry_ids=rag_entry_ids,
    )
