"""Held-out evaluation runner with strict RAG leakage checking."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import time
from typing import TextIO

from pydantic import BaseModel, Field

from src.ai.schemas import PipelineRequest
from src.ai.solver.postprocessing import try_parse_numeric_answer
from src.exceptions import PipelineError
from src.handlers.default_pipeline import run_pipeline
from src.repositories.knowledge_db import KnowledgeRepository
from src.services.logger import SafeJsonLogger


class EvalCase(BaseModel):
    case_id: str = Field(..., min_length=1, max_length=64)
    discipline: str = Field(..., min_length=1, max_length=64)
    topic: str = Field(..., min_length=1, max_length=64)
    prompt_text: str = Field(..., min_length=1)
    expected_value: float
    tolerance: float = Field(default=1e-3, gt=0.0)


class EvalCaseResult(BaseModel):
    case_id: str
    discipline: str
    topic: str
    schema_valid: bool
    answer_value: float | str | None
    expected_value: float
    numeric_correct: bool
    ast_verified: bool
    silent_failure: bool
    needs_human_review: bool
    rag_hits_count: int
    rag_entry_ids: list[str]
    latency_ms: float
    estimated_cost_usd: float
    error_code: str | None = None


class EvalSummary(BaseModel):
    total_cases: int
    provider: str
    use_rag: bool
    leakage_detected: bool
    leaked_ids: list[str]
    schema_valid_rate: float
    exact_numeric_accuracy: float
    ast_verified_rate: float
    silent_failure_rate: float
    human_review_rate: float
    rag_hit_rate: float
    avg_latency_ms: float
    total_cost_usd: float
    results: list[EvalCaseResult]


def _case_hash(case: EvalCase) -> str:
    return hashlib.sha256(f"{case.case_id}::{case.prompt_text}".encode("utf-8")).hexdigest()


def run_eval_suite(
    cases: list[EvalCase],
    *,
    provider: str = "mock",
    knowledge_db_path: str | Path | None = None,
    use_rag: bool = False,
    review_threshold: float = 0.75,
    use_response_schema: bool = False,
    case_delay_s: float = 0.0,
    cost_db_path: str | Path | None = None,
    fallback_chain: list[str] | None = None,
    enable_fallback: bool | None = None,
    log_stream: TextIO | None = None,
) -> EvalSummary:
    if not cases:
        raise ValueError("A suíte de avaliação precisa de pelo menos 1 caso.")

    leaked_ids: list[str] = []
    if use_rag and knowledge_db_path is not None and Path(knowledge_db_path).exists():
        repo = KnowledgeRepository(knowledge_db_path)
        check_set = {c.case_id for c in cases} | {_case_hash(c) for c in cases}
        leaked_ids = repo.has_any_entry_in_rag(check_set)

    results: list[EvalCaseResult] = []
    total_cost = 0.0
    total_latency = 0.0

    for idx, case in enumerate(cases):
        if idx > 0 and case_delay_s > 0:
            time.sleep(case_delay_s)

        effective_fallback = (
            enable_fallback
            if enable_fallback is not None
            else (fallback_chain is not None)
        )
        req = PipelineRequest(
            request_id=f"eval-{case.case_id}",
            filename=f"{case.case_id}.md",
            content_base64=base64.b64encode(case.prompt_text.encode("utf-8")).decode("ascii"),
            task_type="physics_math_solver",
            provider=provider,
            fallback_chain=fallback_chain,
            enable_fallback=effective_fallback,
            use_rag=use_rag,
            knowledge_db_path=str(knowledge_db_path) if knowledge_db_path else None,
            discipline_filter=case.discipline,
            review_threshold=review_threshold,
            use_response_schema=use_response_schema,
            cost_db_path=str(cost_db_path) if cost_db_path else None,
            output_format="none",
        )
        t0 = time.monotonic()
        try:
            resp = run_pipeline(req, log_stream=log_stream)
        except PipelineError as exc:
            latency_ms = (time.monotonic() - t0) * 1000.0
            total_latency += latency_ms
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    discipline=case.discipline,
                    topic=case.topic,
                    schema_valid=False,
                    answer_value=None,
                    expected_value=case.expected_value,
                    numeric_correct=False,
                    ast_verified=False,
                    silent_failure=False,
                    needs_human_review=True,
                    rag_hits_count=0,
                    rag_entry_ids=[],
                    latency_ms=round(latency_ms, 2),
                    estimated_cost_usd=0.0,
                    error_code=exc.error_code,
                )
            )
            continue

        latency_ms = (time.monotonic() - t0) * 1000.0
        total_latency += latency_ms
        total_cost += resp.costs.total_estimated_cost_usd

        item = resp.solved_items[0] if resp.solved_items else None
        ans = item.answer_value if item is not None else None
        numeric_ans = try_parse_numeric_answer(ans)
        numeric_ok = numeric_ans is not None and abs(numeric_ans - case.expected_value) <= case.tolerance
        ast_ok = item is not None and item.verification_status == "verified"
        silent = bool(item is not None and not numeric_ok)

        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                discipline=case.discipline,
                topic=case.topic,
                schema_valid=True,
                answer_value=ans,
                expected_value=case.expected_value,
                numeric_correct=numeric_ok,
                ast_verified=ast_ok,
                silent_failure=silent,
                needs_human_review=resp.postprocessing.needs_human_review,
                rag_hits_count=resp.rag_hits_count,
                rag_entry_ids=resp.rag_entry_ids,
                latency_ms=round(latency_ms, 2),
                estimated_cost_usd=resp.costs.total_estimated_cost_usd,
                error_code=None,
            )
        )

    n = len(results)
    summary = EvalSummary(
        total_cases=n,
        provider=provider,
        use_rag=use_rag,
        leakage_detected=len(leaked_ids) > 0,
        leaked_ids=leaked_ids,
        schema_valid_rate=sum(1 for r in results if r.schema_valid) / n,
        exact_numeric_accuracy=sum(1 for r in results if r.numeric_correct) / n,
        ast_verified_rate=sum(1 for r in results if r.ast_verified) / n,
        silent_failure_rate=sum(1 for r in results if r.silent_failure) / n,
        human_review_rate=sum(1 for r in results if r.needs_human_review) / n,
        rag_hit_rate=sum(1 for r in results if r.rag_hits_count > 0) / n,
        avg_latency_ms=round(total_latency / n, 2),
        total_cost_usd=round(total_cost, 6),
        results=results,
    )

    logger = SafeJsonLogger(request_id="eval-suite", stream=log_stream)
    logger.log(
        "EVAL_RUN_REPORT",
        provider=provider,
        status="ok",
        eval_total=n,
        eval_verified=sum(1 for r in results if r.ast_verified),
        eval_accuracy=round(summary.exact_numeric_accuracy, 4),
        rag_hits_count=sum(r.rag_hits_count for r in results),
        estimated_cost_usd=summary.total_cost_usd,
    )
    return summary


def load_eval_cases(json_path: str | Path) -> list[EvalCase]:
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]
