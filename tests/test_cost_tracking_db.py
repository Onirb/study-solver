"""Tests for real-time SQLite cost tracking DB, privacy guarantees, quotas, and CLI costs."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from cli.main import main as cli_main
from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.ai.schemas import PipelineRequest
from src.eval.evaluator import load_eval_cases, run_eval_suite
from src.exceptions import ProviderRateLimitError
from src.handlers.default_pipeline import run_pipeline
from src.repositories.cost_db import SQLiteCostRepository
from src.services.cost_tracker import estimate_call_cost_usd


class _SuccessGeminiStub(BaseLLMProvider):
    name = "gemini"
    model = "gemini-3.5-flash-lite"

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        return LLMResult(
            provider=self.name,
            model=self.model,
            payload={
                "solved_items": [
                    {
                        "question_id": "Q1",
                        "topic": "Derivadas Parciais",
                        "statement_summary": "Teste custo",
                        "numeric_expression": "partial(x**2, x, x=3)",
                        "steps": ["2*3 = 6"],
                        "answer_value": 6.0,
                        "confidence": 0.95,
                    }
                ],
                "extracted_fields": [],
            },
            input_tokens=1000,
            output_tokens=200,
            estimated_cost_usd=estimate_call_cost_usd("gemini", "gemini-3.5-flash-lite", 1000, 200),
        )


class _FlakyOnceStub(BaseLLMProvider):
    name = "gemini"
    model = "gemini-2.5-flash"

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, *, system_prompt: str, user_prompt: str, images=None, timeout_s: float = 60.0) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            raise ProviderRateLimitError("429")
        return _SuccessGeminiStub().invoke(system_prompt=system_prompt, user_prompt=user_prompt)


def test_real_time_cost_db_records_pipeline_eval_and_respects_billing_tier(tmp_path: Path, monkeypatch):
    cost_db = tmp_path / "telemetry" / "usage_costs.sqlite"
    secret_doc = "CONTEUDO_PRIVADO_DOCUMENTO Calcule f'(x) de f(x) = x^2 em x = 3."
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSecretNeverPersistInDb")
    monkeypatch.setenv("BILLING_TIER", "free")

    req = PipelineRequest(
        request_id="req-cost-free",
        filename="privado.md",
        content_base64=base64.b64encode(secret_doc.encode("utf-8")).decode("ascii"),
        provider="gemini",
        cost_db_path=str(cost_db),
    )
    run_pipeline(req, providers=[_SuccessGeminiStub()], retry_delay_s=0.0)

    monkeypatch.setenv("BILLING_TIER", "paid")
    req_paid = PipelineRequest(
        request_id="req-cost-paid",
        filename="privado.md",
        content_base64=base64.b64encode(secret_doc.encode("utf-8")).decode("ascii"),
        provider="gemini",
        cost_db_path=str(cost_db),
    )
    run_pipeline(req_paid, providers=[_FlakyOnceStub()], retry_delay_s=0.0)

    repo = SQLiteCostRepository(cost_db)
    snap = repo.export_snapshot(limit=10, days=7)
    assert snap["totals"]["total_calls"] == 3  # 1 ok + 1 retryable_error + 1 ok
    assert snap["totals"]["ok_calls"] == 2
    assert snap["totals"]["error_calls"] == 1
    assert snap["totals"]["input_tokens"] == 2000
    assert snap["totals"]["output_tokens"] == 400
    # 1st call: free -> billed=0, list=0.00018; 2nd retryable_error -> 0; 3rd paid -> billed=list=0.00018
    assert snap["totals"]["list_price_usd"] == 0.00036
    assert snap["totals"]["billed_cost_usd"] == 0.00018

    by_model = {f"{m['provider']}/{m['model']}": m for m in snap["by_model"]}
    g35 = by_model["gemini/gemini-3.5-flash-lite"]
    assert g35["quota_rpm"] == 15
    assert g35["quota_rpd"] == 500
    assert g35["rpm_last_60s"] == 2
    assert g35["rpd_today_utc"] == 2

    # Privacy guard: neither raw prompt nor API key ever lands inside the sqlite database
    raw_bytes = cost_db.read_bytes()
    assert b"CONTEUDO_PRIVADO_DOCUMENTO" not in raw_bytes
    assert b"AIzaSecretNeverPersistInDb" not in raw_bytes


def test_cli_costs_and_eval_persist_to_cost_db(tmp_path: Path, capsys):
    cost_db = tmp_path / "costs.sqlite"
    fixtures = Path(__file__).resolve().parent / "fixtures" / "calculus_eval.json"
    cases = load_eval_cases(fixtures)[:2]
    run_eval_suite(cases, provider="mock", cost_db_path=cost_db)

    md_out = tmp_path / "costs.md"
    json_out = tmp_path / "costs.json"
    rc = cli_main(
        [
            "costs",
            "--cost-db-path",
            str(cost_db),
            "--save-md",
            str(md_out),
            "--save-json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.exists() and json_out.exists()
    snap = json.loads(json_out.read_text(encoding="utf-8"))
    assert snap["totals"]["total_calls"] == 2
    md = md_out.read_text(encoding="utf-8")
    assert "mock-physics-math-v2" in md
    assert "Uso e Custo por Provedor" in md
    capsys.readouterr()
