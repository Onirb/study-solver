"""Tests for held-out evaluation suite and anti-leakage guard."""

from __future__ import annotations

import json
from pathlib import Path

from cli.main import main as cli_main
from src.eval.evaluator import load_eval_cases, run_eval_suite
from src.repositories.knowledge_db import KnowledgeEntry, KnowledgeRepository
from src.services.ingestor import load_json_knowledge
from src.services.report_formatter import format_eval_markdown

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_eval_suite_with_and_without_rag_and_no_leakage(tmp_path: Path):
    db_path = tmp_path / "calc_kb.sqlite"
    repo = KnowledgeRepository(db_path)
    ingest_res = load_json_knowledge(FIXTURES / "calculus_kb.json", repo)
    assert ingest_res.sections_ingested == 6

    cases = load_eval_cases(FIXTURES / "calculus_eval.json")
    assert len(cases) == 6

    no_rag = run_eval_suite(cases, provider="mock", use_rag=False)
    assert no_rag.total_cases == 6
    assert no_rag.leakage_detected is False
    assert no_rag.schema_valid_rate == 1.0
    assert no_rag.exact_numeric_accuracy == 1.0
    assert no_rag.ast_verified_rate == 1.0
    assert no_rag.rag_hit_rate == 0.0

    with_rag = run_eval_suite(cases, provider="mock", knowledge_db_path=db_path, use_rag=True)
    assert with_rag.leakage_detected is False
    assert with_rag.schema_valid_rate == 1.0
    assert with_rag.exact_numeric_accuracy == 1.0
    assert with_rag.ast_verified_rate == 1.0
    assert with_rag.rag_hit_rate > 0.5


def test_eval_suite_flags_leakage_if_eval_id_exists_in_rag(tmp_path: Path):
    db_path = tmp_path / "leaked_kb.sqlite"
    repo = KnowledgeRepository(db_path)
    load_json_knowledge(FIXTURES / "calculus_kb.json", repo)
    # Deliberately leak one held-out eval ID into split='rag'
    repo.upsert_entry(
        KnowledgeEntry(
            entry_id="eval_c1_der_01",
            discipline="calculo_1",
            topic="derivadas",
            title="Questao vazada",
            body="Resposta vazada",
            split="rag",
        )
    )

    cases = load_eval_cases(FIXTURES / "calculus_eval.json")
    res = run_eval_suite(cases, provider="mock", knowledge_db_path=db_path, use_rag=True)
    assert res.leakage_detected is True
    assert "eval_c1_der_01" in res.leaked_ids


def test_cli_save_json_and_md_for_eval_and_run(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setenv("COST_DB_PATH", "none")
    eval_json_out = tmp_path / "out" / "eval.json"
    eval_md_out = tmp_path / "out" / "eval.md"
    rc_eval = cli_main(
        [
            "eval",
            str(FIXTURES / "calculus_eval.json"),
            "--provider",
            "mock",
            "--save-json",
            str(eval_json_out),
            "--save-md",
            str(eval_md_out),
        ]
    )
    assert rc_eval == 0
    assert eval_json_out.exists() and eval_md_out.exists()
    eval_payload = json.loads(eval_json_out.read_text(encoding="utf-8"))
    assert eval_payload["total_cases"] == 6
    eval_md = eval_md_out.read_text(encoding="utf-8")
    assert "# Relatório de Avaliação" in eval_md
    assert "eval_c1_der_01" in eval_md

    q_path = tmp_path / "questao.md"
    q_path.write_text("Calcule a derivada de f(x) = 3*x^4 em x = 2.", encoding="utf-8")
    run_json_out = tmp_path / "out" / "run.json"
    run_md_out = tmp_path / "out" / "run.md"
    rc_run = cli_main(
        [
            "run",
            str(q_path),
            "--provider",
            "mock",
            "--save-json",
            str(run_json_out),
            "--save-md",
            str(run_md_out),
        ]
    )
    assert rc_run == 0
    assert run_json_out.exists() and run_md_out.exists()
    run_payload = json.loads(run_json_out.read_text(encoding="utf-8"))
    assert run_payload["solved_items"][0]["answer_value"] == 96.0
    run_md = run_md_out.read_text(encoding="utf-8")
    assert "# Relatório de Execução" in run_md
    assert "Q1 —" in run_md
    capsys.readouterr()


def test_eval_suite_records_provider_error_per_case_without_aborting(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cases = load_eval_cases(FIXTURES / "calculus_eval.json")[:2]
    summary = run_eval_suite(cases, provider="openai", use_rag=False)
    assert summary.total_cases == 2
    assert summary.schema_valid_rate == 0.0
    assert all(r.error_code == "PROVIDER_CONFIG_ERROR" for r in summary.results)
    md = format_eval_markdown(summary)
    assert "PROVIDER_CONFIG_ERROR" in md
