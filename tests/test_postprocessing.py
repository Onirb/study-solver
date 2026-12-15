"""Tests for deterministic AST verification and mismatch detection in postprocessing."""

from __future__ import annotations

import pytest

from src.ai.schemas import SolvedItem
from src.ai.solver.postprocessing import postprocess_items, safe_eval_math, try_parse_numeric_answer


def test_safe_eval_math_allows_math_and_blocks_code_injection():
    assert safe_eval_math("0.5 * 4 * 5^2") == pytest.approx(50.0)
    assert safe_eval_math("sqrt(144) + 2*3") == pytest.approx(18.0)

    with pytest.raises(ValueError):
        safe_eval_math("__import__('os').system('echo x')")

    with pytest.raises(ValueError):
        safe_eval_math("2 ** 500")


def test_postprocessing_detects_silent_mismatch_and_triggers_review():
    correct_item = SolvedItem(
        question_id="Q1",
        topic="Energia Cinética",
        statement_summary="m=4 kg, v=5 m/s",
        formula_used="0.5 * m * v^2",
        numeric_expression="0.5 * 4 * (5**2)",
        answer_value=50.0,
        unit="J",
        confidence=0.95,
    )
    wrong_item = SolvedItem(
        question_id="Q2",
        topic="Energia Cinética",
        statement_summary="m=4 kg, v=5 m/s (esqueceu 1/2)",
        formula_used="m * v^2",
        numeric_expression="0.5 * 4 * (5**2)",
        answer_value=100.0,
        unit="J",
        confidence=0.98,
    )

    items, summary = postprocess_items([correct_item, wrong_item], review_threshold=0.75)
    assert items[0].verification_status == "verified"
    assert items[1].verification_status == "mismatch"
    assert items[1].computed_value == pytest.approx(50.0)
    assert summary.verified_count == 1
    assert summary.mismatch_count == 1
    assert summary.needs_human_review is True


def test_solved_item_coerces_numeric_string_answers_for_response_schema():
    num_item = SolvedItem(
        question_id="Q1",
        topic="Derivadas Parciais",
        statement_summary="M_x(2,1)",
        numeric_expression="partial(100 + 3*x**2 + 2*x*y + 4*y**2, x, x=2, y=1)",
        answer_value="14.0",
        confidence=0.95,
    )
    sym_item = SolvedItem(
        question_id="Q2",
        topic="Integrais",
        statement_summary="Primitiva",
        answer_value="x^2 + C",
        confidence=0.85,
    )
    assert isinstance(num_item.answer_value, float) and num_item.answer_value == 14.0
    assert isinstance(sym_item.answer_value, str) and sym_item.answer_value == "x^2 + C"

    items, summary = postprocess_items([num_item], review_threshold=0.75)
    assert items[0].verification_status == "verified"
    assert summary.verified_count == 1


def test_closed_form_symbolic_constants_parse_and_verify():
    import math

    assert try_parse_numeric_answer("2*pi") == pytest.approx(2 * math.pi)
    assert try_parse_numeric_answer("16pi/3") == pytest.approx(16 * math.pi / 3)
    assert try_parse_numeric_answer("pi") == pytest.approx(math.pi)
    assert try_parse_numeric_answer("4/3 - 12/e") == pytest.approx(4 / 3 - 12 / math.e)
    assert try_parse_numeric_answer("2/3") == pytest.approx(2 / 3)
    assert try_parse_numeric_answer("1.5e-3") == pytest.approx(0.0015)

    assert try_parse_numeric_answer("x^2 + C") is None
    assert try_parse_numeric_answer("dM/dx = 14, dM/dy = 12") is None

    vol_item = SolvedItem(
        question_id="Q1",
        topic="Volume de rotação",
        statement_summary="Disco y = sqrt(x) em [0, 2]",
        numeric_expression="quad(pi * x, x, 0, 2)",
        answer_value="2*pi",
        confidence=0.95,
    )
    items, summary = postprocess_items([vol_item], review_threshold=0.75)
    assert items[0].verification_status == "verified"
    assert summary.verified_count == 1
