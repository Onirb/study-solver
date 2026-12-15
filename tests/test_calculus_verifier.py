"""Tests for numerical calculus verification (diff, quad, expression equivalence) without SymPy."""

from __future__ import annotations

import math

import pytest

from src.ai.schemas import SolvedItem
from src.ai.solver.postprocessing import (
    evaluate_verification_expression,
    expressions_numerically_equivalent,
    numerical_derivative,
    numerical_integral_simpson,
    numerical_partial_derivative,
    postprocess_items,
)


def test_numerical_derivative_integral_and_equivalence():
    assert numerical_derivative("3*x**4", "x", 2.0) == pytest.approx(96.0, rel=1e-5)
    assert numerical_integral_simpson("x**2", "x", 0.0, 3.0) == pytest.approx(9.0, rel=1e-6)
    assert numerical_integral_simpson("x**3 - 2*x", "x", -2.0, 2.0) == pytest.approx(0.0, abs=1e-8)

    assert evaluate_verification_expression("diff(cos(t)**2 + 3*sin(t)**2, t, 0.78539816)") == pytest.approx(2.0, rel=1e-5)
    assert evaluate_verification_expression("quad(x**2, x, 0, 2)") == pytest.approx(8.0 / 3.0, rel=1e-6)

    assert expressions_numerically_equivalent("(x + 1)^2", "x^2 + 2*x + 1", var="x") is True
    assert expressions_numerically_equivalent("2*x", "3*x", var="x") is False

    with pytest.raises(ValueError):
        evaluate_verification_expression("diff(__import__('os').system('echo x'), x, 1)")


def test_postprocess_verifies_calculus_and_flags_wrong_derivative():
    ok_item = SolvedItem(
        question_id="C1",
        topic="Derivadas",
        statement_summary="Derivada de 3x^4 em x=2",
        numeric_expression="diff(3*x**4, x, 2)",
        answer_value=96.0,
        confidence=0.95,
    )
    bad_item = SolvedItem(
        question_id="C2",
        topic="Derivadas",
        statement_summary="Derivada de 3x^4 em x=2 (erro no expoente)",
        numeric_expression="diff(3*x**4, x, 2)",
        answer_value=48.0,
        confidence=0.98,
    )

    items, summary = postprocess_items([ok_item, bad_item], review_threshold=0.75)
    assert items[0].verification_status == "verified"
    assert items[1].verification_status == "mismatch"
    assert summary.verified_count == 1
    assert summary.mismatch_count == 1
    assert summary.needs_human_review is True


def test_multivariable_partial_derivative_and_integrals_with_nested_calls():
    # M(x,y) = 100 + 3x^2 + 2xy + 4y^2 -> M_x(2,1)=14, M_y(2,1)=12
    assert numerical_partial_derivative("100 + 3*x**2 + 2*x*y + 4*y**2", "x", {"x": 2.0, "y": 1.0}) == pytest.approx(14.0, rel=1e-5)
    assert evaluate_verification_expression("partial(100 + 3*x**2 + 2*x*y + 4*y**2, y, x=2, y=1)") == pytest.approx(12.0, rel=1e-5)

    # T(x,y) = 25 + 2*x*y^2/(2+x) + 12*e^-y -> T_y(1,1) = 4/3 - 12/e
    assert evaluate_verification_expression("partial(25 + 2*x*y**2/(2+x) + 12*exp(-y), y, x=1, y=1)") == pytest.approx(
        4.0 / 3.0 - 12.0 / math.e, rel=1e-5
    )

    # Multivariable chain rule: z = ln(1 + (x*y)^2 + (x^2 - y)^2) at (1,2) -> z_x = 2/3, z_y = 1
    assert evaluate_verification_expression("partial(ln(1 + (x*y)**2 + (x**2 - y)**2), x, x=1, y=2)") == pytest.approx(
        2.0 / 3.0, rel=1e-5
    )
    assert evaluate_verification_expression("partial(ln(1 + (x*y)**2 + (x**2 - y)**2), y, x=1, y=2)") == pytest.approx(
        1.0, rel=1e-5
    )

    # W(x,y) composite power: W_x(1,1)=89/2, W_y(1,1)=247/2
    w_expr = "90 + 4*(x+2*y)**2 + 3*(x+2*y)*(x*y+2*y**2) + 10*ln(1+x*y+2*y**2)"
    assert evaluate_verification_expression(f"partial({w_expr}, x, x=1, y=1)") == pytest.approx(89.0 / 2.0, rel=1e-5)
    assert evaluate_verification_expression(f"partial({w_expr}, y, x=1, y=1)") == pytest.approx(247.0 / 2.0, rel=1e-5)

    # Nested sqrt bounds in quad and pi factor inside washer volume
    assert evaluate_verification_expression("quad(pi*((x+2)**2 - 1), x, 0, 1)") == pytest.approx(16.0 * math.pi / 3.0, rel=1e-6)
    assert evaluate_verification_expression("quad((4 - x**2) - x**2, x, -sqrt(2), sqrt(2))") == pytest.approx(
        16.0 * math.sqrt(2.0) / 3.0, rel=1e-5
    )

    # Multivariable expression equivalence across probe grid
    grid = [{"x": 1.0, "y": 2.0}, {"x": -1.5, "y": 0.7}, {"x": 2.2, "y": -0.9}]
    assert expressions_numerically_equivalent(
        "2*x*y**2 + 4*x*(x**2 - y)",
        "2*x*y**2 + 4*x**3 - 4*x*y",
        probe_dicts=grid,
    ) is True

    # Security and argument validation
    with pytest.raises(ValueError):
        evaluate_verification_expression("partial(__import__('os').system('x'), x, x=1, y=2)")
    with pytest.raises(ValueError):
        evaluate_verification_expression("partial(x*y, z, x=1, y=2)")


def test_postprocess_verifies_symbolic_derivatives_and_flags_mismatches():
    items = [
        SolvedItem(
            question_id="Q1",
            topic="Regra da potência e soma",
            statement_summary="Derive f(x) = 4x^3 - 3x^2 + 2x - 5",
            numeric_expression="diff_sym(4*x**3 - 3*x**2 + 2*x - 5, x)",
            answer_value="12x^2 - 6x + 2",
            unit="adimensional",
            confidence=0.96,
        ),
        SolvedItem(
            question_id="Q2",
            topic="Regra do produto",
            statement_summary="Derive g(x) = x^2 * sin(x)",
            numeric_expression="diff_sym(x**2 * sin(x), x)",
            answer_value="g'(x) = 2x sin(x) + x^2 cos(x)",
            confidence=0.95,
        ),
        SolvedItem(
            question_id="Q7b",
            topic="Derivadas Parciais",
            statement_summary="Calcule G_y de G(x,y) = x^2*y^3 - 2xy",
            numeric_expression="partial_sym(x**2 * y**3 - 2*x*y, y)",
            answer_value="3x^2y^2 - 2x",
            confidence=0.95,
        ),
        SolvedItem(
            question_id="Q8a",
            topic="Derivadas Parciais e Quociente",
            statement_summary="Calcule H_x de H(x,y) = (x^2 + y)/(x - y)",
            numeric_expression="partial_sym((x**2 + y)/(x - y), x)",
            answer_value="(x^2 - 2xy - y)/(x - y)^2",
            confidence=0.94,
        ),
        SolvedItem(
            question_id="Q_ERR",
            topic="Derivadas Parciais",
            statement_summary="Derivada errada de sinal em G_x",
            numeric_expression="partial_sym(x**2 * y**3 - 2*x*y, x)",
            answer_value="2x*y^3 + 2y",
            confidence=0.99,
        ),
    ]

    processed, summary = postprocess_items(items, review_threshold=0.75)
    assert [it.verification_status for it in processed[:4]] == ["verified", "verified", "verified", "verified"]
    assert processed[4].verification_status == "mismatch"
    assert summary.verified_count == 4
    assert summary.mismatch_count == 1
    assert summary.needs_human_review is True
