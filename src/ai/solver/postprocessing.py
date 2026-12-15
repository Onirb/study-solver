"""Deterministic postprocessing and safe AST verification for math/physics & calculus outputs."""

from __future__ import annotations

import ast
import math
import operator
import re

from src.ai.schemas import PostProcessSummary, SolvedItem

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "sen": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
}

_SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}

_EXPR_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|sqrt|sin|sen|cos|tan|log10|log|ln|exp|abs|pi|\*\*|[+\-*/()]|[a-zA-Z]"
)
_IGNORED_LHS_SYMBOLS = frozenset(_SAFE_FUNCS.keys()) | frozenset(_SAFE_CONSTS.keys())
_SYMBOLIC_PROBES = (
    (0.7, 1.3, -0.6, 1.1),
    (-0.8, 1.5, 0.9, -0.4),
    (1.4, -0.6, 1.2, 0.5),
    (2.1, 0.9, -1.1, 1.6),
    (-1.2, -0.5, 1.7, -0.9),
)


def safe_eval_math(expression: str, *, variables: dict[str, float] | None = None) -> float:
    """Safely evaluates an arithmetic/scientific expression via AST whitelist (no eval)."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 400:
        raise ValueError("Expressão matemática vazia ou longa demais.")

    env_vars = variables or {}
    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env_vars:
                return float(env_vars[node.id])
            if node.id in _SAFE_CONSTS:
                return float(_SAFE_CONSTS[node.id])
            raise ValueError(f"Variável ou símbolo não permitido: '{node.id}'.")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Expoente fora do limite seguro.")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or len(node.args) != 1:
                raise ValueError(f"Função não permitida: '{node.func.id}'.")
            return float(fn(_eval(node.args[0])))
        raise ValueError(f"Construção não permitida na expressão: {type(node).__name__}.")

    val = _eval(tree)
    if not math.isfinite(val):
        raise ValueError("Expressão resultou em valor não finito.")
    return val


def _normalize_symbolic_expr(raw: str, *, allow_lhs_strip: bool = False) -> str | None:
    """Normalizes implicit multiplication (e.g. '2xy', '3x^2y^2', '16pi/3') into explicit AST Python math."""
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 300:
        return None
    if allow_lhs_strip and "=" in cleaned and "==" not in cleaned and cleaned.count("=") == 1:
        _, cleaned = cleaned.split("=", 1)
        cleaned = cleaned.strip()
    if not cleaned or "=" in cleaned or "," in cleaned:
        return None

    pre = cleaned.replace("^", "**").replace("−", "-").replace("·", "*")
    tokens = _EXPR_TOKEN_RE.findall(pre)
    if not tokens or "".join(tokens) != re.sub(r"\s+", "", pre):
        return None

    out: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx > 0:
            prev = tokens[idx - 1]
            prev_is_lhs = (
                prev[0].isdigit()
                or prev == ")"
                or prev == "pi"
                or (len(prev) == 1 and prev.isalpha() and prev not in _SAFE_FUNCS)
            )
            curr_is_rhs = (
                tok == "("
                or tok in _SAFE_FUNCS
                or tok == "pi"
                or (len(tok) == 1 and tok.isalpha())
                or (prev == ")" and tok[0].isdigit())
            )
            if prev_is_lhs and curr_is_rhs:
                out.append("*")
        out.append(tok)
    return "".join(out)


def try_parse_numeric_answer(value: float | int | str | None) -> float | None:
    """Parses scalar numbers or closed-form constant expressions (e.g. '2*pi', '16pi/3', '4/3 - 12/e')."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if not isinstance(value, str):
        return None

    normalized = _normalize_symbolic_expr(value, allow_lhs_strip=False)
    if normalized is None:
        return None
    try:
        return safe_eval_math(normalized, variables={})
    except Exception:
        return None


def numerical_derivative(expr: str, var: str, x0: float, *, eps: float = 1e-6) -> float:
    """Central finite-difference derivative df/d(var) at x0."""
    return numerical_partial_derivative(expr, var, {var: x0}, eps=eps)


def numerical_partial_derivative(
    expr: str,
    var: str,
    point: dict[str, float],
    *,
    eps: float = 1e-6,
) -> float:
    """Central finite-difference partial derivative ∂f/∂(var) at a multivariable point."""
    var_name = var.strip()
    if not var_name.isidentifier():
        raise ValueError(f"Nome de variável inválido: '{var}'.")
    if var_name not in point:
        raise ValueError(f"Variável alvo '{var_name}' ausente no ponto fornecido.")

    plus_vars = dict(point)
    plus_vars[var_name] = float(point[var_name]) + eps
    minus_vars = dict(point)
    minus_vars[var_name] = float(point[var_name]) - eps
    f_plus = safe_eval_math(expr, variables=plus_vars)
    f_minus = safe_eval_math(expr, variables=minus_vars)
    return (f_plus - f_minus) / (2.0 * eps)


def numerical_integral_simpson(expr: str, var: str, a: float, b: float, *, n: int = 200) -> float:
    """Composite Simpson 1/3 rule over [a, b] with even n."""
    if n < 2 or n % 2 != 0:
        raise ValueError("Simpson 1/3 exige n par >= 2.")
    h = (b - a) / n
    total = safe_eval_math(expr, variables={var: a}) + safe_eval_math(expr, variables={var: b})
    for i in range(1, n):
        xi = a + i * h
        weight = 4.0 if i % 2 == 1 else 2.0
        total += weight * safe_eval_math(expr, variables={var: xi})
    return (h / 3.0) * total


def expressions_numerically_equivalent(
    expr_a: str,
    expr_b: str,
    *,
    var: str = "x",
    probe_points: tuple[float, ...] = (-1.7, -0.4, 0.6, 1.3, 2.4),
    probe_dicts: list[dict[str, float]] | None = None,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
) -> bool:
    """Checks equivalence of two symbolic expressions by safe AST evaluation across probe points or grids."""
    probes: list[dict[str, float]]
    if probe_dicts is not None:
        if not probe_dicts:
            raise ValueError("probe_dicts não pode ser vazio.")
        probes = probe_dicts
    else:
        probes = [{var: pt} for pt in probe_points]

    for env in probes:
        va = safe_eval_math(expr_a, variables=env)
        vb = safe_eval_math(expr_b, variables=env)
        limit = max(abs_tol, rel_tol * max(abs(va), abs(vb)))
        if abs(va - vb) > limit:
            return False
    return True


def _parse_top_level_call(expression: str) -> tuple[str, list[str]] | None:
    """Parses top-level `name(arg1, arg2, ...)` tracking parenthesis depth so nested calls never split."""
    s = expression.strip()
    open_idx = s.find("(")
    if open_idx <= 0 or not s.endswith(")"):
        return None
    name = s[:open_idx].strip()
    if name not in {"diff", "quad", "partial", "diff_sym", "partial_sym"}:
        return None

    inner = s[open_idx + 1 : -1]
    args: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Parênteses desbalanceados na expressão de verificação.")
        elif ch == "," and depth == 0:
            args.append(inner[start:idx].strip())
            start = idx + 1
    if depth != 0:
        raise ValueError("Parênteses desbalanceados na expressão de verificação.")
    args.append(inner[start:].strip())
    return name, args


def evaluate_verification_expression(expression: str) -> float:
    """Supports scalar AST math as well as diff(expr, var, x0), quad(expr, var, a, b), and partial(expr, var, k=v, ...)."""
    parsed = _parse_top_level_call(expression)
    if parsed is not None:
        func_name, args = parsed
        if func_name == "diff":
            if len(args) != 3:
                raise ValueError("diff exige 3 argumentos: diff(expr, var, x0).")
            expr, var, raw_x0 = args
            if not var.isidentifier():
                raise ValueError(f"Variável inválida em diff: '{var}'.")
            x0 = safe_eval_math(raw_x0)
            return numerical_derivative(expr, var, x0)

        if func_name == "quad":
            if len(args) != 4:
                raise ValueError("quad exige 4 argumentos: quad(expr, var, a, b).")
            expr, var, raw_a, raw_b = args
            if not var.isidentifier():
                raise ValueError(f"Variável inválida em quad: '{var}'.")
            a = safe_eval_math(raw_a)
            b = safe_eval_math(raw_b)
            return numerical_integral_simpson(expr, var, a, b)

        if func_name == "partial":
            if len(args) < 3:
                raise ValueError("partial exige ao menos 3 argumentos: partial(expr, var, k=v, ...).")
            expr = args[0]
            var = args[1]
            if not var.isidentifier():
                raise ValueError(f"Variável inválida em partial: '{var}'.")
            point: dict[str, float] = {}
            for binding in args[2:]:
                if "=" not in binding:
                    raise ValueError(f"Atribuição de ponto inválida em partial: '{binding}'.")
                key, raw_val = binding.split("=", 1)
                key = key.strip()
                if not key.isidentifier():
                    raise ValueError(f"Nome de variável inválido em partial: '{key}'.")
                point[key] = safe_eval_math(raw_val)
            return numerical_partial_derivative(expr, var, point)

    return safe_eval_math(expression)


def _extract_free_variables(expr: str, target_var: str) -> list[str]:
    tree = ast.parse(expr, mode="eval")
    names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id not in _IGNORED_LHS_SYMBOLS
    }
    names.add(target_var)
    return sorted(names)


def verify_symbolic_derivative(
    expression: str,
    candidate_answer: str,
    *,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-4,
) -> tuple[bool, int]:
    """Verifies diff_sym(expr, var) or partial_sym(expr, var) across deterministic probe points."""
    parsed = _parse_top_level_call(expression)
    if parsed is None or parsed[0] not in {"diff_sym", "partial_sym"}:
        raise ValueError("Expressão simbólica deve usar diff_sym(expr, var) ou partial_sym(expr, var).")
    func_name, args = parsed
    if len(args) != 2:
        raise ValueError(f"{func_name} exige 2 argumentos: {func_name}(expr, var).")

    raw_expr, raw_var = args[0], args[1].strip()
    if not raw_var.isidentifier():
        raise ValueError(f"Variável inválida em {func_name}: '{raw_var}'.")

    norm_expr = _normalize_symbolic_expr(raw_expr, allow_lhs_strip=False)
    norm_answer = _normalize_symbolic_expr(candidate_answer, allow_lhs_strip=True)
    if norm_expr is None or norm_answer is None:
        raise ValueError("Não foi possível normalizar a expressão ou derivada simbólica.")

    variables = _extract_free_variables(norm_expr, raw_var)
    if len(variables) == 1:
        probes = [{variables[0]: pt} for pt in (-1.3, -0.4, 0.7, 1.4, 2.1)]
    else:
        probes = [
            {var_name: vec[idx % len(vec)] + 0.13 * (idx // len(vec)) for idx, var_name in enumerate(variables)}
            for vec in _SYMBOLIC_PROBES
        ]

    valid_points = 0
    for env in probes:
        try:
            expected = numerical_partial_derivative(norm_expr, raw_var, env)
            actual = safe_eval_math(norm_answer, variables=env)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        valid_points += 1
        limit = max(abs_tol, rel_tol * max(abs(expected), abs(actual)))
        if abs(expected - actual) > limit:
            return False, valid_points

    if valid_points < 3:
        raise ValueError("Pontos de prova válidos insuficientes para verificar derivada simbólica.")
    return True, valid_points


def postprocess_items(
    items: list[SolvedItem],
    *,
    review_threshold: float = 0.75,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
) -> tuple[list[SolvedItem], PostProcessSummary]:
    """Verifies numeric/calculus and symbolic derivative expressions against reported answers."""
    verified_count = 0
    mismatch_count = 0
    unverified_count = 0
    min_confidence = 1.0
    reasons: list[str] = []
    processed: list[SolvedItem] = []

    for item in items:
        min_confidence = min(min_confidence, item.confidence)
        updated = item.model_copy(deep=True)
        parsed_call = None
        if item.numeric_expression:
            try:
                parsed_call = _parse_top_level_call(item.numeric_expression)
            except Exception:
                parsed_call = None

        if parsed_call is not None and parsed_call[0] in {"diff_sym", "partial_sym"}:
            try:
                matched, n_pts = verify_symbolic_derivative(
                    item.numeric_expression,  # type: ignore[arg-type]
                    str(item.answer_value),
                )
                if matched:
                    updated.verification_status = "verified"
                    updated.verification_note = (
                        f"Derivada simbólica conferida em {n_pts} pontos de prova via AST/diferenças finitas."
                    )
                    verified_count += 1
                else:
                    updated.verification_status = "mismatch"
                    updated.verification_note = "Divergência na derivada simbólica nos pontos de prova numéricos."
                    mismatch_count += 1
                    reasons.append(f"{item.question_id}: divergência na derivada simbólica.")
            except Exception as exc:
                updated.verification_status = "unverified"
                updated.verification_note = f"Derivada simbólica não verificável via AST ({type(exc).__name__})."
                unverified_count += 1
                reasons.append(f"{item.question_id}: derivada simbólica não pôde ser conferida.")
        else:
            parsed_answer = try_parse_numeric_answer(item.answer_value)

            if item.numeric_expression and parsed_answer is not None:
                try:
                    computed = evaluate_verification_expression(item.numeric_expression)
                    updated.computed_value = round(computed, 8)
                    diff = abs(computed - parsed_answer)
                    limit = max(abs_tol, rel_tol * max(abs(computed), abs(parsed_answer)))
                    if diff <= limit:
                        updated.verification_status = "verified"
                        updated.verification_note = "Expressão conferida deterministicamente via AST/cálculo numérico."
                        verified_count += 1
                    else:
                        updated.verification_status = "mismatch"
                        updated.verification_note = (
                            f"Divergência numérica: modelo={item.answer_value}, verificação={updated.computed_value}."
                        )
                        mismatch_count += 1
                        reasons.append(
                            f"{item.question_id}: divergência numérica ({item.answer_value} != {updated.computed_value})."
                        )
                except Exception as exc:
                    updated.verification_status = "unverified"
                    updated.verification_note = f"Expressão não verificável via AST ({type(exc).__name__})."
                    unverified_count += 1
                    reasons.append(f"{item.question_id}: expressão numérica não pôde ser conferida.")
            else:
                updated.verification_status = "unverified"
                unverified_count += 1

        if item.confidence < review_threshold:
            reasons.append(f"{item.question_id}: confiança {item.confidence:.2f} < limiar {review_threshold:.2f}.")

        processed.append(updated)

    if not items:
        min_confidence = 0.0
        reasons.append("Nenhum item extraído/resolvido no documento.")

    needs_review = mismatch_count > 0 or min_confidence < review_threshold or not items
    summary = PostProcessSummary(
        verified_count=verified_count,
        mismatch_count=mismatch_count,
        unverified_count=unverified_count,
        min_confidence=round(min_confidence, 4),
        needs_human_review=needs_review,
        review_reasons=reasons,
    )
    return processed, summary
