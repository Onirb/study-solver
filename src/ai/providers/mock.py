"""Deterministic offline mock LLM provider supporting physics, math, Calculus I/II, and RAG hints."""

from __future__ import annotations

import re
from typing import Any

from src.ai.providers.base import BaseLLMProvider, LLMResult
from src.services.chunker import estimate_tokens

_KB_ID_RE = re.compile(r"\[KB:([A-Za-z0-9_\-]+)\s*\|")
_TIP_RE = re.compile(r"^Orientação instrucional:\s*(.+)$", re.MULTILINE)
_MISTAKE_RE = re.compile(r"^Erros comuns:\s*(.+)$", re.MULTILINE)


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _extract_rag_metadata(user_prompt: str) -> tuple[list[str], str | None, str | None]:
    cited = list(dict.fromkeys(_KB_ID_RE.findall(user_prompt)))
    tip_m = _TIP_RE.search(user_prompt)
    err_m = _MISTAKE_RE.search(user_prompt)
    return cited, (tip_m.group(1).strip() if tip_m else None), (err_m.group(1).strip() if err_m else None)


class MockLLMProvider(BaseLLMProvider):
    name = "mock"
    model = "mock-physics-math-v2"
    max_input_chars = 6000
    supports_images = True

    def __init__(self, *, model: str | None = None) -> None:
        self.model = model or self.__class__.model

    def _solve_chunk(self, text: str) -> list[dict[str, Any]]:
        cited_ids, kb_tip, kb_mistake = _extract_rag_metadata(text)
        items: list[dict[str, Any]] = []

        # Restrict question detection to the document chunk when RAG context is present
        doc_part = text.split("TRECHO DO DOCUMENTO:\n", 1)[-1]

        # Pattern 1: Kinetic energy (m=... kg, v=... m/s)
        ke_m = re.search(r"m\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*kg", doc_part, re.IGNORECASE)
        ke_v = re.search(r"v\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*m/s", doc_part, re.IGNORECASE)
        if ke_m and ke_v:
            m = _to_float(ke_m.group(1))
            v = _to_float(ke_v.group(1))
            val = 0.5 * m * (v ** 2)
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Física · Energia Cinética",
                    "statement_summary": f"Massa m={m} kg e velocidade v={v} m/s.",
                    "formula_used": "E_k = 0.5 * m * v^2",
                    "numeric_expression": f"0.5 * {m} * ({v}**2)",
                    "steps": [
                        f"Identificar massa m = {m} kg e velocidade v = {v} m/s.",
                        f"Aplicar E_k = 0.5 * {m} * {v}^2 = {val} J.",
                    ],
                    "answer_value": val,
                    "unit": "J",
                    "confidence": 0.96,
                    "instructional_tip": kb_tip or "Verifique sempre as unidades no SI e o fator 1/2.",
                    "common_mistake_alert": kb_mistake or "Omitir o fator 1/2 ou não elevar v ao quadrado.",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 2: Ohm's law (R=... ohm/Ω, I=... A)
        ohm_r = re.search(r"R\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*(?:ohm|ohms|Ω)", doc_part, re.IGNORECASE)
        ohm_i = re.search(r"I\s*=\s*([0-9]+(?:[.,][0-9]+)?)\s*A\b", doc_part, re.IGNORECASE)
        if ohm_r and ohm_i:
            r = _to_float(ohm_r.group(1))
            i_cur = _to_float(ohm_i.group(1))
            val = r * i_cur
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Física · Lei de Ohm",
                    "statement_summary": f"Resistência R={r} Ω e corrente I={i_cur} A.",
                    "formula_used": "V = R * I",
                    "numeric_expression": f"{r} * {i_cur}",
                    "steps": [f"Multiplicar V = {r} * {i_cur} = {val} V."],
                    "answer_value": val,
                    "unit": "V",
                    "confidence": 0.95,
                    "instructional_tip": kb_tip or "Confirme corrente em amperes (A) e resistência em ohms (Ω).",
                    "common_mistake_alert": kb_mistake or "Inverter a razão V/I ao isolar a grandeza.",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 3: Calculus I derivative of f(x) = a*x^n at x = x0
        der_m = re.search(
            r"derivada\s+de\s+f\(x\)\s*=\s*(?:([0-9]+(?:[.,][0-9]+)?)\s*\*?\s*)?x\^([0-9]+)\s*(?:em|no\s+ponto)\s*x\s*=\s*(-?[0-9]+(?:[.,][0-9]+)?)",
            doc_part,
            re.IGNORECASE,
        )
        if der_m:
            coef = _to_float(der_m.group(1)) if der_m.group(1) else 1.0
            power = int(der_m.group(2))
            x0 = _to_float(der_m.group(3))
            val = coef * power * (x0 ** (power - 1))
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Cálculo 1 · Derivadas",
                    "statement_summary": f"Derivada de f(x)={coef}*x^{power} em x={x0}.",
                    "formula_used": "d/dx (c*x^n) = c*n*x^(n-1)",
                    "numeric_expression": f"diff({coef}*x**{power}, x, {x0})",
                    "steps": [
                        f"Aplicar regra do tombo: f'(x) = {coef * power}*x^{power - 1}.",
                        f"Avaliar em x = {x0}: f'({x0}) = {val}.",
                    ],
                    "answer_value": val,
                    "unit": "adimensional",
                    "confidence": 0.95,
                    "instructional_tip": kb_tip or "Aplique a regra do tombo antes de substituir o ponto x₀.",
                    "common_mistake_alert": kb_mistake or "Substituir x₀ antes de derivar (resultando em zero).",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 4: Definite integral of f(x) = x^2 in [a, b] or x^3 - 2x in [a, b]
        int_sq = re.search(
            r"integral\s+definida\s+de\s+f\(x\)\s*=\s*x\^2\s+(?:de|em)\s*\[?\s*(-?[0-9]+(?:[.,][0-9]+)?)\s*(?:,|a|até)\s*(-?[0-9]+(?:[.,][0-9]+)?)\s*\]?",
            doc_part,
            re.IGNORECASE,
        )
        if int_sq:
            a = _to_float(int_sq.group(1))
            b = _to_float(int_sq.group(2))
            val = (b ** 3 - a ** 3) / 3.0
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Cálculo 1 · Integrais Definidas",
                    "statement_summary": f"Integral de x^2 no intervalo [{a}, {b}].",
                    "formula_used": "F(b) - F(a) com F(x) = x^3 / 3",
                    "numeric_expression": f"quad(x**2, x, {a}, {b})",
                    "steps": [
                        "Encontrar primitiva F(x) = x^3 / 3.",
                        f"Avaliar F({b}) - F({a}) = {val:.6g}.",
                    ],
                    "answer_value": round(val, 6),
                    "unit": "adimensional",
                    "confidence": 0.96,
                    "instructional_tip": kb_tip or "Subtraia F(b) - F(a) respeitando a orientação dos limites.",
                    "common_mistake_alert": kb_mistake or "Esquecer de dividir o novo expoente (x^3/3).",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 5: Calculus II directional derivative / gradient magnitude for z = x^2 + y^2 at (x0, y0)
        grad_m = re.search(
            r"(?:norma\s+do\s+gradiente|inclinacao\s+maxima|gradiente).*?z\s*=\s*x\^2\s*\+\s*y\^2.*?\(\s*(-?[0-9]+(?:[.,][0-9]+)?)\s*,\s*(-?[0-9]+(?:[.,][0-9]+)?)\s*\)",
            doc_part,
            re.IGNORECASE | re.DOTALL,
        )
        if grad_m:
            x0 = _to_float(grad_m.group(1))
            y0 = _to_float(grad_m.group(2))
            gx = 2.0 * x0
            gy = 2.0 * y0
            val = (gx ** 2 + gy ** 2) ** 0.5
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Cálculo 2 · Gradiente e Derivada Direcional",
                    "statement_summary": f"Norma ||∇z|| para z = x^2 + y^2 em ({x0}, {y0}).",
                    "formula_used": "∇z = (2x, 2y); ||∇z|| = sqrt((2x)^2 + (2y)^2)",
                    "numeric_expression": f"sqrt((2*{x0})**2 + (2*{y0})**2)",
                    "steps": [
                        f"Calcular parciais: ∂z/∂x = {gx}, ∂z/∂y = {gy}.",
                        f"A inclinação máxima ocorre na direção de ∇z e vale ||∇z|| = {val:.6g}.",
                    ],
                    "answer_value": round(val, 6),
                    "unit": "adimensional",
                    "confidence": 0.95,
                    "instructional_tip": kb_tip or "A derivada direcional é máxima ao longo de ∇z e vale ||∇z||.",
                    "common_mistake_alert": kb_mistake or "Esquecer de normalizar a direção u ou somar parciais sem norma euclidiana.",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 6: Calculus II chain rule dL/dt for x=cos(t), y=sin(t), L=x^2 + wy*y^2
        chain_m = re.search(
            r"L\s*=\s*x\^2\s*\+\s*([0-9]+(?:[.,][0-9]+)?)\s*\*?\s*y\^2.*?t\s*=\s*([0-9]+(?:[.,][0-9]+)?)",
            doc_part,
            re.IGNORECASE | re.DOTALL,
        )
        if chain_m:
            import math

            wy = _to_float(chain_m.group(1))
            t0 = _to_float(chain_m.group(2))
            val = (wy - 1.0) * math.sin(2.0 * t0)
            items.append(
                {
                    "question_id": f"Q{len(items) + 1}",
                    "topic": "Cálculo 2 · Regra da Cadeia",
                    "statement_summary": f"dL/dt para x=cos(t), y=sen(t), L=x^2+{wy}*y^2 em t={t0}.",
                    "formula_used": "dL/dt = (∂L/∂x)(dx/dt) + (∂L/∂y)(dy/dt) = (wy - 1)*sen(2t)",
                    "numeric_expression": f"diff(cos(t)**2 + {wy}*sin(t)**2, t, {t0})",
                    "steps": [
                        "Somar os dois caminhos da regra da cadeia via x(t) e y(t).",
                        f"Avaliar ({wy} - 1)*sen(2*{t0}) = {val:.6g}.",
                    ],
                    "answer_value": round(val, 6),
                    "unit": "adimensional",
                    "confidence": 0.95,
                    "instructional_tip": kb_tip or "Some as duas parcelas da regra da cadeia; quando wy=1 há cancelamento exato.",
                    "common_mistake_alert": kb_mistake or "Derivar apenas em relação a x(t) ignorando a contribuição via y(t).",
                    "cited_entry_ids": cited_ids,
                }
            )

        # Pattern 7: Linear equation ax + b = c
        lin = re.search(
            r"([0-9]+(?:[.,][0-9]+)?)\s*\*?\s*x\s*([+\-])\s*([0-9]+(?:[.,][0-9]+)?)\s*=\s*([0-9]+(?:[.,][0-9]+)?)",
            doc_part,
            re.IGNORECASE,
        )
        if lin and not items:
            a = _to_float(lin.group(1))
            sign = 1.0 if lin.group(2) == "+" else -1.0
            b = sign * _to_float(lin.group(3))
            c = _to_float(lin.group(4))
            if a != 0:
                val = (c - b) / a
                items.append(
                    {
                        "question_id": f"Q{len(items) + 1}",
                        "topic": "Matemática · Equação linear",
                        "statement_summary": f"Resolver {a}x + ({b}) = {c}.",
                        "formula_used": "x = (c - b) / a",
                        "numeric_expression": f"({c} - ({b})) / {a}",
                        "steps": [f"Isolar x: ({c} - ({b})) / {a} = {val}."],
                        "answer_value": val,
                        "unit": "adimensional",
                        "confidence": 0.94,
                        "instructional_tip": kb_tip,
                        "common_mistake_alert": kb_mistake,
                        "cited_entry_ids": cited_ids,
                    }
                )

        if not items:
            items.append(
                {
                    "question_id": "Q1",
                    "topic": "Análise documental / imagem",
                    "statement_summary": "Trecho processado sem equação numérica explícita detectada no mock.",
                    "formula_used": None,
                    "numeric_expression": None,
                    "steps": ["Leitura concluída pelo adaptador mock determinístico."],
                    "answer_value": "Revisar trecho manualmente",
                    "unit": None,
                    "confidence": 0.55,
                    "instructional_tip": kb_tip,
                    "common_mistake_alert": kb_mistake,
                    "cited_entry_ids": cited_ids,
                }
            )
        return items

    def _extract_fields(self, text: str) -> list[dict[str, Any]]:
        doc_part = text.split("TRECHO DO DOCUMENTO:\n", 1)[-1]
        fields: list[dict[str, Any]] = []
        for line in doc_part.splitlines():
            m = re.match(r"^\s*([A-Za-zÀ-ÿ0-9_\- ]{2,40})\s*:\s*(.+?)\s*$", line)
            if m:
                key = m.group(1).strip().lower().replace(" ", "_")
                val = m.group(2).strip()
                fields.append(
                    {
                        "key": key,
                        "value": val,
                        "confidence": 0.91,
                        "evidence": line.strip()[:180],
                    }
                )
        if not fields:
            fields.append(
                {
                    "key": "resumo_conteudo",
                    "value": f"Documento com {len(doc_part)} caracteres extraídos.",
                    "confidence": 0.72,
                    "evidence": doc_part[:120],
                }
            )
        return fields

    def invoke(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images: list[tuple[str, str]] | None = None,
        timeout_s: float = 60.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResult:
        is_extract = "document_extract" in system_prompt or "TASK=document_extract" in user_prompt
        payload: dict[str, Any] = {
            "solved_items": [] if is_extract else self._solve_chunk(user_prompt),
            "extracted_fields": self._extract_fields(user_prompt) if is_extract else [],
        }
        in_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt) + len(images or []) * 256
        out_tok = estimate_tokens(str(payload))
        return LLMResult(
            provider=self.name,
            model=self.model,
            payload=payload,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=0.0,
        )
