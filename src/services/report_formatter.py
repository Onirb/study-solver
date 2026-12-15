"""Readable UTF-8 Markdown report formatters for `cli.main run` and `cli.main eval`."""

from __future__ import annotations

from typing import Any

from src.ai.schemas import PipelineResponse
from src.eval.evaluator import EvalSummary


def _esc(val: object) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ").strip()


def format_eval_markdown(summary: EvalSummary) -> str:
    lines = [
        "# Relatório de Avaliação (`eval`)",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Provedor | `{summary.provider}` |",
        f"| RAG ativado | `{summary.use_rag}` |",
        f"| Total de casos | `{summary.total_cases}` |",
        f"| Acurácia numérica exata | `{summary.exact_numeric_accuracy:.2%}` |",
        f"| Taxa de verificação AST | `{summary.ast_verified_rate:.2%}` |",
        f"| Taxa de schema válido | `{summary.schema_valid_rate:.2%}` |",
        f"| Taxa de falha silenciosa | `{summary.silent_failure_rate:.2%}` |",
        f"| Taxa de revisão humana | `{summary.human_review_rate:.2%}` |",
        f"| Taxa de acerto RAG (`hits > 0`) | `{summary.rag_hit_rate:.2%}` |",
        f"| Vazamento detectado | `{summary.leakage_detected}` |",
        f"| Latência média (ms) | `{summary.avg_latency_ms:.2f}` |",
        f"| Custo estimado total (USD) | `${summary.total_cost_usd:.6f}` |",
        "",
        "## Resultados por caso",
        "",
        "| `case_id` | Disciplina | Tópico | Esperado | Resposta | Correto | AST | Revisão | RAG hits | Latência (ms) | Erro |",
        "|---|---|---|---:|---:|---|---|---|---:|---:|---|",
    ]
    for r in summary.results:
        lines.append(
            f"| `{_esc(r.case_id)}` | `{_esc(r.discipline)}` | `{_esc(r.topic)}` | "
            f"{r.expected_value:.6g} | `{_esc(r.answer_value)}` | "
            f"{'SIM' if r.numeric_correct else 'NÃO'} | "
            f"{'SIM' if r.ast_verified else 'NÃO'} | "
            f"{'SIM' if r.needs_human_review else 'NÃO'} | "
            f"{r.rag_hits_count} | {r.latency_ms:.2f} | `{_esc(r.error_code or '-')}` |"
        )
    return "\n".join(lines) + "\n"


def format_run_markdown(response: PipelineResponse) -> str:
    doc = response.document
    pp = response.postprocessing
    costs = response.costs
    lines = [
        "# Relatório de Execução (`run`)",
        "",
        "| Campo | Valor |",
        "|---|---|",
        f"| `request_id` | `{_esc(response.request_id)}` |",
        f"| Provedor / Modelo | `{_esc(response.provider_used)}` / `{_esc(response.model_used)}` (fallback: `{costs.fallback_used}`) |",
        f"| Documento | `{_esc(doc.filename)}` (`{doc.input_format}`, `{doc.page_count}` pág., escaneadas: `{doc.scanned_pages or 'nenhuma'}`) |",
        f"| RAG hits | `{response.rag_hits_count}` (`{', '.join(response.rag_entry_ids) or 'nenhum'}`) |",
        f"| Verificação AST | verificados=`{pp.verified_count}`, divergências=`{pp.mismatch_count}`, não verificados=`{pp.unverified_count}` |",
        f"| Revisão humana necessária | `{pp.needs_human_review}` |",
        f"| Tokens / Custo estimado | in=`{costs.total_input_tokens}`, out=`{costs.total_output_tokens}`, `${costs.total_estimated_cost_usd:.6f}` |",
    ]

    if pp.review_reasons:
        lines.extend(["", "**Motivos de revisão humana:**", ""])
        for reason in pp.review_reasons:
            lines.append(f"- {_esc(reason)}")

    if response.solved_items:
        lines.extend(["", "## Questões resolvidas", ""])
        for item in response.solved_items:
            unit = f" {item.unit}" if item.unit else ""
            lines.extend(
                [
                    f"### {item.question_id} — {item.topic}",
                    "",
                    f"- **Enunciado:** {_esc(item.statement_summary)}",
                    f"- **Fórmula usada:** `{_esc(item.formula_used or '-')}`",
                    f"- **Expressão AST:** `{_esc(item.numeric_expression or '-')}`",
                    f"- **Resposta:** `{_esc(item.answer_value)}{unit}` (confiança: `{item.confidence:.2f}`)",
                    f"- **Verificação AST:** `{item.verification_status}` | calculado=`{item.computed_value}` | {_esc(item.verification_note or '-')}",
                ]
            )
            if item.steps:
                lines.append("- **Passos:**")
                for idx, step in enumerate(item.steps, 1):
                    lines.append(f"  {idx}. {_esc(step)}")
            if item.instructional_tip:
                lines.append(f"- **Dica pedagógica:** {_esc(item.instructional_tip)}")
            if item.common_mistake_alert:
                lines.append(f"- **Erro comum:** {_esc(item.common_mistake_alert)}")
            if item.cited_entry_ids:
                lines.append(f"- **Fontes RAG citadas:** `{', '.join(item.cited_entry_ids)}`")
            lines.append("")

    if response.extracted_fields:
        lines.extend(
            [
                "## Campos extraídos",
                "",
                "| Chave | Valor | Confiança | Evidência |",
                "|---|---|---:|---|",
            ]
        )
        for field in response.extracted_fields:
            lines.append(
                f"| `{_esc(field.key)}` | `{_esc(field.value)}` | {field.confidence:.2f} | {_esc(field.evidence or '-')} |"
            )
        lines.append("")

    if response.generated_document is not None:
        g = response.generated_document
        engine_note = f", motor=`{_esc(g.render_engine)}`" if g.render_engine else ""
        lines.extend(
            [
                "## Documento gerado",
                "",
                f"- Arquivo: `{_esc(g.filename)}` (`{g.format}`, `{g.byte_size}` bytes{engine_note}, `sha256={g.sha256}`)",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def format_costs_markdown(snapshot: dict[str, Any]) -> str:
    """Formats a real-time cost snapshot dictionary into readable UTF-8 Markdown tables."""
    totals = snapshot.get("totals", {})
    by_model = snapshot.get("by_model", [])
    by_day = snapshot.get("by_day", [])
    recent = snapshot.get("recent_calls", [])

    lines = [
        "# Monitoramento de Chamadas e Custos LLM (`costs`)",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Banco SQLite | `{_esc(snapshot.get('db_path', '-'))}` |",
        f"| Gerado em (UTC) | `{_esc(snapshot.get('generated_at_utc', '-'))}` |",
        f"| Janela (dias) | `{snapshot.get('window_days', '-')}` |",
        f"| Total de chamadas | `{totals.get('total_calls', 0)}` (OK: `{totals.get('ok_calls', 0)}`, erros: `{totals.get('error_calls', 0)}`, fallback: `{totals.get('fallback_calls', 0)}`) |",
        f"| Tokens acumulados | in=`{totals.get('input_tokens', 0)}`, out=`{totals.get('output_tokens', 0)}` |",
        f"| Custo de tabela (USD) | `${float(totals.get('list_price_usd', 0.0)):.6f}` |",
        f"| Custo faturado (USD) | `${float(totals.get('billed_cost_usd', 0.0)):.6f}` |",
        "",
        "## Uso e Custo por Provedor / Modelo (Tempo Real)",
        "",
    ]
    if by_model:
        lines.extend(
            [
                "| Provedor | Modelo | Chamadas | OK | Erros | RPM (60s) | RPD (hoje UTC) | Tokens In | Tokens Out | Latência média (ms) | Tabela (USD) | Faturado (USD) |",
                "|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in by_model:
            rpm_q = f"/{m['quota_rpm']}" if m.get("quota_rpm") is not None else ""
            rpd_q = f"/{m['quota_rpd']}" if m.get("quota_rpd") is not None else ""
            lines.append(
                f"| `{_esc(m['provider'])}` | `{_esc(m['model'])}` | {m['total_calls']} | {m['ok_calls']} | {m['error_calls']} | "
                f"`{m['rpm_last_60s']}{rpm_q}` | `{m['rpd_today_utc']}{rpd_q}` | "
                f"{m['input_tokens']} | {m['output_tokens']} | {float(m['avg_latency_ms']):.2f} | "
                f"`${float(m['list_price_usd']):.6f}` | `${float(m['billed_cost_usd']):.6f}` |"
            )
    else:
        lines.append("_Nenhuma chamada registrada até o momento neste banco._")

    if by_day:
        lines.extend(
            [
                "",
                "## Resumo por Dia (UTC)",
                "",
                "| Dia (UTC) | Chamadas | OK | Erros | Tokens In | Tokens Out | Tabela (USD) | Faturado (USD) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in by_day:
            lines.append(
                f"| `{_esc(d['day_utc'])}` | {d['total_calls']} | {d['ok_calls']} | {d['error_calls']} | "
                f"{d['input_tokens']} | {d['output_tokens']} | "
                f"`${float(d['list_price_usd']):.6f}` | `${float(d['billed_cost_usd']):.6f}` |"
            )

    if recent:
        lines.extend(
            [
                "",
                "## Últimas Chamadas",
                "",
                "| Timestamp (UTC) | Request ID | Provedor / Modelo | Status | Erro | Tokens (in/out) | Tabela (USD) | Faturado (USD) | Latência (ms) |",
                "|---|---|---|---|---|---|---:|---:|---:|",
            ]
        )
        for c in recent:
            lines.append(
                f"| `{_esc(c['timestamp_utc'])}` | `{_esc(c['request_id'])}` | `{_esc(c['provider'])}/{_esc(c['model'])}` | "
                f"`{_esc(c['status'])}` | `{_esc(c.get('error_code') or '-')}` | "
                f"{c['input_tokens']}/{c['output_tokens']} | "
                f"`${float(c['list_price_usd']):.6f}` | `${float(c['billed_cost_usd']):.6f}` | {float(c['latency_ms']):.2f} |"
            )

    return "\n".join(lines).rstrip() + "\n"
