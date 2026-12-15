"""Local CLI for doc-pipeline (run, ingest, kb-stats, eval, costs, serve) without AWS dependencies."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from src.ai.schemas import PipelineRequest
from src.api.local_server import create_server, load_cost_snapshot
from src.eval.evaluator import load_eval_cases, run_eval_suite
from src.handlers.default_pipeline import run_pipeline
from src.repositories.cost_db import DEFAULT_COST_DB_PATH
from src.repositories.knowledge_db import KnowledgeRepository
from src.services.ingestor import ingest_path, load_json_knowledge
from src.services.logger import SafeJsonLogger
from src.services.report_formatter import (
    format_costs_markdown,
    format_eval_markdown,
    format_run_markdown,
)


def _write_utf8(path_str: str, content: str) -> None:
    out = Path(path_str)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")


def _resolve_cli_cost_db(args: argparse.Namespace) -> str | None:
    if getattr(args, "no_cost_db", False):
        return "none"
    explicit = getattr(args, "cost_db_path", None)
    if explicit:
        return str(explicit)
    return os.getenv("COST_DB_PATH", DEFAULT_COST_DB_PATH)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI local do study-solver")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Processa um documento local e imprime JSON estruturado")
    run_cmd.add_argument("input_path", help="Caminho do arquivo (PDF, DOCX, MD, TXT, TEX ou imagem)")
    run_cmd.add_argument("--task", choices=["physics_math_solver", "document_extract"], default="physics_math_solver")
    run_cmd.add_argument(
        "--provider",
        default="mock",
        help="Provedor/modelo inicial (ex.: auto, mock, ollama:phi4-mini:3.8b, gemini:gemini-3.5-flash-lite)",
    )
    run_cmd.add_argument(
        "--fallback-chain",
        default=None,
        help="Cadeia explícita separada por vírgula (ex.: gemini:gemini-3.1-flash-lite,gemini:gemini-2.5-flash-lite,mock)",
    )
    run_cmd.add_argument("--no-fallback", action="store_true", help="Desativa cadeia de fallback")
    run_cmd.add_argument("--use-rag", action="store_true", help="Ativa recuperação RAG no banco SQLite FTS5")
    run_cmd.add_argument("--kb-path", default="runs/calculo_kb/knowledge.sqlite", help="Caminho do banco SQLite FTS5")
    run_cmd.add_argument("--discipline", default=None, help="Filtro opcional de disciplina no RAG")
    run_cmd.add_argument("--top-k", type=int, default=3, help="Quantidade de fichas recuperadas por chunk")
    run_cmd.add_argument("--output-format", choices=["none", "markdown", "docx", "tex", "pdf"], default="none")
    run_cmd.add_argument("--save-doc", default=None, help="Opcional: grava o arquivo Base64 decodificado neste caminho")
    run_cmd.add_argument("--save-tex", default=None, help="Opcional: grava o código-fonte .tex intermediário em UTF-8")
    run_cmd.add_argument("--save-json", default=None, help="Opcional: grava a saída JSON completa em UTF-8")
    run_cmd.add_argument("--save-md", default=None, help="Opcional: grava relatório legível em Markdown UTF-8")
    run_cmd.add_argument(
        "--cost-db-path",
        default=None,
        help=f"Banco SQLite para registro em tempo real (padrão: COST_DB_PATH ou {DEFAULT_COST_DB_PATH})",
    )
    run_cmd.add_argument("--no-cost-db", action="store_true", help="Desativa gravação no banco de custos")
    run_cmd.add_argument(
        "--use-response-schema",
        action="store_true",
        help="Envia responseSchema no Gemini para travar a estrutura JSON de 0..N itens",
    )
    run_cmd.add_argument("--instructions", default=None, help="Instruções extras para o prompt")

    ingest_cmd = sub.add_parser("ingest", help="Ingere PDFs/DOCX/MD/TEX/JSON de Cálculo 1/2 no SQLite FTS5")
    ingest_cmd.add_argument("source_path", help="Arquivo, pasta de aulas ou JSON estruturado de fichas")
    ingest_cmd.add_argument("--kb-path", default="runs/calculo_kb/knowledge.sqlite", help="Caminho do banco SQLite FTS5")
    ingest_cmd.add_argument("--discipline", default=None, help="Disciplina forçada (ex.: calculo_1, calculo_2)")
    ingest_cmd.add_argument("--split", choices=["rag", "eval"], default="rag", help="Partição de destino")

    stats_cmd = sub.add_parser("kb-stats", help="Exibe estatísticas da base SQLite FTS5")
    stats_cmd.add_argument("--kb-path", default="runs/calculo_kb/knowledge.sqlite", help="Caminho do banco SQLite FTS5")

    eval_cmd = sub.add_parser("eval", help="Avalia acurácia, AST e vazamento contra gabarito reservado JSON")
    eval_cmd.add_argument("eval_json", help="Arquivo JSON com casos reservados de avaliação")
    eval_cmd.add_argument("--kb-path", default=None, help="Caminho do banco SQLite FTS5 para RAG e checagem anti-vazamento")
    eval_cmd.add_argument("--use-rag", action="store_true", help="Ativa RAG durante a avaliação")
    eval_cmd.add_argument(
        "--provider",
        default="mock",
        help="Provedor/modelo inicial a avaliar (ex.: auto, ollama:phi4-mini:3.8b, gemini:gemini-3.5-flash-lite)",
    )
    eval_cmd.add_argument(
        "--fallback-chain",
        default=None,
        help="Opcional: cadeia de fallback em caso de falha ou schema inválido (ex.: gemini:gemini-3.1-flash-lite,mock)",
    )
    eval_cmd.add_argument("--save-json", default=None, help="Opcional: grava o resumo JSON da avaliação em UTF-8")
    eval_cmd.add_argument("--save-md", default=None, help="Opcional: grava relatório Markdown da avaliação em UTF-8")
    eval_cmd.add_argument(
        "--cost-db-path",
        default=None,
        help=f"Banco SQLite para registro em tempo real (padrão: COST_DB_PATH ou {DEFAULT_COST_DB_PATH})",
    )
    eval_cmd.add_argument("--no-cost-db", action="store_true", help="Desativa gravação no banco de custos")
    eval_cmd.add_argument(
        "--use-response-schema",
        action="store_true",
        help="Envia responseSchema no Gemini para travar a estrutura JSON de 0..N itens",
    )
    eval_cmd.add_argument(
        "--case-delay-s",
        type=float,
        default=0.0,
        help="Pausa em segundos entre casos da avaliação para evitar 429/503 no tier gratuito",
    )

    costs_cmd = sub.add_parser("costs", help="Exibe tabela de chamadas, quotas e custos LLM em tempo real")
    costs_cmd.add_argument(
        "--cost-db-path",
        default=None,
        help=f"Banco SQLite de telemetria (padrão: COST_DB_PATH ou {DEFAULT_COST_DB_PATH})",
    )
    costs_cmd.add_argument("--limit", type=int, default=25, help="Máximo de chamadas recentes exibidas")
    costs_cmd.add_argument("--days", type=int, default=30, help="Janela em dias UTC para agregação")
    costs_cmd.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Formato no stdout")
    costs_cmd.add_argument("--save-json", default=None, help="Opcional: exporta snapshot JSON UTF-8")
    costs_cmd.add_argument("--save-md", default=None, help="Opcional: exporta tabela Markdown UTF-8")

    serve_cmd = sub.add_parser("serve", help="Inicia servidor HTTP local (/v1/process, /v1/costs, /v1/health)")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Endereço de bind local (padrão 127.0.0.1)")
    serve_cmd.add_argument("--port", type=int, default=8787, help="Porta HTTP local (padrão 8787)")
    serve_cmd.add_argument("--kb-path", default="runs/calculo_kb/knowledge.sqlite", help="Caminho do banco RAG SQLite")
    serve_cmd.add_argument(
        "--cost-db-path",
        default=None,
        help=f"Banco SQLite de custos (padrão: COST_DB_PATH ou {DEFAULT_COST_DB_PATH})",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "run":
        path = Path(args.input_path)
        if not path.is_file():
            print(f"Arquivo não encontrado: {path}", file=sys.stderr)
            return 2

        raw = path.read_bytes()
        parsed_chain = (
            [p.strip() for p in args.fallback_chain.split(",") if p.strip()]
            if args.fallback_chain
            else None
        )
        req = PipelineRequest(
            filename=path.name,
            content_base64=base64.b64encode(raw).decode("ascii"),
            task_type=args.task,
            provider=args.provider,
            fallback_chain=parsed_chain,
            enable_fallback=not args.no_fallback,
            use_rag=args.use_rag,
            knowledge_db_path=args.kb_path,
            discipline_filter=args.discipline,
            rag_top_k=args.top_k,
            output_format=args.output_format,
            use_response_schema=args.use_response_schema,
            cost_db_path=_resolve_cli_cost_db(args),
            instructions=args.instructions,
        )
        res = run_pipeline(req)
        if args.save_doc and res.generated_document is not None:
            out_path = Path(args.save_doc)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(base64.b64decode(res.generated_document.content_base64))
        if args.save_tex and res.generated_document is not None and res.generated_document.latex_source:
            _write_utf8(args.save_tex, res.generated_document.latex_source)
        json_out = json.dumps(res.model_dump(), ensure_ascii=False, indent=2)
        if args.save_json:
            _write_utf8(args.save_json, json_out + "\n")
        if args.save_md:
            _write_utf8(args.save_md, format_run_markdown(res))
        print(json_out)
        return 0

    if args.command == "ingest":
        src = Path(args.source_path)
        repo = KnowledgeRepository(args.kb_path)
        logger = SafeJsonLogger(request_id="cli-ingest")
        if src.is_file() and src.suffix.lower() == ".json":
            report = load_json_knowledge(src, repo)
        else:
            report = ingest_path(src, repo, discipline=args.discipline, split=args.split, logger=logger)
        print(json.dumps({"ingest": asdict(report), "stats": repo.stats()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "kb-stats":
        repo = KnowledgeRepository(args.kb_path)
        print(json.dumps(repo.stats(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        cases = load_eval_cases(args.eval_json)
        parsed_chain = (
            [p.strip() for p in args.fallback_chain.split(",") if p.strip()]
            if args.fallback_chain
            else None
        )
        summary = run_eval_suite(
            cases,
            provider=args.provider,
            knowledge_db_path=args.kb_path,
            use_rag=args.use_rag,
            use_response_schema=args.use_response_schema,
            case_delay_s=args.case_delay_s,
            cost_db_path=_resolve_cli_cost_db(args),
            fallback_chain=parsed_chain,
        )
        json_out = json.dumps(summary.model_dump(), ensure_ascii=False, indent=2)
        if args.save_json:
            _write_utf8(args.save_json, json_out + "\n")
        if args.save_md:
            _write_utf8(args.save_md, format_eval_markdown(summary))
        print(json_out)
        return 0

    if args.command == "costs":
        db_path = args.cost_db_path or os.getenv("COST_DB_PATH", DEFAULT_COST_DB_PATH)
        snapshot = load_cost_snapshot(db_path, limit=args.limit, days=args.days)
        json_out = json.dumps(snapshot, ensure_ascii=False, indent=2)
        md_out = format_costs_markdown(snapshot)
        if args.save_json:
            _write_utf8(args.save_json, json_out + "\n")
        if args.save_md:
            _write_utf8(args.save_md, md_out)
        print(json_out if args.format == "json" else md_out)
        return 0

    if args.command == "serve":
        db_path = args.cost_db_path or os.getenv("COST_DB_PATH", DEFAULT_COST_DB_PATH)
        srv = create_server(host=args.host, port=args.port, kb_path=args.kb_path, cost_db_path=db_path)
        actual_port = srv.server_address[1]
        print(
            json.dumps(
                {
                    "status": "listening",
                    "url": f"http://{args.host}:{actual_port}",
                    "kb_path": str(args.kb_path),
                    "cost_db_path": str(db_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
