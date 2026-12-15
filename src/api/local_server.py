"""Local stdlib ThreadingHTTPServer exposing /, /v1/process, /v1/costs, /v1/kb-stats, and /v1/health."""

from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from src.ai.providers.factory import build_auto_provider_specs, discover_available_providers
from src.ai.schemas import PipelineRequest
from src.exceptions import PipelineError
from src.handlers.default_pipeline import run_pipeline
from src.repositories.cost_db import DEFAULT_COST_DB_PATH, SQLiteCostRepository
from src.repositories.knowledge_db import KnowledgeRepository
from src.services.logger import SafeJsonLogger
from src.services.output_builder import detect_latex_compiler

MAX_HTTP_BODY_BYTES = 20 * 1024 * 1024
_REPO_ROOT = Path(__file__).resolve().parents[2]
_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/index.html": ("web/index.html", "text/html; charset=utf-8"),
    "/app.js": ("web/app.js", "application/javascript; charset=utf-8"),
    "/styles.css": ("web/styles.css", "text/css; charset=utf-8"),
}
_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)


def empty_cost_snapshot(db_path: str | Path, *, days: int = 30) -> dict[str, Any]:
    return {
        "db_path": str(db_path),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "window_days": days,
        "totals": {
            "total_calls": 0,
            "ok_calls": 0,
            "error_calls": 0,
            "fallback_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "list_price_usd": 0.0,
            "billed_cost_usd": 0.0,
        },
        "by_model": [],
        "by_day": [],
        "recent_calls": [],
    }


def load_cost_snapshot(db_path: str | Path, *, limit: int = 25, days: int = 30) -> dict[str, Any]:
    path = Path(db_path)
    if not path.is_file():
        return empty_cost_snapshot(path, days=days)
    repo = SQLiteCostRepository(path)
    return repo.export_snapshot(limit=limit, days=days)


class _DocPipelineHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        kb_path: str,
        cost_db_path: str,
        static_root: Path,
    ) -> None:
        self.kb_path = kb_path
        self.cost_db_path = cost_db_path
        self.static_root = static_root
        super().__init__(server_address, DocPipelineRequestHandler)


class DocPipelineRequestHandler(BaseHTTPRequestHandler):
    server: _DocPipelineHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        # Silence default stderr logs containing raw paths/headers; SafeJsonLogger handles telemetry.
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, x-api-key")

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> bool:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        except _CLIENT_DISCONNECT_ERRORS:
            return False

    def _send_static(self, rel_path: str, content_type: str) -> None:
        root_dir = self.server.static_root.resolve()
        target = (root_dir / rel_path).resolve()
        if not target.is_relative_to(root_dir) or not target.is_file():
            self._send_json(404, {"error_code": "NOT_FOUND", "message": "Arquivo estático não encontrado."})
            return
        body = target.read_bytes()
        try:
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except _CLIENT_DISCONNECT_ERRORS:
            return

    def do_OPTIONS(self) -> None:
        try:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
        except _CLIENT_DISCONNECT_ERRORS:
            return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        static_entry = _STATIC_FILES.get(parsed.path)
        if static_entry is not None:
            self._send_static(*static_entry)
            return
        if parsed.path == "/v1/health":
            kb_file = Path(self.server.kb_path)
            kb_exists = kb_file.is_file()
            kb_entries = int(KnowledgeRepository(kb_file).stats().get("total_entries", 0)) if kb_exists else 0
            comp = detect_latex_compiler()
            discovery = discover_available_providers(probe_ollama_live=True)
            auto_chain = build_auto_provider_specs(probe_ollama_live=True, include_mock=True)
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "study-solver",
                    "default_provider": os.getenv("DEFAULT_PROVIDER", "auto"),
                    "billing_tier": os.getenv("BILLING_TIER", "free"),
                    "kb_path": self.server.kb_path,
                    "kb_exists": kb_exists,
                    "kb_entries": kb_entries,
                    "cost_db_path": self.server.cost_db_path,
                    "latex_engine": f"latex:{comp[0]}" if comp else "pymupdf_story_fallback",
                    "ollama_online": discovery["ollama_online"],
                    "ollama_models": discovery["ollama_models"],
                    "available_providers": discovery["available_providers"],
                    "auto_chain": auto_chain,
                },
            )
            return

        if parsed.path == "/v1/costs":
            qs = parse_qs(parsed.query)
            try:
                limit = max(1, min(int(qs.get("limit", ["25"])[0]), 200))
                days = max(1, min(int(qs.get("days", ["30"])[0]), 365))
            except ValueError:
                self._send_json(400, {"error_code": "INPUT_VALIDATION_ERROR", "message": "Parâmetros limit/days inválidos."})
                return
            snapshot = load_cost_snapshot(self.server.cost_db_path, limit=limit, days=days)
            self._send_json(200, snapshot)
            return

        if parsed.path == "/v1/kb-stats":
            kb_file = Path(self.server.kb_path)
            if not kb_file.is_file():
                self._send_json(
                    200,
                    {
                        "available": False,
                        "kb_path": str(kb_file),
                        "total_entries": 0,
                        "by_split": {},
                        "by_discipline": {},
                        "by_topic": {},
                    },
                )
                return
            stats = KnowledgeRepository(kb_file).stats()
            self._send_json(200, {"available": True, "kb_path": str(kb_file), **stats})
            return

        self._send_json(404, {"error_code": "NOT_FOUND", "message": "Rota não encontrada."})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/v1/process":
            self._send_json(404, {"error_code": "NOT_FOUND", "message": "Rota não encontrada."})
            return

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(411, {"error_code": "INPUT_VALIDATION_ERROR", "message": "Cabeçalho Content-Length obrigatório."})
            return
        try:
            content_len = int(raw_len)
        except ValueError:
            self._send_json(400, {"error_code": "INPUT_VALIDATION_ERROR", "message": "Content-Length inválido."})
            return
        if content_len <= 0 or content_len > MAX_HTTP_BODY_BYTES:
            self._send_json(
                413,
                {"error_code": "PAYLOAD_TOO_LARGE", "message": f"Payload deve ter entre 1 byte e {MAX_HTTP_BODY_BYTES} bytes."},
            )
            return

        raw_body = self.rfile.read(content_len)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error_code": "INPUT_VALIDATION_ERROR", "message": "Corpo JSON inválido."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error_code": "INPUT_VALIDATION_ERROR", "message": "Corpo JSON deve ser um objeto."})
            return

        normalized_input = dict(payload)
        if not normalized_input.get("provider"):
            normalized_input["provider"] = "auto"
        if "use_rag" not in normalized_input and Path(self.server.kb_path).is_file():
            normalized_input["use_rag"] = True
        if "output_format" not in normalized_input:
            normalized_input["output_format"] = "pdf"

        logger = SafeJsonLogger(request_id="http-server", stage=os.getenv("STAGE", "dev"))
        try:
            req = PipelineRequest.model_validate(normalized_input)
            if req.use_rag and not req.knowledge_db_path and Path(self.server.kb_path).is_file():
                req.knowledge_db_path = self.server.kb_path
            if req.cost_db_path is None and self.server.cost_db_path:
                req.cost_db_path = self.server.cost_db_path
            res = run_pipeline(req)
            if not self._send_json(200, res.model_dump()):
                logger.log("CLIENT_DISCONNECTED", level="INFO", status="aborted")
        except _CLIENT_DISCONNECT_ERRORS:
            logger.log("CLIENT_DISCONNECTED", level="INFO", status="aborted")
        except ValidationError as exc:
            logger.log("HANDLER_ERROR", level="WARNING", status="error", error_code="INPUT_VALIDATION_ERROR")
            self._send_json(
                400,
                {
                    "error_code": "INPUT_VALIDATION_ERROR",
                    "message": "Parâmetros de entrada inválidos.",
                    "details": [e.get("msg", "invalid") for e in exc.errors()],
                },
            )
        except PipelineError as exc:
            logger.log("HANDLER_ERROR", level="WARNING", status="error", error_code=exc.error_code)
            self._send_json(exc.status_code, {"error_code": exc.error_code, "message": str(exc)})
        except Exception:
            logger.log("HANDLER_ERROR", level="ERROR", status="error", error_code="INTERNAL_ERROR")
            self._send_json(500, {"error_code": "INTERNAL_ERROR", "message": "Erro interno ao processar documento."})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    *,
    kb_path: str | Path = "runs/calculo_kb/knowledge.sqlite",
    cost_db_path: str | Path | None = None,
    static_root: str | Path | None = None,
) -> ThreadingHTTPServer:
    resolved_cost = str(cost_db_path) if cost_db_path is not None else os.getenv("COST_DB_PATH", DEFAULT_COST_DB_PATH)
    resolved_static = Path(static_root) if static_root is not None else _REPO_ROOT
    return _DocPipelineHTTPServer(
        (host, port),
        kb_path=str(kb_path),
        cost_db_path=resolved_cost,
        static_root=resolved_static,
    )
