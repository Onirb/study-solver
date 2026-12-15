"""Tests verifying structured JSON logs never leak document content, base64, or keys."""

from __future__ import annotations

import base64
from io import StringIO
import json

from src.ai.schemas import PipelineRequest
from src.handlers.default_pipeline import run_pipeline
from src.services.logger import SafeJsonLogger


def test_safe_logger_drops_disallowed_fields_and_pipeline_never_logs_document_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeSecretKeyDoNotLog999")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-secret-do-not-log-999")

    sentinel_text = "SEGREDO_DOCUMENTO_NAO_LOGAR Calcule m = 4 kg e v = 5 m/s."
    b64 = base64.b64encode(sentinel_text.encode("utf-8")).decode("ascii")
    stream = StringIO()

    # Also test direct logger field filtering
    direct = SafeJsonLogger(request_id="req-safe", stream=stream)
    direct.log("CUSTOM_EVENT", status="ok", document_text=sentinel_text, api_key="sk-fake-secret-do-not-log-999")

    req = PipelineRequest(
        request_id="req-pipe-log",
        filename="sensivel.md",
        content_base64=b64,
        provider="mock",
        output_format="markdown",
    )
    run_pipeline(req, log_stream=stream)

    raw_logs = stream.getvalue()
    assert sentinel_text not in raw_logs
    assert b64 not in raw_logs
    assert "AIzaFakeSecretKeyDoNotLog999" not in raw_logs
    assert "sk-fake-secret-do-not-log-999" not in raw_logs

    lines = [json.loads(ln) for ln in raw_logs.strip().splitlines()]
    events = [ln["event"] for ln in lines]
    assert "DOCUMENT_PARSED" in events
    assert "LLM_CALL" in events
    assert "PIPELINE_RUN_REPORT" in events
    report = [ln for ln in lines if ln["event"] == "PIPELINE_RUN_REPORT"][0]
    assert report["request_id"] == "req-pipe-log"
    assert report["verified_count"] == 1
