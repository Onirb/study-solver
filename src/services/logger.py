"""Structured JSON logger restricted to safe technical metadata and IDs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
from typing import Any, TextIO

ALLOWED_LOG_FIELDS: frozenset[str] = frozenset(
    {
        "timestamp",
        "level",
        "event",
        "request_id",
        "stage",
        "provider",
        "model",
        "task_type",
        "chunk_index",
        "chunk_count",
        "attempt",
        "latency_ms",
        "status",
        "error_code",
        "error_detail",
        "byte_size",
        "mime_type",
        "page_count",
        "scanned_pages",
        "fallback_used",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "verified_count",
        "mismatch_count",
        "needs_human_review",
        "output_format",
        "rag_hits_count",
        "discipline",
        "eval_total",
        "eval_verified",
        "eval_accuracy",
        "ingested_count",
        "skipped_count",
    }
)


class SafeJsonLogger:
    """Emits single-line JSON records filtering out any non-allowlisted fields."""

    def __init__(self, *, request_id: str, stage: str = "dev", stream: TextIO | None = None):
        self.request_id = request_id
        self.stage = stage
        self.stream = stream if stream is not None else sys.stdout

    def log(self, event: str, *, level: str = "INFO", **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "event": event,
            "request_id": self.request_id,
            "stage": self.stage,
        }
        for key, value in fields.items():
            if key in ALLOWED_LOG_FIELDS and value is not None:
                record[key] = value

        self.stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.stream.flush()
        return record
