"""Pluggable real-time LLM invocation and cost tracking repository (SQLite WAL outside Git)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Protocol

from src.services.cost_tracker import get_model_quota

DEFAULT_COST_DB_PATH = "runs/telemetry/usage_costs.sqlite"


class CostStore(Protocol):
    """Protocol decoupling real-time cost recording from the underlying storage engine."""

    def record_event(
        self,
        *,
        stage: str,
        request_id: str,
        task_type: str,
        provider: str,
        model: str,
        chunk_index: int,
        attempt: int,
        status: str,
        error_code: str | None,
        fallback_used: bool,
        input_tokens: int,
        output_tokens: int,
        billing_tier: str,
        list_price_usd: float,
        billed_cost_usd: float,
        latency_ms: float,
    ) -> int: ...

    def summary_by_model(self, *, days: int | None = None) -> list[dict[str, Any]]: ...

    def summary_by_day(self, *, days: int = 30) -> list[dict[str, Any]]: ...

    def recent_calls(self, *, limit: int = 25) -> list[dict[str, Any]]: ...

    def export_snapshot(self, *, limit: int = 25, days: int = 30) -> dict[str, Any]: ...


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class SQLiteCostRepository:
    """Real-time metadata-only LLM usage and cost log backed by SQLite in WAL mode."""

    def __init__(self, db_path: str | Path = DEFAULT_COST_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS llm_call_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'dev',
                    request_id TEXT NOT NULL,
                    task_type TEXT NOT NULL DEFAULT 'physics_math_solver',
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL,
                    error_code TEXT,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    billing_tier TEXT NOT NULL DEFAULT 'free',
                    list_price_usd REAL NOT NULL DEFAULT 0.0,
                    billed_cost_usd REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_cost_ts ON llm_call_events(timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_cost_provider_model ON llm_call_events(provider, model, timestamp_utc DESC);
                CREATE INDEX IF NOT EXISTS idx_cost_request ON llm_call_events(request_id);
                """
            )

    def record_event(
        self,
        *,
        stage: str,
        request_id: str,
        task_type: str,
        provider: str,
        model: str,
        chunk_index: int,
        attempt: int,
        status: str,
        error_code: str | None = None,
        fallback_used: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        billing_tier: str = "free",
        list_price_usd: float = 0.0,
        billed_cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        timestamp_utc: str | None = None,
    ) -> int:
        ts = timestamp_utc or _format_utc(_utc_now())
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO llm_call_events (
                    timestamp_utc, stage, request_id, task_type,
                    provider, model, chunk_index, attempt,
                    status, error_code, fallback_used,
                    input_tokens, output_tokens, billing_tier,
                    list_price_usd, billed_cost_usd, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    stage,
                    request_id,
                    task_type,
                    provider,
                    model,
                    int(chunk_index),
                    int(attempt),
                    status,
                    error_code,
                    1 if fallback_used else 0,
                    int(input_tokens),
                    int(output_tokens),
                    billing_tier,
                    float(list_price_usd),
                    float(billed_cost_usd),
                    float(latency_ms),
                ),
            )
            return int(cur.lastrowid or 0)

    def summary_by_model(self, *, days: int | None = None) -> list[dict[str, Any]]:
        now = _utc_now()
        since_60s = _format_utc(now - timedelta(seconds=60))
        today_prefix = now.strftime("%Y-%m-%d") + "%"

        where_sql = ""
        params: list[object] = [since_60s, since_60s, today_prefix]
        if days is not None and days > 0:
            cutoff = _format_utc(now - timedelta(days=days))
            where_sql = "WHERE timestamp_utc >= ?"
            params.append(cutoff)

        sql = f"""
            SELECT
                provider,
                model,
                COUNT(*) AS total_calls,
                SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
                SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
                SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) AS fallback_calls,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                ROUND(COALESCE(AVG(latency_ms), 0.0), 2) AS avg_latency_ms,
                ROUND(COALESCE(SUM(list_price_usd), 0.0), 6) AS list_price_usd,
                ROUND(COALESCE(SUM(billed_cost_usd), 0.0), 6) AS billed_cost_usd,
                SUM(CASE WHEN timestamp_utc >= ? THEN 1 ELSE 0 END) AS rpm_last_60s,
                COALESCE(SUM(CASE WHEN timestamp_utc >= ? THEN input_tokens + output_tokens ELSE 0 END), 0) AS tpm_last_60s,
                SUM(CASE WHEN timestamp_utc LIKE ? THEN 1 ELSE 0 END) AS rpd_today_utc
            FROM llm_call_events
            {where_sql}
            GROUP BY provider, model
            ORDER BY total_calls DESC, provider ASC, model ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item.update(get_model_quota(str(item["model"])))
            results.append(item)
        return results

    def summary_by_day(self, *, days: int = 30) -> list[dict[str, Any]]:
        cutoff = _format_utc(_utc_now() - timedelta(days=max(1, days)))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    substr(timestamp_utc, 1, 10) AS day_utc,
                    COUNT(*) AS total_calls,
                    SUM(CASE WHEN status = 'ok' THEN 1 ELSE 0 END) AS ok_calls,
                    SUM(CASE WHEN status != 'ok' THEN 1 ELSE 0 END) AS error_calls,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    ROUND(COALESCE(SUM(list_price_usd), 0.0), 6) AS list_price_usd,
                    ROUND(COALESCE(SUM(billed_cost_usd), 0.0), 6) AS billed_cost_usd
                FROM llm_call_events
                WHERE timestamp_utc >= ?
                GROUP BY substr(timestamp_utc, 1, 10)
                ORDER BY day_utc DESC
                """,
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_calls(self, *, limit: int = 25) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    id, timestamp_utc, stage, request_id, task_type,
                    provider, model, chunk_index, attempt, status, error_code,
                    fallback_used, input_tokens, output_tokens, billing_tier,
                    list_price_usd, billed_cost_usd, latency_ms
                FROM llm_call_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            row_dict = dict(r)
            row_dict["fallback_used"] = bool(row_dict["fallback_used"])
            out.append(row_dict)
        return out

    def export_snapshot(self, *, limit: int = 25, days: int = 30) -> dict[str, Any]:
        by_model = self.summary_by_model(days=days)
        by_day = self.summary_by_day(days=days)
        recent = self.recent_calls(limit=limit)

        totals = {
            "total_calls": sum(int(m["total_calls"]) for m in by_model),
            "ok_calls": sum(int(m["ok_calls"]) for m in by_model),
            "error_calls": sum(int(m["error_calls"]) for m in by_model),
            "fallback_calls": sum(int(m["fallback_calls"]) for m in by_model),
            "input_tokens": sum(int(m["input_tokens"]) for m in by_model),
            "output_tokens": sum(int(m["output_tokens"]) for m in by_model),
            "list_price_usd": round(sum(float(m["list_price_usd"]) for m in by_model), 6),
            "billed_cost_usd": round(sum(float(m["billed_cost_usd"]) for m in by_model), 6),
        }
        return {
            "db_path": str(self.db_path),
            "generated_at_utc": _format_utc(_utc_now()),
            "window_days": days,
            "totals": totals,
            "by_model": by_model,
            "by_day": by_day,
            "recent_calls": recent,
        }


CostRepository = SQLiteCostRepository


def resolve_cost_repository(explicit_path: str | Path | None = None) -> SQLiteCostRepository | None:
    """Returns a SQLiteCostRepository when COST_DB_PATH / explicit_path is enabled, else None."""
    raw = str(explicit_path) if explicit_path is not None else os.getenv("COST_DB_PATH", "")
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"none", "disabled", "off", "false"}:
        return None
    return SQLiteCostRepository(cleaned)
