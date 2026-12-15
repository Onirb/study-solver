"""SQLite + FTS5 knowledge base repository with strict RAG vs. eval split separation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3
import unicodedata

from src.exceptions import InputValidationError

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "de",
        "da",
        "do",
        "das",
        "dos",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "para",
        "por",
        "com",
        "sem",
        "que",
        "uma",
        "um",
        "o",
        "a",
        "os",
        "as",
        "e",
        "ou",
        "ao",
        "calcule",
        "determine",
        "encontre",
        "resolva",
        "valor",
        "qual",
    }
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def sanitize_fts_query(query: str, *, max_terms: int = 12) -> str:
    """Builds a safe FTS5 OR query without syntax characters or math operators."""
    ascii_text = _strip_accents(query.lower())
    raw_tokens = _TOKEN_RE.findall(ascii_text)
    terms: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


@dataclass
class KnowledgeEntry:
    entry_id: str
    discipline: str
    topic: str
    title: str
    body: str
    instructional_guidance: str = ""
    common_mistakes: str = ""
    formula_hints: str = ""
    source_name: str = ""
    source_sha256: str = ""
    split: str = "rag"


@dataclass
class KnowledgeHit:
    entry_id: str
    discipline: str
    topic: str
    title: str
    score: float
    body: str
    instructional_guidance: str
    common_mistakes: str
    formula_hints: str
    formatted_context: str = field(default="")


class KnowledgeRepository:
    """Local SQLite + FTS5 (BM25) store for Calculus I/II and Physics notes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS knowledge_entries (
                    entry_id TEXT PRIMARY KEY,
                    discipline TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    instructional_guidance TEXT NOT NULL DEFAULT '',
                    common_mistakes TEXT NOT NULL DEFAULT '',
                    formula_hints TEXT NOT NULL DEFAULT '',
                    source_name TEXT NOT NULL DEFAULT '',
                    source_sha256 TEXT NOT NULL DEFAULT '',
                    split TEXT NOT NULL DEFAULT 'rag' CHECK (split IN ('rag', 'eval'))
                );
                CREATE INDEX IF NOT EXISTS idx_kb_sha ON knowledge_entries(source_sha256);
                CREATE INDEX IF NOT EXISTS idx_kb_split_disc ON knowledge_entries(split, discipline, topic);
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    entry_id UNINDEXED,
                    title,
                    topic,
                    body,
                    instructional_guidance,
                    common_mistakes,
                    formula_hints,
                    tokenize = 'unicode61 remove_diacritics 2'
                );
                """
            )

    def upsert_entry(self, entry: KnowledgeEntry) -> bool:
        """Inserts entry idempotently; returns True if inserted, False if duplicate id or sha256."""
        if entry.split not in {"rag", "eval"}:
            raise InputValidationError(f"Split inválido para KnowledgeEntry: '{entry.split}'.")
        if not entry.entry_id.strip() or not entry.title.strip() or not entry.body.strip():
            raise InputValidationError("entry_id, title e body são obrigatórios na base de conhecimento.")

        with self._connect() as conn:
            existing_id = conn.execute(
                "SELECT 1 FROM knowledge_entries WHERE entry_id = ?", (entry.entry_id,)
            ).fetchone()
            if existing_id is not None:
                return False

            if entry.source_sha256:
                existing_sha = conn.execute(
                    "SELECT 1 FROM knowledge_entries WHERE source_sha256 = ? AND source_sha256 != ''",
                    (entry.source_sha256,),
                ).fetchone()
                if existing_sha is not None:
                    return False

            conn.execute(
                """
                INSERT INTO knowledge_entries (
                    entry_id, discipline, topic, title, body,
                    instructional_guidance, common_mistakes, formula_hints,
                    source_name, source_sha256, split
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.discipline,
                    entry.topic,
                    entry.title,
                    entry.body,
                    entry.instructional_guidance,
                    entry.common_mistakes,
                    entry.formula_hints,
                    entry.source_name,
                    entry.source_sha256,
                    entry.split,
                ),
            )
            conn.execute(
                """
                INSERT INTO knowledge_fts (
                    entry_id, title, topic, body,
                    instructional_guidance, common_mistakes, formula_hints
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.title,
                    entry.topic,
                    entry.body,
                    entry.instructional_guidance,
                    entry.common_mistakes,
                    entry.formula_hints,
                ),
            )
            return True

    def _format_hit(self, row: sqlite3.Row, score: float) -> KnowledgeHit:
        lines = [
            f"[KB:{row['entry_id']} | {row['discipline']}/{row['topic']}] {row['title']}",
            row["body"].strip(),
        ]
        if row["instructional_guidance"]:
            lines.append(f"Orientação instrucional: {row['instructional_guidance'].strip()}")
        if row["common_mistakes"]:
            lines.append(f"Erros comuns: {row['common_mistakes'].strip()}")
        if row["formula_hints"]:
            lines.append(f"Fórmulas: {row['formula_hints'].strip()}")

        return KnowledgeHit(
            entry_id=row["entry_id"],
            discipline=row["discipline"],
            topic=row["topic"],
            title=row["title"],
            score=round(float(score), 6),
            body=row["body"],
            instructional_guidance=row["instructional_guidance"],
            common_mistakes=row["common_mistakes"],
            formula_hints=row["formula_hints"],
            formatted_context="\n".join(lines),
        )

    def search(
        self,
        query: str,
        *,
        discipline: str | None = None,
        topic: str | None = None,
        top_k: int = 3,
        include_eval: bool = False,
    ) -> list[KnowledgeHit]:
        """Lexical BM25 retrieval over SQLite FTS5 restricting split='rag' by default."""
        if top_k < 1 or top_k > 20:
            raise InputValidationError("top_k deve estar entre 1 e 20.")

        fts_expr = sanitize_fts_query(query)
        if not fts_expr:
            return []

        filters = ["knowledge_fts MATCH ?"]
        params: list[object] = [fts_expr]
        if not include_eval:
            filters.append("e.split = 'rag'")
        if discipline:
            filters.append("e.discipline = ?")
            params.append(discipline)
        if topic:
            filters.append("e.topic = ?")
            params.append(topic)

        where_sql = " AND ".join(filters)
        sql = f"""
            SELECT e.*, bm25(knowledge_fts) AS rank_score
            FROM knowledge_fts
            JOIN knowledge_entries e ON e.entry_id = knowledge_fts.entry_id
            WHERE {where_sql}
            ORDER BY rank_score ASC
            LIMIT ?
        """
        params.append(top_k)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        # SQLite bm25() is lower-is-better (more negative = better match); convert to positive relevance
        return [self._format_hit(r, -float(r["rank_score"])) for r in rows]

    def has_any_entry_in_rag(self, ids_or_hashes: set[str]) -> list[str]:
        """Checks whether any evaluation case ID or hash leaked into split='rag'."""
        if not ids_or_hashes:
            return []
        leaked: list[str] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT entry_id, source_sha256 FROM knowledge_entries WHERE split = 'rag'"
            ).fetchall()
        for r in rows:
            if r["entry_id"] in ids_or_hashes:
                leaked.append(r["entry_id"])
            elif r["source_sha256"] and r["source_sha256"] in ids_or_hashes:
                leaked.append(r["source_sha256"])
        return leaked

    def stats(self) -> dict[str, object]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM knowledge_entries").fetchone()[0]
            by_split = {
                r[0]: r[1]
                for r in conn.execute("SELECT split, COUNT(*) FROM knowledge_entries GROUP BY split").fetchall()
            }
            by_discipline = {
                r[0]: r[1]
                for r in conn.execute("SELECT discipline, COUNT(*) FROM knowledge_entries GROUP BY discipline").fetchall()
            }
            by_topic = {
                r[0]: r[1]
                for r in conn.execute("SELECT topic, COUNT(*) FROM knowledge_entries GROUP BY topic").fetchall()
            }
        return {
            "total_entries": total,
            "by_split": by_split,
            "by_discipline": by_discipline,
            "by_topic": by_topic,
        }
