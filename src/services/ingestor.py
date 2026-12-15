"""Ingestor for Calculus I/II notes, exercises, and structured JSON fixtures into SQLite FTS5."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from src.exceptions import InputValidationError
from src.repositories.knowledge_db import KnowledgeEntry, KnowledgeRepository
from src.services.document_reader import read_document
from src.services.logger import SafeJsonLogger

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".md", ".markdown", ".txt", ".tex"})

_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s+.+|(?:Aula|Capitulo|Capítulo|Tema|Questao|Questão|Exercicio|Exercício|Teorema|Exemplo|Bloco|Parte|Unidade|Secao|Seção|Checklist|Erros que devem ser evitados|Resumo)\b.*)$",
    re.IGNORECASE,
)


@dataclass
class IngestReport:
    files_processed: int = 0
    sections_ingested: int = 0
    sections_skipped_duplicate: int = 0
    entries_ids: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def infer_discipline_and_topic(filename: str, text: str) -> tuple[str, str]:
    """Classifies discipline and full Calculus I/II/III or Physics topic from normalized content & filename."""
    hay = _norm(f"{filename} {text[:2500]}")

    has_multivar_markers = any(
        k in hay
        for k in (
            "derivada parcial",
            "derivadas parciais",
            "duas variaveis",
            "varias variaveis",
            "variaveis intermediarias",
            "\\partial",
        )
    )

    discipline = "matematica"
    if any(
        k in hay
        for k in (
            "calculo 2",
            "calculo ii",
            "calculo 3",
            "calculo iii",
            "unidade 2",
            "area entre curvas",
            "area entre funcoes",
            "volume por rotacao",
            "solidos de revolucao",
            "discos",
            "arruelas",
            "comprimento de arco",
            "integral impropria",
            "integrais improprias",
            "sequencias",
            "series numericas",
            "serie de taylor",
            "maclaurin",
            "funcoes de duas variaveis",
            "varias variaveis",
            "curvas de nivel",
            "derivada parcial",
            "derivadas parciais",
            "variaveis intermediarias",
            "derivada direcional",
            "gradiente",
            "plano tangente",
            "multiplicadores de lagrange",
            "integral dupla",
            "integral tripla",
            "integrais multiplas",
            "calculo vetorial",
            "integral de linha",
            "teorema de green",
            "teorema de stokes",
            "teorema da divergencia",
            "campos vetoriais",
            "campo vetorial",
            "integral de superficie",
            "integrais de superficie",
            "curvas parametrizadas",
            "superficies parametrizadas",
            "quadricas",
            "algebra vetorial",
            "cfvv",
            "reamat_cv",
            "cap_seq_series",
            "openstax_v2",
            "openstax_v3",
            "areas between curves",
            "area between curves",
            "improper integral",
            "improper integrals",
            "directional derivative",
            "directional derivatives",
            "tangent plane",
            "tangent planes",
            "gradient",
            "lagrange multipliers",
            "double integral",
            "double integrals",
            "triple integral",
            "triple integrals",
        )
    ):
        discipline = "calculo_2"
    elif any(
        k in hay
        for k in (
            "calculo 1",
            "calculo i",
            "cfuv",
            "openstax_v1",
            "cap_apl_derivadas",
            "cap_tec_integracao",
            "limite",
            "continuidade",
            "l'hopital",
            "lhopital",
            "derivada",
            "reta tangente",
            "regra do produto",
            "regra do quociente",
            "regra da cadeia",
            "taxa relacionada",
            "taxas relacionadas",
            "otimizacao",
            "integral definida",
            "integral indefinida",
            "primitiva",
            "antiderivada",
            "teorema fundamental",
            "substituicao simples",
            "integracao por partes",
        )
    ):
        discipline = "calculo_1"
    elif any(
        k in hay
        for k in (
            "energia cinetica",
            "lei de ohm",
            "fisica",
            "mecanica",
            "joule",
            "potencia eletrica",
            "campo eletrico",
        )
    ):
        discipline = "fisica"

    topic = "geral"
    if any(
        k in hay
        for k in (
            "integral de linha",
            "campo vetorial",
            "campos vetoriais",
            "rotacional",
            "divergente de um campo",
            "divergencia de um campo",
            "teorema de green",
            "teorema de stokes",
            "teorema de gauss",
            "teorema da divergencia",
            "integral de superficie",
            "integrais de superficie",
            "curvas parametrizadas",
            "curva parametrizada",
            "superficies parametrizadas",
            "superficie parametrizada",
            "calculo vetorial",
            "reamat_cv",
        )
    ):
        topic = "calculo_vetorial"
    elif any(
        k in hay
        for k in (
            "integral dupla",
            "integral tripla",
            "integrais multiplas",
            "coordenadas polares",
            "coordenadas cilindricas",
            "coordenadas esfericas",
            "jacobiano",
            "double integral",
            "double integrals",
            "triple integral",
            "triple integrals",
            "change of variables",
            "polar coordinates",
            "cylindrical",
            "spherical",
        )
    ):
        topic = "integrais_multiplas"
    elif any(
        k in hay
        for k in (
            "multiplicadores de lagrange",
            "matriz hessiana",
            "ponto de sela",
            "maximos e minimos em duas variaveis",
            "lagrange multipliers",
            "maxima/minima",
            "critical points",
            "second derivative test for functions of two variables",
            "extremos condicionados",
        )
    ):
        topic = "otimizacao_multivariavel"
    elif any(
        k in hay
        for k in (
            "derivada direcional",
            "gradiente",
            "plano tangente",
            "vetor gradiente",
            "directional derivative",
            "directional derivatives",
            "tangent plane",
            "tangent planes",
            "gradient",
        )
    ):
        topic = "derivada_direcional_gradiente"
    elif any(
        k in hay for k in ("variaveis intermediarias", "cadeia em derivadas parciais", "cadeia multivariavel")
    ) or ("regra da cadeia" in hay and has_multivar_markers):
        topic = "regra_da_cadeia_multivariavel"
    elif any(k in hay for k in ("derivada parcial", "derivadas parciais", "\\partial", "f_x", "f_y")):
        topic = "derivadas_parciais"
    elif any(
        k in hay
        for k in (
            "funcoes de duas variaveis",
            "varias variaveis",
            "curvas de nivel",
            "dominio circular",
            "dominio de funcoes",
            "quadricas",
            "superficies quadricas",
            "algebra vetorial",
            "produto vetorial",
            "produto escalar",
        )
    ):
        topic = "funcoes_varias_variaveis"
    elif any(
        k in hay
        for k in (
            "volume por rotacao",
            "solidos de revolucao",
            "metodo dos discos",
            "metodo das arruelas",
            "arruelas",
            "discos",
            "cascas cilindricas",
        )
    ):
        topic = "volume_rotacao"
    elif any(k in hay for k in ("comprimento de arco", "arco de curva")):
        topic = "comprimento_de_arco"
    elif any(
        k in hay
        for k in (
            "area entre curvas",
            "area entre funcoes",
            "calculo de areas",
            "funcao superior menos",
            "funcao de cima menos",
            "areas between curves",
            "area between curves",
        )
    ):
        topic = "area_entre_curvas"
    elif any(
        k in hay
        for k in (
            "serie de taylor",
            "maclaurin",
            "series numericas",
            "convergencia",
            "raio de convergencia",
            "sequencias",
            "teste da razao",
            "serie geometrica",
            "serie harmonica",
            "serie alternada",
            "serie de potencias",
            "cap_seq_series",
        )
    ):
        topic = "series_sequencias"
    elif any(
        k in hay
        for k in (
            "integral impropria",
            "integrais improprias",
            "limite infinito",
            "improper integral",
            "improper integrals",
            "descontinuidade infinita",
        )
    ):
        topic = "integrais_improprias"
    elif any(
        k in hay
        for k in (
            "integracao por partes",
            "substituicao simples",
            "substituicao trigonometrica",
            "fracoes parciais",
            "tecnicas de integracao",
            "cap_tec_integracao",
        )
    ):
        topic = "tecnicas_integracao"
    elif any(
        k in hay
        for k in (
            "integral definida",
            "teorema fundamental",
            "simpson",
            "trapezio",
            "primitiva",
            "antiderivada",
            "integral",
            "definite integral",
            "fundamental theorem of calculus",
            "substitution",
            "numerical integration",
        )
    ):
        topic = "integrais_definidas"
    elif any(
        k in hay
        for k in (
            "otimizacao",
            "taxas relacionadas",
            "taxa relacionada",
            "l'hopital",
            "lhopital",
            "hopital",
            "maximos e minimos",
            "concavidade",
            "inflexao",
            "cap_apl_derivadas",
            "teorema do valor medio",
            "teorema de rolle",
            "taxa de variacao",
            "related rates",
            "applied optimization",
        )
    ):
        topic = "aplicacoes_derivadas"
    elif any(k in hay for k in ("regra da cadeia", "funcao composta", "chain rule")):
        topic = "regra_da_cadeia"
    elif any(
        k in hay
        for k in (
            "derivada",
            "reta tangente",
            "regra do produto",
            "regra do quociente",
            "regra da potencia",
            "differentiation rules",
            "implicit differentiation",
            "defining the derivative",
            "derivatives of trigonometric",
            "derivatives of exponential",
        )
    ):
        topic = "derivadas"
    elif any(
        k in hay
        for k in (
            "limite",
            "continuidade",
            "indeterminacao",
            "assintota",
            "limit of a function",
            "limit laws",
            "continuity",
            "limits at infinity",
        )
    ):
        topic = "limites_continuidade"

    return discipline, topic


def _extract_common_mistakes(sec_body: str) -> str:
    notes: list[str] = []
    for raw_line in sec_body.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        norm_line = _norm(stripped)
        if norm_line.startswith("atencao:") or norm_line.startswith("erros comuns:"):
            val = stripped.split(":", 1)[1].strip()
            if val:
                notes.append(val)
    return " | ".join(notes)


def segment_material(text: str, *, max_section_chars: int = 1800) -> list[tuple[str, str]]:
    """Splits document text by structural headings/questions while keeping bounded section lengths."""
    lines = text.splitlines()
    raw_sections: list[tuple[str, str]] = []
    cur_title = "Nota geral"
    cur_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(cur_lines).strip()
        if body:
            raw_sections.append((cur_title, body))

    for ln in lines:
        stripped = ln.strip()
        if stripped and _HEADING_RE.match(stripped) and len(stripped) <= 120:
            flush()
            cur_title = stripped.lstrip("#").strip()
            cur_lines = []
        else:
            cur_lines.append(ln)
    flush()

    if not raw_sections and text.strip():
        raw_sections = [("Nota geral", text.strip())]

    bounded: list[tuple[str, str]] = []
    for title, body in raw_sections:
        if len(body) <= max_section_chars:
            bounded.append((title, body))
            continue
        start = 0
        part = 1
        while start < len(body):
            end = min(len(body), start + max_section_chars)
            if end < len(body):
                cut = max(body.rfind("\n", start, end), body.rfind(". ", start, end))
                if cut > start + max_section_chars // 3:
                    end = cut + 1
            seg = body[start:end].strip()
            if seg:
                bounded.append((f"{title} (parte {part})", seg))
                part += 1
            start = end
    return bounded


def ingest_path(
    path: str | Path,
    repo: KnowledgeRepository,
    *,
    discipline: str | None = None,
    split: str = "rag",
    logger: SafeJsonLogger | None = None,
) -> IngestReport:
    target = Path(path)
    if not target.exists():
        raise InputValidationError(f"Caminho não encontrado para ingestão: {target}")

    files = (
        [target]
        if target.is_file()
        else sorted(p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    )
    if not files:
        raise InputValidationError(f"Nenhum arquivo suportado encontrado em {target}")

    report = IngestReport()
    for fpath in files:
        raw = fpath.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        parsed = read_document(filename=fpath.name, content_base64=b64)
        full_text = parsed.full_text
        if not full_text:
            continue

        report.files_processed += 1
        sections = segment_material(full_text)
        for idx, (sec_title, sec_body) in enumerate(sections, start=1):
            inferred_disc, topic = infer_discipline_and_topic(fpath.name, f"{sec_title}\n{sec_body}")
            final_disc = discipline or inferred_disc
            digest = hashlib.sha256(f"{fpath.name}::{idx}::{sec_body}".encode("utf-8")).hexdigest()
            entry_id = f"{final_disc}_{digest[:12]}"
            common_mistakes = _extract_common_mistakes(sec_body)
            entry = KnowledgeEntry(
                entry_id=entry_id,
                discipline=final_disc,
                topic=topic,
                title=sec_title,
                body=sec_body,
                common_mistakes=common_mistakes,
                source_name=fpath.name,
                source_sha256=digest,
                split=split,
            )
            inserted = repo.upsert_entry(entry)
            if inserted:
                report.sections_ingested += 1
                report.entries_ids.append(entry_id)
            else:
                report.sections_skipped_duplicate += 1

    if logger is not None:
        logger.log(
            "KNOWLEDGE_INGESTED",
            status="ok",
            discipline=discipline or "auto",
            ingested_count=report.sections_ingested,
            skipped_count=report.sections_skipped_duplicate,
        )
    return report


def load_json_knowledge(json_path: str | Path, repo: KnowledgeRepository) -> IngestReport:
    path = Path(json_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise InputValidationError("O JSON da base de conhecimento deve ser uma lista de fichas.")

    report = IngestReport(files_processed=1)
    for row in data:
        digest = row.get("source_sha256") or hashlib.sha256(
            f"{row['entry_id']}::{row['body']}".encode("utf-8")
        ).hexdigest()
        entry = KnowledgeEntry(
            entry_id=row["entry_id"],
            discipline=row["discipline"],
            topic=row["topic"],
            title=row["title"],
            body=row["body"],
            instructional_guidance=row.get("instructional_guidance", ""),
            common_mistakes=row.get("common_mistakes", ""),
            formula_hints=row.get("formula_hints", ""),
            source_name=row.get("source_name", path.name),
            source_sha256=digest,
            split=row.get("split", "rag"),
        )
        if repo.upsert_entry(entry):
            report.sections_ingested += 1
            report.entries_ids.append(entry.entry_id)
        else:
            report.sections_skipped_duplicate += 1
    return report
