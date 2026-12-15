"""Tests for SQLite FTS5 knowledge base, ingestion idempotency, RAG instructional flow, and safe logs."""

from __future__ import annotations

import base64
from io import StringIO
import json
from pathlib import Path

from docx import Document as DocxDocument
import pymupdf as fitz

from src.ai.schemas import PipelineRequest
from src.handlers.default_pipeline import run_pipeline
from src.repositories.knowledge_db import KnowledgeEntry, KnowledgeRepository
from src.services.document_reader import read_document
from src.services.ingestor import infer_discipline_and_topic, ingest_path


def test_fts5_accent_insensitive_search_and_split_isolation(tmp_path: Path):
    db_path = tmp_path / "kb.sqlite"
    repo = KnowledgeRepository(db_path)

    inserted = repo.upsert_entry(
        KnowledgeEntry(
            entry_id="kb_der_01",
            discipline="calculo_1",
            topic="derivadas",
            title="Derivação polinomial",
            body="Na derivacao de polinômios aplicamos a regra da potencia.",
            instructional_guidance="Derive termo a termo.",
            common_mistakes="Substituir o ponto antes de derivar.",
            split="rag",
        )
    )
    assert inserted is True
    # Duplicate id must be skipped idempotently
    assert repo.upsert_entry(
        KnowledgeEntry(
            entry_id="kb_der_01",
            discipline="calculo_1",
            topic="derivadas",
            title="Derivação polinomial",
            body="Outro texto",
            split="rag",
        )
    ) is False

    # Entry marked as eval must never leak into default RAG search
    repo.upsert_entry(
        KnowledgeEntry(
            entry_id="eval_secret_01",
            discipline="calculo_1",
            topic="derivadas",
            title="Gabarito derivacao reservado",
            body="Resposta secreta 96.0 de derivacao.",
            split="eval",
        )
    )

    hits = repo.search("derivacao de polinomios x^2 + 3", discipline="calculo_1", top_k=5)
    ids = [h.entry_id for h in hits]
    assert "kb_der_01" in ids
    assert "eval_secret_01" not in ids


def test_ingest_pdf_docx_md_idempotent_and_rag_pipeline_with_safe_logs(tmp_path: Path):
    src_dir = tmp_path / "aulas_c2"
    src_dir.mkdir()

    # Markdown note
    (src_dir / "aula01_cadeia.md").write_text(
        "# Aula 1 · Regra da Cadeia\nEm Calculo 2, para L(x,y) com x(t) e y(t), somamos os dois caminhos.",
        encoding="utf-8",
    )
    # DOCX note
    docx = DocxDocument()
    docx.add_paragraph("Aula 2 · Derivada Direcional e Gradiente em z = x^2 + y^2.")
    docx.save(src_dir / "aula02_gradiente.docx")
    # PDF note
    pdf = fitz.open()
    p = pdf.new_page()
    p.insert_text((40, 60), "Aula 3 · Integral definida e Teorema Fundamental do Calculo 1.")
    pdf.save(src_dir / "aula03_integrais.pdf")
    pdf.close()

    db_path = tmp_path / "kb.sqlite"
    repo = KnowledgeRepository(db_path)
    r1 = ingest_path(src_dir, repo)
    assert r1.files_processed == 3
    assert r1.sections_ingested == 3

    # Second pass must skip duplicates
    r2 = ingest_path(src_dir, repo)
    assert r2.sections_ingested == 0
    assert r2.sections_skipped_duplicate == 3

    sentinel = "CONTEUDO_DA_QUESTAO_NAO_LOGAR"
    q_txt = f"{sentinel}: Determine a norma do gradiente de z = x^2 + y^2 no ponto (3, 4)."
    log_stream = StringIO()
    req = PipelineRequest(
        request_id="req-rag-1",
        filename="questao_c2.md",
        content_base64=base64.b64encode(q_txt.encode("utf-8")).decode("ascii"),
        provider="mock",
        use_rag=True,
        knowledge_db_path=str(db_path),
        discipline_filter="calculo_2",
        output_format="none",
    )
    res = run_pipeline(req, log_stream=log_stream)
    assert res.rag_hits_count >= 1
    assert res.solved_items[0].answer_value == 10.0
    assert res.solved_items[0].verification_status == "verified"
    assert res.solved_items[0].cited_entry_ids == res.rag_entry_ids

    raw_logs = log_stream.getvalue()
    assert sentinel not in raw_logs
    assert "Derivada Direcional" not in raw_logs
    events = [json.loads(line)["event"] for line in raw_logs.strip().splitlines()]
    assert "RAG_RETRIEVAL" in events


def test_tex_ingestion_macro_segmentation_and_idempotency(tmp_path: Path):
    tex_src = r"""
\documentclass{book}
\begin{document}
% comentario interno que deve ser removido
\chapter{Aplicações da Integral}
\label{cap:aplicacoes}
\index{integral!volume}
Introdução ao capítulo de aplicações geométricas da integral definida.
\secao{Volume por arruelas}
\subsubsection*{Casos com eixo paralelo}
\atencao{Identifique o raio externo R(x) antes de montar R(x)^2 - r(x)^2.}
Monte a integral com 50\% de largura: \[ V = \pi \int_0^1 \left((x+2)^2 - 1^2\right)\,dx \].
\questao{1}
Calcule a área entre $y=x+3$ e $y=x^2$.
\resultado{$\frac{16}{3}$}
\end{document}
"""
    tex_path = tmp_path / "roteiro_arruelas.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    parsed = read_document(
        filename=tex_path.name,
        content_base64=base64.b64encode(tex_path.read_bytes()).decode("ascii"),
    )
    assert parsed.input_format == "tex"
    assert r"\documentclass" not in parsed.full_text
    assert "comentario interno" not in parsed.full_text
    assert "cap:aplicacoes" not in parsed.full_text
    assert "integral!volume" not in parsed.full_text
    assert "# Aplicações da Integral" in parsed.full_text
    assert "## Volume por arruelas" in parsed.full_text
    assert "### Casos com eixo paralelo" in parsed.full_text
    assert "50\\%" in parsed.full_text
    assert r"\int_0^1" in parsed.full_text

    repo = KnowledgeRepository(tmp_path / "tex_kb.sqlite")
    r1 = ingest_path(tex_path, repo)
    assert r1.files_processed == 1
    assert r1.sections_ingested >= 3

    hits = repo.search("raio externo R(x) arruelas", top_k=3)
    assert any(h.topic == "volume_rotacao" and "Identifique o raio externo" in h.common_mistakes for h in hits)

    r2 = ingest_path(tex_path, repo)
    assert r2.sections_ingested == 0
    assert r2.sections_skipped_duplicate == r1.sections_ingested


def test_expanded_calculus_taxonomy():
    cases = [
        ("limites.md", "Calcule o limite com indeterminacao 0/0 e continuidade em x=2.", "calculo_1", "limites_continuidade"),
        ("areas.tex", "Area entre curvas: funcao superior menos funcao inferior.", "calculo_2", "area_entre_curvas"),
        ("vol.pdf", "Volume por rotacao usando metodo dos discos e arruelas.", "calculo_2", "volume_rotacao"),
        ("arco.docx", "Determine o comprimento de arco da curva y = x^(3/2).", "calculo_2", "comprimento_de_arco"),
        ("parciais.tex", "Calcule as derivadas parciais f_x e f_y de f(x,y).", "calculo_2", "derivadas_parciais"),
        (
            "cadeia_mv.tex",
            "Regra da cadeia com variaveis intermediarias u(x,y) e v(x,y) e derivadas parciais.",
            "calculo_2",
            "regra_da_cadeia_multivariavel",
        ),
        ("series.md", "Verifique a convergencia da serie de Taylor e Maclaurin.", "calculo_2", "series_sequencias"),
        ("dupla.md", "Calcule a integral dupla em coordenadas polares usando jacobiano.", "calculo_2", "integrais_multiplas"),
        ("vetorial.md", "Aplique o teorema de Green para calcular a integral de linha.", "calculo_2", "calculo_vetorial"),
        (
            "cap_seq_series.tex",
            "Teste da divergencia para series numericas.",
            "calculo_2",
            "series_sequencias",
        ),
        (
            "improprias.md",
            "Integrais improprias com limite infinito.",
            "calculo_2",
            "integrais_improprias",
        ),
        (
            "lagrange.md",
            "Otimizacao multivariavel com multiplicadores de Lagrange.",
            "calculo_2",
            "otimizacao_multivariavel",
        ),
    ]
    for fname, body, exp_disc, exp_topic in cases:
        disc, topic = infer_discipline_and_topic(fname, body)
        assert (disc, topic) == (exp_disc, exp_topic), f"Falhou para {fname}: {(disc, topic)}"
