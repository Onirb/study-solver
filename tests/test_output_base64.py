"""Tests for optional Base64 output generation (Markdown, DOCX, PDF)."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import subprocess

from docx import Document as DocxDocument
import pymupdf as fitz

from src.ai.schemas import PipelineRequest, PostProcessSummary, SolvedItem
from src.handlers.default_pipeline import run_pipeline
from src.services import output_builder
from src.services.output_builder import build_output_document


def _sample_md_b64() -> str:
    txt = "Calcule a energia cinetica para m = 4 kg e v = 5 m/s."
    return base64.b64encode(txt.encode("utf-8")).decode("ascii")


def test_output_base64_roundtrip_markdown_docx_tex_and_pdf(monkeypatch):
    monkeypatch.setenv("LATEX_ENGINE", "none")
    for fmt in ("markdown", "docx", "tex", "pdf"):
        req = PipelineRequest(
            filename="questao.md",
            content_base64=_sample_md_b64(),
            provider="mock",
            output_format=fmt,
        )
        res = run_pipeline(req)
        gen = res.generated_document
        assert gen is not None
        assert gen.format == fmt
        raw = base64.b64decode(gen.content_base64)
        assert len(raw) == gen.byte_size > 0

        if fmt == "markdown":
            text = raw.decode("utf-8")
            assert "50.0 J" in text
            assert gen.render_engine == "markdown"
        elif fmt == "docx":
            doc = DocxDocument(BytesIO(raw))
            full = "\n".join(p.text for p in doc.paragraphs)
            assert "50.0 J" in full
            assert gen.render_engine == "python_docx"
        elif fmt == "tex":
            tex = raw.decode("utf-8")
            assert r"\documentclass" in tex
            assert r"\begin{document}" in tex
            assert "50.0 J" in tex
            assert gen.render_engine == "latex_source"
            assert gen.latex_source == tex
        else:
            assert gen.render_engine == "pymupdf_story_fallback"
            assert gen.latex_source is not None and r"\documentclass" in gen.latex_source
            pdf = fitz.open(stream=raw, filetype="pdf")
            full = "\n".join(page.get_text() for page in pdf)
            pdf.close()
            assert "50.0 J" in full


def test_latex_compiler_success_and_clean_fallback_on_failure(monkeypatch):
    monkeypatch.setattr(output_builder, "detect_latex_compiler", lambda preferred=None: ("pdflatex", "pdflatex"))

    def fake_ok(cmd, **kwargs):
        out_dir = Path(kwargs["cwd"])
        (out_dir / "document.pdf").write_bytes(b"%PDF-1.4\n%mock compiled pdf\n")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(output_builder.subprocess, "run", fake_ok)
    req = PipelineRequest(
        filename="questao.md",
        content_base64=_sample_md_b64(),
        provider="mock",
        output_format="pdf",
    )
    res_ok = run_pipeline(req)
    assert res_ok.generated_document is not None
    assert res_ok.generated_document.render_engine == "latex:pdflatex"
    assert base64.b64decode(res_ok.generated_document.content_base64).startswith(b"%PDF-1.4")

    def fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"! LaTeX Error")

    monkeypatch.setattr(output_builder.subprocess, "run", fake_fail)
    res_fb = run_pipeline(req)
    assert res_fb.generated_document is not None
    assert res_fb.generated_document.render_engine == "pymupdf_story_fallback"
    raw_fb = base64.b64decode(res_fb.generated_document.content_base64)
    pdf = fitz.open(stream=raw_fb, filetype="pdf")
    full = "\n".join(page.get_text() for page in pdf)
    pdf.close()
    assert "50.0 J" in full


def test_latex_builder_omits_adimensional_splits_header_and_preserves_latex_math(monkeypatch):
    monkeypatch.setenv("LATEX_ENGINE", "none")
    items = [
        SolvedItem(
            question_id="7a",
            topic="Derivadas Parciais",
            statement_summary="Calcule G_x(1,2) para G(x,y) = x^2 y^3 - 2xy",
            formula_used=r"\frac{\partial G}{\partial x} = 2xy^3 - 2y",
            numeric_expression="partial(x**2 * y**3 - 2*x*y, x, x=1, y=2)",
            steps=["Derivar em x mantendo y constante."],
            answer_value=12.0,
            unit="adimensional",
            confidence=1.0,
            verification_status="verified",
        ),
        SolvedItem(
            question_id="7b",
            topic="Derivadas Parciais",
            statement_summary="Sem formula LaTeX explicita",
            formula_used="partial(x**2 * y**3 - 2*x*y, y, x=1, y=2)",
            numeric_expression="partial(x**2 * y**3 - 2*x*y, y, x=1, y=2)",
            answer_value=10.0,
            unit=None,
            confidence=1.0,
            verification_status="verified",
        ),
    ]
    summary = PostProcessSummary(
        verified_count=2,
        mismatch_count=0,
        unverified_count=0,
        min_confidence=1.0,
        needs_human_review=False,
        review_reasons=[],
    )
    gen = build_output_document(
        output_format="pdf",
        request_id="req-clean-latex",
        source_filename="calculo_lista.pdf",
        task_type="physics_math_solver",
        provider_used="gemini",
        solved_items=items,
        extracted_fields=[],
        postprocessing=summary,
    )
    assert gen is not None and gen.latex_source is not None
    assert "adimensional" not in gen.latex_source
    assert r"\textbf{Request ID:} \texttt{req-clean-latex}" in gen.latex_source
    assert r"\textbf{Tarefa:} \texttt{physics\_math\_solver} \quad \textbf{Provedor:} \texttt{gemini}" in gen.latex_source
    assert r"\[ \frac{\partial G}{\partial x} = 2xy^3 - 2y \]" in gen.latex_source
    assert r"\textbf{Expressão AST:} \texttt{partial(x**2 * y**3 - 2*x*y, y, x=1, y=2)}" in gen.latex_source


def test_latex_prose_renders_inline_and_bare_math_without_breaking_percent(monkeypatch):
    monkeypatch.setenv("LATEX_ENGINE", "none")
    items = [
        SolvedItem(
            question_id="3",
            topic="Regra do quociente",
            statement_summary=r"Derive $h(x) = \frac{\sin(x)}{x^2}$",
            formula_used=r"h'(x) = \frac{\cos(x)x^2 - 2x\sin(x)}{x^4}",
            steps=[
                r"Aplicamos $h'(x) = \frac{u'v - uv'}{v^2}$ para $x \neq 0$ com 100% de rigor.",
                r"Domínio: \mathbb{R} \setminus \{0\} e termo \cos(x).",
            ],
            answer_value="(x^2*cos(x) - 2*x*sin(x)) / x^4",
            confidence=1.0,
            verification_status="verified",
        )
    ]
    summary = PostProcessSummary(
        verified_count=1,
        mismatch_count=0,
        unverified_count=0,
        min_confidence=1.0,
        needs_human_review=False,
        review_reasons=[],
    )
    gen = build_output_document(
        output_format="tex",
        request_id="req-inline-math",
        source_filename="lista.pdf",
        task_type="physics_math_solver",
        provider_used="gemini",
        solved_items=items,
        extracted_fields=[],
        postprocessing=summary,
    )
    assert gen is not None and gen.latex_source is not None
    tex = gen.latex_source
    assert r"$h'(x) = \frac{u'v - uv'}{v^2}$" in tex
    assert r"$x \neq 0$ com 100\% de rigor." in tex
    assert r"$\mathbb{R}$ $\setminus \{0\}$" in tex
    assert r"$\cos(x)$" in tex
    assert r"$(x^2 \cos(x) - 2x \sin(x)) / x^4$" in tex


def test_latex_builder_formats_symbolic_answers_as_math_and_keeps_numbers_texttt(monkeypatch):
    monkeypatch.setenv("LATEX_ENGINE", "none")
    items = [
        SolvedItem(
            question_id="1",
            topic="Derivadas",
            statement_summary="Derive f(x) = 4x^3 - 3x^2 + 2x - 5",
            answer_value="12*x^2 - 6*x + 2",
            confidence=1.0,
            verification_status="verified",
        ),
        SolvedItem(
            question_id="2",
            topic="Física",
            statement_summary="Energia",
            answer_value=50.0,
            unit="J",
            confidence=1.0,
            verification_status="verified",
        ),
    ]
    summary = PostProcessSummary(
        verified_count=2,
        mismatch_count=0,
        unverified_count=0,
        min_confidence=1.0,
        needs_human_review=False,
        review_reasons=[],
    )
    gen = build_output_document(
        output_format="tex",
        request_id="req-symbolic-ans",
        source_filename="lista.pdf",
        task_type="physics_math_solver",
        provider_used="gemini",
        solved_items=items,
        extracted_fields=[],
        postprocessing=summary,
    )
    assert gen is not None and gen.latex_source is not None
    assert r"\textbf{Resposta:} $12x^2 - 6x + 2$" in gen.latex_source
    assert r"\textbf{Resposta:} \texttt{50.0 J}" in gen.latex_source
