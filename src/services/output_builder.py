"""Optional Base64 document output builder (Markdown, DOCX, LaTeX .tex, and .tex -> PDF with Story fallback)."""

from __future__ import annotations

import base64
import hashlib
import html
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from docx import Document as DocxDocument
import pymupdf as fitz

from src.ai.schemas import (
    ExtractedField,
    GeneratedDocument,
    OutputFormat,
    PostProcessSummary,
    SolvedItem,
)

OUTPUT_MIME_BY_FORMAT: dict[OutputFormat, str] = {
    "none": "application/json",
    "markdown": "text/markdown",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "tex": "application/x-tex",
    "pdf": "application/pdf",
}

_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}
_LATEX_ESCAPE_RE = re.compile(r"[\\{}&%$#_^~]")
_COMPILER_ORDER = ("tectonic", "xelatex", "pdflatex", "lualatex")


_LATEX_CMD_RE = re.compile(r"\\(?:frac|partial|sin|cos|tan|ln|log|sqrt|int|cdot|left|right|times|pi)\b")
_AST_WRAPPER_PREFIXES = ("partial(", "partial_sym(", "diff(", "diff_sym(", "quad(")
_EMPTY_UNITS = frozenset({"", "adimensional", "dimensionless", "none", "null", "n/a", "-"})


_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_BARE_LATEX_RE = re.compile(
    r"\\(?:frac|mathbb|setminus|cos|sin|tan|ln|log|sqrt|neq|leq|geq|cdot|partial)\b"
)


def _escape_latex(text: object) -> str:
    return _LATEX_ESCAPE_RE.sub(lambda m: _LATEX_ESCAPES[m.group(0)], str(text))


def _skip_brace_group(text: str, start: int) -> int | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    idx = start
    while idx < len(text):
        ch = text[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
        idx += 1
    return None


def _escape_bare_latex_prose(segment: str) -> str:
    """Escapes plain prose while wrapping common bare LaTeX snippets (\\frac, \\mathbb, \\cos) in $...$."""
    if not _BARE_LATEX_RE.search(segment):
        return _escape_latex(segment)

    out: list[str] = []
    pos = 0
    while pos < len(segment):
        match = _BARE_LATEX_RE.search(segment, pos)
        if match is None:
            out.append(_escape_latex(segment[pos:]))
            break
        if match.start() > pos:
            out.append(_escape_latex(segment[pos : match.start()]))

        cmd = match.group(0)
        end = match.end()
        if cmd == r"\frac":
            g1 = _skip_brace_group(segment, end)
            g2 = _skip_brace_group(segment, g1) if g1 is not None else None
            if g2 is not None:
                end = g2
        elif cmd == r"\mathbb":
            g1 = _skip_brace_group(segment, end)
            if g1 is not None:
                end = g1
        elif cmd == r"\setminus":
            rest = segment[end:].lstrip()
            ws = len(segment[end:]) - len(rest)
            if rest.startswith(r"\{"):
                close_idx = rest.find(r"\}", 2)
                if close_idx != -1:
                    end = end + ws + close_idx + 2
        elif cmd in {r"\cos", r"\sin", r"\tan", r"\ln", r"\log", r"\sqrt"}:
            if cmd == r"\sqrt":
                g1 = _skip_brace_group(segment, end)
                if g1 is not None:
                    end = g1
            if end < len(segment) and segment[end] == "(":
                depth = 0
                idx = end
                while idx < len(segment):
                    if segment[idx] == "(":
                        depth += 1
                    elif segment[idx] == ")":
                        depth -= 1
                        if depth == 0:
                            end = idx + 1
                            break
                    idx += 1

        snippet = segment[match.start() : end]
        out.append(f"${snippet}$")
        pos = end

    return "".join(out)


def _render_latex_prose(text: object) -> str:
    """Renders prose preserving $...$ inline LaTeX math spans and escaping surrounding text."""
    raw = str(text)
    out: list[str] = []
    pos = 0
    for match in _INLINE_MATH_RE.finditer(raw):
        if match.start() > pos:
            out.append(_escape_bare_latex_prose(raw[pos : match.start()]))
        inner = _format_math_for_latex(match.group(1))
        out.append(f"${inner}$")
        pos = match.end()
    if pos < len(raw):
        out.append(_escape_bare_latex_prose(raw[pos:]))
    return "".join(out)


def _format_unit(unit: str | None) -> str:
    if unit is None:
        return ""
    cleaned = unit.strip()
    if cleaned.lower() in _EMPTY_UNITS:
        return ""
    return f" {cleaned}"


def _is_ast_wrapper(expr: str) -> bool:
    stripped = expr.strip().lower()
    return any(stripped.startswith(prefix) for prefix in _AST_WRAPPER_PREFIXES)


def _format_math_for_latex(expr: str) -> str:
    cleaned = str(expr).strip()
    if _LATEX_CMD_RE.search(cleaned):
        normalized = cleaned.replace("**", "^")
        return re.sub(r"(?<!\\)([#$%&])", r"\\\1", normalized)
    normalized = cleaned.replace("**", "^")
    normalized = re.sub(r"\s*\*\s*", r" \\cdot ", normalized)
    return re.sub(r"([#$%&])", r"\\\1", normalized)


_SYMBOLIC_CHARS_RE = re.compile(r"^[0-9a-zA-Z_+\-*/^().,\s\\{}]+$")
_MATH_WORD_ALLOW = frozenset({"sin", "cos", "tan", "sec", "csc", "cot", "ln", "log", "sqrt", "exp", "pi", "e"})
_SYMBOLIC_OP_OR_FN_RE = re.compile(r"(?:\^|\*|/|\\|\b(?:sin|cos|tan|ln|log|sqrt|exp)\()")


def _looks_like_symbolic_math(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned or not _SYMBOLIC_CHARS_RE.match(cleaned):
        return False
    if not _SYMBOLIC_OP_OR_FN_RE.search(cleaned):
        return False
    words = re.findall(r"[a-zA-Z]+", cleaned)
    for w in words:
        if len(w) >= 4 and w.lower() not in _MATH_WORD_ALLOW:
            return False
    return True


def _format_symbolic_answer_math(expr: str) -> str:
    s = str(expr).strip().replace("**", "^")
    s = re.sub(r"(?<!\\)\b(sin|cos|tan|ln|log|exp)\(", r"\\\1(", s)
    s = re.sub(r"([0-9a-zA-Z)])\s*\*\s*(\\)", r"\1 \2", s)
    s = re.sub(r"(\d)\s*\*\s*([a-zA-Z(])", r"\1\2", s)
    s = re.sub(r"([a-zA-Z)])\s*\*\s*([a-zA-Z(])", r"\1 \2", s)
    s = re.sub(r"\s*\*\s*", r" \\cdot ", s)
    return re.sub(r"(?<!\\)([#$%&])", r"\\\1", s)


def _format_answer_latex(answer_value: float | str, unit_str: str) -> str:
    if isinstance(answer_value, str) and _looks_like_symbolic_math(answer_value):
        return rf"${_format_symbolic_answer_math(answer_value)}${_escape_latex(unit_str)}"
    return rf"\texttt{{{_escape_latex(str(answer_value) + unit_str)}}}"


def _build_lines(
    *,
    request_id: str,
    source_filename: str,
    task_type: str,
    provider_used: str,
    solved_items: list[SolvedItem],
    extracted_fields: list[ExtractedField],
    postprocessing: PostProcessSummary,
) -> list[str]:
    lines = [
        f"Relatorio Estruturado · {source_filename}",
        f"Request ID: {request_id} | Tarefa: {task_type} | Provedor: {provider_used}",
        (
            f"Verificacao: {postprocessing.verified_count} verificados, "
            f"{postprocessing.mismatch_count} divergencias, "
            f"{postprocessing.unverified_count} nao verificados | "
            f"Revisao humana: {'SIM' if postprocessing.needs_human_review else 'NAO'}"
        ),
        "",
    ]

    if solved_items:
        lines.append("## Questoes Resolvidas")
        for item in solved_items:
            unit_str = _format_unit(item.unit)
            lines.append(f"- [{item.question_id}] {item.topic}: {item.statement_summary}")
            if item.formula_used:
                lines.append(f"  Formula: {item.formula_used}")
            for step in item.steps:
                lines.append(f"  Passo: {step}")
            lines.append(
                f"  Resposta: {item.answer_value}{unit_str} "
                f"(status={item.verification_status}, conf={item.confidence:.2f})"
            )
            if item.verification_note:
                lines.append(f"  Nota: {item.verification_note}")
            lines.append("")

    if extracted_fields:
        lines.append("## Campos Extraidos")
        for f in extracted_fields:
            lines.append(f"- {f.key}: {f.value} (conf={f.confidence:.2f})")

    return lines


def render_latex_source(
    *,
    request_id: str,
    source_filename: str,
    task_type: str,
    provider_used: str,
    solved_items: list[SolvedItem],
    extracted_fields: list[ExtractedField],
    postprocessing: PostProcessSummary,
) -> str:
    """Renders structured pipeline output into a clean, standalone UTF-8 LaTeX document."""
    doc_lines: list[str] = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage{iftex}",
        r"\ifPDFTeX",
        r"  \usepackage[utf8]{inputenc}",
        r"  \usepackage[T1]{fontenc}",
        r"\fi",
        r"\usepackage{amsmath,amssymb}",
        r"\IfFileExists{geometry.sty}{\usepackage[margin=2.2cm]{geometry}}{\setlength{\oddsidemargin}{-0.3cm}\setlength{\textwidth}{16.6cm}\setlength{\topmargin}{-1.2cm}\setlength{\textheight}{24.5cm}}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{6pt}",
        r"\begin{document}",
        rf"\section*{{Relatório Estruturado · {_escape_latex(source_filename)}}}",
        rf"\textbf{{Request ID:}} \texttt{{{_escape_latex(request_id)}}}\\",
        (
            rf"\textbf{{Tarefa:}} \texttt{{{_escape_latex(task_type)}}} \quad "
            rf"\textbf{{Provedor:}} \texttt{{{_escape_latex(provider_used)}}}\\"
        ),
        (
            rf"\textbf{{Verificação AST:}} {postprocessing.verified_count} verificados, "
            rf"{postprocessing.mismatch_count} divergências, "
            rf"{postprocessing.unverified_count} não verificados \quad "
            rf"\textbf{{Revisão humana:}} {'SIM' if postprocessing.needs_human_review else 'NÃO'}"
        ),
        r"\hrule",
    ]

    if postprocessing.review_reasons:
        doc_lines.append(r"\paragraph{Motivos de revisão humana:}")
        doc_lines.append(r"\begin{itemize}")
        for reason in postprocessing.review_reasons:
            doc_lines.append(rf"  \item {_escape_latex(reason)}")
        doc_lines.append(r"\end{itemize}")

    if solved_items:
        doc_lines.append(r"\section*{Questões Resolvidas}")
        for item in solved_items:
            unit_str = _format_unit(item.unit)
            doc_lines.append(
                rf"\subsection*{{{_escape_latex(item.question_id)} — {_escape_latex(item.topic)}}}"
            )
            doc_lines.append(rf"\textbf{{Enunciado:}} {_render_latex_prose(item.statement_summary)}\\")
            if item.formula_used and not _is_ast_wrapper(item.formula_used):
                doc_lines.append(r"\textbf{Fórmula / Expressão:}")
                doc_lines.append(rf"\[ {_format_math_for_latex(item.formula_used)} \]")
            elif item.formula_used or item.numeric_expression:
                ast_raw = item.formula_used or item.numeric_expression or ""
                doc_lines.append(rf"\textbf{{Expressão AST:}} \texttt{{{_escape_latex(ast_raw)}}}\\")

            if item.steps:
                doc_lines.append(r"\begin{enumerate}")
                for step in item.steps:
                    doc_lines.append(rf"  \item {_render_latex_prose(step)}")
                doc_lines.append(r"\end{enumerate}")

            answer_tex = _format_answer_latex(item.answer_value, unit_str)
            doc_lines.append(
                rf"\textbf{{Resposta:}} {answer_tex} "
                rf"(\textit{{status}}: \texttt{{{_escape_latex(item.verification_status)}}}, "
                rf"confiança: {item.confidence:.2f})\\"
            )
            if item.verification_note:
                doc_lines.append(rf"\textbf{{Verificação:}} {_escape_latex(item.verification_note)}\\")
            if item.instructional_tip:
                doc_lines.append(rf"\textbf{{Dica pedagógica:}} {_render_latex_prose(item.instructional_tip)}\\")
            if item.common_mistake_alert:
                doc_lines.append(rf"\textbf{{Erro comum:}} {_render_latex_prose(item.common_mistake_alert)}\\")
            if item.cited_entry_ids:
                cited = ", ".join(_escape_latex(eid) for eid in item.cited_entry_ids)
                doc_lines.append(rf"\textbf{{Fontes RAG:}} \texttt{{{cited}}}\\")

    if extracted_fields:
        doc_lines.append(r"\section*{Campos Extraídos}")
        doc_lines.append(r"\begin{itemize}")
        for field in extracted_fields:
            ev = f" (evidência: {_escape_latex(field.evidence)})" if field.evidence else ""
            doc_lines.append(
                rf"  \item \textbf{{{_escape_latex(field.key)}}}: "
                rf"\texttt{{{_escape_latex(field.value)}}} (confiança: {field.confidence:.2f}){ev}"
            )
        doc_lines.append(r"\end{itemize}")

    doc_lines.append(r"\end{document}")
    return "\n".join(doc_lines) + "\n"


def _windows_compiler_candidates(engine: str) -> list[Path]:
    home = Path.home()
    local_app = Path(os.getenv("LOCALAPPDATA", str(home / "AppData" / "Local")))
    roaming_app = Path(os.getenv("APPDATA", str(home / "AppData" / "Roaming")))
    if engine == "tectonic":
        return [
            local_app / "Programs" / "Tectonic" / "tectonic.exe",
            local_app / "Microsoft" / "WinGet" / "Links" / "tectonic.exe",
            Path("runs/tools/tectonic/tectonic.exe"),
        ]
    return [
        local_app / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / f"{engine}.exe",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64") / f"{engine}.exe",
        roaming_app / "TinyTeX" / "bin" / "windows" / f"{engine}.exe",
    ]


def _resolve_engine_executable(engine: str) -> str | None:
    exe = shutil.which(engine)
    if exe:
        return exe
    for candidate in _windows_compiler_candidates(engine):
        if candidate.is_file():
            return str(candidate)
    return None


def detect_latex_compiler(preferred: str | None = None) -> tuple[str, str] | None:
    """Detects an available local LaTeX engine unless explicitly disabled via LATEX_ENGINE=none."""
    raw_pref = preferred if preferred is not None else os.getenv("LATEX_ENGINE", "").strip()
    pref = raw_pref.lower()
    if pref in {"none", "off", "disabled", "fallback"}:
        return None
    if pref:
        exe = _resolve_engine_executable(pref)
        return (pref, exe) if exe else None

    for engine in _COMPILER_ORDER:
        exe = _resolve_engine_executable(engine)
        if exe:
            return engine, exe
    return None


def compile_latex_to_pdf(
    tex_source: str,
    *,
    compiler_override: tuple[str, str] | None = None,
    timeout_s: float = 60.0,
) -> tuple[bytes, str] | None:
    """Compiles standalone LaTeX source into PDF bytes using a local TeX engine, returning None on failure."""
    compiler = compiler_override if compiler_override is not None else detect_latex_compiler()
    if compiler is None:
        return None
    engine, exe = compiler

    with tempfile.TemporaryDirectory(prefix="doc_pipeline_tex_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        tex_path = tmp_path / "document.tex"
        tex_path.write_text(tex_source, encoding="utf-8")

        if engine == "tectonic":
            cmd = [exe, "--outdir", str(tmp_path), str(tex_path)]
        else:
            cmd = [
                exe,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-no-shell-escape",
                "-output-directory",
                str(tmp_path),
                str(tex_path),
            ]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

        pdf_path = tmp_path / "document.pdf"
        if proc.returncode != 0 or not pdf_path.is_file():
            return None
        pdf_bytes = pdf_path.read_bytes()
        if not pdf_bytes:
            return None
        return pdf_bytes, f"latex:{engine}"


def _render_docx_bytes(lines: list[str]) -> bytes:
    doc = DocxDocument()
    doc.add_heading(lines[0], level=1)
    for line in lines[1:]:
        if line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.strip():
            doc.add_paragraph(line)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _render_pdf_story_bytes(
    *,
    request_id: str,
    source_filename: str,
    task_type: str,
    provider_used: str,
    solved_items: list[SolvedItem],
    extracted_fields: list[ExtractedField],
    postprocessing: PostProcessSummary,
) -> bytes:
    """Styled multi-page A4 PDF fallback via PyMuPDF Story when no TeX engine is available."""
    e = html.escape
    cards: list[str] = []
    for item in solved_items:
        unit_str = _format_unit(item.unit)
        status_cls = (
            "badge-ok"
            if item.verification_status == "verified"
            else ("badge-bad" if item.verification_status == "mismatch" else "badge-warn")
        )
        formula_html = (
            f"<div class='math'>{e(item.formula_used)}</div>"
            if item.formula_used
            else (f"<div class='math'>{e(item.numeric_expression)}</div>" if item.numeric_expression else "")
        )
        steps_html = ""
        if item.steps:
            li = "".join(f"<li>{e(step)}</li>" for step in item.steps)
            steps_html = f"<ol>{li}</ol>"
        notes_parts: list[str] = []
        if item.verification_note:
            notes_parts.append(f"<div><b>Verificação:</b> {e(item.verification_note)}</div>")
        if item.instructional_tip:
            notes_parts.append(f"<div><b>Dica pedagógica:</b> {e(item.instructional_tip)}</div>")
        if item.common_mistake_alert:
            notes_parts.append(f"<div class='alert'><b>Erro comum:</b> {e(item.common_mistake_alert)}</div>")
        if item.cited_entry_ids:
            notes_parts.append(f"<div><b>Fontes RAG:</b> <code>{e(', '.join(item.cited_entry_ids))}</code></div>")

        cards.append(
            f"<div class='card'>"
            f"<div class='card-head'><b>{e(item.question_id)} — {e(item.topic)}</b> "
            f"<span class='badge {status_cls}'>{e(item.verification_status)}</span></div>"
            f"<p>{e(item.statement_summary)}</p>"
            f"{formula_html}"
            f"{steps_html}"
            f"<div class='answer'><b>Resposta:</b> <code>{e(str(item.answer_value) + unit_str)}</code> "
            f"(confiança: {item.confidence:.2f})</div>"
            f"{''.join(notes_parts)}"
            f"</div>"
        )

    fields_html = ""
    if extracted_fields:
        rows = "".join(
            f"<li><b>{e(f.key)}:</b> <code>{e(str(f.value))}</code> (conf={f.confidence:.2f})</li>"
            for f in extracted_fields
        )
        fields_html = f"<h2>Campos Extraídos</h2><ul>{rows}</ul>"

    reasons_html = ""
    if postprocessing.review_reasons:
        r_li = "".join(f"<li>{e(r)}</li>" for r in postprocessing.review_reasons)
        reasons_html = f"<div class='review-box'><b>Revisão humana recomendada:</b><ul>{r_li}</ul></div>"

    story_html = f"""
    <!doctype html>
    <html>
    <head>
    <style>
      body {{ font-family: Helvetica, Arial, sans-serif; font-size: 10pt; color: #162230; line-height: 1.45; }}
      .banner {{ background-color: #0e1d2e; color: #f6f4ec; padding: 12px 14px; border-radius: 6px; margin-bottom: 12px; }}
      .banner h1 {{ margin: 0 0 4px 0; font-size: 14pt; color: #80e2d3; }}
      .meta {{ font-size: 8.5pt; color: #cedeeb; }}
      h2 {{ font-size: 11.5pt; color: #0e1d2e; border-bottom: 1px solid #c5d2df; padding-bottom: 3px; margin-top: 12px; }}
      .card {{ border: 1px solid #c5d2df; border-radius: 6px; padding: 10px 12px; margin-bottom: 10px; background-color: #f8fafc; }}
      .card-head {{ font-size: 10.5pt; margin-bottom: 4px; }}
      .math {{ background-color: #edf2f7; border-left: 3px solid #2b6cb0; padding: 6px 8px; font-family: Courier, monospace; font-size: 9.5pt; margin: 6px 0; }}
      .answer {{ margin-top: 6px; padding: 5px 8px; background-color: #e6fffa; border-left: 3px solid #0d9488; }}
      .alert {{ color: #9b2c2c; }}
      .review-box {{ background-color: #fff5f5; border: 1px solid #feb2b2; padding: 8px 10px; border-radius: 6px; margin-bottom: 10px; }}
      .badge {{ font-size: 8pt; padding: 2px 6px; border-radius: 4px; font-weight: bold; }}
      .badge-ok {{ background-color: #c6f6d5; color: #22543d; }}
      .badge-bad {{ background-color: #fed7d7; color: #822727; }}
      .badge-warn {{ background-color: #feebc8; color: #744210; }}
      ol, ul {{ margin: 6px 0; padding-left: 18px; }}
      code {{ font-family: Courier, monospace; font-size: 9pt; }}
    </style>
    </head>
    <body>
      <div class="banner">
        <h1>Relatório Estruturado · {e(source_filename)}</h1>
        <div class="meta">
          Request ID: {e(request_id)} | Tarefa: {e(task_type)} | Provedor: {e(provider_used)}<br/>
          Verificação: {postprocessing.verified_count} verificados, {postprocessing.mismatch_count} divergências,
          {postprocessing.unverified_count} não verificados | Revisão humana: {'SIM' if postprocessing.needs_human_review else 'NÃO'}
        </div>
      </div>
      {reasons_html}
      {"<h2>Questões Resolvidas</h2>" + "".join(cards) if cards else ""}
      {fields_html}
    </body>
    </html>
    """

    buf = BytesIO()
    writer = fitz.DocumentWriter(buf)
    story = fitz.Story(story_html)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (36, 36, -36, -36)
    more = True
    for _ in range(50):
        if not more:
            break
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def build_output_document(
    *,
    output_format: OutputFormat,
    request_id: str,
    source_filename: str,
    task_type: str,
    provider_used: str,
    solved_items: list[SolvedItem],
    extracted_fields: list[ExtractedField],
    postprocessing: PostProcessSummary,
) -> GeneratedDocument | None:
    if output_format == "none":
        return None

    stem = Path(source_filename).stem or "output"
    render_engine: str | None = None
    latex_source: str | None = None

    if output_format == "markdown":
        lines = _build_lines(
            request_id=request_id,
            source_filename=source_filename,
            task_type=task_type,
            provider_used=provider_used,
            solved_items=solved_items,
            extracted_fields=extracted_fields,
            postprocessing=postprocessing,
        )
        raw = ("\n".join(lines) + "\n").encode("utf-8")
        out_name = f"{stem}_resultado.md"
        render_engine = "markdown"
    elif output_format == "docx":
        lines = _build_lines(
            request_id=request_id,
            source_filename=source_filename,
            task_type=task_type,
            provider_used=provider_used,
            solved_items=solved_items,
            extracted_fields=extracted_fields,
            postprocessing=postprocessing,
        )
        raw = _render_docx_bytes(lines)
        out_name = f"{stem}_resultado.docx"
        render_engine = "python_docx"
    elif output_format == "tex":
        latex_source = render_latex_source(
            request_id=request_id,
            source_filename=source_filename,
            task_type=task_type,
            provider_used=provider_used,
            solved_items=solved_items,
            extracted_fields=extracted_fields,
            postprocessing=postprocessing,
        )
        raw = latex_source.encode("utf-8")
        out_name = f"{stem}_resultado.tex"
        render_engine = "latex_source"
    else:
        latex_source = render_latex_source(
            request_id=request_id,
            source_filename=source_filename,
            task_type=task_type,
            provider_used=provider_used,
            solved_items=solved_items,
            extracted_fields=extracted_fields,
            postprocessing=postprocessing,
        )
        compiled = compile_latex_to_pdf(latex_source)
        if compiled is not None:
            raw, render_engine = compiled
        else:
            raw = _render_pdf_story_bytes(
                request_id=request_id,
                source_filename=source_filename,
                task_type=task_type,
                provider_used=provider_used,
                solved_items=solved_items,
                extracted_fields=extracted_fields,
                postprocessing=postprocessing,
            )
            render_engine = "pymupdf_story_fallback"
        out_name = f"{stem}_resultado.pdf"

    return GeneratedDocument(
        format=output_format,
        filename=out_name,
        mime_type=OUTPUT_MIME_BY_FORMAT[output_format],
        byte_size=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        content_base64=base64.b64encode(raw).decode("ascii"),
        render_engine=render_engine,
        latex_source=latex_source,
    )
