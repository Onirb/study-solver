"""Multi-format document ingestion (PDF via PyMuPDF, DOCX, MD/TXT, Image)."""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re

from docx import Document as DocxDocument
import pymupdf as fitz

from src.ai.schemas import InputFormat
from src.exceptions import DocumentReadError, InputValidationError

MIME_BY_FORMAT: dict[InputFormat, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
    "txt": "text/plain",
    "tex": "application/x-tex",
    "image": "image/png",
}


@dataclass
class PageContent:
    page_number: int
    text: str
    is_scanned: bool = False
    image_base64: str | None = None
    image_mime: str | None = None


@dataclass
class ParsedDocument:
    filename: str
    input_format: InputFormat
    mime_type: str
    byte_size: int
    pages: list[PageContent] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def scanned_pages(self) -> list[int]:
        return [p.page_number for p in self.pages if p.is_scanned]

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def infer_input_format(filename: str, explicit_format: InputFormat | None = None) -> InputFormat:
    if explicit_format is not None:
        return explicit_format
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in {".md", ".markdown"}:
        return "md"
    if ext == ".txt":
        return "txt"
    if ext == ".tex":
        return "tex"
    if ext in {".png", ".jpg", ".jpeg", ".webp"}:
        return "image"
    raise InputValidationError(f"Extensão não suportada para leitura documental: '{ext or 'sem extensão'}'.")


def detect_image_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise DocumentReadError("Arquivo de imagem inválido ou cabeçalho não reconhecido (use PNG, JPEG ou WEBP).")


def decode_base64_payload(content_base64: str, *, max_bytes: int) -> bytes:
    try:
        raw = base64.b64decode(content_base64, validate=True)
    except Exception as exc:
        raise InputValidationError("Payload content_base64 inválido.") from exc

    if not raw:
        raise InputValidationError("O documento enviado está vazio.")
    if len(raw) > max_bytes:
        raise InputValidationError(
            f"Documento excede o limite permitido ({len(raw)} > {max_bytes} bytes)."
        )
    return raw


def _read_pdf(
    raw: bytes,
    *,
    render_scanned_dpi: int = 150,
    attach_native_max_pages: int = 3,
    native_vision_dpi: int = 120,
) -> list[PageContent]:
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
    except Exception as exc:
        raise DocumentReadError("PDF corrompido ou ilegível.") from exc

    if doc.page_count == 0:
        doc.close()
        raise DocumentReadError("PDF sem páginas.")

    pages: list[PageContent] = []
    try:
        attach_native_vision = doc.page_count <= attach_native_max_pages
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            text = (page.get_text("text") or "").strip()
            has_images = len(page.get_images(full=False)) > 0
            is_scanned = len(text) < 30 and (has_images or len(text) == 0)

            img_b64: str | None = None
            img_mime: str | None = None
            if is_scanned or attach_native_vision:
                dpi = render_scanned_dpi if is_scanned else native_vision_dpi
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                img_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
                img_mime = "image/png"

            pages.append(
                PageContent(
                    page_number=idx + 1,
                    text=text,
                    is_scanned=is_scanned,
                    image_base64=img_b64,
                    image_mime=img_mime,
                )
            )
    finally:
        doc.close()
    return pages


def _read_docx(raw: bytes) -> list[PageContent]:
    try:
        doc = DocxDocument(BytesIO(raw))
    except Exception as exc:
        raise DocumentReadError("Arquivo DOCX corrompido ou ilegível.") from exc

    blocks: list[str] = []
    for p in doc.paragraphs:
        if p.text.strip():
            blocks.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_txt:
                blocks.append(row_txt)

    text = "\n".join(blocks).strip()
    if not text:
        raise DocumentReadError("Arquivo DOCX sem texto extraível.")
    return [PageContent(page_number=1, text=text, is_scanned=False)]


def _read_text(raw: bytes) -> list[PageContent]:
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise DocumentReadError("Documento de texto deve estar codificado em UTF-8 válido.") from exc
    if not text:
        raise DocumentReadError("Documento de texto está vazio.")
    return [PageContent(page_number=1, text=text, is_scanned=False)]


def _strip_tex_comments(text: str) -> str:
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        i = 0
        cut: int | None = None
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        cleaned_lines.append(line[:cut] if cut is not None else line)
    return "\n".join(cleaned_lines)


def _replace_tex_macro_arg(
    text: str,
    macro_names: tuple[str, ...],
    formatter: Callable[[str], str],
) -> str:
    """Replaces brace-delimited LaTeX macros while preserving nested braces in math."""
    pattern = re.compile(r"\\(?:" + "|".join(re.escape(m) for m in macro_names) + r")\*?\s*\{")
    out: list[str] = []
    pos = 0
    while pos < len(text):
        match = pattern.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        # Do not match if preceded by an escaping backslash
        if match.start() > 0 and text[match.start() - 1] == "\\":
            out.append(text[pos : match.start() + 1])
            pos = match.start() + 1
            continue

        out.append(text[pos : match.start()])
        idx = match.end()
        depth = 1
        while idx < len(text) and depth > 0:
            if text[idx] == "\\":
                idx += 2
                continue
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
            idx += 1

        if depth == 0:
            inner = text[match.end() : idx - 1].strip()
            out.append(formatter(inner))
            pos = idx
        else:
            out.append(text[match.start() : match.end()])
            pos = match.end()
    return "".join(out)


def _read_tex(raw: bytes) -> list[PageContent]:
    try:
        raw_text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentReadError("Documento LaTeX deve estar codificado em UTF-8 válido.") from exc

    text = _strip_tex_comments(raw_text)
    begin_match = re.search(r"\\begin\{document\}", text)
    if begin_match:
        text = text[begin_match.end() :]
        end_match = re.search(r"\\end\{document\}", text)
        if end_match:
            text = text[: end_match.start()]

    text = _replace_tex_macro_arg(text, ("chapter",), lambda arg: f"\n# {arg}\n")
    text = _replace_tex_macro_arg(text, ("section", "subsection", "secao"), lambda arg: f"\n## {arg}\n")
    text = _replace_tex_macro_arg(text, ("subsubsection",), lambda arg: f"\n### {arg}\n")
    text = _replace_tex_macro_arg(text, ("questao", "q"), lambda arg: f"\nQuestão {arg}\n")
    text = _replace_tex_macro_arg(text, ("atencao",), lambda arg: f"\nAtenção: {arg}\n")
    text = _replace_tex_macro_arg(text, ("resultado", "resp", "resposta"), lambda arg: f"\nResposta final: {arg}\n")
    text = _replace_tex_macro_arg(text, ("passo",), lambda arg: f"Passo {arg} ")
    text = _replace_tex_macro_arg(text, ("vspace", "hspace", "label", "index"), lambda _arg: "")

    layout_re = re.compile(
        r"\\(?:begin\{center\}|end\{center\}|noindent|par\b|hfill|newpage|clearpage|tableofcontents)\*?"
    )
    text = layout_re.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        raise DocumentReadError("Documento LaTeX está vazio após limpeza.")
    return [PageContent(page_number=1, text=text, is_scanned=False)]


def _read_image(raw: bytes) -> tuple[list[PageContent], str]:
    mime = detect_image_mime(raw)
    b64 = base64.b64encode(raw).decode("ascii")
    pages = [
        PageContent(
            page_number=1,
            text="[Página baseada em imagem enviada para leitura multimodal]",
            is_scanned=True,
            image_base64=b64,
            image_mime=mime,
        )
    ]
    return pages, mime


def read_document(
    *,
    filename: str,
    content_base64: str,
    explicit_format: InputFormat | None = None,
    max_input_bytes: int = 10 * 1024 * 1024,
) -> ParsedDocument:
    fmt = infer_input_format(filename, explicit_format)
    raw = decode_base64_payload(content_base64, max_bytes=max_input_bytes)
    mime_type = MIME_BY_FORMAT[fmt]

    if fmt == "pdf":
        pages = _read_pdf(raw)
    elif fmt == "docx":
        pages = _read_docx(raw)
    elif fmt in {"md", "txt"}:
        pages = _read_text(raw)
    elif fmt == "tex":
        pages = _read_tex(raw)
    else:
        pages, mime_type = _read_image(raw)

    return ParsedDocument(
        filename=filename,
        input_format=fmt,
        mime_type=mime_type,
        byte_size=len(raw),
        pages=pages,
    )
