"""Tests for multi-format document reading (PDF native/scanned, DOCX, MD, Image)."""

from __future__ import annotations

import base64
from io import BytesIO

from docx import Document as DocxDocument
import pymupdf as fitz
import pytest

from src.exceptions import DocumentReadError, InputValidationError
from src.services.document_reader import read_document


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def test_read_native_pdf_and_scanned_pdf():
    # Native PDF
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 80), "Questao 1: massa m = 4 kg e velocidade v = 5 m/s.")
    native_bytes = doc.tobytes()
    doc.close()

    parsed = read_document(filename="prova.pdf", content_base64=_b64(native_bytes))
    assert parsed.input_format == "pdf"
    assert len(parsed.pages) == 1
    assert parsed.scanned_pages == []
    assert parsed.pages[0].image_base64 is not None
    assert parsed.pages[0].image_mime == "image/png"
    assert "massa m = 4 kg" in parsed.full_text

    # Scanned-like PDF (blank/image-only page with 0 extracted text)
    doc2 = fitz.open()
    doc2.new_page()
    scanned_bytes = doc2.tobytes()
    doc2.close()

    parsed_scan = read_document(filename="scan.pdf", content_base64=_b64(scanned_bytes))
    assert parsed_scan.scanned_pages == [1]
    assert parsed_scan.pages[0].image_base64 is not None
    assert parsed_scan.pages[0].image_mime == "image/png"


def test_read_docx_and_markdown():
    docx = DocxDocument()
    docx.add_paragraph("Exercicio de Lei de Ohm: R = 10 ohm, I = 2 A.")
    tbl = docx.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "Unidade"
    tbl.cell(0, 1).text = "Volts"
    buf = BytesIO()
    docx.save(buf)

    parsed_docx = read_document(filename="lista.docx", content_base64=_b64(buf.getvalue()))
    assert parsed_docx.input_format == "docx"
    assert "Lei de Ohm" in parsed_docx.full_text
    assert "Unidade | Volts" in parsed_docx.full_text

    parsed_md = read_document(filename="questao.md", content_base64=_b64(b"# Fisica\nm = 2 kg, v = 3 m/s"))
    assert parsed_md.input_format == "md"
    assert "# Fisica" in parsed_md.full_text


def test_read_image_and_validation_errors():
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 12, 12), False)
    png_bytes = pix.tobytes("png")
    parsed_img = read_document(filename="foto.png", content_base64=_b64(png_bytes))
    assert parsed_img.input_format == "image"
    assert parsed_img.mime_type == "image/png"
    assert parsed_img.scanned_pages == [1]

    with pytest.raises(InputValidationError, match="excede o limite"):
        read_document(filename="a.txt", content_base64=_b64(b"x" * 300), max_input_bytes=100)

    with pytest.raises(DocumentReadError, match="PDF corrompido"):
        read_document(filename="bad.pdf", content_base64=_b64(b"not-a-pdf"))
