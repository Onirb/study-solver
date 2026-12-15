"""Tests for token/char limit chunking."""

from __future__ import annotations

from src.services.chunker import chunk_document
from src.services.document_reader import PageContent, ParsedDocument


def test_chunk_document_splits_multiple_pages_by_limit():
    pages = [PageContent(page_number=i + 1, text=("A" * 180) + f" p{i+1}") for i in range(5)]
    parsed = ParsedDocument(
        filename="multi.pdf",
        input_format="pdf",
        mime_type="application/pdf",
        byte_size=1024,
        pages=pages,
    )
    chunks = chunk_document(parsed, max_chars=260)
    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.chunk_count == len(chunks) for c in chunks)
    assert all(c.estimated_tokens > 0 for c in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 5


def test_chunk_document_splits_oversized_single_page():
    text = ("Palavra " * 120).strip()
    parsed = ParsedDocument(
        filename="longa.md",
        input_format="md",
        mime_type="text/markdown",
        byte_size=len(text),
        pages=[PageContent(page_number=1, text=text)],
    )
    chunks = chunk_document(parsed, max_chars=200)
    assert len(chunks) >= 4
    assert all(len(c.text) <= 220 for c in chunks)
