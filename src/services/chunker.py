"""Token/size-aware document chunker respecting provider call limits."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from src.exceptions import InputValidationError
from src.services.document_reader import PageContent, ParsedDocument


@dataclass
class TextChunk:
    chunk_index: int
    chunk_count: int
    page_start: int
    page_end: int
    text: str
    estimated_tokens: int
    images: list[tuple[str, str]] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4)) if text else 0


def _split_oversized_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            nl = text.rfind("\n", start, end)
            sp = text.rfind(" ", start, end)
            cut = max(nl, sp)
            if cut > start + max_chars // 3:
                end = cut + 1
        parts.append(text[start:end].strip())
        start = end
    return [p for p in parts if p]


def chunk_document(parsed: ParsedDocument, *, max_chars: int) -> list[TextChunk]:
    """Splits a ParsedDocument into bounded chunks keeping page boundaries where possible."""
    if max_chars < 100:
        raise InputValidationError("max_chars deve ser >= 100.")

    raw_blocks: list[tuple[int, int, str, list[tuple[str, str]]]] = []
    current_texts: list[str] = []
    current_images: list[tuple[str, str]] = []
    page_start = parsed.pages[0].page_number
    page_end = page_start

    def flush_current() -> None:
        nonlocal current_texts, current_images
        if current_texts or current_images:
            raw_blocks.append(
                (page_start, page_end, "\n\n".join(current_texts).strip(), list(current_images))
            )
            current_texts = []
            current_images = []

    for page in parsed.pages:
        page_label = f"[Página {page.page_number}]\n{page.text}" if page.text else f"[Página {page.page_number}]"
        page_imgs = [(page.image_base64, page.image_mime)] if page.image_base64 and page.image_mime else []

        if len(page_label) > max_chars:
            flush_current()
            for idx, piece in enumerate(_split_oversized_text(page_label, max_chars)):
                raw_blocks.append(
                    (
                        page.page_number,
                        page.page_number,
                        piece,
                        page_imgs if idx == 0 else [],
                    )
                )
            page_start = page.page_number
            page_end = page.page_number
            continue

        prospective_len = sum(len(t) + 2 for t in current_texts) + len(page_label)
        if current_texts and prospective_len > max_chars:
            flush_current()
            page_start = page.page_number

        if not current_texts and not current_images:
            page_start = page.page_number
        page_end = page.page_number
        current_texts.append(page_label)
        current_images.extend(page_imgs)

    flush_current()

    total = len(raw_blocks)
    return [
        TextChunk(
            chunk_index=i,
            chunk_count=total,
            page_start=ps,
            page_end=pe,
            text=txt,
            estimated_tokens=estimate_tokens(txt),
            images=imgs,
        )
        for i, (ps, pe, txt, imgs) in enumerate(raw_blocks)
    ]
