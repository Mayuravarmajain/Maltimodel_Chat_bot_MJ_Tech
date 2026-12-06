from __future__ import annotations

import io
import re
from dataclasses import dataclass

from docx import Document as WordDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(frozen=True)
class ExtractedPage:
    text: str
    page: int | None


def extract_pages(filename: str, content: bytes) -> list[ExtractedPage]:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(ExtractedPage(text=text, page=index))
        return pages
    if suffix == "docx":
        document = WordDocument(io.BytesIO(content))
        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        paragraphs.extend(
            cell.text.strip()
            for table in document.tables
            for row in table.rows
            for cell in row.cells
            if cell.text.strip()
        )
        text = "\n".join(paragraphs)
        return [ExtractedPage(text, None)] if text else []
    if suffix == "txt":
        text = content.decode("utf-8-sig").strip()
        return [ExtractedPage(text, None)] if text else []
    raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")


def split_pages(
    pages: list[ExtractedPage], chunk_size: int = 1000, overlap: int = 150
) -> list[dict[str, str | int | None]]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than size")
    chunks: list[dict[str, str | int | None]] = []
    for page in pages:
        text = re.sub(r"\s+", " ", page.text).strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "page": page.page})
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks
