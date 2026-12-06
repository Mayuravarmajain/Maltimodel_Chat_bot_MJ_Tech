import pytest

from docqa.documents.processing import ExtractedPage, extract_pages, split_pages


def test_text_extraction_and_chunk_overlap():
    pages = extract_pages("notes.txt", b"alpha beta gamma delta")
    chunks = split_pages(pages, chunk_size=12, overlap=3)
    assert len(chunks) > 1
    assert all(chunk["text"] for chunk in chunks)


def test_unsupported_format_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_pages("archive.zip", b"data")


def test_invalid_chunk_overlap_is_rejected():
    with pytest.raises(ValueError, match="overlap"):
        split_pages([ExtractedPage("some text", 1)], chunk_size=10, overlap=10)
