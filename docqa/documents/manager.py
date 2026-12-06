from __future__ import annotations

import logging
import uuid
from pathlib import Path

from docqa.database.store import Database
from docqa.documents.processing import (
    SUPPORTED_EXTENSIONS,
    extract_pages,
    split_pages,
)

logger = logging.getLogger(__name__)
MAX_FILE_BYTES = 25 * 1024 * 1024


class DocumentManager:
    def __init__(self, database: Database, upload_dir: Path):
        self.database = database
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def add_upload(self, filename: str, content: bytes) -> str:
        safe_name = Path(filename).name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError("Upload a PDF, DOCX, or TXT document.")
        if not content:
            raise ValueError("The uploaded file is empty.")
        if len(content) > MAX_FILE_BYTES:
            raise ValueError("Each document must be 25 MB or smaller.")

        pages = extract_pages(safe_name, content)
        chunks = split_pages(pages)
        if not chunks:
            raise ValueError("No readable text was found in the document.")

        document_id = str(uuid.uuid4())
        stored_path = self.upload_dir / f"{document_id}{suffix}"
        try:
            stored_path.write_bytes(content)
            self.database.add_document(
                {
                    "id": document_id,
                    "name": safe_name,
                    "file_path": str(stored_path),
                    "file_type": suffix.lstrip("."),
                    "size_bytes": len(content),
                },
                [{"id": str(uuid.uuid4()), **chunk} for chunk in chunks],
            )
        except Exception:
            stored_path.unlink(missing_ok=True)
            logger.exception("Could not save uploaded document %s", safe_name)
            raise
        return document_id

    def delete(self, document_id: str) -> bool:
        path = self.database.delete_document(document_id)
        if path is None:
            return False
        Path(path).unlink(missing_ok=True)
        return True
