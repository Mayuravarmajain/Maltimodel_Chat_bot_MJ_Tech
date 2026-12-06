from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class FaissIndex:
    """FAISS index persisted as its native binary format plus SQLite metadata."""

    def __init__(self, index_path: Path, embeddings: Any | None, database: Any):
        self.index_path = index_path
        self.embeddings = embeddings
        self.ids_path = index_path.with_suffix(".ids.json")
        self.database = database
        self.vectorstore: FAISS | None = None
        self.refresh()

    def refresh(self) -> None:
        rows = self.database.list_chunks()
        if not rows:
            self.vectorstore = None
            self.index_path.unlink(missing_ok=True)
            self.ids_path.unlink(missing_ok=True)
            return

        chunk_ids = [str(row["id"]) for row in rows]
        documents = [
            Document(
                page_content=row["text"],
                metadata={
                    "chunk_id": row["id"],
                    "doc_id": row["document_id"],
                    "source": row["source"],
                    "page": row["page"] if row["page"] is not None else "N/A",
                },
            )
            for row in rows
        ]

        if self.embeddings is None:
            self.embeddings = get_embeddings()

        if self.index_path.exists() and self.ids_path.exists():
            try:
                index = faiss.read_index(str(self.index_path))
                stored_ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
            except (OSError, RuntimeError, json.JSONDecodeError):
                index = None
                stored_ids = []
                logger.warning("Existing FAISS index is unreadable; rebuilding")
            if (
                index is not None
                and index.ntotal == len(documents)
                and stored_ids == chunk_ids
            ):
                self.vectorstore = self._wrap(index, documents)
                return
            logger.info("FAISS index metadata differs from SQLite; rebuilding")

        vectors = np.asarray(
            self.embeddings.embed_documents([doc.page_content for doc in documents]),
            dtype="float32",
        )
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.ids_path.write_text(json.dumps(chunk_ids), encoding="utf-8")
        self.vectorstore = self._wrap(index, documents)

    def _wrap(self, index: Any, documents: list[Document]) -> FAISS:
        ids = [str(doc.metadata["chunk_id"]) for doc in documents]
        docstore = InMemoryDocstore(dict(zip(ids, documents)))
        return FAISS(
            embedding_function=self.embeddings,
            index=index,
            docstore=docstore,
            index_to_docstore_id={number: chunk_id for number, chunk_id in enumerate(ids)},
            normalize_L2=True,
        )
