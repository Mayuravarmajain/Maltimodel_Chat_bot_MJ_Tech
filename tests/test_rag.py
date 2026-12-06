from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from docqa.database.store import Database
from docqa.rag.service import RAGService


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [
            [float("alpha" in text.lower()), float("beta" in text.lower())]
            for text in texts
        ]

    def embed_query(self, text):
        return [float("alpha" in text.lower()), float("beta" in text.lower())]


class FakeProvider:
    name = "Gemini"
    model_name = "test-model"

    def __init__(self):
        self.chat_model = FakeListChatModel(
            responses=["Alpha is described here. [Source: alpha.txt, page N/A]"]
        )


def test_faiss_retrieval_rag_answer_and_metrics(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    database.add_document(
        {
            "id": "alpha-doc",
            "name": "alpha.txt",
            "file_path": str(tmp_path / "alpha.txt"),
            "file_type": "txt",
            "size_bytes": 5,
        },
        [{"id": "alpha-chunk", "text": "Alpha is described here.", "page": None}],
    )
    database.add_document(
        {
            "id": "beta-doc",
            "name": "beta.txt",
            "file_path": str(tmp_path / "beta.txt"),
            "file_type": "txt",
            "size_bytes": 4,
        },
        [{"id": "beta-chunk", "text": "Beta is described here.", "page": None}],
    )
    rag = RAGService(database, tmp_path / "faiss.index", KeywordEmbeddings())

    retrieved = rag.retrieve("alpha", ["alpha-doc"])
    assert [doc.metadata["source"] for doc in retrieved] == ["alpha.txt"]
    result = rag.answer(FakeProvider(), "alpha?", ["alpha-doc"], documents=retrieved)

    assert result.answer.startswith("Alpha is described")
    assert result.metrics["total_tokens"] > 0
    assert database.usage_summary()["requests"] == 1
    assert (tmp_path / "faiss.index").exists()
