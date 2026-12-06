from docqa.database.store import Database


def test_document_chat_and_usage_persist(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    database.add_document(
        {
            "id": "doc-1",
            "name": "report.txt",
            "file_path": str(tmp_path / "report.txt"),
            "file_type": "txt",
            "size_bytes": 4,
        },
        [{"id": "chunk-1", "text": "test", "page": None}],
    )
    assert database.list_documents()[0]["chunk_count"] == 1
    assert database.list_chunks()[0]["text"] == "test"

    database.create_conversation("conversation-1", "test")
    database.add_message("conversation-1", "user", "question")
    database.add_message("conversation-1", "assistant", "answer")
    database.rename_conversation("conversation-1", "Resume review")
    assert database.list_messages("conversation-1")[0]["content"] == "question"

    database.record_usage(
        {
            "conversation_id": "conversation-1",
            "provider": "Groq",
            "model": "openai/gpt-oss-20b",
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "response_ms": 100,
            "estimated_cost_usd": 0,
        }
    )
    assert database.usage_summary()["total_tokens"] == 15
    conversation = database.list_conversations()[0]
    assert conversation["title"] == "Resume review"
    assert conversation["message_count"] == 2
    assert conversation["preview"] == "answer"
    activity = database.list_activity()
    assert {item["activity_type"] for item in activity} == {
        "Question",
        "Assistant response",
        "Model request",
    }
    database.delete_document("doc-1")
    assert database.list_chunks() == []
