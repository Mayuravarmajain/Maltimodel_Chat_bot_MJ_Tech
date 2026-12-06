from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    ordinal INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    text TEXT NOT NULL,
                    page INTEGER,
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    response_ms REAL NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )

    def add_document(
        self,
        document: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO documents(id, name, file_path, file_type, size_bytes)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    document["id"],
                    document["name"],
                    document["file_path"],
                    document["file_type"],
                    document["size_bytes"],
                ),
            )
            connection.executemany(
                """INSERT INTO chunks(id, document_id, text, page, source)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (
                        chunk["id"],
                        document["id"],
                        chunk["text"],
                        chunk.get("page"),
                        document["name"],
                    )
                    for chunk in chunks
                ],
            )

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT d.*, COUNT(c.id) AS chunk_count
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.created_at DESC"""
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_document(self, document_id: str) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT file_path FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                return None
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return str(row["file_path"])

    def list_chunks(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT ordinal, id, document_id, text, page, source
                   FROM chunks ORDER BY ordinal"""
            ).fetchall()
        return [dict(row) for row in rows]

    def create_conversation(self, conversation_id: str, title: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO conversations(id, title) VALUES (?, ?)",
                (conversation_id, title[:120]),
            )

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE conversations SET title = ? WHERE id = ?",
                (title[:120], conversation_id),
            )

    def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT c.id, c.title, c.created_at,
                          COALESCE(MAX(m.created_at), c.created_at) AS last_activity,
                          COUNT(m.id) AS message_count,
                          COALESCE(
                              (SELECT substr(latest.content, 1, 200)
                               FROM messages latest
                               WHERE latest.conversation_id = c.id
                               ORDER BY latest.id DESC LIMIT 1),
                              ''
                          ) AS preview
                   FROM conversations c
                   LEFT JOIN messages m ON m.conversation_id = c.id
                   GROUP BY c.id
                   ORDER BY last_activity DESC, c.rowid DESC
                   LIMIT ?""",
                (max(1, min(limit, 1000)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(self, conversation_id: str, role: str, content: str) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO messages(conversation_id, role, content)
                   VALUES (?, ?, ?)""",
                (conversation_id, role, content),
            )

    def list_activity(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT created_at, conversation_id, conversation_title,
                          activity_type, details
                   FROM (
                       SELECT m.created_at, c.id AS conversation_id,
                              c.title AS conversation_title,
                              CASE m.role
                                  WHEN 'user' THEN 'Question'
                                  ELSE 'Assistant response'
                              END AS activity_type,
                              m.content AS details
                       FROM messages m
                       JOIN conversations c ON c.id = m.conversation_id
                       UNION ALL
                       SELECT u.created_at, u.conversation_id,
                              COALESCE(c.title, 'Unlinked request') AS conversation_title,
                              'Model request' AS activity_type,
                              u.provider || ' · ' || u.model || ' · ' ||
                              CAST(u.total_tokens AS TEXT) || ' tokens' AS details
                       FROM usage u
                       LEFT JOIN conversations c ON c.id = u.conversation_id
                   )
                   ORDER BY created_at DESC, activity_type
                   LIMIT ?""",
                (max(1, min(limit, 5000)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT role, content, created_at FROM messages
                   WHERE conversation_id = ? ORDER BY id""",
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_usage(self, metric: dict[str, Any]) -> None:
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO usage(
                    conversation_id, provider, model, input_tokens, output_tokens,
                    total_tokens, response_ms, estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    metric.get("conversation_id"),
                    metric["provider"],
                    metric["model"],
                    metric["input_tokens"],
                    metric["output_tokens"],
                    metric["total_tokens"],
                    metric["response_ms"],
                    metric["estimated_cost_usd"],
                ),
            )

    def list_usage(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM usage ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 5000)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def usage_summary(self) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) AS requests,
                          COALESCE(SUM(input_tokens), 0) AS input_tokens,
                          COALESCE(SUM(output_tokens), 0) AS output_tokens,
                          COALESCE(SUM(total_tokens), 0) AS total_tokens,
                          COALESCE(AVG(response_ms), 0) AS avg_response_ms,
                          COALESCE(SUM(estimated_cost_usd), 0) AS estimated_cost_usd
                   FROM usage"""
            ).fetchone()
        return dict(row)

    def usage_by_provider(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT provider, COUNT(*) AS requests,
                          SUM(total_tokens) AS total_tokens,
                          SUM(estimated_cost_usd) AS estimated_cost_usd
                   FROM usage GROUP BY provider ORDER BY requests DESC"""
            ).fetchall()
        return [dict(row) for row in rows]
