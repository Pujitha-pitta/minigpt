"""Saves chats and messages in a local SQLite database, so history survives restarts."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "chats.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    created_at  REAL    NOT NULL,
    updated_at  REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role        TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT    NOT NULL,
    model       TEXT,
    stats       TEXT,              -- JSON, e.g. {"tokens": 85, "seconds": 2.1}
    created_at  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    name        TEXT    NOT NULL,
    pages       INTEGER NOT NULL,
    created_at  REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INTEGER NOT NULL,
    text        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id, id);
"""


class ChatStore:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = str(path)
        with self._db() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------- chats ----------
    def create_chat(self, title: str) -> int:
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO chats (title, created_at, updated_at) VALUES (?, ?, ?)", (title, now, now)
            )
            return cur.lastrowid

    def get_chat(self, chat_id: int) -> dict | None:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return dict(row) if row else None

    def list_chats(self) -> list[dict]:
        """Most recently used first."""
        with self._db() as conn:
            rows = conn.execute("SELECT * FROM chats ORDER BY updated_at DESC, id DESC").fetchall()
        return [dict(r) for r in rows]

    def rename_chat(self, chat_id: int, title: str) -> None:
        with self._db() as conn:
            conn.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))

    def delete_chat(self, chat_id: int) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    # ---------- messages ----------
    def add_message(self, chat_id: int, role: str, content: str,
                    model: str | None = None, stats: dict | None = None) -> int:
        now = time.time()
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO messages (chat_id, role, content, model, stats, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, role, content, model, json.dumps(stats) if stats else None, now),
            )
            # Always strictly newest, even if the clock hasn't ticked since the last change (Windows' clock is coarse).
            conn.execute("UPDATE chats SET updated_at = MAX(?, (SELECT MAX(updated_at) FROM chats) + 1e-6) "
                         "WHERE id = ?", (now, chat_id))
            return cur.lastrowid

    def get_messages(self, chat_id: int) -> list[dict]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT id, role, content, model, stats, created_at FROM messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        messages = []
        for r in rows:
            m = dict(r)
            m["stats"] = json.loads(m["stats"]) if m["stats"] else None
            messages.append(m)
        return messages

    def delete_message(self, message_id: int) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    # ---------- documents (chat with files) ----------
    def add_document(self, chat_id: int, name: str, pages: int, chunks: list[dict]) -> int:
        """Save a file's chunks ([{"page", "text"}, ...]) and attach it to a chat."""
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO documents (chat_id, name, pages, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, name, pages, time.time()),
            )
            conn.executemany(
                "INSERT INTO chunks (document_id, page, text) VALUES (?, ?, ?)",
                [(cur.lastrowid, c["page"], c["text"]) for c in chunks],
            )
            return cur.lastrowid

    def list_documents(self, chat_id: int) -> list[dict]:
        with self._db() as conn:
            rows = conn.execute(
                """SELECT d.id, d.name, d.pages, COUNT(c.id) AS chunks FROM documents d
                   LEFT JOIN chunks c ON c.document_id = d.id
                   WHERE d.chat_id = ? GROUP BY d.id ORDER BY d.id""",
                (chat_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_chunks(self, chat_id: int) -> list[dict]:
        """Every chunk of every file in a chat: [{"name", "page", "text"}, ...]."""
        with self._db() as conn:
            rows = conn.execute(
                """SELECT d.name, c.page, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
                   WHERE d.chat_id = ? ORDER BY d.id, c.id""",
                (chat_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, document_id: int) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
