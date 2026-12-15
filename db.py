"""Small SQLite database that saves chat history, one private chat per visitor."""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path("study_companion.db")


def _connect():
    return sqlite3.connect(DB_PATH)


def init_db():
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tools TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages (session_id)"
        )


def save_message(session_id, role, content, tools=None):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, tools) VALUES (?, ?, ?, ?)",
            (session_id, role, content, json.dumps(tools or [])),
        )


def load_messages(session_id):
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, tools FROM chat_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [
        {"role": role, "content": content, "tools": json.loads(tools or "[]")}
        for role, content, tools in rows
    ]


def clear_messages(session_id):
    with _connect() as conn:
        conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))