"""Small SQLite database that saves the chat history, so it survives restarts."""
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
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tools TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_message(role, content, tools=None):
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (role, content, tools) VALUES (?, ?, ?)",
            (role, content, json.dumps(tools or [])),
        )


def load_messages():
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, tools FROM messages ORDER BY id"
        ).fetchall()
    return [
        {"role": role, "content": content, "tools": json.loads(tools or "[]")}
        for role, content, tools in rows
    ]


def clear_messages():
    with _connect() as conn:
        conn.execute("DELETE FROM messages")