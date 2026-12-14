"""Sauvegarde des conversations dans SQLite (bonus)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    model         TEXT,
    system_prompt TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    tokens          INTEGER,
    duration_ms     INTEGER,
    created_at      TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def _connect(db_path: Path | str | None = None):
    conn = sqlite3.connect(str(db_path or config.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)


def save_conversation(conv_id, title, model, system_prompt, messages, db_path=None) -> int:
    """Crée ou met à jour une conversation et remplace ses messages. Retourne son id."""
    init_db(db_path)
    now = _now()
    with _connect(db_path) as conn:
        exists = conv_id is not None and conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        if exists:
            conn.execute(
                "UPDATE conversations SET title=?, model=?, system_prompt=?, updated_at=? WHERE id=?",
                (title, model, system_prompt, now, conv_id),
            )
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        else:
            cur = conn.execute(
                "INSERT INTO conversations (title, model, system_prompt, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (title, model, system_prompt, now, now),
            )
            conv_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO messages (conversation_id, role, content, tokens, duration_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    conv_id,
                    m["role"],
                    m["content"],
                    (m.get("stats") or {}).get("tokens"),
                    (m.get("stats") or {}).get("duration_ms"),
                    now,
                )
                for m in messages
            ],
        )
    return int(conv_id)


def list_conversations(db_path=None) -> list[dict]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, model, updated_at FROM conversations ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def load_conversation(conv_id: int, db_path=None) -> dict | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conv = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if conv is None:
            return None
        rows = conn.execute(
            "SELECT role, content, tokens, duration_ms FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conv_id,),
        ).fetchall()
    messages = []
    for r in rows:
        msg = {"role": r["role"], "content": r["content"]}
        if r["tokens"] is not None:
            duration = r["duration_ms"] or 0
            msg["stats"] = {
                "tokens": r["tokens"],
                "duration_ms": duration,
                "tokens_per_s": round(r["tokens"] / (duration / 1000), 1) if duration else 0.0,
            }
        messages.append(msg)
    result = dict(conv)
    result["messages"] = messages
    return result


def delete_conversation(conv_id: int, db_path=None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))


def get_stats(db_path=None) -> dict:
    """Statistiques globales d'utilisation."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        row = conn.execute(
            "SELECT "
            " SUM(CASE WHEN role='user' THEN 1 ELSE 0 END) AS questions,"
            " SUM(CASE WHEN role='assistant' THEN 1 ELSE 0 END) AS answers,"
            " COALESCE(SUM(tokens), 0) AS tokens,"
            " COALESCE(SUM(duration_ms), 0) AS duration_ms "
            "FROM messages"
        ).fetchone()
        top = conn.execute(
            "SELECT model, COUNT(*) AS n FROM conversations WHERE model IS NOT NULL "
            "GROUP BY model ORDER BY n DESC LIMIT 1"
        ).fetchone()
    duration_s = (row["duration_ms"] or 0) / 1000
    return {
        "conversations": conv_count,
        "questions": row["questions"] or 0,
        "answers": row["answers"] or 0,
        "tokens": row["tokens"] or 0,
        "avg_tokens_per_s": round(row["tokens"] / duration_s, 1) if duration_s else 0.0,
        "top_model": top["model"] if top else None,
    }
