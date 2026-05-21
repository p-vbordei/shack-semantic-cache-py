"""SQLite persistence layer for the semantic cache.

All writes are committed immediately so that a clean shutdown cannot lose data.
The schema uses an ``ON CONFLICT ... DO UPDATE`` upsert so re-caching the same
``(tool_name, canon_key)`` pair simply refreshes the stored value and TTL.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional


def unix_now() -> int:
    """Return the current Unix timestamp as a whole-second integer."""
    return int(time.time())


def init_db(conn: sqlite3.Connection) -> None:
    """Create tables and indexes required by the cache, if they do not exist.

    Safe to call on an already-initialized database — all statements are
    ``CREATE ... IF NOT EXISTS``.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS cache_entries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            tool_name   TEXT NOT NULL,
            canon_key   TEXT NOT NULL,
            result      TEXT NOT NULL,
            embedding   TEXT,
            expires_at  INTEGER,
            created_at  INTEGER NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_tool_key
            ON cache_entries(tool_name, canon_key);
        CREATE TABLE IF NOT EXISTS stats (
            key   TEXT PRIMARY KEY,
            value INTEGER NOT NULL DEFAULT 0
        );
        INSERT OR IGNORE INTO stats(key, value) VALUES ('hits', 0);
        INSERT OR IGNORE INTO stats(key, value) VALUES ('misses', 0);
    """)
    conn.commit()


def db_put(
    conn: sqlite3.Connection,
    tool_name: str,
    canon_key: str,
    result_str: str,
    embedding_str: Optional[str],
    expires_at: Optional[int],
) -> None:
    """Insert or replace a cache entry.

    If a row already exists for ``(tool_name, canon_key)`` it is updated
    in-place so the unique index is never violated.

    Args:
        conn: Open SQLite connection.
        tool_name: Logical name of the cached tool.
        canon_key: Canonical JSON key produced by :func:`canonicalize_args`.
        result_str: JSON-serialized tool result.
        embedding_str: JSON-serialized float vector, or ``None``.
        expires_at: Unix timestamp after which the entry is invisible, or ``None`` for no expiry.
    """
    now = unix_now()
    conn.execute(
        """
        INSERT INTO cache_entries
            (tool_name, canon_key, result, embedding, expires_at, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(tool_name, canon_key) DO UPDATE SET
            result     = excluded.result,
            embedding  = excluded.embedding,
            expires_at = excluded.expires_at,
            created_at = excluded.created_at
        """,
        (tool_name, canon_key, result_str, embedding_str, expires_at, now),
    )
    conn.commit()


def db_lookup_exact(
    conn: sqlite3.Connection,
    tool_name: str,
    canon_key: str,
) -> Optional[str]:
    """Return the raw result string for an exact key match, or ``None`` on miss or expiry.

    The query excludes any entry whose ``expires_at`` is in the past.
    """
    now = unix_now()
    row = conn.execute(
        """
        SELECT result FROM cache_entries
        WHERE tool_name = ? AND canon_key = ?
          AND (expires_at IS NULL OR expires_at > ?)
        LIMIT 1
        """,
        (tool_name, canon_key, now),
    ).fetchone()
    return row[0] if row else None


def db_count_active(conn: sqlite3.Connection) -> int:
    """Return the number of non-expired entries across all tools."""
    row = conn.execute(
        "SELECT COUNT(*) FROM cache_entries WHERE expires_at IS NULL OR expires_at > ?",
        (unix_now(),),
    ).fetchone()
    return row[0] if row else 0


def db_clear(conn: sqlite3.Connection, tool_name: Optional[str]) -> int:
    """Delete cache entries and return the number of rows removed.

    Args:
        conn: Open SQLite connection.
        tool_name: If given, delete only entries for this tool; otherwise delete all.

    Returns:
        Number of rows deleted.
    """
    if tool_name:
        cur = conn.execute(
            "DELETE FROM cache_entries WHERE tool_name = ?", (tool_name,)
        )
    else:
        cur = conn.execute("DELETE FROM cache_entries")
    conn.commit()
    return cur.rowcount


def db_all_with_embeddings(
    conn: sqlite3.Connection,
    tool_name: str,
) -> list[tuple[str, str]]:
    """Return ``(result_str, embedding_json)`` for non-expired entries that have an embedding.

    Used by the similarity-lookup path to load candidates for cosine scoring.
    """
    now = unix_now()
    rows = conn.execute(
        """
        SELECT result, embedding FROM cache_entries
        WHERE tool_name = ? AND embedding IS NOT NULL
          AND (expires_at IS NULL OR expires_at > ?)
        """,
        (tool_name, now),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]
