"""Tests for cache put/lookup, TTL expiry, stats counters, and similarity helpers."""

import json
import sqlite3
import time

import pytest

from shack_semantic_cache.canon import canonicalize_args
from shack_semantic_cache.db import (
    db_all_with_embeddings,
    db_clear,
    db_count_active,
    db_lookup_exact,
    db_put,
    init_db,
    unix_now,
)
from shack_semantic_cache.similarity import cosine_similarity, find_similarity_match


def make_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    init_db(conn)
    return conn


def put(conn, tool, args, result):
    key = canonicalize_args(args)
    db_put(conn, tool, key, json.dumps(result), None, None)


def lookup(conn, tool, args):
    key = canonicalize_args(args)
    raw = db_lookup_exact(conn, tool, key)
    return json.loads(raw) if raw is not None else None


# --- put then lookup ---

def test_put_then_lookup_hits():
    conn = make_db()
    args = {"file": "src/main.rs", "recursive": False}
    result = {"lines": 42}
    put(conn, "read_file", args, result)
    assert lookup(conn, "read_file", args) == result


def test_path_variants_collide():
    conn = make_db()
    put(conn, "read_file", {"path": "./src/main.rs"}, {"ok": True})
    assert lookup(conn, "read_file", {"path": "src/main.rs"}) is not None


def test_key_order_does_not_matter():
    conn = make_db()
    put(conn, "tool", {"z": 9, "a": 1}, "stored")
    assert lookup(conn, "tool", {"a": 1, "z": 9}) is not None


def test_lookup_miss_returns_none():
    conn = make_db()
    assert lookup(conn, "nonexistent_tool", {"x": 1}) is None


def test_different_tools_do_not_collide():
    conn = make_db()
    args = {"id": 1}
    put(conn, "tool_a", args, "result_a")
    put(conn, "tool_b", args, "result_b")
    assert lookup(conn, "tool_a", args) == "result_a"
    assert lookup(conn, "tool_b", args) == "result_b"


def test_ttl_expiry_causes_miss():
    conn = make_db()
    key = canonicalize_args({"k": "v"})
    # Insert with an expiry timestamp in the past.
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, expires_at, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        ("t", key, '"x"', unix_now() - 10, unix_now() - 20),
    )
    conn.commit()
    assert lookup(conn, "t", {"k": "v"}) is None


def test_ttl_not_yet_expired_returns_result():
    conn = make_db()
    key = canonicalize_args({"k": "future"})
    # Expiry is 1 hour from now — entry must still be live.
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, expires_at, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        ("t", key, '"live"', unix_now() + 3600, unix_now()),
    )
    conn.commit()
    assert lookup(conn, "t", {"k": "future"}) == "live"


def test_ttl_null_never_expires():
    conn = make_db()
    key = canonicalize_args({"k": "permanent"})
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, expires_at, created_at)"
        " VALUES (?, ?, ?, NULL, ?)",
        ("t", key, '"perm"', unix_now()),
    )
    conn.commit()
    assert lookup(conn, "t", {"k": "permanent"}) == "perm"


def test_overwrite_updates_entry():
    conn = make_db()
    args = {"x": 1}
    put(conn, "tool", args, "first")
    put(conn, "tool", args, "second")
    assert lookup(conn, "tool", args) == "second"


def test_lookup_empty_db_returns_none():
    conn = make_db()
    assert db_lookup_exact(conn, "t", "somekey") is None


# --- db_count_active ---

def test_count_active_only_counts_live_entries():
    conn = make_db()
    put(conn, "tool", {"x": 1}, "live")
    key = canonicalize_args({"x": 2})
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, expires_at, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        ("tool", key, '"expired"', unix_now() - 1, unix_now() - 10),
    )
    conn.commit()
    assert db_count_active(conn) == 1


# --- cache_clear ---

def test_clear_all():
    conn = make_db()
    put(conn, "tool_a", {"x": 1}, "r")
    put(conn, "tool_b", {"x": 2}, "r")
    deleted = db_clear(conn, None)
    assert deleted == 2
    assert db_count_active(conn) == 0


def test_clear_by_tool():
    conn = make_db()
    put(conn, "tool_a", {"x": 1}, "r")
    put(conn, "tool_b", {"x": 2}, "r")
    deleted = db_clear(conn, "tool_a")
    assert deleted == 1
    assert lookup(conn, "tool_b", {"x": 2}) is not None


def test_clear_empty_returns_zero():
    conn = make_db()
    assert db_clear(conn, None) == 0


def test_clear_nonexistent_tool_returns_zero():
    conn = make_db()
    put(conn, "tool_a", {"x": 1}, "r")
    assert db_clear(conn, "other_tool") == 0
    assert db_count_active(conn) == 1


# --- db_all_with_embeddings ---

def test_all_with_embeddings_returns_only_rows_with_embeddings():
    conn = make_db()
    key1 = canonicalize_args({"a": 1})
    key2 = canonicalize_args({"b": 2})
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, embedding, expires_at, created_at)"
        " VALUES (?, ?, ?, ?, NULL, ?)",
        ("t", key1, '"r1"', json.dumps([1.0, 0.0]), unix_now()),
    )
    conn.execute(
        "INSERT INTO cache_entries (tool_name, canon_key, result, embedding, expires_at, created_at)"
        " VALUES (?, ?, ?, NULL, NULL, ?)",
        ("t", key2, '"r2"', unix_now()),
    )
    conn.commit()
    rows = db_all_with_embeddings(conn, "t")
    assert len(rows) == 1
    assert rows[0][0] == '"r1"'


# --- cosine similarity ---

def test_cosine_identical():
    a = [1.0, 2.0, 3.0]
    assert abs(cosine_similarity(a, a) - 1.0) < 1e-6


def test_cosine_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(cosine_similarity(a, b)) < 1e-6


def test_cosine_zero_vector():
    a = [0.0, 0.0]
    b = [1.0, 2.0]
    assert cosine_similarity(a, b) == 0.0


def test_cosine_length_mismatch():
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_cosine_empty_vectors():
    assert cosine_similarity([], []) == 0.0


def test_cosine_antiparallel():
    a = [1.0, 0.0]
    b = [-1.0, 0.0]
    assert abs(cosine_similarity(a, b) + 1.0) < 1e-6


# --- find_similarity_match ---

def test_find_similarity_match_hits_above_threshold():
    rows = [
        ('"result"', json.dumps([1.0, 0.0])),
    ]
    query = [1.0, 0.0]
    assert find_similarity_match(rows, query, 0.95) == '"result"'


def test_find_similarity_match_misses_below_threshold():
    rows = [
        ('"result"', json.dumps([1.0, 0.0])),
    ]
    query = [0.0, 1.0]  # orthogonal
    assert find_similarity_match(rows, query, 0.95) is None


def test_find_similarity_match_selects_best():
    rows = [
        ('"worse"', json.dumps([1.0, 0.5, 0.0])),
        ('"better"', json.dumps([1.0, 0.9, 0.0])),
    ]
    query = [1.0, 0.9, 0.0]
    assert find_similarity_match(rows, query, 0.0) == '"better"'


def test_find_similarity_match_skips_invalid_embedding():
    rows = [
        ('"ok"', json.dumps([1.0, 0.0])),
        ('"bad"', "not-valid-json"),
    ]
    query = [1.0, 0.0]
    assert find_similarity_match(rows, query, 0.95) == '"ok"'


def test_find_similarity_match_empty_rows_returns_none():
    assert find_similarity_match([], [1.0, 0.0], 0.5) is None
