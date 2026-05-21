"""Tests for cache put/lookup, TTL expiry, and stats counters."""

import json
import sqlite3
import time

import pytest

from shack_semantic_cache.canon import canonicalize_args
from shack_semantic_cache.db import (
    db_clear,
    db_count_active,
    db_lookup_exact,
    db_put,
    init_db,
    unix_now,
)
from shack_semantic_cache.similarity import cosine_similarity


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


def test_overwrite_updates_entry():
    conn = make_db()
    args = {"x": 1}
    put(conn, "tool", args, "first")
    put(conn, "tool", args, "second")
    assert lookup(conn, "tool", args) == "second"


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
