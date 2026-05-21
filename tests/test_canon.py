"""Tests for argument canonicalization."""

import pytest
from shack_semantic_cache.canon import canonicalize_args


def test_sorts_object_keys():
    a = {"z": 1, "a": 2, "m": 3}
    b = {"a": 2, "m": 3, "z": 1}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_normalizes_dotslash_path():
    a = {"path": "./src/main.rs"}
    b = {"path": "src/main.rs"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_normalizes_double_slash():
    a = {"file": "src//lib.rs"}
    b = {"file": "src/lib.rs"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_collapses_whitespace():
    a = {"query": "  hello   world  "}
    b = {"query": "hello world"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_does_not_normalize_urls():
    a = {"url": "https://example.com/api/v1"}
    canon = canonicalize_args(a)
    assert "https://example.com/api/v1" in canon


def test_nested_objects_sorted():
    a = {"outer": {"z": 1, "a": 2}, "b": True}
    b = {"b": True, "outer": {"a": 2, "z": 1}}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_arrays_preserved():
    # Arrays with the same elements in the same order must be equal.
    a = {"items": [3, 1, 2]}
    b = {"items": [3, 1, 2]}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_arrays_order_matters():
    # Array order is significant — different orders must not collide.
    a = {"items": [1, 2, 3]}
    b = {"items": [3, 2, 1]}
    assert canonicalize_args(a) != canonicalize_args(b)


def test_parent_dir_resolution():
    # ./foo/../bar should normalize to bar
    a = {"p": "./foo/../bar"}
    b = {"p": "bar"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_http_url_not_path_normalized():
    # http:// URLs must be preserved verbatim.
    val = {"endpoint": "http://localhost:8080/api"}
    canon = canonicalize_args(val)
    assert "http://localhost:8080/api" in canon


def test_triple_leading_slash_collapsed():
    # Multiple consecutive slashes in a path are collapsed.
    a = {"path": "a///b"}
    b = {"path": "a/b"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_whitespace_only_string_becomes_empty():
    a = {"q": "   "}
    b = {"q": ""}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_non_string_scalars_unchanged():
    # Numbers, booleans, and None must survive canonicalization.
    val = {"n": 42, "b": False, "x": None}
    canon = canonicalize_args(val)
    assert "42" in canon
    assert "false" in canon
    assert "null" in canon


def test_deeply_nested_keys_sorted():
    a = {"a": {"b": {"z": 1, "a": 2}}}
    b = {"a": {"b": {"a": 2, "z": 1}}}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_absolute_path_preserved():
    a = {"file": "/etc/hosts"}
    b = {"file": "/etc/hosts"}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_empty_object():
    assert canonicalize_args({}) == "{}"


def test_non_path_string_not_altered():
    # A plain word without slashes must not be modified.
    val = {"key": "hello"}
    assert "hello" in canonicalize_args(val)
