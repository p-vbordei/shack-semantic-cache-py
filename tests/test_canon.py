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
    a = {"items": [3, 1, 2]}
    b = {"items": [3, 1, 2]}
    assert canonicalize_args(a) == canonicalize_args(b)


def test_parent_dir_resolution():
    # ./foo/../bar should normalize to bar
    a = {"p": "./foo/../bar"}
    b = {"p": "bar"}
    assert canonicalize_args(a) == canonicalize_args(b)
