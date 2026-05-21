"""
Argument canonicalization for the semantic cache.

Rules applied so semantically-equivalent inputs always collide on the same key:

1. Object keys are sorted recursively so ``{"b":1,"a":2}`` and ``{"a":2,"b":1}``
   produce the same string.
2. String values that look like filesystem paths are lexically normalized:
   leading ``./`` is removed, consecutive slashes are collapsed, and ``..``
   components are resolved without touching the filesystem.
3. Whitespace in string values is collapsed to single spaces and trimmed.
4. URL strings (containing ``://``) are never path-normalized.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any


def canonicalize_args(args: Any) -> str:
    """Return a stable, normalized JSON string suitable for use as a cache key.

    The output is deterministic regardless of dict key insertion order or
    minor path/whitespace variations in string values.

    Args:
        args: Any JSON-serializable value (dict, list, str, int, float, bool, None).

    Returns:
        A compact JSON string with no unnecessary whitespace.
    """
    return json.dumps(_normalize(args), sort_keys=False, separators=(",", ":"))


def _normalize(v: Any) -> Any:
    """Recursively normalize a JSON value for stable serialization."""
    if isinstance(v, dict):
        # Sort keys for deterministic ordering, then normalize each value.
        return {k: _normalize(v[k]) for k in sorted(v)}
    if isinstance(v, list):
        return [_normalize(item) for item in v]
    if isinstance(v, str):
        return _normalize_string(v)
    return v


def _normalize_string(s: str) -> str:
    """Trim, collapse whitespace, and optionally normalize path syntax."""
    trimmed = s.strip()
    # Collapse internal whitespace to a single space.
    collapsed = " ".join(trimmed.split())
    if _looks_like_path(collapsed):
        return _normalize_path(collapsed)
    return collapsed


def _looks_like_path(s: str) -> bool:
    """Return True if *s* looks like a filesystem path rather than a URL or plain string."""
    has_slash = s.startswith("/") or s.startswith("./") or s.startswith("../") or "/" in s
    is_url = "://" in s
    return has_slash and not is_url


def _normalize_path(s: str) -> str:
    """Lexically normalize a path without touching the filesystem.

    Resolves ``.`` and ``..`` components and collapses consecutive slashes.
    The result is a forward-slash path that is absolute iff the input was absolute.
    """
    parts: list[str] = []
    is_absolute = s.startswith("/")

    for segment in re.split(r"/+", s):
        if segment == "" or segment == ".":
            continue
        if segment == "..":
            if parts:
                parts.pop()
            else:
                parts.append("..")
        else:
            parts.append(segment)

    result = "/".join(parts)
    if is_absolute:
        result = "/" + result
    return result
