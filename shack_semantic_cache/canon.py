"""
Argument canonicalization for the semantic cache.

Rules applied so semantically-equivalent inputs always collide:
1. Object keys are sorted recursively.
2. String values that look like relative filesystem paths are normalized
   (leading ./ stripped, multiple slashes collapsed, trailing slash removed).
3. Whitespace in string values is collapsed to single spaces and trimmed.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Any


def canonicalize_args(args: Any) -> str:
    """Return a stable JSON string key from any JSON-serializable argument value."""
    return json.dumps(_normalize(args), sort_keys=False, separators=(",", ":"))


def _normalize(v: Any) -> Any:
    if isinstance(v, dict):
        # Sort keys for deterministic ordering, then normalize each value.
        return {k: _normalize(v[k]) for k in sorted(v)}
    if isinstance(v, list):
        return [_normalize(item) for item in v]
    if isinstance(v, str):
        return _normalize_string(v)
    return v


def _normalize_string(s: str) -> str:
    trimmed = s.strip()
    # Collapse internal whitespace to a single space.
    collapsed = " ".join(trimmed.split())
    if _looks_like_path(collapsed):
        return _normalize_path(collapsed)
    return collapsed


def _looks_like_path(s: str) -> bool:
    # Has a slash but is not a URL.
    has_slash = s.startswith("/") or s.startswith("./") or s.startswith("../") or "/" in s
    is_url = "://" in s
    return has_slash and not is_url


def _normalize_path(s: str) -> str:
    """Lexically normalize a path without touching the filesystem."""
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
