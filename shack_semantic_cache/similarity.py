"""Cosine-similarity helpers and optional embedding fetching.

The embedding path is entirely optional.  When no ``--embed-url`` is configured
the server falls back to exact key matching only, and none of the code in this
module is called.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.error
import urllib.request
from typing import Optional


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute the cosine similarity between two vectors.

    Returns ``0.0`` for mismatched lengths, empty inputs, or zero-norm vectors
    so that callers never receive a ``NaN`` or division-by-zero exception.

    Args:
        a: First float vector.
        b: Second float vector (must have the same length as *a*).

    Returns:
        A value in [-1.0, 1.0], or 0.0 on degenerate input.
    """
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def fetch_embedding(api_url: str, model: str, text: str) -> Optional[list[float]]:
    """Call an external HTTP endpoint to get a float embedding vector.

    Supports both Ollama-style (``{"prompt": ...}``) and OpenAI-style
    (``{"input": ...}``) request payloads, selected by inspecting *api_url*.

    Returns ``None`` on any network or parsing error so callers degrade
    gracefully without raising.

    Args:
        api_url: Full URL of the embeddings endpoint.
        model: Model name to include in the request body.
        text: The text to embed.

    Returns:
        A non-empty list of floats on success, or ``None`` on failure.
    """
    if "openai.com" in api_url or "/v1/" in api_url:
        payload = {"model": model, "input": text}
    else:
        payload = {"model": model, "prompt": text}

    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            val = json.loads(resp.read())
    except Exception as exc:
        print(f"[shack-semantic-cache] embedding fetch failed: {exc}", file=sys.stderr)
        return None

    # Ollama response: { "embedding": [...] }
    if isinstance(val.get("embedding"), list):
        vec = [float(x) for x in val["embedding"]]
        if vec:
            return vec

    # OpenAI response: { "data": [{ "embedding": [...] }] }
    data = val.get("data")
    if isinstance(data, list) and data:
        inner = data[0].get("embedding")
        if isinstance(inner, list):
            vec = [float(x) for x in inner]
            if vec:
                return vec

    return None


def find_similarity_match(
    rows: list[tuple[str, str]],
    query_emb: list[float],
    threshold: float,
) -> Optional[str]:
    """Find the highest-scoring similarity match among candidate cache rows.

    Iterates over ``(result_str, embedding_json)`` pairs, parses each stored
    embedding, and returns the result string whose embedding has the highest
    cosine similarity to *query_emb* — provided that similarity meets or
    exceeds *threshold*.

    Rows with unparseable embeddings are silently skipped.

    Args:
        rows: Sequence of ``(result_str, embedding_json)`` tuples from the DB.
        query_emb: The embedding of the lookup query.
        threshold: Minimum cosine similarity required for a match.

    Returns:
        The best-matching result string, or ``None`` if no candidate clears
        the threshold.
    """
    best_sim = -1.0
    best_result: Optional[str] = None

    for result_str, emb_str in rows:
        try:
            cached_emb: list[float] = json.loads(emb_str)
        except (json.JSONDecodeError, TypeError):
            continue
        sim = cosine_similarity(query_emb, cached_emb)
        if sim >= threshold and sim > best_sim:
            best_sim = sim
            best_result = result_str

    return best_result
