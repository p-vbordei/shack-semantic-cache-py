"""Cosine-similarity helpers and optional embedding fetching."""

from __future__ import annotations

import json
import math
import sys
import urllib.error
import urllib.request
from typing import Optional


def cosine_similarity(a: list[float], b: list[float]) -> float:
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

    Returns None on any error so callers degrade gracefully.
    Supports both Ollama-style (prompt) and OpenAI-style (input) payloads.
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
    """Find the best similarity match among (result, embedding_json) pairs."""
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
