"""Entry point for shack-semantic-cache MCP server."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from typing import Any, Optional

from .canon import canonicalize_args
from .db import db_clear, db_count_active, db_lookup_exact, db_put, init_db, unix_now
from .similarity import fetch_embedding, find_similarity_match

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "shack-semantic-cache"
SERVER_VERSION = "0.1.0"

TOOLS = [
    {
        "name": "cache_put",
        "description": "Store a tool result in the cache. Arguments are canonicalized before storage.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "Name of the tool whose result is being cached."},
                "arguments": {"type": "object", "description": "Arguments passed to the tool."},
                "result": {"description": "The result value to store (any JSON type)."},
                "ttl_secs": {"type": "integer", "description": "Optional time-to-live in seconds. Absent means no expiry."},
            },
            "required": ["tool_name", "arguments", "result"],
        },
    },
    {
        "name": "cache_lookup",
        "description": "Look up a cached result by tool name and arguments. Reports hit or miss.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string"},
                "arguments": {"type": "object"},
            },
            "required": ["tool_name", "arguments"],
        },
    },
    {
        "name": "cache_stats",
        "description": "Return cache statistics: total entries, hits, misses.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "cache_clear",
        "description": "Delete all cache entries, optionally filtered by tool name.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "If given, delete only entries for this tool."},
            },
            "required": [],
        },
    },
]


class CacheServer:
    def __init__(self, db_path: str, embed_url: Optional[str], embed_model: str, embed_threshold: float) -> None:
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        init_db(self.conn)
        self.embed_url = embed_url
        self.embed_model = embed_model
        self.embed_threshold = embed_threshold
        self.hits = 0
        self.misses = 0
        print(f"[shack-semantic-cache] started, database: {db_path}", file=sys.stderr)
        if embed_url:
            print(f"[shack-semantic-cache] embedding similarity enabled: model={embed_model}", file=sys.stderr)

    def handle(self, req: dict[str, Any]) -> Optional[dict[str, Any]]:
        req_id = req.get("id")
        method = req.get("method")

        if not method:
            return _error(req_id, -32600, "Invalid Request: missing method")

        if method == "initialize":
            return _ok(req_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })

        if method == "notifications/initialized":
            return None

        if method == "tools/list":
            return _ok(req_id, {"tools": TOOLS})

        if method == "tools/call":
            params = req.get("params") or {}
            name = params.get("name")
            if not name:
                return _error(req_id, -32602, "Invalid Params: missing tool name")
            tool_args = params.get("arguments") or {}
            try:
                result = self._call_tool(name, tool_args)
                return _ok(req_id, result)
            except Exception as exc:
                return _error(req_id, -32603, str(exc))

        return _error(req_id, -32601, f"Method not found: {method}")

    def _call_tool(self, name: str, args: Any) -> dict[str, Any]:
        if name == "cache_put":
            tool_name = _require_str(args, "tool_name")
            arguments = _require(args, "arguments")
            result = _require(args, "result")
            ttl_secs = args.get("ttl_secs")

            canon_key = canonicalize_args(arguments)
            result_str = json.dumps(result, separators=(",", ":"))
            expires_at = (unix_now() + int(ttl_secs)) if ttl_secs is not None else None

            embedding_str: Optional[str] = None
            if self.embed_url:
                emb = fetch_embedding(self.embed_url, self.embed_model, canon_key)
                if emb is not None:
                    embedding_str = json.dumps(emb)

            db_put(self.conn, tool_name, canon_key, result_str, embedding_str, expires_at)
            return {"content": [{"type": "text", "text": "stored"}]}

        if name == "cache_lookup":
            tool_name = _require_str(args, "tool_name")
            arguments = _require(args, "arguments")
            canon_key = canonicalize_args(arguments)

            exact = db_lookup_exact(self.conn, tool_name, canon_key)
            if exact is not None:
                self.hits += 1
                result_val = json.loads(exact)
                payload = json.dumps({"hit": True, "match_type": "exact", "result": result_val})
                return {"content": [{"type": "text", "text": payload}]}

            if self.embed_url:
                query_emb = fetch_embedding(self.embed_url, self.embed_model, canon_key)
                if query_emb is not None:
                    rows = db_all_with_embeddings_proxy(self.conn, tool_name)
                    match = find_similarity_match(rows, query_emb, self.embed_threshold)
                    if match is not None:
                        self.hits += 1
                        result_val = json.loads(match)
                        payload = json.dumps({"hit": True, "match_type": "similarity", "result": result_val})
                        return {"content": [{"type": "text", "text": payload}]}

            self.misses += 1
            return {"content": [{"type": "text", "text": json.dumps({"hit": False})}]}

        if name == "cache_stats":
            count = db_count_active(self.conn)
            payload = json.dumps({"entries": count, "hits": self.hits, "misses": self.misses})
            return {"content": [{"type": "text", "text": payload}]}

        if name == "cache_clear":
            tool_name: Optional[str] = args.get("tool_name") if isinstance(args, dict) else None
            deleted = db_clear(self.conn, tool_name)
            return {"content": [{"type": "text", "text": json.dumps({"deleted": deleted})}]}

        raise ValueError(f"Unknown tool: {name}")


def db_all_with_embeddings_proxy(conn: sqlite3.Connection, tool_name: str) -> list[tuple[str, str]]:
    from .db import db_all_with_embeddings
    return db_all_with_embeddings(conn, tool_name)


def _ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": req_id}


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": req_id}


def _require(args: Any, key: str) -> Any:
    if not isinstance(args, dict) or key not in args:
        raise ValueError(f"Missing parameter: {key}")
    return args[key]


def _require_str(args: Any, key: str) -> str:
    val = _require(args, key)
    if not isinstance(val, str):
        raise ValueError(f"Parameter {key} must be a string")
    return val


def main() -> None:
    import os

    parser = argparse.ArgumentParser(description="Shack MCP Semantic Cache Server")
    parser.add_argument("--db", default=os.environ.get("SHACK_CACHE_DB", "shack-cache.db"),
                        help="Path to the SQLite database file.")
    parser.add_argument("--embed-url", default=os.environ.get("SHACK_EMBED_URL"),
                        help="HTTP endpoint for embeddings; enables similarity lookup when set.")
    parser.add_argument("--embed-model", default=os.environ.get("SHACK_EMBED_MODEL", "nomic-embed-text"),
                        help="Model name passed to the embeddings endpoint.")
    parser.add_argument("--embed-threshold", type=float, default=0.95,
                        help="Cosine similarity threshold for embedding-based lookup.")

    args = parser.parse_args()

    server = CacheServer(
        db_path=args.db,
        embed_url=args.embed_url,
        embed_model=args.embed_model,
        embed_threshold=args.embed_threshold,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = _error(None, -32700, f"Parse error: {exc}")
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        response = server.handle(req)
        if response is not None:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
