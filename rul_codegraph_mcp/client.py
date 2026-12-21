# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Stdlib-only stdio JSON-RPC 2.0 client for `rulite-mcp --rows 0` with secret scrubbing."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from .ast_graph import PythonCodeGraph, analyze_python_tree

PROTOCOL_VERSION = "2024-11-05"

# Mirrors RuliteMcpClient.kt secret scrubbing invariant plus exact brief patterns.
SECRET_ENV_PATTERN = re.compile(
    r"(TOKEN|KEY|SECRET|PASS|PASSWORD|AUTH|CREDENTIAL|JDBC|DATABASE_URL|DSN|COOKIE|PRIVATE)",
    re.IGNORECASE,
)


class RuliteMcpError(RuntimeError):
    """Raised when `rulite-mcp` fails, times out, or returns an invalid protocol payload."""


def scrub_environment(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of `env` with secret/credential variables removed."""
    source = os.environ if env is None else env
    return {k: v for k, v in source.items() if not SECRET_ENV_PATTERN.search(k)}


def _excerpt(text: str, limit: int = 220) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class RuliteMcpClient:
    """Bounded, fail-closed stdio JSON-RPC 2.0 client for `rulite-mcp`."""

    def __init__(
        self,
        binary_path: str | Path,
        *,
        rows: int = 0,
        timeout_sec: float = 15.0,
        env: dict[str, str] | None = None,
    ) -> None:
        if rows < 0:
            raise ValueError("rows must be non-negative")
        self.binary_path = Path(os.path.expanduser(str(binary_path))).resolve()
        if not self.binary_path.is_file() or not os.access(self.binary_path, os.X_OK):
            raise RuliteMcpError(
                f"rulite-mcp binary not found or not executable: {self.binary_path}"
            )
        self.rows = rows
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.scrubbed_env = scrub_environment(env)
        self._next_id = 1
        self._lock = threading.Lock()
        self._closed = False
        self.mcp_binary_version = self._probe_version()
        self._proc = subprocess.Popen(
            [str(self.binary_path), "--rows", str(self.rows)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=self.scrubbed_env,
            text=True,
            encoding="utf-8",
            bufsize=1,
            start_new_session=True,
        )
        try:
            self._initialize()
        except Exception:
            self.close(force=True)
            raise

    def _probe_version(self) -> str:
        try:
            out = subprocess.run(
                [str(self.binary_path), "--version"],
                env=self.scrubbed_env,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            ver = (out.stdout or out.stderr).strip()
            return ver.splitlines()[0] if ver else "unknown"
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def _initialize(self) -> None:
        self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "oss-maintainer-agent-py", "version": "0.1.0"},
            },
        )
        self._send_notification("notifications/initialized", {})

    def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        if self._closed or self._proc.stdin is None:
            raise RuliteMcpError("rulite-mcp client is closed")
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._closed or self._proc.stdin is None or self._proc.stdout is None:
                raise RuliteMcpError("rulite-mcp client is closed")
            req_id = self._next_id
            self._next_id += 1
            payload = json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            )
            holder: dict[str, Any] = {}

            def _exchange() -> None:
                try:
                    assert self._proc.stdin is not None
                    assert self._proc.stdout is not None
                    self._proc.stdin.write(payload + "\n")
                    self._proc.stdin.flush()
                    holder["line"] = self._proc.stdout.readline()
                except Exception as exc:  # pragma: no cover - defensive IO guard
                    holder["error"] = exc

            worker = threading.Thread(target=_exchange, daemon=True)
            worker.start()
            worker.join(timeout=self.timeout_sec)
            if worker.is_alive():
                self.close(force=True)
                raise RuliteMcpError(
                    f"rulite-mcp RPC '{method}' timed out after {self.timeout_sec:.1f}s"
                )
            if "error" in holder:
                raise RuliteMcpError(
                    f"rulite-mcp RPC '{method}' failed: {_excerpt(str(holder['error']))}"
                )
            line = holder.get("line", "")
            if not line:
                raise RuliteMcpError(f"rulite-mcp closed stdout unexpectedly on '{method}'")
            try:
                root = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuliteMcpError(
                    f"rulite-mcp returned malformed JSON on '{method}': {_excerpt(line)}"
                ) from exc
            if root.get("error"):
                err = root["error"]
                raise RuliteMcpError(
                    f"rulite-mcp JSON-RPC error ({err.get('code', -1)}) on '{method}': "
                    f"{_excerpt(err.get('message', 'unknown'))}"
                )
            result = root.get("result")
            return result if isinstance(result, dict) else {}

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        if result.get("isError"):
            content = result.get("content") or []
            msg = content[0].get("text", "unknown tool error") if content else "unknown tool error"
            raise RuliteMcpError(f"rulite-mcp tool error ({tool_name}): {_excerpt(msg)}")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        content = result.get("content") or []
        if content and isinstance(content[0], dict):
            text = content[0].get("text", "")
            if text:
                try:
                    parsed = json.loads(text)
                    return parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    return {"text": text}
        return {}

    def search_catalog(
        self, query: str = "", channel: str | None = None, limit: int = 32
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"query": query, "limit": limit}
        if channel:
            args["channel"] = channel
        return self.call_tool("rulite.search", args)

    def execute(self, op: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.call_tool("rulite.execute", {"op": op, "arguments": arguments or {}})

    def describe(self) -> dict[str, Any]:
        return self.execute("describe", {})

    def doc_ingest(self, docs: list[dict[str, str]]) -> dict[str, Any]:
        return self.execute("doc_ingest", {"docs": docs})

    def doc_search(
        self, handle: str, query: str, *, k: int = 5, mode: str = "hybrid"
    ) -> dict[str, Any]:
        return self.execute("doc_search", {"handle": handle, "query": query, "k": k, "mode": mode})

    def sql_query(self, sql: str) -> dict[str, Any]:
        return self.execute("sql_query", {"sql": sql})

    def graph_ingest(self, path: str | Path, *, lang: str = "python") -> dict[str, Any]:
        return self.execute(
            "graph_ingest", {"path": str(Path(path).resolve()), "lang": lang}
        )

    def graph_blast_radius(
        self, handle: str, query_text: str, *, k: int = 5, hops: int = 2
    ) -> dict[str, Any]:
        return self.execute(
            "graph_blast_radius",
            {"handle": handle, "query_text": query_text, "k": k, "hops": hops},
        )

    def graph_lookup(self, handle: str, name: str, *, exact: bool = False) -> dict[str, Any]:
        return self.execute("graph_lookup", {"handle": handle, "name": name, "exact": exact})

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def pid(self) -> int:
        return self._proc.pid

    def close(self, *, force: bool = False) -> None:
        if self._closed and not force:
            return
        self._closed = True
        try:
            if not force and self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        if force:
            try:
                self._proc.kill()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            try:
                self._proc.kill()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        for pipe in (self._proc.stdin, self._proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> RuliteMcpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _persist_ast_graph_in_sql(
    client: RuliteMcpClient, graph: PythonCodeGraph, table_prefix: str
) -> None:
    edges_table = f"{table_prefix}_edges"
    client.sql_query(
        f"CREATE TABLE {edges_table} (src TEXT, dst TEXT, kind TEXT)"
    )
    rows: list[str] = []
    for src, dst in graph.runtime_edges:
        rows.append(f"({_sql_literal(src)}, {_sql_literal(dst)}, 'runtime')")
    for src, dst in graph.type_checking_edges:
        rows.append(f"({_sql_literal(src)}, {_sql_literal(dst)}, 'type_checking')")
    if rows:
        chunk_size = 100
        for i in range(0, len(rows), chunk_size):
            vals = ",".join(rows[i : i + chunk_size])
            client.sql_query(f"INSERT INTO {edges_table} VALUES {vals}")


def build_codegraph_receipt(
    *,
    project: str,
    language: str,
    mcp_binary_version: str,
    ingested_nodes: int,
    ingested_edges: int,
    codegraph_calls: int,
    blast_radius_calls: int,
    lookup_calls: int,
    max_affected_nodes: int,
    hub_fanout_delta: int,
    passed: bool,
    ingest_mode: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build a strictly schema-valid `codegraph-receipt.json` object."""
    receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "project": project,
        "language": language,
        "mcp_binary_version": mcp_binary_version,
        "ingested_nodes": int(ingested_nodes),
        "ingested_edges": int(ingested_edges),
        "codegraph_calls": int(codegraph_calls),
        "blast_radius_calls": int(blast_radius_calls),
        "lookup_calls": int(lookup_calls),
        "max_affected_nodes": int(max_affected_nodes),
        "hub_fanout_delta": int(hub_fanout_delta),
        "passed": bool(passed),
        "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if ingest_mode:
        receipt["ingest_mode"] = ingest_mode
    if notes is not None:
        receipt["notes"] = notes
    return receipt


def run_codegraph_session(
    *,
    project: str,
    source_root: str | Path,
    binary_path: str | Path,
    seed_queries: list[str],
    lookup_symbols: list[str],
    k: int = 5,
    hops: int = 2,
    max_blast_radius_nodes: int = 200,
    min_codegraph_calls: int = 2,
    baseline_runtime_cycles: int = 0,
    receipt_out: str | Path | None = None,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """Analyze Python AST graph, query live `rulite-mcp`, and emit `codegraph-receipt.json`."""
    graph = analyze_python_tree(source_root)
    cycles = graph.runtime_cycles()
    docs = graph.to_docs()
    if not docs:
        raise RuliteMcpError(f"No Python modules found under {source_root}")

    codegraph_calls = 0
    blast_radius_calls = 0
    lookup_calls = 0
    max_affected_nodes = 0
    native_graph_used = False
    native_graph_note = ""
    mcp_version = "unknown"

    with RuliteMcpClient(binary_path, rows=0, timeout_sec=timeout_sec) as client:
        mcp_version = client.mcp_binary_version
        _ = client.describe()
        _ = client.search_catalog("graph", limit=16)

        doc_res = client.doc_ingest(docs)
        doc_handle = str(doc_res.get("handle", ""))
        if not doc_handle:
            raise RuliteMcpError("rulite-mcp doc_ingest returned empty handle")

        table_prefix = re.sub(r"[^a-zA-Z0-9_]", "_", project)
        _persist_ast_graph_in_sql(client, graph, table_prefix)
        sql_check = client.sql_query(
            f"SELECT COUNT(src) FROM {table_prefix}_edges WHERE kind = 'runtime'"
        )
        _ = sql_check

        # Prefer native `graph_ingest(lang="python")` when the installed rulite-mcp supports it.
        graph_handle = ""
        ingested_nodes = graph.node_count
        ingested_edges = graph.edge_count
        try:
            g_res = client.graph_ingest(source_root, lang="python")
            graph_handle = str(g_res.get("handle", ""))
            if graph_handle:
                native_graph_used = True
                ingested_nodes = max(ingested_nodes, int(g_res.get("nodes", 0)))
                ingested_edges = max(ingested_edges, int(g_res.get("edges", 0)))
                codegraph_calls += 1
        except RuliteMcpError as exc:
            native_graph_note = _excerpt(str(exc), 180)

        queries = seed_queries or [project]
        for query in queries:
            if graph_handle:
                br = client.graph_blast_radius(graph_handle, query, k=k, hops=hops)
                codegraph_calls += 1
                blast_radius_calls += 1
                affected = int(br.get("node_count", len(br.get("seeds", []))))
                max_affected_nodes = max(max_affected_nodes, affected)
            else:
                sr = client.doc_search(doc_handle, query, k=k, mode="hybrid")
                hits = sr.get("hits") or []
                local_br = graph.blast_radius_local(query, hops=hops)
                codegraph_calls += 1
                blast_radius_calls += 1
                max_affected_nodes = max(max_affected_nodes, len(local_br), len(hits))

        symbols = lookup_symbols or [graph.modules[0].module]
        for sym in symbols:
            if graph_handle:
                _ = client.graph_lookup(graph_handle, sym, exact=False)
                codegraph_calls += 1
                lookup_calls += 1
            else:
                _ = client.doc_search(doc_handle, sym, k=k, mode="bm25")
                codegraph_calls += 1
                lookup_calls += 1

    hub_fanout_delta = len(cycles) - int(baseline_runtime_cycles)
    passed = (
        len(graph.parse_errors) == 0
        and hub_fanout_delta <= 0
        and codegraph_calls >= min_codegraph_calls
        and max_affected_nodes <= max_blast_radius_nodes
    )
    notes_parts = [
        f"runtime_edges={len(graph.runtime_edges)}",
        f"type_checking_edges={len(graph.type_checking_edges)}",
        f"runtime_cycles={len(cycles)}",
        f"baseline_cycles={int(baseline_runtime_cycles)}",
        f"parse_errors={len(graph.parse_errors)}",
    ]
    if cycles:
        notes_parts.append(f"cycle_nodes={cycles}")
    if native_graph_note:
        notes_parts.append(f"fallback_reason={native_graph_note}")

    receipt = build_codegraph_receipt(
        project=project,
        language="python",
        mcp_binary_version=mcp_version,
        ingested_nodes=ingested_nodes,
        ingested_edges=ingested_edges,
        codegraph_calls=codegraph_calls,
        blast_radius_calls=blast_radius_calls,
        lookup_calls=lookup_calls,
        max_affected_nodes=max_affected_nodes,
        hub_fanout_delta=hub_fanout_delta,
        passed=passed,
        ingest_mode="native-python-graph" if native_graph_used else "ast-doc-sql-fallback",
        notes="; ".join(notes_parts),
    )
    if receipt_out is not None:
        out_path = Path(receipt_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
