# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Inbound stdio JSON-RPC 2.0 MCP server exposing the 6 canonical `osm.*` tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from rul_codegraph_mcp.self_rebuild import detect_drift, load_manifest, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates

PROTOCOL_VERSION = "2024-11-05"

OSM_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "osm.list_pairs",
        "description": "List registered upstream/fork maintainer pair metadata for wayflow.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "osm.detect_drift",
        "description": "Detect fork HEAD SHA or watched source tree drift against runtime-manifest.json.",
        "inputSchema": {
            "type": "object",
            "properties": {"fork_dir": {"type": "string"}},
            "additionalProperties": False,
        },
    },
    {
        "name": "osm.run_dogfood_selfcheck",
        "description": "Run all WayFlow custom self-host gates.",
        "inputSchema": {
            "type": "object",
            "properties": {"source_root": {"type": "string"}},
            "additionalProperties": False,
        },
    },
    {
        "name": "osm.self_rebuild_rerun",
        "description": "Run detect -> rebuild (gen N -> N+1) -> rerun -> rollback cycle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fork_dir": {"type": "string"},
                "manifest_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "osm.cross_compare",
        "description": "Return deterministic pair and gate status comparison summary.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "osm.query_lessons",
        "description": "Query reusable lessons from lessons.json filtered by problem_id prefix.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "problem_prefix": {"type": "string"},
                "lessons_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
)


class OsmMcpServer:
    """Stdio JSON-RPC 2.0 MCP server exposing the 6 `osm.*` maintainer tools."""

    def __init__(self, repo_root: str | Path | None = None, *, mcp_bin: str | Path | None = None) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
        self.mcp_bin = mcp_bin

    def _load_config(self) -> dict[str, Any]:
        cfg_path = self.repo_root / "maintainer.yaml"
        return load_yaml_file(cfg_path) if cfg_path.is_file() else {}

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "osm.list_pairs":
            cfg = self._load_config()
            return {
                "pairs": [
                    {
                        "project": cfg.get("project", "wayflow"),
                        "language": cfg.get("language", "python"),
                        "upstream_repo": cfg.get("upstream_repo", "oracle/wayflow"),
                        "fork_repo": cfg.get("fork_repo", "AIKitLLC/wayflow"),
                        "maintainer_repo": cfg.get("maintainer_repo", "AIKitLLC/wayflow-maintainer-agent"),
                        "upstream_automation": False,
                    }
                ]
            }

        if name == "osm.detect_drift":
            manifest_path = self.repo_root / "out" / "runtime-manifest.json"
            manifest = load_manifest(manifest_path, project="wayflow", runtime_name="wayflowcore")
            fork_dir = args.get("fork_dir")
            drift = detect_drift(
                project="wayflow",
                runtime_name="wayflowcore",
                manifest=manifest,
                fork_dir=fork_dir,
                watched_paths=["wayflowcore/src", "wayflowcore/pyproject.toml"]
                if fork_dir
                else ["wayflow_maintainer"],
                fallback_source_root=self.repo_root,
            )
            return {
                "project": drift.project,
                "drift_detected": drift.drift_detected,
                "generation": drift.manifest_generation,
                "sha_changed": drift.sha_changed,
                "tree_hash_changed": drift.tree_hash_changed,
                "reason": drift.reason,
            }

        if name == "osm.run_dogfood_selfcheck":
            source_root = Path(str(args.get("source_root") or self.repo_root)).resolve()
            gates = evaluate_all_gates(source_root=source_root, mcp_bin=self.mcp_bin)
            return {
                "project": "wayflow",
                "all_passed": all(g["passed"] for g in gates),
                "gates": [{k: v for k, v in g.items() if k != "codegraph_receipt"} for g in gates],
            }

        if name == "osm.self_rebuild_rerun":
            manifest_path = Path(
                str(args.get("manifest_path") or (self.repo_root / "out" / "runtime-manifest.json"))
            )
            fork_dir = args.get("fork_dir")
            res = run_rebuild_and_rerun(
                project="wayflow",
                runtime_name="wayflowcore",
                manifest_path=manifest_path,
                fork_dir=fork_dir,
                watched_paths=["wayflowcore/src"] if fork_dir else ["wayflow_maintainer"],
                fallback_source_root=self.repo_root,
                build_fn=None,
                rerun_fn=lambda _g: (
                    all(g["passed"] for g in evaluate_all_gates(source_root=self.repo_root)),
                    "selfcheck complete",
                ),
                rollback_on_gate_failure=True,
            )
            return res.to_dict()

        if name == "osm.cross_compare":
            cfg = self._load_config()
            gates_cfg = cfg.get("gates") or {}
            return {
                "project": "wayflow",
                "vital_gate_count": len(gates_cfg.get("vital_required") or ()),
                "extended_gate_count": len(gates_cfg.get("extended_blocking") or ()),
                "custom_gate_count": len(gates_cfg.get("custom_gates") or ()),
                "upstream_automation": False,
            }

        if name == "osm.query_lessons":
            prefix = str(args.get("problem_prefix", "")).strip()
            lessons_path = args.get("lessons_path")
            candidate = Path(str(lessons_path)) if lessons_path else (self.repo_root / "lessons.json")
            if not candidate.is_file():
                return {"lessons": [], "count": 0}
            data = json.loads(candidate.read_text(encoding="utf-8"))
            items = data.get("lessons") or []
            filtered = [
                item
                for item in items
                if not prefix or str(item.get("problem_id", "")).startswith(prefix)
            ]
            return {"lessons": filtered, "count": len(filtered)}

        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "wayflow-maintainer-agent", "version": "0.1.0"},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(OSM_TOOLS)}}
        if method == "tools/call":
            params = req.get("params") or {}
            tool_name = str(params.get("name", ""))
            tool_args = dict(params.get("arguments") or {})
            try:
                payload = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "structuredContent": payload,
                        "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
                out.write(json.dumps(err) + "\n")
                out.flush()
                continue
            resp = self.handle_request(req)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()
