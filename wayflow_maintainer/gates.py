# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""12 Vital Gates, 2 Extended Blocking Gates, and 3 WayFlow Custom Gates."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Mapping

from rul_codegraph_mcp.ast_graph import analyze_python_tree
from rul_codegraph_mcp.client import (
    RuliteMcpClient,
    RuliteMcpError,
    run_codegraph_session,
    scrub_environment,
)

from .runtime import (
    ConversationMessage,
    FlowExecutionState,
    deserialize_conversation_state,
    serialize_conversation_state,
)

ALL_VITAL_GATES: tuple[str, ...] = (
    "GATE-BUILD-TEST",
    "GATE-LINT-FORMAT",
    "GATE-ARCADE-L1-L2",
    "GATE-ARCADE-ATTEST",
    "GATE-REDTEAM-DOCTRINE",
    "GATE-DEFECT-PERSISTENCE-SYMMETRY",
    "GATE-DEFECT-MULTIPASS-GUARD",
    "GATE-DEFECT-EXCEPTION-CONTRACT",
    "GATE-DEFECT-OBSERVABILITY-TRAJECTORY",
    "GATE-RUL-CODEGRAPH",
    "GATE-DOGFOOD-SELFHOST",
    "GATE-SELF-REBUILD-RERUN",
)

EXTENDED_BLOCKING_GATES: tuple[str, ...] = (
    "GATE-PUBLIC-API-COMPAT",
    "GATE-SUPPLYCHAIN-HYGIENE",
)

GATE_SERDE = "GATE-CUSTOM-WAYFLOW-CONVERSATION-SERDE"
GATE_MCP_CLEANUP = "GATE-CUSTOM-WAYFLOW-MCP-STDIO-CLEANUP"
GATE_IMPORT_ACYCLIC = "GATE-CUSTOM-WAYFLOW-RUNTIME-IMPORT-ACYCLIC"

ALL_CUSTOM_GATES: tuple[str, ...] = (
    GATE_SERDE,
    GATE_MCP_CLEANUP,
    GATE_IMPORT_ACYCLIC,
)


def check_conversation_serde() -> dict[str, Any]:
    """Verify lossless serialize <-> deserialize symmetry for `FlowExecutionState`."""
    state = FlowExecutionState(
        conversation_id="conv-serde-001",
        project="wayflow",
        generation=2,
        budget_remaining=7,
        tokens_used=342,
        embedding_cost=0.0125,
        current_step="gate:verify",
        messages=[
            ConversationMessage(role="user", content="check serde", metadata={"seq": 1}),
            ConversationMessage(
                role="tool",
                content='{"ok":true}',
                tool_name="rul_codegraph_blast_radius",
                metadata={"hops": 2, "k": 5},
            ),
        ],
        tool_outputs={"blast_radius_nodes": 4, "cycles": 0},
    )
    encoded_1 = serialize_conversation_state(state)
    restored = deserialize_conversation_state(encoded_1)
    encoded_2 = serialize_conversation_state(restored)
    fields_match = (
        encoded_1 == encoded_2
        and restored.budget_remaining == state.budget_remaining
        and restored.tokens_used == state.tokens_used
        and restored.embedding_cost == state.embedding_cost
        and len(restored.messages) == len(state.messages)
    )
    return {
        "id": GATE_SERDE,
        "blocking": True,
        "passed": fields_match,
        "before": 0,
        "after": 0 if fields_match else 1,
        "delta": 0 if fields_match else 1,
        "detail": (
            "canonical JSON round-trip matched all sibling fields"
            if fields_match
            else "serde mismatch"
        ),
    }


def check_mcp_stdio_cleanup(mcp_bin: str | Path | None = None) -> dict[str, Any]:
    """Verify MCP child process exits cleanly and receives zero secret env vars."""
    # Neutral synthetic fixture values (no real token prefixes).
    secret_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "SAMPLE_AUTH_TOKEN": "fixture-scrub-value-alpha",
        "SAMPLE_API_KEY": "fixture-scrub-value-beta",
        "SAMPLE_APP_SECRET": "fixture-scrub-value-gamma",
        "SAMPLE_DB_PASSWORD": "fixture-scrub-value-delta",
    }
    scrubbed = scrub_environment(secret_env)
    leaked_keys = sorted(
        k
        for k in scrubbed
        if any(tok in k.upper() for tok in ("TOKEN", "KEY", "SECRET", "PASSWORD"))
    )

    child_exited = False
    probe_note = "env-scrub only"
    if mcp_bin and Path(os.path.expanduser(str(mcp_bin))).is_file():
        try:
            with RuliteMcpClient(mcp_bin, rows=0, timeout_sec=10.0, env=secret_env) as client:
                _ = client.describe()
                pid = client.pid()
            child_exited = not client.is_alive()
            probe_note = f"live rulite-mcp pid={pid} exited={child_exited}"
        except RuliteMcpError as exc:
            return {
                "id": GATE_MCP_CLEANUP,
                "blocking": True,
                "passed": False,
                "before": 0,
                "after": 1,
                "delta": 1,
                "detail": f"live mcp cleanup probe failed: {exc}",
            }
    else:
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "probe-mcp"
            probe.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "if '--version' in sys.argv:\n"
                "    print('probe 0.1'); sys.exit(0)\n"
                "for k in os.environ:\n"
                "    if any(t in k.upper() for t in ('TOKEN','KEY','SECRET','PASSWORD')):\n"
                "        sys.exit(9)\n"
                "for line in sys.stdin:\n"
                "    m = json.loads(line)\n"
                "    if m.get('method') == 'notifications/initialized': continue\n"
                "    r = {'jsonrpc':'2.0','id':m['id'],'result':{'structuredContent':{}}}\n"
                "    print(json.dumps(r), flush=True)\n",
                encoding="utf-8",
            )
            probe.chmod(probe.stat().st_mode | stat.S_IXUSR)
            with RuliteMcpClient(probe, rows=0, timeout_sec=5.0, env=secret_env) as client:
                _ = client.describe()
            child_exited = not client.is_alive()
            probe_note = f"probe mcp exited={child_exited}"

    passed = (len(leaked_keys) == 0) and child_exited
    return {
        "id": GATE_MCP_CLEANUP,
        "blocking": True,
        "passed": passed,
        "before": 0,
        "after": len(leaked_keys) + (0 if child_exited else 1),
        "delta": len(leaked_keys) + (0 if child_exited else 1),
        "detail": f"leaked_keys={leaked_keys}; {probe_note}",
    }


def check_runtime_import_acyclic(
    source_root: str | Path,
    *,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    hops: int = 2,
    max_blast_radius_nodes: int = 1500,
    baseline_runtime_cycles: int = 0,
) -> dict[str, Any]:
    """Ensure Python runtime imports (excluding `TYPE_CHECKING`) add 0 new cycles."""
    root = Path(source_root).resolve()
    graph = analyze_python_tree(root)
    cycles = graph.runtime_cycles()
    cycle_delta = len(cycles) - int(baseline_runtime_cycles)
    receipt: dict[str, Any] | None = None
    if mcp_bin and Path(os.path.expanduser(str(mcp_bin))).is_file():
        receipt = run_codegraph_session(
            project="wayflow",
            source_root=root,
            binary_path=mcp_bin,
            seed_queries=[
                "FlowExecutionState serialize deserialize",
                "MCPToolBox stdio subprocess cleanup",
                "runtime import cycle TYPE_CHECKING",
            ],
            lookup_symbols=["Agent", "MCPToolBox"]
            if (root / "wayflowcore").is_dir()
            else ["WayflowMaintainerRuntime", "FlowExecutionState"],
            k=5,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            min_codegraph_calls=2,
            baseline_runtime_cycles=baseline_runtime_cycles,
            receipt_out=receipt_out,
        )
    passed = (
        len(graph.parse_errors) == 0
        and cycle_delta <= 0
        and (receipt is None or bool(receipt.get("passed", False)))
    )
    return {
        "id": GATE_IMPORT_ACYCLIC,
        "blocking": True,
        "passed": passed,
        "before": int(baseline_runtime_cycles),
        "after": len(cycles),
        "delta": cycle_delta,
        "detail": (
            f"modules={len(graph.modules)}, runtime_edges={len(graph.runtime_edges)}, "
            f"type_checking_edges={len(graph.type_checking_edges)}, "
            f"cycle_count={len(cycles)}, baseline_cycles={int(baseline_runtime_cycles)}"
        ),
        **({"codegraph_receipt": receipt} if receipt is not None else {}),
    }


def evaluate_vital_and_custom_policy(
    vital_results: Mapping[str, bool],
    extended_results: Mapping[str, bool] | None = None,
    custom_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed evaluator across all 12 Vital + 2 Extended + 3 Custom Gates."""
    missing_vital = [g for g in ALL_VITAL_GATES if g not in vital_results]
    failed_vital = [g for g in ALL_VITAL_GATES if vital_results.get(g) is not True]
    ext = extended_results or {}
    failed_extended = [g for g in EXTENDED_BLOCKING_GATES if ext.get(g) is False]
    failed_custom = [
        str(g.get("id", "unknown"))
        for g in (custom_results or [])
        if bool(g.get("blocking", True)) and not bool(g.get("passed", False))
    ]
    all_passed = not missing_vital and not failed_vital and not failed_extended and not failed_custom
    return {
        "all_vital_gates_passed": not missing_vital and not failed_vital,
        "all_blocking_gates_passed": all_passed,
        "missing_vital_gates": missing_vital,
        "failed_vital_gates": failed_vital,
        "failed_extended_gates": failed_extended,
        "failed_custom_gates": failed_custom,
        "vital_pass_rate": round(
            (len(ALL_VITAL_GATES) - len(failed_vital)) / len(ALL_VITAL_GATES), 6
        ),
    }


def run_custom_gate(
    gate_id: str,
    *,
    source_root: str | Path,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    hops: int = 2,
    max_blast_radius_nodes: int = 1500,
    baseline_runtime_cycles: int = 0,
) -> dict[str, Any]:
    if gate_id == GATE_SERDE:
        return check_conversation_serde()
    if gate_id == GATE_MCP_CLEANUP:
        return check_mcp_stdio_cleanup(mcp_bin)
    if gate_id == GATE_IMPORT_ACYCLIC:
        return check_runtime_import_acyclic(
            source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            baseline_runtime_cycles=baseline_runtime_cycles,
        )
    raise ValueError(f"Unknown wayflow custom gate: {gate_id}")


def evaluate_all_gates(
    *,
    source_root: str | Path,
    mcp_bin: str | Path | None = None,
    receipt_out: str | Path | None = None,
    hops: int = 2,
    max_blast_radius_nodes: int = 1500,
    baseline_runtime_cycles: int = 0,
) -> list[dict[str, Any]]:
    return [
        check_conversation_serde(),
        check_mcp_stdio_cleanup(mcp_bin),
        check_runtime_import_acyclic(
            source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=hops,
            max_blast_radius_nodes=max_blast_radius_nodes,
            baseline_runtime_cycles=baseline_runtime_cycles,
        ),
    ]
