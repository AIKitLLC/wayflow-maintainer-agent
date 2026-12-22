# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for the standalone `wayflow-maintainer-agent`."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from rul_codegraph_mcp.ast_graph import analyze_python_tree
from rul_codegraph_mcp.client import RuliteMcpClient
from rul_codegraph_mcp.deepseek_llm import DeepSeekFlashLlmClient, resolve_deepseek_llm_config
from rul_codegraph_mcp.self_rebuild import install_fork_into_venv, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates, run_custom_gate
from .optimizer_agent import TOOL_SCHEMAS, WayflowCodeOptimizerAgent, build_default_targets
from .osm_mcp_server import OsmMcpServer
from .runtime import WayflowMaintainerRuntime
from .workspace_tools import CodingWorkspaceTools

REPO_ROOT = Path(__file__).resolve().parents[1]
# Documented pre-existing runtime SCC cycles in oracle/wayflow (fc4975e2) wayflowcore/src.
REAL_FORK_BASELINE_CYCLES = 2


class _LiveRuliteCodegraphTools:
    """Lazily backed `graph_blast_radius` / `graph_lookup` / `semantic_search` via rulite-mcp."""

    def __init__(self, source_root: Path, mcp_bin: str | None) -> None:
        self._source_root = source_root
        self._mcp_bin = mcp_bin
        self._client: RuliteMcpClient | None = None
        self._graph_handle = ""
        self._doc_handle = ""

    def _ensure_ready(self) -> RuliteMcpClient:
        if not self._mcp_bin:
            raise RuntimeError("rulite-mcp binary not configured/available")
        if self._client is None:
            client = RuliteMcpClient(self._mcp_bin, rows=0, timeout_sec=20.0)
            self._client = client
            g_res = client.graph_ingest(self._source_root, lang="python")
            self._graph_handle = str(g_res.get("handle", ""))
            docs = analyze_python_tree(self._source_root).to_docs()
            if docs:
                d_res = client.doc_ingest(docs)
                self._doc_handle = str(d_res.get("handle", ""))
        return self._client

    def graph_blast_radius(
        self, query_text: str, k: int = 5, hops: int = 2
    ) -> dict[str, Any]:
        client = self._ensure_ready()
        if not self._graph_handle:
            raise RuntimeError("rulite-mcp graph_ingest returned empty handle")
        return client.graph_blast_radius(self._graph_handle, query_text, k=k, hops=hops)

    def graph_lookup(self, name: str, exact: bool = False) -> dict[str, Any]:
        client = self._ensure_ready()
        if not self._graph_handle:
            raise RuntimeError("rulite-mcp graph_ingest returned empty handle")
        return client.graph_lookup(self._graph_handle, name, exact=exact)

    def semantic_search(self, query_text: str, k: int = 5) -> dict[str, Any]:
        client = self._ensure_ready()
        if not self._doc_handle:
            raise RuntimeError("rulite-mcp doc_ingest returned empty handle")
        return client.doc_search(self._doc_handle, query_text, k=k, mode="hybrid")

    def as_tool_map(self) -> dict[str, Any]:
        return {
            "graph_blast_radius": self.graph_blast_radius,
            "graph_lookup": self.graph_lookup,
            "semantic_search": self.semantic_search,
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def _write_json_out(out_json: str, payload: dict[str, Any]) -> None:
    if not out_json:
        return
    path = Path(out_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _run_optimizer_mode(
    *,
    mode: str,
    target_root: Path,
    target_repo: str,
    is_real_fork: bool,
    baseline_cycles: int,
    target_override: str,
    issue_number: str,
    dry_run: bool,
    max_turns: int,
    max_stagnant_attempts: int,
    mcp_bin: str | None,
    receipt_out: str | None,
    cfg_hops: int,
    cfg_max_nodes: int,
) -> tuple[dict[str, Any], int]:
    ws = CodingWorkspaceTools(
        target_root,
        enforce_import_acyclicity=True,
        baseline_runtime_cycles=baseline_cycles,
    )
    issue_info: dict[str, Any] | None = None
    if mode == "bug-fix" and issue_number.isdigit():
        try:
            issue_info = ws.fetch_open_issues(
                repo="oracle/wayflow",
                limit=1,
                issue_number=int(issue_number),
            )
        except Exception as exc:
            issue_info = {"repo": "oracle/wayflow", "count": 0, "error": str(exc)}

    targets = (
        [t.strip() for t in target_override.split(",") if t.strip()]
        if target_override.strip()
        else build_default_targets(mode, target_root)
    )
    llm_cfg = resolve_deepseek_llm_config()
    llm_available = (
        llm_cfg.api_key_configured
        or llm_cfg.openrouter_configured
        or llm_cfg.gemini_configured
    )
    source_root = target_root / "wayflowcore" / "src" if is_real_fork else target_root
    cg_tools = _LiveRuliteCodegraphTools(source_root, mcp_bin)
    agent = WayflowCodeOptimizerAgent(
        ws,
        max_turns=max_turns,
        max_stagnant_attempts=max_stagnant_attempts,
        codegraph_tools=cg_tools.as_tool_map(),
    )

    try:
        if llm_available and not dry_run:
            client = DeepSeekFlashLlmClient()

            def _turn_fn_factory(_target: str):
                def _call(messages: list[dict[str, str]]) -> str:
                    return client.chat_completion(messages).content

                return _call

            opt_report = agent.run_targets(
                targets=targets,
                llm_turn_fn_factory=_turn_fn_factory,
                goal_for_target=lambda t: (
                    f"Mode={mode}. Target subtree={t}. Improve architecture/defect invariants "
                    "with minimal verified edits and zero new runtime import cycles."
                    + (
                        f" Upstream issue context: {json.dumps(issue_info)}"
                        if issue_info
                        else ""
                    )
                ),
            )
        else:
            # Honest distinction between dry_run=True and missing LLM API key.
            diag_status = "diagnosed_dry_run" if dry_run else "diagnosed_no_llm_key"
            diag_reason = (
                "dry_run=True; emitted read-only target inventory without calling LLM or mutating."
                if dry_run
                else (
                    "No LLM API key configured (DEEPSEEK_API_KEY / OPENROUTER_API_KEY / "
                    "GEMINI_API_KEY); emitted read-only target inventory deliverable."
                )
            )
            diagnoses = []
            for t in targets:
                files = ws.list_files(t, max_results=200)
                diagnoses.append(
                    {
                        "target_subtree": t,
                        "status": diag_status,
                        "turns_executed": 0,
                        "stagnant_attempts": 0,
                        "file_count": len(files),
                        "reason": diag_reason,
                        "reverted": False,
                        "best_score": None,
                    }
                )
            opt_report = {
                "targets_attempted": targets,
                "improved_target": None,
                "delivered_improvement": False,
                "diagnoses": diagnoses,
                "results": [],
            }
    finally:
        cg_tools.close()

    test_res = ws.run_build_and_test("compileall" if is_real_fork else "unittest")
    gates = evaluate_all_gates(
        source_root=source_root,
        mcp_bin=mcp_bin,
        receipt_out=receipt_out,
        hops=cfg_hops,
        max_blast_radius_nodes=cfg_max_nodes,
        baseline_runtime_cycles=baseline_cycles,
    )
    receipt = next((g["codegraph_receipt"] for g in gates if "codegraph_receipt" in g), None)
    codegraph_ok = True if receipt is None else bool(receipt.get("passed", False))
    all_gates_ok = (
        bool(test_res.get("passed")) and all(g["passed"] for g in gates) and codegraph_ok
    )

    pr_plan: dict[str, Any] | None = None
    diff_info = ws.git_diff_summary()
    if opt_report["delivered_improvement"] and all_gates_ok and diff_info["touched_files"]:
        date_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        slug = re.sub(r"[^a-z0-9]+", "-", (opt_report["improved_target"] or mode).lower())
        slug = slug.strip("-")[:24] or "opt"
        branch_prefix = "auto/fix" if mode == "bug-fix" else "auto/arcade"
        branch = f"{branch_prefix}-{date_tag}-{slug}"
        pr_title = f"chore({mode}): verified optimization in {opt_report['improved_target']}"
        pr_plan = ws.create_branch_commit_pr(
            target_repo=target_repo,
            branch=branch,
            commit_message=pr_title,
            pr_title=pr_title,
            dry_run=dry_run,
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "project": "wayflow",
        "mode": mode,
        "target_repo": target_repo,
        "dry_run": bool(dry_run),
        "upstream_automation": False,
        "tool_catalog_count": len(TOOL_SCHEMAS),
        "llm_provider": llm_cfg.to_summary(),
        "llm_available": llm_available,
        "issue_context": issue_info,
        "optimizer": opt_report,
        "build_and_test": {
            "profile": test_res.get("profile"),
            "passed": test_res.get("passed"),
            "returncode": test_res.get("returncode"),
        },
        "codegraph_passed": codegraph_ok,
        "codegraph_receipt": receipt,
        "custom_gates": [{k: v for k, v in g.items() if k != "codegraph_receipt"} for g in gates],
        "diff_summary": diff_info,
        "pr_plan": pr_plan,
        "all_passed": all_gates_ok,
    }
    return payload, (0 if all_gates_ok else 1)


def main(argv: list[str] | None = None) -> int:
    cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
    cg_cfg = cfg.get("rul_codegraph_mcp") or {}
    cfg_hops = int(cg_cfg.get("blast_radius_hops", 2))
    cfg_max_nodes = int(cg_cfg.get("max_blast_radius_nodes", 1500))

    parser = argparse.ArgumentParser(prog="wayflow_maintainer")
    parser.add_argument(
        "--mode",
        choices=(
            "selfcheck",
            "rebuild-and-rerun",
            "codegraph-improve",
            "arcade-improve",
            "bug-fix",
            "dogfood-self",
            "mcp-serve",
        ),
        default="selfcheck",
    )
    parser.add_argument("--fork-dir", default=os.environ.get("WAYFLOW_FORK_DIR", ""))
    parser.add_argument(
        "--mcp-bin",
        default=os.environ.get("OSM_RULITE_MCP_BIN", os.path.expanduser("~/.local/bin/rulite-mcp")),
    )
    parser.add_argument("--receipt-out", default="")
    parser.add_argument(
        "--manifest-out",
        default=str(REPO_ROOT / "out" / "runtime-manifest.json"),
    )
    parser.add_argument("--only-gate", default="")
    parser.add_argument("--write-state", action="store_true")
    parser.add_argument("--target", default=os.environ.get("OSM_TARGET", ""))
    parser.add_argument("--issue-number", default=os.environ.get("OSM_ISSUE_NUMBER", ""))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-stagnant-attempts", type=int, default=3)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args(argv)

    mcp_bin = args.mcp_bin if Path(os.path.expanduser(args.mcp_bin)).is_file() else None
    if args.mode == "mcp-serve":
        OsmMcpServer(REPO_ROOT, mcp_bin=mcp_bin).serve_stdio()
        return 0

    fork_dir = (
        Path(args.fork_dir).resolve()
        if args.fork_dir and Path(args.fork_dir).is_dir()
        else None
    )
    is_real_fork = bool(fork_dir and (fork_dir / "wayflowcore" / "src").is_dir())
    source_root = fork_dir / "wayflowcore" / "src" if is_real_fork and fork_dir else REPO_ROOT
    baseline_cycles = REAL_FORK_BASELINE_CYCLES if is_real_fork else 0
    default_receipt = REPO_ROOT / "out" / "codegraph-receipt.json"
    receipt_out = args.receipt_out or (str(default_receipt) if args.write_state else None)

    if args.mode in ("arcade-improve", "bug-fix", "dogfood-self"):
        target_root = REPO_ROOT if args.mode == "dogfood-self" else (fork_dir or REPO_ROOT)
        target_repo = (
            "AIKitLLC/wayflow-maintainer-agent"
            if args.mode == "dogfood-self" or not is_real_fork
            else "AIKitLLC/wayflow"
        )
        payload, rc = _run_optimizer_mode(
            mode=args.mode,
            target_root=target_root,
            target_repo=target_repo,
            is_real_fork=is_real_fork and args.mode != "dogfood-self",
            baseline_cycles=baseline_cycles if args.mode != "dogfood-self" else 0,
            target_override=args.target,
            issue_number=str(args.issue_number).strip(),
            dry_run=args.dry_run or os.environ.get("OSM_DRY_RUN", "true").lower() == "true",
            max_turns=max(1, args.max_turns),
            max_stagnant_attempts=max(1, args.max_stagnant_attempts),
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            cfg_hops=cfg_hops,
            cfg_max_nodes=cfg_max_nodes,
        )
        _write_json_out(args.out_json, payload)
        print(json.dumps(payload, indent=2))
        return rc

    if args.only_gate:
        res = run_custom_gate(
            args.only_gate,
            source_root=source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=cfg_hops,
            max_blast_radius_nodes=cfg_max_nodes,
            baseline_runtime_cycles=baseline_cycles,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    def _run_checks(generation: int) -> tuple[list[dict], dict]:
        rt = WayflowMaintainerRuntime(generation=generation)
        state, adapter = rt.build_sample_tool_and_run(
            codegraph_fn=lambda query: {"query": query, "status": "ok", "generation": generation},
            query="FlowExecutionState serialize deserialize",
        )
        gates = evaluate_all_gates(
            source_root=source_root,
            mcp_bin=mcp_bin,
            receipt_out=receipt_out,
            hops=cfg_hops,
            max_blast_radius_nodes=cfg_max_nodes,
            baseline_runtime_cycles=baseline_cycles,
        )
        receipt = next(
            (g["codegraph_receipt"] for g in gates if "codegraph_receipt" in g), None
        )
        codegraph_ok = True if receipt is None else bool(receipt.get("passed", False))
        summary = {
            "project": "wayflow",
            "mode": args.mode,
            "generation": generation,
            "adapter_backend": adapter.backend,
            "adapter_version": adapter.version,
            "conversation_id": state.conversation_id,
            "llm_provider": rt.llm_config.to_summary(),
            "mcp_live": mcp_bin is not None,
            "codegraph_passed": codegraph_ok,
            "codegraph_receipt": receipt,
            "custom_gates": [
                {k: v for k, v in g.items() if k != "codegraph_receipt"} for g in gates
            ],
            "all_passed": all(g["passed"] for g in gates) and codegraph_ok,
        }
        return gates, summary

    if args.mode == "rebuild-and-rerun":
        last_summary: dict = {}

        def _build(_drift) -> None:  # type: ignore[no-untyped-def]
            if fork_dir and (fork_dir / "wayflowcore").is_dir():
                install_fork_into_venv(
                    venv_dir=REPO_ROOT / ".dogfood-venv",
                    package_dir=fork_dir / "wayflowcore",
                    editable=True,
                )

        def _rerun(gen: int) -> tuple[bool, str]:
            nonlocal last_summary
            _, last_summary = _run_checks(gen)
            ok = bool(last_summary["all_passed"])
            return ok, "all wayflow gates passed" if ok else "one or more wayflow gates failed"

        result = run_rebuild_and_rerun(
            project="wayflow",
            runtime_name="wayflowcore",
            manifest_path=args.manifest_out,
            fork_dir=fork_dir,
            watched_paths=(
                ["wayflowcore/src", "wayflowcore/pyproject.toml"]
                if fork_dir
                else ["wayflow_maintainer", "rul_codegraph_mcp"]
            ),
            fallback_source_root=REPO_ROOT,
            build_fn=_build if fork_dir else None,
            rerun_fn=_rerun,
            rollback_on_gate_failure=True,
        )
        payload = {"rebuild": result.to_dict(), "summary": last_summary}
        _write_json_out(args.out_json, payload)
        print(json.dumps(payload, indent=2))
        return 0 if result.rerun_passed else 1

    _, summary = _run_checks(0)
    _write_json_out(args.out_json, summary)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
