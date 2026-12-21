# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for the standalone `wayflow-maintainer-agent`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rul_codegraph_mcp.self_rebuild import install_fork_into_venv, run_rebuild_and_rerun
from rul_codegraph_mcp.yaml_lite import load_yaml_file

from .gates import evaluate_all_gates, run_custom_gate
from .osm_mcp_server import OsmMcpServer
from .runtime import WayflowMaintainerRuntime

REPO_ROOT = Path(__file__).resolve().parents[1]
# Documented pre-existing runtime SCC cycles in oracle/wayflow (fc4975e2) wayflowcore/src.
REAL_FORK_BASELINE_CYCLES = 2


def main(argv: list[str] | None = None) -> int:
    cfg = load_yaml_file(REPO_ROOT / "maintainer.yaml")
    cg_cfg = cfg.get("rul_codegraph_mcp") or {}
    cfg_hops = int(cg_cfg.get("blast_radius_hops", 2))
    cfg_max_nodes = int(cg_cfg.get("max_blast_radius_nodes", 1500))

    parser = argparse.ArgumentParser(prog="wayflow_maintainer")
    parser.add_argument(
        "--mode",
        choices=("selfcheck", "rebuild-and-rerun", "codegraph-improve", "mcp-serve"),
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
        print(json.dumps(payload, indent=2))
        return 0 if result.rerun_passed else 1

    _, summary = _run_checks(0)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
