# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for the standalone `wayflow` self-dogfooding maintainer."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rul_codegraph_mcp.self_rebuild import run_rebuild_and_rerun
from wayflow_maintainer.gates import (
    ALL_VITAL_GATES,
    EXTENDED_BLOCKING_GATES,
    GATE_IMPORT_ACYCLIC,
    GATE_MCP_CLEANUP,
    GATE_SERDE,
    check_conversation_serde,
    check_mcp_stdio_cleanup,
    check_runtime_import_acyclic,
)
from wayflow_maintainer.runtime import (
    WayflowMaintainerRuntime,
    deserialize_conversation_state,
    serialize_conversation_state,
)


class TestWayflowMaintainer(unittest.TestCase):
    def test_gate_catalog_counts(self) -> None:
        self.assertEqual(len(ALL_VITAL_GATES), 12)
        self.assertEqual(len(EXTENDED_BLOCKING_GATES), 2)

    def test_conversation_serde_gate_passes(self) -> None:
        res = check_conversation_serde()
        self.assertEqual(res["id"], GATE_SERDE)
        self.assertTrue(res["passed"], res["detail"])

    def test_mcp_stdio_cleanup_gate_passes(self) -> None:
        mcp_bin = os.path.expanduser("~/.local/bin/rulite-mcp")
        res = check_mcp_stdio_cleanup(mcp_bin if Path(mcp_bin).is_file() else None)
        self.assertEqual(res["id"], GATE_MCP_CLEANUP)
        self.assertTrue(res["passed"], res["detail"])

    def test_runtime_import_acyclic_and_ignores_type_checking(self) -> None:
        mcp_bin = os.path.expanduser("~/.local/bin/rulite-mcp")
        res = check_runtime_import_acyclic(
            REPO_ROOT,
            mcp_bin=mcp_bin if Path(mcp_bin).is_file() else None,
        )
        self.assertEqual(res["id"], GATE_IMPORT_ACYCLIC)
        self.assertTrue(res["passed"], res["detail"])

        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "cycled"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "a.py").write_text("from cycled import b\n", encoding="utf-8")
            (pkg / "b.py").write_text("from cycled import a\n", encoding="utf-8")
            bad = check_runtime_import_acyclic(td)
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["after"], 1)

        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "tc_only"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "a.py").write_text(
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from tc_only import b\n",
                encoding="utf-8",
            )
            (pkg / "b.py").write_text("from tc_only import a\n", encoding="utf-8")
            good = check_runtime_import_acyclic(td)
            self.assertTrue(good["passed"])
            self.assertEqual(good["after"], 0)

    def test_selfhost_runtime_and_state_roundtrip(self) -> None:
        rt = WayflowMaintainerRuntime(generation=1)
        self.assertEqual(rt.llm_config.provider, "meta-model-api")
        self.assertEqual(rt.llm_config.default_model, "muse-ember-1.1")
        self.assertEqual(rt.llm_config.base_url, "https://api.meta.ai/v1")
        self.assertEqual(rt.llm_config.max_output_tokens, 262_144)
        self.assertTrue(rt.llm_config.omit_json_object_response_format)
        state, adapter = rt.build_sample_tool_and_run(
            codegraph_fn=lambda query: {"query": query, "affected": 3},
            query="FlowExecutionState",
        )
        self.assertIn(adapter.backend, ("wayflowcore", "wayflowcore-compat"))
        raw = serialize_conversation_state(state)
        restored = deserialize_conversation_state(raw)
        self.assertEqual(serialize_conversation_state(restored), raw)
        self.assertEqual(restored.generation, 1)
        self.assertEqual(restored.tool_outputs["rul_codegraph_blast_radius"]["affected"], 3)

    def test_rebuild_and_rerun_advances_generation_and_rolls_back_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "wayflowcore" / "src"
            src.mkdir(parents=True)
            (src / "agent.py").write_text("VERSION = '1'\n", encoding="utf-8")
            manifest = root / "runtime-manifest.json"
            r1 = run_rebuild_and_rerun(
                project="wayflow",
                runtime_name="wayflowcore",
                manifest_path=manifest,
                fork_dir=root,
                watched_paths=["wayflowcore/src"],
                fallback_source_root=None,
                build_fn=None,
                rerun_fn=lambda g: (check_conversation_serde()["passed"], f"gen-{g}"),
            )
            self.assertTrue(r1.rebuilt)
            self.assertEqual(r1.generation_after, 1)

            (src / "agent.py").write_text("VERSION = '2'\n", encoding="utf-8")
            r2 = run_rebuild_and_rerun(
                project="wayflow",
                runtime_name="wayflowcore",
                manifest_path=manifest,
                fork_dir=root,
                watched_paths=["wayflowcore/src"],
                fallback_source_root=None,
                build_fn=None,
                rerun_fn=lambda _g: (False, "simulated gate regression"),
                rollback_on_gate_failure=True,
            )
            self.assertTrue(r2.rolled_back)
            self.assertEqual(r2.status, "rolled-back")
            self.assertEqual(r2.generation_after, 1)
            loaded = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(loaded["generation"], 1)


if __name__ == "__main__":
    unittest.main()
