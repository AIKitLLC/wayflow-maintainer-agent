# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Deterministic Tool-Schema <-> Prompt <-> Dispatcher <-> Repo-Context parity tests."""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wayflow_maintainer.__main__ import _run_optimizer_mode
from wayflow_maintainer.optimizer_agent import (
    TOOL_SCHEMAS,
    WayflowCodeOptimizerAgent,
    build_static_system_prompt,
)
from wayflow_maintainer.workspace_tools import CodingWorkspaceTools


def _parse_prompt_tool_schemas(prompt: str) -> dict[str, tuple[list[str], set[str]]]:
    pattern = re.compile(r"^- ([a-z_]+): .*? required=(\[.*?\]) args=(\{.*\})$", re.MULTILINE)
    parsed: dict[str, tuple[list[str], set[str]]] = {}
    for match in pattern.finditer(prompt):
        name, req_raw, args_raw = match.group(1), match.group(2), match.group(3)
        parsed[name] = (list(json.loads(req_raw)), set(json.loads(args_raw).keys()))
    return parsed


class TestToolAndContextParity(unittest.TestCase):
    def test_prompt_schemas_match_dispatcher_and_signatures_1_to_1(self) -> None:
        prompt = build_static_system_prompt()
        self.assertEqual(prompt, build_static_system_prompt())

        parsed = _parse_prompt_tool_schemas(prompt)
        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td)
            agent = WayflowCodeOptimizerAgent(ws)
            dispatcher_tools = set(agent.supported_tool_names())
            schema_tools = set(TOOL_SCHEMAS.keys())
            prompt_tools = set(parsed.keys())

            self.assertEqual(prompt_tools, schema_tools)
            self.assertEqual(prompt_tools, dispatcher_tools)
            self.assertEqual(len(prompt_tools), 17)
            self.assertTrue(set(ws.tool_names()).issubset(dispatcher_tools))

            # Every documented arg key on each workspace tool must exist on the real method.
            dispatcher = agent._build_dispatcher()
            for tool_name in ws.tool_names():
                sig = inspect.signature(getattr(ws, tool_name))
                sig_params = set(sig.parameters.keys())
                req_args, doc_args = parsed[tool_name]
                self.assertTrue(
                    doc_args.issubset(sig_params),
                    f"{tool_name}: prompt args {sorted(doc_args - sig_params)} not in signature",
                )
                for p_name, param in sig.parameters.items():
                    if param.default is inspect.Parameter.empty:
                        self.assertIn(p_name, req_args, f"{tool_name}: missing required {p_name}")
                        self.assertIn(p_name, doc_args, f"{tool_name}: missing arg doc {p_name}")

            # Every codegraph + finish tool signature matches documented args.
            for tool_name in ("graph_blast_radius", "graph_lookup", "semantic_search", "finish"):
                sig = inspect.signature(dispatcher[tool_name])
                _, doc_args = parsed[tool_name]
                self.assertEqual(doc_args, set(sig.parameters.keys()), tool_name)

    def test_static_prompt_context_and_zero_stale_references(self) -> None:
        prompt = build_static_system_prompt()
        for expected in (
            "oracle/wayflow",
            "READ-ONLY",
            "upstream_automation: false",
            "AIKitLLC/wayflow",
            "AIKitLLC/wayflow-maintainer-agent",
            "graph_blast_radius",
            "TYPE_CHECKING",
            "3 consecutive non-improving attempts",
        ):
            self.assertIn(expected, prompt)

        # Ensure static prompt contains no timestamps or turn counters.
        self.assertIsNone(re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", prompt))
        self.assertNotIn("CURSOR:", prompt)

        stale_patterns = (
            re.compile(r"muse-ember", re.IGNORECASE),
            re.compile(r"\bMETA_API_KEY\b"),
            re.compile(r"tuannx/agents\b"),
            re.compile(r"tuannx/wayflow\b"),
        )
        ignored_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".dogfood-venv"}
        self_path = Path(__file__).resolve()
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in dirnames if d not in ignored_dirs]
            for fname in filenames:
                fpath = Path(dirpath) / fname
                if fpath.resolve() == self_path:
                    continue
                if fpath.suffix in (".pyc", ".png", ".jpg", ".whl"):
                    continue
                try:
                    text = fpath.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                for pat in stale_patterns:
                    self.assertIsNone(
                        pat.search(text),
                        f"Stale reference {pat.pattern!r} found in {fpath.relative_to(REPO_ROOT)}",
                    )

    def test_codegraph_and_finish_tools_dispatch_cleanly(self) -> None:
        calls: list[tuple[str, dict[str, Any]]] = []

        def _br(query_text: str, k: int = 5, hops: int = 2) -> dict[str, Any]:
            calls.append(("graph_blast_radius", {"query_text": query_text, "k": k, "hops": hops}))
            return {"node_count": 3, "seeds": []}

        def _lk(name: str, exact: bool = False) -> dict[str, Any]:
            calls.append(("graph_lookup", {"name": name, "exact": exact}))
            return {"nodes": [{"name": name}]}

        def _ss(query_text: str, k: int = 5) -> dict[str, Any]:
            calls.append(("semantic_search", {"query_text": query_text, "k": k}))
            return {"hits": [{"id": "py:wayflow_maintainer.runtime"}]}

        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td)
            agent = WayflowCodeOptimizerAgent(
                ws,
                max_turns=3,
                codegraph_tools={
                    "graph_blast_radius": _br,
                    "graph_lookup": _lk,
                    "semantic_search": _ss,
                },
            )
            seen_prompts: list[str] = []
            reply = json.dumps(
                {
                    "actions": [
                        {
                            "tool": "graph_blast_radius",
                            "args": {"query_text": "FlowExecutionState", "k": 3, "hops": 2},
                        },
                        {"tool": "graph_lookup", "args": {"name": "Agent", "exact": True}},
                        {"tool": "semantic_search", "args": {"query_text": "serde", "k": 4}},
                        {"tool": "finish", "args": {"summary": "inspected codegraph"}},
                    ],
                    "done": False,
                    "summary": "",
                }
            )

            def _llm(msgs: list[dict[str, str]]) -> str:
                seen_prompts.append(msgs[0]["content"])
                return reply

            res = agent.run_loop(
                target_subtree="wayflow_maintainer",
                llm_turn_fn=_llm,
                initial_goal="Inspect symbols",
            )
            self.assertTrue(res.finished)
            self.assertEqual(res.summary, "inspected codegraph")
            self.assertEqual(len(calls), 3)
            self.assertEqual(seen_prompts[0], build_static_system_prompt())

    def test_dry_run_vs_missing_api_key_diagnosis_is_honest(self) -> None:
        from unittest.mock import patch

        prev_keys = {
            k: os.environ.get(k)
            for k in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
        }
        fake_test = {"profile": "unittest", "passed": True, "returncode": 0}
        try:
            with patch.object(CodingWorkspaceTools, "run_build_and_test", return_value=fake_test):
                os.environ["DEEPSEEK_API_KEY"] = "-".join(("ds", "test", "placeholder"))
                payload_dry, rc_dry = _run_optimizer_mode(
                    mode="dogfood-self",
                    target_root=REPO_ROOT,
                    target_repo="AIKitLLC/wayflow-maintainer-agent",
                    is_real_fork=False,
                    baseline_cycles=0,
                    target_override="wayflow_maintainer",
                    issue_number="",
                    dry_run=True,
                    max_turns=2,
                    max_stagnant_attempts=2,
                    mcp_bin=None,
                    receipt_out=None,
                    cfg_hops=2,
                    cfg_max_nodes=1500,
                )
                self.assertEqual(rc_dry, 0)
                self.assertEqual(payload_dry["tool_catalog_count"], 17)
                self.assertEqual(
                    payload_dry["optimizer"]["diagnoses"][0]["status"], "diagnosed_dry_run"
                )
                self.assertIn("dry_run=True", payload_dry["optimizer"]["diagnoses"][0]["reason"])

                for k in prev_keys:
                    os.environ.pop(k, None)
                payload_nokey, rc_nokey = _run_optimizer_mode(
                    mode="dogfood-self",
                    target_root=REPO_ROOT,
                    target_repo="AIKitLLC/wayflow-maintainer-agent",
                    is_real_fork=False,
                    baseline_cycles=0,
                    target_override="wayflow_maintainer",
                    issue_number="",
                    dry_run=False,
                    max_turns=2,
                    max_stagnant_attempts=2,
                    mcp_bin=None,
                    receipt_out=None,
                    cfg_hops=2,
                    cfg_max_nodes=1500,
                )
                self.assertEqual(rc_nokey, 0)
                self.assertEqual(
                    payload_nokey["optimizer"]["diagnoses"][0]["status"], "diagnosed_no_llm_key"
                )
                self.assertIn(
                    "No LLM API key", payload_nokey["optimizer"]["diagnoses"][0]["reason"]
                )
        finally:
            for k, val in prev_keys.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val


if __name__ == "__main__":
    unittest.main()
