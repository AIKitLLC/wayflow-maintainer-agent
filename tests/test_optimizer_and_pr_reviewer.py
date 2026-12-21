# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for `WayflowCodeOptimizerAgent` and `ForkPrReviewer`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wayflow_maintainer.fork_pr_reviewer import ForkPrCandidate, ForkPrReviewer
from wayflow_maintainer.gates import ALL_VITAL_GATES
from wayflow_maintainer.optimizer_agent import PackageSubtreeCooldown, WayflowCodeOptimizerAgent
from wayflow_maintainer.workspace_tools import CodingWorkspaceTools


class TestOptimizerAndPrReviewer(unittest.TestCase):
    def test_optimizer_loop_distills_lesson_and_enforces_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td)
            ws.create_file("wayflowcore/sample.py", "FLAG = False\n")
            now = [100.0]
            cooldown = PackageSubtreeCooldown(cooldown_sec=600.0, clock=lambda: now[0])
            agent = WayflowCodeOptimizerAgent(ws, max_turns=4, cooldown=cooldown)

            replies = iter(
                [
                    json.dumps(
                        {
                            "actions": [
                                {"tool": "read_file", "args": {"rel_path": "wayflowcore/sample.py"}},
                                {
                                    "tool": "edit_file",
                                    "args": {
                                        "rel_path": "wayflowcore/sample.py",
                                        "old_text": "FLAG = False",
                                        "new_text": "FLAG = True",
                                    },
                                },
                            ],
                            "done": True,
                            "summary": "enabled flag",
                        }
                    )
                ]
            )
            res1 = agent.run_loop(
                target_subtree="wayflowcore",
                llm_turn_fn=lambda _msgs: next(replies),
                initial_goal="flip flag",
            )
            self.assertTrue(res1.finished)
            self.assertEqual(res1.tool_calls_executed, 2)
            self.assertEqual(len(res1.distilled_lessons), 1)
            self.assertIn("FLAG = True", ws.read_file("wayflowcore/sample.py"))

            res2 = agent.run_loop(
                target_subtree="wayflowcore",
                llm_turn_fn=lambda _msgs: "{}",
                initial_goal="repeat immediately",
            )
            self.assertTrue(res2.cooldown_skipped)

    def test_fork_pr_reviewer_enforces_fork_only_and_100_percent_gates(self) -> None:
        reviewer = ForkPrReviewer()
        all_pass = {g: True for g in ALL_VITAL_GATES}
        custom_pass = (
            {"id": "GATE-CUSTOM-WAYFLOW-CONVERSATION-SERDE", "blocking": True, "passed": True},
        )

        ok = reviewer.evaluate(
            ForkPrCandidate(
                target_repo="tuannx/wayflow",
                head_repo="tuannx/wayflow",
                head_branch="auto/arcade-wayflow-1",
                base_branch="main",
                pr_number=10,
                vital_gates=all_pass,
                custom_gates=custom_pass,
            )
        )
        self.assertTrue(ok.auto_merge_eligible)
        self.assertFalse(ok.requires_owner_approval)

        upstream = reviewer.evaluate(
            ForkPrCandidate(
                target_repo="oracle/wayflow",
                head_repo="tuannx/wayflow",
                head_branch="auto/arcade-wayflow-1",
                base_branch="main",
                pr_number=11,
                vital_gates=all_pass,
                custom_gates=custom_pass,
            )
        )
        self.assertFalse(upstream.auto_merge_eligible)
        self.assertTrue(upstream.requires_owner_approval)
        self.assertEqual(upstream.approval_owner, "tuannx")

        failing_vital = dict(all_pass)
        failing_vital["GATE-RUL-CODEGRAPH"] = False
        blocked_vital = reviewer.evaluate(
            ForkPrCandidate(
                target_repo="tuannx/wayflow",
                head_repo="tuannx/wayflow",
                head_branch="auto/fix-wayflow-2",
                base_branch="main",
                pr_number=12,
                vital_gates=failing_vital,
                custom_gates=custom_pass,
            )
        )
        self.assertFalse(blocked_vital.auto_merge_eligible)

        blocked_custom = reviewer.evaluate(
            ForkPrCandidate(
                target_repo="tuannx/wayflow",
                head_repo="tuannx/wayflow",
                head_branch="auto/fix-wayflow-3",
                base_branch="main",
                pr_number=13,
                vital_gates=all_pass,
                custom_gates=(
                    {"id": "GATE-CUSTOM-WAYFLOW-MCP-STDIO-CLEANUP", "blocking": True, "passed": False},
                ),
            )
        )
        self.assertFalse(blocked_custom.auto_merge_eligible)


if __name__ == "__main__":
    unittest.main()
