# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for sandboxed `CodingWorkspaceTools`."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wayflow_maintainer.workspace_tools import (
    CodingWorkspaceTools,
    DiffBudget,
    WorkspaceSecurityError,
)


class TestWorkspaceTools(unittest.TestCase):
    def test_all_nine_tools_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "alpha.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")

            ws = CodingWorkspaceTools(td)
            self.assertEqual(len(ws.tool_names()), 9)

            ws.create_file("pkg/temp.py", "TMP = 1\n")
            self.assertIn("pkg/alpha.py", ws.list_files())
            self.assertIn("pkg/temp.py", ws.list_files())

            hits = ws.search_code("return 'hi'")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["path"], "pkg/alpha.py")

            content = ws.read_file("pkg/alpha.py", start_line=1, end_line=2)
            self.assertIn("def hello", content)

            ws.edit_file("pkg/alpha.py", "'hi'", "'hello'")
            self.assertIn("'hello'", ws.read_file("pkg/alpha.py"))

            ws.move_file("pkg/alpha.py", "pkg/beta.py")
            self.assertIn("pkg/beta.py", ws.list_files())

            ws.delete_file("pkg/beta.py")
            self.assertNotIn("pkg/beta.py", ws.list_files())

            ws.revert_file("pkg/beta.py")
            self.assertNotIn("pkg/beta.py", ws.list_files())
            ws.revert_file("pkg/alpha.py")
            self.assertIn("pkg/alpha.py", ws.list_files())
            self.assertIn("return 'hi'", ws.read_file("pkg/alpha.py"))

            summary = ws.git_diff_summary()
            self.assertIn("pkg/beta.py", summary["touched_files"])

    def test_blocks_path_escape_and_git_access(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td)
            with self.assertRaises(WorkspaceSecurityError):
                ws.read_file("../outside.txt")
            with self.assertRaises(WorkspaceSecurityError):
                ws.read_file("/etc/hosts")
            with self.assertRaises(WorkspaceSecurityError):
                ws.read_file(".git/config")

    def test_enforces_diff_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td, budget=DiffBudget(max_files=1, max_changed_lines=10))
            ws.create_file("a.py", "x = 1\n")
            with self.assertRaises(WorkspaceSecurityError):
                ws.create_file("b.py", "y = 2\n")

    def test_reverts_edit_that_introduces_runtime_import_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = CodingWorkspaceTools(td, enforce_import_acyclicity=True)
            ws.create_file("pkg/__init__.py", "")
            ws.create_file("pkg/a.py", "from pkg import b\n")
            ws.create_file("pkg/b.py", "VALUE = 1\n")
            with self.assertRaises(WorkspaceSecurityError):
                ws.edit_file("pkg/b.py", "VALUE = 1\n", "from pkg import a\nVALUE = 1\n")
            self.assertEqual(ws.read_file("pkg/b.py"), "VALUE = 1")


if __name__ == "__main__":
    unittest.main()
