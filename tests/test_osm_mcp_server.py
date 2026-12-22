# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for inbound stdio JSON-RPC 2.0 `OsmMcpServer` (6 canonical `osm.*` tools)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wayflow_maintainer.osm_mcp_server import OSM_TOOLS, OsmMcpServer


class TestOsmMcpServer(unittest.TestCase):
    def test_exposes_six_canonical_tools_and_handles_stdio(self) -> None:
        expected = {
            "osm.list_pairs",
            "osm.detect_drift",
            "osm.run_dogfood_selfcheck",
            "osm.self_rebuild_rerun",
            "osm.cross_compare",
            "osm.query_lessons",
        }
        self.assertEqual({t["name"] for t in OSM_TOOLS}, expected)

        server = OsmMcpServer(REPO_ROOT)
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "runtime-manifest.json"
            lessons = Path(td) / "lessons.json"
            lessons.write_text(
                json.dumps(
                    {
                        "lessons": [
                            {"lesson_id": "LESSON-1", "problem_id": "PROB-ALL-PERSISTENCE-ASYMMETRY"},
                            {"lesson_id": "LESSON-2", "problem_id": "PROB-PY-IMPORT-CYCLE"},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "osm.list_pairs", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "osm.detect_drift", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "osm.run_dogfood_selfcheck", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "osm.self_rebuild_rerun", "arguments": {"manifest_path": str(manifest)}},
                },
                {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "osm.cross_compare", "arguments": {}}},
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "osm.query_lessons", "arguments": {"problem_prefix": "PROB-PY-", "lessons_path": str(lessons)}},
                },
            ]
            stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\nnot-json\n")
            stdout = io.StringIO()
            server.serve_stdio(stdin=stdin, stdout=stdout)

            responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
            self.assertEqual(len(responses), 9)  # 8 id'd responses + 1 parse error
            self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "wayflow-maintainer-agent")
            self.assertEqual(len(responses[1]["result"]["tools"]), 6)
            self.assertEqual(responses[2]["result"]["structuredContent"]["pairs"][0]["fork_repo"], "AIKitLLC/wayflow")
            self.assertTrue(responses[4]["result"]["structuredContent"]["all_passed"])
            self.assertEqual(responses[5]["result"]["structuredContent"]["generation_after"], 1)
            self.assertEqual(responses[6]["result"]["structuredContent"]["vital_gate_count"], 12)
            self.assertEqual(responses[7]["result"]["structuredContent"]["count"], 1)
            self.assertEqual(responses[8]["error"]["code"], -32700)


if __name__ == "__main__":
    unittest.main()
