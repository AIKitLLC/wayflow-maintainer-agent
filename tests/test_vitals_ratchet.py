# Copyright 2026 AI Kit LLC.
# Licensed under the Apache License, Version 2.0.
"""Tests for the 20-Vital Multi-Level Weighted Axis Scorecard and monotonic CI ratchet."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wayflow_maintainer.vitals_ratchet import (
    AXIS_LABELS,
    LEVEL_LABELS,
    VITAL_DEFINITIONS,
    evaluate_candidate,
    evaluate_ratchet,
    render_markdown_summary,
    simulate_prefix_cache_hit_rate,
)


class TestVitalsRatchet(unittest.TestCase):
    def test_weights_sum_to_one(self) -> None:
        self.assertEqual(len(VITAL_DEFINITIONS), 20)
        self.assertAlmostEqual(sum(v.weight for v in VITAL_DEFINITIONS), 1.0, places=6)
        self.assertAlmostEqual(sum(w for _, w in AXIS_LABELS.values()), 1.0, places=6)
        self.assertAlmostEqual(sum(w for _, w in LEVEL_LABELS.values()), 1.0, places=6)

    def test_40_turn_kv_prefix_cache_simulation_exceeds_95_pct(self) -> None:
        hit_pct, dedup_refs = simulate_prefix_cache_hit_rate(turns=40)
        self.assertGreaterEqual(hit_pct, 95.0, f"Expected V05 >= 95.0%, got {hit_pct}%")
        self.assertGreater(dedup_refs, 0)

    def test_evaluate_candidate_and_ratchet_guards(self) -> None:
        candidate = evaluate_candidate(REPO_ROOT, run_label="test-wave5", commit_sha="deadbeef")
        by_id = {v["id"]: v["score"] for v in candidate["vitals"]}
        self.assertGreaterEqual(by_id["V05"], 95.0)
        self.assertEqual(by_id["V12"], 100.0)
        self.assertEqual(by_id["V17"], 100.0)
        self.assertEqual(by_id["V18"], 100.0)

        baseline = copy.deepcopy(candidate)
        baseline["composite_score"] = round(candidate["composite_score"] - 5.0, 2)
        ok_verdict = evaluate_ratchet(baseline, candidate)
        self.assertTrue(ok_verdict["passed"], ok_verdict["violations"])

        bad_v05 = copy.deepcopy(candidate)
        for v in bad_v05["vitals"]:
            if v["id"] == "V05":
                v["score"] = 90.0
        self.assertFalse(evaluate_ratchet(baseline, bad_v05)["passed"])

        bad_v12 = copy.deepcopy(candidate)
        for v in bad_v12["vitals"]:
            if v["id"] == "V12":
                v["score"] = 80.0
        self.assertFalse(evaluate_ratchet(baseline, bad_v12)["passed"])

        bad_comp = copy.deepcopy(candidate)
        bad_comp["composite_score"] = round(baseline["composite_score"] - 1.0, 2)
        self.assertFalse(evaluate_ratchet(baseline, bad_comp)["passed"])

        bad_sec = copy.deepcopy(candidate)
        for v in bad_sec["vitals"]:
            if v["id"] == "V17":
                v["score"] = 80.0
        self.assertFalse(evaluate_ratchet(baseline, bad_sec)["passed"])

        md = render_markdown_summary(candidate, ok_verdict)
        self.assertIn("WayFlow 20-Vital Scorecard", md)
        self.assertIn("`V05`", md)
        self.assertIn("`V12`", md)

    def test_saved_vitals_files_pass_ratchet_if_present(self) -> None:
        base_path = REPO_ROOT / "triage-state" / "vitals-baseline.json"
        live_path = REPO_ROOT / "triage-state" / "vitals.json"
        if base_path.is_file() and live_path.is_file():
            baseline = json.loads(base_path.read_text(encoding="utf-8"))
            live = json.loads(live_path.read_text(encoding="utf-8"))
            verdict = evaluate_ratchet(baseline, live)
            self.assertTrue(verdict["passed"], verdict["violations"])


if __name__ == "__main__":
    unittest.main()
