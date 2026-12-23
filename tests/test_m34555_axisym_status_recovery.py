"""Governance checks for the PR #3719 concurrent recovery."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConcurrentM34555AxisymStatusRecoveryTests(unittest.TestCase):
    def test_case_is_registered_as_pending_without_result(self) -> None:
        case_dir = ROOT / "benchmarks/pending/axisym_scalar_verification"
        notice = (case_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("formal **pending** Benchmark intake", notice)
        self.assertIn("not a verified case", " ".join(notice.split()))
        self.assertFalse((case_dir / "result.json").exists())

        status = json.loads((ROOT / "benchmarks/STATUS_LEDGER.json").read_text(encoding="utf-8"))
        self.assertEqual(status["counts"]["pending_dirs"], 67)
        self.assertEqual(status["violations"]["hard"], [])
        entry = next(row for row in status["cases"] if row["case"] == "axisym_scalar_verification")
        self.assertTrue(entry["readme"])
        self.assertFalse(entry["result_json"])
        self.assertEqual(entry["machine"], "unknown")

    def test_negative_control_is_not_masked_and_predicate_is_retained(self) -> None:
        path = ROOT / "tests/test_scalar_axisym_verification.py"
        source = path.read_text(encoding="utf-8")
        self.assertNotIn("pytest.mark.xfail", source)
        tree = ast.parse(source)
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "test_f_negative_control_reversed_source"
        )
        assertions = [node for node in ast.walk(function) if isinstance(node, ast.Assert)]
        self.assertEqual(len(assertions), 1)
        predicate = assertions[0].test
        self.assertIsInstance(predicate, ast.Compare)
        self.assertIsInstance(predicate.ops[0], ast.GtE)
        self.assertEqual(ast.literal_eval(predicate.comparators[0]), 1e-2)

    def test_threshold_conflict_remains_disclosed_not_silently_changed(self) -> None:
        runner = (ROOT / "benchmarks/pending/axisym_scalar_verification/run_p491.py").read_text(
            encoding="utf-8"
        )
        tests = (ROOT / "tests/test_scalar_axisym_verification.py").read_text(encoding="utf-8")
        notice = (ROOT / "benchmarks/pending/axisym_scalar_verification/README.md").read_text(
            encoding="utf-8"
        )
        self.assertIn('"pass": mass_drift <= 1e-12', runner)
        self.assertGreaterEqual(tests.count("<= 1e-3"), 3)
        self.assertIn("unresolved acceptance-definition conflict", notice)


if __name__ == "__main__":
    unittest.main()
