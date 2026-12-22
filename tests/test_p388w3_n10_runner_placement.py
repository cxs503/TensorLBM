"""Static governance checks for the p388w3-n10 runner placement."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/p388w3-n10-two-level-runner-placement-2026-12-22.json"


class P388RunnerPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text())
        cls.entry = cls.ledger["entries"][0]
        cls.new_path = REPO / cls.entry["new_path"]

    def test_old_scripts_path_is_retired(self) -> None:
        self.assertFalse((REPO / self.entry["old_path"]).exists())
        self.assertTrue(self.new_path.is_file())

    def test_candidate_checksum_matches_ledger(self) -> None:
        digest = hashlib.sha256(self.new_path.read_bytes()).hexdigest()
        self.assertEqual(digest, self.entry["candidate"]["sha256"])

    def test_tracked_consumer_uses_formal_case_path(self) -> None:
        consumer = (REPO / "tests/test_p388w3_n10_two_level_gates.py").read_text()
        self.assertIn("benchmarks/two_level_static_refinement", consumer)
        self.assertNotIn('ROOT / "scripts" / "p388w3_n10_two_level_gates.py"', consumer)

    def test_scientific_status_remains_unaccepted(self) -> None:
        scope = self.ledger["scope"]
        self.assertFalse(scope["scientific_rerun_performed"])
        self.assertEqual(
            scope["current_acceptance"],
            "not_accepted_pending_dependency_complete_current_run",
        )
        self.assertFalse(scope["numerical_algorithm_changed"])
        self.assertFalse(scope["thresholds_changed"])


if __name__ == "__main__":
    unittest.main()
