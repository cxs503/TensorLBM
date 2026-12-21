"""Guard the m33753 papers-root recovery without accepting draft claims."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33753-papers-root-recovery-2026-12-21.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class M33753PapersRootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_incoming_papers_root_is_retired_byte_for_byte(self) -> None:
        self.assertFalse((REPO / "papers").exists())
        self.assertEqual(self.ledger["retired_top_level_directories"], ["papers"])
        self.assertEqual(len(self.ledger["entries"]), 1)

        entry = self.ledger["entries"][0]
        self.assertFalse((REPO / entry["old_path"]).exists())
        current = REPO / entry["new_path"]
        self.assertTrue(current.is_file())
        self.assertEqual(current.stat().st_size, entry["source_bytes"])
        self.assertEqual(current.stat().st_size, entry["current_bytes"])
        self.assertEqual(sha256(current), entry["source_sha256"])
        self.assertEqual(sha256(current), entry["current_sha256"])
        self.assertEqual(entry["source_git_blob"], entry["current_git_blob"])
        self.assertTrue(entry["byte_identical"])

    def test_only_active_consumer_uses_the_archived_path(self) -> None:
        checker = (REPO / "tools/evidence_check.py").read_text(encoding="utf-8")
        self.assertNotIn(' / "papers" / ', checker)
        self.assertIn(' / "development"', checker)
        self.assertIn(' / "m33753"', checker)
        self.assertIn("do not validate the manuscript's scientific", checker)

    def test_recovery_does_not_claim_scientific_acceptance(self) -> None:
        scope = self.ledger["scope"]
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
            "asset_deleted",
            "mock_used",
            "scientific_rerun_performed",
            "historical_verified_reused_as_current",
        ):
            self.assertFalse(scope[key], key)
        self.assertTrue(self.ledger["dependencies_and_compatibility"]["formal_case_unchanged"])
        self.assertEqual(
            self.ledger["dependencies_and_compatibility"]["missing_runtime_dependency"],
            "artifacts/cavity-re1000/results.json",
        )


if __name__ == "__main__":
    unittest.main()
