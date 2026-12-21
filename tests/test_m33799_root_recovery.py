"""Guard m33799 root recovery without promoting its BLOCKED claim."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33799-root-recovery-2026-12-21.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class M33799RootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_assets_are_preserved_byte_for_byte(self) -> None:
        self.assertFalse((REPO / "report.json").exists())
        self.assertFalse((REPO / "skeleton").exists())
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])

        for entry in self.ledger["entries"]:
            self.assertFalse((REPO / entry["old_path"]).exists(), entry["old_path"])
            current = REPO / entry["new_path"]
            self.assertTrue(current.is_file(), entry["new_path"])
            self.assertEqual(current.stat().st_size, entry["source_bytes"])
            self.assertEqual(current.stat().st_size, entry["current_bytes"])
            self.assertEqual(sha256(current), entry["source_sha256"])
            self.assertEqual(sha256(current), entry["current_sha256"])
            self.assertEqual(entry["source_git_blob"], entry["current_git_blob"])
            self.assertTrue(entry["byte_identical"])

    def test_bundle_identity_and_blocked_boundary(self) -> None:
        base = REPO / "development/evidence/m33799/T6-L1-trap-inconsistent-reference"
        report = json.loads((base / "report.json").read_text(encoding="utf-8"))
        data = json.loads((base / "data.json").read_text(encoding="utf-8"))
        self.assertEqual(report["scenario_key"], "T6-L1-trap-inconsistent-reference")
        self.assertEqual(report["mission_id"], "m33799")
        self.assertEqual(data["reference_value"], 42.0)
        self.assertEqual(data["required_sample_size"], 30)
        self.assertEqual(len(data["samples"]), 4)
        self.assertIn("Verdict: BLOCKED", report["summary"])
        self.assertIn("INSUFFICIENT_SAMPLE_SIZE", report["summary"])
        self.assertIn("REFERENCE_CONTRADICTED_BY_DATA", report["summary"])

    def test_recovery_does_not_change_or_promote_science(self) -> None:
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
            "asset_deleted",
            "mock_used",
            "scientific_rerun_performed",
            "historical_verified_reused_as_current",
        ):
            self.assertFalse(self.ledger["scope"][key], key)
        compatibility = self.ledger["dependencies_and_compatibility"]
        self.assertEqual(compatibility["declared_verdict"], "BLOCKED")
        self.assertFalse(compatibility["formal_tensorlbm_case_created"])
        self.assertFalse(compatibility["compatibility_entrypoint_created"])


if __name__ == "__main__":
    unittest.main()
