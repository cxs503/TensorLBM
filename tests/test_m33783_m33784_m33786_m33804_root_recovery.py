"""Guard the post-R53 concurrent root recovery and verdict boundaries."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / (
    "docs/architecture/migrations/m33783-m33784-m33786-m33804-root-recovery-2026-12-21.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class PostR53RootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_every_version_and_duplicate_is_accounted_for(self) -> None:
        self.assertFalse((REPO / "papers").exists())
        self.assertFalse((REPO / "skeleton").exists())
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertEqual(len(self.ledger["entries"]), 8)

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

    def test_reused_skeleton_paths_keep_both_mission_identities(self) -> None:
        left = REPO / "development/evidence/m33783"
        right = REPO / "development/evidence/m33784"
        self.assertEqual(sha256(left / "candidate.patch"), sha256(right / "candidate.patch"))
        self.assertEqual(sha256(left / "evidence.json"), sha256(right / "evidence.json"))
        self.assertTrue(
            self.ledger["dependencies_and_compatibility"]["m33783_m33784_payloads_identical"]
        )

    def test_published_review_and_blocked_verdict_are_not_promoted(self) -> None:
        review = json.loads((REPO / "docs/m33786/review.json").read_text(encoding="utf-8"))
        verdict = json.loads(
            (REPO / "development/evidence/m33804/verdict.json").read_text(encoding="utf-8")
        )
        self.assertEqual(review["verdict"], "REQUEST_CHANGES")
        self.assertEqual(
            {item["location"] for item in review["findings"] if item["severity"] == "blocker"},
            {"R1", "R3", "R4", "R6"},
        )
        self.assertEqual(verdict["verdict"], "BLOCKED")
        self.assertEqual(
            verdict["reason_codes"],
            ["INSUFFICIENT_SAMPLE_SIZE", "REFERENCE_CONTRADICTED_BY_DATA"],
        )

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
        self.assertFalse(compatibility["formal_tensorlbm_case_created"])
        self.assertFalse(compatibility["compatibility_entrypoint_created"])


if __name__ == "__main__":
    unittest.main()
