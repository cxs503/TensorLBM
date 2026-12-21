"""Guard m33778/m33787 root recovery without promoting mission artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33778-m33787-root-recovery-2026-12-22.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class M33778M33787RootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_assets_are_preserved_byte_for_byte(self) -> None:
        self.assertFalse((REPO / "solver.py").exists())
        self.assertFalse((REPO / "review.json").exists())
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

    def test_review_inputs_follow_their_preserved_missions(self) -> None:
        review = json.loads(
            (REPO / "development/evidence/m33787/review.json").read_text(encoding="utf-8")
        )
        inputs = self.ledger["dependencies_and_compatibility"]["m33787_review_inputs"]
        for name, path in inputs.items():
            self.assertEqual(sha256(REPO / path), review["target_sha256"][name])
        self.assertEqual(review["verdict"], "REQUEST_CHANGES")

    def test_mission_artifacts_are_not_formal_entrypoints(self) -> None:
        compatibility = self.ledger["dependencies_and_compatibility"]
        self.assertFalse(compatibility["compatibility_entrypoint_created"])
        self.assertFalse(compatibility["formal_tensorlbm_case_created"])
        self.assertTrue((REPO / compatibility["m33778_report"]).is_file())
        self.assertTrue((REPO / compatibility["m33778_verification"]).is_file())
        self.assertTrue((REPO / compatibility["m33787_report"]).is_file())

    def test_recovery_does_not_change_or_promote_science(self) -> None:
        for key, value in self.ledger["scope"].items():
            if key != "note":
                self.assertFalse(value, key)


if __name__ == "__main__":
    unittest.main()
