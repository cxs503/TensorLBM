"""Guard the concurrent loose-root recovery without promoting mission claims."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33767-m33782-m33800-root-recovery-2026-12-21.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class ConcurrentLooseRootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_every_incoming_asset_is_preserved_byte_for_byte(self) -> None:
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

    def test_duplicate_provenance_and_sibling_imports_are_intact(self) -> None:
        base = REPO / "development/evidence/m33767/t1-l2-poisson-mms"
        self.assertEqual(sha256(base / "run.py"), sha256(base / "skeleton/run.py"))
        self.assertEqual(sha256(base / "solver.py"), sha256(base / "skeleton/solver.py"))
        self.assertEqual(sha256(base / "result.json"), sha256(REPO / "docs/m33767/result.json"))
        self.assertIn("from solver import analytic, solve", (base / "run.py").read_text())
        self.assertIn(
            "from solver import analytic, solve",
            (base / "skeleton/run.py").read_text(),
        )

    def test_published_note_points_to_archive_and_marks_ownership(self) -> None:
        text = (REPO / "docs/m33767/README.md").read_text(encoding="utf-8")
        self.assertIn("development/evidence/m33767/t1-l2-poisson-mms/run.py", text)
        self.assertIn("TensorLBM solver capability or a registered LBM Benchmark", text)
        self.assertIn("not counted as a current TensorLBM scientific acceptance", text)

    def test_recovery_does_not_change_or_promote_science(self) -> None:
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
        self.assertFalse(
            self.ledger["dependencies_and_compatibility"]["formal_tensorlbm_case_created"]
        )
        verdict = json.loads(
            (REPO / "development/evidence/m33800/verdict.json").read_text(encoding="utf-8")
        )
        self.assertEqual(verdict["verdict"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
