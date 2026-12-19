"""Guard the m33496/m33497 cavity package placement and provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = (
    REPO
    / "docs/architecture/migrations/m33496-m33497-cavity-papers-root-retirement-2026-12-20.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class CavityPapersRootRetirementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_papers_root_is_retired_and_every_source_file_is_mapped(self) -> None:
        self.assertFalse((REPO / "papers").exists())
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertEqual(len(self.ledger["entries"]), 10)
        self.assertEqual(len({entry["old_path"] for entry in self.ledger["entries"]}), 10)
        self.assertEqual(len({entry["new_path"] for entry in self.ledger["entries"]}), 10)

        for entry in self.ledger["entries"]:
            self.assertFalse((REPO / entry["old_path"]).exists(), entry["old_path"])
            current = REPO / entry["new_path"]
            self.assertTrue(current.is_file(), entry["new_path"])
            self.assertEqual(current.stat().st_size, entry["current_bytes"])
            self.assertEqual(sha256(current), entry["current_sha256"])
            if entry["byte_identical"]:
                self.assertEqual(entry["source_sha256"], entry["current_sha256"])
                self.assertEqual(entry["source_git_blob"], entry["current_git_blob"])

    def test_frozen_figures_match_the_original_mission_manifest(self) -> None:
        owner = REPO / self.ledger["frozen_figures"]["owner"]
        for name, expected in self.ledger["frozen_figures"]["sha256"].items():
            self.assertEqual(sha256(owner / name), expected)

    def test_current_consumers_use_canonical_path_and_history_is_immutable(self) -> None:
        old = "papers/lbm-cavity-ghia-re1000"
        new = "benchmarks/LBM-CAVITY-RE1000-GHIA/t2_grid_convergence"
        for path in self.ledger["compatibility"]["updated_current_consumers"]:
            text = (REPO / path).read_text(encoding="utf-8")
            self.assertIn(new, text, path)
            self.assertNotIn(old, text, path)

        for path in self.ledger["compatibility"]["preserved_historical_records"]:
            self.assertIn(old, (REPO / path).read_text(encoding="utf-8"), path)

    def test_directory_repair_does_not_claim_new_scientific_acceptance(self) -> None:
        self.assertEqual(
            self.ledger["scope"],
            {
                "numerical_algorithm_changed": False,
                "acceptance_threshold_changed": False,
                "scientific_verdict_changed": False,
                "asset_deleted": False,
                "mock_used": False,
                "scientific_rerun_performed": False,
                "historical_lint_boundary_preserved": True,
                "note": "This is a directory and compatibility repair. Historical PASS records are preserved as historical evidence and are not claimed as a new scientific acceptance.",
            },
        )


if __name__ == "__main__":
    unittest.main()
