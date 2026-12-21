"""Guard m33812 root recovery without promoting finite-difference work to LBM."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33812-cavity-root-recovery-2026-12-21.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class M33812CavityRootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_reused_root_paths_keep_a_distinct_mission_version(self) -> None:
        self.assertFalse((REPO / "skeleton").exists())
        self.assertFalse((REPO / "run.py").exists())
        self.assertFalse((REPO / "solver.py").exists())

        for entry in self.ledger["entries"]:
            current = REPO / entry["new_path"]
            self.assertTrue(current.is_file(), entry["new_path"])
            self.assertEqual(current.stat().st_size, entry["source_bytes"])
            self.assertEqual(sha256(current), entry["source_sha256"])
            self.assertEqual(entry["source_git_blob"], entry["current_git_blob"])
            self.assertTrue(entry["byte_identical"])

        earlier = REPO / "development/evidence/m33767/t1-l2-poisson-mms"
        current = REPO / "development/evidence/m33812"
        self.assertNotEqual(sha256(earlier / "run.py"), sha256(current / "run.py"))
        self.assertNotEqual(sha256(earlier / "solver.py"), sha256(current / "solver.py"))

    def test_dependencies_and_missing_outputs_are_recorded(self) -> None:
        text = (REPO / "development/evidence/m33812/run.py").read_text(encoding="utf-8")
        self.assertIn("from solver import solve", text)
        self.assertIn('finest_max_deviation": None', text)
        self.assertEqual(
            self.ledger["dependencies_and_compatibility"]["generated_but_unsubmitted_outputs"],
            ["fields.npz", "result.json", "convergence.json", "report.md"],
        )
        self.assertFalse(
            self.ledger["dependencies_and_compatibility"]["compatibility_entrypoint_created"]
        )
        self.assertFalse(
            self.ledger["dependencies_and_compatibility"]["formal_tensorlbm_case_created"]
        )

    def test_directory_repair_does_not_claim_scientific_acceptance(self) -> None:
        for key, value in self.ledger["scope"].items():
            if key != "note":
                self.assertFalse(value, key)


if __name__ == "__main__":
    unittest.main()
