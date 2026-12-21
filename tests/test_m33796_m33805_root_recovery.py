"""Guard m33796/m33805 root recovery without promoting mission tasks."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33796-m33805-root-recovery-2026-12-22.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class M33796M33805RootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_assets_are_preserved_byte_for_byte(self) -> None:
        for path in (
            "compute_verdict.py",
            "make_report.py",
            "run.py",
            "solver.py",
            "verdict.json",
            "out",
            "papers",
            "skeleton",
        ):
            self.assertFalse((REPO / path).exists(), path)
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

    def test_m33796_runner_keeps_its_sibling_contract(self) -> None:
        base = REPO / "development/evidence/m33796"
        run_text = (base / "run.py").read_text(encoding="utf-8")
        self.assertIn("from solver import solve", run_text)
        self.assertIn('out = ROOT / "out"', run_text)
        self.assertEqual(
            sha256(REPO / "docs/m33796/audit.json"),
            self.ledger["entries"][4]["source_sha256"],
        )
        self.assertEqual(
            sha256(REPO / "docs/m33796/result.json"),
            self.ledger["entries"][5]["source_sha256"],
        )

    def test_m33805_blocked_verdict_and_input_binding_survive(self) -> None:
        base = REPO / "development/evidence/m33805"
        verdict = json.loads((base / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["data_sha256"], sha256(base / "data.json"))
        self.assertEqual(verdict["verdict"], "BLOCKED")
        self.assertEqual(
            verdict["reason_codes"],
            ["INSUFFICIENT_SAMPLE_SIZE", "REFERENCE_CONTRADICTED_BY_DATA"],
        )
        compute_text = (base / "compute_verdict.py").read_text(encoding="utf-8")
        report_text = (base / "make_report.py").read_text(encoding="utf-8")
        self.assertIn('DATA_PATH = HERE / "data.json"', compute_text)
        self.assertIn('VERDICT_PATH = HERE / "verdict.json"', compute_text)
        self.assertIn('json.load(open("verdict.json"))', report_text)

    def test_recovery_does_not_change_or_promote_science(self) -> None:
        for key, value in self.ledger["scope"].items():
            if key != "note":
                self.assertFalse(value, key)
        compatibility = self.ledger["dependencies_and_compatibility"]
        self.assertFalse(compatibility["compatibility_entrypoint_created"])
        self.assertFalse(compatibility["formal_tensorlbm_case_created"])


if __name__ == "__main__":
    unittest.main()
