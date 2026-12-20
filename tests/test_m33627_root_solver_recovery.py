"""Guard the m33627 root-solver regression recovery and provenance."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33627-root-solver-recovery-2026-12-20.json"
MAINTAINED_PYTHON_ROOTS = ("app", "benchmarks", "examples", "scripts", "src", "tests", "tools")
ROOT_SOLVER_IMPORT = re.compile(
    r"^\s*(?:import\s+solver(?:\s|$)|from\s+solver\s+import\s+)", re.MULTILINE
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode()
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class M33627RootSolverRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_all_assets_are_mapped_and_preserved(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertEqual(len(self.ledger["entries"]), 3)
        for entry in self.ledger["entries"]:
            with self.subTest(path=entry["old_path"]):
                self.assertFalse((REPO / entry["old_path"]).exists())
                current = REPO / entry["new_path"]
                self.assertTrue(current.is_file())
                payload = current.read_bytes()
                self.assertEqual(len(payload), entry["current_bytes"])
                self.assertEqual(sha256_bytes(payload), entry["current_sha256"])
                self.assertEqual(git_blob_sha1(payload), entry["current_git_blob"])
        replay = self.ledger["compatibility"]["replay_entrypoint"]
        replay_payload = (REPO / replay["path"]).read_bytes()
        self.assertEqual(len(replay_payload), replay["bytes"])
        self.assertEqual(sha256_bytes(replay_payload), replay["sha256"])
        self.assertEqual(git_blob_sha1(replay_payload), replay["git_blob"])

    def test_mission_helper_is_not_a_maintained_source_entrypoint(self) -> None:
        self.assertEqual(self.ledger["compatibility"]["canonical_source"], "src/tensorlbm")
        self.assertFalse((REPO / "solver.py").exists())
        for root in MAINTAINED_PYTHON_ROOTS:
            for path in (REPO / root).rglob("*.py"):
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(ROOT_SOLVER_IMPORT.search(text), path)

    def test_original_executable_assets_are_byte_identical(self) -> None:
        for entry in self.ledger["entries"][:2]:
            with self.subTest(path=entry["new_path"]):
                self.assertEqual(entry["source_git_blob"], entry["current_git_blob"])
                self.assertEqual(entry["source_sha256"], entry["current_sha256"])
                self.assertEqual(entry["source_bytes"], entry["current_bytes"])

    def test_batch_does_not_claim_scientific_acceptance(self) -> None:
        scope = self.ledger["scope"]
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
            "asset_deleted",
            "mock_used",
            "scientific_rerun_performed",
        ):
            self.assertFalse(scope[key], key)
        recovery = self.ledger["concurrent_regression_recovery"]
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
        ):
            self.assertFalse(recovery[key], key)


if __name__ == "__main__":
    unittest.main()
