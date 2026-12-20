"""Guard the #3636 papers-root and #3637 source-backup recovery."""

from __future__ import annotations

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = (
    REPO
    / "docs/architecture/migrations/m33635-papers-root-m33589-source-backup-recovery-2026-12-21.json"
)
STALE_PAPERS_PATH = "papers/lbm-osc-cyl-stokes-beta100"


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


class ConcurrentRootAndBackupRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_papers_root_is_retired_with_complete_inventory(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertFalse((REPO / "papers").exists())
        self.assertEqual(len(self.ledger["entries"]), 12)
        for entry in self.ledger["entries"]:
            with self.subTest(path=entry["old_path"]):
                self.assertFalse((REPO / entry["old_path"]).exists())
                current = REPO / entry["new_path"]
                self.assertTrue(current.is_file())
                payload = current.read_bytes()
                if entry.get("dynamic_fields") == ["generated_utc"]:
                    document = json.loads(payload)
                    document.pop("generated_utc", None)
                    normalized = (
                        json.dumps(
                            document,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        )
                        + "\n"
                    ).encode()
                    self.assertEqual(sha256_bytes(normalized), entry["current_normalized_sha256"])
                else:
                    self.assertEqual(len(payload), entry["current_bytes"])
                    self.assertEqual(sha256_bytes(payload), entry["current_sha256"])
                    self.assertEqual(git_blob_sha1(payload), entry["current_git_blob"])

        for asset in self.ledger["recovered_generated_assets"]:
            with self.subTest(asset=asset["path"]):
                payload = (REPO / asset["path"]).read_bytes()
                self.assertEqual(len(payload), asset["bytes"])
                self.assertEqual(sha256_bytes(payload), asset["sha256"])
                self.assertEqual(git_blob_sha1(payload), asset["git_blob"])

    def test_source_backup_is_exact_and_outside_source_authority(self) -> None:
        backup = self.ledger["source_backup"]
        self.assertFalse((REPO / backup["old_path"]).exists())
        current = REPO / backup["new_path"]
        payload = current.read_bytes()
        self.assertEqual(len(payload), backup["source_bytes"])
        self.assertEqual(sha256_bytes(payload), backup["source_sha256"])
        self.assertEqual(git_blob_sha1(payload), backup["source_git_blob"])
        self.assertTrue(backup["byte_identical"])
        for candidate in (REPO / "src").rglob("*"):
            if candidate.is_file():
                self.assertFalse(candidate.name.endswith((".bak", ".backup", "~")), candidate)

    def test_current_consumers_use_canonical_benchmark_path(self) -> None:
        for rel in ("docs/m33635/README.md", "docs/m33635/REPORT.md"):
            text = (REPO / rel).read_text(encoding="utf-8")
            self.assertNotIn(STALE_PAPERS_PATH, text, rel)
        test_text = (REPO / "tests/test_m33635_osc_cyl_stokes_audit.py").read_text(encoding="utf-8")
        self.assertNotIn(STALE_PAPERS_PATH, test_text)
        for script in (REPO / self.ledger["placement"]["new_path"]).glob("*.py"):
            text = script.read_text(encoding="utf-8")
            self.assertNotIn(STALE_PAPERS_PATH, text, script)

    def test_batch_does_not_claim_scientific_acceptance(self) -> None:
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
            "asset_deleted",
            "mock_used",
            "scientific_rerun_performed",
        ):
            self.assertFalse(self.ledger["scope"][key], key)
        self.assertEqual(
            self.ledger["regression_source_prs"], {"papers_root": 3636, "source_backup": 3637}
        )


if __name__ == "__main__":
    unittest.main()
