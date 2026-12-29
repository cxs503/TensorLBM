"""Guard the #3639/#3640 papers and tmp root recovery."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/m33636-concurrent-root-recovery-2026-12-21.json"


def git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode()
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class M33636ConcurrentRootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_both_reintroduced_roots_are_retired(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        for root in self.ledger["retired_top_level_directories"]:
            self.assertFalse((REPO / root).exists(), root)

    def test_every_asset_is_preserved_exactly(self) -> None:
        for entry in self.ledger["entries"]:
            with self.subTest(path=entry["old_path"]):
                self.assertFalse((REPO / entry["old_path"]).exists())
                payload = (REPO / entry["new_path"]).read_bytes()
                self.assertEqual(len(payload), entry["source_bytes"])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["source_sha256"])
                self.assertEqual(git_blob_sha1(payload), entry["source_git_blob"])
                self.assertTrue(entry["byte_identical"])

    def test_examples_do_not_depend_on_mission_checkout_or_tracked_receipt(self) -> None:
        stale = (
            "/root/tp-agent/work/m33636/papers",
            "papers/lbm-osc-cyl-stokes-beta100",
        )
        for rel in self.ledger["compatibility"]["maintained_examples"]:
            text = (REPO / rel).read_text(encoding="utf-8")
            for token in stale:
                self.assertNotIn(token, text, rel)
            self.assertIn("t2_root_cause.json", text, rel)

    def test_historical_fail_is_not_promoted_to_fresh_acceptance(self) -> None:
        report = json.loads(
            (REPO / "development/evidence/m33636/platform_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["mission_id"], 33636)
        self.assertIn("Honest FAIL", report["summary"])
        for key in (
            "numerical_algorithm_changed",
            "acceptance_threshold_changed",
            "scientific_verdict_changed",
            "asset_deleted",
            "mock_used",
            "scientific_rerun_performed",
        ):
            self.assertFalse(self.ledger["scope"][key], key)

    def test_reused_tmp_path_does_not_replace_global_provenance(self) -> None:
        with (REPO / "docs/architecture/migration_manifest.csv").open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["old_path"] == "tmp/report.json"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["new_path"], "development/audit/m26816/report.json")
        tmp_entry = next(
            entry for entry in self.ledger["entries"] if entry["old_path"] == "tmp/report.json"
        )
        self.assertIn("revision-specific", tmp_entry["global_manifest_registration"])

    def test_m36052_report_retirement_preserves_the_reintroduced_blob(self) -> None:
        ledger_path = (
            REPO / "docs/architecture/migrations/m36052-tmp-root-retirement-2026-12-30.json"
        )
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(ledger["main_top_level_directories"])
            - set(ledger["candidate_top_level_directories"]),
            {"tmp"},
        )
        tracked = subprocess.check_output(["git", "ls-files", "--", "tmp/"], cwd=REPO)
        self.assertEqual(tracked, b"")
        (entry,) = ledger["entries"]
        self.assertEqual(entry["old_path"], "tmp/report.json")
        archived = REPO / entry["new_path"]
        payload = archived.read_bytes()
        self.assertEqual(len(payload), entry["size_bytes"])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["original_sha256"])
        self.assertEqual(git_blob_sha1(payload), entry["original_git_blob"])
        self.assertEqual(json.loads(payload)["mission_id"], 36052)
        case = json.loads((REPO / entry["benchmark_case"]).read_text(encoding="utf-8"))
        self.assertIn(entry["new_path"], case["results"])
        self.assertEqual(case["criteria"]["current_acceptance"], "not_evaluated")

    def test_latest_main_revalidation_preserves_scope(self) -> None:
        revalidation = self.ledger["revalidation"]
        self.assertEqual(
            revalidation["base_main_commit"],
            "9ee6122b7ab924b2808407cf619201e590639986",
        )
        self.assertEqual(revalidation["concurrent_merges"], [3642, 3623, 3631])
        self.assertTrue(revalidation["callable_ast_unchanged"])
        self.assertFalse(revalidation["numerical_algorithm_changed"])


if __name__ == "__main__":
    unittest.main()
