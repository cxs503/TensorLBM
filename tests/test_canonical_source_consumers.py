from __future__ import annotations

import ast
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/canonical-source-consumers-2026-12-21.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _callable_source_sha256(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    nodes = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ),
        key=lambda node: (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset),
    )
    segments = [ast.get_source_segment(source, node) or "" for node in nodes]
    return hashlib.sha256("\n\0\n".join(segments).encode()).hexdigest()


class CanonicalSourceConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_runner_fingerprints_and_canonical_roots(self) -> None:
        for row in self.ledger["entries"]:
            path = ROOT / row["path"]
            source = path.read_text(encoding="utf-8")
            self.assertEqual(_sha256(path), row["candidate_sha256"])
            self.assertEqual(len(path.read_bytes()), row["candidate_bytes"])
            self.assertEqual(_callable_source_sha256(path), row["callable_source_sha256"])
            self.assertNotIn(row["old_source_path"], source)
            self.assertEqual(
                path.resolve().parents[row["canonical_parent_depth"]] / "src", ROOT / "src"
            )
            ast.parse(source, filename=str(path))

    def test_ci_runs_canonical_assertions_without_archived_working_directory(self) -> None:
        coverage_ledger = LEDGER.with_name("suboff-x380-sme-t07-intake-2027-01-02.json")
        diagnostic = json.loads(coverage_ledger.read_bytes())["ci_coverage_diagnostics"]
        archive_ledger = LEDGER.with_name("t10-archived-source-verification-2027-01-02.json")
        archive_fetch = json.loads(archive_ledger.read_bytes())["ci_history_fetch"]
        for row in self.ledger["ci_consumers"]:
            path = ROOT / row["path"]
            content = path.read_bytes()
            text = content.decode("utf-8")
            if row["path"] == archive_fetch["path"]:
                self.assertEqual(
                    hashlib.sha256(content).hexdigest(), archive_fetch["candidate_sha256"]
                )
                block = archive_fetch["inserted_step"].encode()
                self.assertEqual(content.count(block), 1)
                content = content.replace(block, b"", 1)
                self.assertEqual(
                    hashlib.sha256(content).hexdigest(), archive_fetch["original_sha256"]
                )
            if row["path"] == diagnostic["path"]:
                # Permit only the recorded coverage logging edit and keep the original pin.
                self.assertEqual(
                    hashlib.sha256(content).hexdigest(), diagnostic["candidate_sha256"]
                )
                self.assertEqual(len(content), diagnostic["candidate_bytes"])
                self.assertEqual(diagnostic["previous_sha256"], row["candidate_sha256"])
                self.assertEqual(diagnostic["previous_bytes"], row["candidate_bytes"])
                command = diagnostic["after"].encode()
                self.assertEqual(content.count(command), 1)
                content = content.replace(command, diagnostic["before"].encode(), 1)
            self.assertEqual(hashlib.sha256(content).hexdigest(), row["candidate_sha256"])
            self.assertEqual(len(content), row["candidate_bytes"])
            self.assertNotIn(row["old_working_directory"], text)
            self.assertIn("Run canonical cross-validation assertions", text)
            self.assertIn(f"python -m pytest -q {row['test']}", text)

    def test_canonical_xval_assertions_preserve_historical_test_logic(self) -> None:
        old_path = ROOT / self.ledger["compatibility"]["historical_xval_test"]
        new_path = ROOT / self.ledger["compatibility"]["canonical_xval_test"]
        old = old_path.read_text(encoding="utf-8")
        new = new_path.read_text(encoding="utf-8")
        old_pointer = "xval/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/README.md"
        new_pointer = (
            "benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/"
            "XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/README.md"
        )
        self.assertEqual(old.count(old_pointer), 2)
        self.assertEqual(old.replace(old_pointer, new_pointer), new)

    def test_source_authority_backlog_reduced_without_changing_archive(self) -> None:
        policy = json.loads(
            (ROOT / "docs/architecture/source_authority_policy.json").read_text(encoding="utf-8")
        )
        retirement = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/active-nested-source-reference-retirement-2026-12-22.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            len(policy["allowed_active_references"]),
            retirement["active_nested_source_references"]["after"],
        )
        self.assertEqual(
            policy["historical_tree_oid"], self.ledger["source_authority"]["historical_tree_oid"]
        )
        for path in self.ledger["source_authority"]["removed_consumers"]:
            self.assertNotIn(path, policy["allowed_active_references"])
        self.assertFalse(self.ledger["science"]["algorithm_changed"])
        self.assertTrue(self.ledger["science"]["scientific_replay"].startswith("not_run"))

    def test_concurrent_plic_test_repair_is_format_only(self) -> None:
        repair = self.ledger["concurrent_main_revalidation"]["format_only_repair"]
        path = ROOT / repair["path"]
        self.assertEqual(_sha256(path), repair["candidate_sha256"])
        self.assertEqual(len(path.read_bytes()), repair["candidate_bytes"])
        self.assertTrue(repair["full_ast_unchanged"])
        self.assertFalse(repair["numerical_algorithm_changed"])


if __name__ == "__main__":
    unittest.main()
