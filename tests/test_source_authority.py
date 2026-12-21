from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_source_authority", ROOT / "tools/check_source_authority.py"
)
assert SPEC and SPEC.loader
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class SourceAuthorityTests(unittest.TestCase):
    def test_backward_step_legacy_entrypoint_uses_canonical_source(self) -> None:
        import ast
        import hashlib

        ledger = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/backward-step-legacy-source-entrypoint-2026-12-19.json"
            ).read_text(encoding="utf-8")
        )
        entry = ledger["entry"]
        path = ROOT / entry["path"]
        data = path.read_bytes()
        source = data.decode("utf-8")
        policy = CHECKER.load_policy()

        self.assertEqual(hashlib.sha256(data).hexdigest(), entry["candidate_sha256"])
        self.assertEqual(len(data), entry["candidate_bytes"])
        self.assertNotIn(entry["path"], policy["allowed_active_references"])
        self.assertEqual(len(policy["allowed_active_references"]), 5)
        self.assertNotIn(entry["old_source_path"], source)
        depth = entry["canonical_parent_depth"]
        self.assertEqual(path.resolve().parents[depth] / "src", ROOT / "src")
        self.assertIn(f'Path(__file__).resolve().parents[{depth}] / "src"', source)
        ast.parse(source)
        self.assertFalse(ledger["science"]["algorithm_changed"])
        self.assertEqual(ledger["science"]["current_acceptance"], "not_evaluated")

    def test_portable_benchmark_entrypoints_use_canonical_source(self) -> None:
        ledger = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/portable-benchmark-source-entrypoints-2026-11-28.json"
            ).read_text(encoding="utf-8")
        )
        policy = CHECKER.load_policy()
        self.assertEqual(len(ledger["entries"]), 8)
        self.assertEqual(
            policy["historical_tree_oid"], ledger["source_authority"]["unchanged_frozen_tree"]
        )
        for row in ledger["entries"]:
            with self.subTest(path=row["new_path"]):
                path = ROOT / row["new_path"]
                source = path.read_text(encoding="utf-8")
                self.assertNotIn(row["new_path"], policy["allowed_active_references"])
                self.assertNotIn(row["old_source_path"], source)
                depth = row["canonical_parent_depth"]
                self.assertEqual(path.resolve().parents[depth] / "src", ROOT / "src")
                self.assertIn(f'Path(__file__).resolve().parents[{depth}] / "src"', source)
        receipts = ledger["compatibility"]["actual_receipts"]
        self.assertEqual(
            {row["path"] for row in receipts}, {row["new_path"] for row in ledger["entries"]}
        )
        for receipt in receipts:
            self.assertEqual(receipt["new_isolated_help_exit"], 0)
            self.assertTrue(receipt["help_byte_identical"])
            self.assertEqual(receipt["actual_imported_package"], "src/tensorlbm/__init__.py")
            self.assertFalse(receipt["main_invoked"])
        self.assertEqual(ledger["science"]["current_acceptance"], "not_evaluated")
        self.assertFalse(ledger["science"]["algorithm_changed"])

    def test_split_path_forms_are_detected(self) -> None:
        checkout, source = CHECKER.TOKEN.split("/")
        examples = [
            f"path = repo / {checkout!r} / {source!r}",
            f"path = Path(repo, {checkout!r}, {source!r})",
            f"path = repo.joinpath({checkout!r}, {source!r})",
            f"path = os.path.join(repo, {checkout!r}, {source!r})",
        ]
        for line in examples:
            with self.subTest(line=line):
                self.assertEqual(CHECKER.matching_reference_lines(line, Path("run.py")), [line])
        split = f"path = os.path.join(\n    repo, {checkout!r},\n    {source!r}\n)"
        self.assertEqual(
            CHECKER.matching_reference_lines(split, Path("run.py")),
            split.splitlines()[1:3],
        )
        prose = repr(examples[0])
        self.assertEqual(CHECKER.matching_reference_lines(prose, Path("test_run.py")), [])

    def test_repository_matches_source_authority_policy(self) -> None:
        self.assertEqual(CHECKER.validate(CHECKER.load_policy()), [])

    def test_unregistered_lbm_file_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        path = "src/lbm/collision/d3q27.py"
        policy["legacy_import_shims"].pop(path)
        self.assertIn(
            f"unexpected file in the lbm compatibility package: {path}", CHECKER.validate(policy)
        )

    def test_changed_lbm_shim_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        path = "src/lbm/boundary/spherical_force.py"
        policy["legacy_import_shims"][path] = "0" * 64
        self.assertIn(f"lbm compatibility shim changed: {path}", CHECKER.validate(policy))

    def test_checker_does_not_register_its_own_policy_literal(self) -> None:
        policy = CHECKER.load_policy()
        self.assertNotIn(
            "tools/check_source_authority.py", CHECKER.collect_active_references(policy)
        )

    def test_new_active_nested_consumer_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        references = policy["allowed_active_references"]
        path = next(iter(references))
        references.pop(path)
        self.assertIn(f"new active nested-source reference: {path}", CHECKER.validate(policy))

    def test_reference_line_drift_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        path, reference = next(iter(policy["allowed_active_references"].items()))
        reference["matching_lines_sha256"] = "0" * 64
        self.assertTrue(
            any(
                "reference lines changed" in error and path in error
                for error in CHECKER.validate(policy)
            )
        )

    def test_round1_reference_has_one_packaged_authority(self) -> None:
        import ast
        import hashlib
        import json
        import subprocess

        ledger_path = (
            ROOT / "docs/architecture/migrations/round1-two-phase-package-authority-2026-11-28.json"
        )
        ledger = json.loads(ledger_path.read_text())
        (entry,) = ledger["entries"]
        canonical = ROOT / entry["new_path"]
        data = canonical.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), entry["original_sha256"])
        self.assertEqual(len(data), entry["size_bytes"])
        self.assertEqual(
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
            entry["original_git_blob"],
        )
        shim = ROOT / ledger["compatibility_shim"]["path"]
        self.assertEqual(
            hashlib.sha256(shim.read_bytes()).hexdigest(), ledger["compatibility_shim"]["sha256"]
        )
        functions = [
            node.name
            for node in ast.walk(ast.parse(shim.read_text()))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        self.assertEqual(functions, ["__getattr__", "__dir__"])
        self.assertIn("sys.modules[__name__] = _canonical", shim.read_text())
        scope_path = (
            ROOT / "docs/architecture/migrations/round1-two-phase-grad-scope-2026-12-02.json"
        )
        grad_scope = json.loads(scope_path.read_text())
        xval_retirement = json.loads(
            (ROOT / "docs/architecture/migrations/xval-root-retirement-2026-12-19.json").read_text()
        )
        self.assertEqual(grad_scope["previous_ledger"], ledger_path.relative_to(ROOT).as_posix())
        self.assertEqual(
            grad_scope["path"], "src/tensorlbm/verification/two_phase_only_evolving.py"
        )
        [scoped_row] = [
            row for row in ledger["consumer_edits"] if row["new_path"] == grad_scope["path"]
        ]
        self.assertEqual(grad_scope["previous_sha256"], scoped_row["current_sha256"])
        self.assertEqual(grad_scope["previous_size_bytes"], scoped_row["current_size_bytes"])
        for row in ledger["consumer_edits"]:
            original = (ROOT / row["new_path"]).read_bytes()
            # The later xval-root retirement rewrites active path references.
            # Undo that independently recorded migration before checking this
            # earlier source-authority ledger and its grad-scope follow-up.
            for edit in reversed(xval_retirement["path_edits"]):
                after = edit["new_path"].encode()
                before = edit["old_path"].encode()
                original = original.replace(after, before)
            if row["new_path"] == grad_scope["path"]:
                self.assertEqual(hashlib.sha256(original).hexdigest(), grad_scope["current_sha256"])
                self.assertEqual(len(original), grad_scope["current_size_bytes"])
                for change in reversed(grad_scope["changes"]):
                    after = change["after"].encode()
                    self.assertEqual(original.count(after), 1)
                    original = original.replace(after, change["before"].encode())
                self.assertEqual(len(original), grad_scope["previous_size_bytes"])
                self.assertEqual(
                    hashlib.sha1(f"blob {len(original)}\0".encode() + original).hexdigest(),
                    grad_scope["previous_git_blob"],
                )
            self.assertEqual(hashlib.sha256(original).hexdigest(), row["current_sha256"])
            for edit in reversed(row["path_only_edits"]):
                self.assertEqual(original.count(edit["new"].encode()), edit["count"])
                original = original.replace(edit["new"].encode(), edit["old"].encode())
            self.assertEqual(hashlib.sha256(original).hexdigest(), row["original_sha256"])
        handoff_path = (
            ROOT / "docs/architecture/migrations/no-mcmp-kernel-boundary-handoff-2026-12-02.json"
        )
        handoff = json.loads(handoff_path.read_text())
        moved = {row["old_path"]: row["new_path"] for row in handoff["entries"]}
        moved.update({row["old_path"]: row["new_path"] for row in xval_retirement["entries"]})
        for row in ledger["unchanged_historical_assets"]:
            path = moved.get(row["old_path"], row["old_path"])
            data = (ROOT / path).read_bytes()
            for edit in reversed(xval_retirement["path_edits"]):
                data = data.replace(edit["new_path"].encode(), edit["old_path"].encode())
            self.assertEqual(
                hashlib.sha256(data).hexdigest(),
                row["original_sha256"],
            )
        rows = subprocess.check_output(
            ["git", "ls-files", "--", entry["new_path"], entry["old_path"]],
            cwd=ROOT,
            text=True,
        ).splitlines()
        self.assertEqual(set(rows), {entry["new_path"], entry["old_path"]})
        self.assertFalse(ledger["science"]["algorithm_changed"])
        self.assertEqual(ledger["science"]["current_acceptance"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
