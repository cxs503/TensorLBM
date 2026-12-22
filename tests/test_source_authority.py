from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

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
        self.assertEqual(policy["allowed_active_references"], {})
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

    def test_legacy_internal_import_detection_excludes_canonical_and_oss_modules(self) -> None:
        path = Path("probe.py")
        self.assertEqual(
            CHECKER.legacy_import_lines("from lbm.collision.d3q27 import C_D3Q27\n", path),
            ["from lbm.collision.d3q27 import C_D3Q27"],
        )
        self.assertEqual(
            CHECKER.legacy_import_lines(
                "from tensorlbm.verification.d3q27_spherical.collision import d3q27\n"
                "import lbm.init\n",
                path,
            ),
            [],
        )

    def test_d3q27_numerical_tests_use_canonical_package(self) -> None:
        import ast
        import hashlib

        def stable_ast(node):
            """Return a location- and Python-field-stable AST representation."""
            if isinstance(node, ast.AST):
                fields = tuple(
                    (name, stable_ast(getattr(node, name)))
                    for name in node._fields
                    if name not in {"type_comment", "type_ignores", "type_params"}
                )
                return node.__class__.__name__, fields
            if isinstance(node, list):
                return tuple(stable_ast(item) for item in node)
            return node

        ledger = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/d3q27-canonical-consumer-retirement-2026-12-21.json"
            ).read_text(encoding="utf-8")
        )
        entry = ledger["entry"]
        path = ROOT / entry["path"]
        candidate = path.read_bytes()
        self.assertEqual(hashlib.sha256(candidate).hexdigest(), entry["candidate_sha256"])
        self.assertEqual(len(candidate), entry["candidate_bytes"])
        reconstructed = candidate.decode("utf-8")
        for edit in reversed(entry["import_only_edits"]):
            new = edit["new"]
            old = edit["old"]
            self.assertEqual(reconstructed.count(new), edit["count"])
            reconstructed = reconstructed.replace(new, old)
        normalized_ast = repr(stable_ast(ast.parse(reconstructed))).encode("utf-8")
        self.assertEqual(
            hashlib.sha256(normalized_ast).hexdigest(),
            entry["original_normalized_ast_sha256"],
        )
        followup = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/active-nested-source-reference-retirement-2026-12-22.json"
            ).read_text(encoding="utf-8")
        )
        followup_by_path = {
            item["path"]: item
            for item in followup["entries"]
            if item.get("path") in {row["path"] for row in ledger["governance_files"]}
        }
        for row in ledger["governance_files"]:
            data = (ROOT / row["path"]).read_bytes()
            if row["path"] in followup_by_path:
                followup_entry = followup_by_path[row["path"]]
                self.assertEqual(followup_entry["original_sha256"], row["candidate_sha256"])
                self.assertEqual(
                    hashlib.sha256(data).hexdigest(), followup_entry["candidate_sha256"]
                )
                self.assertEqual(len(data), followup_entry["candidate_size_bytes"])
            else:
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["candidate_sha256"])
                self.assertEqual(len(data), row["candidate_bytes"])
        self.assertEqual(CHECKER.collect_legacy_import_consumers(CHECKER.load_policy()), {})
        self.assertIn('import_module(f"lbm.{suffix}")', candidate.decode("utf-8"))
        self.assertFalse(ledger["science"]["algorithm_changed"])
        replay = ledger["science"]["scientific_replay"]
        self.assertEqual(replay["status"], "failed_preexisting_identically_on_base_and_candidate")
        self.assertEqual(replay["rebased_main"], ledger["base_commit"])
        self.assertIn("no D3Q27", replay["rebased_main_path_isolation"])
        self.assertIn("2 failed", replay["candidate_result"])
        self.assertIn("2 failed", replay["base_result"])
        self.assertIn("not passed", replay["acceptance_treatment"])

    def test_checker_does_not_register_its_own_policy_literal(self) -> None:
        policy = CHECKER.load_policy()
        self.assertNotIn(
            "tools/check_source_authority.py", CHECKER.collect_active_references(policy)
        )

    def test_active_nested_source_reference_retirement_is_reversible(self) -> None:
        import hashlib

        ledger = json.loads(
            (
                ROOT
                / "docs/architecture/migrations/active-nested-source-reference-retirement-2026-12-22.json"
            ).read_text(encoding="utf-8")
        )
        policy = CHECKER.load_policy()
        self.assertEqual(ledger["active_nested_source_references"], {"before": 3, "after": 0})
        self.assertEqual(policy["allowed_active_references"], {})
        self.assertEqual(CHECKER.collect_active_references(policy), {})

        moved = next(item for item in ledger["entries"] if item.get("old_path"))
        archived = (ROOT / moved["new_path"]).read_bytes()
        reconstructed = archived.replace(b"parents[3]", b"parents[1]").rstrip(b"\n")
        self.assertEqual(hashlib.sha256(reconstructed).hexdigest(), moved["original_sha256"])
        self.assertEqual(len(reconstructed), moved["original_size_bytes"])

        wrapper = ROOT / "scripts/audit_m17855_probe.py"
        wrapper_text = wrapper.read_text(encoding="utf-8")
        self.assertNotIn(CHECKER.TOKEN, wrapper_text)
        spec = importlib.util.spec_from_file_location("audit_m17855_compat", wrapper)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.TARGET, ROOT / moved["new_path"])
        self.assertFalse(ledger["scope"]["numerical_algorithm_changed"])
        self.assertEqual(ledger["scope"]["current_scientific_acceptance"], "not_evaluated")

    def test_new_active_nested_consumer_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        path = "benchmarks/unregistered_nested_source.py"
        actual = {path: {"matches": 1, "matching_lines_sha256": "1" * 64}}
        with patch.object(CHECKER, "collect_active_references", return_value=actual):
            self.assertIn(f"new active nested-source reference: {path}", CHECKER.validate(policy))

    def test_reference_line_drift_is_rejected(self) -> None:
        policy = CHECKER.load_policy()
        path = "benchmarks/reviewed_historical_reference.py"
        policy["allowed_active_references"] = {
            path: {"matches": 1, "matching_lines_sha256": "1" * 64}
        }
        actual = {path: {"matches": 1, "matching_lines_sha256": "2" * 64}}
        with patch.object(CHECKER, "collect_active_references", return_value=actual):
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
