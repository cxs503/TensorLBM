"""Guard the formal adjoint OOTC Benchmark bundle placement and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = (
    REPO / "docs/architecture/migrations/adjoint-ootc-benchmark-bundle-placement-2026-12-20.json"
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_ast(node: object) -> object:
    if isinstance(node, ast.AST):
        return (
            type(node).__name__,
            tuple(
                (field, canonical_ast(getattr(node, field)))
                for field in node._fields
                if field != "type_params"
            ),
        )
    if isinstance(node, list):
        return tuple(canonical_ast(item) for item in node)
    return node


def callable_ast_sha256(path: Path, *, strip_out_dir: bool = False) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if strip_out_dir:

        class StripOutputPath(ast.NodeTransformer):
            def visit_Assign(self, node: ast.Assign) -> ast.AST | None:  # noqa: N802
                names = {target.id for target in node.targets if isinstance(target, ast.Name)}
                if "out_dir" in names:
                    return None
                return self.generic_visit(node)

        tree = ast.fix_missing_locations(StripOutputPath().visit(tree))
    callables = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    payload = repr(canonical_ast(ast.Module(body=callables, type_ignores=[]))).encode()
    return sha256_bytes(payload)


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class AdjointOotcBundlePlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_complete_bundle_is_owned_by_the_formal_benchmark(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertEqual(len(self.ledger["entries"]), 8)
        for entry in self.ledger["entries"]:
            self.assertFalse((REPO / entry["old_path"]).exists(), entry["old_path"])
            current = REPO / entry["new_path"]
            self.assertTrue(current.is_file(), entry["new_path"])
            self.assertEqual(current.stat().st_size, entry["current_bytes"])
            self.assertEqual(sha256_bytes(current.read_bytes()), entry["current_sha256"])

    def test_callable_asts_preserve_numerical_bodies(self) -> None:
        for entry in self.ledger["entries"]:
            current = REPO / entry["new_path"]
            self.assertEqual(
                callable_ast_sha256(current), entry["current_callable_ast_sha256"], current
            )
            if "path_normalized_callable_ast_sha256" in entry:
                self.assertEqual(
                    callable_ast_sha256(current, strip_out_dir=True),
                    entry["path_normalized_callable_ast_sha256"],
                    current,
                )
            else:
                self.assertEqual(
                    entry["source_callable_ast_sha256"],
                    entry["current_callable_ast_sha256"],
                    current,
                )

    def test_current_consumers_use_bundle_paths_and_history_stays_literal(self) -> None:
        for entry in self.ledger["entries"]:
            for path in entry["updated_consumers"]:
                text = (REPO / path).read_text(encoding="utf-8")
                self.assertIn(entry["new_path"], text, path)
                self.assertNotIn(entry["old_path"], text, path)
        for record in self.ledger["preserved_historical_records"]:
            text = (REPO / record["path"]).read_text(encoding="utf-8")
            for old_path in record["old_paths"]:
                self.assertIn(old_path, text, record["path"])

    def test_batch_does_not_claim_fresh_scientific_acceptance(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
