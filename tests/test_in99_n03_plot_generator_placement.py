"""Guard placement and provenance of the IN99-N03 plot generator."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/in99-n03-plot-generator-placement-2026-12-20.json"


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


def callable_ast_sha256(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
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


class In99N03PlotGeneratorPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        cls.entry = cls.ledger["entries"][0]

    def test_generator_is_owned_by_the_formal_benchmark(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertFalse((REPO / self.entry["old_path"]).exists())
        current = REPO / self.entry["new_path"]
        self.assertTrue(current.is_file())
        self.assertEqual(current.stat().st_size, self.entry["current_bytes"])
        self.assertEqual(sha256_bytes(current.read_bytes()), self.entry["current_sha256"])

    def test_callable_bodies_match_the_source_main_fingerprint(self) -> None:
        self.assertEqual(
            self.entry["source_callable_ast_sha256"],
            self.entry["current_callable_ast_sha256"],
        )
        self.assertEqual(
            callable_ast_sha256(REPO / self.entry["new_path"]),
            self.entry["current_callable_ast_sha256"],
        )

    def test_repository_root_and_maintained_consumer_follow_the_new_path(self) -> None:
        namespace: dict[str, object] = {
            "__file__": str(REPO / self.entry["new_path"]),
            "Path": Path,
        }
        module = ast.parse((REPO / self.entry["new_path"]).read_text(encoding="utf-8"))
        assignment = next(
            node
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_REPO" for target in node.targets
            )
        )
        exec(
            compile(ast.Module(body=[assignment], type_ignores=[]), "<root-check>", "exec"),
            namespace,
        )
        self.assertEqual(namespace["_REPO"], REPO)
        for path in self.entry["updated_consumers"]:
            text = (REPO / path).read_text(encoding="utf-8")
            self.assertIn(self.entry["new_path"], text, path)
            self.assertNotIn(self.entry["old_path"], text, path)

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


if __name__ == "__main__":
    unittest.main()
