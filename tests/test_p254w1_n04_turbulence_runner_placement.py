"""Guard placement and provenance of the P254W1-N04 turbulence runner."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = (
    REPO / "docs/architecture/migrations/p254w1-n04-turbulence-runner-placement-2026-12-20.json"
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode()
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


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


class P254W1N04TurbulenceRunnerPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        cls.entry = cls.ledger["entries"][0]

    def test_runner_is_owned_by_the_formal_benchmark(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertFalse((REPO / self.entry["old_path"]).exists())
        current = REPO / self.entry["new_path"]
        self.assertTrue(current.is_file())
        self.assertEqual(current.stat().st_size, self.entry["current_bytes"])
        payload = current.read_bytes()
        self.assertEqual(sha256_bytes(payload), self.entry["current_sha256"])
        self.assertEqual(git_blob_sha1(payload), self.entry["current_git_blob"])
        self.assertNotEqual(self.entry["source_sha256"], self.entry["current_sha256"])
        self.assertNotEqual(self.entry["source_git_blob"], self.entry["current_git_blob"])
        self.assertTrue(self.entry["style_only_changes"])

    def test_callable_bodies_match_the_source_main_fingerprint(self) -> None:
        self.assertEqual(
            self.entry["source_callable_ast_sha256"],
            self.entry["current_callable_ast_sha256"],
        )
        self.assertEqual(
            callable_ast_sha256(REPO / self.entry["new_path"]),
            self.entry["current_callable_ast_sha256"],
        )

    def test_new_path_and_maintained_consumers(self) -> None:
        # Repository governance runs in a dependency-minimal environment.  Keep
        # this placement guard static: importing the scientific runner would
        # require NumPy/Torch and would turn a layout check into a runtime test.
        self.assertEqual(
            (REPO / self.entry["new_path"]).resolve(),
            (REPO / "benchmarks/p254w1_n04_turbulence_wall_law/run.py").resolve(),
        )
        for path in self.entry["updated_consumers"]:
            text = (REPO / path).read_text(encoding="utf-8")
            new_refs = {
                self.entry["new_path"],
                self.entry["new_path"].removesuffix(".py").replace("/", "."),
            }
            old_refs = {
                self.entry["old_path"],
                self.entry["old_path"].removesuffix(".py").replace("/", "."),
            }
            self.assertTrue(any(ref in text for ref in new_refs), path)
            self.assertTrue(all(ref not in text for ref in old_refs), path)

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
