"""Guard the Allen-Cahn/CSF XVAL driver placement and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = (
    REPO / "docs/architecture/migrations/allen-cahn-csf-force-chain-xval-placement-2026-12-20.json"
)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_ast(node: object) -> object:
    """Return a version-stable AST representation for the provenance gate."""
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
    # Python 3.12 introduced ``type_params`` and runner images can expose newer
    # AST schemas before setup-python executes.  Empty compatibility fields do
    # not describe the solver logic, so exclude them from this structural hash.
    payload = repr(canonical_ast(ast.Module(body=callables, type_ignores=[]))).encode()
    return sha256_bytes(payload)


def tracked_roots() -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
    return sorted(
        {item.split(b"/", 1)[0].decode("utf-8") for item in raw.split(b"\0") if b"/" in item}
    )


class AllenCahnCsfXvalPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_both_drivers_are_owned_by_the_formal_benchmark(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertEqual(len(self.ledger["entries"]), 2)
        self.assertEqual(len(list((REPO / "scripts").glob("*"))), 209)

        for entry in self.ledger["entries"]:
            self.assertFalse((REPO / entry["old_path"]).exists(), entry["old_path"])
            current = REPO / entry["new_path"]
            self.assertTrue(current.is_file(), entry["new_path"])
            self.assertEqual(current.stat().st_size, entry["current_bytes"])
            self.assertEqual(sha256_bytes(current.read_bytes()), entry["current_sha256"])

    def test_callable_asts_match_the_source_main_fingerprints(self) -> None:
        for entry in self.ledger["entries"]:
            self.assertEqual(
                entry["source_callable_ast_sha256"],
                entry["current_callable_ast_sha256"],
            )
            self.assertEqual(
                callable_ast_sha256(REPO / entry["new_path"]),
                entry["current_callable_ast_sha256"],
            )

    def test_current_consumers_use_the_case_owned_entrypoints(self) -> None:
        for entry in self.ledger["entries"]:
            for path in entry["updated_consumers"]:
                text = (REPO / path).read_text(encoding="utf-8")
                self.assertIn(entry["new_path"], text, path)
                self.assertNotIn(entry["old_path"], text, path)
            for path in entry["preserved_historical_records"]:
                self.assertIn(entry["old_path"], (REPO / path).read_text(encoding="utf-8"), path)

    def test_batch_does_not_claim_scientific_acceptance(self) -> None:
        self.assertFalse(self.ledger["scope"]["numerical_algorithm_changed"])
        self.assertFalse(self.ledger["scope"]["acceptance_threshold_changed"])
        self.assertFalse(self.ledger["scope"]["scientific_verdict_changed"])
        self.assertFalse(self.ledger["scope"]["asset_deleted"])
        self.assertFalse(self.ledger["scope"]["mock_used"])
        self.assertFalse(self.ledger["scope"]["scientific_rerun_performed"])


if __name__ == "__main__":
    unittest.main()
