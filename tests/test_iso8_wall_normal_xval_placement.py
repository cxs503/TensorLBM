"""Guard the ISO8 wall-normal XVAL driver placement and provenance."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "docs/architecture/migrations/iso8-wall-normal-xval-placement-2026-12-20.json"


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


class Iso8WallNormalXvalPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        cls.entry = cls.ledger["entries"][0]

    def test_driver_is_owned_by_the_cross_validation_case(self) -> None:
        self.assertEqual(tracked_roots(), self.ledger["candidate_top_level_directories"])
        self.assertFalse((REPO / self.entry["old_path"]).exists())
        current = REPO / self.entry["new_path"]
        self.assertTrue(current.is_file())
        self.assertEqual(current.stat().st_size, self.entry["current_bytes"])
        self.assertEqual(sha256_bytes(current.read_bytes()), self.entry["current_sha256"])

    def test_callable_asts_match_the_source_main_fingerprint(self) -> None:
        self.assertEqual(
            self.entry["source_callable_ast_sha256"],
            self.entry["current_callable_ast_sha256"],
        )
        self.assertEqual(
            callable_ast_sha256(REPO / self.entry["new_path"]),
            self.entry["current_callable_ast_sha256"],
        )

    def test_current_consumers_use_the_case_owned_entrypoint(self) -> None:
        for path in self.entry["updated_consumers"]:
            text = (REPO / path).read_text(encoding="utf-8")
            self.assertIn(self.entry["new_path"], text, path)
            self.assertNotIn(self.entry["old_path"], text, path)
        for path in self.entry["preserved_historical_records"]:
            self.assertIn(self.entry["old_path"], (REPO / path).read_text(encoding="utf-8"), path)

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
