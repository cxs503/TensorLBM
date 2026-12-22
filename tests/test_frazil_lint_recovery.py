from __future__ import annotations

import ast
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/frazil-lint-recovery-2026-12-22.json"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ast_sha256(source: str) -> str:
    tree = ast.parse(source)
    return _sha256(ast.dump(tree, include_attributes=False).encode())


def _assert_ast_sha256(source: str) -> str:
    tree = ast.parse(source)
    payload = "\n".join(
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
    )
    return _sha256(payload.encode())


class FrazilLintRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_candidate_fingerprints_match(self) -> None:
        for row in self.ledger["entries"]:
            with self.subTest(path=row["path"]):
                data = (ROOT / row["path"]).read_bytes()
                self.assertEqual(_sha256(data), row["candidate_sha256"])
                self.assertEqual(len(data), row["candidate_size_bytes"])

    def test_format_only_scripts_preserve_full_ast(self) -> None:
        for row in self.ledger["entries"][:3]:
            source = (ROOT / row["path"]).read_text(encoding="utf-8")
            self.assertTrue(row["full_ast_unchanged"])
            self.assertEqual(_ast_sha256(source), row["ast_sha256"])

    def test_campaign_assertions_are_unchanged(self) -> None:
        row = self.ledger["entries"][3]
        source = (ROOT / row["path"]).read_text(encoding="utf-8")
        self.assertFalse(row["full_ast_unchanged"])
        self.assertEqual(_ast_sha256(source), row["candidate_ast_sha256"])
        self.assertEqual(_assert_ast_sha256(source), row["assert_ast_sha256"])

    def test_scientific_status_is_not_promoted(self) -> None:
        scope = self.ledger["scope"]
        self.assertFalse(scope["numerical_algorithm_changed"])
        self.assertFalse(scope["assertions_changed"])
        self.assertFalse(scope["scientific_rerun_performed"])
        self.assertEqual(scope["current_scientific_acceptance"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
