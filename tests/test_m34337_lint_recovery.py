from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/m34337-lint-recovery-2026-12-22.json"


def executable_ast(source: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


class M34337LintRecoveryTests(unittest.TestCase):
    def test_current_files_and_executable_ast_are_pinned(self) -> None:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        for row in ledger["entries"]:
            with self.subTest(path=row["path"]):
                data = (ROOT / row["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["current_sha256"])
                self.assertEqual(len(data), row["current_bytes"])
                self.assertEqual(
                    subprocess.check_output(
                        ["git", "hash-object", ROOT / row["path"]], text=True
                    ).strip(),
                    row["current_blob"],
                )
                self.assertEqual(executable_ast(data.decode()), row["executable_ast_sha256"])

    def test_scientific_status_is_not_promoted(self) -> None:
        scope = json.loads(LEDGER.read_text(encoding="utf-8"))["scope"]
        self.assertFalse(scope["numerical_algorithm_changed"])
        self.assertFalse(scope["scientific_rerun_performed"])
        self.assertEqual(scope["scientific_acceptance"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
