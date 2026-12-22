from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/m34460-resolution-scan-intake-2026-12-22.json"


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


class M34460ResolutionScanIntakeTests(unittest.TestCase):
    def test_old_active_paths_are_retired(self) -> None:
        self.assertFalse((ROOT / "scripts/resolution_scan_cavity.py").exists())
        self.assertFalse((ROOT / "docs/m34460/report.json").exists())

    def test_preserved_files_and_hashes_are_pinned(self) -> None:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        for row in ledger["moves"]:
            with self.subTest(path=row["new_path"]):
                data = (ROOT / row["new_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["current_sha256"])
                self.assertEqual(len(data), row["current_bytes"])
                self.assertEqual(
                    subprocess.check_output(
                        ["git", "hash-object", ROOT / row["new_path"]], text=True
                    ).strip(),
                    row["current_blob"],
                )
                if "executable_ast_sha256" in row:
                    self.assertEqual(
                        executable_ast(data.decode()),
                        row["executable_ast_sha256"],
                    )

    def test_scientific_status_and_known_mismatch_are_explicit(self) -> None:
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        report = (ROOT / "development/evidence/m34460/report.unverified.json").read_text(
            encoding="utf-8"
        )
        source = (ROOT / "development/experiments/m34460/resolution_scan_cavity.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("N_{steps}=20000", report)
        self.assertIn("N_STEPS = 50000", source)
        self.assertIn("Honest FAIL", report)
        self.assertIn('"png_base64": ""', report)
        self.assertFalse(ledger["scope"]["scientific_rerun_performed"])
        self.assertEqual(ledger["scope"]["scientific_acceptance"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
