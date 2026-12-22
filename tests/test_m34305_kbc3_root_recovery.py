from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/m34305-kbc3-root-recovery-2026-12-22.json"


class M34305KBC3RootRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ledger = json.loads(LEDGER.read_text(encoding="utf-8"))

    def test_root_pollution_is_retired(self) -> None:
        for path in self.ledger["retired_top_level_directories"]:
            self.assertFalse((ROOT / path).exists(), path)
        for path in self.ledger["retired_root_files"]:
            self.assertFalse((ROOT / path).exists(), path)
        roots = sorted(
            {
                path.split("/", 1)[0]
                for path in subprocess.check_output(
                    ["git", "ls-files", "-z"], cwd=ROOT, text=True
                ).split("\0")
                if "/" in path
            }
        )
        self.assertEqual(roots, self.ledger["top_level_directories_after"])

        for row in self.ledger["entries"]:
            self.assertFalse((ROOT / row["old_path"]).exists(), row["old_path"])

    def test_intake_files_are_byte_identical(self) -> None:
        for row in self.ledger["entries"]:
            with self.subTest(path=row["new_path"]):
                data = (ROOT / row["new_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                self.assertEqual(len(data), row["bytes"])
                self.assertEqual(
                    subprocess.check_output(
                        ["git", "hash-object", ROOT / row["new_path"]], text=True
                    ).strip(),
                    row["git_blob"],
                )
                if "ast_sha256" in row:
                    source = data.decode("utf-8")
                    self.assertEqual(
                        hashlib.sha256(
                            ast.dump(ast.parse(source), include_attributes=False).encode()
                        ).hexdigest(),
                        row["ast_sha256"],
                    )

    def test_broken_deliveries_are_not_formal_source(self) -> None:
        self.assertFalse((ROOT / "src/tensorlbm/channel_kbc3.py").exists())
        self.assertFalse((ROOT / "src/tensorlbm/entropic_kbc_three_component.py").exists())
        self.assertFalse((ROOT / "src/tensorlbm/verification/ibm_sphere.py").exists())
        self.assertFalse((ROOT / "src/data/dns_channel_reference.json").exists())
        quarantined = (ROOT / "development/experiments/m34305/channel_kbc3.py").read_text()
        self.assertIn('Path(__file__).parent.parent / "data"', quarantined)

    def test_scientific_status_is_not_promoted(self) -> None:
        scope = self.ledger["scope"]
        self.assertFalse(scope["numerical_source_changed"])
        self.assertFalse(scope["numerical_algorithm_changed"])
        self.assertFalse(scope["asset_deleted"])
        self.assertFalse(scope["scientific_rerun_performed"])
        self.assertEqual(scope["current_scientific_acceptance"], "not_evaluated")
        self.assertEqual(
            self.ledger["compatibility"]["formal_benchmark_promotion"],
            "blocked_pending_reference_provenance_and_real_replay",
        )


if __name__ == "__main__":
    unittest.main()
