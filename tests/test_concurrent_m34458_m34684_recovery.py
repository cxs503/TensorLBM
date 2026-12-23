"""Governance checks for the PR #3716 and #3717 concurrent recovery."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConcurrentM34458M34684RecoveryTests(unittest.TestCase):
    def test_unowned_and_unverified_objects_leave_formal_surfaces(self) -> None:
        self.assertFalse((ROOT / ".gitignore_m34458").exists())
        self.assertFalse(
            (ROOT / "benchmarks/m34458_mcmp_poiseuille_laplace_closure/ledger_closure.sql").exists()
        )
        self.assertFalse((ROOT / "docs/m34458/REPORT.md").exists())
        self.assertFalse((ROOT / "docs/m34684/lbm_oss_inventory.json").exists())
        self.assertFalse((ROOT / "docs/m34684/lbm_oss_inventory_report.md").exists())

    def test_original_objects_are_preserved_byte_for_byte(self) -> None:
        expected = {
            "development/evidence/m34458/gitignore_m34458.txt": (
                137,
                "449ec5a1e7841dbb1de0499d0201bc674b272b69dcf891b926b3416b5ce3ceda",
            ),
            "development/evidence/m34458/ledger_closure.sql.txt": (
                1626,
                "3e834d3aced0f673a23873b2a243b23fb50a6e0f635e362650ece9f5ef7004c6",
            ),
            "development/evidence/m34458/REPORT.md": (
                7459,
                "c65ee664cf96397a9d9707af07d2c4a9fbc305ba0e01f5f356acd7c7892c36ab",
            ),
            "development/evidence/m34684/lbm_oss_inventory.json": (
                3608,
                "e44e925a72966af792600fceb2797fcb0147b2e14fc70ba5138b56807df8191f",
            ),
            "development/evidence/m34684/lbm_oss_inventory_report.md": (
                2545,
                "1d6f9adc60592456240c1bb51e5fb50fd5de0f4c7fd01ddf1e90509dcae63aad",
            ),
        }
        for relative_path, (size, sha256) in expected.items():
            data = (ROOT / relative_path).read_bytes()
            self.assertEqual(len(data), size, relative_path)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha256, relative_path)

    def test_maintained_campaign_is_explicitly_pending(self) -> None:
        case_dir = ROOT / "benchmarks/m34458_mcmp_poiseuille_laplace_closure"
        for name in (
            "case.json",
            "make_figures.py",
            "run_laplace.py",
            "run_poiseuille.py",
            "verdict.py",
        ):
            self.assertTrue((case_dir / name).is_file(), name)
        notice = (case_dir / "README.md").read_text(encoding="utf-8")
        self.assertIn("not a closed or accepted Benchmark", " ".join(notice.split()))
        self.assertIn("ny=128", notice)
        self.assertIn("M=0.1", notice)
        self.assertIn("M=10", notice)

    def test_archived_partial_inventory_still_says_honest_fail(self) -> None:
        inventory = json.loads(
            (ROOT / "development/evidence/m34684/lbm_oss_inventory.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(inventory["status"], "partial")
        report = (ROOT / "development/evidence/m34684/lbm_oss_inventory_report.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("honest FAIL", report)
        self.assertIn("已识别项目数**: 12", report)


if __name__ == "__main__":
    unittest.main()
