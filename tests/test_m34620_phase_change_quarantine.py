"""Governance checks for the quarantined PR #3715 phase-change delivery."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "development" / "evidence" / "m34620"


class M34620PhaseChangeQuarantineTests(unittest.TestCase):
    def test_unverified_delivery_is_absent_from_formal_surfaces(self) -> None:
        self.assertFalse((ROOT / "src" / "tensorlbm" / "phase_change_verification.py").exists())
        self.assertFalse((ROOT / "tests" / "test_phase_change_verification.py").exists())
        self.assertFalse((ROOT / "docs" / "m34620" / "report.json").exists())

    def test_original_objects_are_preserved_byte_for_byte(self) -> None:
        expected = {
            "phase_change_verification.py.txt": (
                11991,
                "761d4d90cb56b50c2827f95732028b57aec2cadd0748e597ee715cd34534aa33",
            ),
            "test_phase_change_verification.py.txt": (
                5785,
                "c04a2f979a3e4ecc3b59bf413ac7892a6bef0181b77188a69feb19423e7d7fbd",
            ),
            "report.json": (
                3353,
                "5bf24b1b10ffabfb1f4fb49817e3bf3030542e208dcc2701dd7d96922cd6a817",
            ),
        }
        for name, (size, sha256) in expected.items():
            data = (ARCHIVE / name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha256, name)

    def test_archived_report_exposes_missing_current_evidence(self) -> None:
        report = json.loads((ARCHIVE / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["figures"], [])
        markdown = report["markdown"]
        self.assertIn("placeholder", markdown)
        self.assertIn("cj14839 (queued)", markdown)


if __name__ == "__main__":
    unittest.main()
