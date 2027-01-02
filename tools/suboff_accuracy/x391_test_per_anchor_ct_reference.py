#!/usr/bin/env python3
"""X391 regression tests: per-anchor ct_reference fix validation.

Tests that:
1. The X52 fix (single value 0.003142) is INCORRECT for A3 and A5
2. The X391 fix (per-anchor values) is CORRECT for all 4 anchors
3. The fixed files have the correct ct_reference values
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent / "x391_per_anchor_ct_reference.py"

# Expected correct C_T values from Table 14 (bare hull, WSA=5.998)
EXPECTED_CT = {
    "A1": 0.003142,
    "A3": 0.002992,
    "A5": 0.002839,
    "G0": 0.003142,  # Same speed as A1
}

# X52 fix values (all set to 0.003142) - WRONG for A3 and A5
X52_FIX_CT = {
    "A1": 0.003142,
    "A3": 0.003142,  # WRONG
    "A5": 0.003142,  # WRONG
    "G0": 0.003142,
}

# Original buggy values (all 0.003667, AFF-8)
ORIGINAL_CT = 0.003667

# Filename mapping: anchor -> filename
ANCHOR_FILENAME = {
    "A1": "S0-A1.json",
    "A3": "S0-A3.json",
    "A5": "S0-A5.json",
    "G0": "S0-A1-G0.json",  # G0 is coarse grid of A1
}


def _run_fix(inputs: list[Path], out_dir: Path) -> dict:
    cmd = [sys.executable, str(SCRIPT)] + [str(p) for p in inputs] + [
        "--out-dir",
        str(out_dir),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return json.loads(result.stdout)


def _make_bare_hull_artifact(ct: float) -> dict:
    return {
        "schema": "tensorlbm.suboff-wallmodel-les/v1",
        "result": {"ct_reference": ct, "Ct_cv": 0.08},
        "hull_type": "bare_hull",
    }


class TestX391PerAnchorFix:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path):
        self.tmp = tmp_path
        self.out = tmp_path / "fixed"
        self.out.mkdir()

    def test_x391_fixes_all_4_anchors_from_original(self):
        """X391 fix should fix all 4 bare-hull artifacts with correct per-anchor values.
        
        Input: all artifacts have ct_reference=0.003667 (AFF-8, the X52 bug).
        Output: each artifact gets its correct per-anchor C_T from Table 14.
        """
        artifacts = []
        for anchor, filename in ANCHOR_FILENAME.items():
            src = self.tmp / filename
            # Start with the buggy X52 value (0.003667)
            src.write_text(
                json.dumps(_make_bare_hull_artifact(ORIGINAL_CT), indent=2),
                encoding="utf-8",
            )
            artifacts.append(src)

        summary = _run_fix(artifacts, self.out)
        assert summary["fixed"] == 4
        assert summary["skipped"] == 0

        # Verify each fixed file has correct ct_reference
        for anchor, expected_ct in EXPECTED_CT.items():
            filename = ANCHOR_FILENAME[anchor]
            fixed_file = self.out / f"{filename.replace('.json', '')}_x391_fixed.json"
            assert fixed_file.exists(), f"Missing fixed file for {anchor}"
            data = json.loads(fixed_file.read_text())
            actual_ct = data["result"]["ct_reference"]
            assert math.isclose(
                actual_ct, expected_ct, abs_tol=1e-9
            ), f"{anchor}: expected {expected_ct}, got {actual_ct}"

    def test_x391_a3_correct_value(self):
        """A3 should be 0.002992, not 0.003142 (X52 fix was wrong)."""
        src = self.tmp / ANCHOR_FILENAME["A3"]
        src.write_text(
            json.dumps(_make_bare_hull_artifact(ORIGINAL_CT), indent=2),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["fixed"] == 1
        fixed_file = self.out / "S0-A3_x391_fixed.json"
        data = json.loads(fixed_file.read_text())
        actual_ct = data["result"]["ct_reference"]
        assert math.isclose(actual_ct, 0.002992, abs_tol=1e-9)
        # Verify X52 fix value would be wrong
        assert not math.isclose(actual_ct, 0.003142, abs_tol=1e-9)

    def test_x391_a5_correct_value(self):
        """A5 should be 0.002839, not 0.003142 (X52 fix was wrong)."""
        src = self.tmp / ANCHOR_FILENAME["A5"]
        src.write_text(
            json.dumps(_make_bare_hull_artifact(ORIGINAL_CT), indent=2),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["fixed"] == 1
        fixed_file = self.out / "S0-A5_x391_fixed.json"
        data = json.loads(fixed_file.read_text())
        actual_ct = data["result"]["ct_reference"]
        assert math.isclose(actual_ct, 0.002839, abs_tol=1e-9)
        # Verify X52 fix value would be wrong
        assert not math.isclose(actual_ct, 0.003142, abs_tol=1e-9)

    def test_x391_g0_same_as_a1(self):
        """G0 (coarse grid of A1) should have same ct_reference as A1."""
        src = self.tmp / ANCHOR_FILENAME["G0"]
        src.write_text(
            json.dumps(_make_bare_hull_artifact(ORIGINAL_CT), indent=2),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["fixed"] == 1
        fixed_file = self.out / "S0-A1-G0_x391_fixed.json"
        data = json.loads(fixed_file.read_text())
        actual_ct = data["result"]["ct_reference"]
        assert math.isclose(actual_ct, 0.003142, abs_tol=1e-9)

    def test_x391_skips_non_bare_hull(self):
        """Full hull artifacts should be skipped."""
        src = self.tmp / "AFF8-A1.json"
        src.write_text(
            json.dumps(
                {
                    "schema": "tensorlbm.suboff-wallmodel-les/v1",
                    "result": {"ct_reference": 0.003667, "Ct_cv": 0.09},
                    "hull_type": "full",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0

    def test_x391_skips_already_correct(self):
        """Artifacts with correct ct_reference should be skipped."""
        src = self.tmp / ANCHOR_FILENAME["A1"]
        src.write_text(
            json.dumps(
                {
                    "schema": "tensorlbm.suboff-wallmodel-les/v1",
                    "result": {"ct_reference": 0.003142, "Ct_cv": 0.08},
                    "hull_type": "bare_hull",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0

    def test_x391_skips_no_ct(self):
        """Artifacts without ct_reference should be skipped."""
        src = self.tmp / ANCHOR_FILENAME["A1"]
        src.write_text(
            json.dumps(
                {
                    "schema": "tensorlbm.suboff-wallmodel-les/v1",
                    "result": {"Ct_cv": 0.08},
                    "hull_type": "bare_hull",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0

    def test_x391_summary_has_correct_schema(self):
        """Summary should have correct schema and counts."""
        src = self.tmp / ANCHOR_FILENAME["A1"]
        src.write_text(
            json.dumps(
                {
                    "schema": "tensorlbm.suboff-wallmodel-les/v1",
                    "result": {"ct_reference": 0.003667, "Ct_cv": 0.08},
                    "hull_type": "bare_hull",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        summary = _run_fix([src], self.out)
        assert summary["schema"] == "suboff-accuracy-x391-per-anchor-fix/v1"
        assert summary["total"] == 1
        assert summary["fixed"] == 1
        assert summary["skipped"] == 0

    def test_x391_fix_metadata(self):
        """Fixed files should have _x391_fix metadata."""
        src = self.tmp / ANCHOR_FILENAME["A3"]
        src.write_text(
            json.dumps(
                {
                    "schema": "tensorlbm.suboff-wallmodel-les/v1",
                    "result": {"ct_reference": 0.003667, "Ct_cv": 0.08},
                    "hull_type": "bare_hull",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        _run_fix([src], self.out)
        fixed_file = self.out / "S0-A3_x391_fixed.json"
        data = json.loads(fixed_file.read_text())
        assert "_x391_fix" in data
        assert data["_x391_fix"]["defect_id"] == "X52"
        assert data["_x391_fix"]["anchor"] == "A3"
        assert data["_x391_fix"]["original_ct"] == 0.003667
        assert math.isclose(
            data["_x391_fix"]["corrected_ct"], 0.002992, abs_tol=1e-9
        )
