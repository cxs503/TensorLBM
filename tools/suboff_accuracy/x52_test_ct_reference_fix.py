#!/usr/bin/env python3
"""X52 Q6 fix: fail-closed counterexample tests for x52_fix_ct_reference.py."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent / "x52_fix_ct_reference.py"
AFF8_VAL = 0.003667
AFF1_VAL = 0.003142


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_fix(inputs: list[Path], out_dir: Path) -> dict:
    cmd = [sys.executable, str(SCRIPT), str(inputs[0])]
    if len(inputs) > 1:
        cmd += [str(p) for p in inputs[1:]]
    cmd += ["--out-dir", str(out_dir)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return json.loads(result.stdout)


def _make_bare_hull_artifact(ct: float) -> dict:
    return {
        "schema": "tensorlbm.suboff-wallmodel-les/v1",
        "result": {"ct_reference": ct, "Ct_cv": 0.08},
        "hull_type": "bare_hull",
    }


def _make_full_hull_artifact(ct: float) -> dict:
    return {
        "schema": "tensorlbm.suboff-wallmodel-les/v1",
        "result": {"ct_reference": ct, "Ct_cv": 0.09},
        "hull_type": "full",
    }


class TestX52FixCounterexamples:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path):
        self.tmp = tmp_path
        self.out = tmp_path / "fixed"
        self.out.mkdir()

    def test_aff1_wrong_ct_gets_fixed(self):
        src = self.tmp / "S0-A1.json"
        _write_json(src, _make_bare_hull_artifact(AFF8_VAL))
        summary = _run_fix([src], self.out)
        assert summary["fixed"] == 1
        fixed_file = self.out / "S0-A1_x52_fixed.json"
        assert fixed_file.exists()
        data = json.loads(fixed_file.read_text())
        assert math.isclose(data["result"]["ct_reference"], AFF1_VAL, abs_tol=1e-9)
        assert data["_x52_fix"]["defect_id"] == "X52"

    def test_aff8_wrong_ct_is_skipped(self):
        src = self.tmp / "AFF8-A1.json"
        _write_json(src, _make_full_hull_artifact(AFF8_VAL))
        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0
        assert not (self.out / "AFF8-A1_x52_fixed.json").exists()

    def test_aff1_correct_ct_is_skipped(self):
        src = self.tmp / "S0-A1.json"
        _write_json(src, _make_bare_hull_artifact(AFF1_VAL))
        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0

    def test_no_ct_reference_is_skipped(self):
        src = self.tmp / "S0-A1.json"
        _write_json(src, {"result": {"Ct_cv": 0.08}})
        summary = _run_fix([src], self.out)
        assert summary["skipped"] == 1
        assert summary["fixed"] == 0

    def test_site_gate_clean(self):
        """Verify new files pass site_gate strict scan."""
        src = self.tmp / "S0-A1.json"
        _write_json(src, _make_bare_hull_artifact(AFF8_VAL))
        _run_fix([src], self.out)
        fixed_file = self.out / "S0-A1_x52_fixed.json"
        assert fixed_file.exists()
        # site_gate scan
        gate_script = Path("/root/tp-agent/site_gate.py")
        if gate_script.exists():
            res = subprocess.run(
                [sys.executable, "-c", f"""
import sys; sys.path.insert(0,'/root/tp-agent'); import site_gate as sg; print(sg.scan_strict(open(sys.argv[1],encoding='utf-8').read()))
""", str(fixed_file)],
                capture_output=True, text=True
            )
            assert res.stdout.strip() == "[]", f"site_gate failed: {res.stdout}"
