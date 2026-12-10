"""Check the m31081 launch contract and the verdict of its archived data."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.pending.sphere_drag_re_sweep.run import build_run_plan

CASE_DIR = Path(__file__).resolve().parents[2] / "benchmarks/pending/sphere_drag_re_sweep"


def test_stored_partial_sweep_is_rejected(tmp_path):
    archive = CASE_DIR / "results.json"
    result = subprocess.run(
        [
            sys.executable,
            str(CASE_DIR / "test_sphere_drag_accuracy.py"),
            "--results",
            str(archive),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    assert "INCOMPLETE: Missing or unfinished Re/D pairs" in result.stdout
    assert "Re10_D40 (ForceConsistency): FAIL (err=20.92)" in result.stdout
    assert "ALL TESTS PASSED" not in result.stdout


def test_planner_uses_the_declared_sweep_and_grid_pairs():
    params = json.loads((CASE_DIR / "case.json").read_text())["params"]
    args = argparse.Namespace(
        sweep=True,
        grid_study=True,
        Re=",".join(map(str, params["Re"])),
        D="40",
        steps=None,
    )
    plan = build_run_plan(args)
    expected = {(re, 40) for re in params["Re"]}
    expected.update((re, d) for re in params["grid_study"]["Re"] for d in params["grid_study"]["D"])
    assert len(plan) == len(expected) == 14
    assert {(re, d) for re, d, _ in plan} == expected
    assert all(steps == params["steps"][f"Re{re:g}_D40"] * 40 // d for re, d, steps in plan)

    args.sweep = False
    grid_plan = build_run_plan(args)
    assert len(grid_plan) == 9
    assert set(grid_plan) <= set(plan)

    args.sweep = True
    args.D = "20,40"
    with pytest.raises(ValueError, match="same number of values"):
        build_run_plan(args)
