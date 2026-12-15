"""A converged-looking profile alone does not certify stationarity."""
from pathlib import Path
import runpy

import pytest


simulate = runpy.run_path(str(
    Path(__file__).resolve().parents[1] / "benchmarks/verified/poiseuille_2d_bodyforce/run.py"
))["simulate"]


@pytest.mark.parametrize(("options", "expected"), [
    ({"max_steps": 1000}, False),
    ({"max_steps": 2000}, False),
    ({"max_steps": 5000}, True),
    ({"fixed_steps": 1000}, False),
    ({"fixed_steps": 4000}, True),
])
def test_stationarity_verdict(options, expected):
    result = simulate(8, **options)
    assert result["pass"] is expected
    assert max(result["u_numerical"]) > 0
