"""Evidence gate for the minimal differentiable GEMM fast-path example (AD_APP T12).

Runs ``examples/theme-adapp-1230-1401-11_min_gemm_ad_example.py --check`` end to end and
then *independently* recomputes the AD-vs-central-FD gate from the raw values stored in
``docs/theme-adapp-1230-1401-11/results.json`` (it does not trust the stored ``pass``
flags).  Fails closed on any missing file, missing key, non-finite value, stored-flag /
recomputed-value inconsistency, or tolerance miss.

This is a software-derivative verification of the production differentiable fast path
(``differentiable_step_gemm`` via ``tensorlbm.suboff_ad``), not a continuum-accuracy or
performance validation.  Runtime is the example's wall time (~35 s on the CPU runner).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "examples" / "theme-adapp-1230-1401-11_min_gemm_ad_example.py"
RESULTS = REPO / "docs" / "theme-adapp-1230-1401-11" / "results.json"
TOL = 1e-4
GATED = ("r_over_l", "l_over_d_mult")


def _finite(x: object) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def test_example_runs_and_check_passes() -> None:
    assert EXAMPLE.is_file(), f"missing example {EXAMPLE}"
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE), "--check"],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (
        f"example --check exited {proc.returncode}\nSTDERR:\n{proc.stderr[-2000:]}"
    )


def test_results_gate_recomputed_from_raw_values() -> None:
    assert RESULTS.is_file(), f"missing results {RESULTS}"
    res = json.loads(RESULTS.read_text(encoding="utf-8"))

    # case binding: the gate only means something for the predeclared case
    case = res["case"]
    assert case["L"] == 12.0 and case["n_steps"] == 20
    assert case["dtype"] == "float64" and case["solver"] == "gemm"
    assert res["fd"]["tol"] == TOL

    params = res["params"]
    for name in GATED:
        assert name in params, f"missing gated parameter {name}"
        p = params[name]
        for key in ("ad", "fd_h_gate", "rel_err_h_gate"):
            assert key in p, f"{name}: missing key {key}"
        ad, fd = p["ad"], p["fd_h_gate"]
        assert _finite(ad) and _finite(fd), f"{name}: non-finite AD/FD"
        assert fd != 0.0, f"{name}: zero FD gradient (degenerate case)"
        # recompute the gate from the raw values; do not trust the stored flag
        rel = abs(ad - fd) / abs(fd)
        assert math.isfinite(rel), f"{name}: non-finite recomputed rel err"
        assert rel <= TOL, f"{name}: recomputed rel err {rel:.3e} > tol {TOL}"
        # stored flag must agree with the recomputed value (no silent drift)
        assert p["pass"] is True, f"{name}: stored pass flag is not True"
        assert p["rel_err_h_gate"] == pytest.approx(rel, rel=1e-9), (
            f"{name}: stored rel_err_h_gate inconsistent with raw ad/fd"
        )

    assert res["all_pass"] is True, "results.json all_pass is not True"
