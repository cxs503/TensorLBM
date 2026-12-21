"""Consistency + reproduction guard for LBM-COUPETTE-LINEAR verdict (mission 33728 R2).

Checks:
  * ``benchmarks/LBM-COUPETTE-LINEAR/run.py::run_couette`` (spec parameters)
    reproduces the committed ``results.json`` and meets the predeclared 2 %
    tolerance on the primary metric ``u_profile_max_rel_err``;
  * ``verdict.json`` is internally consistent with ``results.json`` and
    ``results_independent.json`` (no hand-copied numbers), carries
    ``mission_id=33728``/``round=2`` and lists existing artifacts;
  * the audited reference values are the ones used (tau_w from nu=(tau-0.5)/3).

Run: OMP_NUM_THREADS=4 PYTHONPATH=src pytest -q tests/test_couette_linear_verdict.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "benchmarks" / "LBM-COUPETTE-LINEAR"
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))


def _load_run_module():
    spec = importlib.util.spec_from_file_location("couette_linear_run", CASE / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fresh_result():
    mod = _load_run_module()
    return mod.run_couette(nx=32, ny=32, U_lid=0.1, tau=0.8, steps=2000, avg_steps=200)


def test_spec_run_reproduces_and_passes(fresh_result) -> None:
    committed = json.loads((CASE / "results.json").read_text())
    r = fresh_result["results"]
    r0 = committed["results"]
    assert fresh_result["params"]["nu"] == pytest.approx(0.1)  # (tau-0.5)/3 at tau=0.8
    assert r["max_rel_error"] <= 0.02
    # deterministic float32 run: committed values reproduced within 1e-6 abs
    for key in (
        "max_rel_error",
        "mean_rel_error",
        "l2_rel_error",
        "u_profile_slope_numerical",
        "wall_shear_stress_numerical",
    ):
        assert abs(r[key] - r0[key]) <= 1e-6 + 1e-4 * abs(r0[key]), key


def test_verdict_is_consistent_with_artifacts() -> None:
    v = json.loads((CASE / "verdict.json").read_text())
    res = json.loads((CASE / "results.json").read_text())
    ind = json.loads((CASE / "results_independent.json").read_text())

    assert v["mission_id"] == 33728 and v["round"] == 2
    assert v["verdict"] == (
        "PASS" if res["results"]["max_rel_error"] <= v["tolerance"]["rel_tol"] else "FAIL"
    )
    assert v["verdict"] == "PASS"
    assert v["headline"].split()[0] == v["verdict"]  # headline starts with PASS/FAIL
    assert v["got"]["u_profile_max_rel_err"] == pytest.approx(
        res["results"]["max_rel_error"], rel=1e-12
    )
    assert v["got"]["u_profile_slope"] == pytest.approx(
        res["results"]["u_profile_slope_numerical"], rel=1e-12
    )
    assert v["rel_error"]["u_profile_max_rel_err"] == pytest.approx(
        res["results"]["max_rel_error"], rel=1e-12
    )

    # audited reference values (nu=(tau-0.5)/3=0.1; H=ny-2=30)
    assert v["ref"]["u_profile_slope"] == pytest.approx(0.1 / 30, rel=1e-12)
    assert v["ref"]["wall_shear_stress"] == pytest.approx(0.1 * 0.1 / 30, rel=1e-12)
    assert v["got"]["tau_w_population_flux"] == pytest.approx(
        ind["stress_crosscheck"]["tau_w_population_flux"], rel=1e-12
    )
    assert ind["stress_crosscheck"]["rel_err_flux_vs_analytic"] < 0.02
    assert ind["stress_crosscheck"]["flux_flatness_rel"] < 0.01

    # every artifact exists in the work tree
    for a in v["artifacts"]:
        assert (REPO / a).exists(), a
    assert v["repro_cmd"]
