"""Pinned contracts of the X51 independent float64 D3Q19 reference for the SUBOFF fast path.

The tool ``tools/suboff_accuracy/x51_fp64_reference.py`` re-implements the production SUBOFF
fast-path step (float32 GEMM BGK + soft NoDynamics geometry + production closures + soft
bounce-back) from scratch in NumPy float64 and derives the drag through two independent routes
(momentum-exchange probe formula and global x-momentum bookkeeping of the full step).  These tests
pin:

* the re-derived lattice tables and equilibrium agree with the repository matrices;
* collision + soft mix conserve momentum per cell;
* the global momentum balance closes against the momentum-exchange force (the force formula's
  sign and factor 2 are checked on the fields, not on the formula);
* the production float32 fast path agrees with the float64 reference in state and force at the
  pre-declared tolerances (field max relative difference <= 1e-5, force relative difference
  <= 1e-4 on steps with |fx| >= 1% of the peak force);
* the body-free control (fluid weight identically 1) keeps the uniform equilibrium and reports a
  zero force exactly (no spurious background force);
* the committed evidence JSON obeys the pre-declared bounds.

All runs are micro scale (L <= 20, <= 5 steps) and stay inside the container.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOOLS = os.path.join(_REPO, "tools", "suboff_accuracy")
for _p in (os.path.join(_REPO, "src"), _TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import x51_fp64_reference as xr  # noqa: E402

from tensorlbm import gemm_step as gs  # noqa: E402

L_T = 12.0
EVIDENCE = os.path.join(_REPO, "docs", "suboff_accuracy", "X51_evidence.json")


def test_lattice_tables_match_production() -> None:
    assert xr.C.tolist() == gs.C
    assert xr.OPP.tolist() == gs.OPP
    assert xr.FLIP_Y.tolist() == gs.FLIP_Y
    assert xr.FLIP_Z.tolist() == gs.FLIP_Z
    assert [(c[2], c[1], c[0]) for c in xr.C.tolist()] == [tuple(s) for s in gs.SHIFTS]
    assert sorted(xr.IN_Y_POS) == sorted(gs.IN_Y_POS)
    assert sorted(xr.IN_Z_NEG) == sorted(gs.IN_Z_NEG)
    assert sorted(xr.OUT_X) == sorted(gs.OUTGOING_X)
    assert xr.WEIGHTS.sum() == pytest.approx(1.0, abs=1e-15)
    assert xr.WEIGHTS[xr.C.tolist().index([0, 0, 0])] == pytest.approx(1.0 / 3.0, abs=1e-15)


def test_rederived_equilibrium_matches_repository_matrix() -> None:
    rng = np.random.default_rng(20261229)
    shape = (5, 4, 6)
    rho = 1.0 + 0.05 * rng.standard_normal(shape)
    jx, jy, jz = (0.03 * rng.standard_normal(shape) for _ in range(3))
    mine = xr.feq(rho, jx, jy, jz)
    a = gs._equilibrium_matrix_np()  # (19, 10): feq = A @ [rho; J; K]
    k = [jx * jx / rho, jy * jy / rho, jz * jz / rho, jx * jy / rho, jx * jz / rho, jy * jz / rho]
    stack = np.stack([rho, jx, jy, jz, *k]).reshape(10, -1)
    repo = (a @ stack).reshape((19,) + shape)
    assert np.abs(mine - repo).max() / np.abs(repo).max() < 1e-12


def test_collision_and_mix_conserve_momentum_and_walls_keep_x_momentum() -> None:
    L, steps = L_T, 3
    w = xr.fluid_weight(L)
    ref = xr.run_reference(L, steps, init="uniform")
    assert ref["grid"] == list(w.shape)
    peak = max(abs(h["fx_probe"]) for h in ref["hist"])
    assert peak > 0.0
    for h in ref["hist"]:
        assert h["collision_momentum_err"] < 1e-13 * max(1.0, peak)
        assert abs(h["dP_walls"]) < 1e-11 * peak
        assert abs(h["dP_stream"]) < 1e-11 * peak


def test_momentum_balance_closes_against_probe_force() -> None:
    ref = xr.run_reference(L_T, 5, init="uniform")
    peak = max(abs(h["fx_probe"]) for h in ref["hist"])
    for h in ref["hist"]:
        assert h["closure_abs"] / peak < 1e-9
        # the bounce-back is the only x-momentum sink: F = -dP_bounce
        assert h["fx_probe"] == pytest.approx(-h["dP_bounce"], rel=1e-10, abs=1e-12 * peak)
        # the step's momentum budget adds up: dP_total = sum of the stage deltas
        stages = h["dP_stream"] + h["dP_walls"] + h["dP_inlet"] + h["dP_outlet"] + h["dP_bounce"]
        assert abs(stages - h["dP_total"]) / peak < 1e-12


@pytest.mark.parametrize("init", ["uniform", "rest"])
def test_fast_path_matches_fp64_reference(init: str) -> None:
    case = xr.compare_case(L_T, 5, init=init, quick=True)
    assert case["fast_finite"] is True
    assert case["field_max_rel_diff"] <= 1e-5, case["field_max_rel_diff"]
    assert case["n_significant_steps"] >= 1
    assert case["fx_rel_max_significant_steps"] <= 1e-4, case["fx_rel_max_significant_steps"]
    assert case["closure_rel_max"] <= 1e-9, case["closure_rel_max"]
    assert case["fx_fast_first"] * case["fx_ref_first"] > 0.0  # same sign


def test_body_free_control_has_zero_force_and_no_drift() -> None:
    out = xr.compare_null_case()
    assert out["fx_ref_max_abs"] == 0.0
    assert out["fx_fast_max_abs"] == 0.0
    assert out["field_drift_ref"] == 0.0
    assert out["fast_bbox_cells"] == 0
    assert out["fast_sres_finite"] is True


def test_committed_evidence_obeys_predeclared_bounds() -> None:
    if not os.path.exists(EVIDENCE):
        pytest.skip("X51_evidence.json not generated in this checkout")
    with open(EVIDENCE, encoding="utf-8") as fh:
        ev = json.load(fh)
    assert ev["schema"] == "x51-suboff-fast-path-fp64-reference/1"
    assert len(ev["cases"]) >= 3
    for c in ev["cases"]:
        assert c["fast_finite"] is True
        assert c["field_max_rel_diff"] <= 1e-5, (c["L"], c["init"], c["field_max_rel_diff"])
        assert c["fx_rel_max_significant_steps"] <= 1e-4, (c["L"], c["init"])
        assert c["closure_rel_max"] <= 1e-9, (c["L"], c["init"])
        assert c["n_significant_steps"] >= 1
        assert len(c["fx_ref"]) == c["steps"] == len(c["fx_fast"])
    assert ev["null_case"]["fx_fast_max_abs"] == 0.0
    if "drift_profile" in ev:
        rows = ev["drift_profile"]["rows"]
        assert [r["steps"] for r in rows] == ev["drift_profile"]["checkpoints"]
        assert all(r["field_max_rel_diff"] <= 1e-5 for r in rows)
