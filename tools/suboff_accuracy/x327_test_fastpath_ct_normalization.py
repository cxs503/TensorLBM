#!/usr/bin/env python3
"""X327 tests: fast-path C_T normalisation family audit + fail-closed correction.

Covers:
  - independent re-derivation of the pi*D*L-basis C_T matches the production
    ``drag_coefficient`` (suboff_fast_cpu) to machine precision;
  - the correction ratio ``C_T_analytic / C_T_pidl`` equals the closed form
    ``(2*pi*r_over_l) / S_ANALYTIC_L2`` (rel diff <= 1e-12);
  - the analytic-basis C_T is 1.160927945583803x the pi*D*L-basis C_T;
  - fail-closed: non-finite / non-positive / boolean / non-numeric *geometry*
    scalars (``r_over_l``, ``L``, ``u_in``, ``rho0``) raise ``ValueError``;
    ``ct_pidl`` may be any finite real (the production ``drag_coefficient``
    accepts either sign of the force), so a negative/zero C_T is a legal input
    to the linear correction;
  - the audit JSON is written and self-consistent: all 4 modules either define
    ``drag_coefficient`` (pi*D*L) or import/use it from a parent fast module.
"""
from __future__ import annotations

import json
import math
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(__file__))

from x327_fastpath_ct_normalization import (
    S_ANALYTIC_L2,
    audit,
    correct_ct,
    drag_coefficient_analytic,
    drag_coefficient_pidl,
)

# Reference: production suboff_fast_cpu.drag_coefficient (pi*D*L basis).
from tensorlbm.suboff_fast_cpu import drag_coefficient as prod_drag_coefficient

R_OVER_L = 1.0 / (2.0 * 8.57)  # 0.058343057176196034
L = 4.356
U_IN = 2.5
RHO0 = 1000.0
FX = 100.0


def test_pidl_matches_production() -> None:
    """Independent pi*D*L C_T must match the production drag_coefficient."""
    mine = drag_coefficient_pidl(FX, R_OVER_L, L, U_IN, RHO0)
    prod = prod_drag_coefficient(FX, R_OVER_L, L, U_IN, RHO0)
    assert abs(mine - prod) / abs(prod) <= 1e-15, (mine, prod)


def test_correction_ratio_closed_form() -> None:
    """C_T_analytic / C_T_pidl must equal (2*pi*r_over_l) / S_ANALYTIC_L2."""
    ct_pidl = drag_coefficient_pidl(FX, R_OVER_L, L, U_IN, RHO0)
    ct_an = drag_coefficient_analytic(FX, L, U_IN, RHO0)
    ratio = ct_an / ct_pidl
    ratio_closed = (2.0 * math.pi * R_OVER_L) / S_ANALYTIC_L2
    assert abs(ratio - ratio_closed) / ratio_closed <= 1e-12, (ratio, ratio_closed)


def test_correction_ratio_value() -> None:
    """The correction ratio must be 1.160927945583803 (SP0-consistent)."""
    ct_pidl = drag_coefficient_pidl(FX, R_OVER_L, L, U_IN, RHO0)
    ct_an = drag_coefficient_analytic(FX, L, U_IN, RHO0)
    ratio = ct_an / ct_pidl
    assert abs(ratio - 1.160927945583803) / 1.160927945583803 <= 1e-12, ratio


def test_correct_ct() -> None:
    """correct_ct must map pi*D*L C_T to analytic C_T."""
    ct_pidl = drag_coefficient_pidl(FX, R_OVER_L, L, U_IN, RHO0)
    ct_an = drag_coefficient_analytic(FX, L, U_IN, RHO0)
    corrected = correct_ct(ct_pidl, R_OVER_L, L, U_IN, RHO0)
    assert abs(corrected - ct_an) / abs(ct_an) <= 1e-12, (corrected, ct_an)


def test_fail_closed_geometry() -> None:
    """Non-finite / non-positive / boolean / non-numeric geometry scalars must be rejected."""
    for bad in [float("nan"), float("inf"), -1.0, 0.0, True, "x"]:
        try:
            correct_ct(1.0, bad, L, U_IN, RHO0)  # bad r_over_l
            raise AssertionError(f"accepted bad r_over_l {bad!r}")
        except (ValueError, TypeError):
            pass
        try:
            correct_ct(1.0, R_OVER_L, bad, U_IN, RHO0)  # bad L
            raise AssertionError(f"accepted bad L {bad!r}")
        except (ValueError, TypeError):
            pass
        try:
            correct_ct(1.0, R_OVER_L, L, bad, RHO0)  # bad u_in
            raise AssertionError(f"accepted bad u_in {bad!r}")
        except (ValueError, TypeError):
            pass
        try:
            correct_ct(1.0, R_OVER_L, L, U_IN, bad)  # bad rho0
            raise AssertionError(f"accepted bad rho0 {bad!r}")
        except (ValueError, TypeError):
            pass
    # Also for the raw drag coefficient geometry scalars.
    for bad in [float("nan"), -1.0, 0.0]:
        try:
            drag_coefficient_pidl(FX, bad, L, U_IN, RHO0)
            raise AssertionError(f"accepted bad r_over_l {bad!r}")
        except ValueError:
            pass


def test_ct_pidl_any_finite_legal() -> None:
    """ct_pidl may be negative/zero (linear correction, force sign is legal).""" 
    neg = correct_ct(-1.0, R_OVER_L, L, U_IN, RHO0)
    assert neg == -1.1609279455838029  # -1.0 * ratio
    zero = correct_ct(0.0, R_OVER_L, L, U_IN, RHO0)
    assert zero == 0.0


def test_audit_json() -> None:
    """The audit must write a self-consistent JSON: all 4 modules either define
    ``drag_coefficient`` (pi*D*L) or import/use it from a parent fast module."""
    res = audit()
    assert len(res["modules"]) == 4
    for name, m in res["modules"].items():
        # Every module must either define drag_coefficient or import/use it.
        assert m["has_drag_coefficient_def"] or m["imported_from"] or m["method_calls"], name
    # The two defining modules must carry the pi*D*L constant.
    assert res["modules"]["suboff_fast_cpu"]["pidl_constant"] == 2.0 * math.pi
    assert res["modules"]["suboff_ad"]["pidl_constant"] == 2.0 * math.pi
    # The two non-defining modules must route to a parent.
    assert "tensorlbm.suboff_fast_cpu" in res["modules"]["suboff_fast_dist"]["imported_from"]
    assert "cfg.drag_coefficient" in res["modules"]["suboff_ad_shard"]["method_calls"]
    assert abs(res["ratio_rel_diff"]) <= 1e-12
    assert abs(res["rel_err_pct"] - (-13.862009799658672)) <= 1e-9
    # All geometry fail-closed probes must be rejected.
    for k, v in res["fail_closed"].items():
        if k.startswith("r_over_l=") or k.startswith("L="):
            assert v == "rejected", (k, v)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
