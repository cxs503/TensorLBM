"""Tests for X197 — analytic-hull-volume reference for the soft-band effective solid volume.

Verifies the registered claim (theme-suboff-1230-0711-10) acceptance criterion:

* ``V_eff(eps=0.5)/V_an - 1 > 1%`` holds at L = 20/30/40/60/120 (resolution-dependent
  soft-band volume inflation) and is *falsified* at L = 240 (deviation < 1%);
* ``V_eff`` is monotonic non-decreasing in ``eps`` at every L;
* the analytic volume ``V_an`` (independent quadrature) matches the X01
  ``volume_gauss_lu3`` reference to < 1e-6 relative;
* the production ``V_eff`` matches the X169 ``V_eff`` to < 1e-6 relative;
* the saved artifact passes the strict ``--check`` gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pytest

from x197_soft_volume_an import (
    EPS_VALUES,
    OUT,
    X01_JSON,
    X169_JSON,
    analytic_hull_volume,
    effective_solid_volume,
    validate_artifact,
)

LS = [20, 30, 40, 60, 120, 240]

# module-level cache: each (L, eps) effective-volume is computed once and reused
_CACHE: dict[tuple[float, float], dict] = {}


def _eff(L: float, eps: float) -> dict:
    key = (L, eps)
    if key not in _CACHE:
        _CACHE[key] = effective_solid_volume(L, eps)
    return _CACHE[key]


def _an(L: float) -> dict:
    return analytic_hull_volume(L)


def _load_x01_volumes() -> dict[float, float]:
    x01 = json.load(open(X01_JSON, encoding="utf-8"))
    return {float(v["length_lu"]): float(v["volume_analytic_lu3"]) for v in x01["voxel_ladder"]}


def _load_x169_veff() -> dict[tuple[float, float], float]:
    x169 = json.load(open(X169_JSON, encoding="utf-8"))
    out: dict[tuple[float, float], float] = {}
    for Lk, rec in x169["geometry"].items():
        L = float(Lk[2:])
        for ek, e in rec.items():
            out[(L, float(ek[4:]))] = float(e["V_eff"])
    return out


# --------------------------------------------------------------------------- #
# analytic volume
# --------------------------------------------------------------------------- #
def test_analytic_volume_matches_x01():
    """V_an (independent quadrature) must match the X01 analytic volume to < 1e-6.

    X01's voxel ladder covers L = 30/40/60/90/120/180/240 (not L=20); every
    overlapping L is checked.
    """
    x01 = _load_x01_volumes()
    for L in LS:
        an = _an(L)
        if L not in x01:
            continue  # X01 has no reference at this L
        rel = abs(an["V_an"] / x01[L] - 1.0)
        assert rel < 1e-6, f"L={L}: V_an rel diff vs X01 = {rel:.3e}"


def test_prismatic_coefficient_range():
    """Cp = int_0^1 r(xi)^2 dxi must be in the physical hull range (0.5-0.95)."""
    an = _an(20)
    assert 0.5 < an["prismatic_cp"] < 0.95


# --------------------------------------------------------------------------- #
# effective solid volume
# --------------------------------------------------------------------------- #
def test_veff_matches_x169():
    """Production V_eff must match the X169 V_eff to < 1e-6 (same L, same eps)."""
    x169 = _load_x169_veff()
    for L in LS:
        for eps in EPS_VALUES:
            eff = _eff(L, eps)
            key = (L, eps)
            assert key in x169, f"X169 missing ({L}, {eps})"
            rel = abs(eff["V_eff"] / x169[key] - 1.0)
            assert rel < 1e-6, f"L={L} eps={eps}: V_eff rel diff vs X169 = {rel:.3e}"


def test_veff_monotonic_in_eps():
    """V_eff must be monotonic non-decreasing in eps at every L."""
    for L in LS:
        vals = [_eff(L, eps)["V_eff"] for eps in sorted(EPS_VALUES)]
        assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)), f"L={L}: not monotonic"


# --------------------------------------------------------------------------- #
# claim acceptance criterion
# --------------------------------------------------------------------------- #
def test_claim_criterion_pass_low_to_mid_L():
    """V_eff(eps=0.5)/V_an - 1 > 1% must hold at L = 20/30/40/60/120."""
    for L in [20, 30, 40, 60, 120]:
        eff = _eff(L, 0.5)
        an = _an(L)
        dev = (eff["V_eff"] / an["V_an"] - 1.0) * 100.0
        assert dev > 1.0, f"L={L}: dev = {dev:.3f}% (expected > 1%)"


def test_claim_criterion_falsified_at_L240():
    """The >1% criterion is *falsified* at L=240 (deviation < 1%) — honest report."""
    eff = _eff(240, 0.5)
    an = _an(240)
    dev = (eff["V_eff"] / an["V_an"] - 1.0) * 100.0
    assert dev < 1.0, f"L=240: dev = {dev:.3f}% (expected < 1% per prereg)"
    assert dev > 0.0, "soft band must still inflate (positive deviation)"


# --------------------------------------------------------------------------- #
# artifact / strict gate
# --------------------------------------------------------------------------- #
def test_artifact_check_passes():
    """The saved artifact must pass the strict --check gate (quick: anchor rows)."""
    assert OUT.exists(), "artifact missing"
    assert validate_artifact(quick=True) == 0


def test_artifact_verdicts_consistent():
    """Saved verdicts must be internally consistent with the saved table rows."""
    data = json.load(open(OUT, encoding="utf-8"))
    for Lk, rec in data["table"]["rows"].items():
        e05 = rec["per_eps"]["eps=0.5"]
        dev = (e05["V_eff"] / e05["V_an"] - 1.0) * 100.0
        assert data["verdicts"][f"{Lk}_dev_gt_1pct"] == (dev > 1.0)
        assert abs(data["verdicts"][f"{Lk}_dev_pct"] - dev) < 1e-9
        vals = [rec["per_eps"][f"eps={e:g}"]["V_eff"] for e in sorted(EPS_VALUES)]
        mono = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
        assert data["verdicts"][f"{Lk}_monotonic_eps"] == mono
