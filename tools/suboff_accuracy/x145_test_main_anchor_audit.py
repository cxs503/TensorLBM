"""Tests for the X145 main-anchor faithful-transcription audit."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import pytest

from tools.suboff_accuracy.x145_main_anchor_audit import (
    CT_FROZEN,
    RE_FROZEN,
    TABLE14_BARE,
    audit,
    ct,
    implied_nu,
    rel_err,
    reynolds,
    speed_mps,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_table14_has_six_bare_hull_points() -> None:
    assert len(TABLE14_BARE) == 6
    assert TABLE14_BARE[0] == (5.92, 87.40)
    assert TABLE14_BARE[-1] == (17.99, 697.0)


def test_speed_conversion() -> None:
    # 5.92 kn * 0.514444 = 3.04550848 m/s
    v = speed_mps(Decimal("5.92"))
    assert abs(float(v) - 3.04550848) < 1e-9


def test_reynolds_5p92_matches_frozen() -> None:
    v = speed_mps(Decimal("5.92"))
    re = reynolds(v)
    # frozen Re_L = 1.1647e7; recomputed = 1.1647265e7
    assert abs(float(re) - 1.164726509120281e7) < 1e-3
    assert rel_err(re, RE_FROZEN) < Decimal("0.001")


def test_ct_5p92_wsa_matches_frozen() -> None:
    v = speed_mps(Decimal("5.92"))
    ct_wsa = ct(Decimal("87.40"), v, Decimal("5.998"))
    # frozen C_T = 0.003142; recomputed (WSA=5.998) = 0.003142066
    assert abs(float(ct_wsa) - 0.0031420662705313055) < 1e-12
    assert rel_err(ct_wsa, CT_FROZEN) < Decimal("0.005")


def test_ct_5p92_analytic_within_half_percent() -> None:
    v = speed_mps(Decimal("5.92"))
    ct_an = ct(Decimal("87.40"), v, Decimal("5.991554684"))
    # analytic-area C_T = 0.003145446, +0.11% vs frozen
    assert abs(float(ct_an) - 0.003145446296430192) < 1e-12
    assert rel_err(ct_an, CT_FROZEN) < Decimal("0.005")


def test_other_points_all_gt_half_percent() -> None:
    v = audit()
    for r in v["rows"][1:]:
        assert r["rel_err_vs_frozen_WSA"] > 0.005
        assert r["rel_err_vs_frozen_analytic"] > 0.005


def test_ct_ladder_monotonic_non_increasing() -> None:
    v = audit()
    assert v["adjudication"]["C_T_ladder_monotonic_non_increasing_WSA"] is True
    assert v["adjudication"]["C_T_ladder_monotonic_non_increasing_analytic"] is True


def test_implied_nu_in_band() -> None:
    v = audit()
    assert v["adjudication"]["nu_in_1e6_1e3e6_band"] is True
    nu = v["adjudication"]["5p92kn_implied_nu"]
    assert 1.0e-6 <= nu <= 1.3e-6


def test_x138_hypothesis_all_true() -> None:
    v = audit()
    for k, val in v["x138_hypothesis"].items():
        assert val is True, f"X138 claim {k} not confirmed"


def test_audit_json_roundtrip() -> None:
    v = audit()
    # JSON-serialisable and schema-tagged
    assert v["schema"] == "suboff-accuracy-x145-main-anchor-audit/v1"
    assert len(v["rows"]) == 6
    json.dumps(v)  # must not raise


def test_implied_nu_formula() -> None:
    # nu = V*L/Re; for 5.92 kn, Re=1.1647e7 -> nu=1.139e-6
    v = speed_mps(Decimal("5.92"))
    re = reynolds(v)
    nu = implied_nu(re, v)
    assert abs(float(nu) - 1.139e-6) < 1e-12


def test_ct_ladder_strictly_decreasing() -> None:
    """The experimental C_T is strictly decreasing with speed (benchmark M2)."""
    v = audit()
    ct_series = [r["C_T_WSA5p998"] for r in v["rows"]]
    for i in range(len(ct_series) - 1):
        assert ct_series[i] > ct_series[i + 1]
