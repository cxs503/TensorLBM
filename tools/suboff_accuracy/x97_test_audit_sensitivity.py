"""Tests for the X97 mixed-basis audit (no solver runs; pure functions only)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _path in (_SRC, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools.suboff_accuracy import x97_audit_sensitivity as x97  # noqa: E402


def _x12_flow() -> dict:
    return json.loads(x97.X12_JSON.read_text(encoding="utf-8"))["flow_diagnostic"]


def _x12_ranking() -> dict:
    return json.loads(x97.X12_JSON.read_text(encoding="utf-8"))["ranking"]


def _x12_geo() -> dict:
    return json.loads(x97.X12_JSON.read_text(encoding="utf-8"))["geometric_sensitivity"]


# --------------------------------------------------------------------------- #
# parameter-key mapping
# --------------------------------------------------------------------------- #


def test_param_key_strips_all_suffixes():
    assert x97._param_key("u_in (inflow)") == "u_in"
    assert x97._param_key("u_in_p1pct") == "u_in"
    assert x97._param_key("r_over_l_p1pct") == "r_over_l"
    assert x97._param_key("l_over_d_mult") == "l_over_d"
    assert x97._param_key("l_over_d_p1pct") == "l_over_d"
    assert x97._param_key("nose_len_mult") == "nose_len"
    assert x97._param_key("stern_len_p1pct") == "stern_len"


def test_param_key_unknown_returns_itself():
    assert x97._param_key("S (wetted area)") == "S (wetted area)"
    assert x97._param_key("re_p10pct") == "re"


# --------------------------------------------------------------------------- #
# elasticity decomposition
# --------------------------------------------------------------------------- #


def test_decomposition_sums_to_total_for_every_x12_row():
    flow = _x12_flow()
    for row in flow["rows"]:
        d = x97.decompose_row(row, flow)
        assert d["sum_check"] < 1e-12
        assert d["total"] == pytest.approx(row["dCt_rel"], rel=1e-12)


def test_u_in_decomposition_normalization_is_minus_two():
    """The u_in normalization part is -2 dU/U; the force part cancels most of it."""
    flow = _x12_flow()
    row = next(r for r in flow["rows"] if r["tag"] == "u_in_p1pct")
    d = x97.decompose_row(row, flow)
    # exact: (1/1.01)^2 - 1 = -0.019704 -> elasticity -1.9704 (the -2.0 is first-order)
    assert d["norm_elasticity"] == pytest.approx(-1.9704, abs=1e-3)
    assert d["force_elasticity"] == pytest.approx(1.5704, abs=1e-3)
    assert d["total_elasticity"] == pytest.approx(-0.40, abs=1e-3)


def test_re_and_eps_have_zero_normalization_part():
    """re and eps do not move the normalization (u/S fixed); all change is force."""
    flow = _x12_flow()
    for tag in ("re_p10pct", "eps_m20pct"):
        row = next(r for r in flow["rows"] if r["tag"] == tag)
        d = x97.decompose_row(row, flow)
        assert abs(d["norm_part"]) < 1e-15
        assert d["force_part"] == pytest.approx(d["total"], rel=1e-12)


def test_geometry_row_normalization_matches_area_elasticity():
    """r_over_l's normalization part equals the analytic area elasticity (-dS/S)."""
    flow = _x12_flow()
    row = next(r for r in flow["rows"] if r["tag"] == "r_over_l_p1pct")
    d = x97.decompose_row(row, flow)
    # S(r*1.01)/S0 - 1 ~ +1.02% -> norm_part ~ -1.02%
    assert d["norm_part"] == pytest.approx(-0.0102, abs=1e-4)


def test_decompose_all_max_sum_check_is_zero():
    flow = _x12_flow()
    d = x97.decompose_all(flow)
    assert d["n_rows"] == 7
    assert d["max_sum_check"] < 1e-12


# --------------------------------------------------------------------------- #
# mixed-basis detection
# --------------------------------------------------------------------------- #


def test_mixed_basis_finds_five_duplicate_parameters():
    mix = x97.detect_mixed_basis(_x12_ranking())
    assert mix["n_duplicate_params"] == 5
    for key in ("u_in", "r_over_l", "l_over_d", "nose_len", "stern_len"):
        assert key in mix["duplicates"]


def test_u_in_has_partial_and_total_entries():
    mix = x97.detect_mixed_basis(_x12_ranking())
    es = mix["duplicates"]["u_in"]
    assert len(es) == 2
    partial = next(e for e in es if e["basis"] == "partial")
    total = next(e for e in es if e["basis"] == "total")
    assert partial["elasticity"] == pytest.approx(-2.0, abs=1e-9)
    assert total["elasticity"] == pytest.approx(-0.3999892153636392, abs=1e-9)
    assert partial["ct_impact_pct"] == pytest.approx(2.0, abs=1e-9)
    assert total["ct_impact_pct"] == pytest.approx(0.40, abs=1e-3)


def test_r_over_l_has_partial_and_total_entries():
    mix = x97.detect_mixed_basis(_x12_ranking())
    es = mix["duplicates"]["r_over_l"]
    assert len(es) == 2
    partial = next(e for e in es if e["basis"] == "partial")
    total = next(e for e in es if e["basis"] == "total")
    assert partial["elasticity"] == pytest.approx(1.0206, abs=1e-3)
    assert total["elasticity"] == pytest.approx(-0.829080157, abs=1e-6)


# --------------------------------------------------------------------------- #
# consistent-basis ranking
# --------------------------------------------------------------------------- #


def test_consistent_ranking_eps_is_first():
    cons = x97.consistent_ranking(_x12_flow(), _x12_geo())
    assert cons["ranking"][0]["param"] == "eps_m20pct"
    assert cons["ranking"][0]["ct_impact_pct"] == pytest.approx(34.05, abs=1e-2)


def test_consistent_ranking_u_in_is_fourth_not_second():
    """On a single (total) basis u_in drops from the X12 #2 to #4."""
    cons = x97.consistent_ranking(_x12_flow(), _x12_geo())
    pos = x97.rank_position(cons, "u_in")
    assert pos == 4
    # the X12 ranking put the partial u_in at #2
    assert x97.rank_position(_x12_ranking(), "u_in") == 2


def test_consistent_ranking_has_no_duplicate_parameter():
    cons = x97.consistent_ranking(_x12_flow(), _x12_geo())
    keys = [x97._param_key(e["param"]) for e in cons["ranking"]]
    assert len(keys) == len(set(keys))


def test_consistent_ranking_s_keeps_analytic_minus_one():
    cons = x97.consistent_ranking(_x12_flow(), _x12_geo())
    s = next(e for e in cons["ranking"] if e["param"] == "S (wetted area)")
    assert s["elasticity"] == -1.0
    assert s["basis"] == "partial"


# --------------------------------------------------------------------------- #
# step-count dependence
# --------------------------------------------------------------------------- #


def test_step_count_dependence_ratio_about_2_3():
    s = x97.step_count_dependence()
    assert s["x12_steps"] == 400
    assert s["x56_steps"] == 60
    assert s["x12_u_in_total_elasticity"] == pytest.approx(-0.3999892153636392, abs=1e-9)
    assert s["ratio_abs"] == pytest.approx(2.333176319016543, abs=1e-6)


def test_step_count_dependence_x56_values_from_published_json():
    s = x97.step_count_dependence()
    assert s["x56_u_in_central_log_elasticity_mean"] == pytest.approx(-0.9332453651484509, abs=1e-9)
    assert s["x56_u_in_central_log_elasticity_min"] < s["x56_u_in_central_log_elasticity_max"]


# --------------------------------------------------------------------------- #
# schema / evidence
# --------------------------------------------------------------------------- #


def test_schema_is_x97():
    assert x97.SCHEMA == "suboff-acc/x97-mixed-basis-audit/v1"


def test_perturbation_spec_matches_x12():
    """The audited perturbation spec reproduces the X12 dparam_rel values."""
    flow = _x12_flow()
    for row in flow["rows"]:
        assert row["dparam_rel"] == pytest.approx(
            {
                "u_in_p1pct": 0.01,
                "re_p10pct": 0.10,
                "eps_m20pct": -0.20,
                "r_over_l_p1pct": 0.01,
                "l_over_d_p1pct": 0.01,
                "nose_len_p1pct": 0.01,
                "stern_len_p1pct": 0.01,
            }[row["tag"]],
            abs=1e-9,
        )
