#!/usr/bin/env python3
"""X268 counterexample and control tests for the X21 Re-basis repair proposal.

Defect arm: the three real archived anchors (S0-A1/A3/A5) share one
``resolved_reynolds`` = 1e5 with three distinct ``re_anchor`` values, so the
cross-anchor check must flag 3/3.  Control arms must not false-positive.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "suboff_accuracy"))

from x268_x21_re_basis_fix import (  # noqa: E402
    FIX_DIFF,
    RUNS_DIR,
    SOLVER_RUN,
    _diff_apply_check,
    _diff_apply_compile,
    _illegal_inputs,
    _legal_api_matrix,
    build_evidence,
    check_re_basis,
    re_ladder_factor,
)


def _load_real(name: str) -> dict:
    return json.loads((RUNS_DIR / f"{name}.json").read_text())


# ---------------------------------------------------------------------------
# Defect arm: real archived records
# ---------------------------------------------------------------------------
def test_defect_arm_three_real_anchors_flagged():
    records = [_load_real(n) for n in ("S0-A1", "S0-A3", "S0-A5")]
    res = check_re_basis(records)
    assert res["defect_present"] is True
    assert res["n_flagged_groups"] == 1
    g = res["flagged_groups"][0]
    assert g["n_records"] == 3
    assert len(g["distinct_re_anchor"]) == 3
    assert g["resolved_reynolds"] == 1.0e5
    assert "cannot be attributed to the collision Reynolds number" in g["conclusion"]


def test_defect_arm_ladder_factors_match_x21():
    records = [_load_real(n) for n in ("S0-A1", "S0-A3", "S0-A5")]
    res = check_re_basis(records)
    # X21 transcribes to 4 sig figs; gate is the 4-sig-fig rounding tolerance.
    refs = {"S0-A1": 8.586e-3, "S0-A3": 4.293e-3, "S0-A5": 3.177e-3}
    for entry in res["per_record"]:
        ref = refs[entry["run_id"]]
        assert entry["re_ladder_factor"] is not None
        assert abs(entry["re_ladder_factor"] - ref) / ref <= 1e-4


# ---------------------------------------------------------------------------
# Control arms: no false positives
# ---------------------------------------------------------------------------
def test_control_single_anchor_not_flagged():
    res = check_re_basis([_load_real("S0-A1")])
    assert res["defect_present"] is False
    assert res["n_flagged_groups"] == 0


def test_control_distinct_collision_re_not_flagged():
    records = [
        {"benchmark_meta": {"run_id": "syn-A", "re_anchor": 1.0e7, "resolved_reynolds": 1.0e5}},
        {"benchmark_meta": {"run_id": "syn-B", "re_anchor": 2.0e7, "resolved_reynolds": 2.0e5}},
    ]
    res = check_re_basis(records)
    assert res["defect_present"] is False


def test_control_same_anchor_repeated_not_flagged():
    # Same re_anchor repeated under one collision Re is NOT the X21 defect
    # (the defect requires >= 2 distinct declared anchors).
    records = [
        {"benchmark_meta": {"run_id": "syn-A1", "re_anchor": 1.0e7, "resolved_reynolds": 1.0e5}},
        {"benchmark_meta": {"run_id": "syn-A2", "re_anchor": 1.0e7, "resolved_reynolds": 1.0e5}},
    ]
    res = check_re_basis(records)
    assert res["defect_present"] is False


def test_missing_fields_recorded_as_error_not_crash():
    res = check_re_basis([{"benchmark_meta": {"run_id": "syn-X"}}, _load_real("S0-A1")])
    assert res["per_record"][0]["error"] is not None
    assert res["per_record"][0]["re_ladder_factor"] is None
    # The single valid record alone must not create a flagged group.
    assert res["defect_present"] is False


# ---------------------------------------------------------------------------
# Ladder-factor pure function
# ---------------------------------------------------------------------------
def test_ladder_factor_identity_24_cases():
    out = _legal_api_matrix()
    assert out["n_cases"] == 24
    assert out["max_rel_err"] <= 1e-12
    assert out["pass"] is True


def test_ladder_factor_known_value():
    got = re_ladder_factor(1.1647265e7, 1.0e5)
    assert abs(got - 1.0e5 / 1.1647265e7) <= 1e-15


@pytest.mark.parametrize(
    "ra,rr",
    [
        (0.0, 1.0e5),
        (1.0e7, 0.0),
        (-1.0e7, 1.0e5),
        (1.0e7, -1.0e5),
        (float("nan"), 1.0e5),
        (1.0e7, float("nan")),
        (float("inf"), 1.0e5),
        (1.0e7, float("inf")),
        (True, 1.0e5),
        (1.0e7, True),
        (None, 1.0e5),
        (1.0e7, None),
        ("1e7", 1.0e5),
        (1.0e7, "1e5"),
        ([1.0], 1.0e5),
        (1.0e7, [1.0]),
        ({}, 1.0e5),
        (1.0e7, {}),
    ],
)
def test_ladder_factor_illegal_inputs_rejected(ra, rr):
    with pytest.raises(ValueError):
        re_ladder_factor(ra, rr)


def test_illegal_inputs_all_rejected():
    out = _illegal_inputs()
    assert out["n_cases"] == 18
    assert out["n_rejected"] == 18
    assert out["pass"] is True


# ---------------------------------------------------------------------------
# FIX_DIFF binding
# ---------------------------------------------------------------------------
def test_fix_diff_binds_meta_region():
    assert FIX_DIFF.count("+") >= 2
    assert '"re_ladder_factor": resolved_re / re_anchor,' in FIX_DIFF
    assert '"re_basis_note":' in FIX_DIFF
    assert "resolved_reynolds" in FIX_DIFF


def test_fix_diff_applies_cleanly():
    out = _diff_apply_check()
    assert out["rc"] == 0
    assert out["pass"] is True


def test_fix_diff_applied_file_compiles():
    out = _diff_apply_compile()
    assert out["apply_rc"] == 0
    assert out["compile_rc"] == 0
    assert out["pass"] is True


def test_fix_diff_inserts_exactly_two_lines():
    added = [ln for ln in FIX_DIFF.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert len(added) == 2


# ---------------------------------------------------------------------------
# End-to-end evidence bundle
# ---------------------------------------------------------------------------
def test_build_evidence_all_pass():
    ev = build_evidence()
    assert ev["ladder_pass"] is True
    assert ev["defect_arm_ok"] is True
    assert ev["control_single_anchor"]["ok"] is True
    assert ev["control_distinct_collision_re"]["ok"] is True
    assert ev["diff_apply_check"]["pass"] is True
    assert ev["diff_apply_compile"]["pass"] is True
    assert ev["legal_api_matrix"]["pass"] is True
    assert ev["illegal_inputs"]["pass"] is True
    assert ev["all_pass"] is True
    assert ev["solver_run_sha256"] is not None
