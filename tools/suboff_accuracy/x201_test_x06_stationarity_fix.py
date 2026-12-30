#!/usr/bin/env python3
"""X201 counterexample tests for the X06 stationarity-gate repair proposal.

Replays the six deterministic synthetic series (three X06 fail-open
counterexamples + positive control + ramp + oscillation) through:

* the old X06 gate (``x06_stationarity.check_stationarity``),
* the repaired gate (``x201_x06_stationarity_fix.check_stationarity_fixed``),
* the X53 fail-closed reference gate (``x53_stationarity_audit.assess_stationarity``).

No solver steps, no remote jobs.
"""

import numpy as np
import pytest

from tools.suboff_accuracy.x06_stationarity import check_stationarity
from tools.suboff_accuracy.x201_x06_stationarity_fix import (
    FIX_DIFF,
    check_stationarity_fixed,
    selfcheck,
    synthetic_cases,
)
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity


def _case(name):
    for c in synthetic_cases():
        if c["name"] == name:
            return c
    raise KeyError(name)


def _old(case):
    return check_stationarity(
        np.asarray(case["values"], dtype=np.float64),
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_time=case["flow_through_time"],
        dt=case["dt"],
    )


def _fixed(case):
    return check_stationarity_fixed(
        np.asarray(case["values"], dtype=np.float64),
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_time=case["flow_through_time"],
        dt=case["dt"],
    )


def _ref(case):
    return assess_stationarity(
        case["values"],
        total_steps=case["total_steps"],
        warmup_steps=case["warmup_steps"],
        flow_through_steps=case["flow_through_time"] / case["dt"],
    )


COUNTEREXAMPLES = [
    "zero_ftt_blocks_equal_block_fallback",
    "sample_window_below_20pct",
    "nonunit_dt_ftt_block_aliasing",
]


@pytest.mark.parametrize("name", COUNTEREXAMPLES)
def test_old_x06_fails_open(name):
    """Reproduce the defect: the old X06 gate accepts each counterexample."""
    case = _case(name)
    assert bool(_old(case)["stationary"]) is True, f"old X06 did not fail open on {name}"


@pytest.mark.parametrize("name", COUNTEREXAMPLES)
def test_fixed_gate_rejects(name):
    """The repaired gate rejects each counterexample (fail-closed)."""
    case = _case(name)
    result = _fixed(case)
    assert result["stationary"] is False, f"fixed gate still accepts {name}: {result['note']}"


def test_zero_ftt_blocks_ci95_unavailable():
    case = _case("zero_ftt_blocks_equal_block_fallback")
    result = _fixed(case)
    # 80 post-warm-up samples, 100 steps/FTT => 0 complete FTT blocks.
    assert result["n_blocks"] == 0
    assert result["ci95_pct"] is None
    assert "FTT blocks" in result["note"]


def test_window_precondition_note():
    case = _case("sample_window_below_20pct")
    result = _fixed(case)
    assert result["stationary"] is False
    assert "20%" in result["note"]


def test_aliasing_uses_steps_per_ftt():
    case = _case("nonunit_dt_ftt_block_aliasing")
    result = _fixed(case)
    # FTT=10 s, dt=2 s/step => 5 steps/FTT; 80 post-warm-up samples => 16 blocks.
    assert result["n_blocks"] == 16
    assert result["stationary"] is False


def test_positive_control_still_accepted():
    case = _case("stationary_positive_control")
    assert bool(_old(case)["stationary"]) is True
    assert bool(_fixed(case)["stationary"]) is True


@pytest.mark.parametrize("name", ["nonstationary_ramp", "nonstationary_oscillation"])
def test_negative_controls_rejected_by_both(name):
    case = _case(name)
    assert bool(_old(case)["stationary"]) is False
    assert bool(_fixed(case)["stationary"]) is False


def test_fixed_matches_x53_reference_on_all_six():
    for case in synthetic_cases():
        fixed = _fixed(case)
        ref = _ref(case)
        assert fixed["stationary"] == ref["stationary"], (
            f"{case['name']}: fixed={fixed['stationary']} ref={ref['stationary']}"
        )


def test_fixed_return_schema_matches_x06():
    case = _case("stationary_positive_control")
    old_keys = set(_old(case).keys())
    fixed_keys = set(_fixed(case).keys())
    assert fixed_keys == old_keys, f"schema drift: {fixed_keys ^ old_keys}"


def test_fix_diff_binds_three_regions():
    assert "FIX-1" in FIX_DIFF
    assert "FIX-2" in FIX_DIFF
    assert "FIX-3" in FIX_DIFF
    # the diff must remove the equal-block fallback and the None-pass.
    assert "n_sample // min_blocks" in FIX_DIFF
    assert "ci95_pct is not None" in FIX_DIFF


def test_selfcheck_passes():
    result = selfcheck()
    assert result["selfcheck_pass"] is True
    assert result["old_x06_false_positives"] == 3
    assert result["fixed_false_positives"] == 0
    assert result["fixed_vs_x53_reference_mismatch"] == 0
    assert result["control_errors"] == 0
