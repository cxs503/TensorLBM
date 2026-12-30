"""Tests for the canonical three-column compute ledger (task theme-siteadapt-1230-0416-37).

Covers:
* known input -> known output (relative diff <= 1e-12);
* the three board-rule rejections (PEAK_ADDITION / USEFUL_OVER_WALL /
  CALIBRATION_AS_NUMERATOR) and the MISSING_PAIR / INVALID contract checks;
* strict schema + self-consistency validation;
* the CLI --check gate (exit 0 valid / exit 1 invalid);
* determinism.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1230-0416-37_three_col_ledger.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("three_col_ledger_tool", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


tl = _load_tool()


def _rel_close(a: float, b: float, tol: float = 1.0e-12) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# --------------------------------------------------------------------------- #
# known input -> known output
# --------------------------------------------------------------------------- #
def test_known_input_known_output():
    rec = tl.compute_three_col_ledger(
        requested_cores=16,
        waited_s=120.0,
        wall_s=1000.0,
        useful_s=800.0,
        useful_core_s=16.0 * 800.0,  # all 16 cores useful during the 800 s window
    )
    # hand-computed: utilization = 800/1000 = 0.8
    assert _rel_close(rec["utilization"], 0.8)
    # effective_efficiency = 12800/(16*1000) = 0.8
    assert _rel_close(rec["effective_efficiency"], 0.8)
    # waste = 1 - 0.8 = 0.2
    assert _rel_close(rec["waste"], 0.2)
    assert rec["requested_cores"] == 16
    assert _rel_close(rec["waited_s"], 120.0)
    assert _rel_close(rec["wall_s"], 1000.0)
    assert rec["useful_steps_equiv"] is None


def test_utilization_is_useful_over_wall():
    rec = tl.compute_three_col_ledger(4, 0.0, 200.0, 50.0, 4.0 * 50.0)
    assert _rel_close(rec["utilization"], 50.0 / 200.0)


def test_effective_efficiency_is_useful_core_over_budget():
    rec = tl.compute_three_col_ledger(8, 5.0, 100.0, 40.0, 8.0 * 40.0)
    assert _rel_close(rec["effective_efficiency"], (8.0 * 40.0) / (8 * 100.0))


def test_waste_is_complement_of_efficiency():
    rec = tl.compute_three_col_ledger(4, 0.0, 100.0, 30.0, 4.0 * 30.0)
    assert _rel_close(rec["waste"], 1.0 - rec["effective_efficiency"])


def test_utilization_and_efficiency_are_distinct():
    # useful the whole time (utilization=1) but only 1 of 10 cores useful
    rec = tl.compute_three_col_ledger(10, 0.0, 100.0, 100.0, 1.0 * 100.0)
    assert _rel_close(rec["utilization"], 1.0)
    assert _rel_close(rec["effective_efficiency"], 0.1)
    assert _rel_close(rec["waste"], 0.9)


def test_zero_useful_gives_full_waste():
    rec = tl.compute_three_col_ledger(4, 0.0, 100.0, 0.0, 0.0)
    assert _rel_close(rec["utilization"], 0.0)
    assert _rel_close(rec["effective_efficiency"], 0.0)
    assert _rel_close(rec["waste"], 1.0)


# --------------------------------------------------------------------------- #
# board-rule rejections
# --------------------------------------------------------------------------- #
def test_peak_addition_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        # useful_core_s = 401 > 4*100 = 400 available core-time
        tl.compute_three_col_ledger(4, 0.0, 100.0, 50.0, 401.0)
    assert any(tl.CODE_PEAK_ADDITION in r for r in exc.value.reasons)


def test_useful_over_wall_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        # useful_s = 101 > wall_s = 100 (useful_core_s stays within budget)
        tl.compute_three_col_ledger(4, 0.0, 100.0, 101.0, 4.0 * 100.0)
    assert any(tl.CODE_USEFUL_OVER_WALL in r for r in exc.value.reasons)
    assert not any(tl.CODE_PEAK_ADDITION in r for r in exc.value.reasons)


def test_calibration_as_numerator_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        # wrong: claimed = useful_core_s * calibration_s (calibration as numerator)
        tl.compute_three_col_ledger(
            4, 10.0, 100.0, 50.0, 200.0,
            calibration_s=2.0,
            claimed_useful_steps=200.0 * 2.0,
        )
    assert any(tl.CODE_CALIBRATION_AS_NUMERATOR in r for r in exc.value.reasons)


def test_calibration_correct_usage_passes():
    rec = tl.compute_three_col_ledger(
        4, 10.0, 100.0, 50.0, 200.0,
        calibration_s=2.0,
        claimed_useful_steps=200.0 / 2.0,  # correct: useful_core_s / calibration_s
    )
    assert _rel_close(rec["useful_steps_equiv"], 100.0)
    assert _rel_close(rec["calibration_s"], 2.0)


def test_missing_pair_waited_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        tl.compute_three_col_ledger(4, None, 100.0, 50.0, 200.0)
    assert any(tl.CODE_MISSING_PAIR in r for r in exc.value.reasons)


def test_missing_pair_wall_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        tl.compute_three_col_ledger(4, 10.0, None, 50.0, 200.0)
    assert any(tl.CODE_MISSING_PAIR in r for r in exc.value.reasons)


def test_invalid_requested_cores_rejected():
    for bad in (0, -1, 4.0, True):
        with pytest.raises(tl.LedgerContractError) as exc:
            tl.compute_three_col_ledger(bad, 0.0, 100.0, 50.0, 200.0)
        assert any(tl.CODE_INVALID in r for r in exc.value.reasons)


def test_invalid_negative_useful_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        tl.compute_three_col_ledger(4, 0.0, 100.0, -1.0, 200.0)
    assert any(tl.CODE_INVALID in r for r in exc.value.reasons)


def test_non_finite_rejected():
    with pytest.raises(tl.LedgerContractError) as exc:
        tl.compute_three_col_ledger(4, float("nan"), 100.0, 50.0, 200.0)
    assert any(tl.CODE_INVALID in r for r in exc.value.reasons)


# --------------------------------------------------------------------------- #
# schema + self-consistency validation
# --------------------------------------------------------------------------- #
def _valid_record() -> dict:
    return tl.compute_three_col_ledger(16, 120.0, 1000.0, 800.0, 16.0 * 800.0)


def test_validate_ledger_record_ok():
    ok, reasons = tl.validate_ledger_record(_valid_record())
    assert ok, reasons
    assert reasons == []


def test_validate_ledger_record_inconsistent_rejected():
    rec = _valid_record()
    rec["utilization"] = 0.5  # stored value no longer matches recomputation
    ok, reasons = tl.validate_ledger_record(rec)
    assert not ok
    assert any("utilization" in r for r in reasons)


def test_validate_ledger_record_missing_field_rejected():
    rec = _valid_record()
    del rec["waste"]
    ok, reasons = tl.validate_ledger_record(rec)
    assert not ok
    assert any("waste" in r for r in reasons)


def test_validate_ledger_record_wrong_schema_rejected():
    rec = _valid_record()
    rec["schema"] = "bogus/v0"
    ok, reasons = tl.validate_ledger_record(rec)
    assert not ok
    assert any(tl.CODE_INVALID in r for r in reasons)


def test_validate_ledger_record_non_object_rejected():
    ok, reasons = tl.validate_ledger_record([1, 2, 3])
    assert not ok
    assert reasons


# --------------------------------------------------------------------------- #
# CLI --check gate
# --------------------------------------------------------------------------- #
def test_cli_check_valid_exit0(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(_valid_record()), encoding="utf-8")
    rc = tl._main(["--check", str(path)])
    assert rc == 0


def test_cli_check_invalid_exit1(tmp_path):
    rec = _valid_record()
    rec["effective_efficiency"] = 0.99  # inconsistent with raw inputs
    path = tmp_path / "ledger_bad.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    rc = tl._main(["--check", str(path)])
    assert rc == 1


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_deterministic():
    a = tl.compute_three_col_ledger(16, 120.0, 1000.0, 800.0, 16.0 * 800.0)
    b = tl.compute_three_col_ledger(16, 120.0, 1000.0, 800.0, 16.0 * 800.0)
    assert a == b
    assert math.isfinite(a["utilization"]) and math.isfinite(a["waste"])
