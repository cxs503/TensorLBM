"""Regression tests for the T14 canonical-ledger contract repair."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/theme-siteadapt-1230-0416-37_three_col_ledger.py"
AUDIT = ROOT / "tools/theme_siteadapt_1230_1254_82_ledger_audit.py"
BASELINE_REF = "3a65524da560a3420ad698600734c0efe9c99970"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LEDGER = _load("ledger_contract_current", TOOL)
AUDIT_MOD = _load("ledger_contract_audit", AUDIT)


@pytest.mark.parametrize(
    "name,kwargs,expected_code",
    AUDIT_MOD.INVALID_COMPUTE,
    ids=[row[0] for row in AUDIT_MOD.INVALID_COMPUTE],
)
def test_invalid_compute_contract_is_rejected(name, kwargs, expected_code):
    with pytest.raises(LEDGER.LedgerContractError) as exc:
        LEDGER.compute_three_col_ledger(**kwargs)
    assert any(expected_code in reason for reason in exc.value.reasons)


@pytest.mark.parametrize(
    "name,factory,expected_code",
    AUDIT_MOD.INVALID_RECORDS,
    ids=[row[0] for row in AUDIT_MOD.INVALID_RECORDS],
)
def test_invalid_record_contract_is_rejected(name, factory, expected_code):
    ok, reasons = LEDGER.validate_ledger_record(factory(LEDGER))
    assert not ok
    assert any(expected_code in reason for reason in reasons)


@pytest.mark.parametrize(
    "name,kwargs",
    AUDIT_MOD.VALID_CONTROLS,
    ids=[row[0] for row in AUDIT_MOD.VALID_CONTROLS],
)
def test_legal_boundary_control_remains_accepted(name, kwargs):
    record = LEDGER.compute_three_col_ledger(**kwargs)
    ok, reasons = LEDGER.validate_ledger_record(record)
    assert ok, reasons


def test_useful_window_bound_is_exact_at_boundary():
    record = LEDGER.compute_three_col_ledger(4, 0.0, 100.0, 1.0, 4.0)
    assert record["useful_core_s"] == record["requested_cores"] * record["useful_s"]
    assert LEDGER.validate_ledger_record(record) == (True, [])


def test_claimed_steps_are_preserved_in_canonical_output():
    record = LEDGER.compute_three_col_ledger(
        4, 10.0, 100.0, 50.0, 200.0,
        calibration_s=2.0,
        claimed_useful_steps=100.0,
    )
    assert record["claimed_useful_steps"] == 100.0
    assert record["useful_steps_equiv"] == 100.0


@pytest.mark.parametrize("bad", [True, "100", [], {}, float("nan"), float("inf")])
def test_malformed_optional_step_fields_fail_closed_without_crashing(bad):
    record = LEDGER.compute_three_col_ledger(
        4, 10.0, 100.0, 50.0, 200.0,
        calibration_s=2.0,
        claimed_useful_steps=100.0,
    )
    record["useful_steps_equiv"] = bad
    ok, reasons = LEDGER.validate_ledger_record(record)
    assert not ok
    assert reasons


def test_claimed_steps_without_calibration_record_is_rejected():
    record = LEDGER.compute_three_col_ledger(4, 0.0, 100.0, 50.0, 200.0)
    record["claimed_useful_steps"] = 100.0
    ok, reasons = LEDGER.validate_ledger_record(record)
    assert not ok
    assert any(LEDGER.CODE_CALIBRATION_REQUIRED in reason for reason in reasons)


def test_archived_samples_recompute_exactly():
    report = AUDIT_MOD.audit_samples(LEDGER)
    assert report["n_records"] == 4
    assert report["max_relative_error"] <= 1e-12
    assert all(row["validated"] for row in report["records"])


def test_audit_reproduces_baseline_false_accepts_and_current_closure():
    report = AUDIT_MOD.run_audit(BASELINE_REF)
    assert report["baseline_accepted_invalid"] >= 2
    assert report["current_rejected_invalid"] == report["n_invalid"] == 12
    assert report["current_crashed_invalid"] == 0
    assert report["expected_codes_ok"] is True
    assert report["valid_controls_accepted"] == report["n_valid_controls"] == 8
    assert report["samples"]["max_relative_error"] <= 1e-12
    assert report["fixed_contract"] is True


def test_audit_does_not_mutate_archived_sample_file():
    path = AUDIT_MOD.SAMPLES
    before = path.read_bytes()
    payload = json.loads(before)
    snapshot = copy.deepcopy(payload)
    AUDIT_MOD.audit_samples(LEDGER)
    assert payload == snapshot
    assert path.read_bytes() == before


def test_cli_check_rejects_tampered_lineage(tmp_path: Path):
    record = LEDGER.compute_three_col_ledger(
        4, 10.0, 100.0, 50.0, 200.0,
        calibration_s=2.0,
        claimed_useful_steps=100.0,
    )
    record["useful_steps_equiv"] = 123.0
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert LEDGER._main(["--check", str(path)]) == 1


def test_cli_check_accepts_canonical_lineage(tmp_path: Path):
    record = LEDGER.compute_three_col_ledger(
        4, 10.0, 100.0, 50.0, 200.0,
        calibration_s=2.0,
        claimed_useful_steps=100.0,
    )
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert LEDGER._main(["--check", str(path)]) == 0
