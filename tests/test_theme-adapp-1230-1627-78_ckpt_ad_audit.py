"""Regression tests for the checkpointed first-order AD/FD evidence audit."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-1230-1627-78_ckpt_ad_audit.py"
_spec = importlib.util.spec_from_file_location("ckpt_ad_audit", TOOL)
assert _spec is not None and _spec.loader is not None
AUDIT = importlib.util.module_from_spec(_spec)
import sys

sys.modules[_spec.name] = AUDIT
_spec.loader.exec_module(AUDIT)


@pytest.fixture(scope="module")
def canonical() -> dict:
    return json.loads(AUDIT.TARGET_RESULTS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def raw() -> dict:
    return json.loads((AUDIT.DEFAULT_OUT / "raw_reproduction.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def old_gate():
    return AUDIT._load_old_gate()


def test_canonical_strict_gate_accepts(canonical: dict, raw: dict) -> None:
    verdict = AUDIT.strict_validate(canonical, raw, bind_target=True)
    assert verdict == {"accepted": True, "problems": []}


def test_old_gate_accepts_canonical(canonical: dict, old_gate) -> None:
    assert old_gate(canonical) == {"all_pass": True, "problems": []}


def test_independent_reproduction_counts_and_zero_difference(canonical: dict, raw: dict) -> None:
    result = AUDIT.compare_reproduction(canonical, raw)
    assert result["ad_rows"] == 4
    assert result["fd_rows"] == 8
    assert result["fd_raw_samples"] == 16
    assert result["max_relative_difference"] == 0.0
    assert result["problems"] == []
    assert result["pass"] is True


def test_raw_fd_samples_recompute_all_eight_derivatives(raw: dict) -> None:
    checked = 0
    for solver, rows in raw["fd"].items():
        for name, row in rows.items():
            expected = (row["loss_plus"] - row["loss_minus"]) / (2.0 * AUDIT.EXPECTED_CONFIG["fd_h"])
            assert expected == pytest.approx(row["fd"], rel=1.0e-14, abs=0.0)
            checked += 1
    assert checked == 8


def test_source_probe_hash_is_bound(canonical: dict, raw: dict) -> None:
    assert canonical["probe_sha256"] == raw["source_probe_sha256"] == AUDIT._sha256_file(AUDIT.TARGET_TOOL)


def test_target_results_hash_binding_is_fail_closed(canonical: dict, raw: dict) -> None:
    changed = copy.deepcopy(raw)
    changed["target_results_sha256"] = "0" * 64
    verdict = AUDIT.strict_validate(canonical, changed, bind_target=True)
    assert verdict["accepted"] is False
    assert "payload:target-results-hash" in verdict["problems"]


def test_strict_gate_rejects_nonfinite_ad_loss(canonical: dict, raw: dict) -> None:
    changed = copy.deepcopy(canonical)
    changed["ad"]["gemm_ckpt1"]["loss"] = float("nan")
    verdict = AUDIT.strict_validate(changed, raw)
    assert verdict["accepted"] is False
    assert any("loss" in problem for problem in verdict["problems"])


def test_strict_gate_rejects_missing_parameter(canonical: dict, raw: dict) -> None:
    changed = copy.deepcopy(canonical)
    changed["config"]["params"].pop()
    verdict = AUDIT.strict_validate(changed, raw)
    assert verdict["accepted"] is False
    assert "payload:config" in verdict["problems"]


def test_archived_audit_summary_matches_raw_evidence(canonical: dict, raw: dict, old_gate) -> None:
    archived = json.loads((AUDIT.DEFAULT_OUT / "audit_results.json").read_text(encoding="utf-8"))
    comparison = AUDIT.compare_reproduction(canonical, raw)
    suite = AUDIT.run_mutation_suite(canonical, raw, old_gate)
    assert archived["reproduction"] == comparison
    assert archived["suite"] == suite
    raw_bytes = (AUDIT.DEFAULT_OUT / "raw_reproduction.json").read_bytes()
    assert archived["raw_reproduction_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    assert archived["all_expectations_met"] is True


def test_report_contains_key_numbers() -> None:
    report = (AUDIT.DEFAULT_OUT / "report.md").read_text(encoding="utf-8")
    assert "16/16" in report
    assert "24/24" in report
    assert "4/4" in report
    assert "3.025e-06" in report
    assert "pending independent verification" in report
    assert "Independence limitations" in report
    assert "Overstated claim to avoid" in report


def test_mutation_ids_are_unique_and_predeclared() -> None:
    rows = AUDIT._mutation_functions()
    assert len(rows) == 24
    assert [row[0] for row in rows] == [f"M{i:02d}" for i in range(1, 25)]


@pytest.mark.parametrize("mutation_id,description,mutate", AUDIT._mutation_functions(), ids=[r[0] for r in AUDIT._mutation_functions()])
def test_predeclared_mutation_is_old_false_accept_and_strict_reject(
    mutation_id: str, description: str, mutate, canonical: dict, raw: dict, old_gate
) -> None:
    changed = copy.deepcopy(canonical)
    mutate(changed)
    assert old_gate(changed)["all_pass"] is True, description
    verdict = AUDIT.strict_validate(changed, raw)
    assert verdict["accepted"] is False, mutation_id
    assert verdict["problems"], mutation_id


@pytest.mark.parametrize("control_id,description,mutate", AUDIT._legal_controls(), ids=[r[0] for r in AUDIT._legal_controls()])
def test_legal_control_is_accepted_by_both_gates(
    control_id: str, description: str, mutate, canonical: dict, raw: dict, old_gate
) -> None:
    changed = copy.deepcopy(canonical)
    mutate(changed)
    assert old_gate(changed)["all_pass"] is True, description
    verdict = AUDIT.strict_validate(changed, raw)
    assert verdict["accepted"] is True, (control_id, verdict["problems"])
