"""Tests for the wall-force evidence-contract adversarial audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from tensorlbm.theme_adapp_1230_2053_62_wall_force_evidence import (
    EvidenceContractError,
    validate_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "tools" / "theme-adapp-1230-2053-62_wall_force_evidence_audit.py"
SPEC = importlib.util.spec_from_file_location("wall_force_evidence_audit", AUDIT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the wall-force evidence audit")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def probe():
    return audit.load_probe()


@pytest.fixture(scope="module")
def base(probe) -> dict:
    result = probe.run_probe()
    probe.validate_result(result)
    return result


@pytest.fixture(scope="module")
def result() -> dict:
    return audit.run_audit()


def _validate(data: dict, expected: dict) -> None:
    validate_evidence(
        data,
        expected_config=expected["config"],
        expected_thresholds=expected["thresholds"],
        expected_source_hashes=expected["source_hashes"],
    )


def test_predeclared_mutation_grid_and_summary(result: dict) -> None:
    assert result["schema"] == audit.SCHEMA
    assert result["mutation_names"] == list(audit.MUTATION_NAMES)
    assert [row["mutation"] for row in result["rows"]] == list(audit.MUTATION_NAMES)
    assert result["summary"] == {
        "mutation_count": 12,
        "old_false_accept_count": 12,
        "strict_reject_count": 12,
        "control_count": 2,
        "controls_accepted": 2,
        "source_drift_detected": True,
        "pass": True,
    }
    audit.validate_audit(result)


def test_old_checker_false_accepts_every_predeclared_mutation(result: dict) -> None:
    assert result["summary"]["old_false_accept_count"] == 12


def test_strict_checker_rejects_every_predeclared_mutation(result: dict) -> None:
    assert result["summary"]["strict_reject_count"] == 12
    assert all(row["strict_accepted"] is False for row in result["rows"])
    assert all(row["strict_error"] for row in result["rows"])


@pytest.mark.parametrize("row", audit.MUTATION_NAMES)
def test_each_mutation_is_rejected_without_crash(row: str, result: dict) -> None:
    recorded = next(item for item in result["rows"] if item["mutation"] == row)
    assert recorded["old_accepted"] is True
    assert recorded["strict_accepted"] is False
    assert isinstance(recorded["strict_error"], str)
    assert recorded["strict_error"]


def test_fresh_and_serialized_controls_are_accepted(result: dict) -> None:
    assert result["summary"]["controls_accepted"] == 2
    assert all(row["strict_accepted"] is True for row in result["controls"])


def test_source_drift_is_bound_to_the_evidence(result: dict) -> None:
    drift = result["source_drift"]
    assert drift["changed_file"] == audit.SOURCE_PATHS[0]
    assert drift["hash_changed"] is True
    assert drift["old_accepts_original"] is True
    assert drift["strict_accepts_original"] is False
    assert "source_hashes" in drift["strict_error"]


def test_strict_checker_rejects_boolean_as_raw_gradient(base: dict) -> None:
    mutated = copy.deepcopy(base)
    mutated["rows"][0]["gradients"]["kappa"]["ad"] = True
    with pytest.raises(EvidenceContractError, match="real JSON number"):
        _validate(mutated, base)


def test_strict_checker_rejects_extra_top_level_key(base: dict) -> None:
    mutated = copy.deepcopy(base)
    mutated["unbound"] = "payload"
    with pytest.raises(EvidenceContractError, match="key mismatch"):
        _validate(mutated, base)


def test_strict_checker_accepts_exact_fresh_rerun(base: dict) -> None:
    validate_evidence(
        base,
        expected_config=base["config"],
        expected_thresholds=base["thresholds"],
        expected_source_hashes=base["source_hashes"],
        rerun_callback=lambda: copy.deepcopy(base),
    )


def test_rerun_closure_rejects_plausible_but_stale_gradient(base: dict) -> None:
    stale = copy.deepcopy(base)
    item = stale["rows"][0]["gradients"]["kappa"]
    item["ad"] = item["ad"] + abs(item["ad"]) * 1.0e-9
    item["absolute_error"] = abs(item["ad"] - item["fd"])
    item["relative_error"] = item["absolute_error"] / max(abs(item["fd"]), 1.0e-300)
    _validate(stale, base)
    with pytest.raises(EvidenceContractError, match="fresh rerun"):
        validate_evidence(
            base,
            expected_config=base["config"],
            expected_thresholds=base["thresholds"],
            expected_source_hashes=base["source_hashes"],
            rerun_callback=lambda: stale,
        )


def test_cli_check_accepts_fresh_serialized_audit(result: dict, tmp_path, monkeypatch) -> None:
    path = tmp_path / "results.json"
    path.write_text(audit.serialize(result), encoding="utf-8")
    monkeypatch.setattr(audit, "run_audit", lambda: copy.deepcopy(result))
    assert audit.main(["--check", str(path)]) == 0


def test_cli_check_rejects_tampered_audit_summary(result: dict, tmp_path) -> None:
    payload = json.loads(audit.serialize(result))
    payload["summary"]["old_false_accept_count"] = 0
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="summary"):
        audit.main(["--check", str(path)])


def test_cli_check_rejects_tampered_audit_row(result: dict, tmp_path, monkeypatch) -> None:
    payload = json.loads(audit.serialize(result))
    payload["rows"][0]["strict_accepted"] = True
    payload["summary"]["strict_reject_count"] = 11
    payload["summary"]["pass"] = False
    path = tmp_path / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(audit, "run_audit", lambda: copy.deepcopy(result))
    with pytest.raises(ValueError, match="fresh rerun"):
        audit.main(["--check", str(path)])


def test_audit_validator_rejects_non_derived_pass_flag(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["summary"]["pass"] = False
    with pytest.raises(ValueError, match="summary"):
        audit.validate_audit(payload)


def test_audit_validator_rejects_boolean_integer_confusion(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["summary"]["control_count"] = True
    with pytest.raises(ValueError, match="integer"):
        audit.validate_audit(payload)


def test_audit_validator_rejects_extra_row_key(result: dict) -> None:
    payload = copy.deepcopy(result)
    payload["rows"][0]["unbound"] = "payload"
    with pytest.raises(ValueError, match="contract mismatch"):
        audit.validate_audit(payload)


def test_cli_check_rejects_duplicate_json_keys(tmp_path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"schema": "first", "schema": "second"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        audit.main(["--check", str(path)])
