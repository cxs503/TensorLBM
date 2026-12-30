"""Regression tests for the differentiable SUBOFF drag-normalisation contract."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.theme_adapp_1230_2040_26_drag_normalization_probe import (
    INVALID_CASES,
    REL_TOL,
    TASK_KEY,
    _make_config,
    run_probe,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "docs" / "theme-adapp-1230-2040-26" / "results.json"
PROBE_PATH = ROOT / "tools" / "theme_adapp_1230_2040_26_drag_normalization_probe.py"


@pytest.fixture(scope="module")
def fresh_payload() -> dict:
    return run_probe()


@pytest.fixture(scope="module")
def committed_payload() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name,fx,r,mutations",
    INVALID_CASES,
    ids=[case[0] for case in INVALID_CASES],
)
def test_every_invalid_normalisation_input_is_rejected(name, fx, r, mutations) -> None:
    cfg = _make_config(mutations)
    with pytest.raises(ValueError) as excinfo:
        cfg.drag_coefficient(fx, r_over_l=r)
    assert str(excinfo.value)


def test_committed_evidence_reproduces_exactly(fresh_payload, committed_payload) -> None:
    assert committed_payload == fresh_payload


def test_invalid_inventory_and_legacy_classification(committed_payload) -> None:
    rows = committed_payload["invalid_cases"]
    assert len(rows) == len({row["name"] for row in rows}) == 42
    assert sum(row["legacy"]["status"] == "returned" for row in rows) == 35
    assert sum(row["legacy"]["status"] == "raised" for row in rows) == 7
    assert {row["legacy"]["exception"] for row in rows if row["legacy"]["status"] == "raised"} == {
        "TypeError",
        "ZeroDivisionError",
    }
    assert all(row["fixed"] == {
        "status": "rejected",
        "exception": "ValueError",
        "message": row["fixed"]["message"],
    } for row in rows)
    assert all(row["fixed"]["message"] for row in rows)


def test_zero_dimensional_integer_tensors_are_real_scalars() -> None:
    cfg = _make_config({})
    value = cfg.drag_coefficient(torch.tensor(2), r_over_l=torch.tensor(1))
    assert isinstance(value, torch.Tensor)
    assert bool(torch.isfinite(value))


def test_valid_controls_are_bitwise_unchanged(committed_payload) -> None:
    rows = committed_payload["valid_controls"]
    assert len(rows) == len({row["name"] for row in rows}) == 12
    assert all(row["bitwise_equal_to_legacy"] for row in rows)
    assert all(row["bitwise_equal_to_formula"] for row in rows)


def test_four_analytical_gradients_are_preserved(committed_payload) -> None:
    rows = committed_payload["gradients"]["rows"]
    assert [row["parameter"] for row in rows] == ["fx", "r_over_l", "u_in", "rho0"]
    assert all(row["passed"] for row in rows)
    assert max(row["relative_error"] for row in rows) <= REL_TOL
    assert all(row["ad"] != 0.0 for row in rows)


def test_real_micro_rollout_matches_legacy_bits_and_gradient(committed_payload) -> None:
    micro = committed_payload["micro_rollout"]
    assert micro["L"] == 4.0 and micro["steps"] == 1 and micro["dtype"] == "float64"
    assert micro["loss"] == micro["legacy_loss"]
    assert micro["loss_bitwise_equal"] is True
    assert micro["gradient"] == micro["legacy_gradient"]
    assert micro["gradient_relative_error"] <= REL_TOL
    assert micro["passed"] is True


def test_summary_is_exact(committed_payload) -> None:
    assert committed_payload["task_key"] == TASK_KEY
    assert committed_payload["contract"] == {
        "invalid_total": 42,
        "legacy_returned": 35,
        "legacy_raised": 7,
        "fixed_value_error_rejected": 42,
        "valid_total": 12,
        "valid_bitwise_passed": 12,
        "gradient_total": 4,
        "gradient_passed": 4,
        "micro_rollout_passed": True,
        "relative_tolerance": REL_TOL,
    }


def _mutate_task_key(payload):
    payload["task_key"] = "wrong-task"


def _mutate_schema(payload):
    payload["schema_version"] = 999


def _mutate_probe_hash(payload):
    payload["probe_sha256"] = "0" * 64


def _mutate_missing_invalid(payload):
    payload["invalid_cases"].pop()


def _mutate_fixed_status(payload):
    payload["invalid_cases"][0]["fixed"]["status"] = "accepted"


def _mutate_legacy_count(payload):
    payload["contract"]["legacy_returned"] = 34


def _mutate_valid_bits(payload):
    payload["valid_controls"][0]["bitwise_equal_to_legacy"] = False


def _mutate_gradient(payload):
    payload["gradients"]["rows"][0]["relative_error"] = 1.0


def _mutate_micro(payload):
    payload["micro_rollout"]["passed"] = False


def _mutate_duplicate_valid(payload):
    payload["valid_controls"].append(copy.deepcopy(payload["valid_controls"][0]))


MUTATIONS = [
    _mutate_task_key,
    _mutate_schema,
    _mutate_probe_hash,
    _mutate_missing_invalid,
    _mutate_fixed_status,
    _mutate_legacy_count,
    _mutate_valid_bits,
    _mutate_gradient,
    _mutate_micro,
    _mutate_duplicate_valid,
]


@pytest.mark.parametrize("mutate", MUTATIONS, ids=[fn.__name__ for fn in MUTATIONS])
def test_verifier_rejects_predeclared_mutations(committed_payload, mutate) -> None:
    payload = copy.deepcopy(committed_payload)
    mutate(payload)
    with pytest.raises(ValueError):
        verify(payload)


def test_cli_check_accepts_genuine_evidence() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(RESULTS_PATH)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["fixed_value_error_rejected"] == 42


def test_cli_check_rejects_tampered_evidence(tmp_path, committed_payload) -> None:
    payload = copy.deepcopy(committed_payload)
    _mutate_gradient(payload)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--check", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
