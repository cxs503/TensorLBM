"""Contract, numerical, reproducibility, and tamper tests for the checkpoint Hessian audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-0523-63_checkpoint_hessian_probe.py"
RESULTS_PATH = ROOT / "docs" / "theme-adapp-1230-0523-63" / "results.json"
SPEC = importlib.util.spec_from_file_location("checkpoint_hessian_probe", TOOL_PATH)
PROBE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(PROBE)


@pytest.fixture(scope="session")
def fresh_payload() -> dict:
    return PROBE.run_probe()


@pytest.fixture(scope="session")
def committed_payload() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_committed_evidence_reproduces_bitwise(fresh_payload, committed_payload) -> None:
    assert committed_payload == fresh_payload


def test_inventory_is_complete_and_unique(committed_payload) -> None:
    rows = committed_payload["rows"]
    keys = {
        (row["L"], row["solver"], row["parameter"], row["checkpoint"])
        for row in rows
    }
    assert len(rows) == len(keys) == 16
    assert len(committed_payload["checkpoint_parity"]) == 8
    PROBE.verify(committed_payload)


def test_all_primary_hvp_fd_gates_pass(committed_payload) -> None:
    rows = committed_payload["rows"]
    assert all(row["fd_passed"] for row in rows)
    assert max(row["fd_relative_error"] for row in rows) <= PROBE.REL_TOL
    assert committed_payload["summary"] == {
        "total_cases": 16,
        "hvp_fd_passed": 16,
        "checkpoint_pairs": 8,
        "checkpoint_pairs_passed": 8,
        "all_passed": True,
    }


def test_fd_step_sensitivity_is_complete_and_passes(committed_payload) -> None:
    steps = [step for row in committed_payload["rows"] for step in row["fd_steps"]]
    assert len(steps) == 48
    assert all(step["passed"] for step in steps)
    assert max(step["relative_error"] for step in steps) <= PROBE.REL_TOL


def test_checkpoint_parity_is_bitwise_not_approximate(committed_payload) -> None:
    rows = {
        (row["L"], row["solver"], row["parameter"], row["checkpoint"]): row
        for row in committed_payload["rows"]
    }
    for parity in committed_payload["checkpoint_parity"]:
        key = (parity["L"], parity["solver"], parity["parameter"])
        plain = rows[(*key, False)]
        checked = rows[(*key, True)]
        assert plain["loss"] == checked["loss"]
        assert plain["gradient"] == checked["gradient"]
        assert plain["hvp"] == checked["hvp"]
        assert plain["state_sha256"] == checked["state_sha256"]
        assert plain["probes_sha256"] == checked["probes_sha256"]
        assert parity["passed"] is True


def test_reference_is_loss_only_and_does_not_call_autograd(monkeypatch) -> None:
    def fail_grad(*args, **kwargs):
        raise AssertionError("independent loss reference called autograd")

    monkeypatch.setattr(torch.autograd, "grad", fail_grad)
    value = PROBE._loss_at(4.0, "gemm", "epsilon", 0.5)
    assert value == pytest.approx(102.40858218379543, rel=0.0, abs=1.0e-12)


def test_production_configuration_defaults_to_checkpointing() -> None:
    cfg = PROBE.SuboffAdConfig(
        L=4.0, n_steps=2, device="cpu", dtype="float64", solver="gemm"
    )
    assert cfg.checkpoint is True


def _mutate_task_key(payload):
    payload["task_key"] = "wrong-task"


def _mutate_schema(payload):
    payload["schema_version"] = 999


def _mutate_probe_hash(payload):
    payload["probe_sha256"] = "0" * 64


def _mutate_config(payload):
    payload["config"]["relative_tolerance"] = 1.0


def _mutate_duplicate_row(payload):
    payload["rows"].append(copy.deepcopy(payload["rows"][0]))


def _mutate_missing_row(payload):
    payload["rows"].pop()


def _mutate_loss(payload):
    payload["rows"][0]["loss"] += 1.0


def _mutate_gradient(payload):
    payload["rows"][0]["gradient"] += 1.0


def _mutate_hvp(payload):
    payload["rows"][0]["hvp"] += 1.0


def _mutate_fd_reference(payload):
    payload["rows"][0]["fd_reference"] += 1.0


def _mutate_fd_error(payload):
    payload["rows"][0]["fd_relative_error"] = 0.0


def _mutate_fd_pass_flag(payload):
    payload["rows"][0]["fd_passed"] = False


def _mutate_fd_step(payload):
    payload["rows"][0]["fd_steps"][0]["h"] *= 2.0


def _mutate_richardson(payload):
    payload["rows"][0]["fd_steps"][0]["richardson"] += 1.0


def _mutate_parity_flag(payload):
    payload["checkpoint_parity"][0]["hvp_bitwise_equal"] = False


def _mutate_summary(payload):
    payload["summary"]["hvp_fd_passed"] = 15


def _mutate_state_hash(payload):
    payload["rows"][0]["state_sha256"] = "0" * 64


def _mutate_nonfinite_hvp(payload):
    payload["rows"][0]["hvp"] = float("nan")


def _mutate_solver(payload):
    payload["rows"][0]["solver"] = "unknown"


MUTATIONS = [
    _mutate_task_key,
    _mutate_schema,
    _mutate_probe_hash,
    _mutate_config,
    _mutate_duplicate_row,
    _mutate_missing_row,
    _mutate_loss,
    _mutate_gradient,
    _mutate_hvp,
    _mutate_fd_reference,
    _mutate_fd_error,
    _mutate_fd_pass_flag,
    _mutate_fd_step,
    _mutate_richardson,
    _mutate_parity_flag,
    _mutate_summary,
    _mutate_state_hash,
    _mutate_nonfinite_hvp,
    _mutate_solver,
]


@pytest.mark.parametrize("mutate", MUTATIONS, ids=[fn.__name__ for fn in MUTATIONS])
def test_verifier_rejects_predeclared_mutations(committed_payload, mutate) -> None:
    payload = copy.deepcopy(committed_payload)
    mutate(payload)
    with pytest.raises(ValueError):
        PROBE.verify(payload)


def test_cli_check_accepts_genuine_evidence() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", str(RESULTS_PATH)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["all_passed"] is True


def test_cli_check_rejects_tampered_evidence(tmp_path, committed_payload) -> None:
    payload = copy.deepcopy(committed_payload)
    _mutate_hvp(payload)
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--check", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
