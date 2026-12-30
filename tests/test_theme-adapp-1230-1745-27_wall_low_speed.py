"""Regression tests for the low-speed wall-law field AD fix."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.theme_adapp_1229_2117_11_wall_field_ad import (
    differentiable_solve_u_tau_field,
)
ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-1745-27_wall_low_speed_probe.py"
SPEC = importlib.util.spec_from_file_location("wall_low_speed_probe", PROBE_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive guard
    raise ImportError("cannot load the low-speed wall-law probe")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

BASELINE = probe.BASELINE
FORWARD_LIMIT = probe.FORWARD_LIMIT
GRADIENT_LIMIT = probe.GRADIENT_LIMIT
LAWS = probe.LAWS
SCHEMA = probe.SCHEMA
VELOCITIES = probe.VELOCITIES
check_result = probe.check_result
legacy_forward = probe.legacy_forward
run_probe = probe.run_probe
serialize = probe.serialize


@pytest.fixture(scope="module")
def result() -> dict:
    return run_probe()


def test_schema_and_predeclared_case_grid(result: dict) -> None:
    assert result["schema"] == SCHEMA
    assert result["config"]["laws"] == list(LAWS)
    assert result["config"]["velocities"] == list(VELOCITIES)
    assert len(result["rows"]) == 21
    assert [(row["law"], row["u"]) for row in result["rows"]] == [
        (law, u) for law in LAWS for u in VELOCITIES
    ]


def test_all_forward_errors_meet_limit(result: dict) -> None:
    assert result["summary"]["max_forward_relative_error"] <= FORWARD_LIMIT
    assert result["summary"]["checks"]["forward_all_within_limit"] is True


def test_all_comparable_gradient_errors_meet_limit(result: dict) -> None:
    assert result["summary"]["max_comparable_gradient_relative_error"] <= GRADIENT_LIMIT
    assert result["summary"]["checks"]["gradients_all_within_limit"] is True


def test_legacy_extreme_defects_are_reproduced(result: dict) -> None:
    assert result["summary"]["legacy_extreme_cases"] == 8
    assert result["summary"]["legacy_defects_reproduced"] == 8
    assert result["summary"]["legacy_worst_extreme_relative_error"] > 1.0e6


@pytest.mark.parametrize("law", ("reichardt", "spalding"))
def test_legacy_false_accept_at_1e_100(result: dict, law: str) -> None:
    row = next(row for row in result["rows"] if row["law"] == law and row["u"] == 1.0e-100)
    assert row["legacy_forward_relative_error"] > 1.0e6
    assert row["forward_relative_error"] <= FORWARD_LIMIT


@pytest.mark.parametrize("law", LAWS)
def test_fixed_extreme_forward_meets_limit(result: dict, law: str) -> None:
    rows = [row for row in result["rows"] if row["law"] == law and row["u"] <= 1.0e-30]
    assert len(rows) == 4
    assert all(row["forward_relative_error"] <= FORWARD_LIMIT for row in rows)


@pytest.mark.parametrize("law", LAWS)
def test_fixed_gradients_meet_limit(result: dict, law: str) -> None:
    rows = [row for row in result["rows"] if row["law"] == law]
    assert all(row["max_comparable_gradient_relative_error"] <= GRADIENT_LIMIT for row in rows)


@pytest.mark.parametrize("law", LAWS)
def test_one_iteration_fails_closed(result: dict, law: str) -> None:
    assert result["summary"]["iteration_failures"][law]["rejected"] is True
    assert "did not converge" in result["summary"]["iteration_failures"][law]["message"]


def test_ordinary_forward_is_bitwise_unchanged(result: dict) -> None:
    assert result["summary"]["ordinary_forward_bitwise_equal"] == {law: True for law in LAWS}


def test_zero_velocity_keeps_zero_output_and_gradients() -> None:
    u = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    nu_floor = torch.tensor(2.0e-4, dtype=torch.float64, requires_grad=True)
    output = differentiable_solve_u_tau_field(
        u, 2.0, 1.0e-4, nu_floor=nu_floor, law="spalding"
    )
    gradients = torch.autograd.grad(output.sum(), (u, nu_floor))
    assert torch.equal(output, torch.zeros_like(output))
    assert torch.count_nonzero(gradients[0]) == 0
    assert float(gradients[1]) == 0.0


def test_active_floor_routes_low_speed_gradient_only_to_floor() -> None:
    u = torch.tensor([1.0e-30], dtype=torch.float64, requires_grad=True)
    nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    floor = torch.tensor(2.0e-4, dtype=torch.float64, requires_grad=True)
    output = differentiable_solve_u_tau_field(u, 2.0, nu, nu_floor=floor, law="reichardt")
    grad_u, grad_nu, grad_floor = torch.autograd.grad(output.sum(), (u, nu, floor))
    assert torch.isfinite(grad_u).all()
    assert float(grad_nu) == 0.0
    assert float(grad_floor) != 0.0


def test_inactive_floor_has_exact_zero_low_speed_gradient() -> None:
    u = torch.tensor([1.0e-30], dtype=torch.float64, requires_grad=True)
    floor = torch.tensor(1.0e-5, dtype=torch.float64, requires_grad=True)
    output = differentiable_solve_u_tau_field(u, 2.0, 1.0e-4, nu_floor=floor, law="spalding")
    gradient = torch.autograd.grad(output.sum(), floor)[0]
    assert float(gradient) == 0.0


@pytest.mark.parametrize("u", (1.0e-12, 1.0e-18, 1.0e-24))
def test_spalding_coefficient_gradients_match_viscous_series(u: float) -> None:
    tensors = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in {"u": u, **BASELINE}.items()
    }
    output = differentiable_solve_u_tau_field(
        tensors["u"],
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law="spalding",
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    grad_kappa, grad_b = torch.autograd.grad(output.sum(), (tensors["kappa"], tensors["b"]))
    x0 = math.sqrt(u * BASELINE["nu_floor"] / BASELINE["y"])
    z0 = BASELINE["y"] * x0 / BASELINE["nu_floor"]
    kappa = BASELINE["kappa"]
    b = BASELINE["b"]
    a = math.exp(-kappa * b)
    expected_kappa = x0 * a * z0**3 * (kappa**3 / 12.0 - b * kappa**4 / 48.0)
    expected_b = -x0 * a * kappa**5 * z0**3 / 48.0
    assert float(grad_kappa) == pytest.approx(expected_kappa, rel=1.0e-4, abs=0.0)
    assert float(grad_b) == pytest.approx(expected_b, rel=1.0e-4, abs=0.0)


def test_noncontiguous_low_speed_field_matches_contiguous() -> None:
    base = torch.tensor([[1.0e-12, 1.0e-18], [1.0e-24, 1.0e-30]], dtype=torch.float64)
    noncontiguous = base.t()
    assert not noncontiguous.is_contiguous()
    kwargs = dict(nu_floor=2.0e-4, law="spalding", kappa=0.41, b=5.2)
    actual = differentiable_solve_u_tau_field(noncontiguous, 2.0, 1.0e-4, **kwargs)
    expected = differentiable_solve_u_tau_field(noncontiguous.contiguous(), 2.0, 1.0e-4, **kwargs)
    assert torch.equal(actual, expected)


def test_fp32_low_speed_forward_and_gradients_are_finite() -> None:
    u = torch.tensor([1.0e-18, 1.0e-24, 1.0e-30], dtype=torch.float32, requires_grad=True)
    output = differentiable_solve_u_tau_field(u, 2.0, 1.0e-4, nu_floor=2.0e-4, law="spalding")
    gradient = torch.autograd.grad(output.sum(), u)[0]
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output) == output.numel()
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) == gradient.numel()


def test_serialization_is_deterministic(result: dict) -> None:
    payload = serialize(result)
    assert payload == serialize(json.loads(payload))
    assert payload.endswith("\n")


def test_check_accepts_canonical_result(result: dict) -> None:
    assert check_result(result) == []


def test_check_rejects_mutated_numerical_gate(result: dict) -> None:
    mutated = json.loads(serialize(result))
    mutated["summary"]["numerical_gate"] = "FAIL"
    assert "numerical gate is not PASS" in check_result(mutated)


def test_check_rejects_changed_independence_status(result: dict) -> None:
    mutated = json.loads(serialize(result))
    mutated["summary"]["independent_verification"] = "verified"
    assert "independent verification status changed" in check_result(mutated)


def test_source_hashes_are_bound(result: dict) -> None:
    assert len(result["source_sha256"]) == 64
    assert len(result["solver_source_sha256"]) == 64
    int(result["source_sha256"], 16)
    int(result["solver_source_sha256"], 16)


def test_check_rejects_changed_solver_source_hash(result: dict) -> None:
    mutated = json.loads(serialize(result))
    mutated["solver_source_sha256"] = "0" * 64
    assert "solver source hash mismatch" in check_result(mutated)


def test_cli_reproduces_machine_readable_evidence(result: dict, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "theme-adapp-1230-1745-27_wall_low_speed_probe.py"),
            "--output",
            str(output),
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "numerical_gate=PASS" in completed.stdout
    assert json.loads(output.read_text(encoding="utf-8"))["summary"] == result["summary"]


def test_legacy_negative_control_is_not_the_fixed_solver() -> None:
    tensors = {
        name: torch.tensor(value, dtype=torch.float64)
        for name, value in {"u": 1.0e-100, **BASELINE}.items()
    }
    legacy = legacy_forward(**tensors, law="spalding")
    fixed = differentiable_solve_u_tau_field(
        tensors["u"],
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law="spalding",
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    assert not torch.equal(legacy, fixed)
    assert float(fixed) < float(legacy)
