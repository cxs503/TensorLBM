"""Contract tests for the low-speed Spalding AD dead-zone fix."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.theme_adapp_1230_1356_06_spalding_low_speed import (
    FORWARD_RTOL,
    GRADIENT_RTOL,
    LOW_SPEEDS,
    SCHEMA,
    independent_root,
    render_markdown,
    run_probe,
    serialize,
)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_probe()


def test_schema_and_predeclared_thresholds(result: dict) -> None:
    assert result["schema"] == SCHEMA
    assert result["thresholds"]["forward_relative_error"] == FORWARD_RTOL
    assert result["thresholds"]["gradient_relative_error"] == GRADIENT_RTOL
    assert result["summary"]["low_speed_cases"] == len(LOW_SPEEDS)
    assert result["summary"]["gradient_checks"] == 3 * len(LOW_SPEEDS)


@pytest.mark.parametrize("speed", LOW_SPEEDS)
def test_low_speed_forward_matches_independent_bisection(result: dict, speed: float) -> None:
    row = next(item for item in result["low_speed_rows"] if item["speed"] == speed)
    assert row["production_root"] > 0.0
    assert row["forward_relative_error"] <= FORWARD_RTOL
    assert row["independent_root"] == pytest.approx(independent_root(speed), rel=0.0, abs=0.0)


@pytest.mark.parametrize("speed", LOW_SPEEDS)
@pytest.mark.parametrize("parameter", ("speed", "distance", "nu"))
def test_low_speed_ad_matches_production_forward_fd(
    result: dict, speed: float, parameter: str
) -> None:
    row = next(item for item in result["low_speed_rows"] if item["speed"] == speed)
    gradient = row["gradients"][parameter]
    assert gradient["finite"]
    assert gradient["ad"] != 0.0
    assert gradient["fd"] != 0.0
    assert gradient["relative_error"] <= GRADIENT_RTOL



def test_small_u_plus_law_matches_high_precision_decimal() -> None:
    from decimal import Decimal, localcontext

    from tensorlbm.spalding_wall_model import spalding_y_plus

    values = (1.0e-12, 1.0e-8, 1.0e-4)
    actual = spalding_y_plus(torch.tensor(values, dtype=torch.float64))
    with localcontext() as ctx:
        ctx.prec = 80
        kappa = Decimal("0.4")
        damping = Decimal("0.1108")
        expected = []
        for value in values:
            u_plus = Decimal(str(value))
            ku = kappa * u_plus
            term = ku.exp() - 1 - ku - ku * ku / 2 - ku**3 / 6
            expected.append(float(u_plus + damping * term))
    relative = (actual - torch.tensor(expected, dtype=torch.float64)).abs() / torch.tensor(
        expected, dtype=torch.float64
    )
    assert float(relative.max()) <= 1.0e-14

def test_pre_fix_path_reproduces_zero_root_dead_zone(result: dict) -> None:
    assert result["summary"]["legacy_zero_root_count"] == len(LOW_SPEEDS)
    assert result["summary"]["max_legacy_forward_relative_error"] == 1.0
    assert all(row["legacy_root"] == 0.0 for row in result["low_speed_rows"])


def test_normal_speed_forward_is_bitwise_unchanged(result: dict) -> None:
    assert result["normal_forward_control"]["bitwise_equal"]
    assert result["normal_forward_control"]["max_abs_diff"] == 0.0


def test_zero_velocity_keeps_zero_output_and_gradients(result: dict) -> None:
    zero = result["zero_velocity_control"]
    assert zero["root_all_zero"]
    assert zero["speed_gradient_all_zero"]
    assert zero["nu_gradient_zero"]


@pytest.mark.parametrize("parameter", ("speed", "distance", "nu"))
@pytest.mark.parametrize("value_name", ("nan", "inf"))
def test_nonfinite_inputs_are_rejected(result: dict, parameter: str, value_name: str) -> None:
    name = f"{parameter}_{value_name}"
    assert name in result["invalid_inputs"]["rejected"]
    assert name not in result["invalid_inputs"]["accepted"]


def test_summary_requires_every_predeclared_check(result: dict) -> None:
    summary = result["summary"]
    assert summary["max_forward_relative_error"] <= FORWARD_RTOL
    assert summary["max_gradient_relative_error"] <= GRADIENT_RTOL
    assert summary["normal_forward_bitwise_equal"]
    assert summary["zero_velocity_exact"]
    assert summary["invalid_rejected"] == summary["invalid_total"] == 6
    assert summary["all_pass"]


def test_serialization_and_markdown_are_deterministic(result: dict) -> None:
    payload = serialize(result)
    assert payload == serialize(json.loads(payload))
    assert payload.endswith("\n")
    assert "Independent verification remains pending." in render_markdown(result)


def test_cli_check_accepts_fresh_evidence(result: dict, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    report = tmp_path / "report.md"
    output.write_text(serialize(result), encoding="utf-8")
    report.write_text(render_markdown(result), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "theme_adapp_1230_1356_06_spalding_low_speed.py"),
            "--output",
            str(output),
            "--report",
            str(report),
            "--check",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "CHECK PASS" in completed.stdout


def test_cli_check_rejects_mutated_evidence(result: dict, tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    mutated = json.loads(serialize(result))
    mutated["summary"]["max_forward_relative_error"] = 1.0
    output = tmp_path / "results.json"
    report = tmp_path / "report.md"
    output.write_text(json.dumps(mutated), encoding="utf-8")
    report.write_text(render_markdown(result), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "theme_adapp_1230_1356_06_spalding_low_speed.py"),
            "--output",
            str(output),
            "--report",
            str(report),
            "--check",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1
    assert "CHECK FAIL" in completed.stdout


def test_zero_velocity_gradient_is_exactly_zero_at_tensor_api() -> None:
    from tensorlbm.spalding_wall_model import solve_spalding_friction_velocity

    speed = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    distance = torch.full_like(speed, 2.0)
    nu = torch.tensor(1.0e-4, dtype=torch.float64, requires_grad=True)
    root = solve_spalding_friction_velocity(speed, distance, nu)
    gradient = torch.autograd.grad(root.sum(), (speed, nu))
    assert torch.count_nonzero(gradient[0]) == 0
    assert float(gradient[1]) == 0.0


def test_float32_low_speed_forward_and_gradient_are_finite_and_nonzero() -> None:
    from tensorlbm.spalding_wall_model import solve_spalding_friction_velocity

    speed = torch.tensor([1.0e-18, 1.0e-16, 1.0e-14], dtype=torch.float32, requires_grad=True)
    root = solve_spalding_friction_velocity(speed, 2.0, 1.0e-4)
    gradient = torch.autograd.grad(root.sum(), speed)[0]
    assert torch.isfinite(root).all()
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(root) == root.numel()
    assert torch.count_nonzero(gradient) == gradient.numel()
