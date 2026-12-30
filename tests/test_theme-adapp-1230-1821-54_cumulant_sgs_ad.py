"""Regression tests for zero-stress D3Q19 cumulant Smagorinsky AD."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

import tensorlbm.cumulant as cumulant
from tensorlbm.d3q19 import equilibrium3d

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-adapp-1230-1821-54_cumulant_sgs_ad_probe.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1821_54_probe", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.fixture(scope="module")
def payload() -> dict:
    return probe.run_probe()


def test_legacy_route_reproduces_zero_stress_nan(payload: dict) -> None:
    legacy = payload["legacy_equilibrium"]
    assert legacy["f_gradient"]["nonfinite"] == legacy["f_gradient"]["components"] == 152
    assert legacy["parameter_gradients"]["rho"]["nonfinite"] == 8
    assert legacy["parameter_gradients"]["velocity"]["nonfinite"] == 24
    assert legacy["diagnostic"]["f_gradient"]["nonfinite"] == 152
    # These are true zero derivatives at equilibrium, not NaN defects.
    assert legacy["parameter_gradients"]["tau"]["max_abs"] == 0.0
    assert legacy["parameter_gradients"]["C_s"]["max_abs"] == 0.0
    assert legacy["diagnostic"]["tau"]["value"] == 8.0
    assert legacy["diagnostic"]["C_s"]["value"] == 0.0


def test_fixed_equilibrium_gradients_are_finite(payload: dict) -> None:
    fixed = payload["fixed_equilibrium"]
    assert fixed["f_gradient"]["nonfinite"] == 0
    assert fixed["f_gradient"]["max_abs"] > 0.0
    assert all(row["nonfinite"] == 0 for row in fixed["parameter_gradients"].values())
    assert fixed["diagnostic"]["f_gradient"]["nonfinite"] == 0
    assert fixed["diagnostic"]["f_gradient"]["max_abs"] == 0.0
    assert fixed["diagnostic"]["effective_tau_bitwise_molecular"] is True
    assert fixed["diagnostic"]["tau"]["value"] == 8.0
    assert fixed["diagnostic"]["C_s"]["value"] == 0.0


def test_equilibrium_forward_is_bitwise_unchanged(payload: dict) -> None:
    row = payload["equilibrium_forward"]
    assert row["collision_bitwise_equal"] is True
    assert row["diagnostic_bitwise_equal"] is True
    assert row["collision_max_abs_diff"] == 0.0
    assert row["diagnostic_max_abs_diff"] == 0.0


def test_zero_subgradient_helper_preserves_positive_values_and_nan() -> None:
    value = torch.tensor([0.0, 0.25, 4.0, float("nan")], dtype=torch.float64, requires_grad=True)
    out = cumulant._sqrt_with_zero_subgradient(value)
    assert out[0].item() == 0.0
    assert torch.equal(out[1:3], value[1:3].sqrt())
    assert torch.isnan(out[3])
    out[:3].sum().backward()
    assert value.grad[0].item() == 0.0
    assert value.grad[1].item() == 1.0
    assert value.grad[2].item() == 0.25


@pytest.mark.parametrize("case", probe.NONZERO_CASES)
def test_nonzero_stress_forward_is_bitwise_unchanged(payload: dict, case: str) -> None:
    row = next(item for item in payload["nonzero_forward"] if item["case"] == case)
    assert row["collision_bitwise_equal"] is True
    assert row["diagnostic_bitwise_equal"] is True
    assert row["collision_max_abs_diff"] == 0.0
    assert row["diagnostic_max_abs_diff"] == 0.0


@pytest.mark.parametrize("case", probe.NONZERO_CASES)
def test_ad_matches_centered_finite_differences(payload: dict, case: str) -> None:
    row = next(item for item in payload["ad_fd"] if item["case"] == case)
    for name in ("tau", "C_s", "directional_f"):
        assert row[name]["relative_error"] <= probe.AD_FD_RTOL


def test_equilibrium_hvp_is_finite(payload: dict) -> None:
    hvp = payload["fixed_equilibrium"]["hvp"]
    assert hvp["finite"] is True
    assert hvp["gradient_max_abs"] > 0.0
    assert hvp["hvp_max_abs"] >= 0.0


def test_probe_summary_and_source_binding(payload: dict) -> None:
    assert payload["schema_version"] == probe.SCHEMA_VERSION
    assert payload["task_key"] == probe.TASK_KEY
    assert payload["source_sha256"] == probe._sha256_bytes(Path(cumulant.__file__).read_bytes())
    assert payload["summary"]["checks"] == 6
    assert payload["summary"]["passed"] == 6
    assert payload["summary"]["pass"] is True
    assert payload["summary"]["max_ad_fd_relative_error"] <= probe.AD_FD_RTOL
    json.dumps(payload, allow_nan=False)


def test_cli_writes_machine_readable_evidence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "results.json"
    markdown = tmp_path / "results.md"
    assert probe.main(["--output", str(output), "--markdown", str(markdown)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["summary"]["pass"] is True
    archived = json.loads(output.read_text(encoding="utf-8"))
    assert archived["summary"]["fixed_f_gradient_nonfinite"] == 0
    assert archived["summary"]["legacy_f_gradient_nonfinite"] == 152
    text = markdown.read_text(encoding="utf-8")
    assert "Legacy non-finite population gradients: 152/152" in text
    assert "Fixed non-finite population gradients: 0/152" in text
    assert "Independent engineering review remains pending" in text


def test_equilibrium_parameterization_keeps_population_gradient_finite() -> None:
    rho = torch.ones(probe.GRID, dtype=torch.float64, requires_grad=True)
    velocity = torch.zeros((3, *probe.GRID), dtype=torch.float64, requires_grad=True)
    populations = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    out = cumulant.collide_cumulant_d3q19(populations, probe.TAU, C_s=probe.C_S)
    probe_weights = probe._probe(probe.GRID)
    grad_rho, grad_velocity = torch.autograd.grad((out * probe_weights).sum(), (rho, velocity))
    assert bool(torch.isfinite(grad_rho).all())
    assert bool(torch.isfinite(grad_velocity).all())
