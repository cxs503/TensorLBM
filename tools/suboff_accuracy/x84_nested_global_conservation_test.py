"""Tests for the X84 actual nested-AMR global conservation audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

TOOLS = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TOOLS))

import x84_nested_global_conservation as x84  # noqa: E402


def test_config_chain_has_exact_nested_shapes_and_tau_scaling() -> None:
    configs = x84._configs(4)
    assert len(configs) == 4
    assert [config.ratio for config in configs] == [2, 2, 2, 2]
    assert all(config.reflux for config in configs)
    for parent, child in zip(configs, configs[1:]):
        assert child.tau_coarse == pytest.approx(parent.tau_fine, abs=0.0, rel=0.0)


@pytest.mark.parametrize("levels", [0, 5, True, 1.5])
def test_invalid_level_counts_are_rejected(levels: object) -> None:
    with pytest.raises(ValueError):
        x84._configs(levels)  # type: ignore[arg-type]


def test_initial_field_is_nonuniform_finite_and_positive() -> None:
    field = x84._initial_field(8, torch.float64)
    assert field.shape == (27, 8, 8, 8)
    assert bool(torch.isfinite(field).all())
    assert float(field.min()) > 0.0
    assert float(field.std()) > 0.0


def test_independent_moment_readout_matches_constructed_packet() -> None:
    from tensorlbm.d3q27 import C

    field = torch.zeros((27, 1, 1, 1), dtype=torch.float64)
    field[0, 0, 0, 0] = 2.0
    field[1, 0, 0, 0] = 3.0
    field[2, 0, 0, 0] = 1.0
    moments = x84._moments(field)
    assert moments["mass"] == pytest.approx(6.0, abs=1.0e-15)
    assert moments["px"] == pytest.approx(float(C[1, 0] * 3.0 + C[2, 0] * 1.0), abs=1.0e-15)
    assert moments["py"] == pytest.approx(0.0, abs=1.0e-15)
    assert moments["pz"] == pytest.approx(0.0, abs=1.0e-15)


def test_zero_mass_nonzero_momentum_control_defeats_mass_only_gate() -> None:
    control = x84.negative_control()
    assert control["mass"] == pytest.approx(0.0, abs=1.0e-15)
    assert control["momentum"][0] == pytest.approx(1.0, abs=1.0e-15)
    assert control["mass_only_pass"] is True
    assert control["momentum_aware_pass"] is False
    assert control["pass"] is True


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_real_hierarchy_two_step_smoke_conserves_mass_and_momentum(
    levels: int, dtype: torch.dtype
) -> None:
    result = x84.run_case(levels, dtype, steps=2)
    assert result["pass"] is True
    assert result["finite"] is True
    assert result["positive"] is True
    assert result["max_relative_drift_all"] <= x84.THRESHOLDS[str(dtype).removeprefix("torch.")]
    assert len(result["per_step"]) == 2
    assert result["allocated_shapes"][-1] == ([8, 8, 8], [10, 10, 10], [14, 14, 14], [22, 22, 22])[levels - 1]


def test_run_case_is_deterministic_for_fixed_inputs() -> None:
    first = x84.run_case(2, torch.float64, steps=2)
    second = x84.run_case(2, torch.float64, steps=2)
    assert first == second


def test_invalid_steps_and_root_size_are_rejected() -> None:
    with pytest.raises(ValueError, match="steps"):
        x84.run_case(1, torch.float64, steps=0)
    with pytest.raises(ValueError, match="root_size"):
        x84.run_case(1, torch.float64, steps=1, root_size=7)


def test_committed_evidence_has_eight_twenty_step_passing_cases() -> None:
    path = REPO / "docs/suboff_accuracy/X84_nested_global_conservation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["schema"] == x84.SCHEMA
    assert report["summary"]["n_cases"] == 8
    assert report["summary"]["n_pass"] == 8
    assert report["summary"]["overall_pass"] is True
    assert report["summary"]["worst_float64_relative_drift"] <= 1.0e-10
    assert report["summary"]["worst_float32_relative_drift"] <= 1.0e-5
    assert all(case["steps"] == 20 for case in report["cases"])
    assert all(len(case["per_step"]) == 20 for case in report["cases"])
    assert all(case["finite"] and case["positive"] and case["pass"] for case in report["cases"])


def test_committed_evidence_is_finite_json_and_has_no_ct_claim() -> None:
    path = REPO / "docs/suboff_accuracy/X84_nested_global_conservation.json"

    def reject_constant(value: str) -> None:
        raise AssertionError(f"non-finite JSON constant: {value}")

    report = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert report["scope"]["solver_run"] is True
    assert report["scope"]["remote_run"] is False
    assert report["scope"]["suboff_ct_claim"] is False
    assert report["negative_control"]["pass"] is True


def test_cli_check_returns_zero_and_prints_summary(capsys: pytest.CaptureFixture[str]) -> None:
    assert x84.main(["--steps", "1", "--workers", "1", "--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["n_cases"] == 8
    assert summary["n_pass"] == 8
    assert summary["overall_pass"] is True


def test_cli_writes_machine_and_human_reports(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    assert x84.main(
        [
            "--steps",
            "1",
            "--workers",
            "1",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ]
    ) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["overall_pass"] is True
    assert "Cases passed: **8/8**" in markdown.read_text(encoding="utf-8")


def test_invalid_worker_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="workers"):
        x84.build_report(steps=1, workers=0)
