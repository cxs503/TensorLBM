"""Exercise real short evolutions and fail-closed benchmark receipt handling."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks/soil_water_air_capillary"


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"soil_capillary_{name}", CASE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load_script("run")
SUMMARY = load_script("summarize")


@pytest.fixture(scope="module")
def short_evolution():
    config = json.loads((CASE / "config.json").read_text())
    config["contact"].update(shape=[32, 48], radius=9, steps=8, sample_every=2)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        case = RUN.contact_case(config, 60.0, 1.0, "no_flux")
    finally:
        torch.set_num_threads(previous)
    return config, case


@pytest.mark.integration
def test_unrelaxed_real_solver_is_not_a_pass(short_evolution):
    _, case = short_evolution
    assert case["history"][-1]["step"] == 8
    assert case["checks"]["finite"]
    assert case["checks"]["phase_balance"]
    assert abs(case["history"][0]["angle_deg"] - 90) < 0.2
    assert abs(case["history"][-1]["angle_deg"] - 60) > 10
    assert not case["checks"]["contact_angle"]
    assert not case["passed"]


def test_phase_errors_cannot_cancel_into_a_pass():
    history = [
        dict(liquid_volume=4.0, gas_volume=6.0),
        dict(liquid_volume=5.0, gas_volume=5.0),
        dict(liquid_volume=4.0, gas_volume=6.0),
    ]
    residuals, passed = RUN.phase_gate(history, {"phase_balance_relative": 1e-8})
    assert not passed
    assert residuals["liquid"]["max_relative_residual"] == 0.25
    assert residuals["gas"]["max_relative_residual"] == pytest.approx(1 / 6)


def test_nonfinite_phase_error_remains_a_failure_after_json_cleanup():
    history = [
        dict(liquid_volume=4.0, gas_volume=6.0),
        dict(liquid_volume=float("nan"), gas_volume=float("nan")),
    ]
    residuals, passed = RUN.phase_gate(history, {"phase_balance_relative": 1e-8})
    receipt = RUN.finite_json({"phase_balance": residuals, "passed": passed})
    assert not receipt["passed"]
    assert receipt["phase_balance"]["liquid"]["max_relative_residual"] is None
    json.dumps(receipt, allow_nan=False)


def receipt(short_evolution):
    config, case = short_evolution
    return {
        "evidence_kind": "evolved_lattice_boltzmann_fields",
        "criteria": config["criteria"],
        "cases": [case],
        "provenance": {
            "source_sha256": {"source": "unit-test-identity"},
            "config_sha256": "unit-test-configuration-identity",
        },
        "acceptance": {"sources_unchanged_during_run": True},
        "wall_time_seconds": 0.0,
    }


def test_partial_evidence_cannot_become_full_suite_acceptance(short_evolution):
    config, _ = short_evolution
    report = SUMMARY.combine([receipt(short_evolution)], config, "unit-test-configuration-identity")
    assert not report["acceptance"]["full_configured_suite"]
    assert not report["acceptance"]["finest_resolution_passed"]
    assert not report["acceptance"]["selected_cases_passed"]
    assert not report["acceptance"]["soil_experiment_validated"]


def test_aggregation_rejects_duplicate_and_mixed_sources(short_evolution):
    config, _ = short_evolution
    first = receipt(short_evolution)
    with pytest.raises(ValueError, match="duplicate"):
        SUMMARY.combine([first, first], config, "unit-test-configuration-identity")
    second = copy.deepcopy(first)
    second["provenance"]["source_sha256"]["source"] = "different-source"
    with pytest.raises(ValueError, match="mixed source"):
        SUMMARY.combine([first, second], config, "unit-test-configuration-identity")


def test_aggregation_rejects_empty_evidence(short_evolution):
    config, _ = short_evolution
    with pytest.raises(ValueError, match="actual measured cases"):
        SUMMARY.combine([], config, "unit-test-configuration-identity")


@pytest.mark.parametrize("empty_key", ["target_angles_deg", "resolution_scales"])
def test_cli_rejects_empty_selected_case(tmp_path, monkeypatch, empty_key):
    config = json.loads((CASE / "config.json").read_text())
    config["contact"][empty_key] = []
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["run.py", "--config", str(path), "--case", "contact"])
    with pytest.raises(ValueError, match="at least one"):
        RUN.main()
