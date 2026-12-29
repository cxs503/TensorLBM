"""Contract tests for the wall-law parameter differentiability probe."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.boundary import wall_function_common as wall_common
from tools.theme_adapp_1229_1609_68_wall_law_grad_probe import (
    BASELINE,
    PARAMETERS,
    SCHEMA,
    TOLERANCES,
    _autograd_gradient,
    _bound_wall_constants,
    run_probe,
)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_probe()


def test_schema_and_parameter_dtype_coverage(result: dict) -> None:
    assert result["schema"] == SCHEMA
    assert result["summary"]["comparisons"] == 8
    assert result["summary"]["pass"] == 8
    assert result["summary"]["fail"] == 0
    assert result["thresholds"] == TOLERANCES
    assert [(row["dtype"], row["parameter"]) for row in result["rows"]] == [
        (dtype, parameter) for dtype in ("fp64", "fp32") for parameter in PARAMETERS
    ]


def test_fp64_ad_matches_fp64_central_difference(result: dict) -> None:
    rows = [row for row in result["rows"] if row["dtype"] == "fp64"]
    assert all(row["pass"] for row in rows)
    assert max(row["relative_error_ad_vs_fp64_fd"] for row in rows) <= TOLERANCES["fp64"]


def test_fp32_ad_matches_fp64_central_difference(result: dict) -> None:
    rows = [row for row in result["rows"] if row["dtype"] == "fp32"]
    assert all(row["pass"] for row in rows)
    assert max(row["relative_error_ad_vs_fp64_fd"] for row in rows) <= TOLERANCES["fp32"]


def test_active_parameter_gradients_are_nonzero_and_finite(result: dict) -> None:
    rows = [row for row in result["rows"] if row["parameter"] != "nu_floor_inactive"]
    assert all(row["gradient_nonzero"] for row in rows)
    assert all(row["all_finite"] for row in rows)
    assert result["summary"]["active_parameter_gradients_nonzero"]


def test_inactive_viscosity_floor_has_exactly_zero_gradient(result: dict) -> None:
    rows = [row for row in result["rows"] if row["parameter"] == "nu_floor_inactive"]
    assert len(rows) == 2
    assert all(row["grad_ad"] == 0.0 for row in rows)
    assert all(row["fd_fp64_reference"] == 0.0 for row in rows)
    assert result["summary"]["inactive_floor_gradients_exactly_zero"]


def test_central_difference_really_moves_the_objective(result: dict) -> None:
    rows = [row for row in result["rows"] if row["parameter"] != "nu_floor_inactive"]
    assert all(row["fd_plus_objective"] != row["fd_minus_objective"] for row in rows)


def test_laminar_only_mask_blocks_log_law_coefficient_gradients() -> None:
    for parameter in ("kappa", "b_log"):
        _, gradient = _autograd_gradient(parameter, torch.float64, laminar_only=True)
        assert gradient == 0.0


def test_temporary_constant_binding_restores_state_after_exception() -> None:
    old_kappa = wall_common._KAPPA
    old_b_log = wall_common._B_LOG
    with pytest.raises(RuntimeError, match="intentional"):
        with _bound_wall_constants(torch.tensor(0.42), torch.tensor(5.1)):
            raise RuntimeError("intentional")
    assert wall_common._KAPPA == old_kappa
    assert wall_common._B_LOG == old_b_log


def test_probe_leaves_production_constants_unchanged(result: dict) -> None:
    assert wall_common._KAPPA == BASELINE["kappa"]
    assert wall_common._B_LOG == BASELINE["b_log"]


def test_unknown_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown parameter"):
        _autograd_gradient("not_a_parameter", torch.float64)


def test_cli_reproduces_machine_readable_evidence(tmp_path: Path, result: dict) -> None:
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(root / "tools" / "theme_adapp_1229_1609_68_wall_law_grad_probe.py"),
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
    assert "pass 8/8" in completed.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"] == result["summary"]
    assert payload["rows"] == result["rows"]
