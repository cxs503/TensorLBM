"""Correctness gates for the periodic z-sharded AD probe."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.theme_adapp_1230_0009_37_periodic_distributed import (
    PeriodicHalo,
    finite_difference_metrics,
    make_inputs,
    naive_sharded_rollout,
    reference_rollout,
    relative_error,
)

REPO = Path(__file__).resolve().parents[1]
MODULE = "tensorlbm.theme_adapp_1230_0009_37_periodic_distributed"


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    return env


@pytest.fixture(scope="module")
def probe_result(tmp_path_factory: pytest.TempPathFactory) -> dict:
    work = tmp_path_factory.mktemp("periodic-ad-probe")
    output = work / "result.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            MODULE,
            "--check",
            "--output",
            str(output),
            "--work-dir",
            str(work / "ranks"),
        ],
        cwd=REPO,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return json.loads(output.read_text(encoding="utf-8"))


def test_inputs_are_deterministic_and_nonuniform() -> None:
    first = make_inputs()
    second = make_inputs()
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    f0, tau, weights, direction = first
    assert f0.dtype == torch.float64
    assert f0.shape == (19, 6, 5, 7)
    assert float(f0.std()) > 1.0e-4
    assert float(tau) == pytest.approx(0.9)
    assert float(weights.abs().max()) > 0.1
    assert float(direction.abs().max()) == pytest.approx(1.0)


def test_reference_ad_matches_fd_tau() -> None:
    f0, tau, weights, direction = make_inputs()
    metrics = finite_difference_metrics(f0, tau, weights, direction)
    assert metrics["tau_rel_error"] <= 1.0e-6
    assert abs(metrics["ad_tau"]) > 1.0e-3


def test_reference_ad_matches_fd_direction() -> None:
    f0, tau, weights, direction = make_inputs()
    metrics = finite_difference_metrics(f0, tau, weights, direction)
    assert metrics["direction_rel_error"] <= 1.0e-6
    assert abs(metrics["ad_direction"]) > 1.0e-3


def test_naive_local_roll_is_negative_control() -> None:
    f0, tau, _, _ = make_inputs()
    reference = reference_rollout(f0, tau, steps=3)
    naive = naive_sharded_rollout(f0, tau, world_size=2, steps=3)
    assert relative_error(naive, reference) >= 1.0e-3


def test_periodic_halo_rejects_invalid_rank() -> None:
    with pytest.raises(ValueError, match="rank"):
        PeriodicHalo(rank=2, world_size=2)
    with pytest.raises(ValueError, match="world_size"):
        PeriodicHalo(rank=0, world_size=0)


def test_distributed_forward_matches_reference(probe_result: dict) -> None:
    metrics = probe_result["metrics"]
    assert metrics["distributed_final_rel_error"] <= 1.0e-12
    assert metrics["distributed_loss_rel_error"] <= 1.0e-12
    assert metrics["distributed_loss_spread"] <= 1.0e-12


def test_distributed_gradients_match_reference(probe_result: dict) -> None:
    metrics = probe_result["metrics"]
    assert metrics["distributed_grad_f0_rel_error"] <= 1.0e-12
    assert metrics["distributed_grad_tau_rel_error"] <= 1.0e-12


def test_finite_difference_gates(probe_result: dict) -> None:
    metrics = probe_result["metrics"]
    assert metrics["direction_rel_error"] <= 1.0e-6
    assert metrics["tau_rel_error"] <= 1.0e-6


def test_halo_call_counts_and_return_codes(probe_result: dict) -> None:
    assert probe_result["return_codes"] == [0, 0]
    assert probe_result["halo_forward_calls"] == [3, 3]
    assert probe_result["halo_backward_calls"] == [3, 3]


def test_cli_check_writes_schema_and_passes(probe_result: dict) -> None:
    assert probe_result["schema"] == "periodic-sharded-ad-probe/v1"
    assert probe_result["config"] == {
        "shape": [6, 5, 7],
        "steps": 3,
        "world_size": 2,
        "dtype": "float64",
        "collision": "bgk-split",
        "boundary": "periodic-all-axes",
        "backend": "gloo",
        "seed": 20261230,
        "fd_h": 1.0e-5,
    }
    assert probe_result["passed"] is True
    assert all(probe_result["checks"].values())
