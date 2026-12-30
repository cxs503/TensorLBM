"""Tests for the full-step eager/GEMM drag and energy consistency witness."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.theme_siteadapt_1230_2053_65_full_step_witness import (
    DEFAULT_OUTPUT,
    NEGATIVE_CONTROL_TOL,
    REL_TOL,
    SOURCE_FILES,
    TASK_KEY,
    _kinetic_energy,
    _relative_difference,
    build_case,
    check_evidence,
    collect_evidence,
    run_chain,
)
from tensorlbm.autograd_path import differentiable_step
from tensorlbm.d3q19 import equilibrium3d

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks/theme_siteadapt_1230_2053_65_full_step_witness.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return collect_evidence()


@pytest.mark.parametrize("candidate", ["eager_vs_gemm_split", "eager_vs_gemm_packed"])
def test_cd_and_energy_histories_meet_predeclared_bound(evidence, candidate):
    metrics = evidence["comparisons"][candidate]
    assert metrics["cd_history_max_rel"] <= REL_TOL
    assert metrics["energy_history_max_rel"] <= REL_TOL
    assert metrics["final_population_max_rel"] <= REL_TOL
    assert metrics["within_predeclared_bound"] is True


def test_tau_negative_control_is_sensitive(evidence):
    metrics = evidence["comparisons"]["negative_control_tau_plus_1pct"]
    assert max(metrics["cd_history_max_rel"], metrics["energy_history_max_rel"]) > NEGATIVE_CONTROL_TOL
    assert metrics["exceeds_sensitivity_floor"] is True


def test_observables_are_finite_nonzero_and_reproducible(evidence):
    for name, value in evidence["observables"].items():
        assert torch.isfinite(torch.tensor(value)), name
    assert evidence["observables"]["eager_mean_cd"] > 0.0
    assert evidence["observables"]["eager_mean_energy"] > 0.0
    assert evidence["observables"]["gemm_split_mean_cd"] == pytest.approx(
        evidence["observables"]["eager_mean_cd"], rel=REL_TOL, abs=0.0
    )
    assert evidence["observables"]["gemm_packed_mean_energy"] == pytest.approx(
        evidence["observables"]["eager_mean_energy"], rel=REL_TOL, abs=0.0
    )


def test_source_hashes_bind_the_measured_implementation(evidence):
    assert set(SOURCE_FILES).issubset(evidence["source_sha256"])
    assert SCRIPT.name in evidence["source_sha256"]
    for rel in SOURCE_FILES:
        assert len(evidence["source_sha256"][rel]) == 64
    assert evidence["reference"]["engineering_accuracy_claim"] is False
    assert evidence["reference"]["qualification"]


def test_kinetic_energy_matches_independent_equilibrium_sum():
    case = build_case()
    nz, ny, nx = case["weight"].shape
    ones = torch.ones((nz, ny, nx), dtype=torch.float64)
    zeros = torch.zeros_like(ones)
    f = equilibrium3d(ones, 0.08 * ones, zeros, zeros)
    expected = 0.5 * (case["weight"] * ones * (0.08**2)).sum().reshape(1)
    torch.testing.assert_close(_kinetic_energy(f, case["weight"]), expected, rtol=0.0, atol=0.0)


def test_run_chain_cd_uses_declared_normalization():
    case = build_case()
    result = run_chain(differentiable_step, case, tau=0.5036)
    import math

    denominator = 0.5 * 0.08**2 * math.pi * 2.3**2
    torch.testing.assert_close(
        result["cd_history"], result["force_history"][:, 0] / denominator, rtol=0.0, atol=0.0
    )


def test_relative_difference_handles_exact_zero_symmetrically():
    zero = torch.zeros(3, dtype=torch.float64)
    assert _relative_difference(zero, zero) == 0.0
    a = torch.tensor([1.0, -2.0], dtype=torch.float64)
    b = torch.tensor([2.0, -4.0], dtype=torch.float64)
    assert _relative_difference(a, b) == pytest.approx(0.5)
    assert _relative_difference(a, b) == _relative_difference(b, a)


@pytest.mark.parametrize("mutation", ["cd_bound", "negative_floor"])
def test_check_evidence_rejects_tampered_metrics(evidence, mutation):
    tampered = copy.deepcopy(evidence)
    if mutation == "cd_bound":
        tampered["comparisons"]["eager_vs_gemm_split"]["cd_history_max_rel"] = REL_TOL * 2.0
    else:
        tampered["comparisons"]["negative_control_tau_plus_1pct"]["cd_history_max_rel"] = 0.0
        tampered["comparisons"]["negative_control_tau_plus_1pct"]["energy_history_max_rel"] = 0.0
    assert check_evidence(tampered)


def test_check_mode_writes_reloadable_evidence(tmp_path):
    output = tmp_path / "full_step_results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--output", str(output)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    on_disk = json.loads(output.read_text(encoding="utf-8"))
    assert on_disk["task_key"] == TASK_KEY
    assert on_disk["all_candidates_within_bound"] is True
    assert on_disk["negative_control_sensitive"] is True
    assert check_evidence(on_disk) == []
    assert DEFAULT_OUTPUT.name == "full_step_results.json"
