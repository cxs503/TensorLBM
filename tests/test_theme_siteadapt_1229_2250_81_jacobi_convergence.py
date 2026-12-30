"""Regression tests for the Jacobi tangent-overflow remediation."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import linalg_safe

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1229_2250_81_jacobi_convergence.py"
SPEC = importlib.util.spec_from_file_location("jacobi_convergence", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.fixture(scope="module")
def small_report() -> dict[str, object]:
    return benchmark.run_comparison(5)


def _first_random_case() -> np.ndarray:
    rng = np.random.default_rng(benchmark.FAMILY_SEEDS["random_full"])
    matrix, _, _ = benchmark._generate_case(rng, "random_full")
    return matrix


@pytest.mark.parametrize("tau", [0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 10.0, -10.0])
def test_tangent_preserves_legacy_arithmetic_on_ordinary_path(tau: float) -> None:
    expected = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau))
    assert linalg_safe._jacobi_rotation_tangent(tau) == expected


@pytest.mark.parametrize("tau", [1e200, -1e200, 1e300, -1e300])
def test_tangent_is_finite_and_nonzero_for_large_finite_tau(tau: float) -> None:
    tangent = linalg_safe._jacobi_rotation_tangent(tau)
    assert math.isfinite(tangent)
    assert tangent != 0.0
    assert math.copysign(1.0, tangent) == math.copysign(1.0, tau)
    assert tangent == pytest.approx(math.copysign(1.0, tau) / (2.0 * abs(tau)), rel=1e-15)


@pytest.mark.parametrize("tau", [float("inf"), float("-inf")])
def test_infinite_tau_returns_zero_no_op_tangent(tau: float) -> None:
    assert linalg_safe._jacobi_rotation_tangent(tau) == 0.0


def test_reproduced_overflow_case_leaves_legacy_cap_but_not_production() -> None:
    matrix = _first_random_case()
    legacy = benchmark._legacy_singular_values(matrix)
    production = benchmark._production_singular_values(matrix)
    assert legacy["hit_sweep_cap"] is True
    assert legacy["sweeps_used"] == benchmark.SWEEP_CAP
    assert legacy["overflow_rotations"] > 0
    assert legacy["zero_tangent_rotations"] == legacy["overflow_rotations"]
    assert production["hit_sweep_cap"] is False
    assert production["sweeps_used"] < benchmark.SWEEP_CAP
    assert benchmark._bitwise_equal(legacy["values"], production["values"])


def test_small_four_family_ab_removes_caps_without_changing_values() -> None:
    report = benchmark.run_comparison(10)
    summary = report["summary"]
    assert summary["legacy_sweep_cap_hits"] > 0
    assert summary["production_sweep_cap_hits"] == 0
    assert summary["legacy_overflow_rotations"] > 0
    assert summary["old_new_max_abs_diff"] == 0.0
    assert summary["old_new_bitwise_equal_cases"] == summary["count"]
    assert summary["rank_mismatch_delta"] <= 0
    assert summary["production_to_legacy_sweep_ratio"] <= 0.60


def test_rank_fallback_still_works_with_lapack_entry_points_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    monkeypatch.setattr(torch.linalg, "svdvals", unavailable)
    matrix = np.diag([1.0, 1e-14, 0.0])
    assert linalg_safe.rank_f64(matrix, tol=1e-12) == 1
    assert linalg_safe.rank_f64(matrix, tol=1e-16) == 2


def test_invalid_case_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        benchmark.run_comparison(0)


def test_validator_accepts_reproduced_small_report(small_report: dict[str, object]) -> None:
    benchmark.validate_report(small_report)
    assert small_report["summary"]["passed"] is False


def test_markdown_numbers_are_injected_from_report(small_report: dict[str, object]) -> None:
    text = benchmark.build_markdown(small_report)
    summary = small_report["summary"]
    assert (
        f"`{summary['legacy_sweep_cap_hits']}` / "
        f"`{summary['production_sweep_cap_hits']}`" in text
    )
    assert f"`{summary['old_new_bitwise_equal_cases']}/{summary['count']}`" in text


@pytest.mark.parametrize(
    "mutate",
    [
        lambda report: report.__setitem__("schema", "wrong"),
        lambda report: report["design"]["thresholds"].__setitem__(
            "max_production_sweep_cap_hits", 1
        ),
        lambda report: report["design"].__setitem__("cases_per_family", 6),
        lambda report: report["sources"].__setitem__("production_sha256", "0" * 64),
        lambda report: report["sources"].__setitem__("script_sha256", "0" * 64),
        lambda report: report["families"]["random_full"].__setitem__("count", 6),
        lambda report: report["records"].pop(),
        lambda report: report["records"][0].__setitem__("shape", [0, 5]),
        lambda report: report["records"][0].__setitem__("tolerance", 1.0),
        lambda report: report["records"][0]["reference_singular_values"].reverse(),
        lambda report: report["records"][0].__setitem__("legacy_rank", 99),
        lambda report: report["records"][0].__setitem__("legacy_absolute_error", 1.0),
        lambda report: report["records"][0].__setitem__("old_new_max_abs_diff", 1.0),
        lambda report: report["records"][0].__setitem__("old_new_bitwise_equal", False),
        lambda report: report["records"][0].__setitem__("production_hit_sweep_cap", True),
        lambda report: report["records"][0].__setitem__(
            "legacy_overflow_rotations", 10**9
        ),
        lambda report: report["summary"].__setitem__("legacy_sweep_cap_hits", 0),
    ],
)
def test_validator_rejects_semantic_mutations(
    small_report: dict[str, object], mutate
) -> None:
    changed = copy.deepcopy(small_report)
    mutate(changed)
    with pytest.raises(ValueError):
        benchmark.validate_report(changed)


def test_cli_writes_small_evidence_and_reports_gate_failure(tmp_path: Path) -> None:
    output = tmp_path / "jacobi.json"
    markdown = tmp_path / "README.md"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--cases-per-family",
            "5",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 2, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    benchmark.validate_report(report)
    assert report["summary"]["production_sweep_cap_hits"] == 0
    assert markdown.read_text(encoding="utf-8").startswith("# No-LAPACK Jacobi")


def test_cli_check_accepts_committed_full_evidence() -> None:
    evidence = ROOT / "docs/theme-siteadapt-1229-2250-81/jacobi_convergence.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(evidence)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["passed"] is True
    assert payload["legacy_sweep_cap_hits"] == 583
    assert payload["production_sweep_cap_hits"] == 0
