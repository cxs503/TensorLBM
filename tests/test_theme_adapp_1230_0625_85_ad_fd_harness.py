"""Contract tests for the unified AD/FD cross-validation harness."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tools.theme_adapp_1230_0625_85_ad_fd_harness import (
    AD32_VS_FD64_MAX,
    AD64_VS_FD64_MAX,
    FD32_VS_FD64_MAX,
    RAW_AD32_FD32_MAX,
    acceptance_failures,
    adjoint_gradient,
    build_cases,
    central_difference,
    evaluate_case,
    relative_error,
    richardson_difference,
    roundoff_relative_bound,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "theme-adapp-1230-0625-85" / "theme-adapp-1230-0625-85_results.json"
HARNESS = ROOT / "tools" / "theme_adapp_1230_0625_85_ad_fd_harness.py"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_case_registry_has_seven_unique_real_or_analytic_cases() -> None:
    cases = build_cases()
    assert len(cases) == 7
    assert len({case.key for case in cases}) == 7
    assert {case.metadata["kind"] for case in cases} == {"analytic", "lbm", "suboff", "geometry"}


def test_preregistered_thresholds_are_explicit() -> None:
    assert AD64_VS_FD64_MAX == 1.0e-6
    assert AD32_VS_FD64_MAX == 1.0e-3
    assert FD32_VS_FD64_MAX == 1.0e-2
    assert RAW_AD32_FD32_MAX == 1.0e-3


def test_richardson_recovers_cubic_derivative() -> None:
    gradient = richardson_difference(
        lambda x: x.pow(3), 1.3, torch.float64, h_rel=1.0e-4
    )
    assert gradient == pytest.approx(3.0 * 1.3**2, rel=1.0e-12, abs=0.0)


def test_adjoint_rejects_disconnected_objective() -> None:
    with pytest.raises(ValueError, match="disconnected"):
        adjoint_gradient(
            lambda x: torch.tensor(1.0, dtype=x.dtype), 1.0, torch.float64
        )


def test_adjoint_rejects_non_scalar_objective() -> None:
    with pytest.raises(ValueError, match="scalar"):
        adjoint_gradient(lambda x: x.reshape(1), 1.0, torch.float64)


def test_finite_difference_rejects_nonpositive_step() -> None:
    with pytest.raises(ValueError, match="h_rel"):
        central_difference(lambda x: x.square(), 1.0, torch.float64, h_rel=0.0)


def test_relative_error_handles_zero_and_uses_common_scale() -> None:
    assert relative_error(0.0, 0.0) == 0.0
    assert relative_error(2.0, 1.0) == pytest.approx(0.5)
    assert relative_error(-2.0, 1.0) == pytest.approx(1.5)


def test_roundoff_bound_grows_when_step_shrinks() -> None:
    case = next(case for case in build_cases() if case.key == "analytic_ill_conditioned")
    fn = case.build(torch.float32)
    coarse = roundoff_relative_bound(fn, case.x0, torch.float32, 1.0e-2, 1.0e-4)
    fine = roundoff_relative_bound(fn, case.x0, torch.float32, 1.0e-4, 1.0e-4)
    assert fine > coarse


def test_ill_conditioned_control_is_rounding_limited_not_ad_failure() -> None:
    case = next(case for case in build_cases() if case.key == "analytic_ill_conditioned")
    row = evaluate_case(case)
    comparisons = row["comparisons"]
    assert comparisons["raw_adjoint32_vs_fd32_rel"] > RAW_AD32_FD32_MAX
    assert comparisons["adjoint32_vs_fd64_rel"] <= AD32_VS_FD64_MAX
    assert comparisons["classification"] == "rounding_limited"


def test_evidence_schema_has_four_methods_and_two_sweeps(evidence: dict) -> None:
    assert evidence["schema"] == "tensorlbm.ad-fd-crosscheck.v1"
    assert len(evidence["cases"]) == 7
    for row in evidence["cases"]:
        assert set(row["methods"]) == {"fd64", "fd32", "adjoint", "adjoint32"}
        assert set(row["sweep"]) == {"float64", "float32"}
        assert len(row["sweep"]["float64"]) == len(row["sweep"]["float32"]) == 11


def test_evidence_ad64_reference_limit(evidence: dict) -> None:
    worst = max(row["comparisons"]["adjoint64_vs_fd64_rel"] for row in evidence["cases"])
    assert worst <= AD64_VS_FD64_MAX
    assert evidence["summary"]["max_adjoint64_vs_fd64_rel"] == worst


def test_evidence_ad32_reference_limit(evidence: dict) -> None:
    worst = max(row["comparisons"]["adjoint32_vs_fd64_rel"] for row in evidence["cases"])
    assert worst <= AD32_VS_FD64_MAX
    assert evidence["summary"]["max_adjoint32_vs_fd64_rel"] == worst


def test_evidence_fd32_limit_or_declared_roundoff_cover(evidence: dict) -> None:
    for row in evidence["cases"]:
        comparisons = row["comparisons"]
        if comparisons["fd32_vs_fd64_rel"] > FD32_VS_FD64_MAX:
            assert comparisons["classification"] == "rounding_limited"
            assert comparisons["adjoint32_vs_fd64_rel"] <= AD32_VS_FD64_MAX
            assert comparisons["fd32_vs_fd64_rel"] <= max(
                FD32_VS_FD64_MAX, comparisons["fd32_roundoff_relative_bound"]
            )


def test_evidence_summary_counts_are_recomputed(evidence: dict) -> None:
    rows = evidence["cases"]
    mismatch_count = sum(
        row["comparisons"]["raw_adjoint32_vs_fd32_rel"] > RAW_AD32_FD32_MAX
        for row in rows
    )
    assert evidence["summary"]["raw_ad32_fd32_mismatch_count"] == mismatch_count
    classifications: dict[str, int] = {}
    for row in rows:
        label = row["comparisons"]["classification"]
        classifications[label] = classifications.get(label, 0) + 1
    assert evidence["summary"]["classifications"] == classifications
    assert "disagreement" not in classifications


def test_acceptance_gate_rejects_tampered_reference_error(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["comparisons"]["adjoint64_vs_fd64_rel"] = 1.0
    failures = acceptance_failures(tampered)
    assert any("adjoint64/fd64 exceeds" in failure for failure in failures)


def test_check_cli_accepts_committed_evidence() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(HARNESS), "--check", str(EVIDENCE)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"failures": []' in completed.stdout


def test_check_cli_rejects_tampered_evidence(evidence: dict, tmp_path: Path) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["comparisons"]["adjoint64_vs_fd64_rel"] = 1.0
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(HARNESS), "--check", str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 1
    assert "adjoint64/fd64 exceeds" in completed.stdout
