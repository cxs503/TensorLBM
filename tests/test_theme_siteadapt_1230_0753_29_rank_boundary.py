"""Regression tests for roundoff-aware no-LAPACK rank decisions."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import linalg_safe
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (
    _jacobi_rotation_tangent,
    _rank_threshold_f64,
    _singular_values_f64_pure_torch,
    rank_f64_robust,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1230_0753_29_rank_boundary.py"
SPEC = importlib.util.spec_from_file_location("rank_boundary_benchmark", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.fixture(scope="module")
def evidence_report(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    output = tmp_path_factory.mktemp("rank-boundary") / "results.json"
    markdown = output.with_name("README.md")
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
            "50",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    benchmark.validate_report(report)
    assert markdown.read_text(encoding="utf-8").startswith("# Roundoff-aware")
    return report


@pytest.mark.parametrize("case", benchmark.TARGETED_CASES, ids=lambda row: row["name"])
def test_targeted_boundary_is_conservative_on_both_paths(case: dict[str, object]) -> None:
    matrix = benchmark._rotated_two_by_two(case)
    assert rank_f64_robust(matrix) == 1
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix) == 1


def test_targeted_legacy_backends_flip_but_robust_paths_do_not() -> None:
    result = benchmark.run_targeted_boundary_cases()
    assert result["legacy_backend_flips"] == 2
    assert result["normal_mismatches"] == 0
    assert result["fallback_mismatches"] == 0
    assert result["normal_fallback_mismatches"] == 0


@pytest.mark.parametrize(
    "tol,expected",
    [(None, 2), (0.0, 2), (1e-16, 2), (1e-12, 1)],
)
def test_explicit_tolerance_remains_an_absolute_minimum(
    tol: float | None, expected: int
) -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])
    assert rank_f64_robust(matrix, tol=tol) == expected
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix, tol=tol) == expected


@pytest.mark.parametrize(
    "tol",
    [True, False, "1e-12", float("nan"), float("inf"), -1.0, np.array(1e-12), torch.tensor(1e-12)],
)
def test_invalid_tolerance_is_rejected_without_coercion(tol: object) -> None:
    with pytest.raises(ValueError, match="tol"):
        rank_f64_robust(np.eye(2), tol=tol)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([1.0, 2.0]),
        np.array([[1.0 + 1.0j]]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
    ],
)
def test_invalid_matrix_is_rejected(matrix: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rank_f64_robust(matrix)


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0)])
def test_empty_matrix_has_rank_zero(shape: tuple[int, int]) -> None:
    assert rank_f64_robust(np.empty(shape)) == 0


def test_zero_matrix_has_rank_zero_on_both_paths() -> None:
    matrix = np.zeros((5, 7))
    assert rank_f64_robust(matrix) == 0
    with benchmark._without_svdvals():
        assert rank_f64_robust(matrix) == 0


@pytest.mark.parametrize("family", list(benchmark.FAMILY_SEEDS))
def test_fixed_family_matches_independent_reference(family: str) -> None:
    rng = np.random.default_rng(benchmark.FAMILY_SEEDS[family])
    for index in range(25):
        matrix, tol, intended_rank = benchmark._generate_case(rng, family)
        reference = benchmark._reference_singular_values(matrix)
        reference_rank = benchmark._reference_rank(reference, matrix.shape, tol)
        assert rank_f64_robust(matrix, tol=tol) == reference_rank
        with benchmark._without_svdvals():
            assert rank_f64_robust(matrix, tol=tol) == reference_rank
        if intended_rank is not None:
            assert reference_rank <= intended_rank


def test_fallback_singular_values_meet_float64_roundoff_bound() -> None:
    rng = np.random.default_rng(991)
    for _ in range(30):
        rows, columns = (int(value) for value in rng.integers(2, 9, size=2))
        matrix = rng.normal(size=(rows, columns))
        reference = benchmark._reference_singular_values(matrix).astype(np.float64)
        candidate = _singular_values_f64_pure_torch(matrix).numpy()
        bound = max(rows, columns) * np.finfo(np.float64).eps * float(reference[0])
        assert float(np.max(np.abs(candidate - reference))) <= bound


def test_fallback_reports_no_sweep_cap_on_fixed_family() -> None:
    result = benchmark.run_family("random_full", 10, benchmark.FAMILY_SEEDS["random_full"])
    assert result["sweep_cap_hits"] == 0
    assert result["max_sweeps_used"] < benchmark.SWEEP_CAP


def test_rank_threshold_adds_one_roundoff_band() -> None:
    values = torch.tensor([1.0, 4.5e-16], dtype=torch.float64)
    threshold = _rank_threshold_f64(values, (2, 2), None)
    assert threshold == pytest.approx(4.0 * np.finfo(np.float64).eps, rel=0.0, abs=0.0)
    assert int((values > threshold).sum().item()) == 1


@pytest.mark.parametrize("tau", [1e200, -1e200, 1e300, -1e300])
def test_jacobi_tangent_is_finite_for_large_finite_tau(tau: float) -> None:
    tangent = _jacobi_rotation_tangent(tau)
    assert np.isfinite(tangent)
    assert tangent != 0.0
    assert np.sign(tangent) == np.sign(tau)


def test_normal_path_uses_svdvals(monkeypatch: pytest.MonkeyPatch) -> None:
    original = torch.linalg.svdvals
    calls = 0

    def observed(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svdvals", observed)
    assert rank_f64_robust(np.eye(3)) == 3
    assert calls == 1


def test_invalid_lapack_singular_values_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch.linalg, "svdvals", lambda *args, **kwargs: torch.tensor([np.nan, 1.0])
    )
    assert rank_f64_robust(np.eye(2)) == 2


def test_compatibility_rank_helper_remains_unchanged() -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])
    assert linalg_safe.rank_f64(matrix, tol=1e-12) == 1
    assert linalg_safe.rank_f64(matrix, tol=1e-16) == 2


def test_production_modules_import_without_lapack() -> None:
    modules = [
        "tensorlbm.solver3d",
        "tensorlbm.d3q27",
        "tensorlbm.cascaded_collision",
        "tensorlbm.cumulant",
        "tensorlbm.stability.von_neumann_full",
        "tensorlbm.verification.d3q27_spherical.collision.d3q27",
    ]
    code = """
import importlib, json, numpy as np, torch

def unavailable(*args, **kwargs):
    raise RuntimeError('LAPACK unavailable')

torch.linalg.svdvals = unavailable
torch.linalg.matrix_rank = unavailable
torch.linalg.inv = unavailable
np.linalg.inv = unavailable
np.linalg.matrix_rank = unavailable
modules = %r
for name in modules:
    importlib.import_module(name)
print(json.dumps({'imported': modules}))
""" % modules
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["imported"] == modules


def test_cli_check_accepts_evidence_file(
    evidence_report: dict[str, object], tmp_path: Path
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(evidence_report), encoding="utf-8")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(path)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["passed"] is True


@pytest.mark.parametrize(
    "mutate",
    [
        lambda report: report.__setitem__("schema", "wrong"),
        lambda report: report.__setitem__("task_key", "wrong"),
        lambda report: report["design"].__setitem__("rank_mismatch_limit", 1),
        lambda report: report["design"].__setitem__("total_cases", 1),
        lambda report: report["families"]["random_full"].__setitem__("count", 1),
        lambda report: report["families"]["random_full"].__setitem__("seed", 1),
        lambda report: report["summary"].__setitem__("normal_mismatches", 1),
        lambda report: report["summary"].__setitem__("passed", False),
        lambda report: report["summary"].__setitem__("max_absolute_error", 0.0),
        lambda report: report["summary"].__setitem__("targeted_legacy_backend_flips", 0),
        lambda report: report["sources"].__setitem__("production_module_sha256", "0" * 64),
        lambda report: report.__setitem__("runtime_seconds", float("nan")),
    ],
)
def test_report_validator_rejects_semantic_mutations(
    evidence_report: dict[str, object], mutate
) -> None:
    changed = copy.deepcopy(evidence_report)
    mutate(changed)
    with pytest.raises(ValueError):
        benchmark.validate_report(changed)


def test_markdown_numbers_are_injected_from_report(evidence_report: dict[str, object]) -> None:
    text = benchmark.build_markdown(evidence_report)
    summary = evidence_report["summary"]
    assert f"| total cases | {summary['total_cases']} |" in text
    assert f"| robust normal/reference mismatches | {summary['normal_mismatches']} |" in text
    assert "No figure is included" in text
