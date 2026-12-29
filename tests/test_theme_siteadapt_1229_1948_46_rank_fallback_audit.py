"""Tests for the independent no-LAPACK rank-fallback adversarial audit."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "benchmarks" / "theme_siteadapt_1229_1948_46_rank_fallback_audit.py"
FIXTURE_PATH = ROOT / "benchmarks" / "theme_siteadapt_1229_1948_46_candidate_fixture.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = _load_module("theme_siteadapt_1229_1948_46_rank_fallback_audit", AUDIT_PATH)
fixture = audit._load_fixture(FIXTURE_PATH)


@pytest.fixture(scope="module")
def micro_report() -> dict[str, object]:
    return audit.build_report(fixture, cases_per_family=5)


def test_fixture_digest_is_bound_to_candidate() -> None:
    digest = hashlib.sha256(FIXTURE_PATH.read_bytes()).hexdigest()
    assert digest == audit.FIXTURE_SHA256
    assert audit.CANDIDATE_COMMIT == "d71f5d542"


def test_orthonormal_basis_does_not_call_numpy_qr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("QR must not be used")

    monkeypatch.setattr(np.linalg, "qr", unavailable)
    basis = audit._orthonormal_basis(np.random.default_rng(7), 6)
    assert np.allclose(basis.T @ basis, np.eye(6), atol=1e-14, rtol=0.0)


@pytest.mark.parametrize("family", audit.FAMILY_NAMES)
def test_case_generation_is_deterministic(family: str) -> None:
    left = audit._generate_case(np.random.default_rng(123), family)[0]
    right = audit._generate_case(np.random.default_rng(123), family)[0]
    assert np.array_equal(left, right)
    assert np.all(np.isfinite(left))


def test_traced_candidate_rank_matches_direct_helper() -> None:
    matrix = np.diag([1.0, 1e-14, 0.0])
    direct = fixture._rank_f64_pure_torch(matrix, tol=1e-12)
    traced = audit._traced_candidate_rank(fixture, matrix, 1e-12)
    assert traced["rank"] == direct == 1
    assert np.asarray(traced["singular_values"]).shape == (3,)


def test_candidate_path_does_not_require_lapack_svd_or_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "svdvals", unavailable)
    monkeypatch.setattr(torch.linalg, "matrix_rank", unavailable)
    matrix = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    assert fixture._rank_f64_pure_torch(matrix) == 1


def test_exact_rank_deficient_family_reproduces_rank_mismatch() -> None:
    result = audit.run_family(fixture, "exact_rank_deficient", 5, 991)
    assert result["rank_mismatches"] >= 2
    first = result["mismatches"][0]
    assert first["reference_rank"] != first["candidate_rank"]
    assert first["tolerance"] == 1e-14
    assert np.all(np.isfinite(np.asarray(first["matrix"])))


def test_near_correlated_family_reproduces_singular_value_error() -> None:
    result = audit.run_family(fixture, "near_correlated", 5, 992)
    assert result["max_singular_relative_error_resolved"] > audit.SINGULAR_REL_TOL
    worst = result["worst_singular_error_case"]
    assert worst is not None
    reference = np.asarray(worst["reference_singular_values"])
    candidate = np.asarray(worst["candidate_singular_values"])
    floor = max(worst["shape"]) * np.finfo(np.float64).eps * reference[0]
    resolved = reference > max(floor, float(worst["tolerance"]))
    recomputed = float(
        np.max(np.abs(candidate[resolved] - reference[resolved]) / reference[resolved])
    )
    assert recomputed == pytest.approx(
        result["max_singular_relative_error_resolved"], rel=0.0, abs=0.0
    )


def test_targeted_default_tolerance_cases_mismatch_in_both_directions() -> None:
    result = audit.run_targeted_boundary_cases(fixture)
    assert result["count"] == 2
    assert result["rank_mismatches"] == 2
    first, second = result["rows"]
    assert (first["reference_rank"], first["candidate_rank"]) == (2, 1)
    assert (second["reference_rank"], second["candidate_rank"]) == (1, 2)
    assert first["default_threshold"] < first["reference_singular_values"][1]
    assert first["candidate_singular_values"][1] < first["default_threshold"]


def test_random_full_family_reproduces_sweep_cap_hits() -> None:
    result = audit.run_family(fixture, "random_full", 5, 20261229)
    assert result["sweep_cap_hits"] > 0
    first = result["first_sweep_cap_case"]
    assert first is not None
    assert first["hit_sweep_cap"] is True
    assert first["sweeps_used"] == audit.SWEEP_CAP


def test_default_tolerance_micro_families_have_no_rank_mismatch() -> None:
    for family in ("random_full", "non_square_scaled"):
        result = audit.run_family(fixture, family, 5, audit.FAMILY_SEEDS[family])
        assert result["rank_mismatches"] == 0


def test_singular_value_metrics_exclude_unresolved_values() -> None:
    reference = np.array([1.0, 1e-16, 0.0])
    candidate = np.array([1.0, 2e-16, 0.0])
    relative, absolute, resolved = audit._singular_value_metrics(
        reference, candidate, 1e-14, (3, 3)
    )
    assert relative == 0.0
    assert absolute == 1e-16
    assert resolved == 1


def test_report_validator_accepts_reproduced_micro_report(
    micro_report: dict[str, object],
) -> None:
    audit.validate_report(micro_report)
    assert micro_report["summary"]["disposition"] == "REQUEST_CHANGES"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda report: report.__setitem__("schema", "wrong"),
        lambda report: report["candidate"].__setitem__("source_sha256", "0" * 64),
        lambda report: report["design"].__setitem__("rank_mismatch_limit", 1),
        lambda report: report["design"].__setitem__("total_matrices", 19),
        lambda report: report["families"]["random_full"].__setitem__("count", 4),
        lambda report: report["summary"].__setitem__("rank_mismatches", 0),
        lambda report: report["summary"].__setitem__("passed", True),
        lambda report: report["summary"].__setitem__("disposition", "APPROVE"),
        lambda report: report["families"]["near_correlated"].__setitem__(
            "worst_singular_error_case", None
        ),
        lambda report: report["families"]["random_full"].__setitem__(
            "first_sweep_cap_case", None
        ),
        lambda report: report["targeted_boundary"]["rows"][0].__setitem__(
            "name", "changed"
        ),
        lambda report: report["targeted_boundary"].__setitem__("rank_mismatches", 0),
    ],
)
def test_report_validator_rejects_semantic_mutations(
    micro_report: dict[str, object], mutate
) -> None:
    changed = copy.deepcopy(micro_report)
    mutate(changed)
    with pytest.raises(ValueError):
        audit.validate_report(changed)


def test_report_validator_rejects_non_finite_error(
    micro_report: dict[str, object],
) -> None:
    changed = copy.deepcopy(micro_report)
    changed["families"]["random_full"][
        "max_singular_relative_error_resolved"
    ] = float("nan")
    with pytest.raises(ValueError):
        audit.validate_report(changed)


def test_run_family_rejects_invalid_requests() -> None:
    with pytest.raises(ValueError, match="unknown family"):
        audit.run_family(fixture, "not-a-family", 1, 1)
    with pytest.raises(ValueError, match="positive"):
        audit.run_family(fixture, "random_full", 0, 1)


def test_cli_writes_evidence_and_returns_changes_requested(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(AUDIT_PATH),
            "--output",
            str(output),
            "--cases-per-family",
            "5",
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
    audit.validate_report(report)
    assert report["summary"]["rank_mismatches"] >= 2


def test_cli_rejects_tampered_fixture(tmp_path: Path) -> None:
    tampered = tmp_path / "tampered_fixture.py"
    tampered.write_text(
        FIXTURE_PATH.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(AUDIT_PATH),
            "--fixture",
            str(tampered),
            "--output",
            str(tmp_path / "unused.json"),
            "--cases-per-family",
            "1",
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode != 0
    assert "SHA256 mismatch" in completed.stderr
