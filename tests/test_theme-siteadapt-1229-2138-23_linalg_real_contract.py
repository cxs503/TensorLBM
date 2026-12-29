"""Regression tests for the real-matrix contract of ``linalg_safe``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tensorlbm.linalg_safe import inverse_f64, rank_f64

ROOT = Path(__file__).resolve().parents[1]
BASELINE = (
    ROOT
    / "docs"
    / "theme-siteadapt-1229-2138-23"
    / "baseline.json"
)

COMPLEX_CASES = (
    ("complex128_rank_counterexample", np.array([[1j, 0.0], [0.0, 0.0]])),
    ("complex64_inverse_counterexample", np.array([[1j]], dtype=np.complex64)),
    ("python_complex_list", [[1j, 0.0], [0.0, 1.0]]),
    ("python_complex_tuple", ((1.0 + 2.0j, 0.0), (0.0, 1.0))),
    ("object_complex", np.array([[1j, 0.0], [0.0, 1.0]], dtype=object)),
    ("object_numpy_complex", np.array([[np.complex128(1j)]], dtype=object)),
    ("complex_zero_imaginary", np.array([[1.0 + 0.0j]])),
    ("complex_nan_imaginary", np.array([[complex(1.0, float("nan"))]])),
    ("complex_infinite_imaginary", np.array([[complex(1.0, float("inf"))]])),
    ("complex_scalar", np.array(1j)),
    ("complex_empty", np.empty((0, 2), dtype=np.complex128)),
    ("complex_non_square", np.array([[1j, 0.0, 0.0], [0.0, 1.0, 0.0]])),
)


@pytest.mark.parametrize("name,matrix", COMPLEX_CASES, ids=[case[0] for case in COMPLEX_CASES])
@pytest.mark.parametrize("helper", [rank_f64, inverse_f64], ids=["rank", "inverse"])
def test_complex_matrix_is_rejected_without_warning(name, matrix, helper) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="real"):
            helper(matrix)
    assert caught == [], f"{name}: unexpected warnings: {caught!r}"


def test_complex_rank_counterexample_has_nonzero_true_rank() -> None:
    matrix = np.array([[1j, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert int(np.linalg.matrix_rank(matrix)) == 1
    assert int(np.linalg.matrix_rank(matrix.real)) == 0


def test_complex_inverse_counterexample_has_nonzero_true_inverse() -> None:
    matrix = np.array([[1j]], dtype=np.complex128)
    assert np.allclose(np.linalg.inv(matrix), [[-1j]])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(matrix.real)


def test_valid_real_results_match_pre_fix_baseline() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    for expected in baseline["valid_cases"]:
        name = expected["name"]
        if name == "float64_dense":
            matrix = np.array(
                [[4.0, 1.0, 0.5], [0.5, 3.0, 1.0], [1.0, 0.5, 2.0]]
            )
        elif name == "float32_diagonal":
            matrix = np.diag(np.array([2.0, 3.0, 4.0], dtype=np.float32))
        elif name == "int64_identity":
            matrix = np.eye(3, dtype=np.int64)
        elif name == "bool_identity":
            matrix = np.eye(3, dtype=bool)
        else:  # pragma: no cover - committed evidence invariant
            raise AssertionError(f"unknown baseline case: {name}")
        assert int(rank_f64(matrix)) == expected["rank"]
        assert inverse_f64(matrix).tolist() == expected["inverse"]


def test_solver3d_imports_without_lapack_after_contract_hardening() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), environment.get("PYTHONPATH", "")])
    )
    code = """
import numpy as np
import torch

def unavailable(*args, **kwargs):
    raise RuntimeError("LAPACK unavailable")

torch.linalg.inv = unavailable
torch.linalg.matrix_rank = unavailable
np.linalg.inv = unavailable

import tensorlbm.solver3d as solver3d
assert len(solver3d._M_D3Q19_DATA) == 19
assert len(solver3d._M_D3Q19_INV_DATA) == 19
"""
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


def test_one_click_evidence_matches_baseline_and_passes(tmp_path: Path) -> None:
    output = tmp_path / "evidence.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "theme-siteadapt-1229-2138-23_linalg_real_contract.py"),
            "--output",
            str(output),
            "--baseline",
            str(BASELINE),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"] == {
        "invalid_cases": 12,
        "invalid_cases_rejected_with_value_error_and_no_warning": 12,
        "warning_count": 0,
        "valid_cases": 4,
        "valid_cases_bitwise_match_baseline": True,
        "passed": True,
    }
