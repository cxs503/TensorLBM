"""Regression tests for extreme-scale no-LAPACK inverse rescaling."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm import linalg_safe
from tensorlbm.linalg_safe import inverse_f64

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme_siteadapt_1230_1003_05_inverse_scale.py"
RELATIVE_TOLERANCE = 1e-12
RESIDUAL_TOLERANCE = 1e-10


def _decimal_inverse(matrix: np.ndarray) -> np.ndarray:
    """Independent 80-digit equilibrated Gauss-Jordan reference."""
    n = matrix.shape[0]
    with localcontext() as context:
        context.prec = 80
        work = [
            [Decimal.from_float(float(matrix[i, j])) for j in range(n)]
            for i in range(n)
        ]
        row_scale = [max(abs(value) for value in row) or Decimal(1) for row in work]
        work = [[work[i][j] / row_scale[i] for j in range(n)] for i in range(n)]
        column_scale = [
            max(abs(work[i][j]) for i in range(n)) or Decimal(1)
            for j in range(n)
        ]
        work = [
            [work[i][j] / column_scale[j] for j in range(n)]
            for i in range(n)
        ]
        augmented = [
            work[i] + [Decimal(int(i == j)) for j in range(n)]
            for i in range(n)
        ]
        for column in range(n):
            pivot_row = max(
                range(column, n), key=lambda row: abs(augmented[row][column])
            )
            augmented[column], augmented[pivot_row] = (
                augmented[pivot_row],
                augmented[column],
            )
            pivot = augmented[column][column]
            if pivot == 0:
                raise RuntimeError("singular matrix")
            augmented[column] = [value / pivot for value in augmented[column]]
            for row in range(n):
                if row == column:
                    continue
                factor = augmented[row][column]
                if factor:
                    augmented[row] = [
                        augmented[row][j] - factor * augmented[column][j]
                        for j in range(2 * n)
                    ]
        return np.array(
            [
                [
                    float(
                        augmented[i][n + j]
                        / column_scale[i]
                        / row_scale[j]
                    )
                    for j in range(n)
                ]
                for i in range(n)
            ],
            dtype=np.float64,
        )


def _extreme_case(index: int) -> np.ndarray:
    """Build a finite matrix whose old two-step rescaling overflows."""
    n = 2 + index % 5
    delta = 2.0 ** -[10, 12, 14, 16][(index // 5) % 4]
    balanced = np.ones((n, n), dtype=np.float64)
    balanced.flat[:: n + 1] += delta
    row_exponent = 1023 - index % 3
    column_exponent = -1022 + index % 3
    row_scale = np.array(
        [2.0 ** (row_exponent - row % 2) for row in range(n)],
        dtype=np.float64,
    )
    column_scale = np.ones(n, dtype=np.float64)
    column_scale[1:] = 2.0**column_exponent
    return balanced * row_scale[:, None] * column_scale[None, :]


def _disable_lapack(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("LAPACK unavailable")

    monkeypatch.setattr(torch.linalg, "inv", unavailable)
    monkeypatch.setattr(np.linalg, "inv", unavailable)


def _relative_frobenius(actual: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


@pytest.mark.parametrize("index", [0, 1, 2])
def test_extreme_counterexample_uses_pure_torch_fallback(
    monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    matrix = _extreme_case(index)
    reference = _decimal_inverse(matrix)
    _disable_lapack(monkeypatch)

    actual = inverse_f64(matrix)

    assert np.all(np.isfinite(actual))
    assert _relative_frobenius(actual, reference) <= RELATIVE_TOLERANCE
    assert linalg_safe._residual(matrix, actual) < RESIDUAL_TOLERANCE


def test_fixed_extreme_scale_family(monkeypatch: pytest.MonkeyPatch) -> None:
    _disable_lapack(monkeypatch)
    for index in range(100):
        matrix = _extreme_case(index)
        reference = _decimal_inverse(matrix)
        actual = inverse_f64(matrix)
        assert np.all(np.isfinite(actual)), index
        assert _relative_frobenius(actual, reference) <= RELATIVE_TOLERANCE, index
        assert linalg_safe._residual(matrix, actual) < RESIDUAL_TOLERANCE, index


def test_legacy_two_step_rescaling_overflows_on_counterexamples() -> None:
    for index in range(3):
        matrix = _extreme_case(index)
        row_scale, column_scale = linalg_safe._equilibration_scales(matrix)
        balanced = matrix / row_scale[:, None] / column_scale[None, :]
        balanced_inverse = np.linalg.inv(balanced)
        with np.errstate(over="ignore", invalid="ignore"):
            legacy = balanced_inverse / column_scale[:, None] / row_scale[None, :]
        assert not np.all(np.isfinite(legacy)), index


def test_rescale_divide_matches_extended_precision_reference() -> None:
    matrix = np.array([[1e300, -2e299], [3e299, 4e300]], dtype=np.float64)
    column_scale = np.array([1e-300, 2e-300], dtype=np.float64)
    row_scale = np.array([1e300, 2e300], dtype=np.float64)
    expected = (
        matrix.astype(np.longdouble)
        / column_scale.astype(np.longdouble)[:, None]
        / row_scale.astype(np.longdouble)[None, :]
    )
    actual = linalg_safe._rescale_matrix(
        matrix, column_scale, row_scale, divide=True
    )
    np.testing.assert_allclose(
        actual, expected.astype(np.float64), rtol=2e-15, atol=0.0
    )


def test_rescale_multiply_matches_extended_precision_reference() -> None:
    matrix = np.array([[1e300, -2e299], [3e299, 4e300]], dtype=np.float64)
    column_scale = np.array([1e300, 2e300], dtype=np.float64)
    row_scale = np.array([1e-300, 2e-300], dtype=np.float64)
    expected = (
        matrix.astype(np.longdouble)
        * column_scale.astype(np.longdouble)[:, None]
        * row_scale.astype(np.longdouble)[None, :]
    )
    actual = linalg_safe._rescale_matrix(
        matrix, column_scale, row_scale, divide=False
    )
    np.testing.assert_allclose(
        actual, expected.astype(np.float64), rtol=2e-15, atol=0.0
    )


def test_rescale_divide_avoids_intermediate_overflow() -> None:
    matrix = np.array([[1e300]], dtype=np.float64)
    actual = linalg_safe._rescale_matrix(
        matrix,
        np.array([1e-300]),
        np.array([1e300]),
        divide=True,
    )
    assert actual[0, 0] == pytest.approx(1e300, rel=1e-15)


def test_rescale_multiply_avoids_intermediate_overflow() -> None:
    matrix = np.array([[1e300]], dtype=np.float64)
    actual = linalg_safe._rescale_matrix(
        matrix,
        np.array([1e300]),
        np.array([1e-300]),
        divide=False,
    )
    assert actual[0, 0] == pytest.approx(1e300, rel=1e-15)


def test_public_inverse_rejects_unrepresentable_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_lapack(monkeypatch)
    with pytest.raises(RuntimeError):
        inverse_f64(np.array([[1e-309]], dtype=np.float64))


def test_cli_writes_valid_json_and_check_passes(tmp_path: Path) -> None:
    output = tmp_path / "inverse-scale.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output), "--check"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"]["passed"] is True
    assert report["summary"]["fixed_counterexamples_accepted"] == 3
    assert report["summary"]["family_accepted"] == 100


def test_report_validator_rejects_tampered_metric(tmp_path: Path) -> None:
    output = tmp_path / "inverse-scale.json"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    report["family"]["accepted"] = 99
    output.write_text(json.dumps(report), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(output)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 1
