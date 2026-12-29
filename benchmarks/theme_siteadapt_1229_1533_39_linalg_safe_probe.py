"""Reproduce the pure-torch LAPACK fallback metrics for small matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tensorlbm.linalg_safe import inverse_f64, rank_f64
from tensorlbm.solver3d import _M_D3Q19_DATA


def _relative_frobenius(actual: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))


def _inverse_without_lapack(matrix: np.ndarray) -> np.ndarray:
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        return inverse_f64(matrix)
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _rank_without_lapack(matrix: np.ndarray) -> int:
    original = torch.linalg.matrix_rank

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.matrix_rank = unavailable
    try:
        return rank_f64(matrix)
    finally:
        torch.linalg.matrix_rank = original


def build_metrics() -> dict[str, object]:
    matrix = np.asarray(_M_D3Q19_DATA, dtype=np.float64)
    reference = torch.linalg.inv(torch.tensor(matrix, dtype=torch.float64)).numpy()
    fallback = _inverse_without_lapack(matrix)
    relative_error = _relative_frobenius(fallback, reference)
    max_residual = float(np.abs(matrix @ fallback - np.eye(19)).max())

    random_errors: list[float] = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        random_matrix = rng.normal(size=(19, 19)) + 19.0 * np.eye(19)
        random_reference = torch.linalg.inv(
            torch.tensor(random_matrix, dtype=torch.float64)
        ).numpy()
        random_fallback = _inverse_without_lapack(random_matrix)
        random_errors.append(_relative_frobenius(random_fallback, random_reference))

    lapack_rank = int(
        torch.linalg.matrix_rank(torch.tensor(matrix, dtype=torch.float64))
    )
    fallback_rank = _rank_without_lapack(matrix)

    singular_rejected = False
    try:
        _inverse_without_lapack(np.ones((4, 4), dtype=np.float64))
    except RuntimeError:
        singular_rejected = True

    passed = (
        relative_error <= 1e-12
        and max_residual < 1e-10
        and max(random_errors) <= 1e-12
        and lapack_rank == fallback_rank == 19
        and singular_rejected
    )
    return {
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "d3q19_inverse_relative_frobenius_error": relative_error,
        "d3q19_inverse_max_residual": max_residual,
        "random_19x19_max_relative_frobenius_error": max(random_errors),
        "random_19x19_relative_errors": random_errors,
        "lapack_rank": lapack_rank,
        "fallback_rank": fallback_rank,
        "singular_matrix_rejected": singular_rejected,
        "thresholds": {
            "relative_frobenius_error_max": 1e-12,
            "max_residual": 1e-10,
        },
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metrics = build_metrics()
    payload = json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
