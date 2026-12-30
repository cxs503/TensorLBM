#!/usr/bin/env python3
"""Reproduce the no-LAPACK conservative mixed-precision GEMM regression."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from tensorlbm import gemm_collision

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_collision.py"
LATTICES = [("D2Q9", 9, 2), ("D3Q19", 19, 3), ("D3Q27", 27, 3)]
MATRIX_RTOL = 1e-12
OUTPUT_ATOL = 1e-6
CONSERVATION_ATOL = 5e-7
STEPS = 100
SEED = 1729


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def without_lapack():
    """Fault-inject unavailable inverse entry points; keep real fallback arithmetic."""
    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args, **kwargs):
        raise RuntimeError("LAPACK disabled by regression probe")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _reference_matrix(lattice: str) -> torch.Tensor:
    p, a = gemm_collision._matrices(lattice, "cpu", torch.float64)
    weighted_transpose = a[:, 0, None] * p.T
    return weighted_transpose @ torch.linalg.inv(p @ weighted_transpose)


def _population(lattice: str, q: int, dimension: int) -> torch.Tensor:
    _, a = gemm_collision._matrices(lattice, "cpu", torch.float32)
    generator = torch.Generator().manual_seed(SEED + q)
    shape = (q,) + (4,) * dimension
    return a[:, 0].reshape((q,) + (1,) * dimension) * (
        1 + 0.02 * torch.rand(shape, generator=generator)
    )


def _scaled_drift(actual: torch.Tensor, reference: torch.Tensor, scale: float) -> float:
    return float((actual - reference).abs().max() / scale)


def _measure(lattice: str, q: int, dimension: int) -> dict:
    reference_matrix = _reference_matrix(lattice)
    f = _population(lattice, q, dimension)
    original = f.clone()
    control = gemm_collision.collide_bgk_gemm_mixed_conservative(f, 0.8, lattice=lattice)

    gemm_collision._conservation_matrices.cache_clear()
    with without_lapack():
        _, fallback_matrix = gemm_collision._conservation_matrices(
            lattice, "cpu", torch.float64
        )
        fallback = gemm_collision.collide_bgk_gemm_mixed_conservative(
            f, 0.8, lattice=lattice
        )

    matrix_relative = float(
        (fallback_matrix - reference_matrix).norm() / reference_matrix.norm()
    )
    output_max_abs = float((fallback - control).abs().max())
    output_relative = output_max_abs / float(control.abs().max())
    input_unchanged = bool(torch.equal(original, f))

    gemm_collision._conservation_matrices.cache_clear()
    p, _ = gemm_collision._matrices(lattice, "cpu", torch.float32)
    initial = p @ f.reshape(q, -1)
    scale = float(initial.abs().max())
    max_step_drift = 0.0
    with without_lapack():
        for _ in range(STEPS):
            before = p @ f.reshape(q, -1)
            f = gemm_collision.collide_bgk_gemm_mixed_conservative(f, 0.8, lattice=lattice)
            after = p @ f.reshape(q, -1)
            max_step_drift = max(max_step_drift, _scaled_drift(after, before, scale))
    final_drift = _scaled_drift(p @ f.reshape(q, -1), initial, scale)

    return {
        "lattice": lattice,
        "q": q,
        "dimension": dimension,
        "matrix_relative_frobenius_error": matrix_relative,
        "matrix_max_abs_error": float((fallback_matrix - reference_matrix).abs().max()),
        "collision_output_max_abs_error": output_max_abs,
        "collision_output_relative_error": output_relative,
        "input_unchanged": input_unchanged,
        "finite": bool(torch.isfinite(f).all()),
        "conservation_steps": STEPS,
        "max_step_scaled_moment_drift": max_step_drift,
        "final_scaled_moment_drift": final_drift,
    }


def run_evidence() -> dict:
    torch.set_num_threads(1)
    rows = [_measure(lattice, q, dimension) for lattice, q, dimension in LATTICES]
    thresholds = {
        "matrix_relative_frobenius_error": MATRIX_RTOL,
        "collision_output_max_abs_error": OUTPUT_ATOL,
        "max_step_scaled_moment_drift": CONSERVATION_ATOL,
        "final_scaled_moment_drift": CONSERVATION_ATOL,
    }
    case_passes = [
        row["matrix_relative_frobenius_error"] <= MATRIX_RTOL
        and row["collision_output_max_abs_error"] <= OUTPUT_ATOL
        and row["max_step_scaled_moment_drift"] <= CONSERVATION_ATOL
        and row["final_scaled_moment_drift"] <= CONSERVATION_ATOL
        and row["input_unchanged"]
        and row["finite"]
        for row in rows
    ]
    passed = sum(case_passes)
    return {
        "schema_version": 1,
        "probe": "runtime no-LAPACK conservative mixed-precision GEMM",
        "source_sha256": _sha256(SOURCE),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "seed": SEED,
        },
        "reference": {
            "kind": "numerical compatibility control",
            "description": "same implementation with LAPACK available; not a physical benchmark",
            "lapack_entry_points_blocked": ["torch.linalg.inv", "numpy.linalg.inv"],
        },
        "thresholds": thresholds,
        "rows": rows,
        "summary": {"cases": len(rows), "passed": passed, "failed": len(rows) - passed},
    }


def validate(result: dict) -> None:
    if result["summary"] != {"cases": 3, "passed": 3, "failed": 0}:
        raise RuntimeError(f"evidence summary failed: {result['summary']}")
    for row in result["rows"]:
        if row["matrix_relative_frobenius_error"] > MATRIX_RTOL:
            raise RuntimeError(f"matrix tolerance failed: {row['lattice']}")
        if row["collision_output_max_abs_error"] > OUTPUT_ATOL:
            raise RuntimeError(f"output tolerance failed: {row['lattice']}")
        if row["max_step_scaled_moment_drift"] > CONSERVATION_ATOL:
            raise RuntimeError(f"step conservation failed: {row['lattice']}")
        if row["final_scaled_moment_drift"] > CONSERVATION_ATOL:
            raise RuntimeError(f"final conservation failed: {row['lattice']}")
        if not row["input_unchanged"] or not row["finite"]:
            raise RuntimeError(f"state invariant failed: {row['lattice']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()

    fresh = run_evidence()
    validate(fresh)
    if args.check is not None:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        validate(saved)
        for key in ("source_sha256", "thresholds", "rows", "summary"):
            if saved[key] != fresh[key]:
                raise RuntimeError(f"saved evidence mismatch in {key}")
        print(
            "CHECK PASS: "
            f"{fresh['summary']['passed']}/{fresh['summary']['cases']} cases; "
            f"max matrix relative error={max(row['matrix_relative_frobenius_error'] for row in fresh['rows']):.3e}; "
            f"max output abs error={max(row['collision_output_max_abs_error'] for row in fresh['rows']):.3e}; "
            f"max final drift={max(row['final_scaled_moment_drift'] for row in fresh['rows']):.3e}"
        )
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fresh, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"WROTE {args.out}: {fresh['summary']['passed']}/{fresh['summary']['cases']} cases; "
        f"max matrix relative error={max(row['matrix_relative_frobenius_error'] for row in fresh['rows']):.3e}; "
        f"max output abs error={max(row['collision_output_max_abs_error'] for row in fresh['rows']):.3e}; "
        f"max final drift={max(row['final_scaled_moment_drift'] for row in fresh['rows']):.3e}"
    )


if __name__ == "__main__":
    main()
