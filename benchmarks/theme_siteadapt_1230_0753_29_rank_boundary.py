"""Reproduce and remediate no-LAPACK rank decisions at roundoff boundaries.

The reference singular values are computed by an independent ``np.longdouble``
one-sided Jacobi implementation.  Rank policy is evaluated in float64 roundoff
units because the input matrices and production tensors are float64.  The script
compares the compatibility rank helper, the previous pure-torch fallback, and
the new conservative production policy on identical fixed-seed cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm import linalg_safe  # noqa: E402
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (  # noqa: E402
    _singular_values_f64_pure_torch as _production_fallback_svd,
)
from tensorlbm.theme_siteadapt_1230_0753_29_rank import (  # noqa: E402
    rank_f64_robust,
)

SCHEMA = "tensorlbm.siteadapt.rank-boundary/v1"
TASK_KEY = "theme-siteadapt-1230-0753-29"
DEFAULT_CASES_PER_FAMILY = 500
DEFAULT_SEED = 20261230
FAMILY_SEEDS = {
    "random_full": 101,
    "exact_rank_deficient": 202,
    "near_correlated": 303,
    "non_square_scaled": 404,
}
FAMILY_TOLERANCES = {
    "random_full": None,
    "exact_rank_deficient": 1e-14,
    "near_correlated": 1e-16,
    "non_square_scaled": None,
}
RANK_MISMATCH_LIMIT = 0
SINGULAR_REL_TOL = 1e-12
WELL_CONDITIONED_RATIO = 1e3
SWEEP_CAP = 50
TARGETED_CASES = (
    {
        "name": "reference_counts_boundary_singular_value",
        "left_angle": 0.1,
        "right_angle": 0.7,
        "smallest_singular_value": 4.5e-16,
    },
    {
        "name": "candidate_counts_boundary_singular_value",
        "left_angle": 0.3,
        "right_angle": 0.3,
        "smallest_singular_value": 4.5e-16,
    },
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _orthonormal_basis(rng: np.random.Generator, size: int) -> np.ndarray:
    basis = np.empty((size, size), dtype=np.float64)
    for column in range(size):
        vector = rng.normal(size=size)
        for _ in range(2):
            for previous in range(column):
                vector -= np.dot(basis[:, previous], vector) * basis[:, previous]
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm == 0.0:
            raise RuntimeError("orthonormal basis generation failed")
        basis[:, column] = vector / norm
    return basis


def _generate_case(
    rng: np.random.Generator, family: str
) -> tuple[np.ndarray, float | None, int | None]:
    rows, columns = (int(value) for value in rng.integers(2, 9, size=2))
    max_rank = min(rows, columns)
    if family == "random_full":
        return rng.normal(size=(rows, columns)), None, max_rank
    if family == "exact_rank_deficient":
        rank = int(rng.integers(1, max_rank))
        matrix = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, columns))
        matrix *= 10.0 ** rng.uniform(-8.0, 8.0, size=(rows, 1))
        matrix *= 10.0 ** rng.uniform(-8.0, 8.0, size=(1, columns))
        return matrix, FAMILY_TOLERANCES[family], rank
    if family == "near_correlated":
        left = _orthonormal_basis(rng, rows)[:, :max_rank]
        right = _orthonormal_basis(rng, columns)[:, :max_rank]
        smallest = 10.0 ** rng.uniform(-18.0, -10.0)
        singular_values = np.geomspace(1.0, smallest, max_rank)
        matrix = (left * singular_values) @ right.T
        return matrix, FAMILY_TOLERANCES[family], None
    if family == "non_square_scaled":
        rank = int(rng.integers(0, max_rank + 1))
        if rank == 0:
            matrix = np.zeros((rows, columns), dtype=np.float64)
        else:
            matrix = rng.normal(size=(rows, rank)) @ rng.normal(size=(rank, columns))
        matrix *= 10.0 ** rng.uniform(-12.0, 12.0, size=(rows, 1))
        matrix *= 10.0 ** rng.uniform(-12.0, 12.0, size=(1, columns))
        return matrix, FAMILY_TOLERANCES[family], rank
    raise ValueError(f"unknown family: {family}")


def _reference_singular_values(matrix: np.ndarray) -> np.ndarray:
    """Compute singular values with independent extended-precision Jacobi."""
    work = np.array(matrix, dtype=np.longdouble, copy=True)
    rows, columns = work.shape
    if rows == 0 or columns == 0:
        return np.empty(0, dtype=np.longdouble)
    scale = np.max(np.abs(work))
    if scale == 0:
        return np.zeros(min(rows, columns), dtype=np.longdouble)
    work /= scale
    eps = np.finfo(np.longdouble).eps
    active = np.flatnonzero(np.sqrt(np.sum(work * work, axis=0)) > 0).tolist()
    for _ in range(100):
        rotations = 0
        for index, left in enumerate(active[:-1]):
            for right in active[index + 1 :]:
                left_column = work[:, left]
                right_column = work[:, right]
                alpha = np.dot(left_column, left_column)
                beta = np.dot(right_column, right_column)
                gamma = np.dot(left_column, right_column)
                if alpha == 0 or beta == 0 or gamma == 0:
                    continue
                denominator = np.sqrt(alpha) * np.sqrt(beta)
                if denominator == 0 or abs(gamma) <= eps * denominator:
                    continue
                tau = (beta - alpha) / (2 * gamma)
                tangent = np.copysign(1, tau) / (abs(tau) + np.hypot(1, tau))
                cosine = 1 / np.sqrt(1 + tangent * tangent)
                sine = cosine * tangent
                new_left = cosine * left_column - sine * right_column
                new_right = sine * left_column + cosine * right_column
                work[:, left] = new_left
                work[:, right] = new_right
                rotations += 1
        if rotations == 0:
            break
    values = np.sqrt(np.sum(work * work, axis=0)) * scale
    return np.sort(values)[::-1][: min(rows, columns)]


def _reference_threshold(
    values: np.ndarray, shape: tuple[int, int], tol: float | None
) -> float:
    if values.size == 0:
        return 0.0
    sigma_max = float(values[0])
    roundoff_band = max(shape) * np.finfo(np.float64).eps * sigma_max
    requested = 0.0 if tol is None else float(tol)
    return max(requested, roundoff_band) + roundoff_band


def _reference_rank(
    values: np.ndarray, shape: tuple[int, int], tol: float | None
) -> int:
    return int(np.count_nonzero(values > _reference_threshold(values, shape, tol)))


def _legacy_torch_rank(matrix: np.ndarray, tol: float | None) -> int:
    tensor = torch.tensor(matrix, dtype=torch.float64)
    if tol is None:
        return int(torch.linalg.matrix_rank(tensor).item())
    return int(torch.linalg.matrix_rank(tensor, tol=tol).item())


def _rotated_two_by_two(case: dict[str, Any]) -> np.ndarray:
    left_angle = float(case["left_angle"])
    right_angle = float(case["right_angle"])
    left = np.array(
        [
            [math.cos(left_angle), -math.sin(left_angle)],
            [math.sin(left_angle), math.cos(left_angle)],
        ],
        dtype=np.float64,
    )
    right = np.array(
        [
            [math.cos(right_angle), -math.sin(right_angle)],
            [math.sin(right_angle), math.cos(right_angle)],
        ],
        dtype=np.float64,
    )
    return left @ np.diag([1.0, float(case["smallest_singular_value"])]) @ right.T


@contextmanager
def _without_svdvals() -> Iterator[None]:
    original = torch.linalg.svdvals

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.svdvals = unavailable
    try:
        yield
    finally:
        torch.linalg.svdvals = original


def _traced_fallback(matrix: np.ndarray, tol: float | None) -> dict[str, Any]:
    singular_code = _production_fallback_svd.__code__
    observed: dict[str, Any] = {}

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code is singular_code and event == "return":
            observed["values"] = arg.detach().cpu().numpy().copy()
            observed["sweep_index"] = frame.f_locals.get("_")
            observed["rotations"] = frame.f_locals.get("rotations")
        return tracer

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        with _without_svdvals():
            rank = rank_f64_robust(matrix, tol=tol)
    finally:
        sys.settrace(previous)
    if "values" not in observed:
        raise RuntimeError("fallback trace did not capture singular values")
    sweep_index = observed.get("sweep_index")
    rotations = int(observed.get("rotations") or 0)
    observed["rank"] = rank
    observed["sweeps_used"] = 0 if sweep_index is None else int(sweep_index) + 1
    observed["hit_sweep_cap"] = bool(
        sweep_index is not None and int(sweep_index) == SWEEP_CAP - 1 and rotations > 0
    )
    return observed


def _singular_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    shape: tuple[int, int],
    tol: float | None,
) -> dict[str, Any]:
    roundoff_band = (
        max(shape) * np.finfo(np.float64).eps * float(reference[0])
        if reference.size
        else 0.0
    )
    absolute_error = float(np.max(np.abs(candidate - reference))) if reference.size else 0.0
    resolved_floor = max(roundoff_band, float(tol or 0.0))
    well_conditioned = (reference > resolved_floor) & (
        reference >= float(reference[0]) / WELL_CONDITIONED_RATIO
    )
    if np.any(well_conditioned):
        relative_error = float(
            np.max(
                np.abs(candidate[well_conditioned] - reference[well_conditioned])
                / reference[well_conditioned]
            )
        )
    else:
        relative_error = 0.0
    return {
        "roundoff_bound": roundoff_band,
        "max_absolute_error": absolute_error,
        "absolute_within_bound": bool(absolute_error <= roundoff_band),
        "well_conditioned_count": int(np.count_nonzero(well_conditioned)),
        "max_relative_error_well_conditioned": relative_error,
        "relative_within_tolerance": bool(relative_error <= SINGULAR_REL_TOL),
    }


def _observe_case(
    family: str, index: int, matrix: np.ndarray, tol: float | None, intended_rank: int | None
) -> dict[str, Any]:
    reference = _reference_singular_values(matrix)
    reference_rank = _reference_rank(reference, matrix.shape, tol)
    normal_values = torch.linalg.svdvals(torch.tensor(matrix, dtype=torch.float64)).numpy()
    normal_rank = rank_f64_robust(matrix, tol=tol)
    fallback = _traced_fallback(matrix, tol)
    fallback_values = np.asarray(fallback["values"], dtype=np.float64)
    legacy_lapack_rank = _legacy_torch_rank(matrix, tol)
    legacy_fallback_rank = linalg_safe._rank_f64_pure_torch(matrix, tol=tol)
    compatibility_helper_rank = linalg_safe.rank_f64(matrix, tol=tol)
    metrics = _singular_metrics(reference, normal_values, matrix.shape, tol)
    fallback_metrics = _singular_metrics(reference, fallback_values, matrix.shape, tol)
    return {
        "family": family,
        "index": index,
        "shape": list(matrix.shape),
        "tolerance": tol,
        "intended_rank": intended_rank,
        "reference_rank": reference_rank,
        "normal_rank": normal_rank,
        "fallback_rank": int(fallback["rank"]),
        "legacy_lapack_rank": legacy_lapack_rank,
        "legacy_fallback_rank": legacy_fallback_rank,
        "compatibility_helper_rank": compatibility_helper_rank,
        "normal_matches_reference": normal_rank == reference_rank,
        "fallback_matches_reference": int(fallback["rank"]) == reference_rank,
        "normal_fallback_agree": normal_rank == int(fallback["rank"]),
        "legacy_lapack_matches_reference": legacy_lapack_rank == reference_rank,
        "legacy_fallback_matches_reference": legacy_fallback_rank == reference_rank,
        "sweeps_used": int(fallback["sweeps_used"]),
        "hit_sweep_cap": bool(fallback["hit_sweep_cap"]),
        "normal_metrics": metrics,
        "fallback_metrics": fallback_metrics,
        "reference_singular_values": np.asarray(reference, dtype=np.float64).tolist(),
        "normal_singular_values": normal_values.tolist(),
        "fallback_singular_values": fallback_values.tolist(),
    }


def run_family(family: str, count: int, seed: int) -> dict[str, Any]:
    if family not in FAMILY_SEEDS:
        raise ValueError(f"unknown family: {family}")
    if count < 1:
        raise ValueError("case count must be positive")
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for index in range(count):
        matrix, tol, intended_rank = _generate_case(rng, family)
        records.append(_observe_case(family, index, matrix, tol, intended_rank))
    normal_mismatches = [row for row in records if not row["normal_matches_reference"]]
    fallback_mismatches = [row for row in records if not row["fallback_matches_reference"]]
    legacy_lapack_mismatches = [
        row for row in records if not row["legacy_lapack_matches_reference"]
    ]
    legacy_fallback_mismatches = [
        row for row in records if not row["legacy_fallback_matches_reference"]
    ]
    path_mismatches = [row for row in records if not row["normal_fallback_agree"]]
    worst_absolute = max(
        records, key=lambda row: float(row["normal_metrics"]["max_absolute_error"])
    )
    worst_relative = max(
        records,
        key=lambda row: float(
            row["normal_metrics"]["max_relative_error_well_conditioned"]
        ),
    )
    return {
        "count": count,
        "seed": seed,
        "tolerance": FAMILY_TOLERANCES[family],
        "normal_mismatches": len(normal_mismatches),
        "fallback_mismatches": len(fallback_mismatches),
        "normal_fallback_mismatches": len(path_mismatches),
        "legacy_lapack_mismatches": len(legacy_lapack_mismatches),
        "legacy_fallback_mismatches": len(legacy_fallback_mismatches),
        "sweep_cap_hits": sum(bool(row["hit_sweep_cap"]) for row in records),
        "max_sweeps_used": max(int(row["sweeps_used"]) for row in records),
        "max_absolute_error": max(
            max(
                float(row["normal_metrics"]["max_absolute_error"]),
                float(row["fallback_metrics"]["max_absolute_error"]),
            )
            for row in records
        ),
        "max_roundoff_bound": max(
            float(row["normal_metrics"]["roundoff_bound"]) for row in records
        ),
        "all_absolute_within_bound": all(
            bool(row["normal_metrics"]["absolute_within_bound"])
            and bool(row["fallback_metrics"]["absolute_within_bound"])
            for row in records
        ),
        "max_relative_error_well_conditioned": max(
            float(row["fallback_metrics"]["max_relative_error_well_conditioned"])
            for row in records
        ),
        "all_relative_within_tolerance": all(
            bool(row["normal_metrics"]["relative_within_tolerance"])
            and bool(row["fallback_metrics"]["relative_within_tolerance"])
            for row in records
        ),
        "first_normal_mismatch": normal_mismatches[0] if normal_mismatches else None,
        "first_legacy_lapack_mismatch": (
            legacy_lapack_mismatches[0] if legacy_lapack_mismatches else None
        ),
        "worst_absolute_case": worst_absolute,
        "worst_relative_case": worst_relative,
    }


def run_targeted_boundary_cases() -> dict[str, Any]:
    rows = []
    for index, case in enumerate(TARGETED_CASES):
        matrix = _rotated_two_by_two(case)
        row = _observe_case("targeted_boundary", index, matrix, None, 1)
        row["name"] = case["name"]
        row["left_angle"] = case["left_angle"]
        row["right_angle"] = case["right_angle"]
        row["smallest_singular_value"] = case["smallest_singular_value"]
        row["legacy_backend_flip"] = (
            row["legacy_lapack_rank"] != row["legacy_fallback_rank"]
        )
        rows.append(row)
    return {
        "count": len(rows),
        "normal_mismatches": sum(not row["normal_matches_reference"] for row in rows),
        "fallback_mismatches": sum(not row["fallback_matches_reference"] for row in rows),
        "normal_fallback_mismatches": sum(not row["normal_fallback_agree"] for row in rows),
        "legacy_lapack_mismatches": sum(
            not row["legacy_lapack_matches_reference"] for row in rows
        ),
        "legacy_fallback_mismatches": sum(
            not row["legacy_fallback_matches_reference"] for row in rows
        ),
        "legacy_backend_flips": sum(bool(row["legacy_backend_flip"]) for row in rows),
        "rows": rows,
    }


def build_report(cases_per_family: int = DEFAULT_CASES_PER_FAMILY) -> dict[str, Any]:
    if cases_per_family < 1:
        raise ValueError("cases_per_family must be positive")
    started = time.perf_counter()
    families = {
        family: run_family(family, cases_per_family, seed)
        for family, seed in FAMILY_SEEDS.items()
    }
    targeted = run_targeted_boundary_cases()
    total = cases_per_family * len(FAMILY_SEEDS) + targeted["count"]
    normal_mismatches = sum(row["normal_mismatches"] for row in families.values()) + targeted[
        "normal_mismatches"
    ]
    fallback_mismatches = sum(
        row["fallback_mismatches"] for row in families.values()
    ) + targeted["fallback_mismatches"]
    path_mismatches = sum(
        row["normal_fallback_mismatches"] for row in families.values()
    ) + targeted["normal_fallback_mismatches"]
    legacy_lapack_mismatches = sum(
        row["legacy_lapack_mismatches"] for row in families.values()
    ) + targeted["legacy_lapack_mismatches"]
    legacy_fallback_mismatches = sum(
        row["legacy_fallback_mismatches"] for row in families.values()
    ) + targeted["legacy_fallback_mismatches"]
    sweep_cap_hits = sum(row["sweep_cap_hits"] for row in families.values())
    max_absolute_error = max(
        [float(row["max_absolute_error"]) for row in families.values()]
        + [
            max(
                float(row["normal_metrics"]["max_absolute_error"]),
                float(row["fallback_metrics"]["max_absolute_error"]),
            )
            for row in targeted["rows"]
        ]
    )
    max_relative_error = max(
        [float(row["max_relative_error_well_conditioned"]) for row in families.values()]
        + [
            float(row["fallback_metrics"]["max_relative_error_well_conditioned"])
            for row in targeted["rows"]
        ]
    )
    absolute_passed = all(
        bool(row["all_absolute_within_bound"]) for row in families.values()
    ) and all(
        bool(row["normal_metrics"]["absolute_within_bound"])
        and bool(row["fallback_metrics"]["absolute_within_bound"])
        for row in targeted["rows"]
    )
    relative_passed = all(
        bool(row["all_relative_within_tolerance"]) for row in families.values()
    ) and all(
        bool(row["normal_metrics"]["relative_within_tolerance"])
        and bool(row["fallback_metrics"]["relative_within_tolerance"])
        for row in targeted["rows"]
    )
    rank_passed = normal_mismatches == RANK_MISMATCH_LIMIT and fallback_mismatches == 0
    paths_passed = path_mismatches == 0
    legacy_reproduced = legacy_lapack_mismatches >= 30 or legacy_fallback_mismatches >= 30
    extended_precision_reference = int(np.finfo(np.longdouble).nmant) > 53
    passed = bool(
        rank_passed
        and extended_precision_reference
        and paths_passed
        and absolute_passed
        and relative_passed
        and sweep_cap_hits == 0
        and legacy_reproduced
        and targeted["legacy_backend_flips"] == targeted["count"]
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
            "longdouble_nmant": int(np.finfo(np.longdouble).nmant),
            "longdouble_eps": float(np.finfo(np.longdouble).eps),
        },
        "design": {
            "cases_per_family": cases_per_family,
            "total_cases": total,
            "family_seeds": FAMILY_SEEDS,
            "dimension_range": [2, 8],
            "rank_mismatch_limit": RANK_MISMATCH_LIMIT,
            "singular_relative_error_limit": SINGULAR_REL_TOL,
            "well_conditioned_ratio": WELL_CONDITIONED_RATIO,
            "well_conditioned_rationale": "values >= sigma_max/1000; eps * condition_number <= 2.3e-13",
            "sweep_cap": SWEEP_CAP,
            "reference": "independent np.longdouble one-sided Jacobi; float64 roundoff policy",
        },
        "sources": {
            "production_module_sha256": _sha256(
                SRC / "tensorlbm" / "theme_siteadapt_1230_0753_29_rank.py"
            ),
            "compatibility_module_sha256": _sha256(SRC / "tensorlbm" / "linalg_safe.py"),
            "script_sha256": _sha256(Path(__file__)),
        },
        "families": families,
        "targeted_boundary": targeted,
        "summary": {
            "total_cases": total,
            "normal_mismatches": normal_mismatches,
            "fallback_mismatches": fallback_mismatches,
            "normal_fallback_mismatches": path_mismatches,
            "legacy_lapack_mismatches": legacy_lapack_mismatches,
            "legacy_fallback_mismatches": legacy_fallback_mismatches,
            "legacy_reproduced": legacy_reproduced,
            "extended_precision_reference": extended_precision_reference,
            "sweep_cap_hits": sweep_cap_hits,
            "max_absolute_error": max_absolute_error,
            "absolute_error_passed": absolute_passed,
            "max_relative_error_well_conditioned": max_relative_error,
            "relative_error_passed": relative_passed,
            "targeted_legacy_backend_flips": targeted["legacy_backend_flips"],
            "passed": passed,
        },
        "runtime_seconds": time.perf_counter() - started,
    }


def validate_report(report: dict[str, Any]) -> None:
    if report.get("schema") != SCHEMA or report.get("task_key") != TASK_KEY:
        raise ValueError("unexpected schema or task key")
    design = report.get("design")
    if not isinstance(design, dict):
        raise ValueError("design must be an object")
    expected_thresholds = {
        "rank_mismatch_limit": RANK_MISMATCH_LIMIT,
        "singular_relative_error_limit": SINGULAR_REL_TOL,
        "well_conditioned_ratio": WELL_CONDITIONED_RATIO,
        "sweep_cap": SWEEP_CAP,
    }
    for key, expected in expected_thresholds.items():
        if design.get(key) != expected:
            raise ValueError(f"threshold changed: {key}")
    cases_per_family = int(design["cases_per_family"])
    if cases_per_family < 1:
        raise ValueError("case count must be positive")
    families = report.get("families")
    targeted = report.get("targeted_boundary")
    if not isinstance(families, dict) or set(families) != set(FAMILY_SEEDS):
        raise ValueError("family set changed")
    if not isinstance(targeted, dict) or targeted.get("count") != len(TARGETED_CASES):
        raise ValueError("targeted case count changed")
    for family, row in families.items():
        if row.get("count") != cases_per_family or row.get("seed") != FAMILY_SEEDS[family]:
            raise ValueError(f"family accounting changed: {family}")
        if row.get("tolerance") != FAMILY_TOLERANCES[family]:
            raise ValueError(f"family tolerance changed: {family}")
    total = cases_per_family * len(FAMILY_SEEDS) + len(TARGETED_CASES)
    if design.get("total_cases") != total:
        raise ValueError("total case accounting changed")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    expected_summary = {
        "total_cases": total,
        "normal_mismatches": sum(row["normal_mismatches"] for row in families.values())
        + targeted["normal_mismatches"],
        "fallback_mismatches": sum(row["fallback_mismatches"] for row in families.values())
        + targeted["fallback_mismatches"],
        "normal_fallback_mismatches": sum(
            row["normal_fallback_mismatches"] for row in families.values()
        )
        + targeted["normal_fallback_mismatches"],
        "legacy_lapack_mismatches": sum(
            row["legacy_lapack_mismatches"] for row in families.values()
        )
        + targeted["legacy_lapack_mismatches"],
        "legacy_fallback_mismatches": sum(
            row["legacy_fallback_mismatches"] for row in families.values()
        )
        + targeted["legacy_fallback_mismatches"],
        "sweep_cap_hits": sum(row["sweep_cap_hits"] for row in families.values()),
        "targeted_legacy_backend_flips": targeted["legacy_backend_flips"],
    }
    for key, expected in expected_summary.items():
        if summary.get(key) != expected:
            raise ValueError(f"summary is inconsistent: {key}")
    expected_max_absolute = max(
        [float(row["max_absolute_error"]) for row in families.values()]
        + [
            max(
                float(row["normal_metrics"]["max_absolute_error"]),
                float(row["fallback_metrics"]["max_absolute_error"]),
            )
            for row in targeted["rows"]
        ]
    )
    expected_max_relative = max(
        [float(row["max_relative_error_well_conditioned"]) for row in families.values()]
        + [
            float(row["fallback_metrics"]["max_relative_error_well_conditioned"])
            for row in targeted["rows"]
        ]
    )
    if summary.get("max_absolute_error") != expected_max_absolute:
        raise ValueError("summary maximum absolute error is inconsistent")
    if summary.get("max_relative_error_well_conditioned") != expected_max_relative:
        raise ValueError("summary maximum relative error is inconsistent")
    required_true = (
        "legacy_reproduced",
        "extended_precision_reference",
        "absolute_error_passed",
        "relative_error_passed",
        "passed",
    )
    for key in required_true:
        if summary.get(key) is not True:
            raise ValueError(f"evidence did not pass gate: {key}")
    if summary.get("normal_mismatches") != 0 or summary.get("fallback_mismatches") != 0:
        raise ValueError("rank mismatches remain")
    if summary.get("normal_fallback_mismatches") != 0:
        raise ValueError("normal and fallback paths disagree")
    if summary.get("sweep_cap_hits") != 0:
        raise ValueError("fallback sweep cap was reached")
    if summary.get("targeted_legacy_backend_flips") != len(TARGETED_CASES):
        raise ValueError("targeted backend flip was not reproduced")
    for row in targeted["rows"]:
        if not (
            row["reference_rank"] == row["normal_rank"] == row["fallback_rank"] == 1
        ):
            raise ValueError("targeted robust rank is not conservative")
        if row["legacy_lapack_rank"] == row["legacy_fallback_rank"]:
            raise ValueError("targeted legacy backend flip is missing")
    runtime = report.get("runtime_seconds")
    if not isinstance(runtime, (int, float)) or not math.isfinite(runtime) or runtime < 0:
        raise ValueError("runtime must be finite and non-negative")
    sources = report.get("sources")
    expected_sources = {
        "production_module_sha256": _sha256(
            SRC / "tensorlbm" / "theme_siteadapt_1230_0753_29_rank.py"
        ),
        "compatibility_module_sha256": _sha256(SRC / "tensorlbm" / "linalg_safe.py"),
        "script_sha256": _sha256(Path(__file__)),
    }
    if sources != expected_sources:
        raise ValueError("source hash mismatch")


def build_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Roundoff-aware no-LAPACK rank boundary remediation",
        "",
        "## Scope",
        "",
        "This numerical-kernel change protects moment-matrix rank assertions used by the SUBOFF production chain when a torch wheel has no LAPACK. It does not change the compatibility `linalg_safe.rank_f64` contract.",
        "",
        "## Method",
        "",
        "Four fixed-seed families (500 cases each) cover random full-rank, exact rank-deficient, near-correlated, and non-square scaled matrices. Two deterministic 2x2 cases sit at the default tolerance boundary. Singular values are independently recomputed with `np.longdouble` Jacobi; rank is judged with the declared float64 roundoff policy. The previous LAPACK and pure-torch rank helpers are A/B controls.",
        "",
        "## Results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| total cases | {summary['total_cases']} |",
        f"| robust normal/reference mismatches | {summary['normal_mismatches']} |",
        f"| robust fallback/reference mismatches | {summary['fallback_mismatches']} |",
        f"| robust normal/fallback mismatches | {summary['normal_fallback_mismatches']} |",
        f"| legacy LAPACK/reference mismatches | {summary['legacy_lapack_mismatches']} |",
        f"| legacy fallback/reference mismatches | {summary['legacy_fallback_mismatches']} |",
        f"| targeted legacy backend flips | {summary['targeted_legacy_backend_flips']}/2 |",
        f"| sweep-cap hits | {summary['sweep_cap_hits']} |",
        f"| max absolute singular-value error | {summary['max_absolute_error']:.17g} |",
        f"| max fallback relative error, sigma >= sigma_max/1000 | {summary['max_relative_error_well_conditioned']:.17g} |",
        "",
        "## Interpretation limits",
        "",
        "The reference is numerical, not experimental. Exact rank at a roundoff boundary is not a physical observable; the conservative policy treats values within one additional roundoff band as unresolved. No figure is included because this is a numerical-kernel regression with no physical field. These results do not establish general SVD accuracy for large or ill-conditioned matrices beyond the declared families.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
        "  python3 benchmarks/theme_siteadapt_1230_0753_29_rank_boundary.py \\",
        "  --output docs/theme-siteadapt-1230-0753-29/results.json \\",
        "  --markdown docs/theme-siteadapt-1230-0753-29/README.md",
        "PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_0753_29_rank_boundary.py \\",
        "  --check docs/theme-siteadapt-1230-0753-29/results.json",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--cases-per-family", type=int, default=DEFAULT_CASES_PER_FAMILY)
    args = parser.parse_args(argv)
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps(report["summary"], sort_keys=True))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    report = build_report(args.cases_per_family)
    validate_report(report)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(build_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
