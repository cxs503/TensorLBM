"""A/B regression for the no-LAPACK Jacobi sweep-cap defect.

The legacy implementation is reproduced verbatim below so the production
fallback can be compared on identical fixed-seed matrices.  The reference
singular values and ranks come from the active torch LAPACK backend; this is a
numerical regression, not a no-LAPACK wheel qualification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm import linalg_safe  # noqa: E402

SCHEMA = "tensorlbm.siteadapt.jacobi-convergence-ab/v1"
SWEEP_CAP = 50
DEFAULT_CASES_PER_FAMILY = 500
FAMILY_NAMES = (
    "random_full",
    "exact_rank_deficient",
    "near_correlated",
    "non_square_scaled",
)
FAMILY_SEEDS = {
    "random_full": 20261229,
    "exact_rank_deficient": 991,
    "near_correlated": 992,
    "non_square_scaled": 993,
}
FAMILY_TOLERANCES = {
    "random_full": None,
    "exact_rank_deficient": 1e-14,
    "near_correlated": 1e-16,
    "non_square_scaled": None,
}
THRESHOLDS = {
    "min_legacy_sweep_cap_hits": 500,
    "max_production_sweep_cap_hits": 0,
    "max_old_new_max_abs_diff": 0.0,
    "max_rank_mismatch_delta": 0,
    "max_production_to_legacy_sweep_ratio": 0.60,
    "min_legacy_overflow_rotations": 1,
}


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
        return rng.normal(size=(rows, columns)), None, None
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


def _legacy_singular_values(matrix: np.ndarray) -> dict[str, Any]:
    """Reproduce the pre-fix Jacobi loop and return convergence diagnostics."""
    rows, columns = matrix.shape
    if rows == 0 or columns == 0:
        return {
            "values": np.empty(0, dtype=np.float64),
            "sweeps_used": 0,
            "hit_sweep_cap": False,
            "overflow_rotations": 0,
            "zero_tangent_rotations": 0,
        }

    work = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    scale = float(work.abs().max().item())
    if scale == 0.0:
        return {
            "values": np.zeros(min(rows, columns), dtype=np.float64),
            "sweeps_used": 0,
            "hit_sweep_cap": False,
            "overflow_rotations": 0,
            "zero_tangent_rotations": 0,
        }
    work = work / scale

    eps = torch.finfo(torch.float64).eps
    active = torch.nonzero(
        torch.linalg.vector_norm(work, dim=0) > 0.0, as_tuple=False
    ).flatten().tolist()
    overflow_rotations = 0
    zero_tangent_rotations = 0
    hit_sweep_cap = False
    sweeps_used = 0

    for sweep in range(SWEEP_CAP):
        rotations = 0
        for index, left in enumerate(active[:-1]):
            for right in active[index + 1 :]:
                left_column = work[:, left]
                right_column = work[:, right]
                alpha = float(torch.dot(left_column, left_column).item())
                beta = float(torch.dot(right_column, right_column).item())
                gamma = float(torch.dot(left_column, right_column).item())
                if alpha == 0.0 or beta == 0.0 or gamma == 0.0:
                    continue
                denominator = math.sqrt(alpha) * math.sqrt(beta)
                if denominator == 0.0 or abs(gamma) <= eps * denominator:
                    continue

                tau = (beta - alpha) / (2.0 * gamma)
                tau_squared = tau * tau
                if not math.isfinite(tau_squared):
                    overflow_rotations += 1
                tangent = math.copysign(1.0, tau) / (
                    abs(tau) + math.sqrt(1.0 + tau_squared)
                )
                if tangent == 0.0:
                    zero_tangent_rotations += 1
                cosine = 1.0 / math.sqrt(1.0 + tangent * tangent)
                sine = cosine * tangent
                new_left = cosine * left_column - sine * right_column
                new_right = sine * left_column + cosine * right_column
                work[:, left] = new_left
                work[:, right] = new_right
                rotations += 1
        sweeps_used = sweep + 1
        if rotations == 0:
            break
        hit_sweep_cap = sweep == SWEEP_CAP - 1

    values = torch.sort(
        torch.linalg.vector_norm(work, dim=0) * scale, descending=True
    ).values[: min(rows, columns)]
    return {
        "values": values.cpu().numpy(),
        "sweeps_used": sweeps_used,
        "hit_sweep_cap": hit_sweep_cap,
        "overflow_rotations": overflow_rotations,
        "zero_tangent_rotations": zero_tangent_rotations,
    }


def _production_singular_values(matrix: np.ndarray) -> dict[str, Any]:
    """Call the real production helper and trace only its return metadata."""
    code = linalg_safe._singular_values_f64_pure_torch.__code__
    observed: dict[str, Any] = {}

    def tracer(frame, event, arg):
        if frame.f_code is code and event == "return":
            observed["values"] = arg.detach().cpu().numpy().copy()
            observed["sweep_index"] = frame.f_locals.get("_")
            observed["rotations"] = frame.f_locals.get("rotations")
        return tracer

    previous_trace = sys.gettrace()
    sys.settrace(tracer)
    try:
        values = linalg_safe._singular_values_f64_pure_torch(matrix)
    finally:
        sys.settrace(previous_trace)
    if "values" not in observed:
        raise RuntimeError("production trace did not capture singular values")

    sweep_index = observed.get("sweep_index")
    rotations = int(observed.get("rotations") or 0)
    sweeps_used = 0 if sweep_index is None else int(sweep_index) + 1
    hit_sweep_cap = bool(
        sweep_index is not None
        and int(sweep_index) == SWEEP_CAP - 1
        and rotations > 0
    )
    return {
        "values": values.cpu().numpy(),
        "sweeps_used": sweeps_used,
        "hit_sweep_cap": hit_sweep_cap,
    }


def _reference(matrix: np.ndarray, tol: float | None) -> tuple[np.ndarray, int]:
    tensor = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    values = torch.linalg.svdvals(tensor).cpu().numpy()
    rank = (
        int(torch.linalg.matrix_rank(tensor).item())
        if tol is None
        else int(torch.linalg.matrix_rank(tensor, tol=tol).item())
    )
    return values, rank


def _rank_from_values(values: np.ndarray, shape: tuple[int, int], tol: float | None) -> int:
    if values.size == 0:
        return 0
    threshold = (
        max(shape) * np.finfo(np.float64).eps * float(values[0])
        if tol is None
        else float(tol)
    )
    return int(np.count_nonzero(values > threshold))


def _error_metrics(
    reference: np.ndarray, candidate: np.ndarray, shape: tuple[int, int], tol: float | None
) -> tuple[float, float]:
    if reference.size == 0:
        return 0.0, 0.0
    absolute = float(np.max(np.abs(candidate - reference)))
    floor = max(shape) * np.finfo(np.float64).eps * float(reference[0])
    floor = max(floor, float(tol or 0.0))
    resolved = reference > floor
    if not np.any(resolved):
        return 0.0, absolute
    relative = float(
        np.max(np.abs(candidate[resolved] - reference[resolved]) / reference[resolved])
    )
    return relative, absolute


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and left.tobytes() == right.tobytes()


def run_comparison(cases_per_family: int) -> dict[str, Any]:
    if cases_per_family < 1:
        raise ValueError("cases_per_family must be positive")
    records: list[dict[str, Any]] = []
    families: dict[str, Any] = {}

    for family in FAMILY_NAMES:
        rng = np.random.default_rng(FAMILY_SEEDS[family])
        family_records: list[dict[str, Any]] = []
        for index in range(cases_per_family):
            matrix, tol, intended_rank = _generate_case(rng, family)
            reference, reference_rank = _reference(matrix, tol)
            legacy = _legacy_singular_values(matrix)
            production = _production_singular_values(matrix)
            legacy_rank = _rank_from_values(legacy["values"], matrix.shape, tol)
            production_rank = _rank_from_values(
                production["values"], matrix.shape, tol
            )
            legacy_relative, legacy_absolute = _error_metrics(
                reference, legacy["values"], matrix.shape, tol
            )
            production_relative, production_absolute = _error_metrics(
                reference, production["values"], matrix.shape, tol
            )
            old_new_difference = float(
                np.max(np.abs(legacy["values"] - production["values"]))
                if reference.size
                else 0.0
            )
            record = {
                "family": family,
                "index": index,
                "shape": list(matrix.shape),
                "tolerance": tol,
                "intended_rank": intended_rank,
                "reference_rank": reference_rank,
                "legacy_rank": legacy_rank,
                "production_rank": production_rank,
                "reference_singular_values": reference.tolist(),
                "legacy_singular_values": legacy["values"].tolist(),
                "production_singular_values": production["values"].tolist(),
                "legacy_sweeps_used": int(legacy["sweeps_used"]),
                "production_sweeps_used": int(production["sweeps_used"]),
                "legacy_hit_sweep_cap": bool(legacy["hit_sweep_cap"]),
                "production_hit_sweep_cap": bool(production["hit_sweep_cap"]),
                "legacy_overflow_rotations": int(legacy["overflow_rotations"]),
                "legacy_zero_tangent_rotations": int(
                    legacy["zero_tangent_rotations"]
                ),
                "legacy_relative_error_resolved": legacy_relative,
                "production_relative_error_resolved": production_relative,
                "legacy_absolute_error": legacy_absolute,
                "production_absolute_error": production_absolute,
                "old_new_max_abs_diff": old_new_difference,
                "old_new_bitwise_equal": _bitwise_equal(
                    legacy["values"], production["values"]
                ),
            }
            records.append(record)
            family_records.append(record)

        families[family] = _summarize_records(family_records)

    summary = _summarize_records(records)
    summary["rank_mismatch_delta"] = (
        summary["production_rank_mismatches"] - summary["legacy_rank_mismatches"]
    )
    summary["production_to_legacy_sweep_ratio"] = (
        summary["production_total_sweeps"] / summary["legacy_total_sweeps"]
        if summary["legacy_total_sweeps"]
        else 1.0
    )
    gates = {
        "legacy_sweep_cap_hits_at_least_threshold": (
            summary["legacy_sweep_cap_hits"] >= THRESHOLDS["min_legacy_sweep_cap_hits"]
        ),
        "production_sweep_cap_hits_zero": (
            summary["production_sweep_cap_hits"]
            <= THRESHOLDS["max_production_sweep_cap_hits"]
        ),
        "singular_values_bitwise_unchanged": (
            summary["old_new_max_abs_diff"] <= THRESHOLDS["max_old_new_max_abs_diff"]
            and summary["old_new_bitwise_equal_cases"] == summary["count"]
        ),
        "rank_mismatches_not_increased": (
            summary["rank_mismatch_delta"] <= THRESHOLDS["max_rank_mismatch_delta"]
        ),
        "sweep_work_reduced": (
            summary["production_to_legacy_sweep_ratio"]
            <= THRESHOLDS["max_production_to_legacy_sweep_ratio"]
        ),
        "legacy_overflow_rotations_observed": (
            summary["legacy_overflow_rotations"]
            >= THRESHOLDS["min_legacy_overflow_rotations"]
        ),
    }
    summary["gates"] = gates
    summary["passed"] = all(gates.values())
    return {
        "schema": SCHEMA,
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "numpy_version": str(np.__version__),
            "device": "cpu",
            "torch_num_threads": int(torch.get_num_threads()),
        },
        "sources": {
            "production_relative_path": "src/tensorlbm/linalg_safe.py",
            "production_sha256": _sha256(ROOT / "src/tensorlbm/linalg_safe.py"),
            "script_relative_path": str(
                Path(__file__).resolve().relative_to(ROOT)
            ),
            "script_sha256": _sha256(Path(__file__).resolve()),
        },
        "design": {
            "cases_per_family": cases_per_family,
            "family_seeds": FAMILY_SEEDS,
            "family_tolerances": FAMILY_TOLERANCES,
            "sweep_cap": SWEEP_CAP,
            "thresholds": THRESHOLDS,
        },
        "families": families,
        "records": records,
        "summary": summary,
    }


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize an empty record list")
    return {
        "count": len(records),
        "legacy_rank_mismatches": sum(
            row["legacy_rank"] != row["reference_rank"] for row in records
        ),
        "production_rank_mismatches": sum(
            row["production_rank"] != row["reference_rank"] for row in records
        ),
        "legacy_sweep_cap_hits": sum(row["legacy_hit_sweep_cap"] for row in records),
        "production_sweep_cap_hits": sum(
            row["production_hit_sweep_cap"] for row in records
        ),
        "legacy_total_sweeps": sum(row["legacy_sweeps_used"] for row in records),
        "production_total_sweeps": sum(
            row["production_sweeps_used"] for row in records
        ),
        "legacy_max_sweeps_used": max(row["legacy_sweeps_used"] for row in records),
        "production_max_sweeps_used": max(
            row["production_sweeps_used"] for row in records
        ),
        "legacy_overflow_rotations": sum(
            row["legacy_overflow_rotations"] for row in records
        ),
        "legacy_zero_tangent_rotations": sum(
            row["legacy_zero_tangent_rotations"] for row in records
        ),
        "legacy_max_relative_error_resolved": max(
            row["legacy_relative_error_resolved"] for row in records
        ),
        "production_max_relative_error_resolved": max(
            row["production_relative_error_resolved"] for row in records
        ),
        "legacy_max_absolute_error": max(
            row["legacy_absolute_error"] for row in records
        ),
        "production_max_absolute_error": max(
            row["production_absolute_error"] for row in records
        ),
        "old_new_max_abs_diff": max(row["old_new_max_abs_diff"] for row in records),
        "old_new_bitwise_equal_cases": sum(
            row["old_new_bitwise_equal"] for row in records
        ),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"{path}: non-string key")
            _check_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{path}: non-finite number")


def _validate_record(row: dict[str, Any], family: str, index: int) -> None:
    _require(row.get("family") == family, f"{family}[{index}]: family drift")
    _require(row.get("index") == index, f"{family}[{index}]: index drift")
    shape = row.get("shape")
    _require(
        isinstance(shape, list)
        and len(shape) == 2
        and all(type(value) is int and value > 0 for value in shape),
        f"{family}[{index}]: invalid shape",
    )
    shape_tuple = (shape[0], shape[1])
    _require(
        row.get("tolerance") == FAMILY_TOLERANCES[family],
        f"{family}[{index}]: tolerance drift",
    )
    tol = row["tolerance"]
    expected_size = min(shape_tuple)
    arrays: dict[str, np.ndarray] = {}
    for key in (
        "reference_singular_values",
        "legacy_singular_values",
        "production_singular_values",
    ):
        raw = row.get(key)
        _require(isinstance(raw, list), f"{family}[{index}]: {key} must be a list")
        array = np.asarray(raw, dtype=np.float64)
        _require(
            array.shape == (expected_size,),
            f"{family}[{index}]: {key} shape drift",
        )
        _require(
            bool(np.all(np.isfinite(array))),
            f"{family}[{index}]: {key} is non-finite",
        )
        _require(
            bool(np.all(array[:-1] >= array[1:])),
            f"{family}[{index}]: {key} is not sorted",
        )
        arrays[key] = array

    for key in (
        "reference_rank",
        "legacy_rank",
        "production_rank",
    ):
        rank = row.get(key)
        _require(
            type(rank) is int and 0 <= rank <= expected_size,
            f"{family}[{index}]: invalid {key}",
        )
    _require(
        row["legacy_rank"]
        == _rank_from_values(arrays["legacy_singular_values"], shape_tuple, tol),
        f"{family}[{index}]: legacy rank is inconsistent",
    )
    _require(
        row["production_rank"]
        == _rank_from_values(
            arrays["production_singular_values"], shape_tuple, tol
        ),
        f"{family}[{index}]: production rank is inconsistent",
    )

    for prefix, values_key in (
        ("legacy", "legacy_singular_values"),
        ("production", "production_singular_values"),
    ):
        relative, absolute = _error_metrics(
            arrays["reference_singular_values"], arrays[values_key], shape_tuple, tol
        )
        _require(
            row[f"{prefix}_relative_error_resolved"] == relative,
            f"{family}[{index}]: {prefix} relative error drift",
        )
        _require(
            row[f"{prefix}_absolute_error"] == absolute,
            f"{family}[{index}]: {prefix} absolute error drift",
        )

    difference = float(
        np.max(
            np.abs(
                arrays["legacy_singular_values"]
                - arrays["production_singular_values"]
            )
        )
        if expected_size
        else 0.0
    )
    _require(
        row["old_new_max_abs_diff"] == difference,
        f"{family}[{index}]: old/new difference drift",
    )
    _require(
        row["old_new_bitwise_equal"]
        == _bitwise_equal(
            arrays["legacy_singular_values"],
            arrays["production_singular_values"],
        ),
        f"{family}[{index}]: bitwise equality drift",
    )

    for prefix in ("legacy", "production"):
        sweeps = row.get(f"{prefix}_sweeps_used")
        hit_cap = row.get(f"{prefix}_hit_sweep_cap")
        _require(
            type(sweeps) is int and 0 <= sweeps <= SWEEP_CAP,
            f"{family}[{index}]: invalid {prefix} sweep count",
        )
        _require(
            type(hit_cap) is bool,
            f"{family}[{index}]: invalid {prefix} cap flag",
        )
        _require(
            not hit_cap or sweeps == SWEEP_CAP,
            f"{family}[{index}]: inconsistent {prefix} cap flag",
        )
    for key in (
        "legacy_overflow_rotations",
        "legacy_zero_tangent_rotations",
    ):
        _require(
            type(row.get(key)) is int and row[key] >= 0,
            f"{family}[{index}]: invalid {key}",
        )
    _require(
        row["legacy_overflow_rotations"] <= row["legacy_zero_tangent_rotations"],
        f"{family}[{index}]: overflow/zero-tangent counts are inconsistent",
    )


def validate_report(report: dict[str, Any]) -> None:
    _check_finite(report)
    _require(report.get("schema") == SCHEMA, "unexpected schema")
    _require(report.get("design", {}).get("thresholds") == THRESHOLDS, "threshold drift")
    _require(
        report.get("design", {}).get("family_seeds") == FAMILY_SEEDS,
        "family seed drift",
    )
    _require(
        report.get("design", {}).get("family_tolerances") == FAMILY_TOLERANCES,
        "family tolerance drift",
    )
    _require(report.get("design", {}).get("sweep_cap") == SWEEP_CAP, "sweep cap drift")
    sources = report.get("sources", {})
    _require(
        sources.get("production_sha256")
        == _sha256(ROOT / "src/tensorlbm/linalg_safe.py"),
        "production source hash mismatch",
    )
    _require(
        sources.get("script_sha256") == _sha256(Path(__file__).resolve()),
        "script source hash mismatch",
    )

    records = report.get("records")
    _require(isinstance(records, list) and records, "records must be a non-empty list")
    cases_per_family = int(report["design"]["cases_per_family"])
    _require(cases_per_family > 0, "cases_per_family must be positive")
    _require(len(records) == cases_per_family * len(FAMILY_NAMES), "record count drift")
    for family in FAMILY_NAMES:
        family_records = [row for row in records if row.get("family") == family]
        _require(len(family_records) == cases_per_family, f"{family}: count drift")
        _require(
            [row.get("index") for row in family_records] == list(range(cases_per_family)),
            f"{family}: index drift",
        )
        for index, row in enumerate(family_records):
            _validate_record(row, family, index)
        expected = _summarize_records(family_records)
        _require(report["families"][family] == expected, f"{family}: summary drift")

    expected_summary = _summarize_records(records)
    expected_summary["rank_mismatch_delta"] = (
        expected_summary["production_rank_mismatches"]
        - expected_summary["legacy_rank_mismatches"]
    )
    expected_summary["production_to_legacy_sweep_ratio"] = (
        expected_summary["production_total_sweeps"]
        / expected_summary["legacy_total_sweeps"]
        if expected_summary["legacy_total_sweeps"]
        else 1.0
    )
    gates = {
        "legacy_sweep_cap_hits_at_least_threshold": (
            expected_summary["legacy_sweep_cap_hits"]
            >= THRESHOLDS["min_legacy_sweep_cap_hits"]
        ),
        "production_sweep_cap_hits_zero": (
            expected_summary["production_sweep_cap_hits"]
            <= THRESHOLDS["max_production_sweep_cap_hits"]
        ),
        "singular_values_bitwise_unchanged": (
            expected_summary["old_new_max_abs_diff"]
            <= THRESHOLDS["max_old_new_max_abs_diff"]
            and expected_summary["old_new_bitwise_equal_cases"]
            == expected_summary["count"]
        ),
        "rank_mismatches_not_increased": (
            expected_summary["rank_mismatch_delta"]
            <= THRESHOLDS["max_rank_mismatch_delta"]
        ),
        "sweep_work_reduced": (
            expected_summary["production_to_legacy_sweep_ratio"]
            <= THRESHOLDS["max_production_to_legacy_sweep_ratio"]
        ),
        "legacy_overflow_rotations_observed": (
            expected_summary["legacy_overflow_rotations"]
            >= THRESHOLDS["min_legacy_overflow_rotations"]
        ),
    }
    expected_summary["gates"] = gates
    expected_summary["passed"] = all(gates.values())
    _require(report.get("summary") == expected_summary, "summary drift")


def build_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# No-LAPACK Jacobi convergence A/B regression",
        "",
        "## Scope",
        "",
        "This regression compares the pre-fix Jacobi rotation expression with the",
        "production fallback on identical fixed-seed matrices. It targets the",
        "observed `tau * tau` overflow that produced zero tangents while still",
        "counting rotations toward the 50-sweep cap. It does not claim to remove",
        "all LAPACK rank disagreements at explicit roundoff-scale tolerances.",
        "",
        "## Predeclared gates",
        "",
    ]
    for key, value in THRESHOLDS.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| family | cases | legacy cap hits | production cap hits | legacy sweeps | production sweeps | legacy rank mismatches | production rank mismatches |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for family in FAMILY_NAMES:
        row = report["families"][family]
        lines.append(
            f"| {family} | {row['count']} | {row['legacy_sweep_cap_hits']} | "
            f"{row['production_sweep_cap_hits']} | {row['legacy_total_sweeps']} | "
            f"{row['production_total_sweeps']} | {row['legacy_rank_mismatches']} | "
            f"{row['production_rank_mismatches']} |"
        )
    lines.extend(
        [
            "",
            f"- Total legacy/production sweep-cap hits: "
            f"`{summary['legacy_sweep_cap_hits']}` / `{summary['production_sweep_cap_hits']}`.",
            f"- Total legacy/production sweeps: `{summary['legacy_total_sweeps']}` / "
            f"`{summary['production_total_sweeps']}` "
            f"(ratio `{summary['production_to_legacy_sweep_ratio']:.6f}`).",
            f"- Legacy overflow rotations: `{summary['legacy_overflow_rotations']}`; "
            f"zero-tangent rotations: `{summary['legacy_zero_tangent_rotations']}`.",
            f"- Maximum old/new singular-value absolute difference: "
            f"`{summary['old_new_max_abs_diff']}`; bitwise-equal cases: "
            f"`{summary['old_new_bitwise_equal_cases']}/{summary['count']}`.",
            f"- Rank-mismatch delta (production minus legacy): "
            f"`{summary['rank_mismatch_delta']}`.",
            f"- Overall gate result: `{'PASS' if summary['passed'] else 'FAIL'}`.",
            "",
            "## Interpretation limits",
            "",
            "The reference uses the active LAPACK backend. Exact rank agreement is",
            "not expected for singular values at an explicit roundoff-scale cutoff;",
            "those disagreements are recorded rather than hidden. No figure is",
            "included because this is a numerical-kernel regression with no physical",
            "field. A passing result establishes removal of the sweep-cap defect on",
            "the declared matrix families, not general SVD accuracy or wheel",
            "portability.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\",
            "  python3 benchmarks/theme_siteadapt_1229_2250_81_jacobi_convergence.py \\",
            "  --output docs/theme-siteadapt-1229-2250-81/jacobi_convergence.json \\",
            "  --markdown docs/theme-siteadapt-1229-2250-81/README.md",
            "",
            "PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_2250_81_jacobi_convergence.py \\",
            "  --check docs/theme-siteadapt-1229-2250-81/jacobi_convergence.json",
            "```",
            "",
        ]
    )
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
        print(
            json.dumps(
                {
                    "checked": str(args.check),
                    "passed": report["summary"]["passed"],
                    "legacy_sweep_cap_hits": report["summary"]["legacy_sweep_cap_hits"],
                    "production_sweep_cap_hits": report["summary"][
                        "production_sweep_cap_hits"
                    ],
                    "old_new_max_abs_diff": report["summary"]["old_new_max_abs_diff"],
                    "rank_mismatch_delta": report["summary"]["rank_mismatch_delta"],
                },
                sort_keys=True,
            )
        )
        return 0 if report["summary"]["passed"] else 2
    if args.output is None:
        parser.error("--output is required unless --check is used")
    if args.cases_per_family < 1:
        parser.error("--cases-per-family must be positive")

    started = time.perf_counter()
    report = run_comparison(args.cases_per_family)
    report["runtime_seconds"] = time.perf_counter() - started
    validate_report(report)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(build_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "cases": report["summary"]["count"],
                "legacy_sweep_cap_hits": report["summary"]["legacy_sweep_cap_hits"],
                "production_sweep_cap_hits": report["summary"][
                    "production_sweep_cap_hits"
                ],
                "legacy_total_sweeps": report["summary"]["legacy_total_sweeps"],
                "production_total_sweeps": report["summary"]["production_total_sweeps"],
                "old_new_max_abs_diff": report["summary"]["old_new_max_abs_diff"],
                "rank_mismatch_delta": report["summary"]["rank_mismatch_delta"],
                "passed": report["summary"]["passed"],
                "runtime_seconds": report["runtime_seconds"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["summary"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
