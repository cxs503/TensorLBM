"""Independent adversarial audit of the candidate no-LAPACK rank fallback.

The candidate functions are imported from the task-prefixed fixture, which is
an exact extraction of commit d71f5d542.  The audit compares the candidate
rank helper with the LAPACK-backed reference on four fixed-seed matrix
families and records singular-value error plus Jacobi sweep-cap diagnostics.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

SCHEMA = "tensorlbm.siteadapt.rank-fallback-adversarial-audit/v1"
CANDIDATE_COMMIT = "d71f5d542"
CANDIDATE_SOURCE_SHA256 = "369a5b5d091fc17f62d39d8a5450796de5b5e4e1f26985f46ef3c547d5793806"
FIXTURE_SHA256 = "a8bead9ea748ed81a598fb59b98df03ebfad8b121efa62996606e888761aa1a4"
DEFAULT_CASES_PER_FAMILY = 2500
DEFAULT_SEED = 20261229
RANK_MISMATCH_LIMIT = 0
SINGULAR_REL_TOL = 1e-12
SWEEP_CAP = 50
MAX_RECORDED_MISMATCHES = 20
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
TARGETED_BOUNDARY_CASES = (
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


def _load_fixture(path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        "theme_siteadapt_1229_1948_46_candidate_fixture", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load candidate fixture")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _orthonormal_basis(rng: np.random.Generator, size: int) -> np.ndarray:
    """Return a dense orthonormal basis without calling a LAPACK routine."""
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
        return matrix, None, rank

    raise ValueError(f"unknown family: {family}")


def _reference_singular_values(matrix: np.ndarray) -> np.ndarray:
    tensor = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    return torch.linalg.svdvals(tensor).cpu().numpy()


def _reference_rank(matrix: np.ndarray, tol: float | None) -> int:
    tensor = torch.tensor(matrix, dtype=torch.float64, device="cpu")
    if tol is None:
        return int(torch.linalg.matrix_rank(tensor).item())
    return int(torch.linalg.matrix_rank(tensor, tol=tol).item())


def _rotated_two_by_two(
    left_angle: float, right_angle: float, smallest_singular_value: float
) -> np.ndarray:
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
    return left @ np.diag([1.0, smallest_singular_value]) @ right.T


def _traced_candidate_rank(
    fixture: types.ModuleType, matrix: np.ndarray, tol: float | None
) -> dict[str, object]:
    """Call the real candidate rank helper and trace its inner SVD return."""
    rank_code = fixture._rank_f64_pure_torch.__code__
    singular_code = fixture._singular_values_f64_pure_torch.__code__
    observed: dict[str, object] = {}

    def tracer(frame, event, arg):
        if frame.f_code is singular_code and event == "return":
            observed["singular_values"] = arg.detach().cpu().numpy().copy()
            observed["sweep_index"] = frame.f_locals.get("_")
            observed["rotations"] = frame.f_locals.get("rotations")
        elif frame.f_code is rank_code and event == "return":
            observed["rank"] = int(arg)
        return tracer

    previous_trace = sys.gettrace()
    sys.settrace(tracer)
    try:
        fixture._rank_f64_pure_torch(matrix, tol=tol)
    finally:
        sys.settrace(previous_trace)

    if "rank" not in observed or "singular_values" not in observed:
        raise RuntimeError("candidate trace did not capture rank and singular values")
    sweep_index = observed.get("sweep_index")
    rotations = int(observed.get("rotations") or 0)
    observed["sweeps_used"] = 0 if sweep_index is None else int(sweep_index) + 1
    observed["hit_sweep_cap"] = bool(
        sweep_index is not None
        and int(sweep_index) == SWEEP_CAP - 1
        and rotations > 0
    )
    return observed


def _singular_value_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    tol: float | None,
    matrix_shape: tuple[int, int],
) -> tuple[float, float, int]:
    default_floor = (
        max(matrix_shape)
        * np.finfo(np.float64).eps
        * float(reference[0])
        if reference.size
        else 0.0
    )
    floor = max(default_floor, float(tol or 0.0))
    resolved = reference > floor
    resolved_count = int(resolved.sum())
    absolute_error = float(np.max(np.abs(candidate - reference))) if reference.size else 0.0
    if resolved_count:
        relative_error = float(
            np.max(np.abs(candidate[resolved] - reference[resolved]) / reference[resolved])
        )
    else:
        relative_error = 0.0
    return relative_error, absolute_error, resolved_count


def _case_record(
    *,
    family: str,
    index: int,
    matrix: np.ndarray,
    tol: float | None,
    intended_rank: int | None,
    reference_rank: int,
    candidate_rank: int,
    reference_singular_values: np.ndarray,
    candidate_singular_values: np.ndarray,
    trace: dict[str, object],
) -> dict[str, object]:
    return {
        "family": family,
        "index": index,
        "shape": list(matrix.shape),
        "tolerance": tol,
        "intended_rank": intended_rank,
        "reference_rank": reference_rank,
        "candidate_rank": candidate_rank,
        "reference_singular_values": reference_singular_values.tolist(),
        "candidate_singular_values": np.asarray(
            candidate_singular_values, dtype=np.float64
        ).tolist(),
        "sweeps_used": trace["sweeps_used"],
        "hit_sweep_cap": trace["hit_sweep_cap"],
        "matrix": matrix.tolist(),
    }


def run_family(
    fixture: types.ModuleType,
    family: str,
    count: int,
    seed: int,
) -> dict[str, object]:
    if family not in FAMILY_NAMES:
        raise ValueError(f"unknown family: {family}")
    if count < 1:
        raise ValueError("case count must be positive")
    rng = np.random.default_rng(seed)
    tolerance = FAMILY_TOLERANCES[family]
    mismatches: list[dict[str, object]] = []
    mismatch_count = 0
    max_relative_error = 0.0
    max_absolute_error = 0.0
    sweep_cap_hits = 0
    max_sweeps_used = 0
    worst_error_record: dict[str, object] | None = None
    first_sweep_cap_record: dict[str, object] | None = None

    for index in range(count):
        matrix, case_tolerance, intended_rank = _generate_case(rng, family)
        if case_tolerance != tolerance:
            raise RuntimeError("family tolerance changed during generation")
        reference_singular_values = _reference_singular_values(matrix)
        reference_rank = _reference_rank(matrix, tolerance)
        trace = _traced_candidate_rank(fixture, matrix, tolerance)
        candidate_rank = int(trace["rank"])
        candidate_singular_values = np.asarray(
            trace["singular_values"], dtype=np.float64
        )
        relative_error, absolute_error, _ = _singular_value_metrics(
            reference_singular_values,
            candidate_singular_values,
            tolerance,
            matrix.shape,
        )
        if relative_error > max_relative_error:
            max_relative_error = relative_error
            worst_error_record = _case_record(
                family=family,
                index=index,
                matrix=matrix,
                tol=tolerance,
                intended_rank=intended_rank,
                reference_rank=reference_rank,
                candidate_rank=candidate_rank,
                reference_singular_values=reference_singular_values,
                candidate_singular_values=candidate_singular_values,
                trace=trace,
            )
        max_absolute_error = max(max_absolute_error, absolute_error)
        if bool(trace["hit_sweep_cap"]):
            sweep_cap_hits += 1
            if first_sweep_cap_record is None:
                first_sweep_cap_record = _case_record(
                    family=family,
                    index=index,
                    matrix=matrix,
                    tol=tolerance,
                    intended_rank=intended_rank,
                    reference_rank=reference_rank,
                    candidate_rank=candidate_rank,
                    reference_singular_values=reference_singular_values,
                    candidate_singular_values=candidate_singular_values,
                    trace=trace,
                )
        max_sweeps_used = max(max_sweeps_used, int(trace["sweeps_used"]))

        if candidate_rank != reference_rank:
            mismatch_count += 1
            if len(mismatches) < MAX_RECORDED_MISMATCHES:
                mismatches.append(
                    _case_record(
                        family=family,
                        index=index,
                        matrix=matrix,
                        tol=tolerance,
                        intended_rank=intended_rank,
                        reference_rank=reference_rank,
                        candidate_rank=candidate_rank,
                        reference_singular_values=reference_singular_values,
                        candidate_singular_values=candidate_singular_values,
                        trace=trace,
                    )
                )

    return {
        "count": count,
        "seed": seed,
        "tolerance": tolerance,
        "rank_mismatches": mismatch_count,
        "mismatches_recorded": len(mismatches),
        "mismatches": mismatches,
        "max_singular_relative_error_resolved": max_relative_error,
        "max_singular_absolute_error": max_absolute_error,
        "worst_singular_error_case": worst_error_record,
        "sweep_cap_hits": sweep_cap_hits,
        "first_sweep_cap_case": first_sweep_cap_record,
        "max_sweeps_used": max_sweeps_used,
        "passed": bool(
            mismatch_count == RANK_MISMATCH_LIMIT
            and max_relative_error <= SINGULAR_REL_TOL
        ),
    }


def run_targeted_boundary_cases(fixture: types.ModuleType) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for case in TARGETED_BOUNDARY_CASES:
        matrix = _rotated_two_by_two(
            float(case["left_angle"]),
            float(case["right_angle"]),
            float(case["smallest_singular_value"]),
        )
        reference_singular_values = _reference_singular_values(matrix)
        reference_rank = _reference_rank(matrix, None)
        trace = _traced_candidate_rank(fixture, matrix, None)
        candidate_rank = int(trace["rank"])
        candidate_singular_values = np.asarray(
            trace["singular_values"], dtype=np.float64
        )
        relative_error, absolute_error, resolved = _singular_value_metrics(
            reference_singular_values,
            candidate_singular_values,
            None,
            matrix.shape,
        )
        rows.append(
            {
                "name": case["name"],
                "left_angle": case["left_angle"],
                "right_angle": case["right_angle"],
                "smallest_singular_value": case["smallest_singular_value"],
                "shape": list(matrix.shape),
                "default_threshold": max(matrix.shape)
                * np.finfo(np.float64).eps
                * float(reference_singular_values[0]),
                "reference_rank": reference_rank,
                "candidate_rank": candidate_rank,
                "reference_singular_values": reference_singular_values.tolist(),
                "candidate_singular_values": candidate_singular_values.tolist(),
                "max_singular_relative_error_resolved": relative_error,
                "max_singular_absolute_error": absolute_error,
                "resolved_singular_values": resolved,
                "sweeps_used": trace["sweeps_used"],
                "hit_sweep_cap": trace["hit_sweep_cap"],
                "matrix": matrix.tolist(),
                "passed": reference_rank == candidate_rank,
            }
        )
    return {
        "count": len(rows),
        "rank_mismatches": sum(not bool(row["passed"]) for row in rows),
        "max_singular_relative_error_resolved": max(
            float(row["max_singular_relative_error_resolved"]) for row in rows
        ),
        "sweep_cap_hits": sum(bool(row["hit_sweep_cap"]) for row in rows),
        "rows": rows,
        "passed": all(bool(row["passed"]) for row in rows),
    }


def build_report(
    fixture: types.ModuleType,
    cases_per_family: int = DEFAULT_CASES_PER_FAMILY,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    if cases_per_family < 1:
        raise ValueError("cases_per_family must be positive")
    families = {
        family: run_family(
            fixture,
            family,
            cases_per_family,
            seed + FAMILY_SEEDS[family] - DEFAULT_SEED,
        )
        for family in FAMILY_NAMES
    }
    targeted_boundary = run_targeted_boundary_cases(fixture)
    rank_mismatches = sum(int(row["rank_mismatches"]) for row in families.values()) + int(
        targeted_boundary["rank_mismatches"]
    )
    max_relative_error = max(
        [
            float(row["max_singular_relative_error_resolved"])
            for row in families.values()
        ]
        + [float(targeted_boundary["max_singular_relative_error_resolved"])]
    )
    sweep_cap_hits = sum(int(row["sweep_cap_hits"]) for row in families.values()) + int(
        targeted_boundary["sweep_cap_hits"]
    )
    rank_passed = rank_mismatches == RANK_MISMATCH_LIMIT
    singular_passed = max_relative_error <= SINGULAR_REL_TOL
    passed = bool(rank_passed and singular_passed)
    if not rank_passed:
        disposition = "REQUEST_CHANGES"
    elif sweep_cap_hits:
        disposition = "APPROVE_WITH_NOTES"
    else:
        disposition = "APPROVE"
    return {
        "schema": SCHEMA,
        "candidate": {
            "commit": CANDIDATE_COMMIT,
            "source_sha256": CANDIDATE_SOURCE_SHA256,
            "fixture_sha256": FIXTURE_SHA256,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "design": {
            "cases_per_family": cases_per_family,
            "total_matrices": cases_per_family * len(FAMILY_NAMES),
            "base_seed": seed,
            "family_seeds": FAMILY_SEEDS,
            "dimension_range": [2, 8],
            "rank_mismatch_limit": RANK_MISMATCH_LIMIT,
            "singular_relative_error_limit": SINGULAR_REL_TOL,
            "sweep_cap": SWEEP_CAP,
            "sweep_cap_is_diagnostic": True,
        },
        "families": families,
        "targeted_boundary": targeted_boundary,
        "summary": {
            "rank_mismatches": rank_mismatches,
            "max_singular_relative_error_resolved": max_relative_error,
            "sweep_cap_hits": sweep_cap_hits,
            "rank_contract_passed": rank_passed,
            "singular_value_accuracy_passed": singular_passed,
            "passed": passed,
            "disposition": disposition,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    candidate = report.get("candidate")
    if candidate != {
        "commit": CANDIDATE_COMMIT,
        "source_sha256": CANDIDATE_SOURCE_SHA256,
        "fixture_sha256": FIXTURE_SHA256,
    }:
        raise ValueError("candidate identity changed")
    design = report.get("design")
    if not isinstance(design, dict):
        raise ValueError("design must be an object")
    expected_thresholds = {
        "rank_mismatch_limit": RANK_MISMATCH_LIMIT,
        "singular_relative_error_limit": SINGULAR_REL_TOL,
        "sweep_cap": SWEEP_CAP,
        "sweep_cap_is_diagnostic": True,
    }
    for key, expected in expected_thresholds.items():
        if design.get(key) != expected:
            raise ValueError(f"threshold changed: {key}")
    families = report.get("families")
    if not isinstance(families, dict) or set(families) != set(FAMILY_NAMES):
        raise ValueError("family set changed")
    cases_per_family = int(design["cases_per_family"])
    if cases_per_family < 1 or int(design["total_matrices"]) != cases_per_family * len(
        FAMILY_NAMES
    ):
        raise ValueError("case accounting is inconsistent")
    for family in FAMILY_NAMES:
        row = families[family]
        if not isinstance(row, dict) or int(row["count"]) != cases_per_family:
            raise ValueError(f"case count changed: {family}")
        if int(row["mismatches_recorded"]) != len(row["mismatches"]):
            raise ValueError(f"mismatch record count changed: {family}")
        if int(row["mismatches_recorded"]) > int(row["rank_mismatches"]):
            raise ValueError(f"mismatch records exceed total: {family}")
        error = float(row["max_singular_relative_error_resolved"])
        if not math.isfinite(error) or error < 0.0:
            raise ValueError(f"invalid singular-value error: {family}")
        if error > 0.0 and not isinstance(row.get("worst_singular_error_case"), dict):
            raise ValueError(f"missing worst-error evidence: {family}")
        if int(row["sweep_cap_hits"]) > 0:
            first_cap = row.get("first_sweep_cap_case")
            if not isinstance(first_cap, dict) or first_cap.get("hit_sweep_cap") is not True:
                raise ValueError(f"missing sweep-cap evidence: {family}")
    targeted = report.get("targeted_boundary")
    if not isinstance(targeted, dict) or int(targeted["count"]) != len(
        TARGETED_BOUNDARY_CASES
    ):
        raise ValueError("targeted boundary case count changed")
    targeted_rows = targeted.get("rows")
    if not isinstance(targeted_rows, list) or len(targeted_rows) != len(
        TARGETED_BOUNDARY_CASES
    ):
        raise ValueError("targeted boundary rows changed")
    for row, expected in zip(targeted_rows, TARGETED_BOUNDARY_CASES):
        if not isinstance(row, dict) or row.get("name") != expected["name"]:
            raise ValueError("targeted boundary identity changed")
        if row.get("shape") != [2, 2]:
            raise ValueError("targeted boundary shape changed")
        if bool(row.get("passed")) is not (
            int(row["reference_rank"]) == int(row["candidate_rank"])
        ):
            raise ValueError("targeted boundary pass flag is inconsistent")
    targeted_mismatches = sum(
        int(row["reference_rank"]) != int(row["candidate_rank"])
        for row in targeted_rows
    )
    if int(targeted["rank_mismatches"]) != targeted_mismatches:
        raise ValueError("targeted boundary mismatch summary is inconsistent")
    if bool(targeted["passed"]) is not (targeted_mismatches == 0):
        raise ValueError("targeted boundary overall flag is inconsistent")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("summary must be an object")
    mismatch_total = sum(int(row["rank_mismatches"]) for row in families.values()) + int(
        targeted["rank_mismatches"]
    )
    max_error = max(
        [
            float(row["max_singular_relative_error_resolved"])
            for row in families.values()
        ]
        + [float(targeted["max_singular_relative_error_resolved"])]
    )
    sweep_hits = sum(int(row["sweep_cap_hits"]) for row in families.values()) + int(
        targeted["sweep_cap_hits"]
    )
    if int(summary["rank_mismatches"]) != mismatch_total:
        raise ValueError("rank mismatch summary is inconsistent")
    if not math.isclose(
        float(summary["max_singular_relative_error_resolved"]),
        max_error,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ValueError("singular-value summary is inconsistent")
    if int(summary["sweep_cap_hits"]) != sweep_hits:
        raise ValueError("sweep-cap summary is inconsistent")
    rank_passed = mismatch_total == RANK_MISMATCH_LIMIT
    singular_passed = max_error <= SINGULAR_REL_TOL
    expected_passed = bool(rank_passed and singular_passed)
    expected_disposition = (
        "REQUEST_CHANGES"
        if not rank_passed
        else ("APPROVE_WITH_NOTES" if sweep_hits else "APPROVE")
    )
    if bool(summary["rank_contract_passed"]) is not rank_passed:
        raise ValueError("rank contract flag is inconsistent")
    if bool(summary["singular_value_accuracy_passed"]) is not singular_passed:
        raise ValueError("singular-value flag is inconsistent")
    if bool(summary["passed"]) is not expected_passed:
        raise ValueError("overall passed flag is inconsistent")
    if summary["disposition"] != expected_disposition:
        raise ValueError("disposition is inconsistent")


def _fixture_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases-per-family", type=int, default=DEFAULT_CASES_PER_FAMILY)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path(__file__).with_name(
            "theme_siteadapt_1229_1948_46_candidate_fixture.py"
        ),
    )
    args = parser.parse_args(argv)
    if args.cases_per_family < 1:
        parser.error("--cases-per-family must be positive")
    fixture_digest = _fixture_digest(args.fixture)
    if fixture_digest != FIXTURE_SHA256:
        raise SystemExit(f"candidate fixture SHA256 mismatch: {fixture_digest}")
    fixture = _load_fixture(args.fixture)
    started = time.perf_counter()
    report = build_report(fixture, args.cases_per_family, args.seed)
    report["runtime_seconds"] = time.perf_counter() - started
    validate_report(report)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "total_matrices": report["design"]["total_matrices"],
                "rank_mismatches": report["summary"]["rank_mismatches"],
                "targeted_boundary_mismatches": report["targeted_boundary"][
                    "rank_mismatches"
                ],
                "max_singular_relative_error_resolved": report["summary"][
                    "max_singular_relative_error_resolved"
                ],
                "sweep_cap_hits": report["summary"]["sweep_cap_hits"],
                "passed": report["summary"]["passed"],
                "disposition": report["summary"]["disposition"],
                "runtime_seconds": report["runtime_seconds"],
            },
            sort_keys=True,
        )
    )
    return 0 if bool(report["summary"]["passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
