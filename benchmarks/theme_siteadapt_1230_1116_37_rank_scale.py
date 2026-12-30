#!/usr/bin/env python3
"""Extreme-scale regression for the roundoff-aware numerical rank helper.

The control reproduces the pre-fix implementation, which sends the original
matrix to the SVD backend.  The reference normalizes by the largest absolute
entry before calling NumPy SVD, so finite float64 inputs cannot overflow the
reference singular values merely because of their units.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.theme_siteadapt_1230_0753_29_rank import (  # noqa: E402
    _singular_values_f64_pure_torch,
    rank_f64_robust,
)

TASK_KEY = "theme-siteadapt-1230-1116-37"
SCALE_EXPONENTS = (-1074, -1022, -1000, -500, 0, 500, 1000, 1023)
BASE_COUNT = 128
BASE_SEED = 111637
DIMENSIONS = ((2, 2), (2, 3), (3, 3), (3, 4), (4, 3))
TARGETED_COUNT = 12
SCALE_CASE_COUNT = BASE_COUNT * len(SCALE_EXPONENTS)
MIN_SUBNORMAL = float(np.nextafter(0.0, 1.0))
MAX_FLOAT = float(np.finfo(np.float64).max)


@contextlib.contextmanager
def _without_svdvals() -> Iterator[None]:
    """Disable the LAPACK-backed singular-value path for one call."""
    original = torch.linalg.svdvals

    def unavailable(*args: object, **kwargs: object) -> torch.Tensor:
        raise RuntimeError("SVD backend disabled for fallback regression")

    torch.linalg.svdvals = unavailable
    try:
        yield
    finally:
        torch.linalg.svdvals = original


def _legacy_rank_f64_robust(matrix: np.ndarray, tol: float | None = None) -> int:
    """Reproduce the pre-fix rank policy without extreme-scale normalization."""
    try:
        values = torch.linalg.svdvals(torch.tensor(matrix, dtype=torch.float64))
        if (
            values.ndim != 1
            or values.numel() != min(matrix.shape)
            or not bool(torch.all(torch.isfinite(values)))
            or bool(torch.any(values < 0.0))
        ):
            raise ValueError("invalid singular values from LAPACK")
    except Exception:
        values = _singular_values_f64_pure_torch(matrix)

    if values.numel() == 0:
        return 0
    sigma_max = float(values[0].item())
    roundoff_band = max(matrix.shape) * torch.finfo(torch.float64).eps * sigma_max
    requested = 0.0 if tol is None else float(tol)
    threshold = max(requested, roundoff_band) + roundoff_band
    return int((values > threshold).sum().item())


def _reference_rank(matrix: np.ndarray, tol: float | None = None) -> int:
    """Independent NumPy reference evaluated in normalized coordinates."""
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        return 0
    scale = float(np.max(np.abs(matrix)))
    if scale == 0.0:
        return 0
    normalized = matrix / scale
    values = np.linalg.svd(normalized, compute_uv=False)
    roundoff_band = max(matrix.shape) * np.finfo(np.float64).eps * float(values[0])
    requested = 0.0 if tol is None else float(tol) / scale
    threshold = max(requested, roundoff_band) + roundoff_band
    return int(np.count_nonzero(values > threshold))


def _targeted_cases() -> list[dict[str, object]]:
    rank_two_base = np.array(
        [[10.0, 1.0, 5.0], [10.0, 1.0, 5.0], [-7.0, -1.0, -4.0]],
        dtype=np.float64,
    )
    rank_three_base = np.ones((3, 3), dtype=np.float64) - np.eye(3)
    tiny_rank_two = np.array(
        [[MIN_SUBNORMAL, MIN_SUBNORMAL], [MIN_SUBNORMAL, -MIN_SUBNORMAL]],
        dtype=np.float64,
    )
    return [
        {"name": "huge_rank1_2x2", "matrix": np.full((2, 2), 1e308), "expected": 1, "tol": None},
        {"name": "huge_rank1_2x3", "matrix": np.full((2, 3), 1e308), "expected": 1, "tol": None},
        {"name": "huge_rank1_3x3", "matrix": np.full((3, 3), 1e308), "expected": 1, "tol": None},
        {"name": "max_float_rank1_2x2", "matrix": np.full((2, 2), MAX_FLOAT), "expected": 1, "tol": None},
        {"name": "huge_rank3_3x3", "matrix": rank_three_base * 1e308, "expected": 3, "tol": None},
        {"name": "max_float_rank3_3x3", "matrix": rank_three_base * MAX_FLOAT, "expected": 3, "tol": None},
        {"name": "huge_diagonal_rank2", "matrix": np.diag([1e308, 1e308]), "expected": 2, "tol": None},
        {"name": "subnormal_rank2_3x3", "matrix": rank_two_base * MIN_SUBNORMAL, "expected": 2, "tol": None},
        {"name": "subnormal_rank1_2x2", "matrix": np.full((2, 2), MIN_SUBNORMAL), "expected": 1, "tol": None},
        {"name": "subnormal_rank2_2x2", "matrix": tiny_rank_two, "expected": 2, "tol": None},
        {"name": "subnormal_rank3_3x3", "matrix": rank_three_base * MIN_SUBNORMAL, "expected": 3, "tol": None},
        {"name": "mixed_scale_numerical_rank1", "matrix": np.diag([1e308, 1e-308]), "expected": 1, "tol": None},
    ]


def _base_cases() -> list[dict[str, object]]:
    """Return deterministic dyadic bases with independently known rank."""
    cases: list[dict[str, object]] = []
    attempt = 0
    while len(cases) < BASE_COUNT:
        index = len(cases)
        rows, columns = DIMENSIONS[index % len(DIMENSIONS)]
        intended_rank = 1 + index % min(rows, columns)
        rng = np.random.default_rng(BASE_SEED + attempt)
        left = rng.integers(-1, 2, size=(rows, intended_rank))
        right = rng.integers(-1, 2, size=(intended_rank, columns))
        base = (left @ right).astype(np.float64)
        maximum = float(np.max(np.abs(base)))
        attempt += 1
        if maximum == 0.0:
            continue
        shift = int(math.ceil(math.log2(maximum)))
        base = np.ldexp(base, -shift)
        if int(np.linalg.matrix_rank(base)) != intended_rank:
            continue
        cases.append(
            {
                "index": index,
                "shape": [rows, columns],
                "intended_rank": intended_rank,
                "base": base,
            }
        )
    return cases


def _evaluate(matrix: np.ndarray, tol: float | None, expected: int) -> dict[str, object]:
    normal = int(rank_f64_robust(matrix, tol=tol))
    with _without_svdvals():
        fallback = int(rank_f64_robust(matrix, tol=tol))
    legacy = int(_legacy_rank_f64_robust(matrix, tol=tol))
    reference = int(_reference_rank(matrix, tol=tol))
    return {
        "expected": int(expected),
        "reference": reference,
        "normal": normal,
        "fallback": fallback,
        "legacy": legacy,
        "normal_matches": normal == reference == expected,
        "fallback_matches": fallback == reference == expected,
        "legacy_matches": legacy == reference == expected,
        "normal_fallback_agree": normal == fallback,
    }


def run_report() -> dict[str, object]:
    targeted: list[dict[str, object]] = []
    for case in _targeted_cases():
        matrix = np.asarray(case["matrix"], dtype=np.float64)
        row = _evaluate(matrix, case["tol"], int(case["expected"]))
        targeted.append(
            {
                "name": case["name"],
                "shape": list(matrix.shape),
                "scale": float(np.max(np.abs(matrix))),
                "tol": case["tol"],
                **row,
            }
        )

    scale_cases: list[dict[str, object]] = []
    bases = _base_cases()
    for exponent in SCALE_EXPONENTS:
        for base_case in bases:
            base = np.asarray(base_case["base"], dtype=np.float64)
            matrix = np.ldexp(base, exponent)
            reference = int(_reference_rank(matrix))
            row = _evaluate(matrix, None, reference)
            scale_cases.append(
                {
                    "base_index": int(base_case["index"]),
                    "shape": list(matrix.shape),
                    "intended_rank": int(base_case["intended_rank"]),
                    "exponent": exponent,
                    "scale": float(np.max(np.abs(matrix))),
                    **row,
                }
            )

    targeted_normal_mismatches = sum(not bool(row["normal_matches"]) for row in targeted)
    targeted_fallback_mismatches = sum(not bool(row["fallback_matches"]) for row in targeted)
    targeted_legacy_errors = sum(not bool(row["legacy_matches"]) for row in targeted)
    scale_normal_mismatches = sum(not bool(row["normal_matches"]) for row in scale_cases)
    scale_fallback_mismatches = sum(not bool(row["fallback_matches"]) for row in scale_cases)
    scale_path_mismatches = sum(not bool(row["normal_fallback_agree"]) for row in scale_cases)
    scale_legacy_errors = sum(not bool(row["legacy_matches"]) for row in scale_cases)
    passed = (
        len(targeted) == TARGETED_COUNT
        and len(scale_cases) == SCALE_CASE_COUNT
        and targeted_normal_mismatches == 0
        and targeted_fallback_mismatches == 0
        and targeted_legacy_errors >= 4
        and scale_normal_mismatches == 0
        and scale_fallback_mismatches == 0
        and scale_path_mismatches == 0
    )
    return {
        "schema": "extreme-scale-rank-regression/v1",
        "task_key": TASK_KEY,
        "design": {
            "targeted_cases": TARGETED_COUNT,
            "base_cases": BASE_COUNT,
            "scale_exponents": list(SCALE_EXPONENTS),
            "scale_cases": SCALE_CASE_COUNT,
            "base_seed": BASE_SEED,
            "dimensions": [list(item) for item in DIMENSIONS],
            "reference": "NumPy SVD after max-abs normalization with the declared roundoff policy",
            "mismatch_limit": 0,
            "minimum_legacy_targeted_errors": 4,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": "cpu",
        },
        "targeted": targeted,
        "scale_cases": scale_cases,
        "summary": {
            "targeted_cases": len(targeted),
            "targeted_normal_mismatches": targeted_normal_mismatches,
            "targeted_fallback_mismatches": targeted_fallback_mismatches,
            "targeted_legacy_errors": targeted_legacy_errors,
            "scale_cases": len(scale_cases),
            "scale_normal_mismatches": scale_normal_mismatches,
            "scale_fallback_mismatches": scale_fallback_mismatches,
            "scale_normal_fallback_mismatches": scale_path_mismatches,
            "scale_legacy_errors": scale_legacy_errors,
            "passed": passed,
        },
    }


def validate_report(report: dict[str, object]) -> None:
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("missing summary")
    expected = {
        "targeted_cases": TARGETED_COUNT,
        "targeted_normal_mismatches": 0,
        "targeted_fallback_mismatches": 0,
        "scale_cases": SCALE_CASE_COUNT,
        "scale_normal_mismatches": 0,
        "scale_fallback_mismatches": 0,
        "scale_normal_fallback_mismatches": 0,
        "passed": True,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"{key}: expected {value!r}, got {summary.get(key)!r}")
    if int(summary.get("targeted_legacy_errors", 0)) < 4:
        raise ValueError("control did not reproduce the minimum four targeted errors")


def _write_markdown(report: dict[str, object], path: Path) -> None:
    summary = report["summary"]
    targeted = report["targeted"]
    assert isinstance(summary, dict)
    assert isinstance(targeted, list)
    lines = [
        "# Extreme-scale numerical rank regression",
        "",
        "## Case and contract",
        "",
        "The production rank helper accepts finite real float64 matrices and returns",
        "a numerical rank using a conservative roundoff band.  The pre-fix path sent",
        "the original matrix to SVD.  A finite matrix can nevertheless have an",
        "unrepresentable largest singular value, while subnormal inputs can lose",
        "smaller singular values and the cutoff to underflow.  Either failure can",
        "silently turn a nonzero matrix into rank zero or a lower rank.",
        "",
        "## Predeclared decision and method",
        "",
        "Normalize only matrices whose scale can overflow the SVD result or lose",
        "subnormal singular values.  Ordinary-scale inputs keep the existing path.",
        "The control reproduces the pre-fix implementation.  The independent",
        "reference uses NumPy SVD after max-absolute normalization and the same",
        "declared roundoff policy.  Twelve targeted matrices also have analytic",
        "ranks; 128 fixed-seed dyadic bases are scaled by eight binary exponents.",
        "",
        "## Results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| targeted cases | {summary['targeted_cases']} |",
        f"| targeted normal mismatches | {summary['targeted_normal_mismatches']} |",
        f"| targeted fallback mismatches | {summary['targeted_fallback_mismatches']} |",
        f"| targeted legacy errors | {summary['targeted_legacy_errors']} |",
        f"| fixed-seed scale cases | {summary['scale_cases']} |",
        f"| scale normal mismatches | {summary['scale_normal_mismatches']} |",
        f"| scale fallback mismatches | {summary['scale_fallback_mismatches']} |",
        f"| scale normal/fallback mismatches | {summary['scale_normal_fallback_mismatches']} |",
        f"| scale legacy errors | {summary['scale_legacy_errors']} |",
        "",
        "### Targeted cases",
        "",
        "| case | expected | reference | normal | fallback | legacy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in targeted:
        assert isinstance(row, dict)
        lines.append(
            "| {name} | {expected} | {reference} | {normal} | {fallback} | {legacy} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Error judgment and limits",
            "",
            "The acceptance reference is numerical, not experimental, so a physical",
            "error percentage is not applicable.  The predeclared numerical gate is",
            "zero rank mismatches on both execution paths.  The legacy control has",
            f"{summary['targeted_legacy_errors']} targeted errors and "
            f"{summary['scale_legacy_errors']} fixed-seed scale errors; the repaired",
            "path has zero in both groups.  This establishes boundary behavior of the",
            "rank kernel only.  It does not establish SUBOFF engineering accuracy or",
            "replace independent engineering review.",
            "",
            "No figure is included because this is a numerical-kernel regression with",
            "no physical field; the decisive evidence is the per-case rank table and",
            "machine-readable JSON.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1116_37_rank_scale.py \\",
            "  --output docs/theme-siteadapt-1230-1116-37/results.json \\",
            "  --markdown docs/theme-siteadapt-1230-1116-37/README.md",
            "PYTHONPATH=src python3 benchmarks/theme_siteadapt_1230_1116_37_rank_scale.py \\",
            "  --check docs/theme-siteadapt-1230-1116-37/results.json",
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check is not None:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"passed": True, "summary": report["summary"]}, sort_keys=True))
        return 0
    report = run_report()
    validate_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        _write_markdown(report, args.markdown)
    print(json.dumps({"passed": True, "summary": report["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
