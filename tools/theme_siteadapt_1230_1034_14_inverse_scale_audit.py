#!/usr/bin/env python3
"""Independent adversarial audit of extreme-scale no-LAPACK inverse rescaling.

The subject is a fixed git commit.  The audit reproduces the submitted
counterexamples, adds row-dynamic-range counterexamples, checks a minimal
fail-closed guard, and audits the submitted evidence validator.  It does not
claim SUBOFF engineering accuracy or independent engineering acceptance.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import json
import math
import subprocess
import sys
import types
from contextlib import contextmanager
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CANDIDATE_REF = "a1c949f60ca64659f28cc8e649cb9e4bce671d32"
CANDIDATE_SOURCE_PATH = "src/tensorlbm/linalg_safe.py"
CANDIDATE_TOOL_PATH = "tools/theme_siteadapt_1230_1003_05_inverse_scale.py"
CANDIDATE_REPORT_PATH = (
    "docs/theme-siteadapt-1230-1003-05/"
    "theme-siteadapt-1230-1003-05-results.json"
)
EXPECTED_SOURCE_SHA256 = (
    "2303ebc0674441ff583d3d483fff61f0c614cfbbb638ee648867b2d5ff764a50"
)
EXPECTED_TOOL_SHA256 = (
    "39b4b3701d3968de0689f203af3e86401a6d0a2aba9806141d256ad54f303a42"
)
RELATIVE_TOLERANCE = 1e-12
RESIDUAL_TOLERANCE = 1e-10
FAMILY_SIZE = 100
COUNTEREXAMPLE_COUNT = 3
NEW_EXPONENTS = (
    -1022,
    -900,
    -750,
    -600,
    -500,
    -400,
    -300,
    -250,
    -200,
    -150,
    -100,
    -52,
)
AUDIT_SCHEMA = "extreme-scale-no-lapack-inverse-adversarial-audit-v1"
CANDIDATE_SCHEMA = "extreme-scale-no-lapack-inverse-v1"
DISPOSITION = "request_changes"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git_show(ref: str, path: str) -> str:
    completed = subprocess.run(
        ["git", "show", f"{ref}:{path}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return completed.stdout


def _load_module(source: str, name: str, file_path: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / file_path)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


@contextmanager
def _without_lapack() -> Iterator[None]:
    """Fault-inject only the two public LAPACK inverse entry points."""

    original_torch = torch.linalg.inv
    original_numpy = np.linalg.inv

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("LAPACK unavailable")

    torch.linalg.inv = unavailable
    np.linalg.inv = unavailable
    try:
        yield
    finally:
        torch.linalg.inv = original_torch
        np.linalg.inv = original_numpy


def _equilibration_scales(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_scale = np.max(np.abs(matrix), axis=1)
    row_scale = np.where(row_scale > 0.0, row_scale, 1.0)
    row_normalized = matrix / row_scale[:, None]
    column_scale = np.max(np.abs(row_normalized), axis=0)
    column_scale = np.where(column_scale > 0.0, column_scale, 1.0)
    return row_scale, column_scale


def _legacy_rescaling_finite(matrix: np.ndarray) -> bool:
    row_scale, column_scale = _equilibration_scales(matrix)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        balanced = matrix / row_scale[:, None] / column_scale[None, :]
        balanced_inverse = np.linalg.inv(balanced)
        legacy = balanced_inverse / column_scale[:, None] / row_scale[None, :]
    return bool(np.all(np.isfinite(legacy)))


def _decimal_inverse(matrix: np.ndarray) -> np.ndarray:
    """Independent 80-digit Gauss-Jordan inverse of the stored float64 input."""

    n = matrix.shape[0]
    with localcontext() as context:
        context.prec = 80
        work = [
            [Decimal.from_float(float(matrix[i, j])) for j in range(n)]
            + [Decimal(int(i == j)) for j in range(n)]
            for i in range(n)
        ]
        for column in range(n):
            pivot_row = max(
                range(column, n), key=lambda row: abs(work[row][column])
            )
            work[column], work[pivot_row] = work[pivot_row], work[column]
            pivot = work[column][column]
            if pivot == 0:
                raise RuntimeError("singular matrix")
            work[column] = [value / pivot for value in work[column]]
            for row in range(n):
                if row == column:
                    continue
                factor = work[row][column]
                if factor:
                    work[row] = [
                        work[row][j] - factor * work[column][j]
                        for j in range(2 * n)
                    ]
        return np.array(
            [
                [float(work[i][n + j]) for j in range(n)]
                for i in range(n)
            ],
            dtype=np.float64,
        )


def _extreme_case(index: int) -> np.ndarray:
    """Reproduce the submitted deterministic powers-of-two family."""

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


def _new_case(index: int) -> np.ndarray:
    """A finite matrix whose true inverse is representable.

    The first row-normalization divides ``2**exponent`` by ``2**1023`` and
    underflows to zero.  The submitted residual then checks the same lossy
    balanced matrix, so a finite wrong inverse can pass its residual gate.
    """

    exponent = NEW_EXPONENTS[index]
    sign = -1.0 if index % 2 else 1.0
    huge = 2.0**1023
    tiny = sign * (2.0**exponent)
    return np.array([[huge, tiny], [tiny, abs(tiny)]], dtype=np.float64)


def _relative_frobenius(actual: np.ndarray, reference: np.ndarray) -> float:
    scale = float(np.max(np.abs(reference)))
    if scale == 0.0:
        return 0.0 if np.array_equal(actual, reference) else float("inf")
    return float(
        np.linalg.norm((actual - reference) / scale)
        / np.linalg.norm(reference / scale)
    )


def _matrix_residuals(matrix: np.ndarray, inverse: np.ndarray) -> tuple[float, float]:
    identity = np.eye(matrix.shape[0])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        left = float(np.max(np.abs(matrix @ inverse - identity)))
        right = float(np.max(np.abs(inverse @ matrix - identity)))
    return left, right


def _evaluate_inverse(module: types.ModuleType, matrix: np.ndarray) -> dict[str, object]:
    reference = _decimal_inverse(matrix)
    row: dict[str, object] = {
        "shape": list(matrix.shape),
        "legacy_rescaling_finite": _legacy_rescaling_finite(matrix),
        "fixed_finite": False,
        "relative_frobenius_error": None,
        "equilibrated_two_sided_residual": None,
        "original_left_residual": None,
        "original_right_residual": None,
        "key_relative_error": None,
        "accepted": False,
        "error_type": None,
    }
    try:
        with _without_lapack():
            actual = module.inverse_f64(matrix)
    except Exception as exc:  # audit records the real failure class
        row["error_type"] = type(exc).__name__
        return row

    finite = bool(np.all(np.isfinite(actual)))
    relative_error = _relative_frobenius(actual, reference)
    candidate_residual = float(module._residual(matrix, actual))
    left_residual, right_residual = _matrix_residuals(matrix, actual)
    key_reference = float(reference[0, 1])
    key_relative_error = (
        abs(float(actual[0, 1]) - key_reference) / abs(key_reference)
        if key_reference != 0.0
        else (0.0 if float(actual[0, 1]) == 0.0 else float("inf"))
    )
    accepted = bool(
        finite
        and relative_error <= RELATIVE_TOLERANCE
        and candidate_residual < RESIDUAL_TOLERANCE
    )
    row.update(
        {
            "fixed_finite": finite,
            "relative_frobenius_error": relative_error,
            "equilibrated_two_sided_residual": candidate_residual,
            "original_left_residual": left_residual,
            "original_right_residual": right_residual,
            "key_relative_error": key_relative_error,
            "accepted": accepted,
        }
    )
    return row



def _candidate_row(row: dict[str, object]) -> dict[str, object]:
    """Keep only the submitted evidence fields and JSON-safe metrics."""

    keys = (
        "shape",
        "legacy_rescaling_finite",
        "fixed_finite",
        "relative_frobenius_error",
        "equilibrated_two_sided_residual",
        "accepted",
    )
    return {key: row[key] for key in keys}

def _original_evaluations(
    module: types.ModuleType,
) -> dict[str, object]:
    counterexamples = [_evaluate_inverse(module, _extreme_case(i)) for i in range(3)]
    family = [_evaluate_inverse(module, _extreme_case(i)) for i in range(FAMILY_SIZE)]
    all_rows = counterexamples + family
    max_relative = max(float(row["relative_frobenius_error"]) for row in all_rows)
    max_residual = max(
        float(row["equilibrated_two_sided_residual"]) for row in all_rows
    )
    summary = {
        "legacy_counterexample_failures": sum(
            not bool(row["legacy_rescaling_finite"]) for row in counterexamples
        ),
        "fixed_counterexamples_accepted": sum(
            bool(row["accepted"]) for row in counterexamples
        ),
        "family_accepted": sum(bool(row["accepted"]) for row in family),
        "max_relative_frobenius_error": max_relative,
        "max_equilibrated_two_sided_residual": max_residual,
        "passed": bool(
            sum(not bool(row["legacy_rescaling_finite"]) for row in counterexamples)
            == COUNTEREXAMPLE_COUNT
            and sum(bool(row["accepted"]) for row in counterexamples)
            == COUNTEREXAMPLE_COUNT
            and sum(bool(row["accepted"]) for row in family) == FAMILY_SIZE
            and max_relative <= RELATIVE_TOLERANCE
            and max_residual < RESIDUAL_TOLERANCE
        ),
    }
    return {"counterexamples": counterexamples, "family": family, "summary": summary}


def _new_evaluations(module: types.ModuleType) -> dict[str, object]:
    rows = []
    for index, exponent in enumerate(NEW_EXPONENTS):
        row = _evaluate_inverse(module, _new_case(index))
        row["index"] = index
        row["exponent"] = exponent
        row["false_accept"] = bool(
            row["fixed_finite"]
            and row["equilibrated_two_sided_residual"] is not None
            and float(row["equilibrated_two_sided_residual"]) < RESIDUAL_TOLERANCE
            and (
                row["original_left_residual"] is None
                or float(row["original_left_residual"]) > 0.5
                or row["key_relative_error"] is None
                or float(row["key_relative_error"]) > 1e-6
            )
        )
        rows.append(row)
    return {
        "rows": rows,
        "summary": {
            "cases": len(rows),
            "finite_returns": sum(bool(row["fixed_finite"]) for row in rows),
            "candidate_residual_passes": sum(
                bool(row["fixed_finite"])
                and row["equilibrated_two_sided_residual"] is not None
                and float(row["equilibrated_two_sided_residual"]) < RESIDUAL_TOLERANCE
                for row in rows
            ),
            "false_accepts": sum(bool(row["false_accept"]) for row in rows),
            "max_original_left_residual": max(
                (
                    float(row["original_left_residual"])
                    for row in rows
                    if row["original_left_residual"] is not None
                ),
                default=0.0,
            ),
            "max_key_relative_error": max(
                (
                    float(row["key_relative_error"])
                    for row in rows
                    if row["key_relative_error"] is not None
                ),
                default=0.0,
            ),
        },
    }


def _guarded_source(source: str) -> str:
    """Insert the minimal nonzero-loss guard into the submitted source."""

    residual_old = '''    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        balanced = matrix / row_scale[:, None] / column_scale[None, :]
    balanced_inverse = _rescale_matrix(
'''
    residual_new = '''    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        balanced = matrix / row_scale[:, None] / column_scale[None, :]
    if np.any((matrix != 0.0) & (balanced == 0.0)):
        return float("inf")
    balanced_inverse = _rescale_matrix(
'''
    inverse_old = '''    balanced = matrix / row_scale[:, None] / column_scale[None, :]
    augmented = torch.tensor(balanced, dtype=torch.float64, device="cpu")
'''
    inverse_new = '''    balanced = matrix / row_scale[:, None] / column_scale[None, :]
    if np.any((matrix != 0.0) & (balanced == 0.0)):
        raise RuntimeError("equilibration underflow lost nonzero matrix entries")
    augmented = torch.tensor(balanced, dtype=torch.float64, device="cpu")
'''
    if source.count(residual_old) != 1 or source.count(inverse_old) != 1:
        raise RuntimeError("candidate source does not match the audited commit")
    return source.replace(residual_old, residual_new).replace(inverse_old, inverse_new)


def _guard_patch(source: str, guarded: str) -> str:
    return "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            guarded.splitlines(keepends=True),
            fromfile="a/src/tensorlbm/linalg_safe.py",
            tofile="b/src/tensorlbm/linalg_safe.py",
        )
    )


def _mutation_specs() -> tuple[tuple[str, object], ...]:
    def source_hash(report: dict) -> None:
        report["source_sha256"] = "0" * 64

    def script_hash(report: dict) -> None:
        report["script_sha256"] = "0" * 64

    def family_matrix(report: dict) -> None:
        report["family"]["rows"][0]["matrix"][0][0] *= 2.0

    def family_error(report: dict) -> None:
        report["family"]["rows"][0]["relative_frobenius_error"] = 0.0

    def family_residual(report: dict) -> None:
        report["family"]["rows"][0]["equilibrated_two_sided_residual"] = 0.0

    def family_finite_flag(report: dict) -> None:
        report["family"]["rows"][0]["fixed_finite"] = False

    def counterexample_matrix(report: dict) -> None:
        report["counterexamples"][0]["matrix"][0][0] *= 2.0

    def counterexample_accepted(report: dict) -> None:
        report["counterexamples"][0]["accepted"] = False

    def threshold_relax(report: dict) -> None:
        report["thresholds"]["relative_frobenius_error_max"] = 1.0

    def reference_precision(report: dict) -> None:
        report["reference"]["precision_digits"] = 1

    def summary_max_zero(report: dict) -> None:
        report["summary"]["max_relative_frobenius_error"] = 0.0

    def extra_root_key(report: dict) -> None:
        report["unexpected"] = True

    return (
        ("source_hash", source_hash),
        ("script_hash", script_hash),
        ("family_matrix", family_matrix),
        ("family_error", family_error),
        ("family_residual", family_residual),
        ("family_finite_flag", family_finite_flag),
        ("counterexample_matrix", counterexample_matrix),
        ("counterexample_accepted", counterexample_accepted),
        ("threshold_relax", threshold_relax),
        ("reference_precision", reference_precision),
        ("summary_max_zero", summary_max_zero),
        ("extra_root_key", extra_root_key),
    )


def _close(actual: object, expected: object, *, rel: float = 1e-9, abs_: float = 1e-18) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_)


def _require_exact_keys(value: object, expected: set[str], path: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{path} has missing or unexpected keys")
    return value


def validate_candidate_report(
    report: object,
    candidate: types.ModuleType,
    evaluations: dict[str, object] | None = None,
) -> None:
    """Strictly rebind the submitted report to source, script and raw matrices."""

    root = _require_exact_keys(
        report,
        {
            "schema",
            "source_sha256",
            "script_sha256",
            "reference",
            "thresholds",
            "counterexamples",
            "family",
            "summary",
        },
        "root",
    )
    if root["schema"] != CANDIDATE_SCHEMA:
        raise ValueError("unexpected candidate schema")
    if root["source_sha256"] != EXPECTED_SOURCE_SHA256:
        raise ValueError("source hash is not bound to the audited commit")
    if root["script_sha256"] != EXPECTED_TOOL_SHA256:
        raise ValueError("script hash is not bound to the audited commit")
    if root["reference"] != {
        "qualification": (
            "independent 80-digit decimal equilibrated Gauss-Jordan "
            "inverse of each stored float64 matrix"
        ),
        "precision_digits": 80,
    }:
        raise ValueError("reference qualification changed")
    if root["thresholds"] != {
        "relative_frobenius_error_max": RELATIVE_TOLERANCE,
        "equilibrated_two_sided_residual_max_exclusive": RESIDUAL_TOLERANCE,
    }:
        raise ValueError("thresholds changed")

    if evaluations is None:
        evaluations = _original_evaluations(candidate)
    expected_counterexamples = evaluations["counterexamples"]
    expected_family = evaluations["family"]
    assert isinstance(expected_counterexamples, list)
    assert isinstance(expected_family, list)

    row_keys = {
        "shape",
        "matrix",
        "legacy_rescaling_finite",
        "fixed_finite",
        "relative_frobenius_error",
        "equilibrated_two_sided_residual",
        "accepted",
    }

    def check_rows(actual: object, expected: list[dict], path: str) -> list[dict]:
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path} row count changed")
        checked = []
        for index, (row, reference) in enumerate(zip(actual, expected)):
            row = _require_exact_keys(row, row_keys, f"{path}[{index}]")
            matrix = _extreme_case(index)
            if row["shape"] != list(matrix.shape):
                raise ValueError(f"{path}[{index}] shape changed")
            if row["matrix"] != matrix.tolist():
                raise ValueError(f"{path}[{index}] raw matrix changed")
            for key in ("legacy_rescaling_finite", "fixed_finite", "accepted"):
                if not isinstance(row[key], bool):
                    raise ValueError(f"{path}[{index}].{key} must be bool")
            if row["legacy_rescaling_finite"] is not reference["legacy_rescaling_finite"]:
                raise ValueError(f"{path}[{index}] legacy flag is not reproducible")
            if row["fixed_finite"] is not reference["fixed_finite"]:
                raise ValueError(f"{path}[{index}] finite flag is not reproducible")
            for key in (
                "relative_frobenius_error",
                "equilibrated_two_sided_residual",
            ):
                if not _close(row[key], reference[key]):
                    raise ValueError(f"{path}[{index}].{key} is not reproducible")
            expected_accepted = bool(
                row["fixed_finite"]
                and float(row["relative_frobenius_error"]) <= RELATIVE_TOLERANCE
                and float(row["equilibrated_two_sided_residual"]) < RESIDUAL_TOLERANCE
            )
            if row["accepted"] is not expected_accepted:
                raise ValueError(f"{path}[{index}] acceptance is inconsistent")
            checked.append(row)
        return checked

    counterexamples = check_rows(root["counterexamples"], expected_counterexamples, "counterexamples")
    family_obj = _require_exact_keys(root["family"], {"size", "accepted", "rows"}, "family")
    if family_obj["size"] != FAMILY_SIZE or isinstance(family_obj["size"], bool):
        raise ValueError("family size changed")
    family = check_rows(family_obj["rows"], expected_family, "family.rows")
    if family_obj["accepted"] != sum(bool(row["accepted"]) for row in family):
        raise ValueError("family acceptance count is inconsistent")

    all_rows = counterexamples + family
    expected_summary = {
        "legacy_counterexample_failures": sum(
            not bool(row["legacy_rescaling_finite"]) for row in counterexamples
        ),
        "fixed_counterexamples_accepted": sum(
            bool(row["accepted"]) for row in counterexamples
        ),
        "family_accepted": sum(bool(row["accepted"]) for row in family),
        "max_relative_frobenius_error": max(
            float(row["relative_frobenius_error"]) for row in all_rows
        ),
        "max_equilibrated_two_sided_residual": max(
            float(row["equilibrated_two_sided_residual"]) for row in all_rows
        ),
        "passed": True,
    }
    summary = _require_exact_keys(root["summary"], set(expected_summary), "summary")
    for key, value in expected_summary.items():
        if key == "passed":
            if summary[key] is not True:
                raise ValueError("candidate report is not marked passed")
        elif not _close(summary[key], value):
            raise ValueError(f"summary.{key} is not reproducible")


def _run_mutation_audit(
    candidate_tool: types.ModuleType,
    canonical: dict,
    candidate: types.ModuleType,
    evaluations: dict[str, object],
) -> dict[str, object]:
    rows = []
    for name, mutate in _mutation_specs():
        broken = copy.deepcopy(canonical)
        mutate(broken)
        try:
            candidate_tool.validate_report(broken)
            old_accepted = True
            old_error = None
        except Exception as exc:
            old_accepted = False
            old_error = type(exc).__name__
        try:
            validate_candidate_report(broken, candidate, evaluations)
            strict_accepted = True
            strict_error = None
        except Exception as exc:
            strict_accepted = False
            strict_error = type(exc).__name__
        rows.append(
            {
                "name": name,
                "old_validator_accepted": old_accepted,
                "old_validator_error": old_error,
                "strict_validator_accepted": strict_accepted,
                "strict_validator_error": strict_error,
            }
        )
    return {
        "canonical_strict_accepted": True,
        "rows": rows,
        "summary": {
            "mutations": len(rows),
            "old_false_accepts": sum(bool(row["old_validator_accepted"]) for row in rows),
            "strict_rejections": sum(not bool(row["strict_validator_accepted"]) for row in rows),
        },
    }


def run_audit(ref: str = CANDIDATE_REF) -> dict[str, object]:
    source = _git_show(ref, CANDIDATE_SOURCE_PATH)
    tool_source = _git_show(ref, CANDIDATE_TOOL_PATH)
    canonical = json.loads(_git_show(ref, CANDIDATE_REPORT_PATH))
    source_sha256 = _sha256_bytes(source.encode("utf-8"))
    tool_sha256 = _sha256_bytes(tool_source.encode("utf-8"))
    if source_sha256 != EXPECTED_SOURCE_SHA256 or tool_sha256 != EXPECTED_TOOL_SHA256:
        raise RuntimeError("candidate commit does not match the predeclared artifact hashes")

    candidate = _load_module(source, "candidate_linalg_safe", CANDIDATE_SOURCE_PATH)
    candidate_tool = _load_module(tool_source, "candidate_inverse_scale_tool", CANDIDATE_TOOL_PATH)
    original = _original_evaluations(candidate)
    validate_candidate_report(canonical, candidate, original)

    new_findings = _new_evaluations(candidate)
    guarded_source = _guarded_source(source)
    guarded = _load_module(guarded_source, "guarded_linalg_safe", CANDIDATE_SOURCE_PATH)
    guarded_original = _original_evaluations(guarded)
    guarded_new = _new_evaluations(guarded)
    mutation_audit = _run_mutation_audit(
        candidate_tool, canonical, candidate, original
    )

    original_summary = original["summary"]
    new_summary = new_findings["summary"]
    guarded_original_summary = guarded_original["summary"]
    guarded_new_summary = guarded_new["summary"]
    mutation_summary = mutation_audit["summary"]
    audit_passed = bool(
        original_summary["passed"]
        and original_summary["legacy_counterexample_failures"] == 3
        and original_summary["fixed_counterexamples_accepted"] == 3
        and original_summary["family_accepted"] == 100
        and new_summary["false_accepts"] == len(NEW_EXPONENTS)
        and guarded_original_summary["passed"]
        and guarded_new_summary["false_accepts"] == 0
        and guarded_new_summary["finite_returns"] == 0
        and mutation_summary["old_false_accepts"] >= 10
        and mutation_summary["strict_rejections"] == mutation_summary["mutations"]
    )
    patch = _guard_patch(source, guarded_source)
    return {
        "schema": AUDIT_SCHEMA,
        "candidate": {
            "ref": ref,
            "source_path": CANDIDATE_SOURCE_PATH,
            "source_sha256": source_sha256,
            "tool_path": CANDIDATE_TOOL_PATH,
            "tool_sha256": tool_sha256,
        },
        "reference": {
            "qualification": (
                "independent 80-digit decimal Gauss-Jordan inverse of each "
                "stored float64 matrix; original-space two-sided residuals"
            ),
            "precision_digits": 80,
            "scope": "numerical regression reference, not experimental SUBOFF data",
        },
        "thresholds": {
            "relative_frobenius_error_max": RELATIVE_TOLERANCE,
            "equilibrated_two_sided_residual_max_exclusive": RESIDUAL_TOLERANCE,
            "original_left_residual_false_accept_min": 0.5,
            "key_relative_error_false_accept_min": 1e-6,
        },
        "original_reproduction": {
            "summary": original_summary,
            "counterexamples": [
                _candidate_row(row) for row in original["counterexamples"]
            ],
            "family": [_candidate_row(row) for row in original["family"]],
        },
        "new_findings": new_findings,
        "guard_patch": {
            "sha256": _sha256_bytes(patch.encode("utf-8")),
            "summary": {
                "original_passed": guarded_original_summary["passed"],
                "original_family_accepted": guarded_original_summary["family_accepted"],
                "original_counterexamples_accepted": guarded_original_summary[
                    "fixed_counterexamples_accepted"
                ],
                "new_cases_rejected": len(NEW_EXPONENTS)
                - guarded_new_summary["finite_returns"],
                "new_false_accepts": guarded_new_summary["false_accepts"],
            },
        },
        "evidence_gate": mutation_audit,
        "independence_limitations": [
            "The candidate source and evidence tool were executed from the fixed git object.",
            "The decimal reference and original-space residuals were recomputed independently.",
            "No remote no-LAPACK wheel or production SUBOFF run was performed.",
            "The guard is a fail-closed proposal; it rejects the new valid matrices rather than proving a complete inversion algorithm.",
        ],
        "checks_not_run": [
            "remote no-LAPACK wheel smoke",
            "full repository test suite",
            "production SUBOFF C_T run",
            "independent engineering acceptance",
        ],
        "disposition": DISPOSITION,
        "summary": {
            "audit_passed": audit_passed,
            "original_legacy_failures": original_summary["legacy_counterexample_failures"],
            "original_fixed_accepted": original_summary["fixed_counterexamples_accepted"],
            "original_family_accepted": original_summary["family_accepted"],
            "new_false_accepts": new_summary["false_accepts"],
            "new_max_original_left_residual": new_summary["max_original_left_residual"],
            "new_max_key_relative_error": new_summary["max_key_relative_error"],
            "guard_new_rejections": len(NEW_EXPONENTS)
            - guarded_new_summary["finite_returns"],
            "guard_new_false_accepts": guarded_new_summary["false_accepts"],
            "old_validator_false_accepts": mutation_summary["old_false_accepts"],
            "strict_validator_rejections": mutation_summary["strict_rejections"],
        },
    }


def validate_audit_report(report: object) -> None:
    root = _require_exact_keys(
        report,
        {
            "schema",
            "candidate",
            "reference",
            "thresholds",
            "original_reproduction",
            "new_findings",
            "guard_patch",
            "evidence_gate",
            "independence_limitations",
            "checks_not_run",
            "disposition",
            "summary",
        },
        "root",
    )
    if root["schema"] != AUDIT_SCHEMA or root["disposition"] != DISPOSITION:
        raise ValueError("audit schema or disposition changed")
    if root["candidate"] != {
        "ref": CANDIDATE_REF,
        "source_path": CANDIDATE_SOURCE_PATH,
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "tool_path": CANDIDATE_TOOL_PATH,
        "tool_sha256": EXPECTED_TOOL_SHA256,
    }:
        raise ValueError("candidate identity changed")
    summary = root["summary"]
    expected = {
        "audit_passed": True,
        "original_legacy_failures": 3,
        "original_fixed_accepted": 3,
        "original_family_accepted": 100,
        "new_false_accepts": 12,
        "guard_new_rejections": 12,
        "guard_new_false_accepts": 0,
        "old_validator_false_accepts": 12,
        "strict_validator_rejections": 12,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"summary.{key} changed")
    if float(summary["new_max_original_left_residual"]) < 0.5:
        raise ValueError("new counterexamples do not show a material original-space residual")
    if float(summary["new_max_key_relative_error"]) <= 1e-6:
        raise ValueError("new counterexamples do not show a wrong key inverse element")
    findings = root["new_findings"]
    if findings["summary"]["false_accepts"] != len(NEW_EXPONENTS):
        raise ValueError("new finding count changed")
    if root["guard_patch"]["summary"] != {
        "original_passed": True,
        "original_family_accepted": 100,
        "original_counterexamples_accepted": 3,
        "new_cases_rejected": 12,
        "new_false_accepts": 0,
    }:
        raise ValueError("guard patch summary changed")
    evidence = root["evidence_gate"]
    if evidence["summary"] != {
        "mutations": 12,
        "old_false_accepts": 12,
        "strict_rejections": 12,
    }:
        raise ValueError("evidence mutation summary changed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default=CANDIDATE_REF)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", nargs="?", const="__new__")
    parser.add_argument("--emit-patch", type=Path)
    args = parser.parse_args()

    if args.check and args.check != "__new__":
        report = json.loads(Path(args.check).read_text(encoding="utf-8"))
        validate_audit_report(report)
        print(json.dumps(report["summary"], sort_keys=True))
        return 0

    report = run_audit(args.ref)
    if args.emit_patch:
        args.emit_patch.parent.mkdir(parents=True, exist_ok=True)
        args.emit_patch.write_text(_guard_patch_for_ref(args.ref), encoding="utf-8")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    validate_audit_report(report)
    print(json.dumps(report["summary"], sort_keys=True))
    return 0 if report["summary"]["audit_passed"] else 1


def _guard_patch_for_ref(ref: str) -> str:
    source = _git_show(ref, CANDIDATE_SOURCE_PATH)
    return _guard_patch(source, _guarded_source(source))


if __name__ == "__main__":
    raise SystemExit(main())
