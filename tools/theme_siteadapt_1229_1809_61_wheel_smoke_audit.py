"""Adversarially audit the TensorLBM torch-wheel smoke report contract.

The subject suite is executed for real.  A fixed set of coherent report
mutations is then replayed against both the subject validator and the stricter
independent validator in this file.  No solver result is replaced by a mock.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SUBJECT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
SUBJECT_DOC = ROOT / "docs" / "theme_siteadapt_1229_1625_80_wheel_smoke.md"
SUBJECT_TEST = ROOT / "tests" / "test_theme_siteadapt_1229_1625_80_wheel_smoke.py"
AUDIT_SCHEMA_VERSION = "1.0"
AUDIT_SUITE = "tensorlbm.torch_wheel_smoke.adversarial_audit"
MUTATION_COUNT = 24

_SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1229_1625_80_wheel_smoke_subject", SUBJECT_PATH
)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover - repository invariant
    raise RuntimeError("cannot load the subject wheel-smoke suite")
SUBJECT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(SUBJECT)


def _row(report: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in report["checks"] if item["name"] == name)


def _env_torch_version(report: dict[str, Any]) -> None:
    report["environment"]["torch_version"] = "0.0.0"


def _env_tensorlbm_version(report: dict[str, Any]) -> None:
    report["environment"]["tensorlbm_version"] = "0.0.0"


def _env_thread_count(report: dict[str, Any]) -> None:
    report["environment"]["torch_num_threads"] = 2


def _import_thread_count(report: dict[str, Any]) -> None:
    _row(report, "import")["metrics"]["torch_num_threads"] = 2


def _import_torch_version(report: dict[str, Any]) -> None:
    _row(report, "import")["metrics"]["torch_version"] = "0.0.0"


def _linalg_vacuous_pass(report: dict[str, Any]) -> None:
    _row(report, "linalg")["metrics"].update(
        matrix_size=0, rank=0, inverse_residual_max=0.0
    )


def _linalg_tolerance_inflation(report: dict[str, Any]) -> None:
    _row(report, "linalg")["metrics"]["tolerance"] = 1.0


def _linalg_boolean_dimensions(report: dict[str, Any]) -> None:
    _row(report, "linalg")["metrics"].update(matrix_size=True, rank=True)


def _linalg_string_residual(report: dict[str, Any]) -> None:
    _row(report, "linalg")["metrics"]["inverse_residual_max"] = "0"


def _gemm_zero_shape(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["shape"] = [0, 0, 0]


def _gemm_dtype_downgrade(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["dtype"] = "float32"


def _gemm_tolerance_inflation(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["tolerance"] = 1.0


def _gemm_string_error(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["relative_max_error"] = "0"


def _gemm_negative_absolute_error(report: dict[str, Any]) -> None:
    _row(report, "gemm")["metrics"]["absolute_max_error"] = -1.0


def _single_step_zero_grid(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["grid"] = [0, 0]


def _single_step_zero_tau(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["tau"] = 0.0


def _single_step_tolerance_inflation(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["tolerance"] = 1.0


def _single_step_mass_inconsistency(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"].update(
        mass_before=1.0, mass_after=2.0, mass_relative_drift=0.0
    )


def _single_step_negative_population(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["min_population"] = -1.0


def _single_step_string_drift(report: dict[str, Any]) -> None:
    _row(report, "single_step")["metrics"]["mass_relative_drift"] = "0"


def _total_duration_zero(report: dict[str, Any]) -> None:
    report["duration_s"] = 0.0


def _invalid_timestamps(report: dict[str, Any]) -> None:
    report["started_at"] = "not-a-time"
    report["finished_at"] = "also-bad"


def _boolean_total_duration(report: dict[str, Any]) -> None:
    report["duration_s"] = True


def _boolean_check_duration(report: dict[str, Any]) -> None:
    _row(report, "gemm")["duration_s"] = True


@dataclass(frozen=True)
class Mutation:
    identifier: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any]], None]


MUTATIONS: tuple[Mutation, ...] = (
    Mutation("env_torch_version_drift", "high", "top-level torch version drifts from import evidence", _env_torch_version),
    Mutation("env_tensorlbm_version_drift", "high", "top-level TensorLBM version drifts from import evidence", _env_tensorlbm_version),
    Mutation("env_thread_count_drift", "medium", "top-level thread count drifts from import evidence", _env_thread_count),
    Mutation("import_thread_count_drift", "medium", "import thread count drifts from top-level environment", _import_thread_count),
    Mutation("import_torch_version_drift", "high", "import torch version drifts from top-level environment", _import_torch_version),
    Mutation("linalg_vacuous_pass", "high", "zero-size matrix is reported as a full-rank linalg pass", _linalg_vacuous_pass),
    Mutation("linalg_tolerance_inflation", "high", "reported linalg tolerance is inflated to 1.0", _linalg_tolerance_inflation),
    Mutation("linalg_boolean_dimensions", "medium", "boolean values masquerade as matrix rank and size", _linalg_boolean_dimensions),
    Mutation("linalg_string_residual", "medium", "string residual is coerced to a number", _linalg_string_residual),
    Mutation("gemm_zero_shape", "high", "zero-shape GEMM is reported as the required FP64 check", _gemm_zero_shape),
    Mutation("gemm_dtype_downgrade", "high", "GEMM dtype is downgraded from float64 to float32", _gemm_dtype_downgrade),
    Mutation("gemm_tolerance_inflation", "high", "reported GEMM tolerance is inflated to 1.0", _gemm_tolerance_inflation),
    Mutation("gemm_string_error", "medium", "string GEMM error is coerced to a number", _gemm_string_error),
    Mutation("gemm_negative_absolute_error", "medium", "negative absolute GEMM error is accepted", _gemm_negative_absolute_error),
    Mutation("single_step_zero_grid", "high", "zero-grid single step is reported as the required check", _single_step_zero_grid),
    Mutation("single_step_zero_tau", "high", "zero relaxation time is reported as tau=0.8", _single_step_zero_tau),
    Mutation("single_step_tolerance_inflation", "high", "reported single-step tolerance is inflated to 1.0", _single_step_tolerance_inflation),
    Mutation("single_step_mass_inconsistency", "high", "mass values imply drift 1.0 while reported drift is zero", _single_step_mass_inconsistency),
    Mutation("single_step_negative_population", "high", "negative minimum population is reported as a pass", _single_step_negative_population),
    Mutation("single_step_string_drift", "medium", "string mass drift is coerced to a number", _single_step_string_drift),
    Mutation("total_duration_zero", "medium", "total duration is smaller than the sum of check durations", _total_duration_zero),
    Mutation("invalid_timestamps", "medium", "timestamps are not parseable UTC instants", _invalid_timestamps),
    Mutation("boolean_total_duration", "medium", "boolean masquerades as total duration", _boolean_total_duration),
    Mutation("boolean_check_duration", "medium", "boolean masquerades as a check duration", _boolean_check_duration),
)

if len(MUTATIONS) != MUTATION_COUNT:  # pragma: no cover - repository invariant
    raise RuntimeError("mutation count drift")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value)


def _integer(value: Any) -> bool:
    return type(value) is int


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_timestamp(value: Any, field: str) -> datetime:
    _require(_nonempty_string(value), f"{field} must be a non-empty string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    _require(parsed.tzinfo is not None, f"{field} must include a timezone")
    return parsed


def _validate_metrics_schema(name: str, metrics: dict[str, Any]) -> None:
    expected = {
        "import": {
            "python_version", "torch_version", "numpy_version",
            "tensorlbm_version", "torch_num_threads", "public_api_ok",
            "public_api_symbols",
        },
        "linalg": {
            "matrix_size", "rank", "inverse_residual_max",
            "torch_linalg_inv_available", "numpy_linalg_inv_available",
            "tolerance",
        },
        "gemm": {
            "shape", "dtype", "absolute_max_error", "relative_max_error",
            "tolerance", "finite",
        },
        "single_step": {
            "grid", "tau", "mass_before", "mass_after", "mass_relative_drift",
            "reference_max_abs_error", "min_population", "finite", "tolerance",
        },
    }
    _require(set(metrics) == expected[name], f"{name} metrics fields")


def _validate_pass_metrics(name: str, metrics: dict[str, Any]) -> None:
    _validate_metrics_schema(name, metrics)
    tolerance = SUBJECT.NUMERICAL_TOLERANCE
    if name == "import":
        for key in ("python_version", "torch_version", "numpy_version", "tensorlbm_version"):
            _require(_nonempty_string(metrics[key]), f"import.{key}")
        _require(_integer(metrics["torch_num_threads"]) and metrics["torch_num_threads"] >= 1, "import.torch_num_threads")
        _require(metrics["public_api_ok"] is True, "import.public_api_ok")
        _require(
            metrics["public_api_symbols"]
            == ["equilibrium", "macroscopic", "collide_bgk", "stream"],
            "import.public_api_symbols",
        )
    elif name == "linalg":
        _require(_integer(metrics["matrix_size"]) and metrics["matrix_size"] == 8, "linalg.matrix_size")
        _require(_integer(metrics["rank"]) and metrics["rank"] == 8, "linalg.rank")
        _require(
            _float(metrics["inverse_residual_max"])
            and 0.0 <= metrics["inverse_residual_max"] <= tolerance,
            "linalg.inverse_residual_max",
        )
        _require(type(metrics["torch_linalg_inv_available"]) is bool, "linalg.torch_linalg_inv_available")
        _require(type(metrics["numpy_linalg_inv_available"]) is bool, "linalg.numpy_linalg_inv_available")
        _require(_float(metrics["tolerance"]) and metrics["tolerance"] == tolerance, "linalg.tolerance")
    elif name == "gemm":
        _require(metrics["shape"] == [16, 19, 13], "gemm.shape")
        _require(all(_integer(item) for item in metrics["shape"]), "gemm.shape types")
        _require(metrics["dtype"] == "float64", "gemm.dtype")
        _require(
            _float(metrics["absolute_max_error"]) and metrics["absolute_max_error"] >= 0.0,
            "gemm.absolute_max_error",
        )
        _require(
            _float(metrics["relative_max_error"])
            and 0.0 <= metrics["relative_max_error"] <= tolerance,
            "gemm.relative_max_error",
        )
        _require(_float(metrics["tolerance"]) and metrics["tolerance"] == tolerance, "gemm.tolerance")
        _require(metrics["finite"] is True, "gemm.finite")
    else:
        _require(metrics["grid"] == [16, 16], "single_step.grid")
        _require(all(_integer(item) for item in metrics["grid"]), "single_step.grid types")
        _require(_float(metrics["tau"]) and metrics["tau"] == 0.8, "single_step.tau")
        for key in ("mass_before", "mass_after"):
            _require(_float(metrics[key]) and metrics[key] > 0.0, f"single_step.{key}")
        drift = metrics["mass_relative_drift"]
        _require(_float(drift) and 0.0 <= drift <= tolerance, "single_step.mass_relative_drift")
        expected_drift = abs(metrics["mass_after"] - metrics["mass_before"]) / abs(metrics["mass_before"])
        _require(
            abs(drift - expected_drift) <= 1e-15,
            "single_step.mass_relative_drift consistency",
        )
        _require(
            _float(metrics["reference_max_abs_error"])
            and 0.0 <= metrics["reference_max_abs_error"] <= tolerance,
            "single_step.reference_max_abs_error",
        )
        _require(
            _float(metrics["min_population"]) and metrics["min_population"] > 0.0,
            "single_step.min_population",
        )
        _require(_float(metrics["tolerance"]) and metrics["tolerance"] == tolerance, "single_step.tolerance")
        _require(metrics["finite"] is True, "single_step.finite")


def _validate_error(error: Any, field: str) -> None:
    _require(isinstance(error, dict), f"{field} must be an object")
    _require(set(error) == {"type", "message"}, f"{field} fields")
    _require(_nonempty_string(error["type"]), f"{field}.type")
    message = error["message"]
    _require(_nonempty_string(message), f"{field}.message")
    _require(len(message) <= 300 and "\n" not in message and "\r" not in message, f"{field}.message shape")
    for marker in ("/root/", "/home/", "/tmp/", "/workspace/", str(Path.cwd()), str(Path.home())):
        _require(marker not in message, f"{field}.message contains an unredacted path")


def validate_report_strict(report: dict[str, Any]) -> None:
    """Validate the subject contract plus provenance and consistency invariants."""

    SUBJECT.validate_report(report)
    _require(type(report["duration_s"]) in (int, float), "duration_s type")
    started = _parse_timestamp(report["started_at"], "started_at")
    finished = _parse_timestamp(report["finished_at"], "finished_at")
    _require(finished >= started, "finished_at must not precede started_at")

    environment = report["environment"]
    _require(
        _integer(environment["torch_num_threads"]) or environment["torch_num_threads"] is None,
        "environment.torch_num_threads type",
    )
    if environment["torch_num_threads"] is not None:
        _require(environment["torch_num_threads"] >= 1, "environment.torch_num_threads")

    checks = report["checks"]
    for expected_name, row in zip(SUBJECT.CHECK_NAMES, checks, strict=True):
        _require(type(row["duration_s"]) in (int, float), f"{expected_name}.duration_s type")
        if row["status"] == "PASS":
            _validate_pass_metrics(expected_name, row["metrics"])
        elif row["status"] == "FAIL":
            _validate_error(row["error"], f"{expected_name}.error")
        else:
            _require(row["duration_s"] == 0.0, f"{expected_name}.duration_s")
            _require(row["reason"] == "import check failed", f"{expected_name}.reason")

    total_check_duration = sum(row["duration_s"] for row in checks)
    _require(
        report["duration_s"] + 1e-12 >= total_check_duration,
        "duration_s must cover the sum of check durations",
    )

    import_row = checks[0]
    if import_row["status"] == "PASS":
        for key in environment:
            _require(environment[key] == import_row["metrics"][key], f"environment.{key} provenance")
    else:
        _require(all(value is None for value in environment.values()), "environment must be empty after import failure")


def _old_validator_result(report: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        SUBJECT.validate_report(report)
    except Exception as exc:  # the audit records the subject's actual behavior
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _strict_validator_result(report: dict[str, Any]) -> tuple[bool, str | None]:
    try:
        validate_report_strict(report)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def _subject_identity() -> dict[str, Any]:
    paths = (SUBJECT_PATH, SUBJECT_TEST, SUBJECT_DOC)
    relative_paths = [path.relative_to(ROOT).as_posix() for path in paths]
    subject_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", *relative_paths],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()
    return {
        "commit": subject_commit,
        "files": {
            path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
        "suite": SUBJECT.SUITE_NAME,
        "schema_version": SUBJECT.SCHEMA_VERSION,
    }


def run_audit() -> dict[str, Any]:
    """Run the real subject suite and replay all predeclared mutations."""

    baseline = SUBJECT.run_suite()
    validate_report_strict(baseline)
    rows: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        changed = copy.deepcopy(baseline)
        mutation.apply(changed)
        old_accepted, old_error = _old_validator_result(changed)
        strict_accepted, strict_error = _strict_validator_result(changed)
        rows.append(
            {
                "id": mutation.identifier,
                "severity": mutation.severity,
                "description": mutation.description,
                "old_validator_accepted": old_accepted,
                "old_validator_error": old_error,
                "strict_validator_accepted": strict_accepted,
                "strict_validator_error": strict_error,
            }
        )
    old_accepted_count = sum(row["old_validator_accepted"] for row in rows)
    strict_rejected_count = sum(not row["strict_validator_accepted"] for row in rows)
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "suite": AUDIT_SUITE,
        "subject": _subject_identity(),
        "baseline": baseline,
        "mutations": rows,
        "summary": {
            "baseline_overall": baseline["summary"]["overall"],
            "baseline_passed": baseline["summary"]["passed"],
            "mutation_count": len(rows),
            "old_accepted_count": old_accepted_count,
            "old_acceptance_rate": old_accepted_count / len(rows),
            "strict_rejected_count": strict_rejected_count,
            "all_strict_rejected": strict_rejected_count == len(rows),
        },
    }


def validate_evidence(evidence: dict[str, Any]) -> None:
    """Validate the audit artifact without trusting its summary counts."""

    _require(isinstance(evidence, dict), "evidence must be an object")
    _require(evidence.get("schema_version") == AUDIT_SCHEMA_VERSION, "schema_version")
    _require(evidence.get("suite") == AUDIT_SUITE, "suite")
    validate_report_strict(evidence["baseline"])
    rows = evidence["mutations"]
    _require(isinstance(rows, list) and len(rows) == MUTATION_COUNT, "mutation count")
    _require([row["id"] for row in rows] == [item.identifier for item in MUTATIONS], "mutation order")
    for row in rows:
        _require(type(row["old_validator_accepted"]) is bool, "old_validator_accepted type")
        _require(type(row["strict_validator_accepted"]) is bool, "strict_validator_accepted type")
        _require(row["strict_validator_accepted"] is False, "strict validator accepted a mutation")
    expected_summary = {
        "baseline_overall": evidence["baseline"]["summary"]["overall"],
        "baseline_passed": evidence["baseline"]["summary"]["passed"],
        "mutation_count": len(rows),
        "old_accepted_count": sum(row["old_validator_accepted"] for row in rows),
        "old_acceptance_rate": sum(row["old_validator_accepted"] for row in rows) / len(rows),
        "strict_rejected_count": sum(not row["strict_validator_accepted"] for row in rows),
        "all_strict_rejected": all(not row["strict_validator_accepted"] for row in rows),
    }
    _require(evidence["summary"] == expected_summary, "summary")


def _stable_baseline(report: dict[str, Any]) -> dict[str, Any]:
    stable = copy.deepcopy(report)
    stable.pop("started_at")
    stable.pop("finished_at")
    stable.pop("duration_s")
    for row in stable["checks"]:
        row.pop("duration_s")
    return stable


def check_evidence(path: Path) -> dict[str, Any]:
    """Re-run the audit and compare all stable claims with a saved artifact."""

    evidence = json.loads(path.read_text(encoding="utf-8"))
    validate_evidence(evidence)
    fresh = run_audit()
    mismatches: list[str] = []
    if evidence["subject"] != fresh["subject"]:
        mismatches.append("subject identity")
    if evidence["summary"] != fresh["summary"]:
        mismatches.append("summary")
    if _stable_baseline(evidence["baseline"]) != _stable_baseline(fresh["baseline"]):
        mismatches.append("baseline")
    old_ids = [row["id"] for row in evidence["mutations"]]
    fresh_ids = [row["id"] for row in fresh["mutations"]]
    if old_ids != fresh_ids:
        mismatches.append("mutation ids")
    for saved, current in zip(evidence["mutations"], fresh["mutations"], strict=True):
        for key in ("old_validator_accepted", "strict_validator_accepted"):
            if saved[key] != current[key]:
                mismatches.append(f"{saved['id']}.{key}")
    return {
        "ok": not mismatches,
        "evidence": path.as_posix(),
        "mismatches": mismatches,
        "checked_mutations": len(fresh["mutations"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the audit JSON to this path")
    parser.add_argument("--check", type=Path, help="re-run and compare against saved evidence")
    args = parser.parse_args(argv)
    if args.check is not None:
        result = check_evidence(args.check)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0 if result["ok"] else 1
    result = run_audit()
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return 0 if result["summary"]["all_strict_rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
