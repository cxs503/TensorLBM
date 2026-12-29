"""Independent, fail-closed evidence audit for the X84 nested-AMR report.

The X84 command-line ``--check`` mode recomputes a report and prints its
summary, but it does not read or compare the saved JSON artifact.  This tool
closes that evidence gap: it recomputes all eight X84 cases, validates the
archive structurally and semantically, requires exact field-wise equality,
and runs a predeclared artifact-mutation campaign.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

TOOLS = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "src", TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import x84_nested_global_conservation as x84  # noqa: E402

SCHEMA = "x90.x84_evidence_audit.v1"
ARTIFACT = Path("docs/suboff_accuracy/X84_nested_global_conservation.json")
X84_TOOL = Path("tools/suboff_accuracy/x84_nested_global_conservation.py")
RUNTIME = Path("src/tensorlbm/static_block_amr.py")
D3Q27 = Path("src/tensorlbm/d3q27.py")
REFINEMENT = Path("src/tensorlbm/refinement.py")
SELF = Path("tools/suboff_accuracy/x90_x84_evidence_audit.py")
EXPECTED_TOP_LEVEL = {
    "schema",
    "scope",
    "parameters",
    "negative_control",
    "cases",
    "summary",
}
EXPECTED_SCOPE = {
    "solver_run": True,
    "remote_run": False,
    "suboff_ct_claim": False,
    "stationarity": "not_applicable_no_force_history",
    "description": (
        "Periodic micro-field global conservation only; no hull, force "
        "coefficient, or experimental comparison."
    ),
}
EXPECTED_PARAMETERS = {
    "steps": 20,
    "root_size": 8,
    "workers": 4,
    "refinement_ratio": 2,
    "collision": "D3Q27 MRT",
    "streaming": "periodic",
    "thresholds": {"float64": 1.0e-10, "float32": 1.0e-5},
}
EXPECTED_CASE_ORDER = tuple(
    (levels, dtype)
    for levels in (1, 2, 3, 4)
    for dtype in ("float64", "float32")
)
CASE_KEYS = {
    "levels",
    "dtype",
    "root_shape",
    "allocated_shapes",
    "steps",
    "tau_by_level",
    "threshold",
    "initial_moments",
    "final_moments",
    "max_relative_drift",
    "max_relative_drift_all",
    "minimum_population",
    "finite",
    "positive",
    "pass",
    "ledger_summary",
    "per_step",
}
STEP_KEYS = {
    "step",
    "moments",
    "relative_drift",
    "ledger_residual_max_abs",
    "minimum_population",
    "finite",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(value: Any) -> str:
    data = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(data)


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_artifact(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("artifact root must be a JSON object")
    return value


def _finite_json(value: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float):
        if not math.isfinite(value):
            errors.append(f"{path}: non-finite float")
    elif isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                errors.append(f"{path}: non-string object key")
            errors.extend(_finite_json(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            errors.extend(_finite_json(item, f"{path}[{index}]"))
    return errors


def _first_difference(left: Any, right: Any, path: str = "$") -> str | None:
    """Return the first type-sensitive difference between two JSON values."""

    if type(left) is not type(right):
        return f"{path}: type {type(left).__name__} != {type(right).__name__}"
    if isinstance(left, dict):
        if set(left) != set(right):
            only_left = sorted(set(left) - set(right))
            only_right = sorted(set(right) - set(left))
            return f"{path}: keys differ (left-only={only_left}, right-only={only_right})"
        for key in sorted(left):
            difference = _first_difference(left[key], right[key], f"{path}.{key}")
            if difference is not None:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} != {len(right)}"
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            difference = _first_difference(left_item, right_item, f"{path}[{index}]")
            if difference is not None:
                return difference
        return None
    if left != right:
        return f"{path}: {left!r} != {right!r}"
    return None


def _validate_case(case: Any, index: int, errors: list[str]) -> None:
    path = f"$.cases[{index}]"
    if not isinstance(case, dict):
        errors.append(f"{path}: case must be an object")
        return
    if set(case) != CASE_KEYS:
        errors.append(f"{path}: case keys differ from v1 contract")
    expected_levels, expected_dtype = EXPECTED_CASE_ORDER[index]
    if case.get("levels") != expected_levels:
        errors.append(f"{path}.levels: expected {expected_levels}")
    if case.get("dtype") != expected_dtype:
        errors.append(f"{path}.dtype: expected {expected_dtype}")
    if case.get("steps") != 20:
        errors.append(f"{path}.steps: expected 20")
    expected_threshold = EXPECTED_PARAMETERS["thresholds"][expected_dtype]
    if case.get("threshold") != expected_threshold:
        errors.append(f"{path}.threshold: expected {expected_threshold}")
    if case.get("root_shape") != [8, 8, 8]:
        errors.append(f"{path}.root_shape: expected [8, 8, 8]")

    per_step = case.get("per_step")
    if not isinstance(per_step, list) or len(per_step) != 20:
        errors.append(f"{path}.per_step: expected 20 records")
        return
    for step_index, row in enumerate(per_step, start=1):
        row_path = f"{path}.per_step[{step_index - 1}]"
        if not isinstance(row, dict) or set(row) != STEP_KEYS:
            errors.append(f"{row_path}: step keys differ from v1 contract")
            continue
        if row.get("step") != step_index:
            errors.append(f"{row_path}.step: expected {step_index}")
        if row.get("finite") is not True:
            errors.append(f"{row_path}.finite: expected true")
        if not isinstance(row.get("minimum_population"), (int, float)) or row[
            "minimum_population"
        ] <= 0.0:
            errors.append(f"{row_path}.minimum_population: expected positive number")

    if isinstance(per_step[-1], dict):
        if case.get("final_moments") != per_step[-1].get("moments"):
            errors.append(f"{path}.final_moments: must equal final per-step moments")
    step_populations = [
        row.get("minimum_population")
        for row in per_step
        if isinstance(row, dict)
        and isinstance(row.get("minimum_population"), (int, float))
    ]
    if len(step_populations) == 20:
        case_minimum = case.get("minimum_population")
        if not isinstance(case_minimum, (int, float)) or case_minimum <= 0.0:
            errors.append(f"{path}.minimum_population: expected positive number")
        elif case_minimum > min(step_populations):
            errors.append(f"{path}.minimum_population: exceeds observed per-step minimum")
        if case.get("positive") is not (
            isinstance(case_minimum, (int, float)) and case_minimum > 0.0
        ):
            errors.append(f"{path}.positive: inconsistent with case minimum population")
    if case.get("finite") is not all(
        row.get("finite") is True for row in per_step if isinstance(row, dict)
    ):
        errors.append(f"{path}.finite: inconsistent with per-step finite flags")
    if isinstance(case.get("max_relative_drift"), dict):
        for key in ("mass", "px", "py", "pz"):
            values = [
                row.get("relative_drift", {}).get(key)
                for row in per_step
                if isinstance(row, dict) and isinstance(row.get("relative_drift"), dict)
            ]
            if len(values) == 20 and case["max_relative_drift"].get(key) != max(values):
                errors.append(f"{path}.max_relative_drift.{key}: not per-step maximum")
        component_values = list(case["max_relative_drift"].values())
        if not component_values or not all(
            isinstance(item, (int, float)) for item in component_values
        ):
            errors.append(f"{path}.max_relative_drift: components must be numeric")
        elif case.get("max_relative_drift_all") != max(component_values):
            errors.append(f"{path}.max_relative_drift_all: not component maximum")

    finite = case.get("finite")
    positive = case.get("positive")
    maximum = case.get("max_relative_drift_all")
    expected_pass = bool(
        finite is True
        and positive is True
        and isinstance(maximum, (int, float))
        and maximum <= expected_threshold
    )
    if case.get("pass") is not expected_pass:
        errors.append(f"{path}.pass: inconsistent with finite/positive/drift gate")


def validate_artifact(
    artifact: Any,
    recomputed: dict[str, Any] | None = None,
) -> list[str]:
    """Return all contract violations; an empty list means valid evidence."""

    errors = _finite_json(artifact)
    if not isinstance(artifact, dict):
        return errors + ["$: artifact root must be an object"]
    if set(artifact) != EXPECTED_TOP_LEVEL:
        errors.append("$: top-level keys differ from v1 contract")
    if artifact.get("schema") != x84.SCHEMA:
        errors.append("$.schema: expected X84 v1 schema")
    if artifact.get("scope") != EXPECTED_SCOPE:
        errors.append("$.scope: does not match the frozen no-C_T micro-run scope")
    if artifact.get("parameters") != EXPECTED_PARAMETERS:
        errors.append("$.parameters: does not match the frozen 8-case configuration")

    control = artifact.get("negative_control")
    expected_control = x84.negative_control()
    if control != expected_control:
        errors.append("$.negative_control: does not match independent reconstruction")

    cases = artifact.get("cases")
    if not isinstance(cases, list) or len(cases) != 8:
        errors.append("$.cases: expected exactly 8 cases")
    else:
        for index, case in enumerate(cases):
            _validate_case(case, index, errors)

    summary = artifact.get("summary")
    if not isinstance(summary, dict):
        errors.append("$.summary: expected object")
    elif isinstance(cases, list) and len(cases) == 8 and all(
        isinstance(case, dict) for case in cases
    ):
        float64_drifts = [
            case["max_relative_drift_all"]
            for case in cases
            if case.get("dtype") == "float64"
            and isinstance(case.get("max_relative_drift_all"), (int, float))
        ]
        float32_drifts = [
            case["max_relative_drift_all"]
            for case in cases
            if case.get("dtype") == "float32"
            and isinstance(case.get("max_relative_drift_all"), (int, float))
        ]
        populations = [
            case["minimum_population"]
            for case in cases
            if isinstance(case.get("minimum_population"), (int, float))
        ]
        if len(float64_drifts) != 4 or len(float32_drifts) != 4 or len(populations) != 8:
            errors.append("$.summary: insufficient numeric case fields")
        else:
            expected_summary = {
                "n_cases": 8,
                "n_pass": sum(bool(case.get("pass")) for case in cases),
                "overall_pass": bool(
                    all(bool(case.get("pass")) for case in cases)
                    and isinstance(control, dict)
                    and control.get("pass") is True
                ),
                "worst_float64_relative_drift": max(float64_drifts),
                "worst_float32_relative_drift": max(float32_drifts),
                "minimum_population": min(populations),
            }
            if summary != expected_summary:
                errors.append("$.summary: inconsistent with case and negative-control fields")

    if recomputed is not None:
        difference = _first_difference(artifact, recomputed)
        if difference is not None:
            errors.append(f"exact recomputation mismatch: {difference}")
    return errors


def _set_path(value: Any, path: tuple[Any, ...], replacement: Any) -> None:
    current = value
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = replacement


def _swap_first_cases(value: dict[str, Any]) -> None:
    value["cases"][0], value["cases"][1] = value["cases"][1], value["cases"][0]


Mutation = tuple[str, Callable[[dict[str, Any]], None]]


def mutation_specs() -> tuple[Mutation, ...]:
    """The 24 mutation classes predeclared before the audit run."""

    return (
        ("schema", lambda v: _set_path(v, ("schema",), "x84.wrong.v1")),
        ("solver_scope", lambda v: _set_path(v, ("scope", "solver_run"), False)),
        ("ct_scope", lambda v: _set_path(v, ("scope", "suboff_ct_claim"), True)),
        ("steps", lambda v: _set_path(v, ("parameters", "steps"), 19)),
        ("workers", lambda v: _set_path(v, ("parameters", "workers"), 1)),
        (
            "dtype_threshold",
            lambda v: _set_path(v, ("parameters", "thresholds", "float64"), 1.0e-6),
        ),
        ("control_mass", lambda v: _set_path(v, ("negative_control", "mass"), 1.0e-3)),
        (
            "control_momentum",
            lambda v: _set_path(v, ("negative_control", "momentum", 0), 0.0),
        ),
        (
            "control_mass_only_gate",
            lambda v: _set_path(v, ("negative_control", "mass_only_pass"), False),
        ),
        (
            "control_momentum_gate",
            lambda v: _set_path(v, ("negative_control", "momentum_aware_pass"), True),
        ),
        ("case_count", lambda v: _set_path(v, ("summary", "n_cases"), 7)),
        ("pass_count", lambda v: _set_path(v, ("summary", "n_pass"), 7)),
        ("overall_pass", lambda v: _set_path(v, ("summary", "overall_pass"), False)),
        (
            "worst_drift",
            lambda v: _set_path(
                v, ("summary", "worst_float64_relative_drift"), 9.999e-1
            ),
        ),
        ("case_order", _swap_first_cases),
        ("case_levels", lambda v: _set_path(v, ("cases", 0, "levels"), 4)),
        ("case_dtype", lambda v: _set_path(v, ("cases", 0, "dtype"), "float32")),
        ("case_pass", lambda v: _set_path(v, ("cases", 0, "pass"), False)),
        (
            "case_mass_drift",
            lambda v: _set_path(v, ("cases", 0, "max_relative_drift", "mass"), 1.0),
        ),
        (
            "per_step_mass",
            lambda v: _set_path(v, ("cases", 0, "per_step", 0, "moments", "mass"), 0.0),
        ),
        (
            "per_step_momentum_drift",
            lambda v: _set_path(
                v, ("cases", 0, "per_step", 0, "relative_drift", "px"), 1.0
            ),
        ),
        (
            "per_step_ledger",
            lambda v: _set_path(
                v,
                ("cases", 0, "per_step", 0, "ledger_residual_max_abs", "mass"),
                1.0,
            ),
        ),
        (
            "minimum_population",
            lambda v: _set_path(v, ("cases", 0, "minimum_population"), -1.0),
        ),
        ("finite_flag", lambda v: _set_path(v, ("cases", 0, "finite"), False)),
    )


def run_mutation_audit(
    baseline: dict[str, Any],
    recomputed: dict[str, Any],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name, mutate in mutation_specs():
        mutated = copy.deepcopy(baseline)
        crash: str | None = None
        changed = False
        try:
            mutate(mutated)
            changed = mutated != baseline
            errors = validate_artifact(mutated, recomputed)
        except Exception as exc:  # fail closed, but record the crash class
            crash = type(exc).__name__
            errors = [f"mutation/verifier crash: {crash}"]
        rejected = bool(errors)
        results.append(
            {
                "mutation": name,
                "changed": changed,
                "crashed": crash is not None,
                "crash_type": crash,
                "rejected": rejected,
                "pass": bool(changed and rejected and crash is None),
                "first_error": errors[0] if errors else None,
            }
        )
    return results


def recompute_reference() -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute serially, then normalize only the validated worker metadata."""

    raw = x84.build_report(steps=20, root_size=8, workers=1)
    normalized = copy.deepcopy(raw)
    normalized["parameters"]["workers"] = EXPECTED_PARAMETERS["workers"]
    return raw, normalized


def audit(repo_root: Path) -> dict[str, Any]:
    artifact_path = repo_root / ARTIFACT
    artifact = load_artifact(artifact_path)
    raw_recomputed, recomputed = recompute_reference()
    baseline_errors = validate_artifact(artifact, recomputed)
    mutations = run_mutation_audit(artifact, recomputed)
    n_rejected = sum(item["rejected"] for item in mutations)
    n_accepted = sum(not item["rejected"] for item in mutations)
    n_crashes = sum(item["crashed"] for item in mutations)
    n_pass = sum(item["pass"] for item in mutations)
    overall_pass = bool(
        not baseline_errors
        and len(mutations) == 24
        and n_rejected == 24
        and n_accepted == 0
        and n_crashes == 0
        and n_pass == 24
    )
    return {
        "schema": SCHEMA,
        "scope": {
            "solver_recomputation": True,
            "remote_run": False,
            "suboff_ct_claim": False,
            "stationarity": "not_applicable_no_force_history",
            "description": (
                "Exact evidence-contract audit of the X84 periodic micro-field "
                "conservation report; no hull or experimental accuracy claim."
            ),
        },
        "artifact": {
            "path": ARTIFACT.as_posix(),
            "sha256": _file_sha256(artifact_path),
            "canonical_sha256": _canonical_sha256(artifact),
        },
        "source_sha256": {
            X84_TOOL.as_posix(): _file_sha256(repo_root / X84_TOOL),
            RUNTIME.as_posix(): _file_sha256(repo_root / RUNTIME),
            D3Q27.as_posix(): _file_sha256(repo_root / D3Q27),
            REFINEMENT.as_posix(): _file_sha256(repo_root / REFINEMENT),
            SELF.as_posix(): _file_sha256(repo_root / SELF),
        },
        "recomputed": {
            "workers": raw_recomputed["parameters"]["workers"],
            "normalized_fields": ["parameters.workers"],
            "canonical_sha256": _canonical_sha256(recomputed),
            "summary": recomputed["summary"],
        },
        "baseline": {
            "valid": not baseline_errors,
            "exact_match": _first_difference(artifact, recomputed) is None,
            "errors": baseline_errors,
        },
        "mutations": mutations,
        "summary": {
            "n_cases": 8,
            "steps_per_case": 20,
            "n_mutations": len(mutations),
            "n_rejected": n_rejected,
            "n_accepted": n_accepted,
            "n_crashes": n_crashes,
            "n_pass": n_pass,
            "overall_pass": overall_pass,
        },
        "independence_limitations": [
            "The audit recomputes with the current X84 tool and runtime sources; source hashes are recorded for traceability.",
            "Numerical recomputation is serial for determinism; the artifact's worker count is validated against the frozen contract and normalized only for field-wise comparison.",
            "Equality is intentionally strict for this versioned v1 artifact and may require regeneration after legitimate source changes.",
            "This verifies evidence integrity and reproducibility, not SUBOFF physical accuracy or stationarity.",
        ],
    }


def _markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    baseline = report["baseline"]
    lines = [
        "# X90 independent X84 evidence-contract audit",
        "",
        "## Scope and method",
        "",
        "The audit recomputes all eight X84 periodic nested-AMR micro-cases "
        "(levels 1-4, float64/float32, 20 root steps) serially, validates the "
        "saved artifact against the frozen v1 contract, and requires exact "
        "field-wise equality after normalizing only the separately validated "
        "worker-count metadata. It then applies 24 predeclared "
        "semantic mutations and requires fail-closed rejection of every mutant.",
        "",
        "No hull, force coefficient, experimental comparison, or remote job is used.",
        "",
        "## Results",
        "",
        "| check | result |",
        "|---|---|",
        f"| untouched artifact valid | {baseline['valid']} |",
        f"| untouched artifact exact match | {baseline['exact_match']} |",
        f"| recomputed cases | {summary['n_cases']} |",
        f"| steps per case | {summary['steps_per_case']} |",
        f"| mutations rejected | {summary['n_rejected']}/{summary['n_mutations']} |",
        f"| mutations accepted | {summary['n_accepted']} |",
        f"| verifier crashes | {summary['n_crashes']} |",
        f"| overall pass | {summary['overall_pass']} |",
        "",
        "## Mutation outcomes",
        "",
        "| mutation | changed | rejected | crash | pass |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["mutations"]:
        lines.append(
            f"| {item['mutation']} | {item['changed']} | {item['rejected']} | "
            f"{item['crashed']} | {item['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Traceability",
            "",
            f"- Artifact SHA-256: `{report['artifact']['sha256']}`",
            f"- Artifact canonical SHA-256: `{report['artifact']['canonical_sha256']}`",
            f"- Recomputed canonical SHA-256: `{report['recomputed']['canonical_sha256']}`",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in report["independence_limitations"])
    lines.extend(["", "Status: **待独立复核**.", ""])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root containing the X84 artifact and sources",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="recompute, validate, mutate-test, and print the summary without writing",
    )
    args = parser.parse_args(argv)
    report = audit(args.repo_root.resolve())
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(report), encoding="utf-8")
    if args.check:
        print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if report["summary"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
