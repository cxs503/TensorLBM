#!/usr/bin/env python3
"""Independent adversarial audit of the X136 strict SUBOFF evidence gate.

The audit replays the X21 baseline, then applies predeclared semantic,
series-integrity, source-completeness, and bundle-path mutations to isolated
synthetic repositories.  It runs no flow solver and makes no physical C_T
accuracy claim.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = Path(__file__).resolve().parent
TARGET_TOOL = TOOLS_DIR / "x136_x132_adversarial_audit.py"
TARGET_JSON = REPO_ROOT / "docs/suboff_accuracy/X136_x132_adversarial_audit.json"
TARGET_MD = REPO_ROOT / "docs/suboff_accuracy/X136_x132_adversarial_audit.md"
DEFAULT_OUT = REPO_ROOT / "docs/suboff_accuracy/X139_x136_adversarial_audit.json"
DEFAULT_MD = REPO_ROOT / "docs/suboff_accuracy/X139_x136_adversarial_audit.md"
SCHEMA = "suboff-accuracy-x139-x136-adversarial-audit/v1"

SPEC = importlib.util.spec_from_file_location("x136_target_for_x139", TARGET_TOOL)
assert SPEC is not None and SPEC.loader is not None
x136 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x136)
x21 = x136.x21

SEMANTIC_MUTATIONS = (
    "negative_ct",
    "zero_ct",
    "negative_re",
    "zero_re",
    "tau_below_half",
    "negative_collision_nu",
    "negative_lattice_speed",
    "negative_hull_length",
    "negative_steps",
    "warmup_exceeds_steps",
    "y_plus_mean_outside_bounds",
    "y_plus_max_above_bound",
    "y_plus_min_below_bound",
    "rejected_fraction_above_one",
    "observer_difference_negative",
)
SERIES_MUTATIONS = (
    "series_step_string",
    "series_step_bool",
    "series_duplicate_step",
    "series_unsorted_step",
    "series_missing_ct_sample",
    "series_non_dict_sample",
    "series_negative_ct",
    "series_zero_ct",
)
SOURCE_MUTATIONS = (
    "missing_results",
    "renamed_results",
    "missing_solver_run",
    "results_replaced_by_directory",
)
BUNDLE_MUTATIONS = (
    "bundle_json_symlink",
    "bundle_markdown_symlink",
    "bundle_json_outside_root",
    "bundle_markdown_outside_root",
)
MUTATION_NAMES = SEMANTIC_MUTATIONS + SERIES_MUTATIONS + SOURCE_MUTATIONS + BUNDLE_MUTATIONS

POSITIVE_CONCEPTS = frozenset(
    {
        "re_declared",
        "re_collision",
        "lattice_speed",
        "hull_length",
        "collision_nu",
        "wall_nu",
        "nu",
        "tau",
        "y_plus_mean",
        "y_plus_max",
        "y_plus_min",
    }
)
NONNEGATIVE_CONCEPTS = frozenset(
    {"smagorinsky_cs", "steps", "warmup_steps", "observer_difference_pct"}
)
STEP_KEYS = ("step", "iteration", "iter", "time", "t")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _real(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    if isinstance(value, bool) or type(value) not in (int, float):
        errors.append(f"{where}: {label} must be a real JSON number")
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(f"{where}: {label} cannot be represented: {type(exc).__name__}")
        return None
    if not math.isfinite(converted):
        errors.append(f"{where}: {label} must be finite")
        return None
    return converted


def _positive(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    converted = _real(value, where, label, errors)
    if converted is not None and converted <= 0.0:
        errors.append(f"{where}: {label} must be positive")
    return converted


def _nonnegative(value: Any, where: str, label: str, errors: list[str]) -> float | None:
    converted = _real(value, where, label, errors)
    if converted is not None and converted < 0.0:
        errors.append(f"{where}: {label} must be nonnegative")
    return converted


def _check_regular_file(path: Path, root: Path, errors: list[str], label: str) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        errors.append(f"{label}: path escapes the evidence root")
        return False
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            errors.append(f"{label}: symbolic links are not evidence files")
            return False
    if not path.is_file():
        errors.append(f"{label}: required regular file is missing")
        return False
    return True


def _validate_source_manifest(root: Path, errors: list[str]) -> None:
    results = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    _check_regular_file(results, root, errors, "benchmarks/LBM-SUBOFF-BENCH/results.json")
    runs = root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
    if not runs.exists() and not runs.is_symlink():
        return
    if runs.is_symlink():
        errors.append("benchmarks/LBM-SUBOFF-BENCH/solver_runs: symbolic links are not evidence directories")
        return
    if not runs.is_dir():
        errors.append("benchmarks/LBM-SUBOFF-BENCH/solver_runs: required directory is missing")
        return
    files = sorted(runs.glob("*.json"))
    if not files:
        errors.append("benchmarks/LBM-SUBOFF-BENCH/solver_runs: evidence directory is empty")
    for path in files:
        _check_regular_file(path, root, errors, path.relative_to(root).as_posix())


def _concept_value(node: dict[str, Any], concept: str) -> tuple[Any, str] | None:
    for key, value in node.items():
        if x136.NUMERIC_ALIASES.get(str(key).lower()) == concept:
            return value, str(key)
    return None


def _validate_bounds_and_statistics(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    bounds_entry = _concept_value(node, "y_plus_bounds")
    if bounds_entry is None:
        return
    bounds, bounds_key = bounds_entry
    where = f"{pointer}/{bounds_key}"
    if not isinstance(bounds, list) or len(bounds) != 2:
        errors.append(f"{where}: y_plus_bounds must contain exactly two numbers")
        return
    low = _positive(bounds[0], f"{where}[0]", "y_plus lower bound", errors)
    high = _positive(bounds[1], f"{where}[1]", "y_plus upper bound", errors)
    if low is None or high is None:
        return
    if low > high:
        errors.append(f"{where}: y_plus_bounds must be ordered low to high")
        return
    for concept in ("y_plus_mean", "y_plus_min", "y_plus_max"):
        entry = _concept_value(node, concept)
        if entry is None:
            continue
        value, key = entry
        number = _positive(value, f"{pointer}/{key}", concept, errors)
        if number is not None and not low <= number <= high:
            errors.append(f"{pointer}/{key}: {concept} is outside declared y_plus_bounds")


def _validate_steps_and_warmup(node: dict[str, Any], pointer: str, errors: list[str]) -> None:
    steps_entry = _concept_value(node, "steps")
    warmup_entry = _concept_value(node, "warmup_steps")
    if steps_entry is None or warmup_entry is None:
        return
    steps_value, steps_key = steps_entry
    warmup_value, warmup_key = warmup_entry
    steps = _nonnegative(steps_value, f"{pointer}/{steps_key}", "steps", errors)
    warmup = _nonnegative(warmup_value, f"{pointer}/{warmup_key}", "warmup_steps", errors)
    if steps is not None and not steps.is_integer():
        errors.append(f"{pointer}/{steps_key}: steps must be an integer")
    if warmup is not None and not warmup.is_integer():
        errors.append(f"{pointer}/{warmup_key}: warmup_steps must be an integer")
    if steps is not None and warmup is not None and warmup > steps:
        errors.append(f"{pointer}/{warmup_key}: warmup_steps exceeds steps")


def _validate_series(node: list[Any], pointer: str, errors: list[str]) -> None:
    step_values: list[float] = []
    for index, item in enumerate(node):
        where = f"{pointer}[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{where}: series sample must be an object")
            continue
        ct_entries = [
            (key, value)
            for key, value in item.items()
            if x136._is_total_ct_key(str(key))
        ]
        if not ct_entries:
            errors.append(f"{where}: series sample has no total C_T field")
        for key, value in ct_entries:
            _positive(value, f"{where}/{key}", "C_T", errors)
        step_entry = next(
            ((key, value) for key, value in item.items() if str(key).lower() in STEP_KEYS),
            None,
        )
        if step_entry is None:
            errors.append(f"{where}: series sample has no step/time field")
            continue
        key, value = step_entry
        step = _positive(value, f"{where}/{key}", "series step/time", errors)
        if step is not None:
            step_values.append(step)
    if len(step_values) != len(node):
        return
    if any(right <= left for left, right in zip(step_values, step_values[1:])):
        errors.append(f"{pointer}: series step/time values must be strictly increasing")


def _validate_semantic_node(node: Any, pointer: str, errors: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{pointer}/{key}"
            lowered = str(key).lower()
            if x136._is_total_ct_key(lowered):
                _positive(value, child, "C_T", errors)
            concept = x136.NUMERIC_ALIASES.get(lowered)
            if concept is not None and value is not None:
                if concept == "y_plus_bounds":
                    continue
                if concept in POSITIVE_CONCEPTS:
                    number = _positive(value, child, concept, errors)
                    if concept == "tau" and number is not None and number <= 0.5:
                        errors.append(f"{child}: tau must be greater than 0.5")
                elif concept in NONNEGATIVE_CONCEPTS:
                    number = _nonnegative(value, child, concept, errors)
                    if concept in {"steps", "warmup_steps"} and number is not None and not number.is_integer():
                        errors.append(f"{child}: {concept} must be an integer")
                elif concept == "maximum_rejected_fraction":
                    number = _nonnegative(value, child, concept, errors)
                    if number is not None and number > 1.0:
                        errors.append(f"{child}: maximum_rejected_fraction must not exceed 1")
                else:
                    _real(value, child, concept, errors)
            _validate_semantic_node(value, child, errors)
        _validate_bounds_and_statistics(node, pointer, errors)
        _validate_steps_and_warmup(node, pointer, errors)
    elif isinstance(node, list):
        dicts = [item for item in node if isinstance(item, dict)]
        is_series = len(dicts) >= 2 and any(
            set(str(key).lower() for key in item) & set(STEP_KEYS) for item in dicts
        )
        if is_series:
            _validate_series(node, pointer, errors)
        for index, value in enumerate(node):
            _validate_semantic_node(value, f"{pointer}[{index}]", errors)


def strict_validate_repo(root: Path) -> list[str]:
    errors = x136.strict_validate_repo(root)
    _validate_source_manifest(root, errors)
    for path in x136._source_files(root):
        if not _check_regular_file(path, root, errors, path.relative_to(root).as_posix()):
            continue
        try:
            document = x136.load_json_strict(path)
        except (OSError, TypeError, ValueError):
            continue
        _validate_semantic_node(document, "", errors)
    return errors


def strict_validate_bundle(root: Path, json_path: Path, markdown_path: Path) -> list[str]:
    errors: list[str] = []
    json_ok = _check_regular_file(json_path, root, errors, "saved evidence JSON")
    markdown_ok = _check_regular_file(markdown_path, root, errors, "saved evidence Markdown")
    errors.extend(strict_validate_repo(root))
    if json_ok and markdown_ok:
        errors.extend(x136.strict_validate_bundle(root, json_path, markdown_path))
    return errors


def _load_results(root: Path) -> dict[str, Any]:
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _save_results(root: Path, document: dict[str, Any]) -> None:
    path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _mutate_source(root: Path, name: str) -> None:
    if name == "missing_results":
        (root / "benchmarks/LBM-SUBOFF-BENCH/results.json").unlink()
        return
    if name == "renamed_results":
        source = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
        source.rename(source.with_name("results.renamed.json"))
        return
    if name == "missing_solver_run":
        runs = root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
        runs.mkdir(parents=True, exist_ok=True)
        path = runs / "only.json"
        shutil.copyfile(root / "benchmarks/LBM-SUBOFF-BENCH/results.json", path)
        path.unlink()
        return
    if name == "results_replaced_by_directory":
        path = root / "benchmarks/LBM-SUBOFF-BENCH/results.json"
        path.unlink()
        path.mkdir()
        return

    document = _load_results(root)
    configuration = document["configuration"]
    result = document["result"]
    series = document["ct_time_series"]
    if name == "negative_ct":
        result["Ct_cv"] = -0.08
    elif name == "zero_ct":
        result["Ct_cv"] = 0.0
    elif name == "negative_re":
        configuration["reynolds"] = -1.0e7
    elif name == "zero_re":
        configuration["reynolds"] = 0.0
    elif name == "tau_below_half":
        configuration["tau"] = 0.5
    elif name == "negative_collision_nu":
        configuration["collision_nu"] = -2.4e-5
    elif name == "negative_lattice_speed":
        configuration["lattice_speed"] = -0.06
    elif name == "negative_hull_length":
        configuration["hull_length"] = -40.0
    elif name == "negative_steps":
        configuration["steps"] = -4000
    elif name == "warmup_exceeds_steps":
        configuration["warmup_steps"] = 4001
    elif name == "y_plus_mean_outside_bounds":
        result["y_plus_mean"] = 6000.0
    elif name == "y_plus_max_above_bound":
        result["y_plus_max"] = 6000.0
    elif name == "y_plus_min_below_bound":
        result["y_plus_min"] = 20.0
    elif name == "rejected_fraction_above_one":
        result["maximum_rejected_fraction"] = 1.1
    elif name == "observer_difference_negative":
        result["observer_difference_pct"] = -0.1
    elif name == "series_step_string":
        series[0]["step"] = "1"
    elif name == "series_step_bool":
        series[0]["step"] = True
    elif name == "series_duplicate_step":
        series[1]["step"] = 1
    elif name == "series_unsorted_step":
        series[0]["step"] = 2
        series[1]["step"] = 1
    elif name == "series_missing_ct_sample":
        series[1].pop("ct_cv")
    elif name == "series_non_dict_sample":
        series.append("not-a-sample")
    elif name == "series_negative_ct":
        series[0]["ct_cv"] = -0.08
    elif name == "series_zero_ct":
        series[0]["ct_cv"] = 0.0
    else:
        raise ValueError(f"unknown source mutation: {name}")
    _save_results(root, document)


def _mutate_bundle(root: Path, name: str) -> tuple[Path, Path]:
    json_path, markdown_path, _ = x136._make_bundle(root)
    if name == "bundle_json_symlink":
        external = root.parent / "external-evidence.json"
        shutil.copyfile(json_path, external)
        json_path.unlink()
        json_path.symlink_to(external)
    elif name == "bundle_markdown_symlink":
        external = root.parent / "external-evidence.md"
        shutil.copyfile(markdown_path, external)
        markdown_path.unlink()
        markdown_path.symlink_to(external)
    elif name == "bundle_json_outside_root":
        external = root.parent / "external-evidence.json"
        shutil.copyfile(json_path, external)
        json_path = external
    elif name == "bundle_markdown_outside_root":
        external = root.parent / "external-evidence.md"
        shutil.copyfile(markdown_path, external)
        markdown_path = external
    else:
        raise ValueError(f"unknown bundle mutation: {name}")
    return json_path, markdown_path


def _run_errors(call: Callable[[], list[str]]) -> tuple[list[str], str | None]:
    try:
        return list(call()), None
    except Exception as exc:  # target behavior is recorded, not hidden
        return [], f"{type(exc).__name__}: {exc}"


def evaluate_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        with tempfile.TemporaryDirectory(prefix="x139_mutation_") as temporary:
            root = x136.make_clean_repo(Path(temporary) / "repo")
            if name in BUNDLE_MUTATIONS:
                json_path, markdown_path = _mutate_bundle(root, name)
                x136_errors, x136_exception = _run_errors(
                    lambda: x136.strict_validate_bundle(root, json_path, markdown_path)
                )
                x139_errors, x139_exception = _run_errors(
                    lambda: strict_validate_bundle(root, json_path, markdown_path)
                )
            else:
                _mutate_source(root, name)
                x136_errors, x136_exception = _run_errors(lambda: x136.strict_validate_repo(root))
                x139_errors, x139_exception = _run_errors(lambda: strict_validate_repo(root))
            rows.append(
                {
                    "name": name,
                    "class": (
                        "semantic_scalar"
                        if name in SEMANTIC_MUTATIONS
                        else "series_integrity"
                        if name in SERIES_MUTATIONS
                        else "source_completeness"
                        if name in SOURCE_MUTATIONS
                        else "bundle_path_provenance"
                    ),
                    "x136_accepted": not bool(x136_errors) and x136_exception is None,
                    "x136_error_count": len(x136_errors),
                    "x136_errors": x136_errors[:5],
                    "x136_exception": x136_exception,
                    "x139_rejected": bool(x139_errors) or x139_exception is not None,
                    "x139_error_count": len(x139_errors),
                    "x139_errors": x139_errors[:5],
                    "x139_exception": x139_exception,
                }
            )
    return rows


def _clean_controls() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x139_clean_") as temporary:
        root = x136.make_clean_repo(Path(temporary) / "repo")
        clean_x136_repo = x136.strict_validate_repo(root)
        clean_x139_repo = strict_validate_repo(root)
        json_path, markdown_path, _ = x136._make_bundle(root)
        clean_x136_bundle = x136.strict_validate_bundle(root, json_path, markdown_path)
        clean_x139_bundle = strict_validate_bundle(root, json_path, markdown_path)
        clean_rows = len(x21.build_report(root)["rows"])
    with tempfile.TemporaryDirectory(prefix="x139_valid_run_") as temporary:
        root = x136.make_clean_repo(Path(temporary) / "repo")
        runs = root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
        runs.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "benchmarks/LBM-SUBOFF-BENCH/results.json", runs / "valid.json")
        valid_x136_repo = x136.strict_validate_repo(root)
        valid_x139_repo = strict_validate_repo(root)
    return {
        "clean_rows": clean_rows,
        "clean_x136_repo_errors": clean_x136_repo,
        "clean_x139_repo_errors": clean_x139_repo,
        "clean_x136_bundle_errors": clean_x136_bundle,
        "clean_x139_bundle_errors": clean_x139_bundle,
        "valid_solver_run_x136_errors": valid_x136_repo,
        "valid_solver_run_x139_errors": valid_x139_repo,
        "pass": not any(
            (
                clean_x136_repo,
                clean_x139_repo,
                clean_x136_bundle,
                clean_x139_bundle,
                valid_x136_repo,
                valid_x139_repo,
            )
        ),
    }


def _target_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", str(TARGET_TOOL.relative_to(REPO_ROOT))],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_audit() -> dict[str, Any]:
    baseline = x136.reproduce_baseline()
    mutations = evaluate_mutations()
    controls = _clean_controls()
    n_x136_accepts = sum(row["x136_accepted"] for row in mutations)
    n_x139_rejections = sum(row["x139_rejected"] for row in mutations)
    baseline_pass = (
        baseline["n_hash_matches"] == baseline["n_source_files"] == 89
        and baseline["n_row_matches"] == baseline["n_rows"] == 94
        and baseline["independent_rows"]["n_row_matches"] == 94
        and baseline["counts_equal"]
        and baseline["verdict_counts_equal"]
        and baseline["predictions_equal"]
    )
    findings = [
        {
            "id": "X139-F1",
            "severity": "high",
            "blocking": True,
            "finding": "X136 validates numeric type and finiteness but not physical semantics: nonpositive C_T/Re, tau<=0.5, negative flow/viscosity/step values, inconsistent warmup, out-of-range y+ statistics, and invalid fractions are accepted.",
            "evidence": list(SEMANTIC_MUTATIONS),
            "remediation": "Apply concept-specific positivity, range, integer, tau, warmup, and y+ bound checks before building the report.",
        },
        {
            "id": "X139-F2",
            "severity": "high",
            "blocking": True,
            "finding": "X136 does not enforce series integrity: string/boolean steps, duplicate or decreasing steps, missing C_T samples, non-object samples, and nonpositive series C_T values are silently accepted or dropped.",
            "evidence": list(SERIES_MUTATIONS),
            "remediation": "Require every series sample to be an object with a positive total C_T and a positive numeric step/time; require strictly increasing step/time values.",
        },
        {
            "id": "X139-F3",
            "severity": "high",
            "blocking": True,
            "finding": "X136 has no source-completeness manifest: the required results file may be deleted, renamed, or replaced by a directory, and the last solver-run JSON may be deleted, while the repository gate still returns no errors.",
            "evidence": list(SOURCE_MUTATIONS),
            "remediation": "Require the benchmark results file to be a regular file and require a nonempty regular-file solver-run set whenever that evidence directory exists.",
        },
        {
            "id": "X139-F4",
            "severity": "high",
            "blocking": True,
            "finding": "X136 validates bundle contents but not bundle path provenance: saved JSON/Markdown may be symbolic links or regular files outside the evidence root and still be accepted.",
            "evidence": list(BUNDLE_MUTATIONS),
            "remediation": "Require both bundle files to be regular, non-symlink files whose every path component remains inside the evidence root.",
        },
    ]
    return {
        "schema": SCHEMA,
        "target": {
            "name": "X136 strict evidence gate for the X21 archived Reynolds-number report",
            "commit": _target_commit(),
            "tool": "tools/suboff_accuracy/x136_x132_adversarial_audit.py",
            "evidence": "docs/suboff_accuracy/X136_x132_adversarial_audit.json",
            "tool_sha256": _sha256(TARGET_TOOL),
            "evidence_json_sha256": _sha256(TARGET_JSON),
            "evidence_markdown_sha256": _sha256(TARGET_MD),
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "One executor implemented and ran the audit; no second model or external reviewer has repeated it. The baseline replay calls the archived X136 reproduction routine, while all new mutations and strict checks are implemented in X139.",
        },
        "summary": {
            "n_baseline_source_files": baseline["n_source_files"],
            "n_baseline_hash_matches": baseline["n_hash_matches"],
            "n_baseline_rows": baseline["n_rows"],
            "n_baseline_row_matches": baseline["n_row_matches"],
            "n_baseline_independent_row_matches": baseline["independent_rows"]["n_row_matches"],
            "max_baseline_relative_error": baseline["max_relative_error"],
            "max_baseline_independent_relative_error": baseline["independent_rows"]["max_relative_error"],
            "n_mutations": len(mutations),
            "n_x136_false_accepts": n_x136_accepts,
            "n_x139_strict_rejections": n_x139_rejections,
            "clean_control_pass": controls["pass"],
            "baseline_pass": baseline_pass,
            "target_gate_pass": n_x136_accepts == 0,
            "strict_reference_pass": controls["pass"] and n_x139_rejections == len(MUTATION_NAMES),
        },
        "baseline": baseline,
        "clean_control": controls,
        "mutations": mutations,
        "findings": findings,
        "checks_not_run": [
            "flow-solver run or physical C_T accuracy assessment",
            "remote execution",
            "concurrency, permissions, rollback, and large-allocation exhaustion testing",
            "independent second-model reproduction",
        ],
        "disposition": "request_changes_to_X136_before_use_as_a_strict_evidence_gate",
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X139 — independent adversarial audit of the X136 strict evidence gate",
        "",
        "## Scope and independence",
        "",
        f"Reviewed X136 commit `{audit['target']['commit'][:12]}`. The executor replayed the "
        "archived baseline and applied 31 new predeclared mutations covering numeric semantics, "
        "series integrity, source completeness, and bundle-path provenance. No solver step or "
        "remote job was used. A second model or external reviewer has not repeated this audit.",
        "",
        "## Baseline reproduction",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| source hashes matched | {summary['n_baseline_hash_matches']}/{summary['n_baseline_source_files']} |",
        f"| rows re-executed against committed evidence | {summary['n_baseline_row_matches']}/{summary['n_baseline_rows']} |",
        f"| rows independently pointer/arithmetic checked | {summary['n_baseline_independent_row_matches']}/{summary['n_baseline_rows']} |",
        f"| maximum re-execution row relative error | {summary['max_baseline_relative_error']:.3e} |",
        f"| maximum independent relative error | {summary['max_baseline_independent_relative_error']:.3e} |",
        f"| clean and valid-run controls accepted | {summary['clean_control_pass']} |",
        "",
        "## New predeclared evidence mutations",
        "",
        "| mutation | class | X136 accepted | X139 rejected |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| {row['name']} | {row['class']} | {row['x136_accepted']} | {row['x139_rejected']} |"
        )
    lines.extend(
        [
            "",
            f"X136 falsely accepted **{summary['n_x136_false_accepts']}/{summary['n_mutations']}** "
            f"new malformed-evidence mutations; the X139 strict reference rejected "
            f"**{summary['n_x139_strict_rejections']}/{summary['n_mutations']}**.",
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['id']} ({finding['severity']}, blocking={finding['blocking']})**: "
            f"{finding['finding']} Remediation: {finding['remediation']}"
        )
    lines.extend(
        [
            "",
            "## Checks not run and limits",
            "",
            "- No flow field, stationarity assessment, or physical C_T accuracy claim was produced.",
            "- Concurrency, permissions, rollback, and large-allocation exhaustion were not tested.",
            "- The clean control is synthetic and tests only the evidence contract; it is not physical evidence.",
            "- Same-executor limitation: independent review remains pending.",
            "",
            "## Disposition",
            "",
            f"**{audit['disposition']}**. Target gate pass: **{summary['target_gate_pass']}**; "
            f"strict reference pass: **{summary['strict_reference_pass']}**.",
            "",
        ]
    )
    return "\n".join(lines)


def build_outputs(
    json_path: Path = DEFAULT_OUT,
    markdown_path: Path = DEFAULT_MD,
) -> dict[str, Any]:
    audit = build_audit()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(audit), encoding="utf-8")
    return audit


def check_outputs(json_path: Path = DEFAULT_OUT, markdown_path: Path = DEFAULT_MD) -> int:
    try:
        fresh = build_audit()
        saved = x136.load_json_strict(json_path)
        markdown = markdown_path.read_text(encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        print(f"X139 check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    errors = x136._tree_errors(saved, fresh)
    if markdown != render_markdown(fresh):
        errors.append("Markdown does not match rendered evidence")
    payload = {
        "ok": not errors,
        "errors": errors[:5],
        "gate_pass": fresh["summary"]["target_gate_pass"],
        "strict_reference_pass": fresh["summary"]["strict_reference_pass"],
        "summary": fresh["summary"],
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    if errors:
        return 2
    return 0 if fresh["summary"]["target_gate_pass"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.check:
        return check_outputs(args.output, args.markdown)
    audit = build_outputs(json_path=args.output, markdown_path=args.markdown)
    if args.selftest:
        print(
            json.dumps(
                {"ok": audit["summary"]["strict_reference_pass"], "summary": audit["summary"]},
                sort_keys=True,
            )
        )
        return 0 if audit["summary"]["strict_reference_pass"] else 2
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
