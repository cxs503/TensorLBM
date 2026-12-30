#!/usr/bin/env python3
"""X179: independent semantic-binding audit of the X110 mass-drift bundle.

The audit recomputes every archived mass/stage summary from raw histories,
then measures whether the X110 CLI accepts predeclared semantic mutations.
It also provides a strict reference gate for downstream evidence consumers.
No solver step is executed by this tool.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
TARGET = ROOT / "docs/suboff_accuracy/X110_nested_mass_root_cause.json"
TARGET_TOOL = ROOT / "tools/suboff_accuracy/x110_nested_mass_root_cause.py"
DEFAULT_OUTPUT = ROOT / "docs/suboff_accuracy/X179_x110_evidence_gate_audit.json"
DEFAULT_MARKDOWN = ROOT / "docs/suboff_accuracy/X179_x110_evidence_gate_audit.md"

SCHEMA = "suboff-x179-x110-evidence-gate-audit/v1"
TARGET_SCHEMA = "suboff-x110-mass-root-cause/v1"
EXPECTED_TARGET_SHA256 = "03984b218c25ad1f1f040757decd84d978e6695564080544cad4d8a942015a14"
EXPECTED_TOOL_SHA256 = "57ea1ce2103df8179f07b6aeade79e3680db2c735aa6af0f2ee1bdbff0c5dec5"
EXPECTED_CODE_COMMIT = "1c0b6d54b6ed71e249a51f7d8d7d77b7f0e7c306"
EXPECTED_INPUT_FP32 = "24c75164355f20d47755831c71b20d9b2d12f56f998fa2c8b7256655f5f71101"
EXPECTED_INPUT_FP64 = "782abdf0070ea1139c33cb99ca9ec60af1d88bcadeb5b174426dc0ebd9f5c654"

STEPS = 200
LEVELS = (1, 2, 3, 4)
MODES = ("baseline", "restrict_fp64", "collision_fp64", "collision_fused", "reflux_fp64")
TOP_KEYS = {
    "schema",
    "created_at",
    "code_commit",
    "tool_sha256",
    "input_sha256_fp32",
    "input_sha256_fp64",
    "environment",
    "settings",
    "predeclared_hypothesis",
    "periodic_controls",
    "cases",
    "comparisons",
    "validation",
    "code_commit_annotation",
}
CASE_KEYS = {
    "initial_mass",
    "final_mass",
    "root_mass_delta",
    "mass_drift_rel",
    "coarse_advance_mass_delta",
    "coarse_advance_fraction_of_root_delta",
    "coarse_collision_mass_delta",
    "coarse_collision_fraction_of_root_delta",
    "coarse_stream_mass_delta",
    "coarse_stream_fraction_of_root_delta",
    "fine_advance_mass_delta_by_level_local",
    "restriction_rounding_mass_delta",
    "restriction_rounding_fraction_of_root_delta",
    "outer_restriction_replacement_mass_delta",
    "outer_reflux_mass_delta",
    "reflux_mass_residual_sum",
    "decomposition_residual",
    "coarse_collision_delta_history",
    "coarse_stream_delta_history",
    "restriction_rounding_delta_history",
    "outer_restriction_replacement_delta_history",
    "outer_reflux_delta_history",
    "reflux_mass_residual_history",
    "n_advance_events",
    "n_restriction_events",
    "n_reflux_events",
    "levels",
    "mode",
    "steps",
    "dtype",
    "minimum_population",
    "maximum_speed",
    "finite",
    "root_drift_history",
}
PERIODIC_KEYS = {
    "dtype",
    "fused",
    "steps",
    "initial_mass",
    "final_mass",
    "mass_drift_rel",
    "max_mass_drift_rel",
    "collision_mass_delta_sum",
    "stream_mass_delta_sum",
    "collision_mass_drift_rel",
    "stream_mass_drift_rel",
    "history",
}
COMPARISON_KEYS = {
    "levels",
    "baseline_drift_rel",
    "restrict_fp64_drift_rel",
    "restrict_fp64_reduction",
    "collision_fp64_drift_rel",
    "collision_fp64_reduction",
    "collision_fp64_ratio",
    "collision_fused_drift_rel",
    "collision_fused_ratio",
    "collision_fused_reduction",
    "reflux_fp64_drift_rel",
    "reflux_fp64_relative_change",
    "periodic_fp32_to_baseline_ratio",
}
HISTORY_KEYS = (
    "coarse_collision_delta_history",
    "coarse_stream_delta_history",
    "restriction_rounding_delta_history",
    "outer_restriction_replacement_delta_history",
    "outer_reflux_delta_history",
    "reflux_mass_residual_history",
    "root_drift_history",
)


class AuditError(ValueError):
    """Normalized strict-gate rejection."""


def _fail(message: str) -> None:
    raise AuditError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    _fail(f"non-finite JSON constant: {token}")


def _ensure_finite_tree(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        _fail("non-finite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _ensure_finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            _ensure_finite_tree(item)


def strict_load_text(text: str) -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except AuditError:
        raise
    except (TypeError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid JSON: {exc}") from exc
    _ensure_finite_tree(value)
    return value


def strict_load(path: Path) -> Any:
    return strict_load_text(path.read_text(encoding="utf-8"))


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(actual: Any, expected: float, *, rel: float = 1.0e-12, abs_: float = 1.0e-15) -> bool:
    return _finite_number(actual) and math.isclose(
        float(actual), float(expected), rel_tol=rel, abs_tol=abs_
    )


def _relative_error(actual: Any, expected: float) -> float:
    if not _finite_number(actual):
        return math.inf
    denominator = max(abs(float(expected)), 1.0e-30)
    return abs(float(actual) - float(expected)) / denominator


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        _fail(f"{label}: key set drift")
    return value


def _history(value: Any, label: str, *, nonnegative: bool = False) -> list[float]:
    if not isinstance(value, list) or len(value) != STEPS:
        _fail(f"{label}: history must contain {STEPS} values")
    if not all(_finite_number(item) for item in value):
        _fail(f"{label}: history contains a non-finite or non-numeric value")
    if nonnegative and not all(float(item) >= 0.0 for item in value):
        _fail(f"{label}: history contains a negative value")
    return [float(item) for item in value]


def _expected_settings() -> dict[str, Any]:
    return {
        "steps": STEPS,
        "levels": list(LEVELS),
        "root_size": 8,
        "seed": 23,
        "ratio": 2,
        "dtype": "float32",
        "reflux": True,
    }


def _expected_hypothesis() -> dict[str, Any]:
    return {
        "claim": "float64 restriction accumulation removes at least 80% of float32 mass drift",
        "threshold": 0.80,
        "status": "evaluated_in_comparisons",
    }


def _case_expectations(case: dict[str, Any]) -> dict[str, float]:
    initial = float(case["initial_mass"])
    final = float(case["final_mass"])
    if not initial > 0.0:
        _fail("case: initial mass must be positive")
    root_delta = final - initial
    collision = math.fsum(float(v) for v in case["coarse_collision_delta_history"])
    stream = math.fsum(float(v) for v in case["coarse_stream_delta_history"])
    advance = collision + stream
    restriction = math.fsum(float(v) for v in case["restriction_rounding_delta_history"])
    replacement = math.fsum(float(v) for v in case["outer_restriction_replacement_delta_history"])
    reflux = math.fsum(float(v) for v in case["outer_reflux_delta_history"])
    residual = math.fsum(float(v) for v in case["reflux_mass_residual_history"])
    if root_delta == 0.0:
        _fail("case: zero root mass delta makes fractions undefined")
    return {
        "root_mass_delta": root_delta,
        "mass_drift_rel": abs(root_delta) / abs(initial),
        "coarse_advance_mass_delta": advance,
        "coarse_advance_fraction_of_root_delta": advance / root_delta,
        "coarse_collision_mass_delta": collision,
        "coarse_collision_fraction_of_root_delta": collision / root_delta,
        "coarse_stream_mass_delta": stream,
        "coarse_stream_fraction_of_root_delta": stream / root_delta,
        "restriction_rounding_mass_delta": restriction,
        "restriction_rounding_fraction_of_root_delta": restriction / root_delta,
        "outer_restriction_replacement_mass_delta": replacement,
        "outer_reflux_mass_delta": reflux,
        "reflux_mass_residual_sum": residual,
        "decomposition_residual": root_delta - advance - replacement - reflux,
    }


def _periodic_expectations(control: dict[str, Any]) -> dict[str, float]:
    initial = float(control["initial_mass"])
    final = float(control["final_mass"])
    if not initial > 0.0:
        _fail("periodic control: initial mass must be positive")
    root_delta = final - initial
    collision = float(control["collision_mass_delta_sum"])
    stream = float(control["stream_mass_delta_sum"])
    history = [float(v) for v in control["history"]]
    return {
        "mass_drift_rel": abs(root_delta) / abs(initial),
        "max_mass_drift_rel": max(history),
        "collision_mass_drift_rel": abs(collision) / abs(initial),
        "stream_mass_drift_rel": abs(stream) / abs(initial),
        "history_final": history[-1],
        "mass_balance": collision + stream,
    }


def _comparison_expectations(
    level: int,
    cases: dict[tuple[int, str], dict[str, Any]],
    periodic32: float,
) -> dict[str, float]:
    baseline = float(cases[(level, "baseline")]["mass_drift_rel"])
    restriction = float(cases[(level, "restrict_fp64")]["mass_drift_rel"])
    collision = float(cases[(level, "collision_fp64")]["mass_drift_rel"])
    fused = float(cases[(level, "collision_fused")]["mass_drift_rel"])
    reflux = float(cases[(level, "reflux_fp64")]["mass_drift_rel"])
    if baseline == 0.0:
        _fail(f"comparison {level}: zero baseline drift")
    return {
        "baseline_drift_rel": baseline,
        "restrict_fp64_drift_rel": restriction,
        "restrict_fp64_reduction": 1.0 - restriction / baseline,
        "collision_fp64_drift_rel": collision,
        "collision_fp64_reduction": 1.0 - collision / baseline,
        "collision_fp64_ratio": collision / baseline,
        "collision_fused_drift_rel": fused,
        "collision_fused_ratio": fused / baseline,
        "collision_fused_reduction": 1.0 - fused / baseline,
        "reflux_fp64_drift_rel": reflux,
        "reflux_fp64_relative_change": abs(reflux - baseline) / baseline,
        "periodic_fp32_to_baseline_ratio": periodic32 / baseline,
    }


def _validate_case(case: Any) -> dict[str, float]:
    case = _exact_keys(case, CASE_KEYS, "case")
    if case["levels"] not in LEVELS or case["mode"] not in MODES:
        _fail("case: identity outside frozen factorial")
    if case["steps"] != STEPS or case["dtype"] != "float32" or case["finite"] is not True:
        _fail("case: frozen step/dtype/finite contract drift")
    if not _finite_number(case["minimum_population"]) or float(case["minimum_population"]) <= 0.0:
        _fail("case: minimum population is not positive")
    if not _finite_number(case["maximum_speed"]) or float(case["maximum_speed"]) < 0.0:
        _fail("case: maximum speed is invalid")
    for key in ("n_advance_events", "n_restriction_events", "n_reflux_events"):
        if type(case[key]) is not int or case[key] < 0:
            _fail(f"case: {key} must be a nonnegative integer")
    fine = case["fine_advance_mass_delta_by_level_local"]
    if not isinstance(fine, dict) or not fine:
        _fail("case: fine-level mass ledger is missing")
    if not all(str(key) in {str(v) for v in LEVELS} and _finite_number(value) for key, value in fine.items()):
        _fail("case: fine-level mass ledger is invalid")
    for key in HISTORY_KEYS:
        _history(case[key], key, nonnegative=key == "root_drift_history")
    expected = _case_expectations(case)
    for key, value in expected.items():
        if not _close(case[key], value):
            _fail(f"case raw-summary binding failed: {key}")
    return expected


def _validate_periodic(control: Any, label: str, dtype: str, fused: bool) -> dict[str, float]:
    control = _exact_keys(control, PERIODIC_KEYS, f"periodic {label}")
    if control["dtype"] != dtype or control["fused"] is not fused or control["steps"] != STEPS:
        _fail(f"periodic {label}: frozen dtype/fused/steps contract drift")
    _history(control["history"], f"periodic {label} history", nonnegative=True)
    expected = _periodic_expectations(control)
    for key in (
        "mass_drift_rel",
        "max_mass_drift_rel",
        "collision_mass_drift_rel",
        "stream_mass_drift_rel",
    ):
        if not _close(control[key], expected[key]):
            _fail(f"periodic {label} raw-summary binding failed: {key}")
    if not _close(control["history"][-1], expected["history_final"]):
        _fail(f"periodic {label}: final history value is not bound")
    if not _close(float(control["final_mass"]) - float(control["initial_mass"]), expected["mass_balance"]):
        _fail(f"periodic {label}: mass balance does not close")
    return expected


def _validate_target(report: Any) -> dict[str, Any]:
    report = _exact_keys(report, TOP_KEYS, "target")
    if report["schema"] != TARGET_SCHEMA:
        _fail("target schema drift")
    if report["code_commit"] != EXPECTED_CODE_COMMIT:
        _fail("target code commit is not bound")
    if report["tool_sha256"] != EXPECTED_TOOL_SHA256 or report["tool_sha256"] != _sha256_file(TARGET_TOOL):
        _fail("target tool hash is not bound")
    if report["input_sha256_fp32"] != EXPECTED_INPUT_FP32:
        _fail("target float32 input hash is not bound")
    if report["input_sha256_fp64"] != EXPECTED_INPUT_FP64:
        _fail("target float64 input hash is not bound")
    if report["settings"] != _expected_settings():
        _fail("target settings drift")
    if report["predeclared_hypothesis"] != _expected_hypothesis():
        _fail("target preregistered hypothesis drift")
    if report["validation"] != {"status": "PASS", "failures": []}:
        _fail("target embedded validation is not PASS")
    environment = report["environment"]
    if not isinstance(environment, dict) or set(environment) != {"python", "torch", "threads", "device"}:
        _fail("target environment key set drift")
    if environment["threads"] != 1 or environment["device"] != "cpu":
        _fail("target environment contract drift")
    if not isinstance(environment["python"], str) or not isinstance(environment["torch"], str):
        _fail("target environment versions must be strings")
    if not isinstance(report["code_commit_annotation"], str):
        _fail("target code commit annotation must be a string")

    periodic = report["periodic_controls"]
    if not isinstance(periodic, dict) or set(periodic) != {"float32", "float32_fused", "float64"}:
        _fail("periodic control set drift")
    periodic_expected = {
        "float32": _validate_periodic(periodic["float32"], "float32", "float32", False),
        "float32_fused": _validate_periodic(periodic["float32_fused"], "float32_fused", "float32", True),
        "float64": _validate_periodic(periodic["float64"], "float64", "float64", False),
    }

    raw_cases = report["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != 20:
        _fail("target must contain exactly 20 cases")
    cases: dict[tuple[int, str], dict[str, Any]] = {}
    case_expected: dict[tuple[int, str], dict[str, float]] = {}
    for raw_case in raw_cases:
        expected = _validate_case(raw_case)
        key = (raw_case["levels"], raw_case["mode"])
        if key in cases:
            _fail(f"duplicate case: {key}")
        cases[key] = raw_case
        case_expected[key] = expected
    expected_keys = {(level, mode) for level in LEVELS for mode in MODES}
    if set(cases) != expected_keys:
        _fail("target case factorial is incomplete")

    comparisons = report["comparisons"]
    if not isinstance(comparisons, list) or len(comparisons) != 4:
        _fail("target must contain exactly four comparisons")
    seen_levels: set[int] = set()
    periodic32 = float(periodic_expected["float32"]["mass_drift_rel"])
    for raw_comparison in comparisons:
        item = _exact_keys(raw_comparison, COMPARISON_KEYS, "comparison")
        level = item["levels"]
        if level not in LEVELS or level in seen_levels:
            _fail("comparison level duplicate or outside frozen set")
        seen_levels.add(level)
        expected = _comparison_expectations(level, cases, periodic32)
        for key, value in expected.items():
            if not _close(item[key], value):
                _fail(f"comparison {level} raw-case binding failed: {key}")
        baseline = expected["baseline_drift_rel"]
        if not 1.0e-6 <= baseline <= 1.6e-6:
            _fail(f"comparison {level}: baseline range claim failed")
        if expected["collision_fp64_ratio"] > 0.05 or expected["collision_fused_ratio"] > 0.05:
            _fail(f"comparison {level}: collision ablation claim failed")
        if expected["restrict_fp64_reduction"] >= 0.20:
            _fail(f"comparison {level}: restriction falsification claim failed")
        if expected["reflux_fp64_relative_change"] > 0.10:
            _fail(f"comparison {level}: reflux ablation claim failed")
        if not 0.70 <= expected["periodic_fp32_to_baseline_ratio"] <= 1.30:
            _fail(f"comparison {level}: periodic control claim failed")
        baseline_case = cases[(level, "baseline")]
        if float(baseline_case["coarse_advance_fraction_of_root_delta"]) < 0.80:
            _fail(f"comparison {level}: coarse advance dominance claim failed")
        if float(baseline_case["coarse_collision_fraction_of_root_delta"]) < 0.80:
            _fail(f"comparison {level}: coarse collision dominance claim failed")
        if abs(float(baseline_case["coarse_stream_fraction_of_root_delta"])) > 0.01:
            _fail(f"comparison {level}: coarse stream neutrality claim failed")
    if seen_levels != set(LEVELS):
        _fail("comparison level set is incomplete")

    periodic32_value = float(periodic_expected["float32"]["mass_drift_rel"])
    periodic64_value = float(periodic_expected["float64"]["mass_drift_rel"])
    fused_value = float(periodic_expected["float32_fused"]["mass_drift_rel"])
    if periodic64_value >= 0.01 * periodic32_value:
        _fail("periodic float64 control claim failed")
    if fused_value >= 0.01 * periodic32_value:
        _fail("periodic fused float32 control claim failed")
    for label, expected in periodic_expected.items():
        if abs(expected["stream_mass_drift_rel"]) > 1.0e-12:
            _fail(f"periodic {label}: streaming is not mass neutral")
        if not _close(expected["collision_mass_drift_rel"], expected["mass_drift_rel"]):
            _fail(f"periodic {label}: collision does not explain mass drift")
    return {"cases": case_expected, "periodic": periodic_expected}


def validate_target(report: Any) -> list[str]:
    """Return all strict semantic-binding failures for an X110 report."""
    try:
        _validate_target(report)
    except AuditError as exc:
        return [str(exc)]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return [f"malformed target: {type(exc).__name__}"]
    return []


def recompute_target(report: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute all derivable archived quantities."""
    failures = validate_target(report)
    if failures:
        raise AuditError("; ".join(failures))
    cases = {(case["levels"], case["mode"]): case for case in report["cases"]}
    periodic = report["periodic_controls"]
    periodic32 = float(periodic["float32"]["mass_drift_rel"])
    relative_errors: list[float] = []
    absolute_errors: list[float] = []

    def compare(actual: Any, expected: float) -> None:
        relative_errors.append(_relative_error(actual, expected))
        absolute_errors.append(abs(float(actual) - float(expected)))

    for case in report["cases"]:
        for key, expected in _case_expectations(case).items():
            compare(case[key], expected)
    for control in periodic.values():
        expected = _periodic_expectations(control)
        for key in ("mass_drift_rel", "max_mass_drift_rel", "collision_mass_drift_rel", "stream_mass_drift_rel"):
            compare(control[key], expected[key])
        compare(control["history"][-1], expected["history_final"])
        compare(float(control["final_mass"]) - float(control["initial_mass"]), expected["mass_balance"])
    for item in report["comparisons"]:
        for key, expected in _comparison_expectations(item["levels"], cases, periodic32).items():
            compare(item[key], expected)
    return {
        "cases_checked": len(report["cases"]),
        "periodic_controls_checked": len(periodic),
        "comparisons_checked": len(report["comparisons"]),
        "derived_values_checked": len(relative_errors),
        "max_relative_error": max(relative_errors),
        "max_absolute_error": max(absolute_errors),
        "tolerance": {"relative": 1.0e-12, "absolute": 1.0e-15},
    }


def _bump_first_history(report: dict[str, Any], key: str, delta: float = 1.0) -> None:
    report["cases"][0][key][0] = float(report["cases"][0][key][0]) + delta


def _mutate_initial_mass(report: dict[str, Any]) -> None:
    report["cases"][0]["initial_mass"] = float(report["cases"][0]["initial_mass"]) + 1.0


def _mutate_final_mass(report: dict[str, Any]) -> None:
    report["cases"][0]["final_mass"] = float(report["cases"][0]["final_mass"]) + 1.0


def _mutate_comparison_baseline(report: dict[str, Any]) -> None:
    report["comparisons"][0]["baseline_drift_rel"] *= 1.01


def _mutate_comparison_collision(report: dict[str, Any]) -> None:
    report["comparisons"][0]["collision_fp64_drift_rel"] *= 1.01


def _mutate_periodic_history(report: dict[str, Any]) -> None:
    report["periodic_controls"]["float32"]["history"][0] += 1.0


def _mutate_periodic_final_mass(report: dict[str, Any]) -> None:
    control = report["periodic_controls"]["float32"]
    control["final_mass"] = float(control["final_mass"]) + 1.0


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None], str], ...] = (
    ("case_initial_mass_rebind", _mutate_initial_mass, "initial/final mass"),
    ("case_final_mass_rebind", _mutate_final_mass, "initial/final mass"),
    ("raw_collision_history_rebind", lambda r: _bump_first_history(r, "coarse_collision_delta_history"), "coarse collision history"),
    ("raw_stream_history_rebind", lambda r: _bump_first_history(r, "coarse_stream_delta_history"), "coarse stream history"),
    ("raw_restriction_history_rebind", lambda r: _bump_first_history(r, "restriction_rounding_delta_history"), "restriction history"),
    ("raw_replacement_history_rebind", lambda r: _bump_first_history(r, "outer_restriction_replacement_delta_history"), "outer replacement history"),
    ("raw_reflux_history_rebind", lambda r: _bump_first_history(r, "outer_reflux_delta_history"), "outer reflux history"),
    ("raw_residual_history_rebind", lambda r: _bump_first_history(r, "reflux_mass_residual_history"), "reflux residual history"),
    ("comparison_baseline_rebind", _mutate_comparison_baseline, "comparison baseline"),
    ("comparison_collision_drift_rebind", _mutate_comparison_collision, "comparison collision drift"),
    ("periodic_history_rebind", _mutate_periodic_history, "periodic history"),
    ("periodic_final_mass_rebind", _mutate_periodic_final_mass, "periodic initial/final mass"),
)


def apply_mutation(report: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(report)
    for mutation_name, mutation, _ in MUTATIONS:
        if mutation_name == name:
            mutation(mutated)
            return mutated
    raise KeyError(name)


def _run_x110_check(report: dict[str, Any]) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory(prefix="x179_") as directory:
        path = Path(directory) / "mutated.json"
        path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, str(TARGET_TOOL), "--check", "--output", str(path)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    status = None
    failures: list[str] = []
    try:
        payload = json.loads(completed.stdout)
        status = payload.get("status")
        failures = payload.get("failures", [])
    except (json.JSONDecodeError, TypeError):
        pass
    return {
        "rc": completed.returncode,
        "accepted": completed.returncode == 0,
        "status": status,
        "failures": failures,
    }


def run_mutation_campaign(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, _, expected_binding in MUTATIONS:
        mutated = apply_mutation(report, name)
        x110 = _run_x110_check(mutated)
        strict_failures = validate_target(mutated)
        rows.append(
            {
                "mutation": name,
                "expected_binding": expected_binding,
                "x110_check_rc": x110["rc"],
                "x110_check_accepted": x110["accepted"],
                "x110_status": x110["status"],
                "x179_strict_accepted": not strict_failures,
                "x179_rejection_reason": "; ".join(strict_failures),
            }
        )
    return rows


def run_controls(report: dict[str, Any]) -> list[dict[str, Any]]:
    reversed_cases = copy.deepcopy(report)
    reversed_cases["cases"].reverse()
    reversed_comparisons = copy.deepcopy(report)
    reversed_comparisons["comparisons"].reverse()
    controls = (
        ("untouched", report),
        ("deep_copy", copy.deepcopy(report)),
        ("reversed_cases", reversed_cases),
        ("reversed_comparisons", reversed_comparisons),
    )
    rows: list[dict[str, Any]] = []
    for name, control in controls:
        x110 = _run_x110_check(control)
        failures = validate_target(control)
        rows.append(
            {
                "control": name,
                "x110_check_rc": x110["rc"],
                "x110_check_accepted": x110["accepted"],
                "x179_strict_accepted": not failures,
                "x179_rejection_reason": "; ".join(failures),
            }
        )
    return rows


def build_audit(report: dict[str, Any], *, prereg: Path | None = None) -> dict[str, Any]:
    target_hash = _sha256_file(TARGET)
    if target_hash != EXPECTED_TARGET_SHA256:
        _fail("target artifact hash is not the frozen X110 bundle")
    tool_hash = _sha256_file(TARGET_TOOL)
    if tool_hash != EXPECTED_TOOL_SHA256:
        _fail("target tool hash is not the frozen X110 tool")
    recompute = recompute_target(report)
    if recompute["max_relative_error"] > 1.0e-12:
        _fail("independent recomputation exceeds the predeclared tolerance")
    mutations = run_mutation_campaign(report)
    controls = run_controls(report)
    x110_accepted = sum(row["x110_check_accepted"] for row in mutations)
    strict_rejected = sum(not row["x179_strict_accepted"] for row in mutations)
    controls_accepted = sum(row["x179_strict_accepted"] for row in controls)
    prediction_confirmed = x110_accepted >= 10 and strict_rejected == 12 and controls_accepted == 4
    return {
        "schema": SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_artifact": "docs/suboff_accuracy/X110_nested_mass_root_cause.json",
        "target_sha256": target_hash,
        "target_tool": "tools/suboff_accuracy/x110_nested_mass_root_cause.py",
        "target_tool_sha256": tool_hash,
        "target_code_commit": EXPECTED_CODE_COMMIT,
        "prereg_sha256": _sha256_file(prereg) if prereg is not None else None,
        "independent_recompute": recompute,
        "mutation_campaign": mutations,
        "controls": controls,
        "summary": {
            "mutation_classes": len(mutations),
            "x110_mutations_accepted": x110_accepted,
            "x179_mutations_rejected": strict_rejected,
            "legal_controls": len(controls),
            "legal_controls_accepted": controls_accepted,
            "original_strict_accepted": not validate_target(report),
            "prediction_confirmed": prediction_confirmed,
        },
        "resources": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "disposition": "REQUEST_CHANGES_TO_EVIDENCE_GATE",
        "independence_limitation": "Separate executor and independent raw-field recomputation; no second-model verification and no solver rerun.",
        "overstated_claims": "The mutations falsify the evidence gate, not the untouched X110 numerical result. No SUBOFF C_T or engineering-acceptance claim is made.",
        "checks_not_run": [
            "X110 solver rerun",
            "full-scale SUBOFF resistance calculation",
            "second-model independent verification",
        ],
    }


def _stable_projection(audit: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "target_sha256",
        "target_tool_sha256",
        "target_code_commit",
        "independent_recompute",
        "mutation_campaign",
        "controls",
        "summary",
        "resources",
        "disposition",
        "independence_limitation",
        "overstated_claims",
        "checks_not_run",
    )
    return {key: audit[key] for key in keys}


def validate_audit_evidence(
    evidence: Any,
    report: dict[str, Any],
    *,
    prereg: Path | None = None,
) -> list[str]:
    try:
        if not isinstance(evidence, dict) or evidence.get("schema") != SCHEMA:
            return ["audit schema"]
        fresh = build_audit(report, prereg=prereg)
        if _stable_projection(evidence) != _stable_projection(fresh):
            return ["audit evidence does not reproduce"]
        if prereg is not None and evidence.get("prereg_sha256") != _sha256_file(prereg):
            return ["prereg hash is not bound"]
        return []
    except (AuditError, KeyError, TypeError, ValueError) as exc:
        return [str(exc)]


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    recompute = audit["independent_recompute"]
    lines = [
        "# X179 — X110 嵌套 AMR 质量漂移证据门对抗审计",
        "",
        "## 1 案例与判准",
        "",
        "审计对象为 X110 的 20 个嵌套 AMR 案例、3 个周期对照与 4 组派生比较。判准不是重跑求解器，而是检查归档摘要是否由原始质量/阶段史唯一确定。",
        "预注册预测：X110 `--check` 至少假接受 10/12 类语义变异；X179 严格门拒绝 12/12，并接受原始件与 4/4 合法控件。",
        "",
        "## 2 方法",
        "",
        "不执行任何求解器步。先严格解析 JSON，拒绝重复键与非有限数；再由初始/最终质量、六条阶段史和周期对照史独立复算全部可派生量；最后逐类变异并实际调用 X110 CLI。",
        "严格门同时绑定目标工件哈希、工具哈希、提交标识、输入哈希、冻结设置、案例因子、比较派生量和 X110 的机理阈值。",
        "",
        "## 3 计算结果",
        "",
        f"独立复算：案例 {recompute['cases_checked']}/20，周期对照 {recompute['periodic_controls_checked']}/3，比较 {recompute['comparisons_checked']}/4，派生值 {recompute['derived_values_checked']} 个；最大相对误差 `{recompute['max_relative_error']:.3e}`，最大绝对误差 `{recompute['max_absolute_error']:.3e}`。",
        "",
        f"变异结果：X110 假接受 **{summary['x110_mutations_accepted']}/12**，X179 拒绝 **{summary['x179_mutations_rejected']}/12**；合法控件接受 **{summary['legal_controls_accepted']}/4**。预测确认=`{str(summary['prediction_confirmed']).lower()}`。",
        "",
        "| 变异类 | 被破坏的绑定 | X110 rc | X179 接受 | X179 拒绝原因 |",
        "|---|---|---:|---:|---|",
    ]
    for row in audit["mutation_campaign"]:
        reason = row["x179_rejection_reason"].replace("|", "\\|")
        lines.append(
            f"| `{row['mutation']}` | {row['expected_binding']} | {row['x110_check_rc']} | "
            f"{'是' if row['x179_strict_accepted'] else '否'} | {reason} |"
        )
    lines.extend(
        [
            "",
            "| 合法控件 | X110 rc | X179 接受 |",
            "|---|---:|---:|",
        ]
    )
    for row in audit["controls"]:
        lines.append(f"| `{row['control']}` | {row['x110_check_rc']} | {'是' if row['x179_strict_accepted'] else '否'} |")
    lines.extend(
        [
            "",
            "## 4 结果解释",
            "",
            "X110 的原始数值工件可通过独立复算，但其证据门只检查部分摘要阈值，不检查原始质量、阶段史、输入/工具哈希与跨案例比较绑定。因此 `--check` 返回 0 不能证明工件语义完整。",
            "本审计没有否定 X110 的原始机理结论；它否定的是用现有 `--check` 作为下游证据完整性证明。",
            "",
            "## 5 注意点与适用范围",
            "",
            "- 未运行求解器，未重跑 X110 的 200 步案例；结论限于归档工件的语义绑定与证据门。",
            "- 合法控件中的案例/比较反序用于证明严格门按身份而非位置判断；原始件顺序不变。",
            "- 严格门是参考实现，不修改 X110 生产工具或既有测试。",
            "- 涉及船舶工程的计算不替代专业审查与签审。",
            "",
            "## 6 误差判定与处置",
            "",
            "本单无实验阻力基准，故「是否 <3%」不适用；这里报告的是语义复算误差与变异检出率。独立复算最大相对误差为 "
            f"`{recompute['max_relative_error']:.3e}`，低于预注册 `1e-12`；12/12 预声明变异被严格门拒绝。",
            "",
            "处置：**请求修改 X110 证据门**。在修复并经独立复核前，下游误差预算应直接绑定本严格门或等效语义校验，不能只引用 X110 `--check`。",
            "",
            "状态：**待独立复核**。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--prereg", type=Path)
    parser.add_argument("--check", action="store_true", help="recompute and validate an existing audit bundle")
    args = parser.parse_args(argv)
    report = strict_load(args.target)
    if args.check:
        evidence = strict_load(args.output)
        failures = validate_audit_evidence(evidence, report, prereg=args.prereg)
        print(json.dumps({"status": "PASS" if not failures else "FAIL", "failures": failures}, ensure_ascii=False))
        return 0 if not failures else 1
    audit = build_audit(report, prereg=args.prereg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output), "summary": audit["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
