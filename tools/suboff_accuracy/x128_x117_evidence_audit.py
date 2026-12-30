#!/usr/bin/env python3
"""Independent adversarial audit of the X117 evidence comparators.

The strict comparator in this module is deliberately independent of X117.  The
X117 module is imported only to reproduce the two legacy acceptance paths.  No
flow-solver step, remote job, or physical drag-accuracy claim is made.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-x117-evidence-adversarial-audit/v1"
LANE = "X128"
REL_TOL = 1e-12
DEFAULT_TARGET = Path("docs/suboff_accuracy/X117_initial_field_metrics.json")
DEFAULT_PREREG = Path("docs/suboff_accuracy/X128_prereg.json")
DEFAULT_OUT_JSON = Path("docs/suboff_accuracy/X128_x117_evidence_audit.json")
DEFAULT_OUT_MD = Path("docs/suboff_accuracy/X128_x117_evidence_audit.md")

MUTATION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "summary_zero_int_to_false",
        "class": "bool_number",
        "path": "/summary/n_transient_removal_supported",
        "value": False,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "summary_zero_float_to_false",
        "class": "bool_number",
        "path": "/summary/max_x50_metric_rel_diff",
        "value": False,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "summary_true_to_int",
        "class": "bool_number",
        "path": "/summary/all_adversarial_passed",
        "value": 1,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "summary_true_to_float",
        "class": "bool_number",
        "path": "/summary/all_independent_recomputes_pass",
        "value": 1.0,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "stationary_false_to_int",
        "class": "bool_number",
        "path": "/cases/0/stationary",
        "value": 0,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "stationary_false_to_float",
        "class": "bool_number",
        "path": "/cases/0/stationary",
        "value": 0.0,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "nested_list_true_to_int",
        "class": "nested_bool_number",
        "path": "/adversarial_cases/13/pass",
        "value": 1,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "nested_list_false_to_int",
        "class": "nested_bool_number",
        "path": "/adversarial_cases/13/rejected",
        "value": 0,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "nested_dict_true_to_int",
        "class": "nested_bool_number",
        "path": "/cases/0/histories/uniform/sha_match",
        "value": 1,
        "old_entrypoint": "check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "numeric_to_string_same",
        "class": "numeric_string",
        "path": "/cases/0/metrics/common_tail_mean",
        "value": "__STRING_SAME__",
        "old_entrypoint": "compare_metrics",
        "expected_old_accept": True,
    },
    {
        "name": "numeric_ratio_to_string_same",
        "class": "numeric_string",
        "path": "/cases/0/metrics/ratios/startup_l1_rest_over_uniform",
        "value": "__STRING_SAME__",
        "old_entrypoint": "compare_metrics",
        "expected_old_accept": True,
    },
    {
        "name": "tiny_float_to_false",
        "class": "bool_number_abs_tol",
        "path": "/summary/max_independent_recompute_rel_diff",
        "value": False,
        "old_entrypoint": "compare_metrics",
        "expected_old_accept": False,
    },
    {
        "name": "duplicate_same_key",
        "class": "duplicate_key",
        "path": None,
        "value": None,
        "old_entrypoint": "json_loads_check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "duplicate_shadow_key",
        "class": "duplicate_key",
        "path": None,
        "value": None,
        "old_entrypoint": "json_loads_check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "duplicate_nested_key",
        "class": "duplicate_key",
        "path": None,
        "value": None,
        "old_entrypoint": "json_loads_check_payload",
        "expected_old_accept": True,
    },
    {
        "name": "extra_key_negative_control",
        "class": "extra_key",
        "path": "/summary",
        "value": {"__x128_extra__": 1},
        "old_entrypoint": "check_payload",
        "expected_old_accept": False,
    },
    {
        "name": "missing_key_negative_control",
        "class": "missing_key",
        "path": "/summary/n_cases",
        "value": "__DELETE__",
        "old_entrypoint": "check_payload",
        "expected_old_accept": False,
    },
    {
        "name": "null_to_false_negative_control",
        "class": "null_bool",
        "path": "/cases/0/C_T",
        "value": False,
        "old_entrypoint": "check_payload",
        "expected_old_accept": False,
    },
    {
        "name": "list_to_dict_negative_control",
        "class": "container_type",
        "path": "/cases",
        "value": {"0": {}},
        "old_entrypoint": "check_payload",
        "expected_old_accept": False,
    },
)

LEGAL_CONTROLS: tuple[dict[str, Any], ...] = (
    {"name": "int_float_equal", "actual": {"x": 1}, "expected": {"x": 1.0}},
    {
        "name": "nested_int_float_equal",
        "actual": {"x": [1, {"y": 2}]},
        "expected": {"x": [1.0, {"y": 2.0}]},
    },
    {"name": "bool_equal", "actual": {"x": True}, "expected": {"x": True}},
    {"name": "null_equal", "actual": {"x": None}, "expected": {"x": None}},
    {"name": "string_equal", "actual": {"x": "1"}, "expected": {"x": "1"}},
    {
        "name": "numeric_within_relative_tol",
        "actual": {"x": 1.0 + 5e-13},
        "expected": {"x": 1.0},
    },
    {"name": "zero_int_float_equal", "actual": {"x": 0}, "expected": {"x": 0.0}},
    {
        "name": "exact_nested_dict_list",
        "actual": {"x": [{"y": [1, 2]}]},
        "expected": {"x": [{"y": [1, 2]}]},
    },
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _base_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _join_path(parent: str, key: str) -> str:
    escaped = key.replace("~", "~0").replace("/", "~1")
    return f"{parent}/{escaped}"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare_strict(
    actual: Any,
    expected: Any,
    *,
    rel_tol: float = REL_TOL,
) -> dict[str, Any]:
    """Recursively compare JSON values without Python bool/number coercion."""

    mismatches: list[dict[str, Any]] = []
    max_relative = 0.0

    def mismatch(path: str, observed: Any, reference: Any, rel_diff: float | None) -> None:
        nonlocal max_relative
        if rel_diff is not None:
            max_relative = max(max_relative, rel_diff)
        mismatches.append(
            {
                "path": path or "<root>",
                "expected": reference,
                "actual": observed,
                "rel_diff": rel_diff,
            }
        )

    def walk(observed: Any, reference: Any, path: str) -> None:
        if reference is None or observed is None:
            if observed is not reference:
                mismatch(path, observed, reference, None)
            return
        if isinstance(reference, bool) or isinstance(observed, bool):
            if type(observed) is not type(reference) or observed != reference:
                mismatch(path, observed, reference, None)
            return
        if isinstance(reference, str) or isinstance(observed, str):
            if type(observed) is not type(reference) or observed != reference:
                mismatch(path, observed, reference, None)
            return
        if _is_number(reference) and _is_number(observed):
            try:
                observed_float = float(observed)
                reference_float = float(reference)
            except (OverflowError, ValueError):
                mismatch(path, observed, reference, None)
                return
            if not math.isfinite(observed_float) or not math.isfinite(reference_float):
                mismatch(path, observed, reference, None)
                return
            difference = abs(observed_float - reference_float)
            if difference == 0.0:
                return
            if reference_float == 0.0:
                mismatch(path, observed, reference, None)
                return
            relative = difference / abs(reference_float)
            if relative > rel_tol:
                mismatch(path, observed, reference, relative)
            return
        if isinstance(reference, dict) and isinstance(observed, dict):
            reference_keys = set(reference)
            observed_keys = set(observed)
            for key in sorted(reference_keys - observed_keys, key=str):
                mismatch(_join_path(path, str(key)), None, reference[key], None)
            for key in sorted(observed_keys - reference_keys, key=str):
                mismatch(_join_path(path, str(key)), observed[key], None, None)
            for key in sorted(reference_keys & observed_keys, key=str):
                walk(observed[key], reference[key], _join_path(path, str(key)))
            return
        if isinstance(reference, list) and isinstance(observed, list):
            if len(observed) != len(reference):
                mismatch(path, observed, reference, None)
                return
            for index, (observed_item, reference_item) in enumerate(
                zip(observed, reference)
            ):
                walk(observed_item, reference_item, _join_path(path, str(index)))
            return
        mismatch(path, observed, reference, None)

    walk(actual, expected, "")
    return {
        "max_relative_diff": max_relative,
        "mismatches": mismatches,
        "pass": not mismatches and max_relative <= rel_tol,
    }


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    """Load JSON while rejecting duplicate keys and non-finite constants."""

    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _get_path(value: Any, path: str) -> Any:
    current = value
    for token in path.strip("/").split("/"):
        if isinstance(current, list):
            current = current[int(token)]
        else:
            current = current[token]
    return current


def _set_path(value: Any, path: str, replacement: Any) -> None:
    tokens = path.strip("/").split("/")
    current = value
    for token in tokens[:-1]:
        current = current[int(token)] if isinstance(current, list) else current[token]
    final = tokens[-1]
    if isinstance(current, list):
        current[int(final)] = replacement
    else:
        current[final] = replacement


def _delete_path(value: Any, path: str) -> None:
    tokens = path.strip("/").split("/")
    current = value
    for token in tokens[:-1]:
        current = current[int(token)] if isinstance(current, list) else current[token]
    final = tokens[-1]
    if isinstance(current, list):
        current.pop(int(final))
    else:
        del current[final]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _raw_duplicate_text(expected: dict[str, Any], name: str) -> str:
    text = _canonical_json(expected)
    if name == "duplicate_same_key":
        old = '"lane": "X117"'
        new = '"lane": "X117", "lane": "X117"'
    elif name == "duplicate_shadow_key":
        old = '"n_transient_removal_supported": 0'
        new = '"n_transient_removal_supported": 2, "n_transient_removal_supported": 0'
    elif name == "duplicate_nested_key":
        old = '"pass": true'
        new = '"pass": false, "pass": true'
    else:
        raise ValueError(f"unknown duplicate-key mutation {name}")
    if old not in text:
        raise ValueError(f"duplicate-key anchor not found for {name}")
    return text.replace(old, new, 1)


def _import_x117(repo_root: Path) -> Any:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.suboff_accuracy import x117_initial_field_metrics

    return x117_initial_field_metrics


def _legacy_result(
    x117: Any,
    mutated: dict[str, Any],
    expected: dict[str, Any],
    spec: dict[str, Any],
) -> tuple[bool, str | None]:
    try:
        if spec["old_entrypoint"] in ("check_payload", "json_loads_check_payload"):
            errors = x117.check_payload(mutated, expected)
            return not errors, None if not errors else "; ".join(errors)
        if spec["old_entrypoint"] == "compare_metrics":
            path = spec["path"]
            observed_leaf = _get_path(mutated, path)
            reference_leaf = _get_path(expected, path)
            result = x117.compare_metrics(
                {"value": observed_leaf}, {"value": reference_leaf}
            )
            return bool(result["pass"]), None
    except Exception as error:  # The audit records crashes as non-acceptance.
        return False, f"{type(error).__name__}: {error}"
    raise ValueError(f"unsupported legacy entrypoint {spec['old_entrypoint']}")


def evaluate_mutations(
    expected: dict[str, Any], repo_root: Path
) -> list[dict[str, Any]]:
    x117 = _import_x117(repo_root)
    results: list[dict[str, Any]] = []
    for spec in MUTATION_SPECS:
        if spec["class"] == "duplicate_key":
            raw_text = _raw_duplicate_text(expected, spec["name"])
            try:
                parsed = json.loads(raw_text)
                old_accepted, old_error = _legacy_result(
                    x117, parsed, expected, spec
                )
            except Exception as error:
                old_accepted = False
                old_error = f"{type(error).__name__}: {error}"
            try:
                strict_value = load_json_strict(raw_text)
                strict_result = compare_strict(strict_value, expected)
                strict_rejected = not strict_result["pass"]
                strict_mismatches = strict_result["mismatches"]
                strict_error = None
            except Exception as error:
                strict_rejected = True
                strict_mismatches = []
                strict_error = f"{type(error).__name__}: {error}"
        else:
            mutated = copy.deepcopy(expected)
            if spec["class"] == "missing_key":
                _delete_path(mutated, spec["path"])
            elif spec["class"] == "extra_key":
                _get_path(mutated, spec["path"])["__x128_extra__"] = 1
            else:
                replacement = spec["value"]
                if replacement == "__STRING_SAME__":
                    replacement = repr(_get_path(expected, spec["path"]))
                elif replacement == "__DELETE__":
                    replacement = None
                _set_path(mutated, spec["path"], replacement)
            old_accepted, old_error = _legacy_result(x117, mutated, expected, spec)
            strict_result = compare_strict(mutated, expected)
            strict_rejected = not strict_result["pass"]
            strict_mismatches = strict_result["mismatches"]
            strict_error = None
        results.append(
            {
                "name": spec["name"],
                "class": spec["class"],
                "path": spec["path"],
                "old_entrypoint": spec["old_entrypoint"],
                "expected_old_accept": spec["expected_old_accept"],
                "old_accepted": old_accepted,
                "old_error": old_error,
                "old_matches_reference_expectation": old_accepted
                == spec["expected_old_accept"],
                "strict_rejected": strict_rejected,
                "strict_error": strict_error,
                "strict_mismatches": strict_mismatches,
                "pass": strict_rejected
                and old_accepted == spec["expected_old_accept"],
            }
        )
    return results


def evaluate_legal_controls() -> list[dict[str, Any]]:
    results = []
    for control in LEGAL_CONTROLS:
        comparison = compare_strict(control["actual"], control["expected"])
        results.append(
            {
                "name": control["name"],
                "pass": comparison["pass"],
                "max_relative_diff": comparison["max_relative_diff"],
                "mismatches": comparison["mismatches"],
            }
        )
    return results


def _source_artifacts(repo_root: Path) -> list[dict[str, str]]:
    paths = (
        Path("tools/suboff_accuracy/x117_initial_field_metrics.py"),
        Path("tools/suboff_accuracy/x117_test_initial_field_metrics.py"),
        DEFAULT_TARGET,
        Path("docs/suboff_accuracy/X117_initial_field_metrics.md"),
        Path("docs/suboff_accuracy/X117_prereg.json"),
        DEFAULT_PREREG,
    )
    artifacts = []
    for relative in paths:
        data = (repo_root / relative).read_bytes()
        artifacts.append(
            {"path": relative.as_posix(), "sha256": _sha256_bytes(data)}
        )
    return artifacts


def build_payload(
    repo_root: Path,
    *,
    generated_utc: str | None = None,
    base_commit: str | None = None,
) -> dict[str, Any]:
    target_text = (repo_root / DEFAULT_TARGET).read_text(encoding="utf-8")
    expected = load_json_strict(target_text)
    prereg = load_json_strict((repo_root / DEFAULT_PREREG).read_text(encoding="utf-8"))
    real_comparison = compare_strict(expected, expected)
    mutations = evaluate_mutations(expected, repo_root)
    legal_controls = evaluate_legal_controls()
    old_false_accepts = sum(row["old_accepted"] for row in mutations)
    strict_rejections = sum(row["strict_rejected"] for row in mutations)
    legal_passes = sum(row["pass"] for row in legal_controls)
    core_acceptance = bool(
        real_comparison["pass"]
        and old_false_accepts >= 12
        and strict_rejections == len(MUTATION_SPECS)
        and legal_passes == len(LEGAL_CONTROLS)
        and all(row["old_matches_reference_expectation"] for row in mutations)
    )
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "generated_utc": generated_utc
        or dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_commit": base_commit or _base_commit(repo_root),
        "scope": (
            "Static adversarial audit of X117 evidence comparators; "
            "0 solver steps, 0 remote jobs, no C_T accuracy claim"
        ),
        "target": {
            "path": DEFAULT_TARGET.as_posix(),
            "sha256": _sha256_text(target_text),
            "strict_self_compare_pass": real_comparison["pass"],
            "strict_self_compare_mismatches": real_comparison["mismatches"],
        },
        "source_artifacts": _source_artifacts(repo_root),
        "preregistration": prereg,
        "method": (
            "Copy the real payload, mutate one leaf or inject one duplicate key, "
            "then compare X117 check_payload/json.loads or leaf compare_metrics "
            "against the X128 recursive type-sensitive comparator and strict loader"
        ),
        "mutations": mutations,
        "legal_controls": legal_controls,
        "summary": {
            "n_mutations": len(mutations),
            "n_old_false_accepts": old_false_accepts,
            "n_old_rejections": len(mutations) - old_false_accepts,
            "preregistered_predicted_old_false_accepts": 15,
            "old_false_accept_magnitude_delta": old_false_accepts - 15,
            "n_old_reference_expectations_matched": sum(
                row["old_matches_reference_expectation"] for row in mutations
            ),
            "n_strict_rejections": strict_rejections,
            "n_strict_false_accepts": len(mutations) - strict_rejections,
            "n_legal_controls": len(legal_controls),
            "n_legal_controls_passed": legal_passes,
            "real_payload_strict_mismatches": len(
                real_comparison["mismatches"]
            ),
            "core_acceptance_pass": core_acceptance,
        },
        "findings": [
            {
                "severity": "medium",
                "title": "Python equality accepts bool/number substitutions",
                "evidence": (
                    "Nested bool-to-int and int/float-to-bool mutations pass "
                    "X117 check_payload because Python compares True == 1 and "
                    "False == 0."
                ),
            },
            {
                "severity": "medium",
                "title": "Leaf compare_metrics accepts numeric strings",
                "evidence": (
                    "Exact numeric strings are converted with float() and pass "
                    "the legacy leaf comparator."
                ),
            },
            {
                "severity": "low",
                "title": "Default JSON loading accepts duplicate keys",
                "evidence": (
                    "Same-key and shadowed duplicate-key documents parse to the "
                    "expected final value and pass X117 check_payload."
                ),
            },
            {
                "severity": "info",
                "title": "One predeclared magnitude prediction was not reproduced",
                "evidence": (
                    "The tiny-float-to-False leaf mutation is rejected because "
                    "X117 compare_metrics also applies its final max_relative "
                    "gate; observed old false accepts are 14 rather than 15."
                ),
            },
        ],
        "checks_not_run": [
            "No flow-solver step or field output",
            "No remote or GPU job",
            "No stationarity or experimental C_T assessment",
            "No external reviewer sign-off",
            "No concurrent-writer or filesystem fault injection",
        ],
        "independence_limitations": (
            "X128 reimplements the strict comparator without calling X117 metric "
            "code; X117 is imported only to reproduce legacy acceptance. This is "
            "an independent implementation, not an external reviewer signature."
        ),
        "disposition": (
            "Request changes to X117 evidence comparison before treating --check "
            "as a type-sensitive reproducibility gate. The real X117 payload "
            "passes the X128 strict gate; physical drag accuracy remains untested."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X128 — adversarial audit of X117 evidence comparators",
        "",
        f"Generated UTC: {payload['generated_utc']}",
        "",
        "## Scope and method",
        "",
        payload["scope"],
        "",
        payload["method"],
        "",
        "The strict comparator treats booleans, nulls, strings, numbers, objects, "
        "and arrays as distinct JSON kinds. Integer and floating-point values may "
        "compare numerically when finite and within the frozen tolerance. The "
        "strict loader rejects duplicate keys and non-finite constants.",
        "",
        "## Results",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| mutations | {summary['n_mutations']} |",
        f"| X117 false accepts | {summary['n_old_false_accepts']} |",
        f"| X117 rejections | {summary['n_old_rejections']} |",
        f"| preregistered predicted false accepts | {summary['preregistered_predicted_old_false_accepts']} |",
        f"| magnitude delta | {summary['old_false_accept_magnitude_delta']} |",
        f"| X128 strict rejections | {summary['n_strict_rejections']} |",
        f"| X128 strict false accepts | {summary['n_strict_false_accepts']} |",
        f"| legal controls passed | {summary['n_legal_controls_passed']}/{summary['n_legal_controls']} |",
        f"| real-payload strict mismatches | {summary['real_payload_strict_mismatches']} |",
        f"| core acceptance | {summary['core_acceptance_pass']} |",
        "",
        "## Mutation evidence",
        "",
        "| mutation | class | old entrypoint | old accepted | strict rejected | expectation matched |",
        "|---|---|---|---|:---:|:---:|",
    ]
    for row in payload["mutations"]:
        lines.append(
            f"| {row['name']} | {row['class']} | {row['old_entrypoint']} | "
            f"{row['old_accepted']} | {row['strict_rejected']} | "
            f"{row['old_matches_reference_expectation']} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
        ]
    )
    for finding in payload["findings"]:
        lines.append(
            f"- **{finding['severity'].upper()}** — {finding['title']}: "
            f"{finding['evidence']}"
        )
    lines.extend(
        [
            "",
            "## Checks and limitations",
            "",
            f"- {payload['independence_limitations']}",
            "- The audit changes no X117 source or test assertion.",
            "- The strict gate is a reference implementation and repair proposal; "
            "caller migration requires separate review.",
        ]
    )
    for item in payload["checks_not_run"]:
        lines.append(f"- Not run: {item}.")
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            payload["disposition"],
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def check_payload(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    comparison = compare_strict(actual, expected)
    return [row["path"] for row in comparison["mismatches"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", default="check", choices=("run", "check", "selftest")
    )
    parser.add_argument("--check", action="store_true", dest="check_alias")
    args = parser.parse_args(argv)
    if args.check_alias:
        args.command = "check"
    repo_root = _repo_root()
    if args.command == "selftest":
        payload = build_payload(repo_root)
        print(
            json.dumps(
                {"selftest": "PASS" if payload["summary"]["core_acceptance_pass"] else "FAIL", "summary": payload["summary"]},
                ensure_ascii=False,
            )
        )
        return 0 if payload["summary"]["core_acceptance_pass"] else 1
    out_json = repo_root / DEFAULT_OUT_JSON
    out_md = repo_root / DEFAULT_OUT_MD
    if args.command == "run":
        payload = build_payload(repo_root)
        out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        out_md.write_text(render_markdown(payload), encoding="utf-8")
        print(
            json.dumps(
                {"written": [DEFAULT_OUT_JSON.as_posix(), DEFAULT_OUT_MD.as_posix()], "summary": payload["summary"]},
                ensure_ascii=False,
            )
        )
        return 0
    actual = load_json_strict(out_json.read_text(encoding="utf-8"))
    expected = build_payload(
        repo_root,
        generated_utc=actual.get("generated_utc"),
        base_commit=actual.get("base_commit"),
    )
    errors = check_payload(actual, expected)
    if out_md.read_text(encoding="utf-8") != render_markdown(actual):
        errors.append("/markdown")
    print(
        json.dumps(
            {"check": "PASS" if not errors else "FAIL", "errors": errors, "summary": actual.get("summary")},
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
