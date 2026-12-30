"""X178: adversarial audit of the X173 evidence-file contract.

The audit keeps the X170 raw artifacts and X173 Markdown fixed, mutates only the
X173 evidence JSON text/type/time fields, and compares the legacy X173 check
with a strict JSON parser, recursive type-sensitive comparison, and UTC time
validation. It also recomputes the twelve force-observer arms with standard
library arithmetic rather than calling the X173 recomputation helpers.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import re
import tempfile
from unittest import mock
from pathlib import Path
from typing import Any, Callable, Sequence

from tools.suboff_accuracy import x173_x170_observable_audit as x173

ROOT = Path(__file__).resolve().parents[2]
X173_JSON = ROOT / "docs/suboff_accuracy/X173_x170_observable_audit.json"
X173_MARKDOWN = ROOT / "docs/suboff_accuracy/X173_x170_observable_audit.md"
X173_PREREG = ROOT / "docs/suboff_accuracy/X173_prereg.json"
X173_TOOL = ROOT / "tools/suboff_accuracy/x173_x170_observable_audit.py"
X170_JSON = ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json"
X170_TOOL = ROOT / "tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py"
PREREG_PATH = ROOT / "docs/suboff_accuracy/X178_prereg.json"
DEFAULT_OUTPUT = ROOT / "docs/suboff_accuracy/X178_x173_evidence_gate_audit.json"
DEFAULT_MARKDOWN = ROOT / "docs/suboff_accuracy/X178_x173_evidence_gate_audit.md"

SCHEMA = "tensorlbm.suboff-accuracy/x178-x173-evidence-gate-audit/v1"
EXPECTED_HASHES = {
    "x173_json": "e7e53a6c5407ebd8a2b25bfddfe2226a72f429316148c666219eec89f8ded30e",
    "x173_markdown": "8d4744f6752f8b80f96824dc58f9b5ce693531dc086823205a4439b30333017e",
    "x173_prereg": "2ae75c3fa3896256878607e257c68a8f2aadbb5d2f53f72f9fbf8446fec501a5",
    "x173_tool": "137b139e93d4b6af4266747de6ae668590f29721eab53ac4719329d57d9959df",
    "x170_json": "e58b964dac960bb09916ff9f88ef65679291ca8cf2a66fc23244ba69a726cc76",
    "x170_tool": "d30d7f6bc8f086ebf80fc7e58c9858172e35e7bc137a82e970d61357f0b49718",
}
MAX_RECOMPUTE_REL_DIFF = 1.0e-12
MUTATION_CLASSES = (
    "duplicate_top_level_key",
    "duplicate_nested_key",
    "duplicate_same_value_key",
    "nan_in_overwritten_duplicate",
    "infinity_in_overwritten_duplicate",
    "huge_exponent_in_overwritten_duplicate",
    "int_to_float_coercion",
    "bool_to_int_coercion",
    "nested_int_to_float_coercion",
    "invalid_created_at_string",
    "nonstring_created_at",
    "naive_created_at_no_timezone",
)
LEGAL_CONTROLS = (
    "canonical",
    "whitespace_only",
    "key_order_only",
    "unicode_escape_only",
)
UTC_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


class AuditError(ValueError):
    """Raised when an evidence bundle violates the frozen audit contract."""


def _fail(message: str) -> None:
    raise AuditError(message)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hashes() -> dict[str, str]:
    return {
        "x173_json": _sha256_file(X173_JSON),
        "x173_markdown": _sha256_file(X173_MARKDOWN),
        "x173_prereg": _sha256_file(X173_PREREG),
        "x173_tool": _sha256_file(X173_TOOL),
        "x170_json": _sha256_file(X170_JSON),
        "x170_tool": _sha256_file(X170_TOOL),
    }


def verify_canonical_hashes() -> dict[str, str]:
    actual = _canonical_hashes()
    for key, expected in EXPECTED_HASHES.items():
        if actual[key] != expected:
            _fail(f"canonical hash drift: {key}")
    return actual


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    _fail(f"non-finite JSON constant: {token}")


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _fail(f"non-finite JSON float: {token}")
    return value


def strict_json_loads(text: str) -> Any:
    """Parse JSON without duplicate keys, NaN, Infinity, or float overflow."""

    return json.loads(
        text,
        object_pairs_hook=_no_duplicate_pairs,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def typed_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    """Compare JSON values without Python's bool/int or int/float coercion."""

    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            typed_equal(actual[key], expected[key], f"{path}.{key}") for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            typed_equal(a, e, f"{path}[{index}]")
            for index, (a, e) in enumerate(zip(actual, expected))
        )
    if isinstance(expected, float):
        return math.isfinite(actual) and actual == expected
    return actual == expected


def validate_created_at(value: Any) -> None:
    if not isinstance(value, str) or not UTC_RE.fullmatch(value):
        _fail("created_at must be an ISO-8601 UTC timestamp with an explicit offset")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AuditError("created_at is not a valid ISO-8601 timestamp") from exc
    if parsed.utcoffset() != dt.timedelta(0):
        _fail("created_at must use UTC")


def strict_validate_text(text: str, canonical: dict[str, Any]) -> dict[str, Any]:
    parsed = strict_json_loads(text)
    if not isinstance(parsed, dict):
        _fail("top-level evidence value must be an object")
    validate_created_at(parsed.get("created_at"))
    if not typed_equal(parsed, canonical):
        _fail("evidence differs from the canonical typed value")
    return parsed


def load_canonical() -> tuple[dict[str, Any], str, dict[str, str]]:
    hashes = verify_canonical_hashes()
    text = X173_JSON.read_text(encoding="utf-8")
    canonical = strict_json_loads(text)
    if not isinstance(canonical, dict):
        _fail("canonical X173 evidence must be an object")
    validate_created_at(canonical.get("created_at"))
    return canonical, text, hashes


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        _fail(f"mutation anchor count is {text.count(old)}, expected 1: {old!r}")
    return text.replace(old, new, 1)


def _insert_top_level_duplicate(text: str, key: str, raw_value: str) -> str:
    if not text.startswith("{\n"):
        _fail("canonical evidence must start with a top-level object")
    return '{\n  "' + key + '": ' + raw_value + ",\n" + text[2:]


def _mutate_duplicate_top_level_key(text: str, canonical: dict[str, Any]) -> str:
    return _insert_top_level_duplicate(text, "schema", '"forged"')


def _mutate_duplicate_nested_key(text: str, canonical: dict[str, Any]) -> str:
    anchor = '"arms": [\n    {\n'
    return _replace_once(text, anchor, anchor + '      "run_id": "forged",\n')


def _mutate_duplicate_same_value_key(text: str, canonical: dict[str, Any]) -> str:
    return _insert_top_level_duplicate(text, "schema", json.dumps(canonical["schema"]))


def _mutate_nan_duplicate(text: str, canonical: dict[str, Any]) -> str:
    return _insert_top_level_duplicate(text, "schema", "NaN")


def _mutate_infinity_duplicate(text: str, canonical: dict[str, Any]) -> str:
    return _insert_top_level_duplicate(text, "schema", "Infinity")


def _mutate_huge_exponent_duplicate(text: str, canonical: dict[str, Any]) -> str:
    return _insert_top_level_duplicate(text, "schema", "1e400")


def _mutate_int_to_float(text: str, canonical: dict[str, Any]) -> str:
    return _replace_once(text, '"arms_recomputed": 12', '"arms_recomputed": 12.0')


def _replace_first(text: str, old: str, new: str) -> str:
    if old not in text:
        _fail(f"mutation anchor is absent: {old!r}")
    return text.replace(old, new, 1)


def _mutate_bool_to_int(text: str, canonical: dict[str, Any]) -> str:
    return _replace_once(
        text,
        '"summary": {\n    "all_runs_stationary": false',
        '"summary": {\n    "all_runs_stationary": 0',
    )


def _mutate_nested_int_to_float(text: str, canonical: dict[str, Any]) -> str:
    return _replace_first(text, '"L": 20', '"L": 20.0')


def _replace_created_at(text: str, canonical: dict[str, Any], raw_value: str) -> str:
    old = json.dumps(canonical["created_at"], ensure_ascii=False)
    return _replace_once(text, old, raw_value)


def _mutate_invalid_created_at(text: str, canonical: dict[str, Any]) -> str:
    return _replace_created_at(text, canonical, '"not-a-timestamp"')


def _mutate_nonstring_created_at(text: str, canonical: dict[str, Any]) -> str:
    return _replace_created_at(text, canonical, "123")


def _mutate_naive_created_at(text: str, canonical: dict[str, Any]) -> str:
    naive = canonical["created_at"].replace("+00:00", "").replace("Z", "")
    return _replace_created_at(text, canonical, json.dumps(naive))


MUTATORS: dict[str, Callable[[str, dict[str, Any]], str]] = {
    "duplicate_top_level_key": _mutate_duplicate_top_level_key,
    "duplicate_nested_key": _mutate_duplicate_nested_key,
    "duplicate_same_value_key": _mutate_duplicate_same_value_key,
    "nan_in_overwritten_duplicate": _mutate_nan_duplicate,
    "infinity_in_overwritten_duplicate": _mutate_infinity_duplicate,
    "huge_exponent_in_overwritten_duplicate": _mutate_huge_exponent_duplicate,
    "int_to_float_coercion": _mutate_int_to_float,
    "bool_to_int_coercion": _mutate_bool_to_int,
    "nested_int_to_float_coercion": _mutate_nested_int_to_float,
    "invalid_created_at_string": _mutate_invalid_created_at,
    "nonstring_created_at": _mutate_nonstring_created_at,
    "naive_created_at_no_timezone": _mutate_naive_created_at,
}


def _reverse_mapping_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_mapping_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_mapping_order(item) for item in value]
    return value


def legal_control_text(name: str, canonical: dict[str, Any], canonical_text: str) -> str:
    if name == "canonical":
        return canonical_text
    if name == "whitespace_only":
        return json.dumps(canonical, ensure_ascii=False, sort_keys=True, indent=4) + "\n"
    if name == "key_order_only":
        return (
            json.dumps(
                _reverse_mapping_order(canonical),
                ensure_ascii=False,
                sort_keys=False,
                indent=2,
            )
            + "\n"
        )
    if name == "unicode_escape_only":
        return json.dumps(canonical, ensure_ascii=True, sort_keys=True, indent=2) + "\n"
    _fail(f"unknown legal control: {name}")


def canonical_legacy_campaign(canonical: dict[str, Any]) -> list[dict[str, Any]]:
    """Run the legacy mutation campaign once and bind it to the canonical evidence."""

    target = strict_json_loads(X170_JSON.read_text(encoding="utf-8"))
    campaign = x173.run_mutation_campaign(target)
    if campaign != canonical["mutation_campaign"]:
        _fail("canonical X173 mutation campaign is not reproducible")
    return campaign


def run_x173_check(
    text: str, legacy_campaign: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Exercise X173.check_evidence with its identical canonical campaign cached."""

    with tempfile.TemporaryDirectory(prefix="x178_") as tmp:
        path = Path(tmp) / "evidence.json"
        path.write_text(text, encoding="utf-8")
        try:
            with mock.patch.object(
                x173, "run_mutation_campaign", return_value=copy.deepcopy(list(legacy_campaign))
            ):
                x173.check_evidence(path, X173_MARKDOWN)
        except Exception as exc:  # noqa: BLE001 - normalized into audit evidence
            return {"rc": 1, "accepted": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"rc": 0, "accepted": True, "error": ""}


def run_strict_check(text: str, canonical: dict[str, Any]) -> dict[str, Any]:
    try:
        strict_validate_text(text, canonical)
    except Exception as exc:  # noqa: BLE001 - normalized into audit evidence
        return {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"accepted": True, "error": ""}


def run_campaign(
    canonical: dict[str, Any],
    canonical_text: str,
    legacy_campaign: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mutations: list[dict[str, Any]] = []
    for name in MUTATION_CLASSES:
        text = MUTATORS[name](canonical_text, canonical)
        legacy = run_x173_check(text, legacy_campaign)
        strict = run_strict_check(text, canonical)
        mutations.append(
            {
                "mutation": name,
                "x173_check_rc": legacy["rc"],
                "x173_check_accepted": legacy["accepted"],
                "x173_error": legacy["error"],
                "x178_strict_accepted": strict["accepted"],
                "x178_rejection_reason": strict["error"],
                "expected_x173_accept": True,
                "expected_x178_reject": True,
            }
        )
    controls: list[dict[str, Any]] = []
    for name in LEGAL_CONTROLS:
        text = legal_control_text(name, canonical, canonical_text)
        legacy = run_x173_check(text, legacy_campaign)
        strict = run_strict_check(text, canonical)
        controls.append(
            {
                "control": name,
                "x173_check_rc": legacy["rc"],
                "x173_check_accepted": legacy["accepted"],
                "x173_error": legacy["error"],
                "x178_strict_accepted": strict["accepted"],
                "x178_error": strict["error"],
                "expected_accept": True,
            }
        )
    return mutations, controls


def _mean(values: Sequence[float]) -> float:
    if not values:
        _fail("cannot average an empty sequence")
    return math.fsum(float(value) for value in values) / len(values)


def _relative_difference(actual: float, expected: float) -> float:
    if expected == 0.0:
        return abs(actual - expected)
    return abs(actual - expected) / abs(expected)


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        _fail("OLS requires at least two paired observations")
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    sxx = math.fsum((x - x_mean) ** 2 for x in xs)
    if sxx <= 0.0:
        _fail("OLS requires distinct abscissae")
    return math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / sxx


def independent_recompute(canonical: dict[str, Any]) -> dict[str, Any]:
    """Recompute X173's physical observables without calling X173 helpers."""

    target = strict_json_loads(X170_JSON.read_text(encoding="utf-8"))
    arms = {row["run_id"]: row for row in canonical["arms"]}
    if len(arms) != 12:
        _fail("canonical X173 evidence does not contain twelve arms")
    max_rel = 0.0
    checked_values = 0
    recomputed: list[dict[str, Any]] = []
    for run in target["runs"]:
        entries = run["artifact"]["ct_time_series"]
        window = entries[int(run["warmup_steps"]) :]
        cv = _mean([entry["ct_cv"] for entry in window])
        wall = _mean([entry["ct_wall_total"] for entry in window])
        friction = _mean([entry["ct_fric"] for entry in window])
        observer = abs(cv - wall) / max(abs(cv), 1.0e-30) * 100.0
        evidence = arms[run["run_id"]]
        pairs = {
            "ct_cv_mean": (cv, evidence["ct_cv_mean"]),
            "ct_wall_total_mean": (wall, evidence["ct_wall_total_mean"]),
            "ct_friction_mean": (friction, evidence["ct_friction_mean"]),
            "same_window_observer_difference_pct": (
                observer,
                evidence["same_window_observer_difference_pct"],
            ),
        }
        row: dict[str, Any] = {
            "run_id": run["run_id"],
            "ct_cv_mean": cv,
            "ct_wall_total_mean": wall,
            "ct_friction_mean": friction,
            "same_window_observer_difference_pct": observer,
        }
        for key, (actual, expected) in pairs.items():
            rel = _relative_difference(actual, expected)
            row[f"{key}_rel_diff"] = rel
            max_rel = max(max_rel, rel)
            checked_values += 1
        recomputed.append(row)

    comparison_rel: list[float] = []
    for comparison in canonical["comparisons"]:
        length = comparison["L"]
        selected = sorted(
            (run for run in target["runs"] if run["L"] == length and not run["repeat"]),
            key=lambda run: run["u_in"],
        )
        xs = [run["Ma"] for run in selected]
        cv_values = [
            _mean(
                [
                    entry["ct_cv"]
                    for entry in run["artifact"]["ct_time_series"][
                        int(run["warmup_steps"]) :
                    ]
                ]
            )
            for run in selected
        ]
        wall_values = [
            _mean(
                [
                    entry["ct_wall_total"]
                    for entry in run["artifact"]["ct_time_series"][
                        int(run["warmup_steps"]) :
                    ]
                ]
            )
            for run in selected
        ]
        cv_slope = _ols_slope(xs, cv_values)
        wall_slope = _ols_slope(xs, wall_values)
        cv_rel = _relative_difference(cv_slope, comparison["ct_cv"]["fit"]["slope"])
        wall_rel = _relative_difference(
            wall_slope, comparison["ct_wall_total"]["fit"]["slope"]
        )
        comparison_rel.extend([cv_rel, wall_rel])
        max_rel = max(max_rel, cv_rel, wall_rel)
        checked_values += 2
    if max_rel > MAX_RECOMPUTE_REL_DIFF:
        _fail(f"independent recompute relative difference {max_rel} exceeds gate")
    return {
        "arms_recomputed": len(recomputed),
        "values_checked": checked_values,
        "max_relative_difference": max_rel,
        "threshold": MAX_RECOMPUTE_REL_DIFF,
        "arms": recomputed,
        "slope_relative_differences": comparison_rel,
    }


def _campaign_passed(mutations: Sequence[dict[str, Any]], controls: Sequence[dict[str, Any]]) -> bool:
    return (
        len(mutations) == len(MUTATION_CLASSES)
        and all(row["x173_check_accepted"] for row in mutations)
        and all(not row["x178_strict_accepted"] for row in mutations)
        and len(controls) == len(LEGAL_CONTROLS)
        and all(row["x173_check_accepted"] and row["x178_strict_accepted"] for row in controls)
    )


def build_evidence(
    canonical: dict[str, Any],
    canonical_text: str,
    hashes: dict[str, str],
    mutations: Sequence[dict[str, Any]],
    controls: Sequence[dict[str, Any]],
    recompute: dict[str, Any],
    created_at: str,
) -> dict[str, Any]:
    false_accepts = sum(row["x173_check_accepted"] for row in mutations)
    strict_rejects = sum(not row["x178_strict_accepted"] for row in mutations)
    legal_accepts = sum(row["x178_strict_accepted"] for row in controls)
    summary = {
        "mutation_classes": len(mutations),
        "x173_false_accepts": false_accepts,
        "x178_strict_rejections": strict_rejects,
        "legal_controls": len(controls),
        "x178_legal_accepts": legal_accepts,
        "campaign_passed": _campaign_passed(mutations, controls),
        "independent_arms_recomputed": recompute["arms_recomputed"],
        "independent_max_relative_difference": recompute["max_relative_difference"],
    }
    findings = [
        {
            "severity": "BLOCKING",
            "title": "X173 accepts duplicate keys and overwritten non-finite values",
            "evidence": {
                "classes": [
                    row["mutation"]
                    for row in mutations
                    if row["mutation"]
                    in {
                        "duplicate_top_level_key",
                        "duplicate_nested_key",
                        "duplicate_same_value_key",
                        "nan_in_overwritten_duplicate",
                        "infinity_in_overwritten_duplicate",
                        "huge_exponent_in_overwritten_duplicate",
                    }
                ],
                "x173_accepted": sum(
                    row["x173_check_accepted"]
                    for row in mutations
                    if row["mutation"]
                    in {
                        "duplicate_top_level_key",
                        "duplicate_nested_key",
                        "duplicate_same_value_key",
                        "nan_in_overwritten_duplicate",
                        "infinity_in_overwritten_duplicate",
                        "huge_exponent_in_overwritten_duplicate",
                    }
                ),
            },
            "affected_scope": "Any downstream consumer that treats X173 --check as a raw-file integrity boundary.",
            "remediation": "Parse with object_pairs_hook duplicate rejection, parse_constant rejection, and finite-float enforcement before semantic comparison.",
        },
        {
            "severity": "HIGH",
            "title": "X173 accepts bool/int and int/float type coercion",
            "evidence": {
                "classes": [
                    "int_to_float_coercion",
                    "bool_to_int_coercion",
                    "nested_int_to_float_coercion",
                ],
                "x173_accepted": sum(
                    row["x173_check_accepted"]
                    for row in mutations
                    if row["mutation"]
                    in {
                        "int_to_float_coercion",
                        "bool_to_int_coercion",
                        "nested_int_to_float_coercion",
                    }
                ),
            },
            "affected_scope": "Machine-readable evidence schemas where false and 0, or 12 and 12.0, are not interchangeable.",
            "remediation": "Use recursive type-sensitive comparison; reject type changes even when Python equality returns true.",
        },
        {
            "severity": "HIGH",
            "title": "X173 does not validate created_at semantics",
            "evidence": {
                "classes": [
                    "invalid_created_at_string",
                    "nonstring_created_at",
                    "naive_created_at_no_timezone",
                ],
                "x173_accepted": sum(
                    row["x173_check_accepted"]
                    for row in mutations
                    if row["mutation"]
                    in {
                        "invalid_created_at_string",
                        "nonstring_created_at",
                        "naive_created_at_no_timezone",
                    }
                ),
            },
            "affected_scope": "Audit chronology and preregistration-before-run ordering.",
            "remediation": "Require a parseable ISO-8601 timestamp with explicit UTC offset before rebuilding evidence.",
        },
        {
            "severity": "MEDIUM",
            "title": "Existing X173 tests assert parsed equality, not the raw JSON contract",
            "evidence": {
                "baseline_pytest": "73 passed, 0 failed, 0 skipped",
                "false_accepts": false_accepts,
            },
            "affected_scope": "Regression coverage for evidence parsing and schema typing.",
            "remediation": "Add raw-text mutation tests for duplicate keys, non-finite constants, numeric types, and timestamp validation.",
        },
        {
            "severity": "LOW",
            "title": "Physical observer conclusion is unchanged by this audit",
            "evidence": {
                "independent_max_relative_difference": recompute["max_relative_difference"],
                "arms": recompute["arms_recomputed"],
            },
            "affected_scope": "Interpretation of X170/X173 as physical drag accuracy evidence.",
            "remediation": "Keep all arms non-stationary and diagnostic; require independent force-observer validation before engineering use.",
        },
    ]
    return {
        "schema": SCHEMA,
        "created_at": created_at,
        "target": {
            "artifact": "docs/suboff_accuracy/X173_x170_observable_audit.json",
            "artifact_sha256": hashes["x173_json"],
            "markdown": "docs/suboff_accuracy/X173_x170_observable_audit.md",
            "markdown_sha256": hashes["x173_markdown"],
            "prereg": "docs/suboff_accuracy/X173_prereg.json",
            "prereg_sha256": hashes["x173_prereg"],
            "tool": "tools/suboff_accuracy/x173_x170_observable_audit.py",
            "tool_sha256": hashes["x173_tool"],
            "x170_artifact_sha256": hashes["x170_json"],
            "x170_tool_sha256": hashes["x170_tool"],
            "reviewed_commit": "23988540075c24ecd9dc794f5bb289c68b707d68",
        },
        "thresholds": {
            "max_recompute_rel_diff": MAX_RECOMPUTE_REL_DIFF,
            "expected_x173_false_accepts": 12,
            "minimum_x173_false_accepts": 10,
            "expected_x178_strict_rejections": 12,
            "expected_legal_control_accepts": 4,
        },
        "summary": summary,
        "independent_recompute": recompute,
        "mutation_campaign": list(mutations),
        "legal_controls": list(controls),
        "findings": findings,
        "independence_limitations": [
            "Same executor and repository; no different-model or human review.",
            "No solver step, remote job, GPU job, or new physical computation.",
            "Code inspection preceded preregistration; no blind solver prediction is claimed.",
            "The strict gate is a proposed evidence boundary, not a production solver modification.",
            "For file-level mutations, the identical canonical X173 mutation campaign is cached after one full reproduction; the check_evidence parse/rebuild/compare path is unchanged.",
        ],
        "scope_checks": [
            "Verified six canonical X170/X173 file hashes.",
            "Reproduced the canonical X173 mutation campaign once, then ran twelve predeclared raw-text/type/time mutations through X173.check_evidence with that identical campaign cached.",
            "Ran the same mutations through strict JSON parsing, typed comparison, and UTC validation.",
            "Ran four semantics-preserving format controls through both gates.",
            "Independently recomputed twelve arm means, observer differences, and four OLS slopes.",
        ],
        "checks_not_run": [
            "New solver or remote computation.",
            "Main-anchor experimental C_T comparison.",
            "Independent solver or independent force-observer implementation.",
            "Long-time stationarity or grid-convergence study.",
            "Different-model independent review.",
        ],
        "reference_qualification": "No experimental reference is used. This is an evidence-contract audit, not a physical accuracy validation.",
        "overstated_claims": [
            "X173's physical observer recomputation is reproduced within 1e-12; this audit does not establish physical drag accuracy.",
            "A green X173 pytest suite does not establish raw JSON parse/type integrity.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X173_EVIDENCE_PARSER",
        "status": "待独立复核",
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X178 — adversarial audit of the X173 evidence-file contract",
        "",
        f"**Disposition: {evidence['disposition']}.** Status: **{evidence['status']}**.",
        "",
        "## Scope and reference qualification",
        "",
        "This audit keeps the X170 raw artifacts, X173 Markdown, X173 preregistration, and both tool files fixed by SHA-256. "
        "It mutates only the X173 evidence JSON text, numeric types, and `created_at` field. "
        "No experimental reference is used and no physical accuracy claim is made.",
        "",
        "## Method",
        "",
        "The legacy path calls `x173.check_evidence`; its identical canonical mutation campaign is cached after one full reproduction so the file-level parse/rebuild/compare path can be tested without rerunning the same four subprocess mutations. "
        "The strict path rejects duplicate JSON keys, non-finite constants, float overflow, "
        "recursive type changes, and non-UTC timestamps before comparing with the canonical typed value. "
        "Independent physical recomputation uses standard-library `math.fsum` and OLS formulas rather than X173 recomputation helpers.",
        "",
        "## Results",
        "",
        f"- X173 false accepts: **{summary['x173_false_accepts']}/{summary['mutation_classes']}**.",
        f"- X178 strict rejections: **{summary['x178_strict_rejections']}/{summary['mutation_classes']}**.",
        f"- Legal controls accepted by X178: **{summary['x178_legal_accepts']}/{summary['legal_controls']}**.",
        f"- Independent arms recomputed: **{summary['independent_arms_recomputed']}/12**.",
        f"- Independent maximum relative difference: **{summary['independent_max_relative_difference']:.3e}** (gate {evidence['thresholds']['max_recompute_rel_diff']:.0e}).",
        "",
        "| mutation | X173 rc | X173 accepted | X178 accepted | X178 rejection |",
        "|---|---:|---|---:|---|",
    ]
    for row in evidence["mutation_campaign"]:
        lines.append(
            f"| {row['mutation']} | {row['x173_check_rc']} | {row['x173_check_accepted']} | "
            f"{row['x178_strict_accepted']} | {row['x178_rejection_reason']} |"
        )
    lines.extend(
        [
            "",
            "| legal control | X173 accepted | X178 accepted |",
            "|---|---:|---:|",
        ]
    )
    for row in evidence["legal_controls"]:
        lines.append(
            f"| {row['control']} | {row['x173_check_accepted']} | {row['x178_strict_accepted']} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
            "| severity | finding | evidence | remediation |",
            "|---|---|---|---|",
        ]
    )
    for finding in evidence["findings"]:
        evidence_text = json.dumps(finding["evidence"], ensure_ascii=False, sort_keys=True)
        lines.append(
            f"| {finding['severity']} | {finding['title']} | `{evidence_text}` | {finding['remediation']} |"
        )
    lines.extend(
        [
            "",
            "## Limitations and checks not run",
            "",
            "- Same executor and repository; no different-model or human review.",
            "- No solver step, remote job, GPU job, or new physical computation.",
            "- No main-anchor experimental comparison, long-time stationarity, or grid-convergence study.",
            "- Code inspection preceded preregistration; no blind solver prediction is claimed.",
            "- This audit does not replace professional review or sign-off.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x178_x173_evidence_gate_audit.py --check",
            "PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x178_test_x173_evidence_gate_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    canonical, text, hashes = load_canonical()
    legacy_campaign = canonical_legacy_campaign(canonical)
    mutations, controls = run_campaign(canonical, text, legacy_campaign)
    recompute = independent_recompute(canonical)
    evidence = build_evidence(
        canonical,
        text,
        hashes,
        mutations,
        controls,
        recompute,
        created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
    )
    output.write_text(
        json.dumps(evidence, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    markdown.write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def check_evidence(output: Path, markdown: Path) -> dict[str, Any]:
    canonical, text, hashes = load_canonical()
    committed = strict_json_loads(output.read_text(encoding="utf-8"))
    validate_created_at(committed.get("created_at"))
    legacy_campaign = canonical_legacy_campaign(canonical)
    mutations, controls = run_campaign(canonical, text, legacy_campaign)
    recompute = independent_recompute(canonical)
    expected = build_evidence(
        canonical,
        text,
        hashes,
        mutations,
        controls,
        recompute,
        created_at=committed["created_at"],
    )
    if not typed_equal(committed, expected):
        _fail("committed X178 JSON is not reproducible under the typed contract")
    if markdown.read_text(encoding="utf-8") != render_markdown(expected):
        _fail("committed X178 Markdown is not reproducible")
    return expected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write audit evidence and report")
    mode.add_argument("--check", action="store_true", help="recompute and validate committed evidence")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    args = parser.parse_args(argv)
    try:
        evidence = (
            write_evidence(args.output, args.markdown)
            if args.write
            else check_evidence(args.output, args.markdown)
        )
    except (AuditError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"X178 check FAIL: {type(exc).__name__}: {exc}")
        return 1
    summary = evidence["summary"]
    print(
        "X178 check PASS: "
        f"x173_false_accepts={summary['x173_false_accepts']}/12, "
        f"strict_rejects={summary['x178_strict_rejections']}/12, "
        f"legal_accepts={summary['x178_legal_accepts']}/4, "
        f"independent_max_rel={summary['independent_max_relative_difference']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
