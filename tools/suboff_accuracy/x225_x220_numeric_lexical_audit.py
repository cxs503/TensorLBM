#!/usr/bin/env python3
"""X225 residual numeric-lexical audit of the X220 evidence gate.

The audit changes one JSON float token at a time to a decimal with a different
exact value but the same binary float value.  It is static: no solver step,
remote job, or physical resistance claim is made.
"""

from __future__ import annotations

import argparse
import decimal
import hashlib
import json
import math
import pathlib
import platform
import struct
import sys
from typing import Any

from tools.suboff_accuracy import x220_x215_numeric_audit as x220

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs/suboff_accuracy/X225_x220_numeric_lexical_audit.json"
OUT_MD = REPO_ROOT / "docs/suboff_accuracy/X225_x220_numeric_lexical_audit.md"
PREREG = REPO_ROOT / "docs/suboff_accuracy/X225_prereg.json"
TARGET_COMMIT = "7794a22cf1461b2a4cbda150159d441191941cec"
TARGET_X220_SHA256 = "ae9be01f41af472ed01d637f6035852a767331ddd5874c71df742fa0c81035ce"
PREREG_CREATED_AT = "2026-12-30T18:04:19.124004+00:00"
N_MUTATIONS = 12
N_LEGAL_CONTROLS = 10

FLOAT_FIELDS = (
    {
        "path": "base_case.dt",
        "needle": '"dt": 0.5',
        "canonical_token": "0.5",
        "occurrence": 1,
        "tokens": (
            "0.50000000000000001",
            "5.0000000000000001e-1",
            "0.500000000000000011",
            "0.5000000000000000100",
        ),
    },
    {
        "path": "mutations[0].x201.flow_through",
        "needle": '"flow_through": 15.0',
        "canonical_token": "15.0",
        "occurrence": 1,
        "tokens": (
            "15.0000000000000001",
            "15.00000000000000001",
            "1.50000000000000001e1",
            "150000000000000001e-16",
        ),
    },
    {
        "path": "canonical_regression[2].x210_ci95_pct",
        "needle": '"x210_ci95_pct": 2.7517',
        "canonical_token": "2.7517",
        "occurrence": 1,
        "tokens": (
            "2.7517000000000001",
            "2.75170000000000001",
            "2.751700000000000001",
            "27517000000000001e-16",
        ),
    },
)

EXACT_VALUE_CONTROLS = (
    {
        "name": "exact_dt_scientific",
        "path": "base_case.dt",
        "needle": '"dt": 0.5',
        "canonical_token": "0.5",
        "occurrence": 1,
        "token": "5e-1",
    },
    {
        "name": "exact_flow_through_scientific",
        "path": "mutations[0].x201.flow_through",
        "needle": '"flow_through": 15.0',
        "canonical_token": "15.0",
        "occurrence": 1,
        "token": "1.5e1",
    },
    {
        "name": "exact_ci95_trailing_zero",
        "path": "canonical_regression[2].x210_ci95_pct",
        "needle": '"x210_ci95_pct": 2.7517',
        "canonical_token": "2.7517",
        "occurrence": 1,
        "token": "2.75170",
    },
    {
        "name": "exact_zero_exponent",
        "path": "summary.node_hours",
        "needle": '"node_hours": 0.0',
        "canonical_token": "0.0",
        "occurrence": 1,
        "token": "0e-9999",
    },
)


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous, non-finite, overflows, or underflows."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> decimal.Decimal:
    """Preserve the exact decimal value while rejecting range loss to zero/inf."""

    try:
        exact = decimal.Decimal(token)
    except decimal.InvalidOperation as exc:
        raise StrictJSONError(f"invalid JSON float: {token}") from exc
    if not exact.is_finite():
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    value = float(exact)
    if not math.isfinite(value):
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    if exact != 0 and value == 0.0:
        raise StrictJSONError(f"non-zero JSON number underflows to zero: {token}")
    return exact


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    """Parse JSON with duplicate-key rejection and exact Decimal float tokens."""

    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _float_bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def _strict_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    """Compare JSON values without discarding decimal-token information."""

    if isinstance(expected, float):
        if not math.isfinite(expected) or not isinstance(actual, decimal.Decimal):
            return False
        if not actual.is_finite():
            return False
        value = float(actual)
        if not math.isfinite(value) or _float_bits(value) != _float_bits(expected):
            return False
        if expected == 0.0:
            expected_negative = math.copysign(1.0, expected) < 0.0
            return actual == 0 and actual.is_signed() == expected_negative
        return actual == decimal.Decimal(repr(expected))
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return False
        return all(_strict_equal(actual[key], expected[key], f"{path}.{key}") for key in expected)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(
            _strict_equal(left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(actual, expected))
        )
    return actual == expected


def validate_evidence(
    json_text: str,
    markdown_text: str,
    expected_result: dict[str, Any],
    expected_markdown: str,
) -> dict[str, Any]:
    """Validate both artifacts against a fresh X220 replay without decimal loss."""

    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return parsed


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def _verify_target_identity() -> None:
    actual = _sha256_file("tools/suboff_accuracy/x220_x215_numeric_audit.py")
    if actual != TARGET_X220_SHA256:
        raise ValueError(f"target identity mismatch: {actual}")


def _canonical_artifacts() -> tuple[dict[str, Any], str, str]:
    _verify_target_identity()
    return x220._canonical_artifacts()


def _replace_nth(text: str, needle: str, replacement: str, occurrence: int) -> str:
    if text.count(needle) < occurrence:
        raise ValueError(f"expected at least {occurrence} occurrences of {needle!r}")
    index = -1
    for _ in range(occurrence):
        index = text.index(needle, index + 1)
    return text[:index] + replacement + text[index + len(needle) :]


def _path_value(document: Any, path: str) -> Any:
    value = document
    for token in path.split("."):
        if "[" in token:
            name, index_text = token[:-1].split("[", 1)
            if name:
                value = value[name]
            value = value[int(index_text)]
        else:
            value = value[token]
    return value


def _replace_field(json_text: str, spec: dict[str, Any], token: str) -> str:
    canonical_token = spec["canonical_token"]
    needle = spec["needle"]
    if not needle.endswith(canonical_token):
        raise ValueError(f"canonical token is not a suffix for {spec['path']}")
    replacement = needle[: -len(canonical_token)] + token
    return _replace_nth(json_text, needle, replacement, spec["occurrence"])


def _mutation_cases() -> list[dict[str, str]]:
    result, json_text, markdown_text = _canonical_artifacts()
    cases: list[dict[str, str]] = []
    for spec in FLOAT_FIELDS:
        value = _path_value(result, spec["path"])
        if type(value) is not float or repr(value) != spec["canonical_token"]:
            raise ValueError(f"canonical target is not the expected float: {spec['path']}")
        for token in spec["tokens"]:
            exact = decimal.Decimal(token)
            if exact == decimal.Decimal(spec["canonical_token"]):
                raise ValueError(f"mutation token is not mathematically distinct: {token}")
            if float(exact) != value:
                raise ValueError(f"mutation token does not round to the canonical float: {token}")
            cases.append(
                {
                    "name": f"{spec['path']}:{token}",
                    "field": spec["path"],
                    "token": token,
                    "json_text": _replace_field(json_text, spec, token),
                    "markdown_text": markdown_text,
                }
            )
    return cases


def _legal_controls() -> list[dict[str, str]]:
    result, json_text, markdown_text = _canonical_artifacts()
    controls = list(x220._legal_controls())
    for spec in EXACT_VALUE_CONTROLS:
        value = _path_value(result, spec["path"])
        exact = decimal.Decimal(spec["token"])
        if float(exact) != value or _float_bits(float(exact)) != _float_bits(value):
            raise ValueError(f"control token changes the canonical float: {spec['name']}")
        if value == 0.0:
            if exact != 0 or exact.is_signed() != (math.copysign(1.0, value) < 0.0):
                raise ValueError(f"control token changes zero sign: {spec['name']}")
        elif exact != decimal.Decimal(repr(value)):
            raise ValueError(f"control token changes the exact decimal value: {spec['name']}")
        controls.append(
            {
                "name": spec["name"],
                "json_text": _replace_field(json_text, spec, spec["token"]),
                "markdown_text": markdown_text,
            }
        )
    return controls


def _loader_negatives() -> list[dict[str, str]]:
    return [
        {"name": "duplicate_key", "text": '{"a": 1, "a": 2}'},
        {"name": "nan", "text": '{"a": NaN}'},
        {"name": "infinity", "text": '{"a": Infinity}'},
        {"name": "negative_infinity", "text": '{"a": -Infinity}'},
        {"name": "overflow_float", "text": '{"a": 1e999}'},
        {"name": "positive_underflow", "text": '{"a": 1e-9999}'},
        {"name": "negative_underflow", "text": '{"a": -1e-9999}'},
    ]


def _outcome(
    function: Any,
    json_text: str,
    markdown_text: str,
    expected: dict[str, Any],
    expected_md: str,
) -> dict[str, Any]:
    try:
        function(json_text, markdown_text, expected, expected_md)
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
    return {"status": "accepted", "error_type": None, "message": None}


def _loader_outcome(function: Any, text: str) -> dict[str, Any]:
    try:
        function(text)
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
    return {"status": "accepted", "error_type": None, "message": None}


def run_audit() -> dict[str, Any]:
    expected, canonical_json, canonical_markdown = _canonical_artifacts()
    canonical = {
        "x220": _outcome(x220.validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
        "x225": _outcome(validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
    }

    mutations = []
    for case in _mutation_cases():
        exact = decimal.Decimal(case["token"])
        value = float(exact)
        mutations.append(
            {
                "name": case["name"],
                "field": case["field"],
                "token": case["token"],
                "decimal_value": str(exact),
                "float_value": repr(value),
                "float_bits": _float_bits(value),
                "x220": _outcome(
                    x220.validate_evidence,
                    case["json_text"],
                    case["markdown_text"],
                    expected,
                    canonical_markdown,
                ),
                "x225": _outcome(
                    validate_evidence,
                    case["json_text"],
                    case["markdown_text"],
                    expected,
                    canonical_markdown,
                ),
            }
        )

    legal_controls = []
    for control in _legal_controls():
        legal_controls.append(
            {
                "name": control["name"],
                "x220": _outcome(
                    x220.validate_evidence,
                    control["json_text"],
                    control["markdown_text"],
                    expected,
                    canonical_markdown,
                ),
                "x225": _outcome(
                    validate_evidence,
                    control["json_text"],
                    control["markdown_text"],
                    expected,
                    canonical_markdown,
                ),
            }
        )

    loader_negatives = []
    for case in _loader_negatives():
        loader_negatives.append(
            {
                "name": case["name"],
                "x220": _loader_outcome(x220.load_json_strict, case["text"]),
                "x225": _loader_outcome(load_json_strict, case["text"]),
            }
        )

    summary = {
        "n_mutations": len(mutations),
        "x220_false_accepts": sum(row["x220"]["status"] == "accepted" for row in mutations),
        "x225_mutation_rejections": sum(row["x225"]["status"] == "rejected" for row in mutations),
        "n_legal_controls": len(legal_controls),
        "x220_legal_control_accepts": sum(row["x220"]["status"] == "accepted" for row in legal_controls),
        "x225_legal_control_accepts": sum(row["x225"]["status"] == "accepted" for row in legal_controls),
        "n_exact_value_controls": len(EXACT_VALUE_CONTROLS),
        "n_loader_negatives": len(loader_negatives),
        "x220_loader_false_accepts": sum(row["x220"]["status"] == "accepted" for row in loader_negatives),
        "x225_loader_rejections": sum(row["x225"]["status"] == "rejected" for row in loader_negatives),
        "canonical_x220_accepted": canonical["x220"]["status"] == "accepted",
        "canonical_x225_accepted": canonical["x225"]["status"] == "accepted",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }

    return {
        "schema_version": 1,
        "lane": "X225",
        "target": "X220 strict JSON evidence checker nonzero float lexical representation",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": {
            "tools/suboff_accuracy/x220_x215_numeric_audit.py": _sha256_file(
                "tools/suboff_accuracy/x220_x215_numeric_audit.py"
            )
        },
        "target_hashes_ok": {
            "x220": _sha256_file("tools/suboff_accuracy/x220_x215_numeric_audit.py")
            == TARGET_X220_SHA256
        },
        "reviewed_artifacts": [
            "tools/suboff_accuracy/x220_x215_numeric_audit.py",
            "tools/suboff_accuracy/x220_test_x215_numeric_audit.py",
            "docs/suboff_accuracy/X220_x215_numeric_audit.json",
            "docs/suboff_accuracy/X220_x215_numeric_audit.md",
        ],
        "scope_checks_performed": [
            "Read X220 parser, comparator, validator, tests, and committed evidence.",
            "Recomputed the canonical X215/X210 result through X220.",
            "Executed the frozen 12-token mutation matrix against X220 and X225.",
            "Executed 10 positive controls and 7 strict-loader negatives.",
            "Ran deterministic pytest assertions and normal/optimized CLI checks.",
        ],
        "base_case": {
            "description": "canonical X210 result serialized by X215 deterministic renderers",
            "json_sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
            "markdown_sha256": hashlib.sha256(canonical_markdown.encode("utf-8")).hexdigest(),
        },
        "summary": summary,
        "canonical_control": canonical,
        "mutations": mutations,
        "legal_controls": legal_controls,
        "loader_negatives": loader_negatives,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "Mathematically distinct decimals are accepted after float rounding",
                "evidence": "X220 accepted 12/12 predeclared tokens whose exact Decimal value differs from the canonical token while their float bits are identical.",
                "affected_scope": "dt, flow-through time, and CI95 evidence can be changed without detection before entering SUBOFF stationarity and error-budget decisions.",
                "remediation": "Preserve Decimal tokens and require exact decimal equality to the canonical float repr in addition to float-bit equality.",
            },
            {
                "id": "F2",
                "severity": "MEDIUM",
                "title": "The lossless-parser contract only rejects range loss, not precision loss",
                "evidence": "X220 load_json_strict rejects underflow and overflow but returns the same float for all 12 mathematically distinct nonzero tokens.",
                "affected_scope": "Callers cannot rely on X220 load_json_strict for lossless numeric evidence parsing.",
                "remediation": "Return Decimal from parse_float and defer exact-value comparison to the evidence comparator; retain overflow/underflow rejection.",
            },
            {
                "id": "F3",
                "severity": "MEDIUM",
                "title": "Existing numeric tests do not cover nonzero precision-loss mutations",
                "evidence": "The X220 suite covers zero underflow and signed zero but passes while 12/12 nonzero precision-loss mutations are accepted.",
                "affected_scope": "Regression protection is incomplete for all nonzero float fields in the evidence schema.",
                "remediation": "Add exact-decimal positive controls and same-float/different-decimal negative controls for representative nonzero fields.",
            },
        ],
        "experimental_design": {
            "decision": "Whether X220 can be reused as a lossless numeric evidence gate for SUBOFF evidence.",
            "alternatives": [
                "H0: X220 float parsing preserves canonical numeric evidence.",
                "H1: X220 silently accepts mathematically distinct decimals that round to the same float.",
            ],
            "metrics": [
                "x220_false_accepts",
                "x225_mutation_rejections",
                "x225_legal_control_accepts",
                "x225_loader_rejections",
                "pytest_pass_count",
            ],
            "baseline_control": "Canonical X220 JSON/Markdown plus exact-value lexical variants.",
            "predeclared_thresholds": {
                "x220_false_accepts": 12,
                "x225_mutation_rejections": 12,
                "x225_legal_control_accepts": 10,
                "pytest_min_pass": 30,
                "remote_jobs": 0,
            },
            "stopping_rule": "One deterministic execution of the frozen matrix; any mismatch is reported without retuning.",
            "variables_confounders": [
                "Only one JSON numeric token changes per case; result object and Markdown are fixed.",
                "Canonical field inspection and float-equivalence pilot checks occurred before preregistration; validator outcomes were not used to select tokens.",
            ],
            "repetition_rationale": "Exhaustive deterministic parser matrix, not statistical sampling; one replay plus independent pytest assertions.",
            "environment": {
                "python": platform.python_version(),
                "hardware": "generic CPU",
                "solver_steps": 0,
                "remote_jobs": 0,
            },
            "analysis": "Exact outcome counts and per-case Decimal value, float value, float bits, and validator error; no mutation tolerance.",
            "safety_resource_limits": "Local static files only; evidence <5 MB; no remote submission or production service access.",
            "interpretation_limits": "Same executor/repository; no different-model review, physical C_T computation, full-repository suite, filesystem/concurrency/rollback test, or engineering acceptance claim.",
        },
        "checks_not_run": [
            "No solver step or physical C_T computation.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model independent review.",
            "No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.",
        ],
        "independence_limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "The canonical result is recomputed from X210 through X220 rather than from an external reference.",
            "Canonical field inspection and float-equivalence pilot checks preceded preregistration; the validator outcome matrix was not used to choose tokens.",
        ],
        "overstated_claims": [
            "X220 strict validation does not establish lossless nonzero numeric representation because precision-loss rounding is accepted.",
            "No engineering-acceptance or experimental-accuracy claim is made by this audit.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X220_NUMERIC_CHECKER_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X225 residual numeric-lexical audit of X220",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X225 is pending independent review.",
        "",
        "## Decision and experimental design",
        "",
        "- Decision: whether X220 can be reused as a lossless numeric evidence gate for SUBOFF evidence.",
        "- Alternatives: canonical float preservation versus silent acceptance of mathematically distinct decimals.",
        "- Baseline/control: canonical X220 JSON/Markdown and exact-value lexical variants.",
        "- Predeclared thresholds: 12/12 X220 false accepts, 12/12 X225 rejections, 10/10 legal-control accepts, pytest >=30, 0 remote jobs.",
        "- Stopping rule: one deterministic execution of the frozen matrix; mismatches are reported without retuning.",
        "- Variables/confounders: only one numeric token changes; canonical field inspection and float-equivalence pilot checks are disclosed.",
        "- Repetition rationale: exhaustive deterministic parser matrix, not statistical sampling.",
        "- Analysis: exact counts plus per-case Decimal value, float value, float bits, and validator error.",
        "",
        "## Result",
        "",
        f"X220 falsely accepted **{summary['x220_false_accepts']}/{summary['n_mutations']}** predeclared numeric-lexical mutations. "
        f"X225 rejected **{summary['x225_mutation_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['x225_legal_control_accepts']}/{summary['n_legal_controls']}** legal controls.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in result["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                f"- Evidence: {finding['evidence']}",
                "- Affected scope: " + finding["affected_scope"],
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Mutation evidence",
            "",
            "| Field | Token | Exact Decimal | Float bits | X220 | X225 |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['field']}` | `{row['token']}` | `{row['decimal_value']}` | `{row['float_bits']}` | {row['x220']['status']} | {row['x225']['status']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X220 | X225 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x220']['status']} | {row['x225']['status']} |")
    lines.extend(
        [
            "",
            "## Strict loader negatives",
            "",
            "| Case | X220 | X225 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["loader_negatives"]:
        lines.append(f"| `{row['name']}` | {row['x220']['status']} | {row['x225']['status']} |")
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(["", "## Overstated claims", ""])
    lines.extend(f"- {item}" for item in result["overstated_claims"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X225 checker is a repair proposal only; no existing file or test assertion was modified.",
            "",
            "This audit does not compute or validate a physical resistance coefficient and does not replace professional review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(result: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    OUT_MD.write_text(_render_markdown(result), encoding="utf-8")


def _summary_ok(summary: dict[str, Any]) -> bool:
    return bool(
        summary["n_mutations"] == N_MUTATIONS
        and summary["x220_false_accepts"] == N_MUTATIONS
        and summary["x225_mutation_rejections"] == N_MUTATIONS
        and summary["n_legal_controls"] == N_LEGAL_CONTROLS
        and summary["x220_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["x225_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["n_exact_value_controls"] == 4
        and summary["n_loader_negatives"] == 7
        and summary["x220_loader_false_accepts"] == 0
        and summary["x225_loader_rejections"] == 7
        and summary["canonical_x220_accepted"]
        and summary["canonical_x225_accepted"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    ok = bool(all(result["target_hashes_ok"].values()) and _summary_ok(result["summary"]))
    if args.write:
        write_evidence(result)
    if args.check:
        try:
            validate_evidence(
                OUT_JSON.read_text(encoding="utf-8"),
                OUT_MD.read_text(encoding="utf-8"),
                result,
                _render_markdown(result),
            )
        except Exception as exc:
            print(f"X225 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
