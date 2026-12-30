#!/usr/bin/env python3
"""X223 residual numeric-representation audit of the X219 evidence gate.

The audit replaces three canonical zero-valued floats with noncanonical JSON
number tokens.  It is static: no solver step, remote job, or physical resistance
claim is made.
"""

from __future__ import annotations

import argparse
import contextlib
import decimal
import hashlib
import io
import json
import math
import pathlib
import struct
import sys
import tempfile
from typing import Any
from unittest.mock import patch

from tools.suboff_accuracy import x219_x213_scale_invariance_audit as x219

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs/suboff_accuracy/X223_x219_numeric_representation_audit.json"
OUT_MD = REPO_ROOT / "docs/suboff_accuracy/X223_x219_numeric_representation_audit.md"
PREREG = REPO_ROOT / "docs/suboff_accuracy/X223_prereg.json"
TARGET_COMMIT = "f7d09564083fa2051e64621773e94785082563f6"
TARGET_X219_SHA256 = "b7bdc9f1b4e1f17f62192d0d4b43a1abc0b79325db00a19e9a44e5532f429736"
PREREG_CREATED_AT = "2026-12-30T17:51:58.802458+00:00"
N_MUTATIONS = 12
N_LEGAL_CONTROLS = 6

ZERO_FLOAT_FIELDS = (
    ("summary.node_hours", '"node_hours": 0.0', 1),
    ("mutations[0].x213.ci95_pct", '"ci95_pct": 0.0', 1),
    ("mutations[0].x219.half_metric_pct", '"half_metric_pct": 0.0', 2),
)
NONCANONICAL_TOKENS = ("1e-9999", "-1e-9999", "-0.0", "-0e-9999")


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or loses numeric information."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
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
    return value


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    """Parse JSON without duplicate keys or lossy floating-point conversion."""

    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _strict_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    """Compare JSON values with exact types and float bit patterns."""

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
    if isinstance(expected, float):
        if not math.isfinite(actual) or not math.isfinite(expected):
            return False
        return struct.pack(">d", actual) == struct.pack(">d", expected)
    return actual == expected


def validate_evidence(
    json_text: str,
    markdown_text: str,
    expected_result: dict[str, Any],
    expected_markdown: str,
) -> dict[str, Any]:
    """Validate both artifacts against a fresh X219 replay without numeric loss."""

    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return parsed


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_target_identity() -> None:
    actual = _sha256_file(REPO_ROOT / "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py")
    if actual != TARGET_X219_SHA256:
        raise ValueError(f"target identity mismatch: {actual}")


def _canonical_artifacts() -> tuple[dict[str, Any], str, str]:
    _verify_target_identity()
    result = x219.run_audit()
    json_text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    markdown_text = x219._render_markdown(result)
    return result, json_text, markdown_text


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


def _mutation_cases() -> list[dict[str, str]]:
    result, json_text, markdown_text = _canonical_artifacts()
    cases: list[dict[str, str]] = []
    for path, needle, occurrence in ZERO_FLOAT_FIELDS:
        value = _path_value(result, path)
        if type(value) is not float or value != 0.0:
            raise ValueError(f"canonical target is not a zero float: {path}")
        if json_text.count(needle) < occurrence:
            raise ValueError(f"canonical JSON token not found for {path}")
        for token in NONCANONICAL_TOKENS:
            replacement = needle.replace("0.0", token, 1)
            cases.append(
                {
                    "name": f"{path}:{token}",
                    "field": path,
                    "token": token,
                    "json_text": _replace_nth(json_text, needle, replacement, occurrence),
                    "markdown_text": markdown_text,
                }
            )
    return cases


def _legal_controls() -> list[dict[str, str]]:
    result, json_text, markdown_text = _canonical_artifacts()
    return [
        {"name": "canonical", "json_text": json_text, "markdown_text": markdown_text},
        {
            "name": "sorted_keys",
            "json_text": json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "compact_json",
            "json_text": json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "indent_four",
            "json_text": json.dumps(result, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "ascii_escapes",
            "json_text": json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "extra_trailing_newline",
            "json_text": json_text + "\n",
            "markdown_text": markdown_text,
        },
    ]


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


def _run_x219_check(json_text: str, markdown_text: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as directory:
        json_path = pathlib.Path(directory) / "evidence.json"
        markdown_path = pathlib.Path(directory) / "evidence.md"
        json_path.write_text(json_text, encoding="utf-8")
        markdown_path.write_text(markdown_text, encoding="utf-8")
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(x219, "OUT_JSON", json_path), patch.object(x219, "OUT_MD", markdown_path):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = int(x219.main(["--check"]))
    return {
        "status": "accepted" if rc == 0 else "rejected",
        "rc": rc,
        "message": stderr.getvalue().strip().splitlines()[-1] if stderr.getvalue().strip() else None,
    }


def _evidence_outcome(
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
    target_artifacts_match = {
        "json": canonical_json == x219.OUT_JSON.read_text(encoding="utf-8"),
        "markdown": canonical_markdown == x219.OUT_MD.read_text(encoding="utf-8"),
    }
    if not all(target_artifacts_match.values()):
        raise ValueError("X219 committed artifacts do not match a fresh replay")

    canonical = {
        "x219": _run_x219_check(canonical_json, canonical_markdown),
        "x223": _evidence_outcome(
            validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown
        ),
    }

    mutations = []
    for case in _mutation_cases():
        mutations.append(
            {
                "name": case["name"],
                "field": case["field"],
                "token": case["token"],
                "x219": _run_x219_check(case["json_text"], case["markdown_text"]),
                "x223": _evidence_outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    legal_controls = []
    for control in _legal_controls():
        legal_controls.append(
            {
                "name": control["name"],
                "x219": _run_x219_check(control["json_text"], control["markdown_text"]),
                "x223": _evidence_outcome(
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
                "x219": _loader_outcome(x219.load_json_strict, case["text"]),
                "x223": _loader_outcome(load_json_strict, case["text"]),
            }
        )

    underflow = [row for row in mutations if "9999" in row["token"] and not row["token"].startswith("-0")]
    signed_zero = [row for row in mutations if row["token"].startswith("-0")]
    summary = {
        "n_mutations": len(mutations),
        "x219_false_accepts": sum(row["x219"]["status"] == "accepted" for row in mutations),
        "x223_mutation_rejections": sum(row["x223"]["status"] == "rejected" for row in mutations),
        "n_underflow_mutations": len(underflow),
        "x219_underflow_false_accepts": sum(row["x219"]["status"] == "accepted" for row in underflow),
        "n_signed_zero_mutations": len(signed_zero),
        "x219_signed_zero_false_accepts": sum(row["x219"]["status"] == "accepted" for row in signed_zero),
        "n_legal_controls": len(legal_controls),
        "x219_legal_control_accepts": sum(row["x219"]["status"] == "accepted" for row in legal_controls),
        "x223_legal_control_accepts": sum(row["x223"]["status"] == "accepted" for row in legal_controls),
        "n_loader_negatives": len(loader_negatives),
        "x219_loader_false_accepts": sum(row["x219"]["status"] == "accepted" for row in loader_negatives),
        "x223_loader_rejections": sum(row["x223"]["status"] == "rejected" for row in loader_negatives),
        "canonical_x219_accepted": canonical["x219"]["status"] == "accepted",
        "canonical_x223_accepted": canonical["x223"]["status"] == "accepted",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return {
        "schema": "suboff-acc/x223-x219-numeric-representation-audit/v1",
        "lane": "X223",
        "target": "X219 stationarity evidence numeric parser and float comparator",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "target_sha256": {
            "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py": TARGET_X219_SHA256,
        },
        "target_hashes_ok": {"x219": _sha256_file(REPO_ROOT / "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py") == TARGET_X219_SHA256},
        "target_artifacts_match": target_artifacts_match,
        "source_sha256": {
            "tools/suboff_accuracy/x223_x219_numeric_representation_audit.py": _sha256_file(pathlib.Path(__file__)),
            "tools/suboff_accuracy/x223_test_x219_numeric_representation_audit.py": _sha256_file(
                REPO_ROOT / "tools/suboff_accuracy/x223_test_x219_numeric_representation_audit.py"
            ),
            "docs/suboff_accuracy/X223_prereg.json": _sha256_file(PREREG),
        },
        "summary": summary,
        "canonical_control": canonical,
        "mutations": mutations,
        "legal_controls": legal_controls,
        "loader_negatives": loader_negatives,
        "findings": [
            {
                "id": "X223-F1",
                "severity": "HIGH",
                "title": "Non-zero decimal tokens can underflow to canonical zero",
                "evidence": "X219 accepted 6/6 underflow mutations across node_hours, x213.ci95_pct, and x219.half_metric_pct.",
                "affected_scope": "Zero resource accounts and stationarity metrics can hide mathematically non-zero values.",
                "remediation": "Parse floats through Decimal and reject non-zero values that convert to 0.0.",
            },
            {
                "id": "X223-F2",
                "severity": "MEDIUM",
                "title": "Float equality does not distinguish signed zero",
                "evidence": "X219 accepted 6/6 signed-zero mutations because -0.0 == 0.0 in Python.",
                "affected_scope": "Canonical evidence can change float bit pattern without detection.",
                "remediation": "Compare finite floats by their IEEE-754 bit patterns.",
            },
            {
                "id": "X223-F3",
                "severity": "MEDIUM",
                "title": "The strict-loader contract omits underflow",
                "evidence": "X219 load_json_strict accepted 1e-9999 and -1e-9999 while rejecting overflow 1e999.",
                "affected_scope": "Callers cannot rely on the loader for lossless numeric evidence parsing.",
                "remediation": "Document and enforce both overflow and underflow rejection.",
            },
        ],
        "checks_not_run": [
            "No solver step or physical C_T computation.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model independent review.",
            "No filesystem permission, symlink, concurrent-writer, retry, or rollback testing.",
        ],
        "independence_limitations": [
            "Same executor and repository; different-model independent review remains required.",
            "The canonical result is recomputed from X219 rather than from an external reference.",
            "The audit is static and does not establish physical resistance accuracy or engineering acceptance.",
        ],
        "overstated_claims": [
            "X219 strict validation does not establish lossless numeric representation because float underflow is accepted.",
            "No engineering-acceptance or experimental-accuracy claim is made by this audit.",
        ],
        "deviations": [],
        "disposition": "REQUEST_CHANGES_TO_X219_NUMERIC_CHECKER_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X223 residual numeric-representation audit of X219",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X223 is pending independent review.",
        "",
        "## Result",
        "",
        f"X219 falsely accepted **{summary['x219_false_accepts']}/{summary['n_mutations']}** predeclared numeric mutations. "
        f"X223 rejected **{summary['x223_mutation_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['x223_legal_control_accepts']}/{summary['n_legal_controls']}** legal controls.",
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
            "| Field | Token | X219 | X223 |",
            "|---|---|---:|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['field']}` | `{row['token']}` | {row['x219']['status']} | {row['x223']['status']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X219 | X223 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x219']['status']} | {row['x223']['status']} |")
    lines.extend(
        [
            "",
            "## Strict loader negatives",
            "",
            "| Case | X219 | X223 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["loader_negatives"]:
        lines.append(f"| `{row['name']}` | {row['x219']['status']} | {row['x223']['status']} |")
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X223 checker is a repair proposal only; no existing file or test assertion was modified.",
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
        and summary["x219_false_accepts"] == N_MUTATIONS
        and summary["x223_mutation_rejections"] == N_MUTATIONS
        and summary["n_underflow_mutations"] == 6
        and summary["x219_underflow_false_accepts"] == 6
        and summary["n_signed_zero_mutations"] == 6
        and summary["x219_signed_zero_false_accepts"] == 6
        and summary["n_legal_controls"] == N_LEGAL_CONTROLS
        and summary["x219_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["x223_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["n_loader_negatives"] == 7
        and summary["x219_loader_false_accepts"] == 2
        and summary["x223_loader_rejections"] == 7
        and summary["canonical_x219_accepted"]
        and summary["canonical_x223_accepted"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    ok = bool(all(result["target_hashes_ok"].values()) and all(result["target_artifacts_match"].values()) and _summary_ok(result["summary"]))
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
            print(f"X223 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
