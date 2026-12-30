#!/usr/bin/env python3
"""X215 adversarial audit of the X210 evidence checker.

The audit mutates the serialized X210 JSON/Markdown evidence one concept at a
time.  It tests the permissive X210 ``--check`` path against an independent
strict JSON loader and a type-strict JSON plus Markdown comparator.

No solver steps, remote jobs, or physical resistance claims are made.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tools.suboff_accuracy import x210_stationarity_input_audit as x210

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X215_x210_evidence_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X215_x210_evidence_audit.md"
TARGET_COMMIT = "cef72cc386bc1776591226d97ddaa81d1729ceb2"
PREREG_CREATED_AT = "2026-12-30T17:01:05.449241+00:00"
N_MUTATIONS = 12


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or contains a non-finite number."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    return value


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    """Parse JSON without duplicate keys, NaN, Infinity, or float overflow."""

    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _strict_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    """Compare evidence without Python's bool/int/float equality coercion."""

    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return False
        return all(_strict_equal(actual[key], expected[key], f"{path}.{key}") for key in expected)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(_strict_equal(a, e, f"{path}[{i}]") for i, (a, e) in enumerate(zip(actual, expected)))
    if isinstance(expected, float):
        return math.isfinite(actual) and actual == expected
    return actual == expected


def validate_evidence(
    json_text: str,
    markdown_text: str,
    expected_result: dict[str, Any],
    expected_markdown: str,
) -> dict[str, Any]:
    """Validate both committed artifacts against a fresh X210 replay."""

    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return parsed


def _canonical_artifacts() -> tuple[dict[str, Any], str, str]:
    result = x210.run_audit()
    json_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    markdown_text = x210._render_markdown(result)
    return result, json_text, markdown_text


def _insert_top_duplicate(text: str, key_literal: str, first_value: str) -> str:
    return text.replace("{\n", "{\n  " + key_literal + ": " + first_value + ",\n", 1)


def _mutation_cases() -> list[dict[str, str]]:
    _, json_text, markdown_text = _canonical_artifacts()
    nested = json_text.replace(
        '"summary": {\n',
        '"summary": {\n      "n_mutations": 999,\n',
        1,
    )
    return [
        {
            "name": "duplicate_top_level_same_value",
            "category": "duplicate_key",
            "json_text": _insert_top_duplicate(json_text, '"lane"', '"X210"'),
            "markdown_text": markdown_text,
        },
        {
            "name": "duplicate_top_level_shadowed_value",
            "category": "duplicate_key",
            "json_text": _insert_top_duplicate(json_text, '"lane"', '"SHADOWED"'),
            "markdown_text": markdown_text,
        },
        {
            "name": "duplicate_nested_shadowed_value",
            "category": "duplicate_key",
            "json_text": nested,
            "markdown_text": markdown_text,
        },
        {
            "name": "duplicate_unicode_escaped_key",
            "category": "duplicate_key",
            "json_text": _insert_top_duplicate(json_text, '"l\\u0061ne"', '"SHADOWED"'),
            "markdown_text": markdown_text,
        },
        {
            "name": "hidden_nan_in_shadowed_duplicate",
            "category": "nonfinite_constant",
            "json_text": _insert_top_duplicate(json_text, '"schema_version"', "NaN"),
            "markdown_text": markdown_text,
        },
        {
            "name": "hidden_infinity_in_shadowed_duplicate",
            "category": "nonfinite_constant",
            "json_text": _insert_top_duplicate(json_text, '"schema_version"', "Infinity"),
            "markdown_text": markdown_text,
        },
        {
            "name": "hidden_negative_infinity_in_shadowed_duplicate",
            "category": "nonfinite_constant",
            "json_text": _insert_top_duplicate(json_text, '"schema_version"', "-Infinity"),
            "markdown_text": markdown_text,
        },
        {
            "name": "hidden_overflow_float_in_shadowed_duplicate",
            "category": "nonfinite_number",
            "json_text": _insert_top_duplicate(json_text, '"schema_version"', "1e999"),
            "markdown_text": markdown_text,
        },
        {
            "name": "markdown_appended_claim",
            "category": "markdown_not_checked",
            "json_text": json_text,
            "markdown_text": markdown_text + "\nUnverified claim appended.\n",
        },
        {
            "name": "markdown_emptied",
            "category": "markdown_not_checked",
            "json_text": json_text,
            "markdown_text": "",
        },
        {
            "name": "schema_version_boolean",
            "category": "type_coercion",
            "json_text": json_text.replace('"schema_version": 1', '"schema_version": true', 1),
            "markdown_text": markdown_text,
        },
        {
            "name": "solver_steps_boolean",
            "category": "type_coercion",
            "json_text": json_text.replace('"solver_steps": 0', '"solver_steps": false', 1),
            "markdown_text": markdown_text,
        },
    ]


def _legal_controls() -> list[dict[str, str]]:
    result, json_text, markdown_text = _canonical_artifacts()
    return [
        {"name": "canonical", "json_text": json_text, "markdown_text": markdown_text},
        {
            "name": "sorted_keys",
            "json_text": json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "compact_json",
            "json_text": json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "indent_four",
            "json_text": json.dumps(result, ensure_ascii=False, indent=4) + "\n",
            "markdown_text": markdown_text,
        },
        {
            "name": "ascii_escapes",
            "json_text": json.dumps(result, ensure_ascii=True, indent=2) + "\n",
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
        {"name": "duplicate_key", "text": '{"a": 1, "a": 1}'},
        {"name": "nan", "text": '{"a": NaN}'},
        {"name": "infinity", "text": '{"a": Infinity}'},
        {"name": "overflow_float", "text": '{"a": 1e999}'},
    ]


def _run_x210_check(json_text: str, markdown_text: str) -> int:
    with tempfile.TemporaryDirectory() as directory:
        json_path = Path(directory) / "evidence.json"
        markdown_path = Path(directory) / "evidence.md"
        json_path.write_text(json_text, encoding="utf-8")
        markdown_path.write_text(markdown_text, encoding="utf-8")
        with patch.object(x210, "OUT_JSON", json_path), patch.object(x210, "OUT_MD", markdown_path):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return int(x210.main(["--check"]))


def _strict_outcome(
    json_text: str,
    markdown_text: str,
    expected_result: dict[str, Any],
    expected_markdown: str,
) -> dict[str, str]:
    try:
        validate_evidence(json_text, markdown_text, expected_result, expected_markdown)
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
    return {"status": "accepted", "error_type": None, "message": None}


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def run_audit() -> dict[str, Any]:
    expected_result, canonical_json, canonical_markdown = _canonical_artifacts()

    canonical = {
        "x210_rc": _run_x210_check(canonical_json, canonical_markdown),
        "x215": _strict_outcome(
            canonical_json, canonical_markdown, expected_result, canonical_markdown
        ),
    }

    mutation_rows = []
    for case in _mutation_cases():
        old_rc = _run_x210_check(case["json_text"], case["markdown_text"])
        strict = _strict_outcome(
            case["json_text"], case["markdown_text"], expected_result, canonical_markdown
        )
        mutation_rows.append(
            {
                "name": case["name"],
                "category": case["category"],
                "x210_rc": old_rc,
                "x210_false_accept": old_rc == 0,
                "x215": strict,
            }
        )

    legal_rows = []
    for control in _legal_controls():
        strict = _strict_outcome(
            control["json_text"], control["markdown_text"], expected_result, canonical_markdown
        )
        legal_rows.append(
            {
                "name": control["name"],
                "x210_rc": _run_x210_check(control["json_text"], control["markdown_text"]),
                "x215": strict,
            }
        )

    loader_rows = []
    for case in _loader_negatives():
        try:
            load_json_strict(case["text"])
        except Exception as exc:
            outcome = {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
        else:
            outcome = {"status": "accepted", "error_type": None, "message": None}
        loader_rows.append({"name": case["name"], "x215": outcome})

    summary = {
        "n_mutations": len(mutation_rows),
        "x210_false_accepts": sum(row["x210_false_accept"] for row in mutation_rows),
        "x215_strict_rejections": sum(row["x215"]["status"] == "rejected" for row in mutation_rows),
        "n_legal_controls": len(legal_rows),
        "legal_control_rejections": sum(row["x215"]["status"] != "accepted" for row in legal_rows),
        "n_loader_negatives": len(loader_rows),
        "loader_rejections": sum(row["x215"]["status"] == "rejected" for row in loader_rows),
        "canonical_x210_rc": canonical["x210_rc"],
        "canonical_strict_accepted": canonical["x215"]["status"] == "accepted",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }

    return {
        "schema_version": 1,
        "lane": "X215",
        "target": "X210 stationarity audit evidence checker",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": {
            "tools/suboff_accuracy/x210_stationarity_input_audit.py": _sha256_file(
                "tools/suboff_accuracy/x210_stationarity_input_audit.py"
            ),
            "tools/suboff_accuracy/x210_test_stationarity_input_audit.py": _sha256_file(
                "tools/suboff_accuracy/x210_test_stationarity_input_audit.py"
            ),
            "docs/suboff_accuracy/X210_x201_stationarity_input_audit.json": _sha256_file(
                "docs/suboff_accuracy/X210_x201_stationarity_input_audit.json"
            ),
            "docs/suboff_accuracy/X210_x201_stationarity_input_audit.md": _sha256_file(
                "docs/suboff_accuracy/X210_x201_stationarity_input_audit.md"
            ),
        },
        "base_case": {
            "description": "canonical X210 result serialized with deterministic JSON and Markdown renderers",
            "json_sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
            "markdown_sha256": hashlib.sha256(canonical_markdown.encode("utf-8")).hexdigest(),
        },
        "summary": summary,
        "canonical_control": canonical,
        "mutations": mutation_rows,
        "legal_controls": legal_rows,
        "loader_negatives": loader_rows,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "X210 accepts duplicate keys and hidden non-finite JSON numbers",
                "evidence": "Eight predeclared serialization mutations returned rc=0 in X210 --check.",
                "affected_scope": "Any evidence pipeline that treats X210 --check as proof of unambiguous, finite JSON.",
                "remediation": "Reject duplicate decoded keys and non-finite constants/numbers during parsing.",
            },
            {
                "id": "F2",
                "severity": "HIGH",
                "title": "X210 --check never reads or compares the Markdown artifact",
                "evidence": "Appending an unverified claim and emptying the Markdown both returned rc=0.",
                "affected_scope": "Published audit narratives can diverge from the machine-checked JSON without detection.",
                "remediation": "Recompute and compare both JSON and Markdown artifacts.",
            },
            {
                "id": "F3",
                "severity": "HIGH",
                "title": "Python equality coerces booleans and floats in evidence comparisons",
                "evidence": "schema_version=true and solver_steps=false matched integer 1 and 0 respectively.",
                "affected_scope": "Resource accounts and schema versions can change type while --check still returns success.",
                "remediation": "Use recursive type-strict equality for committed evidence.",
            },
            {
                "id": "F4",
                "severity": "MEDIUM",
                "title": "The --check help text overstates the verified artifact scope",
                "evidence": "The help says committed evidence, but the implementation reads only OUT_JSON.",
                "affected_scope": "Users may infer that the human-readable report is covered by the reproducibility gate.",
                "remediation": "Either verify both artifacts or narrow the documented claim.",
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
            "The audit was executed by the same worker family as the target implementation.",
            "The canonical result is recomputed from X210 rather than from an external reference.",
            "The strict comparator is a new in-repository implementation pending independent review.",
        ],
        "overstated_claims": [
            "X210 --check establishes only permissive JSON dictionary equality, not strict evidence integrity.",
            "No engineering-acceptance or experimental-accuracy claim is made by this audit.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X210_EVIDENCE_CHECKER_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X215 — adversarial audit of the X210 evidence checker",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic container-only serialization audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; the strict comparator is pending independent review.",
        "",
        "## Result",
        "",
        f"X210 falsely accepted **{summary['x210_false_accepts']}/{summary['n_mutations']}** predeclared evidence mutations. "
        f"X215 rejected **{summary['x215_strict_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['n_legal_controls'] - summary['legal_control_rejections']}/{summary['n_legal_controls']}** legal controls.",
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
                f"- Affected scope: {finding['affected_scope']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Mutation evidence",
            "",
            "| Mutation | X210 rc | X215 |",
            "|---|---:|---|",
        ]
    )
    for row in result["mutations"]:
        lines.append(f"| `{row['name']}` | {row['x210_rc']} | {row['x215']['status']} |")
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X210 rc | X215 |",
            "|---|---:|---|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x210_rc']} | {row['x215']['status']} |")
    lines.extend(
        [
            "",
            "## Strict JSON loader negatives",
            "",
            "| Case | X215 |",
            "|---|---|",
        ]
    )
    for row in result["loader_negatives"]:
        lines.append(f"| `{row['name']}` | {row['x215']['status']} |")
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X215 checker is a repair proposal only; no existing file or test assertion was modified.",
            "",
            "This audit does not compute or validate a physical resistance coefficient and does not replace professional review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(result: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_markdown(result), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    summary = result["summary"]
    ok = (
        summary["n_mutations"] == N_MUTATIONS
        and summary["x210_false_accepts"] >= 10
        and summary["x215_strict_rejections"] == N_MUTATIONS
        and summary["n_legal_controls"] == 6
        and summary["legal_control_rejections"] == 0
        and summary["n_loader_negatives"] == 4
        and summary["loader_rejections"] == 4
        and summary["canonical_x210_rc"] == 0
        and summary["canonical_strict_accepted"]
    )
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
            print(f"X215 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
