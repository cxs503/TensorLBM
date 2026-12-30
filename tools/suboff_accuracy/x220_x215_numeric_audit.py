#!/usr/bin/env python3
"""X220 residual numeric-representation audit of the X215 evidence gate.

The audit replaces three canonical zero-valued floats with noncanonical JSON
number tokens.  It is static: no solver step, remote job, or physical resistance
claim is made.
"""

from __future__ import annotations

import argparse
import copy
import decimal
import hashlib
import json
import math
import pathlib
import struct
import sys
from typing import Any

from tools.suboff_accuracy import x215_x210_evidence_audit as x215

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs/suboff_accuracy/X220_x215_numeric_audit.json"
OUT_MD = REPO_ROOT / "docs/suboff_accuracy/X220_x215_numeric_audit.md"
TARGET_COMMIT = "927f2fdd152f37eea5d96cd3e2776faf34977886"
TARGET_X215_SHA256 = "7db22fdf6150273508fa125162d779e905cf5a63d5c6d911c4f9916f2e1a6b98"
TARGET_X210_SHA256 = "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061"
PREREG_CREATED_AT = "2026-12-30T17:32:56.895373+00:00"
N_MUTATIONS = 12
N_LEGAL_CONTROLS = 6

ZERO_FLOAT_FIELDS = (
    ("summary.node_hours", '"node_hours": 0.0', 1),
    ("mutations[4].x201.flow_through", '"flow_through": 0.0', 2),
    ("mutations[11].overrides.min_window_fraction", '"min_window_fraction": 0.0', 1),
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
    """Validate both artifacts against a fresh X210 replay without numeric loss."""

    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return parsed


def _canonical_artifacts() -> tuple[dict[str, Any], str, str]:
    return x215._canonical_artifacts()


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
    return x215._legal_controls()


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


def _outcome(function, json_text: str, markdown_text: str, expected: dict, expected_md: str) -> dict[str, Any]:
    try:
        function(json_text, markdown_text, expected, expected_md)
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
    return {"status": "accepted", "error_type": None, "message": None}


def _loader_outcome(function, text: str) -> dict[str, Any]:
    try:
        function(text)
    except Exception as exc:
        return {"status": "rejected", "error_type": type(exc).__name__, "message": str(exc)}
    return {"status": "accepted", "error_type": None, "message": None}


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def run_audit() -> dict[str, Any]:
    expected, canonical_json, canonical_markdown = _canonical_artifacts()
    canonical = {
        "x215": _outcome(x215.validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
        "x220": _outcome(validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
    }

    mutations = []
    for case in _mutation_cases():
        mutations.append(
            {
                "name": case["name"],
                "field": case["field"],
                "token": case["token"],
                "x215": _outcome(
                    x215.validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
                "x220": _outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    legal_controls = []
    for control in _legal_controls():
        legal_controls.append(
            {
                "name": control["name"],
                "x215": _outcome(
                    x215.validate_evidence,
                    control["json_text"],
                    control["markdown_text"],
                    expected,
                    canonical_markdown,
                ),
                "x220": _outcome(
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
                "x215": _loader_outcome(x215.load_json_strict, case["text"]),
                "x220": _loader_outcome(load_json_strict, case["text"]),
            }
        )

    underflow_rows = [row for row in mutations if row["token"] in ("1e-9999", "-1e-9999")]
    signed_zero_rows = [row for row in mutations if row["token"] in ("-0.0", "-0e-9999")]
    summary = {
        "n_mutations": len(mutations),
        "x215_false_accepts": sum(row["x215"]["status"] == "accepted" for row in mutations),
        "x220_mutation_rejections": sum(row["x220"]["status"] == "rejected" for row in mutations),
        "n_underflow_mutations": len(underflow_rows),
        "x215_underflow_false_accepts": sum(row["x215"]["status"] == "accepted" for row in underflow_rows),
        "n_signed_zero_mutations": len(signed_zero_rows),
        "x215_signed_zero_false_accepts": sum(row["x215"]["status"] == "accepted" for row in signed_zero_rows),
        "n_legal_controls": len(legal_controls),
        "x220_legal_control_accepts": sum(row["x220"]["status"] == "accepted" for row in legal_controls),
        "n_loader_negatives": len(loader_negatives),
        "x215_loader_false_accepts": sum(row["x215"]["status"] == "accepted" for row in loader_negatives),
        "x220_loader_rejections": sum(row["x220"]["status"] == "rejected" for row in loader_negatives),
        "canonical_x215_accepted": canonical["x215"]["status"] == "accepted",
        "canonical_x220_accepted": canonical["x220"]["status"] == "accepted",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }

    return {
        "schema_version": 1,
        "lane": "X220",
        "target": "X215 strict JSON evidence checker numeric representation",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": {
            "tools/suboff_accuracy/x215_x210_evidence_audit.py": _sha256_file(
                "tools/suboff_accuracy/x215_x210_evidence_audit.py"
            ),
            "tools/suboff_accuracy/x210_stationarity_input_audit.py": _sha256_file(
                "tools/suboff_accuracy/x210_stationarity_input_audit.py"
            ),
        },
        "target_hashes_ok": {
            "x215": _sha256_file("tools/suboff_accuracy/x215_x210_evidence_audit.py")
            == TARGET_X215_SHA256,
            "x210": _sha256_file("tools/suboff_accuracy/x210_stationarity_input_audit.py")
            == TARGET_X210_SHA256,
        },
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
                "title": "Non-zero decimal tokens can underflow to canonical zero",
                "evidence": "X215 accepted 6/6 underflow mutations across node_hours, flow_through, and min_window_fraction.",
                "affected_scope": "Zero resource accounts and physical timing fields can hide mathematically non-zero values.",
                "remediation": "Parse floats through Decimal and reject non-zero values that convert to 0.0.",
            },
            {
                "id": "F2",
                "severity": "MEDIUM",
                "title": "Float equality does not distinguish signed zero",
                "evidence": "X215 accepted 6/6 signed-zero mutations because -0.0 == 0.0 in Python.",
                "affected_scope": "Canonical evidence can change float bit pattern without detection.",
                "remediation": "Compare finite floats by their IEEE-754 bit patterns.",
            },
            {
                "id": "F3",
                "severity": "MEDIUM",
                "title": "The strict-loader contract omits underflow",
                "evidence": "X215 load_json_strict accepted 1e-9999 and -1e-9999 while rejecting overflow 1e999.",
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
            "The canonical result is recomputed from X210 through X215 rather than from an external reference.",
            "A local API probe before preregistration confirmed the node_hours behavior; the main matrix is pilot-informed, not fully blind.",
        ],
        "overstated_claims": [
            "X215 strict validation does not establish lossless numeric representation because float underflow is accepted.",
            "No engineering-acceptance or experimental-accuracy claim is made by this audit.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X215_NUMERIC_CHECKER_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X220 residual numeric-representation audit of X215",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic container-only numeric audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X220 is pending independent review.",
        "",
        "## Result",
        "",
        f"X215 falsely accepted **{summary['x215_false_accepts']}/{summary['n_mutations']}** predeclared numeric mutations. "
        f"X220 rejected **{summary['x220_mutation_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['x220_legal_control_accepts']}/{summary['n_legal_controls']}** legal controls.",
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
            "| Field | Token | X215 | X220 |",
            "|---|---|---:|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['field']}` | `{row['token']}` | {row['x215']['status']} | {row['x220']['status']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X215 | X220 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x215']['status']} | {row['x220']['status']} |")
    lines.extend(
        [
            "",
            "## Strict loader negatives",
            "",
            "| Case | X215 | X220 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["loader_negatives"]:
        lines.append(f"| `{row['name']}` | {row['x215']['status']} | {row['x220']['status']} |")
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X220 checker is a repair proposal only; no existing file or test assertion was modified.",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    summary = result["summary"]
    ok = bool(
        all(result["target_hashes_ok"].values())
        and summary["n_mutations"] == N_MUTATIONS
        and summary["x215_false_accepts"] == N_MUTATIONS
        and summary["x220_mutation_rejections"] == N_MUTATIONS
        and summary["n_underflow_mutations"] == 6
        and summary["x215_underflow_false_accepts"] == 6
        and summary["n_signed_zero_mutations"] == 6
        and summary["x215_signed_zero_false_accepts"] == 6
        and summary["n_legal_controls"] == N_LEGAL_CONTROLS
        and summary["x220_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["n_loader_negatives"] == 7
        and summary["x215_loader_false_accepts"] == 2
        and summary["x220_loader_rejections"] == 7
        and summary["canonical_x215_accepted"]
        and summary["canonical_x220_accepted"]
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
            print(f"X220 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
