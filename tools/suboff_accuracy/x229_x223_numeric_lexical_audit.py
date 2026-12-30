"""X229: residual numeric-lexical audit of the X223 evidence checker.

The target rejects duplicate keys, non-finite numbers, underflow to zero, and
signed zero, but its float comparator cannot distinguish decimal tokens that
are mathematically different yet round to the same binary64 value.  This
companion preserves each JSON float as an exact Decimal token and compares it
with the canonical decimal representation of the recomputed result.
"""

from __future__ import annotations

import argparse
import dataclasses
import decimal
import hashlib
import json
import math
import pathlib
import sys
from typing import Any

from tools.suboff_accuracy import x223_x219_numeric_representation_audit as x223

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs/suboff_accuracy/X229_x223_numeric_lexical_audit.json"
OUT_MD = REPO_ROOT / "docs/suboff_accuracy/X229_x223_numeric_lexical_audit.md"
PREREG = REPO_ROOT / "docs/suboff_accuracy/X229_prereg.json"

TARGET_COMMIT = "8573987b63b50a7c53684666f4d6282edeb7e6f3"
TARGET_X223_SHA256 = "26705f5ac21678fda03068cc7c0efca5f7dd6ab40155950c6657299efe0eaf55"
PREREG_CREATED_AT = "2026-12-30T18:28:23.198407+00:00"
N_MUTATIONS = 12
N_LEGAL_CONTROLS = 6
N_EXACT_EQUALITY_CONTROLS = 4
N_LOADER_NEGATIVES = 7
N_SIGNED_ZERO_CONTROLS = 1

# path, canonical JSON fragment, occurrence, four precision-loss tokens
FLOAT_FIELDS = (
    (
        "protocol.dt",
        '"dt": 0.5,',
        1,
        (
            "0.5000000000000000000000000000000000000001",
            "0.5000000000000000000000000000000000000002",
            "0.5000000000000000000000000000000000000003",
            "0.5000000000000000000000000000000000000004",
        ),
    ),
    (
        "protocol.flow_through_time",
        '"flow_through_time": 100.0,',
        1,
        (
            "100.0000000000000000000000000000000000000001",
            "100.0000000000000000000000000000000000000002",
            "100.0000000000000000000000000000000000000003",
            "100.0000000000000000000000000000000000000004",
        ),
    ),
    (
        "mutations[0].x219.ci95_pct",
        '"ci95_pct": 10.8369,',
        1,
        (
            "10.8369000000000000000000000000000000000001",
            "10.8369000000000000000000000000000000000002",
            "10.8369000000000000000000000000000000000003",
            "10.8369000000000000000000000000000000000004",
        ),
    ),
)

EXACT_EQUALITY_CONTROLS = (
    ("protocol.dt:exponent", '"dt": 0.5,', 1, "5e-1"),
    (
        "protocol.dt:trailing_zeros",
        '"dt": 0.5,',
        1,
        "0.5000000000000000000000000000000000000000",
    ),
    ("protocol.flow_through_time:exponent", '"flow_through_time": 100.0,', 1, "1e2"),
    (
        "mutations[0].x219.ci95_pct:exponent",
        '"ci95_pct": 10.8369,',
        1,
        "1.083690000000000000000000000000000000000e1",
    ),
)


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or loses numeric information."""


@dataclasses.dataclass(frozen=True)
class ExactFloat:
    """A JSON floating-point token with its exact decimal value retained."""

    token: str
    decimal: decimal.Decimal
    value: float


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> ExactFloat:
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
    return ExactFloat(token=token, decimal=exact, value=value)


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key is not allowed: {key}")
        result[key] = value
    return result


def load_json_strict(text: str) -> Any:
    """Parse JSON while retaining exact decimal lexemes for float tokens."""

    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _strict_equal(actual: Any, expected: Any, path: str = "$") -> bool:
    if isinstance(expected, dict):
        if type(actual) is not dict or set(actual) != set(expected):
            return False
        return all(_strict_equal(actual[key], expected[key], f"{path}.{key}") for key in expected)
    if isinstance(expected, list):
        if type(actual) is not list or len(actual) != len(expected):
            return False
        return all(
            _strict_equal(left, right, f"{path}[{index}]")
            for index, (left, right) in enumerate(zip(actual, expected))
        )
    if isinstance(expected, float):
        if type(actual) is not ExactFloat:
            return False
        if not math.isfinite(actual.value) or not math.isfinite(expected):
            return False
        expected_decimal = decimal.Decimal(str(expected))
        if actual.decimal != expected_decimal:
            return False
        if expected_decimal == 0:
            return actual.decimal.is_signed() == expected_decimal.is_signed()
        return True
    return type(actual) is type(expected) and actual == expected


def validate_evidence(
    json_text: str,
    markdown_text: str,
    expected_result: dict[str, Any],
    expected_markdown: str,
) -> dict[str, Any]:
    """Validate both artifacts without discarding decimal-token precision."""

    parsed = load_json_strict(json_text)
    if not _strict_equal(parsed, expected_result):
        raise ValueError("JSON evidence does not exactly match the recomputed decimal result")
    if markdown_text != expected_markdown:
        raise ValueError("Markdown evidence does not exactly match the recomputed rendering")
    return expected_result


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_target_identity() -> None:
    x223_path = REPO_ROOT / "tools/suboff_accuracy/x223_x219_numeric_representation_audit.py"
    x219_path = REPO_ROOT / "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py"
    if _sha256_file(x223_path) != TARGET_X223_SHA256:
        raise ValueError("X223 target source identity mismatch")
    if _sha256_file(x219_path) != x223.TARGET_X219_SHA256:
        raise ValueError("X219 dependency source identity mismatch")


def _canonical_artifacts() -> tuple[dict[str, Any], str, str]:
    _verify_target_identity()
    result = x223._canonical_artifacts()
    return result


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


def _canonical_float_token(path: str) -> str:
    value = _path_value(_canonical_artifacts()[0], path)
    if type(value) is not float:
        raise ValueError(f"canonical target is not a float: {path}")
    return json.dumps(value, allow_nan=False)


def _mutation_cases() -> list[dict[str, str]]:
    _, json_text, markdown_text = _canonical_artifacts()
    cases: list[dict[str, str]] = []
    for path, needle, occurrence, tokens in FLOAT_FIELDS:
        canonical_token = _canonical_float_token(path)
        canonical_decimal = decimal.Decimal(canonical_token)
        for token in tokens:
            exact = decimal.Decimal(token)
            if exact == canonical_decimal or float(exact) != float(canonical_decimal):
                raise ValueError(f"invalid precision-loss token for {path}: {token}")
            replacement = needle.replace(canonical_token, token, 1)
            cases.append(
                {
                    "name": f"{path}:{token}",
                    "field": path,
                    "canonical_token": canonical_token,
                    "token": token,
                    "json_text": _replace_nth(json_text, needle, replacement, occurrence),
                    "markdown_text": markdown_text,
                }
            )
    return cases


def _legal_controls() -> list[dict[str, str]]:
    return x223._legal_controls()


def _exact_equality_controls() -> list[dict[str, str]]:
    _, json_text, markdown_text = _canonical_artifacts()
    controls: list[dict[str, str]] = []
    for name, needle, occurrence, token in EXACT_EQUALITY_CONTROLS:
        path = name.split(":", 1)[0]
        canonical_token = _canonical_float_token(path)
        if decimal.Decimal(token) != decimal.Decimal(canonical_token):
            raise ValueError(f"exact-equality control is not exact: {name}")
        if float(decimal.Decimal(token)) != float(decimal.Decimal(canonical_token)):
            raise ValueError(f"exact-equality control changes binary64: {name}")
        replacement = needle.replace(canonical_token, token, 1)
        controls.append(
            {
                "name": name,
                "field": path,
                "canonical_token": canonical_token,
                "token": token,
                "json_text": _replace_nth(json_text, needle, replacement, occurrence),
                "markdown_text": markdown_text,
            }
        )
    return controls


def _loader_negatives() -> list[dict[str, str]]:
    return x223._loader_negatives()


def _signed_zero_controls() -> list[dict[str, str]]:
    _, json_text, markdown_text = _canonical_artifacts()
    needle = '"node_hours": 0.0\n'
    replacement = '"node_hours": -0.0\n'
    return [
        {
            "name": "summary.node_hours:negative_zero",
            "field": "summary.node_hours",
            "canonical_token": "0.0",
            "token": "-0.0",
            "json_text": _replace_nth(json_text, needle, replacement, 1),
            "markdown_text": markdown_text,
        }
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
    target_artifacts_match = {
        "json": canonical_json == x223.x219.OUT_JSON.read_text(encoding="utf-8"),
        "markdown": canonical_markdown == x223.x219.OUT_MD.read_text(encoding="utf-8"),
    }
    if not all(target_artifacts_match.values()):
        raise ValueError("X219 committed artifacts do not match a fresh replay")

    canonical = {
        "x223": _outcome(x223.validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
        "x229": _outcome(validate_evidence, canonical_json, canonical_markdown, expected, canonical_markdown),
    }

    mutations = []
    for case in _mutation_cases():
        mutations.append(
            {
                "name": case["name"],
                "field": case["field"],
                "canonical_token": case["canonical_token"],
                "token": case["token"],
                "x223": _outcome(
                    x223.validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
                "x229": _outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    legal_controls = []
    for case in _legal_controls():
        legal_controls.append(
            {
                "name": case["name"],
                "x223": _outcome(
                    x223.validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
                "x229": _outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    exact_equality_controls = []
    for case in _exact_equality_controls():
        exact_equality_controls.append(
            {
                "name": case["name"],
                "field": case["field"],
                "canonical_token": case["canonical_token"],
                "token": case["token"],
                "x223": _outcome(
                    x223.validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
                "x229": _outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    loader_negatives = []
    for case in _loader_negatives():
        loader_negatives.append(
            {
                "name": case["name"],
                "x223": _loader_outcome(x223.load_json_strict, case["text"]),
                "x229": _loader_outcome(load_json_strict, case["text"]),
            }
        )

    signed_zero_controls = []
    for case in _signed_zero_controls():
        signed_zero_controls.append(
            {
                "name": case["name"],
                "field": case["field"],
                "canonical_token": case["canonical_token"],
                "token": case["token"],
                "x223": _outcome(
                    x223.validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
                "x229": _outcome(
                    validate_evidence, case["json_text"], case["markdown_text"], expected, canonical_markdown
                ),
            }
        )

    summary = {
        "n_mutations": len(mutations),
        "x223_false_accepts": sum(row["x223"]["status"] == "accepted" for row in mutations),
        "x229_mutation_rejections": sum(row["x229"]["status"] == "rejected" for row in mutations),
        "n_legal_controls": len(legal_controls),
        "x223_legal_control_accepts": sum(row["x223"]["status"] == "accepted" for row in legal_controls),
        "x229_legal_control_accepts": sum(row["x229"]["status"] == "accepted" for row in legal_controls),
        "n_exact_equality_controls": len(exact_equality_controls),
        "x229_exact_equality_accepts": sum(
            row["x229"]["status"] == "accepted" for row in exact_equality_controls
        ),
        "n_loader_negatives": len(loader_negatives),
        "x223_loader_false_accepts": sum(row["x223"]["status"] == "accepted" for row in loader_negatives),
        "x229_loader_rejections": sum(row["x229"]["status"] == "rejected" for row in loader_negatives),
        "n_signed_zero_controls": len(signed_zero_controls),
        "x223_signed_zero_rejections": sum(row["x223"]["status"] == "rejected" for row in signed_zero_controls),
        "x229_signed_zero_rejections": sum(row["x229"]["status"] == "rejected" for row in signed_zero_controls),
        "canonical_x223_accepted": canonical["x223"]["status"] == "accepted",
        "canonical_x229_accepted": canonical["x229"]["status"] == "accepted",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }

    return {
        "schema": "suboff-acc/x229-x223-numeric-lexical-audit/v1",
        "lane": "X229",
        "target": "X223 stationarity evidence numeric parser and float comparator",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "target_sha256": {
            "tools/suboff_accuracy/x223_x219_numeric_representation_audit.py": TARGET_X223_SHA256,
        },
        "dependency_sha256": {
            "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py": x223.TARGET_X219_SHA256,
        },
        "target_hashes_ok": {
            "x223": _sha256_file(REPO_ROOT / "tools/suboff_accuracy/x223_x219_numeric_representation_audit.py")
            == TARGET_X223_SHA256,
            "x219": _sha256_file(REPO_ROOT / "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py")
            == x223.TARGET_X219_SHA256,
        },
        "target_artifacts_match": target_artifacts_match,
        "source_sha256": {
            "tools/suboff_accuracy/x229_x223_numeric_lexical_audit.py": _sha256_file(pathlib.Path(__file__)),
            "tools/suboff_accuracy/x229_test_x223_numeric_lexical_audit.py": _sha256_file(
                REPO_ROOT / "tools/suboff_accuracy/x229_test_x223_numeric_lexical_audit.py"
            ),
            "docs/suboff_accuracy/X229_prereg.json": _sha256_file(PREREG),
        },
        "base_case": {
            "description": "canonical X219 result serialized by X223 deterministic renderers",
            "json_sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
            "markdown_sha256": hashlib.sha256(canonical_markdown.encode("utf-8")).hexdigest(),
        },
        "summary": summary,
        "canonical_control": canonical,
        "mutations": mutations,
        "legal_controls": legal_controls,
        "exact_equality_controls": exact_equality_controls,
        "loader_negatives": loader_negatives,
        "signed_zero_controls": signed_zero_controls,
        "findings": [
            {
                "id": "X229-F1",
                "severity": "HIGH",
                "title": "Mathematically distinct nonzero tokens round to the canonical float",
                "evidence": "X223 accepted 12/12 precision-loss mutations across protocol.dt, protocol.flow_through_time, and mutations[0].x219.ci95_pct.",
                "affected_scope": "Stationarity evidence can be numerically altered without changing the binary64 value seen by the target comparator.",
                "remediation": "Retain each float token as Decimal and compare exact decimal values with the canonical recomputed representation.",
            },
            {
                "id": "X229-F2",
                "severity": "MEDIUM",
                "title": "The target lossless-parser contract rejects range loss but not precision loss",
                "evidence": "X223 _parse_float converts Decimal to float and returns only the float; all 12 distinct decimal tokens collapse to three canonical floats.",
                "affected_scope": "Any caller that treats load_json_strict as lossless receives an ambiguous numeric representation.",
                "remediation": "Return a token-preserving numeric wrapper and make exact comparison a separate validation step.",
            },
            {
                "id": "X229-F3",
                "severity": "MEDIUM",
                "title": "Existing numeric tests cover zero underflow and signed zero but not nonzero precision loss",
                "evidence": "The X223 suite passes while 12/12 predeclared nonzero precision-loss mutations are accepted.",
                "affected_scope": "Regression coverage can remain green while scientific evidence tokens are silently changed.",
                "remediation": "Add nonzero precision-loss mutations plus exact-equality lexical controls for each audited field.",
            },
        ],
        "checks_not_run": [
            "different-model independent review",
            "physical solver replay",
            "grid or time-step convergence replay",
            "experimental C_T accuracy and engineering acceptance",
            "filesystem, concurrency, retry, permission, and rollback tests",
            "full-repository test suite",
        ],
        "disposition": "REQUEST_CHANGES_TO_X223_NUMERIC_CHECKER_BEFORE_REUSE; X229 companion gate pending independent review",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X229 findings — residual numeric-lexical audit of X223",
        "",
        "## Scope",
        "",
        f"- Target commit: `{result['target_commit']}`.",
        f"- Target X223 SHA-256: `{result['target_sha256']['tools/suboff_accuracy/x223_x219_numeric_representation_audit.py']}`.",
        "- Deterministic local static audit; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.",
        "- Independence limitation: same executor and repository; pending independent review.",
        "",
        "## Result",
        "",
        f"X223 falsely accepted **{summary['x223_false_accepts']}/{summary['n_mutations']}** predeclared numeric mutations. "
        f"X229 rejected **{summary['x229_mutation_rejections']}/{summary['n_mutations']}**, accepted "
        f"**{summary['x229_legal_control_accepts']}/{summary['n_legal_controls']}** legal serialization controls and "
        f"**{summary['x229_exact_equality_accepts']}/{summary['n_exact_equality_controls']}** exact-equality lexical controls.",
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
            "| Field | Canonical token | Mutated token | X223 | X229 |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['field']}` | `{row['canonical_token']}` | `{row['token']}` | {row['x223']['status']} | {row['x229']['status']} |"
        )
    lines.extend(
        [
            "",
            "## Legal serialization controls",
            "",
            "| Control | X223 | X229 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x223']['status']} | {row['x229']['status']} |")
    lines.extend(
        [
            "",
            "## Exact-equality lexical controls",
            "",
            "| Control | Canonical token | Alternate token | X229 |",
            "|---|---|---|---:|",
        ]
    )
    for row in result["exact_equality_controls"]:
        lines.append(
            f"| `{row['name']}` | `{row['canonical_token']}` | `{row['token']}` | {row['x229']['status']} |"
        )
    lines.extend(
        [
            "",
            "## Strict loader negatives",
            "",
            "| Case | X223 | X229 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["loader_negatives"]:
        lines.append(f"| `{row['name']}` | {row['x223']['status']} | {row['x229']['status']} |")
    lines.extend(
        [
            "",
            "## Signed-zero evidence controls",
            "",
            "| Case | X223 | X229 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["signed_zero_controls"]:
        lines.append(f"| `{row['name']}` | {row['x223']['status']} | {row['x229']['status']} |")
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**.",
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
        and summary["x223_false_accepts"] == N_MUTATIONS
        and summary["x229_mutation_rejections"] == N_MUTATIONS
        and summary["n_legal_controls"] == N_LEGAL_CONTROLS
        and summary["x223_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["x229_legal_control_accepts"] == N_LEGAL_CONTROLS
        and summary["n_exact_equality_controls"] == N_EXACT_EQUALITY_CONTROLS
        and summary["x229_exact_equality_accepts"] == N_EXACT_EQUALITY_CONTROLS
        and summary["n_loader_negatives"] == N_LOADER_NEGATIVES
        and summary["x223_loader_false_accepts"] == 0
        and summary["x229_loader_rejections"] == N_LOADER_NEGATIVES
        and summary["n_signed_zero_controls"] == N_SIGNED_ZERO_CONTROLS
        and summary["x223_signed_zero_rejections"] == N_SIGNED_ZERO_CONTROLS
        and summary["x229_signed_zero_rejections"] == N_SIGNED_ZERO_CONTROLS
        and summary["canonical_x223_accepted"]
        and summary["canonical_x229_accepted"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    ok = bool(
        all(result["target_hashes_ok"].values())
        and all(result["target_artifacts_match"].values())
        and _summary_ok(result["summary"])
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
            print(f"X229 evidence mismatch: {exc}", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
