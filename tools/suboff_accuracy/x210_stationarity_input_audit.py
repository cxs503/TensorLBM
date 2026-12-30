#!/usr/bin/env python3
"""X210 adversarial audit of the X201 stationarity repair input contract.

The audit replays twelve predeclared single-concept metadata/parameter
mutations against X201 and a strict validation wrapper.  It also checks that
the wrapper preserves the six X201 regression decisions and agrees with the
X53 reference gate on those fixtures.

No solver steps, remote jobs, or physical resistance claims are made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import numbers
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tools.suboff_accuracy.x06_stationarity import check_stationarity as x06_check
from tools.suboff_accuracy.x201_x06_stationarity_fix import (
    check_stationarity_fixed as x201_check,
    synthetic_cases as x201_cases,
)
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity as x53_check

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X210_x201_stationarity_input_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X210_x201_stationarity_input_audit.md"
TARGET_COMMIT = "4f6dbe182a7e351b08e6fb0df8f4636be3942a0c"
PREREG_CREATED_AT = "2026-12-30T16:28:44.659299+00:00"
PROTOCOL_LIMITS = {
    "ci_threshold_pct": 1.0,
    "half_window_diff_threshold_pct": 2.0,
    "trend_threshold_pct": 1.0,
}


def _real(name: str, value: Any, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def check_stationarity_strict(
    ct_series: np.ndarray,
    total_steps: int,
    warmup_steps: int,
    flow_through_time: float,
    dt: float = 1.0,
    ci_threshold_pct: float = 1.0,
    half_window_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    min_blocks: int = 8,
    min_window_fraction: float = 0.20,
) -> dict[str, Any]:
    """Validate the frozen protocol input contract, then delegate to X201.

    Validation is deliberately stricter than X201: malformed metadata must
    raise ``ValueError`` rather than produce a stationary verdict.  Thresholds
    may be made stricter but may not relax the frozen protocol limits.
    """
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer, not bool")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer, not bool")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")

    ftt = _real("flow_through_time", flow_through_time, positive=True)
    step = _real("dt", dt, positive=True)
    ci_limit = _real("ci_threshold_pct", ci_threshold_pct, nonnegative=True)
    half_limit = _real(
        "half_window_diff_threshold_pct", half_window_diff_threshold_pct, nonnegative=True
    )
    trend_limit = _real("trend_threshold_pct", trend_threshold_pct, nonnegative=True)
    for name, value in PROTOCOL_LIMITS.items():
        supplied = {
            "ci_threshold_pct": ci_limit,
            "half_window_diff_threshold_pct": half_limit,
            "trend_threshold_pct": trend_limit,
        }[name]
        if supplied > value:
            raise ValueError(f"{name} may not exceed frozen protocol limit {value}")

    if isinstance(min_blocks, bool) or not isinstance(min_blocks, int) or min_blocks < 8:
        raise ValueError("min_blocks must be an integer >= 8")
    window = _real("min_window_fraction", min_window_fraction, positive=True)
    if window < 0.20 or window > 1.0:
        raise ValueError("min_window_fraction must be in [0.20, 1.0]")

    values = np.asarray(ct_series, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("ct_series must be one-dimensional")
    if len(values) != total_steps:
        raise ValueError("len(ct_series) must equal total_steps")
    if not np.all(np.isfinite(values)):
        raise ValueError("ct_series must contain only finite values")

    return x201_check(
        values,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        flow_through_time=ftt,
        dt=step,
        ci_threshold_pct=ci_limit,
        half_window_diff_threshold_pct=half_limit,
        trend_threshold_pct=trend_limit,
        min_blocks=min_blocks,
        min_window_fraction=window,
    )


def _base_case() -> tuple[np.ndarray, dict[str, Any]]:
    total_steps = 3000
    base = 0.003142
    values = np.asarray(
        [
            base
            * (
                1.0
                + 0.001 * math.sin(2.0 * math.pi * i / 17.0)
                + 0.0004 * math.cos(2.0 * math.pi * i / 31.0)
            )
            for i in range(total_steps)
        ],
        dtype=np.float64,
    )
    kwargs = {
        "total_steps": total_steps,
        "warmup_steps": 600,
        "flow_through_time": 100.0,
        "dt": 0.5,
    }
    return values, kwargs


def _mutations() -> list[dict[str, Any]]:
    values, kwargs = _base_case()
    return [
        {
            "name": "length_short_total_steps_unchanged",
            "category": "series_length_mismatch",
            "values": values[:-1],
            "overrides": {},
        },
        {
            "name": "length_long_total_steps_unchanged",
            "category": "series_length_mismatch",
            "values": np.concatenate([values, values[:1]]),
            "overrides": {},
        },
        {
            "name": "total_steps_bool",
            "category": "metadata_type",
            "values": values,
            "overrides": {"total_steps": True},
        },
        {
            "name": "total_steps_float",
            "category": "metadata_type",
            "values": values,
            "overrides": {"total_steps": 3000.0},
        },
        {
            "name": "total_steps_zero",
            "category": "metadata_domain",
            "values": values,
            "overrides": {"total_steps": 0},
        },
        {
            "name": "total_steps_smaller_than_warmup",
            "category": "metadata_consistency",
            "values": values,
            "overrides": {"total_steps": 300},
        },
        {
            "name": "total_steps_larger_than_series",
            "category": "metadata_consistency",
            "values": values,
            "overrides": {"total_steps": 6000},
        },
        {
            "name": "warmup_not_less_than_total_steps",
            "category": "metadata_consistency",
            "values": values,
            "overrides": {"total_steps": 300, "warmup_steps": 600},
        },
        {
            "name": "negative_dt",
            "category": "parameter_domain",
            "values": values,
            "overrides": {"dt": -0.5},
        },
        {
            "name": "negative_flow_through_time",
            "category": "parameter_domain",
            "values": values,
            "overrides": {"flow_through_time": -100.0},
        },
        {
            "name": "zero_min_blocks",
            "category": "protocol_control",
            "values": values,
            "overrides": {"min_blocks": 0},
        },
        {
            "name": "zero_min_window_fraction",
            "category": "protocol_control",
            "values": values,
            "overrides": {"min_window_fraction": 0.0},
        },
    ]


def _outcome(function, values: np.ndarray, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        result = function(values, **kwargs)
    except Exception as exc:  # evidence records the exact public failure class
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)}
    return {
        "status": "returned",
        "stationary": bool(result["stationary"]),
        "n_blocks": int(result["n_blocks"]),
        "ci95_pct": result["ci95_pct"],
        "flow_through": result["flow_through"],
        "note": result["note"],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def _canonical_regression() -> list[dict[str, Any]]:
    rows = []
    for case in x201_cases():
        values = np.asarray(case["values"], dtype=np.float64)
        kwargs = {
            "total_steps": case["total_steps"],
            "warmup_steps": case["warmup_steps"],
            "flow_through_time": case["flow_through_time"],
            "dt": case["dt"],
        }
        old = x06_check(values, **kwargs)
        repaired = x201_check(values, **kwargs)
        strict = check_stationarity_strict(values, **kwargs)
        reference = x53_check(
            values,
            total_steps=case["total_steps"],
            warmup_steps=case["warmup_steps"],
            flow_through_steps=case["flow_through_time"] / case["dt"],
        )
        rows.append(
            {
                "name": case["name"],
                "expected_stationary": bool(case["expected_stationary"]),
                "x06_stationary": bool(old["stationary"]),
                "x201_stationary": bool(repaired["stationary"]),
                "x210_stationary": bool(strict["stationary"]),
                "x53_stationary": bool(reference["stationary"]),
                "x210_ci95_pct": strict["ci95_pct"],
                "x210_n_blocks": strict["n_blocks"],
            }
        )
    return rows


def run_audit() -> dict[str, Any]:
    values, base_kwargs = _base_case()
    base_sha256 = hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
    mutation_rows = []
    for mutation in _mutations():
        kwargs = dict(base_kwargs)
        kwargs.update(mutation["overrides"])
        x201 = _outcome(x201_check, mutation["values"], kwargs)
        x210 = _outcome(check_stationarity_strict, mutation["values"], kwargs)
        mutation_rows.append(
            {
                "name": mutation["name"],
                "category": mutation["category"],
                "overrides": mutation["overrides"],
                "x201": x201,
                "x210": x210,
            }
        )

    canonical = _canonical_regression()
    x201_false_accepts = sum(
        1 for row in mutation_rows if row["x201"]["status"] == "returned" and row["x201"]["stationary"]
    )
    x210_rejections = sum(
        1 for row in mutation_rows if row["x210"]["status"] == "raised" and row["x210"]["error_type"] == "ValueError"
    )
    canonical_mismatches = sum(
        1
        for row in canonical
        if row["x201_stationary"] != row["x210_stationary"]
        or row["x210_stationary"] != row["x53_stationary"]
    )
    result = {
        "schema_version": 1,
        "lane": "X210",
        "target": "X201 X06 stationarity repair input contract",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": {
            "tools/suboff_accuracy/x201_x06_stationarity_fix.py": _sha256_file(
                "tools/suboff_accuracy/x201_x06_stationarity_fix.py"
            ),
            "tools/suboff_accuracy/x201_test_x06_stationarity_fix.py": _sha256_file(
                "tools/suboff_accuracy/x201_test_x06_stationarity_fix.py"
            ),
            "docs/suboff_accuracy/X201_x06_stationarity_fix.json": _sha256_file(
                "docs/suboff_accuracy/X201_x06_stationarity_fix.json"
            ),
        },
        "base_case": {
            "description": "independent deterministic low-noise positive control",
            "total_steps": base_kwargs["total_steps"],
            "warmup_steps": base_kwargs["warmup_steps"],
            "flow_through_time": base_kwargs["flow_through_time"],
            "dt": base_kwargs["dt"],
            "series_sha256_le_f64": base_sha256,
        },
        "summary": {
            "n_mutations": len(mutation_rows),
            "x201_false_accepts": x201_false_accepts,
            "x210_strict_rejections": x210_rejections,
            "n_canonical_cases": len(canonical),
            "canonical_mismatches": canonical_mismatches,
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
        },
        "mutations": mutation_rows,
        "canonical_regression": canonical,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "X201 trusts inconsistent series length and total-step metadata",
                "evidence": "Eight predeclared metadata mutations returned stationary=True in X201.",
                "affected_scope": "Any archived force history whose derived step metadata is not bound to the raw series length.",
                "remediation": "Require len(ct_series) == total_steps and strict integer/domain checks before assessing stationarity.",
            },
            {
                "id": "F2",
                "severity": "HIGH",
                "title": "X201 accepts negative dt and flow-through time",
                "evidence": "negative_dt and negative_flow_through_time returned stationary=True with negative flow_through.",
                "affected_scope": "Malformed timing metadata can invert the flow-through account and create one-step CI blocks.",
                "remediation": "Require finite positive dt and flow_through_time.",
            },
            {
                "id": "F3",
                "severity": "HIGH",
                "title": "X201 exposes protocol controls that can disable the frozen gates",
                "evidence": "min_blocks=0 and min_window_fraction=0 returned stationary=True.",
                "affected_scope": "Callers can relax the >=8-block and >=20%-window preconditions without changing source code.",
                "remediation": "Reject min_blocks<8 and min_window_fraction outside [0.20, 1.0]; reject relaxed statistical thresholds.",
            },
        ],
        "checks_not_run": [
            "No solver step or physical C_T computation.",
            "No remote or GPU job.",
            "No full-repository test suite.",
            "No different-model independent review.",
            "No concurrency, persistence, permission, retry, or rollback behavior; this is a pure numerical gate.",
        ],
        "independence_limitations": [
            "The audit was executed by the same worker family as the target implementation.",
            "The six-case regression reuses X201 fixtures; the twelve mutations use an independently constructed base series.",
            "X53 is a same-repository reference implementation, not an external standard.",
        ],
        "overstated_claims": [
            "X201 selfcheck_pass establishes only the six committed fixtures; it does not establish a general malformed-input contract.",
            "No engineering-acceptance or experimental-accuracy claim is made by this audit.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X201_BEFORE_GENERAL_REUSE",
    }
    return _jsonable(result)


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X210 — adversarial audit of the X201 stationarity input contract",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic container-only replay; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X53 is an in-repository reference, not an external standard.",
        "",
        "## Result",
        "",
        f"X201 falsely accepted **{summary['x201_false_accepts']}/{summary['n_mutations']}** predeclared malformed-input mutations. "
        f"X210 rejected **{summary['x210_strict_rejections']}/{summary['n_mutations']}**. "
        f"The six X201 regression decisions had **{summary['canonical_mismatches']}** mismatches against X210 and X53.",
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
            "| Mutation | X201 | X210 |",
            "|---|---|---|",
        ]
    )
    for row in result["mutations"]:
        x201 = row["x201"]
        x210 = row["x210"]
        x201_text = "stationary=True" if x201.get("stationary") else x201["status"]
        x210_text = f"rejected:{x210.get('error_type')}" if x210["status"] == "raised" else "returned"
        lines.append(f"| `{row['name']}` | {x201_text} | {x210_text} |")
    lines.extend(
        [
            "",
            "## Canonical regression",
            "",
            "| Case | X06 | X201 | X210 | X53 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in result["canonical_regression"]:
        lines.append(
            f"| `{row['name']}` | {row['x06_stationary']} | {row['x201_stationary']} | "
            f"{row['x210_stationary']} | {row['x53_stationary']} |"
        )
    lines.extend(
        [
            "",
            "## Checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. The X210 wrapper is a repair proposal only; no existing file or test assertion was modified.",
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
    mode.add_argument("--check", action="store_true", help="recompute and compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    summary = result["summary"]
    ok = (
        summary["n_mutations"] == 12
        and summary["x201_false_accepts"] >= 10
        and summary["x210_strict_rejections"] == 12
        and summary["canonical_mismatches"] == 0
    )
    if args.write:
        write_evidence(result)
    if args.check:
        committed = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if committed != result:
            print("X210 evidence mismatch", file=sys.stderr)
            return 1
    if args.selftest or args.write or args.check:
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        return 0 if ok else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
