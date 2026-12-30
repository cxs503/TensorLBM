#!/usr/bin/env python3
"""X219: scale-invariance audit of the X213 stationarity gate.

The frozen protocol defines stationarity items as percentages.  X213 validates
positive floating inputs but delegates the arithmetic to X201, whose absolute
1e-15 scale guards can erase relative variability at small positive scales.
This audit replays predeclared block-mean waveforms against X213, the X59
reference gate, and a scale-normalizing X219 wrapper.

Only deterministic local arrays are used: no solver step, remote job, or
physical resistance claim is made.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tools.suboff_accuracy import x213_x210_residual_audit as x213
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity as x59_assess

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X219_x213_scale_invariance_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X219_x213_scale_invariance_audit.md"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X219_prereg.json"
TARGET_COMMIT = "3dd4cedec5dea3e88a5d5bf2b0e014f5c971db67"
PREREG_CREATED_AT = "2026-12-30T17:30:04.308576+00:00"
N_MUTATIONS = 12
N_LEGAL_CONTROLS = 6

DEPENDENCY_SHA256 = {
    "tools/suboff_accuracy/x213_x210_residual_audit.py": "f3d2547eb7a9cee3a8427d4213c297520c7577a06012a1a6425d552e2cd67009",
    "tools/suboff_accuracy/x210_stationarity_input_audit.py": "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py": "4832ff36de4d3ce351b32b42d6fbf02d92a57da6bfbb7c1ff45c7096beba6983",
    "tools/suboff_accuracy/x59_stationarity_gate.py": "e207e9d220cbeb4f2aa8a118f3e90d53eb8100f622e6887e723df40f8aaa027b",
}

SOURCE_PATHS = (
    "tools/suboff_accuracy/x219_x213_scale_invariance_audit.py",
    "tools/suboff_accuracy/x219_test_x213_scale_invariance_audit.py",
    "docs/suboff_accuracy/X219_prereg.json",
    *DEPENDENCY_SHA256,
)

PATTERNS: dict[str, tuple[float, ...]] = {
    "symmetric_12": (1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2),
    "symmetric_8": (1.4, 0.8, 0.8, 1.4, 1.3, 0.9, 0.9, 1.3),
    "symmetric_16": (
        1.4, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.4,
        1.4, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.4,
    ),
}
SCALES = (1.0e-18, 1.0e-20, 1.0e-22, 1.0e-25)
WARMUP_STEPS = 600
BLOCK_STEPS = 200
FLOW_THROUGH_TIME = 100.0
DT = 0.5


class StrictJSONError(ValueError):
    """Raised for ambiguous or non-finite JSON evidence."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    return {relative: _sha256_file(REPO_ROOT / relative) for relative in SOURCE_PATHS}


def _verify_dependency_identity() -> None:
    for relative, expected in DEPENDENCY_SHA256.items():
        actual = _sha256_file(REPO_ROOT / relative)
        if actual != expected:
            raise ValueError(f"dependency identity mismatch: {relative}")


def check_stationarity_strict_x219(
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
    """Normalize positive C_T by its maximum before applying X213.

    The original call is retained as the input-contract authority.  The second
    call evaluates the same relative waveform on a numerically safe scale.
    """

    _verify_dependency_identity()
    kwargs = {
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_time": flow_through_time,
        "dt": dt,
        "ci_threshold_pct": ci_threshold_pct,
        "half_window_diff_threshold_pct": half_window_diff_threshold_pct,
        "trend_threshold_pct": trend_threshold_pct,
        "min_blocks": min_blocks,
        "min_window_fraction": min_window_fraction,
    }
    # X213 owns dtype, mask, sign, finiteness, metadata, and protocol checks.
    with np.errstate(all="ignore"):
        x213.check_stationarity_strict_x213(ct_series, **kwargs)
    values = np.asarray(ct_series, dtype=np.float64)
    scale = float(np.max(values))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("normalization scale must be finite and positive")
    normalized = values / scale
    result = x213.check_stationarity_strict_x213(normalized, **kwargs)
    result = dict(result)
    result["scale_normalization"] = {
        "input_max": scale,
        "normalized_max": float(np.max(normalized)),
        "method": "divide_by_positive_max",
    }
    return result


def _pattern_case(pattern_name: str, scale: float, *, dtype: str = "float64") -> np.ndarray:
    factors = np.asarray(PATTERNS[pattern_name], dtype=np.float64)
    post = np.concatenate([np.full(BLOCK_STEPS, scale * factor) for factor in factors])
    values = np.concatenate([np.full(WARMUP_STEPS, scale), post])
    return values.astype(dtype, copy=False)


def _low_noise_case(scale: float = 1.0, *, dtype: str = "float64") -> np.ndarray:
    total_steps = 3000
    base = 0.003142 * scale
    values = np.asarray(
        [
            base
            * (
                1.0
                + 0.0008 * math.sin(2.0 * math.pi * i / 17.0)
                + 0.0003 * math.cos(2.0 * math.pi * i / 31.0)
            )
            for i in range(total_steps)
        ],
        dtype=dtype,
    )
    return values


def _kwargs(values: np.ndarray) -> dict[str, Any]:
    return {
        "total_steps": int(len(values)),
        "warmup_steps": WARMUP_STEPS,
        "flow_through_time": FLOW_THROUGH_TIME,
        "dt": DT,
    }


def _mutation_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern_name in PATTERNS:
        for scale in SCALES:
            values = _pattern_case(pattern_name, scale)
            rows.append(
                {
                    "name": f"{pattern_name}_scale_{scale:.0e}",
                    "pattern": pattern_name,
                    "scale": scale,
                    "values": values,
                    "kwargs": _kwargs(values),
                }
            )
    return rows


def _legal_controls() -> list[dict[str, Any]]:
    base = _low_noise_case()
    interleaved = np.empty(2 * len(base), dtype=np.float64)
    interleaved[0::2] = base
    interleaved[1::2] = -1.0
    noncontiguous = interleaved[0::2]
    stricter = dict(_kwargs(base), min_blocks=9)
    return [
        {"name": "canonical_scale_1", "values": base, "kwargs": _kwargs(base)},
        {"name": "canonical_scale_1e-18", "values": _low_noise_case(1.0e-18), "kwargs": _kwargs(base)},
        {"name": "canonical_scale_1e-25", "values": _low_noise_case(1.0e-25), "kwargs": _kwargs(base)},
        {"name": "canonical_float32", "values": base.astype(np.float32), "kwargs": _kwargs(base)},
        {"name": "canonical_noncontiguous", "values": noncontiguous, "kwargs": _kwargs(base)},
        {"name": "canonical_stricter_min_blocks", "values": base, "kwargs": stricter},
    ]


def _normal_scale_negative_controls() -> list[dict[str, Any]]:
    rows = []
    for pattern_name in PATTERNS:
        values = _pattern_case(pattern_name, 1.0)
        rows.append(
            {
                "name": f"{pattern_name}_scale_1e+00",
                "pattern": pattern_name,
                "scale": 1.0,
                "values": values,
                "kwargs": _kwargs(values),
            }
        )
    return rows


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


def _outcome(function: Callable[..., dict[str, Any]], values: np.ndarray, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        with np.errstate(all="ignore"):
            result = function(values, **kwargs)
    except Exception as exc:
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)}
    return {
        "status": "returned",
        "stationary": bool(result["stationary"]),
        "ci95_pct": result.get("ci95_pct", result.get("ci95_pct_ftt_blocks")),
        "half_metric_pct": result.get("half_window_diff_pct", result.get("half_mean_drift_pct")),
        "trend_metric": result.get("trend_slope", result.get("trend_pct")),
        "n_blocks": result.get("n_blocks", result.get("n_complete_ftt_blocks")),
        "note": result.get("note", result.get("reasons")),
    }


def _x59_outcome(values: np.ndarray, kwargs: dict[str, Any]) -> dict[str, Any]:
    reference_kwargs = {
        "total_steps": kwargs["total_steps"],
        "warmup_steps": kwargs["warmup_steps"],
        "flow_through_steps": kwargs["flow_through_time"] / kwargs["dt"],
    }
    return _outcome(x59_assess, values, reference_kwargs)


def _series_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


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
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_parse_float,
        object_pairs_hook=_object_pairs,
    )


def _strict_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _strict_equal(actual[key], expected[key]) for key in expected
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_equal(a, e) for a, e in zip(actual, expected)
        )
    if isinstance(expected, float):
        return math.isfinite(actual) and actual == expected
    return actual == expected


def run_audit() -> dict[str, Any]:
    _verify_dependency_identity()
    mutation_rows = []
    for case in _mutation_cases():
        values = case["values"]
        kwargs = case["kwargs"]
        old = _outcome(x213.check_stationarity_strict_x213, values, kwargs)
        reference = _x59_outcome(values, kwargs)
        strict = _outcome(check_stationarity_strict_x219, values, kwargs)
        mutation_rows.append(
            {
                "name": case["name"],
                "pattern": case["pattern"],
                "scale": case["scale"],
                "series_sha256": _series_sha256(values),
                "x213": old,
                "x59": reference,
                "x219": strict,
            }
        )

    legal_rows = []
    for case in _legal_controls():
        values = case["values"]
        kwargs = case["kwargs"]
        old = _outcome(x213.check_stationarity_strict_x213, values, kwargs)
        strict = _outcome(check_stationarity_strict_x219, values, kwargs)
        legal_rows.append(
            {
                "name": case["name"],
                "series_sha256": _series_sha256(values),
                "x213": old,
                "x219": strict,
            }
        )

    negative_rows = []
    for case in _normal_scale_negative_controls():
        values = case["values"]
        kwargs = case["kwargs"]
        old = _outcome(x213.check_stationarity_strict_x213, values, kwargs)
        reference = _x59_outcome(values, kwargs)
        strict = _outcome(check_stationarity_strict_x219, values, kwargs)
        negative_rows.append(
            {
                "name": case["name"],
                "pattern": case["pattern"],
                "scale": case["scale"],
                "series_sha256": _series_sha256(values),
                "x213": old,
                "x59": reference,
                "x219": strict,
            }
        )

    x213_false_accepts = sum(
        row["x213"]["status"] == "returned" and row["x213"]["stationary"]
        for row in mutation_rows
    )
    x59_rejections = sum(
        row["x59"]["status"] == "returned" and not row["x59"]["stationary"]
        for row in mutation_rows
    )
    x219_rejections = sum(
        row["x219"]["status"] == "returned" and not row["x219"]["stationary"]
        for row in mutation_rows
    )
    legal_accepted = sum(
        row["x213"]["status"] == "returned"
        and row["x213"]["stationary"]
        and row["x219"]["status"] == "returned"
        and row["x219"]["stationary"]
        for row in legal_rows
    )
    negative_rejections = sum(
        row["x219"]["status"] == "returned" and not row["x219"]["stationary"]
        for row in negative_rows
    )

    summary = {
        "n_mutations": len(mutation_rows),
        "x213_false_accepts": int(x213_false_accepts),
        "x59_rejections": int(x59_rejections),
        "x219_strict_rejections": int(x219_rejections),
        "n_legal_controls": len(legal_rows),
        "legal_controls_accepted": int(legal_accepted),
        "n_normal_scale_negative_controls": len(negative_rows),
        "normal_scale_negative_rejections": int(negative_rejections),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return {
        "schema": "suboff-acc/x219-x213-scale-invariance-audit/v1",
        "lane": "X219",
        "target": "X213/X201 stationarity scale invariance",
        "target_commit": TARGET_COMMIT,
        "prereg_created_at": PREREG_CREATED_AT,
        "source_sha256": _source_manifest(),
        "dependency_sha256": dict(DEPENDENCY_SHA256),
        "protocol": {
            "warmup_steps": WARMUP_STEPS,
            "block_steps": BLOCK_STEPS,
            "flow_through_time": FLOW_THROUGH_TIME,
            "dt": DT,
            "steps_per_ftt": FLOW_THROUGH_TIME / DT,
            "ci_threshold_pct": 1.0,
            "half_window_diff_threshold_pct": 2.0,
            "trend_threshold_pct": 1.0,
            "min_blocks": 8,
            "min_window_fraction": 0.20,
        },
        "summary": summary,
        "mutations": mutation_rows,
        "legal_controls": legal_rows,
        "normal_scale_negative_controls": negative_rows,
        "findings": [
            {
                "id": "F1",
                "severity": "HIGH",
                "title": "X213 accepts non-stationary low-scale series because X201 uses absolute scale guards",
                "evidence": "All 12 predeclared positive-scale waveforms return stationary=True in X213 while X59 rejects all 12.",
                "affected_scope": "Any stationarity evidence with small positive C_T units or rescaled data can bypass the percentage criteria.",
                "remediation": "Normalize the positive series by its maximum before evaluating relative metrics, or replace absolute guards with scale-invariant arithmetic.",
            },
            {
                "id": "F2",
                "severity": "MEDIUM",
                "title": "X213 canonical regression decisions do not establish scale invariance",
                "evidence": "The six existing canonical decisions agree, but none probes the absolute 1e-15 guard boundary.",
                "affected_scope": "Regression tests can remain green while a whole class of relative waveforms is misclassified.",
                "remediation": "Add paired-scale controls that preserve the relative waveform and require identical verdicts.",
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
            "X59 is an in-repository reference, not an external standard.",
            "The X219 wrapper is a repair proposal pending independent review.",
        ],
        "overstated_claims": [
            "This audit does not establish physical resistance accuracy or engineering acceptance.",
            "Agreement with X59 is limited to the predeclared integer-FTT static corpus.",
        ],
        "deviations": [
            "The initial pilot used a symmetric but non-zero-trend 8-block pattern; after inspecting that pilot, it was replaced with a zero-trend symmetric pattern before final evidence freeze.",
            "No predicted count, threshold, acceptance rule, or reference was changed; the full audit and tests were rerun on the final corpus.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X213_SCALE_GUARDS_BEFORE_REUSE",
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X219 — scale-invariance audit of X213",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local arrays; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X59 is an in-repository reference.",
        "",
        "## Result",
        "",
        f"X213 falsely accepted **{summary['x213_false_accepts']}/{summary['n_mutations']}** low-scale non-stationary cases; "
        f"X59 rejected **{summary['x59_rejections']}/{summary['n_mutations']}**. "
        f"X219 rejected **{summary['x219_strict_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['legal_controls_accepted']}/{summary['n_legal_controls']}** legal controls.",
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
            "| Case | X213 | X59 | X219 | X213 CI95 % | X219 CI95 % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result["mutations"]:
        lines.append(
            f"| `{row['name']}` | {row['x213']['stationary']} | {row['x59']['stationary']} | "
            f"{row['x219']['stationary']} | {row['x213']['ci95_pct']} | {row['x219']['ci95_pct']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X213 | X219 |",
            "|---|---:|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| `{row['name']}` | {row['x213']['stationary']} | {row['x219']['stationary']} |")
    lines.extend(
        [
            "",
            "## Normal-scale negative controls",
            "",
            "| Control | X213 | X59 | X219 |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in result["normal_scale_negative_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['x213']['stationary']} | {row['x59']['stationary']} | {row['x219']['stationary']} |"
        )
    lines.extend(["", "## Checks not run", ""])
    lines.extend(f"- {item}" for item in result["checks_not_run"])
    lines.extend(
        [
            "",
            "## Disposition",
            "",
            f"**{result['disposition']}**. X219 is a repair proposal only; no existing file or test assertion was modified.",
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


def _assert_summary(result: dict[str, Any]) -> None:
    expected = {
        "n_mutations": N_MUTATIONS,
        "x213_false_accepts": N_MUTATIONS,
        "x59_rejections": N_MUTATIONS,
        "x219_strict_rejections": N_MUTATIONS,
        "n_legal_controls": N_LEGAL_CONTROLS,
        "legal_controls_accepted": N_LEGAL_CONTROLS,
        "n_normal_scale_negative_controls": 3,
        "normal_scale_negative_rejections": 3,
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    if result["summary"] != expected:
        raise AssertionError(f"summary mismatch: {result['summary']!r} != {expected!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write deterministic JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and strictly compare committed evidence")
    mode.add_argument("--selftest", action="store_true", help="run audit assertions without writing")
    args = parser.parse_args(argv)

    result = run_audit()
    _assert_summary(result)
    if args.write:
        write_evidence(result)
    elif args.check:
        committed_json = load_json_strict(OUT_JSON.read_text(encoding="utf-8"))
        committed_md = OUT_MD.read_text(encoding="utf-8")
        if not _strict_equal(committed_json, result):
            print("X219 check failed: JSON evidence drift", file=sys.stderr)
            return 1
        if committed_md != _render_markdown(result):
            print("X219 check failed: Markdown evidence drift", file=sys.stderr)
            return 1
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
