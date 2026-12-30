"""X226: exact input-ratio audit of the X221 stationarity gate.

The module performs deterministic local array audits only.  It does not run a
fluid solver and does not make a physical resistance-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import numbers
import os
import struct
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tools.suboff_accuracy import x221_x217_fractional_scale_boundary_audit as x221

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X226_x221_input_ratio_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X226_x221_input_ratio_audit.md"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X226_prereg.json"
TARGET_COMMIT = "76b72bb2deaf0ed077700f5e7b6629f79e17de5d"
PREREG_CREATED_AT = "2026-12-30T18:10:06.396693+00:00"
PREREG_UPDATED_AT = "2026-12-30T18:12:06.578832+00:00"
BASE_CT = 0.003142

TARGET_SOURCE_SHA256 = {
    "tools/suboff_accuracy/x221_x217_fractional_scale_boundary_audit.py": "34c04d9037c95bb1895386c873dc3f7660021ca3c98980ba8d47ea39adf65e7e",
    "tools/suboff_accuracy/x221_test_x217_fractional_scale_boundary_audit.py": "f80678cfeb6724fb053f442e1bf92518ac9883bc98f5512080aca71337efb505",
    "tools/suboff_accuracy/x217_x210_fractional_ftt_audit.py": "c45564e8d1485e1d401904f6f9013603abea78acc78d2baffca9fcb992a86838",
    "tools/suboff_accuracy/x210_stationarity_input_audit.py": "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py": "4832ff36de4d3ce351b32b42d6fbf02d92a57da6bfbb7c1ff45c7096beba6983",
    "tools/suboff_accuracy/x59_stationarity_gate.py": "e207e9d220cbeb4f2aa8a118f3e90d53eb8100f622e6887e723df40f8aaa027b",
}

MUTATION_RATIOS = (
    (9.999999999999998, 0.9999999999999998),
    (9.999999999999995, 0.9999999999999994),
    (10.000000000000005, 1.0000000000000004),
    (10.000000000000007, 1.0000000000000007),
)

LEGAL_RATIOS = (
    ("canonical_integer_10", 10.0, 1.0, 80, 20, 1.0, np.float64),
    ("canonical_scaled_integer_20_2", 20.0, 2.0, 80, 20, 1.0, np.float64),
    ("canonical_fractional_7p5", 7.5, 1.0, 60, 15, 1.0, np.float64),
    ("canonical_nonunit_fractional_15_2", 15.0, 2.0, 60, 15, 1.0, np.float64),
    ("low_scale_integer_10", 10.0, 1.0, 80, 20, 1.0e-25, np.float64),
    ("float32_fractional_7p5", 7.5, 1.0, 60, 15, 1.0, np.float32),
)


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or numerically lossy."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    if token != repr(value):
        raise StrictJSONError(f"non-canonical or precision-losing JSON float: {token}")
    if value == 0.0 and token.startswith("-"):
        raise StrictJSONError(f"signed zero is not canonical JSON evidence: {token}")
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
            _strict_equal(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(expected, float):
        return (
            math.isfinite(actual)
            and struct.pack(">d", actual) == struct.pack(">d", expected)
        )
    return actual == expected


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    paths = (
        "tools/suboff_accuracy/x226_x221_input_ratio_audit.py",
        "tools/suboff_accuracy/x226_test_x221_input_ratio_audit.py",
        "docs/suboff_accuracy/X226_prereg.json",
        *TARGET_SOURCE_SHA256,
    )
    return {relative: _sha256_file(relative) for relative in paths}


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SOURCE_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def _positive_real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def exact_input_ratio_ftt_blocks(
    n_samples: int, flow_through_time: float, dt: float
) -> tuple[int, list[list[int]], Fraction]:
    """Count complete FTT blocks without rounding the input ratio."""

    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")
    ftt = _positive_real("flow_through_time", flow_through_time)
    step = _positive_real("dt", dt)
    exact_ratio = Fraction.from_float(ftt) / Fraction.from_float(step)
    if exact_ratio < 1:
        raise ValueError("flow_through_time/dt must be at least one lattice step")
    n_blocks = int(Fraction(n_samples, 1) // exact_ratio)
    bounds: list[list[int]] = []
    for index in range(n_blocks):
        start = math.ceil(Fraction(index, 1) * exact_ratio)
        end = math.ceil(Fraction(index + 1, 1) * exact_ratio)
        if start < 0 or end <= start or end > n_samples:
            raise ArithmeticError("invalid exact input-ratio FTT block boundary")
        bounds.append([start, end])
    return n_blocks, bounds, exact_ratio


def check_stationarity_input_ratio_strict_x226(
    ct_series: Any,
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
    """Fail closed when X221's rounded quotient changes exact block semantics."""

    verify_target_sources()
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
    target_result = x221.check_stationarity_fractional_strict_x221(ct_series, **kwargs)
    n_sample = total_steps - warmup_steps
    n_blocks, bounds, exact_ratio = exact_input_ratio_ftt_blocks(
        n_sample, flow_through_time, dt
    )
    target_blocks_match = (
        target_result["n_blocks"] == n_blocks
        and target_result["block_bounds"] == bounds
    )
    result = dict(target_result)
    if not target_blocks_match:
        result.update(
            {
                "stationary": False,
                "n_blocks": n_blocks,
                "block_bounds": bounds,
                "ci95_pct": None,
                "note": "Exact input-ratio FTT block validation failed; stationarity rejected",
            }
        )
    result["input_ratio_validation"] = {
        "flow_through_time": float(flow_through_time),
        "dt": float(dt),
        "float_quotient": float(flow_through_time) / float(dt),
        "exact_ratio": f"{exact_ratio.numerator}/{exact_ratio.denominator}",
        "n_blocks": n_blocks,
        "block_bounds": bounds,
        "target_blocks_match": target_blocks_match,
        "method": "Fraction.from_float(flow_through_time)/Fraction.from_float(dt)",
    }
    return result


def _series_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _constant_case(
    name: str,
    flow_through_time: float,
    dt: float,
    n_sample: int,
    warmup: int,
    scale: float = 1.0,
    dtype: type[np.floating[Any]] = np.float64,
) -> dict[str, Any]:
    values = np.full(warmup + n_sample, BASE_CT * scale, dtype=dtype)
    return {
        "name": name,
        "values": values,
        "kwargs": {
            "total_steps": int(len(values)),
            "warmup_steps": int(warmup),
            "flow_through_time": float(flow_through_time),
            "dt": float(dt),
        },
    }


def build_mutations() -> list[dict[str, Any]]:
    return [
        _constant_case(
            f"rounded_quotient_10_case_{index}",
            flow_through_time,
            dt,
            n_sample=80,
            warmup=20,
        )
        for index, (flow_through_time, dt) in enumerate(MUTATION_RATIOS, start=1)
    ]


def build_legal_controls() -> list[dict[str, Any]]:
    return [_constant_case(*spec) for spec in LEGAL_RATIOS]


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float cannot enter X226 evidence")
        return 0.0 if value == 0.0 else value
    return value


def _outcome(
    function: Callable[..., dict[str, Any]], values: np.ndarray, kwargs: dict[str, Any]
) -> dict[str, Any]:
    try:
        with np.errstate(all="ignore"):
            result = function(values, **kwargs)
    except Exception as exc:
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)}
    return {
        "status": "returned",
        "stationary": bool(result["stationary"]),
        "n_blocks": int(result["n_blocks"]),
        "block_bounds": result["block_bounds"],
        "half_window_diff_pct": result["half_window_diff_pct"],
        "trend_slope": result["trend_slope"],
        "ci95_pct": result["ci95_pct"],
        "note": result["note"],
        "input_ratio_validation": result.get("input_ratio_validation"),
    }


def _reference_outcome(case: dict[str, Any]) -> dict[str, Any]:
    kwargs = case["kwargs"]
    n_sample = kwargs["total_steps"] - kwargs["warmup_steps"]
    n_blocks, bounds, exact_ratio = exact_input_ratio_ftt_blocks(
        n_sample, kwargs["flow_through_time"], kwargs["dt"]
    )
    return {
        "status": "returned",
        "stationary": False,
        "n_blocks": n_blocks,
        "block_bounds": bounds,
        "exact_ratio": f"{exact_ratio.numerator}/{exact_ratio.denominator}",
        "float_quotient": kwargs["flow_through_time"] / kwargs["dt"],
        "reason": "fewer than eight complete FTT blocks",
    }


def run_audit() -> dict[str, Any]:
    verify_target_sources()
    mutation_rows: list[dict[str, Any]] = []
    for case in build_mutations():
        values = case["values"]
        kwargs = case["kwargs"]
        mutation_rows.append(
            {
                "name": case["name"],
                "series_sha256_le_f64": _series_hash(values),
                "kwargs": kwargs,
                "reference": _reference_outcome(case),
                "x221": _outcome(
                    x221.check_stationarity_fractional_strict_x221, values, kwargs
                ),
                "x226": _outcome(
                    check_stationarity_input_ratio_strict_x226, values, kwargs
                ),
            }
        )

    legal_rows: list[dict[str, Any]] = []
    for case in build_legal_controls():
        values = case["values"]
        kwargs = case["kwargs"]
        legal_rows.append(
            {
                "name": case["name"],
                "series_sha256_le_f64": _series_hash(values),
                "kwargs": kwargs,
                "x221": _outcome(
                    x221.check_stationarity_fractional_strict_x221, values, kwargs
                ),
                "x226": _outcome(
                    check_stationarity_input_ratio_strict_x226, values, kwargs
                ),
            }
        )

    summary = {
        "n_mutations": len(mutation_rows),
        "x221_false_accepts": sum(
            row["x221"]["status"] == "returned" and row["x221"]["stationary"]
            for row in mutation_rows
        ),
        "exact_input_ratio_seven_block_counts": sum(
            row["reference"]["status"] == "returned"
            and row["reference"]["n_blocks"] == 7
            for row in mutation_rows
        ),
        "x226_rejections": sum(
            row["x226"]["status"] == "returned" and not row["x226"]["stationary"]
            for row in mutation_rows
        ),
        "n_legal_controls": len(legal_rows),
        "x226_legal_control_accepts": sum(
            row["x226"]["status"] == "returned" and row["x226"]["stationary"]
            for row in legal_rows
        ),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return _jsonable(
        {
            "schema_version": 1,
            "lane": "X226",
            "target": "X221 exact-FTT block validation",
            "target_commit": TARGET_COMMIT,
            "prereg_created_at": PREREG_CREATED_AT,
            "prereg_updated_at": PREREG_UPDATED_AT,
            "prereg": json.loads(PREREG.read_text(encoding="utf-8")),
            "target_source_sha256": TARGET_SOURCE_SHA256,
            "source_sha256": _source_manifest(),
            "target_hashes_ok": {
                path: _sha256_file(path) == expected
                for path, expected in TARGET_SOURCE_SHA256.items()
            },
            "summary": summary,
            "mutations": mutation_rows,
            "legal_controls": legal_rows,
            "findings": [
                {
                    "id": "F1",
                    "severity": "HIGH",
                    "title": "X221 rounds the input ratio before exact rational block counting",
                    "evidence": (
                        f"{summary['x221_false_accepts']}/{summary['n_mutations']} "
                        "predeclared constant histories were accepted as eight-block stationary "
                        "although the exact ratio of the two input floats contains only seven "
                        "complete FTT blocks."
                    ),
                    "affected_scope": (
                        "Any stationarity evidence whose flow_through_time/dt quotient rounds "
                        "across an integer block boundary can enter SP1 without the required "
                        "number of complete flow-through blocks."
                    ),
                    "remediation": (
                        "Construct the rational ratio directly from the two validated input "
                        "floats and fail closed on any block-count or boundary mismatch."
                    ),
                }
            ],
            "disposition": "REQUEST_CHANGES_TO_X221_INPUT_RATIO_VALIDATION_BEFORE_REUSE",
            "limits": {
                "solver_steps": 0,
                "physical_C_T_accuracy": "not_evaluated",
                "independent_review": "not_run",
                "same_executor": True,
                "note": "Static numerical audit only; no engineering-acceptance claim.",
            },
        }
    )


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X226 — exact input-ratio audit of X221",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        f"- Corrected predeclaration: `{result['prereg_updated_at']}`",
        "- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same executor; independent review not run.",
        "",
        "## Result",
        "",
        f"X221 falsely accepted **{summary['x221_false_accepts']}/{summary['n_mutations']}** "
        "histories with only seven complete FTT blocks. The exact input-ratio reference "
        f"found seven blocks in **{summary['exact_input_ratio_seven_block_counts']}/{summary['n_mutations']}** "
        f"cases. X226 rejected **{summary['x226_rejections']}/{summary['n_mutations']}** "
        f"and accepted **{summary['x226_legal_control_accepts']}/{summary['n_legal_controls']}** "
        "legal controls.",
        "",
        "## Method",
        "",
        "Each mutation holds a constant positive C_T history with 20 warm-up steps and 80 "
        "post-warm-up samples. Only the pair `(flow_through_time, dt)` changes. In every "
        "mutation the exact rational ratio of the two input floats is above 10, while the "
        "floating-point quotient is exactly 10.0. X221 counts blocks from the rounded "
        "quotient; X226 constructs `Fraction.from_float(flow_through_time) / "
        "Fraction.from_float(dt)` directly and rejects any block-count or boundary mismatch.",
        "",
        "## Mutation results",
        "",
        "| Case | float quotient | exact ratio | X221 blocks | X221 stationary | Reference blocks | X226 stationary |",
        "|---|---:|---|---:|---|---:|---|",
    ]
    for row in result["mutations"]:
        reference = row["reference"]
        lines.append(
            f"| {row['name']} | {reference['float_quotient']!r} | {reference['exact_ratio']} | "
            f"{row['x221']['n_blocks']} | {row['x221']['stationary']} | "
            f"{reference['n_blocks']} | {row['x226']['stationary']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X221 stationary | X226 stationary | Exact-ratio match |",
            "|---|---|---|---|",
        ]
    )
    for row in result["legal_controls"]:
        match = row["x226"]["input_ratio_validation"]["target_blocks_match"]
        lines.append(
            f"| {row['name']} | {row['x221']['stationary']} | "
            f"{row['x226']['stationary']} | {match} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked finding",
            "",
            "### F1 — HIGH: quotient rounding defeats the exact-block claim",
            "",
            "X221 computes `steps_per_ftt = flow_through_time / dt` in floating point and "
            "only then applies `Fraction.from_float`. The four predeclared input pairs "
            "demonstrate that this can change an exact ratio above 10 into 10.0, allowing "
            "an eighth block that does not exist in the input semantics.",
            "",
            "- Affected scope: stationarity evidence and SP1 error-budget eligibility.",
            "- Remediation: derive the rational ratio directly from both validated inputs; "
            "keep the existing scale normalization and statistical tests unchanged.",
            "- Reproduction: run `python3 tools/suboff_accuracy/x226_x221_input_ratio_audit.py --check`.",
            "",
            "## Limits and disposition",
            "",
            f"- Disposition: `{result['disposition']}`.",
            "- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.",
            "- `<3%` versus experiment is not evaluated.",
            "- The X226 companion gate is a new-file proposal pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_pair(json_path: Path, markdown_path: Path, result: dict[str, Any]) -> None:
    json_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    markdown_text = _render_markdown(result)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_tmp: Path | None = None
    markdown_tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=json_path.parent, delete=False
        ) as handle:
            json_tmp = Path(handle.name)
            handle.write(json_text)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=markdown_path.parent, delete=False
        ) as handle:
            markdown_tmp = Path(handle.name)
            handle.write(markdown_text)
        os.replace(json_tmp, json_path)
        json_tmp = None
        os.replace(markdown_tmp, markdown_path)
        markdown_tmp = None
    finally:
        for temporary in (json_tmp, markdown_tmp):
            if temporary is not None and temporary.exists():
                temporary.unlink()


def validate_files(json_path: Path, markdown_path: Path) -> dict[str, Any]:
    actual = load_json_strict(json_path.read_text(encoding="utf-8"))
    expected = run_audit()
    if not _strict_equal(actual, expected):
        raise ValueError("JSON evidence does not match a fresh X226 audit")
    if markdown_path.read_text(encoding="utf-8") != _render_markdown(expected):
        raise ValueError("Markdown evidence does not match the X226 audit")
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and validate committed evidence")
    args = parser.parse_args(argv)
    if args.write:
        result = run_audit()
        _write_pair(OUT_JSON, OUT_MD, result)
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    result = validate_files(OUT_JSON, OUT_MD)
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
