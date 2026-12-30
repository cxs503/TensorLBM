"""X221: residual scale and exact-boundary audit of the X217 stationarity gate.

This module performs deterministic local array audits only.  It does not run a
fluid solver and does not make a physical resistance-accuracy claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tools.suboff_accuracy import x217_x210_fractional_ftt_audit as x217
from tools.suboff_accuracy import x59_stationarity_gate as x59

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_JSON = REPO_ROOT / "docs" / "suboff_accuracy" / "X221_x217_fractional_scale_boundary_audit.json"
OUT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X221_x217_fractional_scale_boundary_audit.md"
PREREG = REPO_ROOT / "docs" / "suboff_accuracy" / "X221_prereg.json"
TARGET_COMMIT = "9f405e77bcdb80ddd7de3c397cd8549ca79504a3"
PREREG_CREATED_AT = "2026-12-30T17:44:10.209356+00:00"
BASE_CT = 0.003142

TARGET_SOURCE_SHA256 = {
    "tools/suboff_accuracy/x217_x210_fractional_ftt_audit.py": "c45564e8d1485e1d401904f6f9013603abea78acc78d2baffca9fcb992a86838",
    "tools/suboff_accuracy/x217_test_x210_fractional_ftt_audit.py": "e1f07bbb96ff8f6e9866221381d7b01bc437367807bd264d0c103ccc9bf3e949",
    "tools/suboff_accuracy/x210_stationarity_input_audit.py": "3b19edf656c388386b1f2181736bd10445300884989f13389d24c0d62934b061",
    "tools/suboff_accuracy/x201_x06_stationarity_fix.py": "4832ff36de4d3ce351b32b42d6fbf02d92a57da6bfbb7c1ff45c7096beba6983",
    "tools/suboff_accuracy/x59_stationarity_gate.py": "e207e9d220cbeb4f2aa8a118f3e90d53eb8100f622e6887e723df40f8aaa027b",
}

PATTERNS: dict[str, tuple[float, ...]] = {
    "symmetric_12": (1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2),
    "symmetric_8": (1.4, 0.8, 0.8, 1.4, 1.3, 0.9, 0.9, 1.3),
    "symmetric_16": (
        1.4, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.4,
        1.4, 1.2, 1.0, 0.8, 0.8, 1.0, 1.2, 1.4,
    ),
}
SCALES = (1.0e-18, 1.0e-20, 1.0e-22, 1.0e-25)
BOUNDARY_DELTAS = (1.0e-14, 5.0e-14, 1.0e-13, 1.2e-13)


class StrictJSONError(ValueError):
    """Raised when JSON is ambiguous or numerically lossy."""


def _reject_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant is not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise StrictJSONError(f"non-finite JSON number is not allowed: {token}")
    if value == 0.0:
        mantissa = token.lower().split("e", 1)[0]
        if any(character in "123456789" for character in mantissa):
            raise StrictJSONError(f"nonzero JSON number underflowed to zero: {token}")
        if token.startswith("-"):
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
        return math.isfinite(actual) and actual == expected
    return actual == expected


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    paths = (
        "tools/suboff_accuracy/x221_x217_fractional_scale_boundary_audit.py",
        "tools/suboff_accuracy/x221_test_x217_fractional_scale_boundary_audit.py",
        "docs/suboff_accuracy/X221_prereg.json",
        *TARGET_SOURCE_SHA256,
    )
    return {relative: _sha256_file(relative) for relative in paths}


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SOURCE_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def exact_ftt_blocks_fraction(
    n_samples: int, ftt_steps: float
) -> tuple[int, list[list[int]]]:
    """Count complete blocks with exact binary-float rational arithmetic."""

    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer")
    if isinstance(ftt_steps, bool) or not isinstance(ftt_steps, (int, float)):
        raise ValueError("ftt_steps must be a real number, not bool")
    ftt = float(ftt_steps)
    if not math.isfinite(ftt) or ftt < 1.0:
        raise ValueError("ftt_steps must be finite and at least one lattice step")
    exact_ftt = Fraction.from_float(ftt)
    n_blocks = int(Fraction(n_samples, 1) // exact_ftt)
    bounds: list[list[int]] = []
    for index in range(n_blocks):
        start = math.ceil(Fraction(index, 1) * exact_ftt)
        end = math.ceil(Fraction(index + 1, 1) * exact_ftt)
        if start < 0 or end <= start or end > n_samples:
            raise ArithmeticError("invalid exact discrete FTT block boundary")
        bounds.append([start, end])
    return n_blocks, bounds


def check_stationarity_fractional_strict_x221(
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
    """Normalize scale and require exact untruncated FTT block boundaries."""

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
    # X217 remains the input-contract authority.  The original call is retained
    # so malformed metadata, masks, dtypes, signs, and non-finite values fail in
    # the same way before any normalization is attempted.
    target_result = x217.check_stationarity_fractional_strict(ct_series, **kwargs)
    values = np.asarray(ct_series, dtype=np.float64)
    scale = float(np.max(values))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("normalization scale must be finite and positive")
    normalized = values / scale
    normalized_result = x217.check_stationarity_fractional_strict(normalized, **kwargs)

    steps_per_ftt = float(flow_through_time) / float(dt)
    n_sample = total_steps - warmup_steps
    exact_n_blocks, exact_bounds = exact_ftt_blocks_fraction(n_sample, steps_per_ftt)
    target_blocks_match = (
        target_result["n_blocks"] == exact_n_blocks
        and target_result["block_bounds"] == exact_bounds
    )
    normalized_blocks_match = (
        normalized_result["n_blocks"] == exact_n_blocks
        and normalized_result["block_bounds"] == exact_bounds
    )

    result = dict(normalized_result)
    if not target_blocks_match or not normalized_blocks_match:
        result.update(
            {
                "stationary": False,
                "n_blocks": exact_n_blocks,
                "block_bounds": exact_bounds,
                "ci95_pct": None,
                "note": "Exact rational FTT block validation failed; stationarity rejected",
            }
        )
    result["scale_normalization"] = {
        "input_max": scale,
        "normalized_max": float(np.max(normalized)),
        "method": "divide_by_positive_max",
    }
    result["exact_ftt_validation"] = {
        "n_blocks": exact_n_blocks,
        "block_bounds": exact_bounds,
        "target_blocks_match": target_blocks_match,
        "normalized_blocks_match": normalized_blocks_match,
        "method": "Fraction.from_float_untruncated_boundaries",
    }
    return result


def _series_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _kwargs(values: np.ndarray, warmup: int, ftt: float, dt: float = 1.0) -> dict[str, Any]:
    return {
        "total_steps": int(len(values)),
        "warmup_steps": int(warmup),
        "flow_through_time": float(ftt),
        "dt": float(dt),
    }


def _scale_case(pattern_name: str, scale: float) -> dict[str, Any]:
    factors = PATTERNS[pattern_name]
    ftt = 9.5 if len(factors) == 8 else 7.5
    n_samples = int(len(factors) * ftt)
    warmup = math.ceil(2.0 * ftt)
    n_blocks, bounds = exact_ftt_blocks_fraction(n_samples, ftt)
    if n_blocks != len(factors):
        raise AssertionError("predeclared pattern does not match exact block count")
    post = np.empty(n_samples, dtype=np.float64)
    for factor, (start, end) in zip(factors, bounds):
        post[start:end] = scale * factor
    values = np.concatenate([np.full(warmup, scale, dtype=np.float64), post])
    return {
        "name": f"{pattern_name}_scale_{scale:.0e}",
        "kind": "scale",
        "pattern": pattern_name,
        "scale": scale,
        "values": values,
        "kwargs": _kwargs(values, warmup, ftt),
    }


def _boundary_case(delta: float) -> dict[str, Any]:
    ftt = 10.0 + delta
    warmup = math.ceil(2.0 * ftt)
    values = np.full(warmup + 80, BASE_CT, dtype=np.float64)
    return {
        "name": f"near_integer_ftt_delta_{delta:.0e}",
        "kind": "boundary",
        "delta": delta,
        "values": values,
        "kwargs": _kwargs(values, warmup, ftt),
    }


def build_mutations() -> list[dict[str, Any]]:
    rows = [_scale_case(name, scale) for name in PATTERNS for scale in SCALES]
    rows.extend(_boundary_case(delta) for delta in BOUNDARY_DELTAS)
    return rows


def _constant_case(name: str, n_blocks: int, ftt: float, scale: float = 1.0) -> dict[str, Any]:
    n_samples = int(n_blocks * ftt)
    warmup = math.ceil(2.0 * ftt)
    values = np.full(warmup + n_samples, BASE_CT * scale, dtype=np.float64)
    return {
        "name": name,
        "values": values,
        "kwargs": _kwargs(values, warmup, ftt),
        "expected_stationary": True,
    }


def build_legal_controls() -> list[dict[str, Any]]:
    controls = [
        _constant_case("canonical_integer_constant", 8, 10.0),
        _constant_case("canonical_fractional_constant", 12, 7.5),
        _constant_case("low_scale_constant", 8, 10.0, 1.0e-25),
    ]
    float32 = _constant_case("float32_fractional_constant", 12, 7.5)
    float32["values"] = float32["values"].astype(np.float32)
    controls.append(float32)

    base = _constant_case("noncontiguous_fractional_constant", 12, 7.5)
    interleaved = np.empty(2 * len(base["values"]), dtype=np.float64)
    interleaved[0::2] = base["values"]
    interleaved[1::2] = BASE_CT
    noncontiguous = dict(base)
    noncontiguous["name"] = "noncontiguous_fractional_constant"
    noncontiguous["values"] = interleaved[0::2]
    controls.append(noncontiguous)

    stricter = _constant_case("stricter_min_blocks", 12, 7.5)
    stricter["kwargs"]["min_blocks"] = 9
    controls.append(stricter)
    return controls


def build_normal_scale_negatives() -> list[dict[str, Any]]:
    return [_scale_case(name, 1.0) for name in PATTERNS]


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
            raise ValueError("non-finite float cannot enter X221 evidence")
        return 0.0 if value == 0.0 else value
    return value


def _outcome(function: Callable[..., dict[str, Any]], values: np.ndarray, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        with np.errstate(all="ignore"):
            result = function(values, **kwargs)
    except Exception as exc:  # evidence records the exact public failure class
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
        "scale_normalization": result.get("scale_normalization"),
        "exact_ftt_validation": result.get("exact_ftt_validation"),
    }


def _reference_outcome(case: dict[str, Any]) -> dict[str, Any]:
    kwargs = case["kwargs"]
    steps_per_ftt = kwargs["flow_through_time"] / kwargs["dt"]
    n_sample = kwargs["total_steps"] - kwargs["warmup_steps"]
    n_blocks, bounds = exact_ftt_blocks_fraction(n_sample, steps_per_ftt)
    if case["kind"] == "boundary":
        return {
            "status": "returned",
            "stationary": False,
            "n_blocks": n_blocks,
            "block_bounds": bounds,
            "method": "exact_fraction_untruncated_ftt",
            "reason": "fewer than eight complete FTT blocks",
        }
    reference = x59.assess_stationarity(
        case["values"],
        total_steps=kwargs["total_steps"],
        warmup_steps=kwargs["warmup_steps"],
        flow_through_steps=steps_per_ftt,
    )
    return {
        "status": "returned",
        "stationary": bool(reference["stationary"]),
        "n_blocks": int(reference["n_complete_ftt_blocks"]),
        "block_bounds": reference["ftt_block_bounds"],
        "method": "x59_scale_safe_reference",
        "reason": "X59 uses a 1e-30 scale floor rather than X217's 1e-15 floor",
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
                "kind": case["kind"],
                "scale": case.get("scale"),
                "delta": case.get("delta"),
                "series_sha256_le_f64": _series_hash(values),
                "kwargs": kwargs,
                "x217": _outcome(x217.check_stationarity_fractional_strict, values, kwargs),
                "reference": _reference_outcome(case),
                "x221": _outcome(check_stationarity_fractional_strict_x221, values, kwargs),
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
                "expected_stationary": case["expected_stationary"],
                "x217": _outcome(x217.check_stationarity_fractional_strict, values, kwargs),
                "x221": _outcome(check_stationarity_fractional_strict_x221, values, kwargs),
            }
        )

    negative_rows: list[dict[str, Any]] = []
    for case in build_normal_scale_negatives():
        values = case["values"]
        kwargs = case["kwargs"]
        negative_rows.append(
            {
                "name": case["name"],
                "series_sha256_le_f64": _series_hash(values),
                "kwargs": kwargs,
                "x217": _outcome(x217.check_stationarity_fractional_strict, values, kwargs),
                "x221": _outcome(check_stationarity_fractional_strict_x221, values, kwargs),
            }
        )

    scale_rows = [row for row in mutation_rows if row["kind"] == "scale"]
    boundary_rows = [row for row in mutation_rows if row["kind"] == "boundary"]
    summary = {
        "n_mutations": len(mutation_rows),
        "n_scale_mutations": len(scale_rows),
        "x217_scale_false_accepts": sum(
            row["x217"]["status"] == "returned" and row["x217"]["stationary"]
            for row in scale_rows
        ),
        "reference_scale_rejections": sum(
            row["reference"]["status"] == "returned" and not row["reference"]["stationary"]
            for row in scale_rows
        ),
        "n_boundary_mutations": len(boundary_rows),
        "x217_boundary_false_accepts": sum(
            row["x217"]["status"] == "returned" and row["x217"]["stationary"]
            for row in boundary_rows
        ),
        "exact_boundary_seven_block_counts": sum(
            row["reference"]["n_blocks"] == 7 for row in boundary_rows
        ),
        "reference_rejections": sum(
            row["reference"]["status"] == "returned" and not row["reference"]["stationary"]
            for row in mutation_rows
        ),
        "x221_rejections": sum(
            row["x221"]["status"] == "returned" and not row["x221"]["stationary"]
            for row in mutation_rows
        ),
        "n_legal_controls": len(legal_rows),
        "x221_legal_control_accepts": sum(
            row["x221"]["status"] == "returned" and row["x221"]["stationary"]
            for row in legal_rows
        ),
        "n_normal_scale_negatives": len(negative_rows),
        "x221_normal_scale_negative_rejections": sum(
            row["x221"]["status"] == "returned" and not row["x221"]["stationary"]
            for row in negative_rows
        ),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return _jsonable(
        {
            "schema_version": 1,
            "lane": "X221",
            "target": "X217 fractional-FTT stationarity gate",
            "target_commit": TARGET_COMMIT,
            "prereg_created_at": PREREG_CREATED_AT,
            "target_source_sha256": TARGET_SOURCE_SHA256,
            "source_sha256": _source_manifest(),
            "target_hashes_ok": {
                path: _sha256_file(path) == expected
                for path, expected in TARGET_SOURCE_SHA256.items()
            },
            "summary": summary,
            "mutations": mutation_rows,
            "legal_controls": legal_rows,
            "normal_scale_negatives": negative_rows,
            "findings": [
                {
                    "id": "F1",
                    "severity": "HIGH",
                    "title": "X217 absolute 1e-15 guards falsely accept low-scale non-stationary histories",
                    "evidence": (
                        f"{summary['x217_scale_false_accepts']}/{summary['n_scale_mutations']} "
                        "predeclared fractional-FTT waveforms were accepted by X217 while the "
                        "scale-safe X59 reference rejected all of them."
                    ),
                    "affected_scope": "Any positive C_T history below the absolute guard scale can enter SP1 without a valid relative CI95 test.",
                    "remediation": "Normalize by the positive maximum before evaluating relative stationarity metrics.",
                },
                {
                    "id": "F2",
                    "severity": "MEDIUM",
                    "title": "X217 boundary epsilon counts an incomplete eighth FTT block",
                    "evidence": (
                        f"{summary['x217_boundary_false_accepts']}/{summary['n_boundary_mutations']} "
                        "near-integer cases were accepted with eight blocks although exact rational "
                        "arithmetic found only seven complete untruncated FTT blocks."
                    ),
                    "affected_scope": "A force history can satisfy the eight-block precondition without containing eight complete flow-through times.",
                    "remediation": "Use exact rational untruncated boundaries or fail closed on any block-count/boundary mismatch.",
                },
                {
                    "id": "F3",
                    "severity": "INFO",
                    "title": "The X221 companion gate rejects all mutations and preserves legal controls",
                    "evidence": (
                        f"X221 rejected {summary['x221_rejections']}/{summary['n_mutations']} "
                        f"mutations and accepted {summary['x221_legal_control_accepts']}/"
                        f"{summary['n_legal_controls']} legal controls."
                    ),
                    "affected_scope": "New-file repair proposal only; no existing production file was modified.",
                    "remediation": "Keep the companion gate pending independent review and integration.",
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
                "X59 is an in-repository scale reference, not an external standard.",
                "The boundary reference uses exact rational arithmetic on the supplied binary float.",
                "The X221 repair is a new-file proposal pending independent review.",
            ],
            "overstated_claims": [
                "This audit establishes numerical stationarity-gate defects, not physical resistance accuracy.",
                "No engineering-acceptance or experimental-accuracy claim is made.",
            ],
            "disposition": "REQUEST_CHANGES_TO_X217_SCALE_AND_BOUNDARY_GUARDS_BEFORE_REUSE",
        }
    )


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X221 — residual scale and boundary audit of X217",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same worker family; X59 is an in-repository scale reference.",
        "",
        "## Result",
        "",
        f"X217 falsely accepted **{summary['x217_scale_false_accepts']}/{summary['n_scale_mutations']}** "
        "low-scale non-stationary fractional-FTT histories and "
        f"**{summary['x217_boundary_false_accepts']}/{summary['n_boundary_mutations']}** "
        "near-integer histories with only seven complete FTT blocks.",
        "",
        f"The independent reference rejected **{summary['reference_rejections']}/{summary['n_mutations']}** "
        f"mutations. X221 rejected **{summary['x221_rejections']}/{summary['n_mutations']}** and accepted "
        f"**{summary['x221_legal_control_accepts']}/{summary['n_legal_controls']}** legal controls.",
        "",
        "## Method",
        "",
        "The scale arm holds fractional FTT at 7.5 or 9.5 steps and constructs 8/12/16 complete blocks with zero half-window drift, zero trend, and high block-mean variance. Only the positive scale changes. The boundary arm holds 80 post-warmup samples and sets FTT to 10 plus 1e-14, 5e-14, 1e-13, or 1.2e-13 steps. Exact block counts use `Fraction.from_float`; no epsilon is applied.",
        "",
        "## Findings",
        "",
    ]
    for finding in result["findings"]:
        lines.extend(
            [
                f"### {finding['id']} — {finding['severity']}: {finding['title']}",
                "",
                finding["evidence"],
                "",
                f"- Affected scope: {finding['affected_scope']}",
                f"- Remediation: {finding['remediation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Limits and disposition",
            "",
            f"- Disposition: `{result['disposition']}`",
            "- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.",
            "- `<3%` versus experiment is not evaluated.",
            "- The X221 companion gate is a new-file proposal pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_files(json_path: Path, markdown_path: Path) -> dict[str, Any]:
    result = run_audit()
    loaded = load_json_strict(json_path.read_text(encoding="utf-8"))
    if not _strict_equal(loaded, result):
        raise ValueError("JSON evidence does not match a fresh X221 audit")
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown != _render_markdown(result):
        raise ValueError("Markdown evidence does not match a fresh X221 rendering")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write JSON and Markdown evidence")
    mode.add_argument("--check", action="store_true", help="verify committed evidence without writing")
    args = parser.parse_args(argv)
    if args.write:
        result = run_audit()
        OUT_JSON.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        OUT_MD.write_text(_render_markdown(result), encoding="utf-8")
        print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
        return 0
    try:
        result = validate_files(OUT_JSON, OUT_MD)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
