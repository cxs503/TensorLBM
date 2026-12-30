#!/usr/bin/env python3
"""X233: full-window trend audit of the X226 stationarity gate.

X226 correctly repairs exact flow-through block counting, but it inherits the
X217 trend normalization: the slope is fitted on the second half of the
post-warm-up window and multiplied by that half-window length.  The frozen
protocol requires the fitted slope to be multiplied by the full sampling
window length.  This module reproduces the residual false accepts and supplies
a fail-closed companion gate.  It performs no solver step and no remote work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import tempfile
from typing import Any, Callable

import numpy as np

from tools.suboff_accuracy import x226_x221_input_ratio_audit as x226

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "docs/suboff_accuracy/X233_x226_full_window_trend_audit.json"
OUT_MD = REPO / "docs/suboff_accuracy/X233_x226_full_window_trend_audit.md"
PREREG = REPO / "docs/suboff_accuracy/X233_prereg.json"
TARGET_COMMIT = "0726065b7534e91d64a4ca820112fec308e98cb8"
PREREG_CREATED_AT = "2026-12-30T18:51:04.013066+00:00"
BASE_CT = 0.003142
TREND_LIMIT_PCT = 1.0

TARGET_SOURCE_SHA256 = {
    "tools/suboff_accuracy/x226_x221_input_ratio_audit.py": "63be7df60da06a1877a5797913711261b05da25f837f3bfafe80a8a4420912d7",
    "tools/suboff_accuracy/x226_test_x221_input_ratio_audit.py": "eb30c77b64fd2603dd6f3426511c5c6b0fdc2f6b2a013c7bbdae13517f662aa9",
    "tools/suboff_accuracy/x221_x217_fractional_scale_boundary_audit.py": "34c04d9037c95bb1895386c873dc3f7660021ca3c98980ba8d47ea39adf65e7e",
    "tools/suboff_accuracy/x217_x210_fractional_ftt_audit.py": "c45564e8d1485e1d401904f6f9013603abea78acc78d2baffca9fcb992a86838",
}

MUTATION_SPECS = (
    (16, 2.0, 8, (0.00105, 0.00110, 0.00115, 0.00120)),
    (24, 3.0, 12, (0.00070, 0.00075, 0.00080, 0.000825)),
    (32, 4.0, 16, (0.000525, 0.0005625, 0.000600, 0.00061875)),
)

LEGAL_SPECS = (
    ("constant_16", 16, 2.0, 8, 0.0, 1.0, np.float64),
    ("constant_24", 24, 3.0, 12, 0.0, 1.0, np.float64),
    ("constant_32", 32, 4.0, 16, 0.0, 1.0, np.float64),
    ("positive_ramp_16", 16, 2.0, 8, 0.00050, 1.0, np.float64),
    ("positive_ramp_24", 24, 3.0, 12, 0.00030, 1.0, np.float64),
    ("positive_ramp_32", 32, 4.0, 16, 0.00025, 1.0, np.float64),
    ("low_scale_constant_16", 16, 2.0, 8, 0.0, 1.0e-25, np.float64),
    ("low_scale_ramp_16", 16, 2.0, 8, 0.00050, 1.0e-25, np.float64),
    ("float32_ramp_16", 16, 2.0, 8, 0.00050, 1.0, np.float32),
    ("full_trend_near_boundary_16", 16, 2.0, 8, 0.0006249, 1.0, np.float64),
)


def _sha256_file(relative_path: str) -> str:
    return hashlib.sha256((REPO / relative_path).read_bytes()).hexdigest()


def _source_manifest() -> dict[str, str]:
    paths = (
        "tools/suboff_accuracy/x233_x226_full_window_trend_audit.py",
        "tools/suboff_accuracy/x233_test_x226_full_window_trend_audit.py",
        "docs/suboff_accuracy/X233_prereg.json",
        *TARGET_SOURCE_SHA256,
    )
    return {relative: _sha256_file(relative) for relative in paths}


def verify_target_sources() -> None:
    for relative_path, expected in TARGET_SOURCE_SHA256.items():
        actual = _sha256_file(relative_path)
        if actual != expected:
            raise ValueError(f"target source hash mismatch: {relative_path}")


def _series_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def _ramp_case(
    name: str,
    n_samples: int,
    flow_through_time: float,
    warmup_steps: int,
    amplitude: float,
    scale: float = 1.0,
    dtype: type[np.floating[Any]] = np.float64,
) -> dict[str, Any]:
    half = n_samples // 2
    base = BASE_CT * scale
    ramp = base * (1.0 + amplitude * (np.arange(half) - (half - 1) / 2.0))
    post = np.concatenate((np.full(half, base, dtype=np.float64), ramp))
    values = np.concatenate(
        (np.full(warmup_steps, base, dtype=np.float64), post)
    ).astype(dtype)
    return {
        "name": name,
        "values": values,
        "kwargs": {
            "total_steps": int(len(values)),
            "warmup_steps": int(warmup_steps),
            "flow_through_time": float(flow_through_time),
            "dt": 1.0,
        },
        "amplitude": float(amplitude),
        "scale": float(scale),
        "dtype": np.dtype(dtype).name,
    }


def build_mutations() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n_samples, ftt, warmup, amplitudes in MUTATION_SPECS:
        for index, amplitude in enumerate(amplitudes, start=1):
            rows.append(
                _ramp_case(
                    f"full_window_trend_n{n_samples}_a{index}",
                    n_samples,
                    ftt,
                    warmup,
                    amplitude,
                )
            )
    return rows


def build_legal_controls() -> list[dict[str, Any]]:
    return [_ramp_case(*spec) for spec in LEGAL_SPECS]


def full_window_trend_metrics(
    ct_series: Any, warmup_steps: int, trend_threshold_pct: float = TREND_LIMIT_PCT
) -> dict[str, Any]:
    """Independently recompute the protocol trend from the full sample window."""

    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int):
        raise ValueError("warmup_steps must be an integer, not bool")
    values = np.asarray(ct_series)
    if values.ndim != 1 or values.dtype.kind != "f":
        raise ValueError("ct_series must be a one-dimensional floating array")
    if warmup_steps < 0 or warmup_steps >= len(values):
        raise ValueError("warmup_steps must select a non-empty post-warm-up window")
    post = np.asarray(values[warmup_steps:], dtype=np.float64)
    if not np.all(np.isfinite(post)) or not np.all(post > 0.0):
        raise ValueError("post-warm-up C_T values must be finite and positive")
    n = len(post)
    half = n // 2
    fitted = post[half:]
    if n < 4 or len(fitted) < 2:
        return {
            "trend_pct_full_window": None,
            "trend_pct_half_window_reference": None,
            "trend_slope": None,
            "trend_window_steps": n,
            "trend_fit_steps": len(fitted),
            "trend_threshold_pct": float(trend_threshold_pct),
            "trend_ok": False,
            "method": "second_half_slope_times_full_post_warmup_window",
        }
    x_mean = (len(fitted) - 1) / 2.0
    denominator = math.fsum((index - x_mean) ** 2 for index in range(len(fitted)))
    if denominator <= 0.0:
        raise ArithmeticError("degenerate trend fit")
    fitted_mean = math.fsum(float(value) for value in fitted) / len(fitted)
    slope = math.fsum(
        (index - x_mean) * (float(value) - fitted_mean)
        for index, value in enumerate(fitted)
    ) / denominator
    full_mean = math.fsum(float(value) for value in post) / n
    full_scale = abs(full_mean) if abs(full_mean) > 1.0e-30 else 1.0e-30
    half_scale = abs(fitted_mean) if abs(fitted_mean) > 1.0e-30 else 1.0e-30
    full_trend = abs(slope) * n / full_scale * 100.0
    half_trend = abs(slope) * len(fitted) / half_scale * 100.0
    return {
        "trend_pct_full_window": float(full_trend),
        "trend_pct_half_window_reference": float(half_trend),
        "trend_slope": float(slope),
        "trend_window_steps": n,
        "trend_fit_steps": len(fitted),
        "trend_threshold_pct": float(trend_threshold_pct),
        "trend_ok": bool(full_trend <= float(trend_threshold_pct)),
        "method": "second_half_slope_times_full_post_warmup_window",
    }


def check_stationarity_full_window_strict_x233(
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
    """Keep X226 checks and additionally enforce the full-window trend item."""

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
    target = x226.check_stationarity_input_ratio_strict_x226(ct_series, **kwargs)
    trend = full_window_trend_metrics(ct_series, warmup_steps, trend_threshold_pct)
    result = dict(target)
    result["x226_stationary"] = bool(target["stationary"])
    result["stationary"] = bool(target["stationary"] and trend["trend_ok"])
    result["protocol_contract"] = "suboff-stationarity/frozen-v1+x233-full-window-trend"
    result["trend_pct"] = trend["trend_pct_full_window"]
    result["trend_pct_x226_half_window"] = trend["trend_pct_half_window_reference"]
    result["trend_validation"] = trend
    if target["stationary"] and not trend["trend_ok"]:
        result["note"] = (
            str(result.get("note", ""))
            + f"; Full-window trend {trend['trend_pct_full_window']:.4f}% "
            + f"> {float(trend_threshold_pct):g}%"
        ).strip("; ")
    return result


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
        "trend_validation": result.get("trend_validation"),
        "trend_pct": result.get("trend_pct"),
        "trend_pct_x226_half_window": result.get("trend_pct_x226_half_window"),
        "x226_stationary": result.get("x226_stationary"),
    }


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
            raise ValueError("non-finite float cannot enter X233 evidence")
        return 0.0 if value == 0.0 else value
    return value


def run_audit() -> dict[str, Any]:
    verify_target_sources()
    mutation_rows: list[dict[str, Any]] = []
    for case in build_mutations():
        values = case["values"]
        kwargs = case["kwargs"]
        reference = full_window_trend_metrics(
            values, kwargs["warmup_steps"], TREND_LIMIT_PCT
        )
        target = _outcome(
            x226.check_stationarity_input_ratio_strict_x226, values, kwargs
        )
        strict = _outcome(check_stationarity_full_window_strict_x233, values, kwargs)
        mutation_rows.append(
            _jsonable(
                {
                    "name": case["name"],
                    "series_sha256_le_f64": _series_hash(values),
                    "kwargs": kwargs,
                    "amplitude": case["amplitude"],
                    "scale": case["scale"],
                    "dtype": case["dtype"],
                    "reference": reference,
                    "x226": target,
                    "x233": strict,
                    "x226_false_accept": bool(
                        target["status"] == "returned"
                        and target["stationary"]
                        and reference["trend_pct_full_window"] > TREND_LIMIT_PCT
                    ),
                    "x233_rejected": bool(
                        strict["status"] == "returned" and not strict["stationary"]
                    ),
                }
            )
        )

    legal_rows: list[dict[str, Any]] = []
    for case in build_legal_controls():
        values = case["values"]
        kwargs = case["kwargs"]
        reference = full_window_trend_metrics(
            values, kwargs["warmup_steps"], TREND_LIMIT_PCT
        )
        target = _outcome(
            x226.check_stationarity_input_ratio_strict_x226, values, kwargs
        )
        strict = _outcome(check_stationarity_full_window_strict_x233, values, kwargs)
        legal_rows.append(
            _jsonable(
                {
                    "name": case["name"],
                    "series_sha256_le_f64": _series_hash(values),
                    "kwargs": kwargs,
                    "amplitude": case["amplitude"],
                    "scale": case["scale"],
                    "dtype": case["dtype"],
                    "reference": reference,
                    "x226": target,
                    "x233": strict,
                    "x233_accepted": bool(
                        strict["status"] == "returned" and strict["stationary"]
                    ),
                }
            )
        )

    prior_mutation_rows: list[dict[str, Any]] = []
    for case in x226.build_mutations():
        values = case["values"]
        kwargs = case["kwargs"]
        target = _outcome(
            x226.check_stationarity_input_ratio_strict_x226, values, kwargs
        )
        strict = _outcome(check_stationarity_full_window_strict_x233, values, kwargs)
        prior_mutation_rows.append(
            _jsonable(
                {
                    "name": case["name"],
                    "series_sha256_le_f64": _series_hash(values),
                    "kwargs": kwargs,
                    "x226": target,
                    "x233": strict,
                    "x233_rejected": bool(
                        strict["status"] == "returned" and not strict["stationary"]
                    ),
                }
            )
        )

    prior_legal_rows: list[dict[str, Any]] = []
    for case in x226.build_legal_controls():
        values = case["values"]
        kwargs = case["kwargs"]
        target = _outcome(
            x226.check_stationarity_input_ratio_strict_x226, values, kwargs
        )
        strict = _outcome(check_stationarity_full_window_strict_x233, values, kwargs)
        prior_legal_rows.append(
            _jsonable(
                {
                    "name": case["name"],
                    "series_sha256_le_f64": _series_hash(values),
                    "kwargs": kwargs,
                    "x226": target,
                    "x233": strict,
                    "x233_accepted": bool(
                        strict["status"] == "returned" and strict["stationary"]
                    ),
                }
            )
        )

    summary = {
        "n_mutations": len(mutation_rows),
        "x226_false_accepts": sum(row["x226_false_accept"] for row in mutation_rows),
        "full_window_trend_above_limit": sum(
            row["reference"]["trend_pct_full_window"] > TREND_LIMIT_PCT
            for row in mutation_rows
        ),
        "x233_rejections": sum(row["x233_rejected"] for row in mutation_rows),
        "n_legal_controls": len(legal_rows),
        "x233_legal_control_accepts": sum(row["x233_accepted"] for row in legal_rows),
        "prior_x226_mutations": len(prior_mutation_rows),
        "prior_x226_mutations_rejected": sum(
            row["x233_rejected"] for row in prior_mutation_rows
        ),
        "prior_x226_legal_controls": len(prior_legal_rows),
        "prior_x226_legal_control_accepts": sum(
            row["x233_accepted"] for row in prior_legal_rows
        ),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return _jsonable(
        {
            "lane": "X233",
            "target_commit": TARGET_COMMIT,
            "prereg_created_at": PREREG_CREATED_AT,
            "scope": "deterministic local stationarity-contract audit",
            "target_source_sha256": TARGET_SOURCE_SHA256,
            "source_sha256": _source_manifest(),
            "target_hashes_ok": {
                path: _sha256_file(path) == expected
                for path, expected in TARGET_SOURCE_SHA256.items()
            },
            "summary": summary,
            "mutations": mutation_rows,
            "legal_controls": legal_rows,
            "prior_x226_mutations": prior_mutation_rows,
            "prior_x226_legal_controls": prior_legal_rows,
            "findings": [
                {
                    "id": "X233-F1",
                    "severity": "HIGH",
                    "title": "X226 normalizes the fitted trend by the half-window length",
                    "evidence": (
                        f"{summary['x226_false_accepts']}/{summary['n_mutations']} "
                        "predeclared symmetric-ramp histories have full-window trend above 1% "
                        "but are accepted by X226 because its half-window trend remains at or "
                        "below 1%."
                    ),
                    "affected_scope": (
                        "Any X226 stationarity evidence with a second-half drift can enter SP1 "
                        "without satisfying the frozen full-sampling-window trend item."
                    ),
                    "remediation": (
                        "Keep X226 input-ratio and scale checks, independently fit the second "
                        "half, and multiply the slope by the full post-warm-up sample count "
                        "before applying the 1% limit."
                    ),
                }
            ],
            "disposition": "REQUEST_CHANGES_TO_X226_TREND_WINDOW_BEFORE_REUSE",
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
        "# X233 — full-window trend audit of X226",
        "",
        f"- Reviewed target commit: `{result['target_commit']}`",
        f"- Preregistration: `{result['prereg_created_at']}`",
        "- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.",
        "- Independence limitation: same executor; independent review not run.",
        "",
        "## Result",
        "",
        f"X226 falsely accepted **{summary['x226_false_accepts']}/{summary['n_mutations']}** "
        "predeclared histories whose full-window trend exceeds 1%. X233 rejected "
        f"**{summary['x233_rejections']}/{summary['n_mutations']}**, accepted "
        f"**{summary['x233_legal_control_accepts']}/{summary['n_legal_controls']}** legal "
        f"controls, and preserved **{summary['prior_x226_mutations_rejected']}/"
        f"{summary['prior_x226_mutations']}** prior X226 mutation rejections.",
        "",
        "## Method",
        "",
        "Each mutation has a constant first half and a symmetric linear ramp in the second "
        "half of the post-warm-up window, so the two-half mean difference is zero. The "
        "predeclared amplitudes make the X226 half-window trend 0.84%–0.99% while the same "
        "fitted slope times the full sampling-window length is 1.68%–1.98%. X233 keeps the "
        "X226 exact-ratio, scale, split-half, block-count, and CI95 checks, then independently "
        "recomputes the trend with the full post-warm-up sample count.",
        "",
        "## Mutation results",
        "",
        "| Case | samples | FTT steps | X226 stationary | half trend % | full trend % | X233 stationary |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for row in result["mutations"]:
        reference = row["reference"]
        lines.append(
            f"| {row['name']} | {reference['trend_window_steps']} | "
            f"{row['kwargs']['flow_through_time']:g} | {row['x226']['stationary']} | "
            f"{reference['trend_pct_half_window_reference']:.4f} | "
            f"{reference['trend_pct_full_window']:.4f} | {row['x233']['stationary']} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | X226 stationary | full trend % | X233 stationary |",
            "|---|---|---:|---|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(
            f"| {row['name']} | {row['x226']['stationary']} | "
            f"{row['reference']['trend_pct_full_window']:.6f} | "
            f"{row['x233']['stationary']} |"
        )
    lines.extend(
        [
            "",
            "## Severity-ranked finding",
            "",
            "### X233-F1 — HIGH: half-window normalization defeats the protocol trend item",
            "",
            "X226 fits the slope on the second half of the post-warm-up window but multiplies "
            "it by the half-window length. The frozen protocol requires the full sampling "
            "window length. The twelve predeclared ramps therefore pass X226 while their "
            "full-window trend is almost twice the 1% limit.",
            "",
            "- Affected scope: stationarity evidence and SP1 error-budget eligibility.",
            "- Remediation: multiply the second-half fitted slope by the full post-warm-up "
            "sample count and fail closed when that value exceeds the frozen limit.",
            "- Reproduction: run `python3 tools/suboff_accuracy/x233_x226_full_window_trend_audit.py --check`.",
            "",
            "## Limits and disposition",
            "",
            f"- Disposition: `{result['disposition']}`.",
            "- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.",
            "- `<3%` versus experiment is not evaluated.",
            "- The X233 companion gate is a new-file proposal pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_pair(json_path: pathlib.Path, markdown_path: pathlib.Path, result: dict[str, Any]) -> None:
    json_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    markdown_text = _render_markdown(result)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_tmp: pathlib.Path | None = None
    markdown_tmp: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=json_path.parent, delete=False
        ) as handle:
            json_tmp = pathlib.Path(handle.name)
            handle.write(json_text)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=markdown_path.parent, delete=False
        ) as handle:
            markdown_tmp = pathlib.Path(handle.name)
            handle.write(markdown_text)
        os.replace(json_tmp, json_path)
        json_tmp = None
        os.replace(markdown_tmp, markdown_path)
        markdown_tmp = None
    finally:
        for temporary in (json_tmp, markdown_tmp):
            if temporary is not None and temporary.exists():
                temporary.unlink()


def validate_files(json_path: pathlib.Path, markdown_path: pathlib.Path) -> dict[str, Any]:
    actual = x226.load_json_strict(json_path.read_text(encoding="utf-8"))
    expected = run_audit()
    if not x226._strict_equal(actual, expected):
        raise ValueError("JSON evidence does not match a fresh X233 audit")
    if markdown_path.read_text(encoding="utf-8") != _render_markdown(expected):
        raise ValueError("Markdown evidence does not match the X233 audit")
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
