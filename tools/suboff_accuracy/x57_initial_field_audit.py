"""Independent adversarial audit of the X50 SUBOFF initial-field metrics.

The audit deliberately does not call the X50 metric implementation for its
numerical recomputation.  It parses the embedded force histories, uses
``math.fsum`` for scalar accumulation, and reconstructs every published X50
metric.  X50 is imported only for three explicitly labelled defect probes.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "suboff-initial-field-independent-audit/v1"
LANE = "X57"
DEFAULT_X50_JSON = Path("docs/suboff_accuracy/X50_initial_field.json")
DEFAULT_PREREG = Path("docs/suboff_accuracy/X57_prereg.json")
L1_WINDOWS = (20, 30, 40, 60)
L1_REFERENCES = ("pooled_tail", "per_arm_tail", "final_value", "linear_extrapolated")
PERIOD2_ESTIMATORS = ("projection", "second_difference", "detrended_parity")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _last_commit_for_path(repo_root: Path, relative_path: str) -> str:
    """Return the last commit that changed a source artifact, not this audit."""

    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", relative_path],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def parse_fx_text(text: str) -> list[tuple[float, float, float, float]]:
    """Parse dense, one-based, integer-step force history without NumPy."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[tuple[float, float, float, float]] = []
    for expected_step, line in enumerate(lines[1:], start=1):
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        row = tuple(float(value) for value in fields)
        if not all(math.isfinite(value) for value in row):
            raise ValueError("non-finite force history")
        if row[0] != expected_step:
            raise ValueError("force steps must be dense integers and start at one")
        rows.append(row)
    if len(rows) < 8:
        raise ValueError("at least eight force samples are required")
    return rows


def format_fx_text(rows: list[tuple[float, float, float, float]]) -> str:
    lines = ["# step fx fy fz"]
    lines.extend(" ".join(format(value, ".17g") for value in row) for row in rows)
    return "\n".join(lines) + "\n"


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(values) / len(values)


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if abs(denominator) <= 1e-15 else numerator / denominator


def _tail_count(n: int) -> int:
    return max(4, int(math.ceil(0.2 * n)))


def _linear_fit_reference(steps: list[int], values: list[float], target_step: float) -> float:
    x_mean = _mean([float(value) for value in steps])
    y_mean = _mean(values)
    denominator = math.fsum((float(step) - x_mean) ** 2 for step in steps)
    if denominator == 0.0:
        raise ValueError("linear reference requires distinct steps")
    slope = math.fsum(
        (float(step) - x_mean) * (value - y_mean) for step, value in zip(steps, values)
    ) / denominator
    return y_mean + slope * (target_step - x_mean)


def recompute_x50_metrics(
    uniform_rows: list[tuple[float, float, float, float]],
    rest_rows: list[tuple[float, float, float, float]],
    band_fraction: float,
) -> dict[str, Any]:
    """Recompute the X50 metric dictionary independently from raw rows."""

    if len(uniform_rows) != len(rest_rows):
        raise ValueError("history shape mismatch")
    n = len(uniform_rows)
    if n < 8:
        raise ValueError("at least eight samples are required")
    steps = [int(row[0]) for row in uniform_rows]
    if steps != list(range(1, n + 1)):
        raise ValueError("force steps must be dense integers and start at one")
    if [int(row[0]) for row in rest_rows] != steps:
        raise ValueError("force step columns differ")
    uniform = [row[1] for row in uniform_rows]
    rest = [row[1] for row in rest_rows]
    tail_n = _tail_count(n)
    common_tail = _mean(uniform[-tail_n:] + rest[-tail_n:])
    if abs(common_tail) <= 1e-15:
        raise ValueError("common tail mean is zero")
    early_n = min(40, n)

    def one_arm(values: list[float]) -> dict[str, Any]:
        early = values[:early_n]
        second = [
            early[index] - 0.5 * (early[index - 1] + early[index + 1])
            for index in range(1, len(early) - 1)
        ]
        alternating = math.fsum(
            ((-1.0) ** steps[index]) * early[index] for index in range(early_n)
        )
        hit = next(
            (
                index + 1
                for index, value in enumerate(values)
                if abs(value - common_tail) <= band_fraction * abs(common_tail)
            ),
            None,
        )
        return {
            "tail_mean": _mean(values[-tail_n:]),
            "last": values[-1],
            "startup_l1": _mean([abs(value - common_tail) for value in early]),
            "startup_l1_relative": _mean([abs(value - common_tail) for value in early])
            / abs(common_tail),
            "period2_alt_projection": abs(alternating / early_n),
            "period2_detrended_amplitude": 0.5 * _mean([abs(value) for value in second]),
            "first_inside_band_step": hit,
        }

    uniform_metrics = one_arm(uniform)
    rest_metrics = one_arm(rest)
    ratios = {
        "startup_l1_rest_over_uniform": _ratio(
            rest_metrics["startup_l1"], uniform_metrics["startup_l1"]
        ),
        "period2_alt_rest_over_uniform": _ratio(
            rest_metrics["period2_alt_projection"], uniform_metrics["period2_alt_projection"]
        ),
        "period2_detrended_rest_over_uniform": _ratio(
            rest_metrics["period2_detrended_amplitude"],
            uniform_metrics["period2_detrended_amplitude"],
        ),
    }
    uniform_hit = uniform_metrics["first_inside_band_step"]
    rest_hit = rest_metrics["first_inside_band_step"]
    first_entry_pass = (
        None if uniform_hit is None or rest_hit is None else rest_hit <= uniform_hit
    )
    checks = {
        "startup_l1_ratio_pass": (
            ratios["startup_l1_rest_over_uniform"] is not None
            and ratios["startup_l1_rest_over_uniform"] <= 0.5
        ),
        "period2_alt_ratio_pass": (
            ratios["period2_alt_rest_over_uniform"] is not None
            and ratios["period2_alt_rest_over_uniform"] <= 0.2
        ),
        "period2_detrended_ratio_pass": (
            ratios["period2_detrended_rest_over_uniform"] is not None
            and ratios["period2_detrended_rest_over_uniform"] <= 0.2
        ),
        "first_entry_pass": first_entry_pass,
    }
    return {
        "common_tail_mean": common_tail,
        "tail_samples_per_arm": tail_n,
        "early_samples": early_n,
        "uniform": uniform_metrics,
        "rest": rest_metrics,
        "ratios": ratios,
        "hypothesis_checks": checks,
        "transient_removal_supported": bool(
            checks["startup_l1_ratio_pass"]
            and checks["period2_alt_ratio_pass"]
            and checks["first_entry_pass"] is not False
        ),
    }


def _flatten_numeric(value: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key in sorted(value):
            rows.extend(_flatten_numeric(value[key], f"{path}/{key}"))
        return rows
    return [(path or "<root>", value)]


def compare_metrics(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Compare every X50 metric field and return the worst relative error."""

    actual_flat = dict(_flatten_numeric(actual))
    expected_flat = dict(_flatten_numeric(expected))
    mismatches: list[dict[str, Any]] = []
    max_relative = 0.0
    for path in sorted(set(actual_flat) | set(expected_flat)):
        if path not in actual_flat or path not in expected_flat:
            mismatches.append(
                {"path": path, "expected": expected_flat.get(path), "actual": actual_flat.get(path)}
            )
            continue
        observed = actual_flat[path]
        reference = expected_flat[path]
        if isinstance(reference, bool) or reference is None or isinstance(reference, str):
            if observed != reference:
                mismatches.append(
                    {"path": path, "expected": reference, "actual": observed}
                )
            continue
        difference = abs(float(observed) - float(reference))
        if difference == 0.0:
            relative = 0.0
        elif float(reference) == 0.0:
            relative = None
            mismatches.append(
                {"path": path, "expected": reference, "actual": observed, "rel_diff": None}
            )
            continue
        else:
            relative = difference / abs(float(reference))
        max_relative = max(max_relative, relative)
        if not math.isclose(float(observed), float(reference), rel_tol=1e-12, abs_tol=1e-15):
            mismatches.append(
                {
                    "path": path,
                    "expected": reference,
                    "actual": observed,
                    "rel_diff": relative,
                }
            )
    return {
        "max_relative_diff": max_relative,
        "mismatches": mismatches,
        "pass": not mismatches and max_relative <= 1e-12,
    }


def _l1_for_reference(
    uniform: list[float], rest: list[float], window: int, reference_mode: str
) -> tuple[float, float, float]:
    n = len(uniform)
    tail_n = _tail_count(n)
    steps = list(range(1, n + 1))
    target_step = _mean([float(step) for step in steps[:window]])

    def reference(values: list[float]) -> float:
        if reference_mode == "pooled_tail":
            return _mean(uniform[-tail_n:] + rest[-tail_n:])
        if reference_mode == "per_arm_tail":
            return _mean(values[-tail_n:])
        if reference_mode == "final_value":
            return values[-1]
        if reference_mode == "linear_extrapolated":
            return _linear_fit_reference(steps[-tail_n:], values[-tail_n:], target_step)
        raise ValueError(f"unknown L1 reference mode: {reference_mode}")

    uniform_l1 = _mean([abs(value - reference(uniform)) for value in uniform[:window]])
    rest_l1 = _mean([abs(value - reference(rest)) for value in rest[:window]])
    ratio = _ratio(rest_l1, uniform_l1)
    if ratio is None:
        raise ValueError("zero uniform L1 in sensitivity scan")
    return uniform_l1, rest_l1, ratio


def _period2_amplitude(values: list[float], estimator: str) -> float:
    early = values[: min(40, len(values))]
    steps = list(range(1, len(early) + 1))
    if estimator == "projection":
        return abs(
            math.fsum(((-1.0) ** step) * value for step, value in zip(steps, early))
            / len(early)
        )
    if estimator == "second_difference":
        second = [
            early[index] - 0.5 * (early[index - 1] + early[index + 1])
            for index in range(1, len(early) - 1)
        ]
        return 0.5 * _mean([abs(value) for value in second])
    if estimator == "detrended_parity":
        x_mean = _mean([float(step) for step in steps])
        y_mean = _mean(early)
        slope = math.fsum(
            (float(step) - x_mean) * (value - y_mean)
            for step, value in zip(steps, early)
        ) / math.fsum((float(step) - x_mean) ** 2 for step in steps)
        detrended = [
            value - (y_mean + slope * (float(step) - x_mean))
            for step, value in zip(steps, early)
        ]
        even = [value for step, value in zip(steps, detrended) if step % 2 == 0]
        odd = [value for step, value in zip(steps, detrended) if step % 2 == 1]
        return 0.5 * abs(_mean(even) - _mean(odd))
    raise ValueError(f"unknown period-2 estimator: {estimator}")


def _sustained_entry(
    values: list[float], reference: float, band_fraction: float, min_run: int = 5
) -> int | None:
    run_start: int | None = None
    run_length = 0
    for index, value in enumerate(values, start=1):
        if abs(value - reference) <= band_fraction * abs(reference):
            if run_length == 0:
                run_start = index
            run_length += 1
            if run_length >= min_run:
                return run_start
        else:
            run_length = 0
            run_start = None
    return None


def _target_module(repo_root: Path) -> Any:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.suboff_accuracy import x50_initial_field

    return x50_initial_field


def probe_x50_defects(repo_root: Path, band_fraction: float) -> dict[str, Any]:
    """Reproduce three metric defects with minimal synthetic counterexamples."""

    import numpy as np

    target = _target_module(repo_root)
    n = 80
    steps = np.arange(1, n + 1, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    # 1. The public NumPy metric accepts a gapped step column.  The independent
    # parser rejects the identical rows.
    bad_steps = steps.copy()
    bad_steps[2:] += 1.0
    row_parity = ((-1.0) ** steps).astype(np.float64)
    uniform = np.column_stack((bad_steps, 1.0 + 0.5 * row_parity, zeros, zeros))
    rest = np.column_stack((bad_steps, 1.0 + 0.05 * row_parity, zeros, zeros))
    target_bad = target.metrics_numpy(uniform, rest)
    bad_rows = [tuple(float(value) for value in row) for row in uniform]
    try:
        parse_fx_text(format_fx_text(bad_rows))
        independent_rejected = False
        rejection = None
    except ValueError as error:
        independent_rejected = True
        rejection = str(error)
    non_dense = {
        "target_accepted": True,
        "independent_rejected": independent_rejected,
        "rejection": rejection,
        "target_ratios": target_bad["ratios"],
        "defect_reproduced": independent_rejected,
    }

    # 2. A single early touch is reported as first entry even though the signal
    # immediately leaves the band and does not sustain entry until step 61.
    uniform_values = np.ones(n, dtype=np.float64)
    rest_values = np.ones(n, dtype=np.float64)
    uniform_values[1:60] = 10.0
    rest_values[2:60] = 10.0
    target_touch = target.metrics_numpy(
        np.column_stack((steps, uniform_values, zeros, zeros)),
        np.column_stack((steps, rest_values, zeros, zeros)),
    )
    reference = target_touch["common_tail_mean"]
    sustained_uniform = _sustained_entry(uniform_values.tolist(), reference, band_fraction)
    sustained_rest = _sustained_entry(rest_values.tolist(), reference, band_fraction)
    single_touch = {
        "target_uniform_first_step": target_touch["uniform"]["first_inside_band_step"],
        "target_rest_first_step": target_touch["rest"]["first_inside_band_step"],
        "target_first_entry_pass": target_touch["hypothesis_checks"]["first_entry_pass"],
        "independent_uniform_sustained_step": sustained_uniform,
        "independent_rest_sustained_step": sustained_rest,
        "defect_reproduced": bool(
            target_touch["hypothesis_checks"]["first_entry_pass"]
            and sustained_uniform is not None
            and sustained_rest is not None
            and target_touch["uniform"]["first_inside_band_step"] < sustained_uniform
            and target_touch["rest"]["first_inside_band_step"] < sustained_rest
        ),
    }

    # 3. A pure linear trend has zero period-2 amplitude after detrending, but
    # the alternating projection reports a nonzero signal and a passing ratio.
    uniform_trend = 1.0 + 0.01 * steps
    rest_trend = 1.0 + 0.001 * steps
    target_trend = target.metrics_numpy(
        np.column_stack((steps, uniform_trend, zeros, zeros)),
        np.column_stack((steps, rest_trend, zeros, zeros)),
    )
    independent_uniform_amplitude = _period2_amplitude(
        uniform_trend.tolist(), "detrended_parity"
    )
    independent_rest_amplitude = _period2_amplitude(
        rest_trend.tolist(), "detrended_parity"
    )
    trend_projection = {
        "target_uniform_projection": target_trend["uniform"]["period2_alt_projection"],
        "target_rest_projection": target_trend["rest"]["period2_alt_projection"],
        "target_ratio": target_trend["ratios"]["period2_alt_rest_over_uniform"],
        "target_period2_ratio_pass": target_trend["hypothesis_checks"]["period2_alt_ratio_pass"],
        "target_uniform_detrended_amplitude": target_trend["uniform"][
            "period2_detrended_amplitude"
        ],
        "target_rest_detrended_amplitude": target_trend["rest"][
            "period2_detrended_amplitude"
        ],
        "independent_uniform_detrended_parity": independent_uniform_amplitude,
        "independent_rest_detrended_parity": independent_rest_amplitude,
        "defect_reproduced": bool(
            target_trend["uniform"]["period2_alt_projection"] > 1e-12
            and target_trend["rest"]["period2_alt_projection"] > 1e-12
            and target_trend["hypothesis_checks"]["period2_alt_ratio_pass"]
            and independent_uniform_amplitude < 1e-12
            and independent_rest_amplitude < 1e-12
        ),
    }

    return {
        "non_dense_steps": non_dense,
        "single_touch_entry": single_touch,
        "linear_trend_projection": trend_projection,
        "n_defects_reproduced": sum(
            int(item["defect_reproduced"])
            for item in (non_dense, single_touch, trend_projection)
        ),
    }


def _production_claim_audit(repo_root: Path) -> dict[str, Any]:
    targets = {
        Path("src/tensorlbm/suboff_fast_cpu.py"): "removes the transient",
        Path("src/tensorlbm/suboff_ad.py"): "removes the period-2 interior transient",
    }
    claims: list[dict[str, Any]] = []
    for relative_path, phrase in targets.items():
        path = repo_root / relative_path
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if phrase in line:
                claims.append(
                    {
                        "path": relative_path.as_posix(),
                        "line": line_number,
                        "text": line.strip(),
                        "supported_by_x50_micro_evidence": False,
                        "recommended_wording": (
                            "reduces the initial force and alternating component in the "
                            "tested micro-case; long-time removal is not established"
                        ),
                    }
                )
    return {
        "n_claims": len(claims),
        "claims": claims,
        "production_wording_supported": False if claims else None,
    }


def build_payload(
    repo_root: Path,
    generated_utc: str | None = None,
    x50_path: Path | None = None,
    prereg_path: Path | None = None,
) -> dict[str, Any]:
    x50_path = x50_path or repo_root / DEFAULT_X50_JSON
    prereg_path = prereg_path or repo_root / DEFAULT_PREREG
    source_text = x50_path.read_text(encoding="utf-8")
    source = json.loads(source_text)
    if source.get("lane") != "X50":
        raise ValueError("source evidence is not lane X50")
    thresholds = source["thresholds"]
    band_fraction = float(thresholds["band_fraction"])
    l1_threshold = float(thresholds["startup_l1_rest_over_uniform_max"])
    period2_threshold = float(thresholds["period2_rest_over_uniform_max"])

    raw_checks: list[dict[str, Any]] = []
    recomputations: list[dict[str, Any]] = []
    l1_rows: list[dict[str, Any]] = []
    period2_rows: list[dict[str, Any]] = []
    for case in source["cases"]:
        case_rows: dict[str, list[tuple[float, float, float, float]]] = {}
        for arm in ("uniform", "rest"):
            run = case["runs"][arm]
            text = run["fx_text"]
            actual_sha = _sha256_text(text)
            rows = parse_fx_text(text)
            case_rows[arm] = rows
            raw_checks.append(
                {
                    "L": case["L"],
                    "arm": arm,
                    "n": len(rows),
                    "expected_sha256": run["fx_sha256"],
                    "actual_sha256": actual_sha,
                    "sha_match": actual_sha == run["fx_sha256"],
                    "dense_one_based_integer_steps": True,
                    "all_finite": True,
                }
            )
        independent = recompute_x50_metrics(
            case_rows["uniform"], case_rows["rest"], band_fraction
        )
        comparison = compare_metrics(independent, case["metrics"])
        recomputations.append(
            {
                "L": case["L"],
                "x50_metrics": case["metrics"],
                "independent_metrics": independent,
                "comparison": comparison,
            }
        )
        uniform = [row[1] for row in case_rows["uniform"]]
        rest = [row[1] for row in case_rows["rest"]]
        for window in L1_WINDOWS:
            for reference_mode in L1_REFERENCES:
                uniform_l1, rest_l1, ratio = _l1_for_reference(
                    uniform, rest, window, reference_mode
                )
                l1_rows.append(
                    {
                        "L": case["L"],
                        "window": window,
                        "reference": reference_mode,
                        "uniform_l1": uniform_l1,
                        "rest_l1": rest_l1,
                        "rest_over_uniform": ratio,
                        "threshold": l1_threshold,
                        "above_threshold": ratio > l1_threshold,
                    }
                )
        for estimator in PERIOD2_ESTIMATORS:
            uniform_amplitude = _period2_amplitude(uniform, estimator)
            rest_amplitude = _period2_amplitude(rest, estimator)
            ratio = _ratio(rest_amplitude, uniform_amplitude)
            if ratio is None:
                raise ValueError("zero uniform period-2 amplitude in sensitivity scan")
            period2_rows.append(
                {
                    "L": case["L"],
                    "estimator": estimator,
                    "uniform_amplitude": uniform_amplitude,
                    "rest_amplitude": rest_amplitude,
                    "rest_over_uniform": ratio,
                    "threshold": period2_threshold,
                    "above_threshold": ratio > period2_threshold,
                }
            )

    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    x50_tool_commit = _last_commit_for_path(
        repo_root, "tools/suboff_accuracy/x50_initial_field.py"
    )
    if x50_tool_commit == "unavailable":
        x50_tool_commit = prereg.get("x50_source_commit", "unavailable")
    defects = probe_x50_defects(repo_root, band_fraction)
    production_claims = _production_claim_audit(repo_root)
    max_recompute = max(item["comparison"]["max_relative_diff"] for item in recomputations)
    l1_ratios = [row["rest_over_uniform"] for row in l1_rows]
    period2_ratios = [row["rest_over_uniform"] for row in period2_rows]
    all_sha = all(row["sha_match"] for row in raw_checks)
    all_recompute = all(item["comparison"]["pass"] for item in recomputations)
    all_l1 = all(row["above_threshold"] for row in l1_rows)
    all_period2 = all(row["above_threshold"] for row in period2_rows)
    robust = bool(all_sha and all_recompute and all_l1 and all_period2)
    generated_utc = generated_utc or dt.datetime.now(dt.timezone.utc).isoformat()
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "generated_utc": generated_utc,
        "scope": (
            "independent static audit of four embedded X50 force histories; "
            "0 solver steps, 0 remote jobs, no physical-accuracy claim"
        ),
        "source": {
            "x50_evidence_path": DEFAULT_X50_JSON.as_posix(),
            "x50_evidence_sha256": _sha256_file(x50_path),
            "x50_tool_path": "tools/suboff_accuracy/x50_initial_field.py",
            "x50_tool_sha256": _sha256_file(repo_root / "tools/suboff_accuracy/x50_initial_field.py"),
            "x50_tool_commit": x50_tool_commit,
        },
        "preregistration": {
            "path": DEFAULT_PREREG.as_posix(),
            "sha256": _sha256_file(prereg_path),
            "lane": prereg.get("lane", LANE),
            "created_at": prereg.get("created_at"),
        },
        "raw_history_checks": raw_checks,
        "recomputations": recomputations,
        "sensitivity": {
            "l1": l1_rows,
            "period2": period2_rows,
            "l1_threshold": l1_threshold,
            "period2_threshold": period2_threshold,
        },
        "defect_probes": defects,
        "production_claim_audit": production_claims,
        "summary": {
            "n_cases": len(source["cases"]),
            "n_force_histories": len(raw_checks),
            "n_sha_matches": sum(int(row["sha_match"]) for row in raw_checks),
            "max_recompute_relative_diff": max_recompute,
            "all_recomputations_pass": all_recompute,
            "n_l1_ratios": len(l1_rows),
            "min_l1_ratio": min(l1_ratios),
            "max_l1_ratio": max(l1_ratios),
            "all_l1_ratios_above_threshold": all_l1,
            "n_period2_ratios": len(period2_rows),
            "min_period2_ratio": min(period2_ratios),
            "max_period2_ratio": max(period2_ratios),
            "all_period2_ratios_above_threshold": all_period2,
            "n_defects_reproduced": defects["n_defects_reproduced"],
            "x50_negative_conclusion_robust": robust,
            "production_wording_supported": production_claims[
                "production_wording_supported"
            ],
            "audit_pass": bool(
                all_sha
                and all_recompute
                and all_l1
                and all_period2
                and defects["n_defects_reproduced"] == 3
            ),
        },
        "disposition": (
            "X50 negative micro-run conclusion is robust; request changes to the X50 "
            "metric API and production wording before general reuse."
        ),
    }


def check_payload(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Return exact structural differences between two evidence payloads."""

    if actual == expected:
        return []
    errors: list[str] = []
    if set(actual) != set(expected):
        errors.append("<root keys>")
    for key in sorted(set(actual) & set(expected)):
        if actual[key] != expected[key]:
            errors.append(f"/{key}")
    return errors


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X57 — independent adversarial audit of X50 initial-field metrics",
        "",
        f"Generated UTC: {payload['generated_utc']}",
        "",
        "## Scope and method",
        "",
        payload["scope"],
        "",
        "The auditor parses the four embedded `fx` histories directly, verifies their SHA-256 values, and recomputes every X50 metric with scalar `math.fsum` accumulation. It then scans four late-window references, four early windows, and three period-2 estimators. X50 code is imported only for three labelled synthetic defect probes.",
        "",
        "## Independent recomputation",
        "",
        "| L | histories | SHA matches | max relative metric difference | pass |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for item in payload["recomputations"]:
        lines.append(
            f"| {item['L']} | 2 | {sum(row['sha_match'] for row in payload['raw_history_checks'] if row['L'] == item['L'])}/2 | "
            f"{item['comparison']['max_relative_diff']:.12g} | {item['comparison']['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity of the negative conclusion",
            "",
            f"Startup-L1 rest/uniform ratios: **{summary['n_l1_ratios']}** values, "
            f"range **{summary['min_l1_ratio']:.12g}–{summary['max_l1_ratio']:.12g}**, "
            f"all above the frozen 0.50 threshold: **{summary['all_l1_ratios_above_threshold']}**.",
            "",
            f"Period-2 rest/uniform ratios: **{summary['n_period2_ratios']}** values, "
            f"range **{summary['min_period2_ratio']:.12g}–{summary['max_period2_ratio']:.12g}**, "
            f"all above the frozen 0.20 threshold: **{summary['all_period2_ratios_above_threshold']}**.",
            "",
            "| L | window | pooled tail | per-arm tail | final value | linear extrapolated |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case_l in sorted({row["L"] for row in payload["sensitivity"]["l1"]}):
        for window in L1_WINDOWS:
            selected = {
                row["reference"]: row["rest_over_uniform"]
                for row in payload["sensitivity"]["l1"]
                if row["L"] == case_l and row["window"] == window
            }
            lines.append(
                f"| {case_l} | {window} | {selected['pooled_tail']:.12g} | "
                f"{selected['per_arm_tail']:.12g} | {selected['final_value']:.12g} | "
                f"{selected['linear_extrapolated']:.12g} |"
            )
    lines.extend(
        [
            "",
            "| L | projection | second difference | detrended parity |",
            "|---:|---:|---:|---:|",
        ]
    )
    for case_l in sorted({row["L"] for row in payload["sensitivity"]["period2"]}):
        selected = {
            row["estimator"]: row["rest_over_uniform"]
            for row in payload["sensitivity"]["period2"]
            if row["L"] == case_l
        }
        lines.append(
            f"| {case_l} | {selected['projection']:.12g} | "
            f"{selected['second_difference']:.12g} | {selected['detrended_parity']:.12g} |"
        )
    defects = payload["defect_probes"]
    lines.extend(
        [
            "",
            "## Severity-ranked findings",
            "",
            f"1. **High — step-column validation is absent from the public NumPy metric.** "
            f"A gapped 80-step column is accepted by X50 while the independent parser rejects it "
            f"(`{defects['non_dense_steps']['rejection']}`).",
            f"2. **Medium — first entry is a single-point touch, not sustained entry.** "
            f"X50 reports step {defects['single_touch_entry']['target_uniform_first_step']} for both arms; "
            f"the independent five-sample sustained-entry rule reports "
            f"{defects['single_touch_entry']['independent_uniform_sustained_step']}.",
            f"3. **Medium — the period-2 projection is contaminated by linear trend.** "
            f"A pure trend produces projection ratio {defects['linear_trend_projection']['target_ratio']:.12g} "
            f"while independent detrended-parity amplitudes are "
            f"{defects['linear_trend_projection']['independent_uniform_detrended_parity']:.3g} and "
            f"{defects['linear_trend_projection']['independent_rest_detrended_parity']:.3g}.",
            "",
            f"Defects reproduced: **{defects['n_defects_reproduced']}/3**.",
            "",
            "## Production wording",
            "",
        ]
    )
    for claim in payload["production_claim_audit"]["claims"]:
        lines.append(
            f"- `{claim['path']}:{claim['line']}` says “{claim['text']}”. "
            "The X50 micro-evidence does not support removal at the frozen magnitude."
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            (
                "The X50 negative conclusion is robust across all predeclared sensitivity choices: "
                "rest reduces the measured startup/alternating components but does not meet the "
                "preregistered removal thresholds. This is not a stationarity or experimental "
                "C_T accuracy claim."
            ),
            "",
            "- No solver step, field solution, remote job, or long-time convergence study was performed.",
            "- The four histories cover only L=12/20, Re=1000, 80 steps, and zero warm-up.",
            "- The synthetic probes establish metric defects, not physical solver defects.",
            "- Independent review by another executor remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py run",
            "PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py check",
            "PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x57_test_initial_field_audit.py",
            "```",
            "",
            f"Disposition: {payload['disposition']}",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "selftest"))
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--json", type=Path, default=Path("docs/suboff_accuracy/X57_initial_field_audit.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/suboff_accuracy/X57_initial_field_audit.md"))
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    json_path = args.json if args.json.is_absolute() else repo_root / args.json
    md_path = args.md if args.md.is_absolute() else repo_root / args.md

    if args.mode == "selftest":
        steps = list(range(1, 81))
        uniform = [(float(step), 1.0 + 0.5 * ((-1.0) ** step), 0.0, 0.0) for step in steps]
        rest = [(float(step), 1.0 + 0.05 * ((-1.0) ** step), 0.0, 0.0) for step in steps]
        metrics = recompute_x50_metrics(uniform, rest, 0.05)
        assert metrics["transient_removal_supported"]
        print(json.dumps({"selftest": "PASS", "ratios": metrics["ratios"]}, sort_keys=True))
        return 0

    if args.mode == "run":
        payload = build_payload(repo_root)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(render_markdown(payload), encoding="utf-8")
        print(json.dumps({"mode": "run", "summary": payload["summary"]}, sort_keys=True))
        return 0

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    expected = build_payload(repo_root, generated_utc=saved["generated_utc"])
    errors = check_payload(saved, expected)
    if errors:
        print(json.dumps({"mode": "check", "pass": False, "errors": errors}, sort_keys=True))
        return 1
    print(
        json.dumps(
            {
                "mode": "check",
                "pass": True,
                "audit_pass": saved["summary"]["audit_pass"],
                "n_cases": saved["summary"]["n_cases"],
                "n_defects_reproduced": saved["summary"]["n_defects_reproduced"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
