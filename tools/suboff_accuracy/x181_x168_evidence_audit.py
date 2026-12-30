#!/usr/bin/env python3
"""X181: adversarial audit of the X168 stair-step evidence gate.

The audit freezes the canonical X168 artifact, independently recomputes its
numerical fields from raw force samples, and applies 26 predeclared semantic
mutations.  X168's check is expected to false-accept every mutation; the X181
strict gate rejects every mutation while accepting the canonical artifact and
semantically identical controls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import x168_x128_stairstep_audit as x168  # noqa: E402

SCHEMA = "suboff-x181-x168-evidence-audit/v1"
LANE = "X181"
TARGET = "X168 stair-step evidence gate"
TARGET_COMMIT = "3d9c47011b0c54f2f6e3e6b4551898f58ac35103"
EXPECTED_SOLVER_SOURCE_SHA256 = "6703134a13051280712cb0fb6dc0e69fd7adb96dc5e8502fdddfd4ea816014bc"
EXPECTED_PREREG_SHA256 = "af1bd4a22080b90d2c917b8722d3fa093869e3e1e5fb3fa15ead2b19a7ae75c2"
EXPECTED_CANONICAL_VALUE_SHA256 = "a6eb4389da059c7b4f60fcfd6b025ebf8ad7d70535d563b91a79b6cb864c37d0"
EXPECTED_R_OVER_L = 0.058343056589365005
EXPECTED_GRIDS = {
    "L20_eps1e-06": [42, 42, 120],
    "L20_eps0.5": [42, 42, 120],
    "L30_eps1e-06": [63, 63, 180],
    "L30_eps0.5": [63, 63, 180],
    "L40_eps1e-06": [84, 84, 240],
    "L40_eps0.5": [84, 84, 240],
}
CANONICAL_REL = Path("docs/suboff_accuracy/X168_x128_stairstep_audit.json")
EVIDENCE_REL = Path("docs/suboff_accuracy/X181_x168_evidence_audit.json")
NOTE_REL = Path("docs/suboff_accuracy/X181_x168_evidence_audit.md")
X168_PREREG_REL = Path("docs/suboff_accuracy/X168_prereg.json")
MUTATIONS = (
    "source_commit_zeros",
    "solver_finite_false",
    "solver_fx_last_x2",
    "solver_fx_tail_x2",
    "solver_ms_per_step_x2",
    "solver_wall_s_x2",
    "force_sign_negative_count",
    "force_sign_final_sign",
    "x128_fx_used_x2",
    "x128_tail_samples_99",
    "dense_fx_mean_x2",
    "dense_tail_samples_99",
    "grid_x_plus1",
    "grid_y_plus1",
    "node_hours_999",
    "default_fx_tail_x2",
    "default_wall_999",
    "default_prior_x2",
    "default_ct_consistent",
    "mutation_rows_drop",
    "mutation_row_semantics",
    "analysis_hard_ct_x2",
    "analysis_leave_one_out_x2",
    "analysis_max_dense_change_x2",
    "force_scale_consistent",
    "r_over_l_consistent",
)
MUTATION_CLASSES = {
    "source_commit_zeros": "provenance",
    "solver_finite_false": "solver_summary",
    "solver_fx_last_x2": "solver_summary",
    "solver_fx_tail_x2": "solver_summary",
    "solver_ms_per_step_x2": "solver_summary",
    "solver_wall_s_x2": "solver_summary",
    "force_sign_negative_count": "force_observable",
    "force_sign_final_sign": "force_observable",
    "x128_fx_used_x2": "force_observable",
    "x128_tail_samples_99": "force_observable",
    "dense_fx_mean_x2": "force_observable",
    "dense_tail_samples_99": "force_observable",
    "grid_x_plus1": "geometry",
    "grid_y_plus1": "geometry",
    "node_hours_999": "resources",
    "default_fx_tail_x2": "default_reproduction",
    "default_wall_999": "default_reproduction",
    "default_prior_x2": "default_reproduction",
    "default_ct_consistent": "default_reproduction",
    "mutation_rows_drop": "mutation_audit",
    "mutation_row_semantics": "mutation_audit",
    "analysis_hard_ct_x2": "analysis",
    "analysis_leave_one_out_x2": "analysis",
    "analysis_max_dense_change_x2": "analysis",
    "force_scale_consistent": "raw_force_consistency",
    "r_over_l_consistent": "geometry_normalization_consistency",
}
TOP_LEVEL_KEYS = {
    "schema",
    "lane",
    "target",
    "prereg_sha256",
    "source_commit",
    "solver_source_sha256",
    "prior_x128_reported",
    "cases",
    "analysis",
    "resources",
    "x128_default_reproduction",
    "mutation_audit",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _value_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _strict_load(path: Path) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate key: {key}")
            out[key] = value
        return out

    def no_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    with path.open(encoding="utf-8") as handle:
        value = json.load(handle, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    if not isinstance(value, dict):
        raise ValueError("top-level JSON value must be an object")
    return value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _close(actual: object, expected: float, tol: float = 1e-12) -> bool:
    return _is_number(actual) and _is_number(expected) and math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _max_rel_diff(actual: Any, expected: Any) -> float:
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and set(actual) == set(expected), "object keys differ")
        return max((_max_rel_diff(actual[key], expected[key]) for key in expected), default=0.0)
    if isinstance(expected, (list, tuple)):
        _require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), "array lengths differ")
        return max((_max_rel_diff(a, b) for a, b in zip(actual, expected)), default=0.0)
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        _require(actual == expected, "scalar value differs")
        return 0.0
    if _is_number(expected):
        _require(_is_number(actual), "numeric value missing")
        a, b = float(actual), float(expected)
        if a == b:
            return 0.0
        return abs(a - b) / max(abs(b), 1e-300)
    _require(actual == expected, "value differs")
    return 0.0


def _ct_from_fx(fx: float, L: float, r_over_l: float, u_in: float, rho0: float) -> float:
    return abs(float(fx)) / (0.5 * rho0 * u_in * u_in * math.pi * 2.0 * r_over_l * L * L)


def _linear_trend_percent(values: list[float]) -> float:
    n = len(values)
    mean_x = (n + 1) / 2.0
    mean_y = _mean(values)
    sxx = sum((x - mean_x) ** 2 for x in range(1, n + 1))
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(range(1, n + 1), values))
    slope = sxy / sxx
    return abs(slope * n) / abs(mean_y) * 100.0 if mean_y != 0.0 else math.inf


def _period2(history: list[list[float]]) -> dict[str, float]:
    fx = [row[1] for row in history[-50:]]
    odd_mean = _mean(fx[0::2])
    even_mean = _mean(fx[1::2])
    amplitude = abs(odd_mean - even_mean) / 2.0
    mean = _mean(fx)
    signs = [1.0 if value > 0.0 else (-1.0 if value < 0.0 else 0.0) for value in fx]
    mean_x = _mean(fx[:-1])
    mean_y = _mean(fx[1:])
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(fx[:-1], fx[1:]))
    var_x = sum((x - mean_x) ** 2 for x in fx[:-1])
    var_y = sum((y - mean_y) ** 2 for y in fx[1:])
    lag1 = cov / math.sqrt(var_x * var_y) if var_x > 0.0 and var_y > 0.0 else math.nan
    return {
        "odd_mean": odd_mean,
        "even_mean": even_mean,
        "alternating_amplitude": amplitude,
        "tail_mean": mean,
        "relative_amplitude_pct": amplitude / abs(mean) * 100.0 if mean != 0.0 else math.inf,
        "sign_flip_fraction": sum(a != b for a, b in zip(signs[:-1], signs[1:])) / (len(signs) - 1),
        "lag1_correlation": lag1,
    }


def _stationarity(history: list[list[float]], cfg: dict[str, Any], grid: list[int]) -> dict[str, Any]:
    fx = [row[1] for row in history]
    tail = fx[-50:]
    half = len(tail) // 2
    mean_all = _mean(tail)
    half_diff = abs(_mean(tail[:half]) - _mean(tail[half:])) / abs(mean_all) * 100.0
    trend = _linear_trend_percent(tail)
    ftt_steps = float(grid[2]) / float(cfg["u_in"])
    warmup_ftt = float(cfg["warmup"]) / ftt_steps
    total_steps = int(cfg["warmup"]) + int(cfg["steps"])
    total_ftt = float(total_steps) / ftt_steps
    sample_fraction = 50.0 / float(total_steps)
    complete_blocks = int(math.floor(50.0 / ftt_steps))
    checks = {
        "warmup_at_least_2_ftt": warmup_ftt >= 2.0,
        "sample_window_at_least_20pct": sample_fraction >= 0.20,
        "half_mean_difference_at_most_2pct": half_diff <= 2.0,
        "trend_at_most_1pct": trend <= 1.0,
        "ci95_at_most_1pct_with_8_blocks": complete_blocks >= 8,
    }
    return {
        "domain_Lf": float(grid[2]),
        "ftt_steps": ftt_steps,
        "warmup_flow_through": warmup_ftt,
        "total_flow_through": total_ftt,
        "sample_steps": 50,
        "sample_fraction": sample_fraction,
        "half_mean_difference_pct": half_diff,
        "trend_pct": trend,
        "complete_ftt_blocks": complete_blocks,
        "ci95_pct": None,
        "checks": checks,
        "stationary": all(checks.values()),
        "total_steps": total_steps,
        "minimum_total_steps_10_ftt": int(math.ceil(10.0 * ftt_steps)),
        "additional_steps_to_10_ftt": max(0, int(math.ceil(10.0 * ftt_steps - total_steps))),
    }


def _fit_power_law(Ls: list[float], diffs: list[float]) -> dict[str, float]:
    x = [math.log(value) for value in Ls]
    y = [math.log(value) for value in diffs]
    mean_x, mean_y = _mean(x), _mean(y)
    sxx = sum((value - mean_x) ** 2 for value in x)
    sxy = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    p = -slope
    predicted = [intercept + slope * value for value in x]
    ss_res = sum((a - b) ** 2 for a, b in zip(y, predicted))
    ss_tot = sum((value - mean_y) ** 2 for value in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    threshold = math.exp(intercept / p) / (0.02 ** (1.0 / p)) if p > 0.0 else None
    return {"p": p, "a": intercept, "R2": r2, "L_for_2pct": threshold}


def _leave_one_out(Ls: list[float], diffs: list[float]) -> list[float]:
    return [_fit_power_law(Ls[:i] + Ls[i + 1 :], diffs[:i] + diffs[i + 1 :])["p"] for i in range(len(Ls))]


def _analyse(cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    Ls = [20.0, 30.0, 40.0]
    hard = [cases[f"L{int(L)}_eps1e-06"]["x128_style"]["C_T"] for L in Ls]
    soft = [cases[f"L{int(L)}_eps0.5"]["x128_style"]["C_T"] for L in Ls]
    definitions = {
        "hard_denominator": [abs(h - s) / abs(h) for h, s in zip(hard, soft)],
        "soft_denominator": [abs(h - s) / abs(s) for h, s in zip(hard, soft)],
        "symmetric_denominator": [abs(h - s) / (0.5 * (abs(h) + abs(s))) for h, s in zip(hard, soft)],
    }
    fits = {name: _fit_power_law(Ls, values) for name, values in definitions.items()}
    loo = {name: _leave_one_out(Ls, values) for name, values in definitions.items()}
    p_values = [fit["p"] for fit in fits.values()]
    return {
        "L": Ls,
        "C_T_hard_x128_style": hard,
        "C_T_soft_x128_style": soft,
        "relative_differences": definitions,
        "fits": fits,
        "leave_one_out_p": loo,
        "p_range": max(p_values) - min(p_values),
        "p_signs": [1 if p > 0.0 else (-1 if p < 0.0 else 0) for p in p_values],
        "all_stationary": all(case["stationarity"]["stationary"] for case in cases.values()),
        "n_stationary": sum(case["stationarity"]["stationary"] for case in cases.values()),
        "n_not_stationary": sum(not case["stationarity"]["stationary"] for case in cases.values()),
        "max_dense_tail_relative_change": max(case["dense_tail"]["relative_change_from_x128"] for case in cases.values()),
        "max_period2_relative_amplitude_pct": max(case["period2"]["relative_amplitude_pct"] for case in cases.values()),
        "n_period2_relative_amplitude_gt_100pct": sum(case["period2"]["relative_amplitude_pct"] > 100.0 for case in cases.values()),
    }


def load_canonical() -> dict[str, Any]:
    return _strict_load(ROOT / CANONICAL_REL)


def independent_check(evidence: dict[str, Any]) -> dict[str, Any]:
    _require(set(evidence) == TOP_LEVEL_KEYS, "top-level key set mismatch")
    _require(evidence.get("source_commit") == TARGET_COMMIT, "source commit is not bound to the X168 target commit")
    _require(evidence.get("solver_source_sha256") == EXPECTED_SOLVER_SOURCE_SHA256, "solver source hash mismatch")
    _require(evidence.get("solver_source_sha256") == _sha256_file(ROOT / "src/tensorlbm/suboff_fast_cpu.py"), "current solver source hash mismatch")
    _require(evidence.get("prereg_sha256") == EXPECTED_PREREG_SHA256, "prereg hash mismatch")
    _require(evidence.get("prereg_sha256") == _sha256_file(ROOT / X168_PREREG_REL), "current prereg hash mismatch")
    _require(evidence.get("resources") == {"solver_steps": 4470, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0}, "resource accounting mismatch")
    cases = evidence.get("cases")
    _require(isinstance(cases, dict) and set(cases) == set(EXPECTED_GRIDS), "case set mismatch")
    max_diff = 0.0
    for key, case in cases.items():
        cfg = case["config"]
        grid = case["grid"]
        history = case["force_history"]
        _require(grid == EXPECTED_GRIDS[key], f"{key}: grid is not bound to the canonical geometry")
        _require(case["r_over_l"] == EXPECTED_R_OVER_L, f"{key}: r_over_l is not bound to the canonical geometry")
        fx_final = history[-1][1]
        fx_tail_mean = _mean([row[1] for row in history[-50:]])
        x128_fx = fx_final if cfg["eps"] < 0.1 else -fx_final
        expected_x128_ct = _ct_from_fx(x128_fx, cfg["L"], case["r_over_l"], cfg["u_in"], cfg["rho0"])
        expected_dense_ct = _ct_from_fx(fx_tail_mean, cfg["L"], case["r_over_l"], cfg["u_in"], cfg["rho0"])
        max_diff = max(max_diff, _max_rel_diff(case["x128_style"]["C_T"], expected_x128_ct))
        max_diff = max(max_diff, _max_rel_diff(case["dense_tail"]["C_T"], expected_dense_ct))
        max_diff = max(max_diff, _max_rel_diff(case["dense_tail"]["relative_change_from_x128"], abs(expected_dense_ct - expected_x128_ct) / abs(expected_x128_ct)))
        max_diff = max(max_diff, _max_rel_diff(case["period2"], _period2(history)))
        max_diff = max(max_diff, _max_rel_diff(case["stationarity"], _stationarity(history, cfg, grid)))
        summary = case["solver_summary"]
        _require(summary.get("finite") is True, f"{key}: solver finite flag is not true")
        _require(math.isclose(float(summary["fx_last"]), fx_final, rel_tol=1e-6, abs_tol=1e-6), f"{key}: solver fx_last mismatch")
        _require(math.isclose(float(summary["fx_mean_tail"]), fx_tail_mean, rel_tol=1e-6, abs_tol=1e-6), f"{key}: solver fx_mean_tail mismatch")
        expected_sign = {
            "final": math.copysign(1.0, fx_final),
            "tail_mean": math.copysign(1.0, fx_tail_mean),
            "negative_samples": sum(row[1] < 0.0 for row in history),
            "positive_samples": sum(row[1] > 0.0 for row in history),
        }
        _require(case["force_sign"] == expected_sign, f"{key}: force-sign summary mismatch")
        _require(case["x128_style"]["fx_used"] == x128_fx, f"{key}: X128 fx_used mismatch")
        _require(case["x128_style"]["tail_samples_used_by_x128"] == 1, f"{key}: X128 tail-sample count mismatch")
        _require(_close(case["dense_tail"]["fx_mean"], fx_tail_mean), f"{key}: dense fx_mean mismatch")
        _require(case["dense_tail"]["tail_samples"] == 50, f"{key}: dense tail-sample count mismatch")
    max_diff = max(max_diff, _max_rel_diff(evidence["analysis"], _analyse(cases)))
    defaults = evidence["x128_default_reproduction"]
    _require(set(defaults) == {"L20_eps0.5", "L30_eps0.5", "L40_eps0.5"}, "default reproduction set mismatch")
    for key, row in defaults.items():
        L = float(key[1:key.index("_")])
        _require(row["config"] == {"L": L, "eps": 0.5, "steps": 70, "warmup": 20, "re": 1000.0, "u_in": 0.06, "rho0": 1.0}, f"{key}: default config mismatch")
        _require(_is_number(row["C_T"]) and row["C_T"] > 0.0, f"{key}: default C_T invalid")
        _require(row["prior_x128_reported"] == evidence["prior_x128_reported"][key], f"{key}: default prior reference mismatch")
        expected_delta = abs(row["C_T"] - row["prior_x128_reported"]) / abs(row["prior_x128_reported"])
        _require(_close(row["relative_difference"], expected_delta), f"{key}: default relative difference mismatch")
    expected_audit = x168.mutation_audit(evidence)
    max_diff = max(max_diff, _max_rel_diff(evidence["mutation_audit"], expected_audit))
    _require(max_diff <= 1e-12, f"independent recomputation differs by {max_diff:.3g}")
    return {"max_rel_diff": max_diff, "cases": len(cases), "force_rows": sum(len(case["force_history"]) for case in cases.values())}


def validate_strict(evidence: dict[str, Any], canonical: dict[str, Any] | None = None) -> dict[str, Any]:
    canonical = load_canonical() if canonical is None else canonical
    _require(_value_sha256(canonical) == EXPECTED_CANONICAL_VALUE_SHA256, "canonical X168 value hash mismatch")
    x168.validate_evidence(evidence)
    result = independent_check(evidence)
    _require(_value_sha256(evidence) == EXPECTED_CANONICAL_VALUE_SHA256, "evidence is not the frozen canonical X168 value")
    return {"status": "PASS", **result}


def x168_check_accepts(evidence: dict[str, Any]) -> bool:
    """Reproduce X168 --check, including its two mutation-count checks."""
    try:
        x168.validate_evidence(evidence)
        audit = evidence.get("mutation_audit")
        if not isinstance(audit, dict):
            return False
        if audit.get("n_mutations") != len(x168.MUTATIONS):
            return False
        if audit.get("n_x168_strict_rejections") != len(x168.MUTATIONS):
            return False
        return True
    except (ValueError, KeyError, TypeError):
        return False


def mutate_evidence(evidence: dict[str, Any], mutation: str) -> dict[str, Any]:
    value = json.loads(json.dumps(evidence))
    first = value["cases"]["L20_eps1e-06"]
    if mutation == "source_commit_zeros":
        value["source_commit"] = "0" * 40
    elif mutation == "solver_finite_false":
        first["solver_summary"]["finite"] = False
    elif mutation == "solver_fx_last_x2":
        first["solver_summary"]["fx_last"] *= 2.0
    elif mutation == "solver_fx_tail_x2":
        first["solver_summary"]["fx_mean_tail"] *= 2.0
    elif mutation == "solver_ms_per_step_x2":
        first["solver_summary"]["ms_per_step"] *= 2.0
    elif mutation == "solver_wall_s_x2":
        first["solver_summary"]["wall_s"] *= 2.0
    elif mutation == "force_sign_negative_count":
        first["force_sign"]["negative_samples"] = 999999
    elif mutation == "force_sign_final_sign":
        first["force_sign"]["final"] *= -1.0
    elif mutation == "x128_fx_used_x2":
        first["x128_style"]["fx_used"] *= 2.0
    elif mutation == "x128_tail_samples_99":
        first["x128_style"]["tail_samples_used_by_x128"] = 99
    elif mutation == "dense_fx_mean_x2":
        first["dense_tail"]["fx_mean"] *= 2.0
    elif mutation == "dense_tail_samples_99":
        first["dense_tail"]["tail_samples"] = 99
    elif mutation == "grid_x_plus1":
        first["grid"][0] += 1
    elif mutation == "grid_y_plus1":
        first["grid"][1] += 1
    elif mutation == "node_hours_999":
        value["resources"]["node_hours"] = 999.0
    elif mutation == "default_fx_tail_x2":
        value["x128_default_reproduction"]["L20_eps0.5"]["fx_mean_tail"] *= 2.0
    elif mutation == "default_wall_999":
        value["x128_default_reproduction"]["L20_eps0.5"]["wall_s"] = 999.0
    elif mutation == "default_prior_x2":
        value["x128_default_reproduction"]["L20_eps0.5"]["prior_x128_reported"] *= 2.0
    elif mutation == "default_ct_consistent":
        row = value["x128_default_reproduction"]["L20_eps0.5"]
        row["C_T"] *= 1.01
        row["relative_difference"] = abs(row["C_T"] - row["prior_x128_reported"]) / abs(row["prior_x128_reported"])
    elif mutation == "mutation_rows_drop":
        value["mutation_audit"]["rows"] = []
    elif mutation == "mutation_row_semantics":
        value["mutation_audit"]["rows"][0]["x168_strict_accepts"] = True
        value["mutation_audit"]["rows"][0]["strict_error"] = ""
    elif mutation == "analysis_hard_ct_x2":
        value["analysis"]["C_T_hard_x128_style"] = [item * 2.0 for item in value["analysis"]["C_T_hard_x128_style"]]
    elif mutation == "analysis_leave_one_out_x2":
        value["analysis"]["leave_one_out_p"] = {name: [item * 2.0 for item in values] for name, values in value["analysis"]["leave_one_out_p"].items()}
    elif mutation == "analysis_max_dense_change_x2":
        value["analysis"]["max_dense_tail_relative_change"] *= 2.0
    elif mutation == "force_scale_consistent":
        for row in first["force_history"]:
            for index in (1, 2, 3):
                row[index] *= 2.0
        first["solver_summary"]["fx_last"] *= 2.0
        first["solver_summary"]["fx_mean_tail"] *= 2.0
        first["x128_style"]["fx_used"] *= 2.0
        first["x128_style"]["C_T"] = x168._ct_from_fx(first["x128_style"]["fx_used"], first["config"]["L"], first["r_over_l"])
        first["dense_tail"]["fx_mean"] *= 2.0
        first["dense_tail"]["C_T"] = x168._ct_from_fx(first["dense_tail"]["fx_mean"], first["config"]["L"], first["r_over_l"])
        first["dense_tail"]["relative_change_from_x128"] = abs(first["dense_tail"]["C_T"] - first["x128_style"]["C_T"]) / abs(first["x128_style"]["C_T"])
        first["period2"] = x168._period2(first["force_history"])
        first["stationarity"] = x168._stationarity(first["force_history"], first["config"], first["grid"])
        value["analysis"] = x168._analyse(value["cases"])
    elif mutation == "r_over_l_consistent":
        first["r_over_l"] *= 1.01
        first["x128_style"]["C_T"] = x168._ct_from_fx(first["x128_style"]["fx_used"], first["config"]["L"], first["r_over_l"])
        first["dense_tail"]["C_T"] = x168._ct_from_fx(first["dense_tail"]["fx_mean"], first["config"]["L"], first["r_over_l"])
        first["dense_tail"]["relative_change_from_x128"] = abs(first["dense_tail"]["C_T"] - first["x128_style"]["C_T"]) / abs(first["x128_style"]["C_T"])
        value["analysis"] = x168._analyse(value["cases"])
    else:
        raise ValueError(f"unknown mutation: {mutation}")
    return value


def build_evidence() -> dict[str, Any]:
    canonical = load_canonical()
    canonical_check = validate_strict(canonical, canonical)
    controls = []
    control_values = {
        "canonical": copy.deepcopy(canonical),
        "canonical_sorted_keys": json.loads(json.dumps(canonical, sort_keys=True)),
        "canonical_roundtrip": json.loads(json.dumps(canonical, indent=2)),
    }
    for name, value in control_values.items():
        result = validate_strict(value, canonical)
        controls.append({"control": name, "x181_strict_accept": True, "max_rel_diff": result["max_rel_diff"]})
    rows = []
    for mutation in MUTATIONS:
        mutated = mutate_evidence(canonical, mutation)
        x168_accept = x168_check_accepts(mutated)
        try:
            validate_strict(mutated, canonical)
            strict_accept = True
            error = ""
        except (ValueError, KeyError, TypeError) as exc:
            strict_accept = False
            error = str(exc)
        rows.append(
            {
                "mutation": mutation,
                "class": MUTATION_CLASSES[mutation],
                "x168_check_accept": x168_accept,
                "x181_strict_accept": strict_accept,
                "x181_strict_error": error,
            }
        )
    class_counts: dict[str, int] = {}
    for row in rows:
        class_counts[row["class"]] = class_counts.get(row["class"], 0) + 1
    summary = {
        "mutations": len(rows),
        "x168_false_accepts": sum(row["x168_check_accept"] for row in rows),
        "x181_strict_rejections": sum(not row["x181_strict_accept"] for row in rows),
        "legal_controls_accepted": sum(row["x181_strict_accept"] for row in controls),
        "legal_controls": len(controls),
        "max_independent_rel_diff": canonical_check["max_rel_diff"],
        "class_counts": class_counts,
    }
    checks = {
        "canonical_accepted": canonical_check["status"] == "PASS",
        "all_x168_false_accepts": summary["x168_false_accepts"] == len(MUTATIONS),
        "all_x181_strict_rejections": summary["x181_strict_rejections"] == len(MUTATIONS),
        "all_legal_controls_accepted": summary["legal_controls_accepted"] == len(controls),
        "independent_recompute_within_1e_12": summary["max_independent_rel_diff"] <= 1e-12,
    }
    return {
        "schema": SCHEMA,
        "lane": LANE,
        "target": TARGET,
        "target_commit": TARGET_COMMIT,
        "canonical_value_sha256": EXPECTED_CANONICAL_VALUE_SHA256,
        "summary": summary,
        "checks": checks,
        "controls": controls,
        "mutations": rows,
        "findings": [
            {
                "severity": "high",
                "title": "Raw force history is not bound to run identity",
                "evidence": "A consistent 2x scaling of all force samples and derived fields is accepted by X168 --check; only the frozen X181 value binding rejects it.",
            },
            {
                "severity": "high",
                "title": "Geometry normalization is not bound to the canonical geometry",
                "evidence": "A consistent +1% r_over_l change with recomputed C_T and analysis is accepted by X168 --check.",
            },
            {
                "severity": "high",
                "title": "Solver summary and force-sign fields are unchecked",
                "evidence": "Finite-flag, force, timing, sign, and sample-count mutations are accepted by X168 --check.",
            },
            {
                "severity": "medium",
                "title": "Default reproduction has no raw-force binding",
                "evidence": "Default force, timing, prior-reference, and internally consistent C_T mutations are accepted by X168 --check.",
            },
            {
                "severity": "medium",
                "title": "Mutation-audit rows are not semantically validated",
                "evidence": "Dropping all rows or flipping a row verdict leaves X168 --check at PASS when aggregate counts are unchanged.",
            },
            {
                "severity": "medium",
                "title": "Several analysis fields are ignored by the gate",
                "evidence": "Hard C_T, leave-one-out slopes, and maximum dense-tail change mutations are accepted by X168 --check.",
            },
            {
                "severity": "medium",
                "title": "Source commit is syntax-checked but not bound",
                "evidence": "An all-zero 40-hex source commit is accepted by X168 --check.",
            },
            {
                "severity": "low",
                "title": "Resource metadata is only partially checked",
                "evidence": "node_hours can be changed from 0 to 999 while X168 --check remains at PASS.",
            },
        ],
        "resources": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "reference_qualification": "No physical C_T accuracy or experimental comparison is claimed; this audit checks evidence integrity only.",
        "independence_limitations": [
            "Same repository and same executor; no second model has reviewed this audit.",
            "The strict gate freezes one canonical X168 artifact by semantic SHA-256; it is not a general validator for future X168 schema versions.",
            "The X168 default-reproduction rows contain no raw force history, so X181 can bind them to the frozen artifact but cannot independently reconstruct them.",
        ],
        "checks_not_run": [
            "full solver execution",
            "remote or accelerated computation",
            "primary experimental-document acquisition",
            "independent human review",
        ],
        "disposition": "request changes to the X168 evidence gate; retain the X128/H5 audit conclusion only with frozen raw-artifact binding and complete derived-field validation",
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X181 — adversarial audit of the X168 stair-step evidence gate",
        "",
        "## Scope and method",
        "",
        f"Target commit: `{evidence['target_commit']}`. The audit independently recomputes C_T, stationarity, period-2 metrics, and the full analysis from the six raw force histories. It then applies {summary['mutations']} predeclared single-field or internally consistent mutations and compares X168 `--check` with the X181 strict gate.",
        "",
        "No solver step or remote job is used. No physical C_T accuracy or experimental comparison is claimed.",
        "",
        "## Severity-ranked findings",
        "",
    ]
    for finding in evidence["findings"]:
        lines.append(f"- **{finding['severity'].upper()} — {finding['title']}.** {finding['evidence']}")
    lines.extend(
        [
            "",
            "## Controlled mutation results",
            "",
            f"- X168 `--check` false-accepted **{summary['x168_false_accepts']}/{summary['mutations']}** mutations.",
            f"- X181 strict gate rejected **{summary['x181_strict_rejections']}/{summary['mutations']}** mutations.",
            f"- X181 accepted **{summary['legal_controls_accepted']}/{summary['legal_controls']}** semantically identical legal controls.",
            f"- Maximum independent recomputation relative difference: **{summary['max_independent_rel_diff']:.3g}**.",
            "",
            "| Mutation | Class | X168 accepts | X181 accepts | X181 rejection |",
            "|---|---|---:|---:|---|",
        ]
    )
    for row in evidence["mutations"]:
        lines.append(
            f"| {row['mutation']} | {row['class']} | {row['x168_check_accept']} | "
            f"{row['x181_strict_accept']} | {row['x181_strict_error'] or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Independent recomputation",
            "",
            "The independent implementation uses pure-Python least squares, block statistics, and correlation rather than X168's NumPy paths. It checks all six cases, 3000 force rows, the complete analysis object, solver/force summaries, and the stored mutation audit.",
            "",
            f"Maximum relative difference: **{summary['max_independent_rel_diff']:.3g}** (threshold 1e-12).",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x181_x168_evidence_audit.py --write",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x181_x168_evidence_audit.py --check",
            "PYTHONPATH=src pytest -q tools/suboff_accuracy/x181_test_x168_evidence_audit.py",
            "```",
            "",
            "## Limitations and checks not run",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in evidence["independence_limitations"])
    lines.extend(f"- Not run: {item}." for item in evidence["checks_not_run"])
    lines.extend(
        [
            "",
            "## Reference qualification and safety",
            "",
            evidence["reference_qualification"],
            "",
            "This evidence-integrity audit does not replace professional review or sign-off for safety-related marine engineering.",
            "",
            "## Disposition",
            "",
            f"**{evidence['disposition']}**. Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence() -> dict[str, Any]:
    evidence = build_evidence()
    (ROOT / EVIDENCE_REL).write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ROOT / NOTE_REL).write_text(render_markdown(evidence), encoding="utf-8")
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.write:
        evidence = write_evidence()
        ok = all(evidence["checks"].values())
        print(json.dumps({"check": "PASS" if ok else "FAIL", "summary": evidence["summary"]}, sort_keys=True))
        return 0 if ok else 1
    if args.selftest:
        evidence = build_evidence()
        ok = all(evidence["checks"].values())
        print(json.dumps({"selftest": "PASS" if ok else "FAIL", "summary": evidence["summary"]}, sort_keys=True))
        return 0 if ok else 1
    recorded = _strict_load(ROOT / EVIDENCE_REL)
    recomputed = build_evidence()
    diff = _max_rel_diff(recorded, recomputed)
    ok = diff <= 1e-12 and all(recomputed["checks"].values())
    print(json.dumps({"check": "PASS" if ok else "FAIL", "max_record_diff": diff, "summary": recomputed["summary"]}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
