#!/usr/bin/env python3
"""X175 — independent adversarial audit of the X105 factorial evidence gate.

The audit rebuilds every X105 run from its raw total-force history and physical
configuration, recomputes the stationarity contract and factorial statistics,
and compares the original validator with a strict fail-closed reference gate.
It performs no solver steps and writes only derived audit evidence.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tensorlbm.suboff_cad import SuboffConfig  # noqa: E402
from tensorlbm.suboff_fast_cpu import BASE_MULTS  # noqa: E402
from tools.suboff_accuracy import x105_factorial_interaction as old  # noqa: E402
from tools.suboff_accuracy.x19_variant_sensitivity import variant_geometry  # noqa: E402

SCHEMA = "suboff-acc/x175-x105-factorial-audit/v1"
TARGET_JSON = _ROOT / "docs" / "suboff_accuracy" / "X105_factorial_interaction.json"
TARGET_MD = _ROOT / "docs" / "suboff_accuracy" / "X105_factorial_interaction.md"
TARGET_SCRIPT = _ROOT / "tools" / "suboff_accuracy" / "x105_factorial_interaction.py"
ARCHIVE_PATH = _ROOT / "docs" / "suboff_accuracy" / "X56_sensitivity_robustness.json"
DEFAULT_OUTPUT = _ROOT / "docs" / "suboff_accuracy" / "X175_x105_factorial_audit.json"
DEFAULT_MD = _ROOT / "docs" / "suboff_accuracy" / "X175_x105_factorial_audit.md"

LENGTHS = (12, 20)
STEPS = 60
THREADS = 2
H_REL = 0.05
WINDOWS = ("last1", "tail20", "tail50")
PARAMS = ("u_in", "re", "eps", "r_over_l")
PAIRS = tuple(itertools.combinations(PARAMS, 2))
BASE_U = 0.06
BASE_RE = 1000.0
BASE_EPS = 0.5
RHO0 = 1.0
SEED = 20261229
INTERACTION_RATIO_GATE = 0.10
TOL = 1e-12

_T975 = (
    math.inf, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306,
    2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110,
    2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
    2.052, 2.048, 2.045, 2.042,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=_ROOT, check=True, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout.strip()


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _close(a: Any, b: Any, *, rel: float = TOL, abs_: float = TOL) -> bool:
    return _is_number(a) and _is_number(b) and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _typed_equal(a: Any, b: Any, *, rel: float = TOL, abs_: float = TOL) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if _is_number(a) or _is_number(b):
        return _close(a, b, rel=rel, abs_=abs_)
    if isinstance(a, dict) or isinstance(b, dict):
        return (
            isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b)
            and all(_typed_equal(a[k], b[k], rel=rel, abs_=abs_) for k in a)
        )
    if isinstance(a, list) or isinstance(b, list):
        return (
            isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
            and all(_typed_equal(x, y, rel=rel, abs_=abs_) for x, y in zip(a, b))
        )
    return type(a) is type(b) and a == b


def _max_abs_diff(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else math.inf
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if type(a) is type(b) and a is b else math.inf
    if isinstance(a, str) or isinstance(b, str):
        return 0.0 if type(a) is type(b) and a == b else math.inf
    if _is_number(a) and _is_number(b):
        return abs(float(a) - float(b))
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return max((_max_abs_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return max((_max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    return math.inf


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def strict_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_pairs, parse_constant=_reject_constant)


def strict_load(path: Path) -> Any:
    return strict_loads(path.read_text(encoding="utf-8"))


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(sum(values) / len(values))


def _window_indices(n_samples: int, window: str) -> slice:
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, n_samples // 5)
    elif window == "tail50":
        count = max(1, n_samples // 2)
    else:
        raise ValueError(f"unknown window: {window}")
    return slice(n_samples - count, n_samples)


def _window_mean(values: Sequence[float], window: str) -> float:
    return _mean(values[_window_indices(len(values), window)])


def _corners() -> list[dict[str, int]]:
    return [dict(zip(PARAMS, signs)) for signs in itertools.product((-1, 1), repeat=len(PARAMS))]


def _controls() -> list[dict[str, int]]:
    rows = [{param: 0 for param in PARAMS}]
    for param in PARAMS:
        for sign in (-1, 1):
            code = {key: 0 for key in PARAMS}
            code[param] = sign
            rows.append(code)
    return rows


def _tag(length: int, code: dict[str, int]) -> str:
    active = [f"{param}_{'p' if sign > 0 else 'm'}{int(H_REL * 100):02d}" for param, sign in code.items() if sign]
    return f"L{length}_" + ("__".join(active) if active else "base")


def _expected_design() -> dict[str, Any]:
    return {
        "lengths_lu": list(LENGTHS), "steps": STEPS, "threads": THREADS, "procs": 1,
        "h_rel": H_REL, "params": list(PARAMS), "pairs": [list(pair) for pair in PAIRS],
        "windows": list(WINDOWS), "seed": SEED, "run_count": 50,
        "factorial_run_count": 32, "baseline_run_count": 2,
        "single_factor_control_count": 16, "remote_jobs": 0,
        "physical_accuracy_claim": False, "response": "log(ct_window_mean)",
        "main_effect_definition": "half difference of coded +1/-1 means",
        "interaction_definition": "four-corner coefficient in the coded factorial model",
        "interaction_ratio_definition": "abs(I_ij)/max(abs(b_i),abs(b_j))",
    }


def _expected_order() -> tuple[list[str], dict[str, int]]:
    order: list[str] = []
    indices: dict[str, int] = {}
    for length in LENGTHS:
        controls = _controls()
        random.Random(SEED + length + 100).shuffle(controls)
        corners = _corners()
        random.Random(SEED + length).shuffle(corners)
        for index, code in enumerate(controls + corners):
            tag = _tag(length, code)
            order.append(tag)
            indices[tag] = index
    return order, indices


def _expected_config(length: int, code: dict[str, int]) -> tuple[dict[str, float], dict[str, float], float]:
    mults = {key: float(value) for key, value in BASE_MULTS.items()}
    overrides: dict[str, float] = {}
    for param, sign in code.items():
        if sign == 0:
            continue
        factor = 1.0 + sign * H_REL
        if param == "u_in":
            overrides["u_in"] = BASE_U * factor
        elif param == "re":
            overrides["re"] = BASE_RE * factor
        elif param == "eps":
            overrides["eps"] = BASE_EPS * factor
        elif param == "r_over_l":
            mults["r_over_l"] = float(SuboffConfig().r_over_l) * factor
        else:
            raise ValueError(f"unknown parameter: {param}")
    area = float(variant_geometry(float(length), SuboffConfig(**mults), panels=8000)["area_lu2"])
    return mults, overrides, area


def _half_mean_drift_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    split = len(values) // 2
    early = _mean(values[:split])
    late = _mean(values[split:])
    scale = abs(_mean(values)) if abs(_mean(values)) > 1e-30 else 1e-30
    return abs(late - early) / scale * 100.0


def _trend_pct(values: Sequence[float]) -> float:
    if len(values) < 2:
        return math.inf
    half = values[len(values) // 2:]
    m = len(half)
    if m < 2:
        return math.inf
    x_mean = (m - 1) / 2.0
    denom = sum((i - x_mean) ** 2 for i in range(m))
    if denom <= 0.0:
        return math.inf
    y_mean = _mean(half)
    slope = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(half)) / denom
    scale = abs(_mean(values)) if abs(_mean(values)) > 1e-30 else 1e-30
    return abs(slope) * m / scale * 100.0


def _t975(dof: int) -> float:
    if dof < 1:
        return math.inf
    return _T975[dof] if dof < len(_T975) else 1.96


def _ci95_ftt_pct(values: Sequence[float], ftt_steps: float) -> float | None:
    block_size = max(1, int(ftt_steps))
    n_blocks = len(values) // block_size
    if n_blocks < 8:
        return None
    blocks = [_mean(values[i * block_size:(i + 1) * block_size]) for i in range(n_blocks)]
    block_mean = _mean(blocks)
    scale = abs(block_mean) if abs(block_mean) > 1e-30 else 1e-30
    variance = sum((b - block_mean) ** 2 for b in blocks) / (n_blocks - 1)
    return _t975(n_blocks - 1) * math.sqrt(variance / n_blocks) / scale * 100.0


def _stationarity(values: Sequence[float], length: int, u_in: float) -> dict[str, Any]:
    ftt_steps = int(round(6.0 * length)) / u_in
    post = [float(v) for v in values]
    n_post = len(post)
    block_size = max(1, int(ftt_steps))
    n_blocks = n_post // block_size
    drift = _half_mean_drift_pct(post)
    trend = _trend_pct(post)
    ci95 = _ci95_ftt_pct(post, ftt_steps)
    warmup_ok = False
    window_ok = n_post / STEPS >= 0.20
    split_trend_ok = drift <= 2.0 and trend <= 1.0
    ci_ok = ci95 is not None and ci95 <= 1.0
    stationary = bool(n_post >= 2 and warmup_ok and window_ok and split_trend_ok and ci_ok)
    reasons: list[str] = []
    if not warmup_ok:
        reasons.append("warmup_lt_2_ftt")
    if not window_ok:
        reasons.append("window_lt_20pct")
    if not split_trend_ok:
        reasons.append("split_or_trend_exceeds_threshold")
    if n_blocks < 8:
        reasons.append("fewer_than_8_ftt_blocks")
    elif not ci_ok:
        reasons.append("ci95_exceeds_1pct")
    if not (math.isfinite(drift) and math.isfinite(trend)):
        reasons.append("nonfinite_metric")
    return {
        "stationary": stationary,
        "stationarity_verdict": "stationary" if stationary else "not_stationary",
        "flow_through_steps": ftt_steps, "warmup_steps": 0, "warmup_ftt": 0.0,
        "window_fraction": n_post / STEPS, "n_post_warmup_samples": n_post,
        "ftt_block_size_steps": block_size, "n_ftt_blocks": n_blocks,
        "half_mean_drift_pct": drift, "trend_pct": trend,
        "ci95_pct_ftt_blocks": ci95, "post_warmup_mean": _mean(post),
        "precondition_warmup_ge_2ftt": warmup_ok,
        "precondition_window_ge_20pct": window_ok,
        "item2_split_half_le_2pct_and_trend_le_1pct": split_trend_ok,
        "item3_ci95_ftt_le_1pct": ci_ok, "reasons": reasons,
    }


def _require_int(value: Any, expected: int, name: str) -> None:
    if type(value) is not int or value != expected:
        raise ValueError(f"{name}: expected int {expected}, got {value!r}")


def _require_number(value: Any, expected: float, name: str) -> None:
    if not _close(value, expected):
        raise ValueError(f"{name}: expected {expected!r}, got {value!r}")


def _parse_history(value: Any) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != STEPS:
        raise ValueError("fx_history: expected 60 rows")
    rows: list[list[float]] = []
    for index, row in enumerate(value, start=1):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError(f"fx_history:{index}: expected [step, fx]")
        _require_int(row[0], index, f"fx_history:{index}:step")
        if not _is_number(row[1]):
            raise ValueError(f"fx_history:{index}:fx is not finite numeric")
        rows.append([index, float(row[1])])
    return rows


def _expected_ledger(tag: str, rec: dict[str, Any], length: int, u_in: float, re: float, ftt_steps: float) -> dict[str, Any]:
    return {
        "lane": "X105", "run_id": tag,
        "source_path": "tools/suboff_accuracy/x105_factorial_interaction.py",
        "hull_cells_L": length, "cells_total": rec["cells_total"], "levels": 1,
        "Re": re, "Ma": u_in / math.sqrt(3.0), "collision": "BGK",
        "wall_treatment": "soft SDF band", "domain_Lf": 6.0,
        "viscosity_floor": None, "steps": STEPS, "flow_through": STEPS / ftt_steps,
        "C_T": None, "C_T_ref": None, "rel_err": None, "stationary": False,
        "ci95_pct": None, "batch": "local CPU", "hardware": "cpu", "procs": 1,
        "s_per_step": rec["s_per_step"], "wall_s": rec["wall_s"], "job_id": None,
        "prereg_before_run": True, "date": rec["date"],
        "note": "diagnostic factorial micro-run; no valid C_T; stationarity triple in evidence",
    }


def _reconstruct_run(tag: str, rec: dict[str, Any], expected_index: int) -> dict[str, Any]:
    if not isinstance(rec, dict):
        raise ValueError("run record is not an object")
    length = rec.get("length_lu")
    if type(length) is not int or length not in LENGTHS:
        raise ValueError("length_lu: invalid")
    code = rec.get("code")
    if not isinstance(code, dict) or set(code) != set(PARAMS):
        raise ValueError("code: wrong keys")
    if any(type(code[param]) is not int or code[param] not in (-1, 0, 1) for param in PARAMS):
        raise ValueError("code: values must be typed integers -1/0/+1")
    active = sum(code[param] != 0 for param in PARAMS)
    if active not in (0, 1, len(PARAMS)):
        raise ValueError("code: invalid zero pattern")
    if _tag(length, code) != tag:
        raise ValueError("code: tag mismatch")
    mults, overrides, area = _expected_config(length, code)
    if not _typed_equal(rec.get("mults"), mults):
        raise ValueError("mults: configuration mismatch")
    u_in = float(overrides.get("u_in", BASE_U))
    re = float(overrides.get("re", BASE_RE))
    eps = float(overrides.get("eps", BASE_EPS))
    _require_number(rec.get("u_in"), u_in, "u_in")
    _require_number(rec.get("re"), re, "re")
    _require_number(rec.get("eps"), eps, "eps")
    _require_number(rec.get("area_lu2"), area, "area_lu2")
    if rec.get("ct_normalization") != "fx/(0.5*rho0*u_in^2*variant_wetted_area)":
        raise ValueError("ct_normalization: mismatch")
    _require_int(rec.get("steps"), STEPS, "steps")
    _require_int(rec.get("threads"), THREADS, "threads")
    _require_int(rec.get("procs"), 1, "procs")
    if type(rec.get("order_index")) is not int or rec.get("order_index") < 0:
        raise ValueError("order_index: expected nonnegative integer")
    if rec.get("finite") is not True:
        raise ValueError("finite: expected true")
    date = rec.get("date")
    try:
        parsed = _dt.datetime.strptime(date, "%Y-%m-%dT%H:%M:%SZ")
    except Exception as exc:
        raise ValueError("date: expected UTC timestamp") from exc
    if parsed.tzinfo is not None:
        raise ValueError("date: unexpected timezone")
    cells_total = rec.get("cells_total")
    if type(cells_total) is not int or cells_total <= 0:
        raise ValueError("cells_total: expected positive integer")
    for key in ("s_per_step", "wall_s"):
        if not _is_number(rec.get(key)) or float(rec[key]) <= 0.0:
            raise ValueError(f"{key}: expected positive finite number")
    history = _parse_history(rec.get("fx_history"))
    fx_values = [row[1] for row in history]
    denominator = 0.5 * RHO0 * u_in * u_in * area
    ct_series = [value / denominator for value in fx_values]
    fx_means = {window: _window_mean(fx_values, window) for window in WINDOWS}
    ct_means = {window: _window_mean(ct_series, window) for window in WINDOWS}
    if not _typed_equal(rec.get("fx_window_means"), fx_means):
        raise ValueError("fx_window_means: raw-force recomputation mismatch")
    if not _typed_equal(rec.get("ct_window_means"), ct_means):
        raise ValueError("ct_window_means: raw-force/config recomputation mismatch")
    ftt_steps = int(round(6.0 * length)) / u_in
    stationarity = _stationarity(ct_series, length, u_in)
    if not _typed_equal(rec.get("stationarity"), stationarity):
        raise ValueError("stationarity: independent protocol recomputation mismatch")
    expected_ledger = _expected_ledger(tag, rec, length, u_in, re, ftt_steps)
    if not _typed_equal(rec.get("ledger_row"), expected_ledger):
        raise ValueError("ledger_row: schema/value mismatch")
    return {
        "tag": tag, "length_lu": length, "area_lu2": area,
        "fx_window_means": fx_means, "ct_window_means": ct_means,
        "stationarity": stationarity, "ledger_row": expected_ledger,
        "ct_series": ct_series, "fx_history": history,
    }


def _independent_controls(runs: dict[str, Any], archive: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for length in LENGTHS:
        base = runs[_tag(length, {param: 0 for param in PARAMS})]
        archive_tag = f"L{length}_base_start"
        expected = archive["runs"][archive_tag]["fx_history"]
        rows.append({
            "length_lu": length, "param": None, "sign": None,
            "run_tag": base["tag"], "archive_tag": archive_tag,
            "bitwise_identical": base["fx_history"] == expected,
            "max_abs_fx_difference": max(abs(a[1] - b[1]) for a, b in zip(base["fx_history"], expected)),
        })
        for param in PARAMS:
            for sign in (-1, 1):
                code = {key: 0 for key in PARAMS}
                code[param] = sign
                rec = runs[_tag(length, code)]
                archive_tag = f"L{length}_{param}_h{H_REL:g}_s{sign:+d}_r0"
                expected = archive["runs"][archive_tag]["fx_history"]
                rows.append({
                    "length_lu": length, "param": param, "sign": sign,
                    "run_tag": rec["tag"], "archive_tag": archive_tag,
                    "bitwise_identical": rec["fx_history"] == expected,
                    "max_abs_fx_difference": max(abs(a[1] - b[1]) for a, b in zip(rec["fx_history"], expected)),
                })
    return {
        "expected": 18, "observed": len(rows),
        "bitwise_identical_count": sum(row["bitwise_identical"] for row in rows),
        "all_bitwise_identical": all(row["bitwise_identical"] for row in rows),
        "max_abs_fx_difference": max(row["max_abs_fx_difference"] for row in rows),
        "rows": rows,
    }


def _independent_effects(runs: dict[str, Any]) -> list[dict[str, Any]]:
    effects: list[dict[str, Any]] = []
    corners = _corners()
    for length in LENGTHS:
        for window in WINDOWS:
            y = {
                tuple(code[param] for param in PARAMS): math.log(
                    runs[_tag(length, code)]["ct_window_means"][window]
                )
                for code in corners
            }
            main = {
                param: sum(code[param] * y[tuple(code[p] for p in PARAMS)] for code in corners) / 16.0
                for param in PARAMS
            }
            interactions = {
                f"{first}*{second}": sum(
                    code[first] * code[second] * y[tuple(code[p] for p in PARAMS)]
                    for code in corners
                ) / 16.0
                for first, second in PAIRS
            }
            intercept = sum(y.values()) / 16.0
            first_residuals: list[float] = []
            full_residuals: list[float] = []
            for code in corners:
                key = tuple(code[param] for param in PARAMS)
                first_order = intercept + sum(main[param] * code[param] for param in PARAMS)
                full = first_order + sum(
                    interactions[f"{first}*{second}"] * code[first] * code[second]
                    for first, second in PAIRS
                )
                first_residuals.append(y[key] - first_order)
                full_residuals.append(y[key] - full)
            ratios = {
                name: abs(value) / max(abs(main[name.split("*")[0]]), abs(main[name.split("*")[1]]))
                for name, value in interactions.items()
            }
            effects.append({
                "length_lu": length, "window": window, "response": "log(ct_window_mean)",
                "intercept": intercept, "main_effects": main,
                "main_effect_ranking": sorted(PARAMS, key=lambda param: abs(main[param]), reverse=True),
                "interactions": interactions, "interaction_ratios": ratios,
                "max_interaction_ratio": max(ratios.values()),
                "max_interaction_pair": max(ratios, key=ratios.get),
                "interaction_gate": INTERACTION_RATIO_GATE,
                "interaction_gate_pass": max(ratios.values()) <= INTERACTION_RATIO_GATE,
                "first_order_max_abs_residual": max(abs(value) for value in first_residuals),
                "first_order_rmse": math.sqrt(sum(value * value for value in first_residuals) / 16.0),
                "full_model_max_abs_residual": max(abs(value) for value in full_residuals),
                "full_model_rmse": math.sqrt(sum(value * value for value in full_residuals) / 16.0),
            })
    return effects


def _independent_oat(effects: list[dict[str, Any]], archive: dict[str, Any]) -> dict[str, Any]:
    index = {
        (row["length_lu"], row["param"], row["h_rel"], row["window"]): row["log_central"]
        for row in archive["elasticities"]
    }
    rows: list[dict[str, Any]] = []
    for effect in effects:
        for param, coefficient in effect["main_effects"].items():
            oat = float(index[(effect["length_lu"], param, H_REL, effect["window"])])
            factorial = coefficient / H_REL
            rows.append({
                "length_lu": effect["length_lu"], "window": effect["window"], "param": param,
                "x56_oat_log_central": oat, "factorial_main_effect_slope": factorial,
                "difference": factorial - oat,
                "relative_difference": abs(factorial - oat) / max(abs(oat), 1e-30),
            })
    return {
        "count": len(rows), "max_abs_difference": max(abs(row["difference"]) for row in rows),
        "max_relative_difference": max(row["relative_difference"] for row in rows), "rows": rows,
    }


def _independent_verdict(effects: list[dict[str, Any]], controls: dict[str, Any]) -> dict[str, Any]:
    gate_results = {f"L{row['length_lu']}:{row['window']}": row["interaction_gate_pass"] for row in effects}
    worst = max(effects, key=lambda row: row["max_interaction_ratio"])
    controls_pass = bool(controls["all_bitwise_identical"])
    gates_pass = all(gate_results.values())
    return {
        "hypothesis": "first-order additivity at h=5%", "gate": INTERACTION_RATIO_GATE,
        "gate_results": gate_results, "all_interaction_gates_pass": gates_pass,
        "max_interaction_ratio": worst["max_interaction_ratio"],
        "worst_group": f"L{worst['length_lu']}:{worst['window']}",
        "controls_all_bitwise_identical": controls_pass,
        "controls_bitwise_identical_count": controls["bitwise_identical_count"],
        "controls_expected": controls["expected"], "claim_acceptance_met": controls_pass,
        "hypothesis_supported": bool(controls_pass and gates_pass),
        "hypothesis_falsified": bool(controls_pass and not gates_pass),
        "adjudication_status": (
            "not_adjudicable_control_failure" if not controls_pass else ("supported" if gates_pass else "falsified")
        ),
    }


def _expected_checks() -> dict[str, Any]:
    return {
        "run_count": 50, "expected_run_count": 50,
        "factorial_run_count": 32, "expected_factorial_run_count": 32,
        "baseline_run_count": 2, "expected_baseline_run_count": 2,
        "single_factor_control_count": 16, "expected_single_factor_control_count": 16,
        "all_runs_finite": True, "all_runs_not_stationary": True,
        "all_histories_dense": True, "main_effect_count": 24,
        "expected_main_effect_count": 24, "interaction_count": 36,
        "expected_interaction_count": 36, "oat_consistency_count": 24,
        "expected_oat_consistency_count": 24, "controls_bitwise_identical": True,
    }


def validate_semantics(payload: Any, archive: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    problems: list[str] = []
    details: dict[str, Any] = {"runs": [], "max_area_abs_diff": 0.0, "max_ct_window_abs_diff": 0.0,
                               "max_stationarity_abs_diff": 0.0, "ledger_mismatches": 0, "order_index_mismatches": 0}
    if not isinstance(payload, dict):
        return ["payload_not_object"], details
    expected_top = {
        "schema", "created_at", "design", "provenance", "run_order", "runs", "controls",
        "effects", "oat_consistency", "hypothesis_verdict", "checks", "ledger_rows",
    }
    if set(payload) != expected_top:
        problems.append("top_level_keys")
    if payload.get("schema") != old.SCHEMA:
        problems.append("schema")
    try:
        _dt.datetime.strptime(payload.get("created_at", ""), "%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        problems.append("created_at_not_utc")
    if not _typed_equal(payload.get("design"), _expected_design()):
        problems.append("design")
    provenance = payload.get("provenance", {})
    expected_provenance = {
        "script_sha256": _sha256_file(TARGET_SCRIPT),
        "x56_archive": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
        "x56_archive_sha256": _sha256_file(ARCHIVE_PATH),
        "x56_archive_schema": old.ARCHIVE_SCHEMA,
    }
    if not _typed_equal(provenance, expected_provenance):
        problems.append("provenance")
    expected_order, expected_indices = _expected_order()
    if payload.get("run_order") != expected_order:
        problems.append("run_order")
    runs = payload.get("runs")
    if not isinstance(runs, dict):
        problems.append("runs_not_object")
        return problems, details
    expected_tags = set(expected_order)
    if set(runs) != expected_tags:
        problems.append("run_tags")
    reconstructed: dict[str, Any] = {}
    for tag in expected_order:
        rec = runs.get(tag)
        try:
            if rec is None:
                raise ValueError("missing run")
            rebuilt = _reconstruct_run(tag, rec, expected_indices[tag])
            if rec["order_index"] != expected_indices[tag]:
                details["order_index_mismatches"] += 1
            reconstructed[tag] = rebuilt
            details["runs"].append({
                "tag": tag,
                "area_abs_diff": abs(float(rec["area_lu2"]) - rebuilt["area_lu2"]),
                "ct_window_max_abs_diff": _max_abs_diff(rec["ct_window_means"], rebuilt["ct_window_means"]),
                "stationarity_max_abs_diff": _max_abs_diff(rec["stationarity"], rebuilt["stationarity"]),
                "ledger_match": _typed_equal(rec["ledger_row"], rebuilt["ledger_row"]),
                "stationary": rebuilt["stationarity"]["stationary"],
            })
            details["max_area_abs_diff"] = max(details["max_area_abs_diff"], abs(float(rec["area_lu2"]) - rebuilt["area_lu2"]))
            details["max_ct_window_abs_diff"] = max(details["max_ct_window_abs_diff"], _max_abs_diff(rec["ct_window_means"], rebuilt["ct_window_means"]))
            details["max_stationarity_abs_diff"] = max(details["max_stationarity_abs_diff"], _max_abs_diff(rec["stationarity"], rebuilt["stationarity"]))
            if not _typed_equal(rec["ledger_row"], rebuilt["ledger_row"]):
                details["ledger_mismatches"] += 1
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            problems.append(f"run:{tag}:{exc}")
    if len(reconstructed) == 50:
        controls = _independent_controls(reconstructed, archive)
        effects = _independent_effects(reconstructed)
        oat = _independent_oat(effects, archive)
        verdict = _independent_verdict(effects, controls)
        if not _typed_equal(payload.get("controls"), controls):
            problems.append("controls_recompute")
        if not _typed_equal(payload.get("effects"), effects):
            problems.append("effects_recompute")
        if not _typed_equal(payload.get("oat_consistency"), oat):
            problems.append("oat_consistency_recompute")
        if not _typed_equal(payload.get("hypothesis_verdict"), verdict):
            problems.append("verdict_recompute")
        expected_ledger_rows = [reconstructed[tag]["ledger_row"] for tag in expected_order]
        if not _typed_equal(payload.get("ledger_rows"), expected_ledger_rows):
            problems.append("ledger_rows")
        details.update({
            "controls": {
                "expected": controls["expected"],
                "bitwise_identical_count": controls["bitwise_identical_count"],
                "max_abs_fx_difference": controls["max_abs_fx_difference"],
            },
            "effects": {
                "groups": len(effects),
                "main_effect_count": sum(len(row["main_effects"]) for row in effects),
                "interaction_count": sum(len(row["interactions"]) for row in effects),
                "max_abs_diff": _max_abs_diff(payload.get("effects"), effects),
                "max_interaction_ratio": max(row["max_interaction_ratio"] for row in effects),
                "all_gates_pass": all(row["interaction_gate_pass"] for row in effects),
            },
            "oat": {
                "count": oat["count"], "max_abs_diff": _max_abs_diff(payload.get("oat_consistency"), oat),
                "max_abs_difference": oat["max_abs_difference"],
                "max_relative_difference": oat["max_relative_difference"],
            },
            "verdict": verdict,
            "not_stationary_count": sum(not row["stationary"] for row in details["runs"]),
        })
    if not _typed_equal(payload.get("checks"), _expected_checks()):
        problems.append("checks")
    return problems, details


def _source_identity(path: Path) -> dict[str, str]:
    rel = path.relative_to(_ROOT).as_posix()
    commit = _git("log", "-1", "--format=%H", "--", rel)
    blob = _git("rev-parse", f"{commit}:{rel}")
    return {
        "path": rel, "commit": commit, "git_blob": blob,
        "sha256": _sha256_file(path),
    }


def validate_artifacts(evidence: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    artifacts = evidence.get("artifacts", {})
    try:
        target_json = _source_identity(TARGET_JSON)
        target_md = _source_identity(TARGET_MD)
        target_script = _source_identity(TARGET_SCRIPT)
    except Exception as exc:
        return [f"source_identity:{type(exc).__name__}"]
    for key, actual in (("target_json", target_json), ("target_md", target_md), ("target_script", target_script)):
        if not _typed_equal(artifacts.get(key), actual):
            problems.append(key)
    audit_md = DEFAULT_MD
    if artifacts.get("audit_markdown_sha256") != _sha256_file(audit_md):
        problems.append("audit_markdown_hash")
    return problems


def _first_factorial(payload: dict[str, Any]) -> str:
    for tag, rec in payload["runs"].items():
        if all(rec["code"][param] != 0 for param in PARAMS):
            return tag
    raise ValueError("no factorial corner")


def _ledger_index(payload: dict[str, Any], tag: str) -> int:
    return payload["run_order"].index(tag)


def make_mutations(payload: dict[str, Any], archive: dict[str, Any], markdown: str) -> list[dict[str, Any]]:
    mutations: list[dict[str, Any]] = []

    def add(mid: str, cls: str, mutated: dict[str, Any]) -> None:
        mutations.append({"id": mid, "class": cls, "payload": mutated, "raw_text": None, "markdown": markdown})

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["fx_history"][0][1] += 1.0
    add("M01", "factorial_raw_force_value", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["fx_history"][0][0] = 999
    add("M02", "factorial_force_step_index", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["ct_window_means"]["last1"] *= 1.01
    m["effects"] = old.build_effects(m["runs"])
    m["oat_consistency"] = old.compare_main_effects_to_archive(m["effects"], archive)
    m["hypothesis_verdict"] = old.hypothesis_verdict(m["effects"], m["controls"])
    add("M03", "coherent_derived_ct_and_effects", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["area_lu2"] *= 1.01
    add("M04", "wetted_area_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["u_in"] += 0.001
    add("M05", "inflow_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["re"] *= 1.01
    add("M06", "reynolds_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["eps"] += 0.01
    add("M07", "soft_band_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["mults"]["r_over_l"] = float(m["runs"][tag]["mults"].get("r_over_l", SuboffConfig().r_over_l)) * 1.01
    add("M08", "geometry_multiplier_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["code"]["u_in"] *= -1
    add("M09", "coded_factor_metadata", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["stationarity"]["half_mean_drift_pct"] += 1.0
    m["runs"][tag]["stationarity"]["trend_pct"] += 1.0
    add("M10", "stationarity_metrics", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    index = _ledger_index(m, tag)
    m["runs"][tag]["ledger_row"]["C_T"] = 0.003142
    m["ledger_rows"][index]["C_T"] = 0.003142
    add("M11", "nonnull_ledger_ct", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    index = _ledger_index(m, tag)
    for obj in (m["runs"][tag]["ledger_row"], m["ledger_rows"][index]):
        obj["Re"] = 999.0
        obj["flow_through"] += 1.0
    add("M12", "ledger_reynolds_and_flow_through", m)

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["ct_normalization"] = "fx/area"
    add("M13", "normalization_declaration", m)

    m = copy.deepcopy(payload)
    m["provenance"]["x56_archive"] = "docs/suboff_accuracy/forged.json"
    add("M14", "archive_path_binding", m)

    m = copy.deepcopy(payload)
    tag = next(tag for tag, rec in m["runs"].items() if rec["code"]["u_in"] == 1)
    m["runs"][tag]["code"]["u_in"] = True
    add("M15", "boolean_integer_type_confusion", m)

    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    raw = '{"schema":' + json.dumps(payload["schema"]) + "," + raw[1:]
    mutations.append({"id": "M16", "class": "duplicate_json_key", "payload": None, "raw_text": raw, "markdown": markdown})

    mutations.append({"id": "M17", "class": "markdown_tamper", "payload": copy.deepcopy(payload), "raw_text": None,
                      "markdown": markdown + "\nAudit tamper marker.\n"})

    m = copy.deepcopy(payload)
    tag = _first_factorial(m)
    m["runs"][tag]["date"] = "2026-13-99T99:99:99Z"
    add("M18", "invalid_utc_run_date", m)
    return mutations


def evaluate_mutations(payload: dict[str, Any], archive: dict[str, Any], markdown: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for mutation in make_mutations(payload, archive, markdown):
        if mutation["raw_text"] is not None:
            try:
                old_payload = json.loads(mutation["raw_text"])
                old_problems = old.validate_evidence(old_payload, script_path=Path(old.__file__))
            except Exception as exc:
                old_problems = [f"parse:{type(exc).__name__}"]
            try:
                strict_loads(mutation["raw_text"])
                strict_problems: list[str] = []
            except Exception as exc:
                strict_problems = [f"parse:{exc}"]
        else:
            old_problems = old.validate_evidence(mutation["payload"], script_path=Path(old.__file__))
            if mutation["id"] == "M17":
                strict_problems = [] if _sha256_text(mutation["markdown"]) == _sha256_text(markdown) else ["markdown_hash"]
            else:
                strict_problems, _ = validate_semantics(mutation["payload"], archive)
        results.append({
            "id": mutation["id"], "class": mutation["class"],
            "old_accepted": not old_problems, "strict_accepted": not strict_problems,
            "old_problems": old_problems, "strict_problems": strict_problems,
        })
    return results


def build_audit() -> dict[str, Any]:
    payload = strict_load(TARGET_JSON)
    archive = strict_load(ARCHIVE_PATH)
    markdown = TARGET_MD.read_text(encoding="utf-8")
    old_problems = old.validate_evidence(payload, script_path=Path(old.__file__))
    strict_problems, details = validate_semantics(payload, archive)
    mutation_results = evaluate_mutations(payload, archive, markdown)
    old_false_accepts = sum(row["old_accepted"] for row in mutation_results)
    strict_rejections = sum(not row["strict_accepted"] for row in mutation_results)
    findings = [
        {
            "id": "X175-F1", "severity": "high_blocking",
            "title": "Factorial raw force histories are not bound to derived C_T or effects",
            "evidence": {"mutations": ["M01", "M02", "M03"]},
            "remediation": "Recompute dense force steps, C_T, window means and factorial effects from raw history and configuration; reject any mismatch.",
        },
        {
            "id": "X175-F2", "severity": "high_blocking",
            "title": "Physical configuration, wetted area and normalization metadata are trusted",
            "evidence": {"mutations": ["M04", "M05", "M06", "M07", "M08", "M09", "M13", "M14"]},
            "remediation": "Derive all run metadata from the coded design and bind archive path, schema and hash.",
        },
        {
            "id": "X175-F3", "severity": "high_blocking",
            "title": "Stationarity metrics and ledger semantics are not validated",
            "evidence": {"mutations": ["M10", "M11", "M12"]},
            "remediation": "Independently recompute the frozen stationarity triple and validate every ledger field, including null C_T for nonstationary runs.",
        },
        {
            "id": "X175-F4", "severity": "medium",
            "title": "JSON type and duplicate-key semantics are fail-open",
            "evidence": {"mutations": ["M15", "M16"]},
            "remediation": "Use typed recursive comparison and reject duplicate keys and non-standard constants during parsing.",
        },
        {
            "id": "X175-F5", "severity": "medium",
            "title": "Markdown and run-date evidence are outside the validation boundary",
            "evidence": {"mutations": ["M17", "M18"]},
            "remediation": "Bind the Markdown artifact by hash and require valid UTC run timestamps.",
        },
        {
            "id": "X175-F6", "severity": "medium",
            "title": "Archived factorial order_index values conflict with the current campaign enumerator",
            "evidence": {"mutations": [], "observed_mismatches": details.get("order_index_mismatches")},
            "remediation": "Regenerate order_index from the deterministic campaign or explicitly version the chunked-run convention; keep run_order as the authoritative execution order.",
        },
    ]
    return {
        "schema": SCHEMA, "created_at": _utc_now(),
        "target": {
            "name": "X105 factorial interaction evidence bundle",
            "old_gate_baseline_accepted": not old_problems,
            "old_gate_baseline_problems": old_problems,
            "strict_baseline_problems": strict_problems,
        },
        "artifacts": {
            "target_json": _source_identity(TARGET_JSON),
            "target_md": _source_identity(TARGET_MD),
            "target_script": _source_identity(TARGET_SCRIPT),
        },
        "reconstruction": details,
        "mutation_results": mutation_results,
        "summary": {
            "runs_reconstructed": len(details.get("runs", [])),
            "not_stationary_count": details.get("not_stationary_count"),
            "controls_bitwise_identical": details.get("controls", {}).get("bitwise_identical_count"),
            "main_effect_count": details.get("effects", {}).get("main_effect_count"),
            "interaction_count": details.get("effects", {}).get("interaction_count"),
            "max_area_abs_diff": details.get("max_area_abs_diff"),
            "max_ct_window_abs_diff": details.get("max_ct_window_abs_diff"),
            "max_stationarity_abs_diff": details.get("max_stationarity_abs_diff"),
            "max_effect_abs_diff": details.get("effects", {}).get("max_abs_diff"),
            "max_oat_abs_diff": details.get("oat", {}).get("max_abs_diff"),
            "order_index_mismatches": details.get("order_index_mismatches"),
            "old_false_accepts": old_false_accepts,
            "strict_rejections": strict_rejections,
            "mutation_count": len(mutation_results),
        },
        "findings": findings,
        "interpretation": (
            "The archived numerical conclusion is reproduced: all 50 runs are nonstationary, "
            "18/18 controls reproduce, and the six interaction gates pass. The defects are latent "
            "for this transient snapshot but block production use of the X105 gate as an evidence boundary."
        ),
        "independence_limitations": [
            "Same executor and working-tree context; no second-model or human review.",
            "No solver step, remote job, grid-convergence study or experimental comparison was performed.",
            "The strict gate reuses production geometry and archive inputs but not X105 derived C_T, effect, control or stationarity functions.",
        ],
        "checks_not_run": ["solver_execution", "remote_compute", "experimental_anchor_comparison", "future_stationary_candidate"],
        "resource_usage": {"solver_steps": 0, "remote_jobs": 0, "gpu_jobs": 0, "node_hours": 0.0},
        "disposition": "request_changes",
    }


def render_markdown(evidence: dict[str, Any]) -> str:
    s = evidence["summary"]
    r = evidence["reconstruction"]
    lines = [
        "# X175 — independent adversarial audit of X105 factorial evidence", "",
        "## Result", "",
        f"- Independent reconstruction: **{s['runs_reconstructed']}/50** runs; **{s['not_stationary_count']}/50** remain nonstationary.",
        f"- Controls: **{s['controls_bitwise_identical']}/18** bitwise identical; main effects **{s['main_effect_count']}**, interactions **{s['interaction_count']}**.",
        f"- Maximum absolute differences: area **{s['max_area_abs_diff']:.3e}**, C_T windows **{s['max_ct_window_abs_diff']:.3e}**, stationarity **{s['max_stationarity_abs_diff']:.3e}**, effects **{s['max_effect_abs_diff']:.3e}**, OAT rows **{s['max_oat_abs_diff']:.3e}**.",
        f"- X105 false accepts: **{s['old_false_accepts']}/{s['mutation_count']}**; X175 strict rejections: **{s['strict_rejections']}/{s['mutation_count']}**.",
        f"- Maximum interaction ratio: **{r['effects']['max_interaction_ratio']:.12g}**; all six gates pass: **{r['effects']['all_gates_pass']}**.",
        f"- Campaign metadata observation: **{s['order_index_mismatches']}/32** factorial `order_index` values conflict with the current enumerator; `run_order` itself reproduces exactly.", "",
        "- Disposition: **request changes** to X105 before production use as an evidence gate. Status: pending independent review.", "",
        "## Scope and method", "",
        "The audit reads the committed X105 JSON, Markdown and X56 archive. For each of the 50 runs it independently derives the coded configuration, wetted area, dense force steps, C_T series, three window means, frozen stationarity triple and ledger row. It then rebuilds the 18 control comparisons, six factorial effect groups, 24 OAT comparisons and final verdict without calling X105's derived-result functions.", "",
        "Eighteen predeclared mutations probe raw force, derived C_T, physical metadata, stationarity, ledger, JSON typing/keys, Markdown and timestamps. The original X105 validator and the strict reference gate are run on the same mutations.", "",
        "## Reconstruction", "",
        "| Quantity | Independently rebuilt | X105 archived | Maximum absolute difference |",
        "|---|---:|---:|---:|",
        f"| Runs | {s['runs_reconstructed']} | 50 | {s['max_area_abs_diff']:.3e} (area) |",
        f"| Controls | {s['controls_bitwise_identical']} | 18 | {r['controls']['max_abs_fx_difference']:.3e} (force) |",
        f"| Main effects | {s['main_effect_count']} | 24 | {s['max_effect_abs_diff']:.3e} |",
        f"| Interactions | {s['interaction_count']} | 36 | {s['max_effect_abs_diff']:.3e} |",
        f"| OAT rows | {r['oat']['count']} | 24 | {s['max_oat_abs_diff']:.3e} |", "",
        "All C_T values remain diagnostic only: every run has zero warm-up and less than one flow-through, so no physical resistance or experimental-accuracy claim is made.", "",
        "## Mutation matrix", "",
        "| ID | Class | X105 accepted | X175 accepted | Expected X105 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in evidence["mutation_results"]:
        lines.append(f"| {row['id']} | {row['class']} | {row['old_accepted']} | {row['strict_accepted']} | True |")
    lines += ["", "## Severity-ranked findings", ""]
    for finding in evidence["findings"]:
        mutation_ids = finding["evidence"].get("mutations", [])
        evidence_text = ", ".join(mutation_ids) if mutation_ids else f"observed_mismatches={finding['evidence'].get('observed_mismatches')}"
        lines += [
            f"### {finding['id']} — {finding['title']}", "",
            f"Severity: **{finding['severity']}**.", "",
            f"Evidence: {evidence_text}.", "",
            f"Remediation: {finding['remediation']}", "",
        ]
    lines += [
        "## Interpretation and limits", "",
        evidence["interpretation"], "",
        "The audit does not establish that archived forces were fabricated. It establishes that the current validator cannot distinguish the original bundle from the tested semantic mutations.", "",
        "## Checks not run", "",
        "- Solver execution and remote compute.",
        "- Experimental-anchor comparison and grid convergence.",
        "- Future stationary candidate promotion and full repository regression.", "",
        "## Independence limitations", "",
    ]
    lines += [f"- {item}" for item in evidence["independence_limitations"]]
    lines += [
        "", "## Reproduction", "",
        "```bash",
        "PYTHONPATH=src:. python3 tools/suboff_accuracy/x175_x105_factorial_audit.py --check",
        "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x175_test_x105_factorial_audit.py",
        "```", "",
        "No solver step, remote job or GPU job is used. Engineering acceptance remains subject to independent review.", "",
    ]
    return "\n".join(lines)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_audit_evidence(evidence: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if evidence.get("schema") != SCHEMA:
        problems.append("audit_schema")
    problems.extend(validate_artifacts(evidence))
    payload = strict_load(TARGET_JSON)
    archive = strict_load(ARCHIVE_PATH)
    semantic_problems, details = validate_semantics(payload, archive)
    problems.extend(f"target:{item}" for item in semantic_problems)
    recomputed = build_audit()
    if not _typed_equal(evidence.get("mutation_results"), recomputed["mutation_results"]):
        problems.append("mutation_results")
    if not _typed_equal(evidence.get("reconstruction"), recomputed["reconstruction"]):
        problems.append("reconstruction")
    if not _typed_equal(evidence.get("summary"), recomputed["summary"]):
        problems.append("summary")
    if evidence.get("disposition") != "request_changes":
        problems.append("disposition")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="rebuild audit evidence and mutation matrix")
    mode.add_argument("--check", action="store_true", help="validate committed audit evidence")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)
    if args.run:
        evidence = build_audit()
        args.markdown.write_text(render_markdown(evidence), encoding="utf-8")
        evidence["artifacts"]["audit_markdown_sha256"] = _sha256_file(args.markdown)
        _write_json(args.output, evidence)
        loaded = strict_load(args.output)
        problems = validate_audit_evidence(loaded)
        summary = {
            "ok": not problems,
            "problems": problems,
            "summary": loaded["summary"],
            "disposition": loaded["disposition"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not problems else 1
    evidence = strict_load(args.output)
    problems = validate_audit_evidence(evidence)
    print(json.dumps({"ok": not problems, "problems": problems, "summary": evidence.get("summary", {})}, ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
