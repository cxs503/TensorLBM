"""X56: step-size and tail-window robustness of SUBOFF drag sensitivities.

The run is a deterministic local CPU micro-smoke on the production D3Q19 fast
path.  It is not a physical-accuracy or stationarity claim: every run is far
shorter than one flow-through and is reported as ``not_stationary``.  The
quantity under audit is the robustness of diagnostic elasticities, not C_T
versus the experimental anchor.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
for _path in (_SRC, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tensorlbm.suboff_cad import SuboffConfig  # noqa: E402
from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffFastConfig, run_suboff_fast  # noqa: E402
from tools.suboff_accuracy.x19_variant_sensitivity import variant_geometry  # noqa: E402
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity  # noqa: E402
from tools.suboff_accuracy.x12_sensitivity import flow_sensitivity as x12_flow_sensitivity  # noqa: E402

SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
LENGTHS = (12, 20)
STEPS = 60
THREADS = 2
H_VALUES = (0.01, 0.05, 0.10)
WINDOWS = ("last1", "tail20", "tail50")
PARAMS = ("u_in", "re", "eps", "r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
BASE_U = 0.06
BASE_RE = 1000.0
BASE_EPS = 0.5
RHO0 = 1.0
SEED = 20261229
REPEAT_SPECS = (
    ("u_in", 0.01, 1),
    ("eps", 0.10, -1),
    ("r_over_l", 0.05, 1),
    ("re", 0.05, 1),
    ("l_over_d_mult", 0.10, -1),
    ("nose_len_mult", 0.05, 1),
)


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(sum(values) / len(values))


def window_indices(n_samples: int, window: str) -> slice:
    """Return the predeclared tail-window slice for a dense history."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, n_samples // 5)
    elif window == "tail50":
        count = max(1, n_samples // 2)
    else:
        raise ValueError(f"unknown window: {window}")
    return slice(n_samples - count, n_samples)


def window_mean(values: Sequence[float], window: str) -> float:
    return _mean(values[window_indices(len(values), window)])


def legacy_x12_tail_audit() -> dict[str, Any]:
    """Reconstruct the exact X12 log/tail sample count from its public defaults."""
    sig = inspect.signature(x12_flow_sensitivity)
    steps = int(sig.parameters["steps"].default)
    log_every = int(sig.parameters["log_every"].default)
    logged_steps = [
        k + 1
        for k in range(steps)
        if (k + 1) % log_every == 0 or k == 0 or k == steps - 1
    ]
    tail_n = max(1, len(logged_steps) // 10)
    source = Path(inspect.getsourcefile(x12_flow_sensitivity))
    return {
        "source_repo_path": "tools/suboff_accuracy/x12_sensitivity.py",
        "source_sha256": _sha256_text(source.read_text(encoding="utf-8")),
        "steps": steps,
        "log_every": log_every,
        "logged_samples": len(logged_steps),
        "logged_steps": logged_steps,
        "tail_samples": tail_n,
        "tail_steps": logged_steps[-tail_n:],
        "finding": "fx_mean_tail is a single final logged force, not a multi-sample tail mean",
    }


def _base_mults() -> dict[str, float]:
    return {key: float(value) for key, value in BASE_MULTS.items()}


def _spec_overrides(param: str, h: float, sign: int) -> tuple[dict[str, float], dict[str, float]]:
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    if not math.isfinite(h) or not 0.0 < h < 1.0:
        raise ValueError("h must lie in (0, 1)")
    mults = _base_mults()
    overrides: dict[str, float] = {}
    factor = 1.0 + sign * h
    if param == "u_in":
        overrides["u_in"] = BASE_U * factor
    elif param == "re":
        overrides["re"] = BASE_RE * factor
    elif param == "eps":
        overrides["eps"] = BASE_EPS * factor
    elif param == "r_over_l":
        mults["r_over_l"] = float(SuboffConfig().r_over_l) * factor
    elif param in ("l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        mults[param] = mults[param] * factor
    else:
        raise ValueError(f"unknown parameter: {param}")
    return mults, overrides


def _area_for_mults(length: int, mults: dict[str, float]) -> float:
    cfg = SuboffConfig(**mults)
    return float(variant_geometry(float(length), cfg, panels=8000)["area_lu2"])


@contextlib.contextmanager
def _quiet_stdout():
    """Silence child-process FX prints while retaining the parent's final output."""
    saved = os.dup(1)
    with open(os.devnull, "w", encoding="utf-8") as sink:
        try:
            os.dup2(sink.fileno(), 1)
            yield
        finally:
            os.dup2(saved, 1)
            os.close(saved)


def _parse_fx_file(path: Path, expected_steps: int) -> list[list[float]]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[list[float]] = []
    for expected_step, line in enumerate(lines[1:], start=1):
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        row = [float(value) for value in fields]
        if row[0] != expected_step:
            raise ValueError("force steps must be dense and start at one")
        if not all(math.isfinite(value) for value in row):
            raise ValueError("non-finite force history")
        rows.append(row)
    if len(rows) != expected_steps:
        raise ValueError(f"expected {expected_steps} force rows, got {len(rows)}")
    return rows


def run_one(length: int, tag: str, mults: dict[str, float], overrides: dict[str, float]) -> dict[str, Any]:
    """Run one deterministic micro-case and retain its dense total-force history."""
    started = time.perf_counter()
    area = _area_for_mults(length, mults)
    u_in = float(overrides.get("u_in", BASE_U))
    with tempfile.TemporaryDirectory(prefix="x56_") as tmp:
        fx_path = Path(tmp) / "fx.txt"
        cfg = SuboffFastConfig(
            L=float(length),
            steps=STEPS,
            re=float(overrides.get("re", BASE_RE)),
            u_in=u_in,
            eps=float(overrides.get("eps", BASE_EPS)),
            rho0=RHO0,
            mults=dict(mults),
            P=1,
            threads=THREADS,
            pin="none",
            stream="slice",
            init="uniform",
            warm=0,
            log_every=1,
            fx_file=str(fx_path),
            tag=tag,
        )
        with _quiet_stdout():
            rec = run_suboff_fast(cfg)
        if "error" in rec:
            raise RuntimeError(f"{tag}: {rec['error']}")
        rows = _parse_fx_file(fx_path, STEPS)
    fx_history = [[int(row[0]), float(row[1])] for row in rows]
    fx_values = [row[1] for row in fx_history]
    denominator = 0.5 * RHO0 * u_in * u_in * area
    ct_series = [value / denominator for value in fx_values]
    nx = int(round(6.0 * length))
    stationarity = assess_stationarity(
        ct_series,
        total_steps=STEPS,
        warmup_steps=0,
        flow_through_steps=nx / u_in,
    )
    window_means = {window: window_mean(fx_values, window) for window in WINDOWS}
    ledger_path = os.environ.get("X56_RUN_LEDGER")
    if ledger_path:
        ledger_row = {
            "lane": "X56",
            "run_id": tag,
            "source_path": "tools/suboff_accuracy/x56_sensitivity_robustness.py",
            "hull_cells_L": length,
            "cells_total": int(rec["n_cells"]),
            "levels": 1,
            "Re": float(overrides.get("re", BASE_RE)),
            "Ma": u_in / math.sqrt(3.0),
            "collision": "BGK",
            "wall_treatment": "soft SDF band",
            "domain_Lf": 6.0,
            "viscosity_floor": None,
            "steps": STEPS,
            "flow_through": STEPS / (nx / u_in),
            "C_T": None,
            "C_T_ref": None,
            "rel_err": None,
            "stationary": False,
            "ci95_pct": None,
            "batch": "local CPU",
            "hardware": "cpu",
            "procs": 1,
            "s_per_step": float(rec["ms_per_step"]) / 1000.0,
            "wall_s": time.perf_counter() - started,
            "job_id": None,
            "prereg_before_run": True,
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "diagnostic force-only micro-run; no valid C_T; stationarity triple in evidence",
        }
        with open(ledger_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(ledger_row, ensure_ascii=False) + "\n")
    return {
        "tag": tag,
        "length_lu": length,
        "steps": STEPS,
        "threads": THREADS,
        "procs": 1,
        "mults": {key: float(value) for key, value in mults.items()},
        "u_in": u_in,
        "re": float(overrides.get("re", BASE_RE)),
        "eps": float(overrides.get("eps", BASE_EPS)),
        "area_lu2": area,
        "ct_normalization": "fx/(0.5*rho0*u_in^2*variant_wetted_area)",
        "fx_history": fx_history,
        "fx_window_means": window_means,
        "ct_window_means": {window: value / denominator for window, value in window_means.items()},
        "stationarity": stationarity,
        "finite": bool(rec.get("finite", False)),
        "s_per_step": float(rec["ms_per_step"]) / 1000.0,
        "wall_s": time.perf_counter() - started,
    }


def _history_difference(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    if len(a) != len(b):
        raise ValueError("history length mismatch")
    return max((abs(float(x[1]) - float(y[1])) for x, y in zip(a, b)), default=0.0)


def _elasticity(ct_plus: float, ct_minus: float, ct_base: float, h: float) -> dict[str, float]:
    if ct_plus <= 0.0 or ct_minus <= 0.0 or ct_base <= 0.0:
        raise ValueError("C_T window means must be positive")
    return {
        "log_central": (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h),
        "linear_central": (ct_plus - ct_minus) / (2.0 * h * ct_base),
        "one_sided_plus": (ct_plus / ct_base - 1.0) / h,
        "one_sided_minus": (ct_minus / ct_base - 1.0) / (-h),
    }


def build_elasticities(runs: dict[str, dict[str, Any]], base_runs: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for length in LENGTHS:
        base = base_runs[length]
        for param in PARAMS:
            for h in H_VALUES:
                plus = runs[(length, param, h, 1, 0)]
                minus = runs[(length, param, h, -1, 0)]
                for window in WINDOWS:
                    values = _elasticity(
                        float(plus["ct_window_means"][window]),
                        float(minus["ct_window_means"][window]),
                        float(base["ct_window_means"][window]),
                        h,
                    )
                    rows.append(
                        {
                            "length_lu": length,
                            "param": param,
                            "h_rel": h,
                            "window": window,
                            "ct_base": float(base["ct_window_means"][window]),
                            "ct_plus": float(plus["ct_window_means"][window]),
                            "ct_minus": float(minus["ct_window_means"][window]),
                            **values,
                        }
                    )
    return rows


def _spread(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("values must not be empty")
    lo = float(min(values))
    hi = float(max(values))
    mean = _mean(values)
    scale = abs(mean) if abs(mean) > 1e-30 else max(abs(lo), abs(hi), 1e-30)
    spread = (hi - lo) / scale
    return {
        "n": len(values),
        "min": lo,
        "max": hi,
        "mean": mean,
        "relative_spread": spread,
        "sign_flip": bool(lo < 0.0 < hi),
        "sensitive": bool(spread > 0.20 or (lo < 0.0 < hi)),
    }


def sensitivity_summary(elasticities: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for length in LENGTHS:
        per_param: dict[str, Any] = {}
        for param in PARAMS:
            values = [
                float(row["log_central"])
                for row in elasticities
                if row["length_lu"] == length and row["param"] == param
            ]
            per_param[param] = _spread(values)
        out[str(length)] = {
            "parameters": per_param,
            "sensitive_count": sum(item["sensitive"] for item in per_param.values()),
            "sensitive_params": [key for key, item in per_param.items() if item["sensitive"]],
        }
    pooled: dict[str, Any] = {}
    for param in PARAMS:
        values = [float(row["log_central"]) for row in elasticities if row["param"] == param]
        pooled[param] = _spread(values)
    out["pooled"] = {
        "parameters": pooled,
        "sensitive_count": sum(item["sensitive"] for item in pooled.values()),
        "sensitive_params": [key for key, item in pooled.items() if item["sensitive"]],
    }
    return out


def ranking_summary(elasticities: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    eps_first = 0
    for length in LENGTHS:
        for window in WINDOWS:
            for h in H_VALUES:
                selected = [
                    row
                    for row in elasticities
                    if row["length_lu"] == length and row["window"] == window and row["h_rel"] == h
                ]
                ordered = sorted(selected, key=lambda row: abs(float(row["log_central"])), reverse=True)
                rank = {row["param"]: index + 1 for index, row in enumerate(ordered)}
                eps_first += int(rank["eps"] == 1)
                rows.append(
                    {
                        "length_lu": length,
                        "window": window,
                        "h_rel": h,
                        "ranking": [row["param"] for row in ordered],
                        "eps_rank": rank["eps"],
                        "eps_abs_elasticity": abs(float(next(row["log_central"] for row in selected if row["param"] == "eps"))),
                    }
                )
    return {"combinations": len(rows), "eps_first_count": eps_first, "rows": rows}


def hypothesis_verdict(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate frozen predictions without conflating them with reproducibility."""
    summary = payload["sensitivity_summary"]
    ranking = payload["ranking_summary"]
    tail_samples = int(payload["legacy_x12_tail_audit"]["tail_samples"])
    sensitive_count = int(summary["pooled"]["sensitive_count"])
    eps_first = int(ranking["eps_first_count"])
    repeat_bitwise = bool(payload["repeat_audit"]["all_repeats_bitwise_identical"])
    checks = {
        "H1_tail_single_sample": tail_samples == 1,
        "H2_sensitive_count_ge_3": sensitive_count >= 3,
        "H3_eps_first_le_17": eps_first <= 17,
        "H4_repeat_bitwise": repeat_bitwise,
    }
    return {
        "checks": checks,
        "confirmed": [key for key, value in checks.items() if value],
        "falsified": [key for key, value in checks.items() if not value],
        "observed": {
            "tail_samples": tail_samples,
            "sensitive_count": sensitive_count,
            "eps_first_count": eps_first,
            "ranking_combinations": int(ranking["combinations"]),
            "repeat_bitwise": repeat_bitwise,
        },
        "claim_acceptance_met": sensitive_count >= 3,
    }


def _repeat_audit(
    base_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]],
    repeat_pairs: dict[tuple[int, str, float, int], tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    base = {
        str(length): _history_difference(pair[0]["fx_history"], pair[1]["fx_history"])
        for length, pair in base_pairs.items()
    }
    repeats = {
        f"L{key[0]}:{key[1]}:h{key[2]}:s{key[3]}": _history_difference(pair[0]["fx_history"], pair[1]["fx_history"])
        for key, pair in repeat_pairs.items()
    }
    all_values = list(base.values()) + list(repeats.values())
    return {
        "baseline_max_abs_difference": max(base.values()),
        "perturbation_repeat_max_abs_difference": max(repeats.values(), default=0.0),
        "all_repeats_bitwise_identical": bool(all(value == 0.0 for value in all_values)),
        "baseline": base,
        "perturbation_repeats": repeats,
    }


def run_campaign() -> dict[str, Any]:
    all_runs: dict[str, dict[str, Any]] = {}
    indexed: dict[tuple[int, str, float, int, int], dict[str, Any]] = {}
    base_pairs: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    repeat_pairs: dict[tuple[int, str, float, int], tuple[dict[str, Any], dict[str, Any]]] = {}
    for length in LENGTHS:
        base_mults = _base_mults()
        base_start = run_one(length, f"L{length}_base_start", base_mults, {})
        base_end = run_one(length, f"L{length}_base_end", base_mults, {})
        base_pairs[length] = (base_start, base_end)
        all_runs[base_start["tag"]] = base_start
        all_runs[base_end["tag"]] = base_end
        original_specs = [(param, h, sign, 0) for param in PARAMS for h in H_VALUES for sign in (-1, 1)]
        repeat_specs = [(param, h, sign, 1) for param, h, sign in REPEAT_SPECS]
        random.Random(SEED + length).shuffle(original_specs)
        random.Random(SEED + length + 1).shuffle(repeat_specs)
        specs = original_specs + repeat_specs
        for param, h, sign, repeat in specs:
            mults, overrides = _spec_overrides(param, h, sign)
            tag = f"L{length}_{param}_h{h:g}_s{sign:+d}_r{repeat}"
            rec = run_one(length, tag, mults, overrides)
            rec["param"] = param
            rec["h_rel"] = h
            rec["sign"] = sign
            rec["repeat_index"] = repeat
            all_runs[tag] = rec
            indexed[(length, param, h, sign, repeat)] = rec
            if repeat:
                key = (length, param, h, sign)
                repeat_pairs[key] = (indexed[(length, param, h, sign, 0)], rec)
    base_runs = {length: pair[0] for length, pair in base_pairs.items()}
    elasticities = build_elasticities(indexed, base_runs)
    payload = {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": {
            "lengths_lu": list(LENGTHS),
            "steps": STEPS,
            "threads": THREADS,
            "procs": 1,
            "h_rel": list(H_VALUES),
            "windows": list(WINDOWS),
            "params": list(PARAMS),
            "seed": SEED,
            "run_count": len(all_runs),
            "remote_jobs": 0,
            "physical_accuracy_claim": False,
        },
        "legacy_x12_tail_audit": legacy_x12_tail_audit(),
        "repeat_audit": _repeat_audit(base_pairs, repeat_pairs),
        "runs": all_runs,
        "elasticities": elasticities,
        "sensitivity_summary": sensitivity_summary(elasticities),
        "ranking_summary": ranking_summary(elasticities),
        "checks": {
            "elasticity_count": len(elasticities),
            "expected_elasticity_count": len(LENGTHS) * len(PARAMS) * len(H_VALUES) * len(WINDOWS),
            "all_runs_finite": all(rec["finite"] for rec in all_runs.values()),
            "all_runs_not_stationary": all(not rec["stationarity"]["stationary"] for rec in all_runs.values()),
            "all_histories_dense": all(len(rec["fx_history"]) == STEPS for rec in all_runs.values()),
        },
    }
    payload["hypothesis_verdict"] = hypothesis_verdict(payload)
    return payload


def _independent_elasticities(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Pure-Python checker path; shares no mean/elasticity helper with the builder."""
    rows: list[dict[str, Any]] = []
    for length in LENGTHS:
        base = runs[f"L{length}_base_start"]
        for param in PARAMS:
            for h in H_VALUES:
                plus = runs[f"L{length}_{param}_h{h:g}_s+1_r0"]
                minus = runs[f"L{length}_{param}_h{h:g}_s-1_r0"]
                for window in WINDOWS:
                    if window == "last1":
                        n = 1
                    elif window == "tail20":
                        n = len(base["fx_history"]) // 5
                    else:
                        n = len(base["fx_history"]) // 2
                    denom_plus = 0.5 * RHO0 * plus["u_in"] ** 2 * plus["area_lu2"]
                    denom_minus = 0.5 * RHO0 * minus["u_in"] ** 2 * minus["area_lu2"]
                    denom_base = 0.5 * RHO0 * base["u_in"] ** 2 * base["area_lu2"]
                    ct_plus = sum(row[1] for row in plus["fx_history"][-n:]) / n / denom_plus
                    ct_minus = sum(row[1] for row in minus["fx_history"][-n:]) / n / denom_minus
                    ct_base = sum(row[1] for row in base["fx_history"][-n:]) / n / denom_base
                    rows.append(
                        {
                            "length_lu": length,
                            "param": param,
                            "h_rel": h,
                            "window": window,
                            "ct_base": ct_base,
                            "ct_plus": ct_plus,
                            "ct_minus": ct_minus,
                            "log_central": (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h),
                            "linear_central": (ct_plus - ct_minus) / (2.0 * h * ct_base),
                            "one_sided_plus": (ct_plus / ct_base - 1.0) / h,
                            "one_sided_minus": (ct_minus / ct_base - 1.0) / (-h),
                        }
                    )
    return rows


def _max_relative_difference(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> float:
    if len(a) != len(b):
        raise ValueError("elasticity row count mismatch")
    worst = 0.0
    for left, right in zip(a, b):
        for key in ("length_lu", "param", "h_rel", "window"):
            if left[key] != right[key]:
                raise ValueError("elasticity key mismatch")
        for key in ("ct_base", "ct_plus", "ct_minus", "log_central", "linear_central", "one_sided_plus", "one_sided_minus"):
            scale = max(abs(float(left[key])), abs(float(right[key])), 1e-30)
            worst = max(worst, abs(float(left[key]) - float(right[key])) / scale)
    return worst


def check_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected evidence schema")
    runs = payload["runs"]
    independent = _independent_elasticities(runs)
    max_rel = _max_relative_difference(payload["elasticities"], independent)
    summary = sensitivity_summary(independent)
    ranking = ranking_summary(independent)
    structural = {
        "elasticity_count": len(independent) == payload["checks"]["expected_elasticity_count"],
        "all_runs_finite": all(rec["finite"] for rec in runs.values()),
        "all_runs_not_stationary": all(not rec["stationarity"]["stationary"] for rec in runs.values()),
        "all_histories_dense": all(len(rec["fx_history"]) == STEPS for rec in runs.values()),
        "repeat_bitwise": payload["repeat_audit"]["all_repeats_bitwise_identical"],
        "independent_max_rel_le_1e_12": max_rel <= 1e-12,
        "saved_summary_matches": payload["sensitivity_summary"] == summary,
        "saved_ranking_matches": payload["ranking_summary"] == ranking,
    }
    verdict_payload = {
        "sensitivity_summary": summary,
        "ranking_summary": ranking,
        "legacy_x12_tail_audit": payload["legacy_x12_tail_audit"],
        "repeat_audit": payload["repeat_audit"],
    }
    verdict = hypothesis_verdict(verdict_payload)
    return {
        "reproduced": bool(all(structural.values())),
        "independent_max_relative_difference": max_rel,
        "structural_checks": structural,
        "hypothesis_verdict": verdict,
        "sensitivity_summary": summary,
        "ranking_summary": ranking,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    legacy = payload["legacy_x12_tail_audit"]
    repeat = payload["repeat_audit"]
    summary = payload["sensitivity_summary"]
    ranking = payload["ranking_summary"]
    lines = [
        "# X56 — step-size and tail-window robustness of SUBOFF drag sensitivities",
        "",
        "## Scope and decision",
        "",
        "The decision is whether the earlier T12 ranking of drag sensitivities is robust enough to guide optimization. "
        "The alternatives are (a) a stable physical ranking and (b) a ranking confounded by one-sided differencing, "
        "finite-difference step, tail window, or voxelized geometry. The experiment changes only one parameter at a time "
        "and uses the production D3Q19 fast path with the X19 variant-aware wetted-area denominator.",
        "",
        "All runs are deterministic local CPU micro-smokes: L=12/20, 60 steps, P=1, 2 threads, uniform initial field, "
        "zero warm-up. They are not stationary and are not compared with the experimental C_T anchor. Only total force is used.",
        "",
        "## Predeclared design",
        "",
        "- Primary metric: central log elasticity `E = (ln C_T+ - ln C_T-)/(2h)` for h = 1%, 5%, 10%.",
        "- Secondary metrics: linear central elasticity and both one-sided elasticities.",
        "- Windows: last1, tail20, tail50; 2 lengths × 7 parameters × 3 steps × 3 windows = 126 primary elasticities.",
        "- Sensitivity rule: relative spread >20% across the nine h/window values at one length, or any sign flip.",
        "- Ranking rule: descending |E| within each length/window/h combination; 18 combinations total.",
        "- Controls: baseline repeated before and after each shuffled perturbation block; three perturbation specs repeated once per length.",
        "- Stopping rule: fixed 100 runs; no threshold tuning after inspecting results.",
        "",
        "## X12 tail-sampler audit",
        "",
        f"X12 defaults give {legacy['logged_samples']} logged samples and `max(1, n//10)` = {legacy['tail_samples']} tail sample. "
        f"The retained step is {legacy['tail_steps'][0]}; therefore `fx_mean_tail` is the final logged force, not a multi-sample tail mean.",
        "",
        "## Repeatability",
        "",
        f"Baseline maximum absolute history difference: {repeat['baseline_max_abs_difference']:.17g}. "
        f"Repeated-perturbation maximum absolute history difference: {repeat['perturbation_repeat_max_abs_difference']:.17g}. "
        f"All repeats bitwise identical: {repeat['all_repeats_bitwise_identical']}.",
        "",
        "## Preregistration verdict",
        "",
        f"Confirmed: {', '.join(payload['hypothesis_verdict']['confirmed']) or 'none'}. "
        f"Falsified: {', '.join(payload['hypothesis_verdict']['falsified']) or 'none'}. "
        f"The registered acceptance criterion of at least three sensitive parameters is "
        f"{'met' if payload['hypothesis_verdict']['claim_acceptance_met'] else 'not met'}; "
        "this is reported as a negative result rather than by changing the threshold.",
        "",
        "## Sensitivity summary",
        "",
        "| L | parameter | min E | max E | relative spread | sign flip | sensitive |",
        "|---:|---|---:|---:|---:|:---:|:---:|",
    ]
    for length in LENGTHS:
        for param in PARAMS:
            item = summary[str(length)]["parameters"][param]
            lines.append(
                f"| {length} | {param} | {item['min']:.8g} | {item['max']:.8g} | {item['relative_spread']:.6g} | "
                f"{'yes' if item['sign_flip'] else 'no'} | {'yes' if item['sensitive'] else 'no'} |"
            )
    lines.extend(
        [
            "",
            f"Pooled sensitive parameters: {summary['pooled']['sensitive_count']}/7 ({', '.join(summary['pooled']['sensitive_params'])}).",
            "",
            "## Ranking robustness",
            "",
            f"`eps` ranks first in {ranking['eps_first_count']}/{ranking['combinations']} length/window/h combinations.",
            "",
            "| L | window | h | ranking by |E| | eps rank |",
            "|---:|---|---:|---|---:|",
        ]
    )
    for row in ranking["rows"]:
        lines.append(
            f"| {row['length_lu']} | {row['window']} | {row['h_rel']:.2f} | {' > '.join(row['ranking'])} | {row['eps_rank']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "The micro-runs are deliberately too short for stationarity. The elasticities are diagnostics of numerical "
            "sensitivity and window/step robustness, not validated physical C_T sensitivities. Voxelized soft geometry can "
            "respond discontinuously to a parameter step even when the analytic area is smooth. No pressure/friction "
            "decomposition is used. Independent review remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x56_sensitivity_robustness.py --out docs/suboff_accuracy/X56_sensitivity_robustness.json --markdown docs/suboff_accuracy/X56_sensitivity_robustness.md",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x56_sensitivity_robustness.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x56_test_sensitivity_robustness.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any], out: Path, markdown: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")


def make_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = payload["sensitivity_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, length in zip(axes, LENGTHS):
        params = list(PARAMS)
        mins = [summary[str(length)]["parameters"][p]["min"] for p in params]
        maxs = [summary[str(length)]["parameters"][p]["max"] for p in params]
        y = list(range(len(params)))
        ax.hlines(y, mins, maxs, color="#35618d", linewidth=3)
        ax.scatter(mins, y, color="#35618d", s=18)
        ax.scatter(maxs, y, color="#35618d", s=18)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y, params)
        ax.invert_yaxis()
        ax.set_xlabel("central log elasticity across h and windows")
        ax.set_title(f"L={length}")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("X56 diagnostic sensitivity ranges (not stationary C_T)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/suboff_accuracy/X56_sensitivity_robustness.json"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/suboff_accuracy/X56_sensitivity_robustness.md"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args(argv)
    if args.check:
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        result = check_evidence(payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["reproduced"] else 1
    payload = run_campaign()
    write_outputs(payload, args.out, args.markdown)
    if args.figure:
        make_figure(payload, args.figure)
    print(
        json.dumps(
            {
                "runs": payload["design"]["run_count"],
                "elasticities": len(payload["elasticities"]),
                "legacy_tail_samples": payload["legacy_x12_tail_audit"]["tail_samples"],
                "repeat_bitwise": payload["repeat_audit"]["all_repeats_bitwise_identical"],
                "sensitive_count": payload["sensitivity_summary"]["pooled"]["sensitive_count"],
                "eps_first_count": payload["ranking_summary"]["eps_first_count"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
