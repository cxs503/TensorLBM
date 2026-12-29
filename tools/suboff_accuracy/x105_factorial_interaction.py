"""X105: factorial interaction audit of SUBOFF drag sensitivities.

This is a deterministic container micro-smoke on the production D3Q19 fast
path.  Every run is far shorter than one flow-through and is reported as
``not_stationary``.  The audit asks whether one-at-a-time (OAT) main effects
add when four parameters are perturbed jointly; it does not make a physical
C_T or experimental-accuracy claim.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tensorlbm.suboff_cad import SuboffConfig  # noqa: E402
from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffFastConfig, run_suboff_fast  # noqa: E402
from tools.suboff_accuracy.x19_variant_sensitivity import variant_geometry  # noqa: E402
from tools.suboff_accuracy.x53_stationarity_audit import assess_stationarity  # noqa: E402

SCHEMA = "suboff-acc/x105-factorial-interaction/v1"
ARCHIVE_SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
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
ARCHIVE_PATH = _ROOT / "docs" / "suboff_accuracy" / "X56_sensitivity_robustness.json"
DEFAULT_OUTPUT = _ROOT / "docs" / "suboff_accuracy" / "X105_factorial_interaction.json"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return float(sum(values) / len(values))


def window_indices(n_samples: int, window: str) -> slice:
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


def coded_corners(params: Sequence[str] = PARAMS) -> list[dict[str, int]]:
    """Return the complete 2^k design in deterministic lexicographic order."""
    if not params or len(set(params)) != len(params):
        raise ValueError("params must be non-empty and unique")
    return [dict(zip(params, signs)) for signs in itertools.product((-1, 1), repeat=len(params))]


def control_corners(params: Sequence[str] = PARAMS) -> list[dict[str, int]]:
    """Return the all-zero baseline and all one-factor coded controls."""
    rows = [{param: 0 for param in params}]
    for param in params:
        for sign in (-1, 1):
            code = {key: 0 for key in params}
            code[param] = sign
            rows.append(code)
    return rows


def _base_mults() -> dict[str, float]:
    return {key: float(value) for key, value in BASE_MULTS.items()}


def _overrides_for_code(code: dict[str, int], h: float = H_REL) -> tuple[dict[str, float], dict[str, float]]:
    if set(code) != set(PARAMS):
        raise ValueError("code must contain exactly the four declared parameters")
    values = list(code.values())
    if any(value not in (-1, 0, 1) or isinstance(value, bool) for value in values):
        raise ValueError("coded values must be -1, 0, or +1")
    active = sum(value != 0 for value in values)
    if active not in (0, 1, len(values)):
        raise ValueError("zeros are allowed only for the baseline or one-factor controls")
    if not math.isfinite(h) or not 0.0 < h < 1.0:
        raise ValueError("h must lie in (0, 1)")
    mults = _base_mults()
    overrides: dict[str, float] = {}
    for param, sign in code.items():
        if sign == 0:
            continue
        factor = 1.0 + sign * h
        if param == "u_in":
            overrides["u_in"] = BASE_U * factor
        elif param == "re":
            overrides["re"] = BASE_RE * factor
        elif param == "eps":
            overrides["eps"] = BASE_EPS * factor
        elif param == "r_over_l":
            mults["r_over_l"] = float(SuboffConfig().r_over_l) * factor
        else:  # pragma: no cover - guarded by the exact-key check above
            raise ValueError(f"unknown parameter: {param}")
    return mults, overrides


def _area_for_mults(length: int, mults: dict[str, float]) -> float:
    cfg = SuboffConfig(**mults)
    return float(variant_geometry(float(length), cfg, panels=8000)["area_lu2"])


@contextlib.contextmanager
def _quiet_stdout():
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


def _tag(length: int, code: dict[str, int]) -> str:
    active = [f"{param}_{'p' if sign > 0 else 'm'}{int(H_REL * 100):02d}" for param, sign in code.items() if sign]
    return f"L{length}_" + ("__".join(active) if active else "base")


def run_one(length: int, code: dict[str, int], order_index: int) -> dict[str, Any]:
    """Run one coded corner and retain its dense total-force history."""
    started = time.perf_counter()
    mults, overrides = _overrides_for_code(code)
    area = _area_for_mults(length, mults)
    u_in = float(overrides.get("u_in", BASE_U))
    tag = _tag(length, code)
    with tempfile.TemporaryDirectory(prefix="x105_") as tmp:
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
    ftt_steps = nx / u_in
    stationarity = assess_stationarity(
        ct_series,
        total_steps=STEPS,
        warmup_steps=0,
        flow_through_steps=ftt_steps,
    )
    date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wall_s = time.perf_counter() - started
    result = {
        "tag": tag,
        "order_index": order_index,
        "length_lu": length,
        "steps": STEPS,
        "threads": THREADS,
        "procs": 1,
        "code": dict(code),
        "mults": dict(mults),
        "u_in": u_in,
        "re": float(overrides.get("re", BASE_RE)),
        "eps": float(overrides.get("eps", BASE_EPS)),
        "area_lu2": area,
        "ct_normalization": "fx/(0.5*rho0*u_in^2*variant_wetted_area)",
        "fx_history": fx_history,
        "fx_window_means": {window: window_mean(fx_values, window) for window in WINDOWS},
        "ct_window_means": {
            window: window_mean(ct_series, window) for window in WINDOWS
        },
        "stationarity": stationarity,
        "finite": bool(all(math.isfinite(value) for value in fx_values + ct_series)),
        "s_per_step": float(rec["ms_per_step"]) / 1000.0,
        "wall_s": wall_s,
        "cells_total": int(rec["n_cells"]),
        "date": date,
    }
    result["ledger_row"] = {
        "lane": "X105",
        "run_id": tag,
        "source_path": "tools/suboff_accuracy/x105_factorial_interaction.py",
        "hull_cells_L": length,
        "cells_total": int(rec["n_cells"]),
        "levels": 1,
        "Re": result["re"],
        "Ma": u_in / math.sqrt(3.0),
        "collision": "BGK",
        "wall_treatment": "soft SDF band",
        "domain_Lf": 6.0,
        "viscosity_floor": None,
        "steps": STEPS,
        "flow_through": STEPS / ftt_steps,
        "C_T": None,
        "C_T_ref": None,
        "rel_err": None,
        "stationary": False,
        "ci95_pct": None,
        "batch": "local CPU",
        "hardware": "cpu",
        "procs": 1,
        "s_per_step": result["s_per_step"],
        "wall_s": wall_s,
        "job_id": None,
        "prereg_before_run": True,
        "date": date,
        "note": "diagnostic factorial micro-run; no valid C_T; stationarity triple in evidence",
    }
    return result


def _archive_control_tag(length: int, param: str | None, sign: int | None) -> str:
    if param is None:
        return f"L{length}_base_start"
    return f"L{length}_{param}_h{H_REL:g}_s{sign:+d}_r0"


def compare_controls(runs: dict[str, dict[str, Any]], archive: dict[str, Any]) -> dict[str, Any]:
    """Compare all baseline and one-factor corners with the X56 archive."""
    rows: list[dict[str, Any]] = []
    for length in LENGTHS:
        base = runs[_tag(length, {param: 0 for param in PARAMS})]
        archive_tag = _archive_control_tag(length, None, None)
        expected = archive["runs"][archive_tag]["fx_history"]
        rows.append(
            {
                "length_lu": length,
                "param": None,
                "sign": None,
                "run_tag": base["tag"],
                "archive_tag": archive_tag,
                "bitwise_identical": base["fx_history"] == expected,
                "max_abs_fx_difference": max(
                    abs(a[1] - b[1]) for a, b in zip(base["fx_history"], expected)
                ),
            }
        )
        for param in PARAMS:
            for sign in (-1, 1):
                code = {key: 0 for key in PARAMS}
                code[param] = sign
                rec = runs[_tag(length, code)]
                archive_tag = _archive_control_tag(length, param, sign)
                expected = archive["runs"][archive_tag]["fx_history"]
                rows.append(
                    {
                        "length_lu": length,
                        "param": param,
                        "sign": sign,
                        "run_tag": rec["tag"],
                        "archive_tag": archive_tag,
                        "bitwise_identical": rec["fx_history"] == expected,
                        "max_abs_fx_difference": max(
                            abs(a[1] - b[1]) for a, b in zip(rec["fx_history"], expected)
                        ),
                    }
                )
    return {
        "expected": 18,
        "observed": len(rows),
        "bitwise_identical_count": sum(row["bitwise_identical"] for row in rows),
        "all_bitwise_identical": all(row["bitwise_identical"] for row in rows),
        "max_abs_fx_difference": max(row["max_abs_fx_difference"] for row in rows),
        "rows": rows,
    }


def factorial_effects(
    runs: dict[str, dict[str, Any]], length: int, window: str
) -> dict[str, Any]:
    """Compute half-difference main effects and pairwise interaction coefficients."""
    corners = coded_corners()
    y = {
        tuple(code[param] for param in PARAMS): math.log(
            runs[_tag(length, code)]["ct_window_means"][window]
        )
        for code in corners
    }
    if any(not math.isfinite(value) for value in y.values()):
        raise ValueError("log response must be finite")
    main = {
        param: sum(code[param] * y[tuple(code[p] for p in PARAMS)] for code in corners) / 16.0
        for param in PARAMS
    }
    interactions: dict[str, float] = {}
    for first, second in PAIRS:
        interactions[f"{first}*{second}"] = sum(
            code[first] * code[second] * y[tuple(code[p] for p in PARAMS)]
            for code in corners
        ) / 16.0
    intercept = sum(y.values()) / 16.0
    first_order_residuals = []
    full_residuals = []
    for code in corners:
        key = tuple(code[param] for param in PARAMS)
        first_order = intercept + sum(main[param] * code[param] for param in PARAMS)
        full = first_order + sum(
            interactions[f"{first}*{second}"] * code[first] * code[second]
            for first, second in PAIRS
        )
        first_order_residuals.append(y[key] - first_order)
        full_residuals.append(y[key] - full)
    ratios = {
        name: abs(value) / max(abs(main[name.split("*")[0]]), abs(main[name.split("*")[1]]))
        for name, value in interactions.items()
    }
    ordered_main = sorted(PARAMS, key=lambda param: abs(main[param]), reverse=True)
    return {
        "length_lu": length,
        "window": window,
        "response": "log(ct_window_mean)",
        "intercept": intercept,
        "main_effects": main,
        "main_effect_ranking": ordered_main,
        "interactions": interactions,
        "interaction_ratios": ratios,
        "max_interaction_ratio": max(ratios.values()),
        "max_interaction_pair": max(ratios, key=ratios.get),
        "interaction_gate": INTERACTION_RATIO_GATE,
        "interaction_gate_pass": max(ratios.values()) <= INTERACTION_RATIO_GATE,
        "first_order_max_abs_residual": max(abs(value) for value in first_order_residuals),
        "first_order_rmse": math.sqrt(sum(value * value for value in first_order_residuals) / 16.0),
        "full_model_max_abs_residual": max(abs(value) for value in full_residuals),
        "full_model_rmse": math.sqrt(sum(value * value for value in full_residuals) / 16.0),
    }


def build_effects(runs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [factorial_effects(runs, length, window) for length in LENGTHS for window in WINDOWS]


def compare_main_effects_to_archive(
    effects: Sequence[dict[str, Any]], archive: dict[str, Any]
) -> dict[str, Any]:
    """Compare factorial main-effect slopes with X56 OAT central elasticities."""
    index = {
        (row["length_lu"], row["param"], row["h_rel"], row["window"]): row["log_central"]
        for row in archive["elasticities"]
    }
    rows: list[dict[str, Any]] = []
    for effect in effects:
        for param, coefficient in effect["main_effects"].items():
            oat = float(index[(effect["length_lu"], param, H_REL, effect["window"])])
            factorial = coefficient / H_REL
            rows.append(
                {
                    "length_lu": effect["length_lu"],
                    "window": effect["window"],
                    "param": param,
                    "x56_oat_log_central": oat,
                    "factorial_main_effect_slope": factorial,
                    "difference": factorial - oat,
                    "relative_difference": abs(factorial - oat) / max(abs(oat), 1e-30),
                }
            )
    return {
        "count": len(rows),
        "max_abs_difference": max(abs(row["difference"]) for row in rows),
        "max_relative_difference": max(row["relative_difference"] for row in rows),
        "rows": rows,
    }


def hypothesis_verdict(effects: Sequence[dict[str, Any]], controls: dict[str, Any]) -> dict[str, Any]:
    gate_results = {f"L{row['length_lu']}:{row['window']}": row["interaction_gate_pass"] for row in effects}
    worst = max(effects, key=lambda row: row["max_interaction_ratio"])
    controls_pass = bool(controls["all_bitwise_identical"])
    gates_pass = all(gate_results.values())
    return {
        "hypothesis": "first-order additivity at h=5%",
        "gate": INTERACTION_RATIO_GATE,
        "gate_results": gate_results,
        "all_interaction_gates_pass": gates_pass,
        "max_interaction_ratio": worst["max_interaction_ratio"],
        "worst_group": f"L{worst['length_lu']}:{worst['window']}",
        "controls_all_bitwise_identical": controls_pass,
        "controls_bitwise_identical_count": controls["bitwise_identical_count"],
        "controls_expected": controls["expected"],
        "claim_acceptance_met": controls_pass,
        "hypothesis_supported": bool(controls_pass and gates_pass),
        "hypothesis_falsified": bool(controls_pass and not gates_pass),
        "adjudication_status": (
            "not_adjudicable_control_failure" if not controls_pass else ("supported" if gates_pass else "falsified")
        ),
    }


def build_payload(
    runs: dict[str, dict[str, Any]], run_order: Sequence[str], archive: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Assemble and adjudicate a complete campaign from raw run records."""
    if archive is None:
        archive = json.loads(ARCHIVE_PATH.read_text(encoding="utf-8"))
    if archive.get("schema") != ARCHIVE_SCHEMA:
        raise ValueError("unexpected X56 archive schema")
    controls = compare_controls(runs, archive)
    effects = build_effects(runs)
    oat_consistency = compare_main_effects_to_archive(effects, archive)
    verdict = hypothesis_verdict(effects, controls)
    payload = {
        "schema": SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "design": {
            "lengths_lu": list(LENGTHS),
            "steps": STEPS,
            "threads": THREADS,
            "procs": 1,
            "h_rel": H_REL,
            "params": list(PARAMS),
            "pairs": [list(pair) for pair in PAIRS],
            "windows": list(WINDOWS),
            "seed": SEED,
            "run_count": len(runs),
            "factorial_run_count": 32,
            "baseline_run_count": 2,
            "single_factor_control_count": 16,
            "remote_jobs": 0,
            "physical_accuracy_claim": False,
            "response": "log(ct_window_mean)",
            "main_effect_definition": "half difference of coded +1/-1 means",
            "interaction_definition": "four-corner coefficient in the coded factorial model",
            "interaction_ratio_definition": "abs(I_ij)/max(abs(b_i),abs(b_j))",
        },
        "provenance": {
            "script_sha256": _sha256_text(Path(__file__).read_text(encoding="utf-8")),
            "x56_archive": "docs/suboff_accuracy/X56_sensitivity_robustness.json",
            "x56_archive_sha256": _sha256_file(ARCHIVE_PATH),
            "x56_archive_schema": ARCHIVE_SCHEMA,
        },
        "run_order": run_order,
        "runs": runs,
        "controls": controls,
        "effects": effects,
        "oat_consistency": oat_consistency,
        "hypothesis_verdict": verdict,
        "checks": {
            "run_count": len(runs),
            "expected_run_count": 50,
            "factorial_run_count": sum(
                all(value != 0 for value in rec["code"].values()) for rec in runs.values()
            ),
            "expected_factorial_run_count": 32,
            "baseline_run_count": sum(not any(rec["code"].values()) for rec in runs.values()),
            "expected_baseline_run_count": 2,
            "single_factor_control_count": sum(
                sum(value != 0 for value in rec["code"].values()) == 1 for rec in runs.values()
            ),
            "expected_single_factor_control_count": 16,
            "all_runs_finite": all(rec["finite"] for rec in runs.values()),
            "all_runs_not_stationary": all(
                rec["stationarity"]["stationarity_verdict"] == "not_stationary"
                for rec in runs.values()
            ),
            "all_histories_dense": all(len(rec["fx_history"]) == STEPS for rec in runs.values()),
            "main_effect_count": sum(len(row["main_effects"]) for row in effects),
            "expected_main_effect_count": 24,
            "interaction_count": sum(len(row["interactions"]) for row in effects),
            "expected_interaction_count": 36,
            "oat_consistency_count": oat_consistency["count"],
            "expected_oat_consistency_count": 24,
            "controls_bitwise_identical": controls["all_bitwise_identical"],
        },
        "ledger_rows": [runs[tag]["ledger_row"] for tag in run_order],
    }
    return payload


def run_campaign() -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    run_order: list[str] = []
    for length in LENGTHS:
        controls = control_corners()
        random.Random(SEED + length + 100).shuffle(controls)
        for order_index, code in enumerate(controls):
            rec = run_one(length, code, order_index)
            runs[rec["tag"]] = rec
            run_order.append(rec["tag"])
            print(f"completed {rec['tag']} ({len(runs)}/50)", flush=True)
        corners = coded_corners()
        random.Random(SEED + length).shuffle(corners)
        for order_index, code in enumerate(corners, start=len(controls)):
            rec = run_one(length, code, order_index)
            runs[rec["tag"]] = rec
            run_order.append(rec["tag"])
            print(f"completed {rec['tag']} ({len(runs)}/50)", flush=True)
    return build_payload(runs, run_order)


def validate_evidence(
    payload: dict[str, Any],
    *,
    archive_path: Path = ARCHIVE_PATH,
    script_path: Path | None = None,
) -> list[str]:
    problems: list[str] = []
    if payload.get("schema") != SCHEMA:
        problems.append("schema")
    design = payload.get("design", {})
    if design.get("run_count") != 50 or design.get("steps") != STEPS:
        problems.append("design_count_or_steps")
    if (
        design.get("factorial_run_count") != 32
        or design.get("baseline_run_count") != 2
        or design.get("single_factor_control_count") != 16
    ):
        problems.append("design_factorial_baseline_or_control_count")
    if design.get("params") != list(PARAMS) or design.get("windows") != list(WINDOWS):
        problems.append("design_params_or_windows")
    runs = payload.get("runs", {})
    expected_tags = {
        _tag(length, code)
        for length in LENGTHS
        for code in [*control_corners(), *coded_corners()]
    }
    if set(runs) != expected_tags:
        problems.append("run_tags")
    for tag, rec in runs.items():
        if rec.get("finite") is not True:
            problems.append(f"nonfinite:{tag}")
        if rec.get("stationarity", {}).get("stationarity_verdict") != "not_stationary":
            problems.append(f"stationary:{tag}")
        if len(rec.get("fx_history", [])) != STEPS:
            problems.append(f"history_length:{tag}")
        if rec.get("steps") != STEPS:
            problems.append(f"steps:{tag}")
    controls = payload.get("controls", {})
    if controls.get("expected") != 18 or controls.get("observed") != 18:
        problems.append("control_count")
    if controls.get("bitwise_identical_count") != 18 or controls.get("all_bitwise_identical") is not True:
        problems.append("control_reproduction")
    effects = payload.get("effects", [])
    if len(effects) != 6:
        problems.append("effect_group_count")
    if sum(len(row.get("main_effects", {})) for row in effects) != 24:
        problems.append("main_effect_count")
    if sum(len(row.get("interactions", {})) for row in effects) != 36:
        problems.append("interaction_count")
    for row in effects:
        ratios = row.get("interaction_ratios", {})
        if len(ratios) != 6:
            problems.append(f"ratio_count:L{row.get('length_lu')}:{row.get('window')}")
            continue
        expected_pass = max(ratios.values()) <= INTERACTION_RATIO_GATE
        if row.get("interaction_gate_pass") is not expected_pass:
            problems.append(f"gate_semantics:L{row.get('length_lu')}:{row.get('window')}")
    verdict = payload.get("hypothesis_verdict", {})
    expected_claim = controls.get("all_bitwise_identical") is True
    if verdict.get("claim_acceptance_met") is not expected_claim:
        problems.append("verdict_semantics")
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    if payload.get("provenance", {}).get("x56_archive_sha256") != _sha256_file(archive_path):
        problems.append("archive_hash")
    if runs:
        try:
            recomputed_controls = compare_controls(runs, archive)
            if controls != recomputed_controls:
                problems.append("controls_recompute")
            recomputed_effects = build_effects(runs)
            if effects != recomputed_effects:
                problems.append("effects_recompute")
            recomputed_oat = compare_main_effects_to_archive(recomputed_effects, archive)
            if payload.get("oat_consistency") != recomputed_oat:
                problems.append("oat_consistency_recompute")
            recomputed_verdict = hypothesis_verdict(recomputed_effects, recomputed_controls)
            if verdict != recomputed_verdict:
                problems.append("verdict_recompute")
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(f"recompute:{type(exc).__name__}")
    run_order = payload.get("run_order", [])
    if len(run_order) != 50 or set(run_order) != set(runs):
        problems.append("run_order")
    ledger_rows = payload.get("ledger_rows", [])
    if run_order and ledger_rows != [runs[tag].get("ledger_row") for tag in run_order if tag in runs]:
        problems.append("ledger_rows")
    checks = payload.get("checks", {})
    expected_checks = {
        "run_count": 50,
        "expected_run_count": 50,
        "factorial_run_count": 32,
        "expected_factorial_run_count": 32,
        "baseline_run_count": 2,
        "expected_baseline_run_count": 2,
        "single_factor_control_count": 16,
        "expected_single_factor_control_count": 16,
        "all_runs_finite": True,
        "all_runs_not_stationary": True,
        "all_histories_dense": True,
        "main_effect_count": 24,
        "expected_main_effect_count": 24,
        "interaction_count": 36,
        "expected_interaction_count": 36,
        "oat_consistency_count": 24,
        "expected_oat_consistency_count": 24,
        "controls_bitwise_identical": True,
    }
    for key, expected in expected_checks.items():
        if checks.get(key) != expected:
            problems.append(f"check:{key}")
    if script_path is not None:
        if payload.get("provenance", {}).get("script_sha256") != _sha256_text(
            script_path.read_text(encoding="utf-8")
        ):
            problems.append("script_hash")
    return problems


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run 32 factorial corners, 16 one-factor controls, and 2 baselines")
    mode.add_argument("--check", action="store_true", help="validate committed evidence")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.run:
        payload = run_campaign()
        _write_json(args.output, payload)
        problems = validate_evidence(payload, script_path=Path(__file__))
        summary = {
            "output": str(args.output.relative_to(_ROOT)) if args.output.is_relative_to(_ROOT) else str(args.output),
            "checks": payload["checks"],
            "controls": {
                key: payload["controls"][key]
                for key in ("expected", "observed", "bitwise_identical_count", "all_bitwise_identical", "max_abs_fx_difference")
            },
            "hypothesis_verdict": payload["hypothesis_verdict"],
            "problems": problems,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not problems else 1
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    problems = validate_evidence(payload, script_path=Path(__file__))
    print(json.dumps({"ok": not problems, "problems": problems}, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
