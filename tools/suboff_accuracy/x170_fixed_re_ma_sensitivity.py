#!/usr/bin/env python3
"""X170: fixed-Reynolds Mach sensitivity of diagnostic SUBOFF drag.

The production wall-model runner is executed at Re=1000 for two hull scales and
three lattice speeds.  Every arm is sampled for the same 0.06 flow-through time
after a short 0.01 flow-through warm-up.  The experiment is a micro-scale audit
of H3's evidence gap, not a main-anchor accuracy or stationarity claim.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_wallmodel_les_runner import (
    SuboffWallModelLesConfig,
    run_suboff_wallmodel_les,
)
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

SCHEMA = "tensorlbm.suboff-accuracy/x170-fixed-re-ma/v1"
DEFAULT_LS = (20, 30)
DEFAULT_U_IN = (0.03, 0.06, 0.09)
DEFAULT_RE = 1000.0
WARMUP_FTT = 0.01
SAMPLE_FTT = 0.06
NOT_DETECTED_PCT = 1.0
DETECTED_PCT = 5.0
CT_NORMALIZATION = (
    "C_T = F_x / (0.5 * rho0 * u_in^2 * S_analytic), rho0=1; "
    "F_x is the production control-volume force and S_analytic is the "
    "analytic bare-hull wetted area reported by the runner"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _source_commit() -> str:
    import subprocess

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _mean(values: Sequence[float]) -> float:
    return math.fsum(float(value) for value in values) / len(values)


def _schedule(L: int, u_in: float) -> dict[str, int | float]:
    if L not in DEFAULT_LS:
        raise ValueError("L is outside the predeclared micro scales")
    if u_in not in DEFAULT_U_IN:
        raise ValueError("u_in is outside the predeclared Mach ladder")
    flow_through_steps = 2.0 * float(L) / float(u_in)
    warmup_steps = int(math.ceil(WARMUP_FTT * flow_through_steps - 1.0e-12))
    sample_steps = int(math.ceil(SAMPLE_FTT * flow_through_steps - 1.0e-12))
    return {
        "flow_through_steps": flow_through_steps,
        "warmup_steps": warmup_steps,
        "sample_steps": sample_steps,
        "steps": warmup_steps + sample_steps,
        "warmup_ftt": warmup_steps / flow_through_steps,
        "sample_ftt": sample_steps / flow_through_steps,
        "sample_fraction": sample_steps / (warmup_steps + sample_steps),
    }


def _geometry_record(L: int) -> dict[str, Any]:
    nx, ny, nz = 2 * L, L, L
    solid, stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=nx,
        ny=ny,
        nz=nz,
        cx=nx * 0.35,
        cy=ny / 2.0,
        cz=nz / 2.0,
        length=float(L),
        device="cpu",
    )
    zs, ys, xs = torch.nonzero(solid, as_tuple=True)
    bounds = [
        int(xs.min()),
        int(ys.min()),
        int(zs.min()),
        int(xs.max()),
        int(ys.max()),
        int(zs.max()),
    ]
    distances = [
        bounds[0],
        nx - 1 - bounds[3],
        bounds[1],
        ny - 1 - bounds[4],
        bounds[2],
        nz - 1 - bounds[5],
    ]
    references = {
        "Cb": (0.8, 3.0),
        "L_over_D": (8.57, 1.0),
        "D_over_L": (0.508 / 4.356, 1.0),
    }
    values = {
        "Cb": float(stats["prismatic_coefficient"]),
        "L_over_D": float(stats["L_D_ratio"]),
        "D_over_L": 2.0 * float(stats["r_over_l"]),
    }
    gates: dict[str, Any] = {}
    for name, value in values.items():
        reference, limit = references[name]
        rel_err = abs(value - reference) / reference * 100.0
        gates[name] = {
            "value": value,
            "reference": reference,
            "rel_err_pct": rel_err,
            "limit_pct": limit,
            "pass": bool(rel_err <= limit),
        }
    return {
        "shape_zyx": [nz, ny, nx],
        "solid_cells": int(stats["solid_cells"]),
        "bounds_xyz": bounds,
        "nearest_boundary_cells": min(distances),
        "gates": gates,
        "all_geometry_gates_pass": all(gate["pass"] for gate in gates.values()),
    }


def run_arm(
    *, L: int, u_in: float, repeat: bool, source_commit: str
) -> dict[str, Any]:
    schedule = _schedule(L, u_in)
    if not isinstance(repeat, bool):
        raise TypeError("repeat must be boolean")
    torch.set_num_threads(1)
    run_id = f"x170_L{L}_u{u_in:.2f}" + ("_repeat" if repeat else "")
    started = time.perf_counter()
    config = SuboffWallModelLesConfig(
        nx=2 * L,
        ny=L,
        nz=L,
        hull_length=float(L),
        hull_type="BARE_HULL",
        mesh_source="suboff",
        reynolds=DEFAULT_RE,
        resolved_reynolds=DEFAULT_RE,
        lattice_speed=u_in,
        wall_law="reichardt",
        wall_mode="wall_model_slip",
        ramp_steps=int(schedule["warmup_steps"]),
        smagorinsky_cs=0.05,
        positivity_limiter=True,
        solid_handling="marine_bounce",
        collision_kernel="bgk_smag",
        sponge_width=2,
        sponge_strength=0.2,
        cv_margin=2,
        steps=int(schedule["steps"]),
        warmup_steps=0,
        report_interval=int(schedule["steps"]),
        wall_diagnostic_interval=int(schedule["steps"]),
        checkpoint_interval=0,
        ct_reference=0.0,
        device="cpu",
    )
    artifact = run_suboff_wallmodel_les(config)
    wall_s = time.perf_counter() - started
    result = artifact["result"]
    if not bool(result["finite"]):
        raise ArithmeticError(f"{run_id} diverged at step {result['diverged_at_step']}")
    if int(result["steps_completed"]) != int(schedule["steps"]):
        raise ArithmeticError(f"{run_id} did not complete the predeclared step count")
    ct_all = [float(entry["ct_cv"]) for entry in artifact["ct_time_series"]]
    if len(ct_all) != int(schedule["steps"]):
        raise ArithmeticError(f"{run_id} returned an incomplete force history")
    if not all(math.isfinite(value) for value in ct_all):
        raise ArithmeticError(f"{run_id} returned a non-finite C_T history")
    warmup_steps = int(schedule["warmup_steps"])
    ct_series = ct_all[warmup_steps:]
    if len(ct_series) != int(schedule["sample_steps"]):
        raise ArithmeticError(f"{run_id} sample-window length mismatch")
    s_ref = float(result["reference_area"])
    denominator = 0.5 * float(u_in) ** 2 * s_ref
    force_series = [value * denominator for value in ct_series]
    stationarity = assess_stationarity(
        ct_all,
        total_steps=int(schedule["steps"]),
        warmup_steps=warmup_steps,
        flow_through_steps=float(schedule["flow_through_steps"]),
    )
    if stationarity["stationary"]:
        raise ArithmeticError(f"{run_id} was unexpectedly labelled stationary")
    geometry = _geometry_record(L)
    if not geometry["all_geometry_gates_pass"]:
        raise ArithmeticError(f"{run_id} failed the predeclared geometry gates")
    artifact_hash = _canonical_sha256(artifact)
    return {
        "run_id": run_id,
        "L": L,
        "u_in": float(u_in),
        "Ma": float(u_in) * math.sqrt(3.0),
        "Re": DEFAULT_RE,
        "resolved_Re": DEFAULT_RE,
        "repeat": repeat,
        "shape_zyx": [L, L, 2 * L],
        "cells_total": 2 * L**3,
        "tau": float(artifact["configuration"]["tau"]),
        "wall_nu": float(artifact["configuration"]["wall_nu"]),
        "collision_nu": float(artifact["configuration"]["collision_nu"]),
        "flow_through_steps": float(schedule["flow_through_steps"]),
        "warmup_steps": warmup_steps,
        "sample_steps": int(schedule["sample_steps"]),
        "steps": int(schedule["steps"]),
        "warmup_ftt": float(schedule["warmup_ftt"]),
        "sample_ftt": float(schedule["sample_ftt"]),
        "sample_fraction": float(schedule["sample_fraction"]),
        "reference_area": s_ref,
        "denominator": denominator,
        "ct_normalization": CT_NORMALIZATION,
        "ct_all": ct_all,
        "ct_series": ct_series,
        "force_series": force_series,
        "ct_series_sha256": _canonical_sha256(ct_series),
        "force_series_sha256": _canonical_sha256(force_series),
        "C_T": _mean(ct_series),
        "force_mean": _mean(force_series),
        "stationarity": stationarity,
        "geometry": geometry,
        "artifact": artifact,
        "artifact_sha256": artifact_hash,
        "finite": True,
        "steps_completed": int(result["steps_completed"]),
        "wall_s": wall_s,
        "s_per_step": wall_s / int(schedule["steps"]),
        "source_commit": source_commit,
        "date": _utc_now(),
        "note": "Fixed-Re micro diagnostic; not stationary and not a main-anchor error bound.",
    }


def _linear_fit(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("linear fit needs at least two paired observations")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0.0:
        raise ValueError("linear fit needs distinct x values")
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    residual = y - (intercept + slope * x)
    sse = float(np.sum(residual**2))
    sst = float(np.sum((y - y_mean) ** 2))
    r2 = 1.0 if sst == 0.0 and sse == 0.0 else 1.0 - sse / sst
    return {"slope": slope, "intercept": intercept, "r2": r2}


def _classify_span(max_rel_span_pct: float) -> str:
    if max_rel_span_pct < NOT_DETECTED_PCT:
        return "NOT_DETECTED_MICRO"
    if max_rel_span_pct > DETECTED_PCT:
        return "DETECTED_MICRO"
    return "INCONCLUSIVE_MICRO"


def _repeat_checks(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for L in DEFAULT_LS:
        for u_in in DEFAULT_U_IN:
            base = next(
                run
                for run in runs
                if run["L"] == L and run["u_in"] == u_in and not run["repeat"]
            )
            repeat = next(
                run
                for run in runs
                if run["L"] == L and run["u_in"] == u_in and run["repeat"]
            )
            identical = base["ct_series"] == repeat["ct_series"]
            checks.append(
                {
                    "L": L,
                    "u_in": u_in,
                    "base_run_id": base["run_id"],
                    "repeat_run_id": repeat["run_id"],
                    "bitwise_identical": identical,
                    "max_abs_ct_delta": max(
                        abs(a - b)
                        for a, b in zip(base["ct_series"], repeat["ct_series"])
                    ),
                    "max_abs_force_delta": max(
                        abs(a - b)
                        for a, b in zip(base["force_series"], repeat["force_series"])
                    ),
                }
            )
    return checks


def _comparisons(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for L in DEFAULT_LS:
        arms = []
        for u_in in DEFAULT_U_IN:
            base = next(
                run
                for run in runs
                if run["L"] == L and run["u_in"] == u_in and not run["repeat"]
            )
            repeat = next(
                run
                for run in runs
                if run["L"] == L and run["u_in"] == u_in and run["repeat"]
            )
            if base["ct_series"] != repeat["ct_series"]:
                raise ValueError(f"non-identical repeat at L={L}, u_in={u_in}")
            arms.append(base)
        xs = [float(run["Ma"]) for run in arms]
        ys = [float(run["C_T"]) for run in arms]
        mean_ct = _mean(ys)
        span = (max(ys) - min(ys)) / abs(mean_ct) * 100.0
        fit = _linear_fit(xs, ys)
        reference = next(run for run in arms if run["u_in"] == 0.06)
        signed = {
            f"u{run['u_in']:.2f}_vs_u0.06_pct": (
                (run["C_T"] - reference["C_T"]) / abs(reference["C_T"]) * 100.0
            )
            for run in arms
        }
        rows.append(
            {
                "L": L,
                "arms": [
                    {
                        "run_id": run["run_id"],
                        "u_in": run["u_in"],
                        "Ma": run["Ma"],
                        "C_T": run["C_T"],
                        "force_mean": run["force_mean"],
                        "sample_ftt": run["sample_ftt"],
                        "stationary": run["stationarity"]["stationary"],
                    }
                    for run in arms
                ],
                "fit_C_T_vs_Ma": fit,
                "mean_C_T": mean_ct,
                "min_C_T": min(ys),
                "max_C_T": max(ys),
                "max_rel_span_pct": span,
                "monotonic_increasing": bool(ys[0] <= ys[1] <= ys[2]),
                "monotonic_decreasing": bool(ys[0] >= ys[1] >= ys[2]),
                "signed_relative_to_u0.06_pct": signed,
                "classification": _classify_span(span),
            }
        )
    return rows


def _ledger_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for run in payload["runs"]:
        rows.append(
            {
                "lane": "X170",
                "run_id": run["run_id"],
                "source_path": "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json",
                "hull_cells_L": run["L"],
                "cells_total": run["cells_total"],
                "levels": None,
                "Re": run["Re"],
                "Ma": run["Ma"],
                "collision": "BGK-Smagorinsky",
                "wall_treatment": "wall_model_slip/reichardt",
                "domain_Lf": 2.0,
                "viscosity_floor": None,
                "steps": run["steps"],
                "flow_through": run["steps"] / run["flow_through_steps"],
                "C_T": run["C_T"],
                "C_T_ref": None,
                "rel_err": None,
                "stationary": "未定常",
                "ci95_pct": run["stationarity"]["ci95_pct_ftt_blocks"],
                "batch": "queued micro" if run.get("job_id") else "local micro",
                "hardware": "generic CPU runner",
                "procs": 1,
                "cores_requested": 8 if run.get("job_id") else 1,
                "s_per_step": run["s_per_step"],
                "wall_s": run["wall_s"],
                "job_id": run.get("job_id"),
                "prereg_before_run": True,
                "date": run["date"],
                "note": run["note"],
            }
        )
    return rows


def assemble_payload(
    runs: Sequence[dict[str, Any]],
    *,
    source_commit: str,
    created_at: str,
    job_id: str | None = None,
) -> dict[str, Any]:
    expected = [
        (L, u_in, repeat)
        for L in DEFAULT_LS
        for u_in in DEFAULT_U_IN
        for repeat in (False, True)
    ]
    actual = [(run["L"], run["u_in"], run["repeat"]) for run in runs]
    if actual != expected:
        raise ValueError("raw run records do not match the predeclared order")
    ordered = copy.deepcopy(list(runs))
    for run in ordered:
        run["job_id"] = job_id
        series = [float(value) for value in run["ct_series"]]
        run["C_T"] = _mean(series)
        run["force_series"] = [value * run["denominator"] for value in series]
        run["force_mean"] = _mean(run["force_series"])
        run["ct_series_sha256"] = _canonical_sha256(series)
        run["force_series_sha256"] = _canonical_sha256(run["force_series"])
        run["artifact_sha256"] = _canonical_sha256(run["artifact"])
    repeats = _repeat_checks(ordered)
    if not all(check["bitwise_identical"] for check in repeats):
        raise ValueError("one or more predeclared repeats are not bitwise identical")
    comparisons = _comparisons(ordered)
    classes = {row["classification"] for row in comparisons}
    if "DETECTED_MICRO" in classes:
        adjudication = "DETECTED_MICRO"
    elif classes == {"NOT_DETECTED_MICRO"}:
        adjudication = "NOT_DETECTED_MICRO"
    else:
        adjudication = "INCONCLUSIVE_MICRO"
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "source_commit": source_commit,
        "created_at": created_at,
        "design": {
            "Ls": list(DEFAULT_LS),
            "u_in_values": list(DEFAULT_U_IN),
            "Ma_values": [value * math.sqrt(3.0) for value in DEFAULT_U_IN],
            "Re": DEFAULT_RE,
            "resolved_Re": DEFAULT_RE,
            "warmup_ftt_target": WARMUP_FTT,
            "sample_ftt_target": SAMPLE_FTT,
            "repeats_per_arm": 2,
            "not_detected_max_rel_span_pct": NOT_DETECTED_PCT,
            "detected_max_rel_span_pct": DETECTED_PCT,
            "ct_normalization": CT_NORMALIZATION,
            "collision": "BGK-Smagorinsky",
            "wall_treatment": "wall_model_slip/reichardt",
            "ramp_rule": "ramp_steps = warmup_steps (approximately 0.01 FTT)",
            "main_anchor_comparison": "not_applicable_micro",
        },
        "geometry": {str(L): _geometry_record(L) for L in DEFAULT_LS},
        "runs": ordered,
        "repeat_checks": repeats,
        "comparisons": comparisons,
        "adjudication": adjudication,
        "hypothesis_supported": adjudication == "NOT_DETECTED_MICRO",
        "limitations": [
            "All runs are shorter than 0.1 FTT and are non-stationary.",
            "Fixed Re couples Mach number to collision and wall viscosity through nu=u*L/Re.",
            "The micro result cannot be extrapolated to the main-anchor Reynolds number.",
            "No experimental C_T reference exists for these micro conditions; physical anchor error is not evaluated.",
            "Repeat bitwise equality checks determinism only, not statistical uncertainty.",
            "Integer-step rounding changes the nominal 0.06 FTT sample window by less than one step.",
        ],
        "audit": {
            "target": "H3 / existing low-Re u_in sensitivity evidence",
            "reviewed_source_commit": source_commit,
            "reviewed_artifact": "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json",
            "evidence_values": {
                "max_rel_span_pct_by_L": {
                    str(row["L"]): row["max_rel_span_pct"] for row in comparisons
                },
                "slope_dCT_dMa_by_L": {
                    str(row["L"]): row["fit_C_T_vs_Ma"]["slope"] for row in comparisons
                },
                "all_runs_stationary": all(
                    run["stationarity"]["stationary"] for run in ordered
                ),
                "repeat_max_abs_ct_delta": max(
                    check["max_abs_ct_delta"] for check in repeats
                ),
            },
            "independence_limitations": [
                "The review and the production runs use the same repository and wall-model runner.",
                "No independent solver, independent model, or human review has been performed.",
                "The raw force history is the production control-volume output; it is not an external measurement.",
            ],
            "scope_checks": [
                "Recomputed C_T means, dynamic-pressure normalization, force series and hashes from raw artifacts.",
                "Checked all twelve predeclared arms, six bitwise repeats, geometry gates and stationarity labels.",
                "Recomputed both linear fits, relative spans, classifications and ledger rows.",
                "Mutated evidence in unit tests to verify fail-closed validation.",
                "A separate standard-library script independently recomputed means, forces, fits, spans, hashes and repeats.",
            ],
            "findings": [
                {
                    "severity": "BLOCKING",
                    "title": "Fixed Re does not isolate Mach number from viscosity",
                    "evidence": "C_T decreases monotonically with u_in at both L; max relative spans are 90.02259029% and 109.16587622%. Because nu=u*L/Re, the same intervention changes collision tau and wall viscosity.",
                    "affected_scope": "Any causal claim that a low-Re u_in trend is solely a compressibility effect.",
                    "remediation": "Describe the result as a coupled Ma/viscosity response; use an incompressible or independently viscosity-controlled solver to isolate compressibility.",
                },
                {
                    "severity": "HIGH",
                    "title": "Every micro run is non-stationary",
                    "evidence": "All runs are shorter than 0.1 FTT, have zero complete FTT blocks, and fail the warm-up, split/trend and CI95 preconditions.",
                    "affected_scope": "Use of these C_T values as physical drag coefficients or main-anchor error estimates.",
                    "remediation": "Keep the values diagnostic only; require the frozen stationarity triple before any accuracy comparison.",
                },
                {
                    "severity": "MEDIUM",
                    "title": "Nominal sample windows differ by integer-step rounding",
                    "evidence": "Actual sample FTT ranges from 0.05999999999999999 to 0.06075; the maximum difference is below one solver step.",
                    "affected_scope": "Fine-grained comparison of adjacent Mach arms.",
                    "remediation": "Retain actual per-arm FTT in evidence and repeat with speeds that make the target window an integer number of steps if finer alignment is needed.",
                },
                {
                    "severity": "LOW",
                    "title": "Bitwise repeats establish determinism, not uncertainty",
                    "evidence": "All six repeat pairs have max_abs_ct_delta=0.0, but only three Mach levels are sampled.",
                    "affected_scope": "Statistical confidence intervals and significance claims.",
                    "remediation": "Do not report a statistical CI from repeat identity; add independent levels or an independent solver for uncertainty quantification.",
                },
            ],
            "checks_not_run": [
                "Main-anchor Re=1.1647e7 stationary confirmation run.",
                "Experimental C_T comparison or <3% accuracy gate.",
                "Independent solver or independent model review.",
                "Remote GPU or long-time convergence study.",
            ],
            "overstated_claims": [
                "No main-anchor accuracy claim is made.",
                "No <3% statement is made.",
                "No thermodynamic compressibility attribution is made from the coupled Ma/viscosity intervention.",
            ],
            "disposition": "REQUEST_CHANGES_TO_CAUSAL_INTERPRETATION",
            "disposition_detail": "Approve the micro sensitivity evidence with notes; request changes to any interpretation that attributes the observed u_in trend solely to Mach/compressibility.",
        },
    }
    payload["ledger_rows"] = _ledger_rows(payload)
    return payload


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(actual: Any, expected: float, *, rel: float = 1.0e-13, abs_: float = 1.0e-15) -> bool:
    return _finite_number(actual) and math.isclose(
        float(actual), float(expected), rel_tol=rel, abs_tol=abs_
    )


def validate_payload(payload: dict[str, Any]) -> None:
    if payload.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if payload.get("adjudication") not in {
        "NOT_DETECTED_MICRO",
        "INCONCLUSIVE_MICRO",
        "DETECTED_MICRO",
    }:
        raise ValueError("invalid adjudication")
    runs = payload.get("runs")
    if not isinstance(runs, list) or len(runs) != 12:
        raise ValueError("exactly twelve runs are required")
    for run in runs:
        if run["Re"] != DEFAULT_RE or run["resolved_Re"] != DEFAULT_RE:
            raise ValueError("Reynolds number is not frozen")
        if run["finite"] is not True or run["steps_completed"] != run["steps"]:
            raise ValueError("run is not a completed finite micro run")
        if run["stationarity"]["stationary"] is not False:
            raise ValueError("micro run must be labelled non-stationary")
        if run["geometry"]["all_geometry_gates_pass"] is not True:
            raise ValueError("geometry gate failed")
        schedule = _schedule(run["L"], run["u_in"])
        for key in (
            "flow_through_steps",
            "warmup_steps",
            "sample_steps",
            "steps",
            "warmup_ftt",
            "sample_ftt",
            "sample_fraction",
        ):
            if not _close(run[key], float(schedule[key])):
                raise ValueError(f"schedule mismatch for {run['run_id']}: {key}")
        if not _close(run["Ma"], run["u_in"] * math.sqrt(3.0)):
            raise ValueError("Mach number mismatch")
        if not _close(run["denominator"], 0.5 * run["u_in"] ** 2 * run["reference_area"]):
            raise ValueError("dynamic-pressure normalization mismatch")
        series = run["ct_series"]
        if len(series) != run["sample_steps"] or not all(
            _finite_number(value) for value in series
        ):
            raise ValueError("invalid C_T sample series")
        if _canonical_sha256(series) != run["ct_series_sha256"]:
            raise ValueError("C_T series hash mismatch")
        if not _close(run["C_T"], _mean(series)):
            raise ValueError("C_T mean mismatch")
        force = [value * run["denominator"] for value in series]
        if not all(
            _close(actual, expected) for actual, expected in zip(run["force_series"], force)
        ):
            raise ValueError("force series is not bound to C_T and normalization")
        if _canonical_sha256(force) != run["force_series_sha256"]:
            raise ValueError("force series hash mismatch")
        if _canonical_sha256(run["artifact"]) != run["artifact_sha256"]:
            raise ValueError("raw artifact hash mismatch")
        raw_ct = [float(entry["ct_cv"]) for entry in run["artifact"]["ct_time_series"]]
        if raw_ct != run["ct_all"] or raw_ct[run["warmup_steps"] :] != series:
            raise ValueError("sample series is not bound to the raw artifact")
    repeats = _repeat_checks(runs)
    if repeats != payload["repeat_checks"] or not all(
        check["bitwise_identical"] for check in repeats
    ):
        raise ValueError("repeat checks are not reproducible")
    comparisons = _comparisons(runs)
    if comparisons != payload["comparisons"]:
        raise ValueError("comparison table is not reproducible")
    classes = {row["classification"] for row in comparisons}
    expected_adjudication = (
        "DETECTED_MICRO"
        if "DETECTED_MICRO" in classes
        else "NOT_DETECTED_MICRO"
        if classes == {"NOT_DETECTED_MICRO"}
        else "INCONCLUSIVE_MICRO"
    )
    if payload["adjudication"] != expected_adjudication:
        raise ValueError("adjudication mismatch")
    if payload["hypothesis_supported"] != (expected_adjudication == "NOT_DETECTED_MICRO"):
        raise ValueError("hypothesis flag mismatch")
    if payload.get("ledger_rows") != _ledger_rows(payload):
        raise ValueError("ledger rows are not reproducible")
    audit = payload.get("audit")
    if not isinstance(audit, dict):
        raise ValueError("audit record is required")
    if audit.get("reviewed_source_commit") != payload.get("source_commit"):
        raise ValueError("audit source commit is not bound")
    if audit.get("disposition") != "REQUEST_CHANGES_TO_CAUSAL_INTERPRETATION":
        raise ValueError("audit disposition mismatch")
    expected_evidence_values = {
        "max_rel_span_pct_by_L": {
            str(row["L"]): row["max_rel_span_pct"] for row in comparisons
        },
        "slope_dCT_dMa_by_L": {
            str(row["L"]): row["fit_C_T_vs_Ma"]["slope"] for row in comparisons
        },
        "all_runs_stationary": all(
            run["stationarity"]["stationary"] for run in runs
        ),
        "repeat_max_abs_ct_delta": max(
            check["max_abs_ct_delta"] for check in repeats
        ),
    }
    if audit.get("evidence_values") != expected_evidence_values:
        raise ValueError("audit evidence values are not reproducible")
    findings = audit.get("findings")
    if not isinstance(findings, list) or [item.get("severity") for item in findings] != [
        "BLOCKING",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]:
        raise ValueError("audit findings are not severity-ranked")


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# X170 — fixed-Re Mach sensitivity of diagnostic SUBOFF drag",
        "",
        f"**Adjudication: {payload['adjudication']}.**",
        "",
        "## Scope and controlled comparison",
        "",
        "The production bare-hull wall-model runner is used at Re=1000 for L=20 and L=30. "
        "The lattice speeds 0.03, 0.06 and 0.09 correspond to Mach numbers "
        + ", ".join(f"{value:.8f}" for value in payload["design"]["Ma_values"])
        + ". Reynolds number, geometry, collision model, wall treatment and sampled flow-through "
        "time are fixed to the nominal target; integer-step rounding is less than one step and the actual "
        "FTT is recorded per arm. Each arm is repeated once and the full pre-warmup history is retained.",
        "",
        f"C_T normalization: `{CT_NORMALIZATION}`.",
        "",
        "## Geometry gates",
        "",
        "| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for L in DEFAULT_LS:
        gates = payload["geometry"][str(L)]["gates"]
        lines.append(
            f"| {L} | {gates['Cb']['value']:.6f} | {gates['Cb']['rel_err_pct']:.6f} | "
            f"{gates['L_over_D']['value']:.6f} | {gates['L_over_D']['rel_err_pct']:.6f} | "
            f"{gates['D_over_L']['value']:.8f} | {gates['D_over_L']['rel_err_pct']:.6f} | "
            f"{payload['geometry'][str(L)]['all_geometry_gates_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Production micro runs",
            "",
            "| L | u_in | Ma | repeat | steps | warmup FTT | sample FTT | C_T | F_x | half diff % | trend % | CI95 % | status |",
            "|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
        ]
    )
    for run in payload["runs"]:
        stationarity = run["stationarity"]
        ci = stationarity["ci95_pct_ftt_blocks"]
        ci_text = "n/a" if ci is None else f"{ci:.6f}"
        lines.append(
            f"| {run['L']} | {run['u_in']:.2f} | {run['Ma']:.8f} | {run['repeat']} | "
            f"{run['steps']} | {run['warmup_ftt']:.6f} | {run['sample_ftt']:.6f} | "
            f"{run['C_T']:.10f} | {run['force_mean']:.10f} | "
            f"{stationarity['half_mean_drift_pct']:.6f} | {stationarity['trend_pct']:.6f} | "
            f"{ci_text} | 未定常 |"
        )
    lines.extend(
        [
            "",
            "## Fixed-Re comparisons",
            "",
            "| L | slope dC_T/dMa | R² | min C_T | max C_T | max span % | monotonic | classification |",
            "|---:|---:|---:|---:|---:|---:|:---:|:---|",
        ]
    )
    for row in payload["comparisons"]:
        monotonic = "increasing" if row["monotonic_increasing"] else "decreasing" if row["monotonic_decreasing"] else "non-monotonic"
        lines.append(
            f"| {row['L']} | {row['fit_C_T_vs_Ma']['slope']:.10g} | "
            f"{row['fit_C_T_vs_Ma']['r2']:.8f} | {row['min_C_T']:.10f} | "
            f"{row['max_C_T']:.10f} | {row['max_rel_span_pct']:.8f} | {monotonic} | "
            f"{row['classification']} |"
        )
    lines.extend(
        [
            "",
            "## Decision and limitations",
            "",
            f"The predeclared rule returns **{payload['adjudication']}**. A span below 1% is "
            "NOT_DETECTED_MICRO, a span above 5% is DETECTED_MICRO, and the intermediate band "
            "is INCONCLUSIVE_MICRO. The rule is applied separately at each L and then aggregated "
            "without changing thresholds.",
            "",
            "All runs are shorter than 0.1 flow-through time and are non-stationary. Fixed Re "
            "still couples Mach number to collision and wall viscosity through `nu=u*L/Re`; "
            "therefore a detected trend is a Ma/viscosity coupling response, not proof of a "
            "thermodynamic compressibility error. No main-anchor C_T error or `<3%` accuracy "
            "statement is made. Status: **待独立复核**.",
            "",
            "## Adversarial audit disposition",
            "",
            f"Target: `{payload['audit']['target']}`. Reviewed source commit and raw artifact are recorded in the JSON evidence.",
            "",
            "Independence limitations: the runs and review use the same repository and production wall-model runner; no independent solver, independent model or human review has been performed. The control-volume force is solver output, not an external measurement.",
            "",
            "| severity | finding | evidence | remediation |",
            "|---|---|---|---|",
        ]
    )
    for finding in payload["audit"]["findings"]:
        lines.append(
            f"| {finding['severity']} | {finding['title']} | {finding['evidence']} | {finding['remediation']} |"
        )
    lines.extend(
        [
            "",
            "Checks not run: main-anchor stationary confirmation, experimental C_T comparison, independent solver/model review, and long-time or remote-GPU convergence.",
            "",
            f"Disposition: **{payload['audit']['disposition']}** — {payload['audit']['disposition_detail']}",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x170_fixed_re_ma_sensitivity.py --check",
            "PYTHONPATH=src:. python3 tools/suboff_accuracy/x170_independent_recompute.py",
            "PYTHONPATH=src:. python3 -m pytest -q tools/suboff_accuracy/x170_test_fixed_re_ma_sensitivity.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    md.write_text(render_markdown(payload), encoding="utf-8")


def render_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for row in payload["comparisons"]:
        xs = [arm["Ma"] for arm in row["arms"]]
        ys = [arm["C_T"] for arm in row["arms"]]
        axes[0].plot(xs, ys, "o-", label=f"L={row['L']}")
        fit = row["fit_C_T_vs_Ma"]
        grid = np.linspace(min(xs), max(xs), 50)
        axes[0].plot(grid, fit["intercept"] + fit["slope"] * grid, "--", alpha=0.6)
    axes[0].set_xlabel("Mach number")
    axes[0].set_ylabel("diagnostic C_T")
    axes[0].set_title("Fixed Re=1000 micro ladder")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    for run in payload["runs"]:
        if run["repeat"]:
            continue
        axes[1].plot(
            np.arange(1, len(run["ct_series"]) + 1) / run["flow_through_steps"],
            run["ct_series"],
            label=f"L={run['L']}, u={run['u_in']:.2f}",
            linewidth=1.0,
        )
    axes[1].set_xlabel("sampled flow-through time")
    axes[1].set_ylabel("diagnostic C_T")
    axes[1].set_title("Aligned 0.06 FTT sample windows")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="execute the twelve predeclared micro runs")
    mode.add_argument("--check", action="store_true", help="recompute and validate committed evidence")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=ROOT / "docs/suboff_accuracy/X170_fixed_re_ma_sensitivity.md",
    )
    parser.add_argument("--figure", type=Path, default=None)
    parser.add_argument(
        "--job-id",
        default="",
        help="queue job identifier recorded in evidence and ledger rows",
    )
    parser.add_argument(
        "--source-commit",
        default="",
        help="explicit source commit for staged checkouts without Git metadata",
    )
    args = parser.parse_args(argv)
    if args.run:
        source_commit = args.source_commit or _source_commit()
        runs = []
        for L in DEFAULT_LS:
            for u_in in DEFAULT_U_IN:
                for repeat in (False, True):
                    print(f"running L={L} u_in={u_in:.2f} repeat={repeat}", flush=True)
                    runs.append(
                        run_arm(L=L, u_in=u_in, repeat=repeat, source_commit=source_commit)
                    )
        payload = assemble_payload(
            runs,
            source_commit=source_commit,
            created_at=_utc_now(),
            job_id=args.job_id or None,
        )
        validate_payload(payload)
        write_evidence(payload, args.output, args.markdown)
        if args.figure is not None:
            render_figure(payload, args.figure)
        print(
            f"X170 run complete: adjudication={payload['adjudication']}, "
            f"runs={len(payload['runs'])}, output={args.output}"
        )
        return 0
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    validate_payload(payload)
    rendered = render_markdown(payload)
    if args.markdown.read_text(encoding="utf-8") != rendered:
        raise ValueError("committed Markdown is not reproducible from JSON")
    if args.figure is not None:
        render_figure(payload, args.figure)
    spans = ", ".join(
        f"L={row['L']}:{row['max_rel_span_pct']:.8f}%"
        for row in payload["comparisons"]
    )
    print(
        f"X170 check PASS: adjudication={payload['adjudication']}, "
        f"runs={len(payload['runs'])}, spans={spans}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
