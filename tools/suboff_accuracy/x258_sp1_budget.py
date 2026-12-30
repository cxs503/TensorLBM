#!/usr/bin/env python3
"""X258 - independent numeric closure and additivity audit of the SP0 budget.

The script re-derives the headline SP0 quantities from checked-in raw JSON.  It
then applies a four-part admissibility contract to every proposed error source:
same configuration, same reference basis, stationary evidence, and a separable
physical effect.  A source may enter a root-sum-square physical error budget only
when all four parts are true.  Diagnostic magnitudes are reported separately and
are never summed.

Usage:
    PYTHONPATH=$PWD python3 tools/suboff_accuracy/x258_sp1_budget.py
    PYTHONPATH=$PWD python3 tools/suboff_accuracy/x258_sp1_budget.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X258_sp1_budget.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X258_sp1_budget.md"

SOURCE_PATHS = (
    "benchmarks/LBM-SUBOFF-BENCH/case.json",
    "benchmarks/LBM-SUBOFF-BENCH/results.json",
    "benchmarks/LBM-SUBOFF-BENCH/verdict.json",
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json",
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json",
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json",
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json",
    "docs/suboff_accuracy/SP0_analysis.json",
    "docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json",
    "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json",
    "docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json",
    "docs/assets/suboff-domain/suboff_domain_convergence_artifact.json",
    "docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json",
    "docs/evidence/ad_opt1/geometry_check.json",
    "docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json",
    "docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json",
    "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json",
    "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json",
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _validate_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite JSON number at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite(item, f"{path}[{index}]")


def load_json(path: Path) -> Any:
    """Load strict JSON: duplicate keys and non-finite numbers fail closed."""
    text = path.read_text(encoding="utf-8")
    value = json.loads(
        text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )
    _validate_finite(value)
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative_difference(left: float, right: float) -> float:
    """Symmetric relative difference with exact-zero handling."""
    if left == right:
        return 0.0
    scale = max(abs(left), abs(right))
    return 0.0 if scale == 0.0 else abs(left - right) / scale


def pct_change(new: float, old: float) -> float:
    if old == 0.0:
        raise ZeroDivisionError("pct_change requires a non-zero baseline")
    return (new / old - 1.0) * 100.0


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def _load_x59():
    path = REPO_ROOT / "tools" / "suboff_accuracy" / "x59_stationarity_gate.py"
    spec = importlib.util.spec_from_file_location("x258_x59_stationarity_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the frozen X59 stationarity gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(
    checks: list[dict[str, Any]],
    check_id: str,
    quantity: str,
    recomputed: dict[str, float],
    claimed: dict[str, float],
    sources: Iterable[str],
    note: str,
) -> None:
    if set(recomputed) != set(claimed):
        raise AssertionError(f"{check_id}: recomputed/claimed keys differ")
    differences = {
        key: relative_difference(recomputed[key], claimed[key]) for key in recomputed
    }
    maximum = max(differences.values(), default=0.0)
    checks.append(
        {
            "id": check_id,
            "quantity": quantity,
            "recomputed": recomputed,
            "claimed": claimed,
            "relative_difference": differences,
            "max_relative_difference": maximum,
            "pass": maximum <= 1.0e-12,
            "sources": list(sources),
            "note": note,
        }
    )


def _stationarity_for_run(run: dict[str, Any], raw: dict[str, Any], x59: Any) -> dict[str, Any]:
    series = [float(row["ct_cv"]) for row in raw["ct_time_series"]]
    grid_shape = run["grid_shape"]
    nx = float(grid_shape[0])
    lattice_speed = 0.06
    result = x59.assess_stationarity(
        series,
        total_steps=int(run["steps"]),
        warmup_steps=int(run["averaging_window"]["warmup_steps"]),
        flow_through_steps=nx / lattice_speed,
    )
    keep = (
        "stationary",
        "stationarity_verdict",
        "flow_through_steps",
        "warmup_steps",
        "warmup_ftt",
        "window_fraction",
        "n_post_warmup_samples",
        "n_complete_ftt_blocks",
        "half_mean_drift_pct",
        "trend_pct",
        "ci95_pct_ftt_blocks",
        "precondition_warmup_ge_2ftt",
        "precondition_window_ge_20pct",
        "item2_split_half_le_2pct_and_trend_le_1pct",
        "item3_ci95_ftt_le_1pct",
        "reasons",
    )
    return {key: result[key] for key in keep}


def _source_entry(
    source: str,
    lane: str,
    classification: str,
    effect_pct: float | None,
    evidence: list[str],
    reasons: list[str],
    *,
    same_configuration: bool,
    same_reference: bool,
    stationary: bool,
    separable: bool,
    supplemental: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eligible = bool(
        same_configuration and same_reference and stationary and separable
    )
    return {
        "source": source,
        "lane": lane,
        "classification": classification,
        "quantified_effect_pct": effect_pct,
        "same_configuration": same_configuration,
        "same_reference": same_reference,
        "stationary": stationary,
        "separable_physical_effect": separable,
        "additive_eligible": eligible,
        "reasons": reasons,
        "evidence": evidence,
        "supplemental": supplemental or {},
    }


def build_payload() -> dict[str, Any]:
    paths = {rel: REPO_ROOT / rel for rel in SOURCE_PATHS}
    missing = [rel for rel, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing required evidence: {missing}")

    data = {rel: load_json(path) for rel, path in paths.items()}
    source_hashes = {rel: sha256_file(path) for rel, path in paths.items()}

    case = data["benchmarks/LBM-SUBOFF-BENCH/case.json"]
    results = data["benchmarks/LBM-SUBOFF-BENCH/results.json"]
    verdict = data["benchmarks/LBM-SUBOFF-BENCH/verdict.json"]
    sp0 = data["docs/suboff_accuracy/SP0_analysis.json"]
    x59 = _load_x59()

    conventions = case["reference_recomputation_paths"]["conventions"]
    rho = float(conventions["rho_kg_m3"])
    area_case = float(conventions["WSA_m2"])
    length_m = float(conventions["L_max_m"])
    diameter_m = 2.0 * float(results["geometry_gate"]["r_over_l"]) * length_m
    area_analytic = float(results["geometry_gate"]["rows"]["WSA_m2"]["analytic"])
    area_pi_dl = math.pi * diameter_m * length_m

    checks: list[dict[str, Any]] = []
    reference_points = results["reference_recomputation"]["paths"]["P1"]["points"]
    primary_by_id = {row["run_id"]: row for row in results["primary_runs"]}
    raw_by_id = {
        run_id: data[f"benchmarks/LBM-SUBOFF-BENCH/solver_runs/{run_id}.json"]
        for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0")
    }
    run_by_id = {row["run_id"]: row for row in results["solver_runs"]}

    reference_values: dict[str, float] = {}
    for index, run_id in enumerate(("S0-A1", "S0-A3", "S0-A5"), start=1):
        primary = primary_by_id[run_id]
        speed_key = f"{float(primary['speed_kn']):.2f}"
        point = reference_points[speed_key]
        recomputed_ref = float(point["RT_N"]) / (
            0.5 * rho * float(point["V_ms"]) ** 2 * area_case
        )
        reference_values[run_id] = recomputed_ref
        _check(
            checks,
            f"C{index:02d}",
            f"{run_id} transcribed reference C_T",
            {"C_T_ref": recomputed_ref},
            {"C_T_ref": float(primary["CT_ref_S0"])},
            ["benchmarks/LBM-SUBOFF-BENCH/case.json", "benchmarks/LBM-SUBOFF-BENCH/results.json"],
            "Recomputed as R_T/(0.5 rho V^2 S_case); reference remains grade C.",
        )

    sp0_exact = {row["run_id"]: row for row in sp0["exact_main_re_candidates"]}
    for index, run_id in enumerate(("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"), start=4):
        raw = raw_by_id[run_id]
        warmup = int(run_by_id[run_id]["averaging_window"]["warmup_steps"])
        post = [float(row["ct_cv"]) for row in raw["ct_time_series"] if int(row["step"]) > warmup]
        recomputed_ct = _mean(post)
        claimed_ct = (
            float(sp0_exact[run_id]["C_T"])
            if run_id in sp0_exact
            else float(run_by_id[run_id]["Ct_sim_cv_post_warmup"])
        )
        _check(
            checks,
            f"C{index:02d}",
            f"{run_id} post-warmup C_T from raw series",
            {"C_T_post_warmup": recomputed_ct},
            {"C_T_post_warmup": claimed_ct},
            [f"benchmarks/LBM-SUBOFF-BENCH/solver_runs/{run_id}.json", "docs/suboff_accuracy/SP0_analysis.json"],
            "Arithmetic mean of ct_cv for step > warmup; no solver step is run.",
        )

    pi_dl_excess = pct_change(area_pi_dl, area_analytic)
    pi_dl_ct_drop = (1.0 - area_analytic / area_pi_dl) * 100.0
    _check(
        checks,
        "C08",
        "pi-D-L normalization area and C_T shift",
        {
            "piDL_area_excess_pct": pi_dl_excess,
            "piDL_ct_drop_pct": pi_dl_ct_drop,
        },
        {
            "piDL_area_excess_pct": float(sp0["normalization"]["piDL_area_excess_pct"]),
            "piDL_ct_drop_pct": (1.0 - 1.0 / float(sp0["normalization"]["S_piDL_over_analytic"])) * 100.0,
        },
        ["benchmarks/LBM-SUBOFF-BENCH/case.json", "benchmarks/LBM-SUBOFF-BENCH/results.json", "docs/suboff_accuracy/SP0_analysis.json"],
        "Definition-only conversion; it is not a physical error contribution.",
    )

    ref_case = reference_values["S0-A1"]
    ref_analytic = ref_case * area_case / area_analytic
    basis_shift = pct_change(ref_analytic, ref_case)
    _check(
        checks,
        "C09",
        "case-WSA to analytic-WSA reference shift",
        {"reference_basis_shift_pct": basis_shift, "C_T_ref_analytic": ref_analytic},
        {
            "reference_basis_shift_pct": float(sp0["normalization"]["reference_basis_shift_pct"]),
            "C_T_ref_analytic": float(sp0["normalization"]["C_T_ref_analytic"]),
        },
        ["benchmarks/LBM-SUBOFF-BENCH/case.json", "benchmarks/LBM-SUBOFF-BENCH/results.json", "docs/suboff_accuracy/SP0_analysis.json"],
        "Same force and speed; only the wetted-area denominator changes.",
    )

    v9_16 = data["docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json"]
    v9_32 = data["docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json"]
    mean_16 = float(v9_16["result"]["mean_resistance_n"])
    mean_32 = float(v9_32["force"]["mean_resistance_n"])
    exp_resistance = float(v9_16["result"]["experimental_resistance_n"])
    v9 = {
        "mean_shift_pct": pct_change(mean_32, mean_16),
        "err_16k_pct": pct_change(mean_16, exp_resistance),
        "err_32k_pct": pct_change(mean_32, exp_resistance),
    }
    v9_claimed = {
        "mean_shift_pct": pct_change(
            float(sp0["near_miss_not_ranked"]["extension"]["mean_resistance_n"]),
            mean_16,
        ),
        "err_16k_pct": float(sp0["near_miss_not_ranked"]["source_rel_err_pct"]),
        "err_32k_pct": float(sp0["near_miss_not_ranked"]["extension"]["rel_err_pct"]),
    }
    _check(
        checks,
        "C10",
        "v9 16k-to-32k mean and reference-error shift",
        v9,
        v9_claimed,
        ["docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json", "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json", "docs/suboff_accuracy/SP0_analysis.json"],
        "The extension is nonstationary; the shift diagnoses window sensitivity, not grid error.",
    )

    wall = data["docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json"]
    wall_effects = {
        "total_resistance_pct": pct_change(float(wall["scaled_exchange_v29"]["mean_resistance_n"]), float(wall["baseline_v23"]["mean_resistance_n"])),
        "pressure_resistance_pct": pct_change(float(wall["scaled_exchange_v29"]["mean_pressure_resistance_n"]), float(wall["baseline_v23"]["mean_pressure_resistance_n"])),
        "wall_shear_resistance_pct": pct_change(float(wall["scaled_exchange_v29"]["mean_wall_shear_resistance_n"]), float(wall["baseline_v23"]["mean_wall_shear_resistance_n"])),
    }
    _check(
        checks,
        "C11",
        "wall-exchange signed resistance effects",
        wall_effects,
        {
            "total_resistance_pct": float(wall["signed_effects_relative_to_v23_pct"]["total_resistance"]),
            "pressure_resistance_pct": float(wall["signed_effects_relative_to_v23_pct"]["pressure_resistance"]),
            "wall_shear_resistance_pct": float(wall["signed_effects_relative_to_v23_pct"]["wall_shear_resistance"]),
        },
        ["docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json"],
        "Matched model sensitivity, but both trajectories are nonstationary and the scaled y+ is outside policy.",
    )

    domain = data["docs/assets/suboff-domain/suboff_domain_convergence_artifact.json"]
    ct_levels = [float(value) for value in domain["Ct_per_level"]]
    domain_signed = [pct_change(ct_levels[1], ct_levels[0]), pct_change(ct_levels[2], ct_levels[1])]
    domain_claimed = [float(value) * 100.0 for value in domain["convergence_indicator"]["relative_ct_changes"]]
    _check(
        checks,
        "C12",
        "domain 48->64->80 diagnostic C_T changes",
        {"abs_change_48_64_pct": abs(domain_signed[0]), "abs_change_64_80_pct": abs(domain_signed[1])},
        {"abs_change_48_64_pct": domain_claimed[0], "abs_change_64_80_pct": domain_claimed[1]},
        ["docs/assets/suboff-domain/suboff_domain_convergence_artifact.json"],
        "Signed changes are negative; the source stores magnitudes. The artifact explicitly withholds convergence.",
    )

    primary_rows: list[dict[str, Any]] = []
    stationarity_rows: list[dict[str, Any]] = []
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        run = run_by_id[run_id]
        raw = raw_by_id[run_id]
        warmup = int(run["averaging_window"]["warmup_steps"])
        post = [float(row["ct_cv"]) for row in raw["ct_time_series"] if int(row["step"]) > warmup]
        ct_sim = _mean(post)
        ct_ref = reference_values.get(run_id, reference_values["S0-A1"])
        error = pct_change(ct_sim, ct_ref)
        stationarity = _stationarity_for_run(run, raw, x59)
        stationarity_rows.append({"run_id": run_id, **stationarity})
        if run_id in primary_by_id:
            primary_rows.append(
                {
                    "run_id": run_id,
                    "anchor": run["anchor"],
                    "Re": float(run["Re_anchor"]),
                    "C_T": ct_sim,
                    "C_T_ref": ct_ref,
                    "rel_err_pct": error,
                    "abs_err_pct": abs(error),
                    "pass_5pct": abs(error) <= 5.0,
                    "pass_3pct": abs(error) <= 3.0,
                    "stationary": stationarity["stationary"],
                    "reference_grade": "C",
                }
            )

    geometry = data["docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json"]["geometry"]
    geometry_area_only = pct_change(1.0 / (1.0 + float(geometry["wetted_area_rel"])), 1.0)
    sgs = data["docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json"]
    sgs_ratio = float(next(row for row in sgs["candidates"] if float(row["cs_smag"]) == 0.2)["mean_eddy_to_molecular_viscosity_ratio_by_level"][1])
    closure = data["docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json"]
    closure_pct = float(closure["completed_normal_audit_v35"]["maximum_relative_closure_error"]) * 100.0
    scaling = data["docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"]
    scaling_efficiency = float(scaling["efficiency"])

    error_budget = [
        _source_entry(
            "分辨率/边界层", "H1", "unknown", None,
            ["docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json", "docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json"],
            ["Cross-configuration diagnostics are nonstationary; the v8 configuration is incomplete.", "No same-configuration stationary grid triplet exists."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
        ),
        _source_entry(
            "壁面处理与 nu_floor", "H2", "diagnostic_only", abs(wall_effects["total_resistance_pct"]),
            ["docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json", "docs/evidence/suboff-cd-blockage-normalized-r1.json"],
            ["Only one sampling convective time is available and neither trajectory is stationary.", "Scaled mean y+ is outside the declared wall-model policy; nu_floor has no quantified resistance effect."],
            same_configuration=True, same_reference=True, stationary=False, separable=False,
            supplemental={"pressure_pct": wall_effects["pressure_resistance_pct"], "wall_shear_pct": wall_effects["wall_shear_resistance_pct"], "mean_y_plus_scaled": float(wall["scaled_exchange_v29"]["mean_y_plus"])},
        ),
        _source_entry(
            "几何保真", "H5", "diagnostic_only", abs(geometry_area_only),
            ["docs/evidence/ad_opt120/eval_part_L120_baseline_r1.json", "docs/evidence/ad_opt1/geometry_check.json"],
            ["The quantified effect is area-denominator-only under fixed force.", "The coupled geometry-to-force effect is not measured."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
            supplemental={"wetted_area_rel_pct": float(geometry["wetted_area_rel"]) * 100.0, "volume_rel_pct": float(geometry["volume_rel"]) * 100.0},
        ),
        _source_entry(
            "Ma/压缩性", "H3", "unknown", None,
            ["docs/suboff_hullform_campaign_20260824.md", "docs/suboff-cfd-development-log-2026-08-01.md"],
            ["Available sensitivity is low-Re or nonstationary and cannot be extrapolated to the main anchor.", "No fixed-Re stationary Mach ladder at the anchor is admitted."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
        ),
        _source_entry(
            "计域与远场边界", "H4", "diagnostic_only", max(abs(value) for value in domain_signed),
            ["docs/assets/suboff-domain/suboff_domain_convergence_artifact.json", "docs/suboff_domain_convergence_study_r1.md"],
            ["The source is a 20-step Re=200 diagnostic and explicitly withholds convergence.", "It is not the production far-field configuration."],
            same_configuration=True, same_reference=True, stationary=False, separable=False,
            supplemental={"signed_changes_pct": domain_signed, "steps": 20, "Re": 200.0},
        ),
        _source_entry(
            "碰撞格式/闭合", "H7", "unknown", None,
            ["docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json", "docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json"],
            ["No stationary same-configuration C_T comparison exists.", "The 0.012% closure residual is bookkeeping; the 3.06 SGS ratio is a viscosity diagnostic, not resistance error."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
            supplemental={"closure_bookkeeping_pct": closure_pct, "sgs_level1_ratio": sgs_ratio},
        ),
        _source_entry(
            "统计不确定度", "H6", "diagnostic_only", abs(v9["mean_shift_pct"]),
            ["docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json", "docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json"],
            ["Both windows are nonstationary and the mean moves materially with extension.", "A window-dependent shift is not an additive physical error."],
            same_configuration=True, same_reference=True, stationary=False, separable=False,
            supplemental={"ci95_16k_pct": float(v9_16["result"]["stationarity_confidence95_half_width_pct"]), "ci95_32k_pct": float(v9_32["stationarity"]["confidence95_half_width_pct"])},
        ),
        _source_entry(
            "归一化/参考口径", "H5/H3", "diagnostic_only", abs(pi_dl_ct_drop),
            ["src/tensorlbm/suboff_ad.py", "examples/suboff_experimental_resistance.py", "benchmarks/LBM-SUBOFF-BENCH/case.json", "scripts/s0_suboff_2d_axisymmetric.py"],
            ["This is a definition conversion, not a physical error source.", "The experimental reference is a grade-C in-repo transcription."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
            supplemental={"piDL_area_excess_pct": pi_dl_excess, "case_to_analytic_reference_shift_pct": basis_shift},
        ),
        _source_entry(
            "吞吐", "H8", "excluded", None,
            ["docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json", "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json", "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"],
            ["Throughput changes affordable sampling and resolution but is not itself a physical resistance error."],
            same_configuration=False, same_reference=False, stationary=False, separable=False,
            supplemental={"same_batch_scaling_efficiency": scaling_efficiency},
        ),
    ]

    classifications: dict[str, int] = {}
    for row in error_budget:
        classifications[row["classification"]] = classifications.get(row["classification"], 0) + 1
    # Keep only percentage-like diagnostic values; ratios and y+ are not percentages.
    diagnostic_magnitudes = [
        abs(wall_effects["pressure_resistance_pct"]),
        abs(wall_effects["wall_shear_resistance_pct"]),
        abs(pi_dl_ct_drop),
        abs(v9["mean_shift_pct"]),
        abs(geometry_area_only),
        max(abs(value) for value in domain_signed),
        closure_pct,
    ]

    n_primary_pass5 = sum(row["pass_5pct"] for row in primary_rows)
    n_primary_pass3 = sum(row["pass_3pct"] for row in primary_rows)
    n_stationary = sum(row["stationary"] for row in stationarity_rows)
    numeric_pass = all(row["pass"] for row in checks)
    additive_rows = [row for row in error_budget if row["additive_eligible"]]

    findings = [
        {
            "severity": "HIGH",
            "id": "F1",
            "finding": "No documented error source is eligible for an additive physical error budget.",
            "evidence": {"additive_eligible": len(additive_rows), "sources": len(error_budget)},
            "remediation": "Keep RSS bound null until same-configuration, same-reference, stationary, separable experiments exist.",
        },
        {
            "severity": "HIGH",
            "id": "F2",
            "finding": "No primary benchmark anchor meets 5%, and all four benchmark series are structurally nonstationary.",
            "evidence": {"primary_pass_5pct": n_primary_pass5, "primary_total": len(primary_rows), "stationary": n_stationary, "benchmark_total": len(stationarity_rows)},
            "remediation": "Do not admit any current benchmark C_T as engineering accuracy evidence.",
        },
        {
            "severity": "MEDIUM",
            "id": "F3",
            "finding": "Mixing pi-D-L and analytic wetted-area bases shifts C_T by 13.862% at fixed force.",
            "evidence": {"piDL_ct_drop_pct": pi_dl_ct_drop, "piDL_area_excess_pct": pi_dl_excess},
            "remediation": "Freeze one area convention and carry the conversion explicitly.",
        },
        {
            "severity": "MEDIUM",
            "id": "F4",
            "finding": "The v9 apparent -0.832% agreement becomes -13.454% after extension.",
            "evidence": {"err_16k_pct": v9["err_16k_pct"], "err_32k_pct": v9["err_32k_pct"], "mean_shift_pct": v9["mean_shift_pct"]},
            "remediation": "Reject short-window apparent agreement; require the frozen stationarity gate.",
        },
        {
            "severity": "LOW",
            "id": "F5",
            "finding": "The 0.012% force-closure residual is bookkeeping and coexists with large component cancellation.",
            "evidence": {"closure_bookkeeping_pct": closure_pct, "sgs_level1_ratio": sgs_ratio},
            "remediation": "Exclude it from the physical error budget; retain it only as a numerical diagnostic.",
        },
    ]

    return {
        "schema": "suboff-accuracy-x258-sp1-budget/v1",
        "scope": "Independent recomputation and additivity audit; no solver run.",
        "source_hashes": source_hashes,
        "numeric_checks": checks,
        "numeric_summary": {
            "n_checks": len(checks),
            "n_pass": sum(row["pass"] for row in checks),
            "max_relative_difference": max(row["max_relative_difference"] for row in checks),
            "all_pass": numeric_pass,
        },
        "primary_anchors": primary_rows,
        "stationarity": stationarity_rows,
        "reference_qualification": {
            "grade": "C",
            "status": "TRANSCRIBED-SECONDARY",
            "primary_experiment_verified": False,
            "allowed_claim": "Agreement may be stated only against the in-repo transcription.",
            "frozen_gate_reference": 0.003142,
            "case_basis_A1_reference": ref_case,
            "analytic_basis_A1_reference": ref_analytic,
            "A1_rel_err_vs_frozen_pct": pct_change(primary_rows[0]["C_T"], 0.003142),
        },
        "error_budget": error_budget,
        "budget_summary": {
            "classification_counts": classifications,
            "additive_eligible": len(additive_rows),
            "rss_inputs_pct": [],
            "physical_total_error_bound_pct": None,
            "largest_documented_diagnostic_component_pct": max(diagnostic_magnitudes),
            "diagnostic_values_are_additive": False,
            "naive_sum_or_rss_permitted": False,
        },
        "blocking_summary": {
            "primary_anchors": len(primary_rows),
            "primary_pass_5pct": n_primary_pass5,
            "primary_pass_3pct": n_primary_pass3,
            "benchmark_runs": len(stationarity_rows),
            "benchmark_stationary": n_stationary,
            "engineering_ready": False,
        },
        "findings": findings,
        "independence_limitations": [
            "No flow-solver step was run; this is a reanalysis of checked-in evidence.",
            "The historical v9 raw per-step series is absent, so its CI95 cannot be independently rebuilt from raw samples.",
            "Some historical evidence lacks Reynolds number or complete configuration; those terms remain unknown.",
            "No different-model independent review was performed.",
        ],
        "checks_not_run": [
            "Full repository test suite",
            "New solver or remote campaign",
            "Filesystem permissions, symlink, and concurrent-writer behavior",
            "Independent review by another model",
        ],
        "disposition": "approve_with_notes_as_inventory; request_changes_before_physical_error_budget_use",
    }


def render_markdown(payload: dict[str, Any]) -> str:
    numeric = payload["numeric_summary"]
    budget = payload["budget_summary"]
    blocking = payload["blocking_summary"]
    lines = [
        "# X258 — SP0 误差预算数值闭环与可加性审计",
        "",
        f"**DONE —** {numeric['n_pass']}/{numeric['n_checks']} 项原始数值复算一致；9 个误差源中可相加项={budget['additive_eligible']}；主锚 {blocking['primary_pass_5pct']}/{blocking['primary_anchors']} 通过 5%；基准 {blocking['benchmark_runs'] - blocking['benchmark_stationary']}/{blocking['benchmark_runs']} 未定常。",
        "",
        "## 1. 范围与方法",
        "",
        "本单不运行求解器。所有数字从仓内原始 JSON 重新计算，并与 SP0 或原始证据中的记录值比较。误差源进入物理 RSS 预算必须同时满足：同配置、同参考口径、定常、物理效应可分离；任一不满足即只可作为诊断或保持未知。",
        "",
        "## 2. 数值复算",
        "",
        "| ID | 量 | 复算值 | 记录值 | 最大相对差 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in payload["numeric_checks"]:
        recomputed = ", ".join(f"{key}={value:.12g}" for key, value in row["recomputed"].items())
        claimed = ", ".join(f"{key}={value:.12g}" for key, value in row["claimed"].items())
        lines.append(f"| {row['id']} | {row['quantity']} | {recomputed} | {claimed} | {row['max_relative_difference']:.3e} |")
    lines.extend([
        "",
        f"12 项检查的最大相对差为 {numeric['max_relative_difference']:.3e}，阈值 1e-12。",
        "",
        "## 3. 主锚与定常阻塞",
        "",
        "| 运行 | Re | C_T | 参考 C_T | 相对偏差 % | 5% | 3% | 定常 |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ])
    for row in payload["primary_anchors"]:
        lines.append(f"| {row['run_id']} | {row['Re']:.6e} | {row['C_T']:.12f} | {row['C_T_ref']:.12f} | {row['rel_err_pct']:+.6f} | {'是' if row['pass_5pct'] else '否'} | {'是' if row['pass_3pct'] else '否'} | {'是' if row['stationary'] else '否'} |")
    lines.extend([
        "",
        "四个基准序列均因热身不足 2 FTT、完整 FTT 块数为 0 而未定常；因此 CI95 无定义，不能把表观均值吻合当作精度证据。",
        "",
        "## 4. 误差源可加性裁决",
        "",
        "| 来源 | 车道 | 分类 | 量化诊断 % | 可相加 | 原因 |",
        "|---|---|---|---:|---|---|",
    ])
    for row in payload["error_budget"]:
        effect = "n/a" if row["quantified_effect_pct"] is None else f"{row['quantified_effect_pct']:.6f}"
        reason = " ".join(row["reasons"])
        lines.append(f"| {row['source']} | {row['lane']} | {row['classification']} | {effect} | {'是' if row['additive_eligible'] else '否'} | {reason} |")
    lines.extend([
        "",
        f"分类计数：{json.dumps(budget['classification_counts'], ensure_ascii=False, sort_keys=True)}。物理总误差界保持 `null`；最大单项诊断分量 {budget['largest_documented_diagnostic_component_pct']:.6f}% **不是**总误差上限，禁止求和或 RSS。",
        "",
        "## 5. 关键反例",
        "",
        f"- v9 16k → 32k：均值偏移 {payload['numeric_checks'][9]['recomputed']['mean_shift_pct']:+.6f}%，相对转录参考由 {payload['numeric_checks'][9]['recomputed']['err_16k_pct']:+.6f}% 变为 {payload['numeric_checks'][9]['recomputed']['err_32k_pct']:+.6f}%。",
        f"- πDL 与解析湿面积混用：面积差 {payload['numeric_checks'][7]['recomputed']['piDL_area_excess_pct']:.6f}%，同力 C_T 差 {payload['numeric_checks'][7]['recomputed']['piDL_ct_drop_pct']:.6f}%。",
        f"- 壁面交换：总阻力 {payload['numeric_checks'][10]['recomputed']['total_resistance_pct']:+.6f}%，压力 {payload['numeric_checks'][10]['recomputed']['pressure_resistance_pct']:+.6f}%，剪切 {payload['numeric_checks'][10]['recomputed']['wall_shear_resistance_pct']:+.6f}%；反向抵消且未定常。",
        "",
        "## 6. 参考资格与误差判定",
        "",
        f"实验参考为仓内二次转录（等级 C），未对原始实验数据作独立核验。所有偏差只相对该转录值。A1 冻结门参考为 0.003142，按该值复算偏差为 {payload['reference_qualification']['A1_rel_err_vs_frozen_pct']:+.6f}%，5% 裁决仍为否；表内 A1 使用 case 口径 {payload['reference_qualification']['case_basis_A1_reference']:.12f}，与 SP0 一致。三个主锚速度点是否 <3%：**否**；是否 <5%：**否**。由于可相加误差源为 0，**无法给出物理总误差是否 <3% 的结论**，这不是通过。",
        "",
        "## 7. 复现",
        "",
        "```bash",
        "PYTHONPATH=$PWD python3 tools/suboff_accuracy/x258_sp1_budget.py --check",
        "PYTHONPATH=$PWD python3 -m pytest -q tools/suboff_accuracy/x258_test_sp1_budget.py",
        "```",
        "",
        "## 8. 限制与未做项",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["independence_limitations"])
    lines.extend(f"- 未运行：{item}。" for item in payload["checks_not_run"])
    lines.extend([
        "",
        "资源：0 远端作业、0 GPU、0 节点·小时；仅容器内 JSON 复算与 focused pytest。独立复核：**待独立复核**。",
        "",
        f"处置：{payload['disposition']}。",
        "",
    ])
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any], out: Path, md: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md.write_text(render_markdown(payload), encoding="utf-8")


def check_outputs(payload: dict[str, Any], out: Path, md: Path) -> None:
    existing = load_json(out)
    if existing != payload:
        raise AssertionError("checked-in X258 JSON does not match recomputation")
    if md.read_text(encoding="utf-8") != render_markdown(payload):
        raise AssertionError("checked-in X258 Markdown does not match recomputation")
    if not payload["numeric_summary"]["all_pass"]:
        raise AssertionError("one or more numeric checks failed")
    if payload["budget_summary"]["additive_eligible"] != 0:
        raise AssertionError("unexpected additive error source")
    if payload["blocking_summary"]["primary_pass_5pct"] != 0:
        raise AssertionError("unexpected primary-anchor pass")
    if payload["blocking_summary"]["benchmark_stationary"] != 0:
        raise AssertionError("unexpected stationary benchmark run")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true", help="recompute and compare with checked-in outputs")
    args = parser.parse_args(argv)
    payload = build_payload()
    if args.check:
        check_outputs(payload, args.out, args.md)
        print("X258 check: PASS")
        return 0
    write_outputs(payload, args.out, args.md)
    print(f"Wrote {args.out} and {args.md}")
    return 0 if payload["numeric_summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
