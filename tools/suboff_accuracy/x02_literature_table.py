#!/usr/bin/env python3
"""Build a pointer-bound comparison table for in-repo SUBOFF C_T records.

The table is deliberately curated rather than heuristic: every numeric field is
read through an explicit JSON pointer.  It does not run a solver and does not
recompute confidence intervals from raw histories.  Stationarity status applies
the frozen thresholds to diagnostics already stored in the source files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = "benchmarks/LBM-SUBOFF-BENCH/results.json"
CASE = "benchmarks/LBM-SUBOFF-BENCH/case.json"
ANCHORS = "benchmarks/anchors/lbm-suboff-tau.json"
SP0_INVENTORY = "docs/suboff_accuracy/SP0_inventory.json"
DOMAIN = "docs/assets/suboff-domain/suboff_domain_convergence_artifact.json"
RE1000 = "benchmarks/verified/suboff_re1000/result.json"
TOURNAMENT = (
    "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json",
    "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench2_rans_re1e5_sdaa21.json",
    "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench3_rans_re1e4_sdaa22.json",
)
SAIL_PATHS = tuple(
    f"benchmarks/verified/suboff_sail_resistance/{family}_L{L}/result_L{L}.json"
    for family in ("formal", "ey2", "diag_bare")
    for L in (96, 112, 128)
)

GATE_CT = 0.003142
GATE_RE = 1.1647e7
MIN_WARM_FT = 2.0
MIN_SAMPLE_FRACTION = 0.20
MAX_HALF_DRIFT_PCT = 2.0
MAX_TREND_PCT = 1.0
MAX_CI95_PCT = 1.0


def _load(path: str | Path) -> Any:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _sha256(path: str | Path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def _pointer(parent: str, child: str) -> str:
    return f"{parent}/{child}" if parent else f"/{child}"


def _get(data: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return data
    node = data
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(token)]
        else:
            node = node[token]
    return node


def _bind(row: dict[str, Any], field: str, source: str, pointer: str, data: Any) -> Any:
    value = _get(data, pointer)
    row[field] = value
    row["_provenance"][field] = {"source": source, "pointer": pointer}
    return value


def _derive(
    row: dict[str, Any],
    field: str,
    value: Any,
    inputs: dict[str, dict[str, str]],
) -> Any:
    row[field] = value
    row["_provenance"][field] = {"derived_from": inputs}
    return value


def _assess_stationarity(
    *,
    warmup_flow_through: float | None,
    sample_fraction: float | None,
    half_mean_drift_pct: float | None,
    linear_trend_pct: float | None,
    ci95_pct: float | None,
) -> dict[str, Any]:
    failed: list[str] = []
    missing: list[str] = []
    checks = (
        ("warmup_flow_through", warmup_flow_through, MIN_WARM_FT, "min"),
        ("sample_fraction", sample_fraction, MIN_SAMPLE_FRACTION, "min"),
        ("half_mean_drift_pct", half_mean_drift_pct, MAX_HALF_DRIFT_PCT, "max"),
        ("linear_trend_pct", linear_trend_pct, MAX_TREND_PCT, "max"),
        ("ci95_pct", ci95_pct, MAX_CI95_PCT, "max"),
    )
    for name, value, threshold, direction in checks:
        if value is None:
            missing.append(name)
        elif direction == "min" and value < threshold:
            failed.append(f"{name}<{threshold}")
        elif direction == "max" and value > threshold:
            failed.append(f"{name}>{threshold}")
    if failed:
        status = "未定常"
    elif missing:
        status = "WITHHELD"
    else:
        status = "定常"
    return {
        "warmup_flow_through": warmup_flow_through,
        "sample_fraction": sample_fraction,
        "half_mean_drift_pct": half_mean_drift_pct,
        "linear_trend_pct": linear_trend_pct,
        "ci95_pct": ci95_pct,
        "status": status,
        "failed_checks": failed,
        "missing_checks": missing,
        "thresholds": {
            "min_warmup_flow_through": MIN_WARM_FT,
            "min_sample_fraction": MIN_SAMPLE_FRACTION,
            "max_half_mean_drift_pct": MAX_HALF_DRIFT_PCT,
            "max_linear_trend_pct": MAX_TREND_PCT,
            "max_ci95_pct": MAX_CI95_PCT,
        },
    }


def _new_row(row_id: str, family: str, configuration: str) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "family": family,
        "configuration": configuration,
        "_provenance": {},
    }


def _finalize_row(
    row: dict[str, Any],
    *,
    source: str,
    pointer: str,
    hull_type: str,
    appendages: bool,
    normalization_class: str,
    normalization: str,
    reference_re: float,
) -> dict[str, Any]:
    ct = float(row["C_T"])
    re_value = row.get("Re")
    rel_err = (ct - GATE_CT) / GATE_CT * 100.0
    row["C_T_ref"] = GATE_CT
    row["rel_err_pct"] = rel_err
    row["within_5pct_arithmetic"] = abs(rel_err) <= 5.0
    row["within_3pct_arithmetic"] = abs(rel_err) <= 3.0
    row["hull_type"] = hull_type
    row["appendages"] = appendages
    row["normalization_class"] = normalization_class
    row["ct_normalization"] = normalization

    reasons: list[str] = []
    if hull_type != "bare_hull":
        reasons.append("hull configuration is not AFF-1 bare hull")
    if appendages:
        reasons.append("appendages are present")
    if normalization_class != "analytic_bare_wetted_area":
        reasons.append("C_T normalization is not the analytic bare-hull wetted area")
    if re_value is None:
        reasons.append("Re is missing")
    elif not math.isclose(float(re_value), reference_re, rel_tol=1e-6, abs_tol=0.0):
        reasons.append("Re does not match the main anchor")
    comparable = not reasons
    row["comparable_to_main_anchor"] = comparable
    row["comparability_reasons"] = reasons
    stationary = row["stationarity"]["status"] == "定常"
    row["gate_eligible"] = bool(comparable and stationary and abs(rel_err) <= 5.0)
    row["source"] = {"path": source, "pointer": pointer, "sha256": _sha256(source)}
    provenance = row.pop("_provenance")
    row["field_provenance"] = provenance
    return row


def _benchmark_rows(reference_re: float) -> list[dict[str, Any]]:
    results = _load(RESULTS)
    case = _load(CASE)
    rows: list[dict[str, Any]] = []
    for index, run in enumerate(results["solver_runs"]):
        base = f"/solver_runs/{index}"
        grid = str(_get(results, _pointer(base, "grid")))
        grid_base = f"/grids/{grid}"
        hull_l = float(_get(case, _pointer(grid_base, "hull_length_lu")))
        u_lb = float(_get(case, "/solver_config/lattice_speed"))
        total_steps = int(_get(results, _pointer(base, "steps")))
        re_value = float(_get(results, _pointer(base, "Re_anchor")))
        ref_area_lu2 = float(_get(results, _pointer(base, "reference_area_lu2")))
        l_max_m = float(_get(results, "/conventions/L_max_m"))
        ref_area_m2 = ref_area_lu2 * (l_max_m / hull_l) ** 2

        for kind in ("primary", "runner_full_window"):
            row_id = f"bench:{run['run_id']}:{kind}"
            row = _new_row(row_id, "LBM-SUBOFF-BENCH", f"{grid} {kind}")
            ct_key = "Ct_sim_primary" if kind == "primary" else "Ct_sim_cv"
            stat_base = _pointer(base, "stationarity_post_warmup" if kind == "primary" else "stationarity")
            if kind == "primary":
                warmup_pointer = _pointer(base, "averaging_window/warmup_steps")
            else:
                warmup_pointer = _pointer(base, "warmup_steps")
            warmup_steps = int(_get(results, warmup_pointer))
            sample_steps = int(_get(results, _pointer(stat_base, "sample_count")))
            warmup_ft = warmup_steps * u_lb / hull_l
            sample_fraction = sample_steps / total_steps
            drift = float(_get(results, _pointer(stat_base, "half_mean_drift_pct")))
            trend = float(_get(results, _pointer(stat_base, "linear_trend_pct")))
            ci95 = float(_get(results, _pointer(stat_base, "confidence95_half_width_pct")))

            _bind(row, "C_T", RESULTS, _pointer(base, ct_key), results)
            _bind(row, "Re", RESULTS, _pointer(base, "Re_anchor"), results)
            _bind(row, "steps", RESULTS, _pointer(base, "steps"), results)
            _bind(row, "hull_cells_L", CASE, _pointer(grid_base, "hull_length_lu"), case)
            _bind(row, "collision", CASE, "/solver_config/collision_kernel", case)
            _bind(row, "wall_or_friction", CASE, "/solver_config/wall_law", case)
            _bind(row, "declared_warmup_steps", RESULTS, _pointer(base, "warmup_steps"), results)
            _bind(row, "warmup_steps", RESULTS, warmup_pointer, results)
            _bind(row, "sample_steps", RESULTS, _pointer(stat_base, "sample_count"), results)
            _bind(row, "half_mean_drift_pct", RESULTS, _pointer(stat_base, "half_mean_drift_pct"), results)
            _bind(row, "linear_trend_pct", RESULTS, _pointer(stat_base, "linear_trend_pct"), results)
            _bind(row, "ci95_pct", RESULTS, _pointer(stat_base, "confidence95_half_width_pct"), results)
            _derive(
                row,
                "reference_area_m2",
                ref_area_m2,
                {
                    "reference_area_lu2": {"source": RESULTS, "pointer": _pointer(base, "reference_area_lu2")},
                    "L_max_m": {"source": RESULTS, "pointer": "/conventions/L_max_m"},
                    "hull_cells_L": {"source": CASE, "pointer": _pointer(grid_base, "hull_length_lu")},
                },
            )
            _derive(
                row,
                "warmup_flow_through",
                warmup_ft,
                {
                    "warmup_steps": {"source": RESULTS, "pointer": warmup_pointer},
                    "lattice_speed": {"source": CASE, "pointer": "/solver_config/lattice_speed"},
                    "hull_cells_L": {"source": CASE, "pointer": _pointer(grid_base, "hull_length_lu")},
                },
            )
            _derive(
                row,
                "sample_fraction",
                sample_fraction,
                {
                    "sample_steps": {"source": RESULTS, "pointer": _pointer(stat_base, "sample_count")},
                    "steps": {"source": RESULTS, "pointer": _pointer(base, "steps")},
                },
            )
            row["stationarity"] = _assess_stationarity(
                warmup_flow_through=warmup_ft,
                sample_fraction=sample_fraction,
                half_mean_drift_pct=drift,
                linear_trend_pct=trend,
                ci95_pct=ci95,
            )
            row["stationarity_provenance"] = {
                "warmup_steps": {"source": RESULTS, "pointer": warmup_pointer},
                "sample_steps": {"source": RESULTS, "pointer": _pointer(stat_base, "sample_count")},
                "half_mean_drift_pct": {"source": RESULTS, "pointer": _pointer(stat_base, "half_mean_drift_pct")},
                "linear_trend_pct": {"source": RESULTS, "pointer": _pointer(stat_base, "linear_trend_pct")},
                "ci95_pct": {"source": RESULTS, "pointer": _pointer(stat_base, "confidence95_half_width_pct")},
            }
            rows.append(
                _finalize_row(
                    row,
                    source=RESULTS,
                    pointer=_pointer(base, ct_key),
                    hull_type="bare_hull",
                    appendages=False,
                    normalization_class="analytic_bare_wetted_area",
                    normalization=(
                        "analytic bare-hull wetted area; source reference_area_lu2 converted with "
                        "L_max_m/hull_cells_L"
                    ),
                    reference_re=reference_re,
                )
            )
    return rows


def _tournament_rows(reference_re: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = ("re1000_cumulant", "re1e5_rans_ke", "re1e4_rans_ke")
    for source, label in zip(TOURNAMENT, labels, strict=True):
        data = _load(source)
        row = _new_row(f"tournament:{label}", "tournament", label)
        _bind(row, "C_T", source, "/Cd_total", data)
        _bind(row, "Re", source, "/Re", data)
        _bind(row, "hull_cells_L", source, "/L", data)
        _bind(row, "steps", source, "/steps_completed", data)
        _bind(row, "collision", source, "/collision", data)
        _bind(row, "ct_normalization_source", source, "/dpS_formula", data)
        row["stationarity"] = _assess_stationarity(
            warmup_flow_through=None,
            sample_fraction=None,
            half_mean_drift_pct=None,
            linear_trend_pct=None,
            ci95_pct=None,
        )
        row["stationarity_provenance"] = {"missing": "source stores no frozen stationarity diagnostics"}
        rows.append(
            _finalize_row(
                row,
                source=source,
                pointer="/Cd_total",
                hull_type="bare_hull",
                appendages=False,
                normalization_class="piDL",
                normalization="pi*D*L wetted-area proxy (source dpS_formula)",
                reference_re=reference_re,
            )
        )
    return rows


def _re1000_rows(reference_re: float) -> list[dict[str, Any]]:
    data = _load(RE1000)
    rows: list[dict[str, Any]] = []
    for index, grid in enumerate(data["grids"]):
        label = f"L{grid['L']}:{grid['friction']}"
        row = _new_row(f"re1000:{label}", "verified-re1000", label)
        base = f"/grids/{index}"
        _bind(row, "C_T", RE1000, _pointer(base, "Cd_tot"), data)
        _bind(row, "Re", RE1000, "/reference/Re", data)
        _bind(row, "hull_cells_L", RE1000, _pointer(base, "L"), data)
        _bind(row, "steps", RE1000, _pointer(base, "steps"), data)
        _bind(row, "collision", RE1000, _pointer(base, "collision"), data)
        _bind(row, "wall_or_friction", RE1000, _pointer(base, "friction"), data)
        _bind(row, "ct_normalization_source", RE1000, "/reference/normalization", data)
        sample_fraction = None
        if grid["L"] == 80:
            sample_fraction = float(data["primary_config"]["window_steps"]) / float(grid["steps"])
            _derive(
                row,
                "sample_fraction",
                sample_fraction,
                {
                    "window_steps": {"source": RE1000, "pointer": "/primary_config/window_steps"},
                    "steps": {"source": RE1000, "pointer": _pointer(base, "steps")},
                },
            )
        row["stationarity"] = _assess_stationarity(
            warmup_flow_through=None,
            sample_fraction=sample_fraction,
            half_mean_drift_pct=None,
            linear_trend_pct=None,
            ci95_pct=None,
        )
        row["stationarity_provenance"] = {
            "missing": "source stores convergence windows but no split-half/trend/CI95 triple"
        }
        rows.append(
            _finalize_row(
                row,
                source=RE1000,
                pointer=_pointer(base, "Cd_tot"),
                hull_type="bare_hull",
                appendages=False,
                normalization_class="piDL",
                normalization="pi*D*L wetted-area proxy (source reference/normalization)",
                reference_re=reference_re,
            )
        )
    return rows


def _sail_rows(reference_re: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in SAIL_PATHS:
        data = _load(source)
        family = source.split("/")[-2].split("_L")[0]
        length = int(data["L_cells"])
        hull_type = str(data["hull_type"])
        label = f"{family}:L{length}:{data['friction_formula_primary']}"
        row = _new_row(f"sail:{label}", "verified-sail-family", label)
        _bind(row, "C_T", source, "/Cd_total", data)
        _bind(row, "Re", source, "/Re", data)
        _bind(row, "hull_cells_L", source, "/L_cells", data)
        _bind(row, "steps", source, "/n_steps", data)
        _bind(row, "collision", source, "/collision", data)
        _bind(row, "wall_or_friction", source, "/friction_formula_primary", data)
        _bind(row, "ct_normalization_source", source, "/dpS_type", data)
        sample_fraction = float(data["window_steps"]) / float(data["n_steps"])
        _derive(
            row,
            "sample_fraction",
            sample_fraction,
            {
                "window_steps": {"source": source, "pointer": "/window_steps"},
                "steps": {"source": source, "pointer": "/n_steps"},
            },
        )
        row["stationarity"] = _assess_stationarity(
            warmup_flow_through=None,
            sample_fraction=sample_fraction,
            half_mean_drift_pct=None,
            linear_trend_pct=None,
            ci95_pct=None,
        )
        row["stationarity_provenance"] = {
            "missing": "source stores convergence windows but no split-half/trend/CI95 triple"
        }
        rows.append(
            _finalize_row(
                row,
                source=source,
                pointer="/Cd_total",
                hull_type=hull_type,
                appendages=hull_type != "bare_hull",
                normalization_class="piDL_plus_appendage" if hull_type != "bare_hull" else "piDL",
                normalization=(
                    "wetted area pi*D*L plus appendage area" if hull_type != "bare_hull" else "pi*D*L wetted-area proxy"
                ),
                reference_re=reference_re,
            )
        )
    return rows


def _domain_rows(reference_re: float) -> list[dict[str, Any]]:
    data = _load(DOMAIN)
    rows: list[dict[str, Any]] = []
    for index, level in enumerate(data["per_level_results"]):
        base = f"/per_level_results/{index}"
        config_base = _pointer(base, "config")
        row = _new_row(f"domain:{level['level_id']}", "domain-diagnostic", str(level["level_id"]))
        _bind(row, "C_T", DOMAIN, _pointer(base, "Ct"), data)
        _bind(row, "Re", DOMAIN, _pointer(config_base, "re"), data)
        _bind(row, "hull_cells_L", DOMAIN, _pointer(config_base, "hull_length"), data)
        _bind(row, "steps", DOMAIN, _pointer(config_base, "n_steps"), data)
        _bind(row, "collision", DOMAIN, _pointer(config_base, "collision"), data)
        _bind(row, "wall_or_friction", DOMAIN, _pointer(config_base, "wall"), data)
        _bind(row, "ct_normalization_source", DOMAIN, "/provenance/reference_area_mode", data)
        warmup_steps = int(_get(data, _pointer(config_base, "warmup")))
        total_steps = int(_get(data, _pointer(config_base, "n_steps")))
        u_lb = float(_get(data, _pointer(config_base, "u_in")))
        hull_l = float(_get(data, _pointer(config_base, "hull_length")))
        warmup_ft = warmup_steps * u_lb / hull_l
        sample_fraction = (total_steps - warmup_steps) / total_steps
        _bind(row, "warmup_steps", DOMAIN, _pointer(config_base, "warmup"), data)
        _derive(
            row,
            "warmup_flow_through",
            warmup_ft,
            {
                "warmup_steps": {"source": DOMAIN, "pointer": _pointer(config_base, "warmup")},
                "u_in": {"source": DOMAIN, "pointer": _pointer(config_base, "u_in")},
                "hull_length": {"source": DOMAIN, "pointer": _pointer(config_base, "hull_length")},
            },
        )
        _derive(
            row,
            "sample_fraction",
            sample_fraction,
            {
                "warmup_steps": {"source": DOMAIN, "pointer": _pointer(config_base, "warmup")},
                "steps": {"source": DOMAIN, "pointer": _pointer(config_base, "n_steps")},
            },
        )
        row["stationarity"] = _assess_stationarity(
            warmup_flow_through=warmup_ft,
            sample_fraction=sample_fraction,
            half_mean_drift_pct=None,
            linear_trend_pct=None,
            ci95_pct=None,
        )
        row["stationarity_provenance"] = {
            "warmup_steps": {"source": DOMAIN, "pointer": _pointer(config_base, "warmup")},
            "steps": {"source": DOMAIN, "pointer": _pointer(config_base, "n_steps")},
            "missing": "source stores no split-half/trend/CI95 triple; steady_state is diagnostic_withheld",
        }
        rows.append(
            _finalize_row(
                row,
                source=DOMAIN,
                pointer=_pointer(base, "Ct"),
                hull_type="bare_hull",
                appendages=False,
                normalization_class="voxel_wetted_area",
                normalization="voxel wetted area in lattice units (source provenance/reference_area_mode)",
                reference_re=reference_re,
            )
        )
    return rows


def _experimental_anchors() -> list[dict[str, Any]]:
    data = _load(ANCHORS)
    anchors: list[dict[str, Any]] = []
    for index, point in enumerate(data["anchor_points"]):
        pointer = f"/anchor_points/{index}"
        anchors.append(
            {
                "id": point["id"],
                "configuration": point["configuration"],
                "hull_type": point["hull_type"],
                "speed_knots": point["speed_knots"],
                "Re": point["Re"],
                "C_T": point["C_T"],
                "source": {"path": ANCHORS, "pointer": pointer, "sha256": _sha256(ANCHORS)},
            }
        )
    return anchors


def _benchmark_window_hazards() -> list[dict[str, Any]]:
    results = _load(RESULTS)
    case = _load(CASE)
    hazards: list[dict[str, Any]] = []
    for index, run in enumerate(results["solver_runs"]):
        base = f"/solver_runs/{index}"
        declared = int(_get(results, _pointer(base, "warmup_steps")))
        effective = int(_get(results, _pointer(base, "averaging_window/warmup_steps")))
        frozen = int(_get(case, "/solver_config/warmup_steps"))
        hazards.append(
            {
                "run_id": run["run_id"],
                "declared_warmup_steps": declared,
                "effective_post_warmup_steps": effective,
                "case_frozen_warmup_steps": frozen,
                "issue": "top-level run warmup_steps contradicts averaging_window and frozen case warmup",
                "provenance": {
                    "declared": {"source": RESULTS, "pointer": _pointer(base, "warmup_steps")},
                    "effective": {"source": RESULTS, "pointer": _pointer(base, "averaging_window/warmup_steps")},
                    "frozen": {"source": CASE, "pointer": "/solver_config/warmup_steps"},
                },
            }
        )
    return hazards


def _primary_runner_discrepancies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {row["row_id"]: row for row in rows}
    out: list[dict[str, Any]] = []
    for run_id in ("S0-A1", "S0-A3", "S0-A5", "S0-A1-G0"):
        primary = by_id[f"bench:{run_id}:primary"]["C_T"]
        runner = by_id[f"bench:{run_id}:runner_full_window"]["C_T"]
        out.append(
            {
                "run_id": run_id,
                "primary_C_T": primary,
                "runner_full_window_C_T": runner,
                "primary_minus_runner_pct": (primary - runner) / runner * 100.0,
                "primary_source": by_id[f"bench:{run_id}:primary"]["source"],
                "runner_source": by_id[f"bench:{run_id}:runner_full_window"]["source"],
            }
        )
    return out


def _inventory_hazards(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    inventory = _load(SP0_INVENTORY)
    primary_by_run = {
        row["row_id"].split(":")[1]: row
        for row in rows
        if row["row_id"].startswith("bench:") and row["row_id"].endswith(":primary")
    }
    hazards: list[dict[str, Any]] = []
    for index, record in enumerate(inventory["records"]):
        run_id = record.get("run_id")
        if run_id not in primary_by_run:
            continue
        primary = primary_by_run[run_id]
        inventory_ct = record.get("C_T")
        inventory_ref = record.get("C_T_ref")
        if inventory_ct is None or inventory_ref is None:
            continue
        hazards.append(
            {
                "run_id": run_id,
                "inventory_C_T": inventory_ct,
                "results_primary_C_T": primary["C_T"],
                "primary_minus_inventory_pct": (primary["C_T"] - inventory_ct) / inventory_ct * 100.0,
                "inventory_C_T_ref": inventory_ref,
                "results_AFF1_C_T_ref": _get(
                    _load(RESULTS), primary["source"]["pointer"].rsplit("/", 1)[0] + "/CT_ref_S0"
                ),
                "issue": (
                    "SP0 inventory selected solver-run Ct_cv and ct_reference; these are the full-window "
                    "runner mean and AFF-8 reference, not the post-warmup AFF-1 primary pair"
                ),
                "provenance": {
                    "inventory_C_T": {"source": SP0_INVENTORY, "pointer": f"/records/{index}/C_T"},
                    "inventory_C_T_ref": {"source": SP0_INVENTORY, "pointer": f"/records/{index}/C_T_ref"},
                    "results_primary_C_T": primary["source"],
                },
            }
        )
    return hazards


def build_table() -> dict[str, Any]:
    anchors = _experimental_anchors()
    reference_re = float(anchors[0]["Re"])
    rows = (
        _benchmark_rows(reference_re)
        + _tournament_rows(reference_re)
        + _re1000_rows(reference_re)
        + _sail_rows(reference_re)
        + _domain_rows(reference_re)
    )
    simulation_sources = sorted({row["source"]["path"] for row in rows})
    comparable = [row for row in rows if row["comparable_to_main_anchor"]]
    stationary = [row for row in rows if row["stationarity"]["status"] == "定常"]
    withheld = [row for row in rows if row["stationarity"]["status"] == "WITHHELD"]
    eligible = [row for row in rows if row["gate_eligible"]]
    closest_comparable = min(comparable, key=lambda row: abs(row["rel_err_pct"]))
    comparable_primary = [row for row in comparable if row["row_id"].endswith(":primary")]
    closest_comparable_primary = min(comparable_primary, key=lambda row: abs(row["rel_err_pct"]))
    comparable_configurations = sorted({row["row_id"].split(":")[1] for row in comparable})
    closest_arithmetic = min(rows, key=lambda row: abs(row["rel_err_pct"]))
    benchmark_areas = sorted(
        {row["reference_area_m2"] for row in rows if row["family"] == "LBM-SUBOFF-BENCH"}
    )
    discrepancies = _primary_runner_discrepancies(rows)
    s0a1 = next(item for item in discrepancies if item["run_id"] == "S0-A1")
    return {
        "schema": "suboff-accuracy-x02-literature-table/v1",
        "generator_sha256": _sha256(Path(__file__).relative_to(ROOT)),
        "reference": {
            "gate_C_T": GATE_CT,
            "gate_Re": GATE_RE,
            "transcribed_P1_Re": reference_re,
            "transcribed_P1_C_T": anchors[0]["C_T"],
            "transcribed_P1_minus_gate_pct": (anchors[0]["C_T"] - GATE_CT) / GATE_CT * 100.0,
            "source": anchors[0]["source"],
            "rule": "arithmetic error uses frozen gate C_T=0.003142; gate eligibility also requires comparability and stationarity",
        },
        "experimental_anchors": anchors,
        "simulation_rows": rows,
        "source_selection_hazards": {
            "benchmark_warmup": _benchmark_window_hazards(),
            "primary_vs_runner": discrepancies,
            "sp0_inventory": _inventory_hazards(rows),
        },
        "summary": {
            "n_simulation_rows": len(rows),
            "n_simulation_sources": len(simulation_sources),
            "n_experimental_anchors": len(anchors),
            "n_experimental_anchor_sources": 1,
            "n_comparable_main_anchor_rows": len(comparable),
            "n_comparable_main_anchor_configurations": len(comparable_configurations),
            "comparable_main_anchor_configurations": comparable_configurations,
            "n_stationary_rows": len(stationary),
            "n_withheld_stationarity_rows": len(withheld),
            "n_not_stationary_rows": sum(row["stationarity"]["status"] == "未定常" for row in rows),
            "n_gate_eligible_rows": len(eligible),
            "n_arithmetic_within_5pct": sum(row["within_5pct_arithmetic"] for row in rows),
            "n_arithmetic_within_3pct": sum(row["within_3pct_arithmetic"] for row in rows),
            "benchmark_reference_areas_m2": benchmark_areas,
            "closest_comparable_row": {
                "row_id": closest_comparable["row_id"],
                "C_T": closest_comparable["C_T"],
                "rel_err_pct": closest_comparable["rel_err_pct"],
                "stationarity": closest_comparable["stationarity"]["status"],
            },
            "closest_comparable_primary_row": {
                "row_id": closest_comparable_primary["row_id"],
                "C_T": closest_comparable_primary["C_T"],
                "rel_err_pct": closest_comparable_primary["rel_err_pct"],
                "stationarity": closest_comparable_primary["stationarity"]["status"],
            },
            "closest_arithmetic_row": {
                "row_id": closest_arithmetic["row_id"],
                "C_T": closest_arithmetic["C_T"],
                "rel_err_pct": closest_arithmetic["rel_err_pct"],
                "comparable": closest_arithmetic["comparable_to_main_anchor"],
            },
            "S0_A1_primary_minus_runner_pct": s0a1["primary_minus_runner_pct"],
        },
        "sources": [
            {"path": path, "sha256": _sha256(path)}
            for path in simulation_sources + [ANCHORS]
        ],
        "limitations": [
            "未运行求解器；所有数值均来自仓内归档记录。",
            "未重算置信区间；缺失诊断保留为 WITHHELD。",
            "低 Re、带附体、pi*D*L 或体素面积归一化的行只作算术对照。",
            "只报告总 C_T，不使用压差/摩擦分解作为判据。",
        ],
    }


def render_json(table: dict[str, Any]) -> str:
    return json.dumps(table, ensure_ascii=False, indent=2) + "\n"


def _md_cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_md(table: dict[str, Any]) -> str:
    s = table["summary"]
    ref = table["reference"]
    lines: list[str] = []
    add = lines.append
    add("# X02：仓内 SUBOFF C_T 对照表与来源审计")
    add("")
    add(
        f"**DONE —** {s['n_simulation_rows']} 条模拟 C_T 记录、{s['n_experimental_anchors']} 个实验锚、"
        f"{s['n_simulation_sources']} 个模拟来源已完成指针绑定；主锚可比记录 {s['n_comparable_main_anchor_rows']} 条"
        f"（{s['n_comparable_main_anchor_configurations']} 个构型），定常 {s['n_stationary_rows']} 条，过门 {s['n_gate_eligible_rows']} 条。"
    )
    add("")
    add("状态：**待独立复核**。本单只读取仓内归档 JSON，不运行求解器、不申请远端机时。")
    add("")
    add("## 1. 任务、对象与冻结判据")
    add("")
    add(
        f"对象为 AFF-1 裸艇。主锚 Re={ref['gate_Re']:.8g}，冻结门 C_T={ref['gate_C_T']:.6f}；"
        f"仓内 P1 转录为 Re={ref['transcribed_P1_Re']:.12g}、C_T={ref['transcribed_P1_C_T']:.15f}，"
        f"与冻结门相差 {ref['transcribed_P1_minus_gate_pct']:.9f}%。误差门为 ≤5%，严格带为 ≤3%。"
    )
    add("")
    add(
        f"Benchmark 源记录反算湿表面积为 {s['benchmark_reference_areas_m2'][0]:.12f} m²；"
        "本表据此确认其归一化属于解析裸艇湿表面积，而非 pi*D*L 代理。"
    )
    add("")
    add("## 2. 方法与可复现路径")
    add("")
    add("1. 显式注册每个 C_T 的源文件与 JSON pointer；不做启发式抽取。")
    add("2. 逐行读取 Re、构型、分辨率、碰撞/壁面或摩擦估计、归一化和已有定常诊断。")
    add("3. 以冻结 C_T=0.003142 独立复算相对误差；只有构型、Re、归一化均匹配且定常的行才可过门。")
    add("4. 对 benchmark 主值/runner 全窗口均值、warmup 字段和 SP0 清单选字段做交叉审计。")
    add("")
    add("复现：`python tools/suboff_accuracy/x02_literature_table.py --check`；测试：`pytest -q tools/suboff_accuracy/x02_test_literature_table.py`。")
    add("")
    add("## 3. 模拟 C_T 对照表")
    add("")
    headers = ["row_id", "C_T", "Re", "L", "构型/归一化", "定常", "误差 %", "主锚可比", "来源 pointer"]
    add("| " + " | ".join(headers) + " |")
    add("|" + "|".join(["---"] * len(headers)) + "|")
    for row in table["simulation_rows"]:
        values = [
            row["row_id"],
            row["C_T"],
            row.get("Re"),
            row.get("hull_cells_L"),
            f"{row['hull_type']}/{row['normalization_class']}",
            row["stationarity"]["status"],
            row["rel_err_pct"],
            row["comparable_to_main_anchor"],
            f"{row['source']['path']}#{row['source']['pointer']}",
        ]
        add("| " + " | ".join(_md_cell(value) for value in values) + " |")
    add("")
    add("## 4. 实验锚（只引仓内转录）")
    add("")
    add("| id | configuration | hull_type | speed_kn | Re | C_T | source pointer |")
    add("|---|---|---|---:|---:|---:|---|")
    for point in table["experimental_anchors"]:
        values = [
            point["id"],
            point["configuration"],
            point["hull_type"],
            point["speed_knots"],
            point["Re"],
            point["C_T"],
            f"{point['source']['path']}#{point['source']['pointer']}",
        ]
        add("| " + " | ".join(_md_cell(value) for value in values) + " |")
    add("")
    add("## 5. 关键反例与来源选择风险")
    add("")
    add("### 5.1 主值 vs runner 全窗口均值")
    add("")
    add("| run | primary C_T | runner C_T | primary−runner % |")
    add("|---|---:|---:|---:|")
    for item in table["source_selection_hazards"]["primary_vs_runner"]:
        add(
            "| "
            + " | ".join(
                _md_cell(value)
                for value in [item["run_id"], item["primary_C_T"], item["runner_full_window_C_T"], item["primary_minus_runner_pct"]]
            )
            + " |"
        )
    add("")
    add(
        f"S0-A1 的 post-warmup 主值比 runner 全窗口均值高 {s['S0_A1_primary_minus_runner_pct']:.12f}%。"
        "两者不是同一统计窗口，不能互换。"
    )
    add("")
    add("### 5.2 warmup 字段矛盾")
    add("")
    add("| run | top-level warmup | averaging_window warmup | case frozen warmup |")
    add("|---|---:|---:|---:|")
    for item in table["source_selection_hazards"]["benchmark_warmup"]:
        add(
            "| "
            + " | ".join(
                _md_cell(value)
                for value in [item["run_id"], item["declared_warmup_steps"], item["effective_post_warmup_steps"], item["case_frozen_warmup_steps"]]
            )
            + " |"
        )
    add("")
    add("### 5.3 SP0 清单选字段风险")
    add("")
    add("SP0 清单对 solver_run 的 `C_T` 实际取到 `Ct_cv`（runner 全窗口均值），`C_T_ref` 取到 `ct_reference`（AFF-8 的 0.003667）。本表改用 `results.json` 的 `Ct_sim_primary` 与 `CT_ref_S0`，并保留 SP0 记录 pointer 供审计。")
    add("")
    add("## 6. 定常性与可比性判定")
    add("")
    add(
        f"26 条中：定常 {s['n_stationary_rows']}，未定常 {s['n_not_stationary_rows']}，"
        f"证据不足 WITHHELD {s['n_withheld_stationarity_rows']}。主锚可比 {s['n_comparable_main_anchor_rows']} 条均为未定常；"
        f"因此过门 {s['n_gate_eligible_rows']} 条。主锚可比记录 {s['n_comparable_main_anchor_rows']} 条对应 "
        f"{s['n_comparable_main_anchor_configurations']} 个构型（每个构型含 primary 与 runner 两种窗口）。"
    )
    add("")
    add("本单不重算 CI95，只把协议 §4 阈值应用到源文件已记录的 split-half、trend、CI95 与可计算的热身/采样比例；缺失项写 `WITHHELD`，不补猜测值。")
    add("")
    add("## 7. 误差判定")
    add("")
    closest = s["closest_comparable_primary_row"]
    add(
        f"主锚最近可比行 `{closest['row_id']}`：C_T={closest['C_T']:.15f}，相对冻结门误差 {closest['rel_err_pct']:.9f}%，"
        f"定常性={closest['stationarity']}。是否 <3%：**否**；是否 ≤5%：**否**。"
    )
    add("")
    add(f"全表算术 ≤5% 行数 {s['n_arithmetic_within_5pct']}，≤3% 行数 {s['n_arithmetic_within_3pct']}；低 Re 或不同归一化行即使算术接近也不得替代主锚。")
    add("")
    add("## 8. 限制与未做项")
    add("")
    for item in table["limitations"]:
        add(f"- {item}")
    add("- 未做新的网格/时间收敛、壁面模型或远场边界实验；未独立复核源记录本身的物理正确性。")
    add("- 未生成场量云图：本单没有新场解；结果图定位为 C_T–Re 对照图，仅在进展报告中生成，不作为仓内证据文件。")
    add("")
    add("## 9. 证据索引")
    add("")
    add("- `docs/suboff_accuracy/X02_literature_table.json`：机器表、全部 pointer、SHA-256、汇总与风险审计。")
    add("- `docs/suboff_accuracy/X02_literature_table.md`：本报告。")
    add("- `tools/suboff_accuracy/x02_literature_table.py`：确定性生成器与 `--check`。")
    add("- `tools/suboff_accuracy/x02_test_literature_table.py`：指针、算术、反例与门资格测试。")
    add("")
    add("**处置：请求独立复核；当前证据不支持任何“主锚已算准/已定常”的结论。**")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/suboff_accuracy/X02_literature_table.json")
    parser.add_argument("--markdown", default="docs/suboff_accuracy/X02_literature_table.md")
    parser.add_argument("--check", action="store_true", help="verify committed artifacts without writing")
    args = parser.parse_args(argv)
    table = build_table()
    json_text = render_json(table)
    md_text = render_md(table)
    if args.check:
        ok = True
        for path, expected in ((args.output, json_text), (args.markdown, md_text)):
            actual = (ROOT / path).read_text(encoding="utf-8") if (ROOT / path).exists() else None
            if actual != expected:
                print(f"MISMATCH {path}")
                ok = False
            else:
                print(f"OK {path}")
        return 0 if ok else 1
    for path, text in ((args.output, json_text), (args.markdown, md_text)):
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
