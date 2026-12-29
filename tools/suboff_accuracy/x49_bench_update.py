#!/usr/bin/env python3
"""Build stationarity-aware candidate results and verdict for LBM-SUBOFF-BENCH.

The existing benchmark pipeline computes numerical M1 errors, while the shared
SUBOFF protocol additionally requires the three-item stationarity gate.  This
tool reads the frozen case and raw solver artifacts, recomputes post-warmup
C_T and protocol stationarity, and emits candidate JSON documents with a
fail-closed S1 gate.  It never modifies the published benchmark files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tools.suboff_accuracy.x46_bench_stationarity import assess_run  # noqa: E402
from tensorlbm.suboff_reference_data import (  # noqa: E402
    SUBOFF_TOW_TANK_RESISTANCE_TABLE14,
    SuboffTowTankResistancePoint,
)

CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
SOLVER_DIR_REL = Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs")
REFS_REL = Path("benchmarks/pending/suboff_highre_resistance/refs_lock.json")
PUBLISHED_RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
PUBLISHED_VERDICT_REL = Path("benchmarks/LBM-SUBOFF-BENCH/verdict.json")
X46_EVIDENCE_REL = Path("docs/suboff_accuracy/X46_bench_stationarity.json")
OUT_DIR_REL = Path("docs/suboff_accuracy")

RESULTS_NAME = "X49_stationarity_aware_results.json"
VERDICT_NAME = "X49_stationarity_aware_verdict.json"
AUDIT_NAME = "X49_stationarity_aware_audit.json"
MARKDOWN_NAME = "X49_stationarity_aware.md"

STATIONARITY_KEYS = (
    "flow_through_steps",
    "warmup_steps",
    "warmup_ftt",
    "window_fraction",
    "n_post_warmup_samples",
    "n_ftt_blocks",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "ci95_pct_equal_blocks",
    "post_warmup_mean",
    "stationary",
    "stationarity_verdict",
    "precondition_warmup_ge_2ftt",
    "precondition_window_ge_20pct",
    "item2_split_half_le_2pct",
    "item3_ci95_ftt_le_1pct",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _payload_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _rel_diff(a: float, b: float) -> float:
    scale = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / scale


def _require_close(name: str, got: float, expected: float, tol: float = 1e-12) -> None:
    if not math.isfinite(got) or not math.isfinite(expected):
        raise ValueError(f"{name} must be finite")
    if _rel_diff(got, expected) > tol:
        raise ValueError(
            f"{name} mismatch: got={got!r}, expected={expected!r}, "
            f"relative_difference={_rel_diff(got, expected)!r}"
        )


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer")
    if not math.isfinite(float(value)) or not float(value).is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _reference_point(case: dict[str, Any], anchor: str) -> tuple[SuboffTowTankResistancePoint, int]:
    anchors = {str(item["id"]): item for item in case["anchors"]}
    if anchor not in anchors:
        raise ValueError(f"anchor {anchor!r} is not declared in case.json")
    speed_kn = float(anchors[anchor]["speed_kn"])
    candidates: list[tuple[int, SuboffTowTankResistancePoint]] = []
    for index, point in enumerate(SUBOFF_TOW_TANK_RESISTANCE_TABLE14):
        if point.hull_type != "bare_hull" or point.configuration != 1:
            continue
        if abs(point.speed_knots - speed_kn) <= 0.02:
            candidates.append((index, point))
    if len(candidates) != 1:
        raise ValueError(f"anchor {anchor!r} must match exactly one bare-hull Table 14 point")
    index, point = candidates[0]
    return point, index


def _validate_series(series: Any, steps: int) -> list[dict[str, Any]]:
    if not isinstance(series, list) or len(series) != steps:
        raise ValueError(f"ct_time_series must contain exactly steps={steps} rows")
    rows: list[dict[str, Any]] = []
    for expected_step, item in enumerate(series, start=1):
        if not isinstance(item, dict):
            raise ValueError("ct_time_series rows must be objects")
        step = _as_int(f"ct_time_series[{expected_step - 1}].step", item.get("step", -1))
        if step != expected_step:
            raise ValueError(
                f"ct_time_series step mismatch at index {expected_step - 1}: "
                f"got={item.get('step')!r}"
            )
        value = float(item["ct_cv"])
        if not math.isfinite(value):
            raise ValueError(f"non-finite ct_cv at step {expected_step}")
        rows.append({"step": expected_step, "ct_cv": value})
    return rows


def _stationarity_comparison(
    got: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(expected, dict):
        raise ValueError("X46 evidence row must be an object")
    max_relative = 0.0
    comparisons: dict[str, Any] = {}
    for key in STATIONARITY_KEYS:
        if key not in expected:
            raise ValueError(f"X46 evidence missing key {key!r}")
        g = got.get(key)
        e = expected[key]
        if isinstance(e, bool) or e is None or isinstance(e, str):
            ok = g == e
            rel = 0.0 if ok else math.inf
        else:
            rel = _rel_diff(float(g), float(e))
            ok = rel <= 1e-12
        max_relative = max(max_relative, rel)
        comparisons[key] = {"got": g, "expected": e, "relative_difference": rel, "pass": ok}
    return {"pass": max_relative <= 1e-12, "max_relative_difference": max_relative, "fields": comparisons}


def _run_specs(case: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    specs: list[tuple[str, str, dict[str, Any]]] = []
    for role in ("primary", "diagnostics"):
        for spec in case["runs"][role]:
            specs.append((role, str(spec["id"]), spec))
    return specs



def adjudicate_primary(
    primary: Sequence[dict[str, Any]], *, g1_pass: bool, g2_pass: bool
) -> dict[str, Any]:
    """Apply numerical M1 plus the fail-closed S1 stationarity gate."""
    n_primary = len(primary)
    n_stationary = sum(bool(row["stationarity"]["stationary"]) for row in primary)
    n_numerical_pass = sum(bool(row["C_T"]["numerical_pass_5pct"]) for row in primary)
    n_eligible_pass = sum(bool(row["eligible_M1_pass"]) for row in primary)
    s1_pass = bool(primary) and n_stationary == n_primary
    numerical_m1_pass = n_numerical_pass >= 2
    overall_without_s1 = bool(primary and numerical_m1_pass and g1_pass and g2_pass)
    overall_with_s1 = bool(overall_without_s1 and s1_pass)
    return {
        "n_primary": n_primary,
        "n_primary_stationary": n_stationary,
        "n_numerical_M1_pass": n_numerical_pass,
        "n_eligible_M1_pass": n_eligible_pass,
        "s1_pass": s1_pass,
        "numerical_m1_pass": numerical_m1_pass,
        "overall_without_S1": overall_without_s1,
        "overall_with_S1": overall_with_s1,
    }

def build_payloads(
    *,
    repo: Path = REPO,
    case_path: Path | None = None,
    solver_dir: Path | None = None,
    refs_path: Path | None = None,
    published_results_path: Path | None = None,
    published_verdict_path: Path | None = None,
    x46_evidence_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Recompute candidate results, verdict, and audit from source artifacts."""
    case_path = case_path or repo / CASE_REL
    solver_dir = solver_dir or repo / SOLVER_DIR_REL
    refs_path = refs_path or repo / REFS_REL
    published_results_path = published_results_path or repo / PUBLISHED_RESULTS_REL
    published_verdict_path = published_verdict_path or repo / PUBLISHED_VERDICT_REL
    x46_evidence_path = x46_evidence_path or repo / X46_EVIDENCE_REL

    case = _load_json(case_path)
    refs = _load_json(refs_path)
    published_results = _load_json(published_results_path)
    published_verdict = _load_json(published_verdict_path)
    x46 = _load_json(x46_evidence_path)

    published_rows = {str(row["run_id"]): row for row in published_results["solver_runs"]}
    x46_rows = x46["runs"]
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    if rho <= 0.0 or wsa <= 0.0:
        raise ValueError("rho and WSA must be positive")

    source_files: dict[str, str] = {}
    for path in (case_path, refs_path, published_results_path, published_verdict_path, x46_evidence_path):
        source_files[path.relative_to(repo).as_posix()] = _sha256(path)

    rows: list[dict[str, Any]] = []
    for role, run_id, spec in _run_specs(case):
        path = solver_dir / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing solver artifact: {path.relative_to(repo).as_posix()}")
        source_files[path.relative_to(repo).as_posix()] = _sha256(path)
        blob = _load_json(path)
        meta = blob.get("benchmark_meta")
        cfg = blob.get("configuration")
        if not isinstance(meta, dict) or not isinstance(cfg, dict):
            raise ValueError(f"{run_id}: benchmark_meta and configuration must be objects")
        if str(meta.get("run_id")) != run_id:
            raise ValueError(f"{run_id}: benchmark_meta.run_id mismatch")
        if str(meta.get("anchor")) != str(spec["anchor"]):
            raise ValueError(f"{run_id}: anchor mismatch")
        if str(meta.get("grid")) != str(spec["grid"]):
            raise ValueError(f"{run_id}: grid mismatch")
        grid = case["grids"][str(spec["grid"])]
        expected_shape = [int(grid["nx"]), int(grid["ny"]), int(grid["nz"])]
        if list(meta.get("grid_shape", [])) != expected_shape:
            raise ValueError(f"{run_id}: grid_shape mismatch")
        steps = _as_int(f"{run_id}.steps", meta["steps"])
        if steps <= 0:
            raise ValueError(f"{run_id}: steps must be positive")
        series = _validate_series(blob.get("ct_time_series"), steps)

        declared_warmup = _as_int(f"{run_id}.warmup_steps", meta.get("warmup_steps", 0))
        window_start = _as_int(
            f"{run_id}.window_start_steps", meta.get("window_start_steps", declared_warmup)
        )
        if not 0 <= window_start <= steps:
            raise ValueError(f"{run_id}: window_start_steps outside [0, steps]")
        warmup_conflict = declared_warmup != window_start
        lattice_speed = float(cfg["lattice_speed"])
        if lattice_speed <= 0.0:
            raise ValueError(f"{run_id}: lattice_speed must be positive")

        stationarity = assess_run(
            series,
            nx=float(expected_shape[0]),
            lattice_speed=lattice_speed,
            warmup_steps=window_start,
            total_steps=steps,
        )
        if run_id not in x46_rows:
            raise ValueError(f"{run_id}: missing X46 stationarity evidence")
        stationarity_check = _stationarity_comparison(stationarity, x46_rows[run_id])
        if not stationarity_check["pass"]:
            raise ValueError(f"{run_id}: stationarity does not reproduce X46 evidence")

        point, point_index = _reference_point(case, str(spec["anchor"]))
        speed = float(point.speed_mps)
        rt = float(point.resistance_n)
        _require_close(f"{run_id}.anchor_speed_mps", float(meta["anchor_speed_mps"]), speed)
        _require_close(f"{run_id}.anchor_RT_N", float(meta["anchor_RT_N"]), rt)
        _require_close(f"{run_id}.wsa_m2", float(meta["wsa_m2"]), wsa)
        _require_close(f"{run_id}.rho_kg_m3", float(meta["rho_kg_m3"]), rho)
        ct_ref = rt / (0.5 * rho * speed**2 * wsa)
        ct_sim = float(stationarity["post_warmup_mean"])
        err_pct = 100.0 * (ct_sim - ct_ref) / ct_ref
        thresholds = case["predeclared_thresholds"]
        numerical_pass = abs(err_pct) <= float(thresholds["M1_pass_pct"])
        hard_pass = abs(err_pct) <= float(thresholds["M1_hard_gate_pct"])
        strict_pass = abs(err_pct) < float(thresholds["M1_strict_band_pct"])

        if run_id not in published_rows:
            raise ValueError(f"{run_id}: missing published results row")
        published_ct = float(published_rows[run_id]["Ct_sim_primary"])
        ct_rel_diff = _rel_diff(ct_sim, published_ct)
        if ct_rel_diff > 1e-12:
            raise ValueError(f"{run_id}: post-warmup C_T does not reproduce published results")
        _require_close(f"{run_id}.CT_ref_S0", ct_ref, float(published_rows[run_id]["CT_ref_S0"]))
        _require_close(f"{run_id}.err_pct_M1", err_pct, float(published_rows[run_id]["err_pct_M1"]))

        rows.append(
            {
                "run_id": run_id,
                "role": "primary" if role == "primary" else "diagnostic",
                "anchor": str(spec["anchor"]),
                "grid": str(spec["grid"]),
                "source_file": path.relative_to(repo).as_posix(),
                "source_sha256": source_files[path.relative_to(repo).as_posix()],
                "steps": steps,
                "grid_shape": expected_shape,
                "hull_length_lu": float(meta["hull_length_lu"]),
                "lattice_speed": lattice_speed,
                "warmup_metadata": {
                    "declared_warmup_steps": declared_warmup,
                    "window_start_steps": window_start,
                    "effective_warmup_steps": window_start,
                    "conflict": warmup_conflict,
                    "resolution": "window_start_steps is the effective post-warmup boundary",
                },
                "C_T": {
                    "post_warmup_mean": ct_sim,
                    "published_primary": published_ct,
                    "relative_difference": ct_rel_diff,
                    "reference": ct_ref,
                    "reference_pointer": (
                        "src/tensorlbm/suboff_reference_data.py::"
                        f"SUBOFF_TOW_TANK_RESISTANCE_TABLE14/{point_index}"
                    ),
                    "reference_speed_mps": speed,
                    "reference_resistance_n": rt,
                    "normalization": "C_T = R_T / (0.5 rho V^2 S_wetted)",
                    "WSA_m2": wsa,
                    "rho_kg_m3": rho,
                    "err_pct_M1": err_pct,
                    "numerical_pass_5pct": numerical_pass,
                    "within_15pct_hard_gate": hard_pass,
                    "strict_3pct": strict_pass,
                },
                "stationarity": stationarity,
                "stationarity_matches_X46": stationarity_check["pass"],
                "stationarity_max_relative_difference": stationarity_check["max_relative_difference"],
                "valid_for_M1": bool(stationarity["stationary"]),
                "eligible_M1_pass": bool(numerical_pass and stationarity["stationary"]),
            }
        )

    primary = [row for row in rows if row["role"] == "primary"]
    diagnostics = [row for row in rows if row["role"] == "diagnostic"]
    n_stationary = sum(bool(row["stationarity"]["stationary"]) for row in rows)
    not_stationary = [row["run_id"] for row in rows if not row["stationarity"]["stationary"]]
    warmup_conflicts = [row["run_id"] for row in rows if row["warmup_metadata"]["conflict"]]

    criteria = published_verdict.get("criteria", {})
    g1_pass = bool(criteria["G1_geometry"]["pass"])
    g2_pass = bool(criteria["G2_reference_spread"]["pass"])
    decision = adjudicate_primary(primary, g1_pass=g1_pass, g2_pass=g2_pass)
    n_primary_stationary = decision["n_primary_stationary"]
    n_numerical_pass = decision["n_numerical_M1_pass"]
    n_eligible_pass = decision["n_eligible_M1_pass"]
    s1_pass = decision["s1_pass"]
    overall_without_s1 = decision["overall_without_S1"]
    overall_with_s1 = decision["overall_with_S1"]

    results: dict[str, Any] = {
        "schema": "suboff-accuracy/x49/stationarity-aware-results/v1",
        "case_id": case["case_id"],
        "scope": "C_T, M1 and protocol stationarity recomputation; G1/G2 are inherited gates",
        "conventions": {
            "C_T_definition": "C_T = R_T / (0.5 rho V^2 S_wetted)",
            "flow_through_steps": "streamwise domain cells / lattice_speed, per case.json grid rationale",
            "effective_warmup": "window_start_steps when present, otherwise warmup_steps",
            "stationarity": "shared protocol three-item gate with at least 8 full flow-through blocks",
        },
        "source_files": source_files,
        "solver_runs": rows,
        "primary_runs": primary,
        "diagnostic_runs": diagnostics,
        "summary": {
            "n_solver_runs": len(rows),
            "n_primary": len(primary),
            "n_diagnostic": len(diagnostics),
            "n_stationary": n_stationary,
            "n_not_stationary": len(rows) - n_stationary,
            "n_primary_stationary": n_primary_stationary,
            "n_numerical_M1_pass": n_numerical_pass,
            "n_eligible_M1_pass": n_eligible_pass,
            "not_stationary_runs": not_stationary,
            "warmup_metadata_conflicts": warmup_conflicts,
        },
    }
    results["payload_sha256"] = _payload_sha256(results)

    if not s1_pass:
        blocking = "S1 protocol stationarity failed for: " + ", ".join(not_stationary)
        if n_numerical_pass < 2:
            blocking += "; numerical M1 also has fewer than 2 passing primary anchors"
    elif not overall_with_s1:
        blocking = "numerical M1 or inherited G1/G2 gate failed"
    else:
        blocking = None

    verdict: dict[str, Any] = {
        "schema": "suboff-accuracy/x49/stationarity-aware-verdict/v1",
        "case_id": case["case_id"],
        "overall": "PASS" if overall_with_s1 else "FAIL",
        "overall_without_S1": "PASS" if overall_without_s1 else "FAIL",
        "decision_rule": (
            "PASS requires numerical M1 at >=2 of 3 primary anchors, inherited G1/G2 passes, "
            "and S1: every declared primary anchor satisfies protocol stationarity."
        ),
        "criteria": {
            "G1_geometry": {
                "pass": g1_pass,
                "source_pointer": "/criteria/G1_geometry/pass",
                "provenance": "inherited from published verdict; not recomputed by X49",
            },
            "G2_reference_spread": {
                "pass": g2_pass,
                "source_pointer": "/criteria/G2_reference_spread/pass",
                "provenance": "inherited from published verdict; not recomputed by X49",
            },
            "M1_primary_anchor_error": {
                "n_anchors": len(primary),
                "n_numerical_pass": n_numerical_pass,
                "n_eligible_pass_after_S1": n_eligible_pass,
                "numerical_pass": n_numerical_pass >= 2,
                "per_anchor": [
                    {
                        "run_id": row["run_id"],
                        "CT_sim": row["C_T"]["post_warmup_mean"],
                        "CT_ref_S0": row["C_T"]["reference"],
                        "err_pct": row["C_T"]["err_pct_M1"],
                        "numerical_pass_5pct": row["C_T"]["numerical_pass_5pct"],
                        "strict_3pct": row["C_T"]["strict_3pct"],
                        "stationary": row["stationarity"]["stationary"],
                        "eligible_pass": row["eligible_M1_pass"],
                    }
                    for row in primary
                ],
            },
            "S1_protocol_stationarity": {
                "pass": s1_pass,
                "rule": "all declared primary anchors must satisfy protocol stationarity",
                "n_anchors": len(primary),
                "n_stationary": n_primary_stationary,
                "not_stationary_runs": [row["run_id"] for row in primary if not row["stationarity"]["stationary"]],
                "per_anchor": [
                    {
                        "run_id": row["run_id"],
                        "stationary": row["stationarity"]["stationary"],
                        "warmup_ftt": row["stationarity"]["warmup_ftt"],
                        "window_fraction": row["stationarity"]["window_fraction"],
                        "half_mean_drift_pct": row["stationarity"]["half_mean_drift_pct"],
                        "trend_pct": row["stationarity"]["trend_pct"],
                        "ci95_pct_ftt_blocks": row["stationarity"]["ci95_pct_ftt_blocks"],
                        "n_ftt_blocks": row["stationarity"]["n_ftt_blocks"],
                    }
                    for row in primary
                ],
            },
        },
        "honest_flags": {
            "not_stationary_runs": not_stationary,
            "warmup_metadata_conflicts": warmup_conflicts,
            "n_solver_runs": len(rows),
            "blocking_issue": blocking,
        },
        "explicit_answers": {
            "is_error_below_3pct": {
                "per_anchor": {row["run_id"]: bool(row["C_T"]["strict_3pct"]) for row in rows},
                "all_below_3pct": bool(rows) and all(bool(row["C_T"]["strict_3pct"]) for row in rows),
                "statement": "numerical error only; stationarity eligibility is reported separately",
            },
            "are_all_primary_stationary": s1_pass,
        },
    }
    verdict["payload_sha256"] = _payload_sha256(verdict)

    max_ct_rel = max((float(row["C_T"]["relative_difference"]) for row in rows), default=0.0)
    max_stationarity_rel = max(
        (float(row["stationarity_max_relative_difference"]) for row in rows), default=0.0
    )
    reproduction_checks = {
        "all_declared_runs_present": len(rows) == len(_run_specs(case)),
        "all_declared_primary_runs_present": len(primary) == len(case["runs"]["primary"]),
        "ct_reproduces_published_within_1e_12": max_ct_rel <= 1e-12,
        "stationarity_reproduces_X46_within_1e_12": max_stationarity_rel <= 1e-12,
        "warmup_conflicts_recorded_exactly": all(
            row["warmup_metadata"]["conflict"]
            == (row["warmup_metadata"]["declared_warmup_steps"] != row["warmup_metadata"]["window_start_steps"])
            for row in rows
        ),
    }
    preregistered_expectations = {
        "four_expected_runs": len(rows) == 4,
        "three_primary_runs": len(primary) == 3,
        "all_archived_runs_not_stationary": n_stationary == 0,
        "no_primary_stationary": n_primary_stationary == 0,
        "S1_fails_closed": s1_pass is False,
        "overall_remains_FAIL": verdict["overall"] == "FAIL",
        "warmup_conflicts_exposed": len(warmup_conflicts) == 4,
    }
    checks = {**reproduction_checks, **preregistered_expectations}
    audit: dict[str, Any] = {
        "schema": "suboff-accuracy/x49/stationarity-aware-audit/v1",
        "case_id": case["case_id"],
        "checks": checks,
        "reproduction_checks": reproduction_checks,
        "preregistered_expectations": preregistered_expectations,
        "reproduction_all_pass": all(reproduction_checks.values()),
        "all_checks_pass": all(checks.values()),
        "metrics": {
            "max_C_T_relative_difference": max_ct_rel,
            "max_stationarity_relative_difference": max_stationarity_rel,
            "n_runs": len(rows),
            "n_primary": len(primary),
            "n_stationary": n_stationary,
            "n_primary_stationary": n_primary_stationary,
            "n_numerical_M1_pass": n_numerical_pass,
            "n_eligible_M1_pass": n_eligible_pass,
            "overall_without_S1": verdict["overall_without_S1"],
            "overall_with_S1": verdict["overall"],
        },
        "payload_sha256": {
            "results": results["payload_sha256"],
            "verdict": verdict["payload_sha256"],
        },
        "source_files": source_files,
        "limitations": [
            "G1 and G2 are inherited from the published verdict and are not recomputed by X49.",
            "No solver step is run; this is a deterministic artifact update and evidence gate.",
            "A numerical M1 pass never implies validity when S1 stationarity fails.",
        ],
    }
    audit["payload_sha256"] = _payload_sha256(audit)
    return results, verdict, audit


def render_markdown(results: dict[str, Any], verdict: dict[str, Any], audit: dict[str, Any]) -> str:
    lines = [
        "# X49 — stationarity-aware benchmark candidates",
        "",
        "## Scope",
        "",
        "This update recomputes post-warmup C_T, numerical M1, and the shared protocol",
        "stationarity triple from the frozen case and four raw solver artifacts. G1/G2",
        "are inherited from the published verdict and are not recomputed here.",
        "",
        "## Results",
        "",
        "| run | role | C_T | reference | error (%) | stationary | warmup FTT | half drift (%) | trend (%) | CI95 (%) |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in results["solver_runs"]:
        st = row["stationarity"]
        ci = st["ci95_pct_ftt_blocks"]
        lines.append(
            f"| {row['run_id']} | {row['role']} | {row['C_T']['post_warmup_mean']:.12g} | "
            f"{row['C_T']['reference']:.12g} | {row['C_T']['err_pct_M1']:.6f} | "
            f"{st['stationary']} | {st['warmup_ftt']:.6f} | {st['half_mean_drift_pct']:.6f} | "
            f"{st['trend_pct']:.6f} | {'null' if ci is None else f'{ci:.6f}'} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- Overall with S1: **{verdict['overall']}**",
            f"- Overall without S1: **{verdict['overall_without_S1']}**",
            f"- Primary stationary: {audit['metrics']['n_primary_stationary']}/{audit['metrics']['n_primary']}",
            f"- Numerical M1 passes: {audit['metrics']['n_numerical_M1_pass']}/{audit['metrics']['n_primary']}",
            f"- Maximum C_T relative difference: {audit['metrics']['max_C_T_relative_difference']:.3e}",
            f"- Maximum stationarity relative difference: {audit['metrics']['max_stationarity_relative_difference']:.3e}",
            "",
            "## Interpretation",
            "",
            "All four archived runs are not stationary under the protocol. The candidate",
            "verdict therefore fails closed even though the numerical M1 errors are",
            "reproducible. The four top-level warmup metadata conflicts are exposed and",
            "resolved explicitly through window_start_steps.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "python tools/suboff_accuracy/x49_bench_update.py",
            "python tools/suboff_accuracy/x49_bench_update.py --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_payloads(out_dir: Path, results: dict[str, Any], verdict: dict[str, Any], audit: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        (RESULTS_NAME, results),
        (VERDICT_NAME, verdict),
        (AUDIT_NAME, audit),
    ):
        (out_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    (out_dir / MARKDOWN_NAME).write_text(render_markdown(results, verdict, audit), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify saved candidates without writing")
    parser.add_argument("--out-dir", type=Path, default=REPO / OUT_DIR_REL)
    args = parser.parse_args(argv)

    try:
        results, verdict, audit = build_payloads()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        print(f"X49 build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.check:
        expected = {
            RESULTS_NAME: results,
            VERDICT_NAME: verdict,
            AUDIT_NAME: audit,
        }
        for name, payload in expected.items():
            path = args.out_dir / name
            if not path.is_file():
                print(f"missing candidate: {path}", file=sys.stderr)
                return 1
            if _load_json(path) != payload:
                print(f"candidate mismatch: {path}", file=sys.stderr)
                return 1
        markdown = args.out_dir / MARKDOWN_NAME
        if not markdown.is_file() or markdown.read_text(encoding="utf-8") != render_markdown(results, verdict, audit):
            print(f"candidate mismatch: {markdown}", file=sys.stderr)
            return 1
    else:
        write_payloads(args.out_dir, results, verdict, audit)

    print(
        json.dumps(
            {
                "mode": "check" if args.check else "build",
                "overall": verdict["overall"],
                "overall_without_S1": verdict["overall_without_S1"],
                "n_runs": audit["metrics"]["n_runs"],
                "n_stationary": audit["metrics"]["n_stationary"],
                "n_primary_stationary": audit["metrics"]["n_primary_stationary"],
                "n_numerical_M1_pass": audit["metrics"]["n_numerical_M1_pass"],
                "max_C_T_relative_difference": audit["metrics"]["max_C_T_relative_difference"],
                "max_stationarity_relative_difference": audit["metrics"]["max_stationarity_relative_difference"],
                "reproduction_all_pass": audit["reproduction_all_pass"],
                "all_checks_pass": audit["all_checks_pass"],
                "results_sha256": results["payload_sha256"],
                "verdict_sha256": verdict["payload_sha256"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if audit["reproduction_all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
