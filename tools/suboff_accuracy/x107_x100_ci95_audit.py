#!/usr/bin/env python3
"""X107 - independent adversarial audit of the X100 corrected CI95.

The audit reimplements the AR(1) block-mean experiment without importing X100,
reproduces its 15 published cells, and tests the deployability of an effective-
block-count gate estimated from the same sample.  It runs no flow solver.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
X100_TOOL = ROOT / "tools/suboff_accuracy/x100_stationarity_calibration.py"
X100_EVIDENCE = ROOT / "docs/suboff_accuracy/X100_stationarity_calibration.json"
GATE_PATH = ROOT / "tools/suboff_accuracy/x59_stationarity_gate.py"
X59_EVIDENCE = ROOT / "docs/suboff_accuracy/X59_stationarity_gate.json"
SOLVER_RUNS = ROOT / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
OUT_JSON = ROOT / "docs/suboff_accuracy/X107_x100_ci95_audit.json"
OUT_MD = ROOT / "docs/suboff_accuracy/X107_x100_ci95_audit.md"

SCHEMA = "suboff-accuracy-x107-x100-ci95-audit/v1"
SIGMA = 0.01
BASE_TRIALS = 4000
EXT_TRIALS = 12000
BASE_N = (8, 16, 32)
BASE_PHI = (0.0, 0.25, 0.5, 0.75, 0.9)
BASE_SEED = 1000001
EXT_N = (8, 16, 32, 64)
EXT_PHI = (-0.5, 0.0, 0.25, 0.5, 0.75, 0.9)
EXT_REPLICATES = 3
NEFF_GATE = 9.0
COVERAGE_GATE = 0.90


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def row_hash(row: dict[str, Any]) -> str:
    body = {k: v for k, v in row.items() if k != "row_sha256"}
    return sha256_bytes(canonical_bytes(body))


def seal_row(row: dict[str, Any]) -> dict[str, Any]:
    row = dict(row)
    row["row_sha256"] = row_hash(row)
    return row


def seal_payload(payload: dict[str, Any]) -> dict[str, Any]:
    payload = dict(payload)
    payload.pop("evidence_core_sha256", None)
    payload["evidence_core_sha256"] = sha256_bytes(canonical_bytes(payload))
    return payload


def load_gate():
    spec = importlib.util.spec_from_file_location("x107_gate_under_test", GATE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load stationarity gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_simulation_args(trials: int, n: int, phi: float, sigma_rel: float) -> None:
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("trials must be a positive integer")
    if not isinstance(n, int) or isinstance(n, bool) or n < 2:
        raise ValueError("n must be an integer of at least two")
    if not math.isfinite(phi) or abs(phi) >= 1.0:
        raise ValueError("phi must be finite and strictly inside (-1, 1)")
    if not math.isfinite(sigma_rel) or sigma_rel < 0.0:
        raise ValueError("sigma_rel must be finite and nonnegative")


def simulate_ar1(seed: int, trials: int, n: int, phi: float, sigma_rel: float = SIGMA) -> np.ndarray:
    """Stationary Gaussian AR(1), matching the registered X100 data-generating law."""
    validate_simulation_args(trials, n, phi, sigma_rel)
    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal((trials, n))
    y = np.empty((trials, n), dtype=np.float64)
    y[:, 0] = eps[:, 0]
    scale = math.sqrt(max(0.0, 1.0 - phi * phi))
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + scale * eps[:, t]
    return 1.0 + sigma_rel * y


def inflation_factor(n: int, phi: float) -> float:
    validate_simulation_args(2, n, phi, 0.0)
    total = 1.0
    for k in range(1, n):
        total += 2.0 * (1.0 - k / n) * (phi**k)
    return math.sqrt(max(total, 1.0e-12))


def sample_bias_inflation_factor(n: int, phi: float) -> float:
    v = inflation_factor(n, phi) ** 2
    if n - v <= 0.0:
        raise ValueError("V must be below n")
    return math.sqrt(v * (n - 1.0) / (n - v))


def ar1_variance_factor(n: int, rho: np.ndarray) -> np.ndarray:
    total = np.ones_like(rho)
    power = np.ones_like(rho)
    for k in range(1, n):
        power = power * rho
        total = total + 2.0 * (1.0 - k / n) * power
    return np.maximum(total, 1.0e-6)


def coverage_cell(gate, n: int, phi: float, seed: int, trials: int = BASE_TRIALS) -> dict[str, Any]:
    """One clean-room cell, including oracle and sample-estimated n_eff gates."""
    means = simulate_ar1(seed, trials, n, phi)
    mean_hat = means.mean(axis=1)
    centred = means - mean_hat[:, None]
    variance = (centred * centred).sum(axis=1) / (n - 1)
    naive_se_abs = np.sqrt(variance / n)
    critical = gate.student_t_ppf975(n - 1)
    half_naive = critical * naive_se_abs

    denom = (centred * centred).sum(axis=1)
    numer = (centred[:, :-1] * centred[:, 1:]).sum(axis=1)
    safe = np.where(denom > 1.0e-300, denom, 1.0e-300)
    rho = np.where(denom > 1.0e-300, numer / safe, 0.0)
    rho = np.clip(rho * n / (n - 1.0), -0.95, 0.95)
    rho_bc = np.clip(rho + (1.0 + 3.0 * rho) / n, -0.95, 0.95)

    factor_plain = ar1_variance_factor(n, rho)
    factor_bc = ar1_variance_factor(n, rho_bc)
    factor_primary = np.maximum(factor_bc, 1.0)
    factor_primary = factor_primary * (n - 1.0) / np.maximum(n - factor_primary, 1.0e-3)
    half_primary = half_naive * np.sqrt(factor_primary)

    deviation = np.abs(mean_hat - 1.0)
    covered_naive = deviation <= half_naive
    covered_primary = deviation <= half_primary
    n_eff_raw = n * (1.0 - rho) / (1.0 + rho)
    n_eff_bc = n * (1.0 - rho_bc) / (1.0 + rho_bc)
    selected_raw = n_eff_raw >= NEFF_GATE
    selected_bc = n_eff_bc >= NEFF_GATE

    def conditional(mask: np.ndarray, covered: np.ndarray) -> tuple[int, int, float | None]:
        count = int(mask.sum())
        hits = int((mask & covered).sum())
        return count, hits, (hits / count if count else None)

    raw_count, raw_hits, raw_cov = conditional(selected_raw, covered_primary)
    bc_count, bc_hits, bc_cov = conditional(selected_bc, covered_primary)
    raw_naive_count, raw_naive_hits, raw_naive_cov = conditional(selected_raw, covered_naive)
    bc_naive_count, bc_naive_hits, bc_naive_cov = conditional(selected_bc, covered_naive)

    theory = inflation_factor(n, phi)
    theory_sb = sample_bias_inflation_factor(n, phi)
    observed_ratio = float(np.std(mean_hat, ddof=1) / float(np.mean(naive_se_abs)))
    naive_pct = float(np.median(half_naive / np.abs(mean_hat) * 100.0))
    primary_pct = float(np.median(half_primary / np.abs(mean_hat) * 100.0))
    unconditional = float(covered_primary.mean())
    row: dict[str, Any] = {
        "n_blocks": n,
        "phi": phi,
        "trials": trials,
        "seed": seed,
        "sigma_block_cv": SIGMA,
        "effective_blocks_theory": n * (1.0 - phi) / (1.0 + phi),
        "t_critical_975": critical,
        "inflation_theory": theory,
        "inflation_theory_sample_bias": theory_sb,
        "inflation_observed": observed_ratio,
        "inflation_relative_error": abs(observed_ratio - theory) / theory,
        "inflation_relative_error_sample_bias": abs(observed_ratio - theory_sb) / theory_sb,
        "coverage_naive_ci95": float(covered_naive.mean()),
        "coverage_plugin_plain_ci95": float((deviation <= half_naive * np.sqrt(np.maximum(factor_plain, 1.0e-6))).mean()),
        "coverage_plugin_biascorr_ci95": float((deviation <= half_naive * np.sqrt(np.maximum(factor_bc, 1.0e-6))).mean()),
        "coverage_corrected_ci95": unconditional,
        "median_naive_ci95_pct": naive_pct,
        "median_corrected_ci95_pct": primary_pct,
        "median_corrected_over_naive_ratio": primary_pct / naive_pct,
        "mean_rho_hat": float(rho.mean()),
        "mean_rho_hat_bias_corrected": float(rho_bc.mean()),
        "median_abs_rho_hat": float(np.median(np.abs(rho))),
        "covered_naive_count": int(covered_naive.sum()),
        "covered_corrected_count": int(covered_primary.sum()),
        "selected_raw_ge9_count": raw_count,
        "covered_corrected_raw_ge9_count": raw_hits,
        "coverage_corrected_given_raw_ge9": raw_cov,
        "covered_naive_raw_ge9_count": raw_naive_hits,
        "coverage_naive_given_raw_ge9": raw_naive_cov,
        "selected_bc_ge9_count": bc_count,
        "covered_corrected_bc_ge9_count": bc_hits,
        "coverage_corrected_given_bc_ge9": bc_cov,
        "covered_naive_bc_ge9_count": bc_naive_hits,
        "coverage_naive_given_bc_ge9": bc_naive_cov,
        "selected_raw_ge9_fraction": raw_count / trials,
        "selected_bc_ge9_fraction": bc_count / trials,
        "gating_deficit_raw": unconditional - raw_cov if raw_cov is not None else None,
        "gating_deficit_bc": unconditional - bc_cov if bc_cov is not None else None,
    }
    return seal_row(row)


def baseline_rows(gate) -> list[dict[str, Any]]:
    rows = []
    offset = 0
    for n in BASE_N:
        for phi in BASE_PHI:
            rows.append(coverage_cell(gate, n, phi, BASE_SEED + offset, BASE_TRIALS))
            offset += 1
    return rows


def compare_baseline(rows: Sequence[dict[str, Any]], published: dict[str, Any]) -> dict[str, Any]:
    published_rows = {(r["n_blocks"], r["phi"]): r for r in published["coverage"]}
    comparisons = []
    for row in rows:
        ref = published_rows[(row["n_blocks"], row["phi"])]
        diffs = {key: abs(float(row[key]) - float(ref[key])) for key in ref}
        comparisons.append({
            "n_blocks": row["n_blocks"],
            "phi": row["phi"],
            "max_abs_diff": max(diffs.values()),
            "all_exact": all(value == 0.0 for value in diffs.values()),
            "field_diffs": diffs,
        })
    return {
        "n_cells": len(comparisons),
        "n_exact": sum(c["all_exact"] for c in comparisons),
        "max_abs_diff": max(c["max_abs_diff"] for c in comparisons),
        "cells": comparisons,
    }


def extended_rows(gate) -> list[dict[str, Any]]:
    rows = []
    cell = 0
    for n in EXT_N:
        for phi in EXT_PHI:
            for rep in range(EXT_REPLICATES):
                seed = 7100001 + cell * 17 + rep * 1009
                row = coverage_cell(gate, n, phi, seed, EXT_TRIALS)
                row["replicate"] = rep
                row["row_sha256"] = row_hash(row)
                rows.append(row)
            cell += 1
    return rows


def aggregate_extended(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["n_blocks"], row["phi"]), []).append(row)
    aggregate = []
    for (n, phi), group in sorted(groups.items()):
        trials = sum(r["trials"] for r in group)

        def mean(key: str) -> float:
            return float(np.mean([r[key] for r in group]))

        def conditional(count_key: str, hit_key: str) -> tuple[int, int, float | None]:
            count = sum(r[count_key] for r in group)
            hits = sum(r[hit_key] for r in group)
            return count, hits, hits / count if count else None

        raw_count, raw_hits, raw_cov = conditional("selected_raw_ge9_count", "covered_corrected_raw_ge9_count")
        bc_count, bc_hits, bc_cov = conditional("selected_bc_ge9_count", "covered_corrected_bc_ge9_count")
        unconditional = sum(r["covered_corrected_count"] for r in group) / trials
        aggregate.append({
            "n_blocks": n,
            "phi": phi,
            "replicates": len(group),
            "trials": trials,
            "effective_blocks_theory": n * (1.0 - phi) / (1.0 + phi),
            "true_neff_ge9": n * (1.0 - phi) / (1.0 + phi) >= NEFF_GATE,
            "coverage_corrected_ci95": unconditional,
            "coverage_corrected_min_replicate": min(r["coverage_corrected_ci95"] for r in group),
            "coverage_corrected_max_replicate": max(r["coverage_corrected_ci95"] for r in group),
            "selected_raw_ge9_count": raw_count,
            "selected_raw_ge9_fraction": raw_count / trials,
            "coverage_corrected_given_raw_ge9": raw_cov,
            "gating_deficit_raw": unconditional - raw_cov if raw_cov is not None else None,
            "selected_bc_ge9_count": bc_count,
            "selected_bc_ge9_fraction": bc_count / trials,
            "coverage_corrected_given_bc_ge9": bc_cov,
            "gating_deficit_bc": unconditional - bc_cov if bc_cov is not None else None,
            "mean_rho_hat": mean("mean_rho_hat"),
            "mean_rho_hat_bias_corrected": mean("mean_rho_hat_bias_corrected"),
        })
    return aggregate


def subblock_diagnostic(gate, values: Sequence[float], warmup_steps: int, n_blocks: int = 8) -> dict[str, Any] | None:
    post = np.asarray(values[warmup_steps:], dtype=np.float64)
    if len(post) < 2 * n_blocks:
        return None
    size = len(post) // n_blocks
    trimmed = post[len(post) - size * n_blocks:]
    means = trimmed.reshape(n_blocks, size).mean(axis=1)
    critical = gate.student_t_ppf975(n_blocks - 1)
    mean_hat = float(means.mean())
    centred = means - mean_hat
    variance = float((centred * centred).sum() / (n_blocks - 1))
    naive_pct = critical * math.sqrt(variance / n_blocks) / max(abs(mean_hat), 1.0e-30) * 100.0
    denom = float((centred * centred).sum())
    rho = float((centred[:-1] * centred[1:]).sum() / denom) if denom > 0.0 else 0.0
    rho = min(max(rho * n_blocks / (n_blocks - 1.0), -0.95), 0.95)
    rho_bc = min(max(rho + (1.0 + 3.0 * rho) / n_blocks, -0.95), 0.95)
    factor = max(float(ar1_variance_factor(n_blocks, np.array([rho_bc]))[0]), 1.0)
    factor = factor * (n_blocks - 1.0) / max(n_blocks - factor, 1.0e-3)
    corrected_pct = naive_pct * math.sqrt(factor)
    return {
        "n_blocks": n_blocks,
        "block_samples": size,
        "naive_ci95_pct": naive_pct,
        "corrected_ci95_pct": corrected_pct,
        "corrected_over_naive_ratio": corrected_pct / naive_pct,
        "block_lag1_rho_hat": rho,
        "block_lag1_rho_hat_bias_corrected": rho_bc,
    }


def archive_audit(gate, published: dict[str, Any]) -> dict[str, Any]:
    reference = json.loads(X59_EVIDENCE.read_text(encoding="utf-8"))
    reference_runs = reference["benchmark"]["runs"]
    published_runs = {r["run_id"]: r for r in published["archive"]["runs"]}
    rows = []
    for path in sorted(SOLVER_RUNS.glob("*.json")):
        blob = json.loads(path.read_text(encoding="utf-8"))
        meta = blob.get("benchmark_meta", {})
        config = blob.get("configuration", {})
        run_id = str(meta.get("run_id", path.stem))
        series = blob.get("ct_time_series", [])
        total_steps = int(meta.get("total_steps", meta.get("steps", len(series))))
        warmup_steps = int(meta.get("window_start_steps", meta.get("warmup_steps", 0)))
        nx = float(meta["grid_shape"][0])
        ftt = nx / float(config["lattice_speed"])
        values = [float(row["ct_cv"]) for row in series]
        result = gate.assess_stationarity(
            values,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            flow_through_steps=ftt,
            ci_threshold_pct=1.0,
            half_window_diff_threshold_pct=2.0,
            trend_threshold_pct=1.0,
            min_blocks=8,
            min_window_fraction=0.20,
        )
        stored = reference_runs[run_id]["result"]
        x59_pairs = (
            ("stationary", "stationary"),
            ("n_complete_ftt_blocks", "n_complete_ftt_blocks"),
            ("ci95_pct_ftt_blocks", "ci95_pct_ftt_blocks"),
            ("half_mean_drift_pct", "half_mean_drift_pct"),
            ("trend_pct", "trend_pct"),
        )
        x59_agrees = True
        for mine, theirs in x59_pairs:
            a, b = result[mine], stored[theirs]
            if isinstance(a, bool) or isinstance(b, bool):
                x59_agrees = x59_agrees and bool(a) == bool(b)
            elif a is None or b is None:
                x59_agrees = x59_agrees and a is None and b is None
            else:
                x59_agrees = x59_agrees and abs(float(a) - float(b)) <= 1.0e-12 * max(abs(float(a)), abs(float(b)), 1.0e-30)
        diagnostic = subblock_diagnostic(gate, values, warmup_steps)
        pub = published_runs[run_id]
        numeric_pairs = [
            (result["n_complete_ftt_blocks"], pub["n_complete_ftt_blocks"]),
            (result["ci95_pct_ftt_blocks"], pub["protocol_ci95_pct"]),
            (result["half_mean_drift_pct"], pub["x59_comparison"]["half_mean_drift_pct"]["x100"]),
            (result["trend_pct"], pub["x59_comparison"]["trend_pct"]["x100"]),
        ]
        if diagnostic is not None and pub["diagnostic_subblocks"] is not None:
            for key in ("naive_ci95_pct", "corrected_ci95_pct", "corrected_over_naive_ratio", "block_lag1_rho_hat", "block_lag1_rho_hat_bias_corrected"):
                numeric_pairs.append((diagnostic[key], pub["diagnostic_subblocks"][key]))
        diffs = [abs(float(a) - float(b)) for a, b in numeric_pairs if a is not None and b is not None]
        x100_agrees = (
            bool(result["stationary"]) == bool(pub["gate_stationary"])
            and result["n_complete_ftt_blocks"] == pub["n_complete_ftt_blocks"]
            and max(diffs, default=0.0) <= 1.0e-12
        )
        rows.append({
            "run_id": run_id,
            "source_path": str(path.relative_to(ROOT)),
            "source_sha256": file_sha256(path),
            "x100_max_abs_diff": max(diffs, default=0.0),
            "x100_agrees": x100_agrees,
            "x59_agrees": x59_agrees,
            "gate_stationary": bool(result["stationary"]),
            "n_complete_ftt_blocks": result["n_complete_ftt_blocks"],
            "diagnostic_subblocks": diagnostic,
        })
    return {
        "n_runs": len(rows),
        "n_x100_agreements": sum(r["x100_agrees"] for r in rows),
        "n_x59_agreements": sum(r["x59_agrees"] for r in rows),
        "n_stationary": sum(r["gate_stationary"] for r in rows),
        "max_abs_diff": max((r["x100_max_abs_diff"] for r in rows), default=0.0),
        "runs": rows,
    }


def summarize(baseline: dict[str, Any], extended: Sequence[dict[str, Any]], archive: dict[str, Any]) -> dict[str, Any]:
    oracle_cells = [r for r in extended if r["true_neff_ge9"]]
    raw_failures = [r for r in oracle_cells if r["coverage_corrected_given_raw_ge9"] is None or r["coverage_corrected_given_raw_ge9"] < COVERAGE_GATE]
    bc_failures = [r for r in oracle_cells if r["coverage_corrected_given_bc_ge9"] is None or r["coverage_corrected_given_bc_ge9"] < COVERAGE_GATE]
    max_raw_deficit = max((r["gating_deficit_raw"] for r in oracle_cells if r["gating_deficit_raw"] is not None), default=None)
    max_bc_deficit = max((r["gating_deficit_bc"] for r in oracle_cells if r["gating_deficit_bc"] is not None), default=None)
    return {
        "baseline_cells": baseline["n_cells"],
        "baseline_exact_cells": baseline["n_exact"],
        "baseline_max_abs_diff": baseline["max_abs_diff"],
        "archive_runs": archive["n_runs"],
        "archive_x100_agreements": archive["n_x100_agreements"],
        "archive_x59_agreements": archive["n_x59_agreements"],
        "archive_max_abs_diff": archive["max_abs_diff"],
        "extended_cells": len(extended),
        "extended_seed_rows": len(extended) * EXT_REPLICATES,
        "oracle_neff_ge9_cells": len(oracle_cells),
        "oracle_min_corrected_coverage": min(r["coverage_corrected_ci95"] for r in oracle_cells),
        "raw_estimated_gate_failure_cells": len(raw_failures),
        "bc_estimated_gate_failure_cells": len(bc_failures),
        "raw_failure_cells": [{"n_blocks": r["n_blocks"], "phi": r["phi"], "coverage": r["coverage_corrected_given_raw_ge9"]} for r in raw_failures],
        "bc_failure_cells": [{"n_blocks": r["n_blocks"], "phi": r["phi"], "coverage": r["coverage_corrected_given_bc_ge9"]} for r in bc_failures],
        "max_raw_gating_deficit": max_raw_deficit,
        "max_bc_gating_deficit": max_bc_deficit,
        "coverage_gate": COVERAGE_GATE,
        "neff_gate": NEFF_GATE,
        "solver_steps": 0,
        "remote_jobs": 0,
    }


def build_payload(prereg_path: Path | None = None) -> dict[str, Any]:
    gate = load_gate()
    published = json.loads(X100_EVIDENCE.read_text(encoding="utf-8"))
    base = baseline_rows(gate)
    baseline = compare_baseline(base, published)
    ext_rows = extended_rows(gate)
    ext = aggregate_extended(ext_rows)
    archive = archive_audit(gate, published)
    summary = summarize(baseline, ext, archive)
    prereg_snapshot = json.loads(prereg_path.read_text(encoding="utf-8")) if prereg_path else None
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X107",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": {
            "kind": "deterministic statistical adversarial audit",
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_C_T_claim": False,
            "independence": "No import of X100; shared X59 gate is used only for its frozen Student-t quantile and archived replay.",
        },
        "sources": {
            "x100_tool": {"path": str(X100_TOOL.relative_to(ROOT)), "sha256": file_sha256(X100_TOOL)},
            "x100_evidence": {"path": str(X100_EVIDENCE.relative_to(ROOT)), "sha256": file_sha256(X100_EVIDENCE)},
            "x59_gate": {"path": str(GATE_PATH.relative_to(ROOT)), "sha256": file_sha256(GATE_PATH)},
            "x59_evidence": {"path": str(X59_EVIDENCE.relative_to(ROOT)), "sha256": file_sha256(X59_EVIDENCE)},
        },
        "prereg_snapshot": prereg_snapshot,
        "prereg_snapshot_sha256": sha256_bytes(canonical_bytes(prereg_snapshot)) if prereg_snapshot is not None else None,
        "design": {
            "sigma_block_cv": SIGMA,
            "baseline_trials": BASE_TRIALS,
            "extended_trials": EXT_TRIALS,
            "baseline_n": list(BASE_N),
            "baseline_phi": list(BASE_PHI),
            "extended_n": list(EXT_N),
            "extended_phi": list(EXT_PHI),
            "extended_replicates": EXT_REPLICATES,
            "neff_gate": NEFF_GATE,
            "coverage_gate": COVERAGE_GATE,
        },
        "baseline": base,
        "baseline_comparison": baseline,
        "extended_seed_rows": ext_rows,
        "extended": ext,
        "archive": archive,
        "summary": summary,
        "verdict": {
            "baseline_reproduced": baseline["n_exact"] == baseline["n_cells"] and baseline["max_abs_diff"] <= 1.0e-12,
            "archive_reproduced": archive["n_x100_agreements"] == archive["n_runs"] and archive["max_abs_diff"] <= 1.0e-12,
            "oracle_claim_holds": summary["oracle_min_corrected_coverage"] >= COVERAGE_GATE,
            "estimated_gate_claim_holds": summary["raw_estimated_gate_failure_cells"] == 0 and summary["bc_estimated_gate_failure_cells"] == 0,
            "disposition": "request_changes_before_using_sample_estimated_neff_as_a_production_gate" if summary["raw_estimated_gate_failure_cells"] or summary["bc_estimated_gate_failure_cells"] else "approve_with_notes",
        },
    }
    return seal_payload(payload)


def _finite_tree(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    return True


def validate_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    if payload.get("lane") != "X107":
        errors.append("lane mismatch")
    if not _finite_tree(payload):
        errors.append("nonfinite value")
    core = payload.get("evidence_core_sha256")
    body = {k: v for k, v in payload.items() if k != "evidence_core_sha256"}
    if core != sha256_bytes(canonical_bytes(body)):
        errors.append("evidence core hash mismatch")
    for name, source in payload.get("sources", {}).items():
        path = ROOT / source.get("path", "")
        if not path.is_file() or file_sha256(path) != source.get("sha256"):
            errors.append(f"source hash mismatch: {name}")
    prereg = payload.get("prereg_snapshot")
    prereg_hash = payload.get("prereg_snapshot_sha256")
    if prereg is not None and sha256_bytes(canonical_bytes(prereg)) != prereg_hash:
        errors.append("prereg snapshot hash mismatch")
    for section in ("baseline", "extended_seed_rows"):
        for index, row in enumerate(payload.get(section, [])):
            if row.get("row_sha256") != row_hash(row):
                errors.append(f"row hash mismatch: {section}[{index}]")
    summary = payload.get("summary", {})
    if summary.get("baseline_cells") != len(payload.get("baseline", [])):
        errors.append("baseline count mismatch")
    if summary.get("extended_cells") != len(payload.get("extended", [])):
        errors.append("extended count mismatch")
    if summary.get("extended_seed_rows") != len(payload.get("extended_seed_rows", [])):
        errors.append("extended seed-row count mismatch")
    if summary.get("archive_runs") != len(payload.get("archive", {}).get("runs", [])):
        errors.append("archive count mismatch")
    verdict = payload.get("verdict", {})
    expected_disposition = "request_changes_before_using_sample_estimated_neff_as_a_production_gate" if summary.get("raw_estimated_gate_failure_cells", 0) or summary.get("bc_estimated_gate_failure_cells", 0) else "approve_with_notes"
    if verdict.get("disposition") != expected_disposition:
        errors.append("disposition mismatch")
    return errors


def deep_check(payload: dict[str, Any]) -> list[str]:
    errors = validate_payload(payload)
    if errors:
        return errors
    gate = load_gate()
    published = json.loads(X100_EVIDENCE.read_text(encoding="utf-8"))
    recomputed_base = baseline_rows(gate)
    if recomputed_base != payload["baseline"]:
        errors.append("baseline rows do not reproduce")
    recomputed_ext = extended_rows(gate)
    if recomputed_ext != payload["extended_seed_rows"]:
        errors.append("extended rows do not reproduce")
    if aggregate_extended(recomputed_ext) != payload["extended"]:
        errors.append("extended aggregate does not reproduce")
    if archive_audit(gate, published) != payload["archive"]:
        errors.append("archive replay does not reproduce")
    return errors


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# X107 - independent audit of the X100 corrected CI95",
        "",
        "**Disposition: request changes before using a sample-estimated effective-block count as a production gate.**",
        "",
        "## Scope and method",
        "",
        "The audit reimplements the registered Gaussian AR(1) block-mean experiment without importing X100. "
        "It reproduces all 15 X100 coverage cells, replays the four archived force histories through the frozen gate, "
        "and extends the design to `n=8/16/32/64`, `phi=-0.5/0/0.25/0.5/0.75/0.9`, and three independent seeds per cell. "
        "No flow-solver step, physical C_T, or remote job is used.",
        "",
        "For each trial the audit computes the X100 corrected interval and two deployable selectors: "
        "`n_eff = n(1-rho_hat)/(1+rho_hat) >= 9` using the raw lag-1 estimate and using its bias-corrected estimate. "
        "Conditional coverage is measured on the selected trials; this is the relevant coverage if selection is part of reporting.",
        "",
        "## Baseline reproduction",
        "",
        f"- X100 cells reproduced exactly: **{s['baseline_exact_cells']}/{s['baseline_cells']}**; maximum absolute field difference **{s['baseline_max_abs_diff']:.3g}**.",
        f"- Archived runs agreeing with X100: **{s['archive_x100_agreements']}/{s['archive_runs']}**; maximum absolute difference **{s['archive_max_abs_diff']:.3g}**.",
        "",
        "| n | phi | true n_eff | X100 corrected | X107 corrected | raw-estimated gate coverage | bias-corrected gate coverage |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    published = {(r["n_blocks"], r["phi"]): r for r in json.loads(X100_EVIDENCE.read_text(encoding="utf-8"))["coverage"]}
    for row in payload["baseline"]:
        ref = published[(row["n_blocks"], row["phi"])]
        lines.append(
            f"| {row['n_blocks']} | {row['phi']:.2f} | {row['effective_blocks_theory']:.3f} | "
            f"{ref['coverage_corrected_ci95']:.6f} | {row['coverage_corrected_ci95']:.6f} | "
            f"{row['coverage_corrected_given_raw_ge9']:.6f} | {row['coverage_corrected_given_bc_ge9']:.6f} |"
        )
    lines += [
        "",
        "## Extended grid",
        "",
        f"Oracle cells with true `n_eff >= 9`: **{s['oracle_neff_ge9_cells']}**; minimum unconditional corrected coverage **{s['oracle_min_corrected_coverage']:.6f}**.",
        f"Raw-estimated gate failures below 0.90: **{s['raw_estimated_gate_failure_cells']}**; bias-corrected-estimated gate failures: **{s['bc_estimated_gate_failure_cells']}**.",
        f"Maximum coverage deficit from raw-estimated selection: **{s['max_raw_gating_deficit']:.6f}**; from bias-corrected selection: **{s['max_bc_gating_deficit']:.6f}**.",
        "",
        "| n | phi | true n_eff | unconditional corrected | raw-selected fraction | raw-selected coverage | BC-selected fraction | BC-selected coverage |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["extended"]:
        lines.append(
            f"| {row['n_blocks']} | {row['phi']:.2f} | {row['effective_blocks_theory']:.3f} | "
            f"{row['coverage_corrected_ci95']:.6f} | {row['selected_raw_ge9_fraction']:.6f} | "
            f"{row['coverage_corrected_given_raw_ge9']:.6f} | {row['selected_bc_ge9_fraction']:.6f} | "
            f"{row['coverage_corrected_given_bc_ge9']:.6f} |"
        )
    lines += [
        "",
        "## Severity-ranked findings",
        "",
        "1. **High if deployed as a gate - oracle/deployment gap.** X100's `>=0.91` statement is reproduced only when cells are selected by the true generating `phi`. "
        "Selecting trials with an `n_eff` estimated from the same blocks preferentially keeps narrow intervals. "
        f"The largest measured deficit is {s['max_bc_gating_deficit']:.6f} for the bias-corrected estimate and {s['max_raw_gating_deficit']:.6f} for the raw estimate.",
        "2. **Medium - the published grid already contains the failure mode.** The baseline table above shows that even X100's own `n=16, phi=0.25` and `n=32, phi=0.5` cells lose nominal coverage when the recommended sample estimate is used as a selector.",
        "3. **Non-blocking - the corrected interval itself is not refuted.** All extended oracle cells retain unconditional corrected coverage at or above 0.90. The defect is the unsupported deployment claim, not the AR(1) interval formula.",
        "",
        "## Checks and limitations",
        "",
        "- `--check` recomputes all 15 baseline cells, all 72 extended seed rows, the 24-cell aggregate, and all four archived replays.",
        "- The evidence core and every seed row are SHA-256 bound; the test suite injects at least 12 evidence mutations and requires rejection.",
        "- The process model remains Gaussian AR(1) at block level. Heavy tails, changepoints, nonstationary variance, and solver-specific force spectra are not covered.",
        "- No physical C_T is reported; the 3% physical-accuracy question is not applicable to this statistical audit.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/suboff_accuracy/x107_x100_ci95_audit.py --check",
        "PYTHONPATH=src pytest -q tools/suboff_accuracy/x107_test_x100_ci95_audit.py",
        "```",
        "",
        "Status: pending independent review.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prereg", type=Path, default=None, help="optional pre-registration snapshot to bind")
    args = parser.parse_args(argv)
    if args.build:
        payload = build_payload(args.prereg)
        OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
        print(f"build: PASS; disposition={payload['verdict']['disposition']}")
        return 0
    if args.check:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        errors = deep_check(payload)
        print("check: PASS" if not errors else "check: FAIL " + "; ".join(errors[:8]))
        return 0 if not errors else 1
    parser.error("select --build or --check")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
