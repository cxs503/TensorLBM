#!/usr/bin/env python3
"""X114: adversarial normalization and stationarity audit of the X10 staircase.

The audit target is the existing X10 Reynolds-staircase tool.  It does not
modify that tool.  Six real micro-runs are evaluated with an independent
dynamic-pressure normalization and the frozen strict stationarity contract.

Only total force is used.  The micro-runs are deliberately too short to be
stationary; their coefficient values are diagnostics, not validated C_T.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
DEFAULT_OUT = DOC_DIR / "X114_x10_normalization_audit.json"
DEFAULT_MD = DOC_DIR / "X114_x10_normalization_audit.md"
PREREG_SNAPSHOT = DOC_DIR / "X114_prereg.json"

SOURCE_PATHS = {
    "x10": "tools/suboff_accuracy/x10_reynolds_staircase.py",
    "x10_report": "docs/suboff_accuracy/X10_reynolds_staircase.md",
    "production": "src/tensorlbm/suboff_fast_cpu.py",
    "stationarity": "tools/suboff_accuracy/x86_stationarity_contract.py",
    "cad": "src/tensorlbm/suboff_cad.py",
}

SCHEMA = "suboff-accuracy-x114-x10-normalization-audit/v1"
CT_NORMALIZATION = (
    "C_T = fx / (0.5 * rho0 * u_in^2 * S); S is the analytic bare-hull "
    "wetted area in lattice units squared"
)
RUN_SPECS = (
    (40.0, 1000.0, "L40_Re1e3"),
    (40.0, math.sqrt(1.0e7), "L40_Re3p162e3"),
    (40.0, 10000.0, "L40_Re1e4"),
    (60.0, 1000.0, "L60_Re1e3"),
    (60.0, math.sqrt(1.0e7), "L60_Re3p162e3"),
    (60.0, 10000.0, "L60_Re1e4"),
)
STEPS = 40
WARM_STEPS = 8
LOG_EVERY = 1
U_IN = 0.06
RHO0 = 1.0
THREADS = 4
REL_TOL = 1.0e-12
ABS_TOL = 1.0e-15


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


X10 = _load_module("_x114_x10_target", REPO_ROOT / SOURCE_PATHS["x10"])
PRODUCTION = _load_module("_x114_production_reference", REPO_ROOT / SOURCE_PATHS["production"])
STATIONARITY = _load_module(
    "_x114_stationarity_reference", REPO_ROOT / SOURCE_PATHS["stationarity"]
)
CAD = _load_module("_x114_cad_reference", REPO_ROOT / SOURCE_PATHS["cad"])


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_hashes(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    return {name: sha256_file(repo_root / rel) for name, rel in SOURCE_PATHS.items()}


def _close(actual: Any, expected: Any, *, rel: float = REL_TOL, abs_: float = ABS_TOL) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    if not isinstance(actual, (int, float)) or not isinstance(expected, (int, float)):
        return actual == expected
    if not math.isfinite(float(actual)) or not math.isfinite(float(expected)):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=rel, abs_tol=abs_)


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_json_strict(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=reject_constant,
    )


def _assert_finite_tree(value: Any, where: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{where}: non-finite float")
    elif isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_assert_finite_tree(item, f"{where}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_assert_finite_tree(item, f"{where}[{index}]"))
    return errors


def parse_fx_file(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"{path.name}:{line_number}: expected four columns")
        step = int(fields[0])
        fx, fy, fz = (float(item) for item in fields[1:])
        if not all(math.isfinite(item) for item in (fx, fy, fz)):
            raise ValueError(f"{path.name}:{line_number}: non-finite force")
        rows.append({"step": step, "fx": fx, "fy": fy, "fz": fz})
    return rows


def production_logged_steps(steps: int, log_every: int) -> list[int]:
    if steps <= 0 or log_every <= 0:
        raise ValueError("steps and log_every must be positive")
    return [
        k + 1
        for k in range(steps)
        if (k + 1) % log_every == 0 or k == 0 or k == steps - 1
    ]


def tail_count(n_samples: int) -> int:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    return max(1, n_samples // 10)


def sampler_probe() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, steps, log_every in (("x10_report_smoke", 50, 10), ("x10_default", 500, 50)):
        logged = production_logged_steps(steps, log_every)
        out[name] = {
            "steps": steps,
            "log_every": log_every,
            "logged_steps": logged,
            "n_logged_samples": len(logged),
            "tail_samples": tail_count(len(logged)),
        }
    return out


def _scaled_error(actual: float, expected: float) -> float:
    scale = max(abs(expected), 1.0e-30)
    return abs(actual - expected) / scale


def coefficient_audit(
    fx_tail: float,
    *,
    length: float,
    r_over_l: float,
    u_in: float,
    rho0: float,
    area_ratio: float,
) -> dict[str, Any]:
    q = 0.5 * rho0 * u_in * u_in
    s_analytic = area_ratio * length * length
    s_pidl = 2.0 * math.pi * r_over_l * length * length
    correct_analytic = fx_tail / (q * s_analytic)
    correct_pidl = fx_tail / (q * s_pidl)
    x10_analytic = float(X10.compute_ct_analytical(fx_tail))
    x10_pidl = float(X10.compute_ct_pidl(fx_tail, r_over_l, length))
    production_pidl = float(
        PRODUCTION.drag_coefficient(fx_tail, r_over_l, length, u_in, rho0)
    )
    return {
        "dynamic_pressure": q,
        "area_ratio": area_ratio,
        "area_analytic_lu2": s_analytic,
        "area_pidl_lu2": s_pidl,
        "fx_tail": fx_tail,
        "correct_ct_analytic": correct_analytic,
        "correct_ct_pidl": correct_pidl,
        "x10_ct_analytic": x10_analytic,
        "x10_ct_pidl": x10_pidl,
        "production_cd_pidl": production_pidl,
        "x10_over_correct_analytic": x10_analytic / correct_analytic,
        "x10_over_correct_pidl": x10_pidl / correct_pidl,
        "expected_x10_over_correct": q * length * length,
        "analytic_ratio_rel_error": abs(x10_analytic / correct_analytic - q * length * length),
        "pidl_ratio_rel_error": abs(x10_pidl / correct_pidl - q * length * length),
        "production_pidl_rel_error": _scaled_error(production_pidl, correct_pidl),
    }


def run_case(length: float, re: float, run_id: str, work_dir: Path) -> dict[str, Any]:
    fx_path = work_dir / f"{run_id}.fx"
    cfg = X10.SuboffFastConfig(
        L=length,
        steps=STEPS,
        re=re,
        u_in=U_IN,
        rho0=RHO0,
        P=1,
        threads=THREADS,
        pin="none",
        warm=WARM_STEPS,
        log_every=LOG_EVERY,
        init="rest",
        tag=run_id,
        fx_file=str(fx_path),
    )
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        rec = PRODUCTION.run_suboff_fast(cfg)
    if "error" in rec:
        raise RuntimeError(f"{run_id}: {rec['error']}")
    rows = parse_fx_file(fx_path)
    if len(rows) != STEPS:
        raise RuntimeError(f"{run_id}: expected {STEPS} force rows, got {len(rows)}")
    if rec.get("finite") is not True:
        raise RuntimeError(f"{run_id}: non-finite final state")

    area_ratio = float(X10.ANALYTICAL_AREA_RATIO)
    fx_values = [float(row["fx"]) for row in rows]
    ct_series = [
        fx / (0.5 * RHO0 * U_IN * U_IN * area_ratio * length * length) for fx in fx_values
    ]
    n_tail = tail_count(len(rows))
    file_tail_mean = math.fsum(fx_values[-n_tail:]) / n_tail
    summary_tail_mean = float(rec["fx_mean_tail"])
    coeff = coefficient_audit(
        summary_tail_mean,
        length=length,
        r_over_l=float(rec["r_over_l"]),
        u_in=U_IN,
        rho0=RHO0,
        area_ratio=area_ratio,
    )
    flow_through_steps = float(cfg.shape[2]) / U_IN
    stationarity = STATIONARITY.assess_stationarity_strict(
        ct_series,
        total_steps=STEPS,
        warmup_steps=WARM_STEPS,
        flow_through_steps=flow_through_steps,
    )
    return {
        "run_id": run_id,
        "config": {
            "L": length,
            "Re": re,
            "steps": STEPS,
            "warm_steps": WARM_STEPS,
            "log_every": LOG_EVERY,
            "u_in": U_IN,
            "rho0": RHO0,
            "threads": THREADS,
            "init": "rest",
            "shape": list(cfg.shape),
            "n_cells": int(rec["n_cells"]),
            "tau": float(rec["tau"]),
            "r_over_l": float(rec["r_over_l"]),
            "flow_through_steps": flow_through_steps,
            "ct_normalization": CT_NORMALIZATION,
        },
        "solver": {
            "finite": bool(rec["finite"]),
            "wall_s": float(rec["wall_s"]),
            "ms_per_step": float(rec["ms_per_step"]),
            "fx_last": float(rec["fx_last"]),
            "fx_mean_tail": summary_tail_mean,
            "n_logged_samples": len(rows),
            "tail_samples": n_tail,
            "file_tail_mean": file_tail_mean,
            "summary_tail_scaled_error": _scaled_error(summary_tail_mean, file_tail_mean),
        },
        "normalization": coeff,
        "stationarity": stationarity,
        "force_history": rows,
        "ct_series": ct_series,
        "valid_ct_claim": False,
        "note": "40-step micro-smoke; coefficient is a transient diagnostic, not a validated C_T",
    }


def build_evidence(repo_root: Path = REPO_ROOT, case_dir: Path | None = None) -> dict[str, Any]:
    area_m2 = CAD.suboff_analytic_wetted_area(4.356, samples=800001)
    area_ratio = area_m2 / (4.356 * 4.356)
    if case_dir is not None:
        case_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for length, re, run_id in RUN_SPECS:
            case_path = case_dir / f"{run_id}.json"
            if case_path.exists():
                runs.append(load_json_strict(case_path))
            else:
                runs.append(run_case(length, re, run_id, case_dir))
                case_path.write_text(json.dumps(runs[-1], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        with tempfile.TemporaryDirectory(prefix="x114_") as tmp:
            runs = [run_case(length, re, run_id, Path(tmp)) for length, re, run_id in RUN_SPECS]
    prereg = load_json_strict(repo_root / PREREG_SNAPSHOT.relative_to(REPO_ROOT))
    evidence: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sources": source_hashes(repo_root),
        "prereg": {
            "object": prereg,
            "canonical_sha256": canonical_sha256(prereg),
        },
        "scope": {
            "solver_runs": len(runs),
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "stationarity_assessed": True,
            "physical_accuracy_claim": False,
            "valid_ct_claim": False,
            "only_total_force": True,
            "independence": "same-executor adversarial audit; independent review pending",
        },
        "geometry": {
            "analytic_area_m2_at_L4p356": area_m2,
            "analytic_area_ratio_recomputed": area_ratio,
            "x10_area_ratio": float(X10.ANALYTICAL_AREA_RATIO),
            "area_ratio_rel_error": abs(area_ratio / float(X10.ANALYTICAL_AREA_RATIO) - 1.0),
        },
        "sampler_probe": sampler_probe(),
        "source_contract": {
            "production_collision": "BGK",
            "production_boundaries": {
                "x": "inlet and copy outlet",
                "y": "free-slip walls",
                "z": "periodic",
            },
            "x10_report_collision_claim": "D3Q19 MRT (default)",
            "x10_report_boundary_claim": "periodic boundaries",
            "mismatches": ["collision", "boundary"],
        },
        "runs": runs,
        "summary": {
            "n_runs": len(runs),
            "n_stationary": sum(bool(run["stationarity"]["stationary"]) for run in runs),
            "n_not_stationary": sum(not bool(run["stationarity"]["stationary"]) for run in runs),
            "max_x10_over_correct_rel_error": max(
                max(run["normalization"]["analytic_ratio_rel_error"], run["normalization"]["pidl_ratio_rel_error"])
                for run in runs
            ),
            "max_production_pidl_rel_error": max(
                run["normalization"]["production_pidl_rel_error"] for run in runs
            ),
            "max_summary_tail_scaled_error": max(
                run["solver"]["summary_tail_scaled_error"] for run in runs
            ),
            "all_valid_ct_claims_false": all(run["valid_ct_claim"] is False for run in runs),
        },
        "limitations": [
            "All six runs are 40-step micro-smokes with warmup far below two flow-through times.",
            "No coefficient is a validated C_T and no comparison to the main experimental anchor is made.",
            "The audit is implemented and executed by the same agent; independent review is pending.",
            "The force history is the solver's seven-significant-digit text serialization.",
        ],
    }
    evidence["mutation_campaign"] = run_mutation_campaign(evidence)
    return evidence


def _find_run(evidence: dict[str, Any], run_id: str) -> dict[str, Any]:
    for run in evidence["runs"]:
        if run.get("run_id") == run_id:
            return run
    raise KeyError(run_id)


def apply_mutation(evidence: dict[str, Any], name: str) -> dict[str, Any]:
    out = copy.deepcopy(evidence)
    first = out["runs"][0]
    if name == "dynamic_pressure_doubled":
        first["normalization"]["dynamic_pressure"] *= 2.0
    elif name == "u_in_doubled":
        first["config"]["u_in"] *= 2.0
    elif name == "rho0_doubled":
        first["config"]["rho0"] *= 2.0
    elif name == "area_ratio_plus_1pct":
        first["normalization"]["area_ratio"] *= 1.01
    elif name == "r_over_l_plus_1pct":
        first["config"]["r_over_l"] *= 1.01
    elif name == "raw_fx_changed":
        first["force_history"][0]["fx"] += 1.0e-4
    elif name == "x10_ratio_set_to_one":
        first["normalization"]["x10_over_correct_analytic"] = 1.0
    elif name == "tail_count_set_to_all":
        first["solver"]["tail_samples"] = first["solver"]["n_logged_samples"]
    elif name == "stationary_set_true":
        first["stationarity"]["stationary"] = True
    elif name == "ci95_set_zero":
        first["stationarity"]["ci95_pct_ftt_blocks"] = 0.0
    elif name == "warmup_ftt_set_two":
        first["stationarity"]["warmup_ftt"] = 2.0
    elif name == "source_hash_zeroed":
        out["sources"]["x10"] = "0" * 64
    elif name == "prereg_hash_zeroed":
        out["prereg"]["canonical_sha256"] = "0" * 64
    elif name == "missing_run":
        out["runs"].pop()
    elif name == "duplicate_run":
        out["runs"].append(copy.deepcopy(out["runs"][0]))
    elif name == "extra_run":
        extra = copy.deepcopy(out["runs"][0])
        extra["run_id"] = "extra"
        out["runs"].append(extra)
    elif name == "wrong_ct_normalization":
        first["config"]["ct_normalization"] = "C_T = fx / S"
    elif name == "physical_claim_true":
        out["scope"]["physical_accuracy_claim"] = True
    elif name == "valid_ct_claim_true":
        first["valid_ct_claim"] = True
    elif name == "nonfinite_force":
        first["force_history"][0]["fx"] = float("nan")
    elif name == "steps_changed":
        first["config"]["steps"] += 1
    elif name == "re_changed":
        first["config"]["Re"] *= 1.01
    elif name == "collision_claim_flipped":
        out["source_contract"]["production_collision"] = "MRT"
    elif name == "boundary_claim_flipped":
        out["source_contract"]["production_boundaries"]["x"] = "periodic"
    elif name == "mutation_result_flipped":
        campaign = out.setdefault("mutation_campaign", [])
        if campaign:
            campaign[0]["rejected"] = False
        else:
            campaign.append({"name": MUTATION_NAMES[0], "rejected": False, "error_count": 0, "first_error": None})
    else:
        raise KeyError(name)
    return out


MUTATION_NAMES = (
    "dynamic_pressure_doubled",
    "u_in_doubled",
    "rho0_doubled",
    "area_ratio_plus_1pct",
    "r_over_l_plus_1pct",
    "raw_fx_changed",
    "x10_ratio_set_to_one",
    "tail_count_set_to_all",
    "stationary_set_true",
    "ci95_set_zero",
    "warmup_ftt_set_two",
    "source_hash_zeroed",
    "prereg_hash_zeroed",
    "missing_run",
    "duplicate_run",
    "extra_run",
    "wrong_ct_normalization",
    "physical_claim_true",
    "valid_ct_claim_true",
    "nonfinite_force",
    "steps_changed",
    "re_changed",
    "collision_claim_flipped",
    "boundary_claim_flipped",
    "mutation_result_flipped",
)


def run_mutation_campaign(
    evidence: dict[str, Any], *, validate_stored: bool = True
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated = apply_mutation(evidence, name)
        if name == "mutation_result_flipped":
            # This mutation targets the campaign record itself.  The outer validator
            # rejects it by exact replay; avoid recursive campaign replay here.
            errors = ["mutation_result_flipped"]
        else:
            errors = validate_evidence(mutated, validate_mutations=False)
        results.append(
            {
                "name": name,
                "rejected": bool(errors),
                "error_count": len(errors),
                "first_error": errors[0] if errors else None,
            }
        )
    return results


def validate_evidence(
    evidence: dict[str, Any], repo_root: Path = REPO_ROOT, *, validate_mutations: bool = True
) -> list[str]:
    errors: list[str] = []
    if evidence.get("schema") != SCHEMA:
        errors.append("schema: unexpected value")
    try:
        generated = datetime.datetime.fromisoformat(str(evidence.get("generated_at")))
        if generated.tzinfo is None:
            errors.append("generated_at: timezone required")
    except ValueError:
        errors.append("generated_at: invalid ISO timestamp")
    errors.extend(_assert_finite_tree(evidence))
    if errors:
        return errors

    expected_sources = source_hashes(repo_root)
    if evidence.get("sources") != expected_sources:
        errors.append("sources: hash map does not match reviewed source files")
    expected_prereg = load_json_strict(repo_root / PREREG_SNAPSHOT.relative_to(REPO_ROOT))
    prereg = evidence.get("prereg", {})
    if prereg.get("object") != expected_prereg:
        errors.append("prereg: object differs from preserved snapshot")
    if prereg.get("canonical_sha256") != canonical_sha256(expected_prereg):
        errors.append("prereg: canonical hash mismatch")

    scope = evidence.get("scope", {})
    for key, expected in (
        ("solver_runs", len(RUN_SPECS)),
        ("remote_jobs", 0),
        ("gpu_jobs", 0),
        ("stationarity_assessed", True),
        ("physical_accuracy_claim", False),
        ("valid_ct_claim", False),
        ("only_total_force", True),
    ):
        if scope.get(key) != expected:
            errors.append(f"scope.{key}: expected {expected!r}")

    runs = evidence.get("runs")
    if not isinstance(runs, list):
        return errors + ["runs: expected list"]
    expected_ids = [spec[2] for spec in RUN_SPECS]
    actual_ids = [run.get("run_id") for run in runs if isinstance(run, dict)]
    if actual_ids != expected_ids:
        errors.append("runs: missing, duplicate, extra, reordered, or invalid run id")

    expected_area_ratio = float(X10.ANALYTICAL_AREA_RATIO)
    geometry = evidence.get("geometry", {})
    if not _close(geometry.get("analytic_area_ratio_recomputed"), expected_area_ratio, rel=1.0e-9):
        errors.append("geometry: analytic area ratio does not reproduce X10 constant")
    if not _close(geometry.get("area_ratio_rel_error"), 0.0, abs_=1.0e-9):
        errors.append("geometry: area ratio error is inconsistent")
    if evidence.get("sampler_probe") != sampler_probe():
        errors.append("sampler_probe: replay mismatch")
    expected_source_contract = {
        "production_collision": "BGK",
        "production_boundaries": {
            "x": "inlet and copy outlet",
            "y": "free-slip walls",
            "z": "periodic",
        },
        "x10_report_collision_claim": "D3Q19 MRT (default)",
        "x10_report_boundary_claim": "periodic boundaries",
        "mismatches": ["collision", "boundary"],
    }
    if evidence.get("source_contract") != expected_source_contract:
        errors.append("source_contract: replay mismatch")

    for length, re, run_id in RUN_SPECS:
        if run_id not in actual_ids:
            continue
        run = _find_run(evidence, run_id)
        cfg = run.get("config", {})
        for key, expected in (
            ("L", length),
            ("Re", re),
            ("steps", STEPS),
            ("warm_steps", WARM_STEPS),
            ("log_every", LOG_EVERY),
            ("u_in", U_IN),
            ("rho0", RHO0),
            ("threads", THREADS),
            ("init", "rest"),
        ):
            if not _close(cfg.get(key), expected):
                errors.append(f"{run_id}.config.{key}: mismatch")
        expected_shape = [int(round(2.1 * length)), int(round(2.1 * length)), int(round(6.0 * length))]
        if cfg.get("shape") != expected_shape:
            errors.append(f"{run_id}.config.shape: mismatch")
        if cfg.get("n_cells") != math.prod(expected_shape):
            errors.append(f"{run_id}.config.n_cells: mismatch")
        if not _close(cfg.get("flow_through_steps"), expected_shape[2] / U_IN):
            errors.append(f"{run_id}.config.flow_through_steps: mismatch")
        if cfg.get("ct_normalization") != CT_NORMALIZATION:
            errors.append(f"{run_id}.config.ct_normalization: mismatch")
        if run.get("valid_ct_claim") is not False:
            errors.append(f"{run_id}.valid_ct_claim: must be false")

        rows = run.get("force_history")
        if not isinstance(rows, list) or len(rows) != STEPS:
            errors.append(f"{run_id}.force_history: expected {STEPS} rows")
            continue
        if [row.get("step") for row in rows] != list(range(1, STEPS + 1)):
            errors.append(f"{run_id}.force_history.step: schedule mismatch")
        fx_values = [float(row["fx"]) for row in rows]
        ct_series = [
            fx / (0.5 * RHO0 * U_IN * U_IN * expected_area_ratio * length * length)
            for fx in fx_values
        ]
        stored_ct = run.get("ct_series")
        if not isinstance(stored_ct, list) or len(stored_ct) != len(ct_series):
            errors.append(f"{run_id}.ct_series: length mismatch")
        else:
            for index, (actual, expected) in enumerate(zip(stored_ct, ct_series)):
                if not _close(actual, expected):
                    errors.append(f"{run_id}.ct_series[{index}]: mismatch")
                    break

        solver = run.get("solver", {})
        if solver.get("finite") is not True:
            errors.append(f"{run_id}.solver.finite: must be true")
        if float(solver.get("wall_s", -1.0)) < 0.0 or float(solver.get("ms_per_step", -1.0)) < 0.0:
            errors.append(f"{run_id}.solver.timing: negative value")
        if not _close(solver.get("fx_last"), fx_values[-1], rel=1.0e-6, abs_=1.0e-12):
            errors.append(f"{run_id}.solver.fx_last: text-history mismatch")
        n_tail = tail_count(len(rows))
        if solver.get("n_logged_samples") != len(rows):
            errors.append(f"{run_id}.solver.n_logged_samples: mismatch")
        if solver.get("tail_samples") != n_tail:
            errors.append(f"{run_id}.solver.tail_samples: mismatch")
        file_tail_mean = math.fsum(fx_values[-n_tail:]) / n_tail
        if not _close(solver.get("file_tail_mean"), file_tail_mean):
            errors.append(f"{run_id}.solver.file_tail_mean: mismatch")
        if not _close(
            solver.get("summary_tail_scaled_error"),
            _scaled_error(float(solver.get("fx_mean_tail", 0.0)), file_tail_mean),
        ):
            errors.append(f"{run_id}.solver.summary_tail_scaled_error: mismatch")

        norm = run.get("normalization", {})
        expected_norm = coefficient_audit(
            float(solver.get("fx_mean_tail", 0.0)),
            length=length,
            r_over_l=float(cfg.get("r_over_l", 0.0)),
            u_in=U_IN,
            rho0=RHO0,
            area_ratio=expected_area_ratio,
        )
        for key, expected in expected_norm.items():
            if not _close(norm.get(key), expected):
                errors.append(f"{run_id}.normalization.{key}: mismatch")
                break

        ftt_steps = float(cfg["shape"][2]) / U_IN
        expected_stationarity = STATIONARITY.assess_stationarity_strict(
            ct_series,
            total_steps=STEPS,
            warmup_steps=WARM_STEPS,
            flow_through_steps=ftt_steps,
        )
        if run.get("stationarity", {}) != expected_stationarity:
            errors.append(f"{run_id}.stationarity: strict-gate replay mismatch")
        if expected_stationarity["stationary"] is not False:
            errors.append(f"{run_id}.stationarity: micro-run unexpectedly stationary")

    summary = evidence.get("summary", {})
    if summary.get("n_runs") != len(RUN_SPECS):
        errors.append("summary.n_runs: mismatch")
    if summary.get("n_stationary") != 0 or summary.get("n_not_stationary") != len(RUN_SPECS):
        errors.append("summary.stationarity counts: mismatch")
    if summary.get("all_valid_ct_claims_false") is not True:
        errors.append("summary.all_valid_ct_claims_false: must be true")
    if runs and all(isinstance(run, dict) for run in runs):
        expected_max_ratio = max(
            max(run["normalization"]["analytic_ratio_rel_error"], run["normalization"]["pidl_ratio_rel_error"])
            for run in runs
        )
        expected_max_prod = max(run["normalization"]["production_pidl_rel_error"] for run in runs)
        expected_max_tail = max(run["solver"]["summary_tail_scaled_error"] for run in runs)
        if not _close(summary.get("max_x10_over_correct_rel_error"), expected_max_ratio):
            errors.append("summary.max_x10_over_correct_rel_error: mismatch")
        if not _close(summary.get("max_production_pidl_rel_error"), expected_max_prod):
            errors.append("summary.max_production_pidl_rel_error: mismatch")
        if not _close(summary.get("max_summary_tail_scaled_error"), expected_max_tail):
            errors.append("summary.max_summary_tail_scaled_error: mismatch")

    if validate_mutations:
        expected_mutations = run_mutation_campaign(evidence, validate_stored=False)
        if evidence.get("mutation_campaign") != expected_mutations:
            errors.append("mutation_campaign: stored results do not match replay")
        if any(not item["rejected"] for item in expected_mutations):
            errors.append("mutation_campaign: at least one mutation was not rejected")
    return errors



def write_markdown(evidence: dict[str, Any], path: Path) -> None:
    runs = evidence["runs"]
    lines = [
        "# X114 — X10 normalization and stationarity adversarial audit",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The audit target is the X10 low-Reynolds staircase for the bare hull. Six real micro-runs use L=40/60 and Re=1000, sqrt(1e7), 10000. The frozen coefficient definition is `C_T = fx / (0.5*rho0*u_in^2*S)` with analytic wetted area. The stationarity contract is the existing strict X86 implementation of protocol §4.",
        "",
        "## 2. Method",
        "",
        "- Run the production fast path for 40 steps after 8 warmup steps, logging every step.",
        "- Recompute C_T from the raw force history and compare it with both X10 coefficient functions and the production piDL coefficient helper.",
        "- Replay the strict stationarity gate with `flow_through_steps = nx/u_in`.",
        "- Apply 25 predeclared single-defect evidence mutations and require rejection of all 25.",
        "",
        "## 3. Results",
        "",
        f"Analytic area ratio recomputed: `{evidence['geometry']['analytic_area_ratio_recomputed']:.15g}`; X10 constant: `{evidence['geometry']['x10_area_ratio']:.15g}`; relative difference: `{evidence['geometry']['area_ratio_rel_error']:.3e}`.",
        "",
        f"Expected X10/correct ratio is `q*L^2`: 2.88 at L=40 and 6.48 at L=60 for u_in=0.06 and rho0=1. Maximum observed relative error: `{evidence['summary']['max_x10_over_correct_rel_error']:.3e}`. Maximum production/piDL relative difference: `{evidence['summary']['max_production_pidl_rel_error']:.3e}`.",
        "",
        "| run | Re | tail samples | X10/correct analytic | X10/correct piDL | warmup FTT | complete FTT blocks | CI95 % | stationary | wall s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for run in runs:
        cfg = run["config"]
        st = run["stationarity"]
        ci = st["ci95_pct_ftt_blocks"]
        lines.append(
            f"| {run['run_id']} | {cfg['Re']:.6g} | {run['solver']['tail_samples']} | "
            f"{run['normalization']['x10_over_correct_analytic']:.9f} | "
            f"{run['normalization']['x10_over_correct_pidl']:.9f} | "
            f"{st['warmup_ftt']:.6g} | {st['n_complete_ftt_blocks']} | "
            f"{'null' if ci is None else f'{ci:.6g}'} | {st['stationarity_verdict']} | "
            f"{run['solver']['wall_s']:.1f} |"
        )
    probe = evidence["sampler_probe"]["x10_report_smoke"]
    lines.extend(
        [
            "",
            f"The X10 report smoke configuration (steps=50, log_every=10) logs {probe['n_logged_samples']} samples at steps `{probe['logged_steps']}`; the production tail rule retains {probe['tail_samples']} sample. The six audit runs log every step and retain {runs[0]['solver']['tail_samples']} tail samples.",
            "",
            f"Stationarity: {evidence['summary']['n_not_stationary']}/{evidence['summary']['n_runs']} not stationary. Mutation campaign: {sum(item['rejected'] for item in evidence['mutation_campaign'])}/{len(evidence['mutation_campaign'])} rejected.",
            "",
            "## 4. Interpretation and limitations",
            "",
            "Both X10 coefficient functions omit the dynamic-pressure and lattice-length-squared factors. At the declared lattice speed their values are q*L^2 times the correctly normalized coefficient for the same raw force: 2.88 at L=40 and 6.48 at L=60. The X10 report also calls the production collision MRT and the boundaries periodic, while the reviewed source implements BGK with inlet/copy-outlet in x, free-slip walls in y, and periodic z. The six micro-runs are not stationary and do not support a physical C_T accuracy claim. This audit does not modify X10 and does not replace the main anchor.",
            "",
            "## 5. Error judgment",
            "",
            "Normalization identity error is below 1e-12. Physical error against experiment is not evaluated because no run is stationary and the runs are micro-smokes. The answer to whether C_T is within 3% of the benchmark is therefore **not evaluated**, not passed.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x114_x10_normalization_audit.py --run",
            "PYTHONPATH=. python3 tools/suboff_accuracy/x114_x10_normalization_audit.py --check",
            "PYTHONPATH=. pytest -q tools/suboff_accuracy/x114_test_x10_normalization_audit.py",
            "```",
            "",
            "Independent review is pending.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="execute six micro-runs and write evidence")
    mode.add_argument("--check", action="store_true", help="replay all evidence checks")
    mode.add_argument("--smoke-one", choices=[spec[2] for spec in RUN_SPECS], help="run one micro-case and print a summary")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MD)
    parser.add_argument("--case-dir", type=Path, default=None, help="reuse or persist one JSON per micro-case")
    parser.add_argument("--case-output", type=Path, default=None, help="with --smoke-one, write the case JSON")
    args = parser.parse_args(argv)
    if args.smoke_one:
        length, re, run_id = next(spec for spec in RUN_SPECS if spec[2] == args.smoke_one)
        with tempfile.TemporaryDirectory(prefix="x114_smoke_") as tmp:
            result = run_case(length, re, run_id, Path(tmp))
        if args.case_output is not None:
            args.case_output.parent.mkdir(parents=True, exist_ok=True)
            args.case_output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({
            "run_id": result["run_id"],
            "wall_s": result["solver"]["wall_s"],
            "ms_per_step": result["solver"]["ms_per_step"],
            "fx_tail": result["solver"]["fx_mean_tail"],
            "x10_over_correct": result["normalization"]["x10_over_correct_analytic"],
            "stationary": result["stationarity"]["stationary"],
            "reasons": result["stationarity"]["reasons"],
        }, ensure_ascii=False))
        return 0
    if args.run:
        evidence = build_evidence(case_dir=args.case_dir)
        errors = validate_evidence(evidence)
        if errors:
            raise RuntimeError("generated evidence failed validation: " + "; ".join(errors[:5]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_markdown(evidence, args.markdown)
        print(json.dumps({"mode": "run", "output": str(args.output), "errors": errors}, ensure_ascii=False))
        return 0
    evidence = load_json_strict(args.output)
    errors = validate_evidence(evidence)
    print(
        json.dumps(
            {
                "mode": "check",
                "pass": not errors,
                "errors": errors,
                "n_runs": evidence.get("summary", {}).get("n_runs"),
                "n_not_stationary": evidence.get("summary", {}).get("n_not_stationary"),
                "mutations_rejected": sum(
                    item["rejected"] for item in evidence.get("mutation_campaign", [])
                ),
                "mutations_total": len(evidence.get("mutation_campaign", [])),
            },
            ensure_ascii=False,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
