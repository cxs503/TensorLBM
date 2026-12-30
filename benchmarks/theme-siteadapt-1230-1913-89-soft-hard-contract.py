"""Cumulative preregistration and run-identity gate for the T11 soft/hard audit.

The upstream auditor validates numerical summaries, but it trusts thresholds and
most run-identity fields stored inside the result bundle.  This module freezes
the T11 acceptance thresholds and binds each arm's SRES record and force-history
schedule to the declared configuration before an engineering claim can pass.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
UPSTREAM_PATH = REPO / "benchmarks" / "theme-siteadapt-1229-1754-52-soft-hard-audit.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t11_upstream", UPSTREAM_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - defensive import guard
    raise RuntimeError("cannot load the upstream T11 auditor")
UPSTREAM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UPSTREAM)

SCHEMA = "tensorlbm-suboff-soft-hard-cumulative-contract/1"
OUTPUT_PREFIX = Path(__file__).name.split("-soft-hard-contract.py")[0]
EXPECTED_THRESHOLDS: dict[str, float] = {
    "max_tail_cv": 0.05,
    "ratio_min": 1.80,
    "ratio_max": 2.08,
    "max_repeat_ratio_spread": 0.10,
    "geometry_L_over_B_min": 8.3,
    "geometry_L_over_B_max": 8.9,
    "geometry_Cb_min": 0.55,
    "geometry_Cb_max": 0.68,
}


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _strict_int(value: Any, *, minimum: int | None = None) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and (minimum is None or value >= minimum)
    )


def _close(a: Any, b: Any, *, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    return (
        _finite_number(a)
        and _finite_number(b)
        and math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def expected_force_steps(steps: int, log_every: int) -> list[int]:
    """Return the exact step numbers emitted by ``suboff_fast_cpu``."""
    if not _strict_int(steps, minimum=1):
        raise ValueError("steps must be a positive integer")
    if not _strict_int(log_every, minimum=1):
        raise ValueError("log_every must be a positive integer")
    return sorted({1, steps, *range(log_every, steps + 1, log_every)})


def expected_grid(L: float) -> list[int]:
    if not _finite_number(L) or float(L) <= 0.0:
        raise ValueError("L must be finite and positive")
    return [int(round(2.1 * float(L))), int(round(2.1 * float(L))), int(round(6.0 * float(L)))]


def _expected_tag(arm: str, repeat: int) -> str:
    return f"{UPSTREAM.OUTPUT_PREFIX}-{arm}-r{repeat}"


def _load_force_steps(path: Path) -> list[int]:
    rows = np.loadtxt(path, comments="#", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.shape[0] == 0:
        raise ValueError(f"invalid force-history shape: {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("non-finite force history")
    rounded = np.rint(rows[:, 0])
    if not np.allclose(rows[:, 0], rounded, rtol=0.0, atol=0.0):
        raise ValueError("non-integer force-history step")
    steps = rounded.astype(np.int64)
    if len(np.unique(steps)) != len(steps) or np.any(np.diff(steps) <= 0):
        raise ValueError("force-history steps are not strictly increasing")
    return [int(v) for v in steps]


def make_valid_synthetic_result() -> dict[str, Any]:
    """Build a contract-valid fixture with the real 8000-step logging schedule."""
    result = copy.deepcopy(UPSTREAM.make_synthetic_result())
    config = result["config"]
    geometry = result["geometry"]
    grid = expected_grid(float(config["L"]))
    geometry["grid"] = grid
    geometry["n_cells"] = int(np.prod(grid))
    geometry["L_over_B"] = 1.0 / (2.0 * float(geometry["r_over_l"]))
    bbox_volume = int(np.prod(geometry["hard_bbox_cells"]))
    geometry["hard_solid_cells"] = int(round(float(geometry["block_coefficient_voxel"]) * bbox_volume))
    geometry["block_coefficient_voxel"] = float(geometry["hard_solid_cells"]) / float(bbox_volume)
    geometry["hard_fluid_cells"] = geometry["n_cells"] - geometry["hard_solid_cells"]
    schedule = expected_force_steps(int(config["steps"]), int(config["log_every"]))
    n_tail = max(1, int(len(schedule) * 0.1))
    for arm in result["repeats"][0]["arms"]:
        analysis = arm["analysis"]
        analysis["n_rows"] = len(schedule)
        analysis["n_tail_rows"] = n_tail
        analysis["tail_step_first"] = schedule[-n_tail]
        analysis["tail_step_last"] = schedule[-1]
        sres = arm["sres"]
        sres.update(
            {
                "tag": _expected_tag(str(arm["arm"]), 1),
                "grid": list(grid),
                "n_cells": geometry["n_cells"],
                "P": config["P"],
                "pin": config["pin"],
                "stream": "slice",
                "init": "rest",
                "re": config["re"],
                "eps": config["eps"],
                "warm": config["warm"],
                "steps": config["steps"],
                "tau": round(0.5 + 3.0 * float(config["u_in"]) * float(config["L"]) / float(config["re"]), 6),
            }
        )
    return result


def _audit_run_identity_impl(result: Any, *, evidence_dir: Path | None = None) -> dict[str, Any]:
    reasons: list[str] = []
    checks: list[dict[str, Any]] = []
    if not isinstance(result, dict):
        return {"verdict": "FAIL", "reasons": ["result is not an object"], "checks": checks}
    if result.get("schema") != UPSTREAM.SCHEMA:
        reasons.append("schema mismatch")
    config = result.get("config")
    geometry = result.get("geometry")
    repeats = result.get("repeats")
    if not isinstance(config, dict):
        reasons.append("config is not an object")
        config = {}
    if not isinstance(geometry, dict):
        reasons.append("geometry is not an object")
        geometry = {}
    if not isinstance(repeats, list):
        reasons.append("repeats is not a list")
        repeats = []

    for key, expected in EXPECTED_THRESHOLDS.items():
        value = config.get(key)
        if not _finite_number(value) or float(value) != expected:
            reasons.append(f"preregistered threshold {key} must equal {expected!r}")
    if not _finite_number(config.get("L")) or float(config["L"]) <= 0.0:
        reasons.append("config L is not finite and positive")
    if not _strict_int(config.get("steps"), minimum=1):
        reasons.append("config steps is not a positive integer")
    if not _strict_int(config.get("log_every"), minimum=1):
        reasons.append("config log_every is not a positive integer")
    expected_repeats = config.get("repeats")
    if _strict_int(expected_repeats, minimum=1) and len(repeats) != expected_repeats:
        reasons.append("repeat count does not match config")

    try:
        grid = expected_grid(float(config["L"]))
    except Exception as exc:
        grid = []
        reasons.append(f"cannot derive expected grid: {type(exc).__name__}")
    if geometry.get("grid") != grid:
        reasons.append("geometry grid does not match L scaling")
    if grid and geometry.get("n_cells") != int(np.prod(grid)):
        reasons.append("geometry n_cells does not match grid")
    if _finite_number(geometry.get("r_over_l")) and float(geometry["r_over_l"]) > 0.0:
        if not _close(geometry.get("L_over_B"), 1.0 / (2.0 * float(geometry["r_over_l"]))):
            reasons.append("geometry L/B is not reproducible from r_over_l")
    else:
        reasons.append("geometry r_over_l is not finite and positive")
    bbox = geometry.get("hard_bbox_cells")
    if (
        not isinstance(bbox, list)
        or len(bbox) != 3
        or not all(_strict_int(v, minimum=1) for v in bbox)
    ):
        reasons.append("geometry hard_bbox_cells is invalid")
    elif _strict_int(geometry.get("hard_solid_cells"), minimum=1) and _finite_number(
        geometry.get("block_coefficient_voxel")
    ):
        expected_cb = float(geometry["hard_solid_cells"]) / float(np.prod(bbox))
        if not _close(geometry["block_coefficient_voxel"], expected_cb):
            reasons.append("geometry block coefficient is not reproducible from voxel counts")

    try:
        schedule = expected_force_steps(int(config["steps"]), int(config["log_every"]))
    except Exception as exc:
        schedule = []
        reasons.append(f"cannot derive force schedule: {type(exc).__name__}")

    for index, rep in enumerate(repeats, start=1):
        if not isinstance(rep, dict):
            reasons.append(f"repeat {index} is not an object")
            continue
        arms = rep.get("arms")
        if not isinstance(arms, list):
            reasons.append(f"repeat {index} arms is not a list")
            continue
        names = [a.get("arm") for a in arms if isinstance(a, dict)]
        if len(arms) != 2 or sorted(names) != ["hard", "soft"]:
            reasons.append(f"repeat {index} must contain exactly one soft and one hard arm")
        for arm in arms:
            if not isinstance(arm, dict):
                reasons.append(f"repeat {index} arm is not an object")
                continue
            name = arm.get("arm")
            label = f"repeat {index} {name}"
            if name not in {"soft", "hard"}:
                reasons.append(f"{label} has invalid arm name")
                continue
            if arm.get("repeat") != index or isinstance(arm.get("repeat"), bool):
                reasons.append(f"{label} repeat index mismatch")
            sres = arm.get("sres")
            analysis = arm.get("analysis")
            if not isinstance(sres, dict) or not isinstance(analysis, dict):
                reasons.append(f"{label} missing SRES/analysis object")
                continue

            exact_fields = {
                "P": config.get("P"),
                "warm": config.get("warm"),
                "steps": config.get("steps"),
            }
            for key, expected in exact_fields.items():
                if not _strict_int(sres.get(key)) or sres.get(key) != expected:
                    reasons.append(f"{label} SRES {key} does not match config")
            for key in ("L", "u_in", "re", "eps"):
                if not _close(sres.get(key), config.get(key)):
                    reasons.append(f"{label} SRES {key} does not match config")
            if sres.get("r_over_l") != geometry.get("r_over_l") or not _close(
                sres.get("r_over_l"), geometry.get("r_over_l")
            ):
                reasons.append(f"{label} SRES r_over_l does not match geometry")
            if sres.get("grid") != geometry.get("grid"):
                reasons.append(f"{label} SRES grid does not match geometry")
            if sres.get("n_cells") != geometry.get("n_cells"):
                reasons.append(f"{label} SRES n_cells does not match geometry")
            if sres.get("pin") != config.get("pin"):
                reasons.append(f"{label} SRES pin does not match config")
            if sres.get("init") != "rest":
                reasons.append(f"{label} SRES init must be rest")
            if sres.get("stream") != "slice":
                reasons.append(f"{label} SRES stream must be slice")
            if sres.get("tag") != _expected_tag(name, index):
                reasons.append(f"{label} SRES tag is not canonical")
            if all(_finite_number(config.get(k)) for k in ("L", "u_in", "re")):
                expected_tau = round(
                    0.5 + 3.0 * float(config["u_in"]) * float(config["L"]) / float(config["re"]),
                    6,
                )
                if not _close(sres.get("tau"), expected_tau, rel_tol=0.0, abs_tol=5e-7):
                    reasons.append(f"{label} SRES tau does not match config")

            if schedule:
                if analysis.get("n_rows") != len(schedule):
                    reasons.append(f"{label} force row count does not match steps/log_every")
                n_tail = analysis.get("n_tail_rows")
                if _strict_int(n_tail, minimum=1) and n_tail <= len(schedule):
                    if analysis.get("tail_step_first") != schedule[-n_tail]:
                        reasons.append(f"{label} tail first step does not match force schedule")
                    if analysis.get("tail_step_last") != schedule[-1]:
                        reasons.append(f"{label} tail last step does not match force schedule")
                else:
                    reasons.append(f"{label} invalid tail row count for force schedule")

            if evidence_dir is not None:
                for suffix, key in (
                    ("fx.txt", "fx_file"),
                    ("stdout.txt", "stdout_file"),
                    ("stderr.txt", "stderr_file"),
                ):
                    expected_name = f"{UPSTREAM.OUTPUT_PREFIX}-{name}-r{index}_{suffix}"
                    if arm.get(key) != expected_name:
                        reasons.append(f"{label} {key} is not canonical")
                fx_name = arm.get("fx_file")
                for key in ("stdout_file", "stderr_file", "fx_file"):
                    rel = arm.get(key)
                    if isinstance(rel, str) and Path(rel).name == rel:
                        path = evidence_dir / rel
                        if path.is_symlink() or not path.is_file():
                            reasons.append(f"{label} raw {key} is missing or not a regular file")
                if isinstance(fx_name, str) and Path(fx_name).name == fx_name:
                    fx_path = evidence_dir / fx_name
                    if not fx_path.is_symlink() and fx_path.is_file():
                        try:
                            if _load_force_steps(fx_path) != schedule:
                                reasons.append(f"{label} raw fx steps do not match force schedule")
                        except Exception as exc:
                            reasons.append(f"{label} raw fx schedule parse failed: {type(exc).__name__}")
            checks.append({"name": label, "passed": not any(r.startswith(label) for r in reasons)})

    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "checks": checks}


def audit_run_identity(result: Any, *, evidence_dir: Path | None = None) -> dict[str, Any]:
    try:
        return _audit_run_identity_impl(result, evidence_dir=evidence_dir)
    except Exception as exc:  # fail closed on malformed nested input
        return {
            "verdict": "FAIL",
            "reasons": [f"malformed result bundle: {type(exc).__name__}: {exc}"],
            "checks": [],
        }


def audit_cumulative(result: Any, *, evidence_dir: Path | None = None) -> dict[str, Any]:
    upstream = UPSTREAM.audit_result(result, evidence_dir=evidence_dir)
    identity = audit_run_identity(result, evidence_dir=evidence_dir)
    reasons = [f"upstream: {r}" for r in upstream.get("reasons", [])]
    reasons.extend(f"identity: {r}" for r in identity.get("reasons", []))
    return {
        "schema": SCHEMA,
        "verdict": "PASS" if upstream.get("verdict") == "PASS" and identity["verdict"] == "PASS" else "FAIL",
        "reasons": reasons,
        "upstream": upstream,
        "run_identity": identity,
        "soft_over_hard_cd_ratios": upstream.get("soft_over_hard_cd_ratios", []),
        "ratio_mean": upstream.get("ratio_mean"),
        "ratio_spread": upstream.get("ratio_spread", 0.0),
    }


def run_mutation_audit() -> dict[str, Any]:
    """Reproduce sixteen upstream false accepts and require cumulative rejection."""
    mutations: list[tuple[str, Any]] = []

    def add(name: str, fn: Any) -> None:
        mutations.append((name, fn))

    for key, value in (
        ("ratio_min", 1.0),
        ("ratio_max", 3.0),
        ("max_tail_cv", 1.0),
        ("max_repeat_ratio_spread", 1.0),
        ("geometry_L_over_B_min", 1.0),
        ("geometry_L_over_B_max", 20.0),
        ("geometry_Cb_min", 0.1),
        ("geometry_Cb_max", 0.9),
        ("log_every", 1000),
    ):
        add(f"config_{key}", lambda r, key=key, value=value: r["config"].__setitem__(key, value))
    for key, value in (
        ("steps", 5),
        ("warm", 0),
        ("re", 2000.0),
        ("grid", [42, 42, 120]),
        ("P", 2),
        ("eps", 0.6),
        ("tag", "wrong"),
    ):
        add(
            f"sres_{key}",
            lambda r, key=key, value=value: r["repeats"][0]["arms"][0]["sres"].__setitem__(key, value),
        )

    baseline = make_valid_synthetic_result()
    baseline_upstream = UPSTREAM.audit_result(baseline)
    baseline_cumulative = audit_cumulative(baseline)
    records: list[dict[str, Any]] = []
    for name, mutate in mutations:
        result = copy.deepcopy(baseline)
        mutate(result)
        upstream = UPSTREAM.audit_result(result)
        cumulative = audit_cumulative(result)
        records.append(
            {
                "mutation": name,
                "upstream_verdict": upstream["verdict"],
                "cumulative_verdict": cumulative["verdict"],
                "upstream_false_accept": upstream["verdict"] == "PASS",
                "rejected": cumulative["verdict"] == "FAIL",
                "reasons": cumulative["reasons"],
            }
        )
    old_false_accepts = sum(r["upstream_false_accept"] for r in records)
    rejected = sum(r["rejected"] for r in records)
    total = len(records)
    return {
        "schema": "tensorlbm-suboff-soft-hard-cumulative-mutations/1",
        "contract_script_sha256": UPSTREAM._sha256(Path(__file__).resolve()),
        "upstream_script_sha256": UPSTREAM._sha256(UPSTREAM_PATH),
        "baseline_upstream_verdict": baseline_upstream["verdict"],
        "baseline_cumulative_verdict": baseline_cumulative["verdict"],
        "total": total,
        "upstream_false_accepts": old_false_accepts,
        "cumulative_rejected": rejected,
        "missed": total - rejected,
        "records": records,
        "verdict": "PASS"
        if baseline_upstream["verdict"] == "PASS"
        and baseline_cumulative["verdict"] == "PASS"
        and old_false_accepts == total
        and rejected == total
        else "FAIL",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    mutations = sub.add_parser("mutations", help="run the sixteen-mutation cumulative audit")
    mutations.add_argument("--output", required=True)
    identity = sub.add_parser("identity", help="audit only preregistration and run identity")
    identity.add_argument("--result", required=True)
    identity.add_argument("--evidence-dir", default="")
    identity.add_argument("--output", required=True)
    audit = sub.add_parser("audit", help="run the cumulative upstream plus identity gate")
    audit.add_argument("--result", required=True)
    audit.add_argument("--evidence-dir", default="")
    audit.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "mutations":
        report = run_mutation_audit()
        _write_json(Path(args.output), report)
        print(json.dumps({k: report[k] for k in ("verdict", "total", "upstream_false_accepts", "cumulative_rejected", "missed")}, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 2
    result_path = Path(args.result)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evidence_dir = Path(args.evidence_dir).resolve() if args.evidence_dir else None
    if args.command == "identity":
        verdict = audit_run_identity(result, evidence_dir=evidence_dir)
    else:
        verdict = audit_cumulative(result, evidence_dir=evidence_dir)
    verdict["contract_script_sha256"] = UPSTREAM._sha256(Path(__file__).resolve())
    verdict["result_sha256"] = UPSTREAM._sha256(result_path)
    _write_json(Path(args.output), verdict)
    print(json.dumps({"verdict": verdict["verdict"], "reasons": verdict["reasons"]}, sort_keys=True))
    return 0 if verdict["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
