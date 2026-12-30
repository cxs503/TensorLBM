"""Executable contract probe for SUBOFF fast-path geometry multipliers.

The invalid inventory is predeclared.  The probe checks the CPU and distributed
configuration guards, acceptance parity with the CAD physical-domain contract,
snapshot semantics, rejection before shared-memory/process allocation, and
bitwise neutrality of one tiny valid solver run against the pre-fix digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_cad import SuboffConfig
from tensorlbm.suboff_fast_cpu import (
    SuboffFastConfig,
    _validate_fast_config,
    _validate_fast_mults,
    run_suboff_fast,
)
from tensorlbm.suboff_fast_dist import SuboffFastDistConfig, _validate_dist_config

TASK_KEY = "theme-siteadapt-1230-1934-07"
SCHEMA = "suboff-fast-mults-contract-v1"
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / TASK_KEY
BASELINE_SHA256 = "d52bac8e801b984dd4227e6e8964c36729e18e3b68bf08b30d18e4269826f6e9"


def _invalid_cases() -> list[tuple[str, dict[str, Any]]]:
    cases: list[tuple[str, dict[str, Any]]] = []
    invalid_values = (
        ("zero", 0.0),
        ("negative", -1.0),
        ("nan", float("nan")),
        ("pos_inf", float("inf")),
        ("neg_inf", float("-inf")),
        ("bool", True),
    )
    for name in DIFF_PARAM_NAMES:
        for suffix, value in invalid_values:
            cases.append((f"{name}_{suffix}", {name: value}))
    cases.extend(
        [
            ("complex", {"r_over_l": 1.0 + 0.0j}),
            ("string", {"r_over_l": "0.06"}),
            ("none", {"r_over_l": None}),
            ("vector", {"r_over_l": np.array([0.06])}),
            ("matrix", {"r_over_l": np.array([[0.06]])}),
            ("unknown_key", {"r_over_l_mul": 0.06}),
            (
                "collapsed_segment_layout",
                {"l_over_d_mult": 0.7, "nose_len_mult": 2.6, "stern_len_mult": 2.6},
            ),
            ("sail_off_deck", {"sail_x_mult": 3.0}),
        ]
    )
    return cases


INVALID_CASES = _invalid_cases()

VALID_CASES = [
    ("defaults", {}),
    ("partial", {"r_over_l": 0.06}),
    (
        "full_custom",
        {
            "r_over_l": 0.06,
            "sail_scale": 1.05,
            "fin_scale": 0.95,
            "l_over_d_mult": 1.05,
            "nose_len_mult": 1.1,
            "stern_len_mult": 0.98,
            "sail_x_mult": 1.01,
        },
    ),
    (
        "numpy_scalars",
        {"r_over_l": np.float32(0.06), "sail_scale": np.float64(1.05)},
    ),
    ("integer_scalars", {"sail_scale": 1, "fin_scale": 1}),
    ("layout_boundary_control", {"l_over_d_mult": 1.0, "sail_x_mult": 1.0}),
]


def _parity_cases() -> list[dict[str, float]]:
    rng = random.Random(1934)
    rows: list[dict[str, float]] = []
    for _ in range(200):
        rows.append(
            {
                "r_over_l": 10.0 ** rng.uniform(-2.0, 0.0),
                "sail_scale": 10.0 ** rng.uniform(-1.0, 1.0),
                "fin_scale": 10.0 ** rng.uniform(-1.0, 1.0),
                "l_over_d_mult": 10.0 ** rng.uniform(-0.5, 0.5),
                "nose_len_mult": 10.0 ** rng.uniform(-0.5, 0.5),
                "stern_len_mult": 10.0 ** rng.uniform(-0.5, 0.5),
                "sail_x_mult": 10.0 ** rng.uniform(-0.5, 0.5),
            }
        )
    return rows


PARITY_CASES = _parity_cases()


def _describe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"kind": "ndarray", "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return str(value)
    if isinstance(value, (str, int, bool, np.bool_)) or value is None:
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, complex):
        return repr(value)
    return repr(value)


def _cpu_config(mults: dict[str, Any]) -> SuboffFastConfig:
    return SuboffFastConfig(
        L=4.0,
        steps=1,
        P=1,
        threads=1,
        pin="none",
        init="uniform",
        log_every=1,
        mults=mults,
    )


def _dist_config(mults: dict[str, Any]) -> SuboffFastDistConfig:
    return SuboffFastDistConfig(
        L=4.0,
        steps=1,
        n_nodes=1,
        p_local=1,
        node=0,
        threads=1,
        pin="none",
        init="uniform",
        nstrip=2,
        log_every=1,
        mults=mults,
    )


def _probe_invalid() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for arm in ("cpu", "dist"):
        for name, mults in INVALID_CASES:
            try:
                cfg = _cpu_config(mults) if arm == "cpu" else _dist_config(mults)
                if arm == "cpu":
                    _validate_fast_config(cfg)
                else:
                    _validate_dist_config(cfg, check_deadline=False)
            except BaseException as exc:  # noqa: BLE001 - record every outcome
                rows.append(
                    {
                        "arm": arm,
                        "name": name,
                        "mults": {key: _describe(value) for key, value in mults.items()},
                        "outcome": "raised",
                        "raise_type": type(exc).__name__,
                        "value_error": isinstance(exc, ValueError),
                        "message": str(exc)[:240],
                    }
                )
            else:
                rows.append(
                    {
                        "arm": arm,
                        "name": name,
                        "mults": {key: _describe(value) for key, value in mults.items()},
                        "outcome": "accepted",
                        "raise_type": None,
                        "value_error": False,
                        "message": "",
                    }
                )
    return {
        "classes": len(INVALID_CASES),
        "rows": rows,
        "cpu_rejected": sum(row["arm"] == "cpu" and row["value_error"] for row in rows),
        "dist_rejected": sum(row["arm"] == "dist" and row["value_error"] for row in rows),
        "accepted": sum(row["outcome"] == "accepted" for row in rows),
    }


def _probe_valid() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, mults in VALID_CASES:
        source = dict(mults)
        cpu_cfg = _cpu_config(source)
        _validate_fast_config(cpu_cfg)
        dist_cfg = _dist_config(source)
        _validate_dist_config(dist_cfg, check_deadline=False)
        rows.append(
            {
                "name": name,
                "cpu_accepted": True,
                "dist_accepted": True,
                "cpu_snapshot": cpu_cfg.mults is not source,
                "dist_snapshot": dist_cfg.mults is not source,
                "cpu_mults": {key: float(value).hex() for key, value in cpu_cfg.mults.items()},
                "dist_mults": {key: float(value).hex() for key, value in dist_cfg.mults.items()},
            }
        )
    return {"classes": len(VALID_CASES), "rows": rows}


def _probe_snapshot_mutation() -> dict[str, Any]:
    source = {"r_over_l": 0.06}
    cfg = _cpu_config(source)
    before = dict(cfg.mults)
    source["r_over_l"] = 0.2
    return {
        "external_mutation_isolated": cfg.mults == before,
        "before": {key: float(value).hex() for key, value in before.items()},
        "after": {key: float(value).hex() for key, value in cfg.mults.items()},
    }


def _probe_preallocation_rejection() -> dict[str, Any]:
    import tensorlbm.suboff_fast_cpu as cpu
    import tensorlbm.suboff_fast_dist as dist
    import torch.distributed as torch_dist

    rows: list[dict[str, Any]] = []
    real_shm = cpu.shared_memory.SharedMemory
    real_ctx = cpu.multiprocessing.get_context
    real_dist_shm = dist.shared_memory.SharedMemory
    real_dist_ctx = dist.multiprocessing.get_context
    real_init_pg = torch_dist.init_process_group

    def forbidden(*args, **kwargs):
        raise AssertionError("resource allocation before geometry-multiplier validation")

    try:
        cfg = _cpu_config({"r_over_l": 0.06})
        cfg.mults["r_over_l"] = float("nan")
        cpu.shared_memory.SharedMemory = forbidden
        cpu.multiprocessing.get_context = forbidden
        try:
            run_suboff_fast(cfg)
        except BaseException as exc:  # noqa: BLE001
            rows.append(
                {
                    "arm": "cpu",
                    "outcome": "raised",
                    "raise_type": type(exc).__name__,
                    "value_error": isinstance(exc, ValueError),
                    "resource_allocation_attempted": isinstance(exc, AssertionError),
                    "message": str(exc)[:240],
                }
            )
        else:
            rows.append({"arm": "cpu", "outcome": "accepted", "value_error": False})
    finally:
        cpu.shared_memory.SharedMemory = real_shm
        cpu.multiprocessing.get_context = real_ctx

    try:
        cfg = _dist_config({"r_over_l": 0.06})
        cfg.mults["r_over_l"] = float("nan")
        dist.shared_memory.SharedMemory = forbidden
        dist.multiprocessing.get_context = forbidden
        torch_dist.init_process_group = forbidden
        with tempfile.TemporaryDirectory() as out_dir:
            try:
                dist.run_suboff_fast_dist(cfg, out_dir=out_dir)
            except BaseException as exc:  # noqa: BLE001
                rows.append(
                    {
                        "arm": "dist",
                        "outcome": "raised",
                        "raise_type": type(exc).__name__,
                        "value_error": isinstance(exc, ValueError),
                        "resource_allocation_attempted": isinstance(exc, AssertionError),
                        "message": str(exc)[:240],
                    }
                )
            else:
                rows.append({"arm": "dist", "outcome": "accepted", "value_error": False})
    finally:
        dist.shared_memory.SharedMemory = real_dist_shm
        dist.multiprocessing.get_context = real_dist_ctx
        torch_dist.init_process_group = real_init_pg
    return {"rows": rows}


def _probe_parity() -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    accepted = 0
    for index, mults in enumerate(PARITY_CASES):
        try:
            _validate_fast_mults(mults)
            fast_accepted = True
        except ValueError:
            fast_accepted = False
        try:
            SuboffConfig(**mults)
            cad_accepted = True
        except ValueError:
            cad_accepted = False
        accepted += int(fast_accepted)
        if fast_accepted != cad_accepted:
            mismatches.append(
                {
                    "index": index,
                    "fast_accepted": fast_accepted,
                    "cad_accepted": cad_accepted,
                    "mults": mults,
                }
            )
    return {
        "cases": len(PARITY_CASES),
        "fast_accepted": accepted,
        "fast_rejected": len(PARITY_CASES) - accepted,
        "mismatches": mismatches,
    }


def _micro_neutrality() -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    mults = {"r_over_l": 0.06, "l_over_d_mult": 1.05, "nose_len_mult": 1.1}
    with tempfile.TemporaryDirectory() as tmp:
        fx_path = Path(tmp) / "fx.jsonl"
        cfg = SuboffFastConfig(
            L=4.0,
            steps=1,
            re=100.0,
            u_in=0.06,
            eps=0.5,
            rho0=1.0,
            mults=mults,
            P=1,
            threads=1,
            pin="none",
            stream="slice",
            init="uniform",
            warm=0,
            log_every=1,
            dump_final=str(Path(tmp) / "final.npy"),
            dump_w=str(Path(tmp) / "w.npy"),
            fx_file=str(fx_path),
        )
        result = run_suboff_fast(cfg)
        if result.get("error"):
            raise RuntimeError(result["error"])
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(result["final"]).tobytes())
        digest.update(np.ascontiguousarray(result["w"]).tobytes())
        digest.update(fx_path.read_bytes())
        sha256 = digest.hexdigest()
        return {
            "L": 4.0,
            "steps": 1,
            "P": 1,
            "threads": 1,
            "mults": mults,
            "final_shape": list(result["final"].shape),
            "w_shape": list(result["w"].shape),
            "finite": bool(result["finite"]),
            "fx_last": result["fx_last"],
            "sha256": sha256,
            "baseline_sha256": BASELINE_SHA256,
            "baseline_match": sha256 == BASELINE_SHA256,
        }


def build_report(*, include_micro: bool = True) -> dict[str, Any]:
    pre_fix = json.loads((DOCS / "pre_fix.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "pre_fix": {
            "source_commit": pre_fix["source_commit"],
            "invalid_total": pre_fix["invalid_total"],
            "old_accepted": pre_fix["old_accepted"],
            "valid_micro_sha256": pre_fix["valid_micro"]["sha256"],
        },
        "invalid": _probe_invalid(),
        "valid": _probe_valid(),
        "snapshot": _probe_snapshot_mutation(),
        "preallocation": _probe_preallocation_rejection(),
        "parity": _probe_parity(),
    }
    if include_micro:
        report["micro"] = _micro_neutrality()
    report["summary"] = {
        "invalid_classes": report["invalid"]["classes"],
        "old_accepted": report["pre_fix"]["old_accepted"],
        "new_cpu_rejected": report["invalid"]["cpu_rejected"],
        "new_dist_rejected": report["invalid"]["dist_rejected"],
        "new_accepted": report["invalid"]["accepted"],
        "valid_classes": report["valid"]["classes"],
        "parity_cases": report["parity"]["cases"],
        "parity_mismatches": len(report["parity"]["mismatches"]),
        "micro_baseline_match": report.get("micro", {}).get("baseline_match"),
    }
    return report


def validate_report(report: dict[str, Any], *, require_micro: bool = True) -> list[str]:
    errors: list[str] = []
    if report.get("schema") != SCHEMA or report.get("task_key") != TASK_KEY:
        errors.append("schema/task_key mismatch")
    pre = report.get("pre_fix", {})
    if pre.get("invalid_total") != 50 or pre.get("old_accepted") != 50:
        errors.append("pre-fix evidence must show 50/50 accepted")
    if pre.get("valid_micro_sha256") != BASELINE_SHA256:
        errors.append("pre-fix micro digest mismatch")
    invalid = report.get("invalid", {})
    if invalid.get("classes") != 50:
        errors.append("invalid inventory must contain 50 classes")
    if invalid.get("cpu_rejected") != 50 or invalid.get("dist_rejected") != 50:
        errors.append("both fast-path arms must reject 50/50 classes")
    if invalid.get("accepted") != 0:
        errors.append("invalid cases were accepted")
    if any(not row.get("value_error") for row in invalid.get("rows", [])):
        errors.append("an invalid case raised the wrong exception type")
    valid = report.get("valid", {})
    if valid.get("classes") != 6 or len(valid.get("rows", [])) != 6:
        errors.append("valid control inventory must contain 6 classes")
    if any(
        not row.get("cpu_accepted")
        or not row.get("dist_accepted")
        or not row.get("cpu_snapshot")
        or not row.get("dist_snapshot")
        for row in valid.get("rows", [])
    ):
        errors.append("a valid control failed acceptance or snapshot semantics")
    if report.get("snapshot", {}).get("external_mutation_isolated") is not True:
        errors.append("external mapping mutation reached the CPU config")
    preallocation = report.get("preallocation", {}).get("rows", [])
    if len(preallocation) != 2 or any(
        row.get("outcome") != "raised"
        or not row.get("value_error")
        or row.get("resource_allocation_attempted")
        for row in preallocation
    ):
        errors.append("mutated config was not rejected before resource allocation")
    parity = report.get("parity", {})
    if parity.get("cases") != 200 or parity.get("mismatches"):
        errors.append("CAD/fast-path acceptance parity failed")
    if require_micro:
        micro = report.get("micro", {})
        if not micro.get("finite") or not micro.get("baseline_match"):
            errors.append("valid micro-run is non-finite or not bitwise neutral")
        if micro.get("sha256") != BASELINE_SHA256:
            errors.append("valid micro-run digest mismatch")
    return errors


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DOCS / "results.json")
    parser.add_argument("--check", action="store_true", help="validate committed evidence")
    parser.add_argument("--selftest", action="store_true", help="run deterministic API probes only")
    args = parser.parse_args(argv)
    if args.check:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        errors = validate_report(report)
        verdict = {"schema": SCHEMA, "task_key": TASK_KEY, "passed": not errors, "errors": errors}
        _write(DOCS / "verdict.json", verdict)
        print(json.dumps(verdict, ensure_ascii=False))
        return 0 if not errors else 1
    report = build_report(include_micro=not args.selftest)
    errors = validate_report(report, require_micro=not args.selftest)
    _write(args.output, report)
    verdict = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "passed": not errors,
        "errors": errors,
        "summary": report["summary"],
    }
    _write(DOCS / "verdict.json", verdict)
    print(json.dumps(verdict, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
