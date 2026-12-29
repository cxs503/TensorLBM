#!/usr/bin/env python3
"""Fail-closed audit and micro runner for the SUBOFF soft/hard drag comparison.

The physical comparison uses one mother signed-distance field to build a soft
fluid-weight map and a hard binary map, then runs the same production D3Q19
fast-path solver on both.  This module adds a strict result auditor: malformed,
non-finite, duplicated, missing, timed-out, or raw-evidence-inconsistent records
cannot produce a PASS.  A frozen copy of the earlier permissive gate is kept
only for the adversarial regression report and is never used for acceptance.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOLVER_MODULE = "tensorlbm.suboff_fast_cpu"
SCHEMA = "tensorlbm-suboff-soft-hard-audit/1"
OUTPUT_PREFIX = Path(__file__).name.split("-soft-hard-audit.py")[0]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _redact_text(text: str) -> str:
    """Remove workspace and common absolute-path prefixes from diagnostics."""
    text = re.sub(re.escape(str(REPO)) + r"[^\s:\"']*", "<repo>", text)
    return re.sub(r"/(?:root|home|data|tmp)/[^\s:\"']+", "<path>", text)


def _redact_error(text: str) -> str:
    return _redact_text(text)[-2000:]


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _strict_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _strict_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _close(a: Any, b: Any, *, rel_tol: float = 1e-12, abs_tol: float = 1e-15) -> bool:
    return (
        _finite_number(a)
        and _finite_number(b)
        and math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    )


def build_weights(L: float, eps: float, work_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Build soft and hard fluid weights from one mother SDF."""
    if not _finite_number(L) or float(L) <= 0.0:
        raise ValueError("L must be finite and positive")
    if not _finite_number(eps) or float(eps) <= 0.0:
        raise ValueError("eps must be finite and positive")

    import torch

    from tensorlbm.diff_voxelize import DiffParams, suboff_component_sdfs
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

    grid = SuboffGrid.big(float(L))
    params = DiffParams.from_values(
        BASE_MULTS, requires_grad=False, device="cpu", dtype=torch.float32
    )
    sdf = suboff_component_sdfs(
        grid=grid,
        params=params,
        smooth_k=0.01,
        device="cpu",
        dtype=torch.float32,
    )["hull"]
    production_soft, r_over_l = fluid_weight_slab(grid, BASE_MULTS, float(eps))
    soft = np.asarray(production_soft, dtype=np.float32)
    hard = (sdf.detach().cpu().numpy() > 0.0).astype(np.float32)

    soft_path = work_dir / "soft.npy"
    hard_path = work_dir / "hard.npy"
    sidecar = {"r_over_l": float(r_over_l), "L": float(L), "eps": float(eps)}
    np.save(soft_path, soft, allow_pickle=False)
    np.save(hard_path, hard, allow_pickle=False)
    _write_json(soft_path.with_suffix(".json"), sidecar)
    _write_json(hard_path.with_suffix(".json"), sidecar)

    solid = hard == 0.0
    zz, yy, xx = np.nonzero(solid)
    if len(xx) == 0:
        raise ValueError("hard geometry contains no solid cells")
    l_cells = int(xx.max() - xx.min() + 1)
    b_cells = int(yy.max() - yy.min() + 1)
    t_cells = int(zz.max() - zz.min() + 1)
    stats = {
        "grid": [grid.nz, grid.ny, grid.nx],
        "n_cells": int(grid.nz * grid.ny * grid.nx),
        "r_over_l": float(r_over_l),
        "L_over_B": float(1.0 / (2.0 * r_over_l)),
        "hard_solid_cells": int(solid.sum()),
        "hard_fluid_cells": int((~solid).sum()),
        "hard_bbox_cells": [l_cells, b_cells, t_cells],
        "block_coefficient_voxel": float(solid.sum() / (l_cells * b_cells * t_cells)),
        "soft_min": float(soft.min()),
        "soft_max": float(soft.max()),
        "soft_mean": float(soft.mean()),
        "soft_fractional_cells": int(((soft > 0.0) & (soft < 1.0)).sum()),
        "soft_threshold_mismatch_cells": int(((soft > 0.5) != (hard > 0.5)).sum()),
        "soft_production_max_abs_diff": float(np.max(np.abs(soft - production_soft))),
        "soft_sha256": _sha256(soft_path),
        "hard_sha256": _sha256(hard_path),
    }
    return soft_path, hard_path, stats


def _load_solver_summary(stdout_path: Path) -> dict[str, Any]:
    records = []
    for line in stdout_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("SRES "):
            records.append(json.loads(line[5:]))
    if len(records) != 1:
        raise ValueError(f"expected one SRES record in {stdout_path.name}, found {len(records)}")
    if not isinstance(records[0], dict):
        raise ValueError("SRES record is not an object")
    return records[0]


def analyze_force_history(
    fx_path: Path,
    sres: dict[str, Any],
    *,
    tail_fraction: float = 0.1,
) -> dict[str, Any]:
    """Recompute tail drag statistics from a raw four-column force history."""
    if not _finite_number(tail_fraction) or not 0.0 < float(tail_fraction) <= 1.0:
        raise ValueError("tail_fraction must lie in (0, 1]")
    rows = np.loadtxt(fx_path, comments="#", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.shape[0] == 0:
        raise ValueError(f"invalid force history shape in {fx_path.name}: {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError(f"non-finite force history in {fx_path.name}")
    steps_float = rows[:, 0]
    steps_rounded = np.rint(steps_float)
    if not np.allclose(steps_float, steps_rounded, rtol=0.0, atol=0.0):
        raise ValueError(f"non-integer force-history step in {fx_path.name}")
    steps = steps_rounded.astype(np.int64)
    if len(np.unique(steps)) != len(steps) or np.any(np.diff(steps) <= 0):
        raise ValueError(f"force-history steps are not strictly increasing in {fx_path.name}")

    n_tail = max(1, int(len(rows) * float(tail_fraction)))
    tail = rows[-n_tail:]
    fx = tail[:, 1].astype(np.float64)
    mean = float(fx.mean())
    std = float(fx.std(ddof=0))
    cv = float(std / abs(mean)) if mean != 0.0 else float("inf")
    L = float(sres["L"])
    u_in = float(sres["u_in"])
    rho0 = 1.0
    r_over_l = float(sres["r_over_l"])
    wetted_area = math.pi * 2.0 * r_over_l * L * L
    cd = mean / (0.5 * rho0 * u_in * u_in * wetted_area)
    sres_tail = float(sres["fx_mean_tail"])
    return {
        "n_rows": int(len(rows)),
        "n_tail_rows": int(n_tail),
        "tail_fraction": float(tail_fraction),
        "tail_step_first": int(tail[0, 0]),
        "tail_step_last": int(tail[-1, 0]),
        "fx_mean_tail": mean,
        "fx_std_tail": std,
        "fx_cv_tail": cv,
        "fx_min_tail": float(fx.min()),
        "fx_max_tail": float(fx.max()),
        "fy_mean_tail": float(tail[:, 2].astype(np.float64).mean()),
        "fz_mean_tail": float(tail[:, 3].astype(np.float64).mean()),
        "wetted_area_lu2": float(wetted_area),
        "cd_tail": float(cd),
        "sres_fx_mean_tail": sres_tail,
        "sres_vs_fx_tail_rel_diff": float(abs(sres_tail - mean) / max(abs(mean), 1e-30)),
    }


def _run_command(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout_s: int,
) -> tuple[subprocess.CompletedProcess[str] | None, float, bool]:
    """Run a command, converting timeout into an explicit result."""
    started = time.perf_counter()
    timed_out = False
    proc: subprocess.CompletedProcess[str] | None
    try:
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout_s,
                check=False,
            )
    except subprocess.TimeoutExpired:
        timed_out = True
        proc = None
    return proc, time.perf_counter() - started, timed_out


def run_arm(
    arm: str,
    weight_path: Path,
    out_dir: Path,
    config: dict[str, Any],
    timeout_s: int,
) -> dict[str, Any]:
    """Run one arm and persist raw evidence, including timeout failures."""
    tag = f"{OUTPUT_PREFIX}-{arm}-r{config['repeat']}"
    fx_path = out_dir / f"{tag}_fx.txt"
    stdout_path = out_dir / f"{tag}_stdout.txt"
    stderr_path = out_dir / f"{tag}_stderr.txt"
    cmd = [
        sys.executable,
        "-m",
        SOLVER_MODULE,
        "--L",
        str(config["L"]),
        "--P",
        str(config["P"]),
        "--threads",
        str(config["threads"]),
        "--pin",
        config["pin"],
        "--steps",
        str(config["steps"]),
        "--warm",
        str(config["warm"]),
        "--log-every",
        str(config["log_every"]),
        "--re",
        str(config["re"]),
        "--u-in",
        str(config["u_in"]),
        "--eps",
        str(config["eps"]),
        "--init",
        "rest",
        "--wfile",
        str(weight_path),
        "--fx-file",
        str(fx_path),
        "--tag",
        tag,
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc, wall_s, timed_out = _run_command(
        cmd,
        cwd=REPO,
        env=env,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        timeout_s=timeout_s,
    )
    stdout_path.write_text(
        _redact_text(stdout_path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
    )
    stderr_path.write_text(
        _redact_text(stderr_path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
    )
    record: dict[str, Any] = {
        "arm": arm,
        "repeat": config["repeat"],
        "returncode": 124 if timed_out else int(proc.returncode if proc is not None else 1),
        "timed_out": bool(timed_out),
        "wall_external_s": float(wall_s),
        "command_template": (
            "python -m tensorlbm.suboff_fast_cpu --L {L} --P {P} --threads {threads} "
            "--pin {pin} --steps {steps} --warm {warm} --log-every {log_every} "
            "--re {re} --u-in {u_in} --eps {eps} --init rest --wfile <{arm}.npy> "
            "--fx-file <{arm}_fx.txt> --tag <{arm}-r{repeat}>"
        ).format(**dict(config, arm=arm)),
        "stdout_file": stdout_path.name,
        "stderr_file": stderr_path.name,
        "fx_file": fx_path.name,
        "stdout_sha256": _sha256(stdout_path),
        "stderr_sha256": _sha256(stderr_path),
        "stderr_bytes": int(stderr_path.stat().st_size),
    }
    if fx_path.exists():
        record["fx_sha256"] = _sha256(fx_path)
    if timed_out:
        record["error"] = f"TimeoutExpired after {timeout_s} seconds"
        return record
    if proc is None or proc.returncode != 0:
        record["error"] = _redact_error(stderr_path.read_text(encoding="utf-8", errors="replace"))
        return record
    try:
        sres = _load_solver_summary(stdout_path)
        analysis = analyze_force_history(fx_path, sres)
    except Exception as exc:  # persisted as an honest failed arm
        record["error"] = _redact_error(f"{type(exc).__name__}: {exc}")
        return record
    record["sres"] = sres
    record["analysis"] = analysis
    return record


def _legacy_gate_snapshot(
    config: dict[str, Any],
    geometry: dict[str, Any],
    repeats: list[dict[str, Any]],
) -> dict[str, Any]:
    """Frozen permissive predicate from the earlier harness; audit evidence only."""
    reasons: list[str] = []
    ratios: list[float] = []
    for rep in repeats:
        arms = {a["arm"]: a for a in rep["arms"]}
        for name in ("soft", "hard"):
            arm = arms.get(name, {})
            if arm.get("returncode") != 0 or "analysis" not in arm:
                reasons.append(f"repeat {rep['repeat']} {name} arm failed")
                continue
            if not bool(arm["sres"].get("finite")):
                reasons.append(f"repeat {rep['repeat']} {name} field is non-finite")
            if float(arm["analysis"]["fx_cv_tail"]) >= float(config["max_tail_cv"]):
                reasons.append(
                    f"repeat {rep['repeat']} {name} tail CV exceeds {config['max_tail_cv']}"
                )
            if float(arm["analysis"]["sres_vs_fx_tail_rel_diff"]) > 1e-5:
                reasons.append(f"repeat {rep['repeat']} {name} SRES/fx tail mismatch")
        if "analysis" in arms.get("soft", {}) and "analysis" in arms.get("hard", {}):
            soft_cd = float(arms["soft"]["analysis"]["cd_tail"])
            hard_cd = float(arms["hard"]["analysis"]["cd_tail"])
            if soft_cd <= 0.0:
                reasons.append(f"repeat {rep['repeat']} soft C_D is not positive")
            else:
                if hard_cd <= 0.0:
                    reasons.append(f"repeat {rep['repeat']} hard C_D is not positive")
                    continue
                ratio = soft_cd / hard_cd
                ratios.append(ratio)
                if not (float(config["ratio_min"]) <= ratio <= float(config["ratio_max"])):
                    reasons.append(
                        f"repeat {rep['repeat']} soft/hard C_D ratio {ratio:.9g} "
                        f"outside [{config['ratio_min']}, {config['ratio_max']}]"
                    )
    if not ratios:
        reasons.append("no valid soft/hard C_D ratio")
    ratio_spread = float(max(ratios) - min(ratios)) if len(ratios) > 1 else 0.0
    if len(ratios) > 1 and ratio_spread > float(config["max_repeat_ratio_spread"]):
        reasons.append(
            f"repeat ratio spread {ratio_spread:.9g} exceeds {config['max_repeat_ratio_spread']}"
        )
    if not (
        float(config["geometry_L_over_B_min"])
        <= float(geometry["L_over_B"])
        <= float(config["geometry_L_over_B_max"])
    ):
        reasons.append("geometry L/B outside the preregistered SUBOFF range")
    if not (
        float(config["geometry_Cb_min"])
        <= float(geometry["block_coefficient_voxel"])
        <= float(config["geometry_Cb_max"])
    ):
        reasons.append("voxel block coefficient outside the preregistered range")
    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "soft_over_hard_cd_ratios": ratios,
        "ratio_mean": float(np.mean(ratios)) if ratios else None,
        "ratio_spread": ratio_spread,
    }


def _base_config() -> dict[str, Any]:
    return {
        "L": 60.0,
        "re": 1000.0,
        "u_in": 0.06,
        "eps": 0.5,
        "steps": 8000,
        "warm": 4000,
        "log_every": 100,
        "P": 1,
        "threads": 1,
        "pin": "none",
        "repeats": 1,
        "max_tail_cv": 0.05,
        "ratio_min": 1.80,
        "ratio_max": 2.08,
        "max_repeat_ratio_spread": 0.10,
        "geometry_L_over_B_min": 8.3,
        "geometry_L_over_B_max": 8.9,
        "geometry_Cb_min": 0.55,
        "geometry_Cb_max": 0.68,
    }


def _base_geometry() -> dict[str, Any]:
    return {
        "grid": [126, 126, 360],
        "n_cells": 126 * 126 * 360,
        "r_over_l": 0.058343056589365005,
        "L_over_B": 8.57,
        "hard_solid_cells": 1000,
        "hard_fluid_cells": 2000,
        "hard_bbox_cells": [360, 126, 126],
        "block_coefficient_voxel": 0.617,
        "soft_fractional_cells": 100,
        "soft_threshold_mismatch_cells": 0,
        "soft_production_max_abs_diff": 0.0,
        "soft_sha256": "a" * 64,
        "hard_sha256": "b" * 64,
    }


def _base_arm(name: str, cd: float) -> dict[str, Any]:
    return {
        "arm": name,
        "repeat": 1,
        "returncode": 0,
        "timed_out": False,
        "wall_external_s": 1.0,
        "sres": {
            "L": 60.0,
            "u_in": 0.06,
            "r_over_l": 0.058343056589365005,
            "finite": True,
            "fx_mean_tail": cd * 0.5 * 0.06**2 * math.pi * 2.0 * 0.058343056589365005 * 60.0**2,
        },
        "analysis": {
            "n_rows": 40,
            "n_tail_rows": 4,
            "tail_fraction": 0.1,
            "tail_step_first": 37,
            "tail_step_last": 40,
            "fx_mean_tail": cd * 0.5 * 0.06**2 * math.pi * 2.0 * 0.058343056589365005 * 60.0**2,
            "fx_std_tail": 0.0,
            "fx_cv_tail": 0.0,
            "fx_min_tail": cd * 0.5 * 0.06**2 * math.pi * 2.0 * 0.058343056589365005 * 60.0**2,
            "fx_max_tail": cd * 0.5 * 0.06**2 * math.pi * 2.0 * 0.058343056589365005 * 60.0**2,
            "fy_mean_tail": 0.0,
            "fz_mean_tail": 0.0,
            "wetted_area_lu2": math.pi * 2.0 * 0.058343056589365005 * 60.0**2,
            "cd_tail": cd,
            "sres_fx_mean_tail": cd
            * 0.5
            * 0.06**2
            * math.pi
            * 2.0
            * 0.058343056589365005
            * 60.0**2,
            "sres_vs_fx_tail_rel_diff": 0.0,
        },
    }


def make_synthetic_result() -> dict[str, Any]:
    """Return a structurally valid fixture for auditor unit tests."""
    return {
        "schema": SCHEMA,
        "config": _base_config(),
        "geometry": _base_geometry(),
        "repeats": [{"repeat": 1, "arms": [_base_arm("soft", 1.94), _base_arm("hard", 1.0)]}],
    }


def _audit_arm(
    arm: Any,
    *,
    config: dict[str, Any],
    geometry: dict[str, Any],
    expected_repeat: int,
    evidence_dir: Path | None,
    reasons: list[str],
    checks: list[dict[str, Any]],
) -> None:
    label = f"repeat {expected_repeat} arm"
    if not isinstance(arm, dict):
        reasons.append(f"{label} is not an object")
        checks.append({"name": label, "passed": False})
        return
    name = arm.get("arm")
    if name not in {"soft", "hard"}:
        reasons.append(f"{label} has invalid arm name")
        checks.append({"name": label, "passed": False})
        return
    label = f"repeat {expected_repeat} {name}"
    if arm.get("repeat") != expected_repeat or isinstance(arm.get("repeat"), bool):
        reasons.append(f"{label} repeat index mismatch")
    if arm.get("returncode") != 0 or isinstance(arm.get("returncode"), bool):
        reasons.append(f"{label} returncode is not zero")
    if arm.get("timed_out") is not False:
        reasons.append(f"{label} timed out or has invalid timed_out")
    sres = arm.get("sres")
    analysis = arm.get("analysis")
    if not isinstance(sres, dict):
        reasons.append(f"{label} missing SRES object")
        checks.append({"name": label, "passed": False})
        return
    if not isinstance(analysis, dict):
        reasons.append(f"{label} missing analysis object")
        checks.append({"name": label, "passed": False})
        return
    if sres.get("finite") is not True:
        reasons.append(f"{label} field is not strictly finite")
    for key in ("L", "u_in", "r_over_l", "fx_mean_tail"):
        if not _finite_number(sres.get(key)):
            reasons.append(f"{label} SRES {key} is not finite")
    if not _close(sres.get("L"), config.get("L")):
        reasons.append(f"{label} SRES L does not match config")
    if not _close(sres.get("u_in"), config.get("u_in")):
        reasons.append(f"{label} SRES u_in does not match config")
    if not _close(sres.get("r_over_l"), geometry.get("r_over_l")):
        reasons.append(f"{label} SRES r_over_l does not match geometry")

    n_rows = analysis.get("n_rows")
    n_tail = analysis.get("n_tail_rows")
    if not _strict_positive_int(n_rows) or not _strict_positive_int(n_tail):
        reasons.append(f"{label} row counts are not positive integers")
    else:
        expected_tail = max(1, int(n_rows * 0.1))
        if n_tail != expected_tail:
            reasons.append(f"{label} tail row count does not match the 10% floor rule")
    for key in (
        "fx_mean_tail",
        "fx_std_tail",
        "fx_cv_tail",
        "fx_min_tail",
        "fx_max_tail",
        "fy_mean_tail",
        "fz_mean_tail",
        "wetted_area_lu2",
        "cd_tail",
        "sres_fx_mean_tail",
        "sres_vs_fx_tail_rel_diff",
    ):
        if not _finite_number(analysis.get(key)):
            reasons.append(f"{label} analysis {key} is not finite")
    if _finite_number(analysis.get("fx_cv_tail")) and float(analysis["fx_cv_tail"]) < 0.0:
        reasons.append(f"{label} tail CV is negative")
    if _finite_number(analysis.get("fx_cv_tail")):
        if float(analysis["fx_cv_tail"]) >= float(config["max_tail_cv"]):
            reasons.append(f"{label} tail CV exceeds {config['max_tail_cv']}")
    if _finite_number(analysis.get("sres_vs_fx_tail_rel_diff")):
        if float(analysis["sres_vs_fx_tail_rel_diff"]) > 1e-5:
            reasons.append(f"{label} SRES/fx tail mismatch")
    if not _finite_number(analysis.get("cd_tail")) or float(analysis["cd_tail"]) <= 0.0:
        reasons.append(f"{label} C_D is not finite and positive")
    else:
        try:
            expected_cd = float(analysis["fx_mean_tail"]) / (
                0.5
                * float(sres["u_in"]) ** 2
                * math.pi
                * 2.0
                * float(sres["r_over_l"])
                * float(sres["L"]) ** 2
            )
            if not _close(analysis["cd_tail"], expected_cd):
                reasons.append(f"{label} C_D is not reproducible from fx/SRES")
        except Exception:
            reasons.append(f"{label} C_D recomputation failed")

    if evidence_dir is not None:
        for key, hash_key in (
            ("stdout_file", "stdout_sha256"),
            ("stderr_file", "stderr_sha256"),
            ("fx_file", "fx_sha256"),
        ):
            rel = arm.get(key)
            digest = arm.get(hash_key)
            if not isinstance(rel, str) or Path(rel).name != rel:
                reasons.append(f"{label} invalid {key}")
                continue
            path = evidence_dir / rel
            if not path.is_file():
                reasons.append(f"{label} missing raw file {rel}")
                continue
            if not isinstance(digest, str) or _sha256(path) != digest:
                reasons.append(f"{label} raw hash mismatch for {rel}")
        fx_name = arm.get("fx_file")
        stdout_name = arm.get("stdout_file")
        if isinstance(fx_name, str) and Path(fx_name).name == fx_name:
            fx_path = evidence_dir / fx_name
            if fx_path.is_file() and isinstance(analysis, dict):
                try:
                    recomputed = analyze_force_history(fx_path, sres)
                    for key in (
                        "n_rows",
                        "n_tail_rows",
                        "tail_step_first",
                        "tail_step_last",
                        "fx_mean_tail",
                        "fx_std_tail",
                        "fx_cv_tail",
                        "fx_min_tail",
                        "fx_max_tail",
                        "fy_mean_tail",
                        "fz_mean_tail",
                        "wetted_area_lu2",
                        "cd_tail",
                        "sres_vs_fx_tail_rel_diff",
                    ):
                        if key in ("n_rows", "n_tail_rows", "tail_step_first", "tail_step_last"):
                            ok = recomputed[key] == analysis.get(key)
                        else:
                            ok = _close(recomputed[key], analysis.get(key))
                        if not ok:
                            reasons.append(f"{label} raw fx does not reproduce analysis {key}")
                except Exception as exc:
                    reasons.append(f"{label} raw fx parse failed: {type(exc).__name__}")
        if isinstance(stdout_name, str) and Path(stdout_name).name == stdout_name:
            stdout_path = evidence_dir / stdout_name
            if stdout_path.is_file():
                try:
                    if _load_solver_summary(stdout_path) != sres:
                        reasons.append(f"{label} raw stdout SRES does not match record")
                except Exception as exc:
                    reasons.append(f"{label} raw stdout parse failed: {type(exc).__name__}")
    checks.append({"name": label, "passed": not any(r.startswith(label) for r in reasons)})


def _audit_result_impl(result: Any, *, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Implementation of the strict result-bundle validator."""
    reasons: list[str] = []
    checks: list[dict[str, Any]] = []
    ratios: list[float] = []
    if not isinstance(result, dict):
        return {"verdict": "FAIL", "reasons": ["result is not an object"], "checks": checks}
    if result.get("schema") != SCHEMA:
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

    for key in ("L", "re", "u_in", "eps", "max_tail_cv", "ratio_min", "ratio_max"):
        if not _finite_number(config.get(key)) or float(config[key]) <= 0.0:
            reasons.append(f"config {key} is not finite and positive")
    for key in ("steps", "log_every", "P", "threads", "repeats"):
        if not _strict_positive_int(config.get(key)):
            reasons.append(f"config {key} is not a positive integer")
    if not _strict_nonnegative_int(config.get("warm")):
        reasons.append("config warm is not a non-negative integer")
    elif _strict_positive_int(config.get("steps")) and int(config["warm"]) >= int(config["steps"]):
        reasons.append("config warm must be smaller than steps")
    if config.get("pin") not in {"none", "numa"}:
        reasons.append("config pin is invalid")
    if (
        not _finite_number(config.get("max_repeat_ratio_spread"))
        or float(config["max_repeat_ratio_spread"]) < 0.0
    ):
        reasons.append("config max_repeat_ratio_spread is invalid")
    if _finite_number(config.get("ratio_min")) and _finite_number(config.get("ratio_max")):
        if float(config["ratio_min"]) > float(config["ratio_max"]):
            reasons.append("config ratio_min exceeds ratio_max")
    for key in (
        "geometry_L_over_B_min",
        "geometry_L_over_B_max",
        "geometry_Cb_min",
        "geometry_Cb_max",
    ):
        if not _finite_number(config.get(key)):
            reasons.append(f"config {key} is not finite")
    for prefix in ("geometry_L_over_B", "geometry_Cb"):
        lo = config.get(prefix + "_min")
        hi = config.get(prefix + "_max")
        if _finite_number(lo) and _finite_number(hi) and float(lo) > float(hi):
            reasons.append(f"config {prefix} bounds are reversed")

    for key in ("r_over_l", "L_over_B", "block_coefficient_voxel"):
        if not _finite_number(geometry.get(key)):
            reasons.append(f"geometry {key} is not finite")
    if not _strict_positive_int(geometry.get("hard_solid_cells")):
        reasons.append("geometry hard_solid_cells is invalid")
    if geometry.get("soft_threshold_mismatch_cells") != 0 or isinstance(
        geometry.get("soft_threshold_mismatch_cells"), bool
    ):
        reasons.append("geometry soft/hard threshold mismatch is not zero")
    if not _close(geometry.get("soft_production_max_abs_diff"), 0.0):
        reasons.append("geometry soft map does not match production mapping")
    grid = geometry.get("grid")
    if (
        not isinstance(grid, list)
        or len(grid) != 3
        or not all(_strict_positive_int(v) for v in grid)
    ):
        reasons.append("geometry grid is invalid")
    if _finite_number(geometry.get("L_over_B")):
        if not (
            float(config["geometry_L_over_B_min"])
            <= float(geometry["L_over_B"])
            <= float(config["geometry_L_over_B_max"])
        ):
            reasons.append("geometry L/B outside the preregistered range")
    if _finite_number(geometry.get("block_coefficient_voxel")):
        if not (
            float(config["geometry_Cb_min"])
            <= float(geometry["block_coefficient_voxel"])
            <= float(config["geometry_Cb_max"])
        ):
            reasons.append("voxel block coefficient outside the preregistered range")

    expected_repeats = config.get("repeats")
    if _strict_positive_int(expected_repeats) and len(repeats) != int(expected_repeats):
        reasons.append("repeat count does not match config")
    for index, rep in enumerate(repeats, start=1):
        if not isinstance(rep, dict):
            reasons.append(f"repeat {index} is not an object")
            continue
        if rep.get("repeat") != index or isinstance(rep.get("repeat"), bool):
            reasons.append(f"repeat {index} index mismatch")
        arms = rep.get("arms")
        if not isinstance(arms, list):
            reasons.append(f"repeat {index} arms is not a list")
            continue
        names = [a.get("arm") for a in arms if isinstance(a, dict)]
        if len(arms) != 2 or sorted(names) != ["hard", "soft"]:
            reasons.append(f"repeat {index} must contain exactly one soft and one hard arm")
        for arm in arms:
            _audit_arm(
                arm,
                config=config,
                geometry=geometry,
                expected_repeat=index,
                evidence_dir=evidence_dir,
                reasons=reasons,
                checks=checks,
            )
        by_name = {a.get("arm"): a for a in arms if isinstance(a, dict)}
        soft = by_name.get("soft", {})
        hard = by_name.get("hard", {})
        soft_cd = (
            soft.get("analysis", {}).get("cd_tail")
            if isinstance(soft.get("analysis"), dict)
            else None
        )
        hard_cd = (
            hard.get("analysis", {}).get("cd_tail")
            if isinstance(hard.get("analysis"), dict)
            else None
        )
        if _finite_number(soft_cd) and _finite_number(hard_cd) and float(hard_cd) > 0.0:
            ratio = float(soft_cd) / float(hard_cd)
            ratios.append(ratio)
            if not (float(config["ratio_min"]) <= ratio <= float(config["ratio_max"])):
                reasons.append(
                    f"repeat {index} soft/hard C_D ratio {ratio:.9g} "
                    f"outside [{config['ratio_min']}, {config['ratio_max']}]"
                )
    if not ratios:
        reasons.append("no valid soft/hard C_D ratio")
    ratio_spread = float(max(ratios) - min(ratios)) if len(ratios) > 1 else 0.0
    if len(ratios) > 1 and ratio_spread > float(config["max_repeat_ratio_spread"]):
        reasons.append(
            f"repeat ratio spread {ratio_spread:.9g} exceeds {config['max_repeat_ratio_spread']}"
        )
    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "soft_over_hard_cd_ratios": ratios,
        "ratio_mean": float(np.mean(ratios)) if ratios else None,
        "ratio_spread": ratio_spread,
        "checks": checks,
    }


def audit_result(result: Any, *, evidence_dir: Path | None = None) -> dict[str, Any]:
    """Validate a complete result bundle without raising on malformed input."""
    try:
        return _audit_result_impl(result, evidence_dir=evidence_dir)
    except Exception as exc:  # fail closed on any malformed nested structure
        return {
            "verdict": "FAIL",
            "reasons": [f"malformed result bundle: {type(exc).__name__}: {exc}"],
            "checks": [],
            "soft_over_hard_cd_ratios": [],
            "ratio_mean": None,
            "ratio_spread": 0.0,
        }


def run_mutation_audit() -> dict[str, Any]:
    """Apply twelve predeclared single-point mutations to a valid bundle."""
    mutations: list[tuple[str, Any]] = []

    def add(name: str, fn: Any) -> None:
        mutations.append((name, fn))

    def set_arm(result: dict, name: str, key: str, value: Any) -> None:
        arm = next(a for a in result["repeats"][0]["arms"] if a["arm"] == name)
        arm[key] = value

    def set_analysis(result: dict, name: str, key: str, value: Any) -> None:
        arm = next(a for a in result["repeats"][0]["arms"] if a["arm"] == name)
        arm["analysis"][key] = value

    def duplicate_hard(result: dict) -> None:
        arms = result["repeats"][0]["arms"]
        hard = next(a for a in arms if a["arm"] == "hard")
        failed = copy.deepcopy(hard)
        failed["returncode"] = 1
        arms.extend([failed, copy.deepcopy(hard)])

    def missing_hard(result: dict) -> None:
        result["repeats"][0]["arms"] = [
            a for a in result["repeats"][0]["arms"] if a["arm"] != "hard"
        ]

    def ratio_out_of_range(result: dict) -> None:
        arm = next(a for a in result["repeats"][0]["arms"] if a["arm"] == "soft")
        analysis = arm["analysis"]
        sres = arm["sres"]
        cd = 2.5
        fx = cd * 0.5 * sres["u_in"] ** 2 * math.pi * 2.0 * sres["r_over_l"] * sres["L"] ** 2
        analysis["cd_tail"] = cd
        for key in ("fx_mean_tail", "fx_min_tail", "fx_max_tail", "sres_fx_mean_tail"):
            analysis[key] = fx
        sres["fx_mean_tail"] = fx

    add("nan_tail_cv", lambda r: set_analysis(r, "soft", "fx_cv_tail", float("nan")))
    add(
        "nan_sres_fx_mismatch",
        lambda r: set_analysis(r, "hard", "sres_vs_fx_tail_rel_diff", float("nan")),
    )
    add("duplicate_hard_masks_failure", duplicate_hard)
    add("missing_hard_arm", missing_hard)
    add("nonzero_returncode", lambda r: set_arm(r, "soft", "returncode", 1))
    add("timed_out_arm", lambda r: set_arm(r, "hard", "timed_out", True))
    add(
        "string_finite_flag",
        lambda r: next(a for a in r["repeats"][0]["arms"] if a["arm"] == "soft")[
            "sres"
        ].__setitem__("finite", "true"),
    )
    add("cd_identity_mismatch", lambda r: set_analysis(r, "soft", "cd_tail", 2.0))
    add("tail_row_count_mismatch", lambda r: set_analysis(r, "hard", "n_tail_rows", 5))
    add("ratio_out_of_range", ratio_out_of_range)
    add("repeat_count_mismatch", lambda r: r["config"].__setitem__("repeats", 2))
    add(
        "geometry_threshold_mismatch",
        lambda r: r["geometry"].__setitem__("soft_threshold_mismatch_cells", 1),
    )

    baseline = make_synthetic_result()
    baseline_verdict = audit_result(baseline)
    records = []
    for name, mutate in mutations:
        result = copy.deepcopy(baseline)
        mutate(result)
        verdict = audit_result(result)
        records.append(
            {
                "mutation": name,
                "verdict": verdict["verdict"],
                "reasons": verdict["reasons"],
                "rejected": verdict["verdict"] == "FAIL",
            }
        )
    rejected = sum(record["rejected"] for record in records)
    return {
        "schema": "tensorlbm-soft-hard-mutation-audit/1",
        "utc": _utc_now(),
        "baseline_verdict": baseline_verdict["verdict"],
        "total": len(records),
        "rejected": rejected,
        "missed": len(records) - rejected,
        "records": records,
        "verdict": "PASS"
        if baseline_verdict["verdict"] == "PASS" and rejected == len(records)
        else "FAIL",
    }


def reproduce_legacy_defects() -> dict[str, Any]:
    """Reproduce three material defects with real predicates and a real timeout."""
    defects: list[dict[str, Any]] = []

    result = make_synthetic_result()
    result["repeats"][0]["arms"][0]["analysis"]["fx_cv_tail"] = float("nan")
    result["repeats"][0]["arms"][0]["analysis"]["sres_vs_fx_tail_rel_diff"] = float("nan")
    legacy = _legacy_gate_snapshot(result["config"], result["geometry"], result["repeats"])
    hardened = audit_result(result)
    defects.append(
        {
            "id": "nan_tail_statistics_false_pass",
            "legacy_verdict": legacy["verdict"],
            "hardened_verdict": hardened["verdict"],
            "hardened_reasons": hardened["reasons"],
            "reproduced": legacy["verdict"] == "PASS" and hardened["verdict"] == "FAIL",
        }
    )

    result = make_synthetic_result()
    failed_hard = _base_arm("hard", 1.0)
    failed_hard["returncode"] = 1
    good_hard = _base_arm("hard", 1.0)
    result["repeats"][0]["arms"] = [
        _base_arm("soft", 1.94),
        failed_hard,
        good_hard,
    ]
    legacy = _legacy_gate_snapshot(result["config"], result["geometry"], result["repeats"])
    hardened = audit_result(result)
    defects.append(
        {
            "id": "duplicate_arm_masks_failure",
            "legacy_verdict": legacy["verdict"],
            "hardened_verdict": hardened["verdict"],
            "hardened_reasons": hardened["reasons"],
            "reproduced": legacy["verdict"] == "PASS" and hardened["verdict"] == "FAIL",
        }
    )

    cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
    legacy_timeout_escaped = False
    legacy_error = ""
    started = time.perf_counter()
    try:
        subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=0.05, check=False
        )
    except subprocess.TimeoutExpired as exc:
        legacy_timeout_escaped = True
        legacy_error = type(exc).__name__
    legacy_wall_s = time.perf_counter() - started
    with tempfile.TemporaryDirectory(prefix="timeout-audit-") as tmp:
        tmp_path = Path(tmp)
        proc, hardened_wall_s, hardened_timed_out = _run_command(
            cmd,
            cwd=REPO,
            env=dict(os.environ),
            stdout_path=tmp_path / "stdout.txt",
            stderr_path=tmp_path / "stderr.txt",
            timeout_s=0.05,
        )
    defects.append(
        {
            "id": "timeout_escapes_without_verdict",
            "legacy_timeout_escaped": legacy_timeout_escaped,
            "legacy_error": legacy_error,
            "legacy_wall_s": float(legacy_wall_s),
            "hardened_timed_out": bool(hardened_timed_out),
            "hardened_returncode": 124
            if hardened_timed_out
            else int(proc.returncode if proc else 1),
            "hardened_wall_s": float(hardened_wall_s),
            "reproduced": legacy_timeout_escaped and hardened_timed_out and proc is None,
        }
    )
    return {
        "schema": "tensorlbm-soft-hard-legacy-defects/1",
        "utc": _utc_now(),
        "defects": defects,
        "reproduced_count": sum(bool(d["reproduced"]) for d in defects),
        "total_count": len(defects),
        "verdict": "PASS" if all(d["reproduced"] for d in defects) else "FAIL",
    }


def _validate_run_args(args: argparse.Namespace) -> dict[str, Any]:
    config = {
        "L": float(args.L),
        "re": float(args.re),
        "u_in": float(args.u_in),
        "eps": float(args.eps),
        "steps": int(args.steps),
        "warm": int(args.warm),
        "log_every": int(args.log_every),
        "P": int(args.P),
        "threads": int(args.threads),
        "pin": args.pin,
        "repeats": int(args.repeats),
        "max_tail_cv": float(args.max_tail_cv),
        "ratio_min": float(args.ratio_min),
        "ratio_max": float(args.ratio_max),
        "max_repeat_ratio_spread": float(args.max_repeat_ratio_spread),
        "geometry_L_over_B_min": 8.3,
        "geometry_L_over_B_max": 8.9,
        "geometry_Cb_min": 0.55,
        "geometry_Cb_max": 0.68,
    }
    if config["steps"] <= 0 or config["warm"] < 0 or config["warm"] >= config["steps"]:
        raise ValueError("require steps > 0 and 0 <= warm < steps")
    if (
        config["log_every"] <= 0
        or config["P"] <= 0
        or config["threads"] <= 0
        or config["repeats"] <= 0
    ):
        raise ValueError("log_every, P, threads, and repeats must be positive")
    for key in ("L", "re", "u_in", "eps", "max_tail_cv", "ratio_min", "ratio_max"):
        if not _finite_number(config[key]) or float(config[key]) <= 0.0:
            raise ValueError(f"{key} must be finite and positive")
    if config["ratio_min"] > config["ratio_max"]:
        raise ValueError("ratio_min must not exceed ratio_max")
    if (
        not _finite_number(config["max_repeat_ratio_spread"])
        or config["max_repeat_ratio_spread"] < 0.0
    ):
        raise ValueError("max_repeat_ratio_spread must be finite and non-negative")
    if args.timeout <= 0:
        raise ValueError("timeout must be positive")
    return config


def run_compare(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config = _validate_run_args(args)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "utc_start": _utc_now(),
        "config": dict(config),
        "solver_module": SOLVER_MODULE,
        "solver_source_sha256": _sha256(REPO / "src/tensorlbm/suboff_fast_cpu.py"),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "python": sys.version.split()[0],
        "repeats": [],
    }
    config_path = out_dir / f"{OUTPUT_PREFIX}-config.json"
    result_path = out_dir / f"{OUTPUT_PREFIX}-result.json"
    verdict_path = out_dir / f"{OUTPUT_PREFIX}-verdict.json"
    _write_json(config_path, result)

    with tempfile.TemporaryDirectory(prefix="weights-", dir=str(out_dir)) as tmp:
        soft_path, hard_path, geometry = build_weights(config["L"], config["eps"], Path(tmp))
        result["geometry"] = geometry
        _write_json(config_path, result)
        for repeat in range(1, config["repeats"] + 1):
            config["repeat"] = repeat
            rep: dict[str, Any] = {"repeat": repeat, "arms": []}
            for arm, weight_path in (("soft", soft_path), ("hard", hard_path)):
                print(f"RUN {arm} repeat={repeat}", flush=True)
                rec = run_arm(arm, weight_path, out_dir, config, int(args.timeout))
                rep["arms"].append(rec)
                _write_json(out_dir / f"{OUTPUT_PREFIX}-{arm}-r{repeat}_record.json", rec)
                print(
                    f"ARM_DONE {arm} repeat={repeat} rc={rec['returncode']} "
                    f"timed_out={rec['timed_out']} wall_s={rec['wall_external_s']:.3f}",
                    flush=True,
                )
            result["repeats"].append(rep)
            _write_json(result_path, result)

    result["utc_end"] = _utc_now()
    verdict = audit_result(result, evidence_dir=out_dir)
    result["verdict"] = verdict
    _write_json(result_path, result)
    _write_json(verdict_path, verdict)
    print("VERDICT " + json.dumps(verdict, sort_keys=True), flush=True)
    return 0 if verdict["verdict"] == "PASS" else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the real soft/hard micro comparison")
    run.add_argument("--out", required=True)
    run.add_argument("--L", type=float, default=60.0)
    run.add_argument("--re", type=float, default=1000.0)
    run.add_argument("--u-in", type=float, default=0.06)
    run.add_argument("--eps", type=float, default=0.5)
    run.add_argument("--steps", type=int, default=8000)
    run.add_argument("--warm", type=int, default=4000)
    run.add_argument("--log-every", type=int, default=100)
    run.add_argument("--P", type=int, default=1)
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--pin", choices=["numa", "none"], default="none")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--timeout", type=int, default=5400)
    run.add_argument("--max-tail-cv", type=float, default=0.05)
    run.add_argument("--ratio-min", type=float, default=1.80)
    run.add_argument("--ratio-max", type=float, default=2.08)
    run.add_argument("--max-repeat-ratio-spread", type=float, default=0.10)

    audit = sub.add_parser("audit", help="audit an existing result bundle")
    audit.add_argument("--result", required=True)
    audit.add_argument("--evidence-dir", default="")
    audit.add_argument("--output", required=True)

    check = sub.add_parser("check", help="alias for audit with a non-zero failure exit")
    check.add_argument("--result", required=True)
    check.add_argument("--evidence-dir", default="")
    check.add_argument("--output", required=True)

    legacy = sub.add_parser("legacy", help="reproduce the three earlier gate defects")
    legacy.add_argument("--output", required=True)

    geometry = sub.add_parser("geometry", help="build and audit the L=60 mother geometry")
    geometry.add_argument("--L", type=float, default=60.0)
    geometry.add_argument("--eps", type=float, default=0.5)
    geometry.add_argument("--output", required=True)

    mutations = sub.add_parser("mutations", help="run the twelve-mutation fail-closed audit")
    mutations.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return run_compare(args)
    if args.command == "legacy":
        report = reproduce_legacy_defects()
        _write_json(Path(args.output), report)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 2
    if args.command == "mutations":
        report = run_mutation_audit()
        _write_json(Path(args.output), report)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 2
    if args.command == "geometry":
        with tempfile.TemporaryDirectory(prefix="geometry-audit-") as tmp:
            _soft, _hard, stats = build_weights(args.L, args.eps, Path(tmp))
        config = _base_config()
        expected_grid = [
            int(round(2.1 * args.L)),
            int(round(2.1 * args.L)),
            int(round(6.0 * args.L)),
        ]
        checks = {
            "grid_matches_L_scaling": stats["grid"] == expected_grid,
            "L_over_B_in_range": float(config["geometry_L_over_B_min"])
            <= stats["L_over_B"]
            <= float(config["geometry_L_over_B_max"]),
            "block_coefficient_in_range": float(config["geometry_Cb_min"])
            <= stats["block_coefficient_voxel"]
            <= float(config["geometry_Cb_max"]),
            "soft_threshold_mismatch_zero": stats["soft_threshold_mismatch_cells"] == 0,
            "soft_matches_production_exactly": stats["soft_production_max_abs_diff"] == 0.0,
        }
        report = {
            "schema": "tensorlbm-soft-hard-geometry-audit/1",
            "L": float(args.L),
            "eps": float(args.eps),
            "stats": stats,
            "checks": checks,
            "verdict": "PASS" if all(checks.values()) else "FAIL",
        }
        _write_json(Path(args.output), report)
        print(json.dumps(report, sort_keys=True))
        return 0 if report["verdict"] == "PASS" else 2
    result = _read_json(Path(args.result))
    evidence_dir = Path(args.evidence_dir).resolve() if args.evidence_dir else None
    verdict = audit_result(result, evidence_dir=evidence_dir)
    _write_json(Path(args.output), verdict)
    print(json.dumps(verdict, sort_keys=True))
    return 0 if verdict["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
