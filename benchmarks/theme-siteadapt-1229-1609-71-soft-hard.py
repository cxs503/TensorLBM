#!/usr/bin/env python3
"""Reproduce the SUBOFF L=60 soft-geometry versus hard-no-slip drag comparison.

Both arms use the same production D3Q19 GEMM executor, grid, initial field,
boundary conditions, and force closure.  The only changed object is the fluid
weight: the soft arm uses the production SDF sigmoid, while the hard arm uses
the zero level set of the same SDF as a binary no-slip map.

The script writes raw force histories, solver summaries, and a machine-readable
comparison.  Every reported drag number is computed from the raw force history;
no reference value is copied into the result.
"""

from __future__ import annotations

import argparse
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
SCHEMA = "tensorlbm-suboff-soft-hard-compare/1"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_solver_summary(stdout_path: Path) -> dict[str, Any]:
    records = []
    for line in stdout_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("SRES "):
            records.append(json.loads(line[5:]))
    if len(records) != 1:
        raise ValueError(f"expected one SRES record in {stdout_path.name}, found {len(records)}")
    return records[0]


def _redact_text(text: str) -> str:
    """Keep diagnostics useful without persisting workspace or site paths."""
    text = re.sub(re.escape(str(REPO)) + r"[^\s:\"']*", "<repo>", text)
    return re.sub(r"/(?:root|home|data|tmp)/[^\s:\"']+", "<path>", text)


def _redact_error(text: str) -> str:
    return _redact_text(text)[-2000:]


def build_weights(
    L: float,
    eps: float,
    work_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build soft and hard fluid weights from one mother SDF.

    The soft mapping is identical to :func:`tensorlbm.suboff_fast_cpu.fluid_weight_slab`:
    ``sigmoid(phi / eps)`` with saturation outside ``|phi / eps| = 30``.  The hard
    map is ``phi > 0`` (fluid outside, solid inside or on the zero level set).
    """
    import torch

    from tensorlbm.diff_voxelize import DiffParams, suboff_component_sdfs
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid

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
    # The SDF is in feet; the executor's epsilon is in lattice units.
    from tensorlbm.diff_voxelize import _SUBOFF_L_FT

    ratio = sdf / (float(_SUBOFF_L_FT) / float(grid.length)) / float(eps)
    soft_t = torch.sigmoid(ratio)
    soft_t = torch.where(
        ratio > 30.0,
        torch.ones_like(soft_t),
        torch.where(ratio < -30.0, torch.zeros_like(soft_t), soft_t),
    )
    soft = soft_t.detach().cpu().numpy().astype(np.float32, copy=False)
    hard = (sdf.detach().cpu().numpy() > 0.0).astype(np.float32)

    soft_path = work_dir / "soft.npy"
    hard_path = work_dir / "hard.npy"
    sidecar = {"r_over_l": float(params.r_over_l), "L": float(L), "eps": float(eps)}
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
    r_over_l = float(params.r_over_l)
    stats = {
        "grid": [grid.nz, grid.ny, grid.nx],
        "n_cells": int(grid.nz * grid.ny * grid.nx),
        "r_over_l": r_over_l,
        "L_over_B": 1.0 / (2.0 * r_over_l),
        "hard_solid_cells": int(solid.sum()),
        "hard_fluid_cells": int((~solid).sum()),
        "hard_bbox_cells": [l_cells, b_cells, t_cells],
        "block_coefficient_voxel": float(solid.sum() / (l_cells * b_cells * t_cells)),
        "soft_min": float(soft.min()),
        "soft_max": float(soft.max()),
        "soft_mean": float(soft.mean()),
        "soft_fractional_cells": int(((soft > 0.0) & (soft < 1.0)).sum()),
        "soft_threshold_mismatch_cells": int(((soft > 0.5) != (hard > 0.5)).sum()),
        "soft_sha256": _sha256(soft_path),
        "hard_sha256": _sha256(hard_path),
    }
    return soft_path, hard_path, stats


def analyze_force_history(
    fx_path: Path,
    sres: dict[str, Any],
    *,
    tail_fraction: float = 0.1,
) -> dict[str, Any]:
    """Compute tail drag statistics and C_D from the raw force-history file."""
    rows = np.loadtxt(fx_path, comments="#", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or rows.shape[0] == 0:
        raise ValueError(f"invalid force history shape in {fx_path.name}: {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError(f"non-finite force history in {fx_path.name}")
    steps = rows[:, 0].astype(np.int64)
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


def run_arm(
    arm: str,
    weight_path: Path,
    out_dir: Path,
    config: dict[str, Any],
    timeout_s: int,
) -> dict[str, Any]:
    """Run one arm of the comparison and persist its raw evidence."""
    tag = f"{arm}-r{config['repeat']}"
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
    started = time.perf_counter()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout_s,
            check=False,
        )
    wall_s = time.perf_counter() - started
    # Raw forces and SRES values are retained; only path-bearing diagnostics are redacted.
    stdout_path.write_text(
        _redact_text(stdout_path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
    )
    stderr_path.write_text(
        _redact_text(stderr_path.read_text(encoding="utf-8", errors="replace")), encoding="utf-8"
    )
    record: dict[str, Any] = {
        "arm": arm,
        "repeat": config["repeat"],
        "returncode": int(proc.returncode),
        "wall_external_s": float(wall_s),
        "command_template": (
            "python -m tensorlbm.suboff_fast_cpu --L {L} --P {P} --threads {threads} "
            "--pin {pin} --steps {steps} --warm {warm} --log-every {log_every} "
            "--re {re} --u-in {u_in} --eps {eps} --init rest --wfile <{arm}.npy> "
            "--fx-file <{arm}_fx.txt> --tag <{arm}-r{repeat}>"
        ).format(**dict(config, arm=arm)),
        "stdout_sha256": _sha256(stdout_path),
        "stderr_sha256": _sha256(stderr_path),
        "stderr_bytes": int(stderr_path.stat().st_size),
    }
    if proc.returncode != 0:
        record["error"] = _redact_error(stderr_path.read_text(encoding="utf-8", errors="replace"))
        return record
    try:
        sres = _load_solver_summary(stdout_path)
        analysis = analyze_force_history(fx_path, sres)
    except Exception as exc:  # noqa: BLE001 - persisted as an honest failed arm
        record["error"] = _redact_error(f"{type(exc).__name__}: {exc}")
        return record
    record["sres"] = sres
    record["analysis"] = analysis
    return record


def _gate_result(
    config: dict[str, Any],
    geometry: dict[str, Any],
    repeats: list[dict[str, Any]],
) -> dict[str, Any]:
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
                if not (
                    float(config["ratio_min"]) <= ratio <= float(config["ratio_max"])
                ):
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
        "thresholds": {
            "ratio_min": config["ratio_min"],
            "ratio_max": config["ratio_max"],
            "max_tail_cv": config["max_tail_cv"],
            "max_repeat_ratio_spread": config["max_repeat_ratio_spread"],
            "geometry_L_over_B_min": config["geometry_L_over_B_min"],
            "geometry_L_over_B_max": config["geometry_L_over_B_max"],
            "geometry_Cb_min": config["geometry_Cb_min"],
            "geometry_Cb_max": config["geometry_Cb_max"],
        },
    }


def run_compare(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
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
        "repeat": 1,
        "max_tail_cv": float(args.max_tail_cv),
        "ratio_min": float(args.ratio_min),
        "ratio_max": float(args.ratio_max),
        "max_repeat_ratio_spread": float(args.max_repeat_ratio_spread),
        "geometry_L_over_B_min": 8.3,
        "geometry_L_over_B_max": 8.9,
        "geometry_Cb_min": 0.55,
        "geometry_Cb_max": 0.68,
    }
    if config["steps"] <= 0 or config["warm"] < 0 or config["log_every"] <= 0:
        raise ValueError("steps/log_every must be positive and warm must be non-negative")
    if config["L"] <= 0.0 or config["re"] <= 0.0 or config["u_in"] <= 0.0 or config["eps"] <= 0.0:
        raise ValueError("L, re, u_in, and eps must be positive")
    if config["repeats"] <= 0:
        raise ValueError("repeats must be positive")

    result: dict[str, Any] = {
        "schema": SCHEMA,
        "utc_start": _utc_now(),
        "config": config,
        "solver_module": SOLVER_MODULE,
        "solver_source_sha256": _sha256(REPO / "src/tensorlbm/suboff_fast_cpu.py"),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "python": sys.version.split()[0],
        "repeats": [],
    }
    if args.batch_json:
        batch_path = Path(args.batch_json)
        result["batch"] = json.loads(batch_path.read_text(encoding="utf-8"))
    _write_json(out_dir / "config.json", result)

    with tempfile.TemporaryDirectory(prefix="weights-", dir=str(out_dir)) as tmp:
        soft_path, hard_path, geometry = build_weights(config["L"], config["eps"], Path(tmp))
        result["geometry"] = geometry
        _write_json(out_dir / "config.json", result)
        for repeat in range(1, config["repeats"] + 1):
            config["repeat"] = repeat
            rep: dict[str, Any] = {"repeat": repeat, "arms": []}
            for arm, weight_path in (("soft", soft_path), ("hard", hard_path)):
                print(f"RUN {arm} repeat={repeat}", flush=True)
                rec = run_arm(arm, weight_path, out_dir, config, int(args.timeout))
                rep["arms"].append(rec)
                _write_json(out_dir / f"{arm}-r{repeat}_sres.json", rec)
                print(
                    f"ARM_DONE {arm} repeat={repeat} rc={rec['returncode']} "
                    f"wall_s={rec['wall_external_s']:.3f}",
                    flush=True,
                )
            result["repeats"].append(rep)
            _write_json(out_dir / "result.json", result)

    result["utc_end"] = _utc_now()
    result["verdict"] = _gate_result(result["config"], result["geometry"], result["repeats"])
    _write_json(out_dir / "result.json", result)
    _write_json(out_dir / "verdict.json", result["verdict"])
    print("VERDICT " + json.dumps(result["verdict"], sort_keys=True), flush=True)
    return 0 if result["verdict"]["verdict"] == "PASS" else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="output directory for raw evidence and JSON")
    p.add_argument("--L", type=float, default=60.0)
    p.add_argument("--re", type=float, default=1000.0)
    p.add_argument("--u-in", type=float, default=0.06)
    p.add_argument("--eps", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--warm", type=int, default=4000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--P", type=int, default=16)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--pin", choices=["numa", "none"], default="numa")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--timeout", type=int, default=5400, help="per-arm timeout in seconds")
    p.add_argument("--max-tail-cv", type=float, default=0.05)
    p.add_argument("--ratio-min", type=float, default=1.80)
    p.add_argument("--ratio-max", type=float, default=2.08)
    p.add_argument("--max-repeat-ratio-spread", type=float, default=0.10)
    p.add_argument("--batch-json", default="", help="optional generic node-batch record")
    return p


def main(argv: list[str] | None = None) -> int:
    return run_compare(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
