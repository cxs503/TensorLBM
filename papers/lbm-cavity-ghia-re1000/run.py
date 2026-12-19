#!/usr/bin/env python3
"""Reproduce and independently score the Re=1000 Ghia cavity grid study.

The numerical solve is delegated to the already validated TensorLBM benchmark
runner.  This script adds raw-array preservation, an independent NumPy
recomputation, predeclared acceptance checks, and frozen publication figures.
No scored number is copied from a prior report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

CASE_PATH = HERE / "case.json"
DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"
FINAL_JSON = DATA_DIR / "t2_grid_convergence.json"
BENCHMARK_RUNNER = REPO / "benchmarks/LBM-CAVITY-RE1000-GHIA/run.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_case() -> dict:
    return json.loads(CASE_PATH.read_text(encoding="utf-8"))


def load_benchmark_runner():
    spec = importlib.util.spec_from_file_location("t2_cavity_benchmark_runner", BENCHMARK_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark runner: {BENCHMARK_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def run_grid(args: argparse.Namespace) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    runner = load_benchmark_runner()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = runner.run_case(
        nx=args.nx,
        ny=args.ny,
        re=args.re,
        u_lid=args.u_lid,
        steps=args.steps,
        device=torch.device(args.device),
        out_dir=out,
        max_steps=args.max_steps,
        resid_tol=args.resid_tol,
        check_interval=args.check_interval,
    )
    provenance = {
        "nx": args.nx,
        "ny": args.ny,
        "source_commit": args.source_commit or source_commit(),
        "runner_path": str(Path(__file__).resolve().relative_to(REPO)),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "benchmark_runner_path": str(BENCHMARK_RUNNER.relative_to(REPO)),
        "benchmark_runner_sha256": sha256_file(BENCHMARK_RUNNER),
        "solver_files": {
            rel: sha256_file(REPO / rel)
            for rel in (
                "src/tensorlbm/d2q9.py",
                "src/tensorlbm/solver.py",
                "src/tensorlbm/lid_driven_cavity.py",
            )
        },
        "raw_profiles_sha256": sha256_file(out / "profiles.npz"),
        "command": " ".join(sys.argv),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "actual_steps": result["actual_steps"],
                      "last_resid": result["last_resid"], "converged": result["converged"]}))


def _finite_float(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite metric")
    return value


def independent_metrics(raw: dict, ref: dict) -> dict:
    """Recompute every scored quantity from raw centre-line arrays only."""
    y = np.asarray(raw["y"], dtype=np.float64)
    x = np.asarray(raw["x"], dtype=np.float64)
    u = np.asarray(raw["u_cl"], dtype=np.float64)
    v = np.asarray(raw["v_cl"], dtype=np.float64)
    if not (y.ndim == x.ndim == u.ndim == v.ndim == 1):
        raise ValueError("centre-line arrays must be one-dimensional")
    if len(y) != len(u) or len(x) != len(v):
        raise ValueError("centre-line coordinate/velocity length mismatch")
    if len(y) < 2 or len(x) < 2 or np.any(np.diff(y) <= 0) or np.any(np.diff(x) <= 0):
        raise ValueError("centre-line coordinates must be strictly increasing")
    if not all(np.isfinite(a).all() for a in (y, x, u, v)):
        raise ValueError("non-finite raw centre-line array")

    ref_y = np.asarray(ref["u_y"], dtype=np.float64)
    ref_x = np.asarray(ref["v_x"], dtype=np.float64)
    ref_u = np.asarray(ref["u_centreline"], dtype=np.float64)
    ref_v = np.asarray(ref["v_centreline"], dtype=np.float64)
    u_gi = np.interp(ref_y, y, u)
    v_gi = np.interp(ref_x, x, v)
    du = u_gi - ref_u
    dv = v_gi - ref_v
    u_mid = float(np.interp(0.5, y, u))
    v_mid = float(np.interp(0.5, x, v))
    u_mid_abs = abs(u_mid - float(ref["u_mid"]))
    v_mid_abs = abs(v_mid - float(ref["v_mid"]))
    u_rmse = float(np.sqrt(np.mean(du**2)))
    v_rmse = float(np.sqrt(np.mean(dv**2)))
    max_u = float(np.max(np.abs(du)))
    max_v = float(np.max(np.abs(dv)))
    metrics = {
        "u_mid": _finite_float(u_mid),
        "u_mid_reference": float(ref["u_mid"]),
        "u_mid_abs_error": _finite_float(u_mid_abs),
        "u_mid_rel_error_pct": _finite_float(100.0 * u_mid_abs / abs(float(ref["u_mid"]))),
        "v_mid": _finite_float(v_mid),
        "v_mid_reference": float(ref["v_mid"]),
        "v_mid_abs_error": _finite_float(v_mid_abs),
        "v_mid_rel_error_pct": _finite_float(100.0 * v_mid_abs / abs(float(ref["v_mid"]))),
        "u_rmse": _finite_float(u_rmse),
        "u_rmse_pct_of_Ulid": _finite_float(100.0 * u_rmse),
        "v_rmse": _finite_float(v_rmse),
        "v_rmse_pct_of_Ulid": _finite_float(100.0 * v_rmse),
        "max_abs_dev_u": _finite_float(max_u),
        "max_abs_dev_u_pct_of_Ulid": _finite_float(100.0 * max_u),
        "max_abs_dev_v": _finite_float(max_v),
        "max_abs_dev_v_pct_of_Ulid": _finite_float(100.0 * max_v),
        "max_abs_dev_overall": _finite_float(max(max_u, max_v)),
        "max_abs_dev_overall_pct_of_Ulid": _finite_float(100.0 * max(max_u, max_v)),
        "u_at_ghia": u_gi.tolist(),
        "v_at_ghia": v_gi.tolist(),
        "u_abs_error_at_ghia": np.abs(du).tolist(),
        "v_abs_error_at_ghia": np.abs(dv).tolist(),
    }
    metrics["lt_3pct"] = {
        "u_mid_relative_error": metrics["u_mid_rel_error_pct"] < 3.0,
        "v_mid_relative_error": metrics["v_mid_rel_error_pct"] < 3.0,
        "u_rmse_of_Ulid": metrics["u_rmse_pct_of_Ulid"] < 3.0,
        "v_rmse_of_Ulid": metrics["v_rmse_pct_of_Ulid"] < 3.0,
        "max_abs_dev_u_of_Ulid": metrics["max_abs_dev_u_pct_of_Ulid"] < 3.0,
        "max_abs_dev_v_of_Ulid": metrics["max_abs_dev_v_pct_of_Ulid"] < 3.0,
        "max_abs_dev_overall_of_Ulid": metrics["max_abs_dev_overall_pct_of_Ulid"] < 3.0,
    }
    return metrics


def _jsonable_array(a: np.ndarray) -> list:
    return np.asarray(a).tolist()


def make_figures(grid_records: list[dict], raw_by_nx: dict[int, dict]) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                         "figure.dpi": 160, "savefig.dpi": 180})
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    figures: list[dict] = []

    # Frozen raw profiles.
    for component, coord, ref_coord, ref_val, xlabel, ylabel, name in (
        ("u", "y", "u_y", "u_centreline", "y", "u / U_lid", "centreline_u.png"),
        ("v", "x", "v_x", "v_centreline", "x", "v / U_lid", "centreline_v.png"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for rec, color in zip(grid_records, colors):
            nx = rec["nx"]
            raw = raw_by_nx[nx]
            ax.plot(raw[coord], raw[f"{component}_cl"], color=color, lw=1.25,
                    label=f"{nx}² raw")
        ref = grid_records[0]["case_reference"]
        ax.plot(ref[ref_coord], ref[ref_val], "ko", ms=4, label="Ghia et al. 1982 Table II")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Re=1000 {component}-centreline: three-grid independent audit")
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        path = FIG_DIR / name
        fig.savefig(path)
        plt.close(fig)
        figures.append({"name": name, "path": str(path.relative_to(REPO)),
                        "caption": f"{component}-centreline profiles from raw arrays on 65², 129² and 257² with Ghia et al. (1982) Table II stations."})

    # Field maps with a shared scale.
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)
    for ax, rec, color in zip(axes, grid_records, colors):
        nx = rec["nx"]
        raw = raw_by_nx[nx]
        speed = np.hypot(raw["ux"], raw["uy"])
        im = ax.imshow(speed, origin="lower", extent=[raw["x"][0], raw["x"][-1],
                                                       raw["y"][0], raw["y"][-1]],
                       vmin=0.0, vmax=1.0, cmap="viridis", aspect="equal")
        ax.set_title(f"{nx}², u-RMSE={rec['metrics']['u_rmse_pct_of_Ulid']:.3f}%")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(im, ax=axes, shrink=0.85, label="|u| / U_lid")
    path = FIG_DIR / "velocity_magnitude_grids.png"
    fig.savefig(path)
    plt.close(fig)
    figures.append({"name": path.name, "path": str(path.relative_to(REPO)),
                    "caption": "Frozen normalised velocity-magnitude fields on the three grids using one colour scale."})

    # Error refinement.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    nx = np.array([r["nx"] for r in grid_records])
    ax.semilogy(nx, [r["metrics"]["u_rmse_pct_of_Ulid"] for r in grid_records],
                "o-", label="u-RMSE / U_lid")
    ax.semilogy(nx, [r["metrics"]["max_abs_dev_overall_pct_of_Ulid"] for r in grid_records],
                "s-", label="max |deviation| / U_lid")
    ax.axhline(3.0, color="0.4", ls="--", lw=1, label="3% report line")
    ax.axhline(5.0, color="0.2", ls=":", lw=1, label="5% acceptance line")
    ax.set_xlabel("grid points per side")
    ax.set_ylabel("error [%]")
    ax.set_title("Grid-refinement errors recomputed from raw centre-lines")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "error_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    figures.append({"name": path.name, "path": str(path.relative_to(REPO)),
                    "caption": "Independent u-RMSE and maximum centreline deviation versus grid resolution."})

    # Finest-grid streamlines.
    raw = raw_by_nx[max(raw_by_nx)]
    speed = np.hypot(raw["ux"], raw["uy"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    strm = ax.streamplot(raw["x"], raw["y"], raw["ux"], raw["uy"], density=1.25,
                         color=speed, cmap="viridis", linewidth=0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Re=1000 cavity, {len(raw['x'])}² frozen streamlines")
    fig.colorbar(strm.lines, ax=ax, shrink=0.85, label="|u| / U_lid")
    fig.tight_layout()
    path = FIG_DIR / "streamlines_finest.png"
    fig.savefig(path)
    plt.close(fig)
    figures.append({"name": path.name, "path": str(path.relative_to(REPO)),
                    "caption": "Streamlines coloured by speed for the frozen 257² velocity field."})
    return figures


def analyze(args: argparse.Namespace) -> dict:
    case = load_case()
    ref = case["reference"]
    thresholds = case["thresholds"]
    runs_dir = Path(args.runs_dir)
    records: list[dict] = []
    raw_by_nx: dict[int, dict] = {}
    raw_hashes: dict[str, str] = {}
    for cfg in case["grids"]:
        nx = int(cfg["nx"])
        run_dir = runs_dir / f"nx{nx}"
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
        with np.load(run_dir / "profiles.npz") as npz:
            raw = {key: npz[key] for key in ("y", "x", "u_cl", "v_cl", "ux", "uy", "rho")}
        raw_by_nx[nx] = raw
        metrics = independent_metrics(raw, ref)
        finite = bool(np.isfinite(result.get("last_resid", np.nan)) and not result.get("diverged", True))
        steady = bool(result.get("converged", False) and finite
                      and float(result["last_resid"]) < float(thresholds["steady_residual"]))
        checks = {
            "finite": finite,
            "steady_residual_lt_1e_4": steady,
            "u_rmse_lt_5pct": metrics["u_rmse"] < float(thresholds["u_rmse_fraction_of_Ulid"]),
            "max_abs_dev_lt_5pct": metrics["max_abs_dev_overall"] < float(thresholds["max_abs_deviation_fraction_of_Ulid"]),
        }
        recompute_diff = {
            "u_mid": abs(metrics["u_mid"] - float(result["u_mid"])),
            "v_mid": abs(metrics["v_mid"] - float(result["v_mid"])),
            "u_rmse": abs(metrics["u_rmse"] - float(result["rmse_u"])),
            "v_rmse": abs(metrics["v_rmse"] - float(result["rmse_v"])),
            "max_abs_dev_pct": abs(metrics["max_abs_dev_overall_pct_of_Ulid"] - float(result["max_abs_dev_pct"])),
        }
        rec = {
            "nx": nx,
            "ny": int(result["ny"]),
            "re": float(result["re"]),
            "u_lid_lattice": float(result["u_lid"]),
            "tau": float(result["tau"]),
            "requested_steps": int(result["requested_steps"]),
            "actual_steps": int(result["actual_steps"]),
            "max_steps": int(result["max_steps"]),
            "elapsed_s": float(result["elapsed_s"]),
            "last_resid": result["last_resid"],
            "converged": bool(result["converged"]),
            "diverged": bool(result["diverged"]),
            "checks": checks,
            "metrics": metrics,
            "raw_centreline": {
                "y": _jsonable_array(raw["y"]),
                "x": _jsonable_array(raw["x"]),
                "u_cl": _jsonable_array(raw["u_cl"]),
                "v_cl": _jsonable_array(raw["v_cl"]),
            },
            "independent_recompute_diff_vs_runner": recompute_diff,
            "independent_recompute_match": bool(max(recompute_diff.values()) < 1e-6),
            "provenance": provenance,
            "case_reference": ref,
        }
        records.append(rec)
        raw_hashes[f"nx{nx}/profiles.npz"] = sha256_file(run_dir / "profiles.npz")

    monotonic: dict[str, bool] = {}
    monotonic_values: dict[str, list[float]] = {}
    for key in thresholds["grid_monotonic_metrics"]:
        pct_key = key + "_pct_of_Ulid" if key != "max_abs_dev_overall" else key + "_pct_of_Ulid"
        vals = [float(rec["metrics"][pct_key]) for rec in records]
        monotonic_values[key] = vals
        monotonic[key] = bool(all(b <= a for a, b in zip(vals, vals[1:])))
    grid_pass = all(monotonic.values())
    midpoint_values = {
        "u_mid_rel_error_pct": [float(r["metrics"]["u_mid_rel_error_pct"]) for r in records],
        "v_mid_rel_error_pct": [float(r["metrics"]["v_mid_rel_error_pct"]) for r in records],
    }
    midpoint_monotonic = {
        key: bool(all(b <= a for a, b in zip(vals, vals[1:])))
        for key, vals in midpoint_values.items()
    }
    all_grid_checks = {
        "all_finite": all(r["checks"]["finite"] for r in records),
        "all_steady_residual_lt_1e_4": all(r["checks"]["steady_residual_lt_1e_4"] for r in records),
        "all_u_rmse_lt_5pct": all(r["checks"]["u_rmse_lt_5pct"] for r in records),
        "all_max_abs_dev_lt_5pct": all(r["checks"]["max_abs_dev_lt_5pct"] for r in records),
        "grid_refinement_monotonic": grid_pass,
        "independent_recompute_match": all(r["independent_recompute_match"] for r in records),
    }
    failed = [name for name, ok in all_grid_checks.items() if not ok]
    verdict = "PASS" if not failed else "FAIL"
    figures = make_figures(records, raw_by_nx)

    # Long-form frozen profile table.
    csv_path = DATA_DIR / "centreline_profiles.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["nx", "index", "y", "x", "u_over_Ulid", "v_over_Ulid"])
        for rec in records:
            raw = raw_by_nx[rec["nx"]]
            for i in range(len(raw["y"])):
                writer.writerow([rec["nx"], i, float(raw["y"][i]), float(raw["x"][i]),
                                 float(raw["u_cl"][i]), float(raw["v_cl"][i])])

    runner_path = Path(__file__).resolve()
    final = {
        "schema_version": "t2-grid-convergence/v1",
        "mission_id": 33497,
        "case": case,
        "reference_sha256": sha256_file(CASE_PATH),
        "runner": {
            "path": str(runner_path.relative_to(REPO)),
            "sha256": sha256_file(runner_path),
            "executed_runner_sha256": sorted({r["provenance"]["runner_sha256"] for r in records}),
            "solver_source_commit": records[0]["provenance"].get("source_commit"),
        },
        "grids": records,
        "grid_convergence": {
            "definition": "non-increasing error with 65² -> 129² -> 257² for u-RMSE, v-RMSE, max-u, max-v and overall max deviation",
            "values_pct": monotonic_values,
            "monotonic": monotonic,
            "passed": grid_pass,
            "midpoint_values_pct": midpoint_values,
            "midpoint_relative_error_monotonic": midpoint_monotonic,
            "midpoint_note": "Midpoint relative errors are reported per quantity but are not part of the predeclared profile-error monotonic gate; v-midpoint is non-monotonic on these three grids.",
        },
        "acceptance": {
            "checks": all_grid_checks,
            "failed_checks": failed,
            "verdict": verdict,
            "lt_3pct_answers": {
                str(rec["nx"]): rec["metrics"]["lt_3pct"] for rec in records
            },
            "lt_3pct_is_report_only": True,
        },
        "artifacts": {
            "raw_profiles_sha256": raw_hashes,
            "centreline_profiles_csv": str(csv_path.relative_to(REPO)),
            "figures": [
                {"name": f["name"], "path": f["path"], "sha256": sha256_file(REPO / f["path"]),
                 "caption": f["caption"]}
                for f in figures
            ],
        },
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_JSON.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    (HERE / "run.py.sha256").write_text(
        f"{sha256_file(runner_path)}  {runner_path.relative_to(REPO)}\n", encoding="utf-8"
    )
    sums = [runner_path, CASE_PATH, FINAL_JSON, csv_path] + [REPO / f["path"] for f in figures]
    (HERE / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(REPO)}\n" for p in sums), encoding="utf-8"
    )
    print(json.dumps({"final_json": str(FINAL_JSON), "verdict": verdict,
                      "failed_checks": failed, "grid_convergence": monotonic}, indent=2))
    return final


def selftest() -> None:
    case = load_case()
    ref = case["reference"]
    raw = {"y": np.asarray(ref["u_y"])[::-1], "x": np.asarray(ref["v_x"]),
           "u_cl": np.asarray(ref["u_centreline"])[::-1], "v_cl": np.asarray(ref["v_centreline"])}
    metrics = independent_metrics(raw, ref)
    assert metrics["u_rmse"] == 0.0 and metrics["v_rmse"] == 0.0
    assert metrics["max_abs_dev_overall"] == 0.0
    raw_shift = dict(raw)
    raw_shift["u_cl"] = raw["u_cl"] + 0.01
    shifted = independent_metrics(raw_shift, ref)
    assert abs(shifted["u_rmse"] - 0.01) < 1e-15
    assert abs(shifted["max_abs_dev_u"] - 0.01) < 1e-15
    print("selftest PASS: exact-reference and known-shift independent recomputation")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run-grid", help="run one grid with the validated TensorLBM benchmark")
    p_run.add_argument("--nx", type=int, required=True)
    p_run.add_argument("--ny", type=int, required=True)
    p_run.add_argument("--re", type=float, default=1000.0)
    p_run.add_argument("--u-lid", type=float, default=None)
    p_run.add_argument("--steps", type=int, required=True)
    p_run.add_argument("--max-steps", type=int, required=True)
    p_run.add_argument("--resid-tol", type=float, default=1e-4)
    p_run.add_argument("--check-interval", type=int, default=5000)
    p_run.add_argument("--device", default="cpu")
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--source-commit", default=None)
    p_run.set_defaults(func=run_grid)
    p_an = sub.add_parser("analyze", help="independently recompute metrics and freeze artifacts")
    p_an.add_argument("--runs-dir", default=str(REPO / "runs/m33497"))
    p_an.set_defaults(func=analyze)
    sub.add_parser("selftest", help="test the independent metric implementation").set_defaults(func=lambda args: selftest())
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
