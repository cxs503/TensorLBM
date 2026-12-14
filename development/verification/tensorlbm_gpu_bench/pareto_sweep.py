#!/usr/bin/env python3
"""Accuracy-efficiency Pareto frontier sweep for the TensorLBM T2 GPU core path.

Pre-declared design (stated before any number was measured)
------------------------------------------------------------
Case A — channel Poiseuille (reference: analytic parabola u(y)=a/(2 nu) y(H-y)):
    resolution  ny in {18, 34, 66}          (H = ny-2 = 16/32/64)
    precision   FP64FP64 / FP32FP32 / FP32FP16 (lossy tier, allow_lossy_store=True)
    tau=0.8, init="parabolic", backend="eager", steady_tol=1e-6 (early stop)
Case B — Taylor-Green 2D-in-3D (reference: exact KE decay u0^2/4 exp(-4 nu k^2 t)):
    nx in {32, 64} x tau in {0.6, 0.9}, precision=FP32FP32, 600 steps

Every point records BOTH axes of the trade-off:
    accuracy  = u_max_rel_err (channel) / max KE rel_err (TG), percent
    efficiency= mlups (throughput) AND elapsed_s (total wall-clock cost)

The Pareto frontier is the set of non-dominated points (minimize error AND
minimize cost).  Nothing is hand-typed: this script writes pareto.json and the
figures, and make_evidence_pack.py injects the numbers into the markdown.

Repro::

    OMP_NUM_THREADS=1 TL_THREADS=1 python development/verification/tensorlbm_gpu_bench/pareto_sweep.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from tensorlbm.gpu_core_path import (  # noqa: E402
    GPUCorePathConfig,
    run_channel_case,
    run_taylor_green_case,
)

OUT = REPO_ROOT / "outputs/tensorlbm-gpu-bench"
FIG = OUT / "figs"
ARCHIVED_POINTS = REPO_ROOT / "benchmarks/t2_gpu_core_path/evidence/m32092/pareto_points.jsonl"

# fixed step budget for all channel cases (steady_tol early-stops when reached)
CHANNEL_STEPS = 1500


def sweep_channel(nys=(18, 34, 66), precs=("FP64FP64", "FP32FP32", "FP32FP16")) -> list[dict]:
    rows = []
    for ny in nys:
        for prec in precs:
            lossy = prec == "FP32FP16"
            cfg = GPUCorePathConfig(
                ny=ny,
                tau=0.8,
                steps=CHANNEL_STEPS,
                init="parabolic",
                precision=prec,
                backend="eager",
                allow_lossy_store=lossy,
                label=f"ch_ny{ny}_{prec}",
            )
            t0 = time.perf_counter()
            row = run_channel_case(
                cfg, check_every=100, steady_tol=0.0
            )  # fixed budget, no early stop
            wall = time.perf_counter() - t0
            cells = cfg.nx * cfg.ny * cfg.nz
            rows.append(
                {
                    "case": "channel",
                    "ny": ny,
                    "H": ny - 2,
                    "precision": prec,
                    "lossy_store": lossy,
                    "tau": 0.8,
                    "cells": cells,
                    "steps": row["steps"],
                    "steady_at_step": row["steady_at_step"],
                    "u_max_err_pct": 100.0 * row["u_max_rel_err"],
                    "profile_l2_pct": 100.0 * row["profile_rel_l2"],
                    "mass_drift": row["mass_drift"],
                    "mlups": row["mlups"],
                    "elapsed_s": row["elapsed_s"],
                    "wall_s": wall,
                    "cell_steps": cells * row["steps"],
                    "u_max_ref": row["u_max_ref"],
                    "u_max_got": row["u_max_got"],
                    "y": row["y"],
                    "u_got": row["u_got"],
                    "u_ref": row["u_ref"],
                }
            )
            print(
                f"channel ny={ny} {prec}: err {rows[-1]['u_max_err_pct']:.3f}% "
                f"mlups {rows[-1]['mlups']:.3f} wall {wall:.1f}s "
                f"steps {row['steps']} steady@{row['steady_at_step']}",
                flush=True,
            )
    return rows


def sweep_taylor_green() -> list[dict]:
    rows = []
    for nx in (32, 64):
        for tau in (0.6, 0.9):
            cfg = GPUCorePathConfig(
                nx=nx,
                ny=nx,
                nz=8,
                tau=tau,
                init="taylor_green",
                tg_u0=0.02,
                steps=600,
                precision="FP32FP32",
                backend="eager",
                label=f"tg_nx{nx}_tau{tau}",
            )
            t0 = time.perf_counter()
            row = run_taylor_green_case(cfg, samples=4)
            wall = time.perf_counter() - t0
            cells = cfg.nx * cfg.ny * cfg.nz
            rows.append(
                {
                    "case": "taylor_green",
                    "nx": nx,
                    "tau": tau,
                    "nu": cfg.nu,
                    "precision": "FP32FP32",
                    "cells": cells,
                    "steps": row["steps"],
                    "ke0_err_pct": 100.0 * row["ke0_rel_err"],
                    "max_ke_err_pct": 100.0 * row["max_rel_err"],
                    "mlups": row["mlups"],
                    "elapsed_s": row["elapsed_s"],
                    "wall_s": wall,
                    "cell_steps": cells * row["steps"],
                    "samples": row["samples"],
                }
            )
            print(
                f"tg nx={nx} tau={tau}: max KE err {rows[-1]['max_ke_err_pct']:.3f}% "
                f"mlups {rows[-1]['mlups']:.3f} wall {wall:.1f}s",
                flush=True,
            )
    return rows


def pareto(points: list[dict], err_key: str, cost_key: str) -> list[int]:
    """Indices of non-dominated points (minimize error and cost)."""
    n = len(points)
    front = []
    for i in range(n):
        ei, ci = points[i][err_key], points[i][cost_key]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            ej, cj = points[j][err_key], points[j][cost_key]
            if ej <= ei and cj <= ci and (ej < ei or cj < ci):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def figures(channel: list[dict], tg: list[dict], front_ch: list[int]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []

    # 1) Pareto frontier: error vs wall-clock cost (channel)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for i, r in enumerate(channel):
        on = i in front_ch
        ax.scatter(
            r["u_max_err_pct"],
            r["wall_s"],
            s=90 if on else 40,
            color="tab:red" if on else "0.6",
            edgecolor="k",
            zorder=3 if on else 2,
            label="Pareto-optimal" if on and i == front_ch[0] else None,
        )
        ax.annotate(
            f"ny{r['ny']}/{r['precision'][:2]}",
            (r["u_max_err_pct"], r["wall_s"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=6.5,
        )
    # connect the frontier in cost order
    f = [channel[i] for i in sorted(front_ch, key=lambda i: channel[i]["wall_s"])]
    if len(f) > 1:
        ax.plot(
            [p["u_max_err_pct"] for p in f],
            [p["wall_s"] for p in f],
            "r-",
            lw=1.2,
            alpha=0.6,
            zorder=1,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("u_max error vs analytic (%)")
    ax.set_ylabel("wall-clock cost (s)")
    ax.set_title("TensorLBM core path: accuracy-efficiency Pareto frontier (channel)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="upper right")
    p = FIG / "pareto_frontier.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(str(p.relative_to(REPO_ROOT)))

    # 2) channel profiles: got vs analytic, three resolutions (FP32 arm)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for r in channel:
        if r["precision"] == "FP32FP32":
            ax.plot(r["u_ref"], r["y"], "k--", lw=1.0, label=f"analytic (ny={r['ny']})")
            ax.plot(r["u_got"], r["y"], "o", ms=3, label=f"core path (ny={r['ny']})")
    ax.set_xlabel("u_x (lattice)")
    ax.set_ylabel("y (lattice)")
    ax.set_title("Poiseuille channel: core path vs analytic (FP32)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    p = FIG / "channel_profiles.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(str(p.relative_to(REPO_ROOT)))

    # 3) Taylor-Green decay vs exact
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for r in tg:
        steps = [s["step"] for s in r["samples"]]
        ax.semilogy(
            steps,
            [s["ke_ref"] for s in r["samples"]],
            "k--",
            lw=1.0,
            label=f"exact (nx={r['nx']}, tau={r['tau']})",
        )
        ax.semilogy(
            steps,
            [s["ke_got"] for s in r["samples"]],
            "o-",
            ms=3,
            label=f"core path (nx={r['nx']}, tau={r['tau']})",
        )
    ax.set_xlabel("step")
    ax.set_ylabel("mean kinetic energy")
    ax.set_title("Taylor-Green decay vs exact solution (FP32)")
    ax.legend(fontsize=6.5)
    ax.grid(alpha=0.3, which="both")
    p = FIG / "taylor_green_decay.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(str(p.relative_to(REPO_ROOT)))

    # 4) precision tiers: error + MLUPS at ny=34
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.4))
    tiers = [r for r in channel if r["ny"] == 34]
    names = [r["precision"] for r in tiers]
    a1.bar(names, [r["u_max_err_pct"] for r in tiers], color="tab:blue", alpha=0.8)
    a1.axhline(3.0, color="r", ls=":", lw=1.0)
    a1.set_ylabel("u_max error (%)")
    a1.set_title("accuracy by precision tier (ny=34)")
    a1.tick_params(axis="x", labelsize=7)
    a1.grid(alpha=0.3, axis="y")
    a2.bar(names, [r["mlups"] for r in tiers], color="tab:green", alpha=0.8)
    a2.set_ylabel("MLUPS")
    a2.set_title("throughput by precision tier (ny=34)")
    a2.tick_params(axis="x", labelsize=7)
    a2.grid(alpha=0.3, axis="y")
    fig.suptitle("Precision-tier trade-off (red line = 3% acceptance)", fontsize=9)
    p = FIG / "precision_tiers.png"
    fig.tight_layout()
    fig.savefig(p, dpi=100)
    plt.close(fig)
    made.append(str(p.relative_to(REPO_ROOT)))
    return made


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["channel", "tg", "merge"], default="channel")
    ap.add_argument("--ny", default="", help="comma list, e.g. 18 or 66")
    ap.add_argument("--prec", default="", help="comma list, e.g. FP64FP64,FP32FP32")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if args.case == "merge":
        points = OUT / "pareto_points.jsonl"
        source = points if points.is_file() else ARCHIVED_POINTS
        pts = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        ch = [r for r in pts if r["case"] == "channel"]
        tg = [r for r in pts if r["case"] == "taylor_green"]
    elif args.case == "channel":
        nys = tuple(int(v) for v in args.ny.split(",") if v) or (18, 34, 66)
        precs = tuple(v for v in args.prec.split(",") if v) or ("FP64FP64", "FP32FP32", "FP32FP16")
        ch = sweep_channel(nys=nys, precs=precs)
        tg = []
        with (OUT / "pareto_points.jsonl").open("a") as f:
            for r in ch:
                f.write(json.dumps(r) + "\n")
    else:
        ch = []
        tg = sweep_taylor_green()
        with (OUT / "pareto_points.jsonl").open("a") as f:
            for r in tg:
                f.write(json.dumps(r) + "\n")

    if args.case != "merge":
        print(
            f"chunk done: {len(ch) + len(tg)} points, {time.perf_counter() - t_start:.1f}s",
            flush=True,
        )
        return 0

    # ---- merge: frontier + figures + payload ----
    front_ch = pareto(ch, "u_max_err_pct", "wall_s") if ch else []
    for r in ch:
        r["inv_mlups"] = 1.0 / r["mlups"] if r["mlups"] else float("inf")
    front_mlups = pareto(ch, "u_max_err_pct", "inv_mlups") if ch else []

    payload = {
        "generated_by": "development/verification/tensorlbm_gpu_bench/pareto_sweep.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "design": {
            "case_a": "channel Poiseuille, analytic parabola reference, tau=0.8, "
            "init=parabolic, eager, fixed 1500-step budget (no early stop)",
            "case_b": "Taylor-Green 2D-in-3D, exact KE decay reference, FP32FP32, eager, 600 steps",
            "axes": "accuracy = u_max_rel_err / max KE rel_err (percent); "
            "efficiency = MLUPS and wall-clock cost (s)",
            "frontier_rule": "non-dominated under (minimize error, minimize cost)",
        },
        "channel": ch,
        "taylor_green": tg,
        "pareto_frontier_channel_wall": front_ch,
        "pareto_frontier_channel_mlups": front_mlups,
        "environment": {
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "threads": torch.get_num_threads(),
            "platform": sys.platform,
            "wall_clock_s": time.perf_counter() - t_start,
        },
    }
    FIG.mkdir(exist_ok=True)
    payload["figures"] = figures(ch, tg, front_ch)
    out = OUT / "pareto.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO_ROOT)}", flush=True)
    print(
        "frontier (wall):", [f"ny{ch[i]['ny']}/{ch[i]['precision']}" for i in front_ch], flush=True
    )
    print(
        "frontier (mlups):",
        [f"ny{ch[i]['ny']}/{ch[i]['precision']}" for i in front_mlups],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("TL_THREADS", "1")
    raise SystemExit(main())
