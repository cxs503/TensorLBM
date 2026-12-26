#!/usr/bin/env python3
"""Figures for LBM-SPHERE-DRAG-SN-SWEEP (report-grade, zero hand-copy).

Fig 1: Cd vs Re — Schiller-Naumann reference curve vs measured points
       (wet-node MEM primary, pressure+friction cross-check).
Fig 2: force-history convergence for each Re arm (last 20% window shaded).

Usage:
    python3 benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/make_figures.py \
        --runs runs/sn_sweep_re10.json runs/sn_sweep_re50.json \
              runs/sn_sweep_re100.json runs/sn_sweep_re200.json \
              runs/sn_sweep_re400.json \
        --outdir benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/figures
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RE_ORDER = [10, 50, 100, 200, 400]


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    data = {}
    for path in args.runs:
        with open(path) as fh:
            d = json.load(fh)
        data[int(d["meta"]["re"])] = d

    # ---- Fig 1: Cd vs Re ----
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
    res = [10**x for x in [1.0 + 0.02 * i for i in range(50)]]
    ax.plot(res, [cd_ref(r) for r in res], "k-", lw=1.6, label="Schiller-Naumann (1933) Eq.(1)")
    wet, pf = [], []
    for re in RE_ORDER:
        if re not in data:
            continue
        m = data[re]["meta"]
        if m.get("cd_wet_node_window") is not None:
            wet.append((re, m["cd_wet_node_window"]))
        if m.get("cd_pressure_friction_window") is not None:
            pf.append((re, m["cd_pressure_friction_window"]))
    if wet:
        ax.plot(
            [p[0] for p in wet],
            [p[1] for p in wet],
            "o",
            ms=8,
            color="tab:red",
            label="LBM wet-node MEM (primary)",
        )
    if pf:
        ax.plot(
            [p[0] for p in pf],
            [p[1] for p in pf],
            "s",
            ms=7,
            color="tab:blue",
            ls="none",
            label="LBM pressure+friction (cross)",
        )
    for re, v in wet:
        ax.annotate(
            f"{v:.3f}",
            (re, v),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color="tab:red",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reynolds number Re = U D / nu")
    ax.set_ylabel("Drag coefficient Cd")
    ax.set_title(
        "Sphere drag vs Schiller-Naumann, Re 10-400\n"
        "D3Q19 BGK, D=40, 80$^3$ domain, 16000 steps, last-20% window"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "fig1_cd_vs_re.png"))
    plt.close(fig)

    # ---- Fig 2: force histories ----
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.5), dpi=150, sharex=False)
    for ax, re in zip(axes.ravel(), RE_ORDER + [None]):
        if re is None or re not in data:
            ax.axis("off")
            continue
        d = data[re]
        m = d["meta"]
        hist = d["history"]
        steps = [e["step"] for e in hist]
        wet = [e.get("cd_mem", float("nan")) for e in hist]
        pf = [e.get("cd_total", float("nan")) for e in hist]
        ax.plot(steps, wet, lw=0.8, color="tab:red", label="wet-node MEM")
        ax.plot(steps, pf, lw=0.8, color="tab:blue", label="pressure+friction")
        ax.axhline(cd_ref(re), color="k", ls="--", lw=1.0, label=f"S-N ref {cd_ref(re):.4f}")
        n = len(steps)
        n_win = max(1, int(n * 0.20))
        ax.axvspan(steps[-n_win], steps[-1], color="gray", alpha=0.15, label="last-20% window")
        ax.set_title(
            f"Re={re}  (err_wet={m.get('err_wet_node_pct'):+.2f}%, "
            f"err_pf={m.get('err_pressure_friction_pct'):+.2f}%, "
            f"diverged={m['diverged']})"
            if m.get("err_wet_node_pct") is not None
            else f"Re={re}  (diverged={m['diverged']})",
            fontsize=9,
        )
        ax.set_xlabel("step")
        ax.set_ylabel("Cd")
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Force-history convergence per Re arm (sample interval 10 steps)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(args.outdir, "fig2_force_histories.png"))
    plt.close(fig)

    print(f"figures written to {args.outdir}")


if __name__ == "__main__":
    main()
