#!/usr/bin/env python3
"""Figures for LBM-SPHERE-DRAG-SN-RE25 (all numbers injected from the result JSONs)."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="runs/LBM-SPHERE-DRAG-SN-RE25/results.json")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--outdir", default=os.path.join(here, "figures"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    raw = json.load(open(args.results))
    meta, hist = raw["meta"], raw["history"]
    ref = meta["cd_ref"]
    tol = meta["tol_rel"]
    steps = [h["step"] for h in hist]
    cds = [h["cd"] for h in hist]
    conv = meta["D"] / meta["u_lb"]  # one convective time D/U in steps

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(steps, cds, lw=0.9, color="#1f77b4", label=f"Cd(t) via BFL ledger (D={meta['D']})")
    ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"Schiller-Naumann Cd={ref:.4f}")
    ax.axhspan(
        ref * (1 - tol),
        ref * (1 + tol),
        color="green",
        alpha=0.10,
        label=f"±{tol * 100:.0f}% tolerance band",
    )
    ax.axhline(
        meta["cd_window"],
        color="#d62728",
        ls=":",
        lw=1.4,
        label=f"window mean Cd={meta['cd_window']:.4f}",
    )
    ax.set_xlabel("step (lattice units)")
    ax.set_ylabel("Cd  =  Fx / (½ ρ U² π R²)")
    ax.set_ylim(0, min(max(cds) * 1.05, ref * 4.0) if max(cds) > 6 * ref else max(cds) * 1.05)
    ax2 = ax.secondary_xaxis("top", functions=(lambda s: s / conv, lambda c: c * conv))
    ax2.set_xlabel("convective time  t·U/D")
    ax.set_title(
        f"LBM-SPHERE-DRAG-SN-RE25 — Re={meta['re_eff']:.2f}, {meta['steps']} steps, "
        f"err={meta['err_pct']:+.2f}%"
    )
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(args.outdir, "curve_cd_convergence.png")
    fig.savefig(p1, dpi=140)
    plt.close(fig)

    # window detail: last 40% of the run
    cut = int(0.6 * len(hist))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(steps[cut:], cds[cut:], lw=0.9, color="#1f77b4", label="Cd(t) tail")
    ax.axhline(ref, color="k", ls="--", lw=1.2, label=f"S-N Cd={ref:.4f}")
    ax.axhspan(ref * (1 - tol), ref * (1 + tol), color="green", alpha=0.10)
    ax.axhline(
        meta["cd_window"],
        color="#d62728",
        ls=":",
        lw=1.3,
        label=f"window mean {meta['cd_window']:.4f} ({meta['err_pct']:+.2f}%)",
    )
    ax.set_xlabel("step (lattice units)")
    ax.set_ylabel("Cd")
    ax.set_title("Cd convergence tail (last 40% of samples)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(args.outdir, "curve_cd_tail.png")
    fig.savefig(p2, dpi=140)
    plt.close(fig)

    # optional sensitivity arms
    if args.extra:
        arms = [("verdict", meta)]
        for p in args.extra:
            d = json.load(open(p))
            arms.append((os.path.basename(p), d["meta"]))
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        names = [a[0] for a in arms]
        errs = [a[1]["err_pct"] for a in arms]
        cols = ["#d62728" if abs(e) > tol * 100 else "#2ca02c" for e in errs]
        ax.bar(names, errs, color=cols)
        ax.axhline(tol * 100, color="k", ls="--", lw=1.0)
        ax.axhline(-tol * 100, color="k", ls="--", lw=1.0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("rel. error vs S-N  [%]")
        ax.set_title(f"Sensitivity arms (dashed = ±{tol * 100:.0f}% tolerance)")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p3 = os.path.join(args.outdir, "bar_sensitivity_arms.png")
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        print("wrote", p3)
    print("wrote", p1, p2)


if __name__ == "__main__":
    main()
