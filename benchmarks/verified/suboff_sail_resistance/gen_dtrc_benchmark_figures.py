#!/usr/bin/env python3
"""gen_dtrc_benchmark_figures — W55 report figures (all numbers from raw records).

Figures
-------
1. dtrc_ladder.png      : Cd_total per tier vs the DTRC anchor (log-x on L),
                          with the 3% band around the anchor.
2. dtrc_force_series.png: C_T time series per tier (last 40% of samples),
                          anchor line; shows the transient state of truncated runs.
3. dtrc_velocity_slice.png: |u| field slice (mid-length plane) from the final
                          checkpoint of the finest tier (or the last available).

Usage:
    python3 gen_dtrc_benchmark_figures.py \
        --tier-record artifacts/gci_v4_L96.json \
        --tier-record artifacts/gci_v4_L112.json \
        --tier-record artifacts/gci_v4_L128.json \
        [--ckpt artifacts/gci_v4_resume/L128/ckpt.pt] \
        --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_HERE))

from gci_v4_run import anchor_numbers  # noqa: E402

TIERS = [96, 112, 128]
COLORS = {96: "#1f77b4", 112: "#ff7f0e", 128: "#2ca02c"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier-record", action="append", required=True)
    ap.add_argument("--ckpt", default=None, help="final checkpoint .pt for the field slice")
    ap.add_argument("--out-dir", default=str(_HERE / "figures_dtrc"))
    args = ap.parse_args()

    a = anchor_numbers()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tiers = {}
    for path in args.tier_record:
        p = Path(path)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        rec = json.loads(p.read_text())
        tiers[int(rec["tier"])] = rec

    # ---- figure 1: ladder vs anchor
    fig, ax = plt.subplots(figsize=(7, 5))
    Ls = [L for L in TIERS if L in tiers]
    cts = [tiers[L]["result"]["ct"] for L in Ls]
    errs = [tiers[L]["result"]["ct_err_vs_anchor_pct"] for L in Ls]
    ax.axhline(a["CT"], color="k", ls="--", lw=1.5,
               label=f"DTRC anchor C_T = {a['CT']:.5f} (Table 14, 5.92 kn, 87.40 N)")
    ax.axhspan(a["CT"] * 0.97, a["CT"] * 1.03, color="g", alpha=0.15, label="3% band")
    ax.plot(Ls, cts, "o-", color="#333333", lw=1.5, label="TensorLBM Cd_total (window mean)")
    for L, ct, e in zip(Ls, cts, errs):
        ax.annotate(f"{ct:.5f}\n({e:+.2f}%)", (L, ct), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=9, color=COLORS[L])
        ax.plot([L], [ct], "o", color=COLORS[L], ms=9, mfc="none", mew=2)
    ax.set_xscale("log")
    ax.set_xticks(TIERS)
    ax.set_xticklabels([f"L{L}" for L in TIERS])
    ax.set_xlabel("resolution L (cells per hull length)")
    ax.set_ylabel("Cd_total (C_T, bare-hull analytic wetted area)")
    ax.set_title("SUBOFF bare hull (AFF-1) at DTRC anchor Re = 1.1647e7\n"
                 "three-tier resolution ladder vs DTRC measured resistance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "dtrc_ladder.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: force time series
    fig, ax = plt.subplots(figsize=(8, 5))
    for L in Ls:
        series = tiers[L]["provenance"]["raw_series"]
        n = len(series)
        k = max(1, int(n * 0.6))
        seg = series[k:]
        steps = [s["step"] for s in seg]
        cts_s = [s["ct"] for s in seg]
        ax.plot(steps, cts_s, color=COLORS[L], lw=0.8, alpha=0.9,
                label=f"L{L} (n_samples={n}, steps_executed={tiers[L]['setup']['steps']})")
    ax.axhline(a["CT"], color="k", ls="--", lw=1.5, label="DTRC anchor C_T")
    ax.set_xlabel("step")
    ax.set_ylabel("C_T")
    ax.set_title("C_T time series (last 40% of samples) vs DTRC anchor")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "dtrc_force_series.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: velocity field slice from the final checkpoint
    if args.ckpt:
        import torch

        ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        f = ck["f"]  # (19, nx, ny, nz)
        # D3Q19 velocity directions (x, y, z)
        dirs = [
            (0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1), (1, 1, 0), (1, -1, 0), (-1, 1, 0),
            (-1, -1, 0), (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
            (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
        ]
        rho = f.sum(dim=0)
        u = torch.zeros_like(rho)
        v = torch.zeros_like(rho)
        w = torch.zeros_like(rho)
        for i, (dx, dy, dz) in enumerate(dirs):
            u += dx * f[i]
            v += dy * f[i]
            w += dz * f[i]
        speed = torch.sqrt(u**2 + v**2 + w**2)
        nx, ny, nz = rho.shape
        # mid-length, mid-beam plane (y = ny//2), streamwise x vs vertical z
        sl = speed[:, ny // 2, :].numpy()
        fig, ax = plt.subplots(figsize=(9, 4.5))
        im = ax.pcolormesh(sl, shading="auto", cmap="viridis")
        ax.set_xlabel("x (cells)")
        ax.set_ylabel("z (cells)")
        ax.set_title(f"|u| field, plane y=ny/2 (checkpoint step {int(ck['step_count'])})")
        fig.colorbar(im, ax=ax, label="|u| (lattice units)")
        fig.tight_layout()
        fig.savefig(out_dir / "dtrc_velocity_slice.png", dpi=150)
        plt.close(fig)
        print(f"field slice from {args.ckpt} (step {int(ck['step_count'])})")
    else:
        print("no --ckpt given; velocity slice skipped")

    print(f"figures written to {out_dir}")


if __name__ == "__main__":
    main()
