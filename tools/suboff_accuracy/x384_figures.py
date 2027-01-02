#!/usr/bin/env python3
"""X384: report figures from the combined two-arm result JSON (not repo evidence;
figures are embedded in the progress report only).

Usage:
    python tools/suboff_accuracy/x384_figures.py --combined work/x384_combined.json \
        --armA work/x384_armA.json --armB work/x384_armB.json --outdir /tmp/x384_figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--combined", required=True)
    ap.add_argument("--armA", required=True)
    ap.add_argument("--armB", required=True)
    ap.add_argument("--outdir", default="/tmp/x384_figs")
    args = ap.parse_args()

    comb = json.load(open(args.combined, encoding="utf-8"))
    a = json.load(open(args.armA, encoding="utf-8"))
    b = json.load(open(args.armB, encoding="utf-8"))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    _ftt = a["ftt_steps"]
    warm = a["warmup_steps"]
    n = len(a["ct_series"])
    steps = list(range(n))

    # Fig 1: C_T time series, both arms
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(0, warm, color="0.9", label="warmup (2 FTT)")
    ax.plot(
        steps,
        a["ct_series"],
        color="tab:blue",
        lw=0.8,
        alpha=0.9,
        label=f"arm A uniform  C_T={comb['armA']['C_T']:.6f}",
    )
    ax.plot(
        steps,
        b["ct_series"],
        color="tab:red",
        lw=0.8,
        alpha=0.9,
        label=f"arm B 1/7-BL   C_T={comb['armB']['C_T']:.6f}",
    )
    ax.set_xlabel("step")
    ax.set_ylabel("C_T (analytic-S basis)")
    ax.set_title("X384 inlet profile sensitivity, L=40/Re=1000, 10 FTT")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "x384_ct_timeseries.png", dpi=130)
    plt.close(fig)

    # Fig 2: profiles + delta bar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    import sys  # noqa: E402

    import torch  # noqa: E402

    from tensorlbm.d3q19 import macroscopic3d  # noqa: E402

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import x384_inlet_profile_L40 as m  # noqa: E402

    nz, ny = a["grid"][2], a["grid"][1]
    plane = m.build_profile_plane(nz, ny, m.DELTA_FRAC * a["L"])
    _, vx, _, _ = macroscopic3d(plane)
    y = torch.arange(ny)
    ax1.plot(y, m.U_IN * torch.ones_like(y), color="tab:blue", lw=2, label="arm A uniform")
    ax1.plot(y, vx[nz // 2, :], color="tab:red", lw=2, label="arm B 1/7-BL (mid-z)")
    ax1.set_xlabel("y (cells)")
    ax1.set_ylabel("u_x / u_in")
    ax1.set_title("inlet profile (bulk-matched)")
    ax1.legend(fontsize=9)
    d = comb["delta_C_T_pct"]
    bars = ax2.bar(["|ΔC_T|", "gate"], [abs(d), m.GATE_PCT], color=["tab:red", "0.5"])
    ax2.set_ylabel("% of C_T_A")
    ax2.set_title(f"ΔC_T = {d:+.3f}%  (gate {m.GATE_PCT}%)")
    for bar in bars:
        ax2.annotate(
            f"{bar.get_height():.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(out / "x384_profile_delta.png", dpi=130)
    plt.close(fig)
    print(
        json.dumps(
            {"figs": [str(out / "x384_ct_timeseries.png"), str(out / "x384_profile_delta.png")]}
        )
    )


if __name__ == "__main__":
    main()
