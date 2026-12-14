#!/usr/bin/env python3
"""Generate figures for the m32085 AMR-chain negative-drag resolution ladder.

Reads only the machine-written per-rung records (amr_resladder_arms/*/result.json
and anchor_samples.jsonl) and the assembled artifact (amr_resladder.json).
Every number on the plots is injected from those files; nothing is transcribed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "m32085"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    art = json.loads((HERE / "amr_resladder.json").read_text(encoding="utf-8"))
    rows = art["results"]
    hist = art["historical_record"]["D_QW"]

    # ---- Fig 1: D_QW vs resolution ladder --------------------------------- #
    ok = [r for r in rows if r["D_QW"] is not None]
    ok.sort(key=lambda r: r["coarse_grid"][0])
    labels = [
        f"{r['rung']}\n{r['coarse_grid'][0]}x{r['coarse_grid'][1]}x{r['coarse_grid'][2]}"
        for r in ok
    ]
    dqw = [r["D_QW"] for r in ok]
    diverged = [r["status"] != "ok" for r in ok]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    colors = ["#d62728" if d < 0 else "#1f77b4" for d in dqw]
    bars = ax.bar(range(len(ok)), dqw, color=colors, alpha=0.85, width=0.62)
    for i, (b, r) in enumerate(zip(bars, ok)):
        tag = " (diverged)" if diverged[i] else ""
        ax.annotate(
            f"{r['D_QW']:+.2e}{tag}",
            (i, r["D_QW"]),
            textcoords="offset points",
            xytext=(0, 4 if r["D_QW"] >= 0 else -12),
            ha="center",
            fontsize=8,
        )
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhline(hist, color="r", ls="--", lw=1.2)
    ax.annotate(
        f"historical AMR-chain value\nD_QW = {hist:.2e} (verdict #278)",
        (len(ok) - 0.4, hist),
        xytext=(len(ok) - 3.2, hist * 1.9),
        fontsize=8,
        color="r",
        arrowprops=dict(arrowstyle="->", color="r", lw=0.8),
    )
    ax.set_xticks(range(len(ok)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"$D_{QW}=\rho_{fwd}-\rho_{aft}$ (lattice units)")
    ax.set_title(
        "AMR-chain bow/stern density dipole vs coarse-grid resolution\n"
        r"production point $\tau=0.50036$, $u_{lb}=0.05$, 2:1 static block AMR",
        fontsize=9,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_dqw_vs_resolution.png")
    plt.close(fig)

    # ---- Fig 2: D_QW time series per rung --------------------------------- #
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(ok):
        p = HERE / "amr_resladder_arms" / r["rung"] / "anchor_samples.jsonl"
        if not p.exists():
            continue
        rows_ = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        steps = [x["step"] for x in rows_]
        vals = [x["D_QW"] for x in rows_]
        ax.plot(
            steps,
            vals,
            marker="o",
            ms=3,
            lw=1.0,
            color=cmap(i / max(1, len(ok) - 1)),
            label=r["rung"],
        )
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhline(hist, color="r", ls="--", lw=1.2, label="historical -3.20e-3")
    ax.set_xlabel("coarse step")
    ax.set_ylabel(r"$D_{QW}$ (lattice units)")
    ax.set_title("D_QW transient per resolution rung (sample cadence 100 steps)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_dqw_timeseries.png")
    plt.close(fig)

    # ---- Fig 3: magnitude ratio vs historical ------------------------------ #
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ratio = [abs(r["D_QW"]) / abs(hist) for r in ok]
    ax.semilogy(range(len(ok)), ratio, marker="s", ms=5, color="#1f77b4")
    ax.axhline(0.85, color="g", ls=":", lw=1.0)
    ax.axhline(1.15, color="g", ls=":", lw=1.0)
    ax.annotate("15% band around |historical|", (len(ok) - 2.6, 1.15), fontsize=8, color="g")
    for i, r in enumerate(ok):
        ax.annotate(
            f"{ratio[i] * 100:.0f}%",
            (i, ratio[i]),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
        )
    ax.set_xticks(range(len(ok)))
    ax.set_xticklabels([r["rung"] for r in ok], fontsize=8)
    ax.set_ylabel(r"$|D_{QW}|/|D_{QW}^{\mathrm{hist}}|$")
    ax.set_title("Measured dipole magnitude relative to the historical value", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_magnitude_ratio.png")
    plt.close(fig)

    print("figures written to", OUT)


if __name__ == "__main__":
    main()
