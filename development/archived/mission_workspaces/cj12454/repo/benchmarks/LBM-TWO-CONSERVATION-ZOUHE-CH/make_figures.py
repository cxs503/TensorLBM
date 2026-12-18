#!/usr/bin/env python3
"""Generate figures for LBM-TWO-CONSERVATION-ZOUHE-CH report (all numbers from JSON)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("runs")
FIGDIR = Path("benchmarks/LBM-TWO-CONSERVATION-ZOUHE-CH/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)


def load(mode: str) -> dict:
    with open(OUT / f"two_conservation_zouhe_ch_{mode}.json") as f:
        return json.load(f)


def fig_profiles():
    """Mid-plane profile: impose mode vs single-layer and two-layer references."""
    imp = load("impose")
    prof = imp["profile_mid"]
    ref1 = imp["ref_single_layer"]
    ref2 = imp["ref_two_layer"]

    y = list(range(1, len(prof) + 1))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(y, ref1, "k-", lw=2, label="single-layer Poiseuille (verified ref)")
    ax.plot(y, ref2, "g--", lw=1.5, label="two-layer Poiseuille (spec ref, nu 1/6 vs 5/6)")
    ax.plot(y, prof, "r.-", ms=4, lw=1, label="impose mode, step 6000 (mid plane)")
    ax.set_xlabel("y (lattice row)")
    ax.set_ylabel("u_x")
    ax.set_title("LBM-TWO-CONSERVATION-ZOUHE-CH: mid-plane profile vs references")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_profile.png", dpi=140)
    plt.close(fig)


def fig_evolution():
    """Time evolution of profile error and psi for the impose mode."""
    imp = load("impose")
    hist = imp["history"]
    steps = [h["step"] for h in hist]
    l2 = [h["profile_l2_rel"] for h in hist]
    psimax = [h["psi_max"] for h in hist]
    uxmax = [h["ux_max"] for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.semilogy(steps, l2, "b.-", ms=4)
    ax1.axhline(0.05, color="r", ls="--", lw=1, label="5 % gate")
    ax1.set_xlabel("step")
    ax1.set_ylabel("profile L2 rel error")
    ax1.set_title("impose: profile error vs 5 % gate")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, which="both")

    ax2.plot(steps, psimax, "r.-", ms=4, label="max psi")
    ax2.axhline(1.0, color="k", ls="--", lw=1, label="|psi| = 1 bound")
    ax2.set_xlabel("step")
    ax2.set_ylabel("value")
    ax2.set_title("impose: order-parameter bound violation")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_evolution.png", dpi=140)
    plt.close(fig)


def fig_blowup():
    """Blow-up comparison: corrected vs classic (from history up to blow-up)."""
    cor = load("corrected")
    cla = load("classic")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for d, name, c in ((cor, "corrected", "#2b7bba"), (cla, "classic", "#c0392b")):
        hist = d["history"]
        if hist:
            steps = [h["step"] for h in hist]
            l2 = [h["profile_l2_rel"] for h in hist]
            ax.semilogy(
                steps, l2, "-.", ms=5, color=c, label=f"{name} (blow-up step {d['blowup_step']})"
            )
    ax.set_xlabel("step")
    ax.set_ylabel("profile L2 rel error")
    ax.set_title("corrected / classic: no recorded history before blow-up (psi non-finite)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_blowup.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig_profiles()
    fig_evolution()
    fig_blowup()
    print("figures written to", FIGDIR)
