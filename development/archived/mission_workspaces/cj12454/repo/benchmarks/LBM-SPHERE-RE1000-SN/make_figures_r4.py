"""Generate figures for the R4 (mission 30608) D=24/16k-step run.

Produces:
  * cd_vs_step_r4.png  — Cd vs step (with reference line and 8% gate band)
  * convergence_r4.png — Cd window-mean vs window-start (convergence check)
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PATH = os.path.join(HERE, "evidence", "r4_D24_16k.json")
FIG_DIR = os.path.join(HERE, "figures")


def cd_ref(re: float) -> float:
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(RUN_PATH) as fh:
        result = json.load(fh)
    m = result["meta"]
    hist = result["history"]
    steps = [h["step"] for h in hist]
    cds = [h["cd"] for h in hist]
    cd_ref_val = cd_ref(m["re_eff"])
    lo = cd_ref_val * 0.92
    hi = cd_ref_val * 1.08

    # --- Figure 1: Cd vs step ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, cds, "b-", lw=0.8, label="Cd (instantaneous)")
    # Moving average (window = 5 samples)
    if len(cds) >= 5:
        ma = np.convolve(cds, np.ones(5) / 5, mode="valid")
        ax.plot(steps[2 : len(steps) - 2], ma, "r-", lw=1.5, label="Cd (5-pt MA)")
    ax.axhline(cd_ref_val, color="k", ls="--", lw=1.5, label=f"S-N ref = {cd_ref_val:.4f}")
    ax.axhspan(lo, hi, color="g", alpha=0.15, label="8% gate")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cd")
    ax.set_title(
        f"LBM-SPHERE-RE1000-SN R4: D={m['D']}, {m['steps']} steps, "
        f"Re={m['re_eff']:.0f}, tau={m['tau']}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "cd_vs_step_r4.png"), dpi=150)
    plt.close(fig)
    print("written", os.path.join(FIG_DIR, "cd_vs_step_r4.png"))

    # --- Figure 2: Convergence (window-mean vs window-start) ---
    fig, ax = plt.subplots(figsize=(10, 6))
    window_sizes = [10, 20, 50, 100, 200, 500]
    means = []
    starts = []
    for ws in window_sizes:
        if len(cds) >= ws:
            # Last ws samples
            w = cds[-ws:]
            means.append(np.mean(w))
            starts.append(steps[-ws])
    ax.plot(starts, means, "ko-", lw=1.5, label="Window mean (last N)")
    ax.axhline(cd_ref_val, color="k", ls="--", lw=1.5, label=f"S-N ref = {cd_ref_val:.4f}")
    ax.axhspan(lo, hi, color="g", alpha=0.15, label="8% gate")
    ax.set_xlabel("Window start step")
    ax.set_ylabel("Cd (window mean)")
    ax.set_title("Convergence: window-mean Cd vs window start")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "convergence_r4.png"), dpi=150)
    plt.close(fig)
    print("written", os.path.join(FIG_DIR, "convergence_r4.png"))


if __name__ == "__main__":
    main()
