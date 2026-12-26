#!/usr/bin/env python3
"""Generate comparison figures for LBM-ADDED-MASS-CA1-LOWFREQ.

Reads runs/added_mass_ca1_lowfreq.json and produces:
  fig1_ca_comparison.png — C_a by estimator (E1/E2) and diameter convention
      (D_halfway/D_area) vs the design inviscid ref (1.0) and the same-mask
      potential ref (0.9548 / 1.0649), with the 15% tolerance band.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
RESULT = REPO / "runs" / "added_mass_ca1_lowfreq.json"
OUT = Path(__file__).resolve().parent / "fig1_ca_comparison.png"


def main() -> int:
    d = json.loads(RESULT.read_text())
    ca = d["ca_extraction"]
    ref = d["reference"]

    labels = [
        "E2, D_halfway\n(primary)",
        "E2, D_area",
        "E1, D_halfway\n(cross-check)",
        "E1, D_area",
    ]
    vals = [
        ca["CA_E2_halfway"],
        ca["CA_E2_area"],
        ca["CA_E1_halfway"],
        ca["CA_E1_area"],
    ]
    colors = ["#d62728", "#ff9f43", "#2ca02c", "#9b59b6"]

    ref_design = 1.0
    ref_pot_hw = ref["potential_same_mask_halfway"]
    ref_pot_area = ref["potential_same_mask_area"]
    tol = 0.15

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors, edgecolor="k", linewidth=0.8, alpha=0.9)

    # 15% tolerance band around design ref
    ax.axhspan(
        ref_design * (1 - tol),
        ref_design * (1 + tol),
        color="gray",
        alpha=0.15,
        label="15% tolerance band (design ref 1.0)",
    )
    ax.axhline(
        ref_design,
        color="k",
        linestyle="--",
        linewidth=1.5,
        label=f"Design inviscid ref C_a=1.0 (Lamb art.92)",
    )
    ax.axhline(
        ref_pot_hw,
        color="b",
        linestyle=":",
        linewidth=1.5,
        label=f"Same-mask potential ref (D_halfway) = {ref_pot_hw:.4f}",
    )
    ax.axhline(
        ref_pot_area,
        color="g",
        linestyle=":",
        linewidth=1.5,
        label=f"Same-mask potential ref (D_area) = {ref_pot_area:.4f}",
    )

    for xi, v in zip(x, vals):
        err = (v - ref_design) / ref_design
        status = "PASS" if abs(err) <= tol else "FAIL"
        ax.text(
            xi,
            v + 0.02,
            f"{v:.4f}\n({err * 100:+.1f}%, {status})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(r"Added-mass coefficient $C_a$ (in-phase, Morison LS)")
    ax.set_title(
        r"Cylinder added-mass $C_a$ (256$\times$256, $\beta$=0.1, 20000 steps)"
        "\nLow-frequency, large-box limit vs inviscid $C_a$=1",
        fontsize=11,
    )
    ax.set_ylim(0, 1.35)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
