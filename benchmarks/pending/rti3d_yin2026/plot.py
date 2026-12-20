"""Plot sampled diagnostic history. Never treat post-failure flow as RTI."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

CASES = {
    "gravity": ("At=.5, Re=100, gravity", "#183b7a", "-"),
    "zero_gravity": ("At=.5, Re=100, g=0", "#d25b36", "--"),
    "rest_fine_zero_g": ("At=.5, g=0, 32²×112, corrected rest", "#8a4ca7", ":"),
    "at01_re100": ("At=.1, Re=100, gravity", "#329c8a", "-"),
    "at01_re5000": ("At=.1, Re=5000, gravity", "#329c8a", "--"),
    "uncoupled_unequal": ("At=.5, G=0, g=0", "#c88b00", "-."),
    "uncoupled_equal": ("At=0, G=0, g=0", "#707c8a", "-."),
}


def plot(root, output):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    for name, (label, color, style) in CASES.items():
        with (root / name / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
        n = [int(r["step"]) for r in rows]
        ax[0].plot(n, [float(r["ma_max"]) for r in rows], style, color=color, label=label)
        ax[1].plot(n, [float(r["apparent_atwood"]) for r in rows], style, color=color)
    ax[0].axhline(0.1, color="#b03232", linewidth=1.1, label="pilot Ma limit = 0.1")
    ax[0].set_ylabel("Sampled maximum local Mach number")
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].axhline(0, color="#9ba6b1", linewidth=1)
    ax[1].set_ylabel("Top/bottom bulk-density contrast (apparent At)")
    for a in ax:
        a.set_xlabel("LBM steps (not matched physical times across grids)")
        a.grid(alpha=0.23)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "TensorLBM D3Q19 MRT–DSM–SC: pressure/interface startup diagnostic (NOT verified RTI)"
    )
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.root, a.output)
