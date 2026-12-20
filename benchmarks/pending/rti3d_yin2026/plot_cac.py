"""Plot actual coarse CAC comparator fields and sampled histories."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    for ax, k in zip(axes[0], (0, 300, 600), strict=True):
        data = np.load(a.evidence / "linear5000dsm" / f"slice_{k:08d}.npz")["fields"][0]
        im = ax.imshow(
            data,
            origin="lower",
            vmin=0,
            vmax=1,
            cmap="coolwarm",
            extent=(0, 1, 0, 3.5),
            aspect="equal",
        )
        ax.set(title=f"Step {k}, t*={k * 0.04 / 16:.2f}", xlabel="x/W", ylabel="z/W")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="Heavy phase fraction")
    for case, label in (
        ("linear100", "Re100"),
        ("linear5000dsm", "Re5000 DSM"),
        ("linear500g0", "g=0 Re500"),
    ):
        h = np.genfromtxt(a.evidence / case / "history.csv", delimiter=",", names=True)
        axes[1, 0].plot(h["t_star"], h["mode_amplitude"], marker=".", label=label)
        axes[1, 1].plot(h["t_star"], h["ma_max"], marker=".", label=label)
    axes[1, 0].set(xlabel="t*", ylabel="Mode amplitude (lattice cells)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].set(xlabel="t*", ylabel="Sampled max Mach")
    radii = [6, 8, 10]
    errors = []
    for r in radii:
        h = np.genfromtxt(a.evidence / f"drop{r}" / "history.csv", delimiter=",", names=True)
        errors.append(100 * h["sigma_relative_error"][-1])
    axes[1, 2].bar([str(r) for r in radii], errors)
    axes[1, 2].axhline(0, color="black", linewidth=0.6)
    axes[1, 2].set(xlabel="Droplet radius (cells)", ylabel="Terminal Laplace sigma error (%)")
    fig.suptitle("TensorLBM CAC/HCH CPU pilot — coarse NL=8, NOT Yin SC replication")
    fig.savefig(a.output, dpi=135)


if __name__ == "__main__":
    main()
