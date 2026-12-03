#!/usr/bin/env python3
"""Figures for the Academy R1 report: computed vs Ghia(1982) centrelines."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GHIA_JSON = REPO / "benchmarks/verified/cavity/re5000/reference/ghia_re5000_reference.json"
VARIANTS = ["A_re100_W64", "A_re100_W128", "A_re400_W64"]


def load_ghia(re: int) -> dict:
    d = json.loads(GHIA_JSON.read_text())
    k = str(int(re))
    return {
        "y": np.asarray(d["coords"]["u_y"], float),
        "u": np.asarray(d["u_columns"][k], float),
        "x": np.asarray(d["coords"]["v_x"], float),
        "v": np.asarray(d["v_columns"][k], float),
    }


def main() -> None:
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    for re in (100, 400):
        g = load_ghia(re)
        vs = [v for v in VARIANTS if int(v.split("_")[1].replace("re", "")) == re]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
        for v in vs:
            run = json.loads((HERE / f"run-{v}.json").read_text())
            y = np.asarray(run["profile"]["y"]); u = np.asarray(run["profile"]["u"])
            x = np.asarray(run["profile"]["x"]); vv = np.asarray(run["profile"]["v"])
            diverged = bool(np.isnan(u).any())
            if not diverged:
                ax1.plot(u, y, "o-", ms=3, lw=1, label=f"TensorLBM {v} (W={run['n_nodes']-2})")
                ax2.plot(vv, x, "o-", ms=3, lw=1, label=f"TensorLBM {v} (W={run['n_nodes']-2})")
            else:
                ax1.text(0.5, 0.5, f"TensorLBM {v} diverged to NaN\n(max_steps={run['steps']})",
                         transform=ax1.transAxes, ha="center", color="red", fontsize=9)
                ax2.text(0.5, 0.5, f"TensorLBM {v} diverged to NaN\n(max_steps={run['steps']})",
                         transform=ax2.transAxes, ha="center", color="red", fontsize=9)
        ax1.plot(g["u"], g["y"], "k--", lw=2, label="Ghia 1982 Table I (65x65)")
        ax2.plot(g["v"], g["x"], "k--", lw=2, label="Ghia 1982 Table II (65x65)")
        ax1.set_xlabel("u / U_lid"); ax1.set_ylabel("y / L")
        ax1.set_title(f"Vertical centreline x/L=0.5, Re={re}")
        ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
        ax2.set_xlabel("v / U_lid"); ax2.set_ylabel("x / L")
        ax2.set_title(f"Horizontal centreline y/L=0.5, Re={re}")
        ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
        fig.suptitle("Lid-driven cavity, TensorLBM D2Q9 MRT vs Ghia, Ghia & Shin (1982)")
        fig.tight_layout()
        fig.savefig(figs / f"centreline_re{re}.png", dpi=140)
        plt.close(fig)
        print("wrote", figs / f"centreline_re{re}.png")


if __name__ == "__main__":
    main()
