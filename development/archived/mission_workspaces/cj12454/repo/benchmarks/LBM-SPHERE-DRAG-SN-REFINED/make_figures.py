#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-REFINED — report figures (zero hand-copy).

Reads the per-arm result JSONs (written by run.py) and the pre-registered
Schiller-Naumann reference family, and emits:

  * fig_cd_history.png   — Cd vs step for each arm (window-mean + reference line)
  * fig_cd_ladder.png    — Cd vs Re ladder vs Schiller-Naumann correlation
  * fig_field_slice.png  — mid-plane |u|/U0 slice around the sphere (if a
                            --save-field .pt is supplied)

Every number on the axes is read from the JSONs / the closed-form reference;
no hand-copied constants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def cd_ref(re: float) -> float:
    """Schiller-Naumann (1933) closed form — the pre-registered reference family."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ins", nargs="+", required=True, help="per-arm result JSONs")
    ap.add_argument("--outdir", default="figures", help="output directory")
    ap.add_argument("--field", default=None, help="optional --save-field .pt (final rho/u)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    arms = {}
    for p in args.ins:
        with open(p) as fh:
            data = json.load(fh)
        for name, arm in data.get("arms", {}).items():
            arms[name] = arm

    # ---- fig 1: Cd vs step (convergence history) ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("Re10", "Re50", "Re100"):
        if name not in arms:
            continue
        meta = arms[name]["meta"]
        hist = arms[name]["history"]
        steps = [e["step"] for e in hist]
        cd = [e["cd"] for e in hist]
        re = meta["re_eff"]
        ax.plot(steps, cd, label=f"{name} (Re={re:.0f})", lw=1.5)
        ax.axhline(cd_ref(re), color="k", ls="--", lw=1, alpha=0.6)
        ax.text(
            steps[-1],
            cd_ref(re),
            f"  S-N {cd_ref(re):.3f}",
            va="bottom",
            ha="left",
            fontsize=8,
            color="k",
        )
    ax.set_xlabel("lattice step")
    ax.set_ylabel("$C_D$ (wet-node MEM)")
    ax.set_title("LBM-SPHERE-DRAG-SN-REFINED — $C_D$ convergence vs Schiller-Naumann")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "fig_cd_history.png", dpi=150)
    plt.close(fig)

    # ---- fig 2: Cd vs Re ladder ----
    fig, ax = plt.subplots(figsize=(7, 5))
    re_axis = np.logspace(np.log10(5), np.log10(200), 200)
    ax.plot(re_axis, [cd_ref(r) for r in re_axis], "k-", lw=1.5, label="Schiller-Naumann")
    for name in ("Re10", "Re50", "Re100"):
        if name not in arms:
            continue
        meta = arms[name]["meta"]
        re = meta["re_eff"]
        cd = meta["cd_window"]
        ax.plot(re, cd, "o", ms=8, label=f"{name}: $C_D$={cd:.3f}")
        ax.annotate(
            f"{meta['err_pct']:+.1f}%",
            (re, cd),
            textcoords="offset points",
            xytext=(8, -10),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Re")
    ax.set_ylabel("$C_D$")
    ax.set_title("LBM-SPHERE-DRAG-SN-REFINED — $C_D$ ladder vs Schiller-Naumann")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(outdir / "fig_cd_ladder.png", dpi=150)
    plt.close(fig)

    # ---- fig 3: mid-plane |u|/U0 slice (optional) ----
    if args.field:
        import torch

        fld = torch.load(args.field, map_location="cpu")
        rho = fld["rho"].numpy()
        ux = fld["ux"].numpy()
        uy = fld["uy"].numpy()
        uz = fld["uz"].numpy()
        solid = fld["solid"].numpy()
        u_lb = fld["u_lb"]
        # mid z-plane
        nz, ny, nx = rho.shape
        zc = nz // 2
        umag = np.sqrt(ux[zc] ** 2 + uy[zc] ** 2 + uz[zc] ** 2) / u_lb
        umag = np.where(solid[zc] > 0, np.nan, umag)
        fig, ax = plt.subplots(figsize=(9, 4))
        im = ax.imshow(umag.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1.6)
        cb = fig.colorbar(im, ax=ax, label="$|\\mathbf{u}|/U_0$")
        ax.set_xlabel("x (lattice)")
        ax.set_ylabel("y (lattice)")
        ax.set_title(f"mid-plane |u|/U0 — Re={fld['Re']}, U0={u_lb}")
        fig.tight_layout()
        fig.savefig(outdir / "fig_field_slice.png", dpi=150)
        plt.close(fig)

    print(f"figures written to {outdir}")


if __name__ == "__main__":
    main()
