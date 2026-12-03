#!/usr/bin/env python3
"""Generate report figures for LBM-DHC-RA1E5-PR071-NUMEAN benchmark.

Reads benchmarks/LBM-DHC-RA1E5-PR071-NUMEAN/out/dhc_ra1e5_N{64,128}.json
(+ .npz field dumps) and produces:
  fig1_temperature_field.png   — T field + velocity vectors (N=64)
  fig2_nu_convergence.png      — Nu vs steps (N=64 & N=128) + DVD ref line
  fig3_ref_vs_got.png          — Nu/u_max/v_max ref vs got bar chart with err%
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "benchmarks" / "LBM-DHC-RA1E5-PR071-NUMEAN" / "out"

REF = {"nu": 4.519, "u_max": 34.72, "v_max": 68.60}


def load_case(n: int) -> dict:
    p = OUT / f"dhc_ra1e5_N{n}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def fig1_temperature_field(case64: dict, out: Path) -> None:
    """T field + velocity vectors (N=64)."""
    npz = np.load(OUT / "dhc_ra1e5_N64.npz")
    T = npz["T"]
    ux = npz["ux"]
    uy = npz["uy"]
    H = float(npz["H"])
    alpha = float(npz["alpha"])
    nx = int(npz["nx"])

    us = np.sqrt(ux**2 + uy**2) * H / alpha

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im = axes[0].imshow(T.T, origin="lower", cmap="hot", extent=[0, 1, 0, 1])
    axes[0].set_title(f"Temperature field T (N={nx}, Ra=1e5, Pr=0.71)")
    axes[0].set_xlabel("x/H"); axes[0].set_ylabel("y/H")
    fig.colorbar(im, ax=axes[0], label="T")

    stride = max(1, nx // 16)
    y, x = np.mgrid[0:nx:stride, 0:nx:stride]
    axes[1].quiver(
        x / H, y / H,
        ux[y, x] * H / alpha, uy[y, x] * H / alpha,
        us[y, x], cmap="viridis", scale=60,
    )
    axes[1].set_title(f"Velocity field (u·H/α, N={nx})")
    axes[1].set_xlabel("x/H"); axes[1].set_ylabel("y/H")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig] {out}")


def fig2_nu_convergence(case64: dict, case128: dict, out: Path) -> None:
    """Nu vs steps for both grids + DVD reference line."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for case, label in ((case64, "N=64"), (case128, "N=128")):
        hist = case["history"]
        steps = [h["step"] for h in hist]
        nu = [h["nu"] for h in hist]
        ax.plot(steps, nu, label=label, lw=1.5)
        ax.axhline(case["obs"]["nu"], ls="--", lw=0.8, alpha=0.5,
                   label=f"{label} final Nu={case['obs']['nu']:.4f}")
    ax.axhline(REF["nu"], color="k", ls=":", lw=2, label=f"DVD 1983 ref Nu={REF['nu']}")
    ax.set_xlabel("lattice steps")
    ax.set_ylabel("Nu_mean")
    ax.set_title("Nu_mean convergence (Ra=1e5, Pr=0.71)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig] {out}")


def fig3_ref_vs_got(case64: dict, case128: dict, out: Path) -> None:
    """Nu/u_max/v_max ref vs got bar chart with error %."""
    quantities = ["nu", "u_max", "v_max"]
    refs = [REF["nu"], REF["u_max"], REF["v_max"]]
    got64 = [case64["obs"]["nu"], case64["obs"]["u_max_nd"], case64["obs"]["v_max_nd"]]
    got128 = [case128["obs"]["nu"], case128["obs"]["u_max_nd"], case128["obs"]["v_max_nd"]]

    x = np.arange(len(quantities))
    w = 0.28
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, refs, w, label="DVD 1983 ref", color="k", alpha=0.7)
    ax.bar(x, got64, w, label="N=64 (got)", color="tab:blue", alpha=0.8)
    ax.bar(x + w, got128, w, label="N=128 (got)", color="tab:orange", alpha=0.8)
    for i, (r, g) in enumerate(zip(refs, got64)):
        ax.text(x[i] - w, r * 1.02, f"{r:.3f}", ha="center", fontsize=8)
        ax.text(x[i], g * 1.02, f"{g:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + w, got128[i] * 1.02, f"{got128[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Nu_mean", "u_max (u·H/α)", "v_max (u·H/α)"])
    ax.set_ylabel("value")
    ax.set_title("de Vahl Davis 1983 Ra=1e5 benchmark — ref vs got")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig] {out}")


def main() -> None:
    out_dir = REPO_ROOT / "benchmarks" / "LBM-DHC-RA1E5-PR071-NUMEAN" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    case64 = load_case(64)
    case128 = load_case(128)
    fig1_temperature_field(case64, out_dir / "fig1_temperature_field.png")
    fig2_nu_convergence(case64, case128, out_dir / "fig2_nu_convergence.png")
    fig3_ref_vs_got(case64, case128, out_dir / "fig3_ref_vs_got.png")
    print("[fig] all done")


if __name__ == "__main__":
    main()
