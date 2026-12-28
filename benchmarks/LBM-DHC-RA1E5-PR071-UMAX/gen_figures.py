#!/usr/bin/env python3
"""Generate report figures for LBM-DHC-RA1E5-PR071-UMAX benchmark.

Reads benchmarks/LBM-DHC-RA1E5-PR071-UMAX/out/dhc_ra1e5_umax_N{64,128}.json
(+ .npz field dumps) and produces:
  fig1_temperature_field.png   — T field + velocity vectors (N=64)
  fig2_centerline_umax.png     — vertical-centre-line u(y) profiles (N=64, N=128)
                                 with DVD ref u_max=34.72 marker
  fig3_convergence.png         — (a) u_max vs grid + ref; (b) u_max & Nu time history
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE / "figures"

REF = {"u_max": 34.72, "nu": 4.519, "v_max": 68.60}


def load_case(n: int) -> dict:
    p = OUT / f"dhc_ra1e5_umax_N{n}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    case = json.loads(p.read_text())
    # field_path may point at the cluster node checkout; resolve locally
    local = OUT / Path(case["field_path"]).name
    if local.exists():
        case["field_path"] = str(local)
    return case


def centreline_u(case: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vertical-centre-line u(y) (diffusion-scaled) from the saved field dump."""
    npz = np.load(Path(case["field_path"]))
    ux = npz["ux"]
    H = float(npz["H"])
    alpha = float(npz["alpha"])
    nx = int(npz["nx"])
    xc = H / 2.0
    i0 = int(np.floor(xc))
    frac = xc - i0
    i1 = min(i0 + 1, nx - 1)
    u_line = (1.0 - frac) * ux[:, i0] + frac * ux[:, i1]
    y = np.arange(nx) / H
    return y, u_line * H / alpha


def fig1_temperature_field(case64: dict, out: Path) -> None:
    npz = np.load(Path(case64["field_path"]))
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
    axes[0].set_xlabel("x/H")
    axes[0].set_ylabel("y/H")
    fig.colorbar(im, ax=axes[0], label="T")

    stride = max(1, nx // 16)
    y, x = np.mgrid[0:nx:stride, 0:nx:stride]
    axes[1].quiver(
        x / H,
        y / H,
        ux[y, x] * H / alpha,
        uy[y, x] * H / alpha,
        us[y, x],
        cmap="viridis",
        scale=60,
    )
    axes[1].set_title("Velocity field (diffusion-scaled)")
    axes[1].set_xlabel("x/H")
    axes[1].set_ylabel("y/H")
    axes[1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig2_centerline(case64: dict, case128: dict, out: Path) -> None:
    y64, u64 = centreline_u(case64)
    y128, u128 = centreline_u(case128)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(u64, y64, "o-", ms=3, lw=1, label=f"N=64 (u_max={u64.max():.2f})")
    ax.plot(u128, y128, "s-", ms=3, lw=1, label=f"N=128 (u_max={u128.max():.2f})")
    ax.axvline(
        REF["u_max"], color="k", ls="--", lw=1.5, label=f"de Vahl Davis 1983: {REF['u_max']}"
    )
    ax.set_xlabel(r"$u_{max}$ profile, $u\,y$-line at $x/H=0.5$  ($uH/\alpha$)")
    ax.set_ylabel("y/H")
    ax.set_title("Vertical-centre-line horizontal velocity (Ra=1e5, Pr=0.71)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig3_convergence(case64: dict, case128: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (a) u_max vs grid
    axes[0].plot(
        [64, 128],
        [case64["obs"]["u_max_nd"], case128["obs"]["u_max_nd"]],
        "o-",
        lw=1.5,
        label="TensorLBM (this work)",
    )
    axes[0].axhline(
        REF["u_max"], color="k", ls="--", lw=1.5, label=f"de Vahl Davis 1983: {REF['u_max']}"
    )
    axes[0].axhspan(
        REF["u_max"] * 0.85, REF["u_max"] * 1.15, color="g", alpha=0.12, label="15% gate"
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("grid N (log)")
    axes[0].set_ylabel(r"$u_{max}$ ($uH/\alpha$)")
    axes[0].set_title("u_max convergence vs reference")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    # (b) time history
    for case, lab, c in ((case64, "N=64", "tab:blue"), (case128, "N=128", "tab:red")):
        steps = [h["step"] for h in case["history"]]
        umax = [h["u_max"] for h in case["history"]]
        nu = [h["nu"] for h in case["history"]]
        axes[1].plot(steps, umax, color=c, lw=1, label=f"{lab} u_max")
        axes[1].plot(steps, nu, color=c, ls=":", lw=1, label=f"{lab} Nu")
    axes[1].axhline(REF["u_max"], color="k", ls="--", lw=1)
    axes[1].axhline(REF["nu"], color="k", ls=":", lw=1)
    axes[1].set_xlabel("LBM step")
    axes[1].set_ylabel("value")
    axes[1].set_title("Time history (u_max solid, Nu dotted; ref dashed/dotted)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    case64 = load_case(64)
    case128 = load_case(128)
    fig1_temperature_field(case64, FIG / "fig1_temperature_field.png")
    fig2_centerline(case64, case128, FIG / "fig2_centerline_umax.png")
    fig3_convergence(case64, case128, FIG / "fig3_convergence.png")
    print(f"[figures] wrote 3 pngs to {FIG}")


if __name__ == "__main__":
    main()
