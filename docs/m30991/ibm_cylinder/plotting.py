"""Report figures for the m30991 IBM cylinder-flow validation campaign.

All figures are generated with matplotlib (Agg backend) and saved as PNG.
Field coordinates are reported in diameters (D) relative to the cylinder
centre, matching the convention of the classical literature plots.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .validation import vorticity  # noqa: E402

__all__ = [
    "plot_vorticity",
    "plot_pressure",
    "plot_streamlines",
    "plot_timeseries",
    "plot_convergence",
    "plot_centerline",
]


def _axes_d(nx: int, ny: int, cx: float, cy: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(nx) - cx) / d
    y = (np.arange(ny) - cy) / d
    return x, y


def _body_circle(ax: plt.Axes, cx: float, cy: float, radius: float, d: float) -> None:
    th = np.linspace(0.0, 2.0 * np.pi, 256)
    ax.plot((cx + radius * np.cos(th) - cx) / d, (cy + radius * np.sin(th) - cy) / d,
            "k-", lw=1.2)


def _mask_body(field: np.ndarray, cx: float, cy: float, radius: float) -> np.ma.MaskedArray:
    ny, nx = field.shape
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny))
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (radius + 0.5) ** 2
    return np.ma.masked_where(field, mask)


def plot_vorticity(
    ux: np.ndarray,
    uy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    path: str | Path,
    *,
    title: str,
) -> Path:
    w = vorticity(ux, uy)
    x, y = _axes_d(ux.shape[1], ux.shape[0], cx, cy, 2.0 * radius)
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=110)
    vmax = float(np.abs(w).max()) * 0.9
    cs = ax.contourf(x, y, _mask_body(w, cx, cy, radius), levels=24,
                     cmap="coolwarm", vmin=-vmax, vmax=vmax, extend="both")
    fig.colorbar(cs, ax=ax, label="vorticity $\\omega$ (lattice units)")
    _body_circle(ax, cx, cy, radius, 2.0 * radius)
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    return p


def plot_pressure(
    p: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    path: str | Path,
    *,
    title: str,
) -> Path:
    x, y = _axes_d(p.shape[1], p.shape[0], cx, cy, 2.0 * radius)
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=110)
    pm = _mask_body(p, cx, cy, radius)
    vmax = float(np.abs(pm).max()) * 0.9
    cs = ax.contourf(x, y, pm, levels=24, cmap="viridis", vmin=-vmax, vmax=vmax,
                     extend="both")
    fig.colorbar(cs, ax=ax, label="pressure $p=(\\rho-1)/3$ (lattice units)")
    _body_circle(ax, cx, cy, radius, 2.0 * radius)
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    pth = Path(path)
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth)
    plt.close(fig)
    return pth


def plot_streamlines(
    ux: np.ndarray,
    uy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    path: str | Path,
    *,
    title: str,
) -> Path:
    x, y = _axes_d(ux.shape[1], ux.shape[0], cx, cy, 2.0 * radius)
    d = 2.0 * radius
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=110)
    uu = np.ma.masked_where(_mask_body(ux, cx, cy, radius).mask, ux)
    vv = np.ma.masked_where(_mask_body(uy, cx, cy, radius).mask, uy)
    ax.streamplot(x, y, uu, vv, color=np.abs(ux), cmap="plasma",
                  density=1.6, linewidth=0.7, arrowsize=0.8)
    _body_circle(ax, cx, cy, radius, d)
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    pth = Path(path)
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth)
    plt.close(fig)
    return pth


def plot_timeseries(
    t: list[float],
    cd: list[float],
    cl: list[float],
    path: str | Path,
    *,
    title: str,
    st: float | None = None,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 4.4), dpi=110,
                                   sharex=True)
    ax1.plot(t, cd, lw=0.8, color="tab:blue")
    ax1.axhline(float(np.mean(cd)), color="tab:blue", ls="--", lw=0.8,
                label=f"$C_d$ mean = {np.mean(cd):.3f}")
    ax1.set_ylabel("$C_d$")
    ax1.legend(loc="upper right")
    ax1.set_title(title)
    ax2.plot(t, cl, lw=0.8, color="tab:red")
    ax2.set_ylabel("$C_l$")
    ax2.set_xlabel("time (lattice steps)")
    if st is not None:
        ax2.set_title(f"lift signal, dominant $St$ = {st:.4f}", fontsize=9)
    fig.tight_layout()
    pth = Path(path)
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth)
    plt.close(fig)
    return pth


def plot_convergence(
    cases: dict[str, dict],
    path: str | Path,
    *,
    refs: dict[str, dict] | None = None,
) -> Path:
    """Cd vs D/dx for both Reynolds numbers, with reference lines."""
    refs = refs or {}
    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=110)
    styles = {"re100": ("o-", "tab:blue"), "re1000": ("s-", "tab:red")}
    for re_key, (mk, col) in styles.items():
        pts = [(int(k.rsplit("_d", 1)[1]), cases[k]["cd_mean"])
               for k in sorted(cases) if k.startswith(re_key + "_d")]
        pts.sort()
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, mk, color=col, label=f"Re = {re_key[2:]}")
    for re_key, ref in refs.items():
        refv = ref.get("cd", ref.get("cd_mean"))
        if refv is None:
            continue
        ax.axhline(refv, color=styles[re_key][1], ls=":", lw=1.0)
        ax.text(30, refv, f" ref {re_key[2:]}: {refv}",
                va="bottom", fontsize=8, color=styles[re_key][1])
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128])
    ax.set_xticklabels(["32", "64", "128"])
    ax.set_xlabel("D / $\\Delta x$")
    ax.set_ylabel("$C_d$ (mean)")
    ax.set_title("Grid convergence of the drag coefficient")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    pth = Path(path)
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth)
    plt.close(fig)
    return pth


def plot_centerline(
    ux: np.ndarray,
    uy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    path: str | Path,
    *,
    title: str,
) -> Path:
    """Streamwise velocity on the wake centerline, in diameters."""
    j = int(round(cy))
    d = 2.0 * radius
    x = (np.arange(ux.shape[1]) - cx) / d
    u = ux[j, :] / 0.1  # normalise by u_in = 0.1
    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=110)
    ax.plot(x, u, lw=1.0, color="tab:blue")
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.axvline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xlabel("x / D")
    ax.set_ylabel("$u_x / u_\\infty$")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pth = Path(path)
    pth.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pth)
    plt.close(fig)
    return pth
