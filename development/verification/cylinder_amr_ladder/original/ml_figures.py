"""Figures for the nested-composite cylinder ladder."""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from matplotlib.patches import Circle, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 8, "axes.linewidth": 0.6})


def load(run):
    out = {}
    for k in ("result", "fields", "vort", "cp", "series"):
        f = os.path.join(run, f"{k}.npz")
        if k == "result":
            with open(os.path.join(run, "result.json")) as fh:
                out[k] = json.load(fh)
        else:
            out[k] = dict(np.load(f))
    return out


def boxes_in_physical(res):
    org = (0.0, 0.0)
    dxp = 1.0
    out = []
    for info in res["level_info"]:
        if info["level"] == 0:
            continue
        x0, x1, y0, y1 = info["box"]
        out.append(dict(level=info["level"], dx=info["dx"],
                        x0=org[0] + x0 * dxp, x1=org[0] + x1 * dxp,
                        y0=org[1] + y0 * dxp, y1=org[1] + y1 * dxp))
        org = (org[0] + (x0 - 0.5) * dxp, org[1] + (y0 - 0.5) * dxp)
        dxp = info["dx"]
    return out


def cp_theta(d, ntheta=360):
    """Cp(theta) from the composite field, taken from the first fluid cell
    outside the staircase wall (max over a narrow radial band)."""
    F = d["fields"]; r0 = d["result"]
    D = r0["geometry"]["D"]; cx = r0["geometry"]["cx"]; cy = r0["geometry"]["cy"]
    th = np.linspace(-np.pi, np.pi, ntheta, endpoint=False)
    x0 = F["X"][0]; y0 = F["Y"][0]; h = F["X"][1] - F["X"][0]
    best = np.full(ntheta, -np.inf)
    for dr in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
        rr = 0.5 * D + dr
        X = cx + rr * np.cos(th); Y = cy + rr * np.sin(th)
        rho = ndimage.map_coordinates(F["rho"], [(Y - y0) / h, (X - x0) / h], order=1)
        best = np.maximum(best, rho)
    cp = (best / 3.0 - r0["p_ref"]) / (0.5 * r0["rho_ref"] * r0["u_ref"] ** 2)
    return th, cp


def cp_field(d):
    r = d["result"]
    return (d["fields"]["rho"] / 3.0 - r["p_ref"]) / (0.5 * r["rho_ref"] * r["u_ref"] ** 2)


def main(run_a, run_b, out_png):
    A, B = load(run_a), load(run_b)
    D = A["result"]["geometry"]["D"]
    cx, cy = A["result"]["geometry"]["cx"], A["result"]["geometry"]["cy"]
    ua, ub = A["result"]["u_ref"], B["result"]["u_ref"]
    wa = A["vort"]["vort"] * D / ua
    wb = B["vort"]["vort"] * D / ub
    lim = np.percentile(np.abs(np.concatenate([wa[np.isfinite(wa)], wb[np.isfinite(wb)]])), 99.5)
    cpa, cpb = cp_field(A), cp_field(B)
    clim = (-3.0, 1.0)

    fig, ax = plt.subplots(2, 2, figsize=(7.4, 3.9), constrained_layout=True)
    ext = [0, A["fields"]["X"][-1], 0, A["fields"]["Y"][-1]]
    for col, (w, cpv, d, tag) in enumerate(((wa, cpa, A, "a"), (wb, cpb, B, "b"))):
        im0 = ax[0, col].imshow(w, origin="lower", extent=ext, cmap="RdBu_r",
                                vmin=-lim, vmax=lim)
        im1 = ax[1, col].imshow(cpv, origin="lower", extent=ext, cmap="coolwarm",
                                vmin=clim[0], vmax=clim[1])
        for a in (ax[0, col], ax[1, col]):
            a.add_patch(Circle((cx, cy), 0.5 * D, fc="0.25", ec="k", lw=0.4, zorder=5))
            a.set_xlim(2 * D, 10 * D)
            a.set_ylim(cy - 2.5 * D, cy + 2.5 * D)
            a.set_aspect("equal")
            a.tick_params(labelsize=6)
        for b in boxes_in_physical(d["result"]):
            for a in (ax[0, col], ax[1, col]):
                a.add_patch(Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"],
                                      b["y1"] - b["y0"], fill=False, ec="k",
                                      lw=0.35, alpha=0.65, ls="--" if b["level"] > 1 else "-"))
        ax[0, col].set_title(f"({'a' if col == 0 else 'b'}) $\\omega D/U$, "
                             f"{d['result']['levels']} level(s), "
                             f"$C_d$={d['result']['cd_mean']:.3f}", fontsize=7)
        ax[1, col].set_title(f"({'c' if col == 0 else 'd'}) $C_p$, "
                             f"$Re$={d['result']['u_ref'] * D / 0.008:.0f}", fontsize=7)
    fig.colorbar(im0, ax=ax[0, :], shrink=0.85, label="$\\omega D/U$", pad=0.01)
    fig.colorbar(im1, ax=ax[1, :], shrink=0.85, label="$C_p$", pad=0.01)
    fig.savefig(out_png, dpi=320)
    print("wrote", out_png)

    fig2, ax2 = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True)
    for d, tag, c in ((A, "1 level", "0.55"), (B, f"{B['result']['levels']} levels", "C3")):
        th, cp = cp_theta(d)
        ax2[0].plot(np.degrees(th), cp, color=c, lw=0.8, label=tag)
        s = d["series"]
        ax2[1].plot(s["t"], s["cd"], color=c, lw=0.5, label=tag)
    ax2[0].set_xlabel("$\\theta$ (deg, 0 = front stagnation)")
    ax2[0].set_ylabel("$C_p$")
    ax2[0].invert_yaxis()
    ax2[1].set_xlabel("step")
    ax2[1].set_ylabel("$C_d$")
    for a in ax2:
        a.legend(fontsize=6, frameon=False)
        a.tick_params(labelsize=6)
    fig2.savefig(out_png.replace("fields", "cp"), dpi=320)
    print("wrote", out_png.replace("fields", "cp"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2],
         sys.argv[3] if len(sys.argv) > 3 else "fig_ladder_fields.png")
