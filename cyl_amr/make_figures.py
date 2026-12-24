"""Figures for the cylinder refinement study: vorticity/pressure maps + Cp(theta)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "DejaVu Sans",
                            "mathtext.fontset": "dejavusans",
                            "figure.dpi": 150})
import matplotlib.pyplot as plt


def composite(fld, D):
    rho_c, rho_f = fld["rho_c"], fld["rho_f"]
    ux_c, uy_c, ux_f, uy_f = fld["ux_c"], fld["uy_c"], fld["ux_f"], fld["uy_f"]
    sc, sf = fld["solid_c"], fld["solid_f"]
    box = fld["box"].astype(int)
    x0, x1, y0, y1 = box
    ny, nx = rho_c.shape
    r = 2
    rho = np.repeat(np.repeat(rho_c, r, 0), r, 1)
    ux = np.repeat(np.repeat(ux_c, r, 0), r, 1)
    uy = np.repeat(np.repeat(uy_c, r, 0), r, 1)
    solid = np.repeat(np.repeat(sc, r, 0), r, 1)
    rho[r * y0:r * y1, r * x0:r * x1] = rho_f[1:-1, 1:-1]
    ux[r * y0:r * y1, r * x0:r * x1] = ux_f[1:-1, 1:-1]
    uy[r * y0:r * y1, r * x0:r * x1] = uy_f[1:-1, 1:-1]
    solid[r * y0:r * y1, r * x0:r * x1] = sf[1:-1, 1:-1]
    return rho, ux, uy, solid, box


def vort(rho, ux, uy, h=0.5):
    """omega = dv/dx - du/dy on the (upsampled) composite grid."""
    dvdx = (uy[1:-1, 2:] - uy[1:-1, :-2]) / (2 * h)
    dudy = (ux[2:, 1:-1] - ux[:-2, 1:-1]) / (2 * h)
    return dvdx - dudy


def load(run):
    run = Path(run)
    fld = dict(np.load(run / "fields.npz"))
    res = json.load(open(run / "result.json"))
    ser = dict(np.load(run / "series.npz"))
    return fld, res, ser


def main():
    runs = [("refined (2:1 patch)", "/tmp/runs/amr2"), ("uniform control", "/tmp/runs/uni2")]
    out = Path(__file__).resolve().parent
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.8))
    for col, (title, path) in enumerate(runs):
        fld, res, ser = load(path)
        D = res["D"]
        rho, ux, uy, solid, box = composite(fld, D)
        w = vort(rho, ux, uy) * D / res["U_ref"]
        ext = [0, rho.shape[1] * 0.5 / D, 0, rho.shape[0] * 0.5 / D]
        ax = axes[0, col]
        vmax = 8.0
        im = ax.imshow(w, origin="lower", extent=ext, cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.contour(np.linspace(ext[0], ext[1], solid.shape[1]),
                   np.linspace(ext[2], ext[3], solid.shape[0]), solid.astype(float),
                   levels=[0.5], colors="k", linewidths=1.0)
        if res["refine"]:
            x0, x1, y0, y1 = box
            ax.add_patch(plt.Rectangle((x0 / D, y0 / D),
                                       (x1 - x0) / D, (y1 - y0) / D,
                                       fill=False, ls="--", lw=0.9, ec="k"))
        ax.set_title(f"{title}: vorticity $\\omega D/U$", fontsize=10)
        ax.set_xlim(2.0, 10.0)
        ax.set_xlabel("$x/D$"); ax.set_ylabel("$y/D$")
        plt.colorbar(im, ax=ax, fraction=0.03)
        ax = axes[1, col]
        p = rho / 3.0
        u_loc = res.get("U_loc", res["U_ref"])
        p_ref = res.get("p_ref", float(p[:, 2 * D:4 * D].mean()))
        cp = (p - p_ref) / (0.5 * u_loc ** 2)
        im = ax.imshow(cp, origin="lower", extent=ext, cmap="viridis",
                       vmin=-1.2, vmax=1.0, interpolation="nearest")
        ax.contour(np.linspace(ext[0], ext[1], solid.shape[1]),
                   np.linspace(ext[2], ext[3], solid.shape[0]), solid.astype(float),
                   levels=[0.5], colors="w", linewidths=1.0)
        ax.set_title(f"{title}: $C_p$  (Re$_{{eff}}$={res['Re_eff']:.0f}, "
                     f"$C_D$={res['Cd_mean']:.3f}, $C_L'$={res['Cl_rms']:.2f})", fontsize=10)
        ax.set_xlim(2.0, 10.0)
        ax.set_xlabel("$x/D$"); ax.set_ylabel("$y/D$")
        plt.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle("Cylinder in a forced periodic channel, $D=16$ coarse cells, "
                 "one 2:1 patch (dashed) — same solver, same parameters", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    f1 = out / "fig_cyl_amr_fields.png"
    fig.savefig(f1)

    # ---- Cp(theta) comparison ------------------------------------------------
    fig2, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, path, style in ((runs[0][0], runs[0][1], "o-"),
                               (runs[1][0], runs[1][1], "s--")):
        res = json.load(open(Path(path) / "result.json"))
        cp = res["Cp"]
        th = np.array(cp["theta_deg"]); cv = np.array(cp["cp"])
        th = (th + 360.0) % 360.0 - 180.0          # 0 = front stagnation
        o = np.argsort(th)
        ax.plot(th[o], cv[o], style, ms=3, lw=1.2,
                label=(f"{label}: $C_D$={res['Cd_mean']:.3f}, "
                       f"$C_p^{{min}}$={res.get('Cp_min', float('nan')):.2f}, "
                       f"base={res.get('Cp_base', float('nan')):.2f}"))
    ax.axhline(1.0, color="0.7", lw=0.7, ls=":")
    ax.set_xlabel(r"$\theta$ (deg): 0 = front stagnation, $\pm$180 = base")
    ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    ax.set_ylabel("$C_p$")
    ax.set_title("Surface pressure coefficient on the cylinder")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig2.tight_layout()
    f2 = out / "fig_cyl_cp.png"
    fig2.savefig(f2)
    print("wrote", f1, f2)


if __name__ == "__main__":
    main()
