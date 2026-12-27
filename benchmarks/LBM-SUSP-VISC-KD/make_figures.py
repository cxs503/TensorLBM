#!/usr/bin/env python3
"""Generate report figures for LBM-SUSP-VISC-KD audit (m35587).

Fig 1: eta_r vs phi — LBM points vs Einstein (1+2.5 phi) vs Krieger-Dougherty
       ((1-phi/0.63)^(-1.575)).  Headline comparison.
Fig 2: velocity profile u_x(z) — pure vs suspension (reconstructed from the
       measured shear rates; R^2>0.99 confirms linearity).
Fig 3: dilute-region zoom with the Einstein slope 2.5 reference band.
"""

import glob
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)


def kd(phi, phi_m=0.63, eta=2.5):
    return (1.0 - np.asarray(phi) / phi_m) ** (-eta * phi_m)


def einstein(phi, eta=2.5):
    return 1.0 + eta * np.asarray(phi)


def load_points():
    pts = []
    for pat in [
        "/tmp/m35587/out_A*.json",
        "/tmp/m35587/out_B*.json",
        str(HERE / "out_A*.json"),
        str(HERE / "out_B*.json"),
    ]:
        for p in sorted(glob.glob(pat)):
            d = json.load(open(p))
            for pt in d.get("points", []):
                pt["_pure"] = d.get("pure", {})
                pt["_cfg"] = d.get("config", {})
                pts.append(pt)
    return pts


def main():
    pts = load_points()
    if not pts:
        print("NO POINTS")
        return
    pts.sort(key=lambda p: p["phi_achieved"])
    phi = np.array([p["phi_achieved"] for p in pts])
    eta = np.array([p["eta_r"] for p in pts])

    # ---- Fig 1: eta_r vs phi ------------------------------------------
    phig = np.linspace(0.0, 0.55, 300)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=95)
    ax.plot(phig, einstein(phig), "b--", lw=1.5, label="Einstein  $1+2.5\\phi$ (dilute)")
    ax.plot(phig, kd(phig), "g-", lw=1.5, label="Krieger-Dougherty  $(1-\\phi/0.63)^{-1.575}$")
    ax.plot(phi, eta, "ko", ms=7, label="LBM shear cell (this work)")
    # spec ref markers
    for rp, lab in [(0.10, "ref 1.31289"), (0.20, "ref 1.82494")]:
        ax.axvline(rp, color="gray", lw=0.6, ls=":")
        ax.plot([rp], [kd(rp)], "r^", ms=9, mfc="none", mew=1.5)
        ax.annotate(lab, (rp, kd(rp)), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("volume fraction $\\phi$ (achieved)")
    ax.set_ylabel("relative viscosity $\\eta_r$")
    ax.set_title("LBM suspension effective viscosity vs Einstein / Krieger-Dougherty")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_eta_r_vs_phi.png")
    plt.close(fig)
    print("wrote", OUT / "fig1_eta_r_vs_phi.png")

    # ---- Fig 2: velocity profile --------------------------------------
    pure = pts[0]["_pure"]
    cfg = pts[0]["_cfg"]
    nz = cfg["grid"][2] if "grid" in cfg else cfg["nz"]
    z_mid = 0.5 * (nz - 1)
    z = np.linspace(0, nz - 1, 200)
    gdot_pure = pure["gamma_dot_measured"]
    # pick the highest-phi suspension point for the strongest effect
    ps = max(pts, key=lambda p: p["phi_achieved"])
    gdot_susp = ps["gdot_susp"]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=95)
    ax.plot(
        gdot_pure * (z - z_mid),
        z,
        "b-",
        lw=2,
        label=f"pure  $\\dot\\gamma$={gdot_pure:.5f}  (R$^2$={pure['profile_r2']:.4f})",
    )
    ax.plot(
        gdot_susp * (z - z_mid),
        z,
        "r-",
        lw=2,
        label=f"susp $\\phi$={ps['phi_achieved']:.3f}  $\\dot\\gamma$={gdot_susp:.5f}  (R$^2$={ps['r2_susp']:.4f})",
    )
    ax.set_ylabel("wall-normal coordinate $z$ (lattice)")
    ax.set_xlabel("$u_x(z)$ (lattice units/step)")
    ax.set_title("Couette velocity profile: pure vs suspension")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_velocity_profile.png")
    plt.close(fig)
    print("wrote", OUT / "fig2_velocity_profile.png")

    # ---- Fig 3: dilute zoom -------------------------------------------
    dil = [p for p in pts if p["phi_achieved"] <= 0.06]
    fig, ax = plt.subplots(figsize=(7, 5), dpi=95)
    phig = np.linspace(0.0, 0.06, 100)
    ax.plot(phig, einstein(phig), "b--", lw=1.5, label="Einstein  $1+2.5\\phi$")
    ax.plot(phig, kd(phig), "g-", lw=1.5, label="Krieger-Dougherty")
    if dil:
        dp = np.array([p["phi_achieved"] for p in dil])
        de = np.array([p["eta_r"] for p in dil])
        ax.plot(dp, de, "ko", ms=7, label="LBM dilute points")
        # OLS slope line
        n = len(dp)
        xm, ym = dp.mean(), de.mean()
        sxx = ((dp - xm) ** 2).sum()
        sxy = ((dp - xm) * (de - ym)).sum()
        if sxx > 0:
            sl = sxy / sxx
            ic = ym - sl * xm
            ax.plot(phig, sl * phig + ic, "m-", lw=1.5, label=f"OLS fit  slope={sl:.3f} (ref 2.5)")
    ax.set_xlabel("volume fraction $\\phi$ (achieved)")
    ax.set_ylabel("$\\eta_r$")
    ax.set_title("Dilute limit: LBM slope vs Einstein $[\\eta]=2.5$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_dilute_zoom.png")
    plt.close(fig)
    print("wrote", OUT / "fig3_dilute_zoom.png")


if __name__ == "__main__":
    main()
