#!/usr/bin/env python3
"""Generate the LBM-CH-DISPERSION-SINGLE-MODE comparison figures from
runs/ch_dispersion_single_mode/results.json (zero hand-transcription: every
number is read from the JSON produced by run.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT = REPO_ROOT / "runs" / "ch_dispersion_single_mode" / "results.json"
OUTDIR = REPO_ROOT / "benchmarks" / "LBM-CH-DISPERSION-SINGLE-MODE" / "figures"


def main() -> int:
    r = json.loads(RESULT.read_text())
    params = r["params"]
    A, kappa = params["A"], params["kappa"]
    kc_an = r["ref"]["k_c_analytic"]
    kc_sim = r["got"]["k_c_sim"]
    kc_disc = r["got"]["k_c_discrete"]
    ratios = r["got"]["ratios"]

    OUTDIR.mkdir(parents=True, exist_ok=True)

    # ---- Panel (a): omega(k) — simulated vs continuum vs discrete ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    k_grid = np.linspace(0.05, 1.75, 400)
    om_cont = params["Gamma"] * (params["tau_g"] - 0.5) * k_grid**2 * (A - kappa * k_grid**2)
    s2 = 4.0 * np.sin(k_grid / 2.0) ** 2
    om_disc = params["Gamma"] * (params["tau_g"] - 0.5) * s2 * (A - kappa * s2)
    # R3: fourth-order Laplacian dispersion (eigenvalue -k^2+O(k^6))
    q4 = (np.cos(2.0 * k_grid) - 16.0 * np.cos(k_grid) + 15.0) / 6.0
    om_4th = params["Gamma"] * (params["tau_g"] - 0.5) * q4 * (A - kappa * q4)
    ax = axes[0]
    ax.plot(
        k_grid,
        om_cont,
        "-",
        color="tab:blue",
        lw=1.4,
        label="continuum $\\omega=C k^2(A-\\kappa k^2)$",
    )
    ax.plot(
        k_grid,
        om_disc,
        ":",
        color="tab:orange",
        lw=1.4,
        label="5-pt (R2) $C\\,4\\sin^2(k/2)(A-\\kappa\\,4\\sin^2(k/2))$",
    )
    ax.plot(
        k_grid,
        om_4th,
        "--",
        color="tab:green",
        lw=1.4,
        label="4th-order (R3) $C\\,q_4(k)(A-\\kappa\\,q_4(k))$",
    )
    ks = [q["k"] for q in ratios]
    oms = [q["omega_sim"] for q in ratios]
    ax.plot(ks, oms, "o", color="black", ms=6, label="$\\omega_{\\rm sim}$ (LBM)")
    ax.axvline(kc_an, color="tab:blue", ls=":", lw=1.2)
    ax.axvline(kc_sim, color="black", ls=":", lw=1.2)
    ax.axvline(kc_disc, color="tab:orange", ls=":", lw=1.2)
    ax.text(
        kc_an,
        ax.get_ylim()[1] * 0.92,
        f"$k_c^{{\\rm an}}$={kc_an:.3f}",
        color="tab:blue",
        fontsize=8,
        ha="center",
    )
    ax.text(
        kc_sim,
        ax.get_ylim()[1] * 0.80,
        f"$k_c^{{\\rm sim}}$={kc_sim:.3f}",
        color="black",
        fontsize=8,
        ha="center",
    )
    ax.text(
        kc_disc,
        ax.get_ylim()[1] * 0.68,
        f"$k_c^{{5pt}}$={kc_disc:.3f}",
        color="tab:orange",
        fontsize=8,
        ha="center",
    )
    ax.set(
        xlabel="wavenumber $k$ (1/lattice cell)",
        ylabel="$\\omega$ (per step)",
        title="(a) CH linear dispersion",
    )
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(-0.012, 0.012)

    # ---- Panel (b): log-amplitude vs t for the k_c/2 mode (m=7) ----
    ax = axes[1]
    m7 = next(q for q in ratios if q["m"] == 7)
    hist = m7["history"]
    t = np.array([h["step"] for h in hist], dtype=float)
    loga = np.log([h["amplitude"] for h in hist])
    ax.plot(t, loga, "o-", ms=3, color="tab:green", label="m=7 ($k\\approx k_c/2$)")
    # linear-regime fit window (step>=50, 1e-8<amp<a_lin)
    a_lin = params["a_lin"]
    fit = [
        (h["step"], h["amplitude"])
        for h in hist
        if h["step"] >= 50 and 1e-8 < h["amplitude"] < a_lin
    ]
    if fit:
        tf = np.array([x[0] for x in fit], dtype=float)
        lf = np.log([x[1] for x in fit])
        coef = np.polyfit(tf, lf, 1)
        ax.plot(
            tf,
            coef[0] * tf + coef[1],
            "-",
            color="tab:red",
            lw=1.5,
            label=f"linear fit $\\omega_{{\\rm sim}}$={coef[0]:.4e}",
        )
    ax.axvspan(0, 50, color="gray", alpha=0.15, label="transient (excluded)")
    ax.set(xlabel="step $t$", ylabel="$\\ln|\\psi_k(t)|$", title="(b) log-amplitude, m=7")
    ax.legend(fontsize=7)

    # ---- Panel (c): phi(x) profile at t=0 and t=end for m=7 ----
    ax = axes[2]
    n = params["N"]
    m = 7
    k = 2 * math.pi * m / n
    x = np.arange(n)
    phi0 = params["epsilon"] * np.cos(k * x)
    # final amplitude from the last history point
    amp_end = hist[-1]["amplitude"]
    phi_end = amp_end * np.cos(k * x)
    ax.plot(
        x, phi0, "-", color="tab:blue", lw=1.2, label=f"$t=0$ ($\\epsilon$={params['epsilon']:.0e})"
    )
    ax.plot(
        x,
        phi_end,
        "--",
        color="tab:red",
        lw=1.2,
        label=f"$t={hist[-1]['step']}$ (amp={amp_end:.2e})",
    )
    ax.set(xlabel="lattice cell $x$", ylabel="$\\phi(x)$", title="(c) single-mode field, m=7")
    ax.legend(fontsize=7)

    fig.savefig(OUTDIR / "fig_ch_dispersion.png", dpi=100)
    plt.close(fig)
    print(f"wrote {OUTDIR / 'fig_ch_dispersion.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
