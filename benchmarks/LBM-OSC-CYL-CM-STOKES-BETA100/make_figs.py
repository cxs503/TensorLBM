#!/usr/bin/env python3
"""Figures for LBM-OSC-CYL-CM-STOKES-BETA100 from saved trace/result JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / "runs" / "osc_cyl_cm_stokes_beta100"


def harmonic_fit(t, y, omega, t0, t1, nh=2):
    m = (t >= t0) & (t < t1)
    cols = [np.ones(m.sum())]
    for k in range(1, nh + 1):
        cols += [np.cos(k * omega * t[m]), np.sin(k * omega * t[m])]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    tt = t[m]
    fit = np.ones_like(tt) * coef[0]
    for k in range(1, nh + 1):
        fit += coef[2 * k - 1] * np.cos(k * omega * tt) + coef[2 * k] * np.sin(k * omega * tt)
    return coef, tt, fit


def main() -> None:
    res = json.loads((RUN / "beta100_D24.json").read_text())
    trace = np.load(RUN / "beta100_D24_trace.npz")
    t = trace["t"]
    F = trace["F_mem"]
    U = trace["U"]
    omega = float(trace["omega"])
    a0 = float(trace["a0"])
    T = 2 * math.pi / omega
    D_h = res["geometry"]["D_halfway"]
    V = math.pi * D_h**2 / 4.0
    t0 = res["numerics"]["measure_start_step"]
    n_meas = int(round(res["case"]["measure"]))
    t1 = t0 + n_meas * T

    coef, tt, fit = harmonic_fit(t, F, omega, t0, t1, nh=2)
    C_I = res["cross_checks"]["C_I_E1_halfway"]
    C_Q = res["cross_checks"]["C_Q_E1_halfway"]
    ref = res["reference"]["exact_stokes_C_I"]
    ref_q = res["reference"]["exact_stokes_C_Q"]

    figs = []

    # --- fig 1: force history + harmonic fit ---
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    ax.axvspan(t0 / T, t1 / T, color="0.92", label="measurement window")
    ax.plot(t / T, F / (V * a0), lw=0.9, color="tab:blue", label="E1 Ladd force history")
    # extrapolate the harmonic fit over the full trace for comparison
    cols = [np.ones_like(t)] + [
        f(omega * t)
        for k in range(1, 3)
        for f in (lambda x, k=k: np.cos(k * x), lambda x, k=k: np.sin(k * x))
    ]
    A_all = np.stack(cols, axis=1)
    ax.plot(
        t / T,
        (A_all @ coef) / (V * a0),
        lw=1.3,
        color="tab:red",
        ls="--",
        label="2-harmonic LS fit",
    )
    # Stokes reference first harmonic amplitude
    phase = np.angle(coef[1] - 1j * coef[2])  # not used for phase; draw amplitude envelope
    amp_ref = math.hypot(ref, ref_q)
    ax.axhline(amp_ref, color="tab:green", ls=":", lw=1.2, label=f"Stokes |Gamma|={amp_ref:.3f}")
    ax.set_xlabel("t / T")
    ax.set_ylabel("C_I(t) = F / (rho V a0)")
    ax.set_title("Oscillatory cylinder beta=100, KC=1, D=24, box=12D: force history")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = RUN / "fig_force_history.png"
    fig.savefig(p1)
    plt.close(fig)
    figs.append(p1)

    # --- fig 2: C_I comparison (estimators, windows, resolutions) ---
    labels = ["E1\nhalfway", "E1\narea", "E2\ntraction"]
    vals = [
        C_I,
        res["cross_checks"]["C_I_E1_area"],
        res["cross_checks"]["C_I_E2_halfway"],
    ]
    sens = res["cross_checks"]["window_and_harmonic_sensitivity"]
    for k in ("first_2_periods", "last_2_periods", "harmonic_order_1", "harmonic_order_3"):
        if k in sens:
            labels.append(k.replace("_", "\n"))
            vals.append(sens[k]["C_I"])
    r16_path = RUN / "beta100_D16.json"
    if r16_path.exists():
        r16 = json.loads(r16_path.read_text())
        labels.append("D=16\nE1 halfway")
        vals.append(r16["cross_checks"]["C_I_E1_halfway"])

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=130)
    x = np.arange(len(vals))
    ax.axhspan(ref * 0.9, ref * 1.1, color="tab:green", alpha=0.15, label="PASS band +/-10%")
    ax.axhline(ref, color="tab:green", lw=1.4, label=f"exact Stokes C_I={ref:.4f}")
    ax.bar(x, vals, color="tab:blue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("C_I")
    ax.set_title("C_I vs exact unsteady-Stokes reference (beta=100)")
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = RUN / "fig_ci_comparison.png"
    fig.savefig(p2)
    plt.close(fig)
    figs.append(p2)

    print(json.dumps({"figs": [str(p) for p in figs], "C_I": C_I, "ref": ref}, indent=2))


if __name__ == "__main__":
    main()
