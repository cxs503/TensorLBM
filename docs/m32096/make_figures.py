#!/usr/bin/env python3
"""Figures for docs/m32096/report.md (LBM-CONTACT-ANGLE-WALL-ORDER, m32096).

fig1_contact_angle_fields.png : psi fields of the six wall order parameters with
                                the psi = 0 level set and the fitted cap circle
fig2_contact_angle_vs_psiw.png: measured vs analytic Young law (both estimators)
fig3_convergence.png          : descent convergence, xi/box/sigma sensitivity and
                                the spurious-diffusion defect of the LBM step
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[0].parent / "benchmarks" / "LBM-CONTACT-ANGLE-WALL-ORDER"
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.wetting.wall_order_parameter_2d import (  # noqa: E402
    WallOrderWettingConfig,
    analytic_contact_angle,
    initialise_drop_on_wall,
    step,
)

plt.rcParams.update({"figure.dpi": 130, "font.size": 8})


def fig1(results: dict, fields: dict) -> Path:
    arms = results["arms"]
    _n = len(arms)
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.6), constrained_layout=True)
    for ax, arm in zip(axes.ravel(), arms):
        psi = fields[f"{arm['psi_w']:+.2f}"].numpy()
        ny, nx = psi.shape
        im = ax.imshow(
            psi,
            origin="lower",
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            extent=(-0.5, nx - 0.5, -0.5, ny - 0.5),
        )
        ax.contour(np.arange(nx), np.arange(ny), psi, levels=[0.0], colors="k", linewidths=0.8)
        ax.plot([-0.5, nx - 0.5], [-0.5, -0.5], color="0.3", lw=1.2)
        ax.set_title(
            f"$\\psi_w$={arm['psi_w']:+.2f}  "
            f"$\\theta$={arm['theta_meas_deg']:.1f}° "
            f"(ref {arm['theta_ref_deg']:.1f}°)",
            fontsize=7,
        )
        ax.set_xlabel("x [lattice]")
        ax.set_ylabel("y [lattice]")
    cb = fig.colorbar(im, ax=axes, shrink=0.85)
    cb.set_label("order parameter $\\psi$")
    out = HERE / "fig1_contact_angle_fields.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2(results: dict) -> Path:
    arms = results["arms"]
    fig, ax = plt.subplots(figsize=(5.0, 3.6), constrained_layout=True)
    pw = np.array([a["psi_w"] for a in arms])
    _ref = np.array([a["theta_ref_deg"] for a in arms])
    circ = np.array([a["theta_meas_deg"] for a in arms])
    cap = np.array([a["theta_cap_deg"] for a in arms])
    mean = np.array([a["theta_mean_deg"] for a in arms])
    fine = np.linspace(-0.85, 0.85, 200)
    ax.plot(
        fine,
        [math.degrees(analytic_contact_angle(v)) for v in fine],
        "k-",
        lw=1.2,
        label="analytic Young law $\\cos\\theta=(3\\psi_w-\\psi_w^3)/2$",
    )
    ax.fill_between(
        fine,
        [math.degrees(analytic_contact_angle(v)) * 0.85 for v in fine],
        [math.degrees(analytic_contact_angle(v)) * 1.15 for v in fine],
        color="0.8",
        alpha=0.6,
        label="±15 % acceptance band",
    )
    ax.plot(pw, circ, "o", ms=5, label="circle fit of $\\psi=0$ level set (primary)")
    ax.plot(pw, cap, "s", ms=4, mfc="none", label="Laplace cap inversion (cross-check)")
    ax.plot(pw, mean, "^", ms=4, mfc="none", color="0.4", label="mean of both")
    ax.axvspan(0.5, 1.0, color="0.9", alpha=0.8, zorder=0)
    ax.text(0.62, 20, "out of\nvalidated\nwindow", fontsize=6, color="0.3")
    ax.set_xlabel("wall order parameter $\\psi_w$")
    ax.set_ylabel("contact angle $\\theta$ [deg]")
    ax.set_xlim(-0.6, 0.8)
    ax.set_ylim(0, 150)
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title("static contact angle vs analytic Young law (56×80, $\\xi$=3)", fontsize=8)
    out = HERE / "fig2_contact_angle_vs_psiw.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _lbm_dissolution(n_steps: int = 6000, every: int = 250):
    """psi_max of a static drop under the free-energy LBM step (the defect)."""
    cfg = WallOrderWettingConfig(
        ny=40,
        nx=56,
        psi_wall=0.0,
        psi_wall_top=-1.0,
        interface_width=3.0,
        surface_tension=0.05,
        tau_g=0.7,
        mobility=0.1,
    )
    st = initialise_drop_on_wall(cfg, radius=12.0, centre_y=12.5)
    xs, ys = [0], [float(st["g"].sum(0).max())]
    for k in range(1, n_steps + 1):
        st = step(st, cfg)
        if k % every == 0:
            xs.append(k)
            ys.append(float(st["g"].sum(0).max()))
    return np.array(xs), np.array(ys)


def fig3(results: dict, sens: dict, lbm_curve) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2), constrained_layout=True)
    rows = sens["rows"]

    ax = axes[0]
    xs, ys = lbm_curve
    ax.plot(xs, ys, "-o", ms=3, label="free-energy LBM step (psi_max)")
    its = [r["params"]["iterations"] for r in rows if r["tag"].startswith("iters")]
    dr = [r["drift"] for r in rows if r["tag"].startswith("iters")]
    ax.plot(its, dr, "s--", ms=3, label="descent drift at that iteration count")
    ax.set_xlabel("step / iteration")
    ax.set_ylabel("$\\psi_{max}$ (drop interior) / drift")
    ax.set_yscale("log")
    ax.set_title("(a) why the LBM time step cannot hold a drop", fontsize=7)
    ax.legend(fontsize=6)

    ax = axes[1]
    for psi_w, mk in ((0.0, "o"), (0.5, "s")):
        sel = [r for r in rows if r["tag"].startswith("xi") and r["psi_w"] == psi_w]
        sel = sorted(sel, key=lambda r: r["params"]["interface_width"])
        base = [r for r in rows if r["tag"].startswith("iters30000") and r["psi_w"] == psi_w][0]
        xis = [base["params"]["interface_width"]] + [r["params"]["interface_width"] for r in sel]
        errs = [base["rel_error"]] + [r["rel_error"] for r in sel]
        ax.plot(xis, [100 * e for e in errs], mk + "-", ms=4, label=f"$\\psi_w$={psi_w:+.1f}")
    ax.axhline(15.0, color="k", ls=":", lw=1)
    ax.set_xlabel("interface width $\\xi$ [lattice]")
    ax.set_ylabel("relative error [%]")
    ax.set_title("(b) finite-interface-width sensitivity", fontsize=7)
    ax.legend(fontsize=6)

    ax = axes[2]
    labels, errs_c, errs_cap = [], [], []
    for tag, lab in (
        ("iters15000_psi0", "15k it., 56×80"),
        ("iters30000_psi0", "30k it., 56×80"),
        ("iters60000_psi0", "60k it., 56×80"),
        ("box112x160_psi0", "60k it., 112×160, R=32"),
        ("sigma0.01_psi0", "σ=0.01, 56×80"),
    ):
        r = [q for q in rows if q["tag"] == tag]
        if not r:
            continue
        labels.append(lab)
        errs_c.append(100 * r[0]["rel_error"])
        errs_cap.append(100 * r[0]["rel_error_cap"])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, errs_c, 0.4, label="circle fit")
    ax.bar(x + 0.2, errs_cap, 0.4, label="cap inversion")
    ax.axhline(15.0, color="k", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=6)
    ax.set_ylabel("relative error at $\\psi_w$=0 [%]")
    ax.set_title("(c) convergence / resolution / σ invariance", fontsize=7)
    ax.legend(fontsize=6)
    out = HERE / "fig3_convergence.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    results = json.loads((CASE / "results.json").read_text())
    sens = json.loads((CASE / "sensitivity.json").read_text())
    fields = torch.load(CASE / "fields_psi.pt")
    print(fig1(results, fields))
    print(fig2(results))
    print(fig3(results, sens, _lbm_dissolution()))


if __name__ == "__main__":
    main()
