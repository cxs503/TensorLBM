#!/usr/bin/env python3
"""Generate mission-33584 report figures directly from JSON/NPZ artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from tensorlbm.oscillatory_cylinder_inertia import circle_mask

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/osc_cyl_cm_stokes_beta100"
DIAG = ROOT / "runs/m33584"
REF = 1.1596


def load(path: Path):
    trace = Path(str(path.with_suffix("")) + "_trace.npz")
    return json.loads(path.read_text()), np.load(trace)


def main() -> None:
    d16, _ = load(RUN / "beta100_D16.json")
    d24, tr = load(RUN / "beta100_D24.json")
    RUN.mkdir(parents=True, exist_ok=True)

    # 1. Force history and harmonic fit.
    t = np.asarray(tr["t"], dtype=float)
    force = np.asarray(tr["F_mem"], dtype=float)
    omega = float(tr["omega"])
    period = 2.0 * math.pi / omega
    a0 = float(d24["numerics"]["a0"])
    diameter = float(d24["geometry"]["D_halfway"])
    volume = math.pi * diameter**2 / 4.0
    norm = volume * a0
    start = float(d24["numerics"]["measure_start_step"])
    dec = d24["harmonic"]["E1_mem"] if "harmonic" in d24 else None
    # The benchmark JSON stores the sensitivity fit, not the full harmonic dict;
    # recompute the declared 2-harmonic model from the raw trace.
    from tensorlbm.oscillatory_cylinder_inertia import harmonic_decompose

    dec = harmonic_decompose(
        t, force, omega, t0=start, t1=start + d24["case"]["measure"] * period, nh=2
    )
    model = np.full_like(t, dec["dc"], dtype=float)
    for h in dec["harmonics"]:
        k = int(h["k"])
        model += h["cos"] * np.cos(k * omega * t) + h["sin"] * np.sin(k * omega * t)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(t / period, force / norm, color="0.55", lw=0.8, label="E1 wet-node force")
    ax.plot(t / period, model / norm, color="C0", lw=1.8, label="2-harmonic LS fit")
    exact = REF * np.cos(omega * t) + float(d24["reference"]["exact_stokes_C_Q"]) * np.sin(omega * t)
    ax.plot(t / period, exact, color="C3", lw=1.4, ls="--", label="exact unsteady-Stokes")
    ax.axvspan(start / period, (start + d24["case"]["measure"] * period) / period,
               color="C2", alpha=0.12, label="measurement window")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("time / period")
    ax.set_ylabel(r"$F / (\rho V a_0)$")
    ax.set_title("D=24, box=12D, KC=1, beta=100: force history")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(RUN / "fig_force_history.png", dpi=160)
    plt.close(fig)

    # 2. Headline and diagnostic comparison.
    labels = []
    values = []
    colors = []
    for label, d, key, color in [
        ("D16 E1", d16, "C_I_E1_halfway", "C0"),
        ("D24 E1", d24, "C_I_E1_halfway", "C0"),
        ("D24 legacy", d24, "C_I_E1_legacy_halfway", "0.6"),
        ("D24 E2", d24, "C_I_E2_halfway", "C1"),
        ("D24 area", d24, "C_I_E1_area", "C2"),
        ("D24 box8", DIAG / "box8/beta100_D24.json", "C_I_E1_halfway", "C4"),
    ]:
        if isinstance(d, Path):
            d = json.loads(d.read_text())
        labels.append(label)
        values.append(d["cross_checks"][key])
        colors.append(color)
    for label, path, color in [
        ("D12 BGK", DIAG / "bgk_D12/beta100_D12.json", "0.6"),
        ("D12 Guo exact", DIAG / "guo_exact_D12.json", "0.6"),
        ("D12 MRT", DIAG / "mrt/mrt_D12.json", "C5"),
        ("D12 spin10", DIAG / "spinup/spinup10_D12.json", "C6"),
        ("D24 spin10", DIAG / "spinup/spinup10_D24.json", "C6"),
        ("D24 spin20", DIAG / "spinup/spinup20_D24.json", "C6"),
    ]:
        d = json.loads(path.read_text())
        labels.append(label)
        values.append(d["kpi"]["E1_mem_halfway"]["C_I"])
        colors.append(color)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, alpha=0.85)
    ax.axhspan(REF * 0.9, REF * 1.1, color="C2", alpha=0.18, label="±10% PASS band")
    ax.axhline(REF, color="C3", ls="--", lw=1.5, label=f"exact Stokes {REF}")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_ylabel(r"$C_I$")
    ax.set_title("Headline and controls: no estimator/forcing/MRT fix reaches the band")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RUN / "fig_ci_comparison.png", dpi=160)
    plt.close(fig)

    # 3. Geometry verification (the runner does not persist field snapshots).
    mask = circle_mask(int(d24["numerics"]["nx"]), int(d24["numerics"]["ny"]), 24)
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    cx = cy = (mask.shape[0] - 1) / 2.0
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.imshow(mask.cpu().numpy(), cmap="gray_r", interpolation="nearest")
    for diameter, color, label in [
        (d24["geometry"]["D_area"], "C1", "area-equivalent"),
        (d24["geometry"]["D_halfway"], "C2", "halfway bounce-back"),
    ]:
        ax.add_patch(plt.Circle((cx, cy), diameter / 2.0, fill=False, color=color, lw=1.5, label=label))
    ax.set_xlim(cx - 20, cx + 20)
    ax.set_ylim(cy + 20, cy - 20)
    ax.set_aspect("equal")
    ax.set_title("D=24 staircase geometry")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RUN / "fig_geometry.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
