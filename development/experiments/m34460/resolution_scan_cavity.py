#!/usr/bin/env python3
"""Resolution scan for DiffLBM lid-driven cavity (GAP-DIFFLBM-CAV-RES)."""
# ruff: noqa: I001

import json, os, time  # noqa: E401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import torch
from tensorlbm.diff_lid_cavity import (
    CavityGeometry,
    centreline_probes,
    GHIA_STATIONS,
    initial_field,
    rollout,
    tau_from_reynolds,
)

GHIA_UX_VALS = np.array(
    [
        0.1784,
        0.3372,
        0.4738,
        0.5838,
        0.6645,
        0.7196,
        0.7500,
        0.7500,
        0.7196,
        0.6645,
        0.5838,
        0.4738,
        0.3372,
        0.1784,
        0.0000,
    ]
)
GHIA_UY_VALS = np.array(
    [
        -0.0256,
        -0.0499,
        -0.0723,
        -0.0915,
        -0.1065,
        -0.1168,
        -0.1222,
        -0.1222,
        -0.1168,
        -0.1065,
        -0.0915,
        -0.0723,
        -0.0499,
        -0.0256,
        0.0000,
    ]
)

DT = torch.float64
RE = 100.0
U_LID = 0.1
N_STEPS = 50000
DEVICE = "cpu"


def run_cavity(n):
    geom = CavityGeometry(n, n, dtype=DT, device=DEVICE)
    tau = tau_from_reynolds(RE, U_LID, n - 1)
    f0 = initial_field(geom, u_lid=U_LID)
    mask = geom.wall_mask
    t0 = time.time()
    f = rollout(f0, tau, U_LID, N_STEPS, wall_mask=mask, compile_step=True)
    t_sim = time.time() - t0
    probes = centreline_probes(f, U_LID)
    n_st = len(GHIA_STATIONS)
    ux_sim = probes[:n_st].cpu().numpy()
    uy_sim = probes[n_st:].cpu().numpy()
    err_ux = np.abs(ux_sim - GHIA_UX_VALS)
    err_uy = np.abs(uy_sim - GHIA_UY_VALS)
    max_err = max(err_ux.max(), err_uy.max())
    l2_err = np.sqrt(np.mean(err_ux**2) + np.mean(err_uy**2))
    return {
        "n": n,
        "tau": float(tau),
        "sim_time_s": t_sim,
        "max_point_error": float(max_err),
        "l2_error": float(l2_err),
        "ux_max": float(ux_sim.max()),
        "uy_max": float(uy_sim.max()),
    }


def compute_order(n_list, err_list):
    if len(n_list) < 2:
        return None
    coeffs = np.polyfit(np.log(np.array(n_list)), np.log(np.array(err_list)), 1)
    return -coeffs[0]


def main():
    ns = [33, 65, 97, 129]
    results = []
    for n in ns:
        print(f"Running n={n}...")
        res = run_cavity(n)
        results.append(res)
        print(f"  max-point error: {res['max_point_error']:.6f}")
    out_dir = os.environ.get("OUTPUT_DIR", "/tmp/cavity_scan")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    ns_arr = [r["n"] for r in results]
    max_errs = [r["max_point_error"] for r in results]
    orders = [compute_order(ns_arr[: i + 1], max_errs[: i + 1]) for i in range(1, len(ns_arr))]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(ns_arr, max_errs, "o-", label="Max-point error")
    ax.set_xlabel("Grid size n")
    ax.set_ylabel("Max-point error")
    ax.set_title("DiffLBM Lid-Driven Cavity Re=100 Convergence")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend()
    for i, p in enumerate(orders):
        if p is not None:
            ax.annotate(
                f"p={p:.2f}",
                xy=(ns_arr[i + 1], max_errs[i + 1]),
                xytext=(10, 10),
                textcoords="offset points",
            )
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scan_plot.png"), dpi=150)
    with open(os.path.join(out_dir, "order.txt"), "w") as f:
        f.write(f"Observed order (last): {orders[-1]:.4f}\nObserved order (all): {orders}\n")
    print(f"Results saved to {out_dir}")
    print(f"PASS n>=97 <3%: {results[2]['max_point_error'] < 0.03}")
    print(f"PASS n>=129 <3%: {results[3]['max_point_error'] < 0.03}")


if __name__ == "__main__":
    main()
