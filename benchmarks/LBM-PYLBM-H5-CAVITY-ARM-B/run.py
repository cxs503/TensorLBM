#!/usr/bin/env python3
"""LBM-PYLBM-H5-CAVITY-ARM-B benchmark runner.

2-D lid-driven cavity at Re=100 (D2Q9 BGK, half-way bounce-back, 65x65).
The centre-line u and v velocity profiles are compared with:

  * the Ghia, Ghia & Shin (1982) JCP 48:385-412 Table II reference
    (``--ref ghia``), and
  * the pylbm OSS reference H5 file
    ``pylbm/tests/reference/test2D_lid_driven_cavity.h5`` (``--ref pylbm_h5``).

The scored metric is the v centre-line RMSE normalised by the lid
velocity (``v_centreline_RMSE / u_lid``), compared against the platform
ledger row GHIA-RMSE-V-NX65 (value 0.012494, rel_tol 0.05).

The u centre-line profile is reported as a diagnostic only (no scored
reference assigned in this worktree).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.d2q9 import OPPOSITE, equilibrium, macroscopic  # noqa: E402
from tensorlbm.lid_driven_cavity import (  # noqa: E402
    GHIA_RE100,
    cavity_wall_planes,
    centreline_coordinates_between,
    zou_he_moving_lid,
)
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

# ── Predeclared acceptance thresholds ────────────────────────────────────
LEDGER_REF_V_RMSE = 0.012494  # platform ledger row GHIA-RMSE-V-NX65
REL_TOL = 0.05  # 5% relative tolerance on the scored metric
MIN_TAU = 0.51365  # measured stable floor for this BGK + BC recipe
BASE_U_LID = 0.1  # low-Mach lattice lid velocity
DEFAULT_H5 = "/root/oss-cache/pylbm/tests/reference/test2D_lid_driven_cavity.h5"


def resolve_u_lid(nx: int, re: float, u_lid: float | None) -> float:
    """Return a stable lattice lid velocity at fixed physical Re.

    ``nu = u_lid * nx / Re`` and ``tau = 3*nu + 0.5``.  Raising the
    lattice velocity at fixed Re raises both nu and tau; it changes the
    lattice CFL, not the dimensionless Reynolds-number problem.
    """
    if nx < 4 or re <= 0.0:
        raise ValueError("nx must be >= 4 and Re must be > 0")
    stable_floor = (MIN_TAU - 0.5) * re / (3.0 * nx)
    selected = max(BASE_U_LID, stable_floor) if u_lid is None else float(u_lid)
    if not np.isfinite(selected) or selected <= 0.0:
        raise ValueError(f"u_lid must be finite and > 0, got {selected}")
    tau = 3.0 * selected * nx / re + 0.5
    if tau < MIN_TAU - 1e-12:
        raise ValueError(
            f"u_lid={selected:g} gives tau={tau:.6f} below the measured "
            f"stability floor {MIN_TAU:.6f}; use u_lid >= {stable_floor:g} "
            "for this grid/Re, or omit --u-lid for automatic selection"
        )
    return selected


def stationary_pre_bounce(f_pre, f, wall):
    """Half-way bounce-back on the three stationary walls (pre-streaming)."""
    opp = OPPOSITE.to(f.device)
    return torch.where(wall.unsqueeze(0), f_pre[opp], f)


def centreline_profiles(ux, uy, wall_mask, u_lid):
    """Mask solid-node velocities and extract normalised centre-lines."""
    ux_w = ux.masked_fill(wall_mask, 0.0)
    uy_w = uy.masked_fill(wall_mask, 0.0)
    ux_np = ux_w.detach().cpu().numpy() / u_lid
    uy_np = uy_w.detach().cpu().numpy() / u_lid
    ny, nx = ux_np.shape
    planes = cavity_wall_planes(nx, ny)
    y_pos = np.asarray(centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    x_pos = np.asarray(centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    u_cl = ux_np[:, nx // 2]
    v_cl = uy_np[ny // 2, :]
    return ux_np, uy_np, u_cl, v_cl, y_pos, x_pos


def rmse_vs_ghia(v_cl, x_pos):
    """RMSE of the v centre-line against the Ghia 1982 Re=100 table."""
    ref_x = np.asarray(GHIA_RE100["x"], dtype=float)
    ref_v = np.asarray(GHIA_RE100["v"], dtype=float)
    v_gi = np.interp(ref_x, x_pos, v_cl)
    return float(np.sqrt(np.mean((v_gi - ref_v) ** 2)))


def load_pylbm_h5(path):
    """Load the pylbm reference H5 (stored transposed as [y, x])."""
    import h5py

    with h5py.File(path, "r") as f:
        qx = f["qx"][:]
        qy = f["qy"][:]
        rho = f["rho"][:]
        x0 = f["x_0"][:]
        x1 = f["x_1"][:]
    # pylbm stores [x, y]; the H5 is transposed to [y, x].
    u = (qx / rho).T
    v = (qy / rho).T
    ny, nx = v.shape
    return u, v, x0, x1, nx, ny


def rmse_vs_pylbm(v_cl, x_pos, h5_path):
    """RMSE of our v centre-line against the pylbm H5 v centre-line."""
    u, v, x0, x1, nx, ny = load_pylbm_h5(h5_path)
    v_ref = v[ny // 2, :]  # horizontal centre-line (y = 0.5)
    # H5 x-coordinates (physical, 0..1)
    x_ref = x0
    # Interpolate our v centre-line onto the H5 x-stations.
    v_ours = np.interp(x_ref, x_pos, v_cl)
    return float(np.sqrt(np.mean((v_ours - v_ref) ** 2))), v_ref, x_ref


def run_case(nx, ny, re, u_lid, steps, device, h5_path, out_path):
    if nx != ny:
        raise ValueError(f"square cavity required, got nx={nx}, ny={ny}")
    u_lid = resolve_u_lid(nx, re, u_lid)
    tau = 3.0 * u_lid * nx / re + 0.5

    rho0 = torch.ones((ny, nx), device=device)
    u0 = torch.zeros((ny, nx), device=device)
    f = equilibrium(rho0, u0, u0)

    wall_mask = torch.zeros((ny, nx), dtype=torch.bool, device=device)
    wall_mask[0, :] = True
    wall_mask[:, 0] = True
    wall_mask[:, -1] = True

    def _step(f):
        f_pre = f
        f = collide_bgk(f, tau=tau)
        f = stationary_pre_bounce(f_pre, f, wall_mask)
        f = stream(f)
        return zou_he_moving_lid(f, u_lid)

    t0 = time.time()
    for step in range(1, steps + 1):
        f = _step(f)
        if step % 500 == 0 or step == steps:
            if not torch.isfinite(f).all():
                print(f"  step {step}/{steps} DIVERGED", flush=True)
                break
            print(f"  step {step}/{steps} t={time.time() - t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    rho, ux, uy = macroscopic(f)
    ux_np, uy_np, u_cl, v_cl, y_pos, x_pos = centreline_profiles(ux, uy, wall_mask, u_lid)

    # Scored metric: v centre-line RMSE / u_lid.
    rmse_v_ghia = rmse_vs_ghia(v_cl, x_pos)
    rmse_v_pylbm, v_ref_pylbm, x_ref_pylbm = rmse_vs_pylbm(v_cl, x_pos, h5_path)

    # Diagnostic: u centre-line (no scored reference).
    ref_u_y = np.asarray(GHIA_RE100["y"], dtype=float)
    ref_u = np.asarray(GHIA_RE100["u"], dtype=float)
    u_gi = np.interp(ref_u_y, y_pos, u_cl)
    rmse_u_ghia = float(np.sqrt(np.mean((u_gi - ref_u) ** 2)))

    result = {
        "code": "LBM-PYLBM-H5-CAVITY-ARM-B",
        "nx": nx,
        "ny": ny,
        "re": re,
        "u_lid": u_lid,
        "tau": round(tau, 6),
        "steps": steps,
        "elapsed_s": round(elapsed, 1),
        "model": "D2Q9 BGK, half-way bounce-back, Zou/He moving lid",
        "scored_metric": "v_centreline_RMSE / u_lid",
        "v_centreline_rmse_ghia": rmse_v_ghia,
        "v_centreline_rmse_pylbm_h5": rmse_v_pylbm,
        "u_centreline_rmse_ghia_diagnostic": rmse_u_ghia,
        "ledger_ref_v_rmse": LEDGER_REF_V_RMSE,
        "rel_tol": REL_TOL,
        "v_centreline": [round(float(x), 8) for x in v_cl],
        "v_centreline_x": [round(float(x), 8) for x in x_pos],
        "u_centreline": [round(float(x), 8) for x in u_cl],
        "u_centreline_y": [round(float(x), 8) for x in y_pos],
        "pylbm_h5_v_centreline": [round(float(x), 8) for x in v_ref_pylbm],
        "pylbm_h5_x": [round(float(x), 8) for x in x_ref_pylbm],
    }

    # Verdict: scored metric = v centre-line RMSE / u_lid vs ledger.
    # The ledger value is already normalised by u_lid, so compare directly.
    scored = rmse_v_ghia  # primary: Ghia reference (physically meaningful for Re=100)
    rel_err = abs(scored - LEDGER_REF_V_RMSE) / LEDGER_REF_V_RMSE
    passed = bool(np.isfinite(scored) and rel_err <= REL_TOL)
    result["scored_value"] = scored
    result["rel_err_vs_ledger"] = rel_err
    result["verdict"] = "PASS" if passed else "FAIL"

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(
        f"[arm_b nx={nx} re={re}] tau={tau:.4f} steps={steps} t={elapsed:.0f}s "
        f"rmse_v_ghia={rmse_v_ghia:.6f} rmse_v_pylbm={rmse_v_pylbm:.6f} "
        f"rmse_u_ghia={rmse_u_ghia:.6f} scored={scored:.6f} "
        f"rel_err={rel_err:.4f} verdict={result['verdict']}",
        flush=True,
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=65)
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--u-lid", type=float, default=None)
    ap.add_argument("--ref", choices=["pylbm_h5", "ghia", "both"], default="both")
    ap.add_argument("--h5", default=DEFAULT_H5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/pylbm_h5_cavity_arm_b.json")
    args = ap.parse_args()

    result = run_case(
        args.N,
        args.N,
        args.Re,
        args.u_lid,
        args.steps,
        args.device,
        args.h5,
        args.out,
    )
    # Also write a verdict.json in the benchmark dir.
    bdir = Path(__file__).resolve().parent
    verdict = {
        "mission_id": 34860,
        "code": "LBM-PYLBM-H5-CAVITY-ARM-B",
        "verdict": result["verdict"],
        "scored_metric": "v_centreline_RMSE / u_lid",
        "scored_value": result["scored_value"],
        "ledger_ref": LEDGER_REF_V_RMSE,
        "rel_err": result["rel_err_vs_ledger"],
        "rel_tol": REL_TOL,
        "rmse_v_ghia": result["v_centreline_rmse_ghia"],
        "rmse_v_pylbm_h5": result["v_centreline_rmse_pylbm_h5"],
        "rmse_u_ghia_diagnostic": result["u_centreline_rmse_ghia_diagnostic"],
        "nx": result["nx"],
        "re": result["re"],
        "steps": result["steps"],
        "tau": result["tau"],
        "u_lid": result["u_lid"],
    }
    (bdir / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"wrote {args.out} and {bdir / 'verdict.json'}")


if __name__ == "__main__":
    main()
