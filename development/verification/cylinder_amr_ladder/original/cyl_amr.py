"""Cylinder in a forced periodic channel: uniform vs 2:1 local refinement.

Driven by the repository's own two-level D2Q9 composite solver
(``tensorlbm.two_level_amr2d``), so the physics, the interface operator and the
reflux ledger are the production ones, not a private reimplementation.

Setup
-----
* domain ``20D x 8D``, ``D = 16`` coarse cells, x periodic, y no-slip walls
  (``periodic=(True, False)``), uniform body force in +x;
* cylinder at ``(5D, 4D)``, radius ``D/2``;
* ``--refine``: one 2:1 patch covering ``4D x 4D`` around the cylinder, the
  cylinder re-digitised analytically at the fine spacing;
* ``--no-refine``: identical run with the patch collapsed to a 2x2 patch in the
  far field, i.e. the cylinder is resolved on the coarse grid only.  Same code
  path, so the comparison isolates the refinement.

Outputs (per run, into ``--out``): ``series.npz`` (t, Fx, Fy, U_bulk, mass),
``fields.npz`` (vorticity, pressure at the end), ``cp.json`` (Cp(theta) table).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tensorlbm.two_level_amr2d import (
    TwoLevelConfig,
    TwoLevelD2Q9,
    cylinder_solid_mask,
    macroscopic,
)


def build(args):
    D = args.diameter
    ny, nx = 8 * D, 20 * D
    shape = (ny, nx)
    cx, cy = 5.0 * D, 4.0 * D
    nu = args.u * D / args.re
    tau_c = 0.5 + 3.0 * nu
    solid_c = cylinder_solid_mask(shape, (cx, cy), 0.5 * D)
    solid_f = None
    if args.refine:
        h = 0.5 * D
        box = (int(cx - 2 * D), int(cx + 2 * D), int(cy - 2 * D), int(cy + 2 * D))
        cfg = TwoLevelConfig(shape=shape, box=box, tau_coarse=tau_c, ratio=2,
                             force=(args.force, 0.0), periodic=(True, False),
                             reflux=True, momentum_reflux=True)
        # analytic cylinder at the fine spacing, ghost ring must stay fluid
        fh, fw = cfg.fine_interior_shape
        x0, x1, y0, y1 = box
        a = np.arange(fh + 2)[:, None] * np.ones((1, fw + 2))
        b = np.ones((fh + 2, 1)) * np.arange(fw + 2)[None, :]
        ypos = y0 + (a - 0.5) * 0.5
        xpos = x0 + (b - 0.5) * 0.5
        solid_f = torch.from_numpy(((xpos - cx) ** 2 + (ypos - cy) ** 2) <= (0.5 * D) ** 2)
        solid_f[0, :] = solid_f[-1, :] = False
        solid_f[:, 0] = solid_f[:, -1] = False
    else:
        box = (2, 4, 2, 4)          # 2x2 patch parked in the far field
        cfg = TwoLevelConfig(shape=shape, box=box, tau_coarse=tau_c, ratio=2,
                             force=(args.force, 0.0), periodic=(True, False),
                             reflux=True, momentum_reflux=True)
    sim = TwoLevelD2Q9(cfg, solid_coarse=solid_c, solid_fine=solid_f)
    rho = torch.ones(shape, dtype=torch.float64)
    ux = torch.full(shape, args.u, dtype=torch.float64)
    uy = torch.zeros(shape, dtype=torch.float64)
    # symmetry breaking: a weak transverse blob just above the cylinder, so the
    # wake can pick a shedding phase instead of sitting in the symmetric state
    yy = torch.arange(ny, dtype=torch.float64).view(-1, 1)
    xx = torch.arange(nx, dtype=torch.float64).view(1, -1)
    uy = uy + args.seed * torch.exp(-(((xx - cx) / (0.6 * D)) ** 2
                                     + ((yy - cy - 0.7 * D) / (0.6 * D)) ** 2))
    sim.fill_uniform(rho, ux, uy)
    return sim, cfg, D, nu


def bulk_velocity(sim, cfg):
    """Mean streamwise velocity over the fluid cells of both levels (volume weighted)."""
    rho_c, ux_c, uy_c = macroscopic(sim.coarse)
    ext = ~cfg_interior(sim) & ~sim.solid_coarse
    num = float((rho_c * ux_c)[ext].sum())
    den = float(rho_c[ext].sum())
    fluid_f = ~sim.solid_fine[1:-1, 1:-1]
    w = 1.0 / (sim.config.ratio ** 2)
    rho_f, ux_f, _ = macroscopic(sim.fine[:, 1:-1, 1:-1])
    num += w * float((rho_f * ux_f)[fluid_f].sum())
    den += w * float(rho_f[fluid_f].sum())
    return num / den


def cfg_interior(sim):
    return sim._interior_mask


def pressure_field(sim):
    """Pressure (rho/3) on the coarse grid and on the fine patch, plus masks."""
    rho_c, ux_c, uy_c = macroscopic(sim.coarse)
    rho_f, ux_f, uy_f = macroscopic(sim.fine)
    return {
        "rho_c": rho_c.numpy(), "ux_c": ux_c.numpy(), "uy_c": uy_c.numpy(),
        "rho_f": rho_f.numpy(), "ux_f": ux_f.numpy(), "uy_f": uy_f.numpy(),
        "solid_c": sim.solid_coarse.numpy(), "solid_f": sim.solid_fine.numpy(),
        "box": sim.config.box,
    }


def cp_theta(fields, D, cx, cy, u_ref, p_ref, nbin=72):
    """Cp on the cylinder surface, binned by angle, from the finest data available."""
    out = {"theta_deg": [], "cp": []}
    box = fields["box"]
    x0, x1, y0, y1 = box
    pts = []           # (angle, p) of surface-adjacent fluid cells
    # fine patch first
    sf = fields["solid_f"]
    rho_f = fields["rho_f"]
    fh, fw = sf.shape
    for a in range(1, fh - 1):
        for b in range(1, fw - 1):
            if sf[a, b]:
                continue
            if not (sf[a - 1, b] or sf[a + 1, b] or sf[a, b - 1] or sf[a, b + 1]):
                continue
            yy = y0 + (a - 0.5) * 0.5
            xx = x0 + (b - 0.5) * 0.5
            pts.append((math.atan2(yy - cy, xx - cx), rho_f[a, b] / 3.0))
    if not pts:        # control run: cylinder lives on the coarse grid
        sc = fields["solid_c"]
        rho_c = fields["rho_c"]
        ny, nx = sc.shape
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                if sc[j, i]:
                    continue
                if not (sc[j - 1, i] or sc[j + 1, i] or sc[j, i - 1] or sc[j, i + 1]):
                    continue
                pts.append((math.atan2(j + 0.5 - cy, i + 0.5 - cx), rho_c[j, i] / 3.0))
    th = np.array([p[0] for p in pts])
    cp = np.array([(p[1] - p_ref) / (0.5 * u_ref ** 2) for p in pts])
    bins = np.linspace(-math.pi, math.pi, nbin + 1)
    idx = np.clip(np.digitize(th, bins) - 1, 0, nbin - 1)
    tb, cb = [], []
    for k in range(nbin):
        sel = idx == k
        if sel.any():
            tb.append(0.5 * (bins[k] + bins[k + 1]))
            cb.append(float(cp[sel].mean()))
    out["theta_deg"] = [float(np.degrees(t)) for t in tb]
    out["cp"] = cb
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--diameter", type=int, default=16)
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--u", type=float, default=0.05)
    ap.add_argument("--force", type=float, default=2.2e-7)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--warmup", type=int, default=6000)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=float, default=8e-3)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sim, cfg, D, nu = build(args)
    cx, cy = 5.0 * D, 4.0 * D
    print(f"Re={args.re} D={D} nu={nu:.4f} tau_c={cfg.tau_coarse:.4f} "
          f"tau_f={cfg.tau_fine:.4f} box={cfg.box} refine={args.refine}", flush=True)

    t0 = time.time()
    ts, fx, fy, ub, mass = [], [], [], [], []
    for k in range(args.steps):
        sim.step()
        if k % args.every == 0:
            ts.append(sim.time)
            fx.append(float(sim.wall_impulse[0]))
            fy.append(float(sim.wall_impulse[1]))
            ub.append(bulk_velocity(sim, cfg))
            mass.append(float(sim.ledger.get("mass_residual", 0.0)))
        if k % 2000 == 0 and k:
            print(f"[{k}/{args.steps}] {k / (time.time() - t0):.1f} st/s "
                  f"U_bulk={ub[-1]:.4f} Fx={fx[-1]:.3e}", flush=True)

    ts = np.array(ts); fx = np.array(fx); fy = np.array(fy); ub = np.array(ub)
    mass = np.array(mass)
    np.savez(out / "series.npz", t=ts, Fx=fx, Fy=fy, U_bulk=ub, mass=mass)
    fld = pressure_field(sim)
    np.savez(out / "fields.npz", **{k: v for k, v in fld.items() if k != "box"},
             box=np.array(fld["box"]))

    # ---- post-processing window: last 4 shedding periods of the record -------
    w_start = float(min(args.warmup, 0.4 * ts[-1]))
    u_ref = float(np.mean(ub[ts > w_start]))
    p_ref = float(np.mean(fld["rho_c"][:, 2 * D:3 * D]) / 3.0)
    win = ts > w_start
    fxw = fx[win]
    cd = 2.0 * float(np.mean(fxw)) / (u_ref ** 2 * D)
    cd_rms = 2.0 * float(np.std(fxw)) / (u_ref ** 2 * D)
    cl_t = 2.0 * fy[win] / (u_ref ** 2 * D)
    result = {
        "refine": bool(args.refine),
        "D": D, "nu": nu, "U_ref": u_ref,
        "Re_eff": u_ref * D / nu,
        "Cd_mean": cd, "Cd_rms": cd_rms,
        "Cl_rms": float(np.std(cl_t)),
        "mass_drift_total": float(mass[-1]),
        "Cp": cp_theta(fld, D, cx, cy, u_ref, p_ref),
    }
    # Strouhal from the lift record
    if len(cl_t) > 32:
        sig = cl_t - cl_t.mean()
        freqs = np.fft.rfftfreq(len(sig), d=args.every)
        amp = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
        k = int(np.argmax(amp[1:]) + 1)
        result["St"] = float(freqs[k] * D / u_ref)
    with open(out / "result.json", "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "Cp"}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
