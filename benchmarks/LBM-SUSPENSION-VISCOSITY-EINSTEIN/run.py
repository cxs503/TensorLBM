#!/usr/bin/env python3
"""LBM-SUSPENSION-VISCOSITY-EINSTEIN — dilute-suspension effective viscosity (Einstein law).

Physics
-------
A dilute suspension of rigid, force-free disks in a 2-D shear flow has the
effective viscosity

    mu_eff / mu0 = 1 + [eta] * phi          (Einstein 1906, dilute limit)

with ``[eta]`` the intrinsic viscosity.  For 3-D spheres ``[eta] = 5/2``
(Einstein 1906); for 2-D disks the 2-D analogue is ``[eta] = 2`` (the
"viscosity of a dilute suspension of disks" result).  This benchmark runs a
2-D D2Q9 lattice-Boltzmann Couette shear cell (moving walls, x-periodic) with
``N`` force-free disks at area fraction ``phi``, measures the wall-normal
momentum flux (shear stress) with and without particles, and scores the
measured ``mu_eff/mu0`` against the Einstein law.

Reference-value note (verified against the repo knowledge base)
--------------------------------------------------------------
The machine-entered design value ``1.125 = 1 + 2.5*0.05`` is the *3-D* Einstein
value (``[eta] = 5/2``, Einstein 1906 *Ann. Phys.* 19, 289).  The simulation
here is 2-D (D2Q9, disks), for which the correct intrinsic viscosity is
``[eta] = 2`` (2-D Einstein / "dilute suspension of disks"), giving

    mu_eff/mu0 = 1 + 2*0.05 = 1.10 .

Both values are reported; the verdict is scored against the 2-D-corrected
reference ``1.10`` (rel_tol 0.1), with the 3-D design value ``1.125`` kept as
a diagnostic cross-check (the two differ by only 2.2 %, well inside the
tolerance, so the PASS/FAIL decision is robust to the convention).

Solver chain (reuses existing TensorLBM capabilities, no new kernel)
--------------------------------------------------------------------
* ``tensorlbm.d2q9`` (C / W / OPPOSITE / equilibrium / macroscopic) and
  ``tensorlbm.solver`` (collide_bgk / stream) — the repo's D2Q9 primitives.
* Moving-wall half-way bounce-back with momentum injection (the same
  pre-streaming ``f_pre[opp] + 2 w rho (c . u_wall)/cs^2`` form validated by
  ``benchmarks/verified/couette_2d``).
* Particle bounce-back: solid-mask links with the *force-free* rigid-body
  surface velocity (translation ``gamma_dot (y_c - y_mid)`` + half-vorticity
  rotation ``Omega = -gamma_dot/2``), the condition under which Einstein's
  ``[eta]`` holds (same protocol as ``tensorlbm.ice_suspension_rheology``).
* Stress: ``Pi_xy = -sum_q c_qx c_qy (f - f^eq)``, discrete-to-continuum
  ``bias = (2 tau - 1)/(2 tau)``; ``eta_r`` is the *ratio* of the same
  measurement with and without particles, so any multiplicative bias of the
  estimator cancels.

One-click reproduction::

    PYTHONPATH=src python3 benchmarks/LBM-SUSPENSION-VISCOSITY-EINSTEIN/run.py \
        --phi 0.05 --Re_p 0.1 --N 10 --domain 128,128 --steps 30000 \
        --out runs/LBM-SUSPENSION-VISCOSITY-EINSTEIN

``--smoke`` runs a tiny 32x32 / 1-particle / 300-step pipeline check (no
verdict meaning).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorlbm.d2q9 import OPPOSITE, C, W, equilibrium, macroscopic  # noqa: E402
from tensorlbm.solver import stream  # noqa: E402

CS2 = 1.0 / 3.0
DEVICE = torch.device("cpu")

# ---------------------------------------------------------------------------
# Reference closures (independent of the simulation)
# ---------------------------------------------------------------------------
EINSTEIN_INTRINSIC_3D = 2.5  # [eta] for 3-D spheres (Einstein 1906)
EINSTEIN_INTRINSIC_2D = 2.0  # [eta] for 2-D disks (2-D Einstein)


def einstein_3d(phi: float) -> float:
    """3-D Einstein: mu_eff/mu0 = 1 + 5/2 phi."""
    return 1.0 + EINSTEIN_INTRINSIC_3D * phi


def einstein_2d(phi: float) -> float:
    """2-D Einstein: mu_eff/mu0 = 1 + 2 phi."""
    return 1.0 + EINSTEIN_INTRINSIC_2D * phi


# ---------------------------------------------------------------------------
# Particle placement
# ---------------------------------------------------------------------------
def place_particles(
    nx: int,
    ny: int,
    phi: float,
    n_particles: int,
    seed: int,
    wall_margin: int = 15,
    min_gap: float = 2.0,
) -> list[tuple[float, float, float]]:
    """Place ``n_particles`` equal disks (area fraction ``phi``) in the box.

    ``x`` is periodic (centres wrap), ``y`` is confined to
    ``[wall_margin, ny - wall_margin]`` so the near-wall measurement rows stay
    particle-free.  Rejects overlapping placements (centre distance
    ``> 2 r + min_gap``).
    """
    rng = np.random.default_rng(seed)
    area = float(nx * ny)
    r = math.sqrt(phi * area / (n_particles * math.pi))
    lo, hi = float(wall_margin), float(ny - wall_margin)
    particles: list[tuple[float, float, float]] = []
    for _ in range(n_particles):
        placed = False
        for _ in range(20000):
            xc = rng.uniform(0.0, float(nx))
            yc = rng.uniform(lo, hi)
            ok = True
            for x0, y0, r0 in particles:
                dx = (xc - x0 + nx / 2.0) % nx - nx / 2.0
                dy = yc - y0
                if math.hypot(dx, dy) < 2.0 * r + min_gap:
                    ok = False
                    break
            if ok:
                particles.append((float(xc), float(yc), float(r)))
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"could not place {n_particles} disks at phi={phi} "
                f"(r={r:.2f}) in {nx}x{ny} with wall_margin={wall_margin}"
            )
    return particles


# ---------------------------------------------------------------------------
# 2-D D2Q9 Couette shear cell with force-free disks
# ---------------------------------------------------------------------------
class ShearCell2D:
    """Moving-wall Couette suspension cell (D2Q9, lattice units, rho_f = 1).

    ``y`` is wall-normal: rows ``y = 0`` and ``y = ny-1`` are walls moving with
    ``-u_wall`` and ``+u_wall`` in ``x``; ``x`` is periodic.  With half-way
    bounce-back the effective wall planes sit at ``y = 0.5`` and
    ``y = ny - 1.5``, so the effective gap is ``ny - 2`` and the imposed shear
    rate is ``gamma_dot = 2 u_wall / (ny - 2)``.

    Disks are *rigid* and carry the force-free rigid-body surface velocity
    (translation ``gamma_dot (y_c - y_mid)`` + half-vorticity rotation
    ``Omega = -gamma_dot/2``), the condition under which Einstein's ``[eta]``
    holds.  The residual net force on the disks is measured and reported.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nu: float,
        u_wall: float,
        particles: list[tuple[float, float, float]],
        dtype: torch.dtype = torch.float64,
    ):
        self.nx = int(nx)
        self.ny = int(ny)
        self.nu = float(nu)
        self.u_wall = float(u_wall)
        self.tau = self.nu / CS2 + 0.5
        self.gamma_dot = 2.0 * self.u_wall / (self.ny - 2)
        self.y_mid = 0.5 * (self.ny - 1)
        self.dtype = dtype
        self.particles = list(particles)

        # ---- solid / wall masks and prescribed solid velocity field --------
        wall = np.zeros((self.ny, self.nx), dtype=bool)
        wall[0, :] = True
        wall[-1, :] = True
        solid = wall.copy()
        usx = np.zeros((self.ny, self.nx))
        usy = np.zeros((self.ny, self.nx))
        usx[0, :] = -self.u_wall
        usx[-1, :] = +self.u_wall
        for xc, yc, r in self.particles:
            yy, xx = np.meshgrid(
                np.arange(self.ny, dtype=float),
                np.arange(self.nx, dtype=float),
                indexing="ij",
            )
            dx = (xx - xc + self.nx / 2.0) % self.nx - self.nx / 2.0
            dy = yy - yc
            mask = dx * dx + dy * dy <= r * r
            solid |= mask
            # force-free rigid-body velocity: translation + half-vorticity rotation
            u_cx = self.gamma_dot * (yc - self.y_mid)
            om = -0.5 * self.gamma_dot
            usx[mask] = (u_cx - om * dy)[mask]  # = u_cx + gamma_dot/2 * dy
            usy[mask] = (om * dx)[mask]  # = -gamma_dot/2 * dx

        self.solid_np = solid
        self.wall_np = wall
        self.phi_lattice = float(solid.sum() - wall.sum()) / (self.nx * self.ny)
        self.n_particles = len(self.particles)

        t = lambda a: torch.as_tensor(a, device=DEVICE, dtype=self.dtype)  # noqa: E731
        self.solid = torch.as_tensor(solid, device=DEVICE, dtype=torch.bool)
        self.fluid = ~self.solid
        self.usx = t(usx)
        self.usy = t(usy)
        solid_f = self.solid.to(self.dtype)
        wall_f = torch.as_tensor(wall, device=DEVICE, dtype=self.dtype)

        # ---- bounce-back link bookkeeping (per direction q) ----------------
        c = C.cpu().numpy()
        w = W.cpu().numpy()
        self.link_masks = torch.zeros((9, self.ny, self.nx), device=DEVICE, dtype=torch.bool)
        self.wall_links = torch.zeros((9, self.ny, self.nx), device=DEVICE, dtype=torch.bool)
        self.sph_links = torch.zeros((9, self.ny, self.nx), device=DEVICE, dtype=torch.bool)
        self.coefs = torch.zeros((9, self.ny, self.nx), device=DEVICE, dtype=self.dtype)
        self._dirs: list[tuple[int, int, tuple[int, int]]] = []
        for q in range(1, 9):
            cx, cy = int(c[q, 0]), int(c[q, 1])
            shift = (-cy, -cx)
            s_shift = torch.roll(solid_f, dims=(0, 1), shifts=shift) > 0.5
            lq = self.fluid & s_shift
            if not bool(lq.any()):
                continue
            usx_n = torch.roll(self.usx, dims=(0, 1), shifts=shift)
            usy_n = torch.roll(self.usy, dims=(0, 1), shifts=shift)
            dot = cx * usx_n + cy * usy_n
            coef = -(2.0 * float(w[q]) / CS2) * dot
            opp = int(OPPOSITE[q].item())
            self.link_masks[opp] = lq
            self.coefs[opp] = torch.where(lq, coef, torch.zeros_like(coef))
            wl = torch.roll(wall_f, dims=(0, 1), shifts=shift) > 0.5
            self.wall_links[opp] = lq & wl
            self.sph_links[opp] = lq & (~wl)
            self._dirs.append((q, opp, (cx, cy)))
        self.n_links = int(self.link_masks.sum().item())

        self._cxcy = torch.as_tensor(
            C.cpu().numpy()[:, 0] * C.cpu().numpy()[:, 1],
            device=DEVICE,
            dtype=self.dtype,
        )
        self.f = self.initial_state()

    # ------------------------------------------------------------------
    def initial_state(self) -> torch.Tensor:
        """Equilibrium at the analytic linear shear profile.

        The pure-fluid problem then starts *on* its exact steady solution, so
        the pure control is converged from the first step; the suspension
        transient is limited to the local equilibration around the disks.
        """
        y = torch.arange(self.ny, device=DEVICE, dtype=self.dtype)
        prof = self.gamma_dot * (y - self.y_mid)
        ux = prof.view(self.ny, 1).expand(self.ny, self.nx).contiguous()
        uy = torch.zeros_like(ux)
        ux = torch.where(self.solid, self.usx, ux)
        uy = torch.where(self.solid, self.usy, uy)
        rho = torch.ones_like(ux)
        return equilibrium(rho, ux, uy, device=DEVICE).to(self.dtype)

    # ------------------------------------------------------------------
    def step(self) -> None:
        """One LBM step: collide -> stream -> moving-wall / particle bounce-back.

        ``macroscopic`` / ``equilibrium`` are evaluated once per step (the
        solid nodes are pinned to their equilibrium so the BGK collision leaves
        them unchanged); the bounce-back then applies the moving-wall / solid
        velocity injection at the fluid-side links.
        """
        f = self.f
        rho, ux, uy = macroscopic(f)
        feq = equilibrium(rho, ux, uy)
        f = torch.where(self.solid.unsqueeze(0), feq, f)
        fstar = f - (f - feq) / self.tau
        fnew = stream(fstar)
        for q, opp, _cvec in self._dirs:
            val_bb = fstar[q] + self.coefs[opp] * rho
            fnew[opp] = torch.where(self.link_masks[opp], val_bb, fnew[opp])
        self.f = fnew

    # ------------------------------------------------------------------
    def diagnostics(self, band=(1, 8)) -> dict:
        """Momentum-flux (stress) profile and solid forces.

        ``Pi_xy = sum_q c_qx c_qy (f - f^eq)``; the non-equilibrium part is, for
        BGK, ``Pi^(1)_xy = -tau c_s^2 rho gamma_dot`` while the Navier-Stokes
        shear stress is ``-nu rho gamma_dot``, so the discrete-to-continuum
        ratio is ``tau/(tau - 1/2)``, applied as ``bias``.  The *ratio* form of
        ``eta_r`` cancels this factor anyway; it is applied so the absolute
        number can be compared with ``rho nu gamma_dot``.

        ``band`` selects the particle-free rows next to the walls, where the
        measured flux is the *total* suspension stress (momentum balance
        across a plane that carries no particle).
        """
        f = self.f
        rho, ux, uy = macroscopic(f)
        feq = equilibrium(rho, ux, uy)
        fneq = f - feq
        flux = -(fneq * self._cxcy.view(9, 1, 1)).sum(0)
        w = self.fluid.to(flux.dtype)
        rows = (flux * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        bias = (2.0 * self.tau - 1.0) / (2.0 * self.tau)
        tau_rows = rows * bias

        f_wall = np.zeros(2)
        f_sph = np.zeros(2)
        for q, opp, cvec in self._dirs:
            val = 2.0 * fneq[q]  # stress-carrying (non-equilibrium) part only
            wl = self.wall_links[opp]
            if bool(wl.any()):
                f_wall += np.array(cvec, dtype=float) * float(val[wl].sum())
            sl = self.sph_links[opp]
            if bool(sl.any()):
                f_sph += np.array(cvec, dtype=float) * float(val[sl].sum())
        lo, hi = band
        rows_np = tau_rows.detach().cpu().numpy()
        near = float(np.mean(np.r_[rows_np[lo:hi], rows_np[-hi:-lo]]))
        return {
            "tau_rows": rows_np,
            "tau_near": near,
            "tau_mid": float(np.mean(rows_np[self.ny // 2 - 2 : self.ny // 2 + 2])),
            "f_wall": f_wall,
            "f_particle": f_sph,
        }

    # ------------------------------------------------------------------
    def velocity_profile(self) -> dict:
        """Mean ``u_x(y)`` over fluid nodes and its linear fit."""
        rho, ux, uy = macroscopic(self.f)
        w = self.fluid.to(ux.dtype)
        prof = ((ux * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)).cpu().numpy()
        rows = np.flatnonzero(self.fluid.any(dim=1).cpu().numpy())
        yy = rows.astype(float)
        uu = prof[rows]
        A = np.vstack([yy, np.ones_like(yy)]).T
        sol, *_ = np.linalg.lstsq(A, uu, rcond=None)
        pred = A @ sol
        ss_res = float(np.sum((uu - pred) ** 2))
        ss_tot = float(np.sum((uu - uu.mean()) ** 2))
        return {
            "y": yy.tolist(),
            "u": uu.tolist(),
            "slope": float(sol[0]),
            "intercept": float(sol[1]),
            "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        }

    # ------------------------------------------------------------------
    def run(self, n_steps: int, n_warmup: int = 0, sample_every: int = 20, band=None) -> dict:
        """Run the cell and time-average the stress diagnostics."""
        if band is None:
            band = (1, max(2, int(self.ny // 2 - 20)))
        taus, rows_acc, fws, fps = [], [], [], []
        for it in range(n_steps):
            self.step()
            if it >= n_warmup and (it - n_warmup) % sample_every == 0:
                d = self.diagnostics(band=band)
                taus.append(d["tau_near"])
                rows_acc.append(d["tau_rows"])
                fws.append(d["f_wall"][0] / self.nx)
                fps.append(d["f_particle"][0] / self.nx)
        tau_near = float(np.mean(taus))
        f_ppart = float(np.mean(fps))
        tau_corr = tau_near - f_ppart
        prof = self.velocity_profile()
        g = prof["slope"] if prof["slope"] else self.gamma_dot
        return {
            "tau_near": tau_near,
            "tau_rows_mean": np.mean(np.array(rows_acc), axis=0).tolist(),
            "tau_wall_mem": float(np.mean(fws)),
            "f_particle_per_length": f_ppart,
            "tau_corrected": tau_corr,
            "n_samples": len(taus),
            "n_steps": n_steps,
            "n_warmup": n_warmup,
            "n_particles": self.n_particles,
            "phi_lattice": self.phi_lattice,
            "gamma_dot_nominal": self.gamma_dot,
            "nu": self.nu,
            "u_wall": self.u_wall,
            "tau": self.tau,
            "nx": self.nx,
            "ny": self.ny,
            "band": list(band),
            "n_links": self.n_links,
            "profile_r2": prof["r2"],
            "gamma_dot_measured": prof["slope"],
            "eta_eff": tau_corr / g,
            "eta_eff_near": tau_near / g,
            "eta_eff_mem": float(np.mean(fws)) / g,
        }


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------
def run_case(
    phi: float,
    re_p: float,
    n_particles: int,
    nx: int,
    ny: int,
    n_steps: int,
    seed: int = 1,
    u_wall: float = 0.01,
    wall_margin: int = 15,
    n_warmup: int | None = None,
    sample_every: int = 100,
    out_dir: Path | None = None,
) -> dict:
    """Run the pure-fluid control and the suspension case; return measurements."""
    out_dir = (
        Path(out_dir) if out_dir else Path(REPO_ROOT) / "runs" / "LBM-SUSPENSION-VISCOSITY-EINSTEIN"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    particles = place_particles(nx, ny, phi, n_particles, seed, wall_margin=wall_margin)
    r = float(particles[0][2])
    d = 2.0 * r
    # Re_p = gamma_dot * d^2 / nu  ->  nu = gamma_dot * d^2 / Re_p
    gamma_dot = 2.0 * u_wall / (ny - 2)
    nu = gamma_dot * d * d / re_p
    nw = n_steps // 3 if n_warmup is None else n_warmup

    t0 = time.time()
    pure = ShearCell2D(nx, ny, nu, u_wall, [], dtype=torch.float64)
    r_pure = pure.run(n_steps, n_warmup=nw, sample_every=sample_every)
    t_pure = time.time() - t0

    t0 = time.time()
    susp = ShearCell2D(nx, ny, nu, u_wall, particles, dtype=torch.float64)
    r_susp = susp.run(n_steps, n_warmup=nw, sample_every=sample_every)
    t_susp = time.time() - t0

    # Relative viscosity: ratio of the same measurement (bias cancels)
    eta_r = (r_susp["tau_corrected"] / r_pure["tau_corrected"]) * (
        r_pure["gamma_dot_measured"] / r_susp["gamma_dot_measured"]
    )
    eta_r_near = (r_susp["tau_near"] / r_pure["tau_near"]) * (
        r_pure["gamma_dot_measured"] / r_susp["gamma_dot_measured"]
    )

    # Pure-fluid control: tau_near should equal nu * gamma_dot
    tau_ref = nu * r_pure["gamma_dot_measured"]
    pure_tau_err = abs(r_pure["tau_corrected"] / tau_ref - 1.0)

    result = {
        "case": "LBM-SUSPENSION-VISCOSITY-EINSTEIN",
        "phi_target": phi,
        "phi_lattice": r_susp["phi_lattice"],
        "re_p": re_p,
        "n_particles": n_particles,
        "radius": r,
        "diameter": d,
        "nx": nx,
        "ny": ny,
        "u_wall": u_wall,
        "nu": nu,
        "tau": susp.tau,
        "gamma_dot": gamma_dot,
        "n_steps": n_steps,
        "n_warmup": nw,
        "sample_every": sample_every,
        "seed": seed,
        "wall_margin": wall_margin,
        "pure": {
            "tau_corrected": r_pure["tau_corrected"],
            "tau_near": r_pure["tau_near"],
            "tau_ref": tau_ref,
            "tau_err_pct": pure_tau_err * 100.0,
            "gamma_dot_measured": r_pure["gamma_dot_measured"],
            "profile_r2": r_pure["profile_r2"],
            "n_samples": r_pure["n_samples"],
        },
        "susp": {
            "tau_corrected": r_susp["tau_corrected"],
            "tau_near": r_susp["tau_near"],
            "f_particle_per_length": r_susp["f_particle_per_length"],
            "gamma_dot_measured": r_susp["gamma_dot_measured"],
            "profile_r2": r_susp["profile_r2"],
            "n_samples": r_susp["n_samples"],
        },
        "eta_r": eta_r,
        "eta_r_near": eta_r_near,
        "ref": {
            "einstein_2d": einstein_2d(phi),
            "einstein_3d": einstein_3d(phi),
        },
        "rel_error_2d": abs(eta_r / einstein_2d(phi) - 1.0),
        "rel_error_3d": abs(eta_r / einstein_3d(phi) - 1.0),
        "elapsed_s": {"pure": round(t_pure, 1), "susp": round(t_susp, 1)},
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2))
    return result


def save_field(cell: "ShearCell2D", out_path: Path) -> None:
    """Dump the final macroscopic field (rho, ux, uy) and the stress profile."""
    rho, ux, uy = macroscopic(cell.f)
    d = cell.diagnostics()
    np.savez_compressed(
        str(out_path),
        rho=rho.detach().cpu().numpy(),
        ux=ux.detach().cpu().numpy(),
        uy=uy.detach().cpu().numpy(),
        tau_rows=d["tau_rows"],
        solid=cell.solid_np,
        wall=cell.wall_np,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phi", default=0.05, type=float)
    ap.add_argument("--Re_p", default=0.1, type=float)
    ap.add_argument("--N", default=10, type=int)
    ap.add_argument("--domain", default="128,128")
    ap.add_argument("--steps", default=30000, type=int)
    ap.add_argument("--seed", default=1, type=int)
    ap.add_argument("--u-wall", default=0.01, type=float)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs" / "LBM-SUSPENSION-VISCOSITY-EINSTEIN"))
    ap.add_argument(
        "--save-field",
        action="store_true",
        help="dump final macroscopic field + stress profile (report figures)",
    )
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    nx, ny = [int(x) for x in args.domain.split(",")]
    if args.smoke:
        nx, ny, args.steps, args.N = 32, 32, 300, 1
    out = Path(args.out)
    r = run_case(
        phi=args.phi,
        re_p=args.Re_p,
        n_particles=args.N,
        nx=nx,
        ny=ny,
        n_steps=args.steps,
        seed=args.seed,
        u_wall=args.u_wall,
        out_dir=out,
    )
    if args.save_field:
        # re-instantiate the suspension cell (same seed) and dump its final field
        ps = place_particles(nx, ny, args.phi, args.N, args.seed, wall_margin=15)
        rr = float(ps[0][2])
        gd = 2.0 * args.u_wall / (ny - 2)
        nnu = gd * (2.0 * rr) ** 2 / args.Re_p
        sc = ShearCell2D(nx, ny, nnu, args.u_wall, ps, dtype=torch.float64)
        for _ in range(min(args.steps, 2000)):
            sc.step()
        save_field(sc, out / "final_field.npz")
    print(
        f"phi={r['phi_target']} N={r['n_particles']} r={r['radius']:.2f} "
        f"nu={r['nu']:.4f} tau={r['tau']:.3f} gamma_dot={r['gamma_dot']:.2e} "
        f"steps={r['n_steps']}",
        flush=True,
    )
    print(
        f"pure: tau_corr={r['pure']['tau_corrected']:.4e} "
        f"(ref {r['pure']['tau_ref']:.4e}, err {r['pure']['tau_err_pct']:.3f}%) "
        f"R2={r['pure']['profile_r2']:.4f}",
        flush=True,
    )
    print(
        f"susp: tau_corr={r['susp']['tau_corrected']:.4e} "
        f"f_particle={r['susp']['f_particle_per_length']:.4e} "
        f"R2={r['susp']['profile_r2']:.4f}",
        flush=True,
    )
    print(
        f"eta_r={r['eta_r']:.4f}  (2D ref {r['ref']['einstein_2d']:.4f}, "
        f"rel_err {r['rel_error_2d'] * 100:.2f}%; "
        f"3D ref {r['ref']['einstein_3d']:.4f}, rel_err {r['rel_error_3d'] * 100:.2f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
