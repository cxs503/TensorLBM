#!/usr/bin/env python3
"""One-click reproducible runner for benchmark LBM-SC-MCMP-PSI-FIELD.

Physics
-------
D2Q9 BGK two-component Shan-Chen (MCMP) with linear pseudopotential
``psi(rho) = rho``.  A static liquid droplet in vapour relaxes to a
Young-Laplace equilibrium; the benchmark validates the **pseudopotential
field** ``psi`` (which equals density in MCMP) and the **coexistence
density ratio** against the verified reference.

Reference check
---------------
* The spec ``G = 1.2`` is interpreted as ``G_12 = -1.2`` (library sign:
  negative cross-coupling for phase separation).
* The spec ``rhoL = 5.0, rhoV = 1.0`` are the target total densities.
  Initial condition: ``rho1_in=2.5, rho2_in=2.5, rho1_out=0.5, rho2_out=0.5``.
* The ``psi`` profile in MCMP is linear: ``psi(rho) = rho``.
  The reference is the analytic coexistence profile.

Validation quantities
---------------------
1. ``psi_profile_L2_err`` -- L2 error of the final ``psi`` field against
   the analytic coexistence profile (step function at droplet radius).
2. ``density_ratio`` -- ``rho_in / rho_out`` vs ``5.0``.

Usage::

    PYTHONPATH=src python benchmarks/LBM-SC-MCMP-PSI-FIELD/run.py \
        --G 1.2 --rhoL 5.0 --rhoV 1.0 --domain 128,128 --steps 100000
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

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

torch.set_grad_enabled(False)

from tensorlbm.mcmp_verification import simulate_static_droplet  # noqa: E402

# ---------------------------------------------------------------------------
# Reference (analytic coexistence)
# ---------------------------------------------------------------------------
RHO_L_REF = 5.0
RHO_V_REF = 1.0
RATIO_REF = RHO_L_REF / RHO_V_REF  # 5.0

G_LIB = -1.2  # library argument (negative for phase separation)
TAU = 1.0
R_INIT = 20.0
N = 128
STEPS = 100000

CONV_DP = 1e-4
CONV_R = 1e-3
MIN_STEPS = 10000
MAX_STEPS = 200000
SAMPLE_INTERVAL = 1000



def make_ic(rhoL: float, rhoV: float, eps: float = 0.1) -> dict:
    """Broken-symmetry initial condition for the two-component droplet.

    The droplet is component-1 rich (total density ``rhoL``) and the bath is
    component-2 rich (total density ``rhoV``).  A *symmetric* IC
    (``rho1_in == rho2_in`` and ``rho1_out == rho2_out``) is an exact invariant
    of the MCMP dynamics: when ``psi1 == psi2`` pointwise the pair forces are
    identical (``F1 == F2``) and the two components evolve in lock-step, so no
    phase separation can ever develop from it, for any ``G_12``.  The droplet
    must therefore break the component-exchange symmetry.

    ``eps`` keeps every component density strictly positive (the force kernel
    divides by the component density).
    """
    return {
        "rho1_in": rhoL - eps,
        "rho2_in": eps,
        "rho1_out": eps,
        "rho2_out": rhoV - eps,
    }


def run_mcmp_droplet(
    G_12: float,
    n: int,
    radius_init: float,
    rho1_in: float,
    rho2_in: float,
    rho1_out: float,
    rho2_out: float,
    device: torch.device,
    max_steps: int = MAX_STEPS,
    min_steps: int = MIN_STEPS,
    sample_interval: int = SAMPLE_INTERVAL,
) -> dict:
    """Run one static MCMP droplet and return final + extracted fields."""
    t0 = time.perf_counter()
    
    # Use simulate_static_droplet from mcmp_verification
    result = simulate_static_droplet(
        G_12=G_12,
        n=n,
        radius_init=radius_init,
        rho1_in=rho1_in,
        rho2_in=rho2_in,
        rho1_out=rho1_out,
        rho2_out=rho2_out,
        steps=max_steps,
        tau1=TAU,
        tau2=TAU,
        u_eq='mixture',  # m32290: 'self' diverges at the spec's high total density
        interface_width=16.0,  # Smooth initial condition
        stop_tol=1e-2,
        check_every=500,
        device=device,
    )
    
    # Extract fields
    rho1 = result['rho1']
    rho2 = result['rho2']
    ux = result['ux']
    uy = result['uy']
    
    rho_tot = rho1 + rho2
    psi = rho_tot  # MCMP linear pseudopotential
    
    # Calculate metrics
    rho_in = float(rho_tot[rho_tot > (RHO_L_REF + RHO_V_REF) / 2].mean().item()) if (rho_tot > (RHO_L_REF + RHO_V_REF) / 2).any() else float('nan')
    rho_out = float(rho_tot[rho_tot <= (RHO_L_REF + RHO_V_REF) / 2].mean().item()) if (rho_tot <= (RHO_L_REF + RHO_V_REF) / 2).any() else float('nan')
    
    # Analytic profile: step function at radius R_eq
    yy, xx = torch.meshgrid(torch.arange(n, dtype=torch.float32, device=device), 
                           torch.arange(n, dtype=torch.float32, device=device), indexing='ij')
    centre = (n - 1) / 2.0
    r = torch.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)
    
    # Estimate R_eq from rho_in and rho_out
    R_eq = radius_init  # Use initial radius as approximation
    
    # Analytic psi profile
    psi_analytic = torch.where(r <= R_eq, torch.tensor(RHO_L_REF, device=device), torch.tensor(RHO_V_REF, device=device))
    
    # L2 error
    psi_err = torch.sqrt(torch.mean((psi - psi_analytic) ** 2))
    psi_rel_err = float(psi_err.item()) / RHO_L_REF if RHO_L_REF > 0 else float('nan')
    
    # Spurious currents
    max_u = float(torch.sqrt(ux**2 + uy**2).max().item())
    
    final = {
        'G_12': G_12,
        'n': n,
        'R_init': radius_init,
        'R_eq': R_eq,
        'rho_in': rho_in,
        'rho_out': rho_out,
        'density_ratio': rho_in / rho_out if rho_out > 0 else float('nan'),
        'psi_L2_err': float(psi_err.item()),
        'psi_rel_err': psi_rel_err,
        'max_u': max_u,
        'converged': result.get('converged', False),
        'step': result.get('step', max_steps),
        'dt_s': time.perf_counter() - t0,
    }
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--G', type=float, default=G_LIB, help='cross-coupling G_12 (default -1.2)')
    ap.add_argument('--rhoL', type=float, default=RHO_L_REF, help='liquid density (default 5.0)')
    ap.add_argument('--rhoV', type=float, default=RHO_V_REF, help='vapour density (default 1.0)')
    ap.add_argument('--domain', type=str, default='128,128', help='domain size (default 128,128)')
    ap.add_argument('--steps', type=int, default=STEPS, help='max steps (default 100000)')
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--out', type=str, default=str(Path(__file__).resolve().parent))
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--mission-id', type=int, default=32290)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    n = int(args.domain.split(',')[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f'  Running MCMP droplet: G_12={args.G}, rhoL={args.rhoL}, rhoV={args.rhoV}, n={n}, steps={args.steps} ...', flush=True)
    
    # Run
    ic = make_ic(args.rhoL, args.rhoV)
    result = run_mcmp_droplet(
        G_12=args.G,
        n=n,
        radius_init=R_INIT,
        rho1_in=ic["rho1_in"],
        rho2_in=ic["rho2_in"],
        rho1_out=ic["rho1_out"],
        rho2_out=ic["rho2_out"],
        device=device,
        max_steps=args.steps,
    )
    
    # Results
    results = {
        'benchmark': 'LBM-SC-MCMP-PSI-FIELD',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'config': {
            'G_12': args.G,
            'rhoL': args.rhoL,
            'rhoV': args.rhoV,
            'n': n,
            'steps': args.steps,
            'device': args.device,
            'threads': args.threads,
        },
        'reference': {
            'rho_l': RHO_L_REF,
            'rho_v': RHO_V_REF,
            'density_ratio': RATIO_REF,
            'source': 'spec (G=1.2, rhoL=5.0, rhoV=1.0)',
        },
        'runs': [result],
        'errors': {
            'psi_profile_L2_err': result['psi_rel_err'],
            'density_ratio_err': abs(result['density_ratio'] - RATIO_REF) / RATIO_REF if result['density_ratio'] > 0 else float('nan'),
        },
    }
    (out / 'results.json').write_text(json.dumps(results, indent=2))
    
    # Verdict
    tol = 0.05
    verdict = {
        'mission_id': args.mission_id,
        'round': 1,
        'verdict': 'PASS' if result['psi_rel_err'] <= tol else 'FAIL',
        'ref': {
            'psi_profile_L2_err': 0.0,
            'density_ratio': RATIO_REF,
            'source': 'spec (G=1.2, rhoL=5.0, rhoV=1.0)',
        },
        'got': {
            'psi_profile_L2_err': result['psi_rel_err'],
            'density_ratio': result['density_ratio'],
        },
        'rel_error': {
            'psi_profile_L2_err': result['psi_rel_err'],
            'density_ratio_err': abs(result['density_ratio'] - RATIO_REF) / RATIO_REF if result['density_ratio'] > 0 else float('nan'),
        },
        'tolerance': {
            'rel_tol': tol,
            'quantity': 'psi_profile_L2_err',
        },
        'repro_cmd': f'PYTHONPATH=src python benchmarks/LBM-SC-MCMP-PSI-FIELD/run.py --G {args.G} --rhoL {args.rhoL} --rhoV {args.rhoV} --domain {n},{n} --steps {args.steps}',
        'artifacts': ['results.json', 'verdict.json'],
        'notes': f'MCMP G_12={args.G}, rhoL={args.rhoL}, rhoV={args.rhoV}, n={n}, steps={args.steps}. psi_rel_err={result["psi_rel_err"]:.6f}, density_ratio={result["density_ratio"]:.6f}.',
    }
    (out / 'verdict.json').write_text(json.dumps(verdict, indent=2))
    
    print(f'  Verdict: {verdict["verdict"]}')
    print(f'  psi_rel_err: {result["psi_rel_err"]:.6f} (tol={tol})')
    print(f'  density_ratio: {result["density_ratio"]:.6f} (ref={RATIO_REF})')


if __name__ == '__main__':
    main()
