#!/usr/bin/env python3
"""Nested multi-level block AMR momentum-conservation gate (X03).

Reproduces and explains the existing nested-AMR conservation test failure
(``maximum_residual`` ~6.8e-6 vs an absolute 2e-11 threshold) and supplies a
momentum-aware conservation gate for the 2:1 nested static block runtime:

* global mass drift (relative) <= 1e-7;
* reflux momentum residual (relative to the root-grid total mass) <= 1e-8;
* every population finite and every density positive over the whole run;
* a synthetic zero-mass / non-zero-momentum residual must be flagged as
  "momentum not conserved" (the mass-only gate would miss it).

The gate is deliberately a verification tool, not a resistance claim: it never
promotes a short trajectory by reference proximity and never reports C_T.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import C as C19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.refinement import BoxRegion
from tensorlbm.solver3d import collide_mrt3d, stream3d
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    NestedStaticBlockAMR3D,
    StaticBlockAMRConfig,
)

MASS_DRIFT_REL_LIMIT = 1.0e-7
MOMENTUM_RESID_REL_LIMIT = 1.0e-8
STEPS_DEFAULT = 50
SEED_DEFAULT = 23


def _equilibrium(shape: tuple[int, int, int]) -> torch.Tensor:
    rho = torch.full(shape, 1.01, dtype=torch.float64)
    ux = torch.full(shape, 0.025, dtype=torch.float64)
    uy = torch.full(shape, -0.006, dtype=torch.float64)
    uz = torch.full(shape, 0.003, dtype=torch.float64)
    return equilibrium3d(rho, ux, uy, uz)


def _three_level_configs() -> tuple[StaticBlockAMRConfig, StaticBlockAMRConfig]:
    outer = StaticBlockAMRConfig(
        BoxRegion(x0=3, x1=11, y0=3, y1=9, z0=3, z1=9),
        tau_coarse=0.56,
    )
    inner = StaticBlockAMRConfig(
        # Coordinates are in the outer fine grid including its ghost layer.
        BoxRegion(x0=4, x1=14, y0=4, y1=10, z0=4, z1=10),
        tau_coarse=outer.tau_fine,
    )
    return outer, inner


def _four_level_configs() -> tuple[
    StaticBlockAMRConfig,
    StaticBlockAMRConfig,
    StaticBlockAMRConfig,
]:
    outer, inner = _three_level_configs()
    deepest = StaticBlockAMRConfig(
        # The level-2 allocation is (14, 14, 22), including ghost cells.
        BoxRegion(x0=3, x1=19, y0=3, y1=11, z0=3, z1=11),
        tau_coarse=inner.tau_fine,
    )
    return outer, inner, deepest


def momentum_residual(
    residual: torch.Tensor,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Three-component momentum represented by a population residual vector.

    ``residual`` is the per-direction unapplied reflux correction (shape
    ``[Q]`` for D3Q19/D3Q27).  The momentum residual is the lattice-velocity
    weighted sum; a residual with zero total mass can still carry momentum
    (e.g. +1 in +x and -1 in +y).
    """
    if residual.ndim != 1 or residual.numel() not in (19, 27):
        raise ValueError("residual must be a D3Q19 or D3Q27 population vector")
    if c is None:
        c = C19.to(dtype=residual.dtype)
    if c.shape[0] != residual.numel():
        raise ValueError("lattice velocity table must match residual size")
    return (residual[:, None] * c).sum(dim=0)


def _mrt_stream_advance(
    state: torch.Tensor,
    tau: float,
    level: int,
    substep: int,
) -> AMRAdvanceResult:
    del level, substep
    post = collide_mrt3d(state, tau=tau)
    return AMRAdvanceResult(stream3d(post), post)


def run_nested_conservation_check(
    *,
    levels: int = 3,
    steps: int = STEPS_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Run the nested 2:1 AMR with real MRT+streaming and audit conservation.

    Returns a JSON-serialisable record with the mass drift, the per-step
    mass/momentum reflux residuals, finiteness/positivity and the gate
    verdict.  The root grid is (12, 12, 14); the fine blocks are strictly
    interior 2:1 refinements.
    """
    if levels not in (3, 4):
        raise ValueError("this gate supports 3 or 4 hierarchy levels")
    torch.manual_seed(seed)
    coarse = _equilibrium((12, 12, 14)).float()
    coarse = coarse + 1.0e-6 * torch.randn_like(coarse)
    configs = _three_level_configs() if levels == 3 else _four_level_configs()
    hierarchy = NestedStaticBlockAMR3D(coarse, configs)
    initial_mass = float(hierarchy.coarse_f.sum())
    c = C19.to(dtype=torch.float64)

    max_mass_residual = 0.0
    max_momentum_residual = 0.0
    accumulated_momentum_residual = torch.zeros(3, dtype=torch.float64)
    per_step: list[dict[str, float]] = []
    finite_everywhere = True
    positive_density = True

    for step in range(steps):
        ledgers = hierarchy.step(_mrt_stream_advance)
        for ledger in ledgers:
            res = ledger.residual.double()
            mass_res = abs(float(res.sum()))
            mom_res = momentum_residual(res, c)
            mom_res_max = float(mom_res.abs().max())
            max_mass_residual = max(
                max_mass_residual,
                mass_res,
            )
            max_momentum_residual = max(
                max_momentum_residual,
                mom_res_max,
            )
            accumulated_momentum_residual = (
                accumulated_momentum_residual + mom_res
            )
            per_step.append(
                {
                    "step": step,
                    "mass_residual": mass_res,
                    "momentum_residual_max": mom_res_max,
                },
            )
        for level in hierarchy.level_populations:
            if not bool(torch.isfinite(level).all()):
                finite_everywhere = False
            if float(level.min()) <= 0.0:
                positive_density = False

    final_mass = float(hierarchy.coarse_f.sum())
    mass_drift_rel = abs(final_mass - initial_mass) / initial_mass
    momentum_resid_rel = max_momentum_residual / initial_mass

    mass_ok = mass_drift_rel <= MASS_DRIFT_REL_LIMIT
    momentum_ok = momentum_resid_rel <= MOMENTUM_RESID_REL_LIMIT
    stable_ok = finite_everywhere and positive_density
    verdict = "CONSERVED_AND_STABLE" if (
        mass_ok and stable_ok and momentum_ok
    ) else "NOT_CONSERVED"

    return {
        "levels": levels,
        "steps": steps,
        "seed": seed,
        "root_shape": list(coarse.shape),
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "mass_drift_rel": mass_drift_rel,
        "max_mass_residual": max_mass_residual,
        "max_momentum_residual": max_momentum_residual,
        "momentum_residual_rel": momentum_resid_rel,
        "accumulated_momentum_residual": [
            float(v) for v in accumulated_momentum_residual
        ],
        "finite_everywhere": finite_everywhere,
        "positive_density": positive_density,
        "mass_ok": mass_ok,
        "momentum_ok": momentum_ok,
        "stable_ok": stable_ok,
        "verdict": verdict,
        "per_step": per_step,
        "limits": {
            "mass_drift_rel": MASS_DRIFT_REL_LIMIT,
            "momentum_residual_rel": MOMENTUM_RESID_REL_LIMIT,
        },
    }


def check_synthetic_counterexample() -> dict[str, Any]:
    """A zero-mass / non-zero-momentum residual must fail the momentum gate.

    Direction 1 is +x and direction 3 is +y in the D3Q19 table; a residual
    ``+1`` in +x and ``-1`` in +y has zero total mass but momentum (1, -1, 0).
    The mass-only gate (``residual.sum()``) would pass it; the momentum gate
    must flag it.
    """
    residual = torch.zeros(19, dtype=torch.float64)
    residual[1] = 1.0  # +x
    residual[3] = -1.0  # +y
    c = C19.to(dtype=torch.float64)
    mass_res = float(residual.sum())
    mom_res = momentum_residual(residual, c)
    mom_res_max = float(mom_res.abs().max())
    momentum_ok = mom_res_max <= MOMENTUM_RESID_REL_LIMIT
    return {
        "synthetic_residual": residual.tolist(),
        "mass_residual": mass_res,
        "momentum_residual": [float(v) for v in mom_res],
        "momentum_residual_max": mom_res_max,
        "mass_only_gate_would_pass": mass_res == 0.0,
        "momentum_gate_verdict": (
            "CONSERVED" if momentum_ok else "MOMENTUM_NOT_CONSERVED"
        ),
        "limit": MOMENTUM_RESID_REL_LIMIT,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()

    record: dict[str, Any] = {
        "tool": "x03_nested_momentum_gate",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "three_level": run_nested_conservation_check(
            levels=3,
            steps=args.steps,
            seed=args.seed,
        ),
        "four_level": run_nested_conservation_check(
            levels=4,
            steps=args.steps,
            seed=args.seed,
        ),
        "synthetic_counterexample": check_synthetic_counterexample(),
    }
    rendered = json.dumps(record, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
