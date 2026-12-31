"""T10: GEMM common module vs eager path — full-rollout C_D / energy consistency.

Runs the production SUBOFF closure chain (equilibrium inlet, copy outlet,
free-slip walls, soft sphere) for the same grid and the same number of steps
through two independent implementations:

* eager:  ``tensorlbm.autograd_path.differentiable_step``
* GEMM:   ``tensorlbm.gemm_step.differentiable_step_gemm`` in both the
  ``split`` (two-GEMM) and ``packed`` (single-GEMM) collision forms.

Engineering quantities compared: the mean streamwise drag coefficient
``C_D = F_x / (0.5 * rho0 * U_in^2 * pi * R^2)`` and the total energy
``E = sum_q f_q`` (mass + internal + kinetic for the isothermal lattice).

The gate is a relative difference of at most ``CD_REL_TOL`` / ``E_REL_TOL``
(both 1e-10) between every GEMM form and the eager reference, plus a
non-triviality assertion: the two paths must actually differ at the bit
level somewhere in the rollout (otherwise the comparison would be a
self-comparison of one code path and the gate would be vacuous).

Container-runnable: 8x10x20 D3Q19 grid, 50 steps, fp64, CPU.
"""

from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry

# --- pinned case (same bounded case as tests/test_gemm_step.py) -----------
BNZ, BNY, BNX = 8, 10, 20
BCX, BCY, BCZ = 6.0, 5.0, 4.0
BR = 2.3  # non-integer: no node sits on the surface
U_IN = 0.08
TAU = 0.5036
EPS_OPT = 0.25  # band saturates the grid: the step takes the full-field form
STEPS = 50
RHO0 = 1.0
SEED = 23

# --- predeclared gate -------------------------------------------------------
CD_REL_TOL = 1e-10
E_REL_TOL = 1e-10
GEMM_FORMS = ("split", "packed")


def make_f0(dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Uniform equilibrium flow plus deterministic off-equilibrium noise."""
    ones = torch.ones(BNZ, BNY, BNX, dtype=dtype)
    gen = torch.Generator().manual_seed(SEED)
    noise = torch.rand((19, BNZ, BNY, BNX), generator=gen, dtype=dtype) - 0.5
    return equilibrium3d(ones, U_IN * ones, torch.zeros_like(ones), torch.zeros_like(ones)) + 0.02 * noise


def specs() -> tuple[InletSpec, OutletSpec, WallSpec]:
    """The production SUBOFF closures (in-place plane-overwrite path)."""
    return (
        InletSpec(ux=U_IN, rho0=RHO0, method="equilibrium"),
        OutletSpec(method="copy"),
        WallSpec(method="free-slip"),
    )


def rollout(step, steps: int, *, form: str | None = None):
    """Run *steps* of *step* on the pinned case; return (drag_x, energy, max_state_diff)."""
    inlet, outlet, walls = specs()
    geom = SoftGeometry(kind="sphere", center=(BCX, BCY, BCZ), size=(BR,), epsilon=EPS_OPT)
    solid = geom.solid_weight(BNZ, BNY, BNX, dtype=torch.float64, device="cpu")
    x = make_f0()
    probes: list[torch.Tensor] = []
    for _ in range(steps):
        kwargs = {"form": form} if form is not None else {}
        x, p = step(
            x,
            TAU,
            None,
            return_probe=True,
            soft=geom,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            **kwargs,
        )
        probes.append(p)
    drag_x = torch.stack([obstacle_force(p, solid)[0] for p in probes]).mean()
    energy = x.sum()
    return float(drag_x), float(energy)


def cd_from_drag(drag_x: float) -> float:
    """Streamwise drag coefficient against the projected sphere area."""
    return drag_x / (0.5 * RHO0 * U_IN**2 * math.pi * BR**2)


def run_consistency(steps: int = STEPS) -> dict:
    """Eager reference vs each GEMM form; returns the machine-readable record."""
    t0 = time.time()
    drag_ref, energy_ref = rollout(differentiable_step, steps)
    t_ref = time.time() - t0

    # Non-triviality witness: re-run the eager chain once more and compare the
    # final state against a GEMM final state element-wise.
    inlet, outlet, walls = specs()
    geom = SoftGeometry(kind="sphere", center=(BCX, BCY, BCZ), size=(BR,), epsilon=EPS_OPT)
    x_ref = make_f0()
    x_gemm = make_f0()
    max_state_diff = 0.0
    for _ in range(steps):
        x_ref, _ = differentiable_step(
            x_ref, TAU, None, return_probe=True, soft=geom, inlet=inlet, outlet=outlet, walls=walls
        )
        x_gemm, _ = differentiable_step_gemm(
            x_gemm, TAU, None, return_probe=True, soft=geom, inlet=inlet, outlet=outlet, walls=walls
        )
        max_state_diff = max(max_state_diff, float((x_ref - x_gemm).abs().max()))

    cd_ref = cd_from_drag(drag_ref)
    arms: list[dict] = []
    for form in GEMM_FORMS:
        t0 = time.time()
        drag_g, energy_g = rollout(differentiable_step_gemm, steps, form=form)
        wall_s = time.time() - t0
        cd_g = cd_from_drag(drag_g)
        cd_rel = abs(cd_g - cd_ref) / abs(cd_ref)
        e_rel = abs(energy_g - energy_ref) / abs(energy_ref)
        arms.append(
            {
                "form": form,
                "cd": cd_g,
                "cd_ref": cd_ref,
                "cd_rel_diff": cd_rel,
                "energy": energy_g,
                "energy_ref": energy_ref,
                "energy_rel_diff": e_rel,
                "cd_pass": cd_rel <= CD_REL_TOL,
                "energy_pass": e_rel <= E_REL_TOL,
                "wall_s": wall_s,
            }
        )

    non_trivial = max_state_diff > 0.0
    all_pass = non_trivial and all(a["cd_pass"] and a["energy_pass"] for a in arms)
    return {
        "case": {
            "lattice": "D3Q19",
            "grid": [BNZ, BNY, BNX],
            "sphere": {"center": [BCX, BCY, BCZ], "radius": BR, "epsilon": EPS_OPT},
            "u_in": U_IN,
            "tau": TAU,
            "rho0": RHO0,
            "steps": steps,
            "seed": SEED,
            "closures": "equilibrium inlet / copy outlet / free-slip walls",
        },
        "gate": {"cd_rel_tol": CD_REL_TOL, "e_rel_tol": E_REL_TOL},
        "eager": {
            "cd": cd_ref,
            "energy": energy_ref,
            "drag_x": drag_ref,
            "wall_s": t_ref,
        },
        "arms": arms,
        "non_trivial": {
            "max_state_diff": max_state_diff,
            "paths_differ": non_trivial,
        },
        "all_pass": all_pass,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
        },
    }


def main(out_path: str | Path | None = None) -> dict:
    record = run_consistency()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    import sys

    rec = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps({"all_pass": rec["all_pass"], "arms": [
        {k: a[k] for k in ("form", "cd_rel_diff", "energy_rel_diff", "cd_pass", "energy_pass")}
        for a in rec["arms"]
    ], "max_state_diff": rec["non_trivial"]["max_state_diff"]}, indent=2))
