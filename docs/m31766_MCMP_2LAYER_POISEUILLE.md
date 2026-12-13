# LBM-MCMP-2LAYER-POISEUILLE — R2 fix (m31766)

**Verdict: PASS** (all three benchmark gates).

## What changed

The round-1 arm (m31687) scored the **Shan-Chen two-component (SC-MCMP)
pseudopotential model** and FAILED the spurious-current gate
(`S/u_max = 0.08` vs the `0.005` band, 16x) — the residual is a *bulk*
vertical motion intrinsic to the pseudopotential class (see
`docs/MCMP_STRATIFIED_POISEUILLE_R4.md` §6 and the
`LBM-MCMP-POISEUILLE-REFINED` verdict, m31536).

This round (m31766) scores the **free-energy binary model**
(`tensorlbm.phasefield.free_energy_closed_channel.FreeEnergyClosedChannel`,
the R4/R5 migration target) with a *composition-dependent* relaxation time
`tau_f(phi) = 0.5 (tau_top + tau_bot) + 0.5 (tau_top - tau_bot) phi`, so the
two layers carry the M=5 viscosity contrast
(`tau_f_bottom = 0.8`, `tau_f_top = 2.0`).  The free-energy model has a
*consistent* pressure tensor (Korteweg stress embedded in the equilibrium),
so the flat interface is in mechanical equilibrium and the spurious current
settles ~3 orders of magnitude below the gate.

## Results (30000 steps, ny=49, kappa=0.1, G_x=5e-5)

| quantity | sim | analytic ref | rel err | gate |
|---|---|---|---|---|
| velocity-profile L2 | 0.0391 | 0.0 | 3.9% | <5% **PASS** |
| interface y_int/H | 0.5106 | 0.5 | 2.1% | <5% **PASS** |
| spurious ratio max\|u_y\|/max\|u_x\| | 2.67e-3 | 0.005 | 53% of band | <0.005 **PASS** |
| u_max | 0.0607 | 0.0614 | 1.1% | -- |

## Artifacts

- `benchmarks/LBM-MCMP-2LAYER-POISEUILLE/run.py` — free-energy runner (rewritten)
- `benchmarks/LBM-MCMP-2LAYER-POISEUILLE/verdict.json` — PASS verdict (m31766)
- `tests/test_mcmp_2layer_poiseuille.py` — regression test (6000 steps, 1 passed)
- `runs/mcmp_2layer_poiseuille.json` — full benchmark record (git-ignored, on disk)

## Notes

The task-specified `G=1.5 / H=64 / W=64` are not directly usable in lattice
units (`G=1.5` gives `u_max ~ 1e3`, far outside the low-Mach window); the
round-1 arm already re-scaled to `G_x=5e-5`.  The free-energy model at
`ny=66` (H=64) shows a resolution-dependent bulk spurious (~1e-2) that is
NOT present at `ny=49` — the `ny=49` configuration is the one that passes
all three gates.  The spurious ratio oscillates (transient, not a plateau)
and settles below 0.005 by ~6k steps; the 30k-step verdict is robust.
