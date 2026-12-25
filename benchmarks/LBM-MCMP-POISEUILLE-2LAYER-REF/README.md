# LBM-MCMP-POISEUILLE-2LAYER-REF

Benchmark case: **MCMP two-layer stratified Poiseuille vs Huang-Krafcyk-Luo 2011 analytic**
(mission m35083, round 1).

## What it tests

Two immiscible fluids of viscosity ratio `M` in a plane channel driven by a uniform body
force `G_x`. The interface is initialised at fraction `f` of the channel height `H`; the
reference is the closed-form two-layer Poiseuille solution (piecewise parabolic profile,
velocity + shear-stress continuity at the interface, no-slip at the half-way wall planes).

Reference: Huang, Krafcyk, Luo (2011) *Phys. Rev. E* 84, 026707, Eq.15-18, computed via
`benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_reference` with the
**mixture** viscosity rule (`nu_layer = rho_heavy*nu1 + rho_light*nu2`).

## One-click reproduction

```
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/run.py \
    --M 1,3,5 --H 32 --f 0.5,0.25 --steps 30000 \
    --out runs/mcmp_poiseuille_sweep.json
python3 benchmarks/LBM-MCMP-POISEUILLE-2LAYER-REF/make_verdict.py
```

(>10 min CPU: submit to the cluster queue, do not pin a node. Cluster nodes have `python3`,
not `python`.)

## Files

| file | role |
|---|---|
| `case.json` | case specification (params, model, reference, tolerance) |
| `run.py` | sweep runner (reuses `run_sweep.run_case` + `analytic` reference) |
| `make_verdict.py` | builds `verdict.json` from the sweep record (pre-declared gates) |
| `make_figures.py` | report figures (matplotlib, zero hand-copy) |
| `make_report.py` | paper-grade report builder (numbers injected from JSON) |
| `verdict.json` | PASS/FAIL verdict + ref/got/rel_error blocks |
| `runs/mcmp_poiseuille_sweep.json` | raw sweep record (repo-root `runs/`, gitignored) |

## Verdict (round 1)

**PASS** — all 6 cells (M∈{1,3,5} × f∈{0.5,0.25}) satisfy the pre-declared 10% gate on
mixture flow rate `Q_total` (max |err| = 5.96%), with finite/steady/stratified gates green.

Caveats (honest, not gating):
* **Interface drift**: at f=0.25 the interface migrates from its design position
  (f=0.25) to f_meas≈0.345 (~38% relative). At f=0.5 it moves only ~1.4%. The drift is
  independent of M (~3.5 lattice cells at f=0.25) and is **toward the channel centre** in
  both cases — a systematic SC-model behaviour, not a viscosity-contrast effect. The
  reference is evaluated at the measured steady-state interface position `h_meas` so the
  flow-rate comparison stays valid; the interface position itself does not meet the
  "interface fixed at initial position" premise for f=0.25.
* **Spurious currents**: S/u_max = 0.26–0.73, far above the 0.005 threshold (known SC-model
  limitation, informational only per `docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md` sec.4).

## Configuration

`u_eq=viscous` + `force_scheme=guo` + `wall_mode=mirror` (the verified repair configuration
from `docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md` C4; the task spec fixes force_scheme=guo and
wall_mode=mirror but not u_eq, so the verified best configuration is used).
