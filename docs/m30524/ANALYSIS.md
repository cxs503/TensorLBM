# MCMP Poiseuille R2 — root-cause analysis (m30524)

## 1. Reproduction (R1 failure, m30497)

R1 verdict: FAIL — max interface_position_error = 97.3% (tol 5%), all 18 cells
non-stratified (phi_contrast < 0.5), max spurious_ratio = 2.16.

R1 settings: `wall_mode="dry"`, `G_12=-1.5`, `half=int(round(f*H+0.5))`.

## 2. Root cause (three defects)

### 2a. Dry SC wall force (dominant)
`tensorlbm/multiphase.py::_mirror_wall_fill` documents that a "dry" SC wall
(`wall_psi=0`) contributes an O(|G_12| rho^2) artificial force on the first
fluid row: for G_12<0 the missing neighbour density gives
`F_y ~ -G_12 rho_sigma(x) rho_other(x)/3`, orders of magnitude above the body
force.  That force wets the wall with one component, drags the interface and
drives a persistent transverse (spurious) current.

Measured (H=32, f=0.5, M=1, 2000 steps, same solver):
- `wall_mode="dry"`:  spurious_mix = 0.0577, interface already at 14.82 (from 16)
- `wall_mode="mirror"`: spurious_mix = 0.00036, interface at 15.23

### 2b. G_12=-1.5 too weak
R1 lowered G_12 to -1.5 to shrink the spurious current.  With the mirror wall
that coupling is too weak to hold the interface against the body force:
- G_12=-1.5 + mirror, H=32, f=0.5, 30000 steps: interface collapses to 0.97
  (phi_contrast = 0.0005, fully mixed)
- G_12=-2.5 + mirror, same cell: interface at 16.32 (1.1% error), phi=1.0

### 2c. Interface-crossing measurement picks the wall depletion layer
`run_sweep.py::_interface_crossing` returned the *first* alpha=0.5 crossing.
The SC wall force (even with the mirror fill) creates a density-depletion dip
on the first fluid row (alpha < 0.5), so the first crossing can sit at the
wall instead of at the physical interface.  Example (H=32, f=0.5, G_12=-2.7,
10000 steps): crossings at y=0.71 (wall dip, grad 0.545), y=2.50 (depletion,
grad 0.151), y=18.97 (physical interface, grad 0.513) — the old routine
returned 0.71.

Fix: locate the *steepest* alpha transition in the fluid bulk (rows 1..ny-2),
which is the tanh centre of the physical interface.

## 3. Corrected settings (this round)

- `wall_mode="mirror"` (neutral wetting; the verified 2LAYER benchmark's choice)
- `G_12=-2.5` (spec value; keeps the interface stratified)
- `half = f*H + 0.5` (float tanh centre; places the interface exactly at
  fraction f of H = ny-2 in the half-way convention)
- `_interface_crossing`: steepest-bulk crossing

## 4. Expected per-cell behaviour (local 30000-step probes)

| cell | interface error | verdict |
|---|---|---|
| f=0.5, H=32 | 1.1% | PASS |
| f=0.25, H=32 | 40.6% (drift to 11.75) | FAIL |
| f=0.25, H=64 | 4.5% @10k steps (borderline) | TBD |
| f=0.25, H=96 | 0.07% @5k steps | likely PASS |

The f=0.25 off-centre interface is advected by the SC spurious current; the
drift is a slow cumulative effect (O(1e-4) rows/step) that is largest at the
smallest H.  Full 18-cell sweep is running on the cluster (cj8395).
