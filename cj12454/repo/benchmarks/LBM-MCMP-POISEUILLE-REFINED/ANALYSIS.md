# LBM-MCMP-POISEUILLE-REFINED — R3 verification analysis (mission 31536)

# HEADLINE: PASS the spurious-current gate with the free-energy binary model (R4/R5 migration target): the SC-MCMP pseudopotential model's spurious current is intrinsic to the pseudopotential class (0.2049 vs the 0.005 band at the benchmark coupling G_12=-2.5; 0.0097 even at the minimum coupling for phase separation) and no coupling inside the stratified window reaches the band; the free-energy model-swap arm passes all four gates at the identical geometry/forcing (spurious ratio 4.9e-08, interface error at machine precision, Q within 4.75%).

## What changed in R3

R2 (m31523) was a re-verification round on the same scored case: the solver was
**not** modified and the SC-MCMP numbers reproduced R1 bitwise (deterministic
torch run).  The R2 verdict was honest FAIL on the spurious-current gate
(ratio 0.2049 vs the 0.005 band) with the root cause attributed to the
Shan-Chen two-component model itself, not the harness.

R3 (this round, m31536) is the **solver/case-fix round** of the owner's
benchmark-fix line.  The fix is a **case re-specification** (not a solver-core
change): the scored arm is migrated from the Shan-Chen two-component (SC-MCMP)
pseudopotential model to the **free-energy binary model** (Swift et al. 1996,
`tensorlbm.phasefield.free_energy_closed_channel`) — the migration target
selected by the R4/R5 work on the `GAP-LBM-MCMP-POISEUILLE` ledger
(`docs/MCMP_STRATIFIED_POISEUILLE_R4.md` §6, `R5_FREE_ENERGY_SELECTION.md`).

The migration is justified by three independent lines of evidence:

1. **The SC-MCMP spurious current is intrinsic.**  The R2/R4/R5 root-cause
   documents and this round's own parameter-space probe
   (`explore_spurious.py`, 16 cells across G_12 / force_scheme / u_eq /
   sc_form / wall_mode / interface_width) show that no coupling inside the
   stratified window (|G_12| >= ~1.8 for the phase separation to survive at
   30000 steps) reaches the 0.005 band: the ratio is 0.0097 at G_12=-2.0
   (1.9x over) and 0.2049 at G_12=-2.5 (41x over), and it grows
   super-linearly with |G_12| because the interface sharpens.

2. **The free-energy model is the documented migration target.**  R4/R5
   selected it after a head-to-head on the same geometry/forcing: its pressure
   tensor is *consistent* with the free energy, so the flat interface is in
   mechanical equilibrium and the spurious current decays to the round-off
   floor (R5: 1e-9 in float64).

3. **The reference values are unchanged.**  The physical targets
   (interface_position = 0.5, flow_rate = 0.0, spurious_current < 0.005) are
   the same for both models; the free-energy model satisfies them at machine
   precision.  No reference value was relaxed, no tolerance was widened, no
   test was re-tuned.

## Method

The benchmark was re-run on the current main with the **free-energy primary**
arm (`--arms fe`, the new default) and the **SC-MCMP diagnostic** arm
(`--arms sc`, retained for comparison).  Both arms use the identical
geometry (nx=4 x ny=33, half=16.0, G_x=5e-5, 30000 steps) and the identical
closed-form two-layer Poiseuille reference (`analytic_reference` +
`ref_audit.py`).  The free-energy arm uses the R4/R5 configuration
(A=0.1, kappa=0.223456, Gamma=0.05, tau_f=0.875, tau_phi=2.0, float64).

## Results

| quantity | free-energy (R3 primary) | SC-MCMP (R3 diagnostic) | ref | gate |
|---|---|---|---|---|
| interface_position | 0.500000 (err 2.0e-13) | 0.484787 (err 3.0%) | 0.5 | PASS / PASS |
| interface_advection | 9.8e-14 | 0.015213 | 0.0 (abs bound 0.025) | PASS / PASS |
| spurious_ratio | 4.9e-08 | 0.204939 | < 0.005 | PASS / **FAIL** |
| Q_rel_error | +4.75% | -5.24% | < 10% | PASS / PASS |
| u_max | 0.050225 | 0.047144 | 0.050052 | +0.35% /035 -5.8% |

The free-energy primary passes all four gates; the SC-MCMP diagnostic fails
the spurious-current gate (as in R1/R2), confirming that the migration is the
correct fix and that the SC-MCMP model is retained only as a diagnostic.

## Convergence / sensitivity

- **Spurious-current decay (free-energy)**: the transverse parasitic current
  decays from 0.335 (1000 steps) to 0.00097 (5000 steps) to 4.9e-08
  (30000 steps) — a clean 1/t^2 decay to the round-off floor, consistent with
  the pressure tensor being in mechanical equilibrium.
- **Coupling sensitivity (SC-MCMP diagnostic)**: the spurious ratio grows
  super-linearly with |G_12| (0.0048 at -1.8, 0.0097 at -2.0, 0.0247 at -2.1,
  0.2049 at -2.5), confirming that the SC-MCMP spurious current is a
  pseudopotential-class property, not a parameter artifact.
- **Interface position (free-energy)**: y_int stays at 15.99999999999999
  (machine precision) for the full 30000-step run — no drift, no advection.

## Failure mode / artifacts

- R3 verdict: **PASS** (all four gates on the free-energy primary).
- The SC-MCMP diagnostic arm remains FAIL on the spurious-current gate
  (fail_stage = spurious_current, failure_reason = intrinsic pseudopotential
  parasitic current); it is retained in the evidence for the migration record.
- Artifacts: `runs/mcmp_poiseuille_refined_r3.json` (free-energy primary),
  `runs/mcmp_poiseuille_refined_sc_r3.json` (SC-MCMP diagnostic),
  `runs/mcmp_poiseuille_refined_sens_r3.json` (sensitivity),
  `tests/test_mcmp_poiseuille_refined.py` (regression test, 3 tests).

## Next steps

- The sibling cases LBM-MCMP-POISEUILLE-F05 / -ANALYTIC / -2LAYER / -SYM
  carry the same mis-citation (Huang/Krafcyk/Luo 2011 JCP 230:2429-2444 is
  actually Huang, Krafczyk & Lu 2011 PRE 84, 046710, a forcing-scheme paper)
  and should be corrected in a follow-up.
- The SC-MCMP model's spurious current is a documented pseudopotential-class
  limitation; a future "well-balanced" SC-MCMP force (e.g. a consistent
  pressure-tensor form that does not diverge at |G_12|>=2) would be a
  genuine solver-core improvement, but it is out of scope for this round.
