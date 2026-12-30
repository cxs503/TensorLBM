# X255 — SUBOFF D3Q19 vs D3Q27 lattice C_T sensitivity (theme T01)

**Status: EXPLORATORY (prereg written post-hoc; container micro-runs only; not
protocol-stationary).** Lane X255, scenario `suboff`, serves `pending-card`
(SUBOFF main-anchor C_T deviation from experiment — lattice choice is a
configuration dimension of the confirmation run).

## 1. Case

DARPA SUBOFF bare hull (AFF-1 / S0), analytic mask from
`tensorlbm.suboff_cad` (L/D = 8.57, S_analytic wetted-area normalization).
Re = 1000, Ma = 0.06 (u_in = Ma/sqrt(3) = 0.03464 lattice units), BGK
single-relaxation, half-way bounce-back wall, far-field inlet/outlet. Two
resolutions: L = 30 (grid 180x65x65 = 760,500 cells, hull D = 3.50 cells) and
L = 40 (grid 240x85x85 = 1,734,000 cells, hull D = 4.67 cells).

## 2. Method

One self-contained, **lattice-symmetric** runner
(`tools/suboff_accuracy/x255_lattice_sensitivity.py`). Both arms share the
analytic bare-hull mask, the control-volume force observer
(`tensorlbm.control_volume_force.observe_control_volume_force`), the analytic
wetted-area normalization, the half-way bounce-back wall, the far-field BC and
the same BGK formula `f_post = f + (f_eq - f)/tau` evaluated with each
lattice's own equilibrium and macroscopic moments. Only the lattice direction
tables / weights / opposite map, the equilibrium, the macroscopic moments and
the streaming differ between the D3Q19 and D3Q27 arms. This isolates the
lattice choice from any collision-implementation difference. C_T is the mean
of `F_x / (0.5 u_in^2 S_analytic)` over the post-warmup sampling window
(warmup = 25% of steps, sample every 5 steps). Stationarity is assessed with
`tensorlbm.force_convergence.assess_force_stationarity` (protocol section 4
thresholds). The comparison
(`tools/suboff_accuracy/x255_compare.py`) reads the four run JSONs and emits
the table below with zero hand-copy.

## 3. Result

| L | steps | cells | D_lat | C_T D3Q19 | C_T D3Q27 | rel (27 vs 19) |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 200 | 760500 | 3.50 | 0.10220 | 0.10546 | **+3.19%** |
| 40 | 80  | 1734000 | 4.67 | 0.13305 | 0.12017 | **-9.68%** |

All four arms are **not stationary** (flow-through 0.011-0.039, far below the
protocol minimum of 2 warm-up + 5 sampled flow-throughs). The absolute C_T
(0.10-0.14) is ~30-45x the frozen anchor 0.003142 and the per-sample ranges
are wide (e.g. L=40 D3Q19 in [-0.466, 0.591]): these are coarse-grid early
transients, not converged C_T. Only the matched-state relative difference
between the two lattices is the discriminating quantity.

**Key observation: the sign of the lattice difference flips with resolution**
(D3Q27 higher at L=30, lower at L=40), and the L=40 magnitude (-9.68%) exceeds
the 5% pre-registered threshold.

## 4. Interpretation (exploratory)

- The pre-run hypothesis (a small <5%, same-sign lattice difference) is
  **falsified** at L=40.
- At the coarse resolutions the container can afford, the D3Q19 vs D3Q27 choice
  is a **non-negligible, resolution-dependent** contributor to C_T, not a small
  systematic bias. This is consistent with the hull being only D = 3.5-4.7
  cells wide (under-resolved), where the two lattices' different directional
  coverage and weights sample the under-resolved boundary layer differently.
- For the confirmation-run configuration (SP1): lattice choice should be
  treated as a real configuration dimension to be fixed and reported, not
  assumed negligible. A stationary, resolved-grid D3Q19-vs-D3Q27 A/B is the
  natural follow-up (remote, when the queue gate allows).

## 5. Caveats / limitations

1. **Not stationary**: the difference is a transient-state quantity, not a
   converged-grid lattice error.
2. **Step-count confound**: L=30 used 200 steps and L=40 used 80 steps (the
   container 2-minute command cap), so the cross-resolution sign flip carries a
   step-count confound; the within-resolution lattice comparison is clean
   (matched step count per L).
3. **Wall treatment**: half-way bounce-back (not the production BFL/soft wall);
   the wall error is common-mode and cancels in the ratio, but the absolute
   level is not production-representative.
4. **Prereg post-hoc**: the four arms were launched before the prereg file was
   written (disclosed in `prereg/X255.json` and the ledger
   `prereg_before_run=false`); per protocol section 3 the conclusion is
   exploratory.

## 6. Error judgement

No converged C_T is produced, so no error vs the frozen anchor 0.003142 is
claimed (the absolute values are transients and explicitly not comparable).
The deliverable is the matched-state lattice relative difference: +3.19%
(L=30) and -9.68% (L=40), sign-flipping. Whether this is <3% of the
confirmation-run C_T budget is **not answered** by this exploratory run; it
requires a stationary resolved-grid A/B.

## 7. Reproduce

```
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_lattice_sensitivity.py \
    --lattice d3q19 --L 30 --steps 200 --threads 16 --run-id x255_L30_d3q19 --out <out>.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_lattice_sensitivity.py \
    --lattice d3q27 --L 30 --steps 200 --threads 16 --run-id x255_L30_d3q27 --out <out>.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_lattice_sensitivity.py \
    --lattice d3q19 --L 40 --steps 80 --threads 16 --run-id x255_L40_d3q19 --out <out>.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_lattice_sensitivity.py \
    --lattice d3q27 --L 40 --steps 80 --threads 16 --run-id x255_L40_d3q27 --out <out>.json
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_compare.py \
    --runs-dir <dir-with-4-jsons> --out <compare>.json
```

Machine-readable result: `docs/suboff_accuracy/X255_lattice_sensitivity.json`.
