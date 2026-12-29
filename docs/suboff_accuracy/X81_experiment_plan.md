# X81 experiment plan — viscosity-floor minimal reproduction

Written before any production run of this lane returned. The plan fixes the
decision, the alternatives, the pre-declared thresholds and the analysis; the
measured numbers live in `X81_floor_minimal_repro.json` / `.md` only.

## Decision

Whether the collision-viscosity floor of the two-viscosity wall-model path can
be treated as a pure cap on the bulk-flow Reynolds number. If yes, the reported
floor sensitivity of C_T is a bulk-flow effect and the lever for the main anchor
is the bulk-flow Reynolds number (floor removed or relaxed, double precision),
not the wall law. If no, the wall-stress path has to be re-examined.

## Alternatives

- **A (hypothesis).** The floor caps the bulk-flow Reynolds number
  `Re_res = u L / collision_nu`; the total force is carried by the bulk flow at
  `Re_res`, and the wall-law friction component does not move with the floor.
- **B.** The wall model amplifies the floor change: the wall-stress path itself
  changes with the collision viscosity.
- **C.** The reported swing is a non-stationarity / near-cancellation artifact
  of the archived windows rather than a viscosity effect.

## Hypothesis, metrics, unit of analysis

- Hypothesis: as in A.
- Metrics: total force coefficient `C_T` from the control-volume observer
  (analytic bare-hull wetted area), wall-law friction component `ct_fric`,
  `R_floor = C_T(1e-3) / C_T(5e-4)`, the same ratio without a wall law,
  their quotient, the relative spread of `ct_fric` across floors, `ct_fric / C_T`,
  the wall-law change at fixed floor, and the stationarity triple of every value.
- Unit of analysis: one ladder run (one floor / wall-law / wall-mode setting).

## Baseline and controls

- No-wall-law control (`wall_mode=stationary`) at the two production floors
  `collision_nu = 1e-3` and `5e-4`: isolates the bulk-flow swing.
- Wall-law control (`log` instead of `musker`) at the middle floor: isolates the
  closure choice at fixed floor.
- External reference: ITTC-1957 line with `(1+k) = 1.075`, used only as a
  diagnostic (implied Reynolds number of `C_T` against `Re_res`).

## Pre-declared thresholds and stopping rule

- `R_floor` predicted in `[1.05, 3.0]`; falsified above `10`.
- Relative spread of `ct_fric` across the three floors `<= 5 %`; falsified above.
- `ct_fric / C_T <= 0.5` at every floor.
- Wall-law change at fixed floor `<= 10 %` of `C_T`.
- No-wall-law swing / wall-model swing in `[0.5, 2.0]`; falsified outside.
- `C_T` monotone in the floor; falsified otherwise.
- Stationarity triple of the shared protocol; a value that fails it is not a
  valid `C_T` and is excluded from the ratios.
- Stopping rule: exactly the six planned runs, no re-runs to chase a verdict, no
  threshold change after the first result. If every run is non-stationary the
  verdict is "inconclusive"; the container-scale grid cannot repair stationarity
  within the budget.

## Variables and confounders

- Changed: collision viscosity (through `resolved_reynolds` 1200 / 2400 / 4800),
  wall law, wall mode.
- Controlled: grid 80 x 32 x 32, hull length 20 cells, lattice speed 0.06,
  physical Reynolds number of the wall law, sponge, ramp, step plan
  (2667 warm-up + 2667 sample), solver revision, two threads per worker.
- Confounders: five cells per hull diameter (staircase geometry), 15.6 % blockage
  in the 32-cell channel, a short wake region, and a first-cell wall distance far
  outside the applicability band of the wall law at the physical Reynolds number.
- Measurement error: the runner offers a control-volume observer and a link-force
  observer; only the control-volume value is gated, the observer difference is
  recorded.
- Carry-over: none; every run starts from the same uniform initial field and the
  solver has no stochastic forcing.

## Repetition rationale

No repeated runs: the solver is deterministic, so repeats would reproduce the
same series. Statistical uncertainty is quantified inside each run by the eight
flow-through blocks (95 % interval of the block means). The budget is spent on
ladder breadth (three floors, two controls) instead of repeats.

## Environment and resource limits

- Production wall-model LES runner on the CPU device, six workers in parallel
  with two threads each, one queue job, wall cap 5400 s, no GPU.
- Raw per-case series are written by the run and are the only source of the
  evidence numbers; the analysis environment versions are recorded in the
  evidence JSON.

## Analysis

- Window: the complete flow-through blocks of the sample (trailing remainder
  dropped from every statistic).
- Aggregation: window mean per component; ratios between runs.
- Uncertainty: Student-t 95 % interval of the block means; no outlier exclusion.
- Missing data: a diverged or incomplete run is reported as such and excluded
  from the ratios.
- Comparison: each pre-declared quantity against its band; overall verdict
  `confirmed` / `outside_predicted_band` / `falsified` / `inconclusive`.

## Interpretation limits

- Absolute `C_T` at this scale is not transferable to the full-scale anchor.
- The wall-law traction term is a model output used only as a mechanism read-out; the
  pressure/friction split of the staircase surface force is not used as an accuracy
  criterion, and the total force from the control-volume observer is the only resistance
  quantity.
- A confirmed verdict supports the mechanism statement "at this scale the floor
  acts on `C_T` through the bulk component"; it does not prove that the archived
  production swing at larger grids has the same cause.
- A falsified verdict is a statement about this ladder only.
