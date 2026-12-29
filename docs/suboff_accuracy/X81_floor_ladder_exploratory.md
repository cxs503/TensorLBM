# X81 - viscosity-floor minimal reproduction

Generated 2026-12-29T20:06:00Z from the evidence JSON of this run set; every number below is injected from that file.

- Run set: exploratory ladder with collision_kernel=cumulant (partial: 1 of 6 cases completed; the other five died with a native heap corruption on the loongarch compute node); runner overrides: {"collision_kernel": "cumulant"}.

## Setup

- Grid 80 x 32 x 32, hull length 20.0 cells, lattice speed 0.06.
- Steps 5334, warm-up 2667 (8.00 flow-through times of 333.33 steps), sample 2667 steps in complete flow-through blocks.
- Wall-law Reynolds number 1.16473e+07 and reference C_T 0.003142066271 read from `benchmarks/anchors/dtrc-suboff-1989.json` (T14-P1).
- Stationarity triple: warm-up >= 2 flow-through times, half-window difference <= 2%, trend <= 1% of the full sample window, 95% interval of >= 8 block means <= 1%.

## Ladder

| run | wall law | wall mode | collision_nu | Re_res | C_T | stationary | half-window % | trend % | CI95 % | ct_fric | ct_fric/C_T | Re_implied/Re_res | observer diff % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x81_nu1e-3_musker | musker | wall_model_slip | 1.000e-03 | 1200 | n/a | no | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| x81_nu5e-4_musker | musker | wall_model_slip | 5.000e-04 | 2400 | n/a | no | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| x81_nu2.5e-4_musker | musker | wall_model_slip | 2.500e-04 | 4800 | n/a | no | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| x81_nu5e-4_log | log | wall_model_slip | 5.000e-04 | 2400 | n/a | no | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| x81_nu1e-3_stationary | musker | stationary | 1.000e-03 | 1200 | 0.131693 | yes | 0.001 | 0.003 | 0.001 | 0.000376 | 0.0029 | 0.505 | 15.2 |
| x81_nu5e-4_stationary | musker | stationary | 5.000e-04 | 2400 | n/a | no | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

A C_T in a row that is not stationary is the window mean of a non-stationary series; it is not a valid C_T and enters no ratio.

## Period-2 force diagnostic (exploratory)

Amplitude of the alternating step-to-step component of the control-volume series per quarter of the sample window; an odd block length leaks at most amplitude / block_steps into a block mean.

| run | p2(ct_cv) by quarter | p2(import) by quarter | p2(change) by quarter | leakage bound |
|---|---|---|---|---|
| x81_nu1e-3_stationary | [1.127e-07, 1.176e-06, 1.901e-06, 4.018e-06] | [8.466e-07, 2.825e-06, 1.08e-06, 7.911e-06] | [7.339e-07, 4.002e-06, 2.981e-06, 1.193e-05] | 1.21e-08 |

## Pre-registered predictions

| key | prediction | observed | status |
|---|---|---|---|
| P1 | C_T decreases monotonically as collision_nu decreases | n/a | inconclusive |
| P2 | R_floor = C_T(1e-3)/C_T(5e-4) within [1.05, 3.0], below 10 | n/a | inconclusive |
| P3 | relative spread of ct_fric across floors <= 5% | n/a | inconclusive |
| P4 | ct_fric / C_T <= 0.5 at every floor | n/a | inconclusive |
| P5 | wall-law change (musker vs log) moves C_T by <= 10% | n/a | inconclusive |
| P6 | no-wall-law swing / wall-model swing within [0.5, 2.0] | n/a | inconclusive |
| D1 | diagnostic: ITTC-implied Re / Re_res within [0.25, 4.0] | n/a | inconclusive |
| D2 | diagnostic: bulk part (C_T - ct_fric) ratio across the two production floors | n/a | informative |

## Anchor bound (derived, not measured)

- Collision viscosity at which the bulk-flow Reynolds number equals the anchor value: 1.0303e-07 (tau - 0.5 = 3.0909e-07).
- Ladder floors relative to that bound: x81_nu1e-3_stationary x9706.

## Verdict

Overall: **inconclusive** (R_floor = n/a, no-wall-law swing = n/a, their ratio = n/a, ct_fric spread = n/a %, bulk-part ratio = n/a, bulk share = n/a..n/a).

## Scope

- The hull is five cells in diameter at this scale, so the absolute C_T is not transferable to the full-scale anchor; only the component split and the floor sensitivity are claimed.
- The first-cell wall distance is far outside the applicability band of the wall law at the physical Reynolds number; the friction component is reported as the runner returns it.
- A C_T that fails the stationarity triple is not a valid C_T and is excluded from the ratios.
## Reproduction

    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py run --out-dir <raw_dir> --jobs 6 --threads 2
    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py build --raw-dir <raw_dir> --out <evidence.json> --md <evidence.md>
    python3 tools/suboff_accuracy/x81_floor_minimal_repro.py check --evidence <evidence.json>

- The runner's second force observer (wall-law friction plus boundary-link force) is recorded as the observer difference; only the control-volume value is used as C_T.
- ct_fric is the traction term imposed by the wall law, a model output used as a mechanism read-out; no pressure/friction split of the staircase surface force is used as an accuracy criterion.

## Follow-up (2026-12-29T22:05Z)

The aarch64 supercomputer-lane resubmission of this exploratory ladder (16 cores, 5400 s wall cap)
was killed at 5899 s (cap plus queue wait) and returned no case output. The exploratory ladder
therefore stays partial: one completed case (the stationary no-slip control above). The
pre-registered ladder verdict remains **inconclusive**; the 600-step period-2 probe
(`X81_period2_probe_600.json` / `.md`) is the complete result of this lane and names
`kernel_cumulant` (final/baseline 0.0118) and `kernel_mrt` (0.0184) as candidates under the
pre-declared rule.
