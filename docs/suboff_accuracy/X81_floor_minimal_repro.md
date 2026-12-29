# X81 - viscosity-floor minimal reproduction

Generated 2026-12-29T18:27:00Z from the evidence JSON of this run set; every number below is injected from that file.

- Run set: pre-registered ladder; runner overrides: {}.

## Setup

- Grid 80 x 32 x 32, hull length 20.0 cells, lattice speed 0.06.
- Steps 5334, warm-up 2667 (8.00 flow-through times of 333.33 steps), sample 2667 steps in complete flow-through blocks.
- Wall-law Reynolds number 1.16473e+07 and reference C_T 0.003142066271 read from `benchmarks/anchors/dtrc-suboff-1989.json` (T14-P1).
- Stationarity triple: warm-up >= 2 flow-through times, half-window difference <= 2%, trend <= 1% of the full sample window, 95% interval of >= 8 block means <= 1%.

## Ladder

| run | wall law | wall mode | collision_nu | Re_res | C_T | stationary | half-window % | trend % | CI95 % | ct_fric | ct_fric/C_T | Re_implied/Re_res | observer diff % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x81_nu1e-3_musker | musker | wall_model_slip | 1.000e-03 | 1200 | 0.050892 | no | 3.685 | 3.885 | 3.416 | 0.002200 | 0.0432 | 1.512 | 22.8 |
| x81_nu5e-4_musker | musker | wall_model_slip | 5.000e-04 | 2400 | 0.040192 | no | 101.618 | 1048.094 | 195.164 | 0.005048 | 0.1256 | 1.087 | 452.2 |
| x81_nu2.5e-4_musker | musker | wall_model_slip | 2.500e-04 | 4800 | 0.183822 | no | 112.063 | 194.815 | 78.643 | 0.005246 | 0.0285 | 0.096 | 84.2 |
| x81_nu5e-4_log | log | wall_model_slip | 5.000e-04 | 2400 | 0.042924 | no | 320.706 | 1823.392 | 270.956 | 0.004342 | 0.1012 | 0.978 | 267.8 |
| x81_nu1e-3_stationary | musker | stationary | 1.000e-03 | 1200 | 0.175855 | no | 4.657 | 9.399 | 4.119 | 0.000398 | 0.0023 | 0.396 | 39.7 |
| x81_nu5e-4_stationary | musker | stationary | 5.000e-04 | 2400 | 0.537794 | no | 1.865 | 40.248 | 7.314 | 0.000415 | 0.0008 | 0.102 | 20.5 |

A C_T in a row that is not stationary is the window mean of a non-stationary series; it is not a valid C_T and enters no ratio.

## Period-2 force diagnostic (exploratory)

Amplitude of the alternating step-to-step component of the control-volume series per quarter of the sample window; an odd block length leaks at most amplitude / block_steps into a block mean.

| run | p2(ct_cv) by quarter | p2(import) by quarter | p2(change) by quarter | leakage bound |
|---|---|---|---|---|
| x81_nu1e-3_musker | [0.2239, 0.1716, 0.2073, 0.2029] | [0.2874, 0.1949, 0.3068, 0.1832] | [0.5112, 0.3665, 0.514, 0.3861] | 0.000672 |
| x81_nu5e-4_musker | [0.8553, 2.112, 2.173, 3.713] | [0.02372, 0.9852, 2.851, 1.86] | [0.879, 3.097, 0.6782, 5.573] | 0.0112 |
| x81_nu2.5e-4_musker | [7.761, 1.653, 0.5708, 0.4439] | [1.971, 5.914, 3.011, 0.7113] | [5.791, 7.567, 3.582, 1.155] | 0.0233 |
| x81_nu5e-4_log | [1.093, 1.222, 1.384, 3.225] | [0.8836, 2.245, 2.53, 3.646] | [1.976, 1.024, 1.147, 0.4216] | 0.00968 |
| x81_nu1e-3_stationary | [0.2089, 0.03462, 0.1114, 0.1622] | [0.1468, 0.2604, 0.3311, 0.1066] | [0.3557, 0.2257, 0.2197, 0.2688] | 0.000627 |
| x81_nu5e-4_stationary | [1.213, 1.506, 0.2881, 2.408] | [5.356, 3.117, 1.478, 2.451] | [6.569, 4.622, 1.766, 0.04366] | 0.00723 |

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
- Ladder floors relative to that bound: x81_nu1e-3_musker x9706, x81_nu5e-4_musker x4853, x81_nu2.5e-4_musker x2427, x81_nu5e-4_log x4853, x81_nu1e-3_stationary x9706, x81_nu5e-4_stationary x4853.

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
