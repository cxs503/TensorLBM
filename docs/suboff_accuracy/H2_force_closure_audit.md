# H2 force-closure audit of archived wall-model diagnostics

This note uses only archived SRES tail diagnostics; it is not a new production run.

| Record | nu_floor | Tail C_T | Momentum-exchange C_T | Tangential ME | Normal ME | Wall-law friction | Wall-law sum | y+ mean | y+ max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| archived_nf1 | 1e-03 | 0.0108261 | 0.0108169 | 0.219142 | -0.208326 | 0.0149148 | -0.193411 | 4321.1 | 9883.1 |
| archived_nf5 | 5e-04 | 0.209352 | 0.209351 | 0.418737 | -0.209386 | 0.0149585 | -0.194428 | 4330.9 | 9984.6 |

## Interpretation

The total C_T changes by about 18.6x while the momentum-exchange tangential force changes only about 1.88x and the normal force is nearly invariant (ratio 1.006). The tangential-force increase (0.39261) slightly exceeds the total-force increase (0.38988) because the normal force offsets 0.00271. Thus the 19x relative swing is a near-cancellation sensitivity of total force, not a 19x change in tangential force. Wall-law friction and y+ remain nearly invariant, and the wall-law sum is negative in both records, so the wall-law stress is diagnostic only and does not close the reported total force. The 5e-4 record is non-stationary under the frozen protocol and cannot by itself establish the mechanism.

## Code-path facts

- The wall-model module docstring states that the two-viscosity `wall_model_slip` path applies the wall law and also lets bounce-back act with the bulk viscosity; it reports measured friction about 2.5 times the ITTC line, matching a double-transmission ratio.
- The slip coefficient is `a = tau_w*y1/nu1`. Lowering `nu_floor` lowers `nu1`, increases `a`, reduces slip velocity, and changes the momentum-exchange wall force while the Reichardt `tau_w` and physical-viscosity y+ remain nearly unchanged.
- The executor reports total force from momentum exchange and reports wall-law friction as a separate diagnostic; the archived wall-law sum is negative and does not close the positive total force.

## Required follow-up

The production ladder must repeat the comparison with the frozen stationarity test, a pure-bounce-back control, a longer window, and the L=120 resolution point. Only stationary evidence can support a clean mechanism verdict.
