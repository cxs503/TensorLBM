# X57 — independent adversarial audit of X50 initial-field metrics

Generated UTC: 2026-12-29T18:00:55.896439+00:00

## Scope and method

independent static audit of four embedded X50 force histories; 0 solver steps, 0 remote jobs, no physical-accuracy claim

The auditor parses the four embedded `fx` histories directly, verifies their SHA-256 values, and recomputes every X50 metric with scalar `math.fsum` accumulation. It then scans four late-window references, four early windows, and three period-2 estimators. X50 code is imported only for three labelled synthetic defect probes.

## Independent recomputation

| L | histories | SHA matches | max relative metric difference | pass |
|---:|---:|---:|---:|:---:|
| 12 | 2 | 2/2 | 3.6792961156e-16 | True |
| 20 | 2 | 2/2 | 2.59756231048e-16 | True |

## Sensitivity of the negative conclusion

Startup-L1 rest/uniform ratios: **32** values, range **0.824210659266–0.908948287373**, all above the frozen 0.50 threshold: **True**.

Period-2 rest/uniform ratios: **6** values, range **0.325407294523–0.764472225975**, all above the frozen 0.20 threshold: **True**.

| L | window | pooled tail | per-arm tail | final value | linear extrapolated |
|---:|---:|---:|---:|---:|---:|
| 12 | 20 | 0.888913049841 | 0.890175383091 | 0.890654104868 | 0.883288219062 |
| 12 | 30 | 0.896754163987 | 0.898468460308 | 0.898963330672 | 0.89162031791 |
| 12 | 40 | 0.901138805436 | 0.903311583728 | 0.903824493665 | 0.890508866329 |
| 12 | 60 | 0.905306657106 | 0.908390396516 | 0.908948287373 | 0.892496850366 |
| 20 | 20 | 0.838708988032 | 0.839165302848 | 0.842670676923 | 0.824210659266 |
| 20 | 30 | 0.849828634272 | 0.850458559379 | 0.855084678124 | 0.831858173356 |
| 20 | 40 | 0.854819166529 | 0.85562529153 | 0.861409937475 | 0.834057227263 |
| 20 | 60 | 0.857728417734 | 0.858905970636 | 0.867183557963 | 0.838409267344 |

| L | projection | second difference | detrended parity |
|---:|---:|---:|---:|
| 12 | 0.764472225975 | 0.603497511342 | 0.722357041046 |
| 20 | 0.522058077745 | 0.325407294523 | 0.469199657989 |

## Severity-ranked findings

1. **High — step-column validation is absent from the public NumPy metric.** A gapped 80-step column is accepted by X50 while the independent parser rejects it (`force steps must be dense integers and start at one`).
2. **Medium — first entry is a single-point touch, not sustained entry.** X50 reports step 1 for both arms; the independent five-sample sustained-entry rule reports 61.
3. **Medium — the period-2 projection is contaminated by linear trend.** A pure trend produces projection ratio 0.1 while independent detrended-parity amplitudes are 1.11e-17 and 0.

Defects reproduced: **3/3**.

## Production wording

- `src/tensorlbm/suboff_fast_cpu.py:45` says “starts the solid interior at rest (``w feq(u_in) + (1-w) feq(0)``) and removes the transient;”. The X50 micro-evidence does not support removal at the frozen magnitude.
- `src/tensorlbm/suboff_ad.py:20` says “initial field removes the period-2 interior transient of the uniform one, which keeps the drag of”. The X50 micro-evidence does not support removal at the frozen magnitude.

## Interpretation and limits

The X50 negative conclusion is robust across all predeclared sensitivity choices: rest reduces the measured startup/alternating components but does not meet the preregistered removal thresholds. This is not a stationarity or experimental C_T accuracy claim.

- No solver step, field solution, remote job, or long-time convergence study was performed.
- The four histories cover only L=12/20, Re=1000, 80 steps, and zero warm-up.
- The synthetic probes establish metric defects, not physical solver defects.
- Independent review by another executor remains pending.

## Reproduction

```bash
PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py run
PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py check
PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x57_test_initial_field_audit.py
```

Disposition: X50 negative micro-run conclusion is robust; request changes to the X50 metric API and production wording before general reuse.
