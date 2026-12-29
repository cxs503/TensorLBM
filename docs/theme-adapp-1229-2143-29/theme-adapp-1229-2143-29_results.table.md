# SUBOFF saved-bytes transfer audit

- verdict: **PASS**
- archived records/groups: 20/15
- transfer cases falsified: 9/9
- actual/periodic saved-byte ratio: 6.153–10.555x
- SUBOFF per-step model R²: 0.999060
- corrected/original RSS-growth factor: 5.050x
- split-BF16 applicable to archived FP32 groups: False

## Saved-byte transfer

| L | steps | cells | actual bytes | periodic estimate | actual/periodic | underestimate |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 2 | 45000 | 149951016 | 14710272 | 10.194 | 90.19% |
| 12 | 4 | 45000 | 220656504 | 29420544 | 7.500 | 86.67% |
| 12 | 8 | 45000 | 362067480 | 58841088 | 6.153 | 83.75% |
| 16 | 2 | 110976 | 382845616 | 36271229 | 10.555 | 90.53% |
| 16 | 4 | 110976 | 570261968 | 72542458 | 7.861 | 87.28% |
| 16 | 8 | 110976 | 945094672 | 145084915 | 6.514 | 84.65% |
| 20 | 2 | 211680 | 719597056 | 69181296 | 10.402 | 90.39% |
| 20 | 4 | 211680 | 1066425104 | 138362592 | 7.707 | 87.03% |
| 20 | 8 | 211680 | 1760081200 | 276725184 | 6.360 | 84.28% |

## Drag-objective gradients

| L | split-BF16 vs exact AD | exact AD vs central FD | limit |
|---:|---:|---:|---:|
| 12 | 1.221e-06 | 1.425e-06 | 1e-03 |
| 16 | 3.412e-06 | 4.687e-06 | 1e-03 |

## Disposition

The periodic saved-byte calibration is internally reproducible but does not transfer to the SUBOFF drag graph. The archived float32 L=120 groups cannot use the float64-only mixed-BF16 path. Use the corrected SUBOFF model only as an explicitly labelled small-L extrapolation; do not treat it as a new L=120 measurement.
