# In-memory D3Q19 checkpoint audit

## 1. Case introduction

The case is a periodic D3Q19 BGK Arnold–Beltrami–Childflow rollout with `tau=0.8`, amplitude `0.03`, FP64 arithmetic, and non-cubic population shapes. Six combinations cover three shapes, two step counts, and checkpoint segments 2–4.

## 2. Method

Each case runs in a fresh process. PyTorch CPU memory events are integrated around only the in-memory checkpoint call; the trace must return to zero. A full-BPTT gradient computed afterwards is the independent arithmetic reference. The predeclared gradient and value tolerance is 1e-12 relative error.

## 3. Results

| shape | steps | segment | peak bytes | model bytes | peak/model | grad rel |
|---|---:|---:|---:|---:|---:|---:|
| [19, 4, 4, 2] | 8 | 2 | 104448 | 169520 | 0.616 | 0.000e+00 |
| [19, 4, 4, 2] | 16 | 4 | 114176 | 169520 | 0.674 | 0.000e+00 |
| [19, 2, 3, 4] | 8 | 2 | 78464 | 127408 | 0.616 | 0.000e+00 |
| [19, 2, 3, 4] | 16 | 4 | 85760 | 127408 | 0.673 | 0.000e+00 |
| [19, 3, 2, 5] | 8 | 3 | 93392 | 154432 | 0.605 | 0.000e+00 |
| [19, 3, 2, 5] | 16 | 4 | 107072 | 158992 | 0.673 | 0.000e+00 |

### Pre-fix control

Maximum gradient relative error: 5.952147e-01.
Maximum measured-peak/model ratio: 23.649123.
Models covering the measured peak: 0/6.

The pre-fix implementation retained every rollout state and propagated adjoints again at segment boundaries. The archived baseline is a failing control, not a passing validation.

## 4. Figure

No physical field figure is included because this is a backend memory-accounting audit rather than a flow-field validation.

## 5. Notes and limits

The memory model is deliberately conservative: it adds the shape-aware disk-checkpoint workspace envelope to the exact in-memory checkpoint payload. The audit does not claim a wall-time speedup or engineering acceptance of any SUBOFF resistance result. It does not replace professional review or sign-off for safety-related marine applications.

## 6. Error judgement

Maximum gradient relative error versus full BPTT: 0.000000e+00 (limit 1e-12).
Maximum objective relative error versus full BPTT: 0.000000e+00 (limit 1e-12).
Models covering the measured peak: 6/6.
Is the key numerical error below 3%? Yes: the maximum relative error against the full-BPTT reference is 0% in this deterministic micro-audit.
Errors: none.

Status: implementation complete, pending independent verification.
