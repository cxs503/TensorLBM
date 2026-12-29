# Broadcastable wall-law parameter-field AD probe

Fixed 2x3 fields; FP64 forward and implicit VJP; independent scalar bisection reference.

| law | floor | forward rel err | FP64 AD/FD rel err | FP32 AD/FP64-FD rel err |
|---|---|---:|---:|---:|
| log | inactive_floor | 0.000e+00 | 9.287e-10 | 1.174e-07 |
| log | active_floor | 0.000e+00 | 1.031e-09 | 1.324e-07 |
| spalding | inactive_floor | 2.493e-16 | 5.052e-09 | 8.373e-08 |
| spalding | active_floor | 2.951e-16 | 3.137e-09 | 7.785e-08 |
| reichardt | inactive_floor | 0.000e+00 | 2.195e-09 | 1.060e-07 |
| reichardt | active_floor | 0.000e+00 | 3.001e-09 | 8.342e-08 |

- Forward cases: 6
- Maximum FP64 AD/FD relative error: 5.052e-09
- Maximum FP32 AD/FP64-FD relative error: 1.324e-07
- Maximum broadcast-reduction relative error: 0.000e+00
- Invalid inputs rejected: 24/24
- Zero-velocity gradients exactly zero: True
- Overall: PASS

Independent review: pending.
