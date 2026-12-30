# Spalding wall-law second-order AD regression

## Result

- HVP checks within 1e-6: 36/36
- Maximum current HVP relative L2 error: 1.787e-07
- First-order checks within 1e-6: 6/6
- Maximum first-order relative L2 error: 5.641e-09
- Legacy negative-control failures: 5/6
- Legacy maximum relative L2 error: 6.587e+00
- Current gradgradcheck: True
- Legacy Spalding gradgradcheck rejected: True
- Forward bitwise equivalence: True
- First-order bitwise equivalence: True

## Current HVP errors

| law | floor regime | parameter | relative L2 | <=1e-6 |
|---|---|---|---:|---|
| log | active_floor | u | 2.948e-11 | True |
| log | active_floor | y | 2.035e-10 | True |
| log | active_floor | nu | 0.000e+00 | True |
| log | active_floor | nu_floor | 1.787e-07 | True |
| log | active_floor | kappa | 1.083e-10 | True |
| log | active_floor | b | 4.639e-10 | True |
| log | inactive_floor | u | 2.948e-11 | True |
| log | inactive_floor | y | 2.035e-10 | True |
| log | inactive_floor | nu | 1.787e-07 | True |
| log | inactive_floor | nu_floor | 0.000e+00 | True |
| log | inactive_floor | kappa | 1.083e-10 | True |
| log | inactive_floor | b | 4.639e-10 | True |
| reichardt | active_floor | u | 1.998e-11 | True |
| reichardt | active_floor | y | 6.101e-11 | True |
| reichardt | active_floor | nu | 0.000e+00 | True |
| reichardt | active_floor | nu_floor | 3.509e-08 | True |
| reichardt | active_floor | kappa | 2.120e-12 | True |
| reichardt | active_floor | b | 0.000e+00 | True |
| reichardt | inactive_floor | u | 1.998e-11 | True |
| reichardt | inactive_floor | y | 6.101e-11 | True |
| reichardt | inactive_floor | nu | 3.509e-08 | True |
| reichardt | inactive_floor | nu_floor | 0.000e+00 | True |
| reichardt | inactive_floor | kappa | 2.120e-12 | True |
| reichardt | inactive_floor | b | 0.000e+00 | True |
| spalding | active_floor | u | 6.105e-11 | True |
| spalding | active_floor | y | 1.194e-10 | True |
| spalding | active_floor | nu | 0.000e+00 | True |
| spalding | active_floor | nu_floor | 9.723e-08 | True |
| spalding | active_floor | kappa | 6.269e-10 | True |
| spalding | active_floor | b | 7.531e-10 | True |
| spalding | inactive_floor | u | 6.105e-11 | True |
| spalding | inactive_floor | y | 1.194e-10 | True |
| spalding | inactive_floor | nu | 9.723e-08 | True |
| spalding | inactive_floor | nu_floor | 0.000e+00 | True |
| spalding | inactive_floor | kappa | 6.269e-10 | True |
| spalding | inactive_floor | b | 7.531e-10 | True |

## Legacy negative control

| floor regime | parameter | relative L2 | <=1e-6 |
|---|---|---:|---|
| active_floor | u | 3.973e-01 | False |
| active_floor | y | 2.614e-01 | False |
| active_floor | nu | 0.000e+00 | True |
| active_floor | nu_floor | 6.587e+00 | False |
| active_floor | kappa | 8.168e-01 | False |
| active_floor | b | 1.965e-01 | False |

## Interpretation

The pre-fix Spalding backward differentiates the Boolean branch selections of a bisection inverse. The repaired path keeps the same forward root but uses the analytic derivative of Spalding's inverse inside the implicit wall-law backward. Exact-zero controls are retained for the inactive viscosity branch and for Reichardt's unused intercept.

This is numerical AD evidence, not a physical SUBOFF drag validation. Independent engineering verification remains pending.
