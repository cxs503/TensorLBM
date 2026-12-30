# Precomputed BandPlan numerical payload contract

## Invalid payload reproduction

- Invalid cases: 18
- Accepted before/after according to phase `fixed`: 0
- Expected fail-closed contracts: 18/18

## Valid controls

| plan | full | forward bitwise | gradient bitwise | AD/FD relative error |
|---|---:|---:|---:|---:|
| mix | False | True | True | 3.237408e-09 |
| full | True | True | True | 5.111994e-09 |

Maximum AD/FD relative error: 5.111994e-09 (limit 1.0e-06).

No field map is included because this is a numerical-contract audit; the relevant evidence is the accepted/rejected payload table and bitwise valid controls.

Independent review is pending.
