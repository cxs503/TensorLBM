# Fluid-weight contract evidence

Verdict: **FAIL**; independent review pending.

## Invalid weights

| case | current | legacy emulation | current output finite |
|---|---|---|---:|
| full_nan | accepted | accepted | True |
| single_nan | accepted | accepted | True |
| full_+inf | accepted | accepted | True |
| single_+inf | accepted | accepted | True |
| full_-inf | accepted | accepted | False |
| single_-inf | accepted | accepted | False |
| full_-0.2 | accepted | accepted | True |
| single_-0.2 | accepted | accepted | True |
| full_1.2 | accepted | accepted | True |
| single_1.2 | accepted | accepted | True |

## Valid forward and gradient gates

- Valid forward bitwise equal: 4/4.
- Gradient bitwise equal: 3/3.
- Gradient AD/FD pass: 3/3.
- Maximum gradient relative error: 6.234418589e-08.

This is a scalar API-contract probe, not a physical flow validation; no field map is applicable.
