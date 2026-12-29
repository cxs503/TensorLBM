# Fluid-weight contract evidence

Verdict: **PASS**; independent review pending.

## Invalid weights

Current rejected: 10/10; legacy emulation accepted: 10/10.

| case | current | legacy emulation | current output finite |
|---|---|---|---:|
| full_nan | ValueError | accepted | None |
| single_nan | ValueError | accepted | None |
| full_+inf | ValueError | accepted | None |
| single_+inf | ValueError | accepted | None |
| full_-inf | ValueError | accepted | None |
| single_-inf | ValueError | accepted | None |
| full_-0.2 | ValueError | accepted | None |
| single_-0.2 | ValueError | accepted | None |
| full_1.2 | ValueError | accepted | None |
| single_1.2 | ValueError | accepted | None |

## Valid forward and gradient gates

- Valid forward bitwise equal: 4/4.
- Gradient bitwise equal: 3/3.
- Gradient AD/FD pass: 3/3.
- Maximum gradient relative error: 6.234418589e-08.

This is a scalar API-contract probe, not a physical flow validation; no field map is applicable.
