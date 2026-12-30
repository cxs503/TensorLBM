# D3Q19 cumulant Smagorinsky zero-stress AD fix

## Problem

`collide_cumulant_d3q19(..., C_s>0)` and
`smagorinsky_effective_tau_d3q19` evaluated the non-equilibrium stress norm
with a direct `sqrt`.  At a discrete equilibrium cell the radicand is exactly
zero.  The forward collision is the equilibrium fixed point, but the direct
square root has an undefined backward derivative and poisons population,
density, and velocity gradients with NaN.

This matters for differentiable SUBOFF preparation chains because equilibrium
initialization and inlet cells are valid inputs, not exceptional states.

## Change

A local square-root helper chooses the zero subgradient at exactly zero:

- positive inputs use the ordinary square root unchanged;
- exact zero returns zero with zero derivative;
- NaN inputs still propagate as NaN.

The helper is used by both the D3Q19 cumulant Smagorinsky collision and its
effective-relaxation-time diagnostic.  No rate, tolerance, or physical formula
was changed.

## Reproduction

From the repository root:

```bash
PYTHONPATH=$PWD/src python3 tools/theme-adapp-1230-1821-54_cumulant_sgs_ad_probe.py \
  --output docs/theme-adapp-1230-1821-54/results.json \
  --markdown docs/theme-adapp-1230-1821-54/RESULTS.md
PYTHONPATH=$PWD/src pytest -q tests/test_theme-adapp-1230-1821-54_cumulant_sgs_ad.py
```

The probe reconstructs the legacy route by replacing only the new helper with
the previous direct `sqrt`; all other production code is shared.

## Measured result

| Quantity | Legacy direct sqrt | Fixed zero-subgradient route |
|---|---:|---:|
| Equilibrium population gradients non-finite | 152/152 | 0/152 |
| Equilibrium density gradients non-finite | 8/8 | 0/8 |
| Equilibrium velocity gradients non-finite | 24/24 | 0/24 |
| Diagnostic population gradients non-finite | 152/152 | 0/152 |
| Equilibrium collision forward difference | — | 0 (bitwise) |
| Non-zero stress forward difference, 3 cases | — | 0 (bitwise) |
| Maximum AD/FD relative error, 3 cases | — | 4.654057286326614e-08 |

At exact equilibrium the collision output is mathematically independent of
`tau` and `C_s`; both legacy and fixed routes return finite zero for those two
scalar derivatives.  The diagnostic returns `d(tau_eff)/d(tau) = 8` and
`d(tau_eff)/d(C_s) = 0`, also finite in both routes.

The fixed equilibrium Hessian-vector product is finite with maximum absolute
value `18.79907297304701` for the recorded deterministic direction.

## Scope and limitations

- The zero-stress norm is not differentiable; the zero subgradient is an
  explicit, deterministic convention, not a claim that a unique derivative
  exists there.
- Non-zero stress forward values are bitwise unchanged in the three recorded
  FP64 micro cases.  This is not a physical SUBOFF accuracy qualification.
- No experimental reference is used.  The comparison is against the previous
  implementation and centered finite differences; engineering acceptance
  remains pending independent review.
- This work does not replace professional review or sign-off for safety-related
  marine applications.
