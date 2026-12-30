# Spalding low-speed AD dead-zone probe

## Predeclared contract

- Forward relative-error limit: `1e-12`.
- AD/FD relative-error limit: `1e-05`.
- Finite-difference relative step: `1e-05`.
- Normal-speed forward values must remain bitwise equal to the pre-fix path.
- Zero velocity must retain zero output and zero gradients.
- NaN and infinity must be rejected for speed, distance, and viscosity.

## Results

| speed | production root | independent root | forward rel. error | max AD/FD rel. error |
|---:|---:|---:|---:|---:|
| 1.0e-18 | 0.000000000000e+00 | 7.071067811798e-12 | 1.000e+00 | 0.000e+00 |
| 1.0e-16 | 0.000000000000e+00 | 7.071067811891e-11 | 1.000e+00 | 0.000e+00 |
| 1.0e-15 | 0.000000000000e+00 | 2.236067977500e-10 | 1.000e+00 | 0.000e+00 |
| 1.0e-14 | 0.000000000000e+00 | 7.071067811867e-10 | 1.000e+00 | 1.000e+00 |

- Maximum forward relative error: `1.000e+00`.
- Maximum AD/FD relative error: `1.000e+00`.
- Normal-speed bitwise control: `True`.
- Zero-velocity control: `True`.
- Non-finite inputs rejected: `0/6`.
- Overall predeclared checks: `False`.

## Interpretation limits

This is a local AD correctness probe for the discrete Spalding inversion. It does not establish SUBOFF resistance accuracy or engineering acceptance. Independent verification remains pending.
