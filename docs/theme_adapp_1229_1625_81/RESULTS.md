# Generated results

This file is rendered from `results.json`; no numerical value is transcribed by hand.

## Provenance

- Input field SHA-256: `3d967791420a8b04ecc2793755e881d1f34712962aca58b8498ad2a6dd20b1b2`
- Python: `3.11.6`
- PyTorch: `2.7.1`
- Device class: `cpu`
- GEMM backend: `torch`

## Configuration

- Shape (nz, ny, nx): `[8, 10, 12]`
- Steps: `4`
- Dtype: `float64`
- Tau: `0.85`
- Target ux: `0.04`
- Central-difference epsilon: `1e-05`

## Gradient checks

| Form | Loss | AD gradient | FD gradient | Relative error | Gate | Result |
|---|---:|---:|---:|---:|---:|---|
| split | 0.0001100818330303101 | -1.5210152725061356e-05 | -1.5210152709273053e-05 | 1.0380108016912281e-09 | ≤ 9.9999999999999995e-07 | PASS |
| packed | 0.00011008183303031009 | -1.5210152725058383e-05 | -1.5210152709273053e-05 | 1.0378153345120557e-09 | ≤ 9.9999999999999995e-07 | PASS |

## Forward and cross-form checks

- Split/packed maximum absolute field difference: `2.2204460492503131e-16`
- Split/packed maximum relative field difference: `6.6007314756972339e-16` (gate ≤ `9.9999999999999998e-13`): PASS
- Split/packed gradient relative difference: `1.9546717896951178e-13` (gate ≤ `9.9999999999999998e-13`): PASS

## Negative control

- Perturbed tau: `0.85849999999999993`
- Base loss: `0.0001100818330303101`
- Perturbed loss: `0.00010995415264590885`
- Absolute loss change: `1.2768038440125185e-07` (required > `9.9999999999999998e-13`): PASS

## Error judgment

- All AD/FD relative errors < 3%: **yes**.
- Split/packed forward relative error < 3%: **yes**.
- Aggregate result: **PASS**; exit code `0`.

These percentages answer the repository report convention only. The actual acceptance gates are the stricter predeclared values above.
