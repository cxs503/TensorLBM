# D3Q19 cumulant Smagorinsky zero-stress AD probe

- Schema: 1
- Source SHA-256: `5bc0fbd259ff0ba09665e63081a6732c6c56c94cd27bd5ce519d7ea977d8809e`
- Checks: 6/6
- Legacy non-finite population gradients: 152/152
- Fixed non-finite population gradients: 0/152
- Equilibrium forward bitwise unchanged: True
- Maximum AD/FD relative error: 4.654e-08

## Non-zero stress forward compatibility

| Case | Collision bitwise | Diagnostic bitwise | Max collision diff | Max diagnostic diff |
|---|---:|---:|---:|---:|
| random | True | True | 0.000e+00 | 0.000e+00 |
| directional | True | True | 0.000e+00 | 0.000e+00 |
| mixed | True | True | 0.000e+00 | 0.000e+00 |

## AD versus centered finite differences

| Case | tau relative error | C_s relative error | Directional f relative error |
|---|---:|---:|---:|
| random | 8.659e-11 | 3.844e-08 | 9.954e-10 |
| directional | 4.576e-09 | 3.911e-08 | 3.404e-09 |
| mixed | 7.843e-10 | 4.654e-08 | 2.759e-09 |

The zero-stress norm is not differentiable; this probe defines its zero subgradient so equilibrium initialization and inlet cells do not poison backward passes. Independent engineering review remains pending.
