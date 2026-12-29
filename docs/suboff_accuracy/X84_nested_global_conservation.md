# X84 actual nested-AMR global conservation audit

## Scope and method

The production `NestedStaticBlockAMR3D` runtime advances a nonuniform periodic
D3Q27 field with MRT collision, periodic streaming, fine-to-coarse restriction,
and face-local reflux. Mass and all three momentum components are independently
summed in float64 from the canonical coarse representation after every root step.
No hull or SUBOFF force coefficient is used.

## Results

| levels | dtype | steps | max mass drift | max momentum drift | min population | pass |
|---:|---|---:|---:|---:|---:|---|
| 1 | float64 | 20 | 2.877e-14 | 1.376e-13 | 4.146e-03 | True |
| 1 | float32 | 20 | 1.257e-07 | 2.571e-06 | 4.146e-03 | True |
| 2 | float64 | 20 | 2.987e-14 | 1.455e-13 | 4.146e-03 | True |
| 2 | float32 | 20 | 9.930e-08 | 1.092e-06 | 4.146e-03 | True |
| 3 | float64 | 20 | 3.053e-14 | 1.483e-13 | 4.146e-03 | True |
| 3 | float32 | 20 | 1.513e-07 | 1.686e-06 | 4.146e-03 | True |
| 4 | float64 | 20 | 3.141e-14 | 1.523e-13 | 4.146e-03 | True |
| 4 | float32 | 20 | 1.434e-07 | 1.632e-06 | 4.146e-03 | True |

## Reflux residual relationship

Ledger residuals are the post-correction requested-minus-applied inventories.
The ratio below compares the largest global relative momentum drift with the
largest per-step ledger momentum residual; it is descriptive, not causal.

| levels | dtype | ledger mass max | ledger momentum max | global/ledger momentum | Pearson r |
|---:|---|---:|---:|---:|---:|
| 1 | float64 | 4.493e-16 | 1.475e-16 | 9.328e+02 | -0.237 |
| 1 | float32 | 1.555e-06 | 7.869e-07 | 3.267e+00 | -0.064 |
| 2 | float64 | 1.219e-15 | 6.193e-16 | 2.349e+02 | -0.185 |
| 2 | float32 | 3.435e-06 | 1.925e-06 | 5.673e-01 | 0.002 |
| 3 | float64 | 1.543e-15 | 7.685e-16 | 1.930e+02 | -0.477 |
| 3 | float32 | 9.766e-06 | 5.347e-06 | 3.154e-01 | 0.058 |
| 4 | float64 | 3.253e-15 | 1.265e-15 | 1.204e+02 | 0.499 |
| 4 | float32 | 3.297e-05 | 1.772e-05 | 9.211e-02 | 0.052 |

## Error decision

- Cases passed: **8/8**
- Worst float64 relative drift: **1.523e-13**
- Worst float32 relative drift: **2.571e-06**
- Minimum population: **4.146e-03**
- Zero-mass/nonzero-momentum control: mass-only gate=True, momentum-aware gate=False
- Overall pass: **True**

## Limitations

- This is a small periodic conservation test, not a SUBOFF accuracy or stationarity result.
- Ledger residuals and global drift are reported together; their ratio is descriptive, not a causal error budget.
- Independent review remains pending.
