# theme-adapp-1230-1259-83 — checkpointed default-path first-order AD/FD

- config: L=12.0, steps=20, FP64, solvers=['gemm', 'eager'], ckpt=[True, False], params=['r_over_l', 'l_over_d_mult', 'nose_len_mult', 'stern_len_mult'], h=0.0001
- all_pass: **True**
- wall_s: 74.2

## Checkpoint bitwise (on vs off)

| solver | state | probes | grad bitwise | grad max rel | pass |
|---|---|---|---|---|---|
| gemm | True | True | True | 0.000e+00 | True |
| eager | True | True | True | 0.000e+00 | True |

## AD vs central FD (checkpoint=True)

### gemm

| param | AD | FD | rel err | pass |
|---|---|---|---|---|
| r_over_l | -1.457848e+02 | -1.457852e+02 | 3.025e-06 | True |
| l_over_d_mult | -5.380582e+00 | -5.380583e+00 | 1.502e-07 | True |
| nose_len_mult | -1.755571e-01 | -1.755571e-01 | 8.761e-09 | True |
| stern_len_mult | -4.498011e-01 | -4.498011e-01 | 5.792e-08 | True |

### eager

| param | AD | FD | rel err | pass |
|---|---|---|---|---|
| r_over_l | -1.457848e+02 | -1.457852e+02 | 3.025e-06 | True |
| l_over_d_mult | -5.380582e+00 | -5.380583e+00 | 1.502e-07 | True |
| nose_len_mult | -1.755571e-01 | -1.755571e-01 | 8.812e-09 | True |
| stern_len_mult | -4.498011e-01 | -4.498011e-01 | 5.782e-08 | True |
