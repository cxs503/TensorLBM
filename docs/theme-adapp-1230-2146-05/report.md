# SUBOFF differentiable drag objective: second-order curvature probe (theme-adapp-1230-2146-05)

## 1. What was computed

Objective: `tensorlbm.suboff_ad` bare-hull chain (SDF -> sigmoid weight, FP64 map and
backward; rest initial field; `differentiable_step_gemm` rollout from the rest field;
Ladd momentum-exchange window mean; `Cd = fx / (0.5 rho0 u_in^2 pi D L)` with the
graph-connected `r_over_l`).  Parameters: relative variables `x = theta / theta0` of
`r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult` (mother defaults `theta0 = r_over_l=0.0583431, l_over_d_mult=1, nose_len_mult=1, stern_len_mult=1`).

Hessian in `x` by two independent routes: reverse-over-reverse AD (HVP) and central
difference of the AD gradient at `h = 0.0001` and `h = 5e-05` (Richardson).
These are discrete micro-rollout derivative checks (`n_steps` well below one flow-through
time at these `L` values); the `J` values are transients, not converged drag coefficients.

## 2. Predeclared tolerance and outcome

| gate | kind | threshold | observed | result |
|---|---|---:|---:|---|
| `L12ns16:symmetry` | predeclared | 1e-06 | 9.73173e-09 | PASS |
| `L12ns16:eig_reconstruction` | predeclared | 1e-10 | 1.19206e-15 | PASS |
| `L12ns16:eig_check_h0.02` | diagnostic | 0.131982 | 0.18676 | FAIL |
| `L12ns16:eig_check_h0.04` | diagnostic | 0.0329955 | 1.06568 | FAIL |
| `L12ns16:quadratic_residual_at_vertex` | predeclared | 0.05 | 0.267227 | FAIL |
| `L12ns32:symmetry` | predeclared | 1e-06 | 8.54245e-09 | PASS |
| `L12ns32:eig_reconstruction` | predeclared | 1e-10 | 7.46601e-16 | PASS |
| `L12ns32:hvp_vs_fd` | predeclared | 0.001 | 1.06644e-05 | PASS |
| `L12ns32:state_dtype` | predeclared | 0.001 | 1.06646e-05 | PASS |
| `L12ns32:dir_fd_lambda_min` | diagnostic | 0.001 | 1.24839e-05 | PASS |
| `L12ns32:eig_check_h0.02` | diagnostic | 0.0902419 | 0.2037 | FAIL |
| `L12ns32:eig_check_h0.04` | diagnostic | 0.0225605 | 0.969338 | FAIL |
| `L12ns32:quadratic_residual_at_vertex` | predeclared | 0.05 | 0.26617 | FAIL |
| `L12ns8:symmetry` | predeclared | 1e-06 | 1.32586e-08 | PASS |
| `L12ns8:eig_reconstruction` | predeclared | 1e-10 | 5.93982e-16 | PASS |
| `L12ns8:eig_check_h0.02` | diagnostic | 0.183728 | 0.264475 | PASS |
| `L12ns8:eig_check_h0.04` | diagnostic | 0.045932 | 0.867107 | FAIL |
| `L12ns8:quadratic_residual_at_vertex` | predeclared | 0.05 | 0.268137 | FAIL |
| `L24ns16:symmetry` | predeclared | 1e-06 | 2.15753e-07 | PASS |
| `L24ns16:eig_reconstruction` | predeclared | 1e-10 | 5.63083e-16 | PASS |
| `L24ns8:symmetry` | predeclared | 1e-06 | 8.08217e-08 | PASS |
| `L24ns8:eig_reconstruction` | predeclared | 1e-10 | 3.37347e-16 | PASS |
| `L24ns8:dir_fd_lambda_min` | diagnostic | 0.001 | 6.78535e-06 | PASS |
| `L24ns8:eig_check_h0.02` | diagnostic | 0.113234 | 4.34058 | FAIL |
| `L24ns8:eig_check_h0.04` | diagnostic | 0.0283084 | 8.05629 | FAIL |
| `L24ns8:quadratic_residual_at_vertex` | predeclared | 0.05 | 1.24481 | FAIL |
| `L40ns2:symmetry` | predeclared | 1e-06 | 2.44795e-07 | PASS |
| `L40ns2:eig_reconstruction` | predeclared | 1e-10 | 1.86054e-15 | PASS |
| `L40ns2:eig_check_h0.02` | diagnostic | 0.195389 | 0.499422 | FAIL |
| `L40ns2:eig_check_h0.04` | diagnostic | 0.0488474 | 1.54129 | FAIL |
| `L40ns2:quadratic_residual_at_vertex` | predeclared | 0.05 | 0.212298 | FAIL |

predeclared gates: 14/19 passed; failed: L12ns16:quadratic_residual_at_vertex, L12ns32:quadratic_residual_at_vertex, L12ns8:quadratic_residual_at_vertex, L24ns8:quadratic_residual_at_vertex, L40ns2:quadratic_residual_at_vertex.  diagnostic probes: 3/12 passed.

## 3. Per-case results

| case | L | n_steps | J0 | ||g|| | max abs H | lambda_max | lambda_min | cond |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L12ns16 | 12 | 16 | 13.8393 | 11.2152 | 19.6488 | 20.876 | 0.0564996 | 369.5 |
| L12ns32 | 12 | 32 | 9.46255 | 7.92663 | 14.4585 | 15.3069 | 0.0361331 | 423.6 |
| L12ns8 | 12 | 8 | 19.2653 | 15.2392 | 26.4144 | 27.7214 | 0.0899072 | 308.3 |
| L24ns16 | 24 | 16 | 8.05585 | 5.52089 | 8.39411 | 8.42066 | -3.21596 | 182.7 |
| L24ns8 | 24 | 8 | 11.8734 | 8.11314 | 9.74957 | 9.78874 | -4.8872 | 99.26 |
| L40ns2 | 40 | 2 | 20.4881 | 14.521 | 19.3999 | 20.8391 | -0.835597 | 176.1 |

### Hessian (HVP, FP32 state)

`L12ns16` (diagonal 19.649, 18.027, 0.067, 0.288)

```
 19.6488   1.8610  -0.0600  -0.0690
 1.8610   18.0271   0.3858   0.7877
-0.0600   0.3858   0.0673  -0.0022
-0.0690   0.7877  -0.0022   0.2882
```

`L12ns32` (diagonal 14.458, 13.487, 0.041, 0.179)

```
 14.4585   1.2384  -0.0442  -0.0556
 1.2384   13.4869   0.2373   0.4809
-0.0442   0.2373   0.0413  -0.0004
-0.0556   0.4809  -0.0004   0.1789
```

`L12ns8` (diagonal 26.414, 25.111, 0.111, 0.492)

```
 26.4144   1.8305  -0.1291  -0.1756
 1.8305   25.1114   0.6458   1.2655
-0.1291   0.6458   0.1113   0.0000
-0.1756   1.2655   0.0000   0.4916
```

`L24ns16` (diagonal 8.394, -2.777, 0.028, 0.139)

```
 8.3941  -0.5023  -0.0830  -0.0995
-0.5022  -2.7769   0.5275   1.0606
-0.0830   0.5275   0.0279   0.0000
-0.0995   1.0606   0.0000   0.1390
```

`L24ns8` (diagonal 9.750, -4.119, 0.071, 0.242)

```
 9.7496   0.7159  -0.1419  -0.1985
 0.7159  -4.1195   0.8382   1.7271
-0.1419   0.8382   0.0707  -0.0000
-0.1985   1.7271  -0.0000   0.2421
```

`L40ns2` (diagonal 11.207, 19.400, 0.113, 0.155)

```
 11.2073  -2.1281  -0.1317  -0.1132
-2.1281   19.3999   1.7029   4.1038
-0.1317   1.7029   0.1126   0.0000
-0.1132   4.1038   0.0000   0.1546
```

## 4. HVP (AD) versus finite difference of the AD gradient

`L12ns32` worst relative difference 1.06644e-05 (14 relative entries, 2 absolute entries)

| i | j | HVP (fp32 state) | FD Richards (fp64 state) | FD h | FD h/2 | error | ok |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 14.4585 | 14.4587 | 14.4587 | 14.4587 | 1.06644e-05 | PASS |
| 0 | 1 | 1.23837 | 1.23837 | 1.23837 | 1.23837 | 2.02207e-06 | PASS |
| 0 | 2 | -0.0441751 | -0.0441752 | -0.0441752 | -0.0441752 | 2.56308e-07 | PASS |
| 0 | 3 | -0.055605 | -0.0556053 | -0.0556053 | -0.0556053 | 4.50935e-06 | PASS |
| 1 | 0 | 1.23837 | 1.23837 | 1.23837 | 1.23837 | 3.24119e-06 | PASS |
| 1 | 1 | 13.4869 | 13.4869 | 13.4868 | 13.4869 | 2.34453e-07 | PASS |
| 1 | 2 | 0.237274 | 0.237275 | 0.237275 | 0.237275 | 8.09958e-07 | PASS |
| 1 | 3 | 0.480863 | 0.480864 | 0.480863 | 0.480863 | 1.94147e-06 | PASS |
| 2 | 0 | -0.0441751 | -0.0441752 | -0.0441752 | -0.0441752 | 3.26421e-07 | PASS |
| 2 | 1 | 0.237274 | 0.237275 | 0.237275 | 0.237275 | 8.53634e-07 | PASS |
| 2 | 2 | 0.041326 | 0.0413261 | 0.0413261 | 0.0413261 | 1.26548e-06 | PASS |
| 2 | 3 | -0.000423622 | -0.000423621 | -0.000423621 | -0.000423621 | 3.71045e-10 | PASS |
| 3 | 0 | -0.055605 | -0.0556053 | -0.0556053 | -0.0556053 | 4.56209e-06 | PASS |
| 3 | 1 | 0.480863 | 0.480864 | 0.480863 | 0.480864 | 1.91544e-06 | PASS |
| 3 | 2 | -0.000423622 | -0.000423621 | -0.000423621 | -0.000423621 | 4.96963e-10 | PASS |
| 3 | 3 | 0.178874 | 0.178875 | 0.178875 | 0.178875 | 2.47431e-06 | PASS |

FP32-state vs FP64-state Hessian: max abs diff 0.000154194, relative to max |H| 1.06646e-05.

## 5. FP32 finite-difference step scan

`L12ns32` (reference: FP64-state Hessian)

| h | max abs diff | relative |
|---:|---:|---:|
| 0.0003 | 0.0428803 | 0.00296572 |
| 0.001 | 0.0212422 | 0.00146917 |
| 0.003 | 0.0180323 | 0.00124717 |
| 0.01 | 0.185264 | 0.0128134 |
| 0.03 | 4.13033 | 0.285665 |

## 5b. Eigenvalue check by forward-only second differences

`L12ns16` h=0.02 (roundoff floor 0.033): lambda[0]=20.88 vs 20.71 (ok); lambda[1]=16.84 vs 16.87 (ok); lambda[2]=0.2541 vs 0.1143 (NO); lambda[3]=0.0565 vs 0.2433 (NO)

`L12ns16` h=0.04 (roundoff floor 0.00825): lambda[0]=20.88 vs 20.87 (ok); lambda[1]=16.84 vs 15.78 (NO); lambda[2]=0.2541 vs 0.2453 (ok); lambda[3]=0.0565 vs 0.02374 (ok)


`L12ns32` h=0.02 (roundoff floor 0.0226): lambda[0]=15.31 vs 15.1 (NO); lambda[1]=12.66 vs 12.65 (ok); lambda[2]=0.1615 vs 0.2475 (ok); lambda[3]=0.03613 vs 0.06219 (ok)

`L12ns32` h=0.04 (roundoff floor 0.00564): lambda[0]=15.31 vs 15.3 (ok); lambda[1]=12.66 vs 11.69 (NO); lambda[2]=0.1615 vs 0.1589 (ok); lambda[3]=0.03613 vs 0.02727 (ok)


`L12ns8` h=0.02 (roundoff floor 0.0459): lambda[0]=27.72 vs 27.99 (ok); lambda[1]=23.89 vs 23.74 (ok); lambda[2]=0.4275 vs 0.3385 (ok); lambda[3]=0.08991 vs -0.08746 (ok)

`L12ns8` h=0.04 (roundoff floor 0.0115): lambda[0]=27.72 vs 27.68 (ok); lambda[1]=23.89 vs 23.02 (NO); lambda[2]=0.4275 vs 0.4374 (ok); lambda[3]=0.08991 vs 0.05055 (ok)


`L24ns8` h=0.02 (roundoff floor 0.0283): lambda[0]=9.789 vs 9.718 (ok); lambda[1]=0.9427 vs 1.094 (NO); lambda[2]=0.09862 vs 0.0269 (ok); lambda[3]=-4.887 vs -0.5466 (NO)

`L24ns8` h=0.04 (roundoff floor 0.00708): lambda[0]=9.789 vs 9.799 (ok); lambda[1]=0.9427 vs 1.333 (NO); lambda[2]=0.09862 vs 0.08256 (ok); lambda[3]=-4.887 vs 3.169 (NO)


`L40ns2` h=0.02 (roundoff floor 0.0488): lambda[0]=20.84 vs 21.34 (NO); lambda[1]=10.75 vs 10.77 (ok); lambda[2]=0.1184 vs 0.1587 (ok); lambda[3]=-0.8356 vs -0.821 (ok)

`L40ns2` h=0.04 (roundoff floor 0.0122): lambda[0]=20.84 vs 22.38 (NO); lambda[1]=10.75 vs 10.73 (ok); lambda[2]=0.1184 vs 0.1372 (ok); lambda[3]=-0.8356 vs -0.8053 (ok)


`L12ns32` directional curvature along the smallest-eigenvalue direction (`h = 0.0001`): FD-of-grad FP64 state `0.0361335`, FP32 state `0.035554`, HVP `lambda_min = 0.0361331`.

`L12ns32` FP64-state second differences h=0.02: lambda[0]=15.31 vs 15.68; lambda[1]=12.66 vs 12.95; lambda[2]=0.1615 vs 0.5695; lambda[3]=0.03613 vs 0.4345

`L12ns32` FP64-state second differences h=0.04: lambda[0]=15.31 vs 15.38; lambda[1]=12.66 vs 11.82; lambda[2]=0.1615 vs 0.2788; lambda[3]=0.03613 vs 0.135

`L24ns8` directional curvature along the smallest-eigenvalue direction (`h = 0.0001`): FD-of-grad FP64 state `-4.88716`, FP32 state `-4.82214`, HVP `lambda_min = -4.8872`.

## 6. Volume constraint and tangent spectrum

`L12ns16`: `V0 = 43.2815`, `||dV/dx|| = 48.6781`, max |d2V/dx2| = 86.4065.

tangent-space eigenvalues of `P H P`: 20.7149, 0.2727, 0.0586, -0.0000; condition number on the 3-dimensional tangent space 353.3.

volume normal unit vector: 0.7063, -0.7038, -0.0274, -0.0715
weakest tangent direction (eigenvalue 0.05863): -0.0130, 0.0329, -0.9969, -0.0696

diagonal curvature ratio max/min of the Hessian diagonal: 291.9

`L12ns32`: `V0 = 43.2815`, `||dV/dx|| = 48.6781`, max |d2V/dx2| = 86.4065.

tangent-space eigenvalues of `P H P`: 15.2183, 0.1817, 0.0384, 0.0000; condition number on the 3-dimensional tangent space 396.

volume normal unit vector: 0.7063, -0.7038, -0.0274, -0.0715
weakest tangent direction (eigenvalue 0.03843): -0.0133, 0.0280, -0.9992, -0.0235

diagonal curvature ratio max/min of the Hessian diagonal: 349.9

`L12ns8`: `V0 = 43.2815`, `||dV/dx|| = 48.6781`, max |d2V/dx2| = 86.4065.

tangent-space eigenvalues of `P H P`: 27.6211, 0.4447, 0.0910, 0.0000; condition number on the 3-dimensional tangent space 303.5.

volume normal unit vector: 0.7063, -0.7038, -0.0274, -0.0715
weakest tangent direction (eigenvalue 0.09102): 0.0122, -0.0356, 0.9953, 0.0893

diagonal curvature ratio max/min of the Hessian diagonal: 237.3

`L24ns16`: `V0 = 178.871`, `||dV/dx|| = 319.201`, max |d2V/dx2| = 428.676.

tangent-space eigenvalues of `P H P`: 2.2717, -0.6573, 0.0490, -0.0000; condition number on the 3-dimensional tangent space 46.33.

volume normal unit vector: 0.7480, -0.6592, -0.0303, -0.0709
weakest tangent direction (eigenvalue 0.04903): -0.0194, -0.0297, -0.8909, 0.4528

diagonal curvature ratio max/min of the Hessian diagonal: 301

`L24ns8`: `V0 = 178.871`, `||dV/dx|| = 319.201`, max |d2V/dx2| = 428.676.

tangent-space eigenvalues of `P H P`: 3.5763, -0.9194, 0.1031, -0.0000; condition number on the 3-dimensional tangent space 34.7.

volume normal unit vector: 0.7480, -0.6592, -0.0303, -0.0709
weakest tangent direction (eigenvalue 0.1031): -0.0191, -0.0295, -0.8903, 0.4541

diagonal curvature ratio max/min of the Hessian diagonal: 138

`L40ns2`: `V0 = 645.66`, `||dV/dx|| = 1445.09`, max |d2V/dx2| = 2334.54.

tangent-space eigenvalues of `P H P`: 14.3400, -0.7953, 0.1184, -0.0000; condition number on the 3-dimensional tangent space 121.1.

volume normal unit vector: 0.7519, -0.6550, -0.0308, -0.0687
weakest tangent direction (eigenvalue 0.1184): -0.0054, -0.0042, -0.9195, 0.3929

diagonal curvature ratio max/min of the Hessian diagonal: 172.3

## 7. Quadratic-model descent closure

`L12ns16`: steepest-descent direction `d = -g/||g||`, `alpha* = 0.537727` (stored 0.537727), `d^T H d = 20.8567`.

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.134432 | 12.4938 | -1.34549 | -1.50768 | -1.31922 | 0.01953 | 0.1205 |
| 0.5 | 0.268863 | 11.3964 | -2.44289 | -3.01536 | -2.26152 | 0.07424 | 0.2343 |
| 0.75 | 0.403295 | 10.491 | -3.34828 | -4.52304 | -2.8269 | 0.1557 | 0.3509 |
| 1 | 0.537727 | 9.72432 | -4.115 | -6.03072 | -3.01536 | 0.2672 | 0.4655 |
| 1.25 | 0.672158 | 9.06011 | -4.77921 | -7.5384 | -2.8269 | 0.4085 | 0.5773 |
| 1.5 | 0.80659 | 8.48941 | -5.34991 | -9.04608 | -2.26152 | 0.5773 | 0.6909 |
| 2 | 1.07545 | 7.54098 | -6.29835 | -12.0614 | 0 | 1 | 0.915 |

box-scale steps (`alpha_box = 0.119805` from the `|x - 1| <= 0.1` bound):

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.0299513 | 13.5125 | -0.326807 | -0.335911 | -0.326555 | 0.000771 | 0.02785 |
| 0.5 | 0.0599027 | 13.2029 | -0.636387 | -0.671821 | -0.634401 | 0.003121 | 0.05568 |
| 0.75 | 0.089854 | 12.9091 | -0.930266 | -1.00773 | -0.923536 | 0.007235 | 0.08327 |
| 1 | 0.119805 | 12.6279 | -1.21137 | -1.34364 | -1.19396 | 0.01437 | 0.1092 |
| 1.25 | 0.149757 | 12.3567 | -1.48265 | -1.67955 | -1.44568 | 0.02494 | 0.1328 |
| 1.5 | 0.179708 | 12.0982 | -1.74112 | -2.01546 | -1.67868 | 0.03586 | 0.1576 |

best measured multiple 2 (drop -6.29835); at the predicted vertex the measured drop is -4.115 (-29.7341 % of J0).

`L12ns32`: steepest-descent direction `d = -g/||g||`, `alpha* = 0.518646` (stored 0.518646), `d^T H d = 15.2833`.

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.129661 | 8.54685 | -0.915699 | -1.02778 | -0.899306 | 0.0179 | 0.1224 |
| 0.5 | 0.259323 | 7.79763 | -1.66492 | -2.05556 | -1.54167 | 0.07403 | 0.2346 |
| 0.75 | 0.388984 | 7.18071 | -2.28184 | -3.08334 | -1.92709 | 0.1555 | 0.3512 |
| 1 | 0.518646 | 6.66142 | -2.80114 | -4.11112 | -2.05556 | 0.2662 | 0.4677 |
| 1.25 | 0.648307 | 6.20713 | -3.25542 | -5.13889 | -1.92709 | 0.408 | 0.5786 |
| 1.5 | 0.777969 | 5.81622 | -3.64633 | -6.16667 | -1.54167 | 0.5772 | 0.6912 |
| 2 | 1.03729 | 5.1721 | -4.29045 | -8.22223 | 0 | 1 | 0.9164 |

box-scale steps (`alpha_box = 0.116495` from the `|x - 1| <= 0.1` bound):

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.0291237 | 9.23801 | -0.224542 | -0.230853 | -0.224371 | 0.0007589 | 0.02811 |
| 0.5 | 0.0582474 | 9.02538 | -0.437171 | -0.461706 | -0.43578 | 0.003182 | 0.05612 |
| 0.75 | 0.0873711 | 8.82357 | -0.638981 | -0.692559 | -0.634225 | 0.007444 | 0.08385 |
| 1 | 0.116495 | 8.63179 | -0.830766 | -0.923412 | -0.819706 | 0.01331 | 0.1115 |
| 1.25 | 0.145619 | 8.44587 | -1.01668 | -1.15426 | -0.992225 | 0.02406 | 0.1353 |
| 1.5 | 0.174742 | 8.26829 | -1.19426 | -1.38512 | -1.15178 | 0.03557 | 0.1598 |

best measured multiple 2 (drop -4.29045); at the predicted vertex the measured drop is -2.80114 (-29.6023 % of J0).

`L12ns8`: steepest-descent direction `d = -g/||g||`, `alpha* = 0.550385` (stored 0.550385), `d^T H d = 27.6884`.

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.137596 | 17.3922 | -1.87306 | -2.09686 | -1.83475 | 0.02045 | 0.1195 |
| 0.5 | 0.275192 | 15.8685 | -3.39681 | -4.19372 | -3.14529 | 0.07405 | 0.2346 |
| 0.75 | 0.412788 | 14.6092 | -4.65609 | -6.29059 | -3.93162 | 0.1556 | 0.351 |
| 1 | 0.550385 | 13.5351 | -5.7302 | -8.38745 | -4.19372 | 0.2681 | 0.4637 |
| 1.25 | 0.687981 | 12.6146 | -6.65064 | -10.4843 | -3.93162 | 0.4088 | 0.5764 |
| 1.5 | 0.825577 | 11.8169 | -7.44835 | -12.5812 | -3.14529 | 0.5777 | 0.6891 |
| 2 | 1.10077 | 10.473 | -8.79225 | -16.7749 | 0 | 1 | 0.9079 |

box-scale steps (`alpha_box = 0.124462` from the `|x - 1| <= 0.1` bound):

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.0311155 | 18.8041 | -0.461177 | -0.474177 | -0.460773 | 0.0008764 | 0.02819 |
| 0.5 | 0.062231 | 18.3675 | -0.897741 | -0.948354 | -0.894739 | 0.003344 | 0.05638 |
| 0.75 | 0.0933465 | 17.9535 | -1.31175 | -1.42253 | -1.3019 | 0.00751 | 0.08445 |
| 1 | 0.124462 | 17.5554 | -1.70988 | -1.89671 | -1.68225 | 0.01616 | 0.1093 |
| 1.25 | 0.155578 | 17.1742 | -2.09104 | -2.37088 | -2.03579 | 0.02642 | 0.1338 |
| 1.5 | 0.186693 | 16.8116 | -2.4537 | -2.84506 | -2.36253 | 0.03716 | 0.1595 |

best measured multiple 2 (drop -8.79225); at the predicted vertex the measured drop is -5.7302 (-29.7437 % of J0).

`L24ns8`: steepest-descent direction `d = -g/||g||`, `alpha* = 5.10137` (stored 5.10137), `d^T H d = 1.59038`.

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 1.27534 | 6.32808 | -5.54532 | -10.347 | -9.05366 | 0.6327 | 0.8659 |
| 0.5 | 2.55069 | 4.32037 | -7.55303 | -20.6941 | -15.5206 | 1.055 | 1.74 |
| 0.75 | 3.82603 | 3.28669 | -8.58671 | -31.0411 | -19.4007 | 1.259 | 2.615 |
| 1 | 5.10137 | 2.65478 | -9.21862 | -41.3882 | -20.6941 | 1.245 | 3.49 |
| 1.25 | 6.37672 | 2.22834 | -9.64506 | -51.7352 | -19.4007 | 1.011 | 4.364 |
| 1.5 | 7.65206 | 1.92006 | -9.95334 | -62.0822 | -15.5206 | 0.5593 | 5.237 |
| 2 | 10.2027 | 1.50402 | -10.3694 | -82.7763 | 3.55271e-15 | 1 | 6.983 |

box-scale steps (`alpha_box = 0.12394` from the `|x - 1| <= 0.1` bound):

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.030985 | 11.625 | -0.248419 | -0.251386 | -0.250622 | 0.008871 | 0.01194 |
| 0.5 | 0.06197 | 11.3866 | -0.486816 | -0.502771 | -0.499718 | 0.0265 | 0.03278 |
| 0.75 | 0.092955 | 11.1575 | -0.715868 | -0.754157 | -0.747286 | 0.04389 | 0.05349 |
| 1 | 0.12394 | 10.9382 | -0.935243 | -1.00554 | -0.993328 | 0.06211 | 0.07517 |
| 1.25 | 0.154925 | 10.7267 | -1.14668 | -1.25693 | -1.23784 | 0.07951 | 0.09615 |
| 1.5 | 0.18591 | 10.5212 | -1.35222 | -1.50831 | -1.48083 | 0.09511 | 0.1154 |

best measured multiple 2 (drop -10.3694); at the predicted vertex the measured drop is -9.21862 (-77.6409 % of J0).

`L40ns2`: steepest-descent direction `d = -g/||g||`, `alpha* = 0.79107` (stored 0.79107), `d^T H d = 18.3561`.

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.197767 | 17.9768 | -2.51124 | -2.87178 | -2.5128 | 0.0006222 | 0.1436 |
| 0.5 | 0.395535 | 16.0303 | -4.45777 | -5.74355 | -4.30766 | 0.03367 | 0.2884 |
| 0.75 | 0.593302 | 14.4688 | -6.01925 | -8.61533 | -5.38458 | 0.1054 | 0.4313 |
| 1 | 0.79107 | 13.1965 | -7.29153 | -11.4871 | -5.74355 | 0.2123 | 0.5754 |
| 1.25 | 0.988837 | 12.1437 | -8.34436 | -14.3589 | -5.38458 | 0.3547 | 0.7208 |
| 1.5 | 1.1866 | 11.2556 | -9.23243 | -17.2307 | -4.30766 | 0.5334 | 0.8663 |
| 2 | 1.58214 | 9.83347 | -10.6546 | -22.9742 | 0 | 1 | 1.156 |

box-scale steps (`alpha_box = 0.105916` from the `|x - 1| <= 0.1` bound):

| multiple | alpha | J measured | measured drop | linear drop | quadratic drop | quadratic residual | linear rel err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.0264789 | 20.1101 | -0.377923 | -0.3845 | -0.378065 | 0.0003751 | 0.0174 |
| 0.5 | 0.0529578 | 19.7463 | -0.741723 | -0.768999 | -0.743259 | 0.002071 | 0.03677 |
| 0.75 | 0.0794368 | 19.3963 | -1.09173 | -1.1535 | -1.09558 | 0.003533 | 0.05658 |
| 1 | 0.105916 | 19.0595 | -1.42862 | -1.538 | -1.43504 | 0.004496 | 0.07657 |
| 1.25 | 0.132395 | 18.7342 | -1.75382 | -1.9225 | -1.76162 | 0.004447 | 0.09618 |
| 1.5 | 0.158874 | 18.4194 | -2.06862 | -2.307 | -2.07534 | 0.003244 | 0.1152 |

best measured multiple 2 (drop -10.6546); at the predicted vertex the measured drop is -7.29153 (-35.5891 % of J0).

## 8. Scope and limitations

* Container-scale micro-rollouts (small `L`, short windows): the objective is a transient
  window mean, not a stationary drag; the numbers are local derivative data of that
  discrete objective and must not be read as physical drag coefficients.
* Deviation is reported against the internal references above (AD HVP vs finite
  differences of the same AD gradient, FP32 vs FP64 state).  No experimental or
  literature reference is involved; no engineering acceptance is claimed.
* The executor does not declare engineering usability; independent verification is
  left to a separate review.
