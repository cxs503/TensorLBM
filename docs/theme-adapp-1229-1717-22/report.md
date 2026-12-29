# theme-adapp-1229-1717-22: SUBOFF AD geometry sensitivity

**Overall predeclared checks: PASS.**

## 1. Case and predeclared design

The case is the bare-hull SUBOFF differentiable GEMM chain at small scale. The objective is the window-mean drag coefficient `J = C_s` because the volume penalty weight is zero. Four hull axes are expected to be active; three appendage axes are structural zero controls for the bare-hull SDF.

| setting | value |
|---|---|
| L | 12.0 |
| dtype | float64 |
| solver/form | gemm/split |
| initial field | rest |
| Re | 1000.0 |
| u_in | 0.06 |
| epsilon | 0.5 |
| windows | 4, 8 |
| FD relative step | 0.001 |
| AD/FD rule | atol=1e-08, rtol=0.001 |
| threads | 1 |

Predeclared hypotheses: H1 all four hull axes are nonzero; H2 all three appendage axes have zero AD and FD gradients; H3 the first two nonzero sensitivity ranks are identical at both windows. The acceptance rule was fixed before the run.

## 2. Method

For each window, the tool runs one AD evaluation and two forward evaluations per geometry axis from the same rest field. It computes `g = dJ/dtheta`, the scaled gradient `theta0*g`, and the elasticity `E = theta0*g/J0`. The reported +1% response is the first-order prediction `0.01*E`; it is not a nonlinear finite perturbation.

## 3. Results

### Window 4 (J=25.9940313137)

| rank | parameter | g_AD | g_FD | abs error | tolerance | E_AD | +1% predicted | AD/FD |
|---|---|---|---|---|---|---|---|---|
| 1 | l_over_d_mult | -12.56795049 | -12.56796708 | 1.659e-05 | 1.257e-02 | -0.4834937 | -0.483494% | PASS |
| 2 | r_over_l | 173.4056206 | 173.4056236 | 2.994e-06 | 1.734e-01 | 0.38920527 | 0.389205% | PASS |
| 3 | stern_len_mult | -1.233658683 | -1.233665664 | 6.981e-06 | 1.234e-03 | -0.047459306 | -0.0474593% | PASS |
| 4 | nose_len_mult | -0.4746049135 | -0.4746044884 | 4.251e-07 | 4.746e-04 | -0.018258227 | -0.0182582% | PASS |
| 5 | sail_scale | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |
| 6 | fin_scale | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |
| 7 | sail_x_mult | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |

### Window 8 (J=19.2602086791)

| rank | parameter | g_AD | g_FD | abs error | tolerance | E_AD | +1% predicted | AD/FD |
|---|---|---|---|---|---|---|---|---|
| 1 | l_over_d_mult | -9.025893973 | -9.025907322 | 1.335e-05 | 9.026e-03 | -0.46862909 | -0.468629% | PASS |
| 2 | r_over_l | 120.3111459 | 120.3111384 | 7.494e-06 | 1.203e-01 | 0.36444673 | 0.364447% | PASS |
| 3 | stern_len_mult | -0.8343574252 | -0.8343623306 | 4.905e-06 | 8.344e-04 | -0.043320269 | -0.0433203% | PASS |
| 4 | nose_len_mult | -0.331597591 | -0.3315972819 | 3.091e-07 | 3.316e-04 | -0.017216718 | -0.0172167% | PASS |
| 5 | sail_scale | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |
| 6 | fin_scale | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |
| 7 | sail_x_mult | 0 | 0 | 0.000e+00 | 1.000e-08 | 0 | 0% | PASS |

### Window drift

| parameter | E first | E last | relative change |
|---|---|---|---|
| r_over_l | 0.38920527 | 0.36444673 | -0.0636131 |
| sail_scale | 0 | 0 | 0 |
| fin_scale | 0 | 0 | 0 |
| l_over_d_mult | -0.4834937 | -0.46862909 | 0.0307442 |
| nose_len_mult | -0.018258227 | -0.017216718 | 0.0570432 |
| stern_len_mult | -0.047459306 | -0.043320269 | 0.0872123 |
| sail_x_mult | 0 | 0 | 0 |

### Predeclared checks

| check | result |
|---|---|
| ad_fd_all_pass | PASS |
| hull_nonzero_all_pass | PASS |
| appendage_zero_all_pass | PASS |
| top_two_stable | PASS |
| all_nonzero_relative_errors_below_3pct | PASS |

## 4. Error judgment

The maximum relative AD/FD discrepancy over nonzero axes is 5.879132e-06. The explicit answer to whether every nonzero AD/FD discrepancy is below 3% is **YES**. Zero axes are judged by the predeclared absolute threshold, not by a relative ratio.

There is no experimental or literature drag reference in this small-window audit, so no accuracy claim against physical SUBOFF data is made. The only reference is the independent central finite difference of the same differentiable objective.

## 5. Interpretation and limitations

The ranking is a sensitivity ranking of the short-window objective, not a proof of steady drag improvement. The rest initialization produces a large startup transient at these window lengths. The result applies only to the recorded L, precision, initial field, and windows; it must not be extrapolated to production-scale stationary resistance or to appendage geometry.

## 6. Reproduction and provenance

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1717_22_shape_sensitivity.py \
  --out-dir docs/theme-adapp-1229-1717-22
```

- Source commit at run time: `25013019d72ca5eb7204c8df673ee44f7ac05024`
- Tool SHA256: `722ef947a7ff8686c5e4af773c67c9dc66472ef5f7481c3615888c71e0bc3dd2`
- Raw audit SHA256: `6f0460fcf5daf1d68b05a80d5e21b5e9946f5517f3a4ae5f6b42cffa97074709`
- Status: pending independent review.
