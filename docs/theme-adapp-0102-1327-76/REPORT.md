# theme-adapp-0102-1327-76 — flow-parameter (Reynolds number) differentiability probe on the full SUBOFF AD chain

**Headline: DONE — implementation complete, pending independent verification — dJ/dre finite, AD vs centred-FD rel err 9.92e-7 (gate 1e-4); re ranks 5/5 (score 2.07) below all four geometry multipliers.**

## 1. Case introduction

The production differentiable SUBOFF bare-hull chain (D3Q19, GEMM differentiable step, windowed
drag objective) declares in `SuboffAdConfig.__post_init__` that the physical parameters `re` and
`u_in` may be tensor-valued (`_validate_positive_scalar(..., allow_tensor=True)`), and the GEMM
step's `_validate_tau` explicitly preserves the autograd connection for a 0-dim `tau`.  No probe
had ever verified that the graph actually survives the `tau -> collision -> probe force ->
objective` path, and the T09 sensitivity ranking (theme-adapp-0101-1708-59) covered only the four
geometry multipliers.  This probe closes both gaps: it differentiates the windowed drag objective
w.r.t. the Reynolds number `re` (the kinematic viscosity) and merges the `re` row into the T09
ranking so the flow parameter is directly comparable with the geometry parameters.

| quantity | value |
|---|---|
| lattice / solver | D3Q19, GEMM differentiable step, `form=split` |
| grid (nx, ny, nz) | (72, 25, 25) |
| L / n_steps | 12.0 / 20 |
| dtype / device | float64 / CPU (single process) |
| Re / u_in / epsilon | 1000.0 / 0.06 / 0.5 |
| walls / init / checkpoint | free-slip / rest / True |
| objective | windowed drag coefficient `cs + lam*dv^2`, `ref = {S_ref:1, V0:1, lam:0}` |
| FD step | centred, `h_rel = 1e-3` (h = 1.0 in `re`) |

## 2. Method

1. Build a leaf tensor `re = tensor(1000.0, float64, requires_grad=True)` and pass it through
   `SuboffAdConfig(re=...)`; `cfg.tau = 0.5 + 3*u_in*L/re` is then a graph-connected 0-dim tensor.
2. Run the single-rank `sharded_rollout` (the same rollout `suboff_shape_opt._objective` uses) and
   reconstruct the identical loss `cs + lam*dv^2` (same `s_ref`/`v0`/`lam`), so the `re` row sits
   on the same objective as the geometry rows.
3. AD: `torch.autograd.grad(loss, re_leaf)`.  FD: two extra rollouts at `re = 1000 ± 1.0`,
   centred difference `(J+ - J-)/(2h)`.
4. Geometry rows: computed exactly as T09 via `sopt._objective` (1 AD + 8 FD evaluations).
5. Score (dimensionless, comparable across parameters): `|dJ/dtheta| * theta0`, i.e. the gradient
   of `J` w.r.t. the *relative* parameter `x = theta/theta0`; for `re` this is `|dJ/dre| * re0`.
6. Gate (predeclared, not relaxed after seeing results): `dJ/dre` finite and non-zero, and
   `|AD - FD| / max(|AD|, |FD|) <= 1e-4` for every parameter.

Reproduction (repository root):

    PYTHONPATH=src python3 examples/theme-adapp-0102-1327-76_flow_param_sensitivity.py \
        --steps 20 --out docs/evidence/theme-adapp-0102-1327-76/flow_param_sensitivity.json
    PYTHONPATH=src python3 -m pytest tests/test-theme-adapp-0102-1327-76_flow_param_ad.py -q

## 3. Computed results (from `flow_param_sensitivity.json`, zero hand-copied numbers)

Objective at `re = 1000`: `J = cs = 649.8732027996925`, solid volume `43.28150617726007`.

`re` probe: `J(re+1) = 649.8711309553092`, `J(re-1) = 649.8752787755701`,
`AD dJ/dre = -0.0020739080730769045`, `FD dJ/dre = -0.002073910130434342`,
relative error `9.92018606511901e-07`, AD wall `12.468 s`.

Merged five-parameter ranking (rank, parameter, kind, score, AD gradient, AD/FD rel err):

| rank | parameter | kind | score | AD dJ/dparam | AD/FD rel err |
|---:|---|---|---:|---:|---:|
| 1 | l_over_d_mult | geometry | 284.028 | -284.028 | 1.965e-06 |
| 2 | r_over_l | geometry | 200.9 | 3443.2 | 5.221e-08 |
| 3 | stern_len_mult | geometry | 23.74 | -23.7439 | 5.780e-06 |
| 4 | nose_len_mult | geometry | 9.267 | -9.26723 | 9.135e-07 |
| 5 | re | flow | 2.074 | -0.00207391 | 9.920e-07 |

Verdict block: `all_ad_finite=true`, `re_ad_finite=true`, `re_ad_nonzero=true`,
`re_ad_fd_rel_err=9.92018606511901e-07`, `max_ad_fd_rel_err=5.779734017169386e-06`,
`ad_fd_ok=true`, `re_gate_ok=true`.

## 4. Result figure

`sensitivity_ranking.png` (this directory): log-scale bar chart of the five dimensionless scores;
the red bar is the flow parameter probed here.  No flow-field contour is attached because the
observable of this probe is a scalar gradient, not a field; the figure is the ranking itself.

## 5. Notes and limits

- The graph *does* survive the full chain: `dJ/dre` is finite, non-zero, and matches centred FD to
  ~1e-6, so the tensor-`re` declaration in `SuboffAdConfig` is real, not vestigial.
- Engineering reading: at this configuration the flow parameter is the **least** sensitive
  direction (score 2.07, ~1.4e-2 of the top geometry score 284).  A resistance-optimization budget
  should go to geometry (length multiplier first, then radius), not to viscosity/Re.
- Limits: single configuration (L=12, Re=1000, 20-step window, rest init, free-slip).  The ranking
  is configuration-dependent; a full-scale (L=120) confirmation run is out of scope here.  The
  `u_in` parameter was not probed (it enters the same `tau` and the `cs` denominator; a follow-up
  can add it with the same harness).  No performance claim is made.

## 6. Error judgement

Reference = centred finite difference (the standard independent check for an AD gradient; no
experimental reference applies to a gradient of a simulated objective).

| quantity | AD | FD | rel err | < 3%? |
|---|---:|---:|---:|---|
| dJ/dre | -0.0020739080730769045 | -0.002073910130434342 | 9.92e-07 | yes |
| dJ/dl_over_d_mult | -284.028 | (FD in JSON) | 1.97e-06 | yes |
| dJ/dr_over_l | 3443.2 | (FD in JSON) | 5.22e-08 | yes |
| dJ/dstern_len_mult | -23.7439 | (FD in JSON) | 5.78e-06 | yes |
| dJ/dnose_len_mult | -9.26723 | (FD in JSON) | 9.14e-07 | yes |

All five gradients agree with centred FD to <= 5.8e-6 relative error, far below the 3% bar and the
predeclared 1e-4 gate.  This is a development probe: the result is "implementation complete,
pending independent verification" — the engineering acceptance of the sensitivity ranking is left
to an independent verification ticket.
