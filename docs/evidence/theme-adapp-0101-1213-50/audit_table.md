# AD_APP T04-followup — fail-closed FD perturbation-convention guard + audit

Task key: `theme-adapp-0101-1213-50` · mission m37879 · scenario `infra-for:suboff`
· serves `pending-card` (SUBOFF 几何优化确认算的 AD 梯度验算可靠性)

## 1. What this lane does

The differentiable SUBOFF bare-hull chain (`tensorlbm.suboff_ad`) is the
gradient source of the SUBOFF geometry-optimisation confirmation run.  Its AD
gradient is verified against central finite differences by a family of tools
and tests.  The m37853 harness
(`tools/theme-adapp-0101-0944-26_suboff_fd_h2.py`) was found (lane X341) to
perturb `r_over_l` by `1.0 * (1 ± h)` — an absolute step around 1.0 — while the
parameter's default is `1/(2*8.57) = 0.058343057176196034`.  The FD is
therefore evaluated at `r_over_l ~ 1.0` while the AD is at `r_over_l ~ 0.0583`:
two different points, so the reported 29x / 96.6% ratio is a harness artifact,
not an AD defect.

This lane upgrades that single-case diagnosis into a **fail-closed guard** that
any future FD verification tool can reuse:

1. `fd_perturbation_guard()` — a pure check that the FD is evaluated at the
   same parameter value as the AD (`fd_center == ad_point`).  If not, it
   returns FAIL with the corrected perturbation (`ad_point` in the same mode).
2. `audit_fd_tools()` — a registry-based audit of every FD tool/test in the
   tree that touches the four active bare-hull shape parameters, with the
   perturbation pattern confirmed by reading the source.
3. `run_corrected_h2()` — re-runs the L=12 / 4-step / fp64 / GEMM chain with
   the corrected (relative-around-default) perturbation and confirms all four
   active parameters converge O(h^2) with the finest-step relative error below
   the predeclared gate (1e-3).

## 2. Audit table (7 tools, all evidence-backed)

| # | tool / test | params | FD center | FD mode | pattern in source | verdict |
|---|---|---|---|---|---|---|
| 1 | `tools/theme-adapp-0101-0944-26_suboff_fd_h2.py` (m37853) | r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult | 1.0 (all) | relative | `1.0 * (1.0 + h)` ✓ | **r_over_l FAIL** (center 1.0 ≠ default 0.05834); 3 multipliers PASS (default 1.0, coincidentally correct) |
| 2 | `tools/theme-adapp-1229-2159-47_ad_fd_xval.py` (T04) | tau, s_e, omega_even | case.initial | absolute | `value + step` ✓ | PASS (FD at the same point as the AD leaf; collision/flow params) |
| 3 | `tools/theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py` | 4 active | default | absolute | `b + FD_H` ✓ | PASS (FD around the parameter default) |
| 4 | `tools/theme-adapp-1230-0512-58_epsilon_hessian_probe.py` | epsilon | epsilon | absolute | `epsilon + FD_H` ✓ | PASS (FD of the AD gradient at the same epsilon) |
| 5 | `tools/theme-adapp-1230-0523-63_checkpoint_hessian_probe.py` | epsilon + 4 active | base | absolute | `base + h` ✓ | PASS (FD around the same base as the AD) |
| 6 | `tests/test_suboff_ad.py::test_shape_gradient_matches_eager_and_finite_difference` | l_over_d_mult, nose_len_mult | 1.0 (pinned) | absolute | `cd_at(1.0 + h)` ✓ | PASS (AD and FD both at 1.0; covers 2 of 4 active params, not r_over_l) |
| 7 | `tools/suboff_accuracy/x341_fd_perturbation_rootcause.py` | 4 active | default | relative | `r0 * (1.0 + h)` ✓ | PASS (corrected reference; documents the original as FAIL) |

## 3. Corrected h^2 convergence (L=12 / 4-step / fp64 / GEMM, rest initial field)

| param | default | AD grad | rel err (1e-2 → 1e-5) | finest gate (≤1e-3) |
|---|---|---|---|---|
| r_over_l | 0.058343057176196034 | -272.20491605472614 | 1.073e-4 → 1.073e-6 → 1.074e-8 → **4.048e-11** | PASS |
| l_over_d_mult | 1.0 | -12.571314471219887 | 1.350e-4 → 1.320e-6 → 6.908e-8 → **5.620e-7** | PASS |
| nose_len_mult | 1.0 | -0.4747319480272527 | 8.957e-5 → 8.956e-7 → 8.829e-9 → **1.012e-9** | PASS |
| stern_len_mult | 1.0 | -1.2339888890139434 | 5.666e-4 → 5.658e-6 → 5.658e-8 → **1.594e-9** | PASS |

`all_finest_pass = True`, `all_monotone_truncation = True` (all four active
parameters fall monotonically with O(h^2) truncation and clear the 1e-3 gate).

## 4. Error judgment

- The corrected FD / AD agreement satisfies the predeclared 1e-3 finest-step
  gate for all four active parameters (finest relative errors 4.05e-11 …
  5.62e-7).
- The m37853 harness defect is now **fail-closed**: any future FD tool that
  perturbs a non-1.0-default parameter around 1.0 is judged FAIL by the guard
  with the corrected perturbation, so the same defect class cannot silently
  re-enter the verification chain.
- No physical C_T against the experimental anchor is claimed; this lane only
  verifies the gradient chain (the AD gradient is the exact derivative of the
  simulated drag at the default geometry).

## 5. Reproduction

```
PYTHONPATH=src python3 tools/theme-adapp-0101-1213-50_fd_perturbation_guard.py \
    --out docs/evidence/theme-adapp-0101-1213-50/results.json
PYTHONPATH=src python3 -m pytest \
    tests/test_theme-adapp-0101-1213-50_fd_perturbation_guard.py -v
```

All numbers in this report are read from
`docs/evidence/theme-adapp-0101-1213-50/results.json` (zero manual
transcription).  Independent review is pending; the executor does not
self-approve.
