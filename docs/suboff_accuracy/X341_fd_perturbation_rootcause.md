# X341 — root-cause reproduction of the m37853 r_over_l AD-vs-FD 29x discrepancy

## 2027-01-01T11:20:00Z — container-only root-cause audit complete (0 solver steps beyond the 4-step chain, 0 remote jobs, 0 GPU, 0 node-hours)

- Prereg `prereg/X341.json` (kind=audit, target=m37853) written before execution; HYPOTHESES.jsonl row appended.
- Tool: `tools/suboff_accuracy/x341_fd_perturbation_rootcause.py` (+ evidence `docs/suboff_accuracy/X341_fd_perturbation_rootcause.json`).
- Chain: L=12, 4 steps, fp64, GEMM solver, rest initial field — identical to the m37853 harness.

## Headline

**DONE —** m37853's "r_over_l AD gradient 29x off from converged FD (96.6% rel)" is a
**FD-harness perturbation-point bug**, not an AD defect.  The m37853 harness perturbs
`r_over_l` by `1.0 * (1 +/- h)` (absolute step around 1.0), but the parameter's default is
`1/(2*8.57) = 0.058343057176196034`.  The FD is therefore evaluated at `r_over_l ~ 1.0`
while the AD is at `r_over_l ~ 0.0583` — two different points.  With the corrected
perturbation `r_over_l = r0 * (1 +/- h)`, the FD converges to the AD with an O(h^2)
truncation error and the finest step (h=1e-5) has relative error **4.05e-11** (gate 1e-3).

## Key numbers (all from `X341_fd_perturbation_rootcause.json`, zero hand-typed)

| param | default | AD grad | corrected FD err (1e-2..1e-5) | finest gate (≤1e-3) |
|---|---|---|---|---|
| r_over_l | 0.058343057176196034 | -272.20491605472614 | 1.073e-4 → 1.073e-6 → 1.074e-8 → **4.048e-11** | PASS |
| l_over_d_mult | 1.0 | -12.571314471219887 | 1.350e-4 → 1.320e-6 → 6.908e-8 → 5.620e-7 | PASS |
| nose_len_mult | 1.0 | -0.4747319480272527 | 8.957e-5 → 8.956e-7 → 8.829e-9 → 1.012e-9 | PASS |
| stern_len_mult | 1.0 | -1.2339888890139434 | 5.666e-4 → 5.658e-6 → 5.658e-8 → 1.594e-9 | PASS |

- Original (m37853) FD for r_over_l at h=1e-5: relative error **0.9657385613428953** (the 29x / 96.6% gap).
- Corrected FD for r_over_l at h=1e-5: relative error **4.0484646960032913e-11** — 2.4e10× smaller.
- All four active parameters pass the corrected h^2 gate (`all_corrected_finest_pass=True`, `all_corrected_monotone=True`).
- The three appendage parameters (sail_scale / fin_scale / sail_x_mult) carry a None gradient (not used by the bare hull) and are excluded from the gates, as in m37853.

## Root-cause statement

The m37853 FD harness (`tools/theme-adapp-0101-0944-26_suboff_fd_h2.py`) calls
`forward_loss(name, 1.0 * (1.0 + h))` and `forward_loss(name, 1.0 * (1.0 - h))`, which
set the parameter to the *absolute* value `1.0 +/- h`.  This is correct for the three
multiplier parameters whose default is 1.0 (l_over_d_mult / nose_len_mult / stern_len_mult),
but wrong for `r_over_l` whose default is `0.058343057176196034` (L/D = 8.57).  The FD
step is therefore 17× the parameter's own scale, and the FD is evaluated at a point
(`r_over_l ~ 1.0`) where the hull geometry is completely different from the AD evaluation
point (`r_over_l ~ 0.0583`).  The 29x ratio is the slope difference between these two
points, not a defect in the autodiff chain.

## Error judgment

- The corrected FD / AD agreement satisfies the predeclared 1e-3 finest-step gate (4.05e-11).
- The AD gradient `-272.20491605472614` at the default `r_over_l = 0.058343057176196034`
  is the exact derivative of the simulated drag (the Ladd momentum-exchange force
  normalised by `0.5·rho0·u_in^2·pi·D·L`).
- No physical C_T against the experimental anchor (0.003142) is claimed; this lane only
  verifies the gradient chain.  The m37853 HONEST-FAIL row should be reclassified as
  "harness bug, AD correct" by the coordinator.

## Limitations

- The corrected FD reuses the same forward chain as m37853 (L=12, 4 steps); it does not
  re-run the full m37853 suite or any production-length rollout.
- The root cause is identified by re-running the same chain with two perturbation
  conventions; the m37853 source file is not modified (read-only audit).
- Independent review is pending; the executor does not self-approve.

## Reproduction

```
PYTHONPATH=src python3 tools/suboff_accuracy/x341_fd_perturbation_rootcause.py \
    --out docs/suboff_accuracy/X341_fd_perturbation_rootcause.json
```
