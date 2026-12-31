# Independent adversarial audit — 20-step GEMM-vs-eager gradient equivalence (MRT / cumulant)

Audited artifact (read-only, not modified by this audit):

- `docs/evidence/adapp_1231_1021_17/README.md`, `docs/evidence/adapp_1231_1021_17/gemm_eager_multistep_grad_evidence.json`
- `tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py`
- scope extension (same harness design): `tests/test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py`, `docs/evidence/adapp_1231_1401_12/gemm_eager_grad_evidence.json`
- last commit touching the audited artifact: `e50d4a19071b`
- sha256 of the audited files:
  - `docs/evidence/adapp_1231_1021_17/gemm_eager_multistep_grad_evidence.json` `d47c4e44a406dd0a`
  - `tests/test_theme_adapp_1231_1021_17_gemm_multistep_grad.py` `47bb2d5c7e6e8d57`
  - `docs/evidence/adapp_1231_1401_12/gemm_eager_grad_evidence.json` `dbf9360d46f36756`
  - `tests/test_theme_adapp_1231_1401_12_gemm_mrt_cumulant_grad.py` `8703f64d6be8560d`

## 0. Disposition

**Request changes (evidence framing).** No solver defect was found; the six archived numbers
reproduce exactly. The audit's finding is that two of the three operator arms do not compare
two implementations: both chains call the same collision-kernel object, so the comparison is
an identity and has no detection power for defects of that kernel. This is a deviation
statement about evidence strength, not an engineering-acceptance verdict; acceptance stays
with a separate verification task.

| # | severity | finding | status |
|---|---|---|---|
| F1 | high (evidence) | cumulant arm is a shared-kernel identity comparison in both harnesses | open |
| F2 | medium | the negative control does not establish detection power (MRT only, parameter mismatch only) | open |
| F3 | low-medium | the '~1.6e3x expected multi-step accumulation' reading is misattributed | open |
| F4 | low | archived evidence has no source binding (commit / file hash) | open |

## 1. Predeclared gates (fixed before any result was inspected)

- audited contract: `rel_err <= 1e-06` for both `dL/dtau` and `dL/df0`;
- reproduction gate: archived vs re-run relative difference `<= 1e-09`;
- sensitivity gate: every arm must turn red for a relative defect `eps <= 1e-05` in the kernel only the GEMM chain resolves (`gemm_only`); injection grid `1e-09, 1e-07, 1e-06, 1e-05, 1e-04, 1e-03, 1e-02`;
- FD gate: kernel VJP vs 4th-order central difference along `>= 8` random directions must agree to `<= 1e-06` relative to be recorded as consistent with central differences;
- step sweep: `[1, 2, 5, 10, 20]`.

## 2. Reproduction of the archived rows (independent rollout)

| operator | rel_err_tau archived | re-run | rel. diff | rel_err_f0 archived | re-run | rel. diff | within gate |
|---|---|---|---|---|---|---|---|
| bgk | 6.411e-10 | 6.411e-10 | 0.000e+00 | 2.246e-15 | 2.246e-15 | 0.000e+00 | True |
| mrt | 9.387e-15 | 9.387e-15 | 0.000e+00 | 5.590e-15 | 5.590e-15 | 0.000e+00 | True |
| cumulant | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | True |

Archived rows are also arithmetically consistent: recomputing `|g_gemm - g_eager| / |g_eager|`
from the archived gradients reproduces the archived `rel_err_tau` for every row
(bgk, mrt, cumulant).

## 3. What each arm actually compares

| operator | kernel resolved by the GEMM chain | eager kernel handed by the multi-step harness | same object | forward bit-identical steps | forward rel L2 (20 steps) |
|---|---|---|---|---|---|
| bgk | `tensorlbm.gemm_step.collide_gemm` | `tensorlbm.solver3d.collide_bgk3d` | False | 0/20 | 1.083e-15 |
| mrt | `tensorlbm.solver3d.collide_mrt3d_fused` | `tensorlbm.solver3d.collide_mrt3d` | False | 0/20 | 4.156e-15 |
| cumulant | `tensorlbm.cumulant.collide_cumulant_d3q19` | `tensorlbm.cumulant.collide_cumulant_d3q19` | True | 20/20 | 0.000e+00 |

Streaming implementation of each chain (the only remaining difference when the collision
kernel is shared):

| operator | GEMM chain streaming | eager chain streaming | same object | streaming output bit-identical (all steps) |
|---|---|---|---|---|
| bgk | `tensorlbm.gemm_step.stream_` | `tensorlbm.solver3d.stream3d` | False | False |
| mrt | `tensorlbm.gemm_step.stream_` | `tensorlbm.solver3d.stream3d` | False | False |
| cumulant | `tensorlbm.gemm_step.stream_` | `tensorlbm.solver3d.stream3d` | False | True |

The same object identity holds for the single-step harness (resolved from its source AST and
module namespace at run time):

| operator | single-step harness eager kernel | same object as GEMM chain | archived g_gemm == g_eager | archived rel_err |
|---|---|---|---|---|
| bgk | `tensorlbm.solver3d.collide_bgk3d` | False | False | 3.871e-13 |
| mrt | `tensorlbm.solver3d.collide_mrt3d` | False | False | 1.785e-16 |
| cumulant | `tensorlbm.cumulant.collide_cumulant_d3q19` | True | True | 0.000e+00 |

## 4. Detection power (predeclared defect-injection grid)

Defect model: collision kernel output scaled by (1 + eps), autograd-consistent.

| arm | mode | kernels shared | min detectable eps (tau) | (f0) | (any) | meets gate | identity comparison |
|---|---|---|---|---|---|---|---|
| bgk | gemm_only | False | 1e-07 | 1e-07 | 1e-07 | True | False |
| mrt | gemm_only | False | 1e-07 | 1e-07 | 1e-07 | True | False |
| cumulant | gemm_only | True | 1e-07 | 1e-07 | 1e-07 | True | False |
| cumulant | shared | True | n/a | n/a | n/a | False | True |

Full grid for the shared-kernel arm (rel_err of `dL/dtau` / `dL/df0`):

| eps | 1e-09 | 1e-07 | 1e-06 | 1e-05 | 1e-04 | 1e-03 | 1e-02 |
|---|---|---|---|---|---|---|---|
| rel_err_tau | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| rel_err_f0 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| dL/dtau of the GEMM chain (absolute) | 1.209591e-03 | 1.209595e-03 | 1.209639e-03 | 1.210074e-03 | 1.214438e-03 | 1.258930e-03 | 1.800915e-03 |
| dL/dtau of the eager chain (absolute) | 1.209591e-03 | 1.209595e-03 | 1.209639e-03 | 1.210074e-03 | 1.214438e-03 | 1.258930e-03 | 1.800915e-03 |

The absolute gradients move with the injected defect in *both* chains (largest rung: GEMM chain dL/dtau x1.4889, eager chain x1.4889), so the defect is applied and its gradient effect is real; only the comparison between the chains is blind to it.

Parameter-mismatch control of the audited harness (GEMM chain at `tau + 1e-3`), measured here for
all three operators (the audited test runs it for MRT only):

| operator | rel_err_tau | rel_err_f0 | red |
|---|---|---|---|
| bgk | 8.993e-03 | 1.855e-06 | True |
| mrt | 8.706e-03 | 1.798e-06 | True |
| cumulant | 8.761e-03 | 1.714e-06 | True |

## 5. Step sweep and the growth reading

| operator | steps | rel_err_tau | rel_err_f0 | forward rel L2 | amplification (grad / forward) | non-equilibrium share of the loss |
|---|---|---|---|---|---|---|
| bgk | 1 | 3.871e-13 | 3.920e-16 | 1.786e-16 | 2.167e+03 | -2.551e-03 |
| bgk | 2 | 1.567e-13 | 4.686e-16 | 2.386e-16 | 6.567e+02 | 7.597e-04 |
| bgk | 5 | 4.486e-12 | 6.211e-16 | 3.311e-16 | 1.355e+04 | -4.130e-06 |
| bgk | 10 | 1.806e-10 | 1.116e-15 | 5.472e-16 | 3.301e+05 | 3.836e-07 |
| bgk | 20 | 6.411e-10 | 2.246e-15 | 1.083e-15 | 5.921e+05 | -5.508e-07 |
| mrt | 1 | 1.785e-16 | 3.764e-16 | 5.758e-16 | 3.101e-01 | -3.743e-03 |
| mrt | 2 | 4.915e-15 | 5.574e-16 | 6.418e-16 | 7.658e+00 | 2.789e-03 |
| mrt | 5 | 2.141e-15 | 1.159e-15 | 1.090e-15 | 1.964e+00 | -9.812e-05 |
| mrt | 10 | 2.768e-15 | 2.638e-15 | 2.069e-15 | 1.338e+00 | 2.200e-06 |
| mrt | 20 | 9.387e-15 | 5.590e-15 | 4.156e-15 | 2.259e+00 | -4.904e-07 |
| cumulant | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | -1.940e-03 |
| cumulant | 2 | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | 1.087e-05 |
| cumulant | 5 | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | -1.499e-05 |
| cumulant | 10 | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | -6.787e-07 |
| cumulant | 20 | 0.000e+00 | 0.000e+00 | 0.000e+00 | n/a | -5.951e-07 |

| operator | rel_err_tau growth 20/1 | forward growth 20/1 | amplification growth 20/1 |
|---|---|---|---|
| bgk | 1656.0 | 6.06 | 273.2 |
| mrt | 52.6 | 7.22 | 7.3 |
| cumulant | n/a | n/a | n/a |

## 6. Independent kernel-gradient check (not present in the audited artifact)

`L = sum(K(f0, tau)^2)` for the collision kernel in isolation, autograd VJP vs central differences.

| kernel | max directional rel err (4th order) | (2nd order) | tau rel err | within gate |
|---|---|---|---|---|
| `gemm_bgk` | 4.823e-11 | 3.553e-09 | 1.412e-10 | True |
| `gemm_mrt` | 2.731e-11 | 1.851e-09 | 3.081e-10 | True |
| `gemm_cumulant` | 3.899e-11 | 2.921e-09 | 1.163e-10 | True |
| `eager_bgk` | 4.106e-11 | 2.198e-09 | 1.055e-10 | True |
| `eager_mrt` | 5.853e-11 | 2.655e-09 | 3.384e-11 | True |

## 6b. Rollout-level gradient check of the chain under audit (independent of any eager chain)

`L = sum(f_T^2)` after the audited 20-step GEMM-form rollout; autograd VJP vs central differences
along the same random directions. This is the independent evidence the cumulant arm of the audited
harness cannot give, because it does not involve a second implementation.

| operator | max directional rel err (4th order) | (2nd order) | tau rel err (4th order) | within gate |
|---|---|---|---|---|
| bgk | 4.634e-11 | 4.507e-09 | 4.031e-08 | True |
| mrt | 4.792e-11 | 2.917e-09 | 2.876e-09 | True |
| cumulant | 2.428e-11 | 2.468e-09 | 1.960e-09 | True |

## 7. Findings

### F1 (high, evidence) — the cumulant arm compares a function with itself

Evidence: the GEMM chain resolves `tensorlbm.cumulant.collide_cumulant_d3q19` and the audited harness hands the eager chain the
same object (`kernels_shared_object = True`); the two
chains are bit-identical at 20/20 steps; a relative defect of up to 1e-02 injected into that shared kernel leaves
`rel_err_tau = 0.000e+00` and `rel_err_f0 = 0.000e+00` (minimum detectable eps: none). The comparison arithmetic itself is live —
a defect of 1e-07 injected into the GEMM-only resolution path turns
both gradients red — and the parameter-mismatch control is red for cumulant too (`rel_err_tau = 8.761e-03`), so the blindness is specific to kernel defects.

Reading: for cumulant the audited artifact does not show that a GEMM-form backward reproduces an
eager-form backward, because the GEMM step has no distinct cumulant implementation. Both chains
run the same collision kernel object and then two different streaming implementations whose
outputs agree bit-for-bit at every step; the arm therefore measures only that the two streaming
implementations agree. The single-step harness has the same property (same kernel object, archived
gradients bitwise equal).

Scope of the blindness: a defect *inside* the shared kernel function is invisible. A defect
introduced by replacing the module attribute (for example a refactor that swaps the kernel the
GEMM step dispatches to) would be visible, because the audited harness captured the original
object at import time and the GEMM step resolves the attribute at call time.

Impact: the non-BGK gradient evidence cited as a prerequisite for trustworthy shape-optimisation
gradients rests, for cumulant, on an identity. No wrong number is published — the archived values
are correct — but the evidence does not support the claim it is read as supporting.

### F2 (medium) — the negative control does not establish detection power

The audited control runs the GEMM chain at `tau + 1e-3` and is asserted only for MRT. It shows that a
parameter mismatch is visible; it does not show that a kernel defect is visible, and it is not run
for the cumulant arm at all. The audited README's sentence 'so the harness has detection power'
over-generalises from that control to all arms.

### F3 (low-medium) — the growth reading is misattributed

The quoted single-step number is the same measurement as step 1 of the audited harness (bgk: re-run 3.871e-13), so the 1656x ratio is reproducible under a controlled sweep.
But the forward difference between the chains grows only 6.1x
over the same 20 steps, while the gradient-per-forward amplification grows 273x: the growth is dominated by the conditioning of
`dL/dtau` for this loss, not by 'expected multi-step accumulation'. The sweep is also
non-monotone (step 2 is below step 1).

Measured support for the conditioning reading: the loss splits into an equilibrium part
`L_eq = sum(feq^2)`, which does not depend on tau at all, and a remainder. At 1 step the
remainder is |L - L_eq|/L = 2.551e-03 of the loss (amplification 2167); at 20 steps it is 5.508e-07 (amplification 592115).
The amplification is of the same order as the inverse of that share (measured 5.9e+05 vs 1/share = 1.8e+06 at 20 steps), which is what
a cancellation of this kind predicts. The tau gradient is the derivative of a term that is a
small fraction of the loss, so its relative round-off error is amplified accordingly, while the
forward states themselves agree to 1.083e-15.

### F4 (low) — no source binding in the archived evidence

The archived JSON carries a task key, a description and a config, but no commit id or file hash of
the code that produced it. The values reproduce exactly on the audited commit, so there is no
impact today; a source binding would make the reproduction claim self-contained.

## 8. Overstated claims in the audited artifact

| claim (audited README / evidence) | evidence | corrected reading |
|---|---|---|
| 'All six comparisons (3 operators x {dL/dtau, dL/df0}) are within the 1e-6 contract by at least 4 orders of magnitude' | section 3, section 4 | true for bgk and mrt; for cumulant the difference is exactly zero because the two chains are the same computation |
| 'MRT/cumulant show no measurable drift at this scale' | section 4 | for cumulant no drift can be measured at any scale: the arm is an identity |
| 'Negative control ... so the harness has detection power' | section 4 | detection power for parameter mismatch and for GEMM-only kernel defects; none for defects of a shared kernel |
| '~1.6e3x drift growth, expected multi-step accumulation' | section 5 | ratio reproducible; forward drift grows 6.1x, conditioning amplification 273x |

## 9. Remediation (for the artifact author / a follow-up task; the audit changes no solver code)

1. State in the artifact that the cumulant arm shares the collision kernel with the eager chain and
   therefore measures only that the two streaming implementations agree — or give the GEMM step a
   distinct cumulant implementation and re-run the comparison (out of scope for an audit).
2. Make the control per-arm and add a kernel-defect injection rung (as in section 4) plus a
   non-vacuity assertion: an equivalence arm whose two chains resolve the same kernel object must
   be labelled as such.
3. Replace the accumulation reading with the measured decomposition (forward vs conditioning).
4. Add a source binding (commit id, file hashes) to the evidence JSON.

Sections 6 and 6b supply the independent measurements the cumulant arm lacks. Kernel level: the
cumulant kernel's VJP agrees with central differences to 3.899e-11 (directional, 8 directions) and 1.163e-10 (tau). Rollout level:
the cumulant chain's 20-step VJP agrees with central differences to 2.428e-11 (directional) and 1.960e-09 (tau). These are new measurements on the audited commit,
not a re-verification of the archived comparison.

## 10. Independence and limitations

- The rollout, metrics, digests, injection and finite-difference code were written for this audit;
  the audited test module is not imported for any number (only its `_COLLIDE` mapping is read to
  compare kernel object identity).
- The audit necessarily calls the same library entry points and reproduces the audited
  configuration (grid, tau, seed, steps, loss), so it is an independent re-derivation of the
  numbers and of the detection power, not an independent implementation of the collision kernels.
- Kernel spies temporarily replace module attributes inside the process and restore them in a
  `finally` block; the instrumentation asserts that it observed every step of both chains.
- This review is not the charter's independent verification (different model family, blind); it
  is a same-family adversarial review and its conclusions are deviation statements.
- Scope: periodic 8x8x8 float64, tau=0.9, 20 steps, `sum(f_T^2)` loss — the audited configuration.
  The kernel-object sharing is a static property of the dispatch and does not depend on it.

## 11. Checks not run

- accelerator / GPU execution, float32 and bfloat16 dtypes, larger grids, non-periodic boundaries
  (walls, inlet/outlet, soft solid), checkpointed rollouts, distributed runs;
- the audited artifact's own test suite was run unmodified on the audited commit (11 passed) but is
  not a substitute for the sensitivity analysis above;
- no solver code was modified, so no solver regression suite was needed.

## 12. Reproduction

```
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase repro
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase sensitivity
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase steps
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase fd
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase chain_fd
PYTHONPATH=src python3 tools/theme_adapp_1231_1521_12_gemm_grad_audit.py --phase merge \
    --out docs/evidence/adapp_1231_1521_12/audit_evidence.json \
    --report docs/evidence/adapp_1231_1521_12/AUDIT_REPORT.md
PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1231_1521_12_gemm_grad_audit.py -q
```

A second full run reproduces the evidence file field for field; only the per-phase `wall_seconds`
values are run-dependent.

