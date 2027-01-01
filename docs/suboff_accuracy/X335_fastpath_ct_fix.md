# X335 — Q6-style source-level repair proposal for the fast-path C_T normalisation defect (X327)

## 2027-01-01T08:01Z — preregistered audit complete (kind=audit, target=X327; pending independent review)

- Prereg `prereg/X335.json` written before execution; HYPOTHESES.jsonl row appended.
- Scope: static repair proposal + counter-example tests; **0 solver steps, 0 remote jobs, 0 GPU, 0 node-hours** (pure numeric identities, container-only).
- Tool: `tools/suboff_accuracy/x335_fastpath_ct_fix.py` (+ test `x335_test_fastpath_ct_fix.py`, 11 cases).
- Evidence: `docs/suboff_accuracy/X335_fastpath_ct_fix.json` (all numbers computed by `build_evidence()`, zero hand-typed).

## Headline

X327 established that the entire fast-path C_T normalisation family
(`suboff_fast_cpu` / `suboff_fast_dist` / `suboff_ad` / `suboff_ad_shard`) normalises on the
cylinder area `S = pi*D*L = 2*pi*r_over_l*L^2` (0.3665802396254134·L²) instead of the
SP0-frozen analytic bare-hull wetted area `S = 0.31576485088492634·L²`
(= 5.991554683620843 m² at L = 4.356 m). X327 shipped only a *post-hoc* correction
(`correct_ct`). This lane supplies the missing *source-level* repair: a repaired
`drag_coefficient` on the analytic basis with the identical fail-closed contract, a
differentiable variant for the AD path, and the minimal diff for the two defining modules.
No existing file is modified; the coordinator decides the merge path.

## Key numbers (independent recomputation, no module import)

| quantity | value | gate |
|---|---:|---|
| S_analytic/L² | 0.31576485088492634 | SP0-frozen |
| S_pidl/L² (SUBOFF, r_over_l=1/(2·8.57)) | 0.3665802396254134 | — |
| new/old C_T ratio | 1.160927945583803 | == S_pidl/S_analytic, rel diff 1.913e-16 (≤1e-12) PASS |
| repaired vs independent analytic reference | rel diff 0.0 | ≤1e-12 PASS |
| old C_T vs analytic basis | −13.862009799658681 % | matches X327 −13.862009799658672 % |
| correction ratio L-independence (L=20/40/60/120) | 1.160927945583803 | rel diff ≤1e-12 PASS |
| fail-closed probes (8 bad × 4 positive args × 2 fns; 5 bad fx × 2 fns) | all rejected | ValueError PASS |
| AD dC_T/dfx | 1/(0.5·rho·u²·S_analytic) | rel diff ≤1e-12 PASS |
| AD normalisation gradient w.r.t. r_over_l | 0 (unused) | PASS |
| AD graph preserved (force ∝ r_over_l) | dC_T/dr = 100/(0.5·rho·u²·S_analytic) | rel diff ≤1e-12 PASS |

## Test evidence

- Command: `PYTHONPATH=$PWD/src python tools/suboff_accuracy/x335_test_fastpath_ct_fix.py`
  (standalone runner; the file is also pytest-compatible).
- Result: **11 passed, 0 failed, 0 skipped**, rc=0.

## Error judgment

The normalization identity and repaired/reference comparisons satisfy the predeclared
`1e-12` relative gate. No solver run was performed, so physical error against the
experimental anchor (C_T_exp = 0.003142) is **not evaluated**, not passed. The repair
removes a systematic −13.862 % bias from every fast-path C_T output; it does not by itself
bring any C_T within 3 % of the anchor.

## Minimal diff (proposal; no existing file modified)

`suboff_fast_cpu.py`: add module constant `S_ANALYTIC_L2 = 0.31576485088492634`; replace the
denominator `math.pi * 2.0 * r * length * length` with `S_ANALYTIC_L2 * length * length`.

`suboff_ad.py`: add the same constant; in `SuboffAdConfig.drag_coefficient` replace
`math.pi * 2.0 * r * self.L * self.L` with `S_ANALYTIC_L2 * self.L * self.L`. The area no
longer depends on `r_over_l`; `r_over_l` remains validated (it is still a legal geometric
parameter) and the force path stays graph-connected. Full unified-diff text is embedded in
`x335_fastpath_ct_fix.py` (`DIFF_SUBOFF_FAST_CPU`, `DIFF_SUBOFF_AD`).

## Interpretation for the confirmation run

Any fast-path C_T already reported on the cylinder basis must be multiplied by
`2*pi*r_over_l / S_ANALYTIC_L2` (= 1.160927945583803 for the SUBOFF hull) before comparison
with the experimental anchor or the SP1 error budget. Shape-optimisation optima are
unaffected (constant factor), but absolute C_T reporting, anchor comparison and the SP1
gate are not.

## Limitations and remediation

- This is a repair proposal and evidence bundle, not a modification of the production modules.
- The analytic area is the SP0-frozen bare-hull value; the experimental WSA (5.998 m²) differs
  by +0.108 % (X55) and is a separate, smaller convention question.
- Only total force is used; no pressure/friction decomposition is claimed.
- Independent review is pending; the executor does not self-approve.

## Reproduction

```
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x335_fastpath_ct_fix.py   # evidence JSON
PYTHONPATH=$PWD/src python tools/suboff_accuracy/x335_test_fastpath_ct_fix.py  # 11/11
```
