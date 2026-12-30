# X221 — residual scale and boundary audit of X217

- Reviewed target commit: `9f405e77bcdb80ddd7de3c397cd8549ca79504a3`
- Preregistration: `2026-12-30T17:44:10.209356+00:00`
- Scope: deterministic local numerical audit; 0 solver steps, 0 remote jobs, 0 GPU jobs.
- Independence limitation: same worker family; X59 is an in-repository scale reference.

## Result

X217 falsely accepted **12/12** low-scale non-stationary fractional-FTT histories and **4/4** near-integer histories with only seven complete FTT blocks.

The independent reference rejected **16/16** mutations. X221 rejected **16/16** and accepted **6/6** legal controls.

## Method

The scale arm holds fractional FTT at 7.5 or 9.5 steps and constructs 8/12/16 complete blocks with zero half-window drift, zero trend, and high block-mean variance. Only the positive scale changes. The boundary arm holds 80 post-warmup samples and sets FTT to 10 plus 1e-14, 5e-14, 1e-13, or 1.2e-13 steps. Exact block counts use `Fraction.from_float`; no epsilon is applied.

## Findings

### F1 — HIGH: X217 absolute 1e-15 guards falsely accept low-scale non-stationary histories

12/12 predeclared fractional-FTT waveforms were accepted by X217 while the scale-safe X59 reference rejected all of them.

- Affected scope: Any positive C_T history below the absolute guard scale can enter SP1 without a valid relative CI95 test.
- Remediation: Normalize by the positive maximum before evaluating relative stationarity metrics.

### F2 — MEDIUM: X217 boundary epsilon counts an incomplete eighth FTT block

4/4 near-integer cases were accepted with eight blocks although exact rational arithmetic found only seven complete untruncated FTT blocks.

- Affected scope: A force history can satisfy the eight-block precondition without containing eight complete flow-through times.
- Remediation: Use exact rational untruncated boundaries or fail closed on any block-count/boundary mismatch.

### F3 — INFO: The X221 companion gate rejects all mutations and preserves legal controls

X221 rejected 16/16 mutations and accepted 6/6 legal controls.

- Affected scope: New-file repair proposal only; no existing production file was modified.
- Remediation: Keep the companion gate pending independent review and integration.

## Limits and disposition

- Disposition: `REQUEST_CHANGES_TO_X217_SCALE_AND_BOUNDARY_GUARDS_BEFORE_REUSE`
- No physical C_T accuracy, grid convergence, high-Re run, or experimental comparison was performed.
- `<3%` versus experiment is not evaluated.
- The X221 companion gate is a new-file proposal pending independent review.
