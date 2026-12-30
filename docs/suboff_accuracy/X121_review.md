# X121 adversarial review

## Reviewed artifacts

- `tools/suboff_accuracy/x121_three_axis_phase_audit.py`
- `tools/suboff_accuracy/x121_test_three_axis_phase_audit.py`
- `docs/suboff_accuracy/X121_three_axis_phase_audit.json`
- `docs/suboff_accuracy/X121_three_axis_phase_audit.md`
- Target: X94 two-axis phase minimax and robust-phase recommendation.

## Independence limitations

- Same executor and same model family; no second model or external reviewer repeated the audit.
- The production mask builder and X01 analytic profile/reference are shared inputs.
- X94 arithmetic was challenged, not independently re-derived from a different geometry representation.

## Scope and checks performed

- Reconstructed the X94 objective and phase tie-breaking from code and stored evidence.
- Replayed 128 X94 y/z phase rows and 512 X04 three-axis L=40 rows with an independent vectorised face walk.
- Enumerated 1024 new three-axis phase rows at L=40/60.
- Brute-force checked per-length minimax, cross-length absolute-worst and maximum-regret winners.
- Ran 58 X121 tests, 57 X04 tests, and 28 X94 tests; all passed.
- Ran deterministic `--check`, bytecode compilation, diff check, and strict site-information scans.

## Severity-ranked findings

### Medium — X94 robustness is conditional on the longitudinal phase

Evidence: X94 fixes x=0. Freeing x changes the minimizing phase at both lengths. The cross-length robust phase changes from `(0.0, 0.375, 0.125)` to `(0.125, 0.125, 0.625)` and lowers the worst error by `0.003184634996`; the X94 phase ranks `35/512`.

Reproduction: run the X121 CLI and inspect `robust_phase`.

Disposition: request changes to the scope wording of the X94 recommendation; retain its frozen-grid arithmetic.

### Low — predeclared per-length magnitude is only partially supported

Evidence: L=40 improves by `0.003432670521` (passes 0.001), but L=60 improves by `0.000811156512` (fails 0.001). The original acceptance and hypothesis are therefore false even though the robust-phase challenge passes.

Reproduction: inspect `predeclared_result` and `gates.two_length_improvement`.

Disposition: report HONEST-FAIL for the predeclared magnitude; do not lower the threshold after inspection.

### Non-blocking — symmetric tie-breaking can change the named 2D phase

Evidence: at L=40, y/z symmetry leaves multiple phases equal to floating-point precision. X121 names `(0.0, 0.125, 0.375)` while X94 names `(0.0, 0.375, 0.125)`; their worst errors differ only by about `3.3e-16`.

Disposition: compare worst-error values, not phase names, for symmetric ties.

## Checks not run

- No solver step, force history, C_T, or stationarity assessment.
- No L>60 three-axis enumeration.
- No continuous-phase optimization beyond the finite 8-level grid.
- No independent human or second-model review.

## Overstated claims to avoid

- Do not claim that X94's stored arithmetic is wrong; the defect is scope completeness.
- Do not claim a hydrodynamic C_T improvement from geometry ratios alone.
- Do not claim the original X121 acceptance passed; L=60 misses the predeclared magnitude gate.

## Remediation

1. Label X94 phases as two-axis / x=0 conditional results.
2. Use the X121 three-axis robust phase as a candidate for a future solver A/B, not as a production recommendation.
3. Keep the L=60 magnitude failure in the shared ledger and findings.
