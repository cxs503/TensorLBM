# X207 adversarial audit of the X200 BFL observer evidence

## Scope and independence

Reviewed target commit: `ea63d44a990bc9130ea22d8749856ea251ce30a8`.  The audit reconstructs the X200
micro-trajectory, compares its local sparse BFL update with the production
`bfl_bounce_back_sparse` kernel on identical states, and replays
16 predeclared single-concept evidence mutations.

Independence limitations: same executor and geometry helpers as X200; the
production comparison uses the same X200 trajectory; no different-model review
has been performed.  The L=20 and L=30 states are Re=1000 diagnostics, are
**未定常**, and carry no experimental reference or engineering-acceptance claim.

## Production-kernel parity

| case | local links | production links | link symmetric difference | differing population entries | max abs population difference | max relative difference (floor 1e-6) | max abs force difference | bitwise identical |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| L20 | 794 | 794 | 0 | 2973 | 7.45058059692e-09 | 1.43814432363e-07 | 5.58793544769e-08 | False |
| L30 | 1530 | 1530 | 0 | 7319 | 7.45058059692e-09 | 1.43611671888e-07 | 6.33299350739e-08 | False |

The local X200 update is not bit-identical to the production sparse kernel; the measured differences are listed above.  The link-set comparison includes direction, destination,
upstream index, and the exact float32 q value.

## Evidence-gate mutation replay

The frozen X200 canonical artifact has semantic SHA-256
`fc623bb47ab592626647d41d0fc647de2c6375f85858f526ba588729b71a80b5`.  The old X200 validator falsely accepted
**16/16** predeclared mutations.
The X207 strict validator rejected
**16/16** and accepted the
canonical artifact plus **6/6**
legal controls.  The old validator accepted
**6/6** legal controls.

| mutation | X200 accepted | X207 strict accepted |
|---|---|---|
| source_commit | True | False |
| sample_step | True | False |
| prewall_C_T | True | False |
| postwall_C_T | True | False |
| normalization_denominator | True | False |
| normalization_text | True | False |
| mean_force_difference | True | False |
| mean_momentum_difference | True | False |
| positive_count | True | False |
| negative_count | True | False |
| zero_count | True | False |
| stationarity_mean | True | False |
| stationarity_half_drift | True | False |
| stationarity_trend | True | False |
| analytic_area | True | False |
| environment_version | True | False |

## Severity-ranked findings

1. **HIGH — evidence gate fail-open (runtime-confirmed).**  X200 does not bind
   the recorded source commit, sample step sequence, raw C_T values,
   normalization denominator/text, identity means/counts, stationarity metrics,
   analytic area, or runtime version.  The mutation replay shows
   16/16 false accepts.
2. **MEDIUM — production parity is not established by the X200 identity alone (source-confirmed).**
   X200 computes both the post-wall force and its “independent” BFL momentum
   term from the same local `_apply_sparse_bfl_inplace` output.  The identity is
   therefore an algebraic control-volume invariant for that local operator; it
   does not by itself prove equivalence to the production sparse BFL kernel.
   X207 supplies the missing comparison: link sets and q values match exactly,
   bitwise identity is False, and the largest
   population/force differences are
   7.45058059692e-09 and
   6.33299350739e-08.  The measured parity is
   within the predeclared 1e-5 tolerance, but it is not bitwise.
3. **MEDIUM — stationarity and geometry summaries are not authenticated (runtime-confirmed).**
   The old validator checks selected flags but accepts forged stationarity
   mean/drift/trend and analytic wetted area.  These fields must not be used as
   evidence eligibility without the strict binding.
4. **LOW — claim wording is easy to overread.**  The phrase “production fluid
   momentum delta” in X200 refers to `fluid_momentum` applied to the local
   kernel output, not to a separate production-kernel execution.  The phrase
   should be narrowed or paired with the X207 parity leg.

## Reproduction and checks not run

Run `PYTHONPATH=src:$PWD python3 tools/suboff_accuracy/x207_audit_x200.py --check`
to validate the stored audit, or use `--out`/`--markdown` to regenerate it.
Tests are in `tools/suboff_accuracy/x207_test_audit_x200.py`.

Not run: long-run stationarity, remote or GPU execution, grid convergence,
experimental C_T accuracy, and different-model independent review.

## Disposition

**Request changes** to the X200 evidence gate and claim wording before its
result is used as production-kernel parity evidence.  The algebraic observer
identity remains useful, but only within the local operator actually executed.
The strict companion gate is suitable for binding the frozen artifact; final
engineering acceptance remains pending independent review.
