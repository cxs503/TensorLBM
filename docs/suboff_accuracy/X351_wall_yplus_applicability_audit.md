# X351 — Wall-model y+ applicability fail-open: static audit + minimal fix proposal

**Date:** 2027-01-01 (UTC) · **Lane:** X351 · **Kind:** hypothesis (T01 error-budget follow-up)
**Status:** static audit complete, no solver run, no new C_T produced. Awaiting independent review.

## Defect

The wall-model y+ applicability check is **fail-open**:

1. `tensorlbm.boundary.wall_exchange_yplus.summarize_wall_exchange_yplus`
   computes an `admitted` verdict — the fraction of active wall nodes whose
   exchange-location `y+` lies inside the declared `y_plus_bounds` must be at
   least `minimum_in_range_fraction` (default 0.9).
2. The verdict is stored in `WallStressDiagnostics.y_plus_summary`
   (`src/tensorlbm/boundary/wall_model.py`, Guo path).
3. **No solver path branches on `admitted`.** The Guo forcing (wall-model
   application) is gated only by `apply_wall_stress` / `use_guo`
   (`wall_model.py:1370`), and the y+ summary is computed *after* the forcing
   is applied. The `rejected_fraction` reported in archived records reflects
   only whether a node is inside the stress-exchange region, not whether its
   `y+` is in bounds.

Consequence: the wall model is applied even when the measured `y+`
distribution lies outside its declared validity interval, and the archived
records do not flag it.

## Static audit result (4/4 archived benchmark runs)

All numbers read verbatim from
`benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A{1,1-G0,3,5}.json`
(`configuration.y_plus_bounds`, `result.wall_stress_applicability`):

| run | y+ bounds | y+ min | y+ mean | y+ max | max rejected fraction | fail-open signature |
|---|---|---:|---:|---:|---:|---|
| S0-A1 | [30, 5000] | 5.885 | 5519.2 | 15064.6 | 0.0 | yes |
| S0-A1-G0 | [30, 5000] | 10.722 | 7692.4 | 23145.7 | 0.0 | yes |
| S0-A3 | [30, 5000] | 10.117 | 10526.7 | 25823.3 | 0.0 | yes |
| S0-A5 | [30, 5000] | 8.889 | 13410.5 | 16762.5 | 0.0 | yes |

Every run violates **both** bounds (min < 30 and max > 5000) while reporting
`maximum_rejected_fraction = 0.0`.

Code-gate audit (current source tree):

- producer: `wall_exchange_yplus.py` line 165 (`admitted=(...)`)
- Guo-forcing gate: `wall_model.py` line 1370 (`if apply_wall_stress:`)
- `admitted` check between function entry and the Guo forcing: **none**
- verdict: `fail_open = True`

## Minimal fix proposal (new files only; no existing file modified)

`tools/suboff_accuracy/x351_wall_yplus_applicability_fix.py` contains:

- `WallYPlusApplicabilityError` — raised when the applicability verdict is
  not admitted.
- `check_wall_yplus_applicability(y_plus_summary)` — the fail-closed gate
  (no-op for `None` or missing `admitted` field, for backward compatibility).
- `FIX_DIFF` — the minimal unified diff for
  `src/tensorlbm/boundary/wall_model.py`: after the `y_plus_summary`
  assignment, raise `WallYPlusApplicabilityError` when
  `not y_plus_summary.get("admitted", True)`.

The coordinator decides the merge path (the diff is a proposal, not applied).

## Counterexample test

`tools/suboff_accuracy/x351_test_wall_yplus_applicability_fix.py` — 8 tests,
all passing:

1. fix raises when `admitted=False` (message carries the fractions and bounds)
2. fix is a no-op when `admitted=True`
3. fix is a no-op when `y_plus_summary is None`
4. fix defaults to admitted when the field is missing
5. current production code is fail-open (no `admitted` gate before the Guo
   forcing)
6. the `admitted` field is computed by `summarize_wall_exchange_yplus`
7. all 4 archived records exhibit the fail-open signature
8. the proposed diff is well-formed and adds the raise

## Interpretation limits

- Static audit only: no solver was run, so no new resistance coefficient is
  produced and no C_T deviation vs the frozen anchor (C_T_exp = 0.003142 at
  Re_L = 1.1647e7) is claimed.
- The y+ values are read verbatim from the archived records; the y+
  distribution is not recomputed.
- The code-gate audit is a scan of the current source tree; it cannot rule
  out a gate added in a future commit.
- The fail-open signature (y+ out of bounds AND `maximum_rejected_fraction
  == 0.0`) proves the applicability check did not flag the runs; it is
  necessary but not sufficient proof that the wall model was applied out of
  bounds (the forcing is applied unconditionally, which the code audit
  shows directly).

## Reproduce

```
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x351_wall_yplus_applicability_audit.py
PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x351_test_wall_yplus_applicability_fix.py -v
```
