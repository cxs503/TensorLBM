# Multi-node ladder timing-provenance audit

## 1. Case introduction

The multi-node SUBOFF ladder analyser converts a solver `SRES` record and a timestamped `FX` log into a performance-evidence JSON.  Its `t2000_basis` field distinguishes a measured 2000-step result from an extrapolation.  The archived two-node record contains 32 ranks and reports `steps_done=2000`; the counterexample pairs that real record with a deliberately truncated synthetic timestamp log covering only steps 1–20.  The synthetic log is a contract fixture, not a performance measurement.

## 2. Method

1. Reproduced the legacy label with the real archived `SRES` plus the truncated timestamp fixture.
2. Added an audited timestamp reader that retains file order and counts malformed lines, non-finite timestamps, duplicate steps, reordered steps, non-positive steps, timestamp regressions, and missing coverage.
3. Added `timing_provenance` to every analyser result and a conservative `estimate_t2000` decision:
   - complete timestamp coverage plus 2000 completed steps → `measured`;
   - partial coverage → `extrapolated_from_steady`;
   - missing/invalid timestamp evidence → `extrapolated_from_mean`;
   - absent timestamp log plus solver-reported 2000 steps → `measured` from the solver mean in non-strict mode.
4. Added `--strict-timing`, which returns exit code 1 unless FX timestamps completely and cleanly cover steps 1–2000.
5. Ran a predeclared mutation matrix and a real `L=12`, four-step end-to-end launcher/analyser smoke.

## 3. Results

| Check | Legacy | Fixed |
|---|---:|---:|
| Counterexample `t2000_basis` | `measured` | `extrapolated_from_steady` |
| Timestamp status | not reported | `partial` |
| Missing timestamp steps | not reported | 1980 |
| Strict analyser exit on counterexample | not available | 1 |
| Invalid timing mutations rejected | not available | 12/12 |
| Valid timing controls accepted | not available | 2/2 |
| New pytest cases | — | 29 passed |
| Related regression pytest cases | — | 45 passed |

The real `L=12` smoke completed 4/4 finite steps and emitted four FX timestamp lines.  Because the target is 2000 steps, the analyser reported `partial`, `extrapolated_from_mean`, and strict exit code 1, as intended.  This smoke validates the pipeline only; it is not a 2000-step performance result.

## 4. Figures

No field cloud or physical comparison curve is included.  This task audits evidence metadata and control-flow semantics rather than a physical field, so the relevant result artifacts are the machine-readable tables in `before.json`, `after.json`, `after_strict.json`, `mutation_matrix.json`, `real_smoke.json`, and `verification.json`.

## 5. Notes and limitations

- Partial but well-ordered timestamps may still support a steady-state estimate, but the estimate is always labelled extrapolated.
- An absent timestamp log can use the solver's own mean only in non-strict mode; strict mode requires complete FX coverage.
- Duplicate, reordered, malformed, non-finite, non-positive, and timestamp-regression evidence is never used for a timestamp-derived timing claim.
- The archived `SRES` is real; the truncated timestamp log and mutation cases are explicitly marked synthetic contract fixtures.
- No remote performance measurement was made, and no speedup or efficiency claim is inferred from the micro smoke.

## 6. Error judgment

There is no physical reference value in this task, so the `<3%` physical-error criterion is **not applicable**.  The applicable correctness gates are exact: 12/12 invalid timing mutations rejected, 2/2 valid controls accepted, 29/29 new tests passed, and 45/45 related regression tests passed.

**Disposition:** implementation and evidence complete; independent review pending.
