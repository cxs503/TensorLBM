DONE — implementation complete, pending independent verification — X229 rejects 12/12 X223 precision-loss false accepts

# X229 report — residual numeric-lexical audit of X223

## 1. Case introduction

SUBOFF resistance evidence is only usable when the numeric tokens in stationarity and resource-account artifacts are unambiguous. X223 is the strict evidence checker for the X219 scale-invariance stationarity audit. It rejects duplicate keys, non-finite values, underflow to zero, and signed-zero evidence mutations, but its parser returns only binary64 floats. The engineering risk is that a different decimal token can round to the same float and silently alter the scientific record without changing the checker result.

| Item | Value |
|---|---|
| Target | X223 numeric parser and evidence comparator |
| Target commit | `8573987b63b50a7c53684666f4d6282edeb7e6f3` |
| Target SHA-256 | `26705f5ac21678fda03068cc7c0efca5f7dd6ab40155950c6657299efe0eaf55` |
| Dependency | X219 canonical stationarity evidence |
| Audited nonzero fields | `protocol.dt`, `protocol.flow_through_time`, `mutations[0].x219.ci95_pct` |
| Physical geometry / solver run | none; static evidence-integrity audit |

## 2. Method

1. Froze the target commit and source hashes before the campaign.
2. Replayed the canonical X219 artifact through X223's deterministic renderers.
3. Replaced one float token at a time with four mathematically distinct decimal tokens that map to the same binary64 value: 3 fields × 4 tokens = 12 mutations.
4. Labelled each mutation with an independent `Decimal` comparison, not with the target float comparator.
5. Ran X223 and the X229 Decimal-preserving companion gate on identical JSON and Markdown bytes.
6. Checked six legal serialization controls, four mathematically equal alternate-token controls, seven strict-loader negatives, and one signed-zero evidence control.
7. Replayed the full audit with `--write`, `--check`, optimized Python, and pytest.

The X229 parser retains each float as `ExactFloat(token, Decimal, value)`. Evidence comparison requires exact Decimal equality with the canonical recomputed representation and preserves the sign of zero. JSON formatting and mathematically equal alternate tokens remain legal.

## 3. Results

| Metric | Observed | Predeclared | Interpretation |
|---|---:|---:|---|
| X223 false accepts | 12/12 | 12/12 | target defect confirmed |
| X229 mutation rejections | 12/12 | 12/12 | companion closes audited gap |
| X229 legal serialization accepts | 6/6 | 6/6 | no formatting over-rejection |
| X229 exact-equality accepts | 4/4 | 4/4 | exact decimal equality retained |
| X229 strict-loader rejections | 7/7 | 7/7 | ambiguous/lossy JSON rejected |
| Signed-zero evidence rejection | X229 1/1; X223 1/1 | 1/1 each | prior zero-sign protection retained |
| Solver steps / remote jobs / node-hours | 0 / 0 / 0 | 0 / 0 / 0 | static audit only |

**Figure 1.** Predeclared audit counts. The published report embeds the PNG; the repository evidence remains JSON/Markdown-only.

## 4. Adversarial review

### Reviewed artifacts

- X229 companion gate and tests.
- X229 deterministic JSON/Markdown evidence.
- X223 target source and X219 dependency source.
- Preregistration and experiment plan.

### Independence limitations

- Same executor and repository; no different-model review was performed.
- The target and companion share the same canonical artifact generator, so the audit challenges the numeric checker but not the upstream X219 physics.
- No solver replay, grid convergence, or experimental comparison was performed.

### Severity-ranked findings

1. **HIGH — X229-F1:** X223 accepted 12/12 mathematically distinct nonzero tokens. Reproduction: run `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x229_x223_numeric_lexical_audit.py --check`.
2. **MEDIUM — X229-F2:** X223's lossless-parser contract rejects range loss but not precision loss; all 12 decimal tokens collapse to three binary64 values.
3. **MEDIUM — X229-F3:** existing tests cover zero underflow and signed zero but not nonzero precision loss; the old suite remains green while the 12 mutations are accepted.

### Checks not run

- Different-model independent review.
- Physical solver replay and experimental C_T accuracy.
- Grid/time-step convergence and engineering acceptance.
- Filesystem, concurrency, retry, permission, and rollback tests.
- Full-repository test suite.

### Overstated claims avoided

- This report does not claim that X229 is independently approved.
- It does not claim physical resistance accuracy or engineering usability.
- It does not claim that all possible JSON or numeric attacks are covered; the scope is the predeclared 12 mutations and listed controls.

### Disposition and remediation

**REQUEST_CHANGES to X223 before its strict numeric checker is reused for SUBOFF evidence aggregation.** Use the X229 Decimal-preserving comparison or an equivalent exact-token gate. The X229 companion is pending independent review.

## 5. Notes and limitations

- The first pilot rejected canonical X219 because the artifact legitimately contains `-0.0`. The corrected design preserves signed zero in the loader and compares its sign only against the expected value.
- The first `ci95_pct` needle matched a longer X59 number prefix. The corrected harness uses trailing-comma-delimited tokens and verifies the intended path.
- An initial pytest replay had a test-only qualification error; the failed run is retained in the shared ledger and the corrected suite passes.
- The audit is deterministic; repeated identical runs add no statistical information.

## 6. Error judgment

- Physical error versus experiment: **not evaluated**; no C_T was computed and no experimental reference applies.
- Explicit answer to “是否 <3%”: **不适用/未评估**.
- Evidence-integrity result: X223 false-accept rate = 12/12 = 100%; X229 false-accept rate on the same mutations = 0/12 = 0%.
- Reference qualification: the baseline is the checked-in canonical X219 evidence artifact, not an experimental measurement.
- This computational audit does not replace professional review or statutory sign-off.
