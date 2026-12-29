# X117 adversarial review

Review type: executor self-review, not an independent external review.

## Reviewed contract and artifacts

- Contract: fail-closed initial-field metrics for the X50 uniform/rest force histories.
- Implementation: `tools/suboff_accuracy/x117_initial_field_metrics.py`.
- Tests: `tools/suboff_accuracy/x117_test_initial_field_metrics.py`.
- Evidence: `docs/suboff_accuracy/X117_initial_field_metrics.json` and `.md`.
- Preregistration: `docs/suboff_accuracy/X117_prereg.json`.
- Source base commit: `433f7fef32bbf6a6c86d2321fbbb3edf9f443295`.

## Independence and scope limitations

The reviewer and implementer are the same executor. The numerical cross-check uses a separately written scalar implementation, but it is not an independent person or model. No solver step, field solution, remote job, stationarity triple, grid study, or experimental drag comparison was performed.

## Severity-ranked findings

### F1 Medium — complex input could silently discard an imaginary component

A direct `float64` conversion is not an acceptable real-valued contract. The implementation now rejects complex input before conversion. The adversarial evidence includes `complex_uniform`, and the targeted suite verifies rejection.

### F2 Medium — scalar overflow could escape as `OverflowError`

The independent scalar path uses `math.fsum`, which can raise `OverflowError` for finite but extreme inputs. The public wrapper now converts that exception to `ValueError`, preserving the fail-closed API contract. A targeted test covers the case.

### F3 Low — numeric comparison could accept matching non-finite values

`math.isclose(inf, inf)` is not sufficient evidence equality. `compare_metrics` now rejects any non-finite observed or reference value and records a null relative difference. A targeted test covers this mutation.

### F4 Low — stationarity is deliberately not inferred from X50 labels

The X50 artifact does not contain the protocol split-half, trend, and eight-block CI95 triple. X117 therefore hard-codes no admissible stationarity claim for these replayed histories and reports `C_T=null`. This is conservative but means X117 cannot be used as a stationarity certifier.

### F5 Low — the hardened API is not yet migrated into X50 or production callers

File-isolation rules prohibit modifying the existing X50 tool and production docstrings in this task. X117 delivers a replacement API and evidence, but existing callers remain on the older metric semantics until a separately reviewed migration. The disposition must not be read as a claim that all production initial-field claims have been corrected.

### F6 Low — evidence checking is reproducibility, not a signed provenance system

`--check` recomputes source hashes, metrics, adversarial probes, and Markdown. It does not cryptographically sign the bundle, so coordinated replacement of all source and evidence files is outside its threat model.

## Checks performed

- X117 targeted pytest: **40 passed, 0 failed, 1 third-party deprecation warning**.
- Related X50 + X57 + X117 pytest: **95 passed, 0 failed, 1 third-party deprecation warning**.
- X117 `selftest`: PASS.
- X117 saved-evidence `--check`: PASS.
- X50 history hashes: **4/4** matched.
- Maximum NumPy/scalar relative difference: **5.152140174529149e-16**.
- Maximum mapped X50 metric relative difference: **0**.
- X57 defects reproduced: **3/3**.
- Adversarial invalid-input/false-pass cases: **17/17** passed.
- Replayed cases not stationary: **2/2**; supporting transient removal: **0/2**.
- Strict site-information scan: `[]` for every added repository file.

## Checks not run

- No new LBM solver execution or field output.
- No remote or GPU job.
- No long-time convergence, Reynolds-number, resolution, collision-model, or wall-treatment sweep.
- No experimental `C_T` comparison and no answer to the physical “within 3%?” question.
- No independent external review.
- No disk-full, permission-denied, or concurrent-writer fault injection.

## Overstated claims avoided

X117 does not claim that the SUBOFF main-anchor drag is accurate, that the replayed runs are stationary, or that rest initialization removes the transient in production. It claims only that the three audited metric defects are corrected in the new API and that the archived X50 negative micro-run conclusion is unchanged.

## Disposition

**Approve with notes.** X117 is suitable as a fail-closed replacement metric API for future initial-field studies. Request a separately reviewed migration of X50 callers and production wording before broad reuse. Physical accuracy and long-time transient removal remain untested. Status: pending independent review.
