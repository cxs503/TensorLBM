# X57 adversarial self-review

## Reviewed identity

- X57 code and evidence commit: `58c3bbcd2b68e95a6b6d9403a81d80923be16916`.
- X50 source commit bound by the evidence: `bf7c468cda41b05f9c75cdd0535f1921a3b7920d`.
- Evidence JSON SHA-256: `a3a6f622bab81f836629e62a89e4177ef7d2d72b752365a62c85f4ef6499dba1`.
- Evidence Markdown SHA-256: `1cf4dbaa59e7235e13e31ecaa6d3bbc4a4a716ba3594e4d28c3d32fe2387a28a`.
- Audit tool SHA-256: `dead41f200d2bd227b1486375764a087ed7bc3a6e26239e2ee2546b21c216fb6`.
- Test SHA-256: `cbc9b6bd221417c850e3902e0ec5edfb6dce9f9e2be7324a58995c48cb8ef2f9`.

## Independence and scope

This is an executor self-review of X57, not an independent review. X57 itself is independent of the X50 metric implementation for numerical recomputation: it parses the raw embedded force text and uses scalar `math.fsum`, linear regression, and parity means. X50 is imported only for three deliberately labelled defect probes. No second model or human inspected the raw histories, and no new solver run was performed.

The review reconstructed the execution path from source JSON to raw-history parsing, SHA verification, metric recomputation, sensitivity scans, synthetic probes, production-claim scan, serialization, and `--check`. It challenged invalid step columns, boundary semantics of first entry, trend contamination, source identity, determinism, and claim scope.

## Checks performed

- `PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x57_test_initial_field_audit.py`: **37 passed**, one third-party deprecation warning.
- `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py run`: rc=0; summary reports `audit_pass=true`.
- `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x57_initial_field_audit.py check`: rc=0; saved JSON and Markdown reproduce exactly.
- Strict site-information scan: `[]` for all five initial X57 repository artifacts.
- Full SUBOFF regression: **397 passed, 4 failed, 8 errors, 21 subtests passed** in 49.71 s. One failure was X57's no-git archive identity assumption and was fixed; the remaining failures are X17 environment-sensitive fp32 behavior, X49 exact-zero versus roundoff, and X52 `git ls-files` calls in an archive without `.git`.
- Source archive without `.git`: targeted X57 suite **37 passed**, rc=0, wall 0.31 s. A redundant queued remote check was cancelled before execution; no remote node-time was consumed.
- `git diff --cached --check`: clean before commit.
- Raw evidence: **4/4** force-history SHA-256 values match; all step columns are dense, one-based, integer, and finite.
- Independent metric recomputation: maximum relative difference **3.6792961155950693e-16**, below the frozen `1e-12` gate.
- Sensitivity: **32/32** startup-L1 ratios exceed 0.50; **6/6** period-2 ratios exceed 0.20.
- Synthetic probes: **3/3** intended X50 metric defects reproduced.

## Severity-ranked findings

### 1. High — X50 public NumPy metrics do not validate the step column

**Evidence:** `defect_probes.non_dense_steps` shows X50 accepting an 80-row history whose step column jumps from 2 to 4. The independent parser rejects the same rows with `force steps must be dense integers and start at one`.

**Impact:** any caller that passes arrays directly to `metrics_numpy` can obtain period-2 projections from invalid or aliased step indices. The saved X50 evidence is not affected because its checker parses the text independently.

**Reproduction:** run the X57 audit and inspect `defect_probes.non_dense_steps`; the targeted pytest is `test_defect_probe_nondense_steps`.

**Remediation:** validate `steps == arange(1, n + 1)` before casting or computing parity; reject noninteger, non-dense, or mismatched arm step columns.

### 2. Medium — X50 first-entry metric accepts a single-point touch

**Evidence:** in the synthetic probe, both arms touch the ±5% band at step 1, immediately leave it, and do not sustain five consecutive in-band samples until step 61. X50 reports `first_entry_pass=true`.

**Impact:** the metric can reward an early crossing rather than convergence. It is only a secondary X50 check, so the archived negative conclusion is unchanged.

**Reproduction:** inspect `defect_probes.single_touch_entry` or run `test_defect_probe_single_touch`.

**Remediation:** report first touch and first sustained entry separately; require a predeclared consecutive run or a windowed criterion for convergence claims.

### 3. Medium — X50 period-2 projection confuses linear trend with period-2 content

**Evidence:** a pure linear trend produces X50 projection amplitudes `0.005` and `0.0005`, ratio `0.1`, and a passing period-2 check. Independent detrended-parity amplitudes are `1.1102230246251563e-17` and `0.0`.

**Impact:** the projection is not a pure period-2 estimator. X50's saved evidence also reports a second-difference estimator, and all three independent estimators keep the real-data rest/uniform ratio above 0.20, so the negative result is robust.

**Reproduction:** inspect `defect_probes.linear_trend_projection` or run `test_defect_probe_linear_trend_projection`.

**Remediation:** detrend before parity projection or use the detrended-parity estimator as the primary period-2 metric.

### 4. Medium — production wording remains stronger than the measured evidence

**Evidence:** `src/tensorlbm/suboff_fast_cpu.py:45` says “removes the transient”; `src/tensorlbm/suboff_ad.py:20` says “removes the period-2 interior transient”. X50 and X57 both find only partial reduction in the tested micro-case.

**Impact:** readers may infer long-time or production-scale removal that has not been established.

**Remediation:** change the wording to “reduces the initial force and alternating component in the tested micro-case; long-time removal is not established,” or cite a separate long-time validation.

### 5. Low — X57 evidence identity was corrected during self-review

The first X57 evidence build bound the then-current audit commit. That would make `--check` fail after the audit itself was committed. The final tool instead binds the last commit that changed the X50 source artifact, so the identity is stable and meaningful. This was fixed before finalization and is covered by `test_payload_binds_source_commit_and_hashes` and `test_source_commit_fallback_for_archive_without_git`.

## Checks not run

- No new LBM solver step, field solution, remote job, or long-time convergence study.
- No grid-convergence, Reynolds-number, lattice-speed, collision-model, or wall-treatment sweep.
- No experimental `C_T` comparison and no stationarity claim.
- No independent reproduction by another executor.
- No fault injection for disk-full, permission-denied, or concurrent-writer behavior.

## Overstated-claim check

- X57 does not claim physical drag accuracy, stationarity, or general removal/retention of the transient.
- The robust negative statement is explicitly limited to the four archived L=12/20, Re=1000, 80-step histories and the predeclared sensitivity choices.
- The synthetic probes establish defects in metric semantics, not defects in the LBM solver.
- The production wording finding is a documentation/evidence mismatch, not a numerical refutation at production scale.

## Disposition

**Approve X57 with notes; request changes to X50 before general reuse as a fail-closed initial-field metric API, and request a production-wording follow-up.** The X50 negative micro-run conclusion is internally reproducible and robust across the audited alternatives. Independent review remains pending.
