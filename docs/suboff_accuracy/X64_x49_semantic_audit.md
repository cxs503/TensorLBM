# X64 — X49 semantic-contract mutation audit

## Scope

This audit challenges the X49 benchmark updater without running a solver. It mutates
isolated copies of the frozen inputs, invokes the real X49 builder and `main()` control
flow, and applies an independent fail-closed semantic validator.

## Baseline

- X64 baseline accepted: **True**
- X49 runs / primary: **4 / 3**
- X49 overall: **FAIL**
- X49 CLI rc: **0**

## Mutation results

| mutation | severity | X49 silent accept | X49 all checks | X49 CLI rc | X64 reject | first X64 reason |
|---|---|---:|---:|---:|---:|---|
| M01_duplicate_primary_id | high | True | True | 0 | True | case run ids are not unique across primary and diagnostics |
| M02_cross_role_duplicate_id | high | True | True | 0 | True | case run ids are not unique across primary and diagnostics |
| M03_missing_primary_anchor | critical | True | False | 0 | True | case primary run set/order does not match the frozen benchmark |
| M04_extra_published_row | high | True | True | 0 | True | published solver run set does not match the frozen benchmark |
| M05_duplicate_published_row | high | True | True | 0 | True | published solver run ids are not unique |
| M06_extra_x46_control_row | high | True | True | 0 | True | X46 control run set does not match the frozen benchmark |
| M07_extra_solver_artifact | high | True | True | 0 | True | solver artifact set does not match the frozen benchmark |
| M08_string_false_g1 | critical | True | True | 0 | True | published verdict.criteria.G1_geometry.pass must be a JSON boolean |
| M09_string_false_g2 | critical | True | True | 0 | True | published verdict.criteria.G2_reference_spread.pass must be a JSON boolean |
| M10_infinite_m1_threshold | critical | True | True | 0 | True | case.predeclared_thresholds contains a non-finite number |
| M11_weakened_m1_threshold | critical | True | True | 0 | True | case.predeclared_thresholds.M1_pass_pct mismatch: got=100000.0, expected=5.0 |
| M12_duplicate_case_json_key | high | True | True | 0 | True | benchmarks/LBM-SUBOFF-BENCH/case.json: strict JSON parse failed (DuplicateKeyError: duplicate JSON key 'case_id') |
| M13_duplicate_anchor_id | high | True | True | 0 | True | case anchor ids are not unique |
| M14_extra_anchor_id | medium | True | True | 0 | True | case anchor set does not match the frozen benchmark |
| M15_extra_grid_id | medium | True | True | 0 | True | case grid set does not match the frozen benchmark |
| M16_infinite_strict_threshold | critical | True | True | 0 | True | case.predeclared_thresholds contains a non-finite number |

## Verdict

- X49 silent accepts: **16/16**
- X64 rejections: **16/16**
- X64 crashes: **0**
- Predictions match: **True**
- Audit verdict: **PASS**

The missing-primary mutation is the sharpest CLI counterexample: X49 builds a
reproducible payload, records `all_checks_pass=false`, and still returns rc=0.

## Adversarial review

Reviewed X49 tool SHA-256: `62011eecf47059e11b2c92b0b5e3b678c4c17fd184427cd021933fceb2db2557`

### Independence limitations

- Same-agent implementation and execution; no second model or external reviewer.
- The auditor and X49 share the same repository inputs and Python runtime.

### Scope and checks performed

- Read the X49 contract, implementation, tests, frozen case, published results/verdict, X46 control, and four raw artifacts.
- Reconstructed the X49 build and main() return-code path independently.
- Ran the untouched baseline and all 16 predeclared mutations through the real X49 builder/CLI and the independent X64 validator.
- Checked duplicate identities, missing/extra sets, duplicate JSON keys, boolean coercion, finite/frozen thresholds, and fail-closed CLI behaviour.

### Checks not run

- No solver step, field solution, physical-accuracy validation, or remote compute.
- No full G1/G2 recomputation and no independent external reproduction.
- No disk-full, permission-denied, concurrent-writer, or resource-exhaustion fault injection.

### Overstated-claim check

X64 PASS means the scoped auditor detected all predeclared mutations; it does not mean X49 is fixed, production-integrated, or physically validated.

### Disposition and remediation

Request changes to X49 before production use; X64 scoped evidence is pending independent review.

- Reject duplicate/unsafe run IDs and require exact declared/published/control/artifact set equality.
- Parse JSON with duplicate-key rejection and require JSON booleans plus finite frozen thresholds.
- Return nonzero whenever all_checks_pass is false, not only when reproduction_all_pass is false.
- Add the X64 mutation catalogue to the X49 regression suite before integrating the updater.

## Reproduction

```bash
python tools/suboff_accuracy/x64_x49_semantic_audit.py
python tools/suboff_accuracy/x64_x49_semantic_audit.py --check
PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x64_test_x49_semantic_audit.py
```

## Limitations

- Same-agent implementation and execution; independent review remains pending.
- No solver step, field solution, remote compute, or physical-accuracy claim.
- X49 is not modified; X64 is a scoped fail-closed auditor for the frozen four-run benchmark.
- Hash equality detects changes relative to the recorded source hashes but cannot detect a coordinated rewrite of both data and auditor.
- The semantic validator intentionally freezes the current run, anchor, grid, and core threshold contract; future benchmark extensions require a reviewed update.

Semantic SHA-256: `9fef0028dbf183e6c8d77dac88950f2c8b2fb52cb9d51255a6b7afed1950fe40`
