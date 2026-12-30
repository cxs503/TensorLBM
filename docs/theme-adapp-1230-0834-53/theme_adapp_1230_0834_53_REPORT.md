# T09 geometric-sensitivity strict-gate adversarial audit

## 1. Case introduction

The audited artifact is the committed T09 geometric-sensitivity evidence for SUBOFF shape optimization. It contains an AD baseline and finite-difference sweeps over 7 hull parameters on an L=12 grid for 50 steps, with 3 finite-difference step sizes. The evidence is used to rank geometry sensitivities before any resistance-optimization decision; therefore its source provenance and archive integrity are engineering inputs, not administrative metadata.

## 2. Method

An independent adversarial review reconstructed the old gate's execution path and predeclared six mutations before running them. The new gate retains the old numerical recomputation and adds: Git blob binding for `source_commit`, strict floating-point metadata types, duplicate-key rejection, resolved-path containment, archive size limits, and finite floating-point archive gradients. The positive control is the unmodified committed evidence. Archive-isolation tests disable source verification only inside a temporary repository root; the CLI always enables Git source verification.

Commands and exit codes are recorded in `theme_adapp_1230_0834_53_checks.json`. The one-click mutation command returned exit code 0; the real-evidence check returned 0; the source-commit tamper check returned 1; pytest returned 0 with 25 passed.

## 3. Results

| mutation | old gate accepts | strict gate rejects | first strict failure |
|---|---:|---:|---|
| source_commit_unbound | True | True | source_files.src/tensorlbm/suboff_ad.py: commit/blob unavailable for 0000000000000000000000000000000000000000 |
| config_float_int_coercion | True | True | config.L: expected strict float, got int |
| baseline_bool_coercion | True | True | parameters.baseline.sail_scale: expected a finite float without coercion |
| archive_duplicate_keys | True | True | archive JSON: invalid or ambiguous (duplicate JSON key: ad_grads) |
| archive_symlink_escape | True | True | archive.path: resolved target escapes the repository root |
| archive_numeric_string | True | True | archive.ad_grads.r_over_l: expected a finite float without coercion |

Summary: old-gate false accepts 6/6; strict-gate rejects 6/6; positive-control failures 0. Pytest: 25 new tests passed; the combined old-plus-new run passed 54 tests, with 1 third-party deprecation warning and 0 failed.

## 4. Figures

No field cloud map or comparison curve is included. This task audits evidence provenance and archive handling; it does not run a flow field or produce a new physical observable. The numerical evidence under audit already contains its own gradient tables, and fabricating a field figure would not test the gate.

## 5. Notes and limitations

The six mutations are targeted counterexamples, not a proof that every possible malformed bundle is rejected. The audit does not rerun the SUBOFF solver and cannot detect coherent fabrication of all raw losses and derived metrics. The inherited source manifest covers four numerical entry files; this task binds those files to the claimed Git commit but does not expand the manifest to the full import closure. Archive-isolation tests intentionally disable source checks; production CLI use does not. The audit and remediation were performed by one executor; no second reviewer has validated the strict gate. Independent engineering verification remains required (待独立复核).

## 6. Error judgment

There is no experimental resistance, reference gradient, or physical benchmark in this task, so the question "is the error below 3%" is not applicable and no numerical-accuracy claim is made. The applicable exact criteria are evidence-integrity counts: the old gate falsely accepted 6 of 6 predeclared mutations, the strict gate rejected 6 of 6, and the positive control produced 0 failures. These results support disposition **request changes for the old gate; submit the strict gate for independent review (待独立复核)**, not engineering availability.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_0834_53_sensitivity_gate.py --check docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json
PYTHONPATH=src python3 tools/theme_adapp_1230_0834_53_sensitivity_gate.py --mutation-audit docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json --output docs/theme-adapp-1230-0834-53/theme_adapp_1230_0834_53_mutations.json --markdown docs/theme-adapp-1230-0834-53/theme_adapp_1230_0834_53_mutations.md
PYTHONPATH=src pytest -q tests/test_theme_adapp_1230_0834_53_sensitivity_gate.py
```
