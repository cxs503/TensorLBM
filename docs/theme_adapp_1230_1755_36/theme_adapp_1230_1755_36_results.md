# tensorlbm.adapp.t13.regression_binding_audit.v1

## Scope and independence

- reviewed commit: `24b395fa37eb078a362605ab1b52ab53610d4334`
- current commit: `a3f8edb3bb31cc288ceab102da62e052434450ae`
- candidate canonical SHA-256: `c4432f7f8370bbd392afcde6410a0c0720025835e3ea8ab987fbb1e364396baa`
- baseline canonical SHA-256: `ab0e70b153d569efa257220e7146bb3ce08c1e437a350121c03320fb7dced686`
- independence: the regression block is reconstructed without calling the original comparison routine; the prior strict gate is reused only as a prerequisite.

## Method

The cumulative gate validates both reports with the prior strict gate, pins the declared 1.35 threshold, recomputes compatibility and all 24 workload/phase rows from report medians, and compares the complete regression block exactly. Optional pinned candidate and baseline hashes bind the archived artifacts.

## Results

- prior strict-gate false accepts: **16/16**
- cumulative-gate rejections: **16/16**
- baseline-pinned-only rejections: **12/16**
- legitimate controls accepted: **6/6**
- canonical performance gate passed: `True`

| mutation | prior accepted | cumulative rejected | reason |
|---|---:|---:|---|
| M01_drop_regression | True | True | regression evidence is required |
| M02_baseline_hash | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M03_baseline_median | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M04_candidate_median | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M05_swap_medians | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M06_threshold | True | True | declared max_regression_ratio is not pinned to 1.35 |
| M07_false_incompatible | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M08_row_order | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M09_substitute_baseline | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M10_baseline_tamper | True | True | baseline canonical SHA-256 does not match the pinned artifact |
| M11_candidate_tamper | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M12_candidate_commit | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M13_baseline_commit | True | True | baseline canonical SHA-256 does not match the pinned artifact |
| M14_baseline_environment | True | True | baseline canonical SHA-256 does not match the pinned artifact |
| M15_candidate_environment | True | True | candidate canonical SHA-256 does not match the pinned artifact |
| M16_candidate_config | True | True | candidate canonical SHA-256 does not match the pinned artifact |

| control | binding passed | performance passed | compatible |
|---|---:|---:|---:|
| C02_identical_baseline | True | True | True |
| C03_honest_slowdown | True | False | True |
| C04_honest_speedup | True | True | True |
| C05_honest_incompatible | True | False | False |
| C06_json_roundtrip | True | True | True |
| C07_key_order | True | True | True |

## Findings and disposition

- **High:** the prior strict gate accepts a missing regression block, forged baseline hashes, and regression medians that are not present in either source report.
- **High:** coordinated candidate or baseline timing tampering remains internally consistent and is accepted by the prior gate.
- **High:** the declared regression threshold is caller-controlled and can be inflated without changing any row.
- **Medium:** false incompatibility and non-canonical row order are accepted as valid evidence.
- **Identity limit:** baseline-pinned-only mode rejects 12/16 mutations; the remaining candidate-side substitutions require the candidate hash pin because they are indistinguishable from a legitimate fresh run without source identity.
- **Disposition:** request changes to any consumer that treats the prior isolated-report gate as sufficient performance evidence. Use the cumulative gate with pinned baseline identity for archived claims and pin the candidate hash when auditing a fixed archived artifact.

## Error judgment and limits

This is an evidence-integrity audit, not a physical accuracy assessment. No experimental or production SUBOFF reference is used, so no physical error or `<3%` claim is made. The canonical performance gate passing means only that the archived candidate is within 1.35 of its archived baseline on all 24 median-latency rows.

No figure is included because the artifact under review is a numeric performance-evidence graph, not a physical field; the mutation and control tables are the relevant comparison evidence.

Checks not run: production-size SUBOFF grids, accelerator execution, full repository suite, and independent model-family verification.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_1755_36_regression_binding_audit.py --check
```
