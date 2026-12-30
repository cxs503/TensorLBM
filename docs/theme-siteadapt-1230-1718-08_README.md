# theme-siteadapt-1230-1718-08 — rank-boundary evidence integrity audit

## Scope and engineering question
The no-LAPACK rank-boundary report protects moment-matrix assertions in the SUBOFF production chain. The legacy validator checks selected summary relationships but does not bind raw worst-case rows or several family fields. The question is whether a report whose raw numerical evidence was altered can still satisfy that gate.

## Method
1. Generate a canonical report with 50 fixed-seed cases in each of four families plus two targeted boundary cases.
2. Apply 12 predeclared single-concept mutations to raw singular values, ranks, metrics, family summaries, and targeted rows.
3. Record legacy `validate_report` disposition for each mutation.
4. Regenerate the canonical report from the same seeds and compare every deterministic JSON field with exact type-sensitive equality; only `runtime_seconds` is excluded.
5. Reject duplicate JSON keys, non-finite constants, and overflowing float literals during evidence loading.

## Results

| quantity | observed | predeclared expectation |
|---|---:|---:|
| canonical cases | 202 | 202 |
| canonical strict field mismatches | 0 | 0 |
| legacy false accepts | 12/12 | 12/12 |
| strict mutation rejections | 12/12 | 12/12 |
| robust normal/reference rank mismatches | 0 | 0 |
| robust fallback/reference rank mismatches | 0 | 0 |
| normal/fallback path mismatches | 0 | 0 |
| fallback sweep-cap hits | 0 | 0 |
| maximum relative singular-value error, well-conditioned cases | 7.2574041096277957e-15 | <= 1e-12 |

The large absolute error is not a scale-free accuracy metric: the family intentionally includes row/column scaling. The predeclared relative criterion applies only to well-conditioned cases.

### Mutation outcomes

| mutation | legacy accepts | strict accepts | first strict mismatch |
|---|---:|---:|---|
| `worst_reference_singular_value` | yes | no | `$.families.random_full.worst_absolute_case.reference_singular_values[0]` |
| `worst_normal_singular_value` | yes | no | `$.families.random_full.worst_absolute_case.normal_singular_values[0]` |
| `worst_fallback_rank` | yes | no | `$.families.random_full.worst_absolute_case.fallback_rank` |
| `worst_relative_metric` | yes | no | `$.families.random_full.worst_relative_case.fallback_metrics.max_relative_error_well_conditioned` |
| `family_absolute_maximum` | yes | no | `$.families.random_full.max_absolute_error` |
| `family_relative_maximum` | yes | no | `$.families.random_full.max_relative_error_well_conditioned` |
| `family_absolute_flag` | yes | no | `$.families.random_full.all_absolute_within_bound` |
| `family_sweep_maximum` | yes | no | `$.families.random_full.max_sweeps_used` |
| `targeted_reference_singular_value` | yes | no | `$.targeted_boundary.rows[0].reference_singular_values[0]` |
| `targeted_absolute_metric` | yes | no | `$.summary.max_absolute_error` |
| `targeted_relative_metric` | yes | no | `$.summary.max_relative_error_well_conditioned` |
| `fabricated_first_mismatch` | yes | no | `$.families.random_full.first_normal_mismatch` |

## Reference qualification and error judgment
The reference is a deterministic, fixed-seed recomputation using the existing independent extended-precision Jacobi path; it is not experimental data. The canonical strict comparison has zero field deviations. The maximum well-conditioned relative singular-value error is far below the predeclared `1e-12` limit. This task makes no physical accuracy claim, so a `<3%` physical-error judgment is not applicable.

## Limitations
- Exact replay binds evidence to the recorded source hashes and current numerical environment; legitimate environment changes require a newly generated canonical report.
- `runtime_seconds` is intentionally excluded because it is not deterministic.
- This audit proves evidence integrity for the covered report schema; it does not replace independent review of the underlying rank algorithm.
- No figure is included because this is an evidence-integrity task with no physical field quantity to plot.

## Disposition
Request changes to any workflow that treats the legacy validator as sufficient: use the strict auditor for archived rank-boundary evidence. Independent review remains pending.

## Reproduction
```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmarks/theme_siteadapt_1230_0753_29_rank_boundary.py --cases-per-family 50 --output docs/theme-siteadapt-1230-1718-08_canonical.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 tools/theme-siteadapt-1230-1718-08_rank_evidence_audit.py --report docs/theme-siteadapt-1230-1718-08_canonical.json --audit --output docs/theme-siteadapt-1230-1718-08_results.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-siteadapt-1230-1718-08_rank_evidence_audit.py tests/test_theme_siteadapt_1230_0753_29_rank_boundary.py
```
