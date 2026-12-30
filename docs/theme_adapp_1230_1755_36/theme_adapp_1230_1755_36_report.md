# T13 residual regression-binding audit

Implementation complete, pending independent verification.

## 1. Case introduction

The reviewed case is the T13 differentiable D3Q19 MRT/cumulant microbenchmark.
It contains eight eager/GEMM arms and 24 median-latency regression rows across
forward, backward, and total phases. The archived candidate reports a passing
1.35 regression gate against an archived baseline. This performance evidence is
relevant to the SUBOFF GEMM path because path selection assumes that the
reported speed comparison is traceable to the actual candidate and baseline.

The reviewed candidate source commit is
`24b395fa37eb078a362605ab1b52ab53610d4334`. The candidate and baseline canonical
SHA-256 values are pinned in the audit tool and recorded in `results.json`.

## 2. Method

The prior strict gate validates the candidate report in isolation. The new
cumulative gate:

1. applies the prior derivative/timing strict gate to both reports;
2. pins the declared maximum regression ratio to 1.35;
3. reconstructs compatibility, baseline hash, row order, medians, ratios, pass
   flags, and summary binding without calling the original comparison routine;
4. optionally pins the candidate and baseline canonical SHA-256 values;
5. distinguishes evidence-binding integrity from performance success, so an
   honest slowdown or incompatibility can be valid evidence with a failed
   performance gate.

Sixteen predeclared single-concept or coordinated mutations were evaluated.
Six legitimate controls cover an identical baseline, honest slowdown, honest
speedup, honest incompatibility, JSON round trip, and object-key reordering.

## 3. Numerical results

| quantity | result |
|---|---:|
| prior strict-gate false accepts | 16/16 |
| cumulative-gate rejections | 16/16 |
| baseline-pinned-only rejections | 12/16 |
| legitimate controls accepted | 6/6 |
| canonical regression rows recomputed | 24 |
| canonical performance gate | passed |
| new regression tests | 56 passed |
| prior micro-audit tests | 48 passed |
| original MRT/cumulant microbenchmark tests | 51 passed |

The canonical candidate remains within the declared 1.35 ratio on all 24 rows.
This is a performance comparison, not a physical error measurement.

## 4. Figures

No field plot or physical comparison curve is included because the artifact
under review is a numeric performance-evidence graph rather than a flow field.
The mutation and control tables in `results.md` are the relevant comparison
evidence.

## 5. Notes and limitations

- The prior gate accepts missing regression evidence, forged baseline hashes,
  forged medians, inflated thresholds, false incompatibility, and coordinated
  candidate/baseline timing tampering.
- The cumulative gate rejects all predeclared counterexamples while accepting
  the canonical pair and all legitimate controls. With only the baseline hash
  pinned, 12/16 mutations are rejected; the remaining four candidate-side
  substitutions require the candidate hash pin because they are indistinguishable
  from a legitimate fresh run without source identity.
- The audit reuses the prior strict gate as a prerequisite but independently
  reconstructs the regression block.
- The audit and implementation are from the same model family; independent
  model-family review remains required.
- No production-size SUBOFF grid, accelerator execution, or full repository
  suite was run.

## 6. Error judgment and reference qualification

No experimental or production SUBOFF reference is used. Therefore no physical
error percentage or `<3%` claim is made. The only numerical criterion is the
predeclared 1.35 median-latency ratio for software performance regression. The
canonical performance gate passing does not establish engineering usability or
physical accuracy.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_1755_36_regression_binding_audit.py --check
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_1755_36_regression_binding_audit.py
```

## Resource use

- Wall clock: under 2 hours.
- Remote jobs: 0.
- GPU jobs: 0.
- Compute scope: archived-report audit and short CPU tests only.
