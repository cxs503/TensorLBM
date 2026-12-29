# Independent adversarial review: no-LAPACK rank fallback

## Reviewed artifact and independence

- Reviewed candidate commit: `d71f5d542` (`src/tensorlbm/linalg_safe.py`).
- Candidate source SHA256: `369a5b5d091fc17f62d39d8a5450796de5b5e4e1f26985f46ef3c547d5793806`.
- The candidate was merged during this review as `894d3a7a3`; `git diff d71f5d542 894d3a7a3 -- src/tensorlbm/linalg_safe.py` is empty.
- Audit fixture SHA256: `a8bead9ea748ed81a598fb59b98df03ebfad8b121efa62996606e888761aa1a4`.
- Independence limitation: the review uses the author's source as the object under test, but does not rely on the author's result summary. The reference is the locally available LAPACK-backed CPU implementation. No external wheel, GPU, or multi-node run was used.

## Decision, hypothesis, and predeclared gates

Decision: determine whether the candidate no-LAPACK rank fallback can be accepted as a drop-in semantic replacement for `torch.linalg.matrix_rank`.

Hypothesis: the one-sided Jacobi fallback agrees with the reference on fixed-seed matrix families, including ill-conditioned and tolerance-boundary cases.

Predeclared gates:

1. Rank mismatches: `0`.
2. Maximum relative singular-value error on singular values resolved by the active cutoff: `<= 1e-12`.
3. Jacobi sweep-cap hits: diagnostic only; the cap is 50 sweeps.

The unit of analysis is one float64 matrix evaluated with one tolerance. Four fixed-seed families contain 2,500 matrices each in the full run (10,000 matrices total). Two additional 2x2 matrices place a singular value immediately across the default tolerance boundary.

## Scope and checks performed

- Reconstructed the candidate execution path: public rank helper -> pure-torch one-sided Jacobi SVD -> singular-value threshold.
- Ran the author's merged regression suite: `27 passed`.
- Ran the new audit suite: `31 passed`.
- Ran the new audit plus the existing fallback and 3D solver suites: `65 passed`.
- Evaluated four matrix families and two targeted default-tolerance boundary cases.
- Recorded raw matrices, reference/candidate singular values, ranks, sweep counts, and sweep-cap hits in JSON.
- Checked the current D3Q19 MRT call site: smallest singular value is `1.0878171600080748`, default threshold is `2.0642196097477974e-13`, and the ratio is `5.269871262103659e12`; the production matrix is far from the observed boundary failures.

## Full-run summary

| Family | Matrices | Rank mismatches | Max resolved singular relative error | Sweep-cap hits |
|---|---:|---:|---:|---:|
| Random full rank | 2500 | 0 | 2.5984643768768645e-13 | 991 |
| Exact rank deficient, `tol=1e-14` | 2500 | 955 | 5.47586418252197e-4 | 710 |
| Near correlated, `tol=1e-16` | 2500 | 55 | 6.989354643478249e-2 | 769 |
| Non-square row/column scaled | 2500 | 0 | 3.5800014358000454e-2 | 527 |
| Targeted default-tolerance boundary | 2 | 2 | 2.627553150771954e-2 | 0 |

Total rank mismatches including targeted cases: `1012`. Overall mismatch rate over the 10,000-family matrices plus two targeted cases: `1012/10002 = 10.118976%`.

## Findings

### P1 — blocking contract mismatch at the default tolerance boundary

Two deterministic 2x2 cases produce opposite disagreements:

| Case | Default threshold | Reference singular values | Candidate singular values | Reference rank | Candidate rank |
|---|---:|---|---|---:|---:|
| Reference counts boundary value | 4.440892098500627e-16 | 1.0000000000000002, 4.532680235217334e-16 | 1.0, 4.413581652882463e-16 | 2 | 1 |
| Candidate counts boundary value | 4.4408920985006257e-16 | 0.9999999999999999, 4.4408049541994016e-16 | 0.9999999999999999, 4.56319795170552e-16 | 1 | 2 |

Both matrices have true rank 2, but the default cutoff is `max(shape) * eps * sigma_max`. Tiny differences in the computed smallest singular value move the rank across the cutoff in both directions. This falsifies the candidate's general zero-mismatch contract near the numerical boundary. The current D3Q19 MRT matrix is not affected, so this is blocking for the general library claim rather than an observed production failure.

### P2 — explicit small tolerances expose additional rank disagreements

The 2,500-case exact-rank-deficient family uses `tol=1e-14` and row/column scaling. The candidate and reference disagree on `955/2500` matrices (38.2%). The near-correlated family uses `tol=1e-16` and disagrees on `55/2500` (2.2%). In these cases the LAPACK reference sometimes counts roundoff-level singular values while the Jacobi fallback returns the intended lower rank; the reverse also occurs. This is a semantic compatibility defect, but it does not prove the candidate is mathematically less accurate in every case.

### P2 — singular-value accuracy gate fails on ill-conditioned inputs

The full-run maximum relative error on resolved singular values is `0.06989354643478249` (about 6.99%), above the predeclared `1e-12` gate. The worst values are near the active cutoff, so relative error is sensitive to tiny absolute differences; the report therefore also records absolute error. The author's documented limitation already restricts the original singular-value accuracy claim to well-conditioned matrices. This finding is non-blocking by itself but contradicts extending that accuracy claim to the audited ill-conditioned family.

### P3 — the 50-sweep cap is frequently reached

The full run records `2997/10000` sweep-cap hits (29.97%), including `991/2500` random full-rank matrices. Rank results remain correct on the random full-rank family, but the cap is reached often enough to be a performance and convergence-diagnostic risk. The candidate tests do not assert or report this quantity.

## Test-quality assessment

The author's tests assert useful invariants on their fixed families, including rank agreement, singular-value accuracy on well-conditioned matrices, explicit tolerance on a diagonal matrix, and report-threshold immutability. They do not cover:

- default-tolerance boundary cases in both disagreement directions;
- explicit small tolerances on non-diagonal rank-deficient matrices;
- sweep-cap hit rate;
- a real wheel with LAPACK removed (the audit uses monkeypatching).

The new tests assert raw counterexamples and fail-closed report semantics rather than merely executing the audit.

## Checks not run

- Real no-LAPACK wheel installation/import.
- Other framework versions or CPU instruction sets.
- Large matrices beyond the audited dimensions.
- GPU or multi-node performance.
- Long-running production workloads.

## Overstated or unsupported claims

- "Zero treatment rank mismatches" is supported only for the author's fixed random family, not as a general contract near tolerance boundaries.
- The `1e-12` singular-value accuracy result is supported only for well-conditioned matrices.
- Passing the fixed families does not establish general convergence; sweep-cap hits are material and were not previously reported.

## Disposition and remediation

**Disposition: REQUEST CHANGES.**

Recommended remediation:

1. Define the rank contract explicitly at numerical boundaries. Either document that exact agreement is not guaranteed within a roundoff-sized band around the cutoff, or implement a deterministic boundary policy and test both disagreement directions.
2. Add non-diagonal rank-deficient tests for explicit small tolerances and decide whether the fallback should match LAPACK roundoff behavior or mathematical rank.
3. Report sweep-cap hits and consider a convergence criterion based on norm reduction rather than continuing rotations at the `eps * denominator` correlation floor.
4. Add a real no-LAPACK wheel smoke test before claiming wheel portability.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme_siteadapt_1229_1948_46_rank_fallback_audit.py \
  --output docs/theme-siteadapt-1229-1948-46/results.json \
  --cases-per-family 2500
PYTHONPATH=src pytest -q \
  tests/test_theme_siteadapt_1229_1948_46_rank_fallback_audit.py \
  tests/test_theme_siteadapt_1229_1902_10_rank_fallback.py \
  tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py \
  tests/test_solver3d.py
```

The audit exits with code 2 when the predeclared gates fail; this is the expected review outcome, not a test harness failure.

## Actual commands and exit codes

- `pytest -q tests/test_theme_siteadapt_1229_1948_46_rank_fallback_audit.py tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py tests/test_solver3d.py` -> exit 0, `65 passed`.
- `pytest -q tests/test_theme_siteadapt_1229_1902_10_rank_fallback.py` -> exit 0, `27 passed`.
- Full audit command above -> exit 2, `1012` rank mismatches, `2997` sweep-cap hits, `runtime_seconds=300.1295428699814`; exit 2 is the predeclared review failure.
- Strict site scan -> `[]` for every added source, test, report, and evidence file; see `site_gate.json`.
