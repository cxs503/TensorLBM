# Scale-equilibrated inverse verification audit

## 1. Case and contract

`inverse_f64` is the portability guard used for small D3Q19 MRT matrices and cascaded collision transforms. It must accept a finite, nonsingular real matrix when an inverse can be verified, including when only diagonal row and column scaling changes, and must reject singular matrices or garbage backend results. The no-LAPACK path must remain pure torch.

The pre-change implementation checked both identity residuals with an absolute max norm. That metric is not invariant to diagonal scaling: correct inverses can have large cancelling products and be rejected. The pure-torch Gaussian elimination path also inverted the unscaled matrix directly.

## 2. Method

- Fixed seed 126; 100 diagonally dominant base matrices of size 2–8, with independent row and column scales in 1e-12–1e12.
- Independent reference: `torch.linalg.inv` in float64 on the CPU runner.
- Two execution paths: public LAPACK-first `inverse_f64`, and direct pure-torch Gaussian fallback.
- Metrics: relative Frobenius error and two-sided identity residual after diagonal row/column equilibration.
- Negative controls: 200 deterministic matrices with an exact duplicate row, plus one fixed rank-1 matrix. A separate pytest injects a garbage backend inverse and disables the fallback.
- Predeclared limits: relative Frobenius error <= 1e-12; equilibrated residual <= 1e-10; all 100 scaled cases accepted; all 200 singular cases rejected.

## 3. Results

| Path | Before accepted | After accepted | After max relative Frobenius error | After max equilibrated residual |
|---|---:|---:|---:|---:|
| LAPACK-first public path | 5/100 | 100/100 | 0.000000e+00 | 4.574119e-12 |
| Pure-torch fallback | 100/100 | 100/100 | 1.524050e-13 | 1.705303e-13 |

The pre-change public path falsely rejected 95/100 scaled cases. The pre-change fallback produced accurate inverses, but its verification used the old absolute residual; that residual is not comparable to the equilibrated metric and motivated the verification change.

Negative controls remained closed: public path rejected 200/200 exact rank-deficient matrices; fallback rejected 200/200; the fixed rank-1 matrix was rejected; the garbage-backend pytest passed.

Raw evidence: `theme-siteadapt-1229-2159-45_before.json` and `theme-siteadapt-1229-2159-45_after.json`; the predeclared case and machine-readable verdict are in the matching `_case.json` and `_verdict.json` files. The after report binds the audited source and script with SHA-256 fields; the final commit identifier is recorded in the delivery summary.

## 4. Figures

No field map or physical comparison curve is included. This is a linear-algebra backend audit with no physical field; the reproducible JSON tables are the appropriate primary evidence.

## 5. Commands and checks

```text
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmarks/theme-siteadapt-1229-2159-45_inverse_scale_audit.py --output docs/evidence/theme-siteadapt-1229-2159-45/theme-siteadapt-1229-2159-45_before.json
rc=0; report summary passed=false; LAPACK accepted=5, rejected=95

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 benchmarks/theme-siteadapt-1229-2159-45_inverse_scale_audit.py --output docs/evidence/theme-siteadapt-1229-2159-45/theme-siteadapt-1229-2159-45_after.json --check
rc=0; report summary passed=true

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme-siteadapt-1229-2159-45_inverse_scale.py tests/test_theme-siteadapt-1229-2138-23_linalg_real_contract.py
rc=0; 52 passed (23 new + 29 real-input contract)

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py tests/test_theme_siteadapt_1229_1902_10_rank_fallback.py tests/test_theme_siteadapt_1229_2009_64_inverse_residual.py tests/test_general_sim_d3q27_activation.py::test_linalg_safe_rejects_singular_matrix
rc=0; 69 passed
```

## 6. Error judgment and limitations

- Relative Frobenius error: LAPACK path 0.000000e+00; fallback 1.524050e-13. Both are below 1e-12 and therefore far below 3%.
- Equilibrated two-sided residual: LAPACK path 4.574119e-12; fallback 1.705303e-13. Both are below 1e-10.
- Explicit answer to “是否 <3%”: yes for the numerical inverse metrics. A physical 3% benchmark is not applicable because this task has no physical observable.
- Integration: the change was rebased onto the current main line and re-tested together with the existing real-input contract; all 52 combined tests passed.
- Scope limit: validation used the available CPU container and float64 torch/numpy reference. No remote wheel matrix, other instruction set, or full solver benchmark was run.

Disposition: implementation and evidence are ready for independent review; the executor does not self-approve.
