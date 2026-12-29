# Adversarial audit of the torch-wheel smoke report contract

## ① Case introduction

The subject is the merged generic torch-wheel compatibility smoke suite. It
answers whether a candidate Python/torch environment can import TensorLBM,
invert a small matrix, execute a deterministic FP64 GEMM, and advance one
periodic D2Q9 BGK step. Its JSON report is intended to be a fail-closed
deployment gate.

This audit does not introduce a physical flow case. The object of verification
is the report contract itself: environment provenance, exact metric schemas,
numeric types, mass-accounting consistency, and timing/timestamp coherence.
The subject files are bound in the machine-readable evidence to commit
`ad087b88b84abc88401b15e4c3cbeafe32b19c34` and to SHA-256 hashes of the subject
implementation, tests, and documentation.

## ② Method

1. Execute the subject suite for real on the current CPU interpreter; no solver
   result is replaced by a mock.
2. Validate the resulting four-check baseline with an independent strict
   validator.
3. Predeclare 24 coherent report mutations spanning environment/version drift,
   vacuous linear algebra and GEMM passes, dtype/tolerance changes, numeric type
   confusion, inconsistent mass accounting, negative populations, and impossible
   timing metadata.
4. Replay each mutation against both the subject `validate_report` and the new
   strict validator. Record the actual exception or acceptance for each.
5. Bind the evidence to the subject commit and file hashes, then provide a
   `--check` mode that re-runs the real baseline and compares all stable claims.

The strict validator adds exact metric key sets, exact numeric/boolean types,
required shapes and dtypes, fixed tolerances, positive populations, environment
to import-metric provenance, mass/drift consistency, parseable timezone-aware
timestamps, duration coverage, and failure-message path redaction.

## ③ Results

All numbers below are generated in
`docs/theme_siteadapt_1229_1809_61_wheel_smoke_audit_evidence.json` and
`docs/theme_siteadapt_1229_1809_61_wheel_smoke_audit_test_evidence.json`.

| item | result |
|---|---:|
| real baseline checks passed | 4/4 |
| predeclared mutations | 24 |
| mutations accepted by subject validator | 24/24 |
| mutations rejected by strict validator | 24/24 |
| high-severity mutations | 13 |
| medium-severity mutations | 11 |
| targeted pytest passed | 38 |
| combined subject + audit pytest passed | 55 |
| targeted pytest failed / skipped | 0 / 0 |
| `--check` mismatches | 0 |

Real baseline numerical metrics:

| check | metric | value | gate |
|---|---|---:|---:|
| linalg | inverse residual max | 4.440892098500626e-16 | ≤1e-12 |
| GEMM | relative max error | 1.7935364305017586e-16 | ≤1e-12 |
| single step | mass relative drift | 2.2231039485792604e-16 | ≤1e-12 |
| single step | reference max abs error | 0.0 | ≤1e-12 |
| single step | minimum population | 0.02355551282146607 | >0 |

Mutation outcomes, grouped by severity:

| severity | count | subject validator | strict validator |
|---|---:|---|---|
| high | 13 | accepted 13/13 | rejected 13/13 |
| medium | 11 | accepted 11/11 | rejected 11/11 |
| total | 24 | accepted 24/24 | rejected 24/24 |

Representative reproduced defects:

| mutation | old result | strict result | why it matters |
|---|---|---|---|
| `linalg_vacuous_pass` | ACCEPT | REJECT | rank=size=0 with zero residual is a vacuous pass |
| `gemm_zero_shape` | ACCEPT | REJECT | a zero-shape product is not the declared 16×19×13 FP64 check |
| `single_step_mass_inconsistency` | ACCEPT | REJECT | masses 1→2 imply drift 1.0, not the reported 0.0 |
| `single_step_negative_population` | ACCEPT | REJECT | a negative population contradicts the documented positivity gate |
| `env_torch_version_drift` | ACCEPT | REJECT | top-level environment provenance can contradict import evidence |
| `boolean_total_duration` | ACCEPT | REJECT | Python booleans pass integer-style checks unless types are exact |

## ④ Figures

No field cloud or physical convergence curve is included because this is a
backend report-contract audit with no physical field. The appropriate evidence
is the real four-check baseline and the mutation outcome tables above. Adding a
flow image would not test the claimed capability.

## ⑤ Findings, limitations, and remediation

### Severity-ranked findings

1. **High — vacuous numerical passes are accepted.** The subject validator checks
   only `rank == matrix_size` for linalg and does not pin GEMM shape/dtype or
   single-step grid/tau. A zero-size matrix, zero-shape GEMM, or zero-grid step
   can therefore be reported as PASS. Reproduction: apply
   `linalg_vacuous_pass`, `gemm_zero_shape`, or `single_step_zero_grid` to the
   baseline and call the subject validator.
2. **High — provenance is not closed.** Top-level environment versions and thread
   count are not compared with import-check metrics. Reproduction: apply
   `env_torch_version_drift`, `env_tensorlbm_version_drift`, or
   `import_thread_count_drift`.
3. **High — mass accounting is not internally checked.** The validator compares
   reported drift to a constant but never recomputes it from `mass_before` and
   `mass_after`. Reproduction: apply `single_step_mass_inconsistency`.
4. **High — documented positivity and tolerance fields are not enforced.** A
   negative minimum population or an inflated reported tolerance is accepted.
   Reproduction: apply `single_step_negative_population` or
   `single_step_tolerance_inflation`.
5. **Medium — numeric type confusion and impossible timing metadata pass.**
   Strings and booleans can be coerced or accepted as numbers; timestamps need
   not parse and total duration can be smaller than the sum of check durations.
   Reproduction: apply `linalg_string_residual`, `boolean_total_duration`,
   `invalid_timestamps`, or `total_duration_zero`.

### Checks performed

- Real subject baseline: 4/4 PASS.
- Subject regression tests before the audit: 17 passed.
- New audit tests: 38 passed, 0 failed, 0 skipped; combined with the subject tests, 55 passed.
- All 24 predeclared mutations replayed against both validators.
- Additional strict-validator tests for extra/missing metric fields, valid and
  invalid import-failure reports, path leakage, and evidence-summary drift.
- Evidence `--check`: 24 mutations rechecked, 0 mismatches.

### Checks not run / independence limitations

- No alternate torch wheel was installed or downloaded.
- No GPU, distributed, multi-node, or long-run stability check was performed.
- The audit runs in the same repository and interpreter as the subject; it is
  independent in validator logic and mutation construction, not an external
  black-box qualification.
- The strict validator is delivered as a separate auditor; the merged subject
  validator was not modified.

### Overstated claims avoided

- A PASS here means the tested software paths and report contract are consistent
  for this interpreter. It does not establish physical validity, performance,
  or compatibility with untested wheels.
- The 24/24 old-validator acceptance result is a property of the bound subject
  commit and these predeclared mutations, not a claim that every possible
  malformed report is accepted.

### Disposition and remediation

**Subject validator: REQUEST CHANGES.** Until the stricter checks are adopted
upstream, consumers should run the new auditor and reject artifacts that fail
`validate_report_strict`. The new auditor itself is **ready for independent
review**; the executor does not self-approve it.

## ⑥ Error judgment

There is no experimental or literature baseline for this backend audit, so a
physical “<3%” comparison is not applicable. The real baseline numerical errors
are all far below the declared 1e-12 software gate and therefore also below 3%.
The contract result is binary: the subject validator accepted 24/24 invalid
mutations, while the strict validator rejected 24/24 and preserved the real 4/4
PASS baseline.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1229_1809_61_wheel_smoke_audit.py \
  --output docs/theme_siteadapt_1229_1809_61_wheel_smoke_audit_evidence.json

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 tools/theme_siteadapt_1229_1809_61_wheel_smoke_audit.py \
  --check docs/theme_siteadapt_1229_1809_61_wheel_smoke_audit_evidence.json

PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_siteadapt_1229_1809_61_wheel_smoke_audit.py
```
