DONE — implementation complete, pending independent verification — strict audit rejects 12/12 roll-stream evidence mutations

# X180: adversarial audit of the roll-stream AD microbenchmark evidence chain

## 1. Case introduction

The reviewed artifact is the archived roll-stream differentiable D3Q19 GEMM microbenchmark. It compares the slice-copy reference with the roll-stream implementation on an `8 x 8 x 8` FP64 population field at `tau=0.8`. The three scopes are periodic, interior soft band, and boundary-reaching soft band. Each scope records seven repeats of 120 forward/backward pairs after five warmups on one thread.

The archived result declares source commit `9d4d1869fd10d944d8c6a9b3f663415eab8ccfac` and file SHA-256 `09666c4287786df4bb80b7c33bbd6776a0e88439ab9d5ec6bf4f7bdeaa381bc3`. The strict auditor was introduced in commit `e275826237f353e949e98bda587485c0563228ef`. This is a software-evidence audit: the reference is the same-revision implementation, not an experimental drag datum.

## 2. Method

The audit independently reconstructs the evidence path:

1. Parse JSON with duplicate-key and NaN/Infinity rejection.
2. Enforce the exact v1 schema, types, scope set, shape, configuration, and source-commit format.
3. Recompute count, minimum, median, and maximum from every raw repeat sample.
4. Recompute each total sample as forward plus backward and each `total_reduction` from raw medians.
5. Recompute each centered-finite-difference relative error from the stored AD and FD directional values.
6. Bind bitwise flags to stored zero differences, drag values, and geometry-gradient rows.
7. Recompute `performance_scopes`, `parity_pass`, `fd_pass`, `suboff_pass`, and `pass`.
8. Apply twelve predeclared semantic mutations and compare the legacy report builder with the strict auditor.

The legacy acceptance criterion is deliberately narrow: `build_report` returns without an exception. The strict criterion requires both internal consistency and a recomputed passing gate.

## 3. Results

The canonical archived result is internally consistent: `valid=True`, recomputed `gate_pass=True`, and maximum relative difference over all recomputed derived quantities is `2.043e-16` against a predeclared limit of `1.0e-12`.

The mutation suite produced `12/12` legacy false accepts and `12/12` strict rejections.

| mutation | legacy report accepted | strict valid | strict error count |
|---|---:|---:|---:|
| raw_reference_total_sample | True | False | 1 |
| raw_roll_forward_sample | True | False | 1 |
| raw_reference_backward_sample | True | False | 1 |
| reference_total_median | True | False | 1 |
| reference_total_count | True | False | 1 |
| total_reduction | True | False | 1 |
| fd_ad_directional | True | False | 3 |
| fd_fd_directional | True | False | 3 |
| fd_relative_error | True | False | 1 |
| parity_forward_flag | True | False | 3 |
| suboff_drag_flag | True | False | 3 |
| duplicate_gate_pass_key | True | False | 1 |

A representative `total_reduction=0.99` mutation is rejected with exit code 1. The stored value differs from the raw-median recomputation `0.3371680936425041` by relative difference `1.936e+00`.

### Severity-ranked findings

- **High — raw timing samples are not bound to reported summaries.** Three mutations change raw reference/roll forward/backward/total samples while leaving summaries and gates untouched. The legacy report builder accepts all three; the strict auditor rejects all three from raw-sample recomputation.
- **High — derived statistics and gates are trusted rather than recomputed.** Six mutations alter a median, count, total reduction, AD value, FD value, or FD relative error. The legacy report builder accepts all six; the strict auditor rejects all six.
- **Medium — bitwise claims can contradict stored evidence.** Two mutations flip a row parity flag or the SUBOFF drag flag while leaving the gate true. The legacy report builder accepts both; the strict auditor rejects both.
- **Medium — ambiguous JSON is accepted.** A duplicate `gate.pass` key is accepted by the legacy `json.loads` path. The strict parser rejects the duplicate key before semantic validation.

## 4. Figure

A physical field cloud is not applicable because this task audits software evidence rather than solving a flow case. The progress report embeds a twelve-row evidence matrix comparing legacy acceptance with strict rejection. No figure is used as numerical evidence; the machine-readable source is `mutation_audit.json`.

## 5. Notes, limitations, and checks not run

- The audit establishes internal consistency of the archived artifact; it does not independently rerun the timing experiment or prove that the recorded wall times are reproducible.
- No GPU, accelerator, remote CPU job, production-scale SUBOFF run, or peak-memory measurement was performed.
- The full repository test suite was not run. The new audit tests and the directly related roll-stream tests were run.
- No experimental or analytical physical-drag reference is used, so no physical `<3%` judgment is made.
- This audit was executed by the current development seat and was not reviewed by a different model family. It is not an independent engineering acceptance.
- The original report's performance reduction is supported only as a faithful summary of its archived samples. It must not be promoted to an engineering-usability or physical-accuracy claim.

## 6. Error judgment and test evidence

- Derived-quantity recomputation: maximum relative difference `2.043e-16`; predeclared limit `1.0e-12`.
- Legacy false accepts: `12/12`.
- Strict mutation rejections: `12/12`.
- Legal controls: canonical, row order, key order, and whitespace; `4/4` accepted.
- New tests: `40 passed, 1 warning in 1.07s`.
- Related roll-stream tests: `32 passed, 1 warning in 8.61s`.
- Canonical CLI: exit code 0. Representative mutation CLI: exit code 1.
- Physical-error `<3%`: not applicable; no qualified physical reference is present.

## Disposition and remediation

**Request changes to the legacy evidence/report chain.** The strict auditor is the remediation: it rejects all twelve predeclared mutations, accepts the canonical artifact and four legal controls, recomputes every derived gate from raw evidence, and returns CI-friendly exit codes. The original report builder should call this auditor before rendering performance or parity claims.

Disposition: implementation complete, pending independent verification. No engineering acceptance is claimed.
