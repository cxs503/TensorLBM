# T12 thread-scaling contract hardening

DONE — implementation complete, pending independent verification — T12 rejects 36/36 invalid configs and 20/20 evidence mutations

## 1. Case introduction

The T12 micro benchmark measures FP64 D3Q19 collision GEMMs of shape `19x19x4096` and `19x19x65536`, plus one BGK collision and periodic streaming step on `8^3` and `32^3` grids. Its thread recommendation is consumed as infrastructure evidence for SUBOFF production wall-time and effective-efficiency accounting. The defect under review was not a physical solver error: duplicate thread counts could reuse one temporary worker JSON and present identical samples as independent rows, while invalid repeat, warm-up, seed, and revision metadata could reach worker startup before failing.

Parameters are taken from the benchmark constants: default repeats `7`, warm-up `3`, seed `20261229`, and thread counts `1,2,4,8,16,24,32,64,128` capped by process affinity. This task changes the configuration and evidence contract only; it does not change the numerical kernels or claim a performance improvement.

## 2. Method

A predeclared probe exercised 36 invalid configurations, 10 valid controls, and 20 single-field evidence mutations. The subprocess boundary was replaced by a sentinel: `worker_reached` proves that the parent accepted the configuration and attempted to start a worker, while `early_value_error` proves fail-closed behavior before temporary-directory or worker creation. A separate duplicate-artifact probe used deterministic worker JSON to test whether two requested thread counts alias the same output basename.

The same probe was run before and after the fix. Source identity is bound by SHA-256 in `after.json`: benchmark `cbd129834d039c7b28024a4502faaf35c3b7a7d9c37abbcb01815f0d376130f7` and probe `607a186df9deadbc78edb09301cf9181db2e27a2441c71ce4ef04101891134de`. Because the historical thread-effect audit is bound to the exact benchmark source that produced its measurements, an immutable pre-change snapshot with SHA-256 `b52d0480de932545b6bd01ee3c6a4f4492fa46fd803cf83fa31b1a9a5ba878a9` was added; the audit accepts either the current source or that exact snapshot and still rejects unknown digests.

## 3. Results

| Metric | Before | After |
|---|---:|---:|
| Invalid configurations rejected before workers | 8/36 | 36/36 |
| Invalid configurations reaching a worker | 26/36 | 0/36 |
| Invalid configurations raising another early exception | 2/36 | 0/36 |
| Valid controls reaching the worker boundary | 10/10 | 10/10 |
| Evidence mutations rejected | 1/20 | 20/20 |
| Evidence mutations accepted | 19/20 | 0/20 |
| Duplicate-artifact probe | returned | early_value_error |

Before the fix, the duplicate-artifact probe recorded worker output basenames `['t1.json', 't1.json']`; `same_output_basename=True`, `duplicate_rows=True`, and `identical_samples=True`. After the fix it recorded `[]` and failed with `ValueError: threads must not contain duplicate counts`.

The targeted regression run reports **193 passed, 0 failed, 0 skipped** with exit code `0`; raw output is `pytest.txt`. The one warning is an existing pytest deprecation warning.

## 4. Figures

No field cloud map or physical comparison curve is produced because this is a backend configuration/evidence task: it executes no numerical worker and generates no velocity, pressure, force, or geometry field. The machine-readable before/after tables in `before.json` and `after.json` are the appropriate evidence artifacts. Adding a decorative plot would not be scientific evidence.

## 5. Caveats and scope

- No remote job was submitted; no throughput, scaling, or node-batch claim is made.
- The probe validates control flow and evidence identity, not SUBOFF `C_T` accuracy or engineering usability.
- Historical thread-effect evidence remains tied to its original source snapshot; it is not relabeled as a measurement of the modified benchmark.
- The implementation and tests were produced in the same execution context. Independent review is still required.
- This infrastructure result does not replace professional review or sign-off for ship engineering applications.

## 6. Error judgment and reference qualification

There is no physical reference value in this task, so the question “是否 <3%” is **not applicable**: no `C_T`, RAO, pressure, or field error is computed. The applicable reference is the predeclared software contract. Against that reference, the after-state is exact: 36/36 invalid configurations rejected before workers, 10/10 valid controls admitted, and 20/20 evidence mutations rejected. These are contract counts, not experimental uncertainty bounds. Conclusion: implementation complete, pending independent verification.

## Commands and exit codes

```text
PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1230_0314_16_t12_contract.py --mode before --output /tmp/t12_contract_before.json
# exit 0; summary recorded in before.json

PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1230_0314_16_t12_contract.py --mode after --output docs/theme_siteadapt_1230_0314_16_t12_contract/after.json
# exit 0

PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1230_0314_16_t12_contract.py --check docs/theme_siteadapt_1230_0314_16_t12_contract/after.json
# exit 0; check=PASS

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q <five T12 test files>
# exit 0; 193 passed, 0 failed, 0 skipped
```

## Deduplication and incremental contribution

Checked the recent claim ledger, the latest 30 repository commits, and the open pull-request list. The only open pull request at selection time concerned nested launchers and concurrent evidence ownership. Recent T12 work covered wall-clock budget enforcement and GEMM backend evidence; this increment is limited to parent-side configuration validation, duplicate worker-artifact identity, built-in report consistency, and preservation of historical source-bound evidence.

## Resource use

Wall clock from claim registration to final regression capture was approximately 7 minutes. No remote CPU or GPU job was used. Tool calls were approximately 60. The only compute was the targeted pytest run and micro probes in the CPU container.

## Completion level

- 已实测: configuration probe, duplicate-artifact probe, evidence mutation gate, targeted pytest regression.
- 未做: remote performance measurement, physical SUBOFF accuracy assessment, independent engineering verification.
- Disposition: **待独立复核**.
