# T12 witness-aware report contract audit

DONE — implementation complete, pending independent verification — T12 witness gate rejects 16/16 mutations

## 1. Case introduction

The T12 thread-scaling benchmark measures FP64 D3Q19 collision GEMMs of shape `19x19x4096` and `19x19x65536`, plus one BGK collision and periodic-streaming step on `8^3` and `32^3` grids. Its thread recommendation is infrastructure evidence for SUBOFF production wall-time and effective-efficiency accounting. The runtime benchmark records a scalar output witness for every warmup and timed call so that no-op, cached, or wrong-value kernels cannot silently contribute timing samples.

This task audits the **report-level witness contract**, not the numerical kernels. The real micro report uses threads `[1, 2]`, repeats `3`, warmup `1`, and seed `20261230`. The report contains four workloads, eight thread rows, twenty-four raw timing samples, and eight witness objects.

## 2. Method

1. Generated a real micro report with the current benchmark; no synthetic timings were used.
2. Independently recomputed every minimum, median, maximum, recommendation, and penalty ratio from raw samples.
3. Validated exact report/workload/row key sets, thread completeness and order, timestamp and revision identity, duration lower bound, and positive finite timings.
4. Validated witness kind, call count, tolerance constants, index types, tensor bounds, GEMM input/output row consistency, and step separation.
5. Ran a predeclared catalogue of 16 single-fault witness mutations against both the benchmark's legacy `_validate_report` and the new strict gate.
6. Probed the older strict report auditor to record its current-schema compatibility failure.
7. Bound the evidence to benchmark, report, and probe SHA-256 values and added an exact `--check` replay.

## 3. Results

| Metric | Result |
|---|---:|
| Baseline contract status | PASS |
| Workloads / rows / raw samples | 4 / 8 / 24 |
| Witness objects / fields checked | 8 / 52 |
| Maximum recompute relative error | 0.000e+00 |
| Legacy witness false accepts | 16/16 |
| Strict witness mutations rejected | 16/16 |
| Strict mutations survived / crashed | 0 / 0 |
| Legal serialization controls accepted | 6/6 |
| Older strict auditor baseline | REJECTED |
| New targeted pytest | 30 passed, 0 failed, 0 skipped |
| Related T12 regression pytest | 207 passed, 0 failed, 0 skipped |
| Hash-bound replay `--check` exit code | 0 |

The older strict auditor rejected the valid current report with `ContractError: gemm[0].rows[0]: unexpected keys ['witness']`. This is a schema-compatibility defect: its exact row-key set predates the witness field. The new gate accepts the same report and all six legal serializations while rejecting all sixteen witness mutations.

## 4. Figures

No field cloud map or physical comparison curve is produced because this task executes no physical solver case and generates no velocity, pressure, force, or geometry field. The machine-readable baseline, mutation table, and hash-bound audit are the appropriate evidence. A decorative plot would not add scientific evidence.

## 5. Caveats and scope

- The real report is a short local micro run, not a remote performance campaign.
- No throughput, scaling, node-batch, or statistical-significance claim is made.
- The audit establishes internal report and witness consistency only; it does not establish engineering usability or physical accuracy.
- The older strict auditor's rejection is recorded as a compatibility finding; this task does not modify that auditor.
- Implementation and tests were produced in the same execution context. Independent review is still required.
- This infrastructure result does not replace professional review or sign-off for ship engineering applications.

## 6. Error judgment and reference qualification

There is no physical reference value in this task, so the question “是否 <3%” is **not applicable**: no `C_T`, RAO, pressure, or field error is computed. The applicable reference is the predeclared software contract. Against that reference, the strict gate rejected 16/16 witness mutations with 0 crashes, accepted 6/6 legal serialization controls, and reproduced the legacy gate's 16/16 false accepts. These are exact contract counts, not experimental uncertainty bounds. Conclusion: implementation complete, pending independent verification.

## Deduplication and incremental contribution

Checked the claim ledger, the latest 30 repository commits, and the open pull-request list. Recent T12 work covered runtime output witnesses, sample-summary contracts, wall-clock budgets, and an older strict report auditor. This increment is limited to witness metadata validation at the report boundary and the older auditor's current-schema compatibility residual.

## Resource use

Wall clock from claim registration to evidence capture was approximately 6.9 minutes. No remote CPU or GPU job was used; remote node-hours were 0. The only compute was the real 1/2-thread micro report and targeted pytest runs.

## Completion level

- 已实测: real micro report, strict witness audit, legacy false-accept probe, older-auditor compatibility probe, targeted and related pytest, one-key replay.
- 未做: remote performance measurement, physical SUBOFF accuracy assessment, independent engineering verification.
- Disposition: **待独立复核**.
