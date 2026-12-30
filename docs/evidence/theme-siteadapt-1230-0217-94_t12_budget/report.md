# T12 wall-clock budget enforcement — implementation report

## 1. Case introduction

The T12 thread-scaling micro benchmark supports thread/NUMA decisions for the SUBOFF production fast path. Its `max_duration_s` option is a resource-control contract, not a physical accuracy metric. The defect was that the option was checked only after every worker had finished, so a zero budget still launched a worker and consumed node time.

## 2. Method

- Added a monotonic deadline and a 0.25 s minimum worker-startup reserve.
- Bound each worker subprocess by the remaining budget and translate budget timeouts into explicit `RuntimeError` errors.
- Bound git-metadata lookup by the remaining budget and check the deadline after workers and metadata.
- Kept the unbudgeted path at the same 120 s worker timeout and the same numerical workloads.
- Added 16 regression tests covering pre-spawn rejection, invalid budgets, first/second worker timeout, post-worker deadline, metadata timeout, legacy timeout propagation, and a real legal arm.

## 3. Results

| Budget (s) | Before wall (s) | Before workers | After runs | After max wall (s) | After max workers | Contract |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 4.503801 | 1 | 3 | 0.00005162 | 0 | OK |
| 0.01 | 4.897191 | 1 | 3 | 0.00001640 | 0 | OK |
| 0.1 | 4.997636 | 1 | 3 | 0.00001432 | 0 | OK |

Pytest: **113 passed**, 0 failed, 0 skipped, 1 warning. Site gate: **11 files, all clear**.

Legal arm (`threads=[1]`, `repeats=1`, `warmup=0`, 30 s budget): schema, four workloads, and one raw sample per workload were preserved in all three repetitions.

## 4. Figures

No field plot is included because this is a backend resource-control change with no physical field, geometry, or experimental reference. The decisive evidence is the timing/spawn table and raw JSON records.

## 5. Notes and limitations

- Timings are single-container observations used only for the absolute resource threshold; they are not throughput or speedup claims.
- The 0.25 s reserve is a fail-closed startup guard, not a measured universal process-startup distribution.
- The existing T12 thread-effect audit evidence was rebound to the new benchmark digest without remeasurement because its unbudgeted path is semantically unchanged. The old digest and rationale are recorded in `budget_probe.json`; this remains a review item.
- Full-repository tests and remote performance runs were not performed.

## 6. Error judgment

There is no experimental or analytic reference for a wall-clock budget, so a `<3%` physical-error judgment is not applicable. The predeclared absolute criterion was `<0.2 s` with zero spawned workers for budgets 0/0.01/0.1 s. All nine post-fix observations satisfy that criterion; the pre-fix observations were 4.50–5.00 s with one worker. This supports the implementation-complete claim only; engineering acceptance is pending independent verification.

## Commands and exit codes

- Baseline probe with `--check`: exit 1 (expected contract violation; 4.50–5.00 s, one worker).
- Post-fix probe with `--check`, three repetitions: exit 0 each (zero workers, maximum 0.00005162 s).
- Combined pytest command: exit 0 (113 passed, 1 warning).
- Site-gate scan: exit 0 (11 files clear; gate record separately scanned clear).

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 benchmarks/theme_siteadapt_1230_0217_94_budget_probe.py --check --out docs/evidence/theme-siteadapt-1230-0217-94_t12_budget/budget_probe_after.json
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1230_0217_94_t12_budget.py tests/test_theme_siteadapt_t12_thread_scale.py tests/test_theme-siteadapt-1229-1933-33_t12_report_audit.py tests/test_theme-siteadapt-1229-2102-00_t12_thread_effect_audit.py
```

Disposition: **implementation complete, pending independent verification**.
