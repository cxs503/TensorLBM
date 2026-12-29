# T12 thread-scaling report contract audit

## 1. Case and acceptance contract

The case audits performance-evidence integrity for a D3Q19 CPU thread-scaling microbenchmark. The benchmark measures two collision-shaped GEMMs and two collision-plus-streaming steps. The engineering risk is that a malformed or internally inconsistent report can still recommend a thread count.

The real micro-run used thread counts **1, 2**, **3** timed repeats and **1** warm-up per workload. Its recorded wall time was **9.675631 s**.

| Section | Workload | Cells | Thread 1 median (ms) | Thread 2 median (ms) |
|---|---|---:|---:|---:|
| gemm | 19 x 19 x 4096 | n/a | 0.575591 | 0.441041 |
| gemm | 19 x 19 x 65536 | n/a | 11.475373 | 6.037530 |
| step | grid 8 | 512 | 2.921309 | 2.906352 |
| step | grid 32 | 32768 | 51.054150 | 28.952092 |

Predeclared acceptance: a real report must pass; at least 24 mutations must be rejected; the legacy validator must falsely accept at least 12; the independent recomputation error must be at most 1e-12; and at least 18 pytest cases must pass.

## 2. Method

The auditor uses strict JSON loading, exact key sets, finite positive timing checks, complete thread-set equality, canonical row order, fixed workload identities, and timezone-aware report identity checks. It independently recomputes every minimum, median, maximum, recommended thread count, full-core median, and penalty ratio. It also enforces a conservative duration lower bound from sequential warm-up plus timed work.

A predeclared mutation catalogue probes raw samples, summaries, recommendations, thread sets, workload completeness, types, finite values, identity fields, and duration consistency. The same mutations are submitted to the legacy validator to quantify false passes.

Actual commands:

```text
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1933-33_legacy_t12.py --threads 1 2 --repeats 3 --warmup 1 --out docs/theme-siteadapt-1229-1933-33_t12_real_report.json
# exit 0
PYTHONPATH=src python3 tools/theme-siteadapt-1229-1933-33_t12_report_audit.py --report docs/theme-siteadapt-1229-1933-33_t12_real_report.json --legacy-source benchmarks/theme-siteadapt-1229-1933-33_legacy_t12.py --out docs/theme-siteadapt-1229-1933-33_t12_audit.json --markdown docs/theme-siteadapt-1229-1933-33_t12_audit.md
# exit 0
PYTHONPATH=src python3 -m pytest -q tests/test_theme-siteadapt-1229-1933-33_t12_report_audit.py
# exit 0; 65 passed in 0.57 s
```

The temporary legacy extraction was removed after evidence capture. Its source SHA-256 is `0140813309a87a9cafad49c31656d7a929149affcf80082563b60a8aed354d96`.

## 3. Results

| Baseline metric | Value |
|---|---:|
| Workloads | 4 |
| Rows | 8 |
| Raw samples | 24 |
| Recomputed values | 44 |
| Maximum recomputation relative error | 0.000e+00 |
| Minimum sequential duration (s) | 0.399896 |
| Recorded duration (s) | 9.675631 |

| Mutation metric | Value |
|---|---:|
| Total | 50 |
| Caught by strict auditor | 50 |
| Survived | 0 |
| Auditor crashes | 0 |
| Legacy false passes | 43 |
| Legacy expectation mismatches | 0 |

Pytest: **65 passed** in **0.57 s**. Site-information self-check: **PASS** with **0** findings.

## 4. Figures

No field plot is supplied because this is a report-contract audit rather than a flow-field simulation. The primary evidence is the real timing JSON, the mutation matrix, and the independently recomputed tables.

## 5. Notes and limitations

- The audit proves internal report consistency, not cross-machine optimality.
- The micro-run did not establish CPU-affinity or NUMA binding; no NUMA performance claim is made.
- No remote compute was used. Queue accounting and multi-node scaling are outside this task.
- The legacy implementation was probed from its unmerged source; only its content hash and observed validator outcomes are retained as evidence.
- Timing differences are descriptive for this run and are not presented as statistically significant.

## 6. Error judgment

The maximum independent recomputation relative error is **0.000e+00**, so the answer to **whether it is <3%** is **yes** for report arithmetic. The strict auditor rejected **50/50** predeclared mutations, while the legacy validator falsely accepted **43**. No physical reference value exists for this contract audit, so a physical-error <3% judgment is not applicable.

Completion level: **已实测** for the container micro-run, contract audit, and pytest suite; **未做** for remote/NUMA performance validation. Disposition: **待独立复核**.
