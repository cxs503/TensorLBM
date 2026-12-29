# Cross-run throughput regression gate for the CPU GEMM microbenchmark

## 1. What this adds

`benchmarks/theme_siteadapt_t08_micro.py` measures one run of a fixed CPU GEMM
workload. Nothing in the repository compared two runs, so a throughput
regression could not be detected automatically. This bundle adds
`tools/theme_siteadapt_1229_1902_15_t08_regression_gate.py`, which

* validates both input reports independently and recomputes every timing
  summary from the raw `samples_ns` (median, minimum, maximum, GFLOPs, control
  ratios, numerical-gate flags, summary aggregates);
* refuses to compare reports that do not describe the same workload in the same
  environment (`INCOMPARABLE`);
* classifies every route with a predeclared conjunctive threshold:
  `REGRESSED` only when `candidate_median / baseline_median > 1.25`
  **and** `candidate_median - baseline_median > 50000 ns`
  **and** the sample ranges do not overlap;
* exits `0` for `PASS`, `1` for `REGRESSION` and `2` for `INVALID`,
  `INCOMPARABLE` or `SIDE_FAILED`.

The gate is pure standard library and never imports torch.

## 2. How to reproduce

```
PYTHONPATH=src python3 tools/theme_siteadapt_1229_1902_15_t08_regression_evidence.py \
    --out docs/theme_siteadapt_1229_1902_15_t08_regression_gate --runs 3 --noise-runs 12
python3 tools/theme_siteadapt_1229_1902_15_t08_regression_gate.py \
    --baseline docs/evidence/theme_siteadapt_t08/micro.json \
    --candidate docs/theme_siteadapt_1229_1902_15_t08_regression_gate/fresh_run_1.json \
    --out-json /tmp/gate.json --out-md /tmp/gate.md
```

Adding `--skip-benchmark` recomputes every table from the committed run files
without re-measuring.

## 3. Fail-closed evidence

The predeclared mutation battery ran on a real pair (archived baseline versus
`run1`): **30/30 mutations were not
`PASS`**, with `0` crashes and
`0` status mismatches against the predeclared
expectation. Statuses: {'INCOMPARABLE': 13, 'INVALID': 14, 'REGRESSION': 1, 'SIDE_FAILED': 2}. The full probe list
is in `mutation_battery.json`.

## 4. Real measurements

15 fresh runs of the unchanged microbenchmark were taken on the CPU runner
(python 3.11.6, torch 2.7.1, machine class
`other`, threads 1,
repeats 7). The 1-minute load
average before the runs ranged from 52.4 to 59.18, i.e. the runner was
shared. Every run passed the microbenchmark's own numerical and duration gates.

| pair | status | max ratio | regressed rows |
|---|---|---:|---|
| archive_vs_run1 | PASS | 0.9974 | - |
| archive_vs_run2 | PASS | 1.2354 | - |
| archive_vs_run3 | PASS | 0.9944 | - |
| run1_vs_run2 | PASS | 1.2669 | - |
| run1_vs_run3 | PASS | 0.9988 | - |
| run2_vs_run3 | PASS | 1.0016 | - |
| run1_self | PASS | 1.0000 | - |

All 7 primary pairs are `PASS`, including the `run1_self`
A/A comparison (ratio exactly 1).

### Run-to-run noise (the honest finding)

Over all 210 ordered pairs of the 15 fresh runs the gate returned
{'PASS': 194, 'REGRESSION': 16}, i.e. **16/210 pairs
(7.6 %) were flagged**. Every flagged pair has one of
2 candidate runs as its slow side: {'noise10': 4, 'noise3': 12}.
The flagged routes are {'bf16_fp32_accum[19, 518, 257]/torch_bf16': 12, 'bf16_fp32_accum[27, 29, 257]/torch_bf16': 4, 'bf16_fp32_accum[64, 64, 64]/torch_bf16': 3, 'fp64[19, 19, 1024]/small_k': 12}.

Per-route ratio spread over the same pairs is in `noise_matrix.json`; the widest
upward excursion is `fp64[19, 19, 1024]/small_k` at ratio 1.422 (minimum
0.703). Routes whose median stays far below the
50000 ns floor never trip even when their ratio spread is wide.

4 baselines had two or more flagged candidates
({'noise1': ['noise10', 'noise3'], 'noise11': ['noise10', 'noise3'], 'noise7': ['noise10', 'noise3'], 'run3': ['noise10', 'noise3']}), so a policy that requires a second
independent candidate run before raising an alarm would still have fired here;
the per-run flag rate is the quantity to watch
(2/15 runs flagged at all).

Post-hoc operating characteristic of the same pairs (the shipped default is
unchanged at the predeclared 1.25):

| max_ratio | ordered pairs | flagged |
|---:|---:|---:|
| 1.25 | 210 | 16 |
| 1.35 | 210 | 12 |
| 1.50 | 210 | 0 |
| 2.00 | 210 | 0 |

### Gate response to a synthetic uniform slowdown

Scaling the real `run1` timings by a constant factor (a gate characterisation,
not a performance measurement) flips the verdict between x1.25
(`PASS`, max ratio 1.247) and
x1.30 (`REGRESSION`, max ratio 1.297),
i.e. at the predeclared threshold.

## 5. Limits and recommendations

* The predeclared threshold is **not** robust to run-to-run variation on a
  shared CPU runner: 16/210 ordered fresh pairs
  (7.6 %) were flagged, all traced to
  2 outlier runs. The gate is a tripwire, not a verdict.
* Recommended operating point, in order of preference: run it on an exclusive
  node; require the flag to reproduce on a second independent candidate run; or
  raise `max_ratio` above the measured spread of the target machine. The default
  was **not** retuned after seeing these numbers.
* The archived baseline was produced on a different machine of the same coarse
  machine class, so `archive_vs_*` comparisons carry a machine-to-machine
  component that `machine_class` alone cannot detect.
* No application-level or production speedup is claimed anywhere in this bundle.

## 6. Test evidence

`tests/test_theme_siteadapt_1229_1902_15_t08_regression_gate.py` covers the
threshold boundaries, the fail-closed paths, the battery, the Markdown rendering
and the command-line exit codes. See `pytest.txt`.
