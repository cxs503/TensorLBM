# SME FP64 application benchmark deadline

## 1. Case and contract

The application lane in `benchmarks/sme_f64_gemm_benchmark.py` spawns one worker per slab and waits on a multiprocessing queue. Before this change, a stopped or hung worker left the driver in an unbounded wait; the cleanup path also used an unbounded `join()`. The contract added here is: a positive `max_wall_s` must return a structured timeout record, exit nonzero through the CLI, and leave no worker or escaped descendant alive. The default `0` keeps the historical no-deadline behavior.

## 2. Method

The driver now validates the deadline, bounds each queue wait, sends SIGTERM to the worker trees, escalates to SIGKILL after a 0.25 s grace period, and uses a Linux child subreaper when available. Cleanup records terminated and surviving PIDs. The success JSON schema is unchanged. Four real-process probes cover all-workers-hang, partial-report-then-hang, ignored SIGTERM, and an escaped descendant that also ignores SIGTERM. A legal L=4/P=1/40-step run compares the default and bounded paths after excluding timing and peak-RSS fields.

## 3. Results

Legacy reproduction: `still_running_after_1s=True`.

| probe | rc | internal elapsed (s) | reported | timed_out | survivors | descendant alive |
|---|---:|---:|---:|---|---:|---:|
| escape_descendant | 1 | 0.572671 | 0 | True | 0 | False |
| hang_all | 1 | 0.311442 | 0 | True | 0 | False |
| ignore_sigterm | 1 | 0.562343 | 0 | True | 0 | False |
| report_then_hang | 1 | 0.311561 | 1 | True | 0 | False |

Checks: `9/9`. Legal deterministic summary equal: `True`; both legal runs finite: `True`. Source SHA-256: `0a533785f5786968727906a9868361d141d8e8e109564ccd8322a82299aa7648`.

## 4. Evidence and reproduction

```bash
PYTHONPATH=src:tests python3 tools/theme-siteadapt-1230-0447-52_sme_benchmark_deadline.py --output docs/theme-siteadapt-1230-0447-52/results.json
PYTHONPATH=src:tests python3 tools/theme-siteadapt-1230-0447-52_sme_benchmark_deadline.py --check docs/theme-siteadapt-1230-0447-52/results.json
PYTHONPATH=src:tests python3 -m pytest tests/test_theme_siteadapt_1230_0447_52_sme_deadline.py -q
```

Raw probe records and the legal comparison are stored beside `results.json`. The before record is `before.json`.

## 5. Limitations

- No remote timing or physical SUBOFF case was run; this task measures driver liveness and evidence integrity only.
- External process startup time is dominated by imports and is not the deadline metric; the predeclared 3 s threshold applies to `run_app_once` internal elapsed time.
- The legal comparison checks the deterministic benchmark summary, not a dumped flow field.
- The executor is not the independent verifier; engineering acceptance remains pending.

## 6. Error judgment

There is no experimental or analytical physical reference in this task, so a `<3%` physical-error judgment is not applicable. The relevant implementation thresholds are: all four probes return in `<3 s` internally, all return code 1, all timeout records are present, and all survivor lists are empty. The observed values are listed above; no physical accuracy claim is made.
