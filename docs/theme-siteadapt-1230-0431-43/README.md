# DONE — implementation complete, pending independent verification — benchmark escape cleanup reaps 4/4 descendants

## 1. Case and contract

The single-node SUBOFF benchmark driver bounds each solver repeat with `--max-wall`. The preceding implementation killed the direct solver process group, but a worker that starts a new session leaves that group. Such a worker can survive the benchmark return, keep CPU or memory allocated, and hold the output pipes open.

Two predeclared failure modes were tested:

- three timeout probes: detached pipe holder, double-fork pipe holder, and detached pipe closer;
- one normal-exit probe: the direct solver exits successfully while a detached descendant remains.

The contract is that an enabled deadline must not leave a new descendant behind, must preserve the timeout record (`returncode=124`, `timed_out=true`), must remain below 2 s wall time, and must not change the legal `L=4`, one-step numerical result.

## 2. Method

1. Reproduce the historical behaviour before changing the driver.
2. Temporarily enable Linux child-subreaper semantics while a bounded solver subprocess runs.
3. Keep the existing process-group termination path.
4. Enumerate direct children through the generic process filesystem, kill newly adopted escapees, and reap them with a bounded loop.
5. Run the same cleanup after normal direct-child completion, covering the false-success residual case.
6. Restore the previous subreaper setting on every exit path.
7. Validate raw evidence, source hashes, design fields, computed checks, and summary counts with a fail-closed checker.

The unbounded historical path (`--max-wall` omitted) is unchanged.

## 3. Results

Historical reproduction:

| Probe | Escaped descendants | Total |
|---|---:|---:|
| Timeout variants | 3 | 3 |
| Normal-exit variant | 1 | 1 |

Fixed timeout behaviour:

| Variant | Elapsed (s) | Return code | Timed out | Descendant alive after return |
|---|---:|---:|---|---|
| detached_hold | 0.124778 | 124 | true | false |
| doublefork_hold | 0.124488 | 124 | true | false |
| detached_close | 0.124225 | 124 | true | false |

Fixed normal-exit behaviour: elapsed `0.058466` s, return code `0`, timed out `false`, descendant alive `false`.

The legal micro comparison reports stable SRES equality `true`, force-history equality `true`, finite result `true`, and `2` force rows. The evidence checker reports `11/11` checks. Pytest reports `48` passed, `0` failed, `0` errors, and `0` skipped.

Raw evidence is in `baseline.json`, `normal_exit_baseline.json`, `results.json`, and `pytest.json`.

## 4. Figure

No physical field plot is supplied. This is a process-lifecycle and resource-cleanup defect with no geometry, field quantity, or physical reference curve. The relevant evidence is the executable probe table and JSON records; a contour plot would not test the contract.

## 5. Notes and limitations

- Escaped-descendant adoption relies on Linux child-subreaper support and the generic process filesystem. On an unsupported platform, the driver retains the previous process-group cleanup behaviour.
- The new cleanup is active only when `--max-wall` is enabled; the historical unbounded path is intentionally unchanged.
- The probe covers descendants of the benchmarked solver, not unrelated processes started concurrently by another thread. The benchmark driver is single-threaded.
- No remote compute job was submitted.
- This software result does not replace independent engineering verification or any required professional review.

## 6. Error judgment

No physical accuracy threshold applies. The applicable decision rules are binary: zero surviving descendants, elapsed time below 2 s, unchanged timeout metadata, unchanged legal micro numerics, and all tests passing. The recorded result satisfies those rules in this container; independent review remains pending.

## 7. Commands

```text
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 tools/theme-siteadapt-1230-0431-43_escape_cleanup.py --output docs/theme-siteadapt-1230-0431-43/results.json
# exit 0; 11/11 checks

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme_siteadapt_1230_0431_43_escape_cleanup.py
# 26 passed

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q tests/test_theme_siteadapt_1230_0345_30_benchmark_deadline.py tests/test_suboff_fast_cpu_node_smoke.py
# 22 passed
```

## 8. Deduplication and resources

Checked the theme claim ledger, recent relevant commits, existing deadline tests, and open pull-request titles. Existing work covers direct hangs, same-process-group descendants, invalid deadline values, and legal micro numerical equivalence. This change adds the missing new-session escape and normal-exit residual cases.

Wall-clock effort was under two hours. Tool calls were limited to local inspection, micro probes, and pytest. Remote job accounting: none.
