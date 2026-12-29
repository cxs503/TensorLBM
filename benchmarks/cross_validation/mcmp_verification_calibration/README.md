# Two-component MCMP verification and calibration

The [historical report](../../../docs/MCMP_VERIFY_BENCH.md) retains its published
URL. Its original numerical JSON, OSS consumption manifest and figures are
unavailable from the tracked delivery. The [current CPU replay](replays/2026-12-29-15fd447b/)
has a separate [receipt](replays/2026-12-29-15fd447b/receipt.json).

Run the maintained full protocol from the repository root.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/mcmp_verify_bench.py --jobs 4 --out runs/mcmp_verify_bench
```

Use the new result for the current acceptance-numbers and two-dimensional
Laplace-factor tests. The historical report-rendering and OSS provenance checks
still require the original inputs. The replay retains its own convergence
diagnostics and case-level limits.
