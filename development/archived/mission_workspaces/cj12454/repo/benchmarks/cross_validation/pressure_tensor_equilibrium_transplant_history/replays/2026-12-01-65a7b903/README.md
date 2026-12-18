# CPU replay — 2026-12-01, main 65a7b903325c

**The historical raw output is still missing. These are new measured results, not a recovered original.**

The unchanged full driver exited 1: the original preregistration has no `laplace_rel_error_max` key, although the expanded driver reads it in reporting. The [original failure](full-driver-failure.log) is retained; no threshold was invented. The unchanged 12 targeted solver tests passed on x86_64 CPU (the native CI suite is not covered).

The [frozen-stage collector](frozen-collector.py.txt) invokes the original functions with their original driver parameters and original G1/G2/G3 thresholds. The [fresh result](frozen-result.json) passes only that preregistered scope: worst resolved flat tension error 6.0895%, worst frozen droplet tension error 6.7674%; the 3% target fails and the under-resolved xi=1 error is -19.556%. All 13 measured surface tensions match the retained independent historical audit extract within 5.55e-17 absolute error; this does not recover the original full raw result. No coupled-arm verdict is inferred here.

The unchanged [standalone coupled arm](../../../../../development/verification/pressure_tensor_equilibrium_transplant/historical_campaign/run_coupled_arm.py) has its own documented 15% criterion and 2000-step matrix. Its [measured result](coupled_laplace.json) and [table](benchmark_table.csv) yield **FAIL**: non-finite at R=10, 12, 24; only R=16 completed (pressure -2.044%, tension -6.529%). That is 1/4 radii, 2/5 table rows; the other three cannot be excluded from the verdict. Two sensitivity runs also become non-finite.

Reproduce with compatible torch CPU, numpy and sympy (see [environment](environment.json)) in a disposable checkout of 65a7b903325c2f4b84f94f59ea2acb66a3b354aa. Use `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=src`. The original driver and standalone coupled arm emit to ignored `artifacts/`; run them separately to avoid overwriting unrelated outputs. Copy the collector to a temporary .py file, then pass the existing driver path and a fresh output JSON path. Retained logs and original tracked inputs are fingerprinted in the [ledger](../../../../../docs/architecture/migrations/retained-roots-real-replay-2026-12-01.json).

No numerical source, original protocol, historical evidence or published report URL was changed. Overall current scientific acceptance remains incomplete/failed, not passed. XVAL root remains pending raw-artifact recovery and compatibility.

The exact original CSV and pytest log bytes are preserved as gzip files. Their readable copies only normalize line endings or trailing whitespace, as recorded in the ledger.
