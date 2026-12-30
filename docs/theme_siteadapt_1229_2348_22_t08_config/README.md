# T08 GEMM microbenchmark fail-fast configuration contract

## Problem and acceptance contract

The T08 CPU GEMM microbenchmark is a CI entry point. Its public configuration must be
validated before process-wide side effects: invalid `threads`, `repeats`, `warmup`,
`seed`, `max_duration_s`, or `git_sha` must raise `ValueError` without changing the
four thread environment variables, calling `torch.set_num_threads`, or entering the
benchmark. Valid configurations must preserve the existing execution path.

The predeclared probe contains 38 invalid configurations and
6 valid controls.

## Reproduction before the fix

The probe was run against the unmodified benchmark and archived in `before.json`.
It exited 1 because 28/38 invalid cases violated the
fail-fast contract. Representative failures were:

- boolean and floating thread counts changed all four thread environment variables
  before failing;
- `NaN` and infinite duration budgets entered the benchmark path;
- invalid Git SHA values entered the benchmark path;
- several string/null inputs raised `TypeError` instead of the required `ValueError`.

All 6/6 valid controls entered the benchmark, establishing
that the probe did not reject the legitimate path.

## Implementation

A shared `_validate_benchmark_config()` helper now performs exact-type, range,
finite-number, and Git SHA validation. `run_benchmark()` calls it before mutating
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, or
`TENSORLBM_SMALL_K_THREADS`, and before calling `torch.set_num_threads()` or
`_kernel_status()`. The report validator reuses the same helper so archived evidence
and live execution enforce one contract.

The CLI validates the same fields and reports input errors through `argparse`
(exit code 2) before creating an output file. An explicitly empty `--git-sha` is
rejected rather than silently replaced by the current commit.

## Results after the fix

`after.json` records:

- invalid configurations rejected before side effects: **38/38**;
- invalid contract failures: **0**;
- valid controls preserved: **6/6**;
- newly fail-closed cases versus the baseline: **28**.

A fresh CLI run at commit `6fc8749c442783ab8e222285b20a021800275a1d` is archived in
`micro_after.json`: 18 rows, 12 available
routes, duration 0.049368981 s, FP64 maximum relative error
5.4486570600446575e-17, and BF16 maximum relative error
0.002769489074125886. Both numerical and duration gates passed.

The combined regression run in `test_results.json` reports
**157/157 passed**, 0 failures, 0 errors, and
0 skipped. It covers the new contract tests, the original T08 micro
tests, the independent T08 evidence audit, and the cross-run regression gate.

## Reproduction commands

```bash
python3 tools/theme_siteadapt_1229_2348_22_t08_config_probe.py --check \
  --out docs/theme_siteadapt_1229_2348_22_t08_config/after.json
# exit code: 0

PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_2348_22_t08_config.py \
  tests/test_theme_siteadapt_t08_micro.py \
  tests/test_theme_siteadapt_1229_1733_34_t08_audit.py \
  tests/test_theme_siteadapt_1229_1902_15_t08_regression_gate.py
# exit code: 0; 157 passed
```

## Error judgment and limitations

This change makes no physical or numerical accuracy claim and introduces no new
solver kernel. Therefore a `<3%` physical-error judgment is not applicable; the
relevant criterion is the boolean fail-fast contract, which passes
38/38 invalid and 6/6 valid cases.
No remote computation or performance regression claim is made. Independent review
is pending.
