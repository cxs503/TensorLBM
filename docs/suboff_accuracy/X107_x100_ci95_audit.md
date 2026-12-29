# X107 - independent audit of the X100 corrected CI95

**Disposition: request changes before using a sample-estimated effective-block count as a production gate.**

## Scope and method

The audit reimplements the registered Gaussian AR(1) block-mean experiment without importing X100. It reproduces all 15 X100 coverage cells, replays the four archived force histories through the frozen gate, and extends the design to `n=8/16/32/64`, `phi=-0.5/0/0.25/0.5/0.75/0.9`, and three independent seeds per cell. No flow-solver step, physical C_T, or remote job is used.

For each trial the audit computes the X100 corrected interval and two deployable selectors: `n_eff = n(1-rho_hat)/(1+rho_hat) >= 9` using the raw lag-1 estimate and using its bias-corrected estimate. Conditional coverage is measured on the selected trials; this is the relevant coverage if selection is part of reporting.

## Baseline reproduction

- X100 cells reproduced exactly: **15/15**; maximum absolute field difference **0**.
- Archived runs agreeing with X100: **4/4**; maximum absolute difference **0**.

| n | phi | true n_eff | X100 corrected | X107 corrected | raw-estimated gate coverage | bias-corrected gate coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.00 | 8.000 | 0.966500 | 0.966500 | 0.952763 | 0.955774 |
| 8 | 0.25 | 4.800 | 0.928250 | 0.928250 | 0.874011 | 0.870920 |
| 8 | 0.50 | 2.667 | 0.865500 | 0.865500 | 0.683495 | 0.667081 |
| 8 | 0.75 | 1.143 | 0.764000 | 0.764000 | 0.385852 | 0.380313 |
| 8 | 0.90 | 0.421 | 0.658000 | 0.658000 | 0.243408 | 0.235795 |
| 16 | 0.00 | 16.000 | 0.961250 | 0.961250 | 0.958210 | 0.956992 |
| 16 | 0.25 | 9.600 | 0.930750 | 0.930750 | 0.903798 | 0.886127 |
| 16 | 0.50 | 5.333 | 0.888250 | 0.888250 | 0.762776 | 0.716746 |
| 16 | 0.75 | 2.286 | 0.851500 | 0.851500 | 0.493103 | 0.435185 |
| 16 | 0.90 | 0.842 | 0.752000 | 0.752000 | 0.292994 | 0.266304 |
| 32 | 0.00 | 32.000 | 0.959000 | 0.959000 | 0.958979 | 0.958938 |
| 32 | 0.25 | 19.200 | 0.943500 | 0.943500 | 0.942900 | 0.941115 |
| 32 | 0.50 | 10.667 | 0.921250 | 0.921250 | 0.900411 | 0.879714 |
| 32 | 0.75 | 4.571 | 0.882500 | 0.882500 | 0.678469 | 0.612350 |
| 32 | 0.90 | 1.684 | 0.812000 | 0.812000 | 0.387534 | 0.302198 |

## Extended grid

Oracle cells with true `n_eff >= 9`: **13**; minimum unconditional corrected coverage **0.918500**.
Raw-estimated gate failures below 0.90: **1**; bias-corrected-estimated gate failures: **3**.
Maximum coverage deficit from raw-estimated selection: **0.032241**; from bias-corrected selection: **0.067921**.

| n | phi | true n_eff | unconditional corrected | raw-selected fraction | raw-selected coverage | BC-selected fraction | BC-selected coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | -0.50 | 24.000 | 0.994556 | 0.902694 | 0.994707 | 0.864972 | 0.994926 |
| 8 | 0.00 | 8.000 | 0.963917 | 0.604056 | 0.950704 | 0.518917 | 0.950377 |
| 8 | 0.25 | 4.800 | 0.925167 | 0.407833 | 0.865141 | 0.327722 | 0.862434 |
| 8 | 0.50 | 2.667 | 0.868917 | 0.255000 | 0.685948 | 0.196500 | 0.674724 |
| 8 | 0.75 | 1.143 | 0.777500 | 0.159417 | 0.433351 | 0.118889 | 0.428037 |
| 8 | 0.90 | 0.421 | 0.662278 | 0.120306 | 0.236666 | 0.088333 | 0.233962 |
| 16 | -0.50 | 48.000 | 0.996556 | 0.998250 | 0.996550 | 0.994444 | 0.996536 |
| 16 | 0.00 | 16.000 | 0.964000 | 0.919222 | 0.961108 | 0.842472 | 0.958225 |
| 16 | 0.25 | 9.600 | 0.929583 | 0.704639 | 0.903457 | 0.554806 | 0.886096 |
| 16 | 0.50 | 5.333 | 0.899444 | 0.387111 | 0.783510 | 0.255611 | 0.739078 |
| 16 | 0.75 | 2.286 | 0.838250 | 0.154861 | 0.496861 | 0.089611 | 0.440174 |
| 16 | 0.90 | 0.842 | 0.745694 | 0.083111 | 0.256016 | 0.046028 | 0.217864 |
| 32 | -0.50 | 96.000 | 0.997750 | 1.000000 | 0.997750 | 1.000000 | 0.997750 |
| 32 | 0.00 | 32.000 | 0.962750 | 0.999722 | 0.962740 | 0.998694 | 0.962701 |
| 32 | 0.25 | 19.200 | 0.936889 | 0.989111 | 0.936194 | 0.959500 | 0.934341 |
| 32 | 0.50 | 10.667 | 0.923667 | 0.800361 | 0.905494 | 0.627139 | 0.884351 |
| 32 | 0.75 | 4.571 | 0.887111 | 0.274278 | 0.703565 | 0.151278 | 0.631656 |
| 32 | 0.90 | 1.684 | 0.815917 | 0.088750 | 0.362754 | 0.042667 | 0.304688 |
| 64 | -0.50 | 192.000 | 0.998750 | 1.000000 | 0.998750 | 1.000000 | 0.998750 |
| 64 | 0.00 | 64.000 | 0.957972 | 1.000000 | 0.957972 | 1.000000 | 0.957972 |
| 64 | 0.25 | 38.400 | 0.941389 | 1.000000 | 0.941389 | 1.000000 | 0.941389 |
| 64 | 0.50 | 21.333 | 0.936333 | 0.999472 | 0.936300 | 0.994389 | 0.935974 |
| 64 | 0.75 | 9.143 | 0.918500 | 0.701889 | 0.886259 | 0.489667 | 0.850579 |
| 64 | 0.90 | 3.368 | 0.873694 | 0.156333 | 0.582267 | 0.073889 | 0.504887 |

## Severity-ranked findings

1. **High if deployed as a gate - oracle/deployment gap.** X100's `>=0.91` statement is reproduced only when cells are selected by the true generating `phi`. Selecting trials with an `n_eff` estimated from the same blocks preferentially keeps narrow intervals. The largest measured deficit is 0.067921 for the bias-corrected estimate and 0.032241 for the raw estimate.
2. **Medium - the published grid already contains the failure mode.** The baseline table above shows that even X100's own `n=16, phi=0.25` and `n=32, phi=0.5` cells lose nominal coverage when the recommended sample estimate is used as a selector.
3. **Non-blocking - the corrected interval itself is not refuted.** All extended oracle cells retain unconditional corrected coverage at or above 0.90. The defect is the unsupported deployment claim, not the AR(1) interval formula.

## Checks and limitations

- `--check` recomputes all 15 baseline cells, all 72 extended seed rows, the 24-cell aggregate, and all four archived replays.
- The evidence core and every seed row are SHA-256 bound; the test suite injects at least 12 evidence mutations and requires rejection.
- The process model remains Gaussian AR(1) at block level. Heavy tails, changepoints, nonstationary variance, and solver-specific force spectra are not covered.
- No physical C_T is reported; the 3% physical-accuracy question is not applicable to this statistical audit.

## Reproduction

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x107_x100_ci95_audit.py --check
PYTHONPATH=src pytest -q tools/suboff_accuracy/x107_test_x100_ci95_audit.py
```

Status: pending independent review.
