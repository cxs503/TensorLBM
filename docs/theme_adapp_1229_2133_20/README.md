# DONE — Differentiable-step microbenchmark: 6 arms, 93 tests, 0.744 s

## 1. Case introduction

This task adds a CI-friendly performance and correctness signal for the
differentiable D3Q19 step. The physical/numerical setting is a periodic or
soft-solid FP64 lattice with `19 x 12 x 12 x 12` populations, `tau = 0.9`, and a
seeded random state. The compared implementations are the eager autograd step,
the GEMM split form, and the GEMM packed form. The soft arm uses the same fluid
weight field for eager and GEMM, so geometry evaluation is not a confounder.

The decision supported is whether a small, repeatable forward/backward benchmark
can gate future AD performance changes while retaining numerical evidence. It is
not a production resistance prediction or a large-grid scaling study.

## 2. Method

The benchmark runs six arms in one process: eager/GEMM split/GEMM packed crossed
with periodic/soft geometry. Each arm has one warmup and five measured repeats.
Leaf creation and input cloning are outside the timed region. Forward timing
includes the step, autograd graph construction, and the scalar objective;
backward timing starts after the graph exists. Raw samples, minima, medians,
maxima, MLUPS, backward/forward ratios, and same-job eager ratios are written to
JSON.

Every GEMM arm is checked against its eager forward and a central
finite-difference directional derivative in `tau` plus, for soft geometry, a
seeded weight direction. A 1% `tau` perturbation is the negative control. An
optional baseline compares all 18 workload/phase medians and fails above `1.35x`.
The predeclared plan is in `plan.md`.

## 3. Calculation results

The table below is generated directly from `results.json` by the benchmark CLI.

# tensorlbm.adapp.t13.ad_step_micro.v1

- duration_s: 0.744124
- duration_within_budget: True
- all_correctness_passed: True
- max_forward_relative_error: 4.872e-16
- max_directional_fd_relative_error: 1.496e-08
- min_negative_control_relative_difference: 8.327e-03
- peak_rss_mb: 1072.078125

| workload | forward ms | backward ms | total ms | total MLUPS | backward/forward | total latency vs eager |
|---|---:|---:|---:|---:|---:|---:|
| eager_periodic | 6.266 | 13.174 | 19.358 | 0.089 | 2.102 | 1.000 |
| eager_soft | 7.561 | 15.492 | 23.320 | 0.074 | 2.049 | 1.000 |
| gemm_split_periodic | 5.084 | 5.693 | 10.681 | 0.162 | 1.120 | 0.552 |
| gemm_split_soft | 6.801 | 8.083 | 14.747 | 0.117 | 1.188 | 0.632 |
| gemm_packed_periodic | 4.759 | 5.573 | 10.253 | 0.169 | 1.171 | 0.530 |
| gemm_packed_soft | 6.353 | 7.829 | 14.092 | 0.123 | 1.232 | 0.604 |

## Baseline regression

- compatible: True
- max_allowed_ratio: 1.35
- passed: True
- worst row: eager_soft/forward = 1.038117

Key measured values:

- End-to-end duration: **0.744124 s** (gate `<= 10 s`).
- Maximum GEMM/eager forward relative error: **4.872e-16** (gate `<= 1e-12`).
- Maximum directional AD/FD relative error: **1.496e-08** (gate `<= 1e-6`).
- Minimum negative-control field difference: **8.327e-03** (gate `> 1e-12`).
- GEMM total latency ratio versus matching eager: **0.530–0.632**.
- Worst compatible-baseline ratio: **1.038117** at `eager_soft/forward` (gate `<= 1.35`).
- Whole-process peak RSS: **1072.078 MB**; this includes the runtime and is not incremental tensor memory.

The combined regression run reports **93 passed, 0 failed, 0 skipped**; see
`pytest.txt`. The new test file contributes 52 passes, including 33 predeclared
evidence mutations.

## 4. Figures

No field cloud or physical comparison curve is included. This is a scalar
API/performance-contract task: the relevant evidence is the timing table, raw
samples, correctness errors, and regression gate. A flow-field figure would not
test those claims.

## 5. Notes, limitations, and adversarial review

- Absolute latency is machine-dependent. The portable signals are the same-job
  eager ratio and a compatible-baseline comparison.
- The microbenchmark does not establish production throughput, memory savings,
  or large-grid scaling.
- Peak RSS is a process high-water mark; it must not be read as per-step tensor
  memory.
- Self-review found and fixed one medium-severity issue during implementation:
  a failed baseline gate could previously trigger validation instead of emitting
  a valid failed report. The summary gate now includes regression status, and a
  CLI regression test covers the nonzero exit path.
- No known blocking correctness defect remains in the self-review. The author is
  not an independent reviewer; disposition is **pending independent review**.
- Checks not run: the full repository suite, accelerator execution, remote jobs,
  production-size grids, and third-party reproduction.

## 6. Error judgment

| quantity | reference | measured | gate | explicitly `<3%`? |
|---|---|---:|---:|---|
| GEMM forward field | eager step | 4.872e-16 relative | `<= 1e-12` | yes |
| directional derivative | central FD | 1.496e-08 relative | `<= 1e-6` | yes |
| baseline latency | compatible prior run | worst ratio 1.038117 | `<= 1.35` | not applicable: performance ratio, not physical error |

There is no experimental or analytical physical reference for this microbenchmark,
so a physical `<3%` error claim is not made.

## Reproduction

```sh
SHA=$(git rev-parse HEAD)
python3 benchmarks/theme_adapp_1229_2133_20_ad_step_micro.py \
  --out docs/theme_adapp_1229_2133_20/baseline.json \
  --markdown-out docs/theme_adapp_1229_2133_20/baseline.table.md \
  --git-sha "$SHA"
python3 benchmarks/theme_adapp_1229_2133_20_ad_step_micro.py \
  --out docs/theme_adapp_1229_2133_20/results.json \
  --markdown-out docs/theme_adapp_1229_2133_20/results.table.md \
  --baseline docs/theme_adapp_1229_2133_20/baseline.json \
  --git-sha "$SHA"
PYTHONPATH=src pytest -q \
  tests/test_theme_adapp_1229_2133_20_ad_step_micro.py \
  tests/test_differentiable_step_equivalence.py tests/test_gemm_step.py
```

## Resource account

No remote computation was requested. The default benchmark is a small CPU-only
microbenchmark; the measured run took 0.744124 s. The combined test
run took 23.52 s. Tool-call and wall-clock accounting is recorded in
`resource.json`.

## Completion

Implementation and local verification are complete. Independent review remains
pending.
