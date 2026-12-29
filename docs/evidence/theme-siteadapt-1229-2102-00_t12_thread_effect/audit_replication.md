# T12 thread-effect audit (independent instrumented re-measurement)

- overall verdict: **FAIL**
- machine class: `other`
- rounds: 4 (randomised complete block), repeats: 5, warmup: 2, seed: 20261231
- thread counts: 1, 2, 4, 8, 16, 24, 32, 64, 128 (source: published)
- allowed cores: 128, CPU quota: n/a
- 1-minute load during the arms: min 112.4 / median 123.2 / max 136.9
- published evidence: `docs/theme_siteadapt_t12_thread_scale_evidence.json` (sha256 `6d76a688afb3d2a3...`)

## Predeclared verdicts

| check | result | evidence |
|---|---|---|
| A1 effective threads | PASS | 36 arms, 0 violations, min peak margin 7 |
| A2 no CPU quota throttling | PASS | quota n/a, allowed 128, max threads 128 |
| A3 penalty reproduces | PASS | rounds with ratio > 1: gemm:19x19x4096 4/4, gemm:19x19x65536 4/4, step:grid=8 4/4, step:grid=32 4/4 |
| A4 recommendation stable | FAIL | modal share >= 0.667: gemm:19x19x4096 0.25, gemm:19x19x65536 0.5, step:grid=8 0.5, step:grid=32 0.5 |

## Per-workload reproducibility

| workload | published ratio | fresh min | fresh median | fresh max | CV | modal rec (share) | published rec |
|---|---:|---:|---:|---:|---:|---|---:|
| gemm:19x19x4096 | 12.34 | 7.682 | 10.16 | 12 | 0.193 | 1 (0.25) | 16 |
| gemm:19x19x65536 | 6.794 | 5.347 | 8.968 | 11 | 0.238 | 16 (0.5) | 64 |
| step:grid=8 | 1.148 | 1.022 | 1.204 | 1.544 | 0.155 | 16 (0.5) | 1 |
| step:grid=32 | 3.687 | 2.637 | 3.301 | 4.659 | 0.244 | 8 (0.5) | 16 |

## Recommendation stability and noise floor

| workload | fresh rec per round | published rec | published-rec cost (min/median/max) | runner-up margin (median) | within-arm spread (median/max) | argmin noise-dominated |
|---|---|---|---|---:|---:|---|
| gemm:19x19x4096 | 2, 1, 4, 16 | 16 | 1/1.93/5.14 | 1.31 | 2.08/4.91 | yes |
| gemm:19x19x65536 | 24, 16, 16, 24 | 64 | 2.35/7.35/9 | 1.18 | 1.87/7.3 | yes |
| step:grid=8 | 32, 1, 16, 16 | 1 | 1/1.06/1.42 | 1.05 | 1.25/3.06 | yes |
| step:grid=32 | 8, 32, 8, 32 | 16 | 1.01/1.05/1.33 | 1.05 | 1.9/2.47 | yes |

Published evidence, recomputed from its own samples:

| workload | published best | published runner-up | margin | within-arm sample spread (median/max) | argmin noise-dominated |
|---|---:|---:|---:|---:|---|
| gemm:19x19x4096 | 16 | 8 | 1.09 | 1.13/8.91 | yes |
| gemm:19x19x65536 | 64 | 16 | 1.66 | 1.75/7.52 | yes |
| step:grid=8 | 1 | 16 | 1.02 | 1.01/1.1 | no |
| step:grid=32 | 16 | 32 | 1.37 | 1.16/1.86 | no |

## Penalty curve (median over rounds, relative to the best arm)

| workload | 1 | 2 | 4 | 8 | 16 | 24 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| gemm:19x19x4096 | 1.31 | 1.24 | 1.59 | 2.51 | 1.93 | 3.68 | 4.24 | 7.66 | 10.2 |
| gemm:19x19x65536 | 6.94 | 4.93 | 2.87 | 2.63 | 1.09 | 1.02 | 2.64 | 7.35 | 8.97 |
| step:grid=8 | 1.06 | 1.2 | 1.25 | 1.16 | 1.11 | 1.16 | 1.14 | 1.19 | 1.2 |
| step:grid=32 | 2.02 | 1.69 | 2.27 | 1.04 | 1.05 | 1.44 | 1.4 | 2.36 | 3.3 |

- probe effective parallelism at 128 threads: 51.4 (saturated: yes)

## Arm instrumentation

| round | threads | torch threads | OS thread peak | probe median ms | probe parallelism | load |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 8 | 14.39 | 1.12 | 114 |
| 0 | 2 | 2 | 9 | 9.8 | 1.97 | 115 |
| 0 | 4 | 4 | 11 | 19.04 | 2.54 | 113 |
| 0 | 8 | 8 | 15 | 10.82 | 7.21 | 117 |
| 0 | 16 | 16 | 23 | 8.226 | 12.7 | 117 |
| 0 | 24 | 24 | 31 | 4.765 | 19 | 115 |
| 0 | 32 | 32 | 39 | 4.263 | 25.3 | 115 |
| 0 | 64 | 64 | 71 | 4.736 | 37.5 | 113 |
| 0 | 128 | 128 | 135 | 5.631 | 46 | 117 |
| 1 | 1 | 1 | 8 | 80.3 | 1.14 | 131 |
| 1 | 2 | 2 | 9 | 30.54 | 2.06 | 131 |
| 1 | 4 | 4 | 11 | 15.03 | 4.16 | 116 |
| 1 | 8 | 8 | 15 | 11.32 | 7.31 | 131 |
| 1 | 16 | 16 | 23 | 7.051 | 13 | 128 |
| 1 | 24 | 24 | 31 | 6.347 | 19.4 | 120 |
| 1 | 32 | 32 | 39 | 5.327 | 21.1 | 131 |
| 1 | 64 | 64 | 71 | 5.144 | 35.2 | 119 |
| 1 | 128 | 128 | 135 | 4.46 | 53.4 | 130 |
| 2 | 1 | 1 | 8 | 66.89 | 1.08 | 129 |
| 2 | 2 | 2 | 9 | 36.11 | 2.04 | 126 |
| 2 | 4 | 4 | 11 | 22.39 | 2.93 | 132 |
| 2 | 8 | 8 | 15 | 12.25 | 6.79 | 137 |
| 2 | 16 | 16 | 23 | 7.369 | 12.8 | 135 |
| 2 | 24 | 24 | 31 | 7.398 | 18.2 | 130 |
| 2 | 32 | 32 | 39 | 5.367 | 22.2 | 137 |
| 2 | 64 | 64 | 71 | 5.229 | 34.7 | 127 |
| 2 | 128 | 128 | 135 | 4.531 | 49.4 | 133 |
| 3 | 1 | 1 | 8 | 55.57 | 1.07 | 118 |
| 3 | 2 | 2 | 9 | 26.93 | 1.34 | 112 |
| 3 | 4 | 4 | 11 | 15 | 4.05 | 131 |
| 3 | 8 | 8 | 15 | 15.65 | 6.59 | 129 |
| 3 | 16 | 16 | 23 | 4.981 | 8.9 | 118 |
| 3 | 24 | 24 | 31 | 5.12 | 17.6 | 127 |
| 3 | 32 | 32 | 39 | 4.492 | 22.8 | 118 |
| 3 | 64 | 64 | 71 | 3.229 | 35.5 | 115 |
| 3 | 128 | 128 | 135 | 4.394 | 55.4 | 120 |

## Findings

- **A6-published-missing-instrumentation** (moderate): published evidence omits 5 of 5 instrumentation fields (effective threads, affinity size, CPU quota, load)
- **A6-published-internal-consistency** (informational): published medians, recommendation and penalty ratio recompute from the published raw samples
- **A6-guide-headline-range** (moderate): guide headline range 3.7x-12.3x covers 3 of 4 published workloads
  - range 3.7x-12.3x, uncovered workloads: step:grid=8
- **A5-reproduction-band** (informational): fresh median penalty ratio over the published penalty ratio, against the predeclared reproduction band
  - gemm:19x19x4096: fresh/published 0.823 (inside band: yes)
  - gemm:19x19x65536: fresh/published 1.32 (inside band: yes)
  - step:grid=8: fresh/published 1.05 (inside band: yes)
  - step:grid=32: fresh/published 0.895 (inside band: yes)
- **A6-published-argmin-noise** (material): the published argmin sits inside its own measurement noise for 2 of 4 workloads (within-arm sample spread >= best-versus-runner-up margin)
- **posthoc-probe-parallelism** (moderate): the parallel probe reached an effective parallelism of 51.4 at 128 threads, so the arms did not have 128 cores of effective CPU; the full-core penalty therefore mixes intra-process thread contention with contention from other work on the runner

## Interpretation limits

- the re-measurement runs on the runner that produced this report; the published table was produced on its own runner and the absolute medians are not expected to match
- the penalty ratio is a ratio of medians of a small sample; the CV column reports round-to-round spread, not a formal significance test
- A3 can only fail when the largest tested thread count is also the fastest arm (or ties with it), because the ratio is defined against the best arm
- every timed sample additionally reads the process CPU clock twice, which adds a sub-microsecond overhead the published benchmark does not pay
- the OS thread peak includes the sampler thread itself and is measured during the parallel probe, not during the workloads
- arms are subprocesses, so the thread pool is created inside each arm; the probe is measured before the workloads and the OS thread peak is sampled during the probe only
- the largest tested thread count is 128; the published table uses 128
