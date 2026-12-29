# T12 thread-effect audit (independent instrumented re-measurement)

- overall verdict: **FAIL**
- machine class: `other`
- rounds: 4 (randomised complete block), repeats: 5, warmup: 2, seed: 20261230
- thread counts: 1, 2, 4, 8, 16, 24, 32, 64, 128 (source: published)
- allowed cores: 128, CPU quota: n/a
- 1-minute load during the arms: min 67.03 / median 80.07 / max 94.91
- published evidence: `docs/theme_siteadapt_t12_thread_scale_evidence.json` (sha256 `6d76a688afb3d2a3...`)

## Predeclared verdicts

| check | result | evidence |
|---|---|---|
| A1 effective threads | PASS | 36 arms, 0 violations, min peak margin 7 |
| A2 no CPU quota throttling | PASS | quota n/a, allowed 128, max threads 128 |
| A3 penalty reproduces | PASS | rounds with ratio > 1: gemm:19x19x4096 4/4, gemm:19x19x65536 4/4, step:grid=8 4/4, step:grid=32 4/4 |
| A4 recommendation stable | FAIL | modal share >= 0.667: gemm:19x19x4096 0.5, gemm:19x19x65536 0.5, step:grid=8 0.5, step:grid=32 0.75 |

## Per-workload reproducibility

| workload | published ratio | fresh min | fresh median | fresh max | CV | modal rec (share) | published rec |
|---|---:|---:|---:|---:|---:|---|---:|
| gemm:19x19x4096 | 12.34 | 5.257 | 10.39 | 11.5 | 0.259 | 2 (0.5) | 16 |
| gemm:19x19x65536 | 6.794 | 5.54 | 5.674 | 22.8 | 0.749 | 16 (0.5) | 64 |
| step:grid=8 | 1.148 | 1.029 | 1.142 | 1.181 | 0.0524 | 16 (0.5) | 1 |
| step:grid=32 | 3.687 | 3.286 | 3.745 | 5.717 | 0.238 | 8 (0.75) | 16 |

## Recommendation stability and noise floor

| workload | fresh rec per round | published rec | published-rec cost (min/median/max) | runner-up margin (median) | within-arm spread (median/max) | argmin noise-dominated |
|---|---|---|---|---:|---:|---|
| gemm:19x19x4096 | 32, 2, 4, 2 | 16 | 1.16/1.79/2.5 | 1.1 | 1.57/2.85 | yes |
| gemm:19x19x65536 | 24, 16, 16, 24 | 64 | 1.48/2.9/3.24 | 1.33 | 3.01/8.22 | yes |
| step:grid=8 | 16, 4, 1, 16 | 1 | 1/1.07/1.2 | 1.01 | 1.17/1.26 | yes |
| step:grid=32 | 16, 8, 8, 8 | 16 | 1/1.19/1.46 | 1.19 | 1.55/2.62 | yes |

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
| gemm:19x19x4096 | 1.1 | 1.13 | 1.59 | 2 | 1.79 | 2.72 | 2.18 | 4.07 | 10.4 |
| gemm:19x19x65536 | 6.5 | 4.3 | 3 | 2.63 | 1.08 | 1.35 | 1.71 | 2.9 | 5.67 |
| step:grid=8 | 1.07 | 1.1 | 1.02 | 1.07 | 1.01 | 1.08 | 1.06 | 1.08 | 1.14 |
| step:grid=32 | 2.35 | 1.99 | 1.66 | 1 | 1.19 | 1.37 | 1.26 | 2.11 | 3.74 |

- probe effective parallelism at 128 threads: 51.5 (saturated: yes)

## Arm instrumentation

| round | threads | torch threads | OS thread peak | probe median ms | probe parallelism | load |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 8 | 16.47 | 1.06 | 70.2 |
| 0 | 2 | 2 | 9 | 38.66 | 1.62 | 73.6 |
| 0 | 4 | 4 | 11 | 4.749 | 4.11 | 70.2 |
| 0 | 8 | 8 | 15 | 10.51 | 6.06 | 73.2 |
| 0 | 16 | 16 | 23 | 6.185 | 13.1 | 67 |
| 0 | 24 | 24 | 31 | 6.042 | 15.8 | 74.5 |
| 0 | 32 | 32 | 39 | 3.354 | 23.7 | 73.7 |
| 0 | 64 | 64 | 71 | 3.253 | 45.6 | 73.6 |
| 0 | 128 | 128 | 135 | 4.505 | 47.9 | 75.9 |
| 1 | 1 | 1 | 8 | 14.12 | 1.08 | 78.1 |
| 1 | 2 | 2 | 9 | 6.567 | 2.25 | 80.2 |
| 1 | 4 | 4 | 11 | 17.19 | 2.66 | 80.2 |
| 1 | 8 | 8 | 15 | 8.861 | 4.74 | 78.6 |
| 1 | 16 | 16 | 23 | 7.859 | 9.57 | 79.9 |
| 1 | 24 | 24 | 31 | 5.855 | 15.4 | 77.5 |
| 1 | 32 | 32 | 39 | 5.298 | 25.2 | 79.9 |
| 1 | 64 | 64 | 71 | 4.141 | 41.9 | 78.3 |
| 1 | 128 | 128 | 135 | 3.413 | 47.4 | 78.4 |
| 2 | 1 | 1 | 8 | 15.13 | 1.05 | 80.9 |
| 2 | 2 | 2 | 9 | 38.85 | 1.49 | 84.2 |
| 2 | 4 | 4 | 11 | 17.32 | 2.6 | 81.5 |
| 2 | 8 | 8 | 15 | 7.793 | 7.56 | 80.3 |
| 2 | 16 | 16 | 23 | 5.559 | 12.4 | 82.9 |
| 2 | 24 | 24 | 31 | 5.928 | 17.4 | 83.4 |
| 2 | 32 | 32 | 39 | 5.939 | 22.7 | 78.6 |
| 2 | 64 | 64 | 71 | 3.741 | 48.1 | 80.9 |
| 2 | 128 | 128 | 135 | 4.152 | 62 | 78.6 |
| 3 | 1 | 1 | 8 | 15.56 | 1.05 | 92 |
| 3 | 2 | 2 | 9 | 6.972 | 2.2 | 89.1 |
| 3 | 4 | 4 | 11 | 17.32 | 3.04 | 90.8 |
| 3 | 8 | 8 | 15 | 14.31 | 4.74 | 92 |
| 3 | 16 | 16 | 23 | 6.152 | 10 | 89.1 |
| 3 | 24 | 24 | 31 | 5.969 | 18.4 | 91.8 |
| 3 | 32 | 32 | 39 | 3.725 | 25.2 | 90.8 |
| 3 | 64 | 64 | 71 | 3.922 | 46.4 | 93.7 |
| 3 | 128 | 128 | 135 | 5.109 | 55.1 | 94.9 |

## Findings

- **A6-published-missing-instrumentation** (moderate): published evidence omits 5 of 5 instrumentation fields (effective threads, affinity size, CPU quota, load)
- **A6-published-internal-consistency** (informational): published medians, recommendation and penalty ratio recompute from the published raw samples
- **A6-guide-headline-range** (moderate): guide headline range 3.7x-12.3x covers 3 of 4 published workloads
  - range 3.7x-12.3x, uncovered workloads: step:grid=8
- **A5-reproduction-band** (informational): fresh median penalty ratio over the published penalty ratio, against the predeclared reproduction band
  - gemm:19x19x4096: fresh/published 0.842 (inside band: yes)
  - gemm:19x19x65536: fresh/published 0.835 (inside band: yes)
  - step:grid=8: fresh/published 0.994 (inside band: yes)
  - step:grid=32: fresh/published 1.02 (inside band: yes)
- **A6-published-argmin-noise** (material): the published argmin sits inside its own measurement noise for 2 of 4 workloads (within-arm sample spread >= best-versus-runner-up margin)
- **posthoc-probe-parallelism** (moderate): the parallel probe reached an effective parallelism of 51.5 at 128 threads, so the arms did not have 128 cores of effective CPU; the full-core penalty therefore mixes intra-process thread contention with contention from other work on the runner

## Interpretation limits

- the re-measurement runs on the runner that produced this report; the published table was produced on its own runner and the absolute medians are not expected to match
- the penalty ratio is a ratio of medians of a small sample; the CV column reports round-to-round spread, not a formal significance test
- A3 can only fail when the largest tested thread count is also the fastest arm (or ties with it), because the ratio is defined against the best arm
- every timed sample additionally reads the process CPU clock twice, which adds a sub-microsecond overhead the published benchmark does not pay
- the OS thread peak includes the sampler thread itself and is measured during the parallel probe, not during the workloads
- arms are subprocesses, so the thread pool is created inside each arm; the probe is measured before the workloads and the OS thread peak is sampled during the probe only
- the largest tested thread count is 128; the published table uses 128
