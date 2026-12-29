# Predeclared experiment plan — differentiable-step microbenchmark

## Decision and alternatives

The decision is whether the GEMM differentiable step is suitable for a CI-friendly
performance regression signal without sacrificing gradient evidence. The alternatives
are the eager autograd step and the GEMM split/packed collision forms. The benchmark
does not choose a production configuration; it provides a reproducible measurement
and regression gate.

## Hypothesis and outcomes

For identical FP64 inputs, the GEMM forms preserve the eager forward field and the
first-order directional derivative while reducing forward/backward latency on the
small fixed workload. The primary outcomes are median forward, backward, and total
latency; total MLUPS; backward/forward ratio; and same-job latency ratio against the
matching eager arm.

## Workload and control

- Grid: `12^3` cells, D3Q19 populations, FP64, one thread.
- State: seeded random populations near `0.1`; `tau = 0.9`.
- Geometry: periodic and soft-solid weight fields.
- Implementations: eager, GEMM split, GEMM packed.
- Repetitions: one warmup and five measured repeats per arm.
- Control: the matching eager arm runs in the same process and job.

## Predeclared gates

- GEMM forward versus eager: maximum relative error `<= 1e-12`.
- Directional AD versus central finite difference: relative error `<= 1e-6`.
- Negative control: a 1% `tau` perturbation must change the field by `> 1e-12`.
- Default end-to-end duration: `<= 10 s`.
- Optional baseline regression: every workload/phase median must be `<= 1.35x`
  the compatible baseline.
- Evidence contract: at least 20 predeclared report mutations must be rejected.

## Variables and confounders

The implementation, collision form, and geometry are the controlled factors.
Seed, grid, dtype, thread count, warmup, repeats, objective, and input tensors are
held fixed. Process peak RSS is reported as a whole-process high-water mark, not as
incremental tensor memory. Timing includes Python dispatch and autograd graph
construction; input cloning and leaf creation are outside the timed region.

## Analysis

Raw per-repeat samples are retained. The report stores minimum, median, and maximum
for each phase and recomputes every derived metric from those samples. Baseline
comparison uses medians and requires matching configuration, runtime version, and
instruction-set family. No outlier is discarded.

## Safety and resource limits

The default workload is a small CPU-only microbenchmark. It requests no accelerator
and no remote job. The CLI writes one JSON report and an optional Markdown table.

## Interpretation limits

The result is a microbenchmark, not a production resistance prediction or a
large-grid scaling claim. Absolute latency is machine-dependent; the same-job eager
ratio and compatible-baseline gate are the portable signals. A pass does not replace
independent review or larger-scale validation.
