# Predeclared audit plan — differentiable-step microbenchmark evidence gate

## Decision and alternatives

The decision is whether the existing MRT/cumulant differentiable-step microbenchmark report validator is sufficient as a CI evidence gate. The alternatives are:

1. accept the current validator because its 120 tests pass;
2. require a stricter reference gate that binds directional errors to the recorded AD/FD values, rejects insensitive directions, enforces per-repeat timing identities, and checks the duration lower bound and timestamp contract.

This audit does not reimplement the benchmark and does not rank solver implementations.

## Hypothesis and outcomes

The current validator accepts internally inconsistent evidence even though it claims to validate derived fields. The primary outcomes are:

- number of predeclared report mutations accepted by the current validator with `all_gates_passed=true`;
- number of the same mutations rejected by the strict reference gate;
- independent recomputation of all 20 directional AD/FD rows;
- independent recomputation of every `total = forward + backward` raw-sample identity;
- archived-versus-fresh correctness agreement.

## Baseline and control

The baseline is the archived report at commit `24b395fa37eb078a362605ab1b52ab53610d4334`. The control is a fresh execution of the same benchmark with the default deterministic configuration. Timing values are not compared across runs; deterministic correctness fields are compared.

## Predeclared gates

The audit passes only if all of the following hold:

- the archived report and fresh report both pass the strict reference gate;
- archived and fresh configurations match;
- all 20 directional rows agree within `rtol=1e-12`, `atol=1e-12`;
- every raw timing identity satisfies `total = forward + backward` within `rtol=1e-12`, `atol=1e-12 ms`;
- reported duration is not smaller than the sum of all raw total samples;
- all 16 predeclared mutations are accepted by the current validator with `all_gates_passed=true`;
- all 16 mutations are rejected by the strict reference gate.

The direction sensitivity floor is `1e-12` in absolute derivative units. This is conservative for the fixed workload, whose recorded derivatives are much larger.

## Predeclared mutation classes

1. flip the AD sign;
2. flip the FD sign;
3. scale only AD;
4. scale only FD;
5. set `relative_error` to zero without changing AD/FD;
6. set `relative_error` to the pass tolerance without changing AD/FD;
7. zero the tau direction;
8. zero the rate direction;
9. zero the weight direction;
10. zero every direction;
11. drift forward samples and their derived fields while leaving total samples unchanged;
12. drift backward samples and their derived fields while leaving total samples unchanged;
13. drift total samples and their derived fields;
14. set duration below the sum of raw total samples;
15. replace the UTC timestamp with an invalid string;
16. replace the UTC timestamp with a timezone-naive timestamp.

## Variables and confounders

The report payload is the unit of analysis. The benchmark code, archived configuration, and deterministic seed are held fixed. Fresh timing is expected to differ and is not used as a correctness comparator. The audit shares the same code and runtime as the benchmark; it is an independent execution and evidence review, not a third-party implementation.

## Repetitions and environment

The fresh control uses the benchmark default: one warmup, five measured repeats, one thread, FP64, and the fixed seed. No outlier is discarded. The audit is CPU-only and uses no remote or accelerator resources.

## Analysis

For each mutation, the audit first calls the current validator, then the strict validator. A false accept requires both successful current validation and `all_gates_passed=true`. The strict gate recomputes derived values rather than trusting pass flags. Raw samples and exact rejection reasons are retained in JSON.

## Safety and resource limits

The workload is a small CPU microbenchmark. The audit writes only JSON and Markdown evidence and requests no external computation.

## Interpretation limits

A strict pass establishes internal evidence consistency for this fixed workload. It does not establish physical accuracy, production throughput, accelerator behavior, large-grid scaling, or independence from the benchmark author's model and assumptions.

## Instrumentation amendment

The first cross-process pilot showed finite-difference roundoff up to `3.4e-8` in relative-error units even though both reports passed the original `1e-6` gate. Exact `1e-12` archived/fresh equality is therefore not a valid cross-process requirement. The comparison tolerance is amended to `rtol=1e-6`, `atol=1e-9` for AD/FD values and `atol=1e-6` for relative-error values; the strict per-report derived-field checks remain at `1e-12`. This amendment was made before final evidence generation and is recorded to avoid hiding cross-process measurement noise.
