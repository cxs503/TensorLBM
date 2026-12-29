# Experiment plan: segment-dependent checkpoint peak memory

## Decision
Determine whether `diff3d.memory_model_bytes` is a safe capacity-planning bound for the checkpointed reverse sweep, and replace it if the measured peak violates the model.

## Alternatives
- **A — keep the five-state model:** minimal change, but it ignores the `segment` state cache retained by the implementation.
- **B — segment-only correction:** add `segment` population states to the old model, but still omit one-step autograd saved tensors and reverse workspaces.
- **C — conservative implementation-specific bound:** count the segment cache, saved tensors, live states, and reverse workspace; keep a small-segment floor. This is the proposed replacement.

## Hypothesis
The old model underestimates measured peaks for `segment >= 16`. A model of the form `max(segment + 17, 30)` population states plus exact small saved tensors covers every fresh-child-process measurement while preserving the gradient.

## Metrics and unit of analysis
- Primary: peak incremental CPU tensor bytes allocated during one `checkpointed_gradient` call, measured from PyTorch `[memory]` events.
- Correctness: relative difference between checkpointed and full-BPTT `tau` gradients and terminal objectives.
- Falsification control: old five-state model coverage count.
- Secondary: peak growth for fixed `segment=8` from 8 to 64 steps.

## Baseline and control
The old model is exactly `5 * state_bytes`. Full BPTT is the arithmetic control. Each measured case runs in a fresh child process so prior profiler state cannot contaminate the allocation trace.

## Predeclared thresholds and stopping rule
- At least 12 unique cases.
- Corrected model covers 100% of measured peaks.
- Old model underestimates at least 2 cases, including `segment >= 16`.
- Gradient and objective relative errors `<= 1e-12`.
- Fixed-segment 8-to-64-step peak ratio `<= 1.5`.
- Stop after the declared 20-case matrix; do not tune constants to individual rows.

## Variables and confounders
Controlled: D3Q19 kernel, periodic boundaries, ABC initial condition, `tau=0.8`, amplitude `0.03`, one thread, fresh child process. Varied: grid, dtype, steps, and segment. Allocator state, profiler overhead, and runtime version are limitations; the trace must close at zero and only the checkpointed call is profiled.

## Repetition rationale
One fresh process per declared case isolates allocator high-water marks. The 20-case matrix crosses both dtypes, three grids, three segment regimes, and one fixed-segment step-growth pair. It is a correctness/capacity audit, not a statistical performance benchmark.

## Environment record
The evidence JSON records the Python and PyTorch versions, thread count, thresholds, and measurement method. No hardware-specific or site-specific information is stored.

## Analysis
Integrate signed `[memory]` events by timestamp and take the maximum cumulative allocation. Recompute the model from public functions in `--check`. Compare gradients only after the memory window closes.

## Safety and resource limits
CPU-only micro cases; no remote jobs, no GPU, no network, and no production services. Each child has a 90 s timeout.

## Interpretation limits
The result bounds allocator allocations for this implementation and runtime. It does not predict resident memory, accelerator memory, or other autograd runtimes. The conservative constants must be re-profiled after kernel or runtime changes.
