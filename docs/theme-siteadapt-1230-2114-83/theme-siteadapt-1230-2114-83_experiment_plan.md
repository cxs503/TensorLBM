# Experiment plan — D3Q27 wheel-smoke extension

## Decision

Add a production D3Q27 BGK single-step gate to the candidate-wheel smoke suite,
or retain the existing D3Q19-only coverage. The decision criterion is fixed
before interpreting the numerical results: the extension is useful only if the
same deterministic D3Q27 step passes in a fresh control process and in a fresh
process with public LAPACK entry points disabled, with every predeclared
numerical gate at most `1e-12`.

## Alternatives and hypothesis

- **A (baseline):** existing import/linalg/GEMM/D2Q9 plus D3Q19 production-step
  smoke. This does not execute the D3Q27 BGK collision/streaming chain.
- **B (candidate):** A plus `collide_bgk27` followed by `stream27_roll`, with an
  independent NumPy BGK/pull-streaming reference and an in-place production
  streaming cross-check.

Hypothesis: a candidate environment can pass A while failing or numerically
drifting on the D3Q27 import/BGK/stream path; B makes that failure observable
before a production run.

## Metrics and unit of analysis

The unit is one deterministic candidate-environment worker, not a flow field
or a statistical sample. Each worker executes six ordered checks: `import`,
`linalg`, `gemm`, D2Q9 `single_step`, `d3q19_step`, and `d3q27_step`.

Primary metrics:

1. D3Q27 max absolute difference from the independent NumPy reference.
2. D3Q27 max absolute difference between `stream27_roll` and the preallocated
   `stream27_inplace` production path.
3. D3Q27 global mass and momentum relative drift.
4. D3Q27 collision mass relative drift.
5. Production-vs-independent moment and equilibrium max absolute errors.
6. Control-vs-no-LAPACK D3Q27 output relative L2 difference and SHA-256 equality.

All numerical gates are `<= 1e-12`; populations must remain positive and all
outputs finite. A missing, skipped, failed, malformed, or source-drifted check
fails the contract.

## Baseline and control

The control is a fresh Python process with normal LAPACK entry points. The
fault-injected process is also fresh, but replaces the public torch/numpy
LAPACK entry points with counted exceptions before importing TensorLBM. The
injection probe must fail exactly as intended; runtime counters must show the
rank/inverse fallbacks were exercised. The D3Q27 import is expected to attempt
`torch.linalg.svdvals` once and then use the pure-torch fallback; no other
LAPACK call is allowed during the D3Q27 check.

## Variables and confounders

- Changed variable: presence of the D3Q27 production-step check and LAPACK
  fault injection.
- Held fixed: source tree, deterministic input field, grid `[6, 5, 4]`, FP64,
  `tau=0.8`, one thread, process environment, and reference implementation.
- Confounders controlled: prior imports (fresh workers), thread-count drift
  (fixed environment and recorded value), source drift (SHA-256 manifest),
  timing fields (excluded from replay comparison), and accidental use of
  production constants in the reference (independent D3Q27 table).

## Repetition rationale

This is a deterministic compatibility contract, so one complete control and
one complete fault-injected worker are the unit of evidence. The CLI `--check`
replays both workers and requires semantic equality. No performance inference
or population-level uncertainty estimate is attempted.

## Analysis and stopping rule

The analysis is fixed: max-norm absolute errors for local numerical checks,
relative L2 for control/fault-injected output comparison, exact hash equality
for input/output identity, and fail-closed validation of every report field.
Stop with failure on any exception, non-finite value, skipped required check,
threshold exceedance, hash mismatch, or replay mismatch. Do not relax a
threshold after observing results.

## Environment and resource limits

Only a tiny CPU smoke case is run. No package is installed or downloaded, no
GPU or distributed resource is used, and no remote job is submitted. Each
worker subprocess has a 120-second local timeout; the full suite is intended
to remain far below that limit.

## Interpretation limits

A passing result means only that the tested D3Q27 path is executable and
numerically consistent in the tested environment and under the injected
LAPACK failure. It does not qualify an uninstalled alternate wheel, establish
physical accuracy, benchmark throughput, or constitute SUBOFF engineering
acceptance.
