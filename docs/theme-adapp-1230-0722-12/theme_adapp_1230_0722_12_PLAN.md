# Geometric sensitivity evidence audit plan

## Decision and alternatives

The decision is whether the archived seven-parameter SUBOFF bare-hull sensitivity table is strong enough to support an optimization ranking. The alternatives are:

1. accept the archived single-step AD/FD table as sufficient;
2. require a reproducible, source-bound audit with raw finite-difference losses, a step sweep, explicit active/structural-zero parameter sets, and a strict evidence gate.

The predeclared choice is alternative 2. The archived table is a claim to reproduce, not a reference standard.

## Hypothesis and metrics

Hypothesis: the archived AD gradients are reproducible, and the active hull-parameter ranking is stable across finite-difference steps, while appendage-only parameters are structural zeros for the bare-hull objective.

Primary metrics:

- maximum relative difference between independent AD and archived AD gradients;
- active-parameter relative L2 difference between AD and each central-difference step;
- maximum absolute AD/FD value of the three structural-zero parameters;
- equality of the active-parameter ranking across all three steps and against AD;
- bitwise equality of two independent AD evaluations.

## Predeclared numerical contract

- Geometry/flow: `L=12`, `n_steps=50`, `Re=1000`, `u_in=0.06`, `rho0=1`, `epsilon=0.5`, rest initialization.
- Numerical route: FP64, GEMM differentiable step, SDF weight mode, no checkpointing.
- Central-difference steps: `3e-4`, `1e-4`, `3e-5`.
- Archive reproduction: maximum relative difference `<=1e-10`.
- Active parameters: `r_over_l`, `l_over_d_mult`, `nose_len_mult`, `stern_len_mult`; relative L2 `<=1e-4` at every step.
- Structural-zero parameters: `sail_scale`, `fin_scale`, `sail_x_mult`; absolute AD/FD value `<=1e-10`.
- Ranking: identical at all three steps and equal to the AD ranking.
- Repetition: two AD evaluations must be bitwise equal.

Thresholds are not tuned after inspecting results.

## Controls and confounders

Every finite-difference evaluation constructs a fresh `SuboffAdGeometry`; no leaf tensor is mutated in place. Forward evaluations run under `no_grad`. The solver configuration, baseline parameter values, source commit, and hashes of the solver-side files are recorded. Raw plus/minus losses are retained so the strict gate can recompute every finite-difference gradient without running the solver.

Potential confounders are finite-difference truncation/roundoff, nondeterministic reduction order, and accidental inclusion of appendage parameters in a bare-hull ranking. The step sweep, repeated AD run, and explicit parameter partition address these separately.

## Mutation audit

Twelve predeclared mutations cover non-finite values, type confusion, a negative step, wrong ranking, wrong archive delta, all-zero gradients, extra root keys, missing source commit, non-UTC timestamp, raw-loss drift, and repeat-gradient drift. The archived schema-only consumer is expected to accept all twelve; the strict gate must reject all twelve.

## Stopping rule and interpretation limits

If archive reproduction or any numerical criterion fails, report the measured deviation and stop; do not relax a threshold. This audit establishes numerical consistency and evidence integrity only. It does not establish SUBOFF engineering accuracy, mesh convergence, turbulence-model adequacy, or industrial usability, and it does not replace independent engineering review.
