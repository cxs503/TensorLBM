# theme-adapp-1230-1002-82 — predeclared plan

## Decision and alternatives
The existing SUBOFF AD chain differentiates only the bare hull.  Before using it for appendage geometry optimization, we must choose between (a) assuming the three appendage axes are irrelevant, or (b) admitting the full solid union SDF and testing its gradients.  This task implements and audits (b); option (a) is falsified by the bare-hull zero-gradient control.

## Hypothesis and metrics
- H1: all seven geometry axes have nonzero AD gradients on the full solid.
- H2: every full-solid AD gradient agrees with centered finite differences at relative steps `1e-4` and `3e-5` to relative error `<=1e-5`.
- H3: GEMM and eager full-solid rollouts agree in force history and gradients to relative error `<=1e-9`.
- H4: the bare-hull appendage gradients remain exact zero controls.

Unit of analysis: one deterministic FP64 rollout at `L=20`, 30 steps, `Re=1000`, `u_in=0.06`, `epsilon=0.5`, rest initialization, free-slip walls, equilibrium inlet and copy outlet.

## Baseline and control
The baseline is the mother SUBOFF geometry.  Controls are the bare-hull negative control, an exact repeat, and the independent eager solver path.

## Variables and confounders
Only the geometry parameter under test is perturbed.  Grid, step count, boundary conditions, initial field, collision form and dtype are fixed.  The smooth-union SDF and sigmoid occupancy are surrogates; this audit establishes derivative consistency, not experimental drag accuracy.

## Repetitions and environment
One AD baseline plus one bitwise repeat; two centered-FD steps per parameter.  CPU FP64, one thread, no random initialization.  The final evidence records source commit and source hashes.

## Analysis and stopping rule
All acceptance checks are recomputed from raw AD/FD rows by `--check`; stored summary flags are not trusted.  The run stops after the predeclared cases.  A failed check is reported as HONEST-FAIL rather than relaxed.

## Safety and resource limits
Local runs are limited to `L<=12`, `<=3` steps for smoke tests.  The `L=20`, 30-step evidence run is submitted to the compute queue with one core and a 600-second timeout.  No GPU is used.
