# Predeclared experiment plan — full multi-step VJP audit

## Decision and alternatives

The decision is whether the eager, GEMM split, and GEMM packed differentiable
D3Q19 chains return trustworthy first-order derivatives with respect to the
initial population, relaxation time, and soft-solid weight. The alternative to
accepting the existing parameter-only T13 evidence is to reject it as incomplete
for multi-step backpropagation through time.

## Hypothesis and outcome metrics

For a fixed four-step FP64 rollout, reverse-mode directional derivatives agree
with independently evaluated central finite differences. The primary outcome is
the relative error for each of 15 workload/target directions. Secondary outcomes
are GEMM/eager forward error, GEMM/eager directional-adjoint error, derivative
magnitude, and a live negative-control delta.

## Workload and control

- Population shape: `[19, 4, 5, 6]`; 120 cells; four steps.
- Arms: eager, GEMM split, and GEMM packed, each with periodic and soft geometry.
- Targets: initial population, `tau`, and, for soft geometry, weight.
- Reference: central finite difference with `h = 1e-6` on the same public solver
  entry point; GEMM forward and adjoint controls use the matching eager arm.
- Inputs and directions are deterministic from seed `220451`.

## Predeclared gates and stopping rule

- Every directional AD/FD relative error: `<= 1e-6`.
- Every GEMM/eager forward relative max error: `<= 1e-12`.
- Every derivative and finite-difference value: magnitude `> 1e-12`.
- Every 1% directional negative control: absolute loss delta `> 1e-12`.
- Default end-to-end duration: `<= 10 s`.
- The run stops after the six fixed arms; no threshold is tuned after observing
  results. A failed gate produces a valid failed report and nonzero exit code.

## Variables and confounders

Implementation, collision form, geometry, and differentiation target are the
controlled factors. Shape, step count, dtype, seed, finite-difference step,
thread count, objective cotangent, and perturbation directions are held fixed.
The audit is deterministic, so repeated stochastic timing samples are not used;
the finite-difference reference is recomputed independently for every direction.

## Environment and analysis

The evidence records the Python and PyTorch versions, generic device class, FP64
dtype, commit id, and SHA-256 hashes of all inputs and directions. Raw AD and FD
values are retained. Relative errors, negative-control deltas, summary extrema,
and pass flags are recomputed by a strict validator. The CLI `--check` mode also
recreates the seeded inputs and rejects valid-format but wrong input hashes.

## Safety and resource limits

The default workload is a small single-threaded FP64 smoke calculation. It
requests no accelerator and no remote job. The script writes only JSON and
Markdown evidence.

## Interpretation limits

A pass supports the tested four-step chains and directions only. It is not a
production resistance prediction, long-horizon stability proof, distributed AD
result, or accelerator measurement. The initial-population direction is a
directional derivative, not an exhaustive componentwise gradient proof.
