# Predeclared plan — theme_adapp_1230_0850_71

## Decision and alternatives

Decision: determine whether replacing the D3Q19 slice-copy permutation in the
differentiable GEMM step with 19 `torch.roll` calls plus one `stack` reduces AD
step/VJP wall time without changing numerical results.

Alternatives:

1. keep the existing slice-copy streaming implementation;
2. opt into the new roll-stream implementation when its predeclared parity and
   performance gates pass.

## Hypotheses and acceptance gates

- H1 (numerics): the roll-stream step is bitwise identical to the reference for
  forward state, probe, state gradient, viscosity gradient, weight gradient, and
  state HVP in all three scopes.
- H2 (performance): at least 2 of 3 scopes reduce total median wall time by at
  least 10%.
- H3 (independent derivative check): the roll-stream state-VJP directional
  derivative matches a central finite difference with relative error at most
  `1e-6` in every scope.

The thresholds above were fixed in the task registration before implementation.
They are not tuned after observing results.

## Scopes and workload

| scope | geometry | purpose |
|---|---|---|
| periodic | no solid | isolate the streaming permutation |
| band | sphere with an interior transition band | exercise banded soft mix and bounce-back |
| full | sphere band reaching the domain boundary | exercise the full-field soft mix |

Each case uses a real `8 x 8 x 8` D3Q19 population field in FP64, `tau=0.8`, a
fixed seed, and the scalar loss `(out * probe).sum() + 1e-3 * out.square().sum()`.
The benchmark times forward and backward separately and reports their sum.

## Baseline and controls

- Baseline: `tensorlbm.gemm_step.differentiable_step_gemm` from the same source
  revision.
- Treatment: `differentiable_step_gemm_roll` from the new module.
- Both implementations run in the same process, on the same input tensors, with
  one CPU thread and autocast left at its default disabled state.
- Implementation order rotates deterministically between seven repeats.
- Each repeat averages 120 forward/backward pairs after five warmups.
- Raw per-repeat samples, minima, maxima, medians, and counts are archived.

## Confounders and repetition rationale

Potential confounders are allocator state, cache warmth, CPU frequency changes,
and implementation order. Same-process execution, rotating order, warmups,
medians, and raw-sample retention mitigate but do not eliminate them. Seven
repeats were chosen as a fixed microbenchmark contract; this is not a
statistical power claim and the result is specific to the recorded workload.

## Analysis

- Performance reduction: `1 - roll_total_median / reference_total_median`.
- Numerical parity: exact `torch.equal` for every compared tensor.
- Finite difference: centered difference with `h=1e-6` along a fixed random
  state direction; relative error uses the larger absolute derivative as the
  denominator.
- The benchmark exits nonzero unless H1, H2, and H3 all hold.

## Environment and resource limits

The JSON records the torch version, thread count, dtype, seed, shape, and source
commit. Only a micro CPU workload is used; no remote or accelerator execution is
required. The command is designed to finish within the local short-test limit.

## Engineering mapping and limits

Scenario: `infra-for:suboff`. Served metric: AD single-step/VJP wall time for
SUBOFF geometry optimization, with C_T and geometry-gradient bitwise parity as
the precision constraint. The acceptance card is pending, so this work does not
claim engineering acceptance. The reference is the exact same-revision
implementation, not an experimental drag reference; physical-error `<3%` is not
applicable. Independent review remains required.

## Stopping rule

Stop after one complete benchmark and regression pass. If a gate fails, archive
the failure and report it without changing the thresholds.

## Additional engineering-metric binding

After the step-level gates were fixed, an additional non-relaxing check was
added to bind the result to the served SUBOFF metric: a two-step bare-hull
micro-chain must produce bitwise-identical drag coefficient, final state,
probes, and every geometry-parameter gradient. This check is stricter than the
original plan and is not used to tune any threshold. Its transient drag value
is reported only as implementation parity, not as physical validation.
