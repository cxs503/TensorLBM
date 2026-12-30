# T10 full-SUBOFF BF16 long-horizon gradient envelope

## Decision

Determine whether the production BF16 backward VJP remains within the existing T10 error contract when the real SUBOFF bare-hull differentiable chain is extended from 40 to 320 steps. The result informs whether BF16 backward can be trusted for long shape-optimization windows; it is not an engineering acceptance of SUBOFF drag accuracy.

## Alternatives and controls

- Reference: identical FP64 forward and FP64 VJP.
- Precision control: identical FP64 forward and FP32 VJP.
- Treatment: identical FP64 forward and BF16 VJP with FP32 accumulation, cast back to FP64 for parameter-gradient accumulation.
- Independent derivative check: FP64 AD against central finite differences at 40 and 160 steps.

## Hypothesis

The BF16 relative L2 gradient error remains below the pre-existing 5% bound at 40/80/160/320 steps and satisfies the pre-existing adjacent-doubling rule `E(2N) <= 2 E(N) + 1e-6`. A violation falsifies the long-window contract even if the 40-step result remains acceptable.

## Metrics and predeclared gates

- Four bare-hull shape parameters: `r_over_l`, `l_over_d_mult`, `nose_len_mult`, `stern_len_mult`.
- Relative L2 gradient error against FP64: FP32 `<= 1e-4`; BF16 `<= 5e-2` at every horizon.
- Forward loss equality across arms: relative difference `<= 1e-12`.
- Adjacent-doubling stability: `E(2N) <= 2 E(N) + 1e-6` for FP32 and BF16.
- FP64 AD versus central FD: relative L2 `<= 1e-5` at 40 and 160 steps; FD relative step `1e-6`.
- All losses, gradients, and FD intermediates finite.
- One repeated 160-step BF16 arm must match the original bit for bit.
- Strict evidence checker accepts the original artifact and rejects at least 12 predeclared semantic mutations.

## Controlled variables and confounders

All arms use the same L=8 SUBOFF grid, Re=1000, inlet speed 0.06, initial field, geometry parameters, loss window, FP64 forward, and checkpoint setting. Each arm runs in a fresh child process. Thread count is fixed within a suite. The measured quantity is backward quantization error, not forward mixed-precision error.

## Repetitions and environment

One deterministic run per arm and horizon, plus one repeated 160-step BF16 arm. FD uses both signs for every parameter at 40 and 160 steps. The container is used only for a short import/execution smoke; the full suite runs on queued CPU compute. No GPU is used.

## Analysis and stopping rule

Errors are recomputed from raw gradients by the checker; stored `pass` fields are never trusted. Results are reported as deviations with the FP64 AD reference qualification. Any gate failure is retained and reported as HONEST-FAIL; thresholds are not tuned after inspection.

## Scope and limitations

This is a backend AD reliability experiment on one real geometry and one Reynolds number. It does not establish experimental drag accuracy, mesh convergence, turbulence-model adequacy, or industrial usability. Independent engineering verification remains pending.
