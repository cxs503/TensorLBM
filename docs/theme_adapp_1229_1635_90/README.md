# MRT / cumulant collision options for the differentiable GEMM step

`tensorlbm.gemm_step.differentiable_step_gemm` used to be BGK-only: its collision was always
`collide_gemm` (two GEMMs with the equilibrium moments), and any custom `collide` callable was
rejected. The production high-Reynolds-number operators (`collide_mrt3d_fused`,
`collide_cumulant_d3q19`) could therefore not be composed with the GEMM step's streaming, band /
soft-solid and boundary phases under autograd.

## What was added

Two keyword arguments on `differentiable_step_gemm` (defaults keep the BGK path bit-identical):

| argument | values | meaning |
|---|---|---|
| `collision` | `"bgk"` (default), `"mrt"`, `"cumulant"` | selects the collision operator |
| `collision_rates` | dict or `None` | scalar (or 0-dim tensor) rates forwarded to the operator |

* `collision="mrt"` calls `tensorlbm.solver3d.collide_mrt3d_fused` — the single-GEMM relaxation
  matrix `R = M^-1 diag(s) M`; accepted keys `s_e`, `s_eps`, `s_q`, `s_pi` (kernel defaults apply
  when omitted).
* `collision="cumulant"` calls `tensorlbm.cumulant.collide_cumulant_d3q19`; accepted keys
  `omega_b`, `omega_odd`, `omega_even`.

`tau` and any 0-dim tensor rate stay graph-connected, so `dLoss/dtau`, `dLoss/ds_e`,
`dLoss/domega_b`, `dLoss/domega_even` flow through the full step. The streaming (pull slice-copy or
the hand-written adjoint in the soft/mask band), the boundary closures and the probe phase are the
same code as the BGK step. `form` (`"split"` / `"packed"`) selects between the two BGK GEMM forms
only; `form="packed"` with a non-BGK collision raises instead of being silently ignored.

## Verification

`examples/theme_adapp_1229_1635_90_mrt_cumulant_ad.py` regenerates
`docs/theme_adapp_1229_1635_90/results.json` (all numbers below are read from that file);
`tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py` pins the same tolerances:

* forward parity against the eager chain (`autograd_path.differentiable_step` with the same
  collision callable), 4x4x4 D3Q19, FP64, 3 steps, plain and with a hard solid mask;
* backward parity (gradients w.r.t. populations, `tau` and one relaxation rate);
* AD vs centred finite differences for `tau`, `s_e`, `omega_b`, `omega_even` at h = 1e-4 and 1e-5;
* the default path remains bit-identical to `stream_(collide_gemm(...))`.

## Finding: `omega_odd` is inert in the D3Q19 cumulant kernel

`collide_cumulant_d3q19(f, tau, omega_odd=...)` accepts and documents `omega_odd`, but the body of
that function never reads it (only the D2Q9 and the Geier D3Q27 cumulant kernels use an odd-mode
rate). Measured: outputs at `omega_odd = 1.0` and `1.4` are bit-identical, and the final state
does not require grad when only `omega_odd` is a tensor. The option is therefore accepted by
`collision_rates` for signature symmetry but has no effect; this bundle asserts the inert behaviour
instead of silently changing the kernel. Fixing it (wiring the odd ghost modes of the D3Q19 cumulant
kernel) is a separate collision-operator change that would alter production results.
