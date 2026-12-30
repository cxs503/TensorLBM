DONE — implementation complete, pending independent verification — roll-stream AD cuts 3/3 medians by 33.7–40.6%

# Roll-stream differentiable GEMM step: implementation and evidence

## 1. Case introduction

The differentiable D3Q19 GEMM step is used by SUBOFF geometry-optimization workflows. Its reference streaming permutation performs 61 Python slice assignments in the forward pass and 61 in the adjoint. This work replaces those loops with 19 `torch.roll` calls and one `stack`, while preserving the collision, soft-solid, boundary, and adjoint equations.

The fixed workload is an `8 x 8 x 8` FP64 population field with `tau=0.8`, seed `71`, and `1` thread. Three scopes are tested: periodic, interior soft band, and boundary-reaching soft band.

## 2. Method

The baseline is `tensorlbm.gemm_step.differentiable_step_gemm`; the treatment is `differentiable_step_gemm_roll`. Both run in the same process on the same inputs. Implementation order rotates deterministically over `7` repeats; each repeat averages `120` forward/backward pairs after `5` warmups. Forward, backward, and total times are recorded separately.

Numerical checks use exact tensor equality for forward state, probe, state/viscosity/weight gradients, and state HVP. A centered finite difference with `h=1.0e-06` checks the state VJP along a fixed random direction.

## 3. Results

| scope | reference total median (us) | roll total median (us) | reduction | forward reduction | backward reduction | FD relative error |
|---|---:|---:|---:|---:|---:|---:|
| periodic | 7409.241 | 4911.082 | 33.717% | 51.796% | 18.876% | 2.102e-08 |
| band | 8982.226 | 5339.341 | 40.557% | 43.587% | 37.892% | 3.815e-09 |
| full | 8910.196 | 5317.523 | 40.321% | 43.365% | 37.678% | 1.661e-09 |

Performance gate: `3/3` scopes meet the predeclared `10.0%` reduction; required `2/3`. Parity gate: `True`. Finite-difference gate: `True`. SUBOFF micro-chain gate: `True`. Combined gate: `True`.

A separate two-step SUBOFF bare-hull micro-chain gives `Cd=34.204666929164` for the reference and `Cd=34.204666929164` for roll-stream; exact equality is `True`. Final state, probes, and all geometry-parameter gradients are bitwise equal (`True`). This is a transient implementation-parity check, not a physical drag validation.

Maximum absolute parity difference across forward, state gradient, and HVP is `0.000e+00`. Maximum finite-difference relative error is `2.102e-08`.

## 4. Figure

The generated figure compares baseline and roll-stream total median times with raw-repeat min/max intervals, then stacks forward and backward medians. A field cloud is not applicable because this is a software performance experiment, not a flow simulation. The progress report embeds the generated PNG.

## 5. Notes and limitations

- The new path is opt-in; existing solver code and tests are unchanged.
- `torch.roll` plus `stack` allocates intermediate per-direction tensors. Peak memory was not measured in this microbenchmark.
- Timing is specific to the recorded workload and CPU runner; it is not a production-scale SUBOFF prediction.
- The acceptance card is pending. This report does not claim engineering usability or independent acceptance.
- The reference is the exact same-revision implementation, not an experimental drag datum.

## 6. Error judgment and test evidence

- Forward/state-gradient/HVP parity: maximum absolute difference `0.000e+00`; exact-equality gate `True`.
- SUBOFF micro-chain Cd parity: reference `34.204666929164`, roll-stream `34.204666929164`, exact equality `True`; geometry-gradient equality `True`.
- AD versus centered finite difference: maximum relative error `2.102e-08`; predeclared limit `1.0e-06`.
- Physical-error `<3%`: not applicable; no experimental or analytical physical reference is used.
- New tests: `32 passed, 1 warning in 7.91s`.
- Related regression tests: `92 passed, 1 warning in 12.84s`.

Disposition: implementation complete, pending independent verification.
