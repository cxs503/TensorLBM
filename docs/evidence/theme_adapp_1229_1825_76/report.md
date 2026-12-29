DONE — GEMM AD tau validation rejects 18/18 invalid inputs; 150 tests pass

# Differentiable GEMM relaxation-time validation

## 1. Case introduction

The differentiable D3Q19 GEMM step is used by the SUBOFF automatic-differentiation chain.  Its relaxation time `tau` sets the viscosity through `nu = (tau - 0.5) / 3`; non-finite values, non-scalar tensors, and `tau <= 0.5` are outside the physical scalar contract.  The audit uses a deterministic `19 x 3 x 3 x 3` population state in FP64 and FP32, with BGK split/packed, MRT, and cumulant collisions.

| item | value |
|---|---|
| lattice | D3Q19 |
| micro-grid | 3 x 3 x 3 cells |
| dtypes | FP64, FP32 |
| collisions | BGK split, BGK packed, MRT, cumulant |
| invalid tau cases per collision | 6 |
| valid regression cases | 16 |

## 2. Method

A detached-value validator was added to the GEMM matrix constructors.  It rejects non-0-dim tensors, boolean/complex values, non-finite values, and `tau <= 0.5`, while leaving a valid 0-dim tensor connected to autograd.  The same public audit command was run before and after the change.  Valid-case SHA-256 hashes for outputs, losses, and tau gradients were compared across the two runs.

Reproduce the numerical audit with:

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_1825_76_tau_validation.py --out docs/evidence/theme_adapp_1229_1825_76/after.json --compare-before docs/evidence/theme_adapp_1229_1825_76/before.json
python3 tools/theme_adapp_1229_1825_76_test_evidence.py --out-dir docs/evidence/theme_adapp_1229_1825_76
```

## 3. Results

| metric | before | after |
|---|---:|---:|
| invalid tau inputs rejected | 0/18 | 18/18 |
| invalid tau inputs accepted | 18 | 0 |
| valid cases finite | 16 | 16 |
| valid cases bitwise identical to before | n/a | 16/16 |

The pre-fix run accepted all 18 invalid inputs.  NaN produced non-finite output in all three collision formats; the other invalid inputs were silently accepted.  The post-fix run rejected all 18.

| collision | invalid case | post-fix disposition |
|---|---|---|
| bgk | half | rejected |
| bgk | negative | rejected |
| bgk | nan | rejected |
| bgk | positive_infinity | rejected |
| bgk | non_scalar_tensor | rejected |
| bgk | bool_tensor | rejected |
| mrt | half | rejected |
| mrt | negative | rejected |
| mrt | nan | rejected |
| mrt | positive_infinity | rejected |
| mrt | non_scalar_tensor | rejected |
| mrt | bool_tensor | rejected |
| cumulant | half | rejected |
| cumulant | negative | rejected |
| cumulant | nan | rejected |
| cumulant | positive_infinity | rejected |
| cumulant | non_scalar_tensor | rejected |
| cumulant | bool_tensor | rejected |

| test suite | exit code | passed | failed | skipped | wall_s |
|---|---:|---:|---:|---:|---:|
| new_validation | 0 | 83 | 0 | 0 | 6.23 |
| core_regression | 0 | 67 | 0 | 0 | 23.17 |

## 4. Figure

The companion API report embeds a two-panel bar chart: invalid-input rejection before/after and bitwise valid-case parity.  No velocity/pressure field cloud is applicable because this is a constructor-level numerical contract audit, not a flow-field simulation.

## 5. Notes and limitations

- Validation reads `tau.detach()` so it does not add a gradient path; the original tensor is used unchanged by the collision.
- The check is applied to both Python scalars and 0-dim tensors in `moment_matrices` and `kernels`, covering BGK, MRT, and cumulant through the public step.
- Tensor validation performs a host synchronization when it converts the finite/range result to a Python boolean.  This is a correctness-first tradeoff; no performance claim is made.
- No GPU or remote execution was used.  FP32 finite-difference gradients were not used as an acceptance reference because cancellation in the micro-loss makes them noisy; FP64 AD versus centered difference is reported instead.
- A monolithic run of the broader FP32 SUBOFF gradient file exceeded the 120 s command limit after 11 passing tests.  All 14 tests were subsequently rerun in five subsets and passed; the committed machine-readable test bundle contains the focused 150-test suite.

## 6. Error judgment

- Invalid-input gate: 18/18 rejected after the fix versus 0/18 before.
- Valid forward/loss/gradient parity: 16/16 bitwise identical.
- Maximum FP64 tau-gradient relative error versus centered difference: 2.612e-07.
- Explicit `<3%` answer: **yes** for the FP64 AD-versus-FD numerical reference (0.000026% maximum).  A physical-error `<3%` statement is not applicable because this task has no experimental or analytical flow reference; its acceptance is fail-closed validation plus exact valid-case parity.
- Completion level: **已实测** for the container CPU microcases; **待独立复核**.
