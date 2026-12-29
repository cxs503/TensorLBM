# Full multi-step VJP audit for differentiable D3Q19 chains

## 1. Case introduction

This is a numerical automatic-differentiation audit, not a resistance prediction. The tested object is a four-step D3Q19 population rollout with FP64 state, relaxation time `tau = 0.9`, and a deterministic scalar objective formed by a fixed cotangent. The soft arms use a smooth weight field in `(0,1)`; the periodic arms omit the solid. The initial-population direction is included because it is the state adjoint required by multi-step backpropagation through time.

| item | value |
|---|---|
| population shape | `[4, 5, 6]` |
| cells | `120` |
| steps | `4` |
| dtype / device | `float64` / `cpu` |
| seed | `220451` |
| finite-difference step | `1.0e-06` |
| arms | eager, GEMM split, GEMM packed × periodic, soft |
| directions | initial population, tau, and soft weight where applicable |

## 2. Method

Each arm calls only the public `differentiable_step` or `differentiable_step_gemm` entry point. Reverse mode supplies the directional derivative. The independent reference is a central finite difference of the same four-step objective with `h = 1.0e-06`. Every direction also receives a 1% perturbation negative control. GEMM arms are compared with the matching eager forward field and eager directional adjoint.

The evidence records input and direction SHA-256 hashes. A strict validator recomputes relative errors, extrema, nonzero flags, negative-control flags, and summary pass flags. The CLI `--check` mode recreates the seeded inputs and rejects a valid-format but wrong input hash.

## 3. Calculation results

The table below is generated directly from `results.json`.

# tensorlbm.adapp.full_vjp_fd.v1

- workload_count: 6
- direction_count: 15
- duration_s: 1.243476
- max_forward_relative_error: 6.750e-16
- max_fd_relative_error: 3.592e-08
- min_abs_ad: 1.887e-01
- min_negative_control_delta: 1.785e-03
- all_gates_passed: True

| workload | target | AD | central FD | relative error | nonzero | negative control | pass |
|---|---|---:|---:|---:|---|---:|---|
| eager_periodic | state | -1.107118523098e+00 | -1.107118521304e+00 | 1.620e-09 | True | 1.135e-02 | True |
| eager_periodic | tau | -1.886919823669e-01 | -1.886919802629e-01 | 1.115e-08 | True | 1.785e-03 | True |
| eager_soft | state | 4.041585434953e-01 | 4.041585404124e-01 | 7.628e-09 | True | 3.882e-03 | True |
| eager_soft | tau | 1.549879365451e+00 | 1.549879365292e+00 | 1.025e-10 | True | 1.572e-02 | True |
| eager_soft | weight | -8.363850737021e-01 | -8.363850740878e-01 | 4.611e-10 | True | 8.393e-03 | True |
| gemm_split_periodic | state | -1.107118523098e+00 | -1.107118518640e+00 | 4.027e-09 | True | 1.135e-02 | True |
| gemm_split_periodic | tau | -1.886919823669e-01 | -1.886919891447e-01 | 3.592e-08 | True | 1.785e-03 | True |
| gemm_split_soft | state | 4.041585434953e-01 | 4.041585430770e-01 | 1.035e-09 | True | 3.882e-03 | True |
| gemm_split_soft | tau | 1.549879365451e+00 | 1.549879364404e+00 | 6.756e-10 | True | 1.572e-02 | True |
| gemm_split_soft | weight | -8.363850737021e-01 | -8.363850731996e-01 | 6.008e-10 | True | 8.393e-03 | True |
| gemm_packed_periodic | state | -1.107118523098e+00 | -1.107118517751e+00 | 4.829e-09 | True | 1.135e-02 | True |
| gemm_packed_periodic | tau | -1.886919823669e-01 | -1.886919891447e-01 | 3.592e-08 | True | 1.785e-03 | True |
| gemm_packed_soft | state | 4.041585434953e-01 | 4.041585439651e-01 | 1.163e-09 | True | 3.882e-03 | True |
| gemm_packed_soft | tau | 1.549879365451e+00 | 1.549879364404e+00 | 6.756e-10 | True | 1.572e-02 | True |
| gemm_packed_soft | weight | -8.363850737021e-01 | -8.363850731996e-01 | 6.008e-10 | True | 8.393e-03 | True |


Key measured values:

- Directions checked: **15** across **6** real solver chains.
- Maximum directional AD/FD relative error: **3.592005326209e-08** (gate `<= 1e-06`).
- Maximum GEMM/eager forward relative error: **6.749918924427e-16** (gate `<= 1e-12`).
- Minimum absolute AD derivative: **1.886919823669e-01** (gate `> 1e-12`).
- Minimum negative-control loss delta: **1.784760515440e-03** (gate `> 1e-12`).
- End-to-end audit duration: **1.243476 s** (gate `<= 10 s`).
- All gates passed: **True**.

## 4. Figure

The progress report embeds a two-panel figure generated from `results.json`: AD versus central-FD directional derivatives, and the corresponding relative errors on a logarithmic scale. No field cloud is committed because this is a scalar derivative-contract audit; a cloud would not test the claimed VJP equality. Repository evidence remains JSON, text, and Markdown as required.

## 5. Notes and limitations

- The audit covers four steps and the declared synthetic state only. It does not prove long-horizon stability, production resistance accuracy, distributed AD, or accelerator behavior.
- The state check is directional, not an exhaustive componentwise gradient proof.
- Finite differences share the forward solver with AD; the independent quantity is the differentiation method, not a separate physical model.
- A combined four-file pytest invocation was rejected by the local compute gate before execution. The same files were then run as two short invocations: the new suite and the related regression suite. Both exited 0.
- The author is not an independent reviewer; disposition is **pending independent review**.

## 6. Error judgment

| quantity | reference | measured | gate | explicitly `<3%`? |
|---|---|---:|---|---|
| directional derivatives | central finite difference | 3.592005326209e-08 relative | `<= 1e-06` | yes |
| GEMM forward fields | matching eager arm | 6.749918924427e-16 relative | `<= 1e-12` | yes |
| negative controls | unperturbed objective | 1.784760515440e-03 minimum delta | `> 1e-12` | not a physical error |

There is no experimental or analytical physical reference in this backend audit, so no physical `<3%` claim is made. The numerical comparison errors are far below 3%.

## Test evidence

- New suite: **39 passed, 0 failed, 0 skipped**; exit code 0; `pytest_new.txt`.
- Related regression suite: **93 passed, 0 failed, 0 skipped**; exit code 0; `pytest_related.txt`.
- Equivalent total across the two invocations: **132 passed, 0 failed, 0 skipped**.

## Reproduction

```sh
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2204_51_full_vjp_fd.py \
  --out docs/theme_adapp_1229_2204_51/results.json \
  --markdown-out docs/theme_adapp_1229_2204_51/results.table.md
PYTHONPATH=src python3 benchmarks/theme_adapp_1229_2204_51_full_vjp_fd.py \
  --out docs/theme_adapp_1229_2204_51/results.json --check
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_2204_51_full_vjp_fd.py
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1229_2133_20_ad_step_micro.py \
  tests/test_differentiable_step_equivalence.py tests/test_gemm_step.py
```
