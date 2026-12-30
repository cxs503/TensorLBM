# Differentiable boundary-spec numeric contract

**DONE — 48/48 invalid boundary specifications rejected; 6/6 gradient errors <= 3.000e-10**

Task key: `theme-adapp-1229-2353-28`

## 1. Case introduction

`InletSpec`, `OutletSpec`, and `WallSpec` are the public boundary inputs of the
autograd-clean D3Q19 step.  They accept Python real scalars or 0-dim real
tensors, and tensor fields may carry `requires_grad=True`.  Before this change,
the dataclasses validated method names and wall-override structure but not
numeric values.  Boolean, complex, non-scalar, non-finite, non-positive-density,
and out-of-range Zou/He or convective-outlet values could therefore reach
boundary arithmetic and produce NaN/Inf, broadcasting failures, or non-`ValueError`
exceptions.

The physical scope is unchanged: equilibrium and Zou/He inlets, copy and
convective outlets, and periodic/free-slip/freestream lateral walls.  The audit
uses deterministic FP64 tensors of shape `(19, 2, 3, 4)` and an outlet-history
tensor of shape `(19, 2, 3, 1)`.

## 2. Method

A shared real-scalar validator rejects booleans, complex values, non-0-dim
tensors, non-finite values, and non-positive densities.  `InletSpec` also
requires Zou/He `ux < 1`; `OutletSpec` requires `0 < u_conv < 1` for the
convective closure.  Each spec exposes a private revalidation method, and the
public boundary entry points revalidate at use time so a tensor mutated after
construction cannot bypass the contract.  Revalidation is cached by tensor
identity and version counter, avoiding a device synchronization on every
unchanged step; unversioned inference tensors are conservatively revalidated
on every use.

The controlled comparison has three arms:

1. **Legacy baseline:** load the pre-change module from the base revision and
   attempt 18 representative malformed constructions.
2. **Forward control:** compare legal Python-scalar and 0-dim tensor forms on
   identical states; require bitwise equality.
3. **Gradient witness:** compare reverse-mode AD with central finite differences
   at step `1e-05` for six boundary-parameter directions.

The predeclared decision thresholds were: at least 30 invalid cases rejected,
at least 12 legal specifications retained, bitwise equality for every legal
scalar/tensor pair, gradient relative error `<= 1e-06`,
and at least 30 passing regression tests.  The unit of analysis is one
predeclared specification or parameter direction; the workload is deterministic,
so no statistical sampling or confidence interval is claimed.

Environment: Python 3.11.6, PyTorch 2.7.1, CPU only.
No remote jobs or accelerators were used.

## 3. Results

| Check | Result |
|---|---:|
| Legacy malformed constructions accepted | 18/18 |
| New malformed constructions rejected | 48/48 |
| Invalid cases emitting warnings | 0 |
| Legal specifications constructed | 15 |
| Scalar/tensor forward pairs bitwise equal | 6/6 |
| Mutated-tensor use-time bypasses rejected | 4/4 |
| AD/FD directions passing | 6/6 |

### Gradient comparison

| Direction | AD derivative | Relative error | `<= 1e-6` |
|---|---:|---:|---|
| `inlet.equilibrium.ux` | -0.714457932799 | 2.374e-11 | True |
| `inlet.zouhe.ux` | -7.40057891251 | 1.224e-10 | True |
| `inlet.equilibrium.rho0` | -0.264149696259 | 3.000e-10 | True |
| `outlet.convective.u_conv` | 1.20930686201 | 2.377e-10 | True |
| `wall.freestream.ux` | -0.408372802187 | 7.627e-11 | True |
| `wall.freestream.rho0` | 1.02229552266 | 3.318e-11 | True |

The largest observed relative error is **3.000e-10**, below the predeclared
`1e-6` threshold and far below 3%.

## 4. Figures

No field cloud map or convergence curve is included because this is an
input-contract and backend-correctness task, not a flow-field prediction.  The
relevant evidence is the rejection table, bitwise forward comparison, and
AD/FD derivative table above.  Raw machine-readable results are in
`docs/theme_adapp_1229_2353_28_boundary_contract.json`; the legacy baseline is
in `docs/theme_adapp_1229_2353_28_legacy_false_accepts.json`.

## 5. Reproduction and checks

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_2353_28_boundary_contract.py \
  --output docs/theme_adapp_1229_2353_28_boundary_contract.json --check
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_2353_28_boundary_numeric_contract.py
PYTHONPATH=src pytest -q tests/test_autograd_path.py \
  -k 'wallspec or perface or apply_boundaries or inlet or outlet'
PYTHONPATH=src pytest -q tests/test_gemm_step.py \
  -k 'hard_mask_zouhe_convective or hard_mask_suboff_closures or in_place_closures or spec_fallback or argument_validation'
PYTHONPATH=src pytest -q tests/test_differentiable_step_equivalence.py
```

Observed results: 86 new tests passed; 16 targeted existing boundary tests
passed; 5 targeted GEMM boundary/validation tests passed; 4 step-equivalence
tests passed.  The full `tests/test_autograd_path.py` file was attempted but
exceeded the 120 s command limit and is reported as not completed, not passed.

## 6. Adversarial review

**Reviewed artifacts:** source diff, standalone audit, regression tests, and
both JSON evidence files.  **Independence limitation:** this is a self-review
by the implementer; no separate reviewer or clean-room reproduction is claimed.

- **Confirmed and fixed — use-time mutation bypass (medium severity).**  A
  valid tensor could be changed after spec construction, e.g. Zou/He `ux` to
  `1.0`, and the old construction-only guard would not run again.  The initial
  implementation reproduced NaN output; use-time revalidation now rejects the
  mutated value in `apply_boundaries`, the eager step, and the GEMM step.
- **No blocking finding remains in the tested scope.**  Tests assert rejection,
  bitwise invariance, nonzero finite gradients, and AD/FD agreement rather than
  merely executing code.
- **Not run / unknown:** full repository test suite, GPU execution, distributed
  execution, and long-running physical validation.  These are outside this
  input-contract change and are not marked passed.
- **Overstatement check:** the evidence supports deterministic API correctness
  for the listed cases; it does not claim that every physically invalid LBM
  velocity is rejected, nor that construction-time validation prevents all
  possible concurrent tensor mutation during a kernel launch.

**Disposition:** approve with notes, pending independent review.

## 7. Error judgment and limits

- Invalid-input handling: 48/48 rejected, zero warnings.
- Legal forward behavior: 6/6 bitwise equal.
- Gradient accuracy: maximum relative error 3.000e-10; **yes, all key
  derivative errors are <3%** and also satisfy the stricter `1e-6` gate.
- The change does not alter collision, streaming, solid, or force equations.
- Validation reads the current detached scalar value; it preserves the original
  tensor and autograd graph.  Concurrent mutation during execution remains a
  caller synchronization responsibility.
