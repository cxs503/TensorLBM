# Differentiable Guo-force dtype-conversion contract

## Problem and scope

`differentiable_step_gemm(..., force=...)` accepts a real floating-point body-force tensor and
casts it to the population-state dtype before the Guo collision.  The previous validator checked
`torch.isfinite` only before that cast.  A finite FP64 force can therefore become FP32 `Inf` and
silently produce a non-finite population field.

The audit uses a periodic D3Q19 box of shape `(3, 4, 5)`, `tau=0.9` and
`2` steps.  Invalid probes cover four finite FP64 magnitudes, three accepted force
shapes and both BGK GEMM forms.  Legal controls cover FP32/FP64 source and state dtypes, the same
three shapes and both forms.

## Method

1. Record the pre-fix behaviour and SHA-256 hashes of every legal forward field and force gradient.
2. Add a second finiteness check after `force.to(dtype=state_dtype, device=state_device)`.
3. Re-run the identical probes.  Invalid forces must raise `ValueError` before collision; legal
   forward fields and gradients must match the recorded hashes bit for bit.
4. Cross-check the FP64-state force gradient with a central finite difference in a fixed direction.

The force objective is the mean probe-weighted final population after two steps.  The directional
finite-difference step is `1e-6`; the predeclared gate is relative error `<=1e-4`.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-0121-64_force_cast_audit.py check \
  --baseline docs/evidence/theme-adapp-1230-0121-64/force_cast_baseline.json \
  --output docs/evidence/theme-adapp-1230-0121-64/force_cast_audit.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme-adapp-1230-0121-64_force_cast_contract.py \
  tests/test_theme_adapp_1229_2056_93_forced_step.py \
  tests/test_theme_adapp_1229_2348_23_force_gradient.py
```

## Results

| check | pre-fix record | post-fix audit | gate |
|---|---:|---:|---:|
| finite FP64 forces accepted by FP32 state | 24/24 | 24/24 rejected | 0 accepted |
| invalid probes with non-finite output | 24/24 | 0 computed | 0 computed |
| legal forward fields bitwise matched | — | 24/24 | all |
| legal force gradients bitwise matched | — | 24/24 | all |
| max FP64-state AD/FD directional relative error | — | 2.153341e-05 | `<=1e-4` |

The first pre-fix probe (`fp64_+1e+300_vector_split`) was finite on input but produced
`1140` non-finite populations out of `1140`.
After the fix the same probe raises `ValueError` before collision.

## Error judgment and limitations

- Physical error against an experiment or literature value is not applicable: this is an input
  contract audit, not a flow-field prediction.  The relevant correctness baseline is the pre-fix
  legal path, preserved bit for bit.
- The maximum measured AD/FD directional relative error is
  `2.153341e-05`, which is `<3%` and also satisfies the stricter
  `<=1e-4` gate.
- The fix rejects values that become non-finite during dtype conversion.  It does not impose a
  physical upper bound on a force that remains finite after conversion; extreme finite forces
  can still overflow later collision arithmetic and remain outside this contract.
- No remote compute or accelerator-specific result is claimed.

## Evidence

- `docs/evidence/theme-adapp-1230-0121-64/force_cast_baseline.json`: pre-fix defect record and legal hashes.
- `docs/evidence/theme-adapp-1230-0121-64/force_cast_audit.json`: post-fix rejection and bitwise-parity record.
- `tests/test_theme-adapp-1230-0121-64_force_cast_contract.py`: regression and AD/FD tests.
