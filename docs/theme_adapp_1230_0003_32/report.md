# Immutable differentiable-streaming cache contract

## 1. Case

The AD streaming primitive reuses Python slice metadata across independent graphs. The audit uses FP64 D3Q19 and 27-direction microcases; no physical-flow field is solved.

## 2. Method

Six predeclared mutations attack forward or inverse cached metadata. Each must raise `TypeError`, leave the cache unchanged, and preserve bitwise forward/VJP parity with `torch.roll`. The public cached object is asserted identical to the production object. A mutable-list control demonstrates that the same mutations changed a legacy table. Twelve shape/shift cases also check double backward; three directional derivatives and one differentiable GEMM step are compared with centered differences.

## 3. Results

Mutation gates: 6/6 passed. Valid cases: 12/12 passed. Maximum AD/FD relative error: 7.778497e-11.

| mutation | rejected | cache unchanged | production bitwise | legacy changed | max abs diff |
|---|---:|---:|---:|---:|---:|
| forward_direction_swap | True | True | True | True | 9.556307e-01 |
| forward_direction_reverse | True | True | True | True | 9.695701e-01 |
| forward_source_shift | True | True | True | True | 7.273483e-01 |
| inverse_direction_swap | True | True | True | True | 4.033898e+00 |
| inverse_direction_reverse | True | True | True | True | 5.538280e+00 |
| inverse_source_shift | True | True | True | True | 3.181881e+00 |

## 4. Figure

No field cloud is applicable because this is a backend metadata-contract audit. The mutation table and raw JSON are the primary evidence.

## 5. Notes and limitations

- The fix changes cached metadata from nested lists to nested tuples; mutable callers should use `stream_shift_pieces` explicitly.
- The mutable control reproduces the corruption mechanism but is not a benchmark of historical production code.
- Timings and physical-flow accuracy are outside this contract.

## 6. Error judgment

All 12 valid forward/VJP/double-backward comparisons are bitwise equal. The maximum AD/FD relative error is 7.778497e-11 (required <= 1.0e-06). A physical-error `<3%` statement is not applicable because no experimental or analytical physical reference is used.
