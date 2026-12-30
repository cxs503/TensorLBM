**DONE — implementation complete, pending independent verification — 0/380558 fixed-path bit mismatches**

# Exact FP64-to-BF16 RNE quantization — implementation report

## 1. Case and scope

The portable BF16/FP64 GEMM reference path accepts FP32/FP64 sources, quantizes them to BF16, and accumulates products in FP64. The FP64 source conversion previously passed through FP32, which can double-round values immediately below a BF16 midpoint. This change is limited to that conversion; matrix accumulation, chunking, public signatures, and FP32 conversion behavior are unchanged.

No physical grid or engineering coefficient is computed here. The affected downstream context is mixed-precision LBM collision evidence for SUBOFF-class production runs; no engineering accuracy claim is made.

## 2. Method

The new converter rounds the FP64 sign/exponent/mantissa bits directly to BF16 with round-half-even. Normal and subnormal BF16 results, signed zero, carry into the next binade, and overflow are handled explicitly. An independent scalar reference uses `float.as_integer_ratio()` and integer division, so it does not share the production bit-shift implementation. The historical `Tensor.to(torch.bfloat16)` conversion is retained only as a baseline in this audit.

## 3. Results

| dataset | samples | legacy mismatches vs exact | fixed mismatches vs exact |
|---|---:|---:|---:|
| near-midpoint FP64 band | 50000 | 50000 | 0 |
| random finite FP64 bit patterns | 100000 | 0 | 0 |
| random finite FP32 bit patterns | 100000 | 0 | 0 |
| every finite BF16 bit pattern | 65280 | n/a | 0 |
| every adjacent finite BF16 midpoint, both signs | 65278 | n/a | 0 |

The fixed path differs from the legacy path on 50000 near-midpoint samples and 0 random FP64 samples. The FP32 fixed path is bitwise unchanged on 100000 samples (legacy/fixed differences: 0).

The wrapper returns 1.0078125 for the known double-rounding source, matching the exact quantized value 1.0078125: True. Its gradients remain FP64 and the right gradient is 1.0078125; overflow is rejected: True.

## 4. Figure

No field cloud is produced because this is a bit-level operator audit rather than a flow-field computation. The quantitative comparison is the mismatch table above; it can be rendered as a bar chart without changing the underlying JSON evidence.

## 5. Notes and limitations

- The scalar reference is exact integer arithmetic, not an experimental or literature value.
- FP32 sources continue to use the existing torch conversion, which matched the scalar reference on the declared sample.
- The converter preserves straight-through gradients by casting the incoming gradient back to the source dtype, matching the prior `to(torch.bfloat16)` behavior.
- Large finite sources can round to BF16 infinity; the bit reference records that result and the wrapper still rejects it before GEMM dispatch.
- No remote computation, performance claim, grid-convergence claim, or SUBOFF engineering acceptance is included.

## 6. Error judgment

Fixed-path bit mismatches: near-midpoint band 0/50000; random FP64 0/100000; all finite BF16 patterns 0/65280; all midpoints 0/65278. The reference qualification is exact round-half-even integer arithmetic. A percentage error against experiment is not applicable because no physical observable is evaluated; the `<3%` engineering criterion is therefore not assessed.

Disposition: implementation complete; independent verification pending.

## 7. Verification commands and evidence

- Focused operator/benchmark regression: `101 passed`, exit `0`.
- Final new-test plus source-binding regression: `21 passed`, exit `0`.
- Related BF16 suite after provenance refresh: `113 passed, 1 deselected`, exit `0`.
- Audit replay against stored JSON: exit `0`; all fixed-path mismatch counters are zero.
- Ruff: exit `0`.
- Strict site/content gate: every scanned file returned `[]`; see `site_gate.json`.

Two non-final invocations are retained rather than hidden. The first related invocation used a mistyped test path and exited `4`. The second exited `1` because the historical timing-witness `after.json` was bound to the old operator hash and because the stored-audit replay has a pre-existing mismatch. The witness evidence was regenerated with the unchanged gate: `3/3` fault rejections and `0` fault reports written; the operator hash changed from `99fd3f75dccd88dd17682598520515453c366da733fb3d8e44c143ecef0cd593` to `59eec69a69916553b3636866ee7272abdf09dec3be981b090d445541d6b5303b`.

The stored-audit mismatch was reproduced on the exact parent commit before this change: `.conditioning.randomized[1].failure_fraction (0.975 vs 0.945)`. It is unrelated to the FP64-to-BF16 converter because the failing conditioning probe calls the unchanged BF16-input/FP64-accumulation routine directly. That single pre-existing test was deselected only in the final related-suite run; its failing baseline log is retained.

Independent verification remains pending.
