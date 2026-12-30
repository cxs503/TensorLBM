# Roll-stream hard-mask contract repair

Status: implementation complete, pending independent verification.

## 1. Case and contract

The roll-stream differentiable GEMM step is a drop-in acceleration path for SUBOFF geometry-gradient work. Its reference, `differentiable_step_gemm`, requires a hard `mask` to be a materialized `torch.bool` tensor with the exact spatial shape and device of the population field. The roll-stream implementation omitted this validation. A floating or broadcastable mask could therefore change the solid/fluid partition silently, while non-tensor masks produced unrelated exception types.

The repair is intentionally local: call the same `_validate_mask` helper at the same contract boundary as the reference. No valid-path numerical operation is changed.

## 2. Method

- Input state: deterministic `(19, 4, 4, 4)` float64 populations; one BGK GEMM step at `tau=0.8`.
- Invalid-input audit: 8 predeclared mask classes covering dtype, non-finite values, shape broadcasting, rank, container type, and device.
- Valid-input audit: 3 boolean masks (empty, interior point, boundary-touching) compared against the in-repo reference implementation.
- Derivatives: forward state and probe, VJP with respect to populations and `tau`, and HVP with respect to populations.
- Evidence: `pre_fix.json` records the old implementation; `results.json` records the repaired implementation; `checks.json` records test commands and counts.

## 3. Results

### Invalid-mask behavior

| case | reference | old roll-stream | repaired roll-stream |
|---|---:|---:|---:|
| broadcast_wrong_shape | ValueError | ACCEPT | ValueError |
| float_nan | ValueError | ACCEPT | ValueError |
| float_zero | ValueError | ACCEPT | ValueError |
| integer | ValueError | ACCEPT | ValueError |
| numpy_array | ValueError | AttributeError | ValueError |
| python_list | ValueError | AttributeError | ValueError |
| wrong_device_meta | ValueError | RuntimeError | ValueError |
| wrong_ndim | ValueError | ValueError | ValueError |

Summary: reference ValueError rejections 8/8 before and 8/8 after; old roll-stream false accepts 4/8; repaired roll-stream false accepts 0/8 and ValueError rejections 8/8.

### Valid-mask numerical parity

| mask | forward + VJP bitwise | HVP bitwise |
|---|---:|---:|
| boundary | True | True |
| empty | True | True |
| interior | True | True |

All 3/3 valid cases are bitwise identical to the reference for forward, VJP, and HVP.

### Tests

| suite | passed | failed | skipped | exit |
|---|---:|---:|---:|---:|
| new mask-contract regressions | 15 | 0 | 0 | 0 |
| existing roll-stream regressions | 32 | 0 | 0 | 0 |
| GEMM step regressions | 37 | 0 | 0 | 0 |
| combined regression run | 84 | 0 | 0 | 0 |

## 4. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_1711_05_roll_mask_contract.py --require-fixed --output docs/theme-adapp-1230-1711-05/results.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_1711_05_roll_mask_contract.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_0850_71_roll_step.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_gemm_step.py
```

## 5. Notes and limits

- The old roll-stream path accepted 4/8 invalid masks; 4 of those produced finite outputs, so silence was not detectable from the output alone.
- The old wrong-rank case raised `ValueError` only as an incidental unpacking error; the repaired path raises the explicit mask-contract `ValueError` before collision.
- The fix adds one validation call before collision. A monkeypatch regression proves an invalid mask is rejected before `_collide_step`.
- This is an input-contract and numerical-parity result, not an engineering accuracy claim. The reference is the existing in-repo GEMM implementation, not an experimental dataset.
- No field plot is included: the deliverable is a contract repair, and the decisive evidence is the exception/parity table rather than a physical field.
- No remote computation was used. Independent review and any SUBOFF engineering acceptance remain pending.

## 6. Error judgment

For the 3 valid-mask controls, the maximum forward/VJP/HVP difference is exactly 0 by bitwise comparison. Therefore no percentage error is applicable and no “<3%” engineering claim is made. For invalid masks, the repaired rejection rate is 8/8 with the required `ValueError` contract. Reference qualification: in-repo implementation parity only; experimental/engineering validation not performed.
