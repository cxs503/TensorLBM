# Independent audit of the full-rate MRT second-order AD evidence gate

## 1. Case introduction

The audited gate covers 12 FP64 D3Q19 MRT cases: three scopes (periodic, soft geometry, boundaries) times four directions (`s_q`, `s_pi`, `tau`, `tau+s_q`). Its purpose is to support second-order geometry/wall-parameter optimization for SUBOFF resistance calculations; it is not a physical resistance validation.

## 2. Method

The auditor strictly parses the archived JSON, recomputes Richardson and raw sufficient-statistic relationships, reruns the original 12-case numerical harness, compares every numeric leaf and SHA-256 field, and applies 16 predeclared single-concept mutations to the old and strict gates. Six serialization/key-order controls check that strictness does not reject equivalent legal records.

## 3. Results

| quantity | observed | limit |
|---|---:|---:|
| max absolute difference vs fresh run | 0.000e+00 | <=1e-12 |
| output hashes compared | 36 | 36 |
| output hash mismatches | 0 | 0 |
| Richardson max absolute residual | 0.000e+00 | <=1e-12 |
| old-gate false accepts | 16/16 | >=12/16 |
| strict-gate rejections | 16/16 | 16/16 |
| legal controls accepted | 6/6 | 6/6 |

## 4. Findings

- **high F1 — Scalar second-derivative chain is not bound to the run**: A coherently rescaled v.Hv/Richardson record keeps pass=true. Reproduction: `d2_h_only, d2_half_only, coherent_scalar_forgery`.
- **high F2 — Output hashes are format-only and can contradict forward errors**: Archived tensor identity cannot be trusted from the old gate alone. Reproduction: `output_hashes_zero, output_hash_swap, legacy_hash_equal_fixed`.
- **high F3 — Loss fields are not bound to output hashes or a fresh run**: The reported objective values can be changed without detection. Reproduction: `loss_only, eager_loss_only, legacy_loss_only`.
- **medium F4 — Gradient sufficient statistics can be replaced by zero**: The old gate accepts a perfect gradient record without tensor evidence. Reproduction: `zero_gradient_raw`.
- **medium F5 — Interpretation and extra fields are outside the old schema**: Unsupported acceptance claims or hidden non-finite values can be added. Reproduction: `verdict_interpretation, extra_top_level, nonfinite_extra_field`.
- **medium F6 — The old CLI accepts ambiguous JSON**: Duplicate keys make the effective evidence parser-dependent. Reproduction: `duplicate_json_key`.
- **low F7 — Environment and numeric types are weakly bound**: The record can claim an unrun environment or change integer semantics. Reproduction: `torch_version_forged, config_steps_float`.

## 5. Notes and limitations

- The fresh-run comparison binds the archive to the current source hashes and runtime; it is intentionally not portable across changed kernels.
- The auditor uses the original harness for tensor regeneration, then independently checks all scalar/raw relationships and hashes.
- No velocity/pressure cloud is produced because this is a derivative-evidence audit, not a flow-field simulation.
- No SUBOFF `C_T` experimental comparison is performed, so the question `is it <3%?` is not applicable.
- Disposition: request changes to the old evidence gate; independent engineering review remains pending.

## 6. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1632-82_mrt_second_order_audit.py --audit docs/theme-adapp-1230-1552-41/results.json --output docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_audit.json --mutation-json docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_mutations.json --markdown docs/theme-adapp-1230-1632-82/theme-adapp-1230-1632-82_REPORT.md
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1632-82_mrt_second_order_audit.py
```
