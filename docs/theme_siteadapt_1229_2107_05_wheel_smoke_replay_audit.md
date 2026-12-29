# Torch-wheel smoke replay audit

## Scope

This audit binds a candidate wheel-smoke report to a fresh CLI execution. It compares all semantic fields exactly while excluding timestamps and durations. The subject and strict validator are identified by commit and SHA-256 in the JSON evidence.

## Results

- Real baseline: 4/4 checks passed; 0 stable-field mismatches.
- stdout and `--output` bytes equal: `True`.
- Strict validator accepted 12/12 predeclared coherent forgeries.
- Replay auditor rejected 12/12 forgeries.
- Two-thread positive control passed: `True`; cross-thread stale report rejected: `True`.

| Mutation | Severity | Strict accepted | Replay accepted | First mismatch |
|---|---|---:|---:|---|
| `python_version` | high | True | False | `$.checks[0].metrics.python_version: '3.11.6' != '0.0.0'` |
| `torch_version` | high | True | False | `$.checks[0].metrics.torch_version: '2.7.1' != '0.0.0'` |
| `numpy_version` | high | True | False | `$.checks[0].metrics.numpy_version: '2.4.6' != '0.0.0'` |
| `tensorlbm_version` | high | True | False | `$.checks[0].metrics.tensorlbm_version: '0.3.0' != '0.0.0'` |
| `thread_count` | high | True | False | `$.environment.torch_num_threads: 2 != 1` |
| `linalg_residual` | medium | True | False | `$.checks[1].metrics.inverse_residual_max: 4.440892098500626e-16 != 5e-13` |
| `linalg_backends` | medium | True | False | `$.checks[1].metrics.numpy_linalg_inv_available: True != False` |
| `gemm_absolute_error` | medium | True | False | `$.checks[2].metrics.absolute_max_error: 1.3322676295501878e-15 != 1.0000000000000013` |
| `gemm_relative_error` | medium | True | False | `$.checks[2].metrics.relative_max_error: 1.7935364305017586e-16 != 5e-13` |
| `single_step_mass_scale` | high | True | False | `$.checks[3].metrics.mass_after: 255.69393143822828 != 511.38786287645655` |
| `single_step_reference_error` | medium | True | False | `$.checks[3].metrics.reference_max_abs_error: 0.0 != 5e-13` |
| `coherent_import_failure` | high | True | False | `$.environment.torch_num_threads: None != 1` |

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.py \
  --output docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_evidence.json \
  --markdown docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_audit.md
```

## Limitations

Exact replay detects reports that differ from the current execution, but it is not a cryptographic signature. A report copied from an identical fresh execution is intentionally indistinguishable. No figure is included because this is a software-contract audit rather than a field-simulation result.
