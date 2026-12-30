# Residual installed-wheel inventory audit

## Scope

The reviewed strict gate is challenged with ten real artifact mutations and six report-semantic mutations. The cumulative gate keeps the reviewed numerical smoke and provenance gate, then adds residual file-system, wheel-member, path, permission, and report invariants.

## Method

Artifact arms start from a real three-file ZIP wheel extracted to a clean root. Report arms start from the clean report produced by the real wheel build and full gate run. Each mutation is applied once to the same artifact or report and observed by both gates.

## Controls

| control | result |
|---|---:|
| clean real wheel | PASS |
| source-tree shadow | FAIL |
| generated __pycache__ bytecode | PASS |
| legal JSON serialization controls | 6/6 |

## Results

| mutation | kind | severity | reviewed gate | cumulative gate |
|---|---|---|---:|---:|
| `hardlinked_runtime_file` | artifact | high | PASS | FAIL |
| `pycache_source_file` | artifact | high | PASS | FAIL |
| `pycache_data_file` | artifact | medium | PASS | FAIL |
| `nested_pycache_source` | artifact | high | PASS | FAIL |
| `pycache_named_regular_file` | artifact | medium | PASS | FAIL |
| `setuid_runtime_file` | artifact | critical | PASS | FAIL |
| `executable_runtime_file` | artifact | high | PASS | FAIL |
| `wheel_fifo_member` | artifact | critical | PASS | FAIL |
| `wheel_directory_member` | artifact | high | PASS | FAIL |
| `wheel_control_character_path` | artifact | high | PASS | FAIL |
| `duplicate_missing_path` | report | high | ACCEPT | REJECT |
| `overlapping_path_lists` | report | high | ACCEPT | REJECT |
| `unsafe_missing_path` | report | critical | ACCEPT | REJECT |
| `noncanonical_missing_path` | report | medium | ACCEPT | REJECT |
| `duplicate_inventory_errors` | report | medium | ACCEPT | REJECT |
| `boolean_summary_count` | report | high | ACCEPT | REJECT |

Reviewed-gate false accepts reproduced: 16/16.
Cumulative-gate rejections: 16/16.

## Interpretation and limitations

The false accepts are software-provenance defects, not flow-field errors. Hard links, hidden non-bytecode payloads, permission drift, special wheel member types, control-character paths, duplicate/overlapping report rows, noncanonical paths, duplicate errors, and boolean count drift were all accepted by the reviewed gate and rejected by the cumulative gate.

No figure is included because the artifact is an evidence table rather than a field-simulation result. No experimental reference exists for this software gate, so a scientific error percentage is not applicable. Engineering acceptance remains pending independent verification.

## Reproduction

```bash
python benchmarks/theme-siteadapt-1230-1800-39_wheel_inventory_residual_audit.py \
  --output docs/theme-siteadapt-1230-1800-39/results.json \
  --markdown docs/theme-siteadapt-1230-1800-39/README.md
```
