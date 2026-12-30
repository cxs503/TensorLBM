# Torch-wheel smoke replay evidence audit

## 1. Case and contract

The subject is the JSON evidence emitted by the existing torch-wheel smoke replay auditor. Its contract is that `--check` accepts only a complete, unambiguous artifact bound to a fresh execution. The engineering use is candidate-runtime qualification before SUBOFF production fast-path selection; a forged receipt can corrupt both the drag error budget and the useful-wall-time account.

## 2. Method

A real fresh replay was generated once. Eighteen predeclared mutations were then evaluated against the old checker with that same fresh replay injected, so every mutation exercises the complete old comparison logic without changing the numerical workload. Four mutations were also replayed through the real old CLI. The new strict gate reloads JSON with duplicate-key and non-finite rejection, validates exact nested schemas and types, recomputes CLI hashes from the saved baseline bytes, and compares every stable field including CLI receipts and error metadata.

## 3. Results

- Old checker false accepts: 18/18; crashes: 0.
- Real old-CLI reproductions: 4/4 returned rc=0.
- Strict gate rejections: 18/18.
- Strict positive controls: 4/4.
- Strict CLI return codes: real=0, representative mutation=1.

| Mutation | Severity | Old accepted | Strict accepted | Strict error |
|---|---|---:|---:|---|
| `cli_returncode_forged` | high | True | False | `ValueError: cli.returncode must be integer zero` |
| `cli_stdout_hash_forged` | high | True | False | `ValueError: cli.stdout_sha256 does not match baseline bytes` |
| `cli_file_hash_forged` | high | True | False | `ValueError: cli.file_sha256 does not match baseline bytes` |
| `cli_stderr_bytes_forged` | medium | True | False | `ValueError: evidence mismatch` |
| `baseline_replay_error_forged` | medium | True | False | `ValueError: baseline_replay.error must be null` |
| `mutation_replay_error_forged` | medium | True | False | `ValueError: evidence mismatch` |
| `mutation_strict_error_forged` | medium | True | False | `ValueError: mutations[0].strict_validator_error must be null` |
| `mutation_severity_forged` | medium | True | False | `ValueError: mutations[0].severity` |
| `mutation_description_forged` | medium | True | False | `ValueError: mutations[0].description` |
| `extra_root_field` | high | True | False | `ValueError: evidence fields: missing=[], extra=['forged_root_field']` |
| `extra_cli_field` | high | True | False | `ValueError: cli fields: missing=[], extra=['forged_cli_field']` |
| `extra_mutation_field` | high | True | False | `ValueError: mutations[0] fields: missing=[], extra=['forged_mutation_field']` |
| `summary_float_count` | medium | True | False | `ValueError: summary.mutation_count: type int != float` |
| `summary_bool_zero` | medium | True | False | `ValueError: summary.baseline_mismatch_count: type int != bool` |
| `thread_float_count` | medium | True | False | `ValueError: thread_control.threads must be integer 2` |
| `duplicate_json_key` | high | True | False | `ValueError: duplicate JSON key: suite` |
| `nonfinite_cli_field` | high | True | False | `ValueError: non-finite JSON constant: NaN` |
| `cli_returncode_bool` | medium | True | False | `ValueError: cli.returncode must be integer zero` |

## 4. Controls and CLI evidence

| Control | Strict accepted |
|---|---:|
| `real_evidence` | True |
| `timestamp_shift` | True |
| `duration_rescale` | True |
| `format_key_order` | True |

## 5. Limitations and interpretation

- No alternate runtime wheel was installed; this is an evidence-integrity audit, not a new wheel qualification.
- The old checker was exercised in-process for all mutations and through its real CLI for four predeclared cases.
- Exact replay cannot distinguish a copied report from an identical fresh execution; the gate binds content and provenance, not a cryptographic signature.
- No field figure is included because this task changes no physical field; the relevant artifact is the machine-readable receipt.

## 6. Error judgment

There is no experimental or literature baseline for this software-contract audit, so a physical `<3%` comparison is not applicable. The decision rule is binary: the old checker accepted every predeclared invalid artifact, while the strict gate rejected every mutation and accepted all legitimate controls. The implementation is ready for independent review; engineering acceptance remains pending.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0737-20_replay_evidence_audit.py \
  --output docs/theme-siteadapt-1230-0737-20/results.json \
  --markdown docs/theme-siteadapt-1230-0737-20/README.md
PYTHONPATH=src python3 tools/theme-siteadapt-1230-0737-20_replay_evidence_gate.py \
  --check docs/theme_siteadapt_1229_2107_05_wheel_smoke_replay_evidence.json
```
