# Wheel-smoke replay-audit evidence: independent adversarial audit

## 1. Case and contract

The subject is the top-level JSON result emitted by the prior wheel-smoke replay-audit driver. The contract is that a receipt accepted for runtime qualification must be unambiguous, bound to the five source files that produced it, and internally consistent across the nested baseline, mutation rows, positive controls, and CLI receipts.

## 2. Method

A fresh real audit was generated with the existing driver. Its source commit was canonicalized to the last commit touching the five bound files, so unrelated later commits do not invalidate the evidence. Twelve mutations were then evaluated against the prior top-level validator and the new strict gate. The strict gate reloads exact bytes with duplicate-key and non-finite rejection, validates every nested schema and receipt, recomputes source and CLI hashes, and compares all stable fields against a fresh replay.

## 3. Results

- Prior validator false accepts: 12/12; crashes: 0.
- Strict gate rejections: 12/12.
- Strict positive controls: 3/3.

| Mutation | Severity | Prior accepted | Strict accepted | Strict error |
|---|---|---:|---:|---|
| `subject_commit_forged` | high | True | False | `ValueError: subject.commit: 'ed12880015b87b8bacaa515605a67d9cedfbf025' != '0000000000000000000000000000000000000000'` |
| `subject_file_hash_forged` | high | True | False | `ValueError: subject.files.benchmarks/theme-siteadapt-1230-0737-20_replay_evidence_audit.py: '10dd9c51dfa58763d3db4f1d75a9c10eac70f2066430e40918c0e6ef9aa195aa' != '0000000000000000000000000000000000000000000000000000000000000000'` |
| `subject_extra_file` | high | True | False | `ValueError: subject.files fields: missing=[], extra=['forged.py']` |
| `baseline_metric_forged` | high | True | False | `ValueError: import.public_api_ok` |
| `actual_old_cli_returncode_forged` | medium | True | False | `ValueError: actual_old_cli[0].returncode` |
| `strict_cli_real_returncode_forged` | medium | True | False | `ValueError: strict_cli.real.returncode` |
| `extra_root_field` | high | True | False | `ValueError: evidence fields: missing=[], extra=['forged_root_field']` |
| `extra_mutation_field` | high | True | False | `ValueError: mutations[0] fields: missing=[], extra=['forged_mutation_field']` |
| `mutation_description_forged` | medium | True | False | `ValueError: mutations[0].description` |
| `control_id_forged` | medium | True | False | `ValueError: controls[0].id order` |
| `duplicate_json_key` | high | True | False | `ValueError: duplicate JSON key: suite` |
| `nonfinite_environment` | high | True | False | `ValueError: non-finite JSON constant: NaN` |

## 4. Positive controls

| Control | Strict accepted |
|---|---:|
| `real_evidence` | True |
| `timestamp_shift` | True |
| `duration_rescale` | True |

## 5. Limitations and interpretation

- No alternate runtime wheel was installed; this is an evidence-integrity audit, not a new wheel qualification.
- The prior validator was exercised in-process for all twelve predeclared mutations.
- Exact replay cannot distinguish a copied receipt from an identical fresh execution; the gate binds content and source provenance, not a cryptographic signature.
- No field figure is included because this task changes no physical field; the relevant artifact is the machine-readable receipt.

## 6. Error judgment

There is no experimental or literature baseline for this software-contract audit, so a physical `<3%` comparison is not applicable. The decision rule is binary: the prior validator accepted the predeclared invalid top-level artifacts, while the strict gate rejected every mutation and accepted all legitimate controls. Implementation is complete pending independent review; engineering acceptance remains pending.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-0908-79_replay_audit_adversarial.py \
  --output docs/theme-siteadapt-1230-0908-79/results.json \
  --evidence docs/theme-siteadapt-1230-0908-79/real_evidence.json \
  --markdown docs/theme-siteadapt-1230-0908-79/README.md
PYTHONPATH=src python3 tools/theme-siteadapt-1230-0908-79_replay_audit_gate.py \
  --check docs/theme-siteadapt-1230-0908-79/real_evidence.json
```
