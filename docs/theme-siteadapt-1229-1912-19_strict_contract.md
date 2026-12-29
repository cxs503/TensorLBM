# theme-siteadapt-1229-1912-19 — strict artifact unpack integration

## Case introduction

The schema-1 artifact format packages a work directory as a tar archive plus a self-hashing JSON manifest. The production unpack path previously enforced only member MD5 checks, while an independent auditor already defined the complete manifest/archive contract. This case adds an opt-in strict mode without changing the legacy default.

## Method

Five real pack outputs were exercised: empty, nested, Unicode, large-file skip, and delta. Nine predeclared semantic mutations were then applied to a real two-file archive. Each mutation was run through both the legacy default and the new strict mode. Strict validation happens before destination creation or writes.

## Results

| Valid case | Files | Bytes | Skipped by pack | Strict unpack |
|---|---:|---:|---:|---|
| empty | 0 | 0 | 0 | PASS |
| nested | 3 | 261 | 0 | PASS |
| unicode | 1 | 6 | 0 | PASS |
| large_skip | 1 | 3 | 1 | PASS |
| delta | 2 | 8 | 0 | PASS |

| Mutation | Legacy default | Strict mode | Strict rejection code |
|---|---|---|---|
| missing_hash | ACCEPT | REJECT | `missing_manifest_hash` |
| bad_counts | ACCEPT | REJECT | `file_count_mismatch` |
| bad_size | ACCEPT | REJECT | `member_size_mismatch` |
| duplicate_entry | ACCEPT | REJECT | `duplicate_path` |
| extra_member | ACCEPT | REJECT | `unexpected_member` |
| duplicate_member | ACCEPT | REJECT | `duplicate_member` |
| noncanonical_path | ACCEPT | REJECT | `noncanonical_path` |
| bad_max_bytes | ACCEPT | REJECT | `invalid_max_bytes` |
| bad_skipped | ACCEPT | REJECT | `invalid_skip_reason` |

## Result figure

No figure is included: this case validates filesystem and archive structure, not a physical field.

## Notes and limitations

Strict mode intentionally reuses the independent auditor and then runs the existing validation/extraction passes, adding one full audit read. MD5 remains the schema-1 member digest for compatibility; the manifest body is authenticated by SHA-256. The legacy default remains permissive and is retained only for backward compatibility.

## Error judgment

Valid cases: 5/5 strict PASS. Predeclared mutations accepted by legacy default: 9/9. Mutations rejected by strict mode: 9/9.

No physical reference value exists for this filesystem-contract task, so a percentage-error comparison is not applicable. The decision is the exact 5/5 valid acceptance and 9/9 mutation rejection counts above.

## Reproduction

```text
python3 benchmarks/theme-siteadapt-1229-1912-19_strict_contract_cases.py
python3 -m pytest -q tests/test_theme_siteadapt_1229_1912_19_strict_contract.py
```
