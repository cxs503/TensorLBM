# theme-siteadapt-1229-1835-83 — artifact contract audit

## Contract and method

The schema-1 artifact contract requires a self-hashing manifest, canonical unique paths, consistent counts and sizes, and exactly one regular tar member per declared file. The audit is independent of the pack/unpack implementation and never extracts content.

Five real pack outputs were audited: empty, nested, Unicode, large-file skip, and delta. Nine predeclared semantic mutations were then applied to a real two-file archive. For each mutation, the existing unpack path was executed first and the independent auditor second.

## Results

| Valid case | Files | Bytes | Skipped by pack | Audit |
|---|---:|---:|---:|---|
| empty | 0 | 0 | 0 | PASS |
| nested | 3 | 261 | 0 | PASS |
| unicode | 1 | 6 | 0 | PASS |
| large_skip | 1 | 3 | 1 | PASS |
| delta | 2 | 8 | 0 | PASS |

| Mutation | Existing unpack | Independent audit | Rejection code |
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

## Error judgment

Valid cases: 5/5 PASS. Predeclared mutations accepted by the existing unpack path: 9/9. Mutations rejected by the independent auditor: 9/9.

The 9/9 acceptance result falsifies the claim that the current unpack path enforces the full manifest/archive semantic contract. The new auditor rejects all nine while accepting all five valid pack outputs. No physical reference value exists for this filesystem-contract task, so a percentage-error comparison is not applicable; the decision is the exact 9/9 and 5/5 contract counts above.

## Limitations

The audit is intentionally strict for archives produced by the schema-1 packer. It does not extract files, test concurrent filesystem races, or replace the existing destination-symlink tests. MD5 is retained for compatibility with the pack format; the manifest body is authenticated by SHA-256.

No figure is included because this task validates archive structure rather than a physical field.

## Reproduction

```text
python3 benchmarks/theme-siteadapt-1229-1835-83_artifact_contract_cases.py
python3 -m pytest -q tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py
```
