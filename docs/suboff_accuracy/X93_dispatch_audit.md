# X93 — raw dispatch-evidence audit

## Scope and method

This is a container-only static audit of generic adapter reports, fetched script archives, and an optional ledger. No solver run and no remote job were performed. The builder retains only request/consistency fields and SHA-256 hashes; site identifiers, paths, account data, queue names, and node names are discarded.

The auditor reconstructs each request from the raw report, checks the fetched script for execution artifacts, recomputes the adapter leash as `waited_s - timeout_s`, and compares the sanitized fields with the ledger. Malformed or internally inconsistent bundles fail closed; valid contrary evidence changes the finding.

## Results

| metric | value |
|---|---:|
| raw records | 9 |
| observed node counts | [1] |
| expected node counts | [1, 2, 4] |
| missing node counts | [2, 4] |
| multi-node records | 0 |
| records without execution evidence | 9 |
| records without scheduler reason | 9 |
| ledger-matched records | 9 |
| unreported ledger claims | 2 |
| leash overhead min / mean / max (s) | 581.213343 / 585.335119 / 588.632056 |
| staging residual min / max (s) | 11.367944 / 18.786657 |

## Findings

- **F1 [HIGH; CONFIRMED]** all raw requests are single-node: `{"multi_node_records": 0, "observed_node_counts": [1], "single_node_records": 9}`
- **F2 [HIGH; CONFIRMED]** no record contains script-execution evidence: `{"records_total": 9, "records_without_execution_evidence": 9}`
- **F3 [MEDIUM; CONFIRMED]** adapter wait is timeout plus approximately 600 s: `{"overhead_max_s": 588.6320562362671, "overhead_mean_s": 585.3351194063822, "overhead_min_s": 581.2133433818817, "staging_residual_max_s": 18.786656618118286, "staging_residual_min_s": 11.36794376373291}`
- **F4 [HIGH; WITHHELD]** raw scheduler reason supports the reported queue cause: `{"records_total": 9, "records_without_reason": 9}`
- **F5 [MEDIUM; CONFIRMED]** ledger claims match raw request and wait fields: `{"matched_records": 9, "records_total": 9}`
- **F6 [HIGH; WITHHELD]** multi-node dispatch failure can be diagnosed from this bundle: `{"expected_node_counts": [1, 2, 4], "missing_node_counts": [2, 4], "observed_node_counts": [1], "unreported_ledger_claims": 2}`

## Interpretation

The bundle supports only the observed node-count set `[1]`. It does **not** support a 1/2/4-node dispatch diagnosis because the missing node counts are `[2, 4]`. Empty output plus a fetched script without `out.txt`/`rc` is recorded as *no execution evidence*, not as a recovered scheduler cause.

Disposition: **INSUFFICIENT_FOR_MULTINODE_DIAGNOSIS**. Independent review remains pending.

## Reproduction

```bash
python tools/suboff_accuracy/x93_dispatch_audit.py audit --evidence docs/suboff_accuracy/X93_dispatch_evidence.json --out-json docs/suboff_accuracy/X93_dispatch_audit.json --out-md docs/suboff_accuracy/X93_dispatch_audit.md
python tools/suboff_accuracy/x93_dispatch_audit.py check --evidence docs/suboff_accuracy/X93_dispatch_evidence.json --out-json docs/suboff_accuracy/X93_dispatch_audit.json --out-md docs/suboff_accuracy/X93_dispatch_audit.md
```
