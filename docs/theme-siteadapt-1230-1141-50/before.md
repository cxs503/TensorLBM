# Delta baseline manifest guard evidence

Label: `before`

| mutation | accepted | error type | code |
|---|---:|---|---|
| missing_hash | yes | none | none |
| stale_hash | yes | none | none |
| file_count_mismatch | yes | none | none |
| total_bytes_mismatch | yes | none | none |
| invalid_md5 | yes | none | none |
| duplicate_path | yes | none | none |
| case_collision | yes | none | none |
| noncanonical_path | yes | none | none |
| parent_traversal | yes | none | none |
| reserved_path | yes | none | none |
| prefix_conflict | yes | none | none |
| extra_top_key | yes | none | none |

Accepted malformed baselines: 12/12.
Rejected with expected codes: 0/12.
Clean delta complete: True.
Stale-hash changed-file drop reproduced: True.
