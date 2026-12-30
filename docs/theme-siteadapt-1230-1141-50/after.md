# Delta baseline manifest guard evidence

Label: `after`

| mutation | accepted | error type | code |
|---|---:|---|---|
| missing_hash | no | BaselineManifestError | missing_manifest_hash |
| stale_hash | no | BaselineManifestError | manifest_hash_mismatch |
| file_count_mismatch | no | BaselineManifestError | file_count_mismatch |
| total_bytes_mismatch | no | BaselineManifestError | total_bytes_mismatch |
| invalid_md5 | no | BaselineManifestError | invalid_md5 |
| duplicate_path | no | BaselineManifestError | duplicate_path |
| case_collision | no | BaselineManifestError | duplicate_path |
| noncanonical_path | no | BaselineManifestError | noncanonical_path |
| parent_traversal | no | BaselineManifestError | noncanonical_path |
| reserved_path | no | BaselineManifestError | reserved_path |
| prefix_conflict | no | BaselineManifestError | path_prefix_conflict |
| extra_top_key | no | BaselineManifestError | manifest_keys |

Accepted malformed baselines: 0/12.
Rejected with expected codes: 12/12.
Clean delta complete: True.
Stale-hash changed-file drop reproduced: False.
